//! Thread-safe request inbox, lock-free atomic telemetry triple, and per-request state
//! for `qwen4_hint8`'s `qs_engine_v1` entry point.
//!
//! Pure Zig (0 MLX, 0 GPU) so the full submit / cancel / close / worker-exit / trim lifecycle
//! is unit-tested on CPU.

const std = @import("std");
const qe = @import("qs_engine_abi");
const sampler = @import("qs_sampler.zig");

const Allocator = std.mem.Allocator;
const io = std.Io.Threaded.global_single_threaded.io();

pub fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

pub fn realSeedNs() u64 {
    return @truncate(@as(u128, @bitCast(@as(i128, std.Io.Clock.real.now(io).nanoseconds))));
}

// ── Atomic Lock-Free Snapshots (for `status()` / `memory()` from any thread) ─

pub const AtomicTriple = struct {
    seq: std.atomic.Value(u64) = .init(0),
    v0: std.atomic.Value(u64) = .init(0),
    v1: std.atomic.Value(u64) = .init(0),
    v2: std.atomic.Value(u64) = .init(0),

    pub fn write(self: *AtomicTriple, a: u64, b: u64, c: u64) void {
        const s0 = self.seq.load(.monotonic);
        self.seq.store(s0 +% 1, .seq_cst);
        self.v0.store(a, .release);
        self.v1.store(b, .release);
        self.v2.store(c, .release);
        self.seq.store(s0 +% 2, .seq_cst);
    }

    pub fn read(self: *const AtomicTriple) [3]u64 {
        while (true) {
            const s0 = self.seq.load(.seq_cst);
            if ((s0 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const a = self.v0.load(.acquire);
            const b = self.v1.load(.acquire);
            const c = self.v2.load(.acquire);
            const s1 = self.seq.load(.seq_cst);
            if (s0 == s1) return .{ a, b, c };
        }
    }
};

// ── Request Options & State ──────────────────────────────────────────────────

pub const RequestOptions = struct {
    detect_repetition_loop: bool = false,
    loop_min_period: usize = 1,
    loop_max_period: usize = 64,
    loop_min_repeats: usize = 4,
    loop_min_total_tokens: usize = 16,
};

pub fn parseRequestOptions(allocator: Allocator, raw: []const u8) RequestOptions {
    if (raw.len == 0) return .{};
    const parsed = std.json.parseFromSlice(RequestOptions, allocator, raw, .{ .ignore_unknown_fields = true }) catch return .{};
    defer parsed.deinit();
    return parsed.value;
}

pub const ReqState = enum(u8) { waiting, running };

pub const Req = struct {
    id: u64,
    sink: qe.Sink,
    prompt: []u32,
    eos: []u32,
    bias: []qe.Bias,
    sampling: qe.Sampling,
    cache: qe.CacheHint,
    max_tokens: u32,
    logprobs: u8,
    no_drafts: bool,
    background: bool,
    loop_cfg: sampler.LoopDetectorConfig,

    cancelled: std.atomic.Value(bool) = .init(false),
    state: ReqState = .waiting,

    // Worker-thread-only tracking:
    emitted: u32 = 0,
    did_prefill: bool = false,
    t0_ns: u64 = 0,
    prefill_end_ns: u64 = 0,
    stats: qe.Stats = .{},
    finish_details: qe.Str = .{},
    loop_trim_start: u64 = std.math.maxInt(u64),

    pub fn isCancelled(self: *const Req) bool {
        return self.cancelled.load(.acquire);
    }

    pub fn effectiveSeed(self: *const Req) u64 {
        if (self.sampling.seeded) return self.sampling.seed;
        return realSeedNs() ^ (self.id *% 0x9e3779b97f4a7c15);
    }

    pub fn emitFinished(self: *Req, reason: qe.Reason, failure_verdict: qe.Verdict) void {
        const ev: qe.Event = .{
            .kind = .finished,
            .reason = reason,
            .stats = &self.stats,
            .verdict = if (reason == .failed) failure_verdict else .{},
            .prompt_tokens = @intCast(self.prompt.len),
            .finish_details = self.finish_details,
            .loop_trim_start = self.loop_trim_start,
        };
        _ = self.sink.event(self.sink.ctx, self.id, &ev);
    }
};

pub const TrimReq = struct {
    want_bytes: u64,
    done: bool = false,
    freed_bytes: u64 = 0,
    next: ?*TrimReq = null,
};

pub const RequestInbox = struct {
    allocator: Allocator,
    max_waiting: u32 = 16,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    reqs: std.ArrayListUnmanaged(*Req) = .empty,
    closing: bool = false,
    worker_exited: bool = false,
    decode_tps: f64 = 0.0,
    prefill_tps: f64 = 0.0,
    status_snap: AtomicTriple = .{},
    trim_head: ?*TrimReq = null,
    trim_tail: ?*TrimReq = null,
    deferred_trim_bytes: u64 = 0,

    pub fn deinit(self: *RequestInbox) void {
        std.debug.assert(self.reqs.items.len == 0);
        std.debug.assert(self.trim_head == null);
        self.reqs.deinit(self.allocator);
    }

    fn waitingCountLocked(self: *const RequestInbox) u32 {
        var n: u32 = 0;
        for (self.reqs.items) |r| {
            if (r.state == .waiting) n += 1;
        }
        return n;
    }

    fn publishStatusLocked(self: *RequestInbox) void {
        const waiting = self.waitingCountLocked();
        const total: u32 = @intCast(self.reqs.items.len);
        const running = total - waiting;
        const packed_counts: u64 = (@as(u64, running) << 32) | @as(u64, waiting);
        self.status_snap.write(packed_counts, @bitCast(self.decode_tps), @bitCast(self.prefill_tps));
    }

    pub fn submit(
        self: *RequestInbox,
        caps: qe.Caps,
        context_window: u32,
        id: u64,
        r: *const qe.Request,
        sink: qe.Sink,
    ) qe.Verdict {
        const sv = qe.validateSampling(r.sampling);
        if (!sv.isOk()) return sv;

        if (qe.refusal(caps, qe.needs(r))) |v| return v;

        const prompt_slice = qe.items(u32, r.prompt);
        if (prompt_slice.len == 0) {
            return qe.Verdict.refuse(.unsupported, "empty prompt is not supported");
        }
        if (prompt_slice.len > context_window) {
            return qe.Verdict.refuse(.too_large, "prompt exceeds engine context_window");
        }

        const req = self.copyReq(id, r, sink) catch {
            return qe.Verdict.refuse(.failed, "out of memory");
        };

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.closing) {
            self.freeReq(req);
            return qe.Verdict.refuse(.busy, "the engine is closing");
        }
        if (self.waitingCountLocked() >= self.max_waiting) {
            self.freeReq(req);
            return qe.Verdict.refuse(.busy, "the engine's queue is full");
        }
        self.reqs.append(self.allocator, req) catch {
            self.freeReq(req);
            return qe.Verdict.refuse(.failed, "out of memory");
        };
        self.publishStatusLocked();
        self.cond.broadcast(io);
        return qe.Verdict.ok;
    }

    fn copyReq(self: *RequestInbox, id: u64, r: *const qe.Request, sink: qe.Sink) !*Req {
        const req = try self.allocator.create(Req);
        errdefer self.allocator.destroy(req);

        const prompt = try self.allocator.dupe(u32, qe.items(u32, r.prompt));
        errdefer self.allocator.free(prompt);

        const eos = try self.allocator.dupe(u32, qe.items(u32, r.eos));
        errdefer self.allocator.free(eos);

        const bias = try self.allocator.dupe(qe.Bias, qe.items(qe.Bias, r.sampling.logit_bias));
        errdefer self.allocator.free(bias);

        var sampling_cfg = r.sampling;
        sampling_cfg.logit_bias = qe.span(qe.Bias, bias);

        const opts = parseRequestOptions(self.allocator, qe.items(u8, r.options_json));

        req.* = .{
            .id = id,
            .sink = sink,
            .prompt = prompt,
            .eos = eos,
            .bias = bias,
            .sampling = sampling_cfg,
            .cache = r.cache,
            .max_tokens = r.max_tokens,
            .logprobs = r.logprobs,
            .no_drafts = r.no_drafts,
            .background = r.background,
            .loop_cfg = .{
                .enabled = opts.detect_repetition_loop,
                .min_period = opts.loop_min_period,
                .max_period = opts.loop_max_period,
                .min_repeats = opts.loop_min_repeats,
                .min_total_tokens = opts.loop_min_total_tokens,
            },
            .t0_ns = nowNs(),
        };
        return req;
    }

    fn freeReq(self: *RequestInbox, req: *Req) void {
        self.allocator.free(req.prompt);
        self.allocator.free(req.eos);
        self.allocator.free(req.bias);
        self.allocator.destroy(req);
    }

    pub fn nextWaiting(self: *RequestInbox, block: bool) ?*Req {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (true) {
            for (self.reqs.items) |r| {
                if (r.state == .waiting) {
                    r.state = .running;
                    self.publishStatusLocked();
                    return r;
                }
            }
            if (!block or self.closing or self.trim_head != null or self.deferred_trim_bytes > 0) return null;
            self.cond.waitUncancelable(io, &self.mu);
        }
    }

    pub fn cancel(self: *RequestInbox, id: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (self.reqs.items) |r| {
            if (r.id == id) {
                r.cancelled.store(true, .release);
            }
        }
        self.cond.broadcast(io);
    }

    pub fn markClosing(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        for (self.reqs.items) |r| {
            r.cancelled.store(true, .release);
        }
        self.cond.broadcast(io);
    }

    pub fn markWorkerExited(self: *RequestInbox, host: qe.Host) void {
        var orphaned: std.ArrayListUnmanaged(*Req) = .empty;
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            self.closing = true;
            self.worker_exited = true;
            self.deferred_trim_bytes = 0;
            orphaned = self.reqs;
            self.reqs = .empty;
            self.publishStatusLocked();
            while (self.trim_head) |tr| {
                self.trim_head = tr.next;
                tr.next = null;
                tr.freed_bytes = 0;
                tr.done = true;
            }
            self.trim_tail = null;
            self.cond.broadcast(io);
        }
        const fail_v = qe.Verdict.refuse(.failed, "engine worker exited");
        for (orphaned.items) |req| {
            req.emitFinished(.failed, fail_v);
            host.wake(host.ctx);
            self.freeReq(req);
        }
        orphaned.deinit(self.allocator);
    }

    pub fn isClosingAndDrained(self: *RequestInbox) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.closing and self.reqs.items.len == 0 and self.trim_head == null and self.deferred_trim_bytes == 0;
    }

    pub fn deferTrim(self: *RequestInbox, want_bytes: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.closing or self.worker_exited) return;
        const effective: u64 = if (want_bytes == 0) 1 else want_bytes;
        if (effective > self.deferred_trim_bytes) self.deferred_trim_bytes = effective;
        self.cond.broadcast(io);
    }

    pub fn takeDeferredTrim(self: *RequestInbox) u64 {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const bytes = self.deferred_trim_bytes;
        self.deferred_trim_bytes = 0;
        return bytes;
    }

    pub fn popTrim(self: *RequestInbox) ?*TrimReq {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const tr = self.trim_head orelse return null;
        self.trim_head = tr.next;
        if (self.trim_head == null) self.trim_tail = null;
        tr.next = null;
        return tr;
    }

    pub fn finishTrim(self: *RequestInbox, tr: *TrimReq, freed: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        tr.freed_bytes = freed;
        tr.done = true;
        self.cond.broadcast(io);
    }

    pub fn requestTrimBlocking(self: *RequestInbox, want_bytes: u64) u64 {
        var tr: TrimReq = .{ .want_bytes = want_bytes };
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.closing or self.worker_exited) return 0;
        if (self.trim_tail) |tail| {
            tail.next = &tr;
            self.trim_tail = &tr;
        } else {
            self.trim_head = &tr;
            self.trim_tail = &tr;
        }
        self.cond.broadcast(io);
        while (!tr.done and !self.worker_exited) {
            self.cond.waitUncancelable(io, &self.mu);
        }
        return tr.freed_bytes;
    }

    pub fn complete(self: *RequestInbox, req: *Req, reason: qe.Reason, failure_verdict: qe.Verdict, host: qe.Host) void {
        if (req.did_prefill) {
            req.stats.decode_ns = nowNs() -| req.prefill_end_ns;
        }
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (req.stats.prefill_ns > 0) {
                self.prefill_tps = calcTps(req.prompt.len, req.stats.prefill_ns);
            }
            if (req.stats.decode_ns > 0 and req.emitted > 0) {
                self.decode_tps = calcTps(req.emitted, req.stats.decode_ns);
            }
            if (std.mem.indexOfScalar(*Req, self.reqs.items, req)) |idx| {
                _ = self.reqs.orderedRemove(idx);
            }
            self.publishStatusLocked();
        }
        req.emitFinished(reason, failure_verdict);
        host.wake(host.ctx);
        self.freeReq(req);
    }

    pub fn status(self: *const RequestInbox, out: *qe.Status) void {
        const snap = self.status_snap.read();
        out.* = .{
            .running = @intCast(snap[0] >> 32),
            .waiting = @intCast(snap[0] & 0xffff_ffff),
            .decode_tps = @bitCast(snap[1]),
            .prefill_tps = @bitCast(snap[2]),
        };
    }

    fn calcTps(count: usize, ns: u64) f64 {
        return @as(f64, @floatFromInt(count)) * 1e9 / @as(f64, @floatFromInt(ns));
    }
};

// ── CPU-Only Unit Tests (Submit / Validate / Cancel / Close / Worker-Exit / Trim) ──

const TestSinkState = struct {
    finished_count: u32 = 0,
    last_id: u64 = 0,
    last_reason: qe.Reason = .stop,
    last_verdict_code: qe.Verdict.Code = .ok,
    wakes: u32 = 0,

    fn onEvent(ctx: *anyopaque, id: u64, ev: *const qe.Event) callconv(.c) qe.Action {
        const s: *TestSinkState = @ptrCast(@alignCast(ctx));
        if (ev.kind == .finished) {
            s.finished_count += 1;
            s.last_id = id;
            s.last_reason = ev.reason;
            s.last_verdict_code = ev.verdict.code;
        }
        return .go;
    }

    fn onWake(ctx: *anyopaque) callconv(.c) void {
        const s: *TestSinkState = @ptrCast(@alignCast(ctx));
        s.wakes += 1;
    }

    fn onLog(_: *anyopaque, _: u8, _: qe.Str) callconv(.c) void {}

    fn sink(self: *TestSinkState) qe.Sink {
        return .{ .ctx = self, .event = onEvent };
    }

    fn host(self: *TestSinkState) qe.Host {
        return .{ .ctx = self, .log = onLog, .wake = onWake };
    }
};

test "qs_inbox (B3): submit refuses invalid Sampling parameters with .unsupported" {
    const testing = std.testing;
    var inbox: RequestInbox = .{ .allocator = testing.allocator };
    defer inbox.deinit();

    var sink_state: TestSinkState = .{};
    const caps: qe.Caps = .{ .penalties = true, .logit_bias = true, .logprobs = true, .drafts = true };
    const prompt = [_]u32{ 1, 2, 3 };

    const bad_cases = [_]qe.Sampling{
        .{ .temperature = 0.7, .top_p = 0.0 },
        .{ .temperature = 0.7, .top_p = 1.5 },
        .{ .temperature = 0.7, .top_p = std.math.nan(f32) },
        .{ .temperature = -1.0 },
        .{ .temperature = std.math.nan(f32) },
        .{ .min_p = -0.1 },
        .{ .min_p = 2.0 },
        .{ .repeat_penalty = 0.0 },
        .{ .frequency_penalty = std.math.inf(f32) },
        .{ .presence_penalty = -std.math.inf(f32) },
        .{ .logit_bias = .{ .ptr = null, .len = 1 } },
    };

    for (bad_cases, 1..) |s, idx| {
        const req: qe.Request = .{
            .prompt = qe.span(u32, &prompt),
            .max_tokens = 8,
            .sampling = s,
        };
        const v = inbox.submit(caps, 1024, idx, &req, sink_state.sink());
        try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);
    }

    // Non-finite logit_bias entry value must also be refused.
    const bad_bias = [_]qe.Bias{.{ .token = 5, .bias = std.math.inf(f32) }};
    const req_bias: qe.Request = .{
        .prompt = qe.span(u32, &prompt),
        .max_tokens = 8,
        .sampling = .{ .logit_bias = qe.span(qe.Bias, &bad_bias) },
    };
    const vb = inbox.submit(caps, 1024, 99, &req_bias, sink_state.sink());
    try testing.expectEqual(qe.Verdict.Code.unsupported, vb.code);
}

test "qs_inbox (N4): markWorkerExited sets closing, fails queued requests, refuses future submit" {
    const testing = std.testing;
    var inbox: RequestInbox = .{ .allocator = testing.allocator };
    defer inbox.deinit();

    var sink_state: TestSinkState = .{};
    const caps: qe.Caps = .{ .penalties = true, .logit_bias = true, .logprobs = true, .drafts = true };
    const prompt = [_]u32{ 1, 2, 3 };
    const req: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4 };

    try testing.expect(inbox.submit(caps, 1024, 10, &req, sink_state.sink()).isOk());
    try testing.expect(inbox.submit(caps, 1024, 11, &req, sink_state.sink()).isOk());

    inbox.markWorkerExited(sink_state.host());

    // Both queued requests must have been failed and freed (so deinit() will not assert).
    try testing.expectEqual(@as(u32, 2), sink_state.finished_count);
    try testing.expectEqual(qe.Reason.failed, sink_state.last_reason);
    try testing.expectEqual(qe.Verdict.Code.failed, sink_state.last_verdict_code);

    // Subsequent submit must be refused with .busy, never silently accepted into a dead queue.
    const v_after = inbox.submit(caps, 1024, 12, &req, sink_state.sink());
    try testing.expectEqual(qe.Verdict.Code.busy, v_after.code);

    var st: qe.Status = .{};
    inbox.status(&st);
    try testing.expectEqual(@as(u32, 0), st.running);
    try testing.expectEqual(@as(u32, 0), st.waiting);
}

test "qs_inbox: cancel while queued, close with queued, queue-full, caps, and deferred trim" {
    const testing = std.testing;
    var inbox: RequestInbox = .{ .allocator = testing.allocator, .max_waiting = 2 };
    defer inbox.deinit();

    var sink_state: TestSinkState = .{};
    const caps: qe.Caps = .{ .penalties = true, .logit_bias = true, .logprobs = true, .drafts = true };
    const prompt = [_]u32{ 1, 2, 3 };

    // Undeclared capability refused.
    const g: qe.Grammar = .{ .kind = .json_object, .text = .{} };
    const req_g: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4, .grammar = &g };
    try testing.expectEqual(qe.Verdict.Code.unsupported, inbox.submit(caps, 1024, 1, &req_g, sink_state.sink()).code);

    // Empty & oversized prompts refused.
    const req_empty: qe.Request = .{ .prompt = .{}, .max_tokens = 4 };
    try testing.expectEqual(qe.Verdict.Code.unsupported, inbox.submit(caps, 1024, 2, &req_empty, sink_state.sink()).code);
    const req_big: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4 };
    try testing.expectEqual(qe.Verdict.Code.too_large, inbox.submit(caps, 2, 3, &req_big, sink_state.sink()).code);

    // Fill queue (max_waiting = 2) -> 3rd returns .busy.
    const req_ok: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4 };
    try testing.expect(inbox.submit(caps, 1024, 10, &req_ok, sink_state.sink()).isOk());
    try testing.expect(inbox.submit(caps, 1024, 11, &req_ok, sink_state.sink()).isOk());
    try testing.expectEqual(qe.Verdict.Code.busy, inbox.submit(caps, 1024, 12, &req_ok, sink_state.sink()).code);

    // Cancel id 10 while queued -> worker pops it as cancelled and completes with .cancelled.
    inbox.cancel(10);
    const r10 = inbox.nextWaiting(false).?;
    try testing.expectEqual(@as(u64, 10), r10.id);
    try testing.expect(r10.isCancelled());
    inbox.complete(r10, .cancelled, .{}, sink_state.host());
    try testing.expectEqual(qe.Reason.cancelled, sink_state.last_reason);

    // Deferred trim recorded and drained.
    inbox.deferTrim(4096);
    try testing.expectEqual(@as(u64, 4096), inbox.takeDeferredTrim());
    try testing.expectEqual(@as(u64, 0), inbox.takeDeferredTrim());

    // Mark closing -> id 11 cancelled, new submit refused, drain completes cleanly.
    inbox.markClosing();
    try testing.expectEqual(qe.Verdict.Code.busy, inbox.submit(caps, 1024, 13, &req_ok, sink_state.sink()).code);
    const r11 = inbox.nextWaiting(false).?;
    try testing.expect(r11.isCancelled());
    inbox.complete(r11, .cancelled, .{}, sink_state.host());
    try testing.expect(inbox.isClosingAndDrained());
}

test "qs_inbox (N9): cancel running request and blocking trim completes / unblocks on exit" {
    const testing = std.testing;
    var inbox: RequestInbox = .{ .allocator = testing.allocator };
    defer inbox.deinit();

    var sink_state: TestSinkState = .{};
    const caps: qe.Caps = .{ .penalties = true, .logit_bias = true, .logprobs = true, .drafts = true };
    const prompt = [_]u32{ 1, 2, 3 };
    const req_ok: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4 };

    // Cancel a request AFTER worker has popped it (state == .running).
    try testing.expect(inbox.submit(caps, 1024, 20, &req_ok, sink_state.sink()).isOk());
    const running = inbox.nextWaiting(false).?;
    try testing.expect(!running.isCancelled());
    inbox.cancel(20);
    try testing.expect(running.isCancelled());
    inbox.complete(running, .cancelled, .{}, sink_state.host());
    try testing.expectEqual(qe.Reason.cancelled, sink_state.last_reason);

    // Blocking trim completed by worker thread returns exact freed bytes.
    const TrimWorker = struct {
        fn run(ib: *RequestInbox) void {
            while (true) {
                if (ib.popTrim()) |tr| {
                    ib.finishTrim(tr, tr.want_bytes / 2);
                    return;
                }
                std.atomic.spinLoopHint();
            }
        }
    };
    const t = try std.Thread.spawn(.{}, TrimWorker.run, .{&inbox});
    const freed = inbox.requestTrimBlocking(8192);
    t.join();
    try testing.expectEqual(@as(u64, 4096), freed);
}
