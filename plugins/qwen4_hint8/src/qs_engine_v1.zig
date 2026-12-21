//! Thin `qs_engine_v1` / `mlx_serve_engine_v1` entry point for `qwen4_hint8` (Zero-MLX Quicksilver).
//!
//! Single owner: calls `config.zig`, `env_file.zig`, `serve.zig`, `model.zig`, `mtp.zig`,
//! `native_cache.zig`, and `ple_table.zig` directly with ZERO copied engine code, ZERO math
//! changes, ZERO kernel changes, and ZERO default changes.
//!
//! Built with `-Dquicksilver=true` and `zero_mlx_only = true` into `libqwen4_hint8_qs.dylib`
//! with ZERO `libmlx` / `libmlxc` links or undefined `_mlx_*` symbols.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin_abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const env_file = @import("env_file.zig");
const ple_table = @import("ple_table.zig");
const serve = @import("serve.zig");
const model_mod = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const native_cache_mod = @import("native_cache.zig");
const qe = @import("qs_engine_abi.zig");
const sampler = @import("qs_sampler.zig");

const Allocator = std.mem.Allocator;
const gpa: Allocator = std.heap.c_allocator;

const io = std.Io.Threaded.global_single_threaded.io();

pub const engine_name = "qwen4_hint8";
pub const engine_version = "0.2.0";
pub const default_prefill_chunk: u32 = 18432;
pub const default_context_window: u32 = 32768;

fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn realSeedNs() u64 {
    return @truncate(@as(u128, @bitCast(@as(i128, std.Io.Clock.real.now(io).nanoseconds))));
}

fn parseEnvU32(name: [*:0]const u8) ?u32 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    const v = std.fmt.parseInt(u32, s, 10) catch return null;
    return if (v > 0) v else null;
}

/// Resolves the prefill chunk width matching `mlx-serve` (`18432` default from `qwen4_hint*.env`,
/// overridable via `QS_QWEN4_PREFILL_CHUNK` or `MLX_SERVE_PREFILL_CHUNK`, never `128`).
pub fn resolvePrefillChunk(context_window: u32) u32 {
    const raw: u32 =
        parseEnvU32("QS_QWEN4_PREFILL_CHUNK") orelse
        parseEnvU32("MLX_SERVE_PREFILL_CHUNK") orelse
        parseEnvU32("MLX_SERVE_QWEN4_PREFILL_CHUNK_DEFAULT") orelse
        default_prefill_chunk;
    if (context_window > 0) return @min(raw, context_window);
    return raw;
}

// ── File / Config Helpers ────────────────────────────────────────────────────

fn readFileInDirAlloc(allocator: Allocator, dir_path: []const u8, file_name: []const u8, max_bytes: usize) ![]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    return try dir.readFileAlloc(io, file_name, allocator, .limited(max_bytes));
}

fn resolveConfigJson(allocator: Allocator, model_dir: []const u8, config_json: []const u8) !struct { text: []const u8, owned: bool } {
    if (config_json.len > 0) return .{ .text = config_json, .owned = false };
    if (model_dir.len == 0) return error.MissingConfigJson;
    const buf = try readFileInDirAlloc(allocator, model_dir, "config.json", 4 * 1024 * 1024);
    return .{ .text = buf, .owned = true };
}

fn sumSafetensorsBytes(model_dir: []const u8) u64 {
    if (model_dir.len == 0) return 0;
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
        const st = dir.statFile(io, ent.name, .{}) catch continue;
        total +|= st.size;
    }
    return total;
}

fn parseGenerationEos(allocator: Allocator, model_dir: []const u8, eos_list: *std.ArrayListUnmanaged(u32)) void {
    if (model_dir.len == 0) return;
    const raw = readFileInDirAlloc(allocator, model_dir, "generation_config.json", 1024 * 1024) catch return;
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const ev = parsed.value.object.get("eos_token_id") orelse return;
    switch (ev) {
        .integer => |i| {
            if (i >= 0) {
                const id: u32 = std.math.cast(u32, i) orelse return;
                if (std.mem.indexOfScalar(u32, eos_list.items, id) == null) {
                    eos_list.append(allocator, id) catch {};
                }
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .integer and item.integer >= 0) {
                    const id: u32 = std.math.cast(u32, item.integer) orelse continue;
                    if (std.mem.indexOfScalar(u32, eos_list.items, id) == null) {
                        eos_list.append(allocator, id) catch {};
                    }
                }
            }
        },
        else => {},
    }
}

fn validateOpenJsonFields(o: *const qe.Open) qe.Verdict {
    if (o.size < @offsetOf(qe.Open, "host") + @sizeOf(*const qe.Host)) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open struct too small");
    }
    if (o.settings_json.len > 0) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.settings_json is reserved and must be empty");
    }
    if (o.options_json.len > 0) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.options_json is unsupported");
    }
    return qe.Verdict.ok;
}

// ── Reserved-Token & Padding-Row Suppression Mask (exact `mlx-serve` derivation) ─

pub const FlaggedSpecial = struct {
    id: u32,
    content: []const u8,
};

fn isOutputOnlySpecial(content: []const u8) bool {
    return std.mem.eql(u8, content, "<|constrain|>");
}

/// Exact mirror of `mlx-serve` `sdk/tokenizer/tokenizer.zig:reservedOutputIds`:
/// masks `special: true` added tokens minus EOS/stop ids, minus template-emitted
/// markers, minus output-only specials (`<|constrain|>`), plus media placeholders.
pub fn reservedOutputIds(
    allocator: Allocator,
    flagged: []const FlaggedSpecial,
    template_source: []const u8,
    exempt_ids: []const u32,
    placeholder_ids: []const u32,
) ![]u32 {
    if (template_source.len == 0) return allocator.alloc(u32, 0);
    var out: std.ArrayListUnmanaged(u32) = .empty;
    errdefer out.deinit(allocator);
    for (placeholder_ids) |id| {
        if (id != 0 and std.mem.indexOfScalar(u32, exempt_ids, id) == null) {
            try out.append(allocator, id);
        }
    }
    outer: for (flagged) |sp| {
        for (exempt_ids) |e| {
            if (sp.id == e) continue :outer;
        }
        if (sp.id != 0 and std.mem.indexOfScalar(u32, placeholder_ids, sp.id) != null) continue;
        if (std.mem.indexOf(u8, template_source, sp.content) != null) continue;
        if (isOutputOnlySpecial(sp.content)) continue;
        try out.append(allocator, sp.id);
    }
    return out.toOwnedSlice(allocator);
}

/// Exact mirror of `mlx-serve` `sampling/params.zig:fillSuppressMask`:
/// marks `ids` and padding rows `[defined_vocab, buf.len)` as `true` (never sample).
pub fn fillSuppressMask(buf: []bool, ids: []const u32, defined_vocab: usize) void {
    @memset(buf, false);
    for (ids) |id| {
        if (id < buf.len) buf[id] = true;
    }
    if (defined_vocab > 0 and defined_vocab < buf.len) {
        @memset(buf[defined_vocab..], true);
    }
}

pub fn applyHostSuppressMask(logits: []f32, mask_opt: ?[]const bool) void {
    const mask = mask_opt orelse return;
    const n = @min(logits.len, mask.len);
    for (0..n) |i| {
        if (mask[i]) logits[i] = -std.math.inf(f32);
    }
}

fn roundTraceEnabled() bool {
    const raw = std.c.getenv("QS_ROUND_TRACE") orelse return false;
    const s = std.mem.span(raw);
    return s.len > 0 and s[0] == '1';
}

/// Exact mirror of `mlx-serve` `spec/verify.zig:77-81` (`capAcceptedForTokenBudget`) +
/// `spec/dspark.zig:511` (`nativeRound`):
/// In `mlx-serve`, `completion_tokens` does NOT yet include the round's anchor token `t1`, so
/// `budget = @min(max_tokens -| completion_tokens -| 1, max_round_tokens - 1)`.
/// In `qs_engine_v1`, `req.emitted` ALREADY includes the round's anchor token `last_token`
/// (`req.emitted == completion_tokens + 1`), so `rem = max_tokens - req.emitted == budget`!
pub fn resolveRoundBudget(rem: u32) u32 {
    const max_abi: u32 = @intCast(plugin_abi.max_round_tokens - 1);
    return @min(rem, max_abi);
}

pub fn resolveDraftAcceptCap(rem: u32, native_block: u32) u32 {
    const budget = resolveRoundBudget(rem);
    const max_abi: u32 = @intCast(plugin_abi.max_round_tokens - 1);
    const block_cap: u32 = if (native_block > 0) native_block - 1 else max_abi;
    return @min(block_cap, budget);
}

// ── Exact `mlx-serve@1ae543e2` Copy-Round Lookup (`spec/mtp_lookup.zig`) ─────

pub const MtpLookupIndex = struct {
    pub const NGRAM: usize = 4;
    pub const STRONG_SUFFIX: u32 = 16;
    const SUFFIX_CAP: u32 = 64;
    const CANDIDATES: u32 = 8;
    const none: u32 = std.math.maxInt(u32);

    pub const Match = struct {
        draft: []const u32,
        suffix: u32,
    };

    allocator: Allocator,
    toks: std.ArrayListUnmanaged(u32) = .empty,
    next: std.AutoHashMapUnmanaged(u128, u32) = .empty,
    prev: std.ArrayListUnmanaged(u32) = .empty,

    pub fn init(allocator: Allocator) MtpLookupIndex {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *MtpLookupIndex) void {
        self.toks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
    }

    pub fn extend(self: *MtpLookupIndex, ids: []const u32) !void {
        try self.toks.ensureUnusedCapacity(self.allocator, ids.len);
        for (ids) |id| {
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            if (n <= NGRAM) continue;
            const g = self.toks.items[n - 1 - NGRAM .. n - 1];
            const gop = try self.next.getOrPut(self.allocator, key(g[0], g[1], g[2], g[3]));
            try self.prev.resize(self.allocator, n);
            self.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else none;
            gop.value_ptr.* = @intCast(n - 1);
        }
    }

    pub fn matchBest(self: *const MtpLookupIndex, t1: u32, max_draft: u32) ?Match {
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        var p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        var best: ?Match = null;
        var seen: u32 = 0;
        while (seen < CANDIDATES) : (seen += 1) {
            const suffix = agreement(toks, p, t1);
            if (best == null or suffix > best.?.suffix) {
                best = .{ .draft = toks[p..@min(p + max_draft, toks.len)], .suffix = suffix };
            }
            if (suffix >= SUFFIX_CAP or p >= self.prev.items.len or self.prev.items[p] == none) break;
            p = self.prev.items[p];
        }
        return best;
    }

    fn agreement(toks: []const u32, p: usize, t1: u32) u32 {
        var suffix: u32 = 0;
        var a: usize = p;
        var b: usize = toks.len + 1;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != (if (b == toks.len) t1 else toks[b])) break;
        }
        return suffix;
    }

    fn key(a: u32, b: u32, c: u32, d: u32) u128 {
        return (@as(u128, a) << 96) | (@as(u128, b) << 64) | (@as(u128, c) << 32) | d;
    }
};

// ── Exact `mlx-serve@1ae543e2` Round Controller (`sdk/spec/rounds.zig`) ──────

pub const SpecRounds = struct {
    pub const MAX_ROWS: u32 = 16;
    pub const MAX_DRAFTS: u32 = MAX_ROWS - 1;
    pub const Costs = [MAX_ROWS + 1]f32;
    pub const ROW_TIE: f32 = 0.02;

    pub const Choice = struct {
        rows: u32,
        tokens: f32,
        ms: f32,

        pub fn rate(c: Choice) f32 {
            return c.tokens / c.ms;
        }
    };

    pub fn chooseRows(p: []const f32, costs: *const Costs) Choice {
        const n: usize = @min(p.len, MAX_DRAFTS);
        var tokens: [MAX_ROWS + 1]f32 = undefined;
        tokens[1] = 1;
        var alive: f32 = 1;
        for (p[0..n], 0..) |pk, k| {
            alive *= if (pk >= 0) @min(pk, 1) else 0;
            tokens[k + 2] = tokens[k + 1] + alive;
        }
        var best: f32 = 0;
        for (1..n + 2) |r| best = @max(best, tokens[r] / costs[r]);
        for (1..n + 2) |r| {
            if (tokens[r] / costs[r] >= best * (1 - ROW_TIE)) {
                return .{ .rows = @intCast(r), .tokens = tokens[r], .ms = costs[r] };
            }
        }
        return .{ .rows = 1, .tokens = 1, .ms = costs[1] };
    }

    pub const CopyStats = struct {
        pub const STRONG: u32 = 16;
        const PRIOR = [2]f32{ 0.7, 0.9 };
        const PRIOR_WEIGHT: f32 = 3;
        const KEEP: f32 = 0.95;

        hit: [2]f32 = .{ PRIOR[0] * PRIOR_WEIGHT, PRIOR[1] * PRIOR_WEIGHT },
        tries: [2]f32 = .{ PRIOR_WEIGHT, PRIOR_WEIGHT },

        fn class(suffix: u32) usize {
            return @intFromBool(suffix >= STRONG);
        }

        pub fn probability(self: *const CopyStats, suffix: u32) f32 {
            const c = class(suffix);
            return self.hit[c] / self.tries[c];
        }

        pub fn observe(self: *CopyStats, suffix: u32, drafts: u32, accepted: u32) void {
            const c = class(suffix);
            self.hit[c] = self.hit[c] * KEEP + @as(f32, @floatFromInt(accepted));
            self.tries[c] = self.tries[c] * KEEP + @as(f32, @floatFromInt(@min(accepted + 1, drafts)));
        }
    };

    pub fn copyChoice(copy: *const CopyStats, suffix: u32, len: usize, costs: *const Costs) Choice {
        var p: [MAX_DRAFTS]f32 = undefined;
        const n = @min(len, MAX_DRAFTS);
        @memset(p[0..n], copy.probability(suffix));
        return chooseRows(p[0..n], costs);
    }

    pub const Acceptance = struct {
        pub const SAMPLED: f32 = 0.7;
        pub const GREEDY: f32 = 0.9;
        const PRIOR_WEIGHT: f32 = 6;
        const PLACE_WEIGHT: f32 = 4;
        const KEEP: f32 = 0.95;
        const ROUND_KEEP: f32 = 0.9;
        const IDLE_KEEP: f32 = 0.9;

        prior: f32,
        hit: [MAX_DRAFTS]f32 = @splat(0),
        tries: [MAX_DRAFTS]f32 = @splat(0),
        all_hit: f32 = 0,
        all_tries: f32 = 0,

        pub fn overall(self: *const Acceptance) f32 {
            return (self.all_hit + PRIOR_WEIGHT * self.prior) / (self.all_tries + PRIOR_WEIGHT);
        }

        pub fn fill(self: *const Acceptance, p: []f32) void {
            const base = self.overall();
            for (p, self.hit[0..p.len], self.tries[0..p.len]) |*o, h, t| {
                o.* = (h + PLACE_WEIGHT * base) / (t + PLACE_WEIGHT);
            }
        }

        pub fn observe(self: *Acceptance, drafts: u32, accepted: u32) void {
            const tested = @min(drafts, accepted + 1, MAX_DRAFTS);
            const kept = @min(accepted, tested);
            for (self.hit[0..tested], self.tries[0..tested], 0..) |*h, *t, k| {
                h.* = h.* * KEEP + @as(f32, if (k < kept) 1 else 0);
                t.* = t.* * KEEP + 1;
            }
            self.all_hit = self.all_hit * ROUND_KEEP + @as(f32, @floatFromInt(kept));
            self.all_tries = self.all_tries * ROUND_KEEP + @as(f32, @floatFromInt(tested));
        }

        pub fn idle(self: *Acceptance) void {
            for (&self.hit, &self.tries) |*h, *t| {
                h.* *= IDLE_KEEP;
                t.* *= IDLE_KEEP;
            }
            self.all_hit *= IDLE_KEEP;
            self.all_tries *= IDLE_KEEP;
        }
    };

    pub const Ladder = struct {
        plain: f32,
        copies: [MAX_ROWS]f32,
        drafts: [MAX_ROWS]f32,
        block: u32,

        pub fn copyCosts(l: *const Ladder) Costs {
            return l.costs(&l.copies, MAX_DRAFTS);
        }

        pub fn draftCosts(l: *const Ladder) Costs {
            return l.costs(&l.drafts, l.block);
        }

        fn costs(l: *const Ladder, by_drafts: *const [MAX_ROWS]f32, most: u32) Costs {
            var out: Costs = @splat(std.math.inf(f32));
            out[1] = l.plain;
            for (1..most + 1) |k| out[k + 1] = by_drafts[k];
            return out;
        }
    };

    pub const Timing = struct {
        pub const REPS: u32 = 4;
        pub const PLAIN_CELLS: u32 = 2;
        pub const Kind = enum { plain, copy, draft };
        pub const Round = struct { kind: Kind, drafts: u32 };

        block: u32,
        cell: u32 = 0,
        rep: u32 = 0,
        ticks: f32 = 0,
        plain: f32 = std.math.inf(f32),
        copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),
        drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),

        pub fn cells(t: *const Timing) u32 {
            return PLAIN_CELLS + MAX_ROWS + t.block;
        }

        fn at(t: *const Timing) Round {
            if (t.cell < PLAIN_CELLS) return .{ .kind = .plain, .drafts = 0 };
            if (t.cell < PLAIN_CELLS + MAX_ROWS) return .{ .kind = .copy, .drafts = t.cell - PLAIN_CELLS };
            return .{ .kind = .draft, .drafts = t.cell + 1 - PLAIN_CELLS - MAX_ROWS };
        }

        pub fn next(t: *const Timing) ?Round {
            return if (t.cell < t.cells()) t.at() else null;
        }

        pub fn took(t: *Timing, ms: f32) void {
            const r = t.next() orelse return;
            if (t.rep > 0) switch (r.kind) {
                .plain => t.ticks += ms,
                .copy => if (std.math.isFinite(ms) and ms > 0) {
                    t.copies[r.drafts] = @min(t.copies[r.drafts], ms);
                },
                .draft => if (std.math.isFinite(ms) and ms > 0) {
                    t.drafts[r.drafts] = @min(t.drafts[r.drafts], ms);
                },
            };
            t.rep += 1;
            if (t.rep > REPS) {
                if (r.kind == .plain and std.math.isFinite(t.ticks) and t.ticks > 0) {
                    t.plain = @min(t.plain, t.ticks / REPS);
                }
                t.ticks = 0;
                t.rep = 0;
                t.cell += 1;
            }
        }

        pub fn ladder(t: *const Timing) ?Ladder {
            if (t.next() != null) return null;
            var l: Ladder = .{ .plain = t.plain, .copies = t.copies, .drafts = t.drafts, .block = t.block };
            var drafter: f32 = if (t.block == 0) 0 else std.math.inf(f32);
            for (1..t.block + 1) |k| drafter = @min(drafter, t.drafts[k] - t.copies[k]);
            l.drafts[0] = t.copies[0] + @max(drafter, 0);
            for ([_]f32{ l.plain, l.drafts[0] } ++ l.copies) |ms| if (!std.math.isFinite(ms)) return null;
            for (l.drafts[1 .. t.block + 1]) |ms| if (!std.math.isFinite(ms)) return null;
            return l;
        }
    };

    pub const Controller = struct {
        ladder: Ladder,
        acc: Acceptance,
        copy: CopyStats = .{},

        pub const Round = struct { kind: Timing.Kind, drafts: u32 = 0 };

        pub fn drafted(c: *const Controller, cap: u32) Choice {
            var p: [MAX_DRAFTS]f32 = undefined;
            const n = @min(cap, c.ladder.block, MAX_DRAFTS);
            c.acc.fill(p[0..n]);
            return chooseRows(p[0..n], &c.ladder.draftCosts());
        }

        pub fn copied(c: *const Controller, suffix: u32, len: u32) Choice {
            return copyChoice(&c.copy, suffix, len, &c.ladder.copyCosts());
        }

        pub fn choose(c: *const Controller, cap: u32, suffix: u32, copy_len: u32) Round {
            const d = c.drafted(cap);
            const k = c.copied(suffix, copy_len);
            if (k.rows > 1 and (d.rows == 1 or k.rate() >= d.rate())) {
                return .{ .kind = .copy, .drafts = k.rows - 1 };
            }
            if (d.rows > 1) return .{ .kind = .draft, .drafts = d.rows - 1 };
            return .{ .kind = .plain };
        }
    };
};

fn parseOptionalU32Field(obj: std.json.ObjectMap, key: []const u8) u32 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .integer => |i| if (i >= 0) std.math.cast(u32, i) orelse 0 else 0,
        else => 0,
    };
}

/// Derives the exact `mlx-serve` `[vocab_size]bool` suppression mask from the model
/// directory's own `tokenizer.json`, `chat_template.jinja` / `tokenizer_config.json`,
/// and `config.json` (zero hardcoded token IDs).
fn buildSuppressMaskFromModelDir(
    allocator: Allocator,
    model_dir: []const u8,
    config_json: []const u8,
    base_eos: []const u32,
    vocab_size: usize,
) ?[]bool {
    if (model_dir.len == 0 or vocab_size == 0) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. Parse `tokenizer.json` for `defined_vocab` (max id + 1) and `flagged_specials` (`special: true`).
    const tok_raw = readFileInDirAlloc(arena, model_dir, "tokenizer.json", 64 * 1024 * 1024) catch |err| {
        log.warn("[qwen4_hint8/suppress] tokenizer.json unreadable ({s}); suppression off\n", .{@errorName(err)});
        return null;
    };
    const tok_parsed = std.json.parseFromSlice(std.json.Value, arena, tok_raw, .{}) catch |err| {
        log.warn("[qwen4_hint8/suppress] tokenizer.json parse failed ({s}); suppression off\n", .{@errorName(err)});
        return null;
    };
    if (tok_parsed.value != .object) return null;
    const tok_root = tok_parsed.value.object;

    var highest_id: ?u32 = null;
    var special_lookup = std.StringHashMapUnmanaged(u32).empty;
    var flagged: std.ArrayListUnmanaged(FlaggedSpecial) = .empty;

    if (tok_root.get("model")) |mv| {
        if (mv == .object) {
            if (mv.object.get("vocab")) |vv| {
                if (vv == .object) {
                    var vit = vv.object.iterator();
                    while (vit.next()) |e| {
                        if (e.value_ptr.* == .integer and e.value_ptr.integer >= 0) {
                            const id = std.math.cast(u32, e.value_ptr.integer) orelse continue;
                            if (highest_id == null or id > highest_id.?) highest_id = id;
                        }
                    }
                }
            }
        }
    }
    if (tok_root.get("added_tokens")) |atv| {
        if (atv == .array) {
            for (atv.array.items) |item| {
                if (item != .object) continue;
                const id_v = item.object.get("id") orelse continue;
                const content_v = item.object.get("content") orelse continue;
                if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                const id = std.math.cast(u32, id_v.integer) orelse continue;
                if (highest_id == null or id > highest_id.?) highest_id = id;
                special_lookup.put(arena, content_v.string, id) catch {};
                if (item.object.get("special")) |sv| {
                    if (sv == .bool and sv.bool) {
                        flagged.append(arena, .{ .id = id, .content = content_v.string }) catch {};
                    }
                }
            }
        }
    }

    // 2. Load chat template source (`chat_template.jinja`, else `tokenizer_config.json["chat_template"]`)
    //    and merge `tokenizer_config.json["eos_token"]` into exempt EOS ids (exact `mlx-serve` behavior).
    var exempt_eos: std.ArrayListUnmanaged(u32) = .empty;
    exempt_eos.appendSlice(arena, base_eos) catch {};
    for ([_][]const u8{ "<eos>", "<|im_end|>", "<|endoftext|>", "[SEP]" }) |cand| {
        if (special_lookup.get(cand)) |id| {
            if (std.mem.indexOfScalar(u32, exempt_eos.items, id) == null) {
                exempt_eos.append(arena, id) catch {};
            }
            break;
        }
    }

    var template_source: []const u8 = readFileInDirAlloc(arena, model_dir, "chat_template.jinja", 4 * 1024 * 1024) catch "";
    if (readFileInDirAlloc(arena, model_dir, "tokenizer_config.json", 4 * 1024 * 1024)) |tc_raw| {
        if (std.json.parseFromSlice(std.json.Value, arena, tc_raw, .{})) |tc_parsed| {
            if (tc_parsed.value == .object) {
                if (template_source.len == 0) {
                    if (tc_parsed.value.object.get("chat_template")) |ctv| {
                        if (ctv == .string) template_source = ctv.string;
                    }
                }
                if (tc_parsed.value.object.get("eos_token")) |etv| {
                    const eos_str: ?[]const u8 = switch (etv) {
                        .string => |s| s,
                        .object => |obj| if (obj.get("content")) |cv| (if (cv == .string) cv.string else null) else null,
                        else => null,
                    };
                    if (eos_str) |es| {
                        if (special_lookup.get(es)) |eid| {
                            if (std.mem.indexOfScalar(u32, exempt_eos.items, eid) == null) {
                                exempt_eos.append(arena, eid) catch {};
                            }
                        }
                    }
                }
            }
        } else |_| {}
    } else |_| {}

    // 3. Optional `config.json` fields (`image/video/audio_token_id`, `unpadded_vocab_size`).
    var placeholders = [_]u32{ 0, 0, 0 };
    var unpadded_vocab_size: usize = 0;
    if (config_json.len > 0) {
        if (std.json.parseFromSlice(std.json.Value, arena, config_json, .{})) |cfg_parsed| {
            if (cfg_parsed.value == .object) {
                const co = cfg_parsed.value.object;
                placeholders = .{
                    parseOptionalU32Field(co, "image_token_id"),
                    parseOptionalU32Field(co, "video_token_id"),
                    parseOptionalU32Field(co, "audio_token_id"),
                };
                unpadded_vocab_size = parseOptionalU32Field(co, "unpadded_vocab_size");
            }
        } else |_| {}
    }

    const ids = reservedOutputIds(arena, flagged.items, template_source, exempt_eos.items, &placeholders) catch |err| {
        log.warn("[qwen4_hint8/suppress] reservedOutputIds failed ({s}); suppression off\n", .{@errorName(err)});
        return null;
    };
    const logits_dim: usize = if (unpadded_vocab_size > 0 and unpadded_vocab_size <= vocab_size) unpadded_vocab_size else vocab_size;
    const defined_vocab: usize = if (unpadded_vocab_size > 0) 0 else if (highest_id) |h| @as(usize, h) + 1 else 0;
    const pad_rows: usize = if (defined_vocab > 0 and defined_vocab < logits_dim) logits_dim - defined_vocab else 0;
    if (ids.len == 0 and pad_rows == 0) return null;

    const mask = allocator.alloc(bool, vocab_size) catch return null;
    fillSuppressMask(mask, ids, defined_vocab);
    log.info(
        "[qwen4_hint8/suppress] {d} of {d} flagged specials masked from sampling (template + eos exempt); {d} padding rows past id {d} of {d}\n",
        .{ ids.len, flagged.items.len, pad_rows, defined_vocab, logits_dim },
    );
    return mask;
}

// ── Atomic Lock-Free Snapshots (for `status()` / `memory()` from any thread) ─

const AtomicTriple = struct {
    seq: std.atomic.Value(u64) = .init(0),
    v0: std.atomic.Value(u64) = .init(0),
    v1: std.atomic.Value(u64) = .init(0),
    v2: std.atomic.Value(u64) = .init(0),

    fn write(self: *AtomicTriple, a: u64, b: u64, c: u64) void {
        const s0 = self.seq.load(.monotonic);
        self.seq.store(s0 +% 1, .release);
        self.v0.store(a, .monotonic);
        self.v1.store(b, .monotonic);
        self.v2.store(c, .monotonic);
        self.seq.store(s0 +% 2, .release);
    }

    fn read(self: *const AtomicTriple) [3]u64 {
        while (true) {
            const s0 = self.seq.load(.acquire);
            if ((s0 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const a = self.v0.load(.monotonic);
            const b = self.v1.load(.monotonic);
            const c = self.v2.load(.monotonic);
            const s1 = self.seq.load(.acquire);
            if (s0 == s1) return .{ a, b, c };
        }
    }
};

// ── Request Inbox ────────────────────────────────────────────────────────────

const RequestOptions = struct {
    detect_repetition_loop: bool = false,
    loop_min_period: usize = 1,
    loop_max_period: usize = 64,
    loop_min_repeats: usize = 4,
    loop_min_total_tokens: usize = 16,
};

fn parseRequestOptions(allocator: Allocator, raw: []const u8) RequestOptions {
    if (raw.len == 0) return .{};
    const parsed = std.json.parseFromSlice(RequestOptions, allocator, raw, .{ .ignore_unknown_fields = true }) catch return .{};
    defer parsed.deinit();
    return parsed.value;
}

const ReqState = enum(u8) { waiting, running };

const Req = struct {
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

    fn isCancelled(self: *const Req) bool {
        return self.cancelled.load(.acquire);
    }

    fn effectiveSeed(self: *const Req) u64 {
        if (self.sampling.seeded) return self.sampling.seed;
        return realSeedNs() ^ (self.id *% 0x9e3779b97f4a7c15);
    }

    fn emitFinished(self: *Req, reason: qe.Reason, failure_verdict: qe.Verdict) void {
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

const TrimReq = struct {
    want_bytes: u64,
    done: bool = false,
    freed_bytes: u64 = 0,
    next: ?*TrimReq = null,
};

const RequestInbox = struct {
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

    fn deinit(self: *RequestInbox) void {
        std.debug.assert(self.reqs.items.len == 0);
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

    fn submit(
        self: *RequestInbox,
        caps: qe.Caps,
        context_window: u32,
        id: u64,
        r: *const qe.Request,
        sink: qe.Sink,
    ) qe.Verdict {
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

    fn nextWaiting(self: *RequestInbox, block: bool) ?*Req {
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
            if (!block or self.closing or self.trim_head != null) return null;
            self.cond.waitUncancelable(io, &self.mu);
        }
    }

    fn cancel(self: *RequestInbox, id: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (self.reqs.items) |r| {
            if (r.id == id) {
                r.cancelled.store(true, .release);
            }
        }
        self.cond.broadcast(io);
    }

    fn markClosing(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        for (self.reqs.items) |r| {
            r.cancelled.store(true, .release);
        }
        self.cond.broadcast(io);
    }

    fn markWorkerExited(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.worker_exited = true;
        while (self.trim_head) |tr| {
            self.trim_head = tr.next;
            tr.next = null;
            tr.freed_bytes = 0;
            tr.done = true;
        }
        self.trim_tail = null;
        self.cond.broadcast(io);
    }

    fn isClosingAndDrained(self: *RequestInbox) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.closing and self.reqs.items.len == 0 and self.trim_head == null;
    }

    fn popTrim(self: *RequestInbox) ?*TrimReq {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const tr = self.trim_head orelse return null;
        self.trim_head = tr.next;
        if (self.trim_head == null) self.trim_tail = null;
        tr.next = null;
        return tr;
    }

    fn finishTrim(self: *RequestInbox, tr: *TrimReq, freed: u64) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        tr.freed_bytes = freed;
        tr.done = true;
        self.cond.broadcast(io);
    }

    fn requestTrimBlocking(self: *RequestInbox, want_bytes: u64) u64 {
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

    fn complete(self: *RequestInbox, req: *Req, reason: qe.Reason, failure_verdict: qe.Verdict, host: qe.Host) void {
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

    fn status(self: *const RequestInbox, out: *qe.Status) void {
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

// ── Engine Runtime (`Threading.own_thread`) ──────────────────────────────────

const OpenHandshake = struct {
    model_dir: []const u8,
    config_json: []const u8,
    parsed: *const plugin_abi.Parsed,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    verdict: qe.Verdict = qe.Verdict.ok,
};

const Qwen4Engine = struct {
    allocator: Allocator,
    config: *cfg_mod.Config,
    parsed: plugin_abi.Parsed,
    sv: ?*serve.Served = null,
    host: qe.Host,
    caps: qe.Caps = .{},
    vocab_size: u32 = 0,
    context_window: u32 = default_context_window,
    max_concurrent: u32 = 1,
    prefill_chunk: u32 = default_prefill_chunk,
    draft_active: bool = false,
    ladder: ?SpecRounds.Ladder = null,
    suppress_mask_host: ?[]bool = null,
    suppress_mask_arr: mlx.mlx_array = .{ .ctx = null },

    eos_owned: []u32 = &.{},
    startup_buf: [256]u8 = @splat(0),
    startup_len: usize = 0,
    props_buf: [512]u8 = @splat(0),
    props_len: usize = 0,

    inbox: RequestInbox,
    memory_snap: AtomicTriple = .{},
    worker_tid: std.Thread.Id = undefined,
    worker: std.Thread = undefined,

    fn refreshMemorySnapshot(self: *Qwen4Engine) void {
        var active: usize = 0;
        var cache: usize = 0;
        var peak: usize = 0;
        _ = mlx.mlx_get_active_memory(&active);
        _ = mlx.mlx_get_cache_memory(&cache);
        _ = mlx.mlx_get_peak_memory(&peak);
        self.memory_snap.write(@intCast(active), @intCast(cache), @intCast(peak));
    }

    fn reportProgress(self: *const Qwen4Engine, what: qe.Progress, delta: i64) void {
        if (delta == 0) return;
        if (self.host.progress) |cb| cb(self.host.ctx, what, delta);
    }

    fn processPendingTrims(self: *Qwen4Engine) void {
        while (self.inbox.popTrim()) |tr| {
            var before_cache: usize = 0;
            _ = mlx.mlx_get_cache_memory(&before_cache);
            _ = mlx.mlx_clear_cache();
            var after_cache: usize = 0;
            _ = mlx.mlx_get_cache_memory(&after_cache);
            self.refreshMemorySnapshot();
            const freed: u64 = if (before_cache > after_cache) @intCast(before_cache - after_cache) else 0;
            self.inbox.finishTrim(tr, freed);
        }
    }

    fn workerEntry(self: *Qwen4Engine, hs: *OpenHandshake) void {
        self.worker_tid = std.Thread.getCurrentId();

        var dummy_dir: plugin_abi.PackDir = std.mem.zeroes(plugin_abi.PackDir);
        const load_ctx: plugin_abi.LoadCtx = .{
            .model_dir = plugin_abi.Str.of(hs.model_dir),
            .dir = &dummy_dir,
            .parsed = hs.parsed,
        };
        var lv: plugin_abi.Verdict = .ok;
        const mp = serve.load(&load_ctx, &lv);
        if (mp == null or !lv.isOk()) {
            const why = lv.why.slice();
            hs.mu.lockUncancelable(io);
            hs.verdict = if (why.len > 0)
                qe.Verdict.named(.failed, why)
            else
                qe.Verdict.refuse(.failed, "qwen4_hint8: serve.load failed");
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited();
            return;
        }

        const sv = serve.servedOf(mp.?);
        self.sv = sv;
        self.draft_active = serve.draftActive(mp.?);
        self.caps = .{
            .penalties = true,
            .logit_bias = true,
            .logprobs = true,
            .drafts = self.draft_active,
            .batches = false,
        };
        self.prefill_chunk = resolvePrefillChunk(self.context_window);

        // Build exact `mlx-serve` reserved-special + padding-row suppression mask once per load.
        if (buildSuppressMaskFromModelDir(self.allocator, hs.model_dir, hs.config_json, self.eos_owned, @intCast(self.vocab_size))) |host_mask| {
            self.suppress_mask_host = host_mask;
            const m_shape = [_]c_int{@intCast(host_mask.len)};
            const m_arr = mlx.mlx_array_new_data(host_mask.ptr, &m_shape, 1, .bool_);
            if (mlx.mlx_array_eval(m_arr) == 0) {
                self.suppress_mask_arr = m_arr;
            } else {
                _ = mlx.mlx_array_free(m_arr);
            }
        }
        // Run exact `mlx-serve` startup `[rounds]` ladder calibration (`warm_requests.zig:32`,
        // `sdk/spec/rounds.zig:215-269`) when drafts are active and context_window has room:
        // measures real machine copy/draft round costs AND pre-warms w_rows=1..16 Metal PSOs.
        if (self.draft_active and self.context_window >= 2048) {
            self.timeStartupLadder(sv);
        }
        self.refreshMemorySnapshot();

        const startup_msg = std.fmt.bufPrint(
            &self.startup_buf,
            "qwen4_hint8 zero-mlx quicksilver (ctx={d}, prefill_chunk={d}, drafts={s})",
            .{ self.context_window, self.prefill_chunk, if (self.draft_active) "on" else "off" },
        ) catch "qwen4_hint8 zero-mlx quicksilver";
        self.startup_len = startup_msg.len;

        const props_msg = std.fmt.bufPrint(
            &self.props_buf,
            "{{\"engine\":\"{s}\",\"version\":\"{s}\",\"model_type\":\"{s}\",\"vocab_size\":{d},\"context_window\":{d},\"prefill_chunk\":{d},\"drafts\":{s}}}",
            .{
                engine_name,
                engine_version,
                self.config.model_type,
                self.vocab_size,
                self.context_window,
                self.prefill_chunk,
                if (self.draft_active) "true" else "false",
            },
        ) catch "{}";
        self.props_len = props_msg.len;

        hs.mu.lockUncancelable(io);
        hs.verdict = qe.Verdict.ok;
        hs.done = true;
        hs.cond.broadcast(io);
        hs.mu.unlock(io);

        self.workerLoop(sv);

        if (self.suppress_mask_arr.ctx != null) {
            _ = mlx.mlx_array_free(self.suppress_mask_arr);
            self.suppress_mask_arr = .{ .ctx = null };
        }
        serve.unload(mp.?);
        self.sv = null;
        self.inbox.markWorkerExited();
    }

    fn workerLoop(self: *Qwen4Engine, sv: *serve.Served) void {
        const vocab: usize = @intCast(self.vocab_size);
        const logits_work = self.allocator.alloc(f32, vocab) catch return;
        defer self.allocator.free(logits_work);
        const raw_logits_work = self.allocator.alloc(f32, vocab) catch return;
        defer self.allocator.free(raw_logits_work);

        var scratch: sampler.SamplerScratch = .{};
        defer scratch.deinit(self.allocator);

        var verify_logits_flat: []f32 = &.{};
        defer if (verify_logits_flat.len > 0) self.allocator.free(verify_logits_flat);
        var draft_probs_flat: []f32 = &.{};
        defer if (draft_probs_flat.len > 0) self.allocator.free(draft_probs_flat);

        while (true) {
            self.processPendingTrims();

            const req = self.inbox.nextWaiting(true) orelse {
                if (self.inbox.isClosingAndDrained()) return;
                continue;
            };

            self.serveRequest(
                sv,
                req,
                logits_work,
                raw_logits_work,
                &verify_logits_flat,
                &draft_probs_flat,
                &scratch,
            );
        }
    }

    fn gpuArgmaxSuppressed(arr: mlx.mlx_array, suppress_mask: mlx.mlx_array, s: mlx.mlx_stream) !u32 {
        if (arr.ctx == null) return error.MissingLogits;
        var masked = arr;
        var masked_owned = false;
        defer if (masked_owned) {
            _ = mlx.mlx_array_free(masked);
        };
        if (suppress_mask.ctx != null) {
            const neg_inf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(arr), s);
            defer _ = mlx.mlx_array_free(neg_inf);
            var m_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(m_out);
            try mlx.check(mlx.mlx_where(&m_out, suppress_mask, neg_inf, arr, s));
            masked = m_out;
            masked_owned = true;
        }
        var idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_argmax_axis(&idx, masked, -1, false, s));
        var idx_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_i32);
        try mlx.check(mlx.mlx_astype(&idx_i32, idx, .int32, s));
        try mlx.check(mlx.mlx_array_eval(idx_i32));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, idx_i32));
        return @intCast(val);
    }

    /// Exact mirror of `mlx-serve` `warm_requests.zig:32` (`ROUNDS = .{ .len = 1280 }`) +
    /// `sdk/spec/rounds.zig:Timing` (`PLAIN_CELLS=2`, `copy(0..15)`, `draft(1..block)`, `REPS=4`).
    fn timeStartupLadder(self: *Qwen4Engine, sv: *serve.Served) void {
        const native_block: u32 = self.parsed.spec.native_block;
        const block: u32 = @min(native_block -| 1, SpecRounds.MAX_DRAFTS);
        if (block == 0) return;

        const slot_id: u32 = 0;
        defer sv.releaseSlot(slot_id);

        const nc = sv.nativeCacheFor(slot_id) catch return;
        nc.resetKeepCapacity();
        const slot = sv.slotFor(slot_id) catch return;
        const ms = sv.mtpSlotFor(slot_id) catch return;
        const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;

        const prompt_len: u32 = 1280;
        const synth = self.allocator.alloc(u32, prompt_len) catch return;
        defer self.allocator.free(synth);
        const mod_v: u32 = @max(1, @min(self.vocab_size, 1000));
        for (synth, 0..) |*t, i| t.* = 3 + @as(u32, @intCast(i % mod_v));

        sv.followZeroMlxCbDispatches(false);
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
        mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));

        // Phase 1A (1279 tokens) + Phase 1B (1 token) matching `mlx-serve`
        var slot_arr = [_]u32{slot_id};
        var pos_arr = [_]u32{0};
        var cache_arr = [_]plugin_abi.Handle{nc.handle()};
        {
            const f: plugin_abi.Forward = .{
                .mode = .prefill,
                .logits = .none,
                .rows = prompt_len - 1,
                .tokens = plugin_abi.Span(u32).of(synth[0 .. prompt_len - 1]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};
            model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch return;
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        }
        var cur_tok: u32 = synth[prompt_len - 1];
        var pos: u32 = prompt_len - 1;
        {
            pos_arr[0] = pos;
            const f: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(synth[prompt_len - 1 .. prompt_len]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};
            model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch return;
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }
            cur_tok = gpuArgmaxSuppressed(.{ .ctx = out.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch cur_tok;
            pos += 1;
        }

        var timing: SpecRounds.Timing = .{ .block = block };
        var garbage: [SpecRounds.MAX_DRAFTS]u32 = undefined;
        while (timing.next()) |r| {
            if (pos + SpecRounds.MAX_ROWS + 4 >= self.context_window) break;
            const t0 = nowNs();
            var tok_arr = [_]u32{cur_tok};
            pos_arr[0] = pos;
            if (r.kind == .plain) {
                const f: plugin_abi.Forward = .{
                    .mode = .decode,
                    .logits = .last_row,
                    .rows = 1,
                    .tokens = plugin_abi.Span(u32).of(&tok_arr),
                    .slots = plugin_abi.Span(u32).of(&slot_arr),
                    .positions = plugin_abi.Span(u32).of(&pos_arr),
                    .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                    .cache_ops = &native_cache_mod.ops,
                    .prefill = false,
                };
                var out: plugin_abi.ForwardOut = .{};
                model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch break;
                defer {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                }
                cur_tok = gpuArgmaxSuppressed(.{ .ctx = out.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch cur_tok;
                pos += 1;
            } else {
                const copy_slice: []const u32 = if (r.kind == .copy) blk_c: {
                    @memset(garbage[0..r.drafts], cur_tok);
                    break :blk_c garbage[0..r.drafts];
                } else &.{};
                const f: plugin_abi.Forward = .{
                    .mode = .decode,
                    .logits = .last_row,
                    .rows = 1,
                    .tokens = plugin_abi.Span(u32).of(&tok_arr),
                    .slots = plugin_abi.Span(u32).of(&slot_arr),
                    .positions = plugin_abi.Span(u32).of(&pos_arr),
                    .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                    .cache_ops = &native_cache_mod.ops,
                    .accept_cap = r.drafts,
                    .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                    .draft_ids = plugin_abi.Span(u32).of(copy_slice),
                    .settles_round = true,
                };
                var out: plugin_abi.ForwardOut = .{};
                sv.followZeroMlxCbDispatches(false);
                mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                mtp_mod.draftStep(&sv.loaded, mw_opt, slot, ms, &f, &out) catch break;
                serve.truncateNativeCacheToRoundPos(sv, slot_id, out.round.position);
                pos = @intCast(out.round.position);
                cur_tok = out.round.next_token;
            }
            const dt_ms: f32 = @as(f32, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
            timing.took(dt_ms);
        }

        if (timing.ladder()) |l| {
            self.ladder = l;
            var cb: [160]u8 = undefined;
            var db: [160]u8 = undefined;
            var cw = std.Io.Writer.fixed(&cb);
            for (l.copies, 0..) |x, i| cw.print("{s}{d:.1}", .{ if (i > 0) "/" else "", x }) catch break;
            var dw = std.Io.Writer.fixed(&db);
            for (l.drafts[0 .. l.block + 1], 0..) |x, i| dw.print("{s}{d:.1}", .{ if (i > 0) "/" else "", x }) catch break;
            log.info("[qwen4_hint8/rounds] plain step {d:.1} ms; copied {s}; drafted {s}\n", .{
                l.plain, cw.buffered(), dw.buffered(),
            });
        }
    }

    fn extractLogitsRow(arr: mlx.mlx_array, s: mlx.mlx_stream, dst: []f32) !void {
        if (arr.ctx == null) return error.MissingLogits;
        var f32_arr = mlx.mlx_array_new();
        var owns_f32 = false;
        defer if (owns_f32) {
            _ = mlx.mlx_array_free(f32_arr);
        };

        const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(arr) == .float32) arr else blk: {
            try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
            owns_f32 = true;
            break :blk f32_arr;
        };

        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, src_f32, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const n = mlx.mlx_array_size(contig);
        if (n < dst.len) return error.InvalidLogitsShape;
        const ptr = mlx.mlx_array_data_float32(contig) orelse return error.LogitsUnreadable;
        @memcpy(dst, ptr[0..dst.len]);
    }

    fn extractF32Matrix(arr: mlx.mlx_array, s: mlx.mlx_stream, allocator: Allocator, buf: *[]f32, expected_elems: usize) ![]f32 {
        if (arr.ctx == null) return error.MissingLogits;
        var f32_arr = mlx.mlx_array_new();
        var owns_f32 = false;
        defer if (owns_f32) {
            _ = mlx.mlx_array_free(f32_arr);
        };

        const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(arr) == .float32) arr else blk: {
            try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
            owns_f32 = true;
            break :blk f32_arr;
        };

        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, src_f32, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));

        const n = mlx.mlx_array_size(contig);
        if (n < expected_elems) return error.InvalidLogitsShape;
        if (buf.len < expected_elems) {
            if (buf.len > 0) allocator.free(buf.*);
            buf.* = try allocator.alloc(f32, expected_elems);
        }
        const ptr = mlx.mlx_array_data_float32(contig) orelse return error.LogitsUnreadable;
        @memcpy(buf.*[0..expected_elems], ptr[0..expected_elems]);
        return buf.*[0..expected_elems];
    }

    fn commitTokens(
        self: *Qwen4Engine,
        req: *Req,
        history: *sampler.TokenHistory,
        last_token: *u32,
        toks: []const u32,
        lps: []const qe.Logprob,
    ) !?qe.Reason {
        if (req.isCancelled()) return .cancelled;

        var n = toks.len;
        var hit_eos = false;
        for (toks, 0..) |t, i| {
            if (sampler.isEos(req.eos, t)) {
                n = i;
                hit_eos = true;
                break;
            }
        }

        const room: usize = req.max_tokens - req.emitted;
        if (n > room) {
            n = room;
            hit_eos = false;
        }

        var hit_loop = false;
        if (n > 0) {
            for (toks[0..n]) |t| {
                try history.record(self.allocator, t);
            }
            if (req.loop_cfg.enabled) {
                const det: sampler.RepetitionLoopDetector = .{ .cfg = req.loop_cfg };
                if (det.detect(history.sequence.items)) |m| {
                    req.finish_details = qe.Str.of("repetition_loop");
                    req.loop_trim_start = m.trim_start;
                    hit_loop = true;
                }
            }
        }

        var action: qe.Action = .go;
        if (n > 0) {
            const ev: qe.Event = .{
                .kind = .tokens,
                .tokens = qe.span(u32, toks[0..n]),
                .logprobs = if (req.logprobs > 0 and lps.len >= n) qe.span(qe.Logprob, lps[0..n]) else .{},
                .stats = &req.stats,
            };
            action = req.sink.event(req.sink.ctx, req.id, &ev);
            self.host.wake(self.host.ctx);
            req.emitted += @intCast(n);
            last_token.* = toks[n - 1];
        }

        if (hit_eos or hit_loop or action == .stop) return .stop;
        if (req.emitted >= req.max_tokens) return .length;
        return null;
    }

    fn serveRequest(
        self: *Qwen4Engine,
        sv: *serve.Served,
        req: *Req,
        logits_work: []f32,
        raw_logits_work: []f32,
        verify_logits_flat: *[]f32,
        draft_probs_flat: *[]f32,
        scratch: *sampler.SamplerScratch,
    ) void {
        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        const slot_id: u32 = 0;
        defer sv.releaseSlot(slot_id);

        const nc = sv.nativeCacheFor(slot_id) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };
        nc.resetKeepCapacity();

        const slot = sv.slotFor(slot_id) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };
        const has_mtp = self.draft_active;
        const mtp_slot: ?*mtp_mod.MtpSlotState = if (has_mtp)
            sv.mtpSlotFor(slot_id) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            }
        else
            null;

        const use_spec_req = self.draft_active and !req.no_drafts;
        req.stats.spec_mode = if (use_spec_req) qe.Str.of("speculative") else qe.Str.of("none");

        var history: sampler.TokenHistory = .{};
        defer history.deinit(self.allocator);
        var rng = sampler.Philox4x32.init(req.effectiveSeed());

        var top_buf_storage: [256]qe.Bias = undefined;
        const top_buf: []qe.Bias = if (req.logprobs > 0) top_buf_storage[0..@as(usize, req.logprobs)] else &.{};

        const prompt_len: u32 = @intCast(req.prompt.len);
        const chunk_size: u32 = @max(1, self.prefill_chunk);
        self.reportProgress(.prefill_todo, @intCast(prompt_len));
        var progress_done: u32 = 0;
        defer {
            if (progress_done > 0) self.reportProgress(.prefill_done, -@as(i64, @intCast(progress_done)));
            self.reportProgress(.prefill_todo, -@as(i64, @intCast(prompt_len)));
        }

        // ── Phase 1: Prefill via `model_mod.forward` (exact `mlx-serve` calling sequence) ──
        // Match `mlx-serve` `generate/init.zig` + `plugin/driver.zig`:
        //   1A. Prefill `prompt[0 .. prompt_len - 1]` with `.mode = .prefill`, `.logits = .none`.
        //   1B. Forward final prompt token `prompt[prompt_len - 1]` with `.mode = .decode`,
        //       `.logits = .last_row`, `.rows = 1`, `.prefill = true`, so row `N-1` takes the
        //       identical decode kernel path as `mlx-serve`.
        sv.followZeroMlxCbDispatches(false);
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
        mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));

        const prefix_len: u32 = prompt_len - 1;
        var pos: u32 = 0;
        while (pos < prefix_len) {
            if (req.isCancelled()) {
                self.inbox.complete(req, .cancelled, .{}, self.host);
                return;
            }
            const step_len: u32 = @min(chunk_size, prefix_len - pos);

            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f: plugin_abi.Forward = .{
                .mode = .prefill,
                .logits = .none,
                .rows = step_len,
                .tokens = plugin_abi.Span(u32).of(req.prompt[pos .. pos + step_len]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};

            model_mod.forward(&sv.loaded, slot, mtp_slot, &f, &out) catch |e| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }

            pos += step_len;
            progress_done += step_len;
            self.reportProgress(.prefill_done, @intCast(step_len));
        }

        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        const shaped = sampler.hasShaping(req.sampling);
        const is_greedy_unshaped = (req.sampling.temperature <= 0.0) and !shaped;
        const use_gpu_argmax_p1b = is_greedy_unshaped and req.logprobs == 0;

        // Phase 1B: final prompt token (`rows = 1`, `.mode = .decode`, `.logits = .last_row`, `.prefill = true`).
        var first_tok: u32 = 0;
        {
            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f_last: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(req.prompt[pos .. pos + 1]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out_last: plugin_abi.ForwardOut = .{};

            model_mod.forward(&sv.loaded, slot, mtp_slot, &f_last, &out_last) catch |e| {
                if (out_last.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.logits.ctx });
                if (out_last.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out_last.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.logits.ctx });
                if (out_last.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.hidden.ctx });
            }

            if (use_gpu_argmax_p1b) {
                first_tok = gpuArgmaxSuppressed(.{ .ctx = out_last.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            } else {
                extractLogitsRow(.{ .ctx = out_last.logits.ctx }, sv.loaded.s, logits_work) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            }

            pos += 1;
            progress_done += 1;
            self.refreshMemorySnapshot();
            self.reportProgress(.prefill_done, 1);
        }

        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        req.prefill_end_ns = nowNs();
        req.stats.prefill_ns = req.prefill_end_ns -| req.t0_ns;
        req.did_prefill = true;
        if (roundTraceEnabled()) {
            log.info("[qs_prefill] prompt={d} engine_prefill_ms={d:.2}\n", .{
                prompt_len, @as(f64, @floatFromInt(req.stats.prefill_ns)) / 1_000_000.0,
            });
        }

        const pre_ev: qe.Event = .{
            .kind = .prefilled,
            .cached = 0,
            .prompt_tokens = prompt_len,
            .stats = &req.stats,
        };
        const pre_act = req.sink.event(req.sink.ctx, req.id, &pre_ev);
        self.host.wake(self.host.ctx);
        if (pre_act == .stop) {
            self.inbox.complete(req, .stop, .{}, self.host);
            return;
        }
        if (req.max_tokens == 0) {
            self.inbox.complete(req, .length, .{}, self.host);
            return;
        }

        // Sample first token from final prompt token's logits (raw logits preserved for logprobs;
        // suppress_mask applied before sampling, matching `mlx-serve`).
        var last_token: u32 = 0;
        {
            var lp_arr: [1]qe.Logprob = undefined;
            const tok: u32 = if (use_gpu_argmax_p1b) first_tok else blk_s: {
                const has_mask = self.suppress_mask_host != null;
                const lp_src: []const f32 = if (req.logprobs > 0 and (shaped or has_mask)) blk: {
                    @memcpy(raw_logits_work, logits_work);
                    break :blk raw_logits_work;
                } else logits_work;
                applyHostSuppressMask(logits_work, self.suppress_mask_host);

                const drawn = sampler.sampleShaped(self.allocator, logits_work, req.sampling, &history, &rng, scratch) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
                if (req.logprobs > 0) {
                    lp_arr[0] = sampler.computeLogprob(lp_src, drawn, top_buf);
                }
                break :blk_s drawn;
            };
            const lps: []const qe.Logprob = if (req.logprobs > 0) &lp_arr else &.{};

            if (!use_spec_req) req.stats.rounds += 1;
            const maybe_reason = self.commitTokens(req, &history, &last_token, &.{tok}, lps) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            if (maybe_reason) |reason| {
                self.inbox.complete(req, reason, .{}, self.host);
                return;
            }
        }

        // ── Phase 2: Decode Loop (Speculative DFlash2/MTP with exact `mlx-serve` Copy/Round Policy or Plain Decode) ──
        const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
        const native_block: u32 = self.parsed.spec.native_block;
        const trace_rounds = roundTraceEnabled();

        var lookup_idx = MtpLookupIndex.init(self.allocator);
        defer lookup_idx.deinit();
        var round_ctl: ?SpecRounds.Controller = null;
        if (use_spec_req and mtp_slot != null and req.logprobs == 0) {
            lookup_idx.extend(req.prompt) catch {};
            if (self.ladder) |l| {
                round_ctl = .{
                    .ladder = l,
                    .acc = .{ .prior = if (is_greedy_unshaped) SpecRounds.Acceptance.GREEDY else SpecRounds.Acceptance.SAMPLED },
                };
            }
        }

        while (req.emitted < req.max_tokens) {
            if (req.isCancelled()) {
                self.inbox.complete(req, .cancelled, .{}, self.host);
                return;
            }
            if (pos >= self.context_window) {
                self.inbox.complete(req, .length, .{}, self.host);
                return;
            }

            const rem: u32 = @min(req.max_tokens - req.emitted, self.context_window - pos);
            if (rem == 0) {
                self.inbox.complete(req, .length, .{}, self.host);
                return;
            }

            if (use_spec_req and mtp_slot != null and req.logprobs == 0 and (is_greedy_unshaped or rem > 1)) {
                const ms = mtp_slot.?;
                // Exact mirror of `mlx-serve` `spec/dspark.zig:511` + `spec/verify.zig:77-81` (`capAcceptedForTokenBudget`):
                // `req.emitted` already includes `last_token`, so `rem == max_tokens - completion_tokens - 1 == budget`.
                const budget: u32 = resolveRoundBudget(rem);
                const block: u32 = resolveDraftAcceptCap(rem, native_block);

                // Exact mirror of `mlx-serve` `spec/dspark.zig:210-229` (`nativePlan`) + `517-522` (`ask.cap`/`ask.copy`):
                var plan_kind: SpecRounds.Timing.Kind = .draft;
                var plan_drafts: u32 = block;
                var plan_copy: []const u32 = &.{};
                var plan_suffix: u32 = 0;
                if (round_ctl) |*ctl| {
                    var cand_copy: []const u32 = &.{};
                    var cand_suffix: u32 = 0;
                    if (lookup_idx.matchBest(last_token, @min(SpecRounds.MAX_DRAFTS, budget))) |m| {
                        if (m.suffix >= MtpLookupIndex.STRONG_SUFFIX) {
                            cand_copy = m.draft;
                            cand_suffix = m.suffix;
                        }
                    }
                    const chosen = ctl.choose(block, cand_suffix, @intCast(cand_copy.len));
                    plan_kind = chosen.kind;
                    plan_drafts = chosen.drafts;
                    plan_suffix = cand_suffix;
                    plan_copy = if (chosen.kind == .copy) cand_copy[0..chosen.drafts] else &.{};
                }
                const accept_cap: u32 = if (plan_kind == .draft and is_greedy_unshaped) block else plan_drafts;

                var tok_arr = [_]u32{last_token};
                var slot_arr = [_]u32{slot_id};
                var pos_arr = [_]u32{pos};
                var cache_arr = [_]plugin_abi.Handle{nc.handle()};

                if (is_greedy_unshaped) {
                    // Exact `mlx-serve` greedy speculative round (`plugin/driver.zig:nativeRound` -> `mtp_mod.draftStep`):
                    const f: plugin_abi.Forward = .{
                        .mode = .decode,
                        .logits = .last_row,
                        .rows = 1,
                        .tokens = plugin_abi.Span(u32).of(&tok_arr),
                        .slots = plugin_abi.Span(u32).of(&slot_arr),
                        .positions = plugin_abi.Span(u32).of(&pos_arr),
                        .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                        .cache_ops = &native_cache_mod.ops,
                        .accept_cap = accept_cap,
                        .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                        .stop_ids = plugin_abi.Span(u32).of(req.eos),
                        .draft_ids = plugin_abi.Span(u32).of(plan_copy),
                        .settles_round = true,
                    };
                    var out: plugin_abi.ForwardOut = .{};

                    sv.followZeroMlxCbDispatches(false);
                    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                    mtp_mod.draftStep(&sv.loaded, mw_opt, slot, ms, &f, &out) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (trace_rounds) {
                        log.info("[round_trace] p0={d} copy={d} cap={d} rows={d} acc={d} next={d}\n", .{
                            pos, plan_copy.len, accept_cap, out.round.rows, out.round.accepted, out.round.next_token,
                        });
                    }
                    serve.truncateNativeCacheToRoundPos(sv, slot_id, out.round.position);
                    self.refreshMemorySnapshot();

                    pos = @intCast(out.round.position);
                    const acc: usize = @intCast(out.round.accepted);
                    const verified_n: u32 = out.round.rows -| 1;
                    req.stats.rounds += 1;
                    req.stats.drafted += @intCast(verified_n);
                    req.stats.accepted += acc;

                    // Mirror `mlx-serve` `spec/dspark.zig:232-242` (`noteNative`) + `commitDsparkRound` lookup update:
                    if (round_ctl) |*ctl| {
                        switch (plan_kind) {
                            .copy => ctl.copy.observe(plan_suffix, verified_n, out.round.accepted),
                            .draft => ctl.acc.observe(@max(verified_n, 1), out.round.accepted),
                            .plain => ctl.acc.idle(),
                        }
                    }
                    lookup_idx.extend(out.round.tokens[0 .. 1 + acc]) catch {};

                    // Newly generated tokens: `out.round.tokens[1 .. 1 + acc]` then `out.round.next_token`.
                    var emit_buf: [plugin_abi.max_round_tokens]u32 = undefined;
                    for (0..acc) |i| emit_buf[i] = out.round.tokens[1 + i];
                    emit_buf[acc] = out.round.next_token;

                    const maybe_reason = self.commitTokens(req, &history, &last_token, emit_buf[0 .. acc + 1], &.{}) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (maybe_reason) |reason| {
                        self.inbox.complete(req, reason, .{}, self.host);
                        return;
                    }
                    continue;
                } else {
                    // Exact `mlx-serve` sampled / shaped speculative round (`draftVerify` -> reject-sample -> `draftFinish`).
                    const f: plugin_abi.Forward = .{
                        .mode = .decode,
                        .logits = .all_rows,
                        .rows = 1,
                        .tokens = plugin_abi.Span(u32).of(&tok_arr),
                        .slots = plugin_abi.Span(u32).of(&slot_arr),
                        .positions = plugin_abi.Span(u32).of(&pos_arr),
                        .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                        .cache_ops = &native_cache_mod.ops,
                        .accept_cap = accept_cap,
                        .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                        .stop_ids = plugin_abi.Span(u32).of(req.eos),
                        .draft_ids = plugin_abi.Span(u32).of(plan_copy),
                        .draft_temperature = if (plan_kind == .draft and req.sampling.temperature > 0.0) req.sampling.temperature else 0.0,
                        .draft_seed = rng.nextU64(),
                        .settles_round = true,
                    };
                    var out: plugin_abi.ForwardOut = .{};

                    sv.followZeroMlxCbDispatches(false);
                    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                    mtp_mod.draftVerify(&sv.loaded, mw_opt, slot, ms, &f, &out) catch |e| {
                        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    defer {
                        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                    }

                    const n_rows: usize = @intCast(out.round.n);
                    const k_draft: usize = if (n_rows > 0) n_rows - 1 else 0;
                    const vocab: usize = @intCast(self.vocab_size);
                    const logits_flat = extractF32Matrix(.{ .ctx = out.logits.ctx }, sv.loaded.s, self.allocator, verify_logits_flat, n_rows * vocab) catch |e| {
                        ms.clearOpenVerify();
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };

                    var row_slices: [plugin_abi.max_round_tokens][]f32 = undefined;
                    for (0..n_rows) |ri| {
                        row_slices[ri] = logits_flat[ri * vocab .. (ri + 1) * vocab];
                        applyHostSuppressMask(row_slices[ri], self.suppress_mask_host);
                    }

                    var dp_row_slices: [plugin_abi.max_round_tokens][]const f32 = undefined;
                    const dp_rows_opt: ?[]const []const f32 = if (out.draft_probs.ctx != null and k_draft > 0) blk_dp: {
                        const dp_flat = extractF32Matrix(.{ .ctx = out.draft_probs.ctx }, sv.loaded.s, self.allocator, draft_probs_flat, k_draft * vocab) catch |e| {
                            ms.clearOpenVerify();
                            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                            return;
                        };
                        for (0..k_draft) |di| {
                            dp_row_slices[di] = dp_flat[di * vocab .. (di + 1) * vocab];
                        }
                        break :blk_dp dp_row_slices[0..k_draft];
                    } else null;

                    var emit_buf: [plugin_abi.max_round_tokens]u32 = undefined;
                    const outcome = sampler.verifySpeculative(
                        self.allocator,
                        out.round.tokens[1 .. 1 + k_draft],
                        dp_rows_opt,
                        row_slices[0..n_rows],
                        req.sampling,
                        &history,
                        &rng,
                        scratch,
                        &emit_buf,
                    ) catch |e| {
                        ms.clearOpenVerify();
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };

                    // Do not commit past a stop token so KV/SSM stays consistent.
                    var commit_acc: usize = outcome.accepted;
                    for (0..outcome.accepted) |i| {
                        if (sampler.isEos(req.eos, emit_buf[i])) {
                            commit_acc = i;
                            break;
                        }
                    }

                    var fin_out: plugin_abi.ForwardOut = .{};
                    mtp_mod.draftFinish(&sv.loaded, mw_opt, slot, ms, @intCast(commit_acc), &fin_out) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    serve.truncateNativeCacheToRoundPos(sv, slot_id, fin_out.round.position);
                    self.refreshMemorySnapshot();

                    pos = @intCast(fin_out.round.position);
                    req.stats.rounds += 1;
                    req.stats.drafted += k_draft;
                    req.stats.accepted += commit_acc;
                    if (round_ctl) |*ctl| {
                        switch (plan_kind) {
                            .copy => ctl.copy.observe(plan_suffix, @intCast(k_draft), @intCast(outcome.accepted)),
                            .draft => ctl.acc.observe(@max(@as(u32, @intCast(k_draft)), 1), @intCast(outcome.accepted)),
                            .plain => ctl.acc.idle(),
                        }
                    }
                    lookup_idx.extend(out.round.tokens[0 .. 1 + commit_acc]) catch {};

                    const emit_n = @min(outcome.emitted, commit_acc + 1);
                    const maybe_reason = self.commitTokens(req, &history, &last_token, emit_buf[0..emit_n], &.{}) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (maybe_reason) |reason| {
                        self.inbox.complete(req, reason, .{}, self.host);
                        return;
                    }
                    continue;
                }
            }

            // Plain 1-token decode via `model_mod.forward`.
            var tok_arr = [_]u32{last_token};
            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(&tok_arr),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = false,
            };
            var out: plugin_abi.ForwardOut = .{};

            sv.followZeroMlxCbDispatches(false);
            mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
            mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
            model_mod.forward(&sv.loaded, slot, mtp_slot, &f, &out) catch |e| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }

            extractLogitsRow(.{ .ctx = out.logits.ctx }, sv.loaded.s, logits_work) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            self.refreshMemorySnapshot();

            pos += 1;
            req.stats.rounds += 1;

            const has_mask = self.suppress_mask_host != null;
            const lp_src: []const f32 = if (req.logprobs > 0 and (shaped or has_mask)) blk: {
                @memcpy(raw_logits_work, logits_work);
                break :blk raw_logits_work;
            } else logits_work;
            applyHostSuppressMask(logits_work, self.suppress_mask_host);

            const tok = sampler.sampleShaped(self.allocator, logits_work, req.sampling, &history, &rng, scratch) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            var lp_arr: [1]qe.Logprob = undefined;
            const lps: []const qe.Logprob = if (req.logprobs > 0) blk: {
                lp_arr[0] = sampler.computeLogprob(lp_src, tok, top_buf);
                break :blk &lp_arr;
            } else &.{};

            const maybe_reason = self.commitTokens(req, &history, &last_token, &.{tok}, lps) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            if (maybe_reason) |reason| {
                self.inbox.complete(req, reason, .{}, self.host);
                return;
            }
        }

        self.inbox.complete(req, .length, .{}, self.host);
    }

    fn close(self: *Qwen4Engine) void {
        self.inbox.markClosing();
        self.worker.join();
        self.inbox.deinit();
        if (self.suppress_mask_host) |m| self.allocator.free(m);
        if (self.eos_owned.len > 0) self.allocator.free(self.eos_owned);
        self.allocator.destroy(self.config);
        self.allocator.destroy(self);
    }

    fn submit(self: *Qwen4Engine, id: u64, r: *const qe.Request, sink: qe.Sink) qe.Verdict {
        return self.inbox.submit(self.caps, self.context_window, id, r, sink);
    }

    fn cancel(self: *Qwen4Engine, id: u64) void {
        self.inbox.cancel(id);
    }

    fn status(self: *const Qwen4Engine, out: *qe.Status) void {
        self.inbox.status(out);
    }

    fn memory(self: *const Qwen4Engine, out: *qe.Memory) void {
        const snap = self.memory_snap.read();
        out.* = .{
            .active = snap[0],
            .cache = snap[1],
            .peak = snap[2],
        };
    }

    fn reportJson(self: *const Qwen4Engine, what: qe.Report, out: *qe.Str) void {
        out.* = switch (what) {
            .props => qe.Str.of(self.props_buf[0..self.props_len]),
            .metrics => qe.Str.of("{}"),
        };
    }

    fn trim(self: *Qwen4Engine, want_bytes: u64) u64 {
        if (std.Thread.getCurrentId() == self.worker_tid) return 0;
        return self.inbox.requestTrimBlocking(want_bytes);
    }
};

// ── C-ABI Entry Points ───────────────────────────────────────────────────────

fn castEngine(e: *anyopaque) *Qwen4Engine {
    return @ptrCast(@alignCast(e));
}

fn cProbe(model_dir: qe.Str, config_json: qe.Str, out: *qe.Verdict) callconv(.c) bool {
    const resolved = resolveConfigJson(gpa, qe.items(u8, model_dir), qe.items(u8, config_json)) catch {
        out.* = qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
        return false;
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        out.* = switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.unsupported, "qwen4_hint8: " ++ @errorName(x)),
        };
        return false;
    };
    out.* = qe.Verdict.ok;
    return true;
}

fn estimateResidentBytes(model_dir: []const u8, c: *const cfg_mod.Config) u64 {
    const shards = sumSafetensorsBytes(model_dir);
    const rows: u64 = if (ple_table.NgramHash.init(c.vocab_size, c.ngram_size, c.heads_per_ngram, c.ngram_vocab_base, c.ngram_vocab_divisor, c.ngram_seed, 0, c.ngram_eos)) |h| h.total_rows else |_| 0;
    const external = c.ple_ngram_table.present or std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE") != null;
    return ple_table.residentPackBytes(shards, c.ple_ngram_format, rows, external);
}

/// Lower-bound memory needed to open `c` at `context_window` tokens (pack + PLE table + SSM + full-attn KV).
fn estimateOpenBudgetBytes(model_dir: []const u8, c: *const cfg_mod.Config, context_window: u32) u64 {
    const pack_bytes = estimateResidentBytes(model_dir, c);
    const rows: u64 = if (ple_table.NgramHash.init(c.vocab_size, c.ngram_size, c.heads_per_ngram, c.ngram_vocab_base, c.ngram_vocab_divisor, c.ngram_seed, 0, c.ngram_eos)) |h| h.total_rows else |_| 0;
    const ple_min_bytes = ple_table.residentPackBytes(0, c.ple_ngram_format, rows, true);
    const ssm_bytes = c.ssmCheckpointBytes();
    const full_layers: u64 = c.attnCacheLayerCount();
    const kv_bytes: u64 = full_layers *| @as(u64, c.num_key_value_heads) *| @as(u64, c.head_dim) *| 4 *| @as(u64, context_window);
    return @max(pack_bytes, ple_min_bytes) +| ssm_bytes +| kv_bytes;
}

const engine_max_concurrent: u32 = 1;

fn validateContextWindow(requested: u32, max_pos: u32, out_ctx: *u32) qe.Verdict {
    if (requested > 0) {
        if (requested > max_pos) {
            return qe.Verdict.refuse(.too_large, "qs_engine_v1: Open.context exceeds model max_position_embeddings");
        }
        out_ctx.* = requested;
    } else {
        out_ctx.* = @min(default_context_window, max_pos);
    }
    return qe.Verdict.ok;
}

fn validateMaxConcurrent(requested: u32, out_conc: *u32) qe.Verdict {
    if (requested == 0) {
        out_conc.* = engine_max_concurrent;
        return qe.Verdict.ok;
    }
    if (requested > engine_max_concurrent) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.max_concurrent exceeds engine limit (1)");
    }
    out_conc.* = requested;
    return qe.Verdict.ok;
}

fn cLoadBytes(o: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) return jv;

    const model_dir = qe.items(u8, o.model_dir);
    const resolved = resolveConfigJson(gpa, model_dir, qe.items(u8, o.config_json)) catch {
        return qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        return switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
    };

    bytes.* = estimateResidentBytes(model_dir, &c);
    return qe.Verdict.ok;
}

fn cContextFor(o: *const qe.Open, out: *u32) callconv(.c) qe.Verdict {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) return jv;

    const resolved = resolveConfigJson(gpa, qe.items(u8, o.model_dir), qe.items(u8, o.config_json)) catch {
        return qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        return switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
    };
    return validateContextWindow(o.context, c.max_position_embeddings, out);
}

fn cOpen(o: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) {
        out.* = jv;
        return null;
    }
    const model_dir = qe.items(u8, o.model_dir);
    if (model_dir.len == 0) {
        out.* = qe.Verdict.refuse(.unsupported, "qwen4_hint8: Open.model_dir is empty");
        return null;
    }

    const resolved = resolveConfigJson(gpa, model_dir, qe.items(u8, o.config_json)) catch {
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: failed to read config.json");
        return null;
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    const c = gpa.create(cfg_mod.Config) catch {
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    c.* = .{};
    cfg_mod.parseInto(c, null, resolved.text, false) catch |e| {
        gpa.destroy(c);
        out.* = switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            error.OutOfMemory => qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
        return null;
    };

    var context_window: u32 = 0;
    const cv = validateContextWindow(o.context, c.max_position_embeddings, &context_window);
    if (!cv.isOk()) {
        gpa.destroy(c);
        out.* = cv;
        return null;
    }

    var active_max_concurrent: u32 = 0;
    const mcv = validateMaxConcurrent(o.max_concurrent, &active_max_concurrent);
    if (!mcv.isOk()) {
        gpa.destroy(c);
        out.* = mcv;
        return null;
    }

    if (o.memory_budget > 0) {
        const needed_bytes = estimateOpenBudgetBytes(model_dir, c, context_window);
        if (needed_bytes > o.memory_budget) {
            gpa.destroy(c);
            out.* = qe.Verdict.refuse(.too_large, "qs_engine_v1: model resident bytes exceed Open.memory_budget");
            return null;
        }
    }

    // Load exact pack defaults before `cfg_mod.facts(c)` (identical to `config.parse`).
    env_file.loadDefaultsForPack(c.hint8.is_hint4l_experts);
    c.ssm_state_f32 = cfg_mod.gdnStateF32Enabled();
    const parsed = cfg_mod.facts(c);

    var eos_list: std.ArrayListUnmanaged(u32) = .empty;
    defer eos_list.deinit(gpa);
    for (0..c.num_eos_tokens) |i| {
        eos_list.append(gpa, c.eos_token_ids[i]) catch {
            gpa.destroy(c);
            out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
            return null;
        };
    }
    parseGenerationEos(gpa, model_dir, &eos_list);
    const eos_owned = eos_list.toOwnedSlice(gpa) catch {
        gpa.destroy(c);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };

    const rt = gpa.create(Qwen4Engine) catch {
        gpa.free(eos_owned);
        gpa.destroy(c);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    rt.* = .{
        .allocator = gpa,
        .config = c,
        .parsed = parsed,
        .host = o.host.*,
        .vocab_size = c.vocab_size,
        .context_window = context_window,
        .max_concurrent = active_max_concurrent,
        .eos_owned = eos_owned,
        .inbox = .{ .allocator = gpa },
    };

    var hs: OpenHandshake = .{
        .model_dir = model_dir,
        .config_json = resolved.text,
        .parsed = &rt.parsed,
    };
    rt.worker = std.Thread.spawn(.{}, Qwen4Engine.workerEntry, .{ rt, &hs }) catch {
        rt.inbox.deinit();
        if (rt.suppress_mask_host) |m| gpa.free(m);
        gpa.free(rt.eos_owned);
        gpa.destroy(rt.config);
        gpa.destroy(rt);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: failed to spawn worker thread");
        return null;
    };

    hs.mu.lockUncancelable(io);
    while (!hs.done) {
        hs.cond.waitUncancelable(io, &hs.mu);
    }
    const open_verdict = hs.verdict;
    hs.mu.unlock(io);

    if (!open_verdict.isOk()) {
        rt.worker.join();
        rt.inbox.deinit();
        if (rt.suppress_mask_host) |m| gpa.free(m);
        gpa.free(rt.eos_owned);
        gpa.destroy(rt.config);
        gpa.destroy(rt);
        out.* = open_verdict;
        return null;
    }

    info.* = .{
        .size = @sizeOf(qe.Info),
        .name = qe.Str.of(engine_name),
        .version = qe.Str.of(engine_version),
        .caps = rt.caps,
        .threading = .own_thread,
        .context_window = rt.context_window,
        .max_concurrent = rt.max_concurrent,
        .embedding_dims = c.hidden_size,
        .eos = qe.span(u32, rt.eos_owned),
        .startup = qe.Str.of(rt.startup_buf[0..rt.startup_len]),
        .vocab_size = c.vocab_size,
    };
    out.* = qe.Verdict.ok;
    return @ptrCast(rt);
}

fn cClose(e: *anyopaque) callconv(.c) void {
    castEngine(e).close();
}

fn cSubmit(e: *anyopaque, id: u64, r: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
    return castEngine(e).submit(id, r, sink);
}

fn cCancel(e: *anyopaque, id: u64) callconv(.c) void {
    castEngine(e).cancel(id);
}

fn cStatus(e: *anyopaque, out: *qe.Status) callconv(.c) void {
    castEngine(e).status(out);
}

fn cMemory(e: *anyopaque, out: *qe.Memory) callconv(.c) void {
    castEngine(e).memory(out);
}

fn cReportJson(e: *anyopaque, what: qe.Report, out: *qe.Str) callconv(.c) void {
    castEngine(e).reportJson(what, out);
}

fn cTrim(e: *anyopaque, want_bytes: u64) callconv(.c) u64 {
    return castEngine(e).trim(want_bytes);
}

pub fn makeEngineTable() qe.Engine {
    return .{
        .size = @sizeOf(qe.Engine),
        .version = qe.version,
        .probe = cProbe,
        .load_bytes = cLoadBytes,
        .open = cOpen,
        .close = cClose,
        .submit = cSubmit,
        .cancel = cCancel,
        .step = null, // own_thread engine
        .status = cStatus,
        .memory = cMemory,
        .report_json = cReportJson,
        .trim = cTrim,
        .media_rows = null,
        .embed = null,
        .decide = null,
        .tokenize = null,
        .token_bytes = null,
        .chat_template = null,
        .render = null,
        .admission = null,
        .context_for = cContextFor,
    };
}

/// Primary Quicksilver engine ABI symbol (`qsrv` looks up `qs_engine_v1` first).
pub export const qs_engine_v1: qe.Engine = makeEngineTable();
/// `mlx-serve` engine ABI alias (bit-for-bit identical dispatch table).
pub export const mlx_serve_engine_v1: qe.Engine = makeEngineTable();

comptime {
    if (!kit.zero_mlx_only) {
        @compileError("qs_engine_v1.zig must be compiled with zero_mlx_only=true and -Dquicksilver=true");
    }
    // Reference log to prevent unused warning while keeping kit.log usable.
    _ = log;
}

test "suppress mask: reservedOutputIds, padding rows, and host logit masking match mlx-serve" {
    const testing = std.testing;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|im_end|>" },
        .{ .id = 11, .content = "<|im_start|>" },
        .{ .id = 12, .content = "<|fim_hole|>" },
        .{ .id = 13, .content = "<|constrain|>" },
        .{ .id = 14, .content = "<|image_pad|>" },
    };
    const tpl = "<|im_start|>user\n<|image_pad|><|im_end|>";
    const eos = [_]u32{10};
    const placeholders = [_]u32{ 14, 0, 0 };
    const ids = try reservedOutputIds(testing.allocator, &flagged, tpl, &eos, &placeholders);
    defer testing.allocator.free(ids);
    try testing.expectEqual(@as(usize, 2), ids.len);
    try testing.expect(std.mem.indexOfScalar(u32, ids, 12) != null); // <|fim_hole|>
    try testing.expect(std.mem.indexOfScalar(u32, ids, 14) != null); // media placeholder

    var mask: [20]bool = undefined;
    fillSuppressMask(&mask, ids, 17);
    try testing.expect(!mask[10]); // EOS exempt
    try testing.expect(!mask[11]); // template-emitted exempt
    try testing.expect(mask[12]); // reserved special masked
    try testing.expect(!mask[13]); // <|constrain|> output-only exempt
    try testing.expect(mask[14]); // media placeholder masked
    try testing.expect(!mask[16]); // last defined token
    try testing.expect(mask[17]); // padding row
    try testing.expect(mask[18]); // padding row
    try testing.expect(mask[19]); // padding row

    var logits: [20]f32 = @splat(0.0);
    logits[12] = 99.0; // masked special
    logits[19] = 100.0; // masked padding row
    logits[5] = 10.0; // highest valid token
    applyHostSuppressMask(&logits, &mask);
    try testing.expect(std.math.isNegativeInf(logits[12]));
    try testing.expect(std.math.isNegativeInf(logits[19]));
    try testing.expectEqual(@as(u32, 5), sampler.argmaxDeterministic(&logits));
}

test "resolveRoundBudget & resolveDraftAcceptCap match mlx-serve capAcceptedForTokenBudget" {
    const testing = std.testing;
    // When req.emitted == completion_tokens + 1 (anchor already emitted):
    // rem = max_tokens - req.emitted == (max_tokens - completion_tokens) - 1 == mlx-serve budget!
    try testing.expectEqual(@as(u32, 0), resolveRoundBudget(0));
    try testing.expectEqual(@as(u32, 1), resolveRoundBudget(1)); // rem=1 (completion=max-2) -> budget=1 (2 verify rows)
    try testing.expectEqual(@as(u32, 2), resolveRoundBudget(2)); // rem=2 (completion=max-3) -> budget=2 (3 verify rows)
    try testing.expectEqual(@as(u32, 15), resolveRoundBudget(255));
    try testing.expectEqual(@as(u32, 1), resolveDraftAcceptCap(1, 12));
    try testing.expectEqual(@as(u32, 2), resolveDraftAcceptCap(2, 12));
    try testing.expectEqual(@as(u32, 4), resolveDraftAcceptCap(4, 12));
    try testing.expectEqual(@as(u32, 11), resolveDraftAcceptCap(255, 12));
}

test "MtpLookupIndex & SpecRounds match mlx-serve copy-round selection" {
    const testing = std.testing;
    var ix = MtpLookupIndex.init(testing.allocator);
    defer ix.deinit();
    // 16-token repeated span followed by continuation [500, 501, 502, 503, 504]
    var span: [16]u32 = undefined;
    for (&span, 0..) |*x, i| x.* = @intCast(100 + i);
    try ix.extend(&span);
    try ix.extend(&.{ 500, 501, 502, 503, 504, 999 });
    try ix.extend(span[0..15]); // last 15 tokens match; anchor t1 = span[15] completes 16-token suffix!
    const m = ix.matchBest(span[15], 15) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, 16), m.suffix);
    try testing.expectEqualSlices(u32, &.{ 500, 501, 502, 503, 504 }, m.draft[0..5]);

    // Real m512-1 ladder from mlx-serve run4_A_p14: strong copy (suffix>=16, len=15) wins over drafted block
    const ladder: SpecRounds.Ladder = .{
        .plain = 9.1,
        .copies = .{ 8.5, 9.6, 10.9, 11.3, 12.3, 13.1, 14.2, 14.7, 16.6, 17.6, 18.6, 19.3, 19.1, 19.0, 19.0, 19.1 },
        .drafts = .{ 8.5, 10.8, 12.0, 12.9, 13.0, 13.0, 12.8, 12.9, 12.8, 12.8, 12.9, 12.9, 0, 0, 0, 0 },
        .block = 11,
    };
    var ctl: SpecRounds.Controller = .{ .ladder = ladder, .acc = .{ .prior = SpecRounds.Acceptance.GREEDY } };
    // Simulate typical p14 acceptance (~0.77 overall) so strong copy (0.90 prior) beats drafted block
    for (0..10) |_| ctl.acc.observe(4, 2);
    const chosen = ctl.choose(11, 16, 15);
    try testing.expectEqual(SpecRounds.Timing.Kind.copy, chosen.kind);
    try testing.expect(chosen.drafts >= 11);
}
