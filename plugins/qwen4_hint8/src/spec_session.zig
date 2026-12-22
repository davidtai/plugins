//! Single-owner speculative round scheduler (`RoundSession`) for `qs_engine_v1`.
//!
//! Pure Zig (0 MLX, 0 C). Imports:
//! - `spec_rounds` directly from the mlx-serve plugin kit (`src/sdk/spec/rounds.zig`)
//! - `mtp_lookup` directly from `ddalcu/mlx-serve` via `qpk`'s external package adapter
//!   (`.quickpack/libs/mlx_serve_spec/src/engines/mlx/spec/mtp_lookup.zig`, locked in `quickpack.lock`)
//!
//! Single invariant:
//! - `completion_tokens` tracks tokens COMMITTED before the pending `anchor` (identical to `mlx-serve`).
//! - `streamed` tracks tokens already delivered to the `qsrv` sink (`streamed == completion_tokens + 1`
//!   on every active decode round after `t1` is emitted).
//! - Every round decision (`budget`, `staysPlain`, `planRound`, `accept_cap`, `round_ms`, `lookup`,
//!   `policy`) derives strictly from `RoundSession` state.

const std = @import("std");
const kit = @import("mlx_serve");
pub const rounds = kit.spec.rounds;
pub const mtp_lookup = @import("mtp_lookup");

pub const MAX_ROWS: u32 = rounds.MAX_ROWS;
pub const MAX_DRAFTS: u32 = rounds.MAX_DRAFTS;
pub const MAX_ROUND_TOKENS: u32 = @intCast(kit.abi.plugin.max_round_tokens);
pub const STRONG_SUFFIX: u32 = mtp_lookup.STRONG_SUFFIX;

/// Exact mirror of `mlx-serve` `spec/dspark.zig:49-65` (`DsparkArm` + `dsparkArmFor`).
pub const DsparkArm = enum { off, greedy, stochastic };

pub fn dsparkArmFor(temperature: f32, top_k: u32, penalized: bool, logprobs_n: u32) DsparkArm {
    if (penalized or logprobs_n != 0) return .off;
    if (temperature < 0.01 or top_k == 1) return .greedy;
    return .stochastic;
}

/// Exact mirror of `mlx-serve` `spec/verify.zig:77-81` (`capAcceptedForTokenBudget`).
pub fn capAcceptedForTokenBudget(accepted_cap: u32, completion_tokens: u32, max_tokens: u32) u32 {
    const room_after_t1 = max_tokens -| completion_tokens -| 1;
    return @min(accepted_cap, room_after_t1);
}

/// Exact mirror of `mlx-serve` `spec/dspark.zig:203-205` (`nativeBlock`).
pub fn nativeBlock(raw_native_block: u32) u32 {
    return @min(raw_native_block -| 1, rounds.MAX_DRAFTS);
}

/// Exact 3-state host policy union (`generate_init.zig:1115`, `dspark.zig:155,212,219`):
/// - `unconditional_draft`: `every_round == true` (draft every round even when `ladder == null`, empty `round_ms`).
/// - `controlled`: `!every_round and ladder != null` (full `rounds.Controller` copy/draft/plain pricing).
/// - `plain_only`: `!every_round and ladder == null` (`staysPlain() == true`, `planRound() == .plain`).
pub const Policy = union(enum) {
    unconditional_draft,
    controlled: rounds.Controller,
    plain_only,
};

pub const Plan = struct {
    kind: rounds.Timing.Kind = .plain,
    drafts: u32 = 0,
    accept_cap: u32 = 0,
    copy: []const u32 = &.{},
    suffix: u32 = 0,
    round_ms: []const f32 = &.{},
};

pub const SinkCommitPlan = struct {
    emit_len: usize,
    hit_eos: bool,
    reaches_max_tokens: bool,
};

pub const InitOptions = struct {
    arm: DsparkArm,
    raw_native_block: u32,
    every_round: bool = false,
    ladder: ?rounds.Ladder = null,
    max_tokens: u32,
    context_window: u32,
    prompt: []const u32,
    /// When true, `init` records `pos = prompt.len` without indexing `prompt` into `lookup` yet;
    /// caller MUST call `indexPrompt(prompt)` right after emitting `t1` (off the TTFT critical path).
    defer_prompt_index: bool = false,
};

pub const RoundSession = struct {
    arm: DsparkArm,
    native_block: u32,
    max_tokens: u32,
    context_window: u32,
    pos: u32,
    completion_tokens: u32 = 0,
    streamed: u32 = 0,
    anchor: u32 = 0,
    lookup: mtp_lookup.Index,
    policy: Policy,

    pub fn init(allocator: std.mem.Allocator, opts: InitOptions) !RoundSession {
        var lookup = mtp_lookup.Index.init(allocator);
        errdefer lookup.deinit();
        if (!opts.defer_prompt_index and opts.arm != .off and opts.prompt.len > 0) {
            try lookup.extend(opts.prompt);
        }
        const policy: Policy = if (opts.every_round)
            .unconditional_draft
        else if (opts.ladder) |l|
            .{ .controlled = .{
                .ladder = l,
                .acc = .{ .prior = if (opts.arm == .greedy) rounds.Acceptance.GREEDY else rounds.Acceptance.SAMPLED },
            } }
        else
            .plain_only;

        return .{
            .arm = opts.arm,
            .native_block = nativeBlock(opts.raw_native_block),
            .max_tokens = opts.max_tokens,
            .context_window = opts.context_window,
            .pos = @intCast(opts.prompt.len),
            .lookup = lookup,
            .policy = policy,
        };
    }

    pub fn deinit(self: *RoundSession) void {
        self.lookup.deinit();
    }

    pub fn indexPrompt(self: *RoundSession, prompt: []const u32) !void {
        if (self.arm != .off and prompt.len > 0) {
            try self.lookup.extend(prompt);
        }
    }

    /// True while another decode step can legally emit tokens within `[0, max_tokens)` and `[0, context_window)`.
    pub fn hasRemainingDecode(self: *const RoundSession) bool {
        return self.streamed < self.max_tokens and self.pos < self.context_window;
    }

    /// Maximum speculative draft count for the next round, honoring BOTH `max_tokens` (via verbatim
    /// `capAcceptedForTokenBudget`) AND `context_window` row count (`pos + 1 + drafts <= context_window`).
    pub fn roundBudget(self: *const RoundSession) u32 {
        const tok_budget = @min(
            capAcceptedForTokenBudget(std.math.maxInt(u32), self.completion_tokens, self.max_tokens),
            MAX_ROUND_TOKENS - 1,
        );
        const ctx_draft_cap = self.context_window -| self.pos -| 1;
        return @min(tok_budget, ctx_draft_cap);
    }

    /// Exact mirror of `mlx-serve` `spec/dspark.zig:151-160` (`staysPlain` + `copyAhead`):
    /// Runs BEFORE `planRound` using committed-only `lookup.tailAgreement() >= STRONG_SUFFIX`
    /// and uncapped `ctl.drafted(self.native_block).rows == 1`.
    pub fn staysPlain(self: *const RoundSession) bool {
        if (self.arm == .off) return true;
        return switch (self.policy) {
            .unconditional_draft => false,
            .plain_only => true,
            .controlled => |*ctl| {
                if (self.lookup.tailAgreement() >= STRONG_SUFFIX) return false;
                return ctl.drafted(self.native_block).rows == 1;
            },
        };
    }

    /// Exact mirror of `mlx-serve` `spec/dspark.zig:210-229,511-522` (`nativePlan` + `ask`).
    /// Returned `copy` and `round_ms` slices borrow from `self` and are invalidated by `settle*`.
    pub fn planRound(self: *const RoundSession) Plan {
        if (self.arm == .off) return .{ .kind = .plain };
        if (self.staysPlain()) return .{ .kind = .plain };

        const budget = self.roundBudget();
        if (budget == 0) return .{ .kind = .plain };
        const block = @min(self.native_block, budget);

        switch (self.policy) {
            .plain_only => return .{ .kind = .plain },
            .unconditional_draft => {
                if (block == 0) return .{ .kind = .plain };
                return .{
                    .kind = .draft,
                    .drafts = block,
                    .accept_cap = block,
                    .round_ms = &.{},
                };
            },
            .controlled => |*ctl| {
                var cand_copy: []const u32 = &.{};
                var cand_suffix: u32 = 0;
                if (self.lookup.matchBest(self.anchor, @min(MAX_DRAFTS, budget))) |m| {
                    if (m.suffix >= STRONG_SUFFIX) {
                        cand_copy = m.draft;
                        cand_suffix = m.suffix;
                    }
                }
                const chosen = ctl.choose(block, cand_suffix, @intCast(cand_copy.len));
                const copy_slice: []const u32 = if (chosen.kind == .copy) cand_copy[0..chosen.drafts] else &.{};
                const accept_cap: u32 = if (chosen.kind == .draft and self.arm == .greedy) block else chosen.drafts;
                return .{
                    .kind = chosen.kind,
                    .drafts = chosen.drafts,
                    .accept_cap = accept_cap,
                    .copy = copy_slice,
                    .suffix = cand_suffix,
                    .round_ms = ctl.ladder.drafts[0 .. ctl.ladder.block + 1],
                };
            },
        }
    }

    /// Clamps `toks` to `room = max_tokens - streamed` BEFORE scanning for EOS (`P13`), so an
    /// out-of-budget `next_token == EOS` at index `room` never leaks `.stop` instead of `.length`.
    pub fn planSinkCommit(self: *const RoundSession, toks: []const u32, eos: []const u32) SinkCommitPlan {
        const room: usize = self.max_tokens -| self.streamed;
        const clamped_len: usize = @min(toks.len, room);
        var emit_len: usize = clamped_len;
        var hit_eos = false;
        for (toks[0..clamped_len], 0..) |t, i| {
            if (std.mem.indexOfScalar(u32, eos, t) != null) {
                emit_len = i;
                hit_eos = true;
                break;
            }
        }
        return .{
            .emit_len = emit_len,
            .hit_eos = hit_eos,
            .reaches_max_tokens = !hit_eos and (self.streamed + @as(u32, @intCast(emit_len)) >= self.max_tokens),
        };
    }

    /// Records sink delivery of `emitted_count` tokens and updates the pending `anchor` to the last emitted token.
    pub fn noteStreamed(self: *RoundSession, emitted_count: u32, last_emitted: u32) void {
        self.streamed += emitted_count;
        if (emitted_count > 0) self.anchor = last_emitted;
    }

    /// Validates and settles a speculative round (`P16(d)`, `P17` `settleNativeRound` + `noteNative` + `lookup.extend`).
    pub fn settleSpecRound(
        self: *RoundSession,
        plan: Plan,
        round_tokens: []const u32,
        committed_accepted: u32,
        verified_rows: u32,
        new_position: u32,
        observed_accepted: u32,
    ) !void {
        const expected_commit: u32 = 1 + committed_accepted;
        if (round_tokens.len == 0 or round_tokens.len > MAX_ROUND_TOKENS) return error.InvalidRoundTokenCount;
        if (expected_commit > round_tokens.len) return error.InvalidRoundAccepted;
        if (round_tokens[0] != self.anchor) return error.RoundAnchorMismatch;
        const max_acc: u32 = if (plan.kind == .copy) @min(plan.accept_cap, plan.drafts) else plan.accept_cap;
        if (committed_accepted > max_acc) return error.RoundOverCap;
        const expected_pos = self.pos + expected_commit;
        if (new_position != expected_pos) return error.RoundPositionDesync;
        if (new_position > self.context_window) return error.ContextOverflow;

        self.pos = new_position;
        self.completion_tokens += expected_commit;
        const verified_n: u32 = verified_rows -| 1;
        switch (self.policy) {
            .controlled => |*ctl| switch (plan.kind) {
                .copy => ctl.copy.observe(plan.suffix, verified_n, observed_accepted),
                .draft => ctl.acc.observe(@max(verified_n, 1), observed_accepted),
                .plain => ctl.acc.idle(),
            },
            .unconditional_draft, .plain_only => {},
        }
        if (self.arm != .off) {
            try self.lookup.extend(round_tokens[0..expected_commit]);
        }
    }

    /// Validates and settles a plain 1-token forward step (`P02`, `P17`): extends `lookup` with the
    /// committed `committed_anchor` passed into `model_mod.forward` (NOT the newly sampled token)
    /// and fades `ctl.acc.idle()`.
    pub fn settlePlainStep(self: *RoundSession, committed_anchor: u32, new_position: u32) !void {
        if (new_position != self.pos + 1) return error.RoundPositionDesync;
        self.pos = new_position;
        self.completion_tokens += 1;
        switch (self.policy) {
            .controlled => |*ctl| ctl.acc.idle(),
            .unconditional_draft, .plain_only => {},
        }
        if (self.arm != .off) {
            try self.lookup.extend(&.{committed_anchor});
        }
    }
};

/// Parses test-only `QS_TEST_FIXED_LADDER` (`plain;c0/c1/.../c15;d0/d1/.../dB`, accepting `/` or `,`).
/// Fails closed on any malformed, non-positive, non-finite, or wrong-length value.
pub fn parseFixedLadder(raw: []const u8) !rounds.Ladder {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidFixedLadder;

    var parts = std.mem.splitScalar(u8, trimmed, ';');
    const plain_s = std.mem.trim(u8, parts.next() orelse return error.InvalidFixedLadder, " \t");
    const copies_s = std.mem.trim(u8, parts.next() orelse return error.InvalidFixedLadder, " \t");
    const drafts_s = std.mem.trim(u8, parts.next() orelse return error.InvalidFixedLadder, " \t");
    if (parts.next() != null) return error.InvalidFixedLadder;

    const plain = try parsePositiveF32(plain_s);

    var copies: [MAX_ROWS]f32 = undefined;
    const n_copies = try parseFloatList(copies_s, &copies);
    if (n_copies != MAX_ROWS) return error.InvalidFixedLadder;

    var drafts: [MAX_ROWS]f32 = @splat(0);
    const n_drafts = try parseFloatList(drafts_s, &drafts);
    if (n_drafts < 2 or n_drafts > MAX_ROWS) return error.InvalidFixedLadder;

    return .{
        .plain = plain,
        .copies = copies,
        .drafts = drafts,
        .block = @intCast(n_drafts - 1),
    };
}

fn parsePositiveF32(s: []const u8) !f32 {
    const t = std.mem.trim(u8, s, " \t");
    if (t.len == 0) return error.InvalidFixedLadder;
    const v = std.fmt.parseFloat(f32, t) catch return error.InvalidFixedLadder;
    if (!std.math.isFinite(v) or v <= 0.0) return error.InvalidFixedLadder;
    return v;
}

fn parseFloatList(s: []const u8, out: []f32) !usize {
    const sep: u8 = if (std.mem.indexOfScalar(u8, s, '/') != null)
        '/'
    else if (std.mem.indexOfScalar(u8, s, ',') != null)
        ','
    else
        return error.InvalidFixedLadder;
    var it = std.mem.splitScalar(u8, s, sep);
    var n: usize = 0;
    while (it.next()) |tok| {
        if (n >= out.len) return error.InvalidFixedLadder;
        out[n] = try parsePositiveF32(tok);
        n += 1;
    }
    return n;
}

// ── Unit Tests (Exhaustive Boundary Matrix + r6 Replay) ──────────────────────

// Reference sampled `[rounds]` calibration ladder (16 copy + 12 draft entries):
const ref_ladder_str = "9.0;8.4/9.6/10.8/11.4/12.3/13.1/14.2/14.8/16.5/17.6/18.7/19.2/19.1/19.1/19.0/19.1;8.4/10.8/12.0/12.9/13.0/13.0/12.9/13.0/12.8/12.9/12.8/12.8";

// Comparison ladder with a high `drafted[1]=17.2 ms` outlier:
const outlier_draft1_ladder_str = "8.8;7.6/10.4/9.9/10.4/11.3/12.1/13.0/13.7/15.6/16.5/17.5/17.7/17.8/17.8/17.7/17.7;7.6/17.2/10.6/10.7/11.3/10.8/10.9/11.3/10.9/10.8/11.6/10.9";

test "qwen4_hint8: spec_session qpk-imported mtp_lookup exposes tailAgreement" {
    var idx = mtp_lookup.Index.init(std.testing.allocator);
    defer idx.deinit();
    var seq: [40]u32 = undefined;
    for (0..20) |i| {
        seq[i] = @intCast(100 + i);
        seq[20 + i] = @intCast(100 + i);
    }
    try idx.extend(&seq);
    try std.testing.expect(idx.tailAgreement() >= STRONG_SUFFIX);
}

test "qwen4_hint8: spec_session dsparkArmFor clean greedy stochastic off" {
    try std.testing.expectEqual(DsparkArm.greedy, dsparkArmFor(0.0, 0, false, 0));
    try std.testing.expectEqual(DsparkArm.greedy, dsparkArmFor(0.005, 0, false, 0));
    try std.testing.expectEqual(DsparkArm.greedy, dsparkArmFor(0.7, 1, false, 0));
    try std.testing.expectEqual(DsparkArm.stochastic, dsparkArmFor(0.01, 0, false, 0));
    try std.testing.expectEqual(DsparkArm.stochastic, dsparkArmFor(0.8, 40, false, 0));
    try std.testing.expectEqual(DsparkArm.off, dsparkArmFor(0.0, 0, true, 0));
    try std.testing.expectEqual(DsparkArm.off, dsparkArmFor(0.0, 0, false, 1));
    try std.testing.expectEqual(DsparkArm.off, dsparkArmFor(0.8, 0, true, 0));
}

test "qwen4_hint8: spec_session nativeBlock handles 0, 1, 12, 20" {
    try std.testing.expectEqual(@as(u32, 0), nativeBlock(0));
    try std.testing.expectEqual(@as(u32, 0), nativeBlock(1));
    try std.testing.expectEqual(@as(u32, 11), nativeBlock(12));
    try std.testing.expectEqual(@as(u32, 15), nativeBlock(20));
}

test "qwen4_hint8: spec_session budget matrix max_tokens 0/1 and left 0/1/2/3" {
    const l = try parseFixedLadder(ref_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4 };

    // max_tokens == 0 -> no decode
    {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = l,
            .max_tokens = 0,
            .context_window = 1024,
            .prompt = &prompt,
        });
        defer s.deinit();
        try std.testing.expect(!s.hasRemainingDecode());
        try std.testing.expectEqual(@as(u32, 0), s.roundBudget());
    }

    // max_tokens == 1: t1 == EOS emits 0 + .stop; t1 != EOS emits 1 + .length (no decode round)
    {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = l,
            .max_tokens = 1,
            .context_window = 1024,
            .prompt = &prompt,
        });
        defer s.deinit();
        const eos_plan = s.planSinkCommit(&.{99}, &.{99});
        try std.testing.expectEqual(@as(usize, 0), eos_plan.emit_len);
        try std.testing.expect(eos_plan.hit_eos);

        const ok_plan = s.planSinkCommit(&.{42}, &.{99});
        try std.testing.expectEqual(@as(usize, 1), ok_plan.emit_len);
        try std.testing.expect(!ok_plan.hit_eos);
        try std.testing.expect(ok_plan.reaches_max_tokens);
        s.noteStreamed(1, 42);
        try std.testing.expect(!s.hasRemainingDecode());
    }

    // Budget left after t1 == 0, 1, 2, 3 (both greedy and sampled P15!)
    for ([_]DsparkArm{ .greedy, .stochastic }) |arm| {
        for ([_]u32{ 1, 2, 3, 4 }) |max_toks| {
            var s = try RoundSession.init(std.testing.allocator, .{
                .arm = arm,
                .raw_native_block = 12,
                .ladder = l,
                .max_tokens = max_toks,
                .context_window = 1024,
                .prompt = &prompt,
            });
            defer s.deinit();
            s.noteStreamed(1, 77);
            const expected_budget = max_toks - 1;
            try std.testing.expectEqual(expected_budget, s.roundBudget());
            if (expected_budget == 0) {
                try std.testing.expect(!s.hasRemainingDecode());
            } else {
                try std.testing.expect(s.hasRemainingDecode());
                const p = s.planRound();
                // Sampled at budget==1 MUST still draft (P15)!
                try std.testing.expectEqual(rounds.Timing.Kind.draft, p.kind);
                try std.testing.expectEqual(expected_budget, p.accept_cap);
                try std.testing.expectEqual(@as(usize, 12), p.round_ms.len);
            }
        }
    }
}

test "qwen4_hint8: spec_session P11 context_window bounds rows without overshoot" {
    const l = try parseFixedLadder(ref_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    // pos == context_window right after prefill -> no decode
    {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = l,
            .max_tokens = 100,
            .context_window = 8,
            .prompt = &prompt,
        });
        defer s.deinit();
        s.noteStreamed(1, 55);
        try std.testing.expect(!s.hasRemainingDecode());
        try std.testing.expectEqual(@as(u32, 0), s.roundBudget());
    }

    // context_window - pos == 1, 2, 3 -> drafts <= 0, 1, 2 so pos + 1 + drafts <= context_window
    for ([_]u32{ 1, 2, 3 }) |ctx_rem| {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = l,
            .max_tokens = 100,
            .context_window = @as(u32, @intCast(prompt.len)) + ctx_rem,
            .prompt = &prompt,
        });
        defer s.deinit();
        s.noteStreamed(1, 55);
        try std.testing.expect(s.hasRemainingDecode());
        try std.testing.expectEqual(ctx_rem - 1, s.roundBudget());
        const p = s.planRound();
        if (ctx_rem == 1) {
            try std.testing.expectEqual(rounds.Timing.Kind.plain, p.kind);
            try std.testing.expectEqual(@as(u32, 0), p.drafts);
        } else {
            try std.testing.expectEqual(rounds.Timing.Kind.draft, p.kind);
            try std.testing.expectEqual(ctx_rem - 1, p.accept_cap);
            try std.testing.expect(s.pos + 1 + p.accept_cap <= s.context_window);
        }
    }
}

test "qwen4_hint8: spec_session P13 out-of-budget next_token EOS yields length not stop" {
    const l = try parseFixedLadder(ref_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4 };
    var s = try RoundSession.init(std.testing.allocator, .{
        .arm = .greedy,
        .raw_native_block = 12,
        .ladder = l,
        .max_tokens = 3,
        .context_window = 1024,
        .prompt = &prompt,
    });
    defer s.deinit();
    s.noteStreamed(1, 10); // t1 delivered; room = 2
    // Round accepted 2 drafts (11, 12) and produced next_token = 999 (EOS) as token #4 (out of budget!).
    const plan = s.planSinkCommit(&.{ 11, 12, 999 }, &.{999});
    try std.testing.expectEqual(@as(usize, 2), plan.emit_len);
    try std.testing.expect(!plan.hit_eos);
    try std.testing.expect(plan.reaches_max_tokens);
}

test "qwen4_hint8: spec_session P03 + P07 ladder null with every_round false vs true" {
    const prompt = [_]u32{ 1, 2, 3, 4 };
    // every_round == false & ladder == null -> plain_only (P03)
    {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .every_round = false,
            .ladder = null,
            .max_tokens = 100,
            .context_window = 1024,
            .prompt = &prompt,
        });
        defer s.deinit();
        s.noteStreamed(1, 55);
        try std.testing.expect(s.staysPlain());
        const p = s.planRound();
        try std.testing.expectEqual(rounds.Timing.Kind.plain, p.kind);
        try std.testing.expectEqual(@as(usize, 0), p.round_ms.len);
    }
    // every_round == true & ladder == null -> unconditional_draft (P07)
    {
        var s = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .every_round = true,
            .ladder = null,
            .max_tokens = 100,
            .context_window = 1024,
            .prompt = &prompt,
        });
        defer s.deinit();
        s.noteStreamed(1, 55);
        try std.testing.expect(!s.staysPlain());
        const p = s.planRound();
        try std.testing.expectEqual(rounds.Timing.Kind.draft, p.kind);
        try std.testing.expectEqual(@as(u32, 11), p.accept_cap);
        try std.testing.expectEqual(@as(usize, 0), p.round_ms.len);
    }
}

test "qwen4_hint8: spec_session P02 + P17 staysPlain copyAhead and plain lookup extend anchor" {
    const l = try parseFixedLadder(ref_ladder_str);
    // Build prompt with a 20-token repeated block so tailAgreement >= 16 after committing the block.
    var prompt: [30]u32 = undefined;
    for (0..30) |i| prompt[i] = @intCast(500 + i);

    var s = try RoundSession.init(std.testing.allocator, .{
        .arm = .greedy,
        .raw_native_block = 12,
        .ladder = l,
        .max_tokens = 200,
        .context_window = 1024,
        .prompt = &prompt,
    });
    defer s.deinit();
    s.noteStreamed(1, 900);

    // Tank acceptance so ctl.drafted(11).rows == 1 -> staysPlain() becomes true!
    for (0..30) |_| {
        s.policy.controlled.acc.observe(11, 0);
    }
    try std.testing.expect(s.staysPlain());
    try std.testing.expectEqual(rounds.Timing.Kind.plain, s.planRound().kind);

    // Run 18 plain steps echoing prompt[0..18] via settlePlainStep (extending ONLY committed anchor!).
    for (0..18) |i| {
        const committed_anchor: u32 = prompt[i];
        try s.settlePlainStep(committed_anchor, s.pos + 1);
        s.noteStreamed(1, prompt[i + 1]);
    }
    // Now lookup.tailAgreement() >= 16 -> staysPlain() turns FALSE so copy round runs!
    try std.testing.expect(!s.staysPlain());
    const p = s.planRound();
    try std.testing.expectEqual(rounds.Timing.Kind.copy, p.kind);
    try std.testing.expect(p.copy.len > 0);
}

test "qwen4_hint8: spec_session P17 settleSpecRound rejects position desync" {
    const l = try parseFixedLadder(ref_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4 };
    var s = try RoundSession.init(std.testing.allocator, .{
        .arm = .greedy,
        .raw_native_block = 12,
        .ladder = l,
        .max_tokens = 100,
        .context_window = 1024,
        .prompt = &prompt,
    });
    defer s.deinit();
    s.noteStreamed(1, 10);
    const plan = s.planRound();
    const toks = [_]u32{ 10, 11, 12 };
    // Wrong position (4 + 3 = 7, passed 8) must fail closed.
    try std.testing.expectError(error.RoundPositionDesync, s.settleSpecRound(plan, &toks, 2, 5, 8, 2));
    // Correct position succeeds.
    try s.settleSpecRound(plan, &toks, 2, 5, 7, 2);
    try std.testing.expectEqual(@as(u32, 7), s.pos);
    try std.testing.expectEqual(@as(u32, 3), s.completion_tokens);
}

test "qwen4_hint8: spec_session parseFixedLadder valid and fail-closed" {
    const l_slash = try parseFixedLadder(ref_ladder_str);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), l_slash.plain, 1e-4);
    try std.testing.expectEqual(@as(u32, 11), l_slash.block);
    try std.testing.expectApproxEqAbs(@as(f32, 10.8), l_slash.drafts[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 19.1), l_slash.copies[15], 1e-4);

    // Comma separators also accepted
    const l_comma = try parseFixedLadder("9.0;8.4,9.6,10.7,10.9,11.1,11.4,11.6,12.1,14.9,15.3,15.6,16.0,16.2,16.6,16.7,17.3;8.4,10.8,12.0");
    try std.testing.expectEqual(@as(u32, 2), l_comma.block);

    // Fail-closed malformed cases
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder(""));
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("9.0;1/2;3/4")); // <16 copies
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("-1.0;1/1/1/1/1/1/1/1/1/1/1/1/1/1/1/1;1/2")); // negative
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("9.0;1/1/1/1/1/1/1/1/1/1/1/1/1/1/1/1;1")); // <2 drafts
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("9.0;1/1/1/1/1/1/1/1/1/1/1/1/1/1/1/1;1/2;extra"));
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("9.0;1//1/1/1/1/1/1/1/1/1/1/1/1/1/1/1;1/2"));
    try std.testing.expectError(error.InvalidFixedLadder, parseFixedLadder("9.0;1/1/1/1/1/1/1/1/1/1/1/1/1/1/1/1/;1/2"));
}

test "qwen4_hint8: spec_session (N8) settleSpecRound enforces cap, anchor, and context bounds" {
    const l = try parseFixedLadder(ref_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4 };
    var s = try RoundSession.init(std.testing.allocator, .{
        .arm = .greedy,
        .raw_native_block = 12,
        .ladder = l,
        .max_tokens = 100,
        .context_window = 7, // pos=4 -> max commit=3 (pos 7), budget=2
        .prompt = &prompt,
    });
    defer s.deinit();
    s.noteStreamed(1, 10);
    const plan = s.planRound(); // accept_cap = 2
    try std.testing.expectEqual(@as(u32, 2), plan.accept_cap);

    // Wrong anchor token at index 0 -> RoundAnchorMismatch
    const bad_anchor = [_]u32{ 99, 11, 12 };
    try std.testing.expectError(error.RoundAnchorMismatch, s.settleSpecRound(plan, &bad_anchor, 2, 3, 7, 2));

    // Over accept_cap (accepted=3 > cap=2) -> RoundOverCap
    const over_cap = [_]u32{ 10, 11, 12, 13 };
    try std.testing.expectError(error.RoundOverCap, s.settleSpecRound(plan, &over_cap, 3, 4, 8, 3));

    // Context overflow even if plan had larger cap -> ContextOverflow
    var wide_plan = plan;
    wide_plan.accept_cap = 5;
    try std.testing.expectError(error.ContextOverflow, s.settleSpecRound(wide_plan, &over_cap, 3, 4, 8, 3));
}

test "qwen4_hint8: spec_session EOS at index 0 and copy clamped to budget" {
    const l = try parseFixedLadder(ref_ladder_str);
    var prompt: [30]u32 = undefined;
    for (0..30) |i| prompt[i] = @intCast(500 + i);
    var s = try RoundSession.init(std.testing.allocator, .{
        .arm = .greedy,
        .raw_native_block = 12,
        .ladder = l,
        .max_tokens = 25,
        .context_window = 1024,
        .prompt = &prompt,
    });
    defer s.deinit();
    s.noteStreamed(1, 900);
    // EOS at index 0 of a multi-token round emits 0 tokens and flags hit_eos.
    const p0 = s.planSinkCommit(&.{ 999, 11, 12 }, &.{999});
    try std.testing.expectEqual(@as(usize, 0), p0.emit_len);
    try std.testing.expect(p0.hit_eos);

    // Force strong suffix with tiny remaining budget (max_tokens=25, completion=21 -> budget=3).
    for (0..18) |i| {
        try s.settlePlainStep(prompt[i], s.pos + 1);
        s.noteStreamed(1, prompt[i + 1]);
    }
    s.completion_tokens = 21;
    s.streamed = 22;
    for (0..30) |_| s.policy.controlled.acc.observe(11, 0);
    const p_copy = s.planRound();
    try std.testing.expectEqual(rounds.Timing.Kind.copy, p_copy.kind);
    try std.testing.expect(p_copy.copy.len <= 3);
    try std.testing.expect(p_copy.accept_cap <= 3);
}

test "qwen4_hint8: spec_session calibration ladder sensitivity (budget=1 and strong-suffix copy)" {
    const mlx_l = try parseFixedLadder(ref_ladder_str);
    const buggy_l = try parseFixedLadder(outlier_draft1_ladder_str);
    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. budget=1 (completion_tokens=1022, max_tokens=1024, streamed=1023):
    // Outlier drafted[1]=17.2 ms chooses .plain; calibrated drafted[1]=10.8 ms chooses .draft(1).
    {
        var s_bug = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = buggy_l,
            .max_tokens = 1024,
            .context_window = 32768,
            .prompt = &prompt,
        });
        defer s_bug.deinit();
        s_bug.completion_tokens = 1022;
        s_bug.streamed = 1023;
        s_bug.anchor = 42;
        try std.testing.expectEqual(rounds.Timing.Kind.plain, s_bug.planRound().kind);

        var s_ok = try RoundSession.init(std.testing.allocator, .{
            .arm = .greedy,
            .raw_native_block = 12,
            .ladder = mlx_l,
            .max_tokens = 1024,
            .context_window = 32768,
            .prompt = &prompt,
        });
        defer s_ok.deinit();
        s_ok.completion_tokens = 1022;
        s_ok.streamed = 1023;
        s_ok.anchor = 42;
        const p_ok = s_ok.planRound();
        try std.testing.expectEqual(rounds.Timing.Kind.draft, p_ok.kind);
        try std.testing.expectEqual(@as(u32, 1), p_ok.accept_cap);
    }

    // 2. Strong suffix (>=16) with 15 copy drafts available:
    // Calibrated ladder chooses .copy(15); outlier ladder chooses .draft.
    {
        var ctl_mlx: rounds.Controller = .{ .ladder = mlx_l, .acc = .{ .prior = rounds.Acceptance.GREEDY } };
        var ctl_bug: rounds.Controller = .{ .ladder = buggy_l, .acc = .{ .prior = rounds.Acceptance.GREEDY } };
        for (0..10) |_| {
            ctl_mlx.acc.observe(11, 4);
            ctl_bug.acc.observe(11, 4);
        }
        const c_mlx = ctl_mlx.choose(11, 20, 15);
        const c_bug = ctl_bug.choose(11, 20, 15);
        try std.testing.expectEqual(rounds.Timing.Kind.copy, c_mlx.kind);
        try std.testing.expectEqual(@as(u32, 15), c_mlx.drafts);
        try std.testing.expectEqual(rounds.Timing.Kind.draft, c_bug.kind);
    }
}
