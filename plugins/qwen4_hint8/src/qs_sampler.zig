//! 100% Deterministic CPU Logit Sampler, Philox-4x32-10 PRNG, Speculative Verification
//! (supporting both full `[k, vocab]` drafter probability rows and point-mass drafts),
//! Logprobs, EOS Matching, and Repetition-Loop Detector for `qwen4_hint8`'s `qs_engine_v1`.
//!
//! Mirrors `quicksilver/packages/quickengine/src/sampler.zig` with exact tie-breaking
//! (ascending `token_id`) and exact `f64` softmax reductions.

const std = @import("std");
const abi = @import("qs_engine_abi");

const Allocator = std.mem.Allocator;

// ── Philox-4x32-10 Counter-Based PRNG (Salmon et al., SC '11) ────────────────

pub const Philox4x32 = struct {
    const M0: u32 = 0xD2511F53;
    const M1: u32 = 0xCD9E8D57;
    const W0: u32 = 0x9E3779B9;
    const W1: u32 = 0xBB67AE85;

    key: [2]u32,
    counter: [4]u32 = .{ 0, 0, 0, 0 },
    buf: [4]u32 = .{ 0, 0, 0, 0 },
    idx: u8 = 4,

    pub fn init(seed: u64) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed),
                @truncate(seed >> 32),
            },
        };
    }

    pub fn block(ctr: [4]u32, key_in: [2]u32) [4]u32 {
        var c = ctr;
        var k = key_in;
        inline for (0..10) |round| {
            const p0: u64 = @as(u64, M0) * @as(u64, c[0]);
            const p1: u64 = @as(u64, M1) * @as(u64, c[2]);
            const lo0: u32 = @truncate(p0);
            const hi0: u32 = @truncate(p0 >> 32);
            const lo1: u32 = @truncate(p1);
            const hi1: u32 = @truncate(p1 >> 32);
            c = .{
                hi1 ^ c[1] ^ k[0],
                lo1,
                hi0 ^ c[3] ^ k[1],
                lo0,
            };
            if (round < 9) {
                k[0] +%= W0;
                k[1] +%= W1;
            }
        }
        return c;
    }

    fn refill(self: *Philox4x32) void {
        self.buf = block(self.counter, self.key);
        self.idx = 0;
        self.counter[0] +%= 1;
        if (self.counter[0] == 0) {
            self.counter[1] +%= 1;
            if (self.counter[1] == 0) {
                self.counter[2] +%= 1;
                if (self.counter[2] == 0) {
                    self.counter[3] +%= 1;
                }
            }
        }
    }

    pub fn nextU32(self: *Philox4x32) u32 {
        if (self.idx >= 4) self.refill();
        const v = self.buf[self.idx];
        self.idx += 1;
        return v;
    }

    pub fn nextU64(self: *Philox4x32) u64 {
        const lo: u64 = self.nextU32();
        const hi: u64 = self.nextU32();
        return lo | (hi << 32);
    }

    pub fn nextUniformF64(self: *Philox4x32) f64 {
        const bits53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits53)) * (1.0 / 9007199254740992.0);
    }
};

// ── Token History (Penalties + Generated Sequence) ───────────────────────────

pub const TokenHistory = struct {
    counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    sequence: std.ArrayListUnmanaged(u32) = .empty,

    pub fn deinit(self: *TokenHistory, gpa: Allocator) void {
        self.counts.deinit(gpa);
        self.sequence.deinit(gpa);
    }

    pub fn record(self: *TokenHistory, gpa: Allocator, token: u32) !void {
        const gop = try self.counts.getOrPut(gpa, token);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        try self.sequence.append(gpa, token);
    }
};

// ── EOS & Repetition-Loop Detection ──────────────────────────────────────────

pub fn isEos(eos_tokens: []const u32, token: u32) bool {
    return std.mem.indexOfScalar(u32, eos_tokens, token) != null;
}

pub const LoopDetectorConfig = struct {
    enabled: bool = false,
    min_period: usize = 1,
    max_period: usize = 64,
    min_repeats: usize = 4,
    min_total_tokens: usize = 16,
};

pub const LoopMatch = struct {
    period: usize,
    repeats: usize,
    trim_start: u64,
};

pub const RepetitionLoopDetector = struct {
    cfg: LoopDetectorConfig = .{},

    pub fn detect(self: RepetitionLoopDetector, tokens: []const u32) ?LoopMatch {
        if (!self.cfg.enabled) return null;
        const n = tokens.len;
        if (n < self.cfg.min_total_tokens) return null;

        const min_p = @max(self.cfg.min_period, 1);
        const max_p = @min(self.cfg.max_period, n / @max(self.cfg.min_repeats, 2));
        if (max_p < min_p) return null;

        var p: usize = min_p;
        while (p <= max_p) : (p += 1) {
            const need_repeats = @max(self.cfg.min_repeats, (self.cfg.min_total_tokens + p - 1) / p);
            const need_len = p * need_repeats;
            if (n < need_len) continue;

            const pattern = tokens[n - p .. n];
            var repeats: usize = 1;
            var pos: usize = n - p;
            while (pos >= p) {
                const prev = tokens[pos - p .. pos];
                if (!std.mem.eql(u32, prev, pattern)) break;
                repeats += 1;
                pos -= p;
            }
            if (repeats >= need_repeats) {
                return .{
                    .period = p,
                    .repeats = repeats,
                    .trim_start = @intCast(pos),
                };
            }
        }
        return null;
    }
};

// ── Logit Shaping & Logprobs ─────────────────────────────────────────────────

pub fn hasShaping(s: abi.Sampling) bool {
    return s.repeat_penalty != 1.0 or
        s.frequency_penalty != 0.0 or
        s.presence_penalty != 0.0 or
        s.logit_bias.len > 0;
}

pub fn applyPenaltiesAndBias(logits: []f32, s: abi.Sampling, history: *const TokenHistory) void {
    const do_repeat = s.repeat_penalty != 1.0 and s.repeat_penalty > 0.0;
    const do_pf = s.presence_penalty != 0.0 or s.frequency_penalty != 0.0;
    if (do_repeat or do_pf) {
        var it = history.counts.iterator();
        while (it.next()) |entry| {
            const id = entry.key_ptr.*;
            if (id >= logits.len) continue;
            var x = logits[id];
            if (std.math.isNan(x)) continue;
            if (do_repeat) {
                x = if (x > 0.0) x / s.repeat_penalty else x * s.repeat_penalty;
            }
            if (do_pf) {
                x -= s.presence_penalty + s.frequency_penalty * @as(f32, @floatFromInt(entry.value_ptr.*));
            }
            logits[id] = x;
        }
    }
    for (abi.items(abi.Bias, s.logit_bias)) |b| {
        if (b.token < logits.len and !std.math.isNan(b.bias)) {
            logits[b.token] += b.bias;
        }
    }
}

pub fn computeLogprob(raw_logits: []const f32, token: u32, top_buf: []abi.Bias) abi.Logprob {
    if (raw_logits.len == 0 or token >= raw_logits.len) {
        return .{ .token = token, .logprob = -std.math.inf(f32), .top = .{} };
    }
    var max_v: f32 = -std.math.inf(f32);
    for (raw_logits) |v| {
        if (!std.math.isNan(v) and v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) {
        return .{ .token = token, .logprob = -std.math.inf(f32), .top = .{} };
    }
    var sum: f64 = 0.0;
    for (raw_logits) |v| {
        if (!std.math.isNan(v)) {
            sum += @exp(@as(f64, v) - @as(f64, max_v));
        }
    }
    const lse: f32 = max_v + @as(f32, @floatCast(@log(sum)));

    var n: usize = 0;
    if (top_buf.len > 0) {
        for (raw_logits, 0..) |v, i| {
            const x: f32 = if (std.math.isNan(v)) -std.math.inf(f32) else v;
            const tok_id: u32 = @intCast(i);
            if (n == top_buf.len) {
                const last = top_buf[n - 1];
                if (x < last.bias or (x == last.bias and tok_id > last.token)) continue;
            }
            var j: usize = if (n < top_buf.len) n else n - 1;
            if (n < top_buf.len) n += 1;
            while (j > 0) : (j -= 1) {
                const prev = top_buf[j - 1];
                const beats = (x > prev.bias) or (x == prev.bias and tok_id < prev.token);
                if (!beats) break;
                top_buf[j] = prev;
            }
            top_buf[j] = .{ .token = tok_id, .bias = x };
        }
        for (top_buf[0..n]) |*t| {
            t.bias -= lse;
        }
    }

    const tok_v = raw_logits[token];
    const tok_lp = if (std.math.isNan(tok_v)) -std.math.inf(f32) else tok_v - lse;
    return .{
        .token = token,
        .logprob = tok_lp,
        .top = abi.span(abi.Bias, top_buf[0..n]),
    };
}

// ── Deterministic Sampler ────────────────────────────────────────────────────

pub const Candidate = struct {
    token: u32,
    val: f32,
};

fn candidateDesc(_: void, a: Candidate, b: Candidate) bool {
    if (a.val != b.val) return a.val > b.val;
    return a.token < b.token;
}

pub const SamplerScratch = struct {
    candidates: std.ArrayListUnmanaged(Candidate) = .empty,
    probs: std.ArrayListUnmanaged(f64) = .empty,

    pub fn deinit(self: *SamplerScratch, gpa: Allocator) void {
        self.candidates.deinit(gpa);
        self.probs.deinit(gpa);
    }
};

pub fn argmaxDeterministic(logits: []const f32) u32 {
    if (logits.len == 0) return 0;
    var best_tok: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    var found = false;
    for (logits, 0..) |v, i| {
        if (std.math.isNan(v)) continue;
        if (!found or v > best_val) {
            best_val = v;
            best_tok = @intCast(i);
            found = true;
        }
    }
    return best_tok;
}

fn buildDistribution(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    scratch: *SamplerScratch,
) !usize {
    scratch.candidates.clearRetainingCapacity();
    scratch.probs.clearRetainingCapacity();

    const inv_temp: f32 = 1.0 / s.temperature;

    var max_scaled: f32 = -std.math.inf(f32);
    var max_tok: u32 = 0;
    var any_finite = false;
    var any_pos_inf = false;
    var pos_inf_tok: u32 = 0;
    for (logits, 0..) |v, i| {
        if (std.math.isNan(v)) continue;
        if (std.math.isPositiveInf(v)) {
            if (!any_pos_inf) {
                any_pos_inf = true;
                pos_inf_tok = @intCast(i);
            }
            continue;
        }
        if (!std.math.isFinite(v)) continue;
        const sv = v * inv_temp;
        if (!std.math.isFinite(sv)) continue;
        if (!any_finite or sv > max_scaled) {
            max_scaled = sv;
            max_tok = @intCast(i);
            any_finite = true;
        }
    }
    if (any_pos_inf) {
        try scratch.candidates.append(gpa, .{ .token = pos_inf_tok, .val = std.math.inf(f32) });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    }
    if (!any_finite) return error.NonFiniteLogits;

    if (s.top_k == 1) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    }

    // 1. Apply top-k ONLY while ranking candidates (exact `mlx-serve` order: top-k -> top-p -> min_p).
    const use_top_k = s.top_k > 0 and s.top_k < logits.len;
    if (use_top_k and s.top_k <= 256) {
        const k: usize = @intCast(s.top_k);
        try scratch.candidates.ensureTotalCapacity(gpa, k);
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (!std.math.isFinite(sv)) continue;
            const cand: Candidate = .{ .token = @intCast(i), .val = sv };
            const items = scratch.candidates.items;
            if (items.len == k and !candidateDesc({}, cand, items[k - 1])) continue;
            var pos: usize = if (items.len < k) items.len else k - 1;
            if (items.len < k) {
                scratch.candidates.appendAssumeCapacity(cand);
            }
            const cur = scratch.candidates.items;
            while (pos > 0 and candidateDesc({}, cand, cur[pos - 1])) : (pos -= 1) {
                cur[pos] = cur[pos - 1];
            }
            cur[pos] = cand;
        }
    } else {
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (!std.math.isFinite(sv)) continue;
            if (!use_top_k and (sv - max_scaled) < -80.0) continue;
            try scratch.candidates.append(gpa, .{ .token = @intCast(i), .val = sv });
        }
        if (scratch.candidates.items.len == 0) {
            try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
        }
        std.mem.sort(Candidate, scratch.candidates.items, {}, candidateDesc);
        if (use_top_k and scratch.candidates.items.len > s.top_k) {
            scratch.candidates.shrinkRetainingCapacity(s.top_k);
        }
    }

    if (scratch.candidates.items.len == 0) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_scaled });
    }

    const m = scratch.candidates.items.len;
    try scratch.probs.ensureTotalCapacity(gpa, m);
    var sum: f64 = 0.0;
    const top_val: f64 = scratch.candidates.items[0].val;
    for (scratch.candidates.items) |c| {
        const w = @exp(@as(f64, c.val) - top_val);
        scratch.probs.appendAssumeCapacity(w);
        sum += w;
    }

    // 2. Apply top-p (nucleus) on the top-k ranked set using an exclusive cumulative scan
    //    matching `mlx-serve` (`limit = @max(top_p, floatMin(f32))`, so `top_p == 0` is greedy rank 0).
    var keep: usize = m;
    if (s.top_p < 1.0 and sum > 0.0) {
        const limit: f64 = @max(s.top_p, std.math.floatMin(f32));
        var cum_before: f64 = 0.0;
        keep = 0;
        for (scratch.probs.items, 0..) |w, idx| {
            if (idx > 0 and cum_before >= limit) break;
            keep += 1;
            cum_before += w / sum;
        }
        if (keep == 0) keep = 1;
        scratch.candidates.shrinkRetainingCapacity(keep);
        scratch.probs.shrinkRetainingCapacity(keep);
    }

    // 3. Apply min_p AFTER top-p (since `probs[0] == 1.0`, `w_i >= min_p` <=> `p_i >= min_p * p_max`).
    if (s.min_p > 0.0) {
        const thresh: f64 = @as(f64, s.min_p);
        var min_keep: usize = 1;
        while (min_keep < scratch.probs.items.len and scratch.probs.items[min_keep] >= thresh) : (min_keep += 1) {}
        scratch.candidates.shrinkRetainingCapacity(min_keep);
        scratch.probs.shrinkRetainingCapacity(min_keep);
    }

    var norm_sum: f64 = 0.0;
    for (scratch.probs.items) |w| norm_sum += w;
    if (norm_sum <= 0.0 or !std.math.isFinite(norm_sum)) {
        scratch.candidates.shrinkRetainingCapacity(1);
        scratch.probs.shrinkRetainingCapacity(1);
        scratch.probs.items[0] = 1.0;
        return 1;
    }
    const inv_norm = 1.0 / norm_sum;
    for (scratch.probs.items) |*w| w.* *= inv_norm;
    return scratch.candidates.items.len;
}

pub fn sample(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
) !u32 {
    if (logits.len == 0) return error.EmptyLogits;

    if (s.temperature < 0.01 or s.top_k == 1) {
        return argmaxDeterministic(logits);
    }

    if (s.top_k == 0 and s.top_p >= 1.0 and s.min_p <= 0.0) {
        const inv_temp: f32 = 1.0 / s.temperature;
        var max_v: f32 = -std.math.inf(f32);
        var any_finite = false;
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v)) continue;
            if (std.math.isPositiveInf(v)) return @intCast(i);
            if (!std.math.isFinite(v)) continue;
            const sv = v * inv_temp;
            if (!std.math.isFinite(sv)) continue;
            if (!any_finite or sv > max_v) {
                max_v = sv;
                any_finite = true;
            }
        }
        if (!any_finite) return error.NonFiniteLogits;
        var sum: f64 = 0.0;
        for (logits) |v| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            sum += @exp(@as(f64, v * inv_temp) - @as(f64, max_v));
        }
        const target = rng.nextUniformF64() * sum;
        var cum: f64 = 0.0;
        var last_valid: u32 = 0;
        for (logits, 0..) |v, i| {
            if (std.math.isNan(v) or !std.math.isFinite(v)) continue;
            last_valid = @intCast(i);
            cum += @exp(@as(f64, v * inv_temp) - @as(f64, max_v));
            if (cum > target) return last_valid;
        }
        return last_valid;
    }

    const m = try buildDistribution(gpa, logits, s, scratch);
    if (m == 1) return scratch.candidates.items[0].token;

    const u = rng.nextUniformF64();
    var cum: f64 = 0.0;
    for (scratch.candidates.items, scratch.probs.items) |cand, p| {
        cum += p;
        if (u < cum) return cand.token;
    }
    return scratch.candidates.items[m - 1].token;
}

pub fn sampleShaped(
    gpa: Allocator,
    logits: []f32,
    s: abi.Sampling,
    history: *const TokenHistory,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
) !u32 {
    if (hasShaping(s)) {
        applyPenaltiesAndBias(logits, s, history);
    }
    return sample(gpa, logits, s, rng, scratch);
}

// ── Deterministic Speculative Verification (Greedy + Stochastic) ─────────────

pub const SpecVerifyOutcome = struct {
    accepted: usize,
    emitted: usize,
};

/// Verifies `draft_tokens[0..k]` against mutable `target_logits_rows[0..k+1]` (each `[vocab]`).
/// `draft_prob_rows`, if non-null, carries `[k][vocab]` full drafter probability rows (`q(v)`),
/// as emitted by `dflash2.draftBlockSampled`; when null, each draft is treated as a point mass.
pub fn verifySpeculative(
    gpa: Allocator,
    draft_tokens: []const u32,
    draft_prob_rows: ?[]const []const f32,
    target_logits_rows: []const []f32,
    s: abi.Sampling,
    history: *const TokenHistory,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
    out_tokens: []u32,
) !SpecVerifyOutcome {
    const k = draft_tokens.len;
    if (target_logits_rows.len < k + 1 or out_tokens.len < k + 1) {
        return error.BufferTooSmall;
    }

    var round_hist: TokenHistory = .{};
    defer round_hist.deinit(gpa);
    const shaped = hasShaping(s);
    if (shaped) {
        var it = history.counts.iterator();
        while (it.next()) |e| {
            try round_hist.counts.put(gpa, e.key_ptr.*, e.value_ptr.*);
        }
    }

    var accepted: usize = 0;
    for (0..k) |i| {
        const row = target_logits_rows[i];
        if (shaped) applyPenaltiesAndBias(row, s, &round_hist);

        const draft_tok = draft_tokens[i];
        if (s.temperature < 0.01 or s.top_k == 1) {
            const target_tok = argmaxDeterministic(row);
            if (target_tok == draft_tok) {
                out_tokens[i] = draft_tok;
                accepted += 1;
                if (shaped) try round_hist.record(gpa, draft_tok);
            } else {
                out_tokens[i] = target_tok;
                return .{ .accepted = accepted, .emitted = accepted + 1 };
            }
        } else {
            const m = try buildDistribution(gpa, row, s, scratch);
            var p_draft: f64 = 0.0;
            for (scratch.candidates.items, scratch.probs.items) |cand, p| {
                if (cand.token == draft_tok) {
                    p_draft = p;
                    break;
                }
            }
            const raw_q_row: ?[]const f32 = if (draft_prob_rows) |rows| (if (i < rows.len) rows[i] else null) else null;
            // If `q(draft)` is missing, <= 0, or non-finite, degrade the whole row to a point mass
            // so both the acceptance test and the residual use the exact same rule (rejected draft
            // can never be redrawn from the residual).
            const valid_q_row: ?[]const f32 = if (raw_q_row) |qr|
                (if (draft_tok < qr.len and qr[draft_tok] > 0.0 and std.math.isFinite(qr[draft_tok])) qr else null)
            else
                null;
            const q_raw: f64 = if (valid_q_row) |qr| @as(f64, qr[draft_tok]) else 1.0;

            const accept_prob = @min(1.0, p_draft / @max(q_raw, 1e-12));
            const u = rng.nextUniformF64();
            if (u <= accept_prob and p_draft > 0.0) {
                out_tokens[i] = draft_tok;
                accepted += 1;
                if (shaped) try round_hist.record(gpa, draft_tok);
            } else {
                var res_sum: f64 = 0.0;
                for (scratch.candidates.items, scratch.probs.items) |cand, *p| {
                    const q_c: f64 = if (valid_q_row) |qr|
                        (if (cand.token < qr.len and qr[cand.token] > 0.0 and std.math.isFinite(qr[cand.token])) @as(f64, qr[cand.token]) else 0.0)
                    else
                        (if (cand.token == draft_tok) 1.0 else 0.0);
                    p.* = @max(0.0, p.* - q_c);
                    res_sum += p.*;
                }
                var corrected = scratch.candidates.items[0].token;
                if (res_sum > 0.0) {
                    const u_res = rng.nextUniformF64() * res_sum;
                    var cum: f64 = 0.0;
                    for (scratch.candidates.items[0..m], scratch.probs.items[0..m]) |cand, p| {
                        cum += p;
                        if (u_res < cum) {
                            corrected = cand.token;
                            break;
                        }
                        corrected = cand.token;
                    }
                }
                out_tokens[i] = corrected;
                return .{ .accepted = accepted, .emitted = accepted + 1 };
            }
        }
    }

    const bonus_row = target_logits_rows[k];
    if (shaped) applyPenaltiesAndBias(bonus_row, s, &round_hist);
    const bonus_tok = try sample(gpa, bonus_row, s, rng, scratch);
    out_tokens[k] = bonus_tok;
    return .{ .accepted = k, .emitted = k + 1 };
}

// ── Unit Tests (Philox KAT, Filter Ordering, Logprobs, Penalties, Verify) ────

test "qs_sampler: Philox4x32-10 matches Random123 KAT vectors" {
    const testing = std.testing;
    const z = Philox4x32.block(.{ 0, 0, 0, 0 }, .{ 0, 0 });
    try testing.expectEqualSlices(u32, &.{ 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 }, &z);

    const m = Philox4x32.block(
        .{ 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff },
        .{ 0xffff_ffff, 0xffff_ffff },
    );
    try testing.expectEqualSlices(u32, &.{ 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd }, &m);
}

test "qs_sampler (B3/N7): top_p = 0 is greedy rank 0, never full-vocab sampling" {
    const testing = std.testing;
    const logits = [_]f32{ 1.0, 2.5, 2.0, 1.5 };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(12345);

    const s: abi.Sampling = .{ .temperature = 0.7, .top_p = 0.0 };
    const m = try buildDistribution(testing.allocator, &logits, s, &scratch);
    try testing.expectEqual(@as(usize, 1), m);
    try testing.expectEqual(@as(u32, 1), scratch.candidates.items[0].token);
    try testing.expectApproxEqAbs(@as(f64, 1.0), scratch.probs.items[0], 1e-12);

    for (0..50) |_| {
        const tok = try sample(testing.allocator, &logits, s, &rng, &scratch);
        try testing.expectEqual(@as(u32, 1), tok);
    }
}

test "qs_sampler (N7): top_p runs before min_p (matches mlx-serve)" {
    const testing = std.testing;
    // Probabilities after temperature=1: [0.45, 0.40, 0.10, 0.05]
    // top_p = 0.88 (exclusive scan: [0, 0.45, 0.85, 0.95] -> keeps {0, 1, 2})
    // min_p = 0.15 (0.15 * 0.45 = 0.0675 -> all three {0, 1, 2} survive)
    // Renormalized: [0.45/0.95, 0.40/0.95, 0.10/0.95] = [0.473684, 0.421053, 0.105263]
    const logits = [_]f32{ @log(@as(f32, 0.45)), @log(@as(f32, 0.40)), @log(@as(f32, 0.10)), @log(@as(f32, 0.05)) };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);

    const s: abi.Sampling = .{ .temperature = 1.0, .top_p = 0.88, .min_p = 0.15 };
    const m = try buildDistribution(testing.allocator, &logits, s, &scratch);
    try testing.expectEqual(@as(usize, 3), m);
    try testing.expectEqual(@as(u32, 0), scratch.candidates.items[0].token);
    try testing.expectEqual(@as(u32, 1), scratch.candidates.items[1].token);
    try testing.expectEqual(@as(u32, 2), scratch.candidates.items[2].token);
    try testing.expectApproxEqAbs(@as(f64, 0.45 / 0.95), scratch.probs.items[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0.40 / 0.95), scratch.probs.items[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f64, 0.10 / 0.95), scratch.probs.items[2], 1e-5);
}

test "qs_sampler (N7): verifySpeculative with invalid q(draft)=0 never redraws rejected draft" {
    const testing = std.testing;
    const base_r0 = [_]f32{ @log(@as(f32, 0.40)), @log(@as(f32, 0.35)), @log(@as(f32, 0.25)) };
    const base_r1 = [_]f32{ 1.0, 2.0, 3.0 };
    const q0_zero = [_]f32{ 0.0, 0.5, 0.5 }; // q(draft=0) == 0.0 (invalid / underflowed)
    const q_rows = [_][]const f32{&q0_zero};

    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(2026);

    var accepts: usize = 0;
    var rejects: usize = 0;
    for (0..2000) |_| {
        var r0 = base_r0;
        var r1 = base_r1;
        const rows = [_][]f32{ &r0, &r1 };
        var out: [2]u32 = undefined;
        const res = try verifySpeculative(
            testing.allocator,
            &.{0},
            &q_rows,
            &rows,
            .{ .temperature = 1.0 },
            &hist,
            &rng,
            &scratch,
            &out,
        );
        if (res.accepted == 1) {
            accepts += 1;
            try testing.expectEqual(@as(u32, 0), out[0]);
        } else {
            rejects += 1;
            // Rejected draft token 0 MUST NEVER be redrawn from the residual!
            try testing.expect(out[0] != 0);
        }
    }
    try testing.expect(accepts > 600 and accepts < 1000); // ~0.40 * 2000 = 800
    try testing.expect(rejects > 1000);
}

test "qs_sampler: all-NaN logits fail closed with NonFiniteLogits" {
    const testing = std.testing;
    const nan_logits = [_]f32{ std.math.nan(f32), std.math.nan(f32) };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(1);

    try testing.expectError(error.NonFiniteLogits, sample(testing.allocator, &nan_logits, .{ .temperature = 1.0 }, &rng, &scratch));
    try testing.expectError(error.NonFiniteLogits, sample(testing.allocator, &nan_logits, .{ .temperature = 1.0, .top_k = 2 }, &rng, &scratch));
}

test "qs_sampler (R2-1/N9): +inf followed by finite, min_p alone, and top_k alone" {
    const testing = std.testing;
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = Philox4x32.init(55);

    // [+inf, 1.0] with top_p < 1 MUST select token 0 (+inf), never overwritten by trailing finite 1.0.
    const inf_logits = [_]f32{ std.math.inf(f32), 1.0, 2.0 };
    const m_inf = try buildDistribution(testing.allocator, &inf_logits, .{ .temperature = 1.0, .top_p = 0.5 }, &scratch);
    try testing.expectEqual(@as(usize, 1), m_inf);
    try testing.expectEqual(@as(u32, 0), scratch.candidates.items[0].token);
    try testing.expectEqual(@as(u32, 0), try sample(testing.allocator, &inf_logits, .{ .temperature = 1.0, .top_p = 0.5 }, &rng, &scratch));

    // min_p alone (top_p = 1.0, top_k = 0): probs [0.50, 0.30, 0.15, 0.05], min_p = 0.25 -> thresh 0.125 keeps {0, 1, 2}.
    const mp_logits = [_]f32{ @log(@as(f32, 0.50)), @log(@as(f32, 0.30)), @log(@as(f32, 0.15)), @log(@as(f32, 0.05)) };
    const m_mp = try buildDistribution(testing.allocator, &mp_logits, .{ .temperature = 1.0, .top_p = 1.0, .min_p = 0.25 }, &scratch);
    try testing.expectEqual(@as(usize, 3), m_mp);
    try testing.expectEqual(@as(u32, 0), scratch.candidates.items[0].token);
    try testing.expectEqual(@as(u32, 1), scratch.candidates.items[1].token);
    try testing.expectEqual(@as(u32, 2), scratch.candidates.items[2].token);

    // top_k = 2 alone with tie on rank 2 (ascending token id wins: token 1 beats token 3).
    const tk_logits = [_]f32{ 1.0, 2.0, 3.0, 2.0 };
    const m_tk = try buildDistribution(testing.allocator, &tk_logits, .{ .temperature = 1.0, .top_k = 2, .top_p = 1.0 }, &scratch);
    try testing.expectEqual(@as(usize, 2), m_tk);
    try testing.expectEqual(@as(u32, 2), scratch.candidates.items[0].token);
    try testing.expectEqual(@as(u32, 1), scratch.candidates.items[1].token);
}

test "qs_sampler: penalties, logit_bias, and computeLogprob exact math + tie-break" {
    const testing = std.testing;
    var hist: TokenHistory = .{};
    defer hist.deinit(testing.allocator);
    try hist.record(testing.allocator, 0);
    try hist.record(testing.allocator, 0);
    try hist.record(testing.allocator, 1);

    const biases = [_]abi.Bias{.{ .token = 2, .bias = 1.5 }};
    const s: abi.Sampling = .{
        .repeat_penalty = 2.0,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.25,
        .logit_bias = abi.span(abi.Bias, &biases),
    };
    var logits = [_]f32{ 4.0, -2.0, 1.0, 0.0 };
    applyPenaltiesAndBias(&logits, s, &hist);
    // tok 0 (count=2, >0): 4/2 - (0.5 + 0.25*2) = 2.0 - 1.0 = 1.0
    try testing.expectApproxEqAbs(@as(f32, 1.0), logits[0], 1e-6);
    // tok 1 (count=1, <=0): -2*2 - (0.5 + 0.25*1) = -4.0 - 0.75 = -4.75
    try testing.expectApproxEqAbs(@as(f32, -4.75), logits[1], 1e-6);
    // tok 2 (bias +1.5): 1.0 + 1.5 = 2.5
    try testing.expectApproxEqAbs(@as(f32, 2.5), logits[2], 1e-6);

    // computeLogprob with tie-break (ascending token id)
    const raw = [_]f32{ 2.0, 2.0, 0.0 };
    var top_buf: [2]abi.Bias = undefined;
    const lp = computeLogprob(&raw, 1, &top_buf);
    const expected_lse: f32 = 2.0 + @as(f32, @floatCast(@log(2.0 + @exp(-2.0))));
    try testing.expectApproxEqAbs(2.0 - expected_lse, lp.logprob, 1e-5);
    const top = abi.items(abi.Bias, lp.top);
    try testing.expectEqual(@as(usize, 2), top.len);
    try testing.expectEqual(@as(u32, 0), top[0].token);
    try testing.expectEqual(@as(u32, 1), top[1].token);
}

test "qs_sampler: verifySpeculative empirical distribution matches target p (point-mass and full q)" {
    const testing = std.testing;
    const target_p = [_]f64{ 0.15, 0.55, 0.30 };
    const base_r0 = [_]f32{ @log(@as(f32, 0.15)), @log(@as(f32, 0.55)), @log(@as(f32, 0.30)) };
    const base_r1 = [_]f32{ 0.0, 1.0, 0.0 };
    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);

    // Case 1: point-mass draft (token 0, p=0.15 -> mostly rejects, residual covers {1,2}).
    {
        var rng = Philox4x32.init(777);
        var counts = [_]f64{ 0, 0, 0 };
        const n_trials: usize = 6000;
        for (0..n_trials) |_| {
            var r0 = base_r0;
            var r1 = base_r1;
            const rows = [_][]f32{ &r0, &r1 };
            var out: [2]u32 = undefined;
            _ = try verifySpeculative(testing.allocator, &.{0}, null, &rows, .{ .temperature = 1.0 }, &hist, &rng, &scratch, &out);
            counts[out[0]] += 1.0;
        }
        var chi2: f64 = 0.0;
        for (0..3) |i| {
            const exp_c = target_p[i] * @as(f64, @floatFromInt(n_trials));
            chi2 += (counts[i] - exp_c) * (counts[i] - exp_c) / exp_c;
        }
        try testing.expect(chi2 < 18.0); // df=2, p < 1e-4 threshold is 18.42
    }

    // Case 2: full drafter distribution q = [0.70, 0.20, 0.10] (strongly mismatched with p -> high rejection).
    {
        const q_dist = [_]f32{ 0.70, 0.20, 0.10 };
        const q_rows = [_][]const f32{&q_dist};
        var rng = Philox4x32.init(888);
        var draft_rng = Philox4x32.init(999);
        var counts = [_]f64{ 0, 0, 0 };
        const n_trials: usize = 6000;
        for (0..n_trials) |_| {
            const u = draft_rng.nextUniformF64();
            const d_tok: u32 = if (u < 0.70) 0 else if (u < 0.90) 1 else 2;
            var r0 = base_r0;
            var r1 = base_r1;
            const rows = [_][]f32{ &r0, &r1 };
            var out: [2]u32 = undefined;
            _ = try verifySpeculative(testing.allocator, &.{d_tok}, &q_rows, &rows, .{ .temperature = 1.0 }, &hist, &rng, &scratch, &out);
            counts[out[0]] += 1.0;
        }
        var chi2: f64 = 0.0;
        for (0..3) |i| {
            const exp_c = target_p[i] * @as(f64, @floatFromInt(n_trials));
            chi2 += (counts[i] - exp_c) * (counts[i] - exp_c) / exp_c;
        }
        try testing.expect(chi2 < 18.0);
    }
}
