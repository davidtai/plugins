//! Kernel-level GPU parity tests for Quicksilver composable swaps (`gpu-q4h8: comp ...`).
//!
//! Synthetic tensors only (no model weights, no servers, no timing).
//!
//! Rounding & parity contract:
//! - MLX stand-ins (`MTP-01` linear, `MOE-02` GEMV, `KIT-02`, `DRF-10`, `DRF-11`, `DRF-02`, `DRF-01`)
//!   MUST match the hand kernel bit-for-bit (`expectEqualSlices`, 0 ULP) in MLX math order
//!   (`QUICKSILVER_MATH_ORDER=mlx` in both Stock MLX and Zero-MLX runs).
//! - `MTP-01` routed Q4 MoE drops two BF16 rounding points vs the MLX `gather_qmm` chain, so it MUST
//!   refuse (`engageCount == 0`) in MLX math order, and is verified against a CPU F64 reference in
//!   fast math order.
//! - QS-native swaps (`DRF-04` fused SwiGLU, `MOE-02` fused router top-k) and fast-order runs are
//!   verified against CPU F64 references within the single declared, derived tolerance table below.
//! - Every test proves the composed path actually executed via `composable.engageCountForTest(sw)`
//!   (`0` on OFF calls, `> 0` on ON calls) and checks 0-ULP repeat determinism.

const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const cmm = @import("common.zig");
const composable = @import("composable.zig");
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const native_cache = @import("native_cache.zig");
const dflash2 = @import("dflash2.zig");

/// Single centralized table of derived tolerances for QS-native swaps and fast-order paths.
/// All MLX stand-ins in MLX math order use strict 0-ULP `expectEqualSlices` instead of this table.
const CompTolerances = struct {
    /// DRF-04 fused SwiGLU (`silu(gate) * up`, inputs in `[-2.5, 2.5]`):
    /// BF16 output rounding is `<= 0.5 * 2^-7 * |ref|` plus Metal fast `exp` (`<= 2^-11` rel).
    /// Worst-case error vs exact CPU F64 reference is bounded by `1` BF16 ULP (`2^-7 * |ref| + 2^-10`).
    const drf04_swiglu_rel: f32 = 1.0 / 128.0; // 2^-7 (1 BF16 ULP)
    const drf04_swiglu_abs: f32 = 1.0 / 1024.0; // 2^-10 floor near zero

    /// MOE-02 fused router top-k normalized probabilities in `[0, 1]`:
    /// Softmax F32 `exp` + top-k renorm rounded to BF16 has worst-case rounding error `<= 2^-7` (1 BF16 ULP).
    const moe02_score_cpu_abs: f32 = 1.0 / 128.0; // 0.0078125

    /// MOE-02 shared_expert_gate BF16 dot product (`K=2048`, `|x|<=0.25`, `|w|<=0.12`, `|y| ~ 1.4`):
    /// BF16 output rounding at `|y| <= 4` is `2^-6 = 0.015625`; bound `0.02` vs CPU F64 reference.
    const moe02_sg_raw_cpu_abs: f32 = 0.02;

    /// DRF-10 RMSNorm in fast math order (`fast::rsqrt` relative error `<= 2^-12` + BF16 rounding `<= 2^-8`):
    /// Bounded by `1` BF16 ULP vs exact CPU F64 reference rounded to BF16.
    const drf10_fast_cpu_max_ulp: u32 = 1;

    /// Fast-order BF16 GEMM (`MOE-02` GEMV / `DRF-02`, `K=2048`, `|x|<=0.25`, `|w|<=0.12`):
    /// Tiled accumulation reordering + BF16 output rounding (`ulp(2.0) = 0.015625`): bound `0.02` vs CPU F64.
    const bf16_gemm_fast_cpu_abs: f32 = 0.02;

    /// Fast-order Q4-G64 linear (`MTP-01` linear / `DRF-01` under `fast_lossless` INT8 NAX QMM):
    /// Activation INT8 block quantization step (`max|x|/127 ~ 0.002`) over `K <= 10240` (`rms ~ 0.025`):
    /// bound `0.15` vs exact CPU F64 dequantized dot product.
    const q4_linear_fast_cpu_abs: f32 = 0.15;

    /// Fast-order MTP-01 routed Q4 MoE (`groupedLinear -> SwiGLU -> groupedLinear -> combine`):
    /// Two BF16-rounded Q4 GEMMs (`gu` and `down`) + SwiGLU + weighted F32 combine (`|y| <= 2.0`):
    /// bound `0.05` vs exact CPU F64 dequantized MoE reference.
    const mtp01_routed_q4_fast_cpu_abs: f32 = 0.05;
};

fn makeRandBf16(seed: u64, shape: []const c_int, scale: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    const buf = try std.heap.c_allocator.alloc(f32, total);
    defer std.heap.c_allocator.free(buf);
    for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
    const f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f_arr);
    var bf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(bf));
    return bf;
}

fn readBf16Bits(arr: mlx.mlx_array, s: mlx.mlx_stream) ![]u16 {
    var c_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_a);
    try mlx.check(mlx.mlx_contiguous(&c_a, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c_a));
    const n = mlx.mlx_array_size(c_a);
    const ptr = mlx.mlx_array_data_bfloat16(c_a) orelse return error.Unreadable;
    const out = try std.heap.c_allocator.alloc(u16, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readU32Slice(arr: mlx.mlx_array, s: mlx.mlx_stream) ![]u32 {
    var c_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_a);
    try mlx.check(mlx.mlx_contiguous(&c_a, arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c_a));
    const n = mlx.mlx_array_size(c_a);
    const ptr = mlx.mlx_array_data_uint32(c_a) orelse return error.Unreadable;
    const out = try std.heap.c_allocator.alloc(u32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

fn readInt32Slice(arr: mlx.mlx_array, s: mlx.mlx_stream) ![]i32 {
    var c_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_a);
    try mlx.check(mlx.mlx_contiguous(&c_a, arr, false, s));
    var i_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(i_a);
    if (mlx.mlx_array_dtype(c_a) == .int32) {
        try mlx.check(mlx.mlx_array_set(&i_a, c_a));
    } else {
        try mlx.check(mlx.mlx_astype(&i_a, c_a, .int32, s));
    }
    try mlx.check(mlx.mlx_array_eval(i_a));
    const n = mlx.mlx_array_size(i_a);
    const ptr = mlx.mlx_array_data_int32(i_a) orelse return error.Unreadable;
    const out = try std.heap.c_allocator.alloc(i32, n);
    @memcpy(out, ptr[0..n]);
    return out;
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7f80_0000) == 0x7f80_0000) {
        return @truncate((bits >> 16) | if ((bits & 0x007f_ffff) != 0) @as(u32, 0x0040) else @as(u32, 0));
    }
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn maxAbsDiffBf16(a: []const u16, b: []const u16) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(bf16ToF32(x) - bf16ToF32(y));
        if (d > m) m = d;
    }
    return m;
}

fn maxAbsDiffBf16F64(a: []const u16, ref: []const f64) f32 {
    var m: f32 = 0;
    for (a, ref) |x, r| {
        const d: f32 = @floatCast(@abs(@as(f64, bf16ToF32(x)) - r));
        if (d > m) m = d;
    }
    return m;
}

fn maxUlpDiffBf16(a: []const u16, b: []const u16) u32 {
    var m: u32 = 0;
    for (a, b) |x, y| {
        if (x == y) continue;
        const ox: i32 = if ((x & 0x8000) != 0) -@as(i32, x & 0x7fff) else @as(i32, x & 0x7fff);
        const oy: i32 = if ((y & 0x8000) != 0) -@as(i32, y & 0x7fff) else @as(i32, y & 0x7fff);
        const d: u32 = @intCast(@abs(ox - oy));
        if (d > m) m = d;
    }
    return m;
}

/// CPU F64 reference for BF16 `x @ w_kn` (`x [M, K]`, `w_kn [K, N]` -> `out [M, N]`).
fn cpuBf16MatmulNnF64(x_bits: []const u16, w_bits: []const u16, m: usize, k: usize, n: usize) ![]f64 {
    const out = try std.heap.c_allocator.alloc(f64, m * n);
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                acc += @as(f64, bf16ToF32(x_bits[mi * k + ki])) * @as(f64, bf16ToF32(w_bits[ki * n + ni]));
            }
            out[mi * n + ni] = acc;
        }
    }
    return out;
}

/// CPU F64 reference for Q4-G64 affine matmul (`x [M, K]`, `w_q [N, K/8]`, `scales/biases [N, K/64]`).
fn cpuQ4G64LinearF64(
    x_bits: []const u16,
    w_q: []const u32,
    scales: []const u16,
    biases: []const u16,
    m: usize,
    n: usize,
    k: usize,
) ![]f64 {
    const words_per_row = k / 8;
    const ng = k / 64;
    const out = try std.heap.c_allocator.alloc(f64, m * n);
    for (0..m) |mi| {
        const x_row = x_bits[mi * k .. (mi + 1) * k];
        for (0..n) |ni| {
            const w_row = w_q[ni * words_per_row .. (ni + 1) * words_per_row];
            const s_row = scales[ni * ng .. (ni + 1) * ng];
            const b_row = biases[ni * ng .. (ni + 1) * ng];
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                const g = ki / 64;
                const q: u32 = (w_row[ki / 8] >> @intCast((ki % 8) * 4)) & 0xf;
                const wv = @as(f64, @floatFromInt(q)) * @as(f64, bf16ToF32(s_row[g])) + @as(f64, bf16ToF32(b_row[g]));
                acc += @as(f64, bf16ToF32(x_row[ki])) * wv;
            }
            out[mi * n + ni] = acc;
        }
    }
    return out;
}

/// CPU F64 reference for softmax + top-k (descending score, strict lowest-index tie-break) + renorm.
fn cpuMoeRouteTopKF64(
    logits_bits: []const u16,
    m: usize,
    e: usize,
    topk: usize,
) !struct { ids: []i32, scores: []f64 } {
    const ids = try std.heap.c_allocator.alloc(i32, m * topk);
    errdefer std.heap.c_allocator.free(ids);
    const scores = try std.heap.c_allocator.alloc(f64, m * topk);
    errdefer std.heap.c_allocator.free(scores);
    const probs = try std.heap.c_allocator.alloc(f64, e);
    defer std.heap.c_allocator.free(probs);
    const used = try std.heap.c_allocator.alloc(bool, e);
    defer std.heap.c_allocator.free(used);

    for (0..m) |mi| {
        const row = logits_bits[mi * e .. (mi + 1) * e];
        var max_v: f64 = -std.math.inf(f64);
        for (row) |b| {
            const v: f64 = bf16ToF32(b);
            if (v > max_v) max_v = v;
        }
        var sum_e: f64 = 0.0;
        for (row, 0..) |b, ei| {
            const ev = @exp(@as(f64, bf16ToF32(b)) - max_v);
            probs[ei] = ev;
            sum_e += ev;
        }
        for (probs) |*p| p.* /= sum_e;
        @memset(used, false);

        var top_sum: f64 = 0.0;
        for (0..topk) |ti| {
            var best_idx: usize = 0;
            var best_val: f64 = -std.math.inf(f64);
            for (0..e) |ei| {
                if (used[ei]) continue;
                // Strict `>` guarantees lowest-index tie-breaking.
                if (probs[ei] > best_val) {
                    best_val = probs[ei];
                    best_idx = ei;
                }
            }
            used[best_idx] = true;
            ids[mi * topk + ti] = @intCast(best_idx);
            scores[mi * topk + ti] = best_val;
            top_sum += best_val;
        }
        for (0..topk) |ti| scores[mi * topk + ti] /= top_sum;
    }
    return .{ .ids = ids, .scores = scores };
}

/// CPU F64 reference for routed Q4-G64 MoE (`groupedLinear -> SwiGLU -> groupedLinear -> weighted sum`).
fn cpuRoutedQ4MoeF64(
    x_bits: []const u16,
    ids: []const i32,
    scores_bits: []const u16,
    gu_w: []const u32,
    gu_s: []const u16,
    gu_b: []const u16,
    dn_w: []const u32,
    dn_s: []const u16,
    dn_b: []const u16,
    m: usize,
    topk: usize,
    k: usize,
    inter: usize,
) ![]f64 {
    const out = try std.heap.c_allocator.alloc(f64, m * k);
    @memset(out, 0.0);
    const act = try std.heap.c_allocator.alloc(f64, inter);
    defer std.heap.c_allocator.free(act);

    const gu_words = k / 8;
    const gu_ng = k / 64;
    const dn_words = inter / 8;
    const dn_ng = inter / 64;

    for (0..m) |mi| {
        const x_row = x_bits[mi * k .. (mi + 1) * k];
        for (0..topk) |ti| {
            const eid: usize = @intCast(ids[mi * topk + ti]);
            const sc: f64 = bf16ToF32(scores_bits[mi * topk + ti]);
            for (0..inter) |ii| {
                // Gate row `ii` and Up row `inter + ii` in `[E, 2*inter, K]`.
                const g_en = eid * (2 * inter) + ii;
                const u_en = eid * (2 * inter) + inter + ii;
                var g_acc: f64 = 0.0;
                var u_acc: f64 = 0.0;
                for (0..k) |ki| {
                    const g = ki / 64;
                    const sh: u5 = @intCast((ki % 8) * 4);
                    const gq: u32 = (gu_w[g_en * gu_words + ki / 8] >> sh) & 0xf;
                    const uq: u32 = (gu_w[u_en * gu_words + ki / 8] >> sh) & 0xf;
                    const gw = @as(f64, @floatFromInt(gq)) * @as(f64, bf16ToF32(gu_s[g_en * gu_ng + g])) + @as(f64, bf16ToF32(gu_b[g_en * gu_ng + g]));
                    const uw = @as(f64, @floatFromInt(uq)) * @as(f64, bf16ToF32(gu_s[u_en * gu_ng + g])) + @as(f64, bf16ToF32(gu_b[u_en * gu_ng + g]));
                    const xv: f64 = bf16ToF32(x_row[ki]);
                    g_acc += xv * gw;
                    u_acc += xv * uw;
                }
                act[ii] = (g_acc / (1.0 + @exp(-g_acc))) * u_acc;
            }
            for (0..k) |ki| {
                const d_en = eid * k + ki;
                var d_acc: f64 = 0.0;
                for (0..inter) |ii| {
                    const g = ii / 64;
                    const sh: u5 = @intCast((ii % 8) * 4);
                    const dq: u32 = (dn_w[d_en * dn_words + ii / 8] >> sh) & 0xf;
                    const dw = @as(f64, @floatFromInt(dq)) * @as(f64, bf16ToF32(dn_s[d_en * dn_ng + g])) + @as(f64, bf16ToF32(dn_b[d_en * dn_ng + g]));
                    d_acc += act[ii] * dw;
                }
                out[mi * k + ki] += d_acc * sc;
            }
        }
    }
    return out;
}

test "gpu-q4h8: comp MTP-01 q4 linear and grouped MoE match hand path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const mlx_order = composable.isMlxMathOrder();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    // 1. Q4-G64 affine linear on MTP shapes (3D, M in {1, 4}).
    const k: c_int = 2048;
    const n: c_int = 512;
    const w_bf = try makeRandBf16(1001, &[_]c_int{ n, k }, 0.15, s);
    defer _ = mlx.mlx_array_free(w_bf);
    var qw = try h8l.quantizeBf16ToQ4(w_bf, 4, 64, s);
    defer qw.deinit();
    const lw: h8l.LinearWeight = .{ .q4 = qw };

    const qw_u32 = try readU32Slice(qw.w, s);
    defer std.heap.c_allocator.free(qw_u32);
    const qs_u16 = try readBf16Bits(qw.scales, s);
    defer std.heap.c_allocator.free(qs_u16);
    const qb_u16 = try readBf16Bits(qw.biases, s);
    defer std.heap.c_allocator.free(qb_u16);

    for ([_]c_int{ 1, 4 }) |m| {
        const x = try makeRandBf16(1100 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, k }, 0.35, s);
        defer _ = mlx.mlx_array_free(x);

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.mtp01, false);
        const y_hand = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_hand);
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.mtp01));

        _ = composable.setOverrideForTest(.mtp01, true);
        const y_comp1 = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_comp1);
        const y_comp2 = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_comp2);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.mtp01));

        const b_hand = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(b_hand);
        const b_comp1 = try readBf16Bits(y_comp1, s);
        defer std.heap.c_allocator.free(b_comp1);
        const b_comp2 = try readBf16Bits(y_comp2, s);
        defer std.heap.c_allocator.free(b_comp2);

        // Repeat determinism must be 0-ULP bit-for-bit identical.
        try testing.expectEqualSlices(u16, b_comp1, b_comp2);
        if (mlx_order) {
            try testing.expectEqualSlices(u16, b_hand, b_comp1);
            std.debug.print("comp MTP-01 linear (mlx-exact) M={d} N={d} K={d}: max_ulp=0 engaged=2\n", .{ m, n, k });
        } else {
            const x_bits = try readBf16Bits(x, s);
            defer std.heap.c_allocator.free(x_bits);
            const cpu_ref = try cpuQ4G64LinearF64(x_bits, qw_u32, qs_u16, qb_u16, @intCast(m), @intCast(n), @intCast(k));
            defer std.heap.c_allocator.free(cpu_ref);
            const cpu_abs = maxAbsDiffBf16F64(b_comp1, cpu_ref);
            std.debug.print("comp MTP-01 linear (fast) M={d} N={d} K={d}: cpu_abs={d:.6} engaged=2\n", .{ m, n, k, cpu_abs });
            try testing.expect(cpu_abs <= CompTolerances.q4_linear_fast_cpu_abs);
        }
    }

    // 2. Q4-G64 routed MoE (`forwardRoutedQ4`: groupedLinear -> SwiGLU -> groupedLinear -> combine).
    // Uses M in {1, 4}, E=16, topk=8 so the M=4/topk=8 case stays active as the regression test for
    // quicksilver-ai/quicksilver#261 (mlx_gather_qmm 4D broadcast indexing on Zero-MLX).
    const e: c_int = 16;
    const moe_k: c_int = 256;
    const inter: c_int = 128;
    const topk: c_int = 8;
    const gu_bf = try makeRandBf16(2001, &[_]c_int{ e, inter * 2, moe_k }, 0.12, s);
    defer _ = mlx.mlx_array_free(gu_bf);
    const dn_bf = try makeRandBf16(2002, &[_]c_int{ e, moe_k, inter }, 0.12, s);
    defer _ = mlx.mlx_array_free(dn_bf);

    const q_gs = mlx.mlx_optional_int.some(64);
    const q_bits = mlx.mlx_optional_int.some(4);
    var gu_tr = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_tr);
    try mlx.check(mlx.mlx_quantize(&gu_tr, gu_bf, q_gs, q_bits, "affine", .{ .ctx = null }, s));
    var dn_tr = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_tr);
    try mlx.check(mlx.mlx_quantize(&dn_tr, dn_bf, q_gs, q_bits, "affine", .{ .ctx = null }, s));

    var q4_experts: @FieldType(h8m.RoutedExperts, "q4") = .{
        .gate_up_w = mlx.mlx_array_new(),
        .gate_up_s = mlx.mlx_array_new(),
        .gate_up_b = mlx.mlx_array_new(),
        .down_w = mlx.mlx_array_new(),
        .down_s = mlx.mlx_array_new(),
        .down_b = mlx.mlx_array_new(),
        .bits = 4,
        .group_size = 64,
    };
    defer {
        cmm.freeArr(&q4_experts.gate_up_w);
        cmm.freeArr(&q4_experts.gate_up_s);
        cmm.freeArr(&q4_experts.gate_up_b);
        cmm.freeArr(&q4_experts.down_w);
        cmm.freeArr(&q4_experts.down_s);
        cmm.freeArr(&q4_experts.down_b);
    }
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.gate_up_w, gu_tr, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.gate_up_s, gu_tr, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.gate_up_b, gu_tr, 2));
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.down_w, dn_tr, 0));
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.down_s, dn_tr, 1));
    try mlx.check(mlx.mlx_vector_array_get(&q4_experts.down_b, dn_tr, 2));

    const gu_w_h = try readU32Slice(q4_experts.gate_up_w, s);
    defer std.heap.c_allocator.free(gu_w_h);
    const gu_s_h = try readBf16Bits(q4_experts.gate_up_s, s);
    defer std.heap.c_allocator.free(gu_s_h);
    const gu_b_h = try readBf16Bits(q4_experts.gate_up_b, s);
    defer std.heap.c_allocator.free(gu_b_h);
    const dn_w_h = try readU32Slice(q4_experts.down_w, s);
    defer std.heap.c_allocator.free(dn_w_h);
    const dn_s_h = try readBf16Bits(q4_experts.down_s, s);
    defer std.heap.c_allocator.free(dn_s_h);
    const dn_b_h = try readBf16Bits(q4_experts.down_b, s);
    defer std.heap.c_allocator.free(dn_b_h);

    for ([_]c_int{ 1, 4 }) |m| {
        const x = try makeRandBf16(2100 + @as(u64, @intCast(m)), &[_]c_int{ m, moe_k }, 0.3, s);
        defer _ = mlx.mlx_array_free(x);

        const n_pairs: usize = @intCast(m * topk);
        const ids_host = try std.heap.c_allocator.alloc(i32, n_pairs);
        defer std.heap.c_allocator.free(ids_host);
        const sc_host = try std.heap.c_allocator.alloc(f32, n_pairs);
        defer std.heap.c_allocator.free(sc_host);
        for (0..@intCast(m)) |mi| {
            var sum_w: f32 = 0;
            for (0..@intCast(topk)) |ti| {
                ids_host[mi * @as(usize, @intCast(topk)) + ti] = @intCast((mi * 3 + ti * 2) % @as(usize, @intCast(e)));
                const wv: f32 = 1.0 / @as(f32, @floatFromInt(ti + 2));
                sc_host[mi * @as(usize, @intCast(topk)) + ti] = wv;
                sum_w += wv;
            }
            for (0..@intCast(topk)) |ti| sc_host[mi * @as(usize, @intCast(topk)) + ti] /= sum_w;
        }
        const inds = mlx.mlx_array_new_data(ids_host.ptr, &[_]c_int{ m, topk }, 2, .int32);
        defer _ = mlx.mlx_array_free(inds);
        const scores_f32 = mlx.mlx_array_new_data(sc_host.ptr, &[_]c_int{ m, topk }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf);
        try mlx.check(mlx.mlx_astype(&scores_bf, scores_f32, .bfloat16, s));

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.mtp01, true);
        const y_comp1 = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, moe_k, inter, s);
        defer _ = mlx.mlx_array_free(y_comp1);
        const y_comp2 = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, moe_k, inter, s);
        defer _ = mlx.mlx_array_free(y_comp2);

        const b_comp1 = try readBf16Bits(y_comp1, s);
        defer std.heap.c_allocator.free(b_comp1);
        const b_comp2 = try readBf16Bits(y_comp2, s);
        defer std.heap.c_allocator.free(b_comp2);
        try testing.expectEqualSlices(u16, b_comp1, b_comp2);

        if (mlx_order) {
            // Must refuse in MLX math order because fused SwiGLU/combine drops two BF16 rounding points.
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.mtp01));
            _ = composable.setOverrideForTest(.mtp01, false);
            const y_hand = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, moe_k, inter, s);
            defer _ = mlx.mlx_array_free(y_hand);
            const b_hand = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(b_hand);
            try testing.expectEqualSlices(u16, b_hand, b_comp1);
            std.debug.print("comp MTP-01 routedQ4 (mlx-refused) M={d} E={d} topk={d}: engaged=0 exact_hand_fallback=yes\n", .{ m, e, topk });
            continue;
        }

        // Fast math order: must engage and match exact CPU F64 dequantized MoE reference.
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.mtp01));
        const x_bits = try readBf16Bits(x, s);
        defer std.heap.c_allocator.free(x_bits);
        const sc_bits = try readBf16Bits(scores_bf, s);
        defer std.heap.c_allocator.free(sc_bits);
        const cpu_ref = try cpuRoutedQ4MoeF64(
            x_bits,
            ids_host,
            sc_bits,
            gu_w_h,
            gu_s_h,
            gu_b_h,
            dn_w_h,
            dn_s_h,
            dn_b_h,
            @intCast(m),
            @intCast(topk),
            @intCast(moe_k),
            @intCast(inter),
        );
        defer std.heap.c_allocator.free(cpu_ref);
        const cpu_abs = maxAbsDiffBf16F64(b_comp1, cpu_ref);
        try testing.expect(cpu_abs <= CompTolerances.mtp01_routed_q4_fast_cpu_abs);

        // Tracking quicksilver-ai/quicksilver#261: on Zero-MLX, the hand path (`mlx_gather_qmm`)
        // currently sets `has_lhs_idx = 0` instead of `2` for 4D `[M,1,1,K]` broadcast at M > 1.
        // Once quicksilver-ai/quicksilver#261 lands, remove the `!kit.zeroMlxEnabled() or m == 1`
        // guard below so M=4/topk=8 compares directly against the Zero-MLX hand path too.
        if (!kit.zeroMlxEnabled() or m == 1) {
            composable.resetEngageCountsForTest();
            _ = composable.setOverrideForTest(.mtp01, false);
            const y_hand = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, moe_k, inter, s);
            defer _ = mlx.mlx_array_free(y_hand);
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.mtp01));
            const b_hand = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(b_hand);
            const hand_abs = maxAbsDiffBf16(b_hand, b_comp1);
            std.debug.print("comp MTP-01 routedQ4 (fast) M={d} E={d} topk={d}: cpu_abs={d:.6} hand_abs={d:.6} engaged=2\n", .{ m, e, topk, cpu_abs, hand_abs });
            try testing.expect(hand_abs <= CompTolerances.mtp01_routed_q4_fast_cpu_abs);
        } else {
            // M=4/topk=8 Zero-MLX regression guard for quicksilver-ai/quicksilver#261:
            // composed path (`qs.llm.Step.groupedLinear`, `has_lhs_idx=2`) matches CPU F64 reference
            // AND is 0-ULP row-invariant with M=1 composed slices.
            const row_len: usize = @intCast(moe_k);
            const st2 = [_]c_int{ 1, 1 };
            for (0..@intCast(m)) |mi| {
                const mi_c: c_int = @intCast(mi);
                var x1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x1);
                try mlx.check(mlx.mlx_slice(&x1, x, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, moe_k }, 2, &st2, 2, s));
                var inds1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inds1);
                try mlx.check(mlx.mlx_slice(&inds1, inds, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, topk }, 2, &st2, 2, s));
                var sc1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc1);
                try mlx.check(mlx.mlx_slice(&sc1, scores_bf, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, topk }, 2, &st2, 2, s));
                _ = composable.setOverrideForTest(.mtp01, true);
                const yc1 = try h8m.forwardRoutedQ4(x1, inds1, sc1, &q4_experts, moe_k, inter, s);
                defer _ = mlx.mlx_array_free(yc1);
                const bc1 = try readBf16Bits(yc1, s);
                defer std.heap.c_allocator.free(bc1);
                try testing.expectEqualSlices(u16, bc1, b_comp1[mi * row_len .. (mi + 1) * row_len]);
            }
            std.debug.print("comp MTP-01 routedQ4 (fast, #261 guard) M={d} E={d} topk={d}: cpu_abs={d:.6} row_ulp=0 engaged=2\n", .{ m, e, topk, cpu_abs });
        }
    }
}

test "gpu-q4h8: comp MOE-02 dense bf16 router gemv, top-k, and layer route+gate match hand and CPU ref" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const mlx_order = composable.isMlxMathOrder();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const k_in: c_int = 2048;
    const e: c_int = 256;
    const topk: c_int = 8;

    const w_kn = try makeRandBf16(3001, &[_]c_int{ k_in, e }, 0.12, s);
    defer _ = mlx.mlx_array_free(w_kn);
    const w_sg = try makeRandBf16(3002, &[_]c_int{ k_in, 1 }, 0.12, s);
    defer _ = mlx.mlx_array_free(w_sg);
    const router_lw: h8l.LinearWeight = .{ .bf16 = w_kn };
    const sg_lw: h8l.LinearWeight = .{ .bf16 = w_sg };

    const w_kn_bits = try readBf16Bits(w_kn, s);
    defer std.heap.c_allocator.free(w_kn_bits);
    const w_sg_bits = try readBf16Bits(w_sg, s);
    defer std.heap.c_allocator.free(w_sg_bits);

    for ([_]c_int{ 1, 4, 16, 32 }) |m| {
        const x = try makeRandBf16(3100 + @as(u64, @intCast(m)), &[_]c_int{ m, k_in }, 0.25, s);
        defer _ = mlx.mlx_array_free(x);
        const x_bits = try readBf16Bits(x, s);
        defer std.heap.c_allocator.free(x_bits);

        // 1. Dense BF16 router GEMV (MLX stand-in: 0-ULP exact in MLX order; CPU F64 ref in fast order).
        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.moe02, false);
        var logits_hand = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_hand);
        try mlx.check(mlx.mlx_matmul(&logits_hand, x, w_kn, s));
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.moe02));

        _ = composable.setOverrideForTest(.moe02, true);
        const logits_comp1 = (try composable.bf16LinearNn(.moe02, x, w_kn, s)) orelse return error.ComposableNotEngaged;
        defer _ = mlx.mlx_array_free(logits_comp1);
        const logits_comp2 = (try composable.bf16LinearNn(.moe02, x, w_kn, s)) orelse return error.ComposableNotEngaged;
        defer _ = mlx.mlx_array_free(logits_comp2);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.moe02));

        const bh = try readBf16Bits(logits_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(logits_comp1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(logits_comp2, s);
        defer std.heap.c_allocator.free(bc2);
        try testing.expectEqualSlices(u16, bc1, bc2);

        if (mlx_order) {
            try testing.expectEqualSlices(u16, bh, bc1);
            std.debug.print("comp MOE-02 gemv (mlx-exact) M={d} K={d} E={d}: max_ulp=0 engaged=2\n", .{ m, k_in, e });
        } else {
            const cpu_logits = try cpuBf16MatmulNnF64(x_bits, w_kn_bits, @intCast(m), @intCast(k_in), @intCast(e));
            defer std.heap.c_allocator.free(cpu_logits);
            const cpu_abs = maxAbsDiffBf16F64(bc1, cpu_logits);
            std.debug.print("comp MOE-02 gemv (fast) M={d} K={d} E={d}: cpu_abs={d:.6} engaged=2\n", .{ m, k_in, e, cpu_abs });
            try testing.expect(cpu_abs <= CompTolerances.bf16_gemm_fast_cpu_abs);
        }

        // 2. Softmax + top-k + renorm (`h8m.routeTopK`): QS-native vs CPU F64 ref with ORDERED ids.
        const cpu_rt = try cpuMoeRouteTopKF64(bh, @intCast(m), @intCast(e), @intCast(topk));
        defer std.heap.c_allocator.free(cpu_rt.ids);
        defer std.heap.c_allocator.free(cpu_rt.scores);
        const cpu_rt_comp = try cpuMoeRouteTopKF64(bc1, @intCast(m), @intCast(e), @intCast(topk));
        defer std.heap.c_allocator.free(cpu_rt_comp.ids);
        defer std.heap.c_allocator.free(cpu_rt_comp.scores);

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.moe02, true);
        const rt_c1 = try h8m.routeTopK(logits_hand, topk, .bfloat16, null, s);
        defer _ = mlx.mlx_array_free(rt_c1.inds);
        defer _ = mlx.mlx_array_free(rt_c1.scores);
        defer cmm.freeArr(&@constCast(&rt_c1.gate_logit).*);
        const rt_c2 = try h8m.routeTopK(logits_hand, topk, .bfloat16, null, s);
        defer _ = mlx.mlx_array_free(rt_c2.inds);
        defer _ = mlx.mlx_array_free(rt_c2.scores);
        defer cmm.freeArr(&@constCast(&rt_c2.gate_logit).*);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.moe02));

        const ic1 = try readInt32Slice(rt_c1.inds, s);
        defer std.heap.c_allocator.free(ic1);
        const ic2 = try readInt32Slice(rt_c2.inds, s);
        defer std.heap.c_allocator.free(ic2);
        const sc1 = try readBf16Bits(rt_c1.scores, s);
        defer std.heap.c_allocator.free(sc1);
        const sc2 = try readBf16Bits(rt_c2.scores, s);
        defer std.heap.c_allocator.free(sc2);

        // Repeat determinism and EXACT ORDERED expert IDs against CPU F64 reference.
        try testing.expectEqualSlices(i32, ic1, ic2);
        try testing.expectEqualSlices(u16, sc1, sc2);
        try testing.expectEqualSlices(i32, cpu_rt.ids, ic1);
        const sc_cpu_abs = maxAbsDiffBf16F64(sc1, cpu_rt.scores);
        std.debug.print("comp MOE-02 routeTopK M={d} E={d} K={d}: ordered_ids_exact=yes score_cpu_abs={d:.6} engaged=2\n", .{ m, e, topk, sc_cpu_abs });
        try testing.expect(sc_cpu_abs <= CompTolerances.moe02_score_cpu_abs);

        // 3. Layer-level `routeLayerBf16WithGate` (tests fused router bypass + `inds`, `scores`, `sg_raw`).
        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.moe02, false);
        const lr_hand = try h8m.routeLayerBf16WithGate(x, &router_lw, &sg_lw, topk, e, .bfloat16, null, true, true, s);
        defer _ = mlx.mlx_array_free(lr_hand.inds);
        defer _ = mlx.mlx_array_free(lr_hand.scores);
        defer _ = mlx.mlx_array_free(lr_hand.sg_raw);
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.moe02));

        _ = composable.setOverrideForTest(.moe02, true);
        const lr_comp = try h8m.routeLayerBf16WithGate(x, &router_lw, &sg_lw, topk, e, .bfloat16, null, true, true, s);
        defer _ = mlx.mlx_array_free(lr_comp.inds);
        defer _ = mlx.mlx_array_free(lr_comp.scores);
        defer _ = mlx.mlx_array_free(lr_comp.sg_raw);
        // Must engage BOTH bf16LinearNn (router GEMV) and moeRouteTopK.
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.moe02));

        const l_ic = try readInt32Slice(lr_comp.inds, s);
        defer std.heap.c_allocator.free(l_ic);
        const l_sc = try readBf16Bits(lr_comp.scores, s);
        defer std.heap.c_allocator.free(l_sc);
        const l_sg_c = try readBf16Bits(lr_comp.sg_raw, s);
        defer std.heap.c_allocator.free(l_sg_c);
        const l_sg_h = try readBf16Bits(lr_hand.sg_raw, s);
        defer std.heap.c_allocator.free(l_sg_h);

        try testing.expectEqualSlices(i32, cpu_rt_comp.ids, l_ic);
        try testing.expect(maxAbsDiffBf16F64(l_sc, cpu_rt_comp.scores) <= CompTolerances.moe02_score_cpu_abs);

        const cpu_sg = try cpuBf16MatmulNnF64(x_bits, w_sg_bits, @intCast(m), @intCast(k_in), 1);
        defer std.heap.c_allocator.free(cpu_sg);
        const sg_cpu_abs = maxAbsDiffBf16F64(l_sg_c, cpu_sg);
        const sg_hand_abs = maxAbsDiffBf16(l_sg_h, l_sg_c);
        std.debug.print("comp MOE-02 layer route+gate M={d}: ordered_ids_exact=yes sg_cpu_abs={d:.6} sg_hand_abs={d:.6} engaged=2\n", .{ m, sg_cpu_abs, sg_hand_abs });
        try testing.expect(sg_cpu_abs <= CompTolerances.moe02_sg_raw_cpu_abs);
        try testing.expect(sg_hand_abs <= CompTolerances.moe02_sg_raw_cpu_abs);
    }

    // 4. Deterministic lowest-index tie-breaking check on equal logits.
    const tie_vals = try std.heap.c_allocator.alloc(f32, @intCast(e));
    defer std.heap.c_allocator.free(tie_vals);
    for (tie_vals, 0..) |*v, idx| {
        v.* = if (idx >= 10 and idx < 22) 2.5 else -1.0;
    }
    const tie_f32 = mlx.mlx_array_new_data(tie_vals.ptr, &[_]c_int{ 1, e }, 2, .float32);
    defer _ = mlx.mlx_array_free(tie_f32);
    var tie_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tie_bf);
    try mlx.check(mlx.mlx_astype(&tie_bf, tie_f32, .bfloat16, s));

    composable.resetEngageCountsForTest();
    _ = composable.setOverrideForTest(.moe02, true);
    const rt_tie = try h8m.routeTopK(tie_bf, topk, .bfloat16, null, s);
    defer _ = mlx.mlx_array_free(rt_tie.inds);
    defer _ = mlx.mlx_array_free(rt_tie.scores);
    try testing.expectEqual(@as(u64, 1), composable.engageCountForTest(.moe02));
    const tie_ids = try readInt32Slice(rt_tie.inds, s);
    defer std.heap.c_allocator.free(tie_ids);
    try testing.expectEqualSlices(i32, &[_]i32{ 10, 11, 12, 13, 14, 15, 16, 17 }, tie_ids);
}

test "gpu-q4h8: comp KIT-02 contiguous 4D kvAppendPairBf16 matches hand path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const abi = kit.abi.plugin;

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const hkv: c_int = 2;
    const head_dim: c_int = 256;

    const hand_cache = try native_cache.NativeSlotCache.init(std.heap.c_allocator, 1);
    defer hand_cache.deinit();
    const comp1_cache = try native_cache.NativeSlotCache.init(std.heap.c_allocator, 1);
    defer comp1_cache.deinit();
    const comp2_cache = try native_cache.NativeSlotCache.init(std.heap.c_allocator, 1);
    defer comp2_cache.deinit();

    const abi_s: abi.Stream = .{ .ctx = s.ctx };
    const chunks = [_]c_int{ 128, 1, 4, 150 };
    var total_len: c_int = 0;

    for (chunks, 0..) |chunk_s, ci| {
        total_len += chunk_s;
        const k_chunk = try makeRandBf16(4000 + @as(u64, ci) * 2, &[_]c_int{ 1, hkv, chunk_s, head_dim }, 0.5, s);
        defer _ = mlx.mlx_array_free(k_chunk);
        const v_chunk = try makeRandBf16(4001 + @as(u64, ci) * 2, &[_]c_int{ 1, hkv, chunk_s, head_dim }, 0.5, s);
        defer _ = mlx.mlx_array_free(v_chunk);

        composable.resetEngageCountsForTest();
        var v_hand: abi.KvView = .{};
        defer native_cache.NativeSlotCache.ops.release(&v_hand);
        _ = composable.setOverrideForTest(.kit02, false);
        try testing.expectEqual(
            abi.Verdict.ok,
            native_cache.NativeSlotCache.ops.append(@ptrCast(hand_cache), 0, .{ .ctx = k_chunk.ctx }, .{ .ctx = v_chunk.ctx }, 0, abi_s, &v_hand),
        );
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.kit02));

        var v_c1: abi.KvView = .{};
        defer native_cache.NativeSlotCache.ops.release(&v_c1);
        var v_c2: abi.KvView = .{};
        defer native_cache.NativeSlotCache.ops.release(&v_c2);
        _ = composable.setOverrideForTest(.kit02, true);
        try testing.expectEqual(
            abi.Verdict.ok,
            native_cache.NativeSlotCache.ops.append(@ptrCast(comp1_cache), 0, .{ .ctx = k_chunk.ctx }, .{ .ctx = v_chunk.ctx }, 0, abi_s, &v_c1),
        );
        try testing.expectEqual(
            abi.Verdict.ok,
            native_cache.NativeSlotCache.ops.append(@ptrCast(comp2_cache), 0, .{ .ctx = k_chunk.ctx }, .{ .ctx = v_chunk.ctx }, 0, abi_s, &v_c2),
        );
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.kit02));

        const kh = try readBf16Bits(.{ .ctx = v_hand.k.ctx }, s);
        defer std.heap.c_allocator.free(kh);
        const vh = try readBf16Bits(.{ .ctx = v_hand.v.ctx }, s);
        defer std.heap.c_allocator.free(vh);

        const kc1 = try readBf16Bits(.{ .ctx = v_c1.k.ctx }, s);
        defer std.heap.c_allocator.free(kc1);
        const vc1 = try readBf16Bits(.{ .ctx = v_c1.v.ctx }, s);
        defer std.heap.c_allocator.free(vc1);

        const kc2 = try readBf16Bits(.{ .ctx = v_c2.k.ctx }, s);
        defer std.heap.c_allocator.free(kc2);
        const vc2 = try readBf16Bits(.{ .ctx = v_c2.v.ctx }, s);
        defer std.heap.c_allocator.free(vc2);

        try testing.expectEqual(@as(usize, @intCast(hkv * total_len * head_dim)), kc1.len);
        // 0-ULP bit-for-bit parity vs hand path and repeat determinism.
        try testing.expectEqualSlices(u16, kh, kc1);
        try testing.expectEqualSlices(u16, vh, vc1);
        try testing.expectEqualSlices(u16, kc1, kc2);
        try testing.expectEqualSlices(u16, vc1, vc2);
        std.debug.print("comp KIT-02 chunk S={d} total_len={d}: K_ulp=0 V_ulp=0 engaged=2\n", .{ chunk_s, total_len });
    }
}

test "gpu-q4h8: comp DRF-04 fused SwiGLU matches CPU F64 reference within derived tolerance" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const inter: c_int = 6144;
    const inter_u: usize = @intCast(inter);
    for ([_]c_int{ 1, 8, 64, 512 }) |m| {
        const gu = try makeRandBf16(5000 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, inter * 2 }, 2.5, s);
        defer _ = mlx.mlx_array_free(gu);
        const gu_bits = try readBf16Bits(gu, s);
        defer std.heap.c_allocator.free(gu_bits);

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.drf04, false);
        const y_hand = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_hand);
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf04));

        _ = composable.setOverrideForTest(.drf04, true);
        const y_c1 = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_c2);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.drf04));

        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);
        try testing.expectEqualSlices(u16, bc1, bc2);

        // QS-native kernel: verify every element against exact CPU F64 `silu(gate) * up`.
        var worst_ratio: f32 = 0;
        var max_abs: f32 = 0;
        for (0..@intCast(m)) |mi| {
            const row_in = gu_bits[mi * (2 * inter_u) .. (mi + 1) * (2 * inter_u)];
            const row_out = bc1[mi * inter_u .. (mi + 1) * inter_u];
            for (0..inter_u) |ii| {
                const g: f64 = bf16ToF32(row_in[ii]);
                const u: f64 = bf16ToF32(row_in[inter_u + ii]);
                const ref: f64 = (g / (1.0 + @exp(-g))) * u;
                const got: f64 = bf16ToF32(row_out[ii]);
                const err_v: f32 = @floatCast(@abs(got - ref));
                const bound: f32 = CompTolerances.drf04_swiglu_rel * @as(f32, @floatCast(@abs(ref))) + CompTolerances.drf04_swiglu_abs;
                if (err_v > max_abs) max_abs = err_v;
                const ratio = err_v / bound;
                if (ratio > worst_ratio) worst_ratio = ratio;
                try testing.expect(err_v <= bound);
            }
        }
        std.debug.print("comp DRF-04 swiglu M={d} I={d}: cpu_max_abs={d:.6} max_err_over_bound={d:.3} engaged=2\n", .{ m, inter, max_abs, worst_ratio });
    }
}

test "gpu-q4h8: comp DRF-10 rmsNorm matches cmm.rmsNorm (mlx-exact) and CPU F64 (fast)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const mlx_order = composable.isMlxMathOrder();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const eps: f32 = 1e-6;
    const h: c_int = 2048;
    const w_h = try makeRandBf16(6001, &[_]c_int{h}, 1.5, s);
    defer _ = mlx.mlx_array_free(w_h);
    const w_h_bits = try readBf16Bits(w_h, s);
    defer std.heap.c_allocator.free(w_h_bits);

    for ([_]c_int{ 1, 8, 64, 512 }) |m| {
        const x = try makeRandBf16(6100 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, h }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.drf10, false);
        const y_hand = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_hand);
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf10));

        _ = composable.setOverrideForTest(.drf10, true);
        const y_c1 = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_c2);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.drf10));

        const bh = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);
        try testing.expectEqualSlices(u16, bc1, bc2);

        if (mlx_order) {
            try testing.expectEqualSlices(u16, bh, bc1);
            std.debug.print("comp DRF-10 rmsNorm (mlx-exact) M={d} H={d}: max_ulp=0 engaged=2\n", .{ m, h });
        } else {
            const x_bits = try readBf16Bits(x, s);
            defer std.heap.c_allocator.free(x_bits);
            const h_u: usize = @intCast(h);
            var max_cpu_ulp: u32 = 0;
            for (0..@intCast(m)) |mi| {
                const row = x_bits[mi * h_u .. (mi + 1) * h_u];
                var sq_sum: f64 = 0.0;
                for (row) |b| {
                    const v: f64 = bf16ToF32(b);
                    sq_sum += v * v;
                }
                const inv = 1.0 / @sqrt(sq_sum / @as(f64, @floatFromInt(h_u)) + @as(f64, eps));
                for (0..h_u) |hi| {
                    const ref_bf = f32ToBf16Rne(@floatCast(@as(f64, bf16ToF32(row[hi])) * inv * @as(f64, bf16ToF32(w_h_bits[hi]))));
                    const du = maxUlpDiffBf16(&.{ref_bf}, bc1[mi * h_u + hi .. mi * h_u + hi + 1]);
                    if (du > max_cpu_ulp) max_cpu_ulp = du;
                }
            }
            std.debug.print("comp DRF-10 rmsNorm (fast) M={d} H={d}: cpu_max_ulp={d} engaged=2\n", .{ m, h, max_cpu_ulp });
            try testing.expect(max_cpu_ulp <= CompTolerances.drf10_fast_cpu_max_ulp);
        }
    }

    // 4D head RMSNorm shape `[1, 16, 16, 128]`.
    const hd: c_int = 128;
    const w_hd = try makeRandBf16(6201, &[_]c_int{hd}, 1.5, s);
    defer _ = mlx.mlx_array_free(w_hd);
    const x4 = try makeRandBf16(6202, &[_]c_int{ 1, 16, 16, hd }, 2.0, s);
    defer _ = mlx.mlx_array_free(x4);

    composable.resetEngageCountsForTest();
    _ = composable.setOverrideForTest(.drf10, false);
    const y4_h = try dflash2.dflashRmsNormForTest(x4, w_hd, eps, s);
    defer _ = mlx.mlx_array_free(y4_h);
    try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf10));
    _ = composable.setOverrideForTest(.drf10, true);
    const y4_c = try dflash2.dflashRmsNormForTest(x4, w_hd, eps, s);
    defer _ = mlx.mlx_array_free(y4_c);
    try testing.expectEqual(@as(u64, 1), composable.engageCountForTest(.drf10));

    const b4h = try readBf16Bits(y4_h, s);
    defer std.heap.c_allocator.free(b4h);
    const b4c = try readBf16Bits(y4_c, s);
    defer std.heap.c_allocator.free(b4c);
    if (mlx_order) {
        try testing.expectEqualSlices(u16, b4h, b4c);
        std.debug.print("comp DRF-10 rmsNorm 4D (mlx-exact) [1,16,16,128]: max_ulp=0 engaged=1\n", .{});
    } else {
        const ulp4 = maxUlpDiffBf16(b4h, b4c);
        std.debug.print("comp DRF-10 rmsNorm 4D (fast) [1,16,16,128]: max_ulp={d} engaged=1\n", .{ulp4});
        try testing.expect(ulp4 <= CompTolerances.drf10_fast_cpu_max_ulp);
    }
}

test "gpu-q4h8: comp DRF-11 embedTake matches mlx_take_axis" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const vocab: c_int = 4096;
    const h: c_int = 2048;
    const table = try makeRandBf16(7001, &[_]c_int{ vocab, h }, 1.0, s);
    defer _ = mlx.mlx_array_free(table);

    for ([_]c_int{ 1, 8, 64, 512 }) |m| {
        const ids_host = try std.heap.c_allocator.alloc(i32, @intCast(m));
        defer std.heap.c_allocator.free(ids_host);
        var prng = std.Random.DefaultPrng.init(7100 + @as(u64, @intCast(m)));
        for (ids_host) |*v| v.* = @intCast(prng.random().intRangeLessThan(u32, 0, @intCast(vocab)));

        const ids = mlx.mlx_array_new_data(ids_host.ptr, &[_]c_int{m}, 1, .int32);
        defer _ = mlx.mlx_array_free(ids);

        composable.resetEngageCountsForTest();
        _ = composable.setOverrideForTest(.drf11, false);
        const y_hand = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_hand);
        try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf11));

        _ = composable.setOverrideForTest(.drf11, true);
        const y_c1 = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_c2);
        try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.drf11));

        const bh = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);

        // 0-ULP bit-for-bit exact gather.
        try testing.expectEqualSlices(u16, bh, bc1);
        try testing.expectEqualSlices(u16, bc1, bc2);
        std.debug.print("comp DRF-11 embedTake M={d} V={d} H={d}: max_ulp=0 engaged=2\n", .{ m, vocab, h });
    }
}

test "gpu-q4h8: comp DRF-02 bf16 small linears match hand path (mlx-exact) and CPU F64 (fast)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const mlx_order = composable.isMlxMathOrder();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const k: c_int = 2048;
    for ([_]c_int{ 256, 512 }) |n| {
        const w_kn = try makeRandBf16(8000 + @as(u64, @intCast(n)), &[_]c_int{ k, n }, 0.12, s);
        defer _ = mlx.mlx_array_free(w_kn);
        const lw: h8l.LinearWeight = .{ .bf16 = w_kn };
        const w_bits = try readBf16Bits(w_kn, s);
        defer std.heap.c_allocator.free(w_bits);

        for ([_]c_int{ 1, 8, 12, 64 }) |m| {
            const x = try makeRandBf16(8100 + @as(u64, @intCast(n * 100 + m)), &[_]c_int{ 1, m, k }, 0.25, s);
            defer _ = mlx.mlx_array_free(x);

            composable.resetEngageCountsForTest();
            _ = composable.setOverrideForTest(.drf02, false);
            const y_hand = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_hand);
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf02));

            _ = composable.setOverrideForTest(.drf02, true);
            const y_c1 = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c1);
            const y_c2 = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c2);
            try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.drf02));

            const bh = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(bh);
            const bc1 = try readBf16Bits(y_c1, s);
            defer std.heap.c_allocator.free(bc1);
            const bc2 = try readBf16Bits(y_c2, s);
            defer std.heap.c_allocator.free(bc2);
            try testing.expectEqualSlices(u16, bc1, bc2);

            if (mlx_order) {
                try testing.expectEqualSlices(u16, bh, bc1);
                std.debug.print("comp DRF-02 bf16 (mlx-exact) M={d} N={d} K={d}: max_ulp=0 engaged=2\n", .{ m, n, k });
            } else {
                const x_bits = try readBf16Bits(x, s);
                defer std.heap.c_allocator.free(x_bits);
                const cpu_ref = try cpuBf16MatmulNnF64(x_bits, w_bits, @intCast(m), @intCast(k), @intCast(n));
                defer std.heap.c_allocator.free(cpu_ref);
                const cpu_abs = maxAbsDiffBf16F64(bc1, cpu_ref);
                std.debug.print("comp DRF-02 bf16 (fast) M={d} N={d} K={d}: cpu_abs={d:.6} engaged=2\n", .{ m, n, k, cpu_abs });
                try testing.expect(cpu_abs <= CompTolerances.bf16_gemm_fast_cpu_abs);
            }
        }
    }
}

test "gpu-q4h8: comp DRF-01 dflash2 q4_g64 linears, isolation from MTP-01, and row-inv refusal" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const mlx_order = composable.isMlxMathOrder();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();
    const prev_row_inv = dflash2.setQ4RowInvOverrideForTest(1); // explicit OFF ('0')
    defer _ = dflash2.setQ4RowInvOverrideForTest(prev_row_inv);

    const ShapeSpec = struct { k: c_int, n: c_int, context: bool };
    const specs = [_]ShapeSpec{
        .{ .k = 2048, .n = 2560, .context = false }, // q_proj / kv_proj
        .{ .k = 2048, .n = 12288, .context = false }, // gate_up_proj
        .{ .k = 6144, .n = 2048, .context = false }, // mlp_down
        .{ .k = 10240, .n = 2048, .context = true }, // fc (5 layers * 2048 -> 2048)
    };

    for (specs, 0..) |sp, si| {
        const w_bf = try makeRandBf16(9000 + @as(u64, si), &[_]c_int{ sp.n, sp.k }, 0.12, s);
        defer _ = mlx.mlx_array_free(w_bf);
        var qw = try h8l.quantizeBf16ToQ4(w_bf, 4, 64, s);
        defer qw.deinit();
        const lw: h8l.LinearWeight = .{ .q4 = qw };

        const x64 = try makeRandBf16(9100 + @as(u64, si), &[_]c_int{ 1, 64, sp.k }, 0.25, s);
        defer _ = mlx.mlx_array_free(x64);
        const st3 = [_]c_int{ 1, 1, 1 };

        // Isolation & row-inv refusal checks on the first shape.
        if (si == 0) {
            var x8 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x8);
            try mlx.check(mlx.mlx_slice(&x8, x64, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 8, sp.k }, 3, &st3, 3, s));

            // MTP-01=1 must NOT leak into DFlash2 Q4 linears (even with row-inv OFF or ON).
            composable.resetEngageCountsForTest();
            _ = composable.setOverrideForTest(.mtp01, true);
            _ = composable.setOverrideForTest(.drf01, false);
            const y_iso = try dflash2.matmulDflashDraftForTest(x8, &lw, s);
            defer _ = mlx.mlx_array_free(y_iso);
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.mtp01));
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf01));
            _ = composable.setOverrideForTest(.mtp01, false);

            // With row-invariant mode ON (`mode=3` => ctx+draft), DRF-01 MUST refuse (`engaged == 0`).
            _ = dflash2.setQ4RowInvOverrideForTest(3);
            composable.resetEngageCountsForTest();
            _ = composable.setOverrideForTest(.drf01, true);
            const y_ri_draft = try dflash2.matmulDflashDraftForTest(x8, &lw, s);
            defer _ = mlx.mlx_array_free(y_ri_draft);
            const y_ri_ctx = try dflash2.matmulDflashContextForTest(x8, &lw, s);
            defer _ = mlx.mlx_array_free(y_ri_ctx);
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf01));
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.mtp01));
            _ = dflash2.setQ4RowInvOverrideForTest(1); // restore OFF
            std.debug.print("comp DRF-01 isolation & row-inv refusal: mtp01_leak=0 drf01_row_inv_refused=yes\n", .{});
        }

        for ([_]c_int{ 1, 8, 16, 64 }) |m| {
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_slice(&x, x64, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m, sp.k }, 3, &st3, 3, s));

            composable.resetEngageCountsForTest();
            _ = composable.setOverrideForTest(.drf01, false);
            const y_hand = if (sp.context)
                try dflash2.matmulDflashContextForTest(x, &lw, s)
            else
                try dflash2.matmulDflashDraftForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_hand);
            try testing.expectEqual(@as(u64, 0), composable.engageCountForTest(.drf01));

            _ = composable.setOverrideForTest(.drf01, true);
            const y_c1 = if (sp.context)
                try dflash2.matmulDflashContextForTest(x, &lw, s)
            else
                try dflash2.matmulDflashDraftForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c1);
            const y_c2 = if (sp.context)
                try dflash2.matmulDflashContextForTest(x, &lw, s)
            else
                try dflash2.matmulDflashDraftForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c2);
            try testing.expectEqual(@as(u64, 2), composable.engageCountForTest(.drf01));

            const bh = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(bh);
            const bc1 = try readBf16Bits(y_c1, s);
            defer std.heap.c_allocator.free(bc1);
            const bc2 = try readBf16Bits(y_c2, s);
            defer std.heap.c_allocator.free(bc2);
            try testing.expectEqualSlices(u16, bc1, bc2);

            if (mlx_order) {
                try testing.expectEqualSlices(u16, bh, bc1);
                std.debug.print("comp DRF-01 q4 (mlx-exact) M={d} N={d} K={d}: max_ulp=0 engaged=2\n", .{ m, sp.n, sp.k });
            } else {
                // Fast math order: compare against CPU F64 dequantized dot product on first row + hand bound.
                const qw_u32 = try readU32Slice(qw.w, s);
                defer std.heap.c_allocator.free(qw_u32);
                const qs_u16 = try readBf16Bits(qw.scales, s);
                defer std.heap.c_allocator.free(qs_u16);
                const qb_u16 = try readBf16Bits(qw.biases, s);
                defer std.heap.c_allocator.free(qb_u16);
                const x_bits = try readBf16Bits(x, s);
                defer std.heap.c_allocator.free(x_bits);
                // Check row 0 against exact CPU F64 reference and full batch against hand bound.
                const cpu_r0 = try cpuQ4G64LinearF64(x_bits[0..@intCast(sp.k)], qw_u32, qs_u16, qb_u16, 1, @intCast(sp.n), @intCast(sp.k));
                defer std.heap.c_allocator.free(cpu_r0);
                const cpu_abs = maxAbsDiffBf16F64(bc1[0..@intCast(sp.n)], cpu_r0);
                const hand_abs = maxAbsDiffBf16(bh, bc1);
                std.debug.print("comp DRF-01 q4 (fast) M={d} N={d} K={d}: cpu_r0_abs={d:.6} hand_abs={d:.6} engaged=2\n", .{ m, sp.n, sp.k, cpu_abs, hand_abs });
                try testing.expect(cpu_abs <= CompTolerances.q4_linear_fast_cpu_abs);
                try testing.expect(hand_abs <= CompTolerances.q4_linear_fast_cpu_abs);
            }
        }
    }
}
