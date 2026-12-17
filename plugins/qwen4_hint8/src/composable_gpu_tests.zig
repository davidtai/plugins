//! Kernel-level GPU parity tests for Quicksilver composable swaps (`gpu-q4h8: comp ...`).
//!
//! Synthetic tensors only (no model weights, no servers, no timing). Each test compares the
//! hand-rolled kernel (`MLX_SERVE_QWEN4_COMP_<ID>=0`) against the Quicksilver composable path
//! (`=1`) on Qwen4 shapes and checks repeat determinism across two identical runs.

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

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn maxAbsDiffBf16(a: []const u16, b: []const u16) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(bf16ToF32(x) - bf16ToF32(y));
        if (d > m) m = d;
    }
    return m;
}

fn maxUlpDiffBf16(a: []const u16, b: []const u16) u32 {
    var m: u32 = 0;
    for (a, b) |x, y| {
        if (x == y) continue;
        // Signed-magnitude ordered mapping for bf16 ULP distance.
        const ox: i32 = if ((x & 0x8000) != 0) -@as(i32, x & 0x7fff) else @as(i32, x & 0x7fff);
        const oy: i32 = if ((y & 0x8000) != 0) -@as(i32, y & 0x7fff) else @as(i32, y & 0x7fff);
        const d: u32 = @intCast(@abs(ox - oy));
        if (d > m) m = d;
    }
    return m;
}

test "gpu-q4h8: comp MTP-01 q4 linear and grouped MoE match hand path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    // 1. Q4-G64 affine linear on MTP shapes (2D and 3D, M in {1, 4}).
    const k: c_int = 2048;
    const n: c_int = 512;
    const w_bf = try makeRandBf16(1001, &[_]c_int{ n, k }, 0.15, s);
    defer _ = mlx.mlx_array_free(w_bf);
    var qw = try h8l.quantizeBf16ToQ4(w_bf, 4, 64, s);
    defer qw.deinit();
    const lw: h8l.LinearWeight = .{ .q4 = qw };

    for ([_]c_int{ 1, 4 }) |m| {
        const x = try makeRandBf16(1100 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, k }, 0.35, s);
        defer _ = mlx.mlx_array_free(x);

        _ = composable.setOverrideForTest(.mtp01, false);
        const y_hand = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_hand);

        _ = composable.setOverrideForTest(.mtp01, true);
        const y_comp1 = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_comp1);
        const y_comp2 = try h8l.matmul(x, &lw, null, s);
        defer _ = mlx.mlx_array_free(y_comp2);

        const b_hand = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(b_hand);
        const b_comp1 = try readBf16Bits(y_comp1, s);
        defer std.heap.c_allocator.free(b_comp1);
        const b_comp2 = try readBf16Bits(y_comp2, s);
        defer std.heap.c_allocator.free(b_comp2);

        // Repeat determinism must be 0-ULP bit-for-bit identical.
        try testing.expectEqualSlices(u16, b_comp1, b_comp2);
        const max_abs = maxAbsDiffBf16(b_hand, b_comp1);
        const max_ulp = maxUlpDiffBf16(b_hand, b_comp1);
        std.debug.print("comp MTP-01 linear M={d} N={d} K={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, n, k, max_abs, max_ulp });
        try testing.expect(max_ulp <= 1);
    }

    // 2. Q4-G64 routed MoE (`forwardRoutedQ4`: groupedLinear -> SwiGLU -> groupedLinear -> combine).
    const e: c_int = 16;
    const inter: c_int = 512;
    const topk: c_int = 8;
    const gu_bf = try makeRandBf16(2001, &[_]c_int{ e, inter * 2, k }, 0.12, s);
    defer _ = mlx.mlx_array_free(gu_bf);
    const dn_bf = try makeRandBf16(2002, &[_]c_int{ e, k, inter }, 0.12, s);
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

    for ([_]c_int{ 1, 4 }) |m| {
        const x = try makeRandBf16(2100 + @as(u64, @intCast(m)), &[_]c_int{ m, k }, 0.3, s);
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

        _ = composable.setOverrideForTest(.mtp01, true);
        const y_comp1 = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, k, inter, s);
        defer _ = mlx.mlx_array_free(y_comp1);
        const y_comp2 = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, k, inter, s);
        defer _ = mlx.mlx_array_free(y_comp2);

        const b_comp1 = try readBf16Bits(y_comp1, s);
        defer std.heap.c_allocator.free(b_comp1);
        const b_comp2 = try readBf16Bits(y_comp2, s);
        defer std.heap.c_allocator.free(b_comp2);

        // Repeat determinism must be 0-ULP bit-for-bit identical.
        try testing.expectEqualSlices(u16, b_comp1, b_comp2);

        if (!kit.zeroMlxEnabled() or m == 1) {
            _ = composable.setOverrideForTest(.mtp01, false);
            const y_hand = try h8m.forwardRoutedQ4(x, inds, scores_bf, &q4_experts, k, inter, s);
            defer _ = mlx.mlx_array_free(y_hand);
            const b_hand = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(b_hand);

            const max_abs = maxAbsDiffBf16(b_hand, b_comp1);
            const max_ulp = maxUlpDiffBf16(b_hand, b_comp1);
            std.debug.print("comp MTP-01 routedQ4 M={d} E={d} topk={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, e, topk, max_abs, max_ulp });
            try testing.expect(max_abs < 0.05);
        } else {
            // Verify M>1 row invariance against M=1 hand+comp rows (independent of mlx_gather_qmm
            // 4D broadcast indexing on the legacy Zero-MLX path).
            const row_len: usize = @intCast(k);
            const st2 = [_]c_int{ 1, 1 };
            var max_row_abs: f32 = 0;
            for (0..@intCast(m)) |mi| {
                const mi_c: c_int = @intCast(mi);
                var x1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x1);
                try mlx.check(mlx.mlx_slice(&x1, x, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, k }, 2, &st2, 2, s));
                var inds1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inds1);
                try mlx.check(mlx.mlx_slice(&inds1, inds, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, topk }, 2, &st2, 2, s));
                var sc1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sc1);
                try mlx.check(mlx.mlx_slice(&sc1, scores_bf, &[_]c_int{ mi_c, 0 }, 2, &[_]c_int{ mi_c + 1, topk }, 2, &st2, 2, s));

                _ = composable.setOverrideForTest(.mtp01, true);
                const yc1 = try h8m.forwardRoutedQ4(x1, inds1, sc1, &q4_experts, k, inter, s);
                defer _ = mlx.mlx_array_free(yc1);
                const bc1 = try readBf16Bits(yc1, s);
                defer std.heap.c_allocator.free(bc1);
                try testing.expectEqualSlices(u16, bc1, b_comp1[mi * row_len .. (mi + 1) * row_len]);

                _ = composable.setOverrideForTest(.mtp01, false);
                const yh1 = try h8m.forwardRoutedQ4(x1, inds1, sc1, &q4_experts, k, inter, s);
                defer _ = mlx.mlx_array_free(yh1);
                const bh1 = try readBf16Bits(yh1, s);
                defer std.heap.c_allocator.free(bh1);
                const d = maxAbsDiffBf16(bh1, bc1);
                if (d > max_row_abs) max_row_abs = d;
            }
            std.debug.print("comp MTP-01 routedQ4 (Zero-MLX row-inv) M={d} E={d} topk={d}: max_row_abs={d:.6} row_ulp=0\n", .{ m, e, topk, max_row_abs });
            try testing.expect(max_row_abs < 0.05);
        }
    }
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

test "gpu-q4h8: comp MOE-02 dense bf16 router gemv and moeRouteTopK match hand path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const k_in: c_int = 2048;
    const e: c_int = 256;
    const topk: c_int = 8;

    const w_kn = try makeRandBf16(3001, &[_]c_int{ k_in, e }, 0.12, s);
    defer _ = mlx.mlx_array_free(w_kn);

    for ([_]c_int{ 1, 4, 16, 32 }) |m| {
        const x = try makeRandBf16(3100 + @as(u64, @intCast(m)), &[_]c_int{ m, k_in }, 0.25, s);
        defer _ = mlx.mlx_array_free(x);

        // 1. Dense BF16 router GEMV (bf16_nn)
        var logits_hand = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_hand);
        try mlx.check(mlx.mlx_matmul(&logits_hand, x, w_kn, s));

        _ = composable.setOverrideForTest(.moe02, true);
        const logits_comp1 = (try composable.bf16LinearNn(.moe02, x, w_kn, s)) orelse return error.ComposableNotEngaged;
        defer _ = mlx.mlx_array_free(logits_comp1);
        const logits_comp2 = (try composable.bf16LinearNn(.moe02, x, w_kn, s)) orelse return error.ComposableNotEngaged;
        defer _ = mlx.mlx_array_free(logits_comp2);

        const bh = try readBf16Bits(logits_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(logits_comp1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(logits_comp2, s);
        defer std.heap.c_allocator.free(bc2);
        try testing.expectEqualSlices(u16, bc1, bc2);
        const g_abs = maxAbsDiffBf16(bh, bc1);
        const g_ulp = maxUlpDiffBf16(bh, bc1);
        std.debug.print("comp MOE-02 gemv M={d} K={d} E={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, k_in, e, g_abs, g_ulp });
        try testing.expect(g_abs < 0.05);

        // 2. Softmax + top-k + renorm router (`h8m.routeTopK`) on the same logits.
        _ = composable.setOverrideForTest(.moe02, false);
        const rt_hand = try h8m.routeTopK(logits_hand, topk, .bfloat16, null, s);
        defer _ = mlx.mlx_array_free(rt_hand.inds);
        defer _ = mlx.mlx_array_free(rt_hand.scores);
        defer cmm.freeArr(&@constCast(&rt_hand.gate_logit).*);

        _ = composable.setOverrideForTest(.moe02, true);
        const rt_c1 = try h8m.routeTopK(logits_hand, topk, .bfloat16, null, s);
        defer _ = mlx.mlx_array_free(rt_c1.inds);
        defer _ = mlx.mlx_array_free(rt_c1.scores);
        defer cmm.freeArr(&@constCast(&rt_c1.gate_logit).*);

        const rt_c2 = try h8m.routeTopK(logits_hand, topk, .bfloat16, null, s);
        defer _ = mlx.mlx_array_free(rt_c2.inds);
        defer _ = mlx.mlx_array_free(rt_c2.scores);
        defer cmm.freeArr(&@constCast(&rt_c2.gate_logit).*);

        const ih = try readInt32Slice(rt_hand.inds, s);
        defer std.heap.c_allocator.free(ih);
        const ic1 = try readInt32Slice(rt_c1.inds, s);
        defer std.heap.c_allocator.free(ic1);
        const ic2 = try readInt32Slice(rt_c2.inds, s);
        defer std.heap.c_allocator.free(ic2);

        const sh = try readBf16Bits(rt_hand.scores, s);
        defer std.heap.c_allocator.free(sh);
        const sc1 = try readBf16Bits(rt_c1.scores, s);
        defer std.heap.c_allocator.free(sc1);
        const sc2 = try readBf16Bits(rt_c2.scores, s);
        defer std.heap.c_allocator.free(sc2);

        // Repeat determinism must be bit-for-bit identical.
        try testing.expectEqualSlices(i32, ic1, ic2);
        try testing.expectEqualSlices(u16, sc1, sc2);

        // Exact top-k expert selection and score match (allow set order match if hand uses argpartition).
        const tk_u: usize = @intCast(topk);
        var max_s_ulp: u32 = 0;
        for (0..@intCast(m)) |mi| {
            const base = mi * tk_u;
            for (0..tk_u) |ti| {
                const want_id = ih[base + ti];
                var found: ?usize = null;
                for (0..tk_u) |cj| {
                    if (ic1[base + cj] == want_id) {
                        found = cj;
                        break;
                    }
                }
                const cj = found orelse return error.TestUnexpectedResult;
                const du = maxUlpDiffBf16(sh[base + ti .. base + ti + 1], sc1[base + cj .. base + cj + 1]);
                if (du > max_s_ulp) max_s_ulp = du;
            }
        }
        std.debug.print("comp MOE-02 routeTopK M={d} E={d} K={d}: exact_ids=yes max_score_ulp={d}\n", .{ m, e, topk, max_s_ulp });
        try testing.expect(max_s_ulp <= 1);
    }

    // 3. Deterministic lowest-index tie-breaking check on equal logits.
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

    _ = composable.setOverrideForTest(.moe02, true);
    const rt_tie = try h8m.routeTopK(tie_bf, topk, .bfloat16, null, s);
    defer _ = mlx.mlx_array_free(rt_tie.inds);
    defer _ = mlx.mlx_array_free(rt_tie.scores);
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

        var v_hand: abi.KvView = .{};
        defer native_cache.NativeSlotCache.ops.release(&v_hand);
        _ = composable.setOverrideForTest(.kit02, false);
        try testing.expectEqual(
            abi.Verdict.ok,
            native_cache.NativeSlotCache.ops.append(@ptrCast(hand_cache), 0, .{ .ctx = k_chunk.ctx }, .{ .ctx = v_chunk.ctx }, 0, abi_s, &v_hand),
        );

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
        std.debug.print("comp KIT-02 chunk S={d} total_len={d}: K_ulp=0 V_ulp=0\n", .{ chunk_s, total_len });
    }
}

test "gpu-q4h8: comp DRF-04 fused SwiGLU matches dflashSwigluFused" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const inter: c_int = 6144;
    for ([_]c_int{ 1, 8, 64, 512 }) |m| {
        const gu = try makeRandBf16(5000 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, inter * 2 }, 2.5, s);
        defer _ = mlx.mlx_array_free(gu);

        _ = composable.setOverrideForTest(.drf04, false);
        const y_hand = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_hand);

        _ = composable.setOverrideForTest(.drf04, true);
        const y_c1 = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashSwigluFused(gu, s);
        defer _ = mlx.mlx_array_free(y_c2);

        const bh = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);

        try testing.expectEqualSlices(u16, bc1, bc2);
        const max_abs = maxAbsDiffBf16(bh, bc1);
        const max_ulp = maxUlpDiffBf16(bh, bc1);
        std.debug.print("comp DRF-04 swiglu M={d} I={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, inter, max_abs, max_ulp });
        try testing.expect(max_ulp <= 1);
    }
}

test "gpu-q4h8: comp DRF-10 rmsNorm matches cmm.rmsNorm" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const eps: f32 = 1e-6;
    const h: c_int = 2048;
    const w_h = try makeRandBf16(6001, &[_]c_int{h}, 1.5, s);
    defer _ = mlx.mlx_array_free(w_h);

    for ([_]c_int{ 1, 8, 64, 512 }) |m| {
        const x = try makeRandBf16(6100 + @as(u64, @intCast(m)), &[_]c_int{ 1, m, h }, 2.0, s);
        defer _ = mlx.mlx_array_free(x);

        _ = composable.setOverrideForTest(.drf10, false);
        const y_hand = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_hand);

        _ = composable.setOverrideForTest(.drf10, true);
        const y_c1 = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashRmsNormForTest(x, w_h, eps, s);
        defer _ = mlx.mlx_array_free(y_c2);

        const bh = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);

        try testing.expectEqualSlices(u16, bc1, bc2);
        const max_abs = maxAbsDiffBf16(bh, bc1);
        const max_ulp = maxUlpDiffBf16(bh, bc1);
        std.debug.print("comp DRF-10 rmsNorm M={d} H={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, h, max_abs, max_ulp });
        try testing.expect(max_ulp <= 1);
    }

    // 4D head RMSNorm shape `[1, 16, 16, 128]`.
    const hd: c_int = 128;
    const w_hd = try makeRandBf16(6201, &[_]c_int{hd}, 1.5, s);
    defer _ = mlx.mlx_array_free(w_hd);
    const x4 = try makeRandBf16(6202, &[_]c_int{ 1, 16, 16, hd }, 2.0, s);
    defer _ = mlx.mlx_array_free(x4);

    _ = composable.setOverrideForTest(.drf10, false);
    const y4_h = try dflash2.dflashRmsNormForTest(x4, w_hd, eps, s);
    defer _ = mlx.mlx_array_free(y4_h);
    _ = composable.setOverrideForTest(.drf10, true);
    const y4_c = try dflash2.dflashRmsNormForTest(x4, w_hd, eps, s);
    defer _ = mlx.mlx_array_free(y4_c);

    const b4h = try readBf16Bits(y4_h, s);
    defer std.heap.c_allocator.free(b4h);
    const b4c = try readBf16Bits(y4_c, s);
    defer std.heap.c_allocator.free(b4c);
    const ulp4 = maxUlpDiffBf16(b4h, b4c);
    std.debug.print("comp DRF-10 rmsNorm 4D [1,16,16,128]: max_ulp={d}\n", .{ulp4});
    try testing.expect(ulp4 <= 1);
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

        _ = composable.setOverrideForTest(.drf11, false);
        const y_hand = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_hand);

        _ = composable.setOverrideForTest(.drf11, true);
        const y_c1 = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_c1);
        const y_c2 = try dflash2.dflashEmbedTakeForTest(table, ids, s);
        defer _ = mlx.mlx_array_free(y_c2);

        const bh = try readBf16Bits(y_hand, s);
        defer std.heap.c_allocator.free(bh);
        const bc1 = try readBf16Bits(y_c1, s);
        defer std.heap.c_allocator.free(bc1);
        const bc2 = try readBf16Bits(y_c2, s);
        defer std.heap.c_allocator.free(bc2);

        // 0-ULP bit-for-bit exact gather.
        try testing.expectEqualSlices(u16, bh, bc1);
        try testing.expectEqualSlices(u16, bc1, bc2);
        std.debug.print("comp DRF-11 embedTake M={d} V={d} H={d}: max_ulp=0\n", .{ m, vocab, h });
    }
}

test "gpu-q4h8: comp DRF-02 bf16 small linears match hand path" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

    const k: c_int = 2048;
    for ([_]c_int{ 256, 512 }) |n| {
        const w_kn = try makeRandBf16(8000 + @as(u64, @intCast(n)), &[_]c_int{ k, n }, 0.12, s);
        defer _ = mlx.mlx_array_free(w_kn);
        const lw: h8l.LinearWeight = .{ .bf16 = w_kn };

        for ([_]c_int{ 1, 8, 12, 64 }) |m| {
            const x = try makeRandBf16(8100 + @as(u64, @intCast(n * 100 + m)), &[_]c_int{ 1, m, k }, 0.25, s);
            defer _ = mlx.mlx_array_free(x);

            _ = composable.setOverrideForTest(.drf02, false);
            const y_hand = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_hand);

            _ = composable.setOverrideForTest(.drf02, true);
            const y_c1 = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c1);
            const y_c2 = try dflash2.matmulDflashBf16SmallForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_c2);

            const bh = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(bh);
            const bc1 = try readBf16Bits(y_c1, s);
            defer std.heap.c_allocator.free(bc1);
            const bc2 = try readBf16Bits(y_c2, s);
            defer std.heap.c_allocator.free(bc2);

            try testing.expectEqualSlices(u16, bc1, bc2);
            const max_abs = maxAbsDiffBf16(bh, bc1);
            const max_ulp = maxUlpDiffBf16(bh, bc1);
            std.debug.print("comp DRF-02 bf16 M={d} N={d} K={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, n, k, max_abs, max_ulp });
            if (m <= 12) {
                try testing.expect(max_ulp <= 1);
            } else {
                try testing.expect(max_abs < 0.01);
            }
        }
    }
}

test "gpu-q4h8: comp DRF-01 dflash2 q4_g64 linears match hand path and row invariance" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (comptime !kit.has_quicksilver) return error.SkipZigTest;
    const s = mlx.gpuStream();

    composable.clearAllOverridesForTest();
    defer composable.clearAllOverridesForTest();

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

        var m1_bits: ?[]u16 = null;
        defer if (m1_bits) |b| std.heap.c_allocator.free(b);

        const x64 = try makeRandBf16(9100 + @as(u64, si), &[_]c_int{ 1, 64, sp.k }, 0.25, s);
        defer _ = mlx.mlx_array_free(x64);
        const st3 = [_]c_int{ 1, 1, 1 };

        for ([_]c_int{ 1, 8, 16, 64 }) |m| {
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_slice(&x, x64, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m, sp.k }, 3, &st3, 3, s));

            _ = composable.setOverrideForTest(.drf01, false);
            const y_hand = if (sp.context)
                try dflash2.matmulDflashContextForTest(x, &lw, s)
            else
                try dflash2.matmulDflashDraftForTest(x, &lw, s);
            defer _ = mlx.mlx_array_free(y_hand);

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

            const bh = try readBf16Bits(y_hand, s);
            defer std.heap.c_allocator.free(bh);
            const bc1 = try readBf16Bits(y_c1, s);
            defer std.heap.c_allocator.free(bc1);
            const bc2 = try readBf16Bits(y_c2, s);
            defer std.heap.c_allocator.free(bc2);

            try testing.expectEqualSlices(u16, bc1, bc2);
            const max_abs = maxAbsDiffBf16(bh, bc1);
            const max_ulp = maxUlpDiffBf16(bh, bc1);
            std.debug.print("comp DRF-01 q4 M={d} N={d} K={d}: max_abs={d:.6} max_ulp={d}\n", .{ m, sp.n, sp.k, max_abs, max_ulp });
            if (m <= 16) {
                try testing.expect(max_abs < 0.05);
            } else {
                try testing.expect(max_abs < 0.15);
            }

            if (m == 1) {
                const copy = try std.heap.c_allocator.alloc(u16, bc1.len);
                @memcpy(copy, bc1);
                m1_bits = copy;
            } else if (m == 8) {
                if (m1_bits) |r0| {
                    const row_diff = maxAbsDiffBf16(r0, bc1[0..r0.len]);
                    const row_ulp = maxUlpDiffBf16(r0, bc1[0..r0.len]);
                    std.debug.print("comp DRF-01 row-inv M=1 vs M=8 N={d} K={d}: max_abs={d:.6} max_ulp={d}\n", .{ sp.n, sp.k, row_diff, row_ulp });
                    try testing.expect(row_diff < 0.05);
                }
            }
        }
    }
}
