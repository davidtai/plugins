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
