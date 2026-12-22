//! The bridge's SDPA hook against Quicksilver's `mlx_*` SDPA, which runs MLX's math order (#562):
//! both run the decode kernel `ops.decodeMlxBf16Kernel` picks, so their bits must be identical.

const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const qs_opts = @import("qs_options");
const qs = @import("quicksilver");

test "gpu-q4h8: hookFastSdpa equals mlx_fast_scaled_dot_product_attention at each decode kernel (#562)" {
    if (comptime !qs_opts.has_quicksilver) return error.SkipZigTest;
    const m = qs.mlx;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(0x0562_2001);
    const rnd = prng.random();
    const scale: f32 = 1.0 / 16.0;

    // GQA 8, D 256 (Qwen4): SK 512 runs the vector kernel, SK 2048 the 2-pass on Max and Ultra, SQ 6 split NAX.
    for ([_]struct { sq: i32, sk: i32 }{ .{ .sq = 1, .sk = 512 }, .{ .sq = 1, .sk = 2048 }, .{ .sq = 6, .sk = 256 } }) |rg| {
        // Without NAX, mlx_* runs SQ 6 through its unfused fallback, which the hook does not take.
        if (rg.sq > 1 and !ctx.dev.info.supportsNax()) continue;
        var arena = try ctx.createArena(64 << 20);
        defer arena.deinit();
        const q_dims = [_]i32{ 1, 16, rg.sq, 256 };
        const kv_dims = [_]i32{ 1, 2, rg.sk, 256 };
        const q = try arena.allocTensor(&q_dims, .bfloat16);
        const k = try arena.allocTensor(&kv_dims, .bfloat16);
        const v = try arena.allocTensor(&kv_dims, .bfloat16);
        for ([_]qs.Tensor{ q, k, v }) |t| {
            const p: [*]u16 = @ptrCast(@alignCast(t.hostPtr().?));
            for (p[0..t.elemCount()]) |*e| e.* = qs.f32ToBf16(rnd.float(f32) * 2.0 - 1.0);
        }
        const qa = m.mlx_array_new_data(q.hostPtr().?, &q_dims, 4, .bfloat16);
        defer _ = m.mlx_array_free(qa);
        const ka = m.mlx_array_new_data(k.hostPtr().?, &kv_dims, 4, .bfloat16);
        defer _ = m.mlx_array_free(ka);
        const va = m.mlx_array_new_data(v.hostPtr().?, &kv_dims, 4, .bfloat16);
        defer _ = m.mlx_array_free(va);

        for ([_]bool{ false, true }) |causal| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            const out = try kit.quicksilver_bridge.bridge_impl.fastSdpaInSessionForTest(&ctx, &arena, &enc, q, k, v, scale, causal);
            enc.end();
            _ = try cb.commitAndWait();

            var want = m.mlx_array_new();
            defer _ = m.mlx_array_free(want);
            try testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&want, qa, ka, va, scale, @as([*:0]const u8, if (causal) "causal" else ""), m.mlx_array_new(), m.mlx_array_new(), false, s));
            try testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(want));
            const n: usize = 16 * @as(usize, @intCast(rg.sq)) * 256;
            const got: [*]const u16 = @ptrCast(@alignCast(out.hostPtr().?));
            try testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(want).?[0..n], got[0..n]);
        }
    }
}
