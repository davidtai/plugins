//! The bridge's SDPA hook against Quicksilver's `mlx_*` SDPA, which runs MLX's math order (#562, #1302):
//! both call `ops.sdpaMlxBf16Kernel` and `ops.sdpaMlxBf16Scratch`. Fused branches run through
//! `ops.mlx_abi.sdpaMlxBf16` with bit-identical output; `.unfused` shapes are refused by the hook so
//! `DirectSession` falls back to eager MLX instead of running another kernel.

const std = @import("std");
const testing = std.testing;
const kit = @import("mlx_serve");
const qs_opts = @import("qs_options");
const qs = @import("quicksilver");

test "gpu-q4h8: hookFastSdpa equals mlx_fast_scaled_dot_product_attention on fused branches and refuses unfused (#562, #1302)" {
    if (comptime !qs_opts.has_quicksilver) return error.SkipZigTest;
    const m = qs.mlx;
    var ctx = try qs.Context.init(testing.allocator);
    defer ctx.deinit();
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(0x0562_2001);
    const rnd = prng.random();

    // Covers vector (SQ 1 SK 512 D 256), 2-pass (SQ 1 SK 2048/4096 D 256), unfused SQ 5..8 without split NAX
    // (SQ 6 SK 64 D 256), split NAX or non-NAX unfused (SQ 6 SK 256 D 256), unfused SQ > 8 D 256 (SQ 12 SK 64),
    // full NAX or non-NAX generic (SQ 12 SK 64 D 128), and generic on every GPU (SQ 12 SK 64 D 96).
    const cases = [_]struct { sq: i32, sk: i32, d: i32 }{
        .{ .sq = 1, .sk = 512, .d = 256 },
        .{ .sq = 1, .sk = 2048, .d = 256 },
        .{ .sq = 1, .sk = 4096, .d = 256 },
        .{ .sq = 6, .sk = 64, .d = 256 },
        .{ .sq = 6, .sk = 256, .d = 256 },
        .{ .sq = 12, .sk = 64, .d = 256 },
        .{ .sq = 12, .sk = 64, .d = 128 },
        .{ .sq = 12, .sk = 64, .d = 96 },
    };
    for (cases) |rg| {
        var arena = try ctx.createArena(64 << 20);
        defer arena.deinit();
        const q_dims = [_]i32{ 1, 16, rg.sq, rg.d };
        const kv_dims = [_]i32{ 1, 2, rg.sk, rg.d };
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
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(rg.d)));

        for ([_]bool{ false, true }) |causal| {
            const kernel = qs.ops.sdpaMlxBf16Kernel(
                ctx.dev.info,
                1,
                16,
                2,
                @intCast(rg.sq),
                @intCast(rg.sk),
                @intCast(rg.d),
                causal,
                false,
                false,
            ).?;
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (kernel == .unfused) {
                const before = kit.quicksilver_bridge.bridge_impl.sdpaUnfusedRefusals();
                try testing.expectError(
                    error.HookFailed,
                    kit.quicksilver_bridge.bridge_impl.fastSdpaInSessionForTest(&ctx, &arena, &enc, q, k, v, scale, causal, false),
                );
                try testing.expectEqual(before + 1, kit.quicksilver_bridge.bridge_impl.sdpaUnfusedRefusals());
                enc.end();
                _ = try cb.commitAndWait();
                continue;
            }
            const out = try kit.quicksilver_bridge.bridge_impl.fastSdpaInSessionForTest(&ctx, &arena, &enc, q, k, v, scale, causal, false);
            enc.end();
            _ = try cb.commitAndWait();

            var want = m.mlx_array_new();
            defer _ = m.mlx_array_free(want);
            try testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&want, qa, ka, va, scale, @as([*:0]const u8, if (causal) "causal" else ""), m.mlx_array_new(), m.mlx_array_new(), false, s));
            try testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(want));
            const n: usize = 16 * @as(usize, @intCast(rg.sq)) * @as(usize, @intCast(rg.d));
            const got: [*]const u16 = @ptrCast(@alignCast(out.hostPtr().?));
            try testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(want).?[0..n], got[0..n]);
        }
    }

    // force_fused=true passthrough (verify block SQ=12, SK=64, D=256 causal):
    // must run the fused kernel and match mlx_fast_scaled_dot_product_attention(..., force_fused=true)
    // bit-for-bit without incrementing sdpaUnfusedRefusals.
    {
        var arena = try ctx.createArena(64 << 20);
        defer arena.deinit();
        const q_dims = [_]i32{ 1, 16, 12, 256 };
        const kv_dims = [_]i32{ 1, 2, 64, 256 };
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
        const scale: f32 = 1.0 / 16.0;

        kit.quicksilver_bridge.bridge_impl.resetSdpaUnfusedRefusalsForTest();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const out = try kit.quicksilver_bridge.bridge_impl.fastSdpaInSessionForTest(&ctx, &arena, &enc, q, k, v, scale, true, true);
        enc.end();
        _ = try cb.commitAndWait();
        try testing.expectEqual(@as(u64, 0), kit.quicksilver_bridge.bridge_impl.sdpaUnfusedRefusals());

        var want = m.mlx_array_new();
        defer _ = m.mlx_array_free(want);
        try testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&want, qa, ka, va, scale, "causal", m.mlx_array_new(), m.mlx_array_new(), true, s));
        try testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(want));
        const n: usize = 16 * 12 * 256;
        const got: [*]const u16 = @ptrCast(@alignCast(out.hostPtr().?));
        try testing.expectEqualSlices(u16, m.mlx_array_data_bfloat16(want).?[0..n], got[0..n]);
    }
}
