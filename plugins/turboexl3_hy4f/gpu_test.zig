//! The GPU tests (`zig build gpu-test -Dmlx-lib=<dir>`, a Metal run): the plugin's table over a synthetic EXL3 pack in a
//! test source, as exllamav3 stores it (trellis I16, suh and svh f16, the I32 `.mcg` marker), against turboexl3's host
//! reference (`t3.ref`), MCG:
//! - a linear at kv_a_proj_with_mqa's stored shape (3072 -> 640, K6): `load_tensor` + `matmul` equals `ref.Linear.row`
//!   at rows 1, 4 (decode GEMV) and 32 (prompt GEMM), 640 columns. Red: the reference decoded as MUL1 misses. A linear
//!   without its marker is refused by name.
//! - routed experts at Hy4's width (1536 x 1536, top-16; 32 experts: turboexl3's hy4f test runs 512), K2: `load_bank`
//!   of gate, up and down, then `swiglu` at `limit_out` 10, equals `ref.moeRowClampedAt` (`silu_out`) on every row of
//!   decode calls of 1 and 8 rows and both ends of a 40-row prompt call, at least 1% of the SiLUs and ups clamped; the
//!   source drops every stacked expert and the bank holds the stored bytes. Red: the unclamped reference misses. A layer
//!   whose down projection has another K, and a clamp before the SiLU, are refused by name.
//! Lines: hy4f quant linear, hy4f quant moe (_RED for the planted faults).

const std = @import("std");
const kit = @import("mlx_serve");
const t3 = @import("turboexl3");
const p = @import("plugin.zig");

const abi = kit.abi.quant;
const mlx = kit.mlx;
const A = mlx.mlx_array;
const ref = t3.ref;
const format = t3.format;
const testing = std.testing;
const gpa = std.heap.c_allocator;

const bar: f64 = 5e-3;

fn ci(x: anytype) c_int {
    return @intCast(x);
}

fn bfExact(v: f32) f32 {
    const u: u32 = @bitCast(v);
    return @bitCast(((u +% (0x7FFF + ((u >> 16) & 1))) >> 16) << 16);
}

/// A pack's tensors by name, as the host's resident source serves them: borrowed by `get`, dropped by `release`.
const Src = struct {
    map: std.StringHashMapUnmanaged(A) = .empty,
    released: usize = 0,

    fn put(s: *Src, name: []const u8, bytes: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !void {
        const a = if (dt == .int32 and shape.len == 0) mlx.mlx_array_new_int(0) else mlx.mlx_array_new_data(bytes.ptr, shape.ptr, ci(shape.len), dt);
        if (a.ctx == null) return error.MlxError;
        try s.map.put(gpa, try gpa.dupe(u8, name), a);
    }

    /// `base`'s EXL3 linear: trellis I16 [in/16, out/16, n], suh f16 [in], svh f16 [out], and the mcg marker if `marked`.
    fn linear(s: *Src, base: []const u8, trellis: []const u16, suh: []const u16, svh: []const u16, in: usize, out: usize, n: usize, marked: bool) !void {
        var buf: [160]u8 = undefined;
        try s.put(try std.fmt.bufPrint(&buf, "{s}.trellis", .{base}), std.mem.sliceAsBytes(trellis), &.{ ci(in / 16), ci(out / 16), ci(n) }, .int16);
        try s.put(try std.fmt.bufPrint(&buf, "{s}.suh", .{base}), std.mem.sliceAsBytes(suh), &.{ci(in)}, .float16);
        try s.put(try std.fmt.bufPrint(&buf, "{s}.svh", .{base}), std.mem.sliceAsBytes(svh), &.{ci(out)}, .float16);
        if (marked) try s.put(try std.fmt.bufPrint(&buf, "{s}.mcg", .{base}), &.{}, &.{}, .int32);
    }

    fn get(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
        const s: *Src = @ptrCast(@alignCast(ctx.?));
        const a = s.map.get(name.slice()) orelse return .{};
        return .{ .ctx = a.ctx };
    }

    fn release(ctx: ?*anyopaque, a: abi.Array) callconv(.c) bool {
        const s: *Src = @ptrCast(@alignCast(ctx.?));
        var it = s.map.iterator();
        while (it.next()) |e| if (e.value_ptr.ctx == a.ctx) {
            _ = mlx.mlx_array_free(e.value_ptr.*);
            const k = e.key_ptr.*;
            s.map.removeByPtr(e.key_ptr);
            gpa.free(k);
            s.released += 1;
            return true;
        };
        return false;
    }

    fn deinit(s: *Src) void {
        var it = s.map.iterator();
        while (it.next()) |e| {
            _ = mlx.mlx_array_free(e.value_ptr.*);
            gpa.free(e.key_ptr.*);
        }
        s.map.deinit(gpa);
    }
};

fn loadCtx(src: *const abi.Source, s: mlx.mlx_stream) abi.LoadCtx {
    return .{ .block_json = .of(p.config.fixture_block), .config_json = .of(p.config.fixture_config), .source = src, .stream = .{ .ctx = s.ctx } };
}

fn array(bytes: []const u8, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    const a = mlx.mlx_array_new_data(bytes.ptr, shape.ptr, ci(shape.len), dt);
    return if (a.ctx == null) error.MlxError else a;
}

/// `x` as f32 values in `out` (x's size), then x freed.
fn hostF32(x: A, s: mlx.mlx_stream, out: []f32) !void {
    defer _ = mlx.mlx_array_free(x);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, x, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    if (mlx.mlx_array_size(f) != out.len) return error.HostReadSize;
    @memcpy(out, (mlx.mlx_array_data_float32(f) orelse return error.MlxNoData)[0..out.len]);
}

fn worst(got: []const f32, want: []const f32, rows: []const u32, w: usize) f64 {
    var m: f64 = 0;
    for (rows, 0..) |r, i| {
        const e = ref.compare(got[r * w ..][0..w], want[i * w ..][0..w]);
        m = @max(m, if (std.math.isFinite(e.max_abs)) e.max_ratio else std.math.inf(f64));
    }
    return m;
}

test "turboexl3_hy4f gpu linear: load_tensor + matmul at kv_a's stored shape (3072 -> 640, MCG K6) equal turboexl3's reference, all 640 columns; a MUL1 reference misses; a linear without its mcg marker is refused" {
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer t3.releaseEngines();
    const a = gpa;
    const in: u32 = 3072;
    const out: u32 = 640;
    const rate = format.Rate.fromK(6);
    var prng = std.Random.DefaultPrng.init(0x4F4F01);
    const rnd = prng.random();
    var lin = try ref.synthLinear(a, rnd, 1, in, out, rate, .mcg);
    defer lin.deinit(a);
    var src: Src = .{};
    defer src.deinit();
    const base = "model.layers.1.self_attn.kv_a_proj_with_mqa";
    try src.linear(base, lin.trellis, lin.suh, lin.svh, in, out, rate.n, true);
    try src.linear("model.layers.1.self_attn.q_a_proj", lin.trellis, lin.suh, lin.svh, in, out, rate.n, false);
    const source: abi.Source = .{ .ctx = &src, .get = &Src.get, .release = &Src.release };
    const ctx = loadCtx(&source, s);
    var w: abi.Weight = .{};
    try testing.expect(p.table.load_tensor(&ctx, .of(base), in, &w).isOk());
    defer p.table.release(&w);
    var nw: abi.Weight = .{};
    const unmarked = p.table.load_tensor(&ctx, .of("model.layers.1.self_attn.q_a_proj"), in, &nw);
    try testing.expect(std.mem.indexOf(u8, unmarked.why.slice(), "Exl3CodebookUnsupported") != null);
    try testing.expectEqualStrings("MissingWeight", p.table.load_tensor(&ctx, .of("model.layers.1.self_attn.kv_b_proj"), 512, &nw).why.slice());

    var mul1 = lin;
    mul1.w = try a.alloc(u16, in * out);
    defer a.free(mul1.w);
    format.reconstructInner(lin.trellis, in, out, rate, .{ .codebook = .mul1 }, mul1.w);
    const transformed = try a.alloc(f32, in);
    defer a.free(transformed);
    const inner = try a.alloc(f32, out);
    defer a.free(inner);
    var failed = false;
    for ([_]u32{ 1, 4, 32 }) |rows| {
        const x = try a.alloc(f32, rows * in);
        defer a.free(x);
        for (x) |*v| v.* = bfExact(rnd.floatNorm(f32));
        const want = try a.alloc(f32, rows * out);
        defer a.free(want);
        const got = try a.alloc(f32, rows * out);
        defer a.free(got);
        var all: [32]u32 = undefined;
        for (all[0..rows], 0..) |*r, i| r.* = @intCast(i);
        for (0..rows) |r| lin.row(0, x[r * in ..][0..in], transformed, inner, want[r * out ..][0..out]);
        const xa = try array(std.mem.sliceAsBytes(x), &.{ 1, ci(rows), ci(in) }, .float32);
        defer _ = mlx.mlx_array_free(xa);
        var y: abi.Array = .{};
        try testing.expect(p.table.matmul(&w, .{ .ctx = xa.ctx }, .{ .ctx = s.ctx }, &y).isOk());
        try testing.expectEqualSlices(c_int, &.{ 1, ci(rows), ci(out) }, mlx.getShape(.{ .ctx = y.ctx }));
        try hostF32(.{ .ctx = y.ctx }, s, got);
        const e = worst(got, want, all[0..rows], out);
        const ok = e <= bar;
        std.debug.print("hy4f quant linear 3072->640 K6 mcg rows={d} ratio={e:.3} bar={e:.1} {s}\n", .{ rows, e, bar, if (ok) "PASS" else "FAIL" });
        if (!ok) failed = true;
        if (rows == 4) {
            for (0..rows) |r| mul1.row(0, x[r * in ..][0..in], transformed, inner, want[r * out ..][0..out]);
            const red = worst(got, want, all[0..rows], out);
            std.debug.print("hy4f quant linear red rows=4 vs_mul1_reference={e:.3} bar={e:.1} {s}\n", .{ red, bar, if (red > bar) "PASS" else "FAIL" });
            if (red <= bar) failed = true;
        }
    }
    try testing.expect(!failed);
}

const width: u32 = 1536;
const n_experts: u32 = 32;
const top_k: u32 = 16;

/// Expert e of `b`'s three projections into `src` under `<prefix>.<e>.{gate,up,down}_proj`, the down projection's
/// trellis width `down_n` (b's own when equal).
fn putExperts(src: *Src, prefix: []const u8, b: *const ref.Bank, down_t: []const u16, down_n: usize) !void {
    const st = b.guStride();
    const dst = (b.inter / 16) * (b.hidden / 16) * down_n;
    for (0..b.experts) |e| {
        var buf: [160]u8 = undefined;
        const h = b.hidden;
        const i = b.inter;
        try src.linear(try std.fmt.bufPrint(&buf, "{s}.{d}.gate_proj", .{ prefix, e }), b.gate_t[e * st ..][0..st], b.gate_suh[e * h ..][0..h], b.gate_svh[e * i ..][0..i], h, i, b.rate.n, true);
        try src.linear(try std.fmt.bufPrint(&buf, "{s}.{d}.up_proj", .{ prefix, e }), b.up_t[e * st ..][0..st], b.up_suh[e * h ..][0..h], b.up_svh[e * i ..][0..i], h, i, b.rate.n, true);
        try src.linear(try std.fmt.bufPrint(&buf, "{s}.{d}.down_proj", .{ prefix, e }), down_t[e * dst ..][0..dst], b.down_suh[e * i ..][0..i], b.down_svh[e * h ..][0..h], i, h, down_n, true);
    }
    var buf: [160]u8 = undefined;
    const router: [n_experts * 16]f32 = @splat(0);
    try src.put(try std.fmt.bufPrint(&buf, "{s}.gate.weight", .{prefix[0 .. prefix.len - ".experts".len]}), std.mem.sliceAsBytes(&router), &.{ ci(b.experts), 16 }, .float32);
}

fn bankBytes(w: *const abi.Weight) usize {
    var n: usize = 0;
    for ([_]abi.Array{ w.w, w.scales, w.biases }) |x| n += mlx.mlx_array_size(.{ .ctx = x.ctx }) * mlx.mlx_array_itemsize(.{ .ctx = x.ctx });
    return n;
}

test "turboexl3_hy4f gpu experts: load_bank + swiglu at limit_out 10 (1536 x 1536, top-16, MCG K2) equal turboexl3's clamped reference at decode and prompt rows; the unclamped reference misses; mixed K and a pre-SiLU clamp are refused" {
    const s = mlx.mlx_default_gpu_stream_new();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer t3.releaseEngines();
    const a = gpa;
    var prng = std.Random.DefaultPrng.init(0x4F4F02);
    const rnd = prng.random();
    var bank = try ref.synthBank(a, rnd, n_experts, width, width, format.Rate.fromK(2));
    defer bank.deinit(a);
    var src: Src = .{};
    defer src.deinit();
    try putExperts(&src, "model.layers.1.mlp.experts", &bank, bank.down_t, bank.rate.n);
    // layer 2: the same gate and up, a down projection at K3
    const down3 = try a.alloc(u16, n_experts * (width / 16) * (width / 16) * 48);
    defer a.free(down3);
    for (down3) |*v| v.* = rnd.int(u16);
    try putExperts(&src, "model.layers.2.mlp.experts", &bank, down3, 48);
    const source: abi.Source = .{ .ctx = &src, .get = &Src.get, .release = &Src.release };
    const ctx = loadCtx(&source, s);
    var ws: [3]abi.Weight = @splat(.{});
    defer for (&ws) |*w| p.table.release(w);
    for (&ws, [_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |*w, proj| {
        var buf: [96]u8 = undefined;
        try testing.expect(p.table.load_bank(&ctx, .of(try std.fmt.bufPrint(&buf, "model.layers.1.mlp.experts.{s}", .{proj})), width, w).isOk());
    }
    // every expert's trellis, suh and svh of the three projections left the source; the bank holds the stored bytes
    try testing.expectEqual(@as(usize, n_experts * 3 * 3), src.released);
    try testing.expectEqual(@as(usize, n_experts * (bank.guStride() * 2 + 2 * width * 2)), bankBytes(&ws[0]));
    var w2: [2]abi.Weight = @splat(.{});
    defer for (&w2) |*w| p.table.release(w);
    try testing.expect(p.table.load_bank(&ctx, .of("model.layers.2.mlp.experts.gate_proj"), width, &w2[0]).isOk());
    try testing.expect(std.mem.indexOf(u8, p.table.load_bank(&ctx, .of("model.layers.2.mlp.experts.down_proj"), width, &w2[1]).why.slice(), "Hy4LayerRatesDiffer") != null);

    p.routed_limit = 10;
    const rows_n: u32 = 40;
    const x = try a.alloc(f32, rows_n * width);
    defer a.free(x);
    for (x) |*v| v.* = bfExact(8 * rnd.floatNorm(f32));
    const slots = try a.alloc(u32, rows_n * top_k);
    defer a.free(slots);
    const scores = try a.alloc(f32, rows_n * top_k);
    defer a.free(scores);
    for (0..rows_n) |r| {
        var perm: [n_experts]u32 = undefined;
        for (&perm, 0..) |*v, i| v.* = @intCast(i);
        rnd.shuffle(u32, &perm);
        @memcpy(slots[r * top_k ..][0..top_k], perm[0..top_k]);
        var sum: f32 = 0;
        for (scores[r * top_k ..][0..top_k]) |*v| {
            v.* = 0.05 + rnd.float(f32);
            sum += v.*;
        }
        for (scores[r * top_k ..][0..top_k]) |*v| v.* = bfExact(3.998 * v.* / sum);
    }
    const sample = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 39 };
    const want = try a.alloc(f32, sample.len * width);
    defer a.free(want);
    var hits: ref.Hits = .{};
    for (sample, 0..) |r, i| {
        const h = try ref.moeRowClampedAt(a, &bank, .mcg, 10, .silu_out, x[r * width ..][0..width], slots[r * top_k ..][0..top_k], scores[r * top_k ..][0..top_k], want[i * width ..][0..width]);
        hits = .{ .gate = hits.gate + h.gate, .up = hits.up + h.up, .total = hits.total + h.total };
    }
    const plain0 = try a.alloc(f32, width);
    defer a.free(plain0);
    _ = try ref.moeRowClampedAt(a, &bank, .mcg, 0, .silu_out, x[0..width], slots[0..top_k], scores[0..top_k], plain0);
    const hit = hits.gate * 100 >= hits.total and hits.up * 100 >= hits.total;
    const got = try a.alloc(f32, rows_n * width);
    defer a.free(got);
    var failed = false;
    for ([_]u32{ 1, 8, 40 }) |rows| {
        const xa = try array(std.mem.sliceAsBytes(x[0 .. rows * width]), &.{ 1, ci(rows), ci(width) }, .float32);
        defer _ = mlx.mlx_array_free(xa);
        var xb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb);
        try mlx.check(mlx.mlx_astype(&xb, xa, .bfloat16, s));
        const ia = try array(std.mem.sliceAsBytes(slots[0 .. rows * top_k]), &.{ 1, ci(rows), ci(top_k) }, .uint32);
        defer _ = mlx.mlx_array_free(ia);
        const sa = try array(std.mem.sliceAsBytes(scores[0 .. rows * top_k]), &.{ 1, ci(rows), ci(top_k) }, .float32);
        defer _ = mlx.mlx_array_free(sa);
        var y: abi.Array = .{};
        const v = p.table.swiglu.?(&ws[0], &ws[1], &ws[2], .{ .ctx = xb.ctx }, .{ .ctx = ia.ctx }, .{ .ctx = sa.ctx }, &.{ .limit_out = 10 }, .{ .ctx = s.ctx }, &y);
        try testing.expect(v.isOk());
        try testing.expectEqualSlices(c_int, &.{ 1, ci(rows), ci(width) }, mlx.getShape(.{ .ctx = y.ctx }));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(.{ .ctx = y.ctx }));
        try hostF32(.{ .ctx = y.ctx }, s, got[0 .. rows * width]);
        // the call's rows held to the reference, and each one's row of `want` (sample index)
        const call_rows: []const u32 = if (rows == 40) &.{ 0, 39 } else sample[0..rows];
        const want_at: []const u32 = if (rows == 40) &.{ 0, 8 } else sample[0..rows];
        var e: f64 = 0;
        for (call_rows, want_at) |r, i| e = @max(e, ref.compareRounded(got[r * width ..][0..width], want[i * width ..][0..width], 0x1p-8).max_ratio);
        var bad: usize = 0;
        for (got[0 .. rows * width]) |g| bad += @intFromBool(!std.math.isFinite(g));
        const ok = hit and bad == 0 and e <= bar;
        std.debug.print("hy4f quant moe rows={d} path={s} out=bf16 worst_vs_ref={e:.3} bar={e:.1} nonfinite={d} silu_clamped={d}/{d} ups_clamped={d}/{d} {s}\n", .{ rows, if (rows <= 16) "decode" else "prefill", e, bar, bad, hits.gate, hits.total, hits.up, hits.total, if (ok) "PASS" else "FAIL" });
        if (!ok) failed = true;
        if (rows == 8) {
            const red = ref.compareRounded(got[0..width], plain0, 0x1p-8).max_ratio;
            std.debug.print("hy4f quant moe red rows=8 row=0 vs_unclamped={e:.3} bar={e:.1} {s}\n", .{ red, bar, if (red > bar) "PASS" else "FAIL" });
            if (red <= bar) failed = true;
        }
    }
    // the HF reference's form (clamp before the SiLU) and another limit are refused by name
    var y: abi.Array = .{};
    const none: abi.Array = .{ .ctx = ws[0].w.ctx };
    try testing.expect(std.mem.indexOf(u8, p.table.swiglu.?(&ws[0], &ws[1], &ws[2], none, none, none, &.{ .limit = 10 }, .{ .ctx = s.ctx }, &y).why.slice(), "Hy4RoutedClampForm") != null);
    try testing.expect(std.mem.indexOf(u8, p.table.swiglu.?(&ws[0], &ws[1], &ws[2], none, none, none, &.{ .limit_out = 7 }, .{ .ctx = s.ctx }, &y).why.slice(), "Hy4RoutedClamp") != null);
    try testing.expect(!failed);
}
