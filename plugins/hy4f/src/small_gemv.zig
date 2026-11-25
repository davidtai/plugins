//! The plugin's small-M GEMV (kernels/small_gemv.metal): `x @ w^T` for `w` `[out, in]` as stored and 1 ..= 6 rows of `x`,
//! both bf16, in place of MLX's matmul, which runs 6 rows through its GEMM tiles (34 GB/s at the drafter's q_a) and 1
//! row through its GEMV. `Config.dfly_gemv` uses it: the DFly2 drafter's bf16 linears (`dfly.lin`): the draft block's 6
//! rows, the fusion's and each correction step's 1.
//! The kernel reads each weight once for all rows, splits `in` over 4 or 8 simdgroups and sums in f32. Its output is
//! that sum rounded to bf16 as MLX's bf16 output is, widened to f32 as `lin`'s cast does. The sum's order is not MLX's,
//! so a value may differ from MLX's by a rounding (src/small_gemv_test.zig counts them).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const hc = @import("hc.zig");
const kernelSource = @import("kernels.zig").source;

const Array = ops.Array;
const Graph = ops.Graph;

/// The most rows (`x`'s leading dims) the kernel takes: the draft block's and the verify's.
pub const max_rows: c_int = 6;
const max_dims = 4;

/// The planted defects the tests must catch (the kernel's FAULT): the input's chunks dealt over one simdgroup fewer
/// (some summed twice), the last row never accumulated. Never set outside the tests.
pub const Fault = enum(c_int) { none = 0, k_split = 1, dropped_row = 2 };
pub var fault: Fault = .none;

/// Launches so far (the tests count them).
pub var launches: std.atomic.Value(u64) = .init(0);

/// A launch's shape: `rows` weight rows a threadgroup takes (register-blocked against all x rows), `simdgroups`
/// splitting `in` within it.
pub const Plan = struct { rows: c_int, simdgroups: c_int };

/// Under this many threadgroups (kv_a's 144, q_a's 256 at 6 rows) a threadgroup takes 8 simdgroups, else 4: the 40
/// GPU cores of an Apple M5 Max hold every threadgroup at once either way, and the small outputs need the wider split to
/// keep loads in flight.
const few_groups: c_int = 320;

/// 8 weight rows a threadgroup up to 3 x rows (8 x 3 accumulators), 4 from 4 rows (4 x 6).
pub fn plan(m: c_int, out: c_int) Plan {
    const r: c_int = if (m <= 3) 8 else 4;
    return .{ .rows = r, .simdgroups = if (@divTrunc(out + r - 1, r) < few_groups) 8 else 4 };
}

/// The rows of `x @ w^T` when the kernel takes it (`x` and `w` both bf16, `w` `[out, in]`, `x` `[..., in]` with
/// 1 ..= 6 rows), else null.
pub fn rows(x: Array, w: Array) ?c_int {
    if (ops.dtype(w) != .bfloat16 or ops.dtype(x) != .bfloat16) return null;
    const ws = ops.shape(w);
    const xs = ops.shape(x);
    if (ws.len != 2 or xs.len == 0 or xs.len > max_dims or ws[0] < 1 or ws[1] < 1 or xs[xs.len - 1] != ws[1]) return null;
    var m: i64 = 1;
    for (xs[0 .. xs.len - 1]) |d| m *= d;
    return if (m >= 1 and m <= max_rows) @as(c_int, @intCast(m)) else null;
}

/// Whether `w`'s data starts 16-byte aligned: the kernel's 128-bit loads of a row whose length is a multiple of 16 bytes
/// assume it. `w` must be evaluated; an unevaluated array has no data and counts as not aligned. A caller that cannot
/// show this keeps MLX's matmul (the Engram's joined weight, `engram/layer.zig`).
pub fn aligned16(w: Array) bool {
    const p = mlx.mlx_array_data_float32(w) orelse return false;
    return @intFromPtr(p) % 16 == 0;
}

const SOURCE = kernelSource("small_gemv.metal");
const HEADER = kernelSource("small_gemv_header.metal");
var kernel: ?hc.Kernel = null;

/// `x @ w^T` (`rows` takes it) in f32, `[..., out]`: each value MLX's bf16 output class, widened.
pub fn gemv(g: *Graph, x: Array, w: Array) !Array {
    const m = rows(x, w) orelse return error.Hy4fSmallGemvShape;
    const ws = ops.shape(w);
    const xs = ops.shape(x);
    var sh: [max_dims]c_int = undefined;
    @memcpy(sh[0..xs.len], xs);
    sh[xs.len - 1] = ws[0];
    const p = plan(m, ws[0]);
    const tpg = 32 * p.simdgroups;
    const k = try hc.kernel(&kernel, "hy4_small_gemv", &.{ "x", "w" }, &.{"y"}, SOURCE, HEADER);
    var out: [1]Array = undefined;
    const ints = [_]hc.IntArg{ .{ "M", m }, .{ "IN", ws[1] }, .{ "OUT", ws[0] }, .{ "R", p.rows }, .{ "SG", p.simdgroups }, .{ "FAULT", @intFromEnum(fault) } };
    try hc.launch(g, k, &.{ x, w }, &.{.{ .shape = sh[0..xs.len], .dt = .float32 }}, .{ @divTrunc(ws[0] + p.rows - 1, p.rows) * tpg, 1, 1 }, .{ tpg, 1, 1 }, &.{.{ "T", .bfloat16 }}, &ints, &out);
    _ = launches.fetchAdd(1, .monotonic);
    return out[0];
}
