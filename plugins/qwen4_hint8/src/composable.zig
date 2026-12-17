//! Per-kernel composable swap switches (`MLX_SERVE_QWEN4_COMP_<ID>`) for `qwen4_hint8`.
//!
//! Every switch defaults to `0` (hand-rolled kernel) until a paired A/B on qualification hardware
//! proves the Quicksilver composable kernel is at least as fast on Qwen4 shapes. Checking a switch
//! on the hot path is a single relaxed atomic load and bit test (and folds to `false` at comptime
//! when built without `-Dquicksilver=<path>`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const cmm = @import("common.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;

pub const Switch = enum(u6) {
    // Wave 1 — served paths
    mtp01 = 0, // MTP-01: Q4 linears & grouped MoE
    moe02 = 1, // MOE-02: dense BF16 router GEMV + moeRouteTopK
    kit02 = 2, // KIT-02: contiguous 4D KV append pair
    // Wave 1 — DFlash2 drafter paths
    drf04 = 3, // DRF-04: fused SwiGLU
    drf10 = 4, // DRF-10: RMSNorm
    drf11 = 5, // DRF-11: embedding gather (embedTake)
    drf02 = 6, // DRF-02: BF16 small linears
    drf01 = 7, // DRF-01: Q4-G64 affine linears

    pub const all = std.enums.values(Switch);

    pub inline fn bit(self: Switch) u64 {
        return @as(u64, 1) << @intFromEnum(self);
    }

    pub fn envName(self: Switch) [:0]const u8 {
        return switch (self) {
            .mtp01 => "MLX_SERVE_QWEN4_COMP_MTP01",
            .moe02 => "MLX_SERVE_QWEN4_COMP_MOE02",
            .kit02 => "MLX_SERVE_QWEN4_COMP_KIT02",
            .drf04 => "MLX_SERVE_QWEN4_COMP_DRF04",
            .drf10 => "MLX_SERVE_QWEN4_COMP_DRF10",
            .drf11 => "MLX_SERVE_QWEN4_COMP_DRF11",
            .drf02 => "MLX_SERVE_QWEN4_COMP_DRF02",
            .drf01 => "MLX_SERVE_QWEN4_COMP_DRF01",
        };
    }

    pub fn label(self: Switch) []const u8 {
        return switch (self) {
            .mtp01 => "MTP-01",
            .moe02 => "MOE-02",
            .kit02 => "KIT-02",
            .drf04 => "DRF-04",
            .drf10 => "DRF-10",
            .drf11 => "DRF-11",
            .drf02 => "DRF-02",
            .drf01 => "DRF-01",
        };
    }
};

const INIT_BIT: u64 = @as(u64, 1) << 63;

/// Cached effective bitmask: bit 63 = env initialized; bits 0..N = effective switch state.
var g_effective: std.atomic.Value(u64) = .init(0);
var g_env_bits: std.atomic.Value(u64) = .init(0);
var g_ovr_mask: std.atomic.Value(u64) = .init(0);
var g_ovr_val: std.atomic.Value(u64) = .init(0);
var g_logged_bits: std.atomic.Value(u64) = .init(0);
var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;

pub const ParseBoolResult = enum { off, on, invalid };

pub fn parseBoolValue(raw_opt: ?[]const u8) ParseBoolResult {
    const raw = raw_opt orelse return .off;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return .off;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) {
        return .off;
    }
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) {
        return .on;
    }
    return .invalid;
}

fn readEnvBitsLocked() u64 {
    var bits: u64 = 0;
    inline for (Switch.all) |sw| {
        if (std.c.getenv(sw.envName().ptr)) |raw_z| {
            const raw = std.mem.span(raw_z);
            switch (parseBoolValue(raw)) {
                .on => bits |= sw.bit(),
                .off => {},
                .invalid => {
                    log.err("[qwen4_hint8] composable: ignoring invalid {s}=\"{s}\" (expected 0|1|true|false|on|off)\n", .{
                        sw.envName(),
                        raw,
                    });
                },
            }
        }
    }
    return bits;
}

fn publishEffectiveLocked(env_bits: u64, ovr_mask: u64, ovr_val: u64) u64 {
    const eff = INIT_BIT | ((env_bits & ~ovr_mask) | (ovr_val & ovr_mask));
    g_env_bits.store(env_bits, .release);
    g_ovr_mask.store(ovr_mask, .release);
    g_ovr_val.store(ovr_val, .release);
    g_effective.store(eff, .release);
    return eff;
}

noinline fn initEffectiveSlow() u64 {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const cur = g_effective.load(.acquire);
    if ((cur & INIT_BIT) != 0) return cur;
    const env_bits = readEnvBitsLocked();
    const ovr_mask = g_ovr_mask.load(.monotonic);
    const ovr_val = g_ovr_val.load(.monotonic);
    return publishEffectiveLocked(env_bits, ovr_mask, ovr_val);
}

inline fn effectiveMask() u64 {
    const cur = g_effective.load(.monotonic);
    if ((cur & INIT_BIT) != 0) return cur;
    return initEffectiveSlow();
}

/// Returns whether `sw` is configured ON (env or test override), independent of `-Dquicksilver`.
pub inline fn isEnabled(sw: Switch) bool {
    return (effectiveMask() & sw.bit()) != 0;
}

/// Fast hot-path gate: folds to `false` at comptime without `-Dquicksilver`, and costs a single
/// atomic load + bit test when built with Quicksilver.
pub inline fn active(sw: Switch) bool {
    if (comptime !kit.has_quicksilver) return false;
    return (effectiveMask() & sw.bit()) != 0;
}

/// Returns whether any composable switch is currently enabled.
pub inline fn anyEnabled() bool {
    return (effectiveMask() & ~INIT_BIT) != 0;
}

/// Formats the load-line summary of active switches into `buf` (zero heap allocations).
pub fn formatActiveSummary(buf: []u8) []const u8 {
    const mask = effectiveMask() & ~INIT_BIT;
    if (mask == 0) {
        return std.fmt.bufPrint(buf, "off (all hand-rolled defaults)", .{}) catch "off";
    }
    var pos: usize = 0;
    const prefix = "active=[";
    if (prefix.len > buf.len) return "active=[...]";
    @memcpy(buf[0..prefix.len], prefix);
    pos = prefix.len;
    var first = true;
    inline for (Switch.all) |sw| {
        if ((mask & sw.bit()) != 0) {
            const lbl = sw.label();
            const sep_len: usize = if (first) 0 else 1;
            if (pos + sep_len + lbl.len + 1 <= buf.len) {
                if (!first) {
                    buf[pos] = ',';
                    pos += 1;
                }
                @memcpy(buf[pos .. pos + lbl.len], lbl);
                pos += lbl.len;
                first = false;
            }
        }
    }
    const suffix = if (kit.has_quicksilver) "] quicksilver=yes" else "] quicksilver=no";
    if (pos + suffix.len <= buf.len) {
        @memcpy(buf[pos .. pos + suffix.len], suffix);
        pos += suffix.len;
    } else if (pos < buf.len) {
        buf[pos] = ']';
        pos += 1;
    }
    return buf[0..pos];
}

/// Logs the active composable switch configuration once during plugin load.
pub fn logActive() void {
    var buf: [256]u8 = undefined;
    const summary = formatActiveSummary(&buf);
    log.info("[qwen4_hint8] composable: {s}\n", .{summary});
}

/// Logs the first engagement of `sw` (at most once per process until reset in tests).
pub fn logEngaged(sw: Switch, comptime fmt: []const u8, args: anytype) void {
    const b = sw.bit();
    if ((g_logged_bits.fetchOr(b, .monotonic) & b) != 0) return;
    log.info("[qwen4_hint8] composable engaged {s}: " ++ fmt ++ "\n", .{sw.label()} ++ args);
}

/// Override a single switch in tests without mutating process environment variables.
/// Pass `null` to clear the override and restore the environment value. Returns the previous override.
pub fn setOverrideForTest(sw: Switch, val: ?bool) ?bool {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const cur = g_effective.load(.acquire);
    const env_bits = if ((cur & INIT_BIT) != 0) g_env_bits.load(.monotonic) else readEnvBitsLocked();
    var ovr_mask = g_ovr_mask.load(.monotonic);
    var ovr_val = g_ovr_val.load(.monotonic);
    const b = sw.bit();
    const prev: ?bool = if ((ovr_mask & b) != 0) ((ovr_val & b) != 0) else null;
    if (val) |on| {
        ovr_mask |= b;
        if (on) {
            ovr_val |= b;
        } else {
            ovr_val &= ~b;
        }
    } else {
        ovr_mask &= ~b;
        ovr_val &= ~b;
    }
    _ = publishEffectiveLocked(env_bits, ovr_mask, ovr_val);
    return prev;
}

/// Clears all test overrides and resets first-engagement log latches.
pub fn clearAllOverridesForTest() void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const cur = g_effective.load(.acquire);
    const env_bits = if ((cur & INIT_BIT) != 0) g_env_bits.load(.monotonic) else readEnvBitsLocked();
    _ = publishEffectiveLocked(env_bits, 0, 0);
    g_logged_bits.store(0, .monotonic);
}

/// Forces re-reading process environment variables on the next query (preserving active overrides).
pub fn reloadEnvForTest() void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const env_bits = readEnvBitsLocked();
    const ovr_mask = g_ovr_mask.load(.monotonic);
    const ovr_val = g_ovr_val.load(.monotonic);
    _ = publishEffectiveLocked(env_bits, ovr_mask, ovr_val);
}

// ── Quicksilver Composable Execution Bridge ──────────────────────────────────

const QsBridge = if (kit.has_quicksilver) struct {
    const qs = kit.qs;
    const Tensor = qs.Tensor;

    var g_bridge_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var g_standalone_ctx: ?qs.Context = null;
    var g_scratch_arena: ?qs.Arena = null;
    var g_scratch_ctx: ?*qs.Context = null;

    fn getStandaloneContextLocked() !*qs.Context {
        if (g_standalone_ctx) |*c| return c;
        g_standalone_ctx = try qs.Context.init(std.heap.c_allocator);
        return &g_standalone_ctx.?;
    }

    fn getScratchArenaLocked(ctx: *qs.Context, min_bytes: usize) !*qs.Arena {
        const want = @max(min_bytes, 16 * 1024 * 1024);
        if (g_scratch_arena) |*a| {
            if (g_scratch_ctx == ctx and a.capacity() >= want) {
                a.reset();
                return a;
            }
            a.deinit();
            g_scratch_arena = null;
            g_scratch_ctx = null;
        }
        g_scratch_arena = try qs.Arena.init(ctx.dev, want);
        g_scratch_ctx = ctx;
        return &g_scratch_arena.?;
    }

    inline fn toQsArr(a: Array) qs.mlx.mlx_array {
        return .{ .ctx = a.ctx };
    }

    fn toQsDtype(dt: mlx.mlx_dtype) !qs.DType {
        return switch (dt) {
            .bfloat16 => .bfloat16,
            .float32 => .float32,
            .float16 => .float16,
            .int32 => .int32,
            .uint32 => .uint32,
            .int8 => .int8,
            .uint8 => .uint8,
            .int16 => .int16,
            .uint16 => .uint16,
            .int64 => .int64,
            .uint64 => .uint64,
            .bool_ => .bool_,
            else => error.UnsupportedComposableDType,
        };
    }

    fn rawHostPtr(arr: Array, dt: mlx.mlx_dtype) !*const anyopaque {
        return switch (dt) {
            .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(arr) orelse return error.ComposableArrayUnreadable),
            .float32 => @ptrCast(mlx.mlx_array_data_float32(arr) orelse return error.ComposableArrayUnreadable),
            .float16 => @ptrCast(mlx.mlx_array_data_float16(arr) orelse return error.ComposableArrayUnreadable),
            .int32 => @ptrCast(mlx.mlx_array_data_int32(arr) orelse return error.ComposableArrayUnreadable),
            .uint32 => @ptrCast(mlx.mlx_array_data_uint32(arr) orelse return error.ComposableArrayUnreadable),
            .uint8 => @ptrCast(mlx.mlx_array_data_uint8(arr) orelse return error.ComposableArrayUnreadable),
            .uint16 => @ptrCast(mlx.mlx_array_data_uint16(arr) orelse return error.ComposableArrayUnreadable),
            .uint64 => @ptrCast(mlx.mlx_array_data_uint64(arr) orelse return error.ComposableArrayUnreadable),
            .bool_ => @ptrCast(mlx.mlx_array_data_bool(arr) orelse return error.ComposableArrayUnreadable),
            else => error.UnsupportedComposableDType,
        };
    }

    fn uploadToArena(arena: *qs.Arena, arr: Array, s: Stream) !Tensor {
        var cont = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cont);
        try mlx.check(mlx.mlx_contiguous(&cont, arr, false, s));
        try mlx.check(mlx.mlx_array_eval(cont));
        const dt = mlx.mlx_array_dtype(cont);
        const qdt = try toQsDtype(dt);
        const sh = mlx.getShape(cont);
        if (sh.len == 0 or sh.len > qs.types.MAX_DIMS) return error.InvalidShape;
        var dims: [qs.types.MAX_DIMS]i32 = @splat(0);
        for (sh, 0..) |d, i| dims[i] = @intCast(d);
        const t = try arena.allocTensor(dims[0..sh.len], qdt);
        const nbytes = t.nbytes();
        if (nbytes > 0) {
            const src_ptr: [*]const u8 = @ptrCast(try rawHostPtr(cont, dt));
            const dst_ptr: [*]u8 = @ptrCast(t.host_ptr orelse return error.ComposableArenaHostNull);
            @memcpy(dst_ptr[0..nbytes], src_ptr[0..nbytes]);
        }
        return t;
    }

    fn tensorToNewMlxArray(t: Tensor, dt: mlx.mlx_dtype) !Array {
        var sh: [qs.types.MAX_DIMS]c_int = @splat(0);
        for (0..t.ndim) |i| sh[i] = @intCast(t.shape[i]);
        const ptr = t.host_ptr orelse return error.ComposableArenaHostNull;
        const out = mlx.mlx_array_new_data(ptr, &sh, @intCast(t.ndim), dt);
        if (out.ctx == null) return error.OutOfMemory;
        return out;
    }

    fn retainInSessionIfNeeded(sess: *qs.mlx.ActiveSession, arrs: []const Array, is_write: bool) void {
        const ep = sess.epoch;
        for (arrs) |a| {
            const raw_ptr = a.ctx orelse continue;
            const box: *qs.mlx.ArrayBox = @ptrCast(@alignCast(raw_ptr));
            var root = box;
            while (true) {
                switch (root.storage) {
                    .view_of => |p| root = p,
                    else => break,
                }
            }
            if (ep != 0) {
                if (is_write) {
                    _ = root.write_epochs[0].fetchMax(ep, .acq_rel);
                } else {
                    _ = root.use_epochs[0].fetchMax(ep, .acq_rel);
                }
            }
            if (sess.record_only) {
                if (sess.capture_retained) |ret_list| {
                    if (box.tensor.patch_id == null) {
                        switch (root.storage) {
                            .tiny_const, .pooled_buf, .owned_buf => {
                                var exists = false;
                                for (ret_list.items) |existing| {
                                    if (existing == root) {
                                        exists = true;
                                        break;
                                    }
                                }
                                if (!exists) {
                                    _ = root.refcount.fetchAdd(1, .monotonic);
                                    ret_list.append(sess.capture_allocator, root) catch {
                                        _ = root.refcount.fetchSub(1, .acq_rel);
                                        sess.non_recordable = true;
                                        return;
                                    };
                                }
                            },
                            .managed_payload => {
                                sess.capture_saw_managed_read = true;
                                if (is_write) sess.capture_saw_managed_write = true;
                            },
                            .empty, .arena_ref, .view_of => {},
                        }
                    }
                }
            }
        }
    }

    fn prepareSessionOp(sess: *qs.mlx.ActiveSession, inputs: []const Array, outputs: []const Array) void {
        retainInSessionIfNeeded(sess, inputs, false);
        retainInSessionIfNeeded(sess, outputs, true);
        if (sess.barrier_tracker) |bt| {
            if (bt.enabled) {
                var in_boxes: [16]*qs.mlx.ArrayBox = undefined;
                var in_n: usize = 0;
                for (inputs) |a| {
                    if (a.ctx) |p| {
                        if (in_n < in_boxes.len) {
                            in_boxes[in_n] = @ptrCast(@alignCast(p));
                            in_n += 1;
                        }
                    }
                }
                var out_boxes: [8]*qs.mlx.ArrayBox = undefined;
                var out_n: usize = 0;
                for (outputs) |a| {
                    if (a.ctx) |p| {
                        if (out_n < out_boxes.len) {
                            out_boxes[out_n] = @ptrCast(@alignCast(p));
                            out_n += 1;
                        }
                    }
                }
                bt.prepareOp(sess.enc, in_boxes[0..in_n], out_boxes[0..out_n], 0);
            }
        }
    }

    const ContigBorrow = struct {
        arr: Array,
        owned: bool,
        tensor: Tensor,

        fn deinit(self: *ContigBorrow) void {
            if (self.owned) cmm.freeArr(&self.arr);
        }
    };

    fn borrowContigZeroMlx(arr: Array, s: Stream) !ContigBorrow {
        const t0 = try qs.mlx.asTensor(toQsArr(arr));
        if (t0.isRowContiguous()) {
            return .{ .arr = arr, .owned = false, .tensor = t0 };
        }
        var c = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
        const tc = try qs.mlx.asTensor(toQsArr(c));
        return .{ .arr = c, .owned = true, .tensor = tc };
    }

    fn allocEmptyZeroMlx(dims: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_empty(&out, dims.ptr, dims.len, dt, s));
        return out;
    }

    fn q4G64Linear(sw: Switch, x: Array, w: Array, scales: Array, biases: Array, s: Stream) !?Array {
        if (mlx.mlx_array_dtype(x) != .bfloat16) return null;
        if (mlx.mlx_array_dtype(w) != .uint32) return null;
        if (mlx.mlx_array_dtype(scales) != .bfloat16 or mlx.mlx_array_dtype(biases) != .bfloat16) return null;
        const x_sh = mlx.getShape(x);
        const w_sh = mlx.getShape(w);
        if (x_sh.len < 2 or x_sh.len > 3 or w_sh.len != 2) return null;
        const k = x_sh[x_sh.len - 1];
        const n = w_sh[0];
        if (k <= 0 or n <= 0 or @rem(k, 64) != 0) return null;

        var out_sh: [3]c_int = .{ 0, 0, 0 };
        for (x_sh, 0..) |d, i| out_sh[i] = d;
        out_sh[x_sh.len - 1] = n;

        logEngaged(sw, "qs.llm.linear(q4_g64_affine) N={d} K={d}", .{ n, k });

        if (kit.zeroMlxEnabled()) {
            var xb = try borrowContigZeroMlx(x, s);
            defer xb.deinit();
            var wb = try borrowContigZeroMlx(w, s);
            defer wb.deinit();
            var sb = try borrowContigZeroMlx(scales, s);
            defer sb.deinit();
            var bb = try borrowContigZeroMlx(biases, s);
            defer bb.deinit();

            const x_2d = if (xb.tensor.ndim == 3)
                try xb.tensor.reshape(&.{ xb.tensor.shape[0] * xb.tensor.shape[1], xb.tensor.shape[2] })
            else
                xb.tensor;
            const qw: qs.llm.Weight = .{
                .format = .q4_g64_affine,
                .weight = wb.tensor,
                .scales = sb.tensor,
                .biases = bb.tensor,
            };

            const m_rows: u32 = @intCast(x_2d.shape[0]);
            const n_u32: u32 = @intCast(n);
            const k_u32: u32 = @intCast(k);

            if (qs.mlx.currentSession()) |sess| {
                const out = try allocEmptyZeroMlx(out_sh[0..x_sh.len], .bfloat16, s);
                errdefer _ = mlx.mlx_array_free(out);
                const out_t = try qs.mlx.asTensor(toQsArr(out));
                const out_2d = if (out_t.ndim == 3)
                    try out_t.reshape(&.{ out_t.shape[0] * out_t.shape[1], out_t.shape[2] })
                else
                    out_t;
                const sc_bytes = qs.mlx_nax_qmm.scratchBytesNeeded(
                    sess.ctx.dev,
                    m_rows,
                    n_u32,
                    k_u32,
                    4,
                    x_2d.byte_offset,
                    wb.tensor.byte_offset,
                    sb.tensor.byte_offset,
                );
                var sc_arr: Array = .{ .ctx = null };
                defer cmm.freeArr(&sc_arr);
                var sc_t: ?Tensor = null;
                if (sc_bytes > 0) {
                    const sc_len: c_int = std.math.cast(c_int, sc_bytes) orelse return error.InvalidShape;
                    sc_arr = try allocEmptyZeroMlx(&.{sc_len}, .uint8, s);
                    sc_t = try qs.mlx.asTensor(toQsArr(sc_arr));
                    prepareSessionOp(sess, &.{ xb.arr, wb.arr, sb.arr, bb.arr }, &.{ out, sc_arr });
                } else {
                    prepareSessionOp(sess, &.{ xb.arr, wb.arr, sb.arr, bb.arr }, &.{out});
                }
                if (sc_t != null) {
                    try qs.ops.q4G64GemmWithScratch(
                        sess.ctx.dev,
                        &sess.ctx.pipelines,
                        sess.enc,
                        x_2d,
                        wb.tensor,
                        sb.tensor,
                        bb.tensor,
                        out_2d,
                        sc_t,
                    );
                } else {
                    try qs.ext.llm.quantLinear(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, x_2d, qw, out_2d);
                }
                return out;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out = try allocEmptyZeroMlx(out_sh[0..x_sh.len], .bfloat16, s);
            errdefer _ = mlx.mlx_array_free(out);
            const out_t = try qs.mlx.asTensor(toQsArr(out));
            const out_2d = if (out_t.ndim == 3)
                try out_t.reshape(&.{ out_t.shape[0] * out_t.shape[1], out_t.shape[2] })
            else
                out_t;
            const ctx = try qs.mlx.getContext();
            const sc_bytes = qs.mlx_nax_qmm.scratchBytesNeeded(
                ctx.dev,
                m_rows,
                n_u32,
                k_u32,
                4,
                x_2d.byte_offset,
                wb.tensor.byte_offset,
                sb.tensor.byte_offset,
            );
            var sc_arr: Array = .{ .ctx = null };
            defer cmm.freeArr(&sc_arr);
            var sc_t: ?Tensor = null;
            if (sc_bytes > 0) {
                const sc_len: c_int = std.math.cast(c_int, sc_bytes) orelse return error.InvalidShape;
                sc_arr = try allocEmptyZeroMlx(&.{sc_len}, .uint8, s);
                sc_t = try qs.mlx.asTensor(toQsArr(sc_arr));
            }
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            if (sc_t != null) {
                try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_2d, wb.tensor, sb.tensor, bb.tensor, out_2d, sc_t);
            } else {
                try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_2d, qw, out_2d);
            }
            enc.end();
            _ = try cmd.commitAndWait();
            return out;
        }

        // Non-Zero-MLX mode (e.g. Stock MLX gpu-test comparing hand kernel vs Quicksilver composable kernel).
        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const m_rows_u64: u64 = @intCast(if (x_sh.len == 3) x_sh[0] * x_sh[1] else x_sh[0]);
        const est_bytes = cmm.arrayNbytes(x) + cmm.arrayNbytes(w) + cmm.arrayNbytes(scales) + cmm.arrayNbytes(biases) +
            m_rows_u64 * @as(u64, @intCast(n)) * 4 + (8 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const xt = try uploadToArena(arena, x, s);
        const wt = try uploadToArena(arena, w, s);
        const st = try uploadToArena(arena, scales, s);
        const bt = try uploadToArena(arena, biases, s);
        const qw: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = wt, .scales = st, .biases = bt };
        const x_2d = if (xt.ndim == 3) try xt.reshape(&.{ xt.shape[0] * xt.shape[1], xt.shape[2] }) else xt;
        const sc_bytes = qs.mlx_nax_qmm.scratchBytesNeeded(
            ctx.dev,
            @intCast(x_2d.shape[0]),
            @intCast(n),
            @intCast(k),
            4,
            x_2d.byte_offset,
            wt.byte_offset,
            st.byte_offset,
        );

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const y_2d = if (sc_bytes > 0) blk_sc: {
            const sc_t = try arena.allocTensor(&.{@intCast(sc_bytes)}, .uint8);
            const y_t = try arena.allocTensor(&.{ x_2d.shape[0], @intCast(n) }, .bfloat16);
            try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &step.enc, x_2d, wt, st, bt, y_t, sc_t);
            break :blk_sc y_t;
        } else try step.linear(x_2d, qw);
        try step.submit();
        _ = try step.wait();

        const y_shaped = if (x_sh.len == 3)
            try y_2d.reshape(&.{ @intCast(out_sh[0]), @intCast(out_sh[1]), @intCast(out_sh[2]) })
        else
            y_2d;
        return try tensorToNewMlxArray(y_shaped, .bfloat16);
    }

    fn routedQ4G64Moe(
        sw: Switch,
        x_2d: Array,
        inds: Array,
        scores: Array,
        gu_w: Array,
        gu_s: Array,
        gu_b: Array,
        dn_w: Array,
        dn_s: Array,
        dn_b: Array,
        s: Stream,
    ) !?Array {
        if (mlx.mlx_array_dtype(gu_w) != .uint32 or mlx.mlx_array_dtype(dn_w) != .uint32) return null;
        if (mlx.mlx_array_dtype(gu_s) != .bfloat16 or mlx.mlx_array_dtype(gu_b) != .bfloat16) return null;
        if (mlx.mlx_array_dtype(dn_s) != .bfloat16 or mlx.mlx_array_dtype(dn_b) != .bfloat16) return null;
        const x_sh = mlx.getShape(x_2d);
        const i_sh = mlx.getShape(inds);
        const s_sh = mlx.getShape(scores);
        const gu_sh = mlx.getShape(gu_w);
        const dn_sh = mlx.getShape(dn_w);
        if (x_sh.len != 2 or i_sh.len != 2 or s_sh.len != 2 or gu_sh.len != 3 or dn_sh.len != 3) return null;
        const m = x_sh[0];
        const k = x_sh[1];
        const topk = i_sh[1];
        const two_inter = gu_sh[1];
        if (m <= 0 or k <= 0 or topk <= 0 or @rem(k, 64) != 0 or @rem(two_inter, 2) != 0) return null;
        const inter = @divExact(two_inter, 2);
        if (@rem(inter, 64) != 0) return null;

        var x_bf_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&x_bf_owned);
        const x_bf: Array = if (mlx.mlx_array_dtype(x_2d) == .bfloat16) x_2d else blk_x: {
            x_bf_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&x_bf_owned, x_2d, .bfloat16, s));
            break :blk_x x_bf_owned;
        };

        var ids_i32_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&ids_i32_owned);
        const ids_i32: Array = if (mlx.mlx_array_dtype(inds) == .int32) inds else blk_i: {
            ids_i32_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&ids_i32_owned, inds, .int32, s));
            break :blk_i ids_i32_owned;
        };

        var scores_f32_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&scores_f32_owned);
        const scores_f32: Array = if (mlx.mlx_array_dtype(scores) == .float32) scores else blk_s: {
            scores_f32_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&scores_f32_owned, scores, .float32, s));
            break :blk_s scores_f32_owned;
        };

        logEngaged(sw, "qs.llm groupedLinear+gated+combine(q4_g64_affine) M={d} E={d} topk={d} K={d} I={d}", .{ m, gu_sh[0], topk, k, inter });

        if (kit.zeroMlxEnabled()) {
            var xb = try borrowContigZeroMlx(x_bf, s);
            defer xb.deinit();
            var ib = try borrowContigZeroMlx(ids_i32, s);
            defer ib.deinit();
            var scb = try borrowContigZeroMlx(scores_f32, s);
            defer scb.deinit();
            var guwb = try borrowContigZeroMlx(gu_w, s);
            defer guwb.deinit();
            var gusb = try borrowContigZeroMlx(gu_s, s);
            defer gusb.deinit();
            var gubb = try borrowContigZeroMlx(gu_b, s);
            defer gubb.deinit();
            var dnwb = try borrowContigZeroMlx(dn_w, s);
            defer dnwb.deinit();
            var dnsb = try borrowContigZeroMlx(dn_s, s);
            defer dnsb.deinit();
            var dnbb = try borrowContigZeroMlx(dn_b, s);
            defer dnbb.deinit();

            const gu_bank: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = guwb.tensor, .scales = gusb.tensor, .biases = gubb.tensor };
            const dn_bank: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = dnwb.tensor, .scales = dnsb.tensor, .biases = dnbb.tensor };

            if (qs.mlx.currentSession()) |sess| {
                const gu_arr = try allocEmptyZeroMlx(&.{ m, topk, two_inter }, .bfloat16, s);
                defer _ = mlx.mlx_array_free(gu_arr);
                const act_arr = try allocEmptyZeroMlx(&.{ m, topk, inter }, .bfloat16, s);
                defer _ = mlx.mlx_array_free(act_arr);
                const dn_arr = try allocEmptyZeroMlx(&.{ m, topk, k }, .bfloat16, s);
                defer _ = mlx.mlx_array_free(dn_arr);
                const out_arr = try allocEmptyZeroMlx(&.{ m, k }, .bfloat16, s);
                errdefer _ = mlx.mlx_array_free(out_arr);

                const gu_t = try qs.mlx.asTensor(toQsArr(gu_arr));
                const act_t = try qs.mlx.asTensor(toQsArr(act_arr));
                const dn_t = try qs.mlx.asTensor(toQsArr(dn_arr));
                const out_t = try qs.mlx.asTensor(toQsArr(out_arr));

                prepareSessionOp(sess, &.{ xb.arr, ib.arr, guwb.arr, gusb.arr, gubb.arr }, &.{gu_arr});
                try qs.ext.llm.dispatchGrouped(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, xb.tensor, gu_bank, ib.tensor, gu_t);
                prepareSessionOp(sess, &.{gu_arr}, &.{act_arr});
                try qs.ext.llm.fusedSwiglu(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, gu_t, act_t);
                prepareSessionOp(sess, &.{ act_arr, ib.arr, dnwb.arr, dnsb.arr, dnbb.arr }, &.{dn_arr});
                try qs.ext.llm.dispatchGrouped(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, act_t, dn_bank, ib.tensor, dn_t);
                prepareSessionOp(sess, &.{ dn_arr, scb.arr }, &.{out_arr});
                try qs.ext.llm.dispatchCombine(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, dn_t, scb.tensor, out_t);
                return out_arr;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out_arr = try allocEmptyZeroMlx(&.{ m, k }, .bfloat16, s);
            errdefer _ = mlx.mlx_array_free(out_arr);
            const out_t = try qs.mlx.asTensor(toQsArr(out_arr));

            _ = std.c.pthread_mutex_lock(&g_bridge_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
            const ctx = try qs.mlx.getContext();
            const scratch_need: usize = @as(usize, @intCast(m * topk)) * @as(usize, @intCast(two_inter + inter + k)) * 2 + (2 * 1024 * 1024);
            const arena = try getScratchArenaLocked(ctx, scratch_need);
            var step = try qs.llm.Step.begin(ctx, arena);
            defer step.deinit();
            const gu_t = try step.groupedLinear(xb.tensor, gu_bank, ib.tensor);
            const act_t = try step.gated(gu_t, .silu);
            const dn_t = try step.groupedLinear(act_t, dn_bank, ib.tensor);
            const comb_t = try step.combine(dn_t, scb.tensor);
            try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &step.enc, comb_t, out_t);
            try step.submit();
            _ = try step.wait();
            return out_arr;
        }

        // Non-Zero-MLX mode (Stock MLX gpu-test comparing hand kernel vs Quicksilver composable qs.llm.Step).
        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const est_bytes: usize = @intCast(
            cmm.arrayNbytes(x_bf) + cmm.arrayNbytes(ids_i32) + cmm.arrayNbytes(scores_f32) +
                cmm.arrayNbytes(gu_w) + cmm.arrayNbytes(gu_s) + cmm.arrayNbytes(gu_b) +
                cmm.arrayNbytes(dn_w) + cmm.arrayNbytes(dn_s) + cmm.arrayNbytes(dn_b) +
                @as(u64, @intCast(m * topk)) * @as(u64, @intCast(two_inter + inter + k)) * 2 +
                @as(u64, @intCast(m * k)) * 2 + (4 * 1024 * 1024),
        );
        const arena = try getScratchArenaLocked(ctx, est_bytes);
        const mark = arena.mark();
        defer arena.restore(mark);

        const xt = try uploadToArena(arena, x_bf, s);
        const idst = try uploadToArena(arena, ids_i32, s);
        const sct = try uploadToArena(arena, scores_f32, s);
        const gu_bank: qs.llm.Weight = .{
            .format = .q4_g64_affine,
            .weight = try uploadToArena(arena, gu_w, s),
            .scales = try uploadToArena(arena, gu_s, s),
            .biases = try uploadToArena(arena, gu_b, s),
        };
        const dn_bank: qs.llm.Weight = .{
            .format = .q4_g64_affine,
            .weight = try uploadToArena(arena, dn_w, s),
            .scales = try uploadToArena(arena, dn_s, s),
            .biases = try uploadToArena(arena, dn_b, s),
        };

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const gu_t = try step.groupedLinear(xt, gu_bank, idst);
        const act_t = try step.gated(gu_t, .silu);
        const dn_t = try step.groupedLinear(act_t, dn_bank, idst);
        const comb_t = try step.combine(dn_t, sct);
        try step.submit();
        _ = try step.wait();

        return try tensorToNewMlxArray(comb_t, .bfloat16);
    }

    fn bf16LinearNn(sw: Switch, x: Array, w_kn: Array, s: Stream) !?Array {
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_kn) != .bfloat16) return null;
        const x_sh = mlx.getShape(x);
        const w_sh = mlx.getShape(w_kn);
        if (x_sh.len < 2 or x_sh.len > 3 or w_sh.len != 2) return null;
        const k = x_sh[x_sh.len - 1];
        const n = w_sh[1];
        if (k <= 0 or n <= 0 or w_sh[0] != k) return null;

        var out_sh: [3]c_int = .{ 0, 0, 0 };
        for (x_sh, 0..) |d, i| out_sh[i] = d;
        out_sh[x_sh.len - 1] = n;

        logEngaged(sw, "qs.llm.linear(bf16_nn) N={d} K={d}", .{ n, k });

        if (kit.zeroMlxEnabled()) {
            var xb = try borrowContigZeroMlx(x, s);
            defer xb.deinit();
            var wb = try borrowContigZeroMlx(w_kn, s);
            defer wb.deinit();

            const x_2d = if (xb.tensor.ndim == 3)
                try xb.tensor.reshape(&.{ xb.tensor.shape[0] * xb.tensor.shape[1], xb.tensor.shape[2] })
            else
                xb.tensor;
            const qw: qs.llm.Weight = .{ .format = .bf16_nn, .weight = wb.tensor };

            if (qs.mlx.currentSession()) |sess| {
                const out = try allocEmptyZeroMlx(out_sh[0..x_sh.len], .bfloat16, s);
                errdefer _ = mlx.mlx_array_free(out);
                const out_t = try qs.mlx.asTensor(toQsArr(out));
                const out_2d = if (out_t.ndim == 3)
                    try out_t.reshape(&.{ out_t.shape[0] * out_t.shape[1], out_t.shape[2] })
                else
                    out_t;
                prepareSessionOp(sess, &.{ xb.arr, wb.arr }, &.{out});
                try qs.ext.llm.quantLinear(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, x_2d, qw, out_2d);
                return out;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out = try allocEmptyZeroMlx(out_sh[0..x_sh.len], .bfloat16, s);
            errdefer _ = mlx.mlx_array_free(out);
            const out_t = try qs.mlx.asTensor(toQsArr(out));
            const out_2d = if (out_t.ndim == 3)
                try out_t.reshape(&.{ out_t.shape[0] * out_t.shape[1], out_t.shape[2] })
            else
                out_t;
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_2d, qw, out_2d);
            enc.end();
            _ = try cmd.commitAndWait();
            return out;
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const m_rows_u64: u64 = @intCast(if (x_sh.len == 3) x_sh[0] * x_sh[1] else x_sh[0]);
        const est_bytes = cmm.arrayNbytes(x) + cmm.arrayNbytes(w_kn) + m_rows_u64 * @as(u64, @intCast(n)) * 4 + (4 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const xt = try uploadToArena(arena, x, s);
        const wt = try uploadToArena(arena, w_kn, s);
        const x_2d = if (xt.ndim == 3) try xt.reshape(&.{ xt.shape[0] * xt.shape[1], xt.shape[2] }) else xt;
        const qw: qs.llm.Weight = .{ .format = .bf16_nn, .weight = wt };

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const y_2d = try step.linear(x_2d, qw);
        try step.submit();
        _ = try step.wait();

        const y_shaped = if (x_sh.len == 3)
            try y_2d.reshape(&.{ @intCast(out_sh[0]), @intCast(out_sh[1]), @intCast(out_sh[2]) })
        else
            y_2d;
        return try tensorToNewMlxArray(y_shaped, .bfloat16);
    }

    fn moeRouteTopK(sw: Switch, logits: Array, k: c_int, out_dt: mlx.mlx_dtype, s: Stream) !?RouteTopKResult {
        if (out_dt != .bfloat16 and out_dt != .float32) return null;
        const l_sh = mlx.getShape(logits);
        if (l_sh.len != 2) return null;
        const m = l_sh[0];
        const e = l_sh[1];
        if (m <= 0 or e <= 0 or e > 512 or k <= 0 or k > 16 or k > e) return null;

        var logits_bf_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&logits_bf_owned);
        const logits_bf: Array = if (mlx.mlx_array_dtype(logits) == .bfloat16) logits else blk_l: {
            logits_bf_owned = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&logits_bf_owned, logits, .bfloat16, s));
            break :blk_l logits_bf_owned;
        };

        const cfg: qs.ext.llm.MoeRouteConfig = .{
            .top_k = @intCast(k),
            .use_sigmoid = false,
            .renorm = true,
            .route_scale = 1.0,
        };
        const out_dims = [_]c_int{ m, k };

        logEngaged(sw, "qs.ext.llm.moeRouteTopK M={d} E={d} K={d}", .{ m, e, k });

        if (kit.zeroMlxEnabled()) {
            var lb = try borrowContigZeroMlx(logits_bf, s);
            defer lb.deinit();

            if (qs.mlx.currentSession()) |sess| {
                const ids_arr = try allocEmptyZeroMlx(&out_dims, .int32, s);
                errdefer _ = mlx.mlx_array_free(ids_arr);
                const w_arr = try allocEmptyZeroMlx(&out_dims, out_dt, s);
                errdefer _ = mlx.mlx_array_free(w_arr);
                const ids_t = try qs.mlx.asTensor(toQsArr(ids_arr));
                const w_t = try qs.mlx.asTensor(toQsArr(w_arr));
                prepareSessionOp(sess, &.{lb.arr}, &.{ ids_arr, w_arr });
                try qs.ext.llm.moeRouteTopK(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, lb.tensor, null, ids_t, w_t, cfg);
                return .{ .inds = ids_arr, .scores = w_arr };
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const ids_arr = try allocEmptyZeroMlx(&out_dims, .int32, s);
            errdefer _ = mlx.mlx_array_free(ids_arr);
            const w_arr = try allocEmptyZeroMlx(&out_dims, out_dt, s);
            errdefer _ = mlx.mlx_array_free(w_arr);
            const ids_t = try qs.mlx.asTensor(toQsArr(ids_arr));
            const w_t = try qs.mlx.asTensor(toQsArr(w_arr));
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, lb.tensor, null, ids_t, w_t, cfg);
            enc.end();
            _ = try cmd.commitAndWait();
            return .{ .inds = ids_arr, .scores = w_arr };
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const est_bytes = cmm.arrayNbytes(logits_bf) + @as(u64, @intCast(m * k)) * 16 + (2 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const lt = try uploadToArena(arena, logits_bf, s);
        const q_out_dt: qs.DType = if (out_dt == .bfloat16) .bfloat16 else .float32;
        const ids_t = try arena.allocTensor(&.{ m, k }, .int32);
        const w_t = try arena.allocTensor(&.{ m, k }, q_out_dt);

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &step.enc, lt, null, ids_t, w_t, cfg);
        try step.submit();
        _ = try step.wait();

        const ids_arr = try tensorToNewMlxArray(ids_t, .int32);
        errdefer _ = mlx.mlx_array_free(ids_arr);
        const w_arr = try tensorToNewMlxArray(w_t, out_dt);
        return .{ .inds = ids_arr, .scores = w_arr };
    }

    fn kvAppendPairBf16(
        sw: Switch,
        k_buf: *Array,
        v_buf: *Array,
        k_src: Array,
        v_src: Array,
        step: u64,
        s: Stream,
    ) !bool {
        if (k_buf.ctx == null or v_buf.ctx == null or k_src.ctx == null or v_src.ctx == null) return false;
        if (mlx.mlx_array_dtype(k_buf.*) != .bfloat16 or mlx.mlx_array_dtype(v_buf.*) != .bfloat16) return false;
        if (mlx.mlx_array_dtype(k_src) != .bfloat16 or mlx.mlx_array_dtype(v_src) != .bfloat16) return false;
        const ks_sh = mlx.getShape(k_src);
        const vs_sh = mlx.getShape(v_src);
        const kd_sh = mlx.getShape(k_buf.*);
        const vd_sh = mlx.getShape(v_buf.*);
        if (ks_sh.len != 4 or vs_sh.len != 4 or kd_sh.len != 4 or vd_sh.len != 4) return false;
        if (!std.mem.eql(c_int, ks_sh, vs_sh) or !std.mem.eql(c_int, kd_sh, vd_sh)) return false;
        if (kd_sh[0] != ks_sh[0] or kd_sh[1] != ks_sh[1] or kd_sh[3] != ks_sh[3]) return false;
        if (ks_sh[2] <= 0 or kd_sh[2] <= 0) return false;
        const step_u32 = std.math.cast(u32, step) orelse return false;
        const add_u32 = std.math.cast(u32, ks_sh[2]) orelse return false;
        const cap_u32 = std.math.cast(u32, kd_sh[2]) orelse return false;
        if (step_u32 > cap_u32 or add_u32 > cap_u32 - step_u32) return false;

        logEngaged(sw, "qs.ops.kvAppendPairBf16 HKV={d} D={d} S={d}", .{ ks_sh[1], ks_sh[3], ks_sh[2] });

        if (kit.zeroMlxEnabled()) {
            const kd_t = try qs.mlx.asTensor(toQsArr(k_buf.*));
            const vd_t = try qs.mlx.asTensor(toQsArr(v_buf.*));
            if (kd_t.strides[3] != 1 or vd_t.strides[3] != 1) return false;
            if (kd_t.strides[0] < 0 or kd_t.strides[1] < 0 or kd_t.strides[2] < 0) return false;
            if (vd_t.strides[0] < 0 or vd_t.strides[1] < 0 or vd_t.strides[2] < 0) return false;

            const ks_t0 = try qs.mlx.asTensor(toQsArr(k_src));
            var ksb: ContigBorrow = if (ks_t0.strides[3] == 1 and ks_t0.strides[0] >= 0 and ks_t0.strides[1] >= 0 and ks_t0.strides[2] >= 0)
                .{ .arr = k_src, .owned = false, .tensor = ks_t0 }
            else
                try borrowContigZeroMlx(k_src, s);
            defer ksb.deinit();

            const vs_t0 = try qs.mlx.asTensor(toQsArr(v_src));
            var vsb: ContigBorrow = if (vs_t0.strides[3] == 1 and vs_t0.strides[0] >= 0 and vs_t0.strides[1] >= 0 and vs_t0.strides[2] >= 0)
                .{ .arr = v_src, .owned = false, .tensor = vs_t0 }
            else
                try borrowContigZeroMlx(v_src, s);
            defer vsb.deinit();

            if (qs.mlx.currentSession()) |sess| {
                prepareSessionOp(sess, &.{ ksb.arr, vsb.arr }, &.{ k_buf.*, v_buf.* });
                try qs.ops.kvAppendPairBf16(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, ksb.tensor, vsb.tensor, kd_t, vd_t, step_u32);
                return true;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &enc, ksb.tensor, vsb.tensor, kd_t, vd_t, step_u32);
            enc.end();
            _ = try cmd.commitAndWait();
            return true;
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const est_bytes = cmm.arrayNbytes(k_buf.*) + cmm.arrayNbytes(v_buf.*) + cmm.arrayNbytes(k_src) + cmm.arrayNbytes(v_src) + (2 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const kd_t = try uploadToArena(arena, k_buf.*, s);
        const vd_t = try uploadToArena(arena, v_buf.*, s);
        const ks_t = try uploadToArena(arena, k_src, s);
        const vs_t = try uploadToArena(arena, v_src, s);

        var step_enc = try qs.llm.Step.begin(ctx, arena);
        defer step_enc.deinit();
        try qs.ops.kvAppendPairBf16(ctx.dev, &ctx.pipelines, &step_enc.enc, ks_t, vs_t, kd_t, vd_t, step_u32);
        try step_enc.submit();
        _ = try step_enc.wait();

        const new_k = try tensorToNewMlxArray(kd_t, .bfloat16);
        errdefer _ = mlx.mlx_array_free(new_k);
        const new_v = try tensorToNewMlxArray(vd_t, .bfloat16);
        cmm.freeArr(k_buf);
        cmm.freeArr(v_buf);
        k_buf.* = new_k;
        v_buf.* = new_v;
        return true;
    }

    fn fusedSwiglu(sw: Switch, gate_up: Array, s: Stream) !?Array {
        if (mlx.mlx_array_dtype(gate_up) != .bfloat16) return null;
        const sh = mlx.getShape(gate_up);
        if (sh.len < 2 or sh.len > 3) return null;
        const two_i = sh[sh.len - 1];
        if (two_i <= 0 or @rem(two_i, 2) != 0) return null;
        const inter = @divExact(two_i, 2);

        var out_sh: [3]c_int = .{ 0, 0, 0 };
        for (sh, 0..) |d, i| out_sh[i] = d;
        out_sh[sh.len - 1] = inter;

        logEngaged(sw, "qs.ext.llm.fusedSwiglu I={d} ndim={d}", .{ inter, sh.len });

        if (kit.zeroMlxEnabled()) {
            var gb = try borrowContigZeroMlx(gate_up, s);
            defer gb.deinit();

            if (qs.mlx.currentSession()) |sess| {
                const out = try allocEmptyZeroMlx(out_sh[0..sh.len], .bfloat16, s);
                errdefer _ = mlx.mlx_array_free(out);
                const out_t = try qs.mlx.asTensor(toQsArr(out));
                prepareSessionOp(sess, &.{gb.arr}, &.{out});
                try qs.ext.llm.fusedSwiglu(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, gb.tensor, out_t);
                return out;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out = try allocEmptyZeroMlx(out_sh[0..sh.len], .bfloat16, s);
            errdefer _ = mlx.mlx_array_free(out);
            const out_t = try qs.mlx.asTensor(toQsArr(out));
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gb.tensor, out_t);
            enc.end();
            _ = try cmd.commitAndWait();
            return out;
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const est_bytes = cmm.arrayNbytes(gate_up) * 2 + (2 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const gt = try uploadToArena(arena, gate_up, s);
        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const act_t = try step.gated(gt, .silu);
        try step.submit();
        _ = try step.wait();

        return try tensorToNewMlxArray(act_t, .bfloat16);
    }

    fn rmsNorm(sw: Switch, x: Array, weight: Array, eps: f32, s: Stream) !?Array {
        const dt = mlx.mlx_array_dtype(x);
        if (dt != .bfloat16 and dt != .float32) return null;
        if (weight.ctx != null and mlx.mlx_array_dtype(weight) != dt) return null;
        const sh = mlx.getShape(x);
        if (sh.len == 0 or sh.len > qs.types.MAX_DIMS) return null;
        const h = sh[sh.len - 1];
        if (h <= 0) return null;

        logEngaged(sw, "qs.ops.rmsNorm H={d} ndim={d}", .{ h, sh.len });

        if (kit.zeroMlxEnabled()) {
            var xb = try borrowContigZeroMlx(x, s);
            defer xb.deinit();
            var wb: ContigBorrow = .{ .arr = .{ .ctx = null }, .owned = false, .tensor = .{} };
            defer wb.deinit();
            const wt_opt: ?Tensor = if (weight.ctx != null) blk_w: {
                wb = try borrowContigZeroMlx(weight, s);
                break :blk_w wb.tensor;
            } else null;

            if (qs.mlx.currentSession()) |sess| {
                const out = try allocEmptyZeroMlx(sh, dt, s);
                errdefer _ = mlx.mlx_array_free(out);
                const out_t = try qs.mlx.asTensor(toQsArr(out));
                if (weight.ctx != null) {
                    prepareSessionOp(sess, &.{ xb.arr, wb.arr }, &.{out});
                } else {
                    prepareSessionOp(sess, &.{xb.arr}, &.{out});
                }
                try qs.ops.rmsNorm(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, xb.tensor, wt_opt, out_t, eps);
                return out;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out = try allocEmptyZeroMlx(sh, dt, s);
            errdefer _ = mlx.mlx_array_free(out);
            const out_t = try qs.mlx.asTensor(toQsArr(out));
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, xb.tensor, wt_opt, out_t, eps);
            enc.end();
            _ = try cmd.commitAndWait();
            return out;
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const est_bytes = cmm.arrayNbytes(x) * 2 + (if (weight.ctx != null) cmm.arrayNbytes(weight) else 0) + (2 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const xt = try uploadToArena(arena, x, s);
        const wt_opt: ?Tensor = if (weight.ctx != null) try uploadToArena(arena, weight, s) else null;

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const out_t = if (dt == .bfloat16)
            try step.rmsNorm(xt, wt_opt, eps)
        else blk_f32: {
            const o = try arena.allocTensor(xt.shapeSlice(), xt.dtype);
            try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &step.enc, xt, wt_opt, o, eps);
            break :blk_f32 o;
        };
        try step.submit();
        _ = try step.wait();

        return try tensorToNewMlxArray(out_t, dt);
    }

    fn embedTake(sw: Switch, table: Array, ids: Array, s: Stream) !?Array {
        const dt = mlx.mlx_array_dtype(table);
        if (dt != .bfloat16 and dt != .float32) return null;
        if (mlx.mlx_array_dtype(ids) != .int32) return null;
        const t_sh = mlx.getShape(table);
        const i_sh = mlx.getShape(ids);
        if (t_sh.len != 2 or i_sh.len != 1) return null;
        const v = t_sh[0];
        const h = t_sh[1];
        const m = i_sh[0];
        if (v <= 0 or h <= 0 or m <= 0) return null;

        const out_dims = [_]c_int{ m, h };
        logEngaged(sw, "qs.ops.embedTake V={d} H={d} M={d}", .{ v, h, m });

        if (kit.zeroMlxEnabled()) {
            var tb = try borrowContigZeroMlx(table, s);
            defer tb.deinit();
            var ib = try borrowContigZeroMlx(ids, s);
            defer ib.deinit();

            if (qs.mlx.currentSession()) |sess| {
                const out = try allocEmptyZeroMlx(&out_dims, dt, s);
                errdefer _ = mlx.mlx_array_free(out);
                const out_t = try qs.mlx.asTensor(toQsArr(out));
                prepareSessionOp(sess, &.{ tb.arr, ib.arr }, &.{out});
                try qs.ops.embedTake(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, tb.tensor, ib.tensor, out_t);
                return out;
            }

            try mlx.check(mlx.mlx_synchronize(s));
            const out = try allocEmptyZeroMlx(&out_dims, dt, s);
            errdefer _ = mlx.mlx_array_free(out);
            const out_t = try qs.mlx.asTensor(toQsArr(out));
            const ctx = try qs.mlx.getContext();
            var cmd = try ctx.beginCommandBuffer(false);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try qs.ops.embedTake(ctx.dev, &ctx.pipelines, &enc, tb.tensor, ib.tensor, out_t);
            enc.end();
            _ = try cmd.commitAndWait();
            return out;
        }

        _ = std.c.pthread_mutex_lock(&g_bridge_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_bridge_mu);
        const ctx = try getStandaloneContextLocked();
        const elem_bytes: u64 = if (dt == .bfloat16) 2 else 4;
        const est_bytes = cmm.arrayNbytes(table) + cmm.arrayNbytes(ids) + @as(u64, @intCast(m * h)) * elem_bytes + (2 * 1024 * 1024);
        const arena = try getScratchArenaLocked(ctx, @intCast(est_bytes));
        const mark = arena.mark();
        defer arena.restore(mark);

        const tt = try uploadToArena(arena, table, s);
        const it = try uploadToArena(arena, ids, s);

        var step = try qs.llm.Step.begin(ctx, arena);
        defer step.deinit();
        const out_t = if (dt == .bfloat16)
            try step.gather(tt, it)
        else blk_f32: {
            const o = try arena.allocTensor(&.{ m, h }, .float32);
            try qs.ops.embedTake(ctx.dev, &ctx.pipelines, &step.enc, tt, it, o);
            break :blk_f32 o;
        };
        try step.submit();
        _ = try step.wait();

        return try tensorToNewMlxArray(out_t, dt);
    }
} else struct {};

/// Composable Q4-G64 affine linear via Quicksilver `qs.llm.Step.linear` / `qs.ext.llm.quantLinear`.
/// Returns `null` when `sw` is disabled, Quicksilver is not compiled in, or the shape/dtype is ineligible.
pub fn q4G64Linear(sw: Switch, x: Array, w: Array, scales: Array, biases: Array, s: Stream) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.q4G64Linear(sw, x, w, scales, biases, s);
    }
    return null;
}

/// Composable Q4-G64 routed MoE via Quicksilver `qs.llm.Step` (`groupedLinear -> gated -> groupedLinear -> combine`).
/// Returns `null` when `sw` is disabled, Quicksilver is not compiled in, or the shape/dtype is ineligible.
pub fn routedQ4G64Moe(
    sw: Switch,
    x_2d: Array,
    inds: Array,
    scores: Array,
    gu_w: Array,
    gu_s: Array,
    gu_b: Array,
    dn_w: Array,
    dn_s: Array,
    dn_b: Array,
    s: Stream,
) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.routedQ4G64Moe(sw, x_2d, inds, scores, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, s);
    }
    return null;
}

pub const RouteTopKResult = struct {
    inds: Array,
    scores: Array,
};

/// Composable BF16 dense linear (`x @ w_kn`, `w_kn` pre-transposed `[K, N]`) via `qs.llm.Step.linear(.bf16_nn)`.
pub fn bf16LinearNn(sw: Switch, x: Array, w_kn: Array, s: Stream) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.bf16LinearNn(sw, x, w_kn, s);
    }
    return null;
}

/// Composable softmax + top-k + renorm MoE router via `qs.ext.llm.moeRouteTopK`.
pub fn moeRouteTopK(sw: Switch, logits: Array, k: c_int, out_dt: mlx.mlx_dtype, s: Stream) !?RouteTopKResult {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.moeRouteTopK(sw, logits, k, out_dt, s);
    }
    return null;
}

/// Composable fused 4D BF16 K+V cache append via `qs.ops.kvAppendPairBf16`.
/// Returns `true` when executed; returns `false` to fall back to the hand-rolled path.
pub fn kvAppendPairBf16(
    sw: Switch,
    k_buf: *Array,
    v_buf: *Array,
    k_src: Array,
    v_src: Array,
    step: u64,
    s: Stream,
) !bool {
    if (!active(sw)) return false;
    if (!mlx.streamIsGpu(s)) return false;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.kvAppendPairBf16(sw, k_buf, v_buf, k_src, v_src, step, s);
    }
    return false;
}

/// Composable fused SwiGLU (`gate_up [..., 2*I]` -> `[..., I]`) via `qs.ext.llm.fusedSwiglu` / `qs.llm.Step.gated(.silu)`.
pub fn fusedSwiglu(sw: Switch, gate_up: Array, s: Stream) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.fusedSwiglu(sw, gate_up, s);
    }
    return null;
}

/// Composable RMSNorm over last dimension via `qs.ops.rmsNorm` / `qs.llm.Step.rmsNorm`.
pub fn rmsNorm(sw: Switch, x: Array, weight: Array, eps: f32, s: Stream) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.rmsNorm(sw, x, weight, eps, s);
    }
    return null;
}

/// Composable axis-0 row gather (`table [V, H]`, `ids [M] i32` -> `[M, H]`) via `qs.ops.embedTake` / `qs.llm.Step.gather`.
pub fn embedTake(sw: Switch, table: Array, ids: Array, s: Stream) !?Array {
    if (!active(sw)) return null;
    if (!mlx.streamIsGpu(s)) return null;
    if (comptime kit.has_quicksilver) {
        return try QsBridge.embedTake(sw, table, ids, s);
    }
    return null;
}

// ── MLX-free unit tests ──────────────────────────────────────────────────────

const testing = std.testing;

test "qwen4_hint8: composable switches default off and parse valid/invalid values" {
    try testing.expectEqual(ParseBoolResult.off, parseBoolValue(null));
    try testing.expectEqual(ParseBoolResult.off, parseBoolValue(""));
    try testing.expectEqual(ParseBoolResult.off, parseBoolValue(" 0 "));
    try testing.expectEqual(ParseBoolResult.off, parseBoolValue("false"));
    try testing.expectEqual(ParseBoolResult.off, parseBoolValue("OFF"));
    try testing.expectEqual(ParseBoolResult.on, parseBoolValue("1"));
    try testing.expectEqual(ParseBoolResult.on, parseBoolValue(" true\n"));
    try testing.expectEqual(ParseBoolResult.on, parseBoolValue("ON"));
    try testing.expectEqual(ParseBoolResult.invalid, parseBoolValue("2"));
    try testing.expectEqual(ParseBoolResult.invalid, parseBoolValue("yes"));

    clearAllOverridesForTest();
    defer clearAllOverridesForTest();
    for (Switch.all) |sw| {
        if (std.c.getenv(sw.envName().ptr) == null) {
            try testing.expect(!isEnabled(sw));
        }
    }
}

test "qwen4_hint8: composable test overrides isolate per switch and format load summary" {
    clearAllOverridesForTest();
    defer clearAllOverridesForTest();

    for (Switch.all) |sw| _ = setOverrideForTest(sw, false);
    try testing.expect(!anyEnabled());
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings("off (all hand-rolled defaults)", formatActiveSummary(&buf));

    const prev = setOverrideForTest(.mtp01, true);
    try testing.expectEqual(@as(?bool, false), prev);
    try testing.expect(isEnabled(.mtp01));
    try testing.expect(!isEnabled(.moe02));
    try testing.expect(anyEnabled());

    _ = setOverrideForTest(.drf04, true);
    const expected = if (kit.has_quicksilver)
        "active=[MTP-01,DRF-04] quicksilver=yes"
    else
        "active=[MTP-01,DRF-04] quicksilver=no";
    try testing.expectEqualStrings(expected, formatActiveSummary(&buf));

    _ = setOverrideForTest(.mtp01, prev);
    try testing.expect(!isEnabled(.mtp01));
    try testing.expect(isEnabled(.drf04));
}
