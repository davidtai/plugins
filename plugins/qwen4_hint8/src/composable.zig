//! Per-kernel composable swap switches (`MLX_SERVE_QWEN4_COMP_<ID>`) for `qwen4_hint8`.
//!
//! Every switch defaults to `0` (hand-rolled kernel) until a paired A/B on qualification hardware
//! proves the Quicksilver composable kernel is at least as fast on Qwen4 shapes. Checking a switch
//! on the hot path is a single relaxed atomic load and bit test (and folds to `false` at comptime
//! when built without `-Dquicksilver=<path>`).

const std = @import("std");
const kit = @import("mlx_serve");
const log = kit.log;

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
