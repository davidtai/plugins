//! The Engram table's row codec (exllamav3 `exl3_ngram_trellis` v1, K 8, codebook mul1, row_dim 96): the host
//! reference decode the tests hold the GPU's against, and the format's constants.
//! A row is 49 little-endian 16-bit words: word 0 an fp16 row scale's bits, words 1 ..= 48 the 768-bit ring bitstream
//! of a tail-biting trellis, where stream bits [8 i, 8 i + 8) are the low 8 bits of element i's 16-bit state and its
//! higher 8 bits are element i - 1's (mod 96). Element i of a row of hash head h:
//!   prod = state * 0x83DCD12D (u32), c = fp16(1024 + (prod's four bytes summed)) * fp16(0x1eee) + fp16(0xc931)),
//!   out = fp16(f32(c) * f32(scale) + f32(head_bias[h][i])), each fp16 rounding to nearest even.
//! Reference: exllamav3 dev 2d79ab55 `exllamav3_ext/ngram.cu` `ngram_dequant_kernel` (357-428; rotate off) and
//! `modules/quant/exl3_lib/ngram_codec.py` (`mul1_codebook`, `pack_rows`, `unpack_rows`, `dequant_rows`). Both
//! products are exact in f32 (11-bit by 11-bit significands), so the CUDA kernel's contracted multiply-adds and the
//! separate multiply and add here round alike.
//! A row's hash head is the head whose id range holds it: `head_offsets` are the ascending first rows of the heads'
//! disjoint ranges (exllamav3 `ngram_hash_cpu`: upper_bound over the offsets, less one).

const std = @import("std");

pub const K = 8;
pub const row_dim = 96;
/// 16-bit words a row holds: the scale and `row_dim * K / 16` words of bits.
pub const words = 1 + row_dim * K / 16;
pub const row_bytes = 2 * words;
pub const mul1: u32 = 0x83DCD12D;
/// The fp16 constants of the mul1 decode, as bits.
pub const k_inv_bits: u16 = 0x1eee;
pub const k_bias_bits: u16 = 0xc931;

/// The planted defects the host tests must catch (never set outside them): `.wrap` reads element 0's previous symbol
/// as 0 (the ring not tail-biting), `.head` takes the bias of the next head.
pub const Fault = enum { none, wrap, head };
pub var fault: Fault = .none;

pub fn f16Of(bits: u16) f32 {
    return @as(f16, @bitCast(bits));
}

pub fn bitsOf(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

/// The mul1 codebook value of state `st`, rounded to fp16 (exllamav3 `mul1_codebook`, the kernel's `decode_3inst`).
pub fn codebook(st: u16) f32 {
    const prod = @as(u32, st) *% mul1;
    const sum = (prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + (prod >> 24);
    const h: f32 = 1024.0 + @as(f32, @floatFromInt(sum));
    return f16Of(bitsOf(h * f16Of(k_inv_bits) + f16Of(k_bias_bits)));
}

/// Element `i`'s 16-bit state, read bit by bit as the CUDA kernel reads it: state bit m is stream bit
/// ((i - m / K) mod row_dim) * K + m % K.
pub fn state(row: *const [words]u16, i: usize) u16 {
    var s: u16 = 0;
    for (0..16) |m| {
        var pos: isize = @as(isize, @intCast(i)) - @as(isize, @intCast(m / K));
        if (pos < 0) pos = if (fault == .wrap) -1 else pos + row_dim;
        if (pos < 0) continue;
        const sb: usize = @as(usize, @intCast(pos)) * K + m % K;
        const bit: u16 = (row[1 + sb / 16] >> @intCast(sb % 16)) & 1;
        s |= bit << @intCast(m);
    }
    return s;
}

/// The hash head of global row `id`: the last head whose first row is at or before it (`offsets` ascending).
pub fn headOf(offsets: []const u64, id: u64) u32 {
    var h: u32 = 0;
    for (offsets, 0..) |o, i| {
        if (o <= id) h = @intCast(i);
    }
    return h;
}

/// Row `row` of head `head` decoded into `out` as fp16 bits; `bias` the table's `head_bias` `[heads][row_dim]` bits.
pub fn decodeRow(row: *const [words]u16, bias: []const u16, head: u32, out: *[row_dim]u16) void {
    const heads = bias.len / row_dim;
    const h = if (fault == .head) (head + 1) % heads else head;
    const scale = f16Of(row[0]);
    for (out, 0..) |*o, i| {
        const c = codebook(state(row, i));
        o.* = bitsOf(c * scale + f16Of(bias[h * row_dim + i]));
    }
}

/// exllamav3 `pack_rows` for one row: the low K bits of each of `states` into the ring bitstream, the scale's bits in
/// word 0. The tests' writer of rows.
pub fn pack(sts: *const [row_dim]u16, scale_bits: u16, row: *[words]u16) void {
    @memset(row, 0);
    row[0] = scale_bits;
    for (sts, 0..) |s, i| for (0..K) |b| {
        const bit: u16 = (s >> @intCast(b)) & 1;
        const sb = i * K + b;
        row[1 + sb / 16] |= bit << @intCast(sb % 16);
    };
}

// ── tests ──

const testing = std.testing;

test "hy4f engram trellis: the format's sizes (the bill's among them) and the mul1 codebook's range" {
    const config = @import("../../config.zig");
    try testing.expectEqual(@as(usize, 49), words);
    try testing.expectEqual(@as(usize, 98), row_bytes);
    try testing.expectEqual(config.engram_row_bytes, row_bytes);
    try testing.expectEqual(config.engram_row_dim, row_dim);
    // c = (1024 + sum) * k_inv + k_bias over byte sums 0 ..= 1020: inside (-3.5, 3.5), both signs
    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    var s: u32 = 0;
    while (s < 65536) : (s += 1) {
        const v = codebook(@intCast(s));
        lo = @min(lo, v);
        hi = @max(hi, v);
    }
    try testing.expect(lo < -2.5 and lo > -3.5 and hi > 2.5 and hi < 3.5);
}

test "hy4f engram trellis: a packed ring reads back each element's state as its symbol over the one before it, the first over the last (tail-biting); the planted wrap is caught" {
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var sym: [row_dim]u16 = undefined;
    for (&sym) |*x| x.* = r.int(u8);
    // the writer's states: each element's symbol in the low byte, the previous element's in the high byte
    var sts: [row_dim]u16 = undefined;
    for (&sts, 0..) |*st, i| st.* = sym[i] | (sym[(i + row_dim - 1) % row_dim] << 8);
    var row: [words]u16 = undefined;
    pack(&sts, 0x3c00, &row);
    for (0..row_dim) |i| try testing.expectEqual(sts[i], state(&row, i));
    // K 8: stream byte i is symbol i (word 1 + i / 2, the low byte at even i)
    for (0..row_dim) |i| try testing.expectEqual(sym[i], (row[1 + i / 2] >> @intCast(8 * (i % 2))) & 0xff);
    fault = .wrap;
    const bad = state(&row, 0);
    fault = .none;
    try testing.expect(bad != sts[0] or sym[row_dim - 1] == 0);
}

test "hy4f engram trellis: a row's head is the head whose range holds it" {
    const offs = [_]u64{ 0, 13, 30, 49 };
    try testing.expectEqual(@as(u32, 0), headOf(&offs, 0));
    try testing.expectEqual(@as(u32, 0), headOf(&offs, 12));
    try testing.expectEqual(@as(u32, 1), headOf(&offs, 13));
    try testing.expectEqual(@as(u32, 2), headOf(&offs, 48));
    try testing.expectEqual(@as(u32, 3), headOf(&offs, 1000));
}

test "hy4f engram trellis: the decode is codebook times scale plus the head's bias, rounded once to fp16; the wrong head's bias is caught" {
    var prng = std.Random.DefaultPrng.init(9);
    const r = prng.random();
    var row: [words]u16 = undefined;
    for (&row) |*w| w.* = r.int(u16);
    row[0] = bitsOf(0.0546875);
    var bias: [2 * row_dim]u16 = undefined;
    for (&bias, 0..) |*b, j| b.* = bitsOf(@as(f32, @floatFromInt(@as(i32, @intCast(j % 17)) - 8)) / 64.0);
    var out: [row_dim]u16 = undefined;
    decodeRow(&row, &bias, 1, &out);
    for (0..row_dim) |i| {
        // f64 product, rounded once: the f32 product is exact
        const want = codebook(state(&row, i));
        const v: f64 = @as(f64, want) * 0.0546875 + @as(f64, f16Of(bias[row_dim + i]));
        try testing.expectEqual(bitsOf(@floatCast(v)), out[i]);
    }
    fault = .head;
    var red: [row_dim]u16 = undefined;
    decodeRow(&row, &bias, 1, &red);
    fault = .none;
    try testing.expect(!std.mem.eql(u16, &out, &red));
}
