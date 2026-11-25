//! The Engram tables on SSD: `ngram_embedding.safetensors`, per Engram layer L (decoder index)
//! `model.layers.L.engram_layer.multi_head_embedding.embedding.weight` F8_E4M3 `[rows, head_dim]` and `.scale` F32
//! `[rows, 1]` (exllamav3 `write_engram_fp8_tables`: the reference's per-row fp8 round trip stored as its result).
//! Read row by row with `pread` on a plain descriptor with the page cache off (`F_NOCACHE`) and read-ahead off
//! (`F_RDAHEAD` 0): no mmap, no `F_RDADVISE`, nothing relies on the page cache. The RAM copy is the LRU (`lru.zig`).
//! copied_from: src/plugins/deepseek_v41/engram.zig@c60de411 (Table 249: the header read of `open` 330-410, `preadAll`
//! 1037-1039, `fileSize`, `openAt`). Edits: one file for all layers, F8_E4M3 rows with an F32 scale per row (no
//! codebook, group or bias arms), F_NOCACHE + F_RDAHEAD 0 on the descriptor, no GGUF/repack/manifest arms.

const std = @import("std");
const builtin = @import("builtin");

pub const file_name = "ngram_embedding.safetensors";

pub const Error = error{ EngramTableMissing, EngramTableHeader, EngramTableGeometry, EngramTableSize, EngramRead, EngramScalesLayout };

/// The planted defect the tests must catch (never set outside them): `.scales_shift` makes `holdScales` read each row's
/// scale from the next row's offset (the last row's 0), as a wrong scale offset would.
pub const Fault = enum { none, scales_shift };
pub var fault: Fault = .none;

/// One layer's two regions in the file.
pub const Region = struct {
    rows: u64,
    w_off: u64,
    s_off: u64,
};

pub const Tables = struct {
    fd: c_int,
    head_dim: u32,
    n: u32,
    layers: [4]Region = @splat(.{ .rows = 0, .w_off = 0, .s_off = 0 }),
    /// `store.Options.scales0`: a layer's row scales held in RAM (`holdScales`), read from there instead of the file;
    /// empty: read beside the codes. Freed by `close` (`held` allocated them).
    scales: [4][]f32 = @splat(&.{}),
    held: ?std.mem.Allocator = null,

    /// `dir_path/ngram_embedding.safetensors`: the tables of decoder layers `layers` (each `rows[i]` rows of `head_dim`
    /// fp8 codes). Refuses a missing tensor, another dtype or shape, or a region past the file's end.
    pub fn open(gpa: std.mem.Allocator, dir_path: []const u8, layers: []const u32, rows: []const u64, head_dim: u32) !Tables {
        if (layers.len == 0 or layers.len > 4 or rows.len != layers.len) return error.EngramTableGeometry;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, file_name }, 0);
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.EngramTableMissing;
        errdefer _ = std.c.close(fd);
        if (comptime builtin.os.tag.isDarwin()) {
            // Random reads of 96 B rows: no page cache, no read-ahead.
            _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
        }
        var hl: [8]u8 = undefined;
        if (!preadAll(fd, &hl, 0)) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen == 0 or hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (!preadAll(fd, hbuf, 8)) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const size = fileSize(fd);
        const base = 8 + hlen;
        var t: Tables = .{ .fd = fd, .head_dim = head_dim, .n = @intCast(layers.len) };
        for (layers, rows, 0..) |layer, want_rows, i| {
            const wn = try std.fmt.allocPrint(a, "model.layers.{d}.engram_layer.multi_head_embedding.embedding.weight", .{layer});
            const sn = try std.fmt.allocPrint(a, "model.layers.{d}.engram_layer.multi_head_embedding.embedding.scale", .{layer});
            const w = try region(hdr.object, wn, "F8_E4M3", want_rows, head_dim, 1, base, size);
            const s = try region(hdr.object, sn, "F32", want_rows, 1, 4, base, size);
            t.layers[i] = .{ .rows = want_rows, .w_off = w, .s_off = s };
        }
        return t;
    }

    pub fn close(self: *Tables) void {
        if (self.held) |gpa| for (&self.scales) |*s| {
            gpa.free(s.*);
            s.* = &.{};
        };
        self.held = null;
        _ = std.c.close(self.fd);
        self.fd = -1;
    }

    /// The row scales of table `layer` (index among the Engram layers) read into RAM, its whole F32 `[rows, 1]` region
    /// in pieces from its offset; its rows' scales then come from there (`readRow`), the same f32 bytes. A region that
    /// does not read whole is refused by name (`error.EngramScalesLayout`).
    pub fn holdScales(self: *Tables, gpa: std.mem.Allocator, layer: usize) !void {
        if (comptime builtin.cpu.arch.endian() != .little) @compileError("the scales are held as the file's little-endian f32");
        if (layer >= self.n or self.scales[layer].len > 0) return error.EngramScalesLayout;
        const r = self.layers[layer];
        if (r.rows == 0) return error.EngramScalesLayout;
        const buf = try gpa.alloc(f32, @intCast(r.rows));
        errdefer gpa.free(buf);
        // the fault: every row's scale from the next row's offset, the last row's 0
        const shift: u64 = if (fault == .scales_shift) 1 else 0;
        const bytes = std.mem.sliceAsBytes(buf[0..@intCast(r.rows - shift)]);
        if (shift == 1) buf[buf.len - 1] = 0;
        const piece: usize = 16 << 20;
        var off: usize = 0;
        while (off < bytes.len) : (off += piece) {
            const end = @min(bytes.len, off + piece);
            if (!preadAll(self.fd, bytes[off..end], r.s_off + shift * 4 + off)) return error.EngramScalesLayout;
        }
        self.scales[layer] = buf;
        self.held = gpa;
    }

    /// The preads a read of one row of table `layer` costs: the codes, and the scale where it is not held.
    pub fn rowPreads(self: *const Tables, layer: usize) u32 {
        return if (self.scales[layer].len > 0) 1 else 2;
    }

    /// Row `row` of table `layer` (index among the Engram layers): its `head_dim` codes into `w` and its scale.
    /// Two preads (the codes, then the scale), one where the layer's scales are held (`holdScales`). Any thread.
    pub fn readRow(self: *const Tables, layer: usize, row: u64, w: []u8) Error!f32 {
        const r = self.layers[layer];
        std.debug.assert(w.len == self.head_dim);
        if (row >= r.rows) return error.EngramRead;
        if (!preadAll(self.fd, w, r.w_off + row * self.head_dim)) return error.EngramRead;
        if (self.scales[layer].len > 0) return self.scales[layer][@intCast(row)];
        var sb: [4]u8 = undefined;
        if (!preadAll(self.fd, &sb, r.s_off + row * 4)) return error.EngramRead;
        return @bitCast(std.mem.readInt(u32, &sb, .little));
    }
};

/// Absolute file offset of tensor `name` (`dtype`, shape `[rows, cols]`, `item` bytes an element).
fn region(hdr: std.json.ObjectMap, name: []const u8, dtype: []const u8, rows: u64, cols: u64, item: u64, base: u64, size: u64) !u64 {
    const v = hdr.get(name) orelse return error.EngramTableMissing;
    if (v != .object) return error.EngramTableHeader;
    const dt = v.object.get("dtype") orelse return error.EngramTableHeader;
    const shp = v.object.get("shape") orelse return error.EngramTableHeader;
    const offs = v.object.get("data_offsets") orelse return error.EngramTableHeader;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.EngramTableGeometry;
    if (shp != .array or shp.array.items.len != 2 or offs != .array or offs.array.items.len != 2) return error.EngramTableHeader;
    for (shp.array.items) |x| if (x != .integer or x.integer < 0) return error.EngramTableHeader;
    for (offs.array.items) |x| if (x != .integer or x.integer < 0) return error.EngramTableHeader;
    if (@as(u64, @intCast(shp.array.items[0].integer)) != rows) return error.EngramTableSize;
    if (@as(u64, @intCast(shp.array.items[1].integer)) != cols) return error.EngramTableGeometry;
    const lo: u64 = @intCast(offs.array.items[0].integer);
    const hi: u64 = @intCast(offs.array.items[1].integer);
    if (hi < lo or hi - lo != rows * cols * item or base + hi > size) return error.EngramTableSize;
    return base + lo;
}

fn preadAll(fd: c_int, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, @intCast(off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn fileSize(fd: c_int) u64 {
    return @intCast(@max(std.c.lseek(fd, 0, std.c.SEEK.END), 0));
}

/// fp8 e4m3fn to f32, exactly (`torch.float8_e4m3fn`: bias 7, no infinities, 0x7f / 0xff NaN).
pub fn e4m3(b: u8) f32 {
    const sign: f32 = if (b & 0x80 != 0) -1.0 else 1.0;
    const e: i32 = (b >> 3) & 0xf;
    const m: f32 = @floatFromInt(b & 7);
    if (e == 0xf and (b & 7) == 7) return std.math.nan(f32);
    if (e == 0) return sign * m / 8.0 * std.math.pow(f32, 2, -6);
    return sign * (1.0 + m / 8.0) * std.math.pow(f32, 2, @floatFromInt(e - 7));
}

/// The 256 code values, the GPU's lookup table.
pub fn e4m3Table() [256]f32 {
    var t: [256]f32 = undefined;
    for (&t, 0..) |*v, i| v.* = e4m3(@intCast(i));
    return t;
}

// ── tests ──

const testing = std.testing;

/// A table file in the exllamav3 layout, written for the tests: for each layer (decoder index `layers[i]`) `rows[i]`
/// rows whose code bytes are `code(i, r, c)` and whose scale is `scale(i, r)`.
pub const Fixture = struct {
    dir: [256]u8 = undefined,
    dir_len: usize = 0,

    pub fn code(i: usize, r: u64, c: usize) u8 {
        // Finite codes only (0x7f and 0xff are NaN): 0..0x7e with a sign bit.
        const x: u64 = (r *% 2654435761 +% c *% 40503 +% i *% 977) % 254;
        return @intCast(if (x < 127) x else (x - 127) | 0x80);
    }

    pub fn scale(i: usize, r: u64) f32 {
        return @as(f32, @floatFromInt((r * 7 + i * 3) % 29 + 1)) * 0.0078125;
    }

    pub fn path(self: *const Fixture) []const u8 {
        return self.dir[0..self.dir_len];
    }

    pub fn write(gpa: std.mem.Allocator, tag: []const u8, layers: []const u32, rows: []const u64, head_dim: u32) !Fixture {
        var f: Fixture = .{};
        const tmp = if (std.c.getenv("TMPDIR")) |p| std.mem.trimEnd(u8, std.mem.span(p), "/") else "/tmp";
        const d = try std.fmt.bufPrint(&f.dir, "{s}/hy4f-engram-{s}-{d}", .{ tmp, tag, std.c.getpid() });
        f.dir_len = d.len;
        var zb: [272]u8 = undefined;
        _ = std.c.mkdir(try std.fmt.bufPrintSentinel(&zb, "{s}", .{d}, 0), @as(std.c.mode_t, 0o755));
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(gpa);
        try hdr.appendSlice(gpa, "{");
        var off: u64 = 0;
        for (layers, rows, 0..) |l, n, i| {
            if (i > 0) try hdr.appendSlice(gpa, ",");
            try hdr.print(gpa, "\"model.layers.{d}.engram_layer.multi_head_embedding.embedding.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},", .{ l, n, head_dim, off, off + n * head_dim });
            off += n * head_dim;
            try hdr.print(gpa, "\"model.layers.{d}.engram_layer.multi_head_embedding.embedding.scale\":{{\"dtype\":\"F32\",\"shape\":[{d},1],\"data_offsets\":[{d},{d}]}}", .{ l, n, off, off + n * 4 });
            off += n * 4;
        }
        try hdr.appendSlice(gpa, ",\"__metadata__\":{\"format\":\"pt\"}}");
        while (hdr.items.len % 8 != 0) try hdr.append(gpa, ' ');
        var pb: [320]u8 = undefined;
        const p = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ d, file_name }, 0);
        const fd = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.FixtureWrite;
        defer _ = std.c.close(fd);
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(gpa);
        var lb: [8]u8 = undefined;
        std.mem.writeInt(u64, &lb, hdr.items.len, .little);
        try body.appendSlice(gpa, &lb);
        try body.appendSlice(gpa, hdr.items);
        for (rows, 0..) |n, i| {
            for (0..n) |r| for (0..head_dim) |c| try body.append(gpa, code(i, r, c));
            for (0..n) |r| {
                var sb: [4]u8 = undefined;
                std.mem.writeInt(u32, &sb, @bitCast(scale(i, r)), .little);
                try body.appendSlice(gpa, &sb);
            }
        }
        if (std.c.write(fd, body.items.ptr, body.items.len) != @as(isize, @intCast(body.items.len))) return error.FixtureWrite;
        return f;
    }

    pub fn remove(self: *const Fixture) void {
        var pb: [320]u8 = undefined;
        const p = std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ self.path(), file_name }, 0) catch return;
        _ = std.c.unlink(p);
        const d = std.fmt.bufPrintSentinel(&pb, "{s}", .{self.path()}, 0) catch return;
        _ = std.c.rmdir(d);
    }
};

test "hy4f engram table: rows and scales read through pread equal the written ones" {
    const layers = [_]u32{ 1, 11 };
    const rows = [_]u64{ 37, 53 };
    const fx = try Fixture.write(testing.allocator, "table", &layers, &rows, 16);
    defer fx.remove();
    var t = try Tables.open(testing.allocator, fx.path(), &layers, &rows, 16);
    defer t.close();
    var w: [16]u8 = undefined;
    for (0..2) |i| for ([_]u64{ 0, 1, 17, rows[i] - 1 }) |r| {
        const s = try t.readRow(i, r, &w);
        try testing.expectEqual(Fixture.scale(i, r), s);
        for (w, 0..) |b, c| try testing.expectEqual(Fixture.code(i, r, c), b);
    };
    try testing.expectError(error.EngramRead, t.readRow(1, rows[1], &w));
    // red: the neighbouring row (an off-by-one offset) and the other layer's row are not this row.
    _ = try t.readRow(0, 18, &w);
    var differs = false;
    for (w, 0..) |b, c| differs = differs or b != Fixture.code(0, 17, c);
    try testing.expect(differs);
    try testing.expect((try t.readRow(1, 17, &w)) != Fixture.scale(0, 17));
}

test "hy4f engram table: held scales are the file's, row for row; a row read is then one pread; a short region and a second hold are refused; the shifted offset is caught" {
    const layers = [_]u32{ 1, 11 };
    const rows = [_]u64{ 37, 53 };
    const fx = try Fixture.write(testing.allocator, "scales0", &layers, &rows, 16);
    defer fx.remove();
    var t = try Tables.open(testing.allocator, fx.path(), &layers, &rows, 16);
    defer t.close();
    var w: [16]u8 = undefined;
    try testing.expectEqual(@as(u32, 2), t.rowPreads(0));
    try t.holdScales(testing.allocator, 0);
    try testing.expectEqual(@as(u32, 1), t.rowPreads(0));
    try testing.expectEqual(@as(u32, 2), t.rowPreads(1));
    for (0..2) |i| for (0..rows[i]) |r| {
        const s = try t.readRow(i, r, &w);
        try testing.expectEqual(@as(u32, @bitCast(Fixture.scale(i, r))), @as(u32, @bitCast(s)));
        for (w, 0..) |b, c| try testing.expectEqual(Fixture.code(i, r, c), b);
    };
    try testing.expectError(error.EngramScalesLayout, t.holdScales(testing.allocator, 0));
    try testing.expectError(error.EngramScalesLayout, t.holdScales(testing.allocator, 2));
    // red: the scales held from the next row's offset are not the rows' scales
    var u = try Tables.open(testing.allocator, fx.path(), &layers, &rows, 16);
    defer u.close();
    fault = .scales_shift;
    const shifted = u.holdScales(testing.allocator, 1);
    fault = .none;
    try shifted;
    var off: usize = 0;
    for (0..rows[1]) |r| off += @intFromBool((try u.readRow(1, r, &w)) != Fixture.scale(1, r));
    try testing.expect(off > rows[1] / 2);
    // a region the file does not hold whole: refused by name
    var v = try Tables.open(testing.allocator, fx.path(), &layers, &rows, 16);
    defer v.close();
    v.layers[1].s_off += 4096;
    try testing.expectError(error.EngramScalesLayout, v.holdScales(testing.allocator, 1));
}

test "hy4f engram table: refuses a missing layer, another row count or head width" {
    const layers = [_]u32{1};
    const rows = [_]u64{10};
    const fx = try Fixture.write(testing.allocator, "refuse", &layers, &rows, 8);
    defer fx.remove();
    try testing.expectError(error.EngramTableMissing, Tables.open(testing.allocator, fx.path(), &.{2}, &rows, 8));
    try testing.expectError(error.EngramTableSize, Tables.open(testing.allocator, fx.path(), &layers, &.{11}, 8));
    try testing.expectError(error.EngramTableGeometry, Tables.open(testing.allocator, fx.path(), &layers, &rows, 16));
    try testing.expectError(error.EngramTableMissing, Tables.open(testing.allocator, "/nonexistent-hy4f", &layers, &rows, 8));
}

test "hy4f engram table: e4m3fn decode" {
    try testing.expectEqual(@as(f32, 0), e4m3(0));
    try testing.expectEqual(@as(f32, 1), e4m3(0x38));
    try testing.expectEqual(@as(f32, -2), e4m3(0xc0));
    try testing.expectEqual(@as(f32, 448), e4m3(0x7e));
    try testing.expectEqual(@as(f32, 0.001953125), e4m3(0x01)); // smallest subnormal, 2^-9
    try testing.expectEqual(@as(f32, 0.875 * 0.015625), e4m3(0x07));
    try testing.expectEqual(@as(f32, 1.125), e4m3(0x39));
    try testing.expect(std.math.isNan(e4m3(0x7f)));
    try testing.expect(std.math.isNan(e4m3(0xff)));
}
