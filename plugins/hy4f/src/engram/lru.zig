//! The Engram row cache: a fixed number of slots of one row each (its fp8 codes and its f32 scale), found by key
//! (table index << 32 | row) through chained buckets and ordered by use in a list (head: the most recent). A full
//! cache evicts its least recently used row. Not thread-safe: `store.zig` holds its mutex around every call.
//! copied_from: src/plugins/deepseek_v41/decode/engram_decode.zig@c60de411 (Lru 81-225)
//! Edits: a row is `wlen` code bytes and one f32 scale (no biases); the arrays come from the caller's allocator; `put`
//! returns whether it evicted; `get` copies out the codes and returns the scale; `contains` (no touch) for the tests.

const std = @import("std");

const nil: u32 = std.math.maxInt(u32);

pub const Lru = struct {
    gpa: std.mem.Allocator,
    wlen: usize,
    /// Bytes a slot's data holds: the codes then the scale's 4 bytes.
    row: usize,
    cap: u32,
    used: u32 = 0,
    keys: []u64,
    data: []u8,
    hnext: []u32,
    prev: []u32,
    next: []u32,
    buckets: []u32,
    shift: u6,
    head: u32 = nil,
    tail: u32 = nil,

    /// Bytes one slot costs beside its row: key 8, chain 4, list 8, and up to 8 of buckets.
    pub const overhead = 28;

    /// As many slots of `wlen + 4` B as fit `budget` B with their index; refuses a budget under two rows.
    pub fn init(gpa: std.mem.Allocator, budget: u64, wlen: usize) !Lru {
        const row = wlen + 4;
        const n64 = budget / (row + overhead);
        if (wlen == 0 or n64 < 2) return error.EngramLruSetting;
        const n: u32 = @intCast(@min(n64, nil - 1));
        var nb: u64 = 2;
        var bits: u6 = 1;
        while (nb < n) {
            nb <<= 1;
            bits += 1;
        }
        const keys = try gpa.alloc(u64, n);
        errdefer gpa.free(keys);
        const data = try gpa.alloc(u8, @as(usize, n) * row);
        errdefer gpa.free(data);
        const hnext = try gpa.alloc(u32, n);
        errdefer gpa.free(hnext);
        const prev = try gpa.alloc(u32, n);
        errdefer gpa.free(prev);
        const next = try gpa.alloc(u32, n);
        errdefer gpa.free(next);
        const buckets = try gpa.alloc(u32, @intCast(nb));
        @memset(buckets, nil);
        return .{
            .gpa = gpa,
            .wlen = wlen,
            .row = row,
            .cap = n,
            .keys = keys,
            .data = data,
            .hnext = hnext,
            .prev = prev,
            .next = next,
            .buckets = buckets,
            .shift = @intCast(64 - @as(u7, bits)),
        };
    }

    pub fn deinit(l: *Lru) void {
        l.gpa.free(l.keys);
        l.gpa.free(l.data);
        l.gpa.free(l.hnext);
        l.gpa.free(l.prev);
        l.gpa.free(l.next);
        l.gpa.free(l.buckets);
    }

    pub fn keyOf(table: usize, row: u64) u64 {
        return (@as(u64, @intCast(table)) << 32) | row;
    }

    fn bucketOf(l: *const Lru, key: u64) usize {
        return @intCast((key *% 0x9E3779B97F4A7C15) >> l.shift);
    }

    fn find(l: *const Lru, key: u64) ?u32 {
        var s = l.buckets[l.bucketOf(key)];
        while (s != nil) : (s = l.hnext[s]) {
            if (l.keys[s] == key) return s;
        }
        return null;
    }

    fn unlinkList(l: *Lru, s: u32) void {
        const p = l.prev[s];
        const n = l.next[s];
        if (p != nil) l.next[p] = n else l.head = n;
        if (n != nil) l.prev[n] = p else l.tail = p;
    }

    fn pushFront(l: *Lru, s: u32) void {
        l.prev[s] = nil;
        l.next[s] = l.head;
        if (l.head != nil) l.prev[l.head] = s;
        l.head = s;
        if (l.tail == nil) l.tail = s;
    }

    fn touch(l: *Lru, s: u32) void {
        if (l.head == s) return;
        l.unlinkList(s);
        l.pushFront(s);
    }

    fn unlinkHash(l: *Lru, s: u32) void {
        const bk = l.bucketOf(l.keys[s]);
        var p: u32 = nil;
        var x = l.buckets[bk];
        while (x != nil and x != s) : (x = l.hnext[x]) p = x;
        if (x == nil) return;
        if (p == nil) l.buckets[bk] = l.hnext[s] else l.hnext[p] = l.hnext[s];
    }

    /// Row `key` in: a key already held is only made the most recent (its bytes are the table's either way), a new one
    /// takes a free slot or the least recently used one's. True when a row was evicted for it.
    pub fn put(l: *Lru, key: u64, w: []const u8, scale: f32) bool {
        if (l.find(key)) |x| {
            l.touch(x);
            return false;
        }
        var x: u32 = undefined;
        var evicted = false;
        if (l.used < l.cap) {
            x = l.used;
            l.used += 1;
        } else {
            x = l.tail;
            l.unlinkList(x);
            l.unlinkHash(x);
            evicted = true;
        }
        l.keys[x] = key;
        const bk = l.bucketOf(key);
        l.hnext[x] = l.buckets[bk];
        l.buckets[bk] = x;
        l.pushFront(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(d[0..l.wlen], w);
        std.mem.writeInt(u32, d[l.wlen..][0..4], @bitCast(scale), .little);
        return evicted;
    }

    /// Row `key`'s codes copied into `w` and its scale, when held (it becomes the most recent).
    pub fn get(l: *Lru, key: u64, w: []u8) ?f32 {
        const x = l.find(key) orelse return null;
        l.touch(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(w, d[0..l.wlen]);
        return @bitCast(std.mem.readInt(u32, d[l.wlen..][0..4], .little));
    }

    /// `get` without the touch: row `key`'s codes into `w` and its scale, when held; the order of use is unchanged.
    pub fn peek(l: *const Lru, key: u64, w: []u8) ?f32 {
        const x = l.find(key) orelse return null;
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(w, d[0..l.wlen]);
        return @bitCast(std.mem.readInt(u32, d[l.wlen..][0..4], .little));
    }

    /// `get`'s touch alone: row `key`, when held, becomes the most recent. Whether it was held.
    pub fn touchKey(l: *Lru, key: u64) bool {
        const x = l.find(key) orelse return false;
        l.touch(x);
        return true;
    }

    pub fn contains(l: *const Lru, key: u64) bool {
        return l.find(key) != null;
    }

    /// The arrays' bytes.
    pub fn bytes(l: *const Lru) u64 {
        return @as(u64, l.cap) * (l.row + 20) + l.buckets.len * @sizeOf(u32);
    }
};

// ── tests ──

const testing = std.testing;

/// The oracle: an LRU as an ordered list of keys (front: most recent), with a FIFO variant for the red check.
const Model = struct {
    keys: std.ArrayList(u64) = .empty,
    cap: usize,
    fifo: bool = false,

    fn idx(m: *const Model, k: u64) ?usize {
        return std.mem.indexOfScalar(u64, m.keys.items, k);
    }
    fn touch(m: *Model, k: u64) bool {
        const i = m.idx(k) orelse return false;
        if (!m.fifo) {
            _ = m.keys.orderedRemove(i);
            m.keys.insert(testing.allocator, 0, k) catch unreachable;
        }
        return true;
    }
    fn put(m: *Model, k: u64) bool {
        if (m.touch(k)) return false;
        var ev = false;
        if (m.keys.items.len == m.cap) {
            _ = m.keys.pop();
            ev = true;
        }
        m.keys.insert(testing.allocator, 0, k) catch unreachable;
        return ev;
    }
};

fn rowBytes(k: u64, w: []u8) void {
    for (w, 0..) |*b, i| b.* = @truncate(k *% 31 +% i);
}

test "hy4f engram lru: eviction order, hits and bytes follow an LRU model over random use" {
    const wlen = 12;
    // 5 slots: budget for exactly 5 rows with their index.
    var l = try Lru.init(testing.allocator, 5 * (wlen + 4 + Lru.overhead), wlen);
    defer l.deinit();
    try testing.expectEqual(@as(u32, 5), l.cap);
    var m: Model = .{ .cap = 5 };
    defer m.keys.deinit(testing.allocator);
    var fifo: Model = .{ .cap = 5, .fifo = true };
    defer fifo.keys.deinit(testing.allocator);
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var w: [wlen]u8 = undefined;
    var want: [wlen]u8 = undefined;
    var fifo_differs = false;
    var evictions: usize = 0;
    for (0..2000) |_| {
        const k = Lru.keyOf(r.uintLessThan(usize, 2), r.uintLessThan(u64, 9));
        if (r.boolean()) {
            const got = l.get(k, &w);
            const held = m.touch(k);
            fifo_differs = fifo_differs or (fifo.touch(k) != held);
            try testing.expectEqual(held, got != null);
            if (got) |s| {
                rowBytes(k, &want);
                try testing.expectEqualSlices(u8, &want, &w);
                try testing.expectEqual(@as(f32, @floatFromInt(k % 1000)), s);
            }
        } else {
            rowBytes(k, &w);
            const ev = l.put(k, &w, @floatFromInt(k % 1000));
            try testing.expectEqual(m.put(k), ev);
            fifo_differs = fifo_differs or (fifo.put(k) != ev);
            if (ev) evictions += 1;
        }
        for (m.keys.items) |mk| try testing.expect(l.contains(mk));
    }
    try testing.expect(evictions > 100);
    // red: a FIFO cache (no move to the front on use) disagrees with this one on the same sequence.
    try testing.expect(fifo_differs);
}

test "hy4f engram lru: touching a row saves it from the next eviction" {
    var l = try Lru.init(testing.allocator, 3 * (4 + 4 + Lru.overhead), 4);
    defer l.deinit();
    const w = [_]u8{ 1, 2, 3, 4 };
    var o: [4]u8 = undefined;
    try testing.expect(!l.put(1, &w, 1));
    try testing.expect(!l.put(2, &w, 2));
    try testing.expect(!l.put(3, &w, 3));
    try testing.expect(l.get(1, &o) != null); // 1 most recent: order 1, 3, 2
    try testing.expect(l.put(4, &w, 4)); // evicts 2
    try testing.expect(!l.contains(2));
    try testing.expect(l.contains(1) and l.contains(3) and l.contains(4));
    try testing.expect(!l.put(3, &w, 3)); // held: no eviction; order 3, 4, 1
    try testing.expect(l.put(5, &w, 5)); // evicts 1
    try testing.expect(!l.contains(1));
    try testing.expectError(error.EngramLruSetting, Lru.init(testing.allocator, 10, 4));
}

test "hy4f engram lru: peek copies a held row and leaves the order of use; touchKey is get's touch" {
    var l = try Lru.init(testing.allocator, 3 * (4 + 4 + Lru.overhead), 4);
    defer l.deinit();
    const w = [_]u8{ 1, 2, 3, 4 };
    var o: [4]u8 = undefined;
    try testing.expect(!l.put(1, &w, 1.5));
    try testing.expect(!l.put(2, &w, 2));
    try testing.expect(!l.put(3, &w, 3));
    try testing.expectEqual(@as(?f32, 1.5), l.peek(1, &o));
    try testing.expectEqualSlices(u8, &w, &o);
    try testing.expect(l.peek(9, &o) == null);
    // 1 is still the least recent: the next put evicts it
    try testing.expect(l.put(4, &w, 4));
    try testing.expect(!l.contains(1));
    // touchKey makes 2 the most recent: the next put evicts 3
    try testing.expect(l.touchKey(2));
    try testing.expect(!l.touchKey(1));
    try testing.expect(l.put(5, &w, 5));
    try testing.expect(!l.contains(3) and l.contains(2));
}
