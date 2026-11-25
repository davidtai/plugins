//! Hy4-flash Engram (layers 1, 11, 21, 31; config ids 2, 12, 22, 32 are one-based): hashed 2-gram and 3-gram rows
//! read from SSD, added to the 4 hyper-connection streams before the layer's attention HC.
//!
//! API for the runner (all on the model thread unless said):
//!
//!   const engram = @import("src/engram/root.zig");
//!   const cfg = try engram.Config.parse(gpa, config_json) orelse <no Engram>;   // MLX-free
//!   const e = try engram.Engram.open(gpa, pack_dir, &cfg, weights, stream, .{ .gemv = .., .pf = .. }, pool); // layer.zig, MLX
//!       pack_dir: the pack's folder (holds ngram_embedding.safetensors);
//!       weights: the engine's `*const kit.abi.quant.Source` (LoadCtx.weights); the small Engram tensors are copied
//!       to f32 arrays the Engram owns; the 66 GB tables are never loaded: `keepKey` must refuse every key for which
//!       `engram.isTableKey(key)` holds (they are not in the shard index, so the engine does not see them anyway).
//!       The LRU holds `store.default_mb` MiB (256).
//!       gemv (the runner's `Config.engram_gemv`): the key and value projections kept bf16 as stored, the update at
//!       1 ..= 6 rows in three launches (fused.zig); off, f32 copies and MLX's op chain. pf (`Config.engram_pf`): the
//!       update at prompt rows (7 and more) on fused.zig's prologue and epilogue around MLX's two matmuls; off, MLX's
//!       op chain.
//!       pool (`store.Options`): the pool's pread threads and the read-ahead's reads in flight (`store.pool_threads`
//!       each, 64), `adopt` and `scales0` (store.zig; the runner passes `Options.engram_adopt` with the read-ahead and
//!       `Config.engram_scales0`: `engram_hook.open`).
//!   Per forward (one prompt chunk or one decode step, any number of sequences):
//!     const b = try e.prefetch(&.{ .{ .ids = chunk_ids, .history = earlier_ids }, ... });
//!         call it before the forward's first layer: it hashes every Engram layer's rows and queues the SSD reads
//!         on the pool, then returns. `history` is the sequence's ids before `ids` (only its last 2 are read).
//!     streams = try e.apply(&g, b, layer, streams);
//!         at decoder layer `layer` (0-based; `e.isEngramLayer(layer)`), before its attention HC. `streams` is
//!         `[..., tokens, 4, 3072]` with the tokens in `prefetch`'s order (the leading axes multiply to 1 or the
//!         forward's tokens are flattened); returns the updated streams in their dtype. Waits only for this layer's rows.
//!     e.finish(b);   // after the forward (also on its error path): adds the counters, logs `[hy4f-engram] ...`.
//!   e.stats() -> Stats (totals); e.close().
//!
//! Numerics (exllamav3 `HyV4Engram.forward_streams`, the parity oracle): rows = bf16(fp8 code * f32 row scale);
//! per-head RMSNorm, then fp32 throughout with every RMSNorm eps = fp32 epsilon (torch's `nn.RMSNorm(eps=None)` on
//! bf16 uses the opmath epsilon); projections in fp32 from the bf16 checkpoint; gate = sigmoid(signed sqrt(max(|g|,
//! 1e-6)) of key . query / sqrt(3072)); delta = (gate + unified_per_hc_scales[h]) * main; masked positions (pad 120002,
//! image 120120, video 120124) get no delta. The transformers reference runs the same in bf16 and writes
//! `gate * main + scale * main`; its hash differs from exllamav3's only in the 3-gram right after a literal pad
//! token (`hash.Hash.segment_at_pad`).
//!
//! Files: hash.zig (NumPy PCG64 multipliers, the hash, the token map), table.zig (the SSD tables, pread),
//! lru.zig (the row cache), store.zig (read-ahead, pool, counters, log line), layer.zig (weights and the GPU ops),
//! fused.zig (`Opts.gemv`'s three launches, `Opts.pf`'s prompt rows).
//! MLX-free tests: `hy4f engram ...` (this file's test block); GPU tests: gpu_test.zig (`hy4f gpu: engram ...`).

const std = @import("std");
pub const hash = @import("hash.zig");
pub const table = @import("table.zig");
pub const lru = @import("lru.zig");
pub const store = @import("store.zig");

pub const Stats = store.Stats;
pub const Segment = store.Segment;
pub const Batch = store.Batch;
/// The MLX part (layer.zig): analysed only where it is used, so the MLX-free tests never link MLX.
pub const Engram = @import("layer.zig").Engram;
/// The Engram's switches: `gemv` (`Config.engram_gemv`), `pf` (`Config.engram_pf`) (layer.zig's doc).
pub const Opts = struct { gemv: bool = false, pf: bool = false };

pub const MAX_LAYERS = hash.MAX_LAYERS;
pub const MAX_COLS = hash.MAX_COLS;

/// Keys of the SSD tables: never loaded by the engine (the load's keep rule, `config.keeps`, owns the test).
pub fn isTableKey(key: []const u8) bool {
    return @import("../../config.zig").isEngramTableKey(key);
}

/// The Engram fields of the pack's config.json (`text_config`, the token ids from the top level).
pub const Config = struct {
    n_layers: u32,
    /// One-based (`engram_layer_ids`); the decoder layer is the id - 1.
    layer_ids: [MAX_LAYERS]u32 = @splat(0),
    /// Per layer, `(max_ngram - 1) * heads_per_ngram` prime moduli, n-gram-major.
    moduli: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    max_ngram: u32,
    heads_per_ngram: u32,
    embed_per_ngram: u32,
    pad_id: u32,
    seed: u32,
    hidden: u32,
    hc_mult: u32,
    image_token_id: ?u32 = null,
    video_token_id: ?u32 = null,

    pub fn cols(c: *const Config) u32 {
        return (c.max_ngram - 1) * c.heads_per_ngram;
    }
    pub fn headDim(c: *const Config) u32 {
        return c.embed_per_ngram / c.heads_per_ngram;
    }
    /// The flattened lookup width (1536 on Hy4).
    pub fn engramSize(c: *const Config) u32 {
        return (c.max_ngram - 1) * c.embed_per_ngram;
    }
    pub fn decoderLayer(c: *const Config, k: usize) u32 {
        return c.layer_ids[k] - 1;
    }
    /// The Engram index of decoder layer `layer`, null where it has none.
    pub fn indexOf(c: *const Config, layer: u32) ?usize {
        for (c.layer_ids[0..c.n_layers], 0..) |id, k| if (id == layer + 1) return k;
        return null;
    }
    pub fn moduliOf(c: *const Config, k: usize) []const u64 {
        return c.moduli[k][0..c.cols()];
    }

    /// Null when the config has no Engram layers. Refuses `engram_fp8_embedding` false (the converted table is the
    /// fp8 round trip's result) and any field out of the shapes this module serves.
    pub fn parse(gpa: std.mem.Allocator, config_json: []const u8) !?Config {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const root = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return error.EngramConfig;
        if (root != .object) return error.EngramConfig;
        const tc = if (root.object.get("text_config")) |t| (if (t == .object) t.object else return error.EngramConfig) else root.object;
        const ids = tc.get("engram_layer_ids") orelse return null;
        if (ids == .null) return null;
        if (ids != .array) return error.EngramConfig;
        if (ids.array.items.len == 0) return null;
        if (ids.array.items.len > MAX_LAYERS) return error.EngramConfig;
        if (tc.get("engram_fp8_embedding")) |f| if (f != .bool or !f.bool) return error.EngramConfig;
        var c: Config = .{
            .n_layers = @intCast(ids.array.items.len),
            .max_ngram = try int(tc, "engram_max_ngram_size", 3),
            .heads_per_ngram = try int(tc, "engram_n_head_per_ngram", 8),
            .embed_per_ngram = try int(tc, "engram_n_embed_per_ngram", 768),
            .pad_id = try int(tc, "engram_pad_id", 120002),
            .seed = try int(tc, "engram_seed", 0),
            .hidden = try int(tc, "hidden_size", null),
            .hc_mult = try int(tc, "hc_mult", 4),
            .image_token_id = try optInt(root.object, tc, "image_token_id"),
            .video_token_id = try optInt(root.object, tc, "video_token_id"),
        };
        if (c.max_ngram < 2 or c.max_ngram > hash.MAX_NGRAM or c.heads_per_ngram == 0 or c.heads_per_ngram > hash.MAX_HEADS) return error.EngramConfig;
        if (c.embed_per_ngram % c.heads_per_ngram != 0 or c.hidden == 0 or c.hc_mult == 0) return error.EngramConfig;
        const sizes = tc.get("engram_layer_head_vocab_sizes") orelse return error.EngramConfig;
        if (sizes != .object) return error.EngramConfig;
        for (ids.array.items, 0..) |v, k| {
            if (v != .integer or v.integer < 1) return error.EngramConfig;
            c.layer_ids[k] = @intCast(v.integer);
            var nb: [16]u8 = undefined;
            const per = sizes.object.get(try std.fmt.bufPrint(&nb, "{d}", .{v.integer})) orelse return error.EngramConfig;
            if (per != .array or per.array.items.len != c.max_ngram - 1) return error.EngramConfig;
            for (per.array.items, 0..) |order, o| {
                if (order != .array or order.array.items.len != c.heads_per_ngram) return error.EngramConfig;
                for (order.array.items, 0..) |m, h| {
                    if (m != .integer or m.integer < 2 or m.integer > std.math.maxInt(u32)) return error.EngramConfig;
                    c.moduli[k][o * c.heads_per_ngram + h] = @intCast(m.integer);
                }
            }
        }
        return c;
    }
};

fn int(o: std.json.ObjectMap, name: []const u8, default: ?u32) !u32 {
    const v = o.get(name) orelse {
        if (default) |d| return d;
        return error.EngramConfig;
    };
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.EngramConfig;
    return @intCast(v.integer);
}

fn optInt(top: std.json.ObjectMap, text: std.json.ObjectMap, name: []const u8) !?u32 {
    const v = top.get(name) orelse text.get(name) orelse return null;
    if (v == .null) return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.EngramConfig;
    return @intCast(v.integer);
}

test {
    _ = hash;
    _ = table;
    _ = lru;
    _ = store;
}

const testing = std.testing;

test "hy4f engram config: parses the pack's Engram fields" {
    const j =
        \\{"image_token_id": 120120, "video_token_id": 120124, "text_config": {"hidden_size": 3072, "hc_mult": 4,
        \\ "engram_layer_ids": [2, 12], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        \\ "engram_n_embed_per_ngram": 192, "engram_pad_id": 120002, "engram_seed": 0, "engram_fp8_embedding": true,
        \\ "engram_embed_random_seed": 1234,
        \\ "engram_layer_head_vocab_sizes": {"2": [[11, 13], [17, 19]], "12": [[23, 29], [31, 37]]}}}
    ;
    const c = (try Config.parse(testing.allocator, j)).?;
    try testing.expectEqual(@as(u32, 2), c.n_layers);
    try testing.expectEqual(@as(u32, 11), c.decoderLayer(1));
    try testing.expectEqual(@as(?usize, 1), c.indexOf(11));
    try testing.expectEqual(@as(?usize, null), c.indexOf(12));
    try testing.expectEqualSlices(u64, &.{ 23, 29, 31, 37 }, c.moduliOf(1));
    try testing.expectEqual(@as(u32, 96), c.headDim());
    try testing.expectEqual(@as(u32, 384), c.engramSize());
    try testing.expectEqual(@as(u32, 0), c.seed);
    try testing.expectEqual(@as(?u32, 120124), c.video_token_id);
    try testing.expect((try Config.parse(testing.allocator, "{\"text_config\": {\"hidden_size\": 8}}")) == null);
    // a wrong-shaped size table and an unrounded table are refused
    try testing.expectError(error.EngramConfig, Config.parse(testing.allocator, "{\"hidden_size\": 8, \"engram_layer_ids\": [2], \"engram_n_head_per_ngram\": 2, \"engram_layer_head_vocab_sizes\": {\"2\": [[11, 13]]}}"));
    try testing.expectError(error.EngramConfig, Config.parse(testing.allocator, "{\"hidden_size\": 8, \"engram_layer_ids\": [2], \"engram_fp8_embedding\": false}"));
    try testing.expect(isTableKey("model.layers.31.engram_layer.multi_head_embedding.embedding.scale"));
    try testing.expect(!isTableKey("model.layers.31.engram_layer.lookup_table"));
}
