//! The DFly2 round on the slot's engine cache (`NativeDrafter.step`): the drafter's proposals from the committed token
//! `t1` (`dfly.draft`), one target forward over `t1` and them (`dfly_block` rows at most), the greedy accept against each
//! verify row's argmax under the sampler's suppress mask, and the rewind. The verify appends every row it checks; the
//! host settles the KV (every indexed layer's latent and token keys, every sliding ring) to the round's position after
//! it (`NativeDrafter`'s rows rule, `Forward.settles_round`). A host that does not say so gets rounds with no drafts,
//! which append exactly the row they commit. The round rewinds the rest of the slot's state itself: the Engram id
//! history (layer 0's `.conv`) to the kept rows', and the drafter's source row to the last kept row (its final hidden
//! and selections). No draft from a stop id on is verified (`Forward.stop_ids`): the turn ends there.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/round.zig (`Result`, `slotOf`, the accept loop, the
//! suppress mask, `Round`'s fill); edits: the DFly2 draft, no conv windows, the Engram history, no sampled half.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const model = @import("model.zig");
const load_mod = @import("load.zig");
const dfly = @import("dfly.zig");
const engram_hook = @import("engram_hook.zig");

const gpa = std.heap.c_allocator;
const max_rows = config.dfly_block;

pub const Result = struct {
    round: abi.Round = .{},
    /// The drafts verified (`round.rows - 1` of them) and each verify row's argmax (`round.rows`).
    drafts: [max_rows]u32 = @splat(0),
    argmax: [max_rows]u32 = @splat(0),
};

/// The proofs' hooks: drafts in place of the drafter's, and a planted wrong accept (the red check).
pub const Plant = struct {
    drafts: ?[]const u32 = null,
    /// Keeps one draft past the first the target rejects.
    accept_wrong: bool = false,
    /// (`Dfly.typical`'s red check) a typical keep compares the threshold with the wrong row's probability.
    typical_shift: bool = false,
};

/// `Dfly.typical`'s operands for a verify of `rows` rows whose row `i` checks draft `ids[1 + i]`: each row's probability
/// of its draft `[rows]` and its keep threshold min(1, delta x exp(-H)) `[rows]`, f32, from the rows' logits `[rows, V]`
/// (the suppress mask already applied, as -inf) at temperature 1. The last row checks no draft: its `ids[0]` entry is
/// a pad.
pub fn typicalRows(g: *ops.Graph, logits: ops.Array, ids: []const u32, rows: u32, delta: f32) !struct { p: ops.Array, thr: ops.Array } {
    var pick: [max_rows]u32 = undefined;
    for (0..rows) |i| pick[i] = if (i + 1 < rows) ids[1 + i] else ids[0];
    const lg = if (ops.dtype(logits) == .float32) logits else try g.astype(logits, .float32);
    const lse = try g.call(mlx.mlx_logsumexp_axis, .{ lg, @as(c_int, -1), true });
    const lp = try g.sub(lg, lse);
    // H = -sum p log p; a masked id's log p (-inf) clamped so its p (0) adds 0, as mlx-serve's entropy graph does
    const lpc = try g.maximum(lp, try g.scalar(-1e30, .float32));
    const neg_h = try g.sum(try g.mul(try g.exp(lp), lpc), -1, false);
    const thr = try g.minimum(try g.mulScalar(try g.exp(neg_h), delta), try g.scalar(1, .float32));
    const idx = try g.fromSlice(u32, pick[0..rows], &.{ @intCast(rows), 1 });
    const p = try g.reshape(try g.exp(try g.takeAlong(lp, idx, -1)), &.{@intCast(rows)});
    return .{ .p = p, .thr = thr };
}

/// The drafts a round keeps (`a`): the first `k` drafts' prefix whose each draft is its row's argmax (`arg`), or, under
/// `Dfly.typical` (`p`, `thr` from `typicalRows`), whose probability there exceeds the row's threshold (mlx-serve's
/// strict floor, `typicalAccept`). `lossy` counts the kept drafts that are not their row's argmax.
pub fn keptPrefix(drafts: []const u32, arg: []const u32, p: ?[]const f32, thr: ?[]const f32, shift: bool, lossy: *u32) u32 {
    var a: u32 = 0;
    lossy.* = 0;
    while (a < drafts.len) : (a += 1) {
        if (drafts[a] == arg[a]) continue;
        const pp = p orelse break;
        const pi = if (shift) @min(a + 1, @as(u32, @intCast(drafts.len))) else a;
        if (!(pp[pi] > thr.?[a])) break;
        lossy.* += 1;
    }
    return a;
}

/// Whether the host settles the slot's caches after the round (`Forward.settles_round`; an older host's `Forward` ends
/// before it).
pub fn hostSettles(f: *const abi.Forward) bool {
    return f.size >= @offsetOf(abi.Forward, "settles_round") + @sizeOf(bool) and f.settles_round;
}

/// The request's stop ids (`Forward.stop_ids`; none from a host whose `Forward` ends before them).
pub fn stopIds(f: *const abi.Forward) []const u32 {
    return if (f.size >= @offsetOf(abi.Forward, "stop_ids") + @sizeOf(abi.Span(u32))) f.stop_ids.slice() else &.{};
}

/// The drafts a round verifies: those before the first stop id, which ends the turn.
pub fn draftsBeforeStop(drafts: []const u32, stops: []const u32) u32 {
    for (drafts, 0..) |id, i| if (std.mem.indexOfScalar(u32, stops, id) != null) return @intCast(i);
    return @intCast(drafts.len);
}

var told_unsettled = std.atomic.Value(bool).init(false);

pub fn slotOf(f: *const abi.Forward) u32 {
    return if (f.slots.len > 0) f.slots.slice()[0] else 0;
}

/// One slot's forward of `ids` `[rows]` uint32 at `pos` (`host` the same ids on the host, which the Engram hashes; null
/// without an Engram): the Engram's rows read ahead and its id history moved on, the final normed hidden `[rows, H]` f32.
pub fn forwardSlot(ld: *load_mod.Loaded, g: *ops.Graph, cops: *const abi.CacheOps, cache: abi.Handle, ids: ops.Array, host: ?[]const u32, pos: u32, cap: ?*model.SelCap) !ops.Array {
    const m = &ld.m;
    const e = ld.engram orelse return model.slot(m, g, cops, cache, ids, pos, null, cap);
    var hb: [2]u32 = undefined;
    const hist = try engram_hook.history(cops, cache, pos, &hb);
    const b = try e.prefetch(&.{.{ .ids = host.?, .history = hist }});
    defer e.finish(b);
    if (m.cfg.engram_ahead) engram_hook.readAhead(&ld.ahead, e, b, host.?, pos);
    const out_h = try model.slot(m, g, cops, cache, ids, pos, .{ .e = e, .b = b }, cap);
    try engram_hook.setHistory(cops, cache, hist, host.?);
    return out_h;
}

/// The Engram id history after a verify of `ids` (whose forward wrote all of them) that kept `ids[0 ..= a]`: the history
/// `before` the round moved on by the kept ids alone, as their serial forwards leave it.
pub fn rewindHistory(cops: *const abi.CacheOps, cache: abi.Handle, before: []const u32, ids: []const u32, a: u32) !void {
    try engram_hook.setHistory(cops, cache, before, ids[0 .. a + 1]);
}

/// The capture a forward hands `model.slot` for the drafter: each draft layer's index layer, from row `from`.
pub fn capture(d: *const dfly.Dfly, g: *ops.Graph, from: c_int, out: *[config.max_dfly_layers]ops.Array) model.SelCap {
    out.* = @splat(.{ .ctx = null });
    return .{ .g = g, .layers = d.cfg.index_layers[0..d.cfg.layers], .from = from, .out = out[0..d.cfg.layers] };
}

/// The source row a forward of `rows` rows at `pos` leaves when its row `r` is the last committed one: its hidden
/// `[1, H]` and selections `[1, pos + r + 1]` (`cap` taken from row `cap_from`), copied out of the forward's buffers
/// and evaluated asynchronously, so the slot's state pins none of them. The position after it is `pos + r + 1`.
pub fn keepTail(d: *dfly.Dfly, g: *ops.Graph, slot: u32, hidden: ops.Array, cap: *const model.SelCap, pos: u32, r: c_int) !void {
    const at: c_int = @as(c_int, @intCast(pos)) + r + 1;
    const ro = r - cap.from;
    var outs: [config.max_dfly_layers + 1]ops.Array = undefined;
    outs[0] = try g.call(mlx.mlx_copy, .{try g.sliceAxis(hidden, 0, r, r + 1)});
    var n: usize = 1;
    var sel: [config.max_dfly_layers]ops.Array = @splat(.{ .ctx = null });
    for (cap.out, 0..) |s, i| if (s.ctx != null) {
        sel[i] = try g.call(mlx.mlx_copy, .{try g.slice(s, &.{ ro, 0 }, &.{ ro + 1, at })});
        outs[n] = sel[i];
        n += 1;
    };
    const v = mlx.mlx_vector_array_new_data(&outs, n);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_async_eval(v));
    d.setTail(slot, @intCast(at), outs[0], sel[0..cap.out.len]);
}

/// The slot's request line (`ModelTable.meters`, beside the engine's `[spec-stats]`), the counters then reset; empty
/// before any round: rounds (`attempts`), drafts kept (`accepts`) and verified (`drafted`), drafts kept a round
/// (`avg_per_round`, as the engine's PLD line counts it) and tokens committed a round (`tokens_per_round` = that + 1).
pub fn meterLine(d: *dfly.Dfly, slot: u32, buf: []u8) []const u8 {
    const t = d.findTail(slot) orelse return "";
    if (t.rounds == 0) return "";
    const r: f64 = @floatFromInt(t.rounds);
    const acc: f64 = @floatFromInt(t.accepted);
    const head = std.fmt.bufPrint(buf, "[dfly-stats] mode=dfly attempts={d} accepts={d} drafted={d} avg_per_round={d:.3} tokens_per_round={d:.3} drafts={d}", .{ t.rounds, t.accepted, t.drafted, acc / r, (acc + r) / r, d.cfg.drafts }) catch "";
    // `Dfly.typical`: the delta, and the kept drafts that were not their row's argmax (the tokens that differ from
    // the exact accept's choice at their own prefix)
    const tail = if (d.cfg.typical > 0) std.fmt.bufPrint(buf[head.len..], " typical={d:.3} lossy_accepts={d}", .{ d.cfg.typical, t.lossy }) catch "" else "";
    t.rounds = 0;
    t.lossy = 0;
    t.drafted = 0;
    t.accepted = 0;
    return buf[0 .. head.len + tail.len];
}

/// One greedy round (`NativeDrafter.step`): at most `min(drafts, accept_cap)` drafts, none while the slot's source row
/// is not at `p0` (then the round is a plain decode step that sets it).
pub fn round(ld: *load_mod.Loaded, f: *const abi.Forward, plant: Plant, res: *Result) !void {
    const m = &ld.m;
    const d = ld.dfly orelse return error.Hy4fNoDrafter;
    // A host without the native round's cache hands a native round none: this model's KV is the engine's.
    const cops = f.cache_ops orelse return error.Hy4fRoundWithoutEngineCache;
    if (f.caches.len != 1 or f.tokens.len != 1 or f.positions.len != 1) return error.Hy4fRoundNotOneSlot;
    const cache = f.caches.slice()[0];
    const p0 = f.positions.slice()[0];
    const t1 = f.tokens.slice()[0];
    if (t1 >= m.cfg.vocab_size) return error.Hy4fTokenPastVocabulary;
    const slot = slotOf(f);
    const tail = d.tailFor(slot);
    var k: u32 = @min(d.cfg.drafts, f.accept_cap);
    if (plant.drafts) |pd| k = @min(k, @as(u32, @intCast(pd.len))) else if (tail.at != p0 or tail.hidden.ctx == null) k = 0;
    // A host that does not settle the caches would keep a verify's rejected rows: no drafts there.
    if (!hostSettles(f)) {
        k = 0;
        if (!told_unsettled.swap(true, .monotonic)) kit.log.warn("hy4f: this mlx-serve does not settle the caches after a draft round (Forward.settles_round): the drafter stays off\n", .{});
    }
    var g = ops.Graph.init(gpa, m.s);
    defer g.deinit();
    var ids: [max_rows]u32 = undefined;
    ids[0] = t1;
    if (plant.drafts) |pd| {
        @memcpy(ids[1 .. 1 + k], pd[0..k]);
    } else if (k > 0) {
        const dr = try dfly.draft(d, m, &g, cops, cache, tail, t1, p0, k);
        try ops.eval(dr.tokens);
        const toks = mlx.mlx_array_data_uint32(dr.tokens) orelse return error.NoData;
        @memcpy(ids[1 .. 1 + k], toks[0..k]);
    }
    k = draftsBeforeStop(ids[1 .. 1 + k], stopIds(f));
    const rows = k + 1;
    // The Engram history before the round: the rewind writes the kept rows' after it.
    var hb: [2]u32 = undefined;
    var hist0: [2]u32 = undefined;
    var nh: usize = 0;
    if (ld.engram != null) {
        const h = try engram_hook.history(cops, cache, p0, &hb);
        @memcpy(hist0[0..h.len], h);
        nh = h.len;
    }
    var sel_out: [config.max_dfly_layers]ops.Array = undefined;
    var cap = capture(d, &g, 0, &sel_out);
    const id_arr = try g.fromSlice(u32, ids[0..rows], &.{@intCast(rows)});
    const hidden = try forwardSlot(ld, &g, cops, cache, id_arr, ids[0..rows], p0, &cap);
    var logits = try model.head(m, &g, hidden);
    if (f.suppress_mask.ctx) |mp| {
        const mask: ops.Array = .{ .ctx = mp };
        if (ops.shape(mask)[0] == ops.shape(logits)[1]) {
            logits = try g.where(mask, try g.scalar(-std.math.inf(f32), .float32), logits);
        }
    }
    const best = try g.astype(try g.argmax(logits, -1, false), .uint32);
    // `Dfly.typical`: each row's probability of its draft and its keep threshold, evaluated with the argmax
    const typ = if (d.cfg.typical > 0 and k > 0) try typicalRows(&g, logits, ids[0..rows], rows, d.cfg.typical) else null;
    if (typ) |tr| try ops.evalMany(&.{ best, tr.p, tr.thr }) else try ops.eval(best);
    const arg = mlx.mlx_array_data_uint32(best) orelse return error.NoData;
    var lossy: u32 = 0;
    var a: u32 = 0;
    if (typ) |tr| {
        const pp = mlx.mlx_array_data_float32(tr.p) orelse return error.NoData;
        const th = mlx.mlx_array_data_float32(tr.thr) orelse return error.NoData;
        a = keptPrefix(ids[1 .. 1 + k], arg[0..k], pp[0..rows], th[0..rows], plant.typical_shift, &lossy);
    } else a = keptPrefix(ids[1 .. 1 + k], arg[0..k], null, null, false, &lossy);
    if (plant.accept_wrong and a < k) a += 1;
    // the rewind (the host settles the KV to p0 + 1 + a)
    if (ld.engram != null) try rewindHistory(cops, cache, hist0[0..nh], ids[0..rows], a);
    try keepTail(d, &g, slot, hidden, &cap, p0, @intCast(a));
    const t = d.tailFor(slot);
    t.rounds += 1;
    t.drafted += k;
    t.accepted += a;
    t.lossy += lossy;
    res.round = .{ .n = 1 + a, .accepted = a, .next_token = arg[a], .rows = rows, .position = p0 + 1 + a };
    @memcpy(res.round.tokens[0 .. 1 + a], ids[0 .. 1 + a]);
    @memcpy(res.drafts[0..k], ids[1..rows]);
    @memcpy(res.argmax[0..rows], arg[0..rows]);
}
