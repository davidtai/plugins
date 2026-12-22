//! Thin `qs_engine_v1` / `mlx_serve_engine_v1` entry point for `qwen4_hint8` (Zero-MLX Quicksilver).
//!
//! Single owner: calls `config.zig`, `env_file.zig`, `serve.zig`, `model.zig`, `mtp.zig`,
//! `native_cache.zig`, and `ple_table.zig` directly with ZERO copied engine code, ZERO math
//! changes, ZERO kernel changes, and ZERO default changes.
//!
//! Built with `-Dquicksilver=true` and `zero_mlx_only = true` into `libqwen4_hint8_qs.dylib`
//! with ZERO `libmlx` / `libmlxc` links or undefined `_mlx_*` symbols.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin_abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const env_file = @import("env_file.zig");
const ple_table = @import("ple_table.zig");
const serve = @import("serve.zig");
const model_mod = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const native_cache_mod = @import("native_cache.zig");
const qe = @import("qs_engine_abi");
const inbox_mod = @import("qs_inbox.zig");
const sampler = @import("qs_sampler.zig");
const spec_session = @import("spec_session.zig");
const SpecRounds = spec_session.rounds;

const AtomicTriple = inbox_mod.AtomicTriple;
const Req = inbox_mod.Req;
const RequestInbox = inbox_mod.RequestInbox;
const nowNs = inbox_mod.nowNs;

comptime {
    if (plugin_abi.max_round_tokens != spec_session.MAX_ROUND_TOKENS) {
        @compileError("spec_session.MAX_ROUND_TOKENS must match plugin_abi.max_round_tokens");
    }
}

const Allocator = std.mem.Allocator;
const gpa: Allocator = std.heap.c_allocator;

const io = std.Io.Threaded.global_single_threaded.io();

pub const engine_name = "qwen4_hint8";
pub const engine_version = "0.2.0";
pub const default_prefill_chunk: u32 = 18432;
pub const default_context_window: u32 = 32768;

fn parseEnvU32(name: [*:0]const u8) ?u32 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    const v = std.fmt.parseInt(u32, s, 10) catch return null;
    return if (v > 0) v else null;
}

/// Resolves the prefill chunk width matching `mlx-serve` (`18432` default from `qwen4_hint*.env`,
/// overridable via `QS_QWEN4_PREFILL_CHUNK` or `MLX_SERVE_PREFILL_CHUNK`, never `128`).
pub fn resolvePrefillChunk(context_window: u32) u32 {
    const raw: u32 =
        parseEnvU32("QS_QWEN4_PREFILL_CHUNK") orelse
        parseEnvU32("MLX_SERVE_PREFILL_CHUNK") orelse
        parseEnvU32("MLX_SERVE_QWEN4_PREFILL_CHUNK_DEFAULT") orelse
        default_prefill_chunk;
    if (context_window > 0) return @min(raw, context_window);
    return raw;
}

// ── File / Config Helpers ────────────────────────────────────────────────────

fn readFileInDirAlloc(allocator: Allocator, dir_path: []const u8, file_name: []const u8, max_bytes: usize) ![]u8 {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    return try dir.readFileAlloc(io, file_name, allocator, .limited(max_bytes));
}

fn resolveConfigJson(allocator: Allocator, model_dir: []const u8, config_json: []const u8) !struct { text: []const u8, owned: bool } {
    if (config_json.len > 0) return .{ .text = config_json, .owned = false };
    if (model_dir.len == 0) return error.MissingConfigJson;
    const buf = try readFileInDirAlloc(allocator, model_dir, "config.json", 4 * 1024 * 1024);
    return .{ .text = buf, .owned = true };
}

fn sumSafetensorsBytes(model_dir: []const u8) u64 {
    if (model_dir.len == 0) return 0;
    var dir = std.Io.Dir.cwd().openDir(io, model_dir, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
        const st = dir.statFile(io, ent.name, .{}) catch continue;
        total +|= st.size;
    }
    return total;
}

fn parseGenerationEos(allocator: Allocator, model_dir: []const u8, eos_list: *std.ArrayListUnmanaged(u32)) !void {
    if (model_dir.len == 0) return;
    const raw = readFileInDirAlloc(allocator, model_dir, "generation_config.json", 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound => return,
        else => {
            log.err("[qwen4_hint8/eos] generation_config.json unreadable ({s}); refusing load\n", .{@errorName(err)});
            return err;
        },
    };
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch |err| {
        log.err("[qwen4_hint8/eos] generation_config.json parse failed ({s}); refusing load\n", .{@errorName(err)});
        return err;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        log.err("[qwen4_hint8/eos] generation_config.json root is not a JSON object; refusing load\n", .{});
        return error.InvalidGenerationConfig;
    }
    const ev = parsed.value.object.get("eos_token_id") orelse return;
    switch (ev) {
        .integer => |i| {
            if (i >= 0) {
                const id: u32 = std.math.cast(u32, i) orelse return error.InvalidGenerationConfig;
                if (std.mem.indexOfScalar(u32, eos_list.items, id) == null) {
                    try eos_list.append(allocator, id);
                }
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .integer and item.integer >= 0) {
                    const id: u32 = std.math.cast(u32, item.integer) orelse return error.InvalidGenerationConfig;
                    if (std.mem.indexOfScalar(u32, eos_list.items, id) == null) {
                        try eos_list.append(allocator, id);
                    }
                }
            }
        },
        else => {},
    }
}

fn validateOpenJsonFields(o: *const qe.Open) qe.Verdict {
    if (o.size < @offsetOf(qe.Open, "host") + @sizeOf(*const qe.Host)) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open struct too small");
    }
    if (o.settings_json.len > 0) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.settings_json is reserved and must be empty");
    }
    if (o.options_json.len > 0) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.options_json is unsupported");
    }
    return qe.Verdict.ok;
}

// ── Reserved-Token & Padding-Row Suppression Mask (exact `mlx-serve` derivation) ─

pub const FlaggedSpecial = struct {
    id: u32,
    content: []const u8,
};

fn isOutputOnlySpecial(content: []const u8) bool {
    return std.mem.eql(u8, content, "<|constrain|>");
}

/// Exact mirror of `mlx-serve` `sdk/tokenizer/tokenizer.zig:reservedOutputIds`:
/// masks `special: true` added tokens minus EOS/stop ids, minus template-emitted
/// markers, minus output-only specials (`<|constrain|>`), plus media placeholders.
pub fn reservedOutputIds(
    allocator: Allocator,
    flagged: []const FlaggedSpecial,
    template_source: []const u8,
    exempt_ids: []const u32,
    placeholder_ids: []const u32,
) ![]u32 {
    if (template_source.len == 0) return allocator.alloc(u32, 0);
    var out: std.ArrayListUnmanaged(u32) = .empty;
    errdefer out.deinit(allocator);
    for (placeholder_ids) |id| {
        if (id != 0 and std.mem.indexOfScalar(u32, exempt_ids, id) == null) {
            try out.append(allocator, id);
        }
    }
    outer: for (flagged) |sp| {
        for (exempt_ids) |e| {
            if (sp.id == e) continue :outer;
        }
        if (sp.id != 0 and std.mem.indexOfScalar(u32, placeholder_ids, sp.id) != null) continue;
        if (std.mem.indexOf(u8, template_source, sp.content) != null) continue;
        if (isOutputOnlySpecial(sp.content)) continue;
        try out.append(allocator, sp.id);
    }
    return out.toOwnedSlice(allocator);
}

/// Exact mirror of `mlx-serve` `sampling/params.zig:fillSuppressMask`:
/// marks `ids` and padding rows `[defined_vocab, buf.len)` as `true` (never sample).
pub fn fillSuppressMask(buf: []bool, ids: []const u32, defined_vocab: usize) void {
    @memset(buf, false);
    for (ids) |id| {
        if (id < buf.len) buf[id] = true;
    }
    if (defined_vocab > 0 and defined_vocab < buf.len) {
        @memset(buf[defined_vocab..], true);
    }
}

pub fn applyHostSuppressMask(logits: []f32, mask_opt: ?[]const bool) void {
    const mask = mask_opt orelse return;
    const n = @min(logits.len, mask.len);
    for (0..n) |i| {
        if (mask[i]) logits[i] = -std.math.inf(f32);
    }
}

fn roundTraceEnabled() bool {
    const raw = std.c.getenv("QS_ROUND_TRACE") orelse return false;
    const s = std.mem.span(raw);
    return s.len > 0 and s[0] == '1';
}

/// Test-only fixed `[rounds]` ladder override (`QS_TEST_FIXED_LADDER`).
/// Returns `null` when unset (production always uses measured `timeStartupLadder`).
/// Fails closed (`error.InvalidFixedLadder`) when set to a malformed value.
fn parseFixedLadderEnv() !?SpecRounds.Ladder {
    const raw = std.c.getenv("QS_TEST_FIXED_LADDER") orelse return null;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return null;
    return try spec_session.parseFixedLadder(s);
}

fn logLadder(prefix: []const u8, l: SpecRounds.Ladder) void {
    var cb: [160]u8 = undefined;
    var db: [160]u8 = undefined;
    var cw = std.Io.Writer.fixed(&cb);
    for (l.copies, 0..) |x, i| cw.print("{s}{d:.1}", .{ if (i > 0) "/" else "", x }) catch break;
    var dw = std.Io.Writer.fixed(&db);
    for (l.drafts[0 .. l.block + 1], 0..) |x, i| dw.print("{s}{d:.1}", .{ if (i > 0) "/" else "", x }) catch break;
    log.info("{s} plain step {d:.1} ms; copied {s}; drafted {s}\n", .{
        prefix, l.plain, cw.buffered(), dw.buffered(),
    });
}

fn parseOptionalU32Field(obj: std.json.ObjectMap, key: []const u8) u32 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .integer => |i| if (i >= 0) std.math.cast(u32, i) orelse 0 else 0,
        else => 0,
    };
}

/// Derives the exact `mlx-serve` `[vocab_size]bool` suppression mask from the model
/// directory's own `tokenizer.json`, `chat_template.jinja` / `tokenizer_config.json`,
/// and `config.json` (zero hardcoded token IDs).
/// Fails closed on unreadable/malformed `tokenizer.json` or allocation failure so
/// GPU/CPU sampling can never silently run unmasked on a broken pack.
fn buildSuppressMaskFromModelDir(
    allocator: Allocator,
    model_dir: []const u8,
    config_json: []const u8,
    base_eos: []const u32,
    vocab_size: usize,
) !?[]bool {
    if (model_dir.len == 0 or vocab_size == 0) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. Parse `tokenizer.json` for `defined_vocab` (max id + 1) and `flagged_specials` (`special: true`).
    const tok_raw = readFileInDirAlloc(arena, model_dir, "tokenizer.json", 64 * 1024 * 1024) catch |err| {
        log.err("[qwen4_hint8/suppress] tokenizer.json unreadable ({s}); refusing load\n", .{@errorName(err)});
        return err;
    };
    const tok_parsed = std.json.parseFromSlice(std.json.Value, arena, tok_raw, .{}) catch |err| {
        log.err("[qwen4_hint8/suppress] tokenizer.json parse failed ({s}); refusing load\n", .{@errorName(err)});
        return err;
    };
    if (tok_parsed.value != .object) return error.InvalidTokenizerJson;
    const tok_root = tok_parsed.value.object;

    var highest_id: ?u32 = null;
    var special_lookup = std.StringHashMapUnmanaged(u32).empty;
    var flagged: std.ArrayListUnmanaged(FlaggedSpecial) = .empty;

    if (tok_root.get("model")) |mv| {
        if (mv == .object) {
            if (mv.object.get("vocab")) |vv| {
                if (vv == .object) {
                    var vit = vv.object.iterator();
                    while (vit.next()) |e| {
                        if (e.value_ptr.* == .integer and e.value_ptr.integer >= 0) {
                            const id = std.math.cast(u32, e.value_ptr.integer) orelse continue;
                            if (highest_id == null or id > highest_id.?) highest_id = id;
                        }
                    }
                }
            }
        }
    }
    if (tok_root.get("added_tokens")) |atv| {
        if (atv == .array) {
            for (atv.array.items) |item| {
                if (item != .object) continue;
                const id_v = item.object.get("id") orelse continue;
                const content_v = item.object.get("content") orelse continue;
                if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                const id = std.math.cast(u32, id_v.integer) orelse continue;
                if (highest_id == null or id > highest_id.?) highest_id = id;
                try special_lookup.put(arena, content_v.string, id);
                if (item.object.get("special")) |sv| {
                    if (sv == .bool and sv.bool) {
                        try flagged.append(arena, .{ .id = id, .content = content_v.string });
                    }
                }
            }
        }
    }

    // 2. Load chat template source (`chat_template.jinja`, else `tokenizer_config.json["chat_template"]`)
    //    and merge `tokenizer_config.json["eos_token"]` into exempt EOS ids (exact `mlx-serve` behavior).
    var exempt_eos: std.ArrayListUnmanaged(u32) = .empty;
    try exempt_eos.appendSlice(arena, base_eos);
    for ([_][]const u8{ "<eos>", "<|im_end|>", "<|endoftext|>", "[SEP]" }) |cand| {
        if (special_lookup.get(cand)) |id| {
            if (std.mem.indexOfScalar(u32, exempt_eos.items, id) == null) {
                try exempt_eos.append(arena, id);
            }
            break;
        }
    }

    var template_source: []const u8 = readFileInDirAlloc(arena, model_dir, "chat_template.jinja", 4 * 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound => "",
        else => return err,
    };
    if (readFileInDirAlloc(arena, model_dir, "tokenizer_config.json", 4 * 1024 * 1024)) |tc_raw| {
        const tc_parsed = try std.json.parseFromSlice(std.json.Value, arena, tc_raw, .{});
        if (tc_parsed.value == .object) {
            if (template_source.len == 0) {
                if (tc_parsed.value.object.get("chat_template")) |ctv| {
                    if (ctv == .string) template_source = ctv.string;
                }
            }
            if (tc_parsed.value.object.get("eos_token")) |etv| {
                const eos_str: ?[]const u8 = switch (etv) {
                    .string => |s| s,
                    .object => |obj| if (obj.get("content")) |cv| (if (cv == .string) cv.string else null) else null,
                    else => null,
                };
                if (eos_str) |es| {
                    if (special_lookup.get(es)) |eid| {
                        if (std.mem.indexOfScalar(u32, exempt_eos.items, eid) == null) {
                            try exempt_eos.append(arena, eid);
                        }
                    }
                }
            }
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    // 3. Optional `config.json` fields (`image/video/audio_token_id`, `unpadded_vocab_size`).
    var placeholders = [_]u32{ 0, 0, 0 };
    var unpadded_vocab_size: usize = 0;
    if (config_json.len > 0) {
        const cfg_parsed = try std.json.parseFromSlice(std.json.Value, arena, config_json, .{});
        if (cfg_parsed.value == .object) {
            const co = cfg_parsed.value.object;
            placeholders = .{
                parseOptionalU32Field(co, "image_token_id"),
                parseOptionalU32Field(co, "video_token_id"),
                parseOptionalU32Field(co, "audio_token_id"),
            };
            unpadded_vocab_size = parseOptionalU32Field(co, "unpadded_vocab_size");
        }
    }

    const ids = try reservedOutputIds(arena, flagged.items, template_source, exempt_eos.items, &placeholders);
    const logits_dim: usize = if (unpadded_vocab_size > 0 and unpadded_vocab_size <= vocab_size) unpadded_vocab_size else vocab_size;
    const defined_vocab: usize = if (unpadded_vocab_size > 0) 0 else if (highest_id) |h| @as(usize, h) + 1 else 0;
    const pad_rows: usize = if (defined_vocab > 0 and defined_vocab < logits_dim) logits_dim - defined_vocab else 0;
    if (ids.len == 0 and pad_rows == 0) return null;

    const mask = try allocator.alloc(bool, vocab_size);
    fillSuppressMask(mask, ids, defined_vocab);
    log.info(
        "[qwen4_hint8/suppress] {d} of {d} flagged specials masked from sampling (template + eos exempt); {d} padding rows past id {d} of {d}\n",
        .{ ids.len, flagged.items.len, pad_rows, defined_vocab, logits_dim },
    );
    return mask;
}

// ── Engine Runtime (`Threading.own_thread`) ──────────────────────────────────

const OpenHandshake = struct {
    model_dir: []const u8,
    config_json: []const u8,
    parsed: *const plugin_abi.Parsed,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    verdict: qe.Verdict = qe.Verdict.ok,
};

const Qwen4Engine = struct {
    allocator: Allocator,
    config: *cfg_mod.Config,
    parsed: plugin_abi.Parsed,
    sv: ?*serve.Served = null,
    host: qe.Host,
    caps: qe.Caps = .{},
    vocab_size: u32 = 0,
    context_window: u32 = default_context_window,
    max_concurrent: u32 = 1,
    prefill_chunk: u32 = default_prefill_chunk,
    draft_active: bool = false,
    ladder: ?SpecRounds.Ladder = null,
    suppress_mask_host: ?[]bool = null,
    suppress_mask_arr: mlx.mlx_array = .{ .ctx = null },

    eos_owned: []u32 = &.{},
    startup_buf: [256]u8 = @splat(0),
    startup_len: usize = 0,
    props_buf: [512]u8 = @splat(0),
    props_len: usize = 0,

    inbox: RequestInbox,
    memory_snap: AtomicTriple = .{},
    worker_tid: std.Thread.Id = undefined,
    worker: std.Thread = undefined,

    fn refreshMemorySnapshot(self: *Qwen4Engine) void {
        var active: usize = 0;
        var cache: usize = 0;
        var peak: usize = 0;
        _ = mlx.mlx_get_active_memory(&active);
        _ = mlx.mlx_get_cache_memory(&cache);
        _ = mlx.mlx_get_peak_memory(&peak);
        self.memory_snap.write(@intCast(active), @intCast(cache), @intCast(peak));
    }

    fn reportProgress(self: *const Qwen4Engine, what: qe.Progress, delta: i64) void {
        if (delta == 0) return;
        if (self.host.progress) |cb| cb(self.host.ctx, what, delta);
    }

    fn processPendingTrims(self: *Qwen4Engine) void {
        if (self.inbox.takeDeferredTrim() > 0) {
            _ = mlx.mlx_clear_cache();
            self.refreshMemorySnapshot();
        }
        while (self.inbox.popTrim()) |tr| {
            var before_cache: usize = 0;
            _ = mlx.mlx_get_cache_memory(&before_cache);
            _ = mlx.mlx_clear_cache();
            var after_cache: usize = 0;
            _ = mlx.mlx_get_cache_memory(&after_cache);
            self.refreshMemorySnapshot();
            const freed: u64 = if (before_cache > after_cache) @intCast(before_cache - after_cache) else 0;
            self.inbox.finishTrim(tr, freed);
        }
    }

    fn workerEntry(self: *Qwen4Engine, hs: *OpenHandshake) void {
        self.worker_tid = std.Thread.getCurrentId();

        var dummy_dir: plugin_abi.PackDir = std.mem.zeroes(plugin_abi.PackDir);
        const load_ctx: plugin_abi.LoadCtx = .{
            .model_dir = plugin_abi.Str.of(hs.model_dir),
            .dir = &dummy_dir,
            .parsed = hs.parsed,
        };
        var lv: plugin_abi.Verdict = .ok;
        const mp = serve.load(&load_ctx, &lv);
        if (mp == null or !lv.isOk()) {
            if (mp) |m| serve.unload(m);
            const why = lv.why.slice();
            hs.mu.lockUncancelable(io);
            hs.verdict = if (why.len > 0)
                qe.Verdict.named(.failed, why)
            else
                qe.Verdict.refuse(.failed, "qwen4_hint8: serve.load failed");
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited(self.host);
            return;
        }

        const sv = serve.servedOf(mp.?);
        self.sv = sv;
        self.draft_active = serve.draftActive(mp.?);
        self.caps = .{
            .penalties = true,
            .logit_bias = true,
            .logprobs = true,
            .drafts = self.draft_active,
            .batches = false,
        };
        self.prefill_chunk = resolvePrefillChunk(self.context_window);

        // Allocate worker logit scratch buffers BEFORE signaling handshake ok (N4).
        const vocab: usize = @intCast(self.vocab_size);
        const logits_work = self.allocator.alloc(f32, vocab) catch {
            serve.unload(mp.?);
            self.sv = null;
            hs.mu.lockUncancelable(io);
            hs.verdict = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory allocating logits_work");
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited(self.host);
            return;
        };
        defer self.allocator.free(logits_work);
        const raw_logits_work = self.allocator.alloc(f32, vocab) catch {
            serve.unload(mp.?);
            self.sv = null;
            hs.mu.lockUncancelable(io);
            hs.verdict = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory allocating raw_logits_work");
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited(self.host);
            return;
        };
        defer self.allocator.free(raw_logits_work);

        // Build exact `mlx-serve` reserved-special + padding-row suppression mask once per load.
        // Fail closed on tokenizer/mask error so GPU greedy and CPU sampled never diverge (N6).
        const maybe_host_mask = buildSuppressMaskFromModelDir(
            self.allocator,
            hs.model_dir,
            hs.config_json,
            self.eos_owned,
            @intCast(self.vocab_size),
        ) catch |err| {
            serve.unload(mp.?);
            self.sv = null;
            hs.mu.lockUncancelable(io);
            hs.verdict = qe.Verdict.named(.failed, @errorName(err));
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited(self.host);
            return;
        };
        if (maybe_host_mask) |host_mask| {
            self.suppress_mask_host = host_mask;
            const m_shape = [_]c_int{@intCast(host_mask.len)};
            const m_arr = mlx.mlx_array_new_data(host_mask.ptr, &m_shape, 1, .bool_);
            if (mlx.mlx_array_eval(m_arr) == 0) {
                self.suppress_mask_arr = m_arr;
            } else {
                _ = mlx.mlx_array_free(m_arr);
                serve.unload(mp.?);
                self.sv = null;
                hs.mu.lockUncancelable(io);
                hs.verdict = qe.Verdict.refuse(.failed, "qwen4_hint8: failed to materialize GPU suppress_mask");
                hs.done = true;
                hs.cond.broadcast(io);
                hs.mu.unlock(io);
                self.inbox.markWorkerExited(self.host);
                return;
            }
        }
        // Run exact `mlx-serve` startup `[rounds]` ladder calibration (`warm_requests.zig:32`,
        // `sdk/spec/rounds.zig:215-269`) when drafts are active and context_window has room:
        // measures real machine copy/draft round costs AND pre-warms w_rows=1..16 Metal PSOs.
        if (self.draft_active and self.context_window >= 2048) {
            self.timeStartupLadder(sv);
        }
        // Test-only fixed-ladder override (`QS_TEST_FIXED_LADDER`): ignored in production when unset;
        // fails closed on malformed values; applied AFTER startup timing so one server boot both logs
        // real production calibration and executes parity on the exact fixed table.
        if (parseFixedLadderEnv()) |maybe_l| {
            if (maybe_l) |fixed_l| {
                self.ladder = fixed_l;
                logLadder("[qwen4_hint8/rounds] QS_TEST_FIXED_LADDER override:", fixed_l);
            }
        } else |_| {
            if (self.suppress_mask_arr.ctx != null) {
                _ = mlx.mlx_array_free(self.suppress_mask_arr);
                self.suppress_mask_arr = .{ .ctx = null };
            }
            serve.unload(mp.?);
            self.sv = null;
            hs.mu.lockUncancelable(io);
            hs.verdict = qe.Verdict.refuse(.failed, "qwen4_hint8: invalid QS_TEST_FIXED_LADDER");
            hs.done = true;
            hs.cond.broadcast(io);
            hs.mu.unlock(io);
            self.inbox.markWorkerExited(self.host);
            return;
        }
        const drafts_ready = self.draft_active and (self.ladder != null);
        self.caps.drafts = drafts_ready;
        self.refreshMemorySnapshot();

        const startup_msg = std.fmt.bufPrint(
            &self.startup_buf,
            "qwen4_hint8 zero-mlx quicksilver (ctx={d}, prefill_chunk={d}, drafts={s})",
            .{ self.context_window, self.prefill_chunk, if (drafts_ready) "on" else "off" },
        ) catch "qwen4_hint8 zero-mlx quicksilver";
        self.startup_len = startup_msg.len;

        const props_msg = std.fmt.bufPrint(
            &self.props_buf,
            "{{\"engine\":\"{s}\",\"version\":\"{s}\",\"model_type\":\"{s}\",\"vocab_size\":{d},\"context_window\":{d},\"prefill_chunk\":{d},\"drafts\":{s}}}",
            .{
                engine_name,
                engine_version,
                self.config.model_type,
                self.vocab_size,
                self.context_window,
                self.prefill_chunk,
                if (drafts_ready) "true" else "false",
            },
        ) catch "{}";
        self.props_len = props_msg.len;

        hs.mu.lockUncancelable(io);
        hs.verdict = qe.Verdict.ok;
        hs.done = true;
        hs.cond.broadcast(io);
        hs.mu.unlock(io);

        self.workerLoop(sv, logits_work, raw_logits_work);

        if (self.suppress_mask_arr.ctx != null) {
            _ = mlx.mlx_array_free(self.suppress_mask_arr);
            self.suppress_mask_arr = .{ .ctx = null };
        }
        serve.unload(mp.?);
        self.sv = null;
        self.inbox.markWorkerExited(self.host);
    }

    fn workerLoop(self: *Qwen4Engine, sv: *serve.Served, logits_work: []f32, raw_logits_work: []f32) void {
        var scratch: sampler.SamplerScratch = .{};
        defer scratch.deinit(self.allocator);

        var verify_logits_flat: []f32 = &.{};
        defer if (verify_logits_flat.len > 0) self.allocator.free(verify_logits_flat);
        var draft_probs_flat: []f32 = &.{};
        defer if (draft_probs_flat.len > 0) self.allocator.free(draft_probs_flat);

        while (true) {
            self.processPendingTrims();

            const req = self.inbox.nextWaiting(true) orelse {
                if (self.inbox.isClosingAndDrained()) return;
                continue;
            };

            self.serveRequest(
                sv,
                req,
                logits_work,
                raw_logits_work,
                &verify_logits_flat,
                &draft_probs_flat,
                &scratch,
            );
        }
    }

    fn gpuArgmaxSuppressed(arr: mlx.mlx_array, suppress_mask: mlx.mlx_array, s: mlx.mlx_stream) !u32 {
        if (arr.ctx == null) return error.MissingLogits;
        var masked = arr;
        var masked_owned = false;
        defer if (masked_owned) {
            _ = mlx.mlx_array_free(masked);
        };
        if (suppress_mask.ctx != null) {
            const neg_inf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(arr), s);
            defer _ = mlx.mlx_array_free(neg_inf);
            var m_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(m_out);
            try mlx.check(mlx.mlx_where(&m_out, suppress_mask, neg_inf, arr, s));
            masked = m_out;
            masked_owned = true;
        }
        var idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx);
        try mlx.check(mlx.mlx_argmax_axis(&idx, masked, -1, false, s));
        var idx_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_i32);
        try mlx.check(mlx.mlx_astype(&idx_i32, idx, .int32, s));
        try mlx.check(mlx.mlx_array_eval(idx_i32));
        var val: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&val, idx_i32));
        return @intCast(val);
    }

    /// Exact mirror of `mlx-serve` `warm_requests.zig:32` (`ROUNDS = .{ .len = 1280, .sampled = true, .temp = 1.0 }`)
    /// + `sdk/spec/rounds.zig:Timing` (`PLAIN_CELLS=2`, `copy(0..15)`, `draft(1..block)`, `REPS=4`).
    /// Runs sampled `draftVerify` (`.mode = .verify`, `.logits = .all_rows`, `draft_temperature = 1.0`
    /// + seed for `.draft` cells only and `0.0` for `.copy`) -> forced GPU eval on `out.logits` /
    /// `out.draft_probs` inside the timed window -> `draftFinish(0)` -> `truncateNativeCacheToRoundPos`,
    /// avoiding greedy `draftStep`'s `DFlash2 Q=2` tree + overlap (`drafted[1]=17.2 ms` outlier).
    fn timeStartupLadder(self: *Qwen4Engine, sv: *serve.Served) void {
        const block: u32 = spec_session.nativeBlock(self.parsed.spec.native_block);
        if (block == 0) return;

        const slot_id: u32 = 0;
        defer sv.releaseSlot(slot_id);

        const nc = sv.nativeCacheFor(slot_id) catch |err| {
            log.warn("[qwen4_hint8/rounds] startup calibration nativeCacheFor failed ({s}); speculation disabled\n", .{@errorName(err)});
            return;
        };
        nc.resetKeepCapacity();
        const slot = sv.slotFor(slot_id) catch |err| {
            log.warn("[qwen4_hint8/rounds] startup calibration slotFor failed ({s}); speculation disabled\n", .{@errorName(err)});
            return;
        };
        const ms = sv.mtpSlotFor(slot_id) catch |err| {
            log.warn("[qwen4_hint8/rounds] startup calibration mtpSlotFor failed ({s}); speculation disabled\n", .{@errorName(err)});
            return;
        };
        const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;

        const prompt_len: u32 = 1280;
        const synth = self.allocator.alloc(u32, prompt_len) catch |err| {
            log.warn("[qwen4_hint8/rounds] startup calibration synth alloc failed ({s}); speculation disabled\n", .{@errorName(err)});
            return;
        };
        defer self.allocator.free(synth);
        const mod_v: u32 = @max(1, @min(self.vocab_size, 1000));
        for (synth, 0..) |*t, i| t.* = 3 + @as(u32, @intCast(i % mod_v));

        sv.followZeroMlxCbDispatches(false);
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
        mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));

        // Phase 1A (1279 tokens) + Phase 1B (1 token) matching `mlx-serve`
        var slot_arr = [_]u32{slot_id};
        var pos_arr = [_]u32{0};
        var cache_arr = [_]plugin_abi.Handle{nc.handle()};
        {
            const f: plugin_abi.Forward = .{
                .mode = .prefill,
                .logits = .none,
                .rows = prompt_len - 1,
                .tokens = plugin_abi.Span(u32).of(synth[0 .. prompt_len - 1]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};
            model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch |err| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                log.warn("[qwen4_hint8/rounds] startup calibration prefill failed ({s}); speculation disabled\n", .{@errorName(err)});
                return;
            };
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        }
        var cur_tok: u32 = synth[prompt_len - 1];
        var pos: u32 = prompt_len - 1;
        {
            pos_arr[0] = pos;
            const f: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(synth[prompt_len - 1 .. prompt_len]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};
            model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch |err| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                log.warn("[qwen4_hint8/rounds] startup calibration tail failed ({s}); speculation disabled\n", .{@errorName(err)});
                return;
            };
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }
            cur_tok = gpuArgmaxSuppressed(.{ .ctx = out.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch cur_tok;
            pos += 1;
        }

        var timing: SpecRounds.Timing = .{ .block = block };
        var garbage: [SpecRounds.MAX_DRAFTS]u32 = undefined;
        var cal_rng = sampler.Philox4x32.init(0x524f_554e_4453_3031);
        while (timing.next()) |r| {
            if (pos + SpecRounds.MAX_ROWS + 4 >= self.context_window) break;
            const t0 = nowNs();
            var tok_arr = [_]u32{cur_tok};
            pos_arr[0] = pos;
            if (r.kind == .plain) {
                const f: plugin_abi.Forward = .{
                    .mode = .decode,
                    .logits = .last_row,
                    .rows = 1,
                    .tokens = plugin_abi.Span(u32).of(&tok_arr),
                    .slots = plugin_abi.Span(u32).of(&slot_arr),
                    .positions = plugin_abi.Span(u32).of(&pos_arr),
                    .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                    .cache_ops = &native_cache_mod.ops,
                    .prefill = false,
                };
                var out: plugin_abi.ForwardOut = .{};
                model_mod.forward(&sv.loaded, slot, ms, &f, &out) catch break;
                defer {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                }
                cur_tok = gpuArgmaxSuppressed(.{ .ctx = out.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch cur_tok;
                pos += 1;
            } else {
                const copy_slice: []const u32 = if (r.kind == .copy) blk_c: {
                    @memset(garbage[0..r.drafts], cur_tok);
                    break :blk_c garbage[0..r.drafts];
                } else &.{};
                const f: plugin_abi.Forward = .{
                    .mode = .verify,
                    .logits = .all_rows,
                    .rows = 1,
                    .tokens = plugin_abi.Span(u32).of(&tok_arr),
                    .slots = plugin_abi.Span(u32).of(&slot_arr),
                    .positions = plugin_abi.Span(u32).of(&pos_arr),
                    .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                    .cache_ops = &native_cache_mod.ops,
                    .accept_cap = r.drafts,
                    .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                    .draft_ids = plugin_abi.Span(u32).of(copy_slice),
                    .draft_temperature = if (r.kind == .draft) 1.0 else 0.0,
                    .draft_seed = if (r.kind == .draft) cal_rng.nextU64() else 0,
                    .settles_round = true,
                };
                var out: plugin_abi.ForwardOut = .{};
                sv.followZeroMlxCbDispatches(false);
                mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                mtp_mod.draftVerify(&sv.loaded, mw_opt, slot, ms, &f, &out) catch {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                    ms.clearOpenVerify();
                    break;
                };
                defer {
                    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                    if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                }
                // Force full GPU completion of verify logits (and draft_probs when present) inside
                // the timed window, matching `mlx-serve`'s `stochasticVerdict` eval before `draftFinish`.
                if (out.logits.ctx != null) {
                    if (mlx.mlx_array_eval(.{ .ctx = out.logits.ctx }) != 0) {
                        ms.clearOpenVerify();
                        break;
                    }
                }
                if (out.draft_probs.ctx != null) {
                    if (mlx.mlx_array_eval(.{ .ctx = out.draft_probs.ctx }) != 0) {
                        ms.clearOpenVerify();
                        break;
                    }
                }
                var fin_out: plugin_abi.ForwardOut = .{};
                mtp_mod.draftFinish(&sv.loaded, mw_opt, slot, ms, 0, &fin_out) catch {
                    ms.clearOpenVerify();
                    break;
                };
                serve.truncateNativeCacheToRoundPos(sv, slot_id, fin_out.round.position);
                pos = @intCast(fin_out.round.position);
                cur_tok = 3 + (pos % mod_v);
            }
            const dt_ms: f32 = @as(f32, @floatFromInt(nowNs() -| t0)) / 1_000_000.0;
            timing.took(dt_ms);
        }

        if (timing.ladder()) |l| {
            self.ladder = l;
            logLadder("[qwen4_hint8/rounds]", l);
        } else {
            log.warn("[qwen4_hint8/rounds] startup calibration incomplete; speculative decoding disabled (plain_only)\n", .{});
        }
    }

    fn extractLogitsRow(arr: mlx.mlx_array, s: mlx.mlx_stream, dst: []f32) !void {
        if (arr.ctx == null) return error.MissingLogits;
        var f32_arr = mlx.mlx_array_new();
        var owns_f32 = false;
        defer if (owns_f32) {
            _ = mlx.mlx_array_free(f32_arr);
        };

        const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(arr) == .float32) arr else blk: {
            try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
            owns_f32 = true;
            break :blk f32_arr;
        };

        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, src_f32, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const n = mlx.mlx_array_size(contig);
        if (n < dst.len) return error.InvalidLogitsShape;
        const ptr = mlx.mlx_array_data_float32(contig) orelse return error.LogitsUnreadable;
        @memcpy(dst, ptr[0..dst.len]);
    }

    fn extractF32Matrix(arr: mlx.mlx_array, s: mlx.mlx_stream, allocator: Allocator, buf: *[]f32, expected_elems: usize) ![]f32 {
        if (arr.ctx == null) return error.MissingLogits;
        var f32_arr = mlx.mlx_array_new();
        var owns_f32 = false;
        defer if (owns_f32) {
            _ = mlx.mlx_array_free(f32_arr);
        };

        const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(arr) == .float32) arr else blk: {
            try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
            owns_f32 = true;
            break :blk f32_arr;
        };

        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, src_f32, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));

        const n = mlx.mlx_array_size(contig);
        if (n < expected_elems) return error.InvalidLogitsShape;
        if (buf.len < expected_elems) {
            if (buf.len > 0) allocator.free(buf.*);
            buf.* = try allocator.alloc(f32, expected_elems);
        }
        const ptr = mlx.mlx_array_data_float32(contig) orelse return error.LogitsUnreadable;
        @memcpy(buf.*[0..expected_elems], ptr[0..expected_elems]);
        return buf.*[0..expected_elems];
    }

    fn commitTokens(
        self: *Qwen4Engine,
        req: *Req,
        session: *spec_session.RoundSession,
        history: *sampler.TokenHistory,
        toks: []const u32,
        lps: []const qe.Logprob,
    ) !?qe.Reason {
        if (req.isCancelled()) return .cancelled;

        // Clamp to `room = max_tokens - session.streamed` BEFORE scanning for EOS (`P13`).
        const plan = session.planSinkCommit(toks, req.eos);
        const n = plan.emit_len;

        var hit_loop = false;
        if (n > 0) {
            for (toks[0..n]) |t| {
                try history.record(self.allocator, t);
            }
            if (req.loop_cfg.enabled) {
                const det: sampler.RepetitionLoopDetector = .{ .cfg = req.loop_cfg };
                if (det.detect(history.sequence.items)) |m| {
                    req.finish_details = qe.Str.of("repetition_loop");
                    req.loop_trim_start = m.trim_start;
                    hit_loop = true;
                }
            }
        }

        var action: qe.Action = .go;
        if (n > 0) {
            const ev: qe.Event = .{
                .kind = .tokens,
                .tokens = qe.span(u32, toks[0..n]),
                .logprobs = if (req.logprobs > 0 and lps.len >= n) qe.span(qe.Logprob, lps[0..n]) else .{},
                .stats = &req.stats,
            };
            action = req.sink.event(req.sink.ctx, req.id, &ev);
            self.host.wake(self.host.ctx);
            session.noteStreamed(@intCast(n), toks[n - 1]);
            req.emitted = session.streamed;
        }

        if (plan.hit_eos or hit_loop or action == .stop) return .stop;
        if (plan.reaches_max_tokens) return .length;
        return null;
    }

    fn serveRequest(
        self: *Qwen4Engine,
        sv: *serve.Served,
        req: *Req,
        logits_work: []f32,
        raw_logits_work: []f32,
        verify_logits_flat: *[]f32,
        draft_probs_flat: *[]f32,
        scratch: *sampler.SamplerScratch,
    ) void {
        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        const slot_id: u32 = 0;
        defer sv.releaseSlot(slot_id);

        const nc = sv.nativeCacheFor(slot_id) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };
        nc.resetKeepCapacity();

        const slot = sv.slotFor(slot_id) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };
        const has_mtp = self.draft_active;
        const mtp_slot: ?*mtp_mod.MtpSlotState = if (has_mtp)
            sv.mtpSlotFor(slot_id) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            }
        else
            null;

        const shaped = sampler.hasShaping(req.sampling);
        const use_spec_req = self.draft_active and !req.no_drafts and mtp_slot != null;
        const arm: spec_session.DsparkArm = if (use_spec_req)
            spec_session.dsparkArmFor(req.sampling.temperature, req.sampling.top_k, shaped, req.logprobs)
        else
            .off;
        // Derive `spec_mode` from actual round policy (`plain_only` when ladder calibration failed -> "none", N6).
        req.stats.spec_mode = if (arm != .off and self.ladder != null) qe.Str.of("speculative") else qe.Str.of("none");

        var history: sampler.TokenHistory = .{};
        defer history.deinit(self.allocator);
        var rng = sampler.Philox4x32.init(req.effectiveSeed());

        var top_buf_storage: [256]qe.Bias = undefined;
        const top_buf: []qe.Bias = if (req.logprobs > 0) top_buf_storage[0..@as(usize, req.logprobs)] else &.{};

        const prompt_len: u32 = @intCast(req.prompt.len);
        const chunk_size: u32 = @max(1, self.prefill_chunk);
        self.reportProgress(.prefill_todo, @intCast(prompt_len));
        var progress_done: u32 = 0;
        defer {
            if (progress_done > 0) self.reportProgress(.prefill_done, -@as(i64, @intCast(progress_done)));
            self.reportProgress(.prefill_todo, -@as(i64, @intCast(prompt_len)));
        }

        // ── Phase 1: Prefill via `model_mod.forward` (exact `mlx-serve` calling sequence) ──
        // Match `mlx-serve` `generate/init.zig:573` + `plugin/driver.zig:1356-1361,1600-1619`:
        //   1A. Prefill `prompt[0 .. prompt_len - 1]` with `.mode = .prefill`,
        //       `.eval_every = 4` (`PREFILL_EVAL_CADENCE_DEFAULT`, enables 4-layer async eval pipelining),
        //       and `.logits = .last_row` on the final chunk (`end == prefix_len`, so `model.zig:2035`
        //       slices `h` to `mixer_seq = 1` instead of running `hcReadPending` over all `N-1` rows).
        //   1B. Forward final prompt token `prompt[prompt_len - 1]` with `.mode = .decode`,
        //       `.logits = .last_row`, `.rows = 1`, `.prefill = true`, so row `N-1` takes the
        //       identical decode kernel path as `mlx-serve`.
        sv.followZeroMlxCbDispatches(false);
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
        mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));

        const t_p1a_start = nowNs();
        const prefix_len: u32 = prompt_len - 1;
        var pos: u32 = 0;
        while (pos < prefix_len) {
            if (req.isCancelled()) {
                self.inbox.complete(req, .cancelled, .{}, self.host);
                return;
            }
            const step_len: u32 = @min(chunk_size, prefix_len - pos);
            const is_last_chunk = (pos + step_len >= prefix_len);

            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f: plugin_abi.Forward = .{
                .mode = .prefill,
                .logits = if (is_last_chunk) .last_row else .none,
                .rows = step_len,
                .tokens = plugin_abi.Span(u32).of(req.prompt[pos .. pos + step_len]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .eval_every = if (step_len >= 32) 4 else 0,
                .prefill = true,
            };
            var out: plugin_abi.ForwardOut = .{};

            model_mod.forward(&sv.loaded, slot, mtp_slot, &f, &out) catch |e| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }

            pos += step_len;
            progress_done += step_len;
            self.reportProgress(.prefill_done, @intCast(step_len));
        }
        const t_p1a_end = nowNs();

        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        const is_greedy_unshaped = (req.sampling.temperature < 0.01 or req.sampling.top_k == 1) and !shaped;
        const use_gpu_argmax_p1b = is_greedy_unshaped and req.logprobs == 0;

        // Phase 1B: final prompt token (`rows = 1`, `.mode = .decode`, `.logits = .last_row`, `.prefill = true`).
        const t_p1b_start = nowNs();
        var t_p1b_fwd_end: u64 = t_p1b_start;
        var first_tok: u32 = 0;
        {
            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f_last: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(req.prompt[pos .. pos + 1]),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = true,
            };
            var out_last: plugin_abi.ForwardOut = .{};

            model_mod.forward(&sv.loaded, slot, mtp_slot, &f_last, &out_last) catch |e| {
                if (out_last.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.logits.ctx });
                if (out_last.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out_last.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.logits.ctx });
                if (out_last.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_last.hidden.ctx });
            }
            t_p1b_fwd_end = nowNs();

            if (use_gpu_argmax_p1b) {
                first_tok = gpuArgmaxSuppressed(.{ .ctx = out_last.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            } else {
                extractLogitsRow(.{ .ctx = out_last.logits.ctx }, sv.loaded.s, logits_work) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            }

            pos += 1;
            progress_done += 1;
            self.refreshMemorySnapshot();
            self.reportProgress(.prefill_done, 1);
        }
        const t_p1b_end = nowNs();

        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{}, self.host);
            return;
        }

        req.prefill_end_ns = t_p1b_end;
        req.stats.prefill_ns = req.prefill_end_ns -| req.t0_ns;
        req.did_prefill = true;

        const pre_ev: qe.Event = .{
            .kind = .prefilled,
            .cached = 0,
            .prompt_tokens = prompt_len,
            .stats = &req.stats,
        };
        const pre_act = req.sink.event(req.sink.ctx, req.id, &pre_ev);
        self.host.wake(self.host.ctx);
        if (pre_act == .stop) {
            self.inbox.complete(req, .stop, .{}, self.host);
            return;
        }
        if (req.max_tokens == 0) {
            self.inbox.complete(req, .length, .{}, self.host);
            return;
        }

        // Initialize RoundSession WITHOUT indexing `req.prompt` yet so `t1` reaches the client sink
        // immediately (matching `mlx-serve`, which indexes `mtpLookupIndex` lazily on round 1 after TTFT).
        var session = spec_session.RoundSession.init(self.allocator, .{
            .arm = arm,
            .raw_native_block = self.parsed.spec.native_block,
            .every_round = false,
            .ladder = self.ladder,
            .max_tokens = req.max_tokens,
            .context_window = self.context_window,
            .prompt = req.prompt,
            .defer_prompt_index = true,
        }) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };
        defer session.deinit();

        // Sample first token from final prompt token's logits (raw logits preserved for logprobs;
        // suppress_mask applied before sampling, matching `mlx-serve`).
        {
            var lp_arr: [1]qe.Logprob = undefined;
            const tok: u32 = if (use_gpu_argmax_p1b) first_tok else blk_s: {
                const has_mask = self.suppress_mask_host != null;
                const lp_src: []const f32 = if (req.logprobs > 0 and (shaped or has_mask)) blk: {
                    @memcpy(raw_logits_work, logits_work);
                    break :blk raw_logits_work;
                } else logits_work;
                applyHostSuppressMask(logits_work, self.suppress_mask_host);

                const drawn = sampler.sampleShaped(self.allocator, logits_work, req.sampling, &history, &rng, scratch) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
                if (req.logprobs > 0) {
                    lp_arr[0] = sampler.computeLogprob(lp_src, drawn, top_buf);
                }
                break :blk_s drawn;
            };
            const lps: []const qe.Logprob = if (req.logprobs > 0) &lp_arr else &.{};

            if (arm == .off and !sampler.isEos(req.eos, tok)) req.stats.rounds += 1;
            const maybe_reason = self.commitTokens(req, &session, &history, &.{tok}, lps) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            if (roundTraceEnabled()) {
                const t_emit = nowNs();
                log.info("[qs_prefill] prompt={d} p1a_ms={d:.2} p1b_fwd_ms={d:.2} p1b_arg_ms={d:.2} emit_t1_ms={d:.2} engine_prefill_ms={d:.2}\n", .{
                    prompt_len,
                    @as(f64, @floatFromInt(t_p1a_end -| t_p1a_start)) / 1_000_000.0,
                    @as(f64, @floatFromInt(t_p1b_fwd_end -| t_p1b_start)) / 1_000_000.0,
                    @as(f64, @floatFromInt(t_p1b_end -| t_p1b_fwd_end)) / 1_000_000.0,
                    @as(f64, @floatFromInt(t_emit -| t_p1b_end)) / 1_000_000.0,
                    @as(f64, @floatFromInt(t_emit -| req.t0_ns)) / 1_000_000.0,
                });
            }
            if (maybe_reason) |reason| {
                self.inbox.complete(req, reason, .{}, self.host);
                return;
            }
        }
        // Populate prompt lookup index AFTER `t1` has been flushed to the client sink (off TTFT path).
        session.indexPrompt(req.prompt) catch |e| {
            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
            return;
        };

        // ── Phase 2: Single-Owner `RoundSession` Decode Loop (Speculative or Plain) ──
        const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
        const trace_rounds = roundTraceEnabled();

        while (session.hasRemainingDecode()) {
            if (req.isCancelled()) {
                self.inbox.complete(req, .cancelled, .{}, self.host);
                return;
            }

            const plan = session.planRound();
            if (plan.kind != .plain) {
                const ms = mtp_slot.?;
                var tok_arr = [_]u32{session.anchor};
                var slot_arr = [_]u32{slot_id};
                var pos_arr = [_]u32{session.pos};
                var cache_arr = [_]plugin_abi.Handle{nc.handle()};

                if (arm == .greedy) {
                    // Exact `mlx-serve` greedy speculative round (`plugin/driver.zig:nativeRound` -> `mtp_mod.draftStep`):
                    const f: plugin_abi.Forward = .{
                        .mode = .decode,
                        .logits = .last_row,
                        .rows = 1,
                        .tokens = plugin_abi.Span(u32).of(&tok_arr),
                        .slots = plugin_abi.Span(u32).of(&slot_arr),
                        .positions = plugin_abi.Span(u32).of(&pos_arr),
                        .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                        .cache_ops = &native_cache_mod.ops,
                        .accept_cap = plan.accept_cap,
                        .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                        .stop_ids = plugin_abi.Span(u32).of(req.eos),
                        .draft_ids = plugin_abi.Span(u32).of(plan.copy),
                        .round_ms = plugin_abi.Span(f32).of(plan.round_ms),
                        .settles_round = true,
                    };
                    var out: plugin_abi.ForwardOut = .{};

                    sv.followZeroMlxCbDispatches(false);
                    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                    mtp_mod.draftStep(&sv.loaded, mw_opt, slot, ms, &f, &out) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (trace_rounds) {
                        log.info("[round_trace] p0={d} copy={d} cap={d} rows={d} acc={d} next={d}\n", .{
                            session.pos, plan.copy.len, plan.accept_cap, out.round.rows, out.round.accepted, out.round.next_token,
                        });
                    }
                    serve.truncateNativeCacheToRoundPos(sv, slot_id, out.round.position);
                    self.refreshMemorySnapshot();

                    if (out.round.n == 0 or out.round.n > plugin_abi.max_round_tokens or
                        @as(usize, out.round.accepted) + 1 > @as(usize, out.round.n))
                    {
                        self.inbox.complete(req, .failed, qe.Verdict.refuse(.failed, "invalid draftStep token count"), self.host);
                        return;
                    }
                    const n_toks: usize = @intCast(out.round.n);
                    const acc: usize = @intCast(out.round.accepted);
                    const verified_n: u32 = out.round.rows -| 1;
                    session.settleSpecRound(
                        plan,
                        out.round.tokens[0..n_toks],
                        out.round.accepted,
                        out.round.rows,
                        @intCast(out.round.position),
                        out.round.accepted,
                    ) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    req.stats.rounds += 1;
                    req.stats.drafted += @intCast(verified_n);
                    req.stats.accepted += acc;

                    // Newly generated tokens: `out.round.tokens[1 .. 1 + acc]` then `out.round.next_token`.
                    var emit_buf: [plugin_abi.max_round_tokens]u32 = undefined;
                    for (0..acc) |i| emit_buf[i] = out.round.tokens[1 + i];
                    emit_buf[acc] = out.round.next_token;

                    const maybe_reason = self.commitTokens(req, &session, &history, emit_buf[0 .. acc + 1], &.{}) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (maybe_reason) |reason| {
                        self.inbox.complete(req, reason, .{}, self.host);
                        return;
                    }
                    continue;
                } else {
                    // Exact `mlx-serve` sampled speculative round (`draftVerify` -> reject-sample -> `draftFinish`).
                    const f: plugin_abi.Forward = .{
                        .mode = .verify,
                        .logits = .all_rows,
                        .rows = 1,
                        .tokens = plugin_abi.Span(u32).of(&tok_arr),
                        .slots = plugin_abi.Span(u32).of(&slot_arr),
                        .positions = plugin_abi.Span(u32).of(&pos_arr),
                        .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                        .cache_ops = &native_cache_mod.ops,
                        .accept_cap = plan.accept_cap,
                        .suppress_mask = .{ .ctx = self.suppress_mask_arr.ctx },
                        .stop_ids = plugin_abi.Span(u32).of(req.eos),
                        .draft_ids = plugin_abi.Span(u32).of(plan.copy),
                        .round_ms = plugin_abi.Span(f32).of(plan.round_ms),
                        .draft_temperature = if (plan.kind == .draft and req.sampling.temperature > 0.0) req.sampling.temperature else 0.0,
                        .draft_seed = rng.nextU64(),
                        .settles_round = true,
                    };
                    var out: plugin_abi.ForwardOut = .{};

                    sv.followZeroMlxCbDispatches(false);
                    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
                    mtp_mod.draftVerify(&sv.loaded, mw_opt, slot, ms, &f, &out) catch |e| {
                        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    defer {
                        if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                        if (out.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
                    }

                    if (out.round.n == 0 or out.round.n > plugin_abi.max_round_tokens) {
                        ms.clearOpenVerify();
                        self.inbox.complete(req, .failed, qe.Verdict.refuse(.failed, "invalid draftVerify token count"), self.host);
                        return;
                    }
                    const n_rows: usize = @intCast(out.round.n);
                    const k_draft: usize = @min(n_rows - 1, @as(usize, plan.accept_cap));
                    const verify_rows_n: usize = k_draft + 1;
                    const verified_n: u32 = out.round.rows -| 1;
                    const vocab: usize = @intCast(self.vocab_size);
                    const logits_flat = extractF32Matrix(.{ .ctx = out.logits.ctx }, sv.loaded.s, self.allocator, verify_logits_flat, n_rows * vocab) catch |e| {
                        ms.clearOpenVerify();
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };

                    var row_slices: [plugin_abi.max_round_tokens][]f32 = undefined;
                    for (0..verify_rows_n) |ri| {
                        row_slices[ri] = logits_flat[ri * vocab .. (ri + 1) * vocab];
                        applyHostSuppressMask(row_slices[ri], self.suppress_mask_host);
                    }

                    var dp_row_slices: [plugin_abi.max_round_tokens][]const f32 = undefined;
                    const dp_rows_opt: ?[]const []const f32 = if (out.draft_probs.ctx != null and k_draft > 0) blk_dp: {
                        const dp_flat = extractF32Matrix(.{ .ctx = out.draft_probs.ctx }, sv.loaded.s, self.allocator, draft_probs_flat, (n_rows - 1) * vocab) catch |e| {
                            ms.clearOpenVerify();
                            self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                            return;
                        };
                        for (0..k_draft) |di| {
                            dp_row_slices[di] = dp_flat[di * vocab .. (di + 1) * vocab];
                        }
                        break :blk_dp dp_row_slices[0..k_draft];
                    } else null;

                    var emit_buf: [plugin_abi.max_round_tokens]u32 = undefined;
                    const outcome = sampler.verifySpeculative(
                        self.allocator,
                        out.round.tokens[1 .. 1 + k_draft],
                        dp_rows_opt,
                        row_slices[0..verify_rows_n],
                        req.sampling,
                        &history,
                        &rng,
                        scratch,
                        &emit_buf,
                    ) catch |e| {
                        ms.clearOpenVerify();
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };

                    // Do not commit past a stop token so KV/SSM stays consistent.
                    var commit_acc: usize = outcome.accepted;
                    for (0..outcome.accepted) |i| {
                        if (sampler.isEos(req.eos, emit_buf[i])) {
                            commit_acc = i;
                            break;
                        }
                    }

                    var fin_out: plugin_abi.ForwardOut = .{};
                    mtp_mod.draftFinish(&sv.loaded, mw_opt, slot, ms, @intCast(commit_acc), &fin_out) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    serve.truncateNativeCacheToRoundPos(sv, slot_id, fin_out.round.position);
                    self.refreshMemorySnapshot();

                    session.settleSpecRound(
                        plan,
                        out.round.tokens[0..n_rows],
                        @intCast(commit_acc),
                        out.round.rows,
                        @intCast(fin_out.round.position),
                        @intCast(outcome.accepted),
                    ) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    req.stats.rounds += 1;
                    req.stats.drafted += @intCast(verified_n);
                    req.stats.accepted += commit_acc;

                    const emit_n = @min(outcome.emitted, commit_acc + 1);
                    const maybe_reason = self.commitTokens(req, &session, &history, emit_buf[0..emit_n], &.{}) catch |e| {
                        self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                        return;
                    };
                    if (maybe_reason) |reason| {
                        self.inbox.complete(req, reason, .{}, self.host);
                        return;
                    }
                    continue;
                }
            }

            // Plain 1-token decode via `model_mod.forward` (also handles `.plain` from `RoundSession`).
            const committed_anchor = session.anchor;
            var tok_arr = [_]u32{committed_anchor};
            var slot_arr = [_]u32{slot_id};
            var pos_arr = [_]u32{session.pos};
            var cache_arr = [_]plugin_abi.Handle{nc.handle()};

            const f: plugin_abi.Forward = .{
                .mode = .decode,
                .logits = .last_row,
                .rows = 1,
                .tokens = plugin_abi.Span(u32).of(&tok_arr),
                .slots = plugin_abi.Span(u32).of(&slot_arr),
                .positions = plugin_abi.Span(u32).of(&pos_arr),
                .caches = plugin_abi.Span(plugin_abi.Handle).of(&cache_arr),
                .cache_ops = &native_cache_mod.ops,
                .prefill = false,
            };
            var out: plugin_abi.ForwardOut = .{};

            sv.followZeroMlxCbDispatches(false);
            mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
            mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
            model_mod.forward(&sv.loaded, slot, mtp_slot, &f, &out) catch |e| {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            defer {
                if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
                if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
            }

            const tok: u32 = if (use_gpu_argmax_p1b) blk_g: {
                break :blk_g gpuArgmaxSuppressed(.{ .ctx = out.logits.ctx }, self.suppress_mask_arr, sv.loaded.s) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            } else blk_cpu: {
                extractLogitsRow(.{ .ctx = out.logits.ctx }, sv.loaded.s, logits_work) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
                const has_mask = self.suppress_mask_host != null;
                if (req.logprobs > 0 and (shaped or has_mask)) {
                    @memcpy(raw_logits_work, logits_work);
                }
                applyHostSuppressMask(logits_work, self.suppress_mask_host);
                break :blk_cpu sampler.sampleShaped(self.allocator, logits_work, req.sampling, &history, &rng, scratch) catch |e| {
                    self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                    return;
                };
            };
            self.refreshMemorySnapshot();

            if (trace_rounds and arm != .off) {
                log.info("[round_trace] p0={d} copy=0 cap=0 rows=1 acc=0 next={d}\n", .{ session.pos, tok });
            }
            session.settlePlainStep(committed_anchor, session.pos + 1) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            req.stats.rounds += 1;

            var lp_arr: [1]qe.Logprob = undefined;
            const lps: []const qe.Logprob = if (req.logprobs > 0) blk: {
                const has_mask = self.suppress_mask_host != null;
                const lp_src: []const f32 = if (shaped or has_mask) raw_logits_work else logits_work;
                lp_arr[0] = sampler.computeLogprob(lp_src, tok, top_buf);
                break :blk &lp_arr;
            } else &.{};

            const maybe_reason = self.commitTokens(req, &session, &history, &.{tok}, lps) catch |e| {
                self.inbox.complete(req, .failed, qe.Verdict.named(.failed, @errorName(e)), self.host);
                return;
            };
            if (maybe_reason) |reason| {
                self.inbox.complete(req, reason, .{}, self.host);
                return;
            }
        }

        self.inbox.complete(req, .length, .{}, self.host);
    }

    fn close(self: *Qwen4Engine) void {
        self.inbox.markClosing();
        self.worker.join();
        self.inbox.deinit();
        if (self.suppress_mask_host) |m| self.allocator.free(m);
        if (self.eos_owned.len > 0) self.allocator.free(self.eos_owned);
        self.allocator.destroy(self.config);
        self.allocator.destroy(self);
    }

    fn submit(self: *Qwen4Engine, id: u64, r: *const qe.Request, sink: qe.Sink) qe.Verdict {
        return self.inbox.submit(self.caps, self.context_window, id, r, sink);
    }

    fn cancel(self: *Qwen4Engine, id: u64) void {
        self.inbox.cancel(id);
    }

    fn status(self: *const Qwen4Engine, out: *qe.Status) void {
        self.inbox.status(out);
    }

    fn memory(self: *const Qwen4Engine, out: *qe.Memory) void {
        const snap = self.memory_snap.read();
        out.* = .{
            .active = snap[0],
            .cache = snap[1],
            .peak = snap[2],
        };
    }

    fn reportJson(self: *const Qwen4Engine, what: qe.Report, out: *qe.Str) void {
        out.* = switch (what) {
            .props => qe.Str.of(self.props_buf[0..self.props_len]),
            .metrics => qe.Str.of("{}"),
        };
    }

    fn trim(self: *Qwen4Engine, want_bytes: u64) u64 {
        if (std.Thread.getCurrentId() == self.worker_tid) {
            self.inbox.deferTrim(want_bytes);
            return 0;
        }
        return self.inbox.requestTrimBlocking(want_bytes);
    }
};

// ── C-ABI Entry Points ───────────────────────────────────────────────────────

fn castEngine(e: *anyopaque) *Qwen4Engine {
    return @ptrCast(@alignCast(e));
}

fn cProbe(model_dir: qe.Str, config_json: qe.Str, out: *qe.Verdict) callconv(.c) bool {
    const resolved = resolveConfigJson(gpa, qe.items(u8, model_dir), qe.items(u8, config_json)) catch {
        out.* = qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
        return false;
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        out.* = switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.unsupported, "qwen4_hint8: " ++ @errorName(x)),
        };
        return false;
    };
    out.* = qe.Verdict.ok;
    return true;
}

fn estimateResidentBytes(model_dir: []const u8, c: *cfg_mod.Config) u64 {
    const shards = sumSafetensorsBytes(model_dir);
    const parsed_tmp = cfg_mod.facts(c);
    var out_bytes: u64 = 0;
    _ = serve.residentBytes(&parsed_tmp, .{}, .{}, shards, &out_bytes);
    return out_bytes;
}

/// Lower-bound memory needed to open `c` at `context_window` tokens (pack + PLE table + SSM + full-attn KV).
fn estimateOpenBudgetBytes(model_dir: []const u8, c: *cfg_mod.Config, context_window: u32) u64 {
    const pack_bytes = estimateResidentBytes(model_dir, c);
    const parsed_tmp = cfg_mod.facts(c);
    var ple_min_bytes: u64 = 0;
    _ = serve.residentBytes(&parsed_tmp, .{}, .{}, 0, &ple_min_bytes);
    const ssm_bytes = c.ssmCheckpointBytes();
    const full_layers: u64 = c.attnCacheLayerCount();
    const kv_bytes: u64 = full_layers *| @as(u64, c.num_key_value_heads) *| @as(u64, c.head_dim) *| 4 *| @as(u64, context_window);
    return @max(pack_bytes, ple_min_bytes) +| ssm_bytes +| kv_bytes;
}

const engine_max_concurrent: u32 = 1;

fn validateContextWindow(requested: u32, max_pos: u32, out_ctx: *u32) qe.Verdict {
    if (requested > 0) {
        if (requested > max_pos) {
            return qe.Verdict.refuse(.too_large, "qs_engine_v1: Open.context exceeds model max_position_embeddings");
        }
        out_ctx.* = requested;
    } else {
        out_ctx.* = @min(default_context_window, max_pos);
    }
    return qe.Verdict.ok;
}

fn validateMaxConcurrent(requested: u32, out_conc: *u32) qe.Verdict {
    if (requested == 0) {
        out_conc.* = engine_max_concurrent;
        return qe.Verdict.ok;
    }
    if (requested > engine_max_concurrent) {
        return qe.Verdict.refuse(.unsupported, "qs_engine_v1: Open.max_concurrent exceeds engine limit (1)");
    }
    out_conc.* = requested;
    return qe.Verdict.ok;
}

fn cLoadBytes(o: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) return jv;

    const model_dir = qe.items(u8, o.model_dir);
    const resolved = resolveConfigJson(gpa, model_dir, qe.items(u8, o.config_json)) catch {
        return qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        return switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
    };

    bytes.* = estimateResidentBytes(model_dir, &c);
    return qe.Verdict.ok;
}

fn cContextFor(o: *const qe.Open, out: *u32) callconv(.c) qe.Verdict {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) return jv;

    const resolved = resolveConfigJson(gpa, qe.items(u8, o.model_dir), qe.items(u8, o.config_json)) catch {
        return qe.Verdict.refuse(.unsupported, "qwen4_hint8: config.json unavailable");
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    var c: cfg_mod.Config = .{};
    cfg_mod.parseInto(&c, null, resolved.text, true) catch |e| {
        return switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
    };
    return validateContextWindow(o.context, c.max_position_embeddings, out);
}

fn cOpen(o: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
    const jv = validateOpenJsonFields(o);
    if (!jv.isOk()) {
        out.* = jv;
        return null;
    }
    const model_dir = qe.items(u8, o.model_dir);
    if (model_dir.len == 0) {
        out.* = qe.Verdict.refuse(.unsupported, "qwen4_hint8: Open.model_dir is empty");
        return null;
    }

    const resolved = resolveConfigJson(gpa, model_dir, qe.items(u8, o.config_json)) catch {
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: failed to read config.json");
        return null;
    };
    defer if (resolved.owned) gpa.free(resolved.text);

    const c = gpa.create(cfg_mod.Config) catch {
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    c.* = .{};
    cfg_mod.parseInto(c, null, resolved.text, false) catch |e| {
        gpa.destroy(c);
        out.* = switch (e) {
            error.Unsupported => qe.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported model_type"),
            error.OutOfMemory => qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory"),
            inline else => |x| qe.Verdict.refuse(.failed, "qwen4_hint8: " ++ @errorName(x)),
        };
        return null;
    };

    var context_window: u32 = 0;
    const cv = validateContextWindow(o.context, c.max_position_embeddings, &context_window);
    if (!cv.isOk()) {
        gpa.destroy(c);
        out.* = cv;
        return null;
    }

    var active_max_concurrent: u32 = 0;
    const mcv = validateMaxConcurrent(o.max_concurrent, &active_max_concurrent);
    if (!mcv.isOk()) {
        gpa.destroy(c);
        out.* = mcv;
        return null;
    }

    if (o.memory_budget > 0) {
        const needed_bytes = estimateOpenBudgetBytes(model_dir, c, context_window);
        if (needed_bytes > o.memory_budget) {
            gpa.destroy(c);
            out.* = qe.Verdict.refuse(.too_large, "qs_engine_v1: model resident bytes exceed Open.memory_budget");
            return null;
        }
    }

    // Load exact pack defaults before `cfg_mod.facts(c)` (identical to `config.parse`).
    env_file.loadDefaultsForPack(c.hint8.is_hint4l_experts);
    c.ssm_state_f32 = cfg_mod.gdnStateF32Enabled();
    const parsed = cfg_mod.facts(c);

    var eos_list: std.ArrayListUnmanaged(u32) = .empty;
    defer eos_list.deinit(gpa);
    for (0..c.num_eos_tokens) |i| {
        eos_list.append(gpa, c.eos_token_ids[i]) catch {
            gpa.destroy(c);
            out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
            return null;
        };
    }
    parseGenerationEos(gpa, model_dir, &eos_list) catch |err| {
        gpa.destroy(c);
        out.* = qe.Verdict.named(.failed, @errorName(err));
        return null;
    };
    const eos_owned = eos_list.toOwnedSlice(gpa) catch {
        gpa.destroy(c);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };

    const rt = gpa.create(Qwen4Engine) catch {
        gpa.free(eos_owned);
        gpa.destroy(c);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    rt.* = .{
        .allocator = gpa,
        .config = c,
        .parsed = parsed,
        .host = o.host.*,
        .vocab_size = c.vocab_size,
        .context_window = context_window,
        .max_concurrent = active_max_concurrent,
        .eos_owned = eos_owned,
        .inbox = .{ .allocator = gpa },
    };

    var hs: OpenHandshake = .{
        .model_dir = model_dir,
        .config_json = resolved.text,
        .parsed = &rt.parsed,
    };
    rt.worker = std.Thread.spawn(.{}, Qwen4Engine.workerEntry, .{ rt, &hs }) catch {
        rt.inbox.deinit();
        if (rt.suppress_mask_host) |m| gpa.free(m);
        gpa.free(rt.eos_owned);
        gpa.destroy(rt.config);
        gpa.destroy(rt);
        out.* = qe.Verdict.refuse(.failed, "qwen4_hint8: failed to spawn worker thread");
        return null;
    };

    hs.mu.lockUncancelable(io);
    while (!hs.done) {
        hs.cond.waitUncancelable(io, &hs.mu);
    }
    const open_verdict = hs.verdict;
    hs.mu.unlock(io);

    if (!open_verdict.isOk()) {
        rt.worker.join();
        rt.inbox.deinit();
        if (rt.suppress_mask_host) |m| gpa.free(m);
        gpa.free(rt.eos_owned);
        gpa.destroy(rt.config);
        gpa.destroy(rt);
        out.* = open_verdict;
        return null;
    }

    info.* = .{
        .size = @sizeOf(qe.Info),
        .name = qe.Str.of(engine_name),
        .version = qe.Str.of(engine_version),
        .caps = rt.caps,
        .threading = .own_thread,
        .context_window = rt.context_window,
        .max_concurrent = rt.max_concurrent,
        .embedding_dims = c.hidden_size,
        .eos = qe.span(u32, rt.eos_owned),
        .startup = qe.Str.of(rt.startup_buf[0..rt.startup_len]),
        .vocab_size = c.vocab_size,
    };
    out.* = qe.Verdict.ok;
    return @ptrCast(rt);
}

fn cClose(e: *anyopaque) callconv(.c) void {
    castEngine(e).close();
}

fn cSubmit(e: *anyopaque, id: u64, r: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
    const sv = qe.validateSampling(r.sampling);
    if (!sv.isOk()) return sv;
    return castEngine(e).submit(id, r, sink);
}

fn cCancel(e: *anyopaque, id: u64) callconv(.c) void {
    castEngine(e).cancel(id);
}

fn cStatus(e: *anyopaque, out: *qe.Status) callconv(.c) void {
    castEngine(e).status(out);
}

fn cMemory(e: *anyopaque, out: *qe.Memory) callconv(.c) void {
    castEngine(e).memory(out);
}

fn cReportJson(e: *anyopaque, what: qe.Report, out: *qe.Str) callconv(.c) void {
    castEngine(e).reportJson(what, out);
}

fn cTrim(e: *anyopaque, want_bytes: u64) callconv(.c) u64 {
    return castEngine(e).trim(want_bytes);
}

pub fn makeEngineTable() qe.Engine {
    return .{
        .size = @sizeOf(qe.Engine),
        .version = qe.version,
        .probe = cProbe,
        .load_bytes = cLoadBytes,
        .open = cOpen,
        .close = cClose,
        .submit = cSubmit,
        .cancel = cCancel,
        .step = null, // own_thread engine
        .status = cStatus,
        .memory = cMemory,
        .report_json = cReportJson,
        .trim = cTrim,
        .media_rows = null,
        .embed = null,
        .decide = null,
        .tokenize = null,
        .token_bytes = null,
        .chat_template = null,
        .render = null,
        .admission = null,
        .context_for = cContextFor,
    };
}

/// Primary Quicksilver engine ABI symbol (`qsrv` looks up `qs_engine_v1` first).
pub export const qs_engine_v1: qe.Engine = makeEngineTable();
/// `mlx-serve` engine ABI alias (bit-for-bit identical dispatch table).
pub export const mlx_serve_engine_v1: qe.Engine = makeEngineTable();

comptime {
    if (!kit.zero_mlx_only) {
        @compileError("qs_engine_v1.zig must be compiled with zero_mlx_only=true and -Dquicksilver=true");
    }
    // Reference log to prevent unused warning while keeping kit.log usable.
    _ = log;
}

test "suppress mask: reservedOutputIds, padding rows, and host logit masking match mlx-serve" {
    const testing = std.testing;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|im_end|>" },
        .{ .id = 11, .content = "<|im_start|>" },
        .{ .id = 12, .content = "<|fim_hole|>" },
        .{ .id = 13, .content = "<|constrain|>" },
        .{ .id = 14, .content = "<|image_pad|>" },
    };
    const tpl = "<|im_start|>user\n<|image_pad|><|im_end|>";
    const eos = [_]u32{10};
    const placeholders = [_]u32{ 14, 0, 0 };
    const ids = try reservedOutputIds(testing.allocator, &flagged, tpl, &eos, &placeholders);
    defer testing.allocator.free(ids);
    try testing.expectEqual(@as(usize, 2), ids.len);
    try testing.expect(std.mem.indexOfScalar(u32, ids, 12) != null); // <|fim_hole|>
    try testing.expect(std.mem.indexOfScalar(u32, ids, 14) != null); // media placeholder

    var mask: [20]bool = undefined;
    fillSuppressMask(&mask, ids, 17);
    try testing.expect(!mask[10]); // EOS exempt
    try testing.expect(!mask[11]); // template-emitted exempt
    try testing.expect(mask[12]); // reserved special masked
    try testing.expect(!mask[13]); // <|constrain|> output-only exempt
    try testing.expect(mask[14]); // media placeholder masked
    try testing.expect(!mask[16]); // last defined token
    try testing.expect(mask[17]); // padding row
    try testing.expect(mask[18]); // padding row
    try testing.expect(mask[19]); // padding row

    var logits: [20]f32 = @splat(0.0);
    logits[12] = 99.0; // masked special
    logits[19] = 100.0; // masked padding row
    logits[5] = 10.0; // highest valid token
    applyHostSuppressMask(&logits, &mask);
    try testing.expect(std.math.isNegativeInf(logits[12]));
    try testing.expect(std.math.isNegativeInf(logits[19]));
    try testing.expectEqual(@as(u32, 5), sampler.argmaxDeterministic(&logits));
}
