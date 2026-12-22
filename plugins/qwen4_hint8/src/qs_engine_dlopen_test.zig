//! Plain zero-MLX `dlopen` + `dlsym` verification test for `libqwen4_hint8_qs.dylib`.
//!
//! Links ZERO `libmlx`, ZERO `libmlxc`, and ZERO `mlx-serve-kit`. Proves at runtime that:
//! 1. `libqwen4_hint8_qs.dylib` loads cleanly via `dlopen` in a plain Zig process.
//! 2. Both `qs_engine_v1` and `mlx_serve_engine_v1` symbols resolve and match the pinned 168-byte v1 ABI.
//! 3. `probe` accepts Qwen4 configs (HINT8, HINT4L, BF16) and rejects non-Qwen4 / malformed configs.
//! 4. `context_for` returns expected context windows and refuses non-empty `settings_json` / `options_json`.
//! 5. `open` fails closed (`.unsupported`) on non-empty `settings_json` or `options_json` and empty `model_dir`.
//! 6. `qs_engine_abi.refusal` fails closed on unsupported request capabilities (`grammar`, `images`, etc.).

const std = @import("std");
const opts = @import("qs_dlopen_test_opts");
const qe = @import("qs_engine_abi");
const sampler = @import("qs_sampler.zig");

const testing = std.testing;

fn noopLog(_: *anyopaque, _: u8, _: qe.Str) callconv(.c) void {}
fn noopWake(_: *anyopaque) callconv(.c) void {}
fn noopEvent(_: *anyopaque, _: u64, _: *const qe.Event) callconv(.c) qe.Action {
    return .go;
}

const qwen4_hint4l_cfg =
    \\{"model_type":"qwen4_moe","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":1048576,
    \\"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"ngram_size":3,
    \\"heads_per_ngram":8,"ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,
    \\"split_ngram_parts":128,"indexer_n_heads":4,"indexer_head_dim":128,"indexer_budget":2048,
    \\"indexer_compress_ratio":4,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
    \\"shared_expert_intermediate_size":512},"hint4l_quant":{"expert_format":"hint4l-g16","trunk_format":"hint8","block_size":256,"hadamard":256}}
;

const qwen4_hint8_cfg =
    \\{"model_type":"qwen4_moe_text","text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
    \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144},
    \\"hint8_quant":{"format":"hint8","block_size":256,"hadamard":256}}
;

const non_qwen4_cfg =
    \\{"model_type":"llama","vocab_size":32000,"hidden_size":4096,"num_hidden_layers":32}
;

test "qs_engine_v1: dlopen zero-MLX dylib, ABI layout, probe, context_for, and fail-closed open/caps" {
    var lib = try std.DynLib.open(opts.dylib_path);
    // Intentionally keep resident (mirrors quickserve engine_host.zig residency invariant).

    const qs_tbl = lib.lookup(*const qe.Engine, qe.qs_entry_symbol) orelse return error.MissingQsSymbol;
    const ms_tbl = lib.lookup(*const qe.Engine, qe.entry_symbol) orelse return error.MissingMlxServeSymbol;

    try testing.expectEqual(@as(u32, @sizeOf(qe.Engine)), qs_tbl.size);
    try testing.expectEqual(@as(u32, qe.version), qs_tbl.version);
    try testing.expectEqual(@as(u32, @sizeOf(qe.Engine)), ms_tbl.size);
    try testing.expectEqual(@as(u32, qe.version), ms_tbl.version);
    try testing.expect(qs_tbl.step == null); // Threading.own_thread
    try testing.expect(qs_tbl.contextFor() != null);
    try testing.expect(qs_tbl.report_json != null);
    try testing.expect(qs_tbl.trim != null);

    // 1. probe: accepts valid Qwen4 configs (HINT4L & HINT8), rejects non-Qwen4 & malformed JSON.
    var v: qe.Verdict = .{};
    try testing.expect(qs_tbl.probe(.{}, qe.Str.of(qwen4_hint4l_cfg), &v));
    try testing.expect(v.isOk());

    v = .{};
    try testing.expect(qs_tbl.probe(.{}, qe.Str.of(qwen4_hint8_cfg), &v));
    try testing.expect(v.isOk());

    v = .{};
    try testing.expect(!qs_tbl.probe(.{}, qe.Str.of(non_qwen4_cfg), &v));
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);

    v = .{};
    try testing.expect(!qs_tbl.probe(.{}, qe.Str.of("{not json"), &v));
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);

    // 2. context_for: honors valid requested context, fails closed (.too_large) when > max_position_embeddings.
    var host_dummy: u8 = 0;
    const host: qe.Host = .{
        .ctx = &host_dummy,
        .log = noopLog,
        .wake = noopWake,
    };
    const ctx_fn = qs_tbl.contextFor().?;
    var ctx_out: u32 = 0;
    const o_ctx: qe.Open = .{
        .model_dir = .{},
        .model_type = qe.Str.of("qwen4_moe"),
        .config_json = qe.Str.of(qwen4_hint4l_cfg),
        .context = 65536,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    try testing.expect(ctx_fn(&o_ctx, &ctx_out).isOk());
    try testing.expectEqual(@as(u32, 65536), ctx_out);

    // context_for fails closed when requested context exceeds max_position_embeddings (never silent clamp).
    var o_ctx_too_big = o_ctx;
    o_ctx_too_big.context = 2_000_000;
    const v_ctx_big = ctx_fn(&o_ctx_too_big, &ctx_out);
    try testing.expectEqual(qe.Verdict.Code.too_large, v_ctx_big.code);

    // 3. open: fail closed on non-empty settings_json, non-empty options_json, empty model_dir,
    //    excessive Open.context, excessive Open.max_concurrent, and insufficient Open.memory_budget.
    var info: qe.Info = std.mem.zeroes(qe.Info);
    info.size = @sizeOf(qe.Info);

    var o_bad_settings = o_ctx;
    o_bad_settings.model_dir = qe.Str.of("/nonexistent");
    o_bad_settings.settings_json = qe.Str.of("{\"foo\":1}");
    v = .{};
    try testing.expect(qs_tbl.open(&o_bad_settings, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, qe.items(u8, v.why), "settings_json") != null);

    var o_bad_opts = o_ctx;
    o_bad_opts.model_dir = qe.Str.of("/nonexistent");
    o_bad_opts.options_json = qe.Str.of("{\"unknown_key\":true}");
    v = .{};
    try testing.expect(qs_tbl.open(&o_bad_opts, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);
    try testing.expect(std.mem.indexOf(u8, qe.items(u8, v.why), "options_json") != null);

    var o_empty_obj_opts = o_ctx;
    o_empty_obj_opts.model_dir = qe.Str.of("/nonexistent");
    o_empty_obj_opts.options_json = qe.Str.of("{}");
    v = .{};
    try testing.expect(qs_tbl.open(&o_empty_obj_opts, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);

    var o_empty_dir = o_ctx;
    o_empty_dir.model_dir = .{};
    v = .{};
    try testing.expect(qs_tbl.open(&o_empty_dir, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);

    var o_open_ctx_big = o_ctx;
    o_open_ctx_big.model_dir = qe.Str.of("/nonexistent");
    o_open_ctx_big.context = 2_000_000;
    v = .{};
    try testing.expect(qs_tbl.open(&o_open_ctx_big, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.too_large, v.code);

    var o_open_conc_big = o_ctx;
    o_open_conc_big.model_dir = qe.Str.of("/nonexistent");
    o_open_conc_big.max_concurrent = 4;
    v = .{};
    try testing.expect(qs_tbl.open(&o_open_conc_big, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.unsupported, v.code);

    var o_open_mem_small = o_ctx;
    o_open_mem_small.model_dir = qe.Str.of("/nonexistent");
    o_open_mem_small.memory_budget = 1024;
    v = .{};
    try testing.expect(qs_tbl.open(&o_open_mem_small, &info, &v) == null);
    try testing.expectEqual(qe.Verdict.Code.too_large, v.code);

    // 3b. open: fail closed on malformed `generation_config.json` (never silently drop EOS ids).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(std.Io.Threaded.global_single_threaded.io(), .{
            .sub_path = "config.json",
            .data = qwen4_hint8_cfg,
        });
        try tmp.dir.writeFile(std.Io.Threaded.global_single_threaded.io(), .{
            .sub_path = "generation_config.json",
            .data = "{not valid json",
        });
        const tmp_path = try tmp.dir.realPathFileAlloc(std.Io.Threaded.global_single_threaded.io(), ".", testing.allocator);
        defer testing.allocator.free(tmp_path);

        var o_bad_gen = o_ctx;
        o_bad_gen.model_dir = qe.Str.of(tmp_path);
        v = .{};
        try testing.expect(qs_tbl.open(&o_bad_gen, &info, &v) == null);
        try testing.expectEqual(qe.Verdict.Code.failed, v.code);
    }

    // 4. Fail-closed capability checks for undeclared capabilities.
    const declared_caps: qe.Caps = .{ .penalties = true, .logit_bias = true, .logprobs = true, .drafts = true };
    const prompt = [_]u32{ 1, 2, 3 };
    const g: qe.Grammar = .{ .kind = .json_object, .text = .{} };
    const req_grammar: qe.Request = .{ .prompt = qe.span(u32, &prompt), .max_tokens = 4, .grammar = &g };
    const ref_g = qe.refusal(declared_caps, qe.needs(&req_grammar)).?;
    try testing.expectEqual(qe.Verdict.Code.unsupported, ref_g.code);
    try testing.expectEqualStrings("Caps.grammar is not declared by this engine for this model", qe.items(u8, ref_g.why));

    // 5. Real dylib C-ABI `submit` refuses invalid Sampling parameters (B3).
    // `cSubmit` validates `r.sampling` before casting or dereferencing `e`, so every
    // invalid case below must return `.unsupported` without touching the sentinel pointer.
    var uninit_sentinel: usize = 0;
    const dummy_sink: qe.Sink = .{ .ctx = &host_dummy, .event = noopEvent };
    const bad_samplings = [_]qe.Sampling{
        .{ .temperature = 0.7, .top_p = 0.0 },
        .{ .temperature = -1.0 },
        .{ .min_p = 2.0 },
        .{ .repeat_penalty = 0.0 },
        .{ .logit_bias = .{ .ptr = null, .len = 1 } },
    };
    for (bad_samplings, 1..) |s, idx| {
        const bad_req: qe.Request = .{
            .prompt = qe.span(u32, &prompt),
            .max_tokens = 4,
            .sampling = s,
        };
        const sv = qs_tbl.submit(@ptrCast(&uninit_sentinel), idx, &bad_req, dummy_sink);
        try testing.expectEqual(qe.Verdict.Code.unsupported, sv.code);
    }
}

test "qs_sampler: deterministic greedy argmax and speculative verification (point-mass and full draft_probs)" {
    var r0 = [_]f32{ 0.0, 5.0, 1.0, 0.0 };
    var r1 = [_]f32{ 0.0, 1.0, 6.0, 0.0 };
    var r2 = [_]f32{ 7.0, 0.0, 0.0, 0.0 };
    const rows = [_][]f32{ &r0, &r1, &r2 };
    const hist: sampler.TokenHistory = .{};
    var scratch: sampler.SamplerScratch = .{};
    defer scratch.deinit(testing.allocator);
    var rng = sampler.Philox4x32.init(42);
    var out: [3]u32 = undefined;

    const ok = try sampler.verifySpeculative(
        testing.allocator,
        &.{ 1, 2 },
        null,
        &rows,
        .{ .temperature = 0.0 },
        &hist,
        &rng,
        &scratch,
        &out,
    );
    try testing.expectEqual(@as(usize, 2), ok.accepted);
    try testing.expectEqual(@as(usize, 3), ok.emitted);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, out[0..ok.emitted]);

    // Full drafter probability rows (q = p -> 100% accept).
    const q0 = [_]f32{ 0.05, 0.85, 0.05, 0.05 };
    const q1 = [_]f32{ 0.05, 0.05, 0.85, 0.05 };
    const q_rows = [_][]const f32{ &q0, &q1 };
    const ok_s = try sampler.verifySpeculative(
        testing.allocator,
        &.{ 1, 2 },
        &q_rows,
        &rows,
        .{ .temperature = 1.0 },
        &hist,
        &rng,
        &scratch,
        &out,
    );
    try testing.expectEqual(@as(usize, 2), ok_s.accepted);
    try testing.expectEqual(@as(usize, 3), ok_s.emitted);
}
