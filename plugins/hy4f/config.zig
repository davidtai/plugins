//! hy4f's claim, parse, cache layout and bill, MLX-free: Tencent Hy4-flash (`model_type` `hy_v4_flash`), text only.
//! `text_config` is read as exllamav3's `HyV4FlashConfig` reads it (`architecture/hy_v4_flash.py`, our parity oracle);
//! a variant the forward does not model is refused `unsupported` by name.
//! copied_from: CommunityServe/plugins plugins/inkling2/config.zig (`field`, `int`, `float`, `boolIs`, the
//! parse's shell and eos block, `freeParsed`, `of`); edits: Hy4's fields, layer types from `layer_types` /
//! `swa_pattern`, the latent cache layout, the bill.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

pub const model_types = [_][]const u8{"hy_v4_flash"};
pub const claims = kit.sdk.claimsByType(&model_types);

pub const max_layers = 128;
/// The streams the hyper-connections keep (`hc_mult`); the forward is written for 4.
pub const hc_streams = 4;

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    rms_norm_eps: f32,
    /// Indexed (`deepseek_sparse_attention`) layers; the rest slide.
    indexed: [max_layers]bool = @splat(false),
    /// Dense SwiGLU MLP layers (`mlp_layer_types` "dense"); the rest are MoE.
    dense_mlp: [max_layers]bool = @splat(false),
    /// Layers an Engram memory precedes (zero-based: `engram_layer_ids` are one-based).
    engram: [max_layers]bool = @splat(false),
    /// Query heads of an indexed and of a sliding layer.
    heads: u32,
    swa_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope: u32,
    qk_rope: u32,
    v_head: u32,
    /// Keys a sliding query reads, its own included (HF `sliding_window`).
    sliding_window: u32,
    theta_indexed: f32,
    theta_sliding: f32,
    // The compressed indexer.
    idx_heads: u32,
    idx_head_dim: u32,
    idx_ratio: u32,
    idx_group_topk: u32,
    // Hyper-connections.
    hc_eps: f32,
    hc_magnitude: f32,
    // MLP / MoE.
    intermediate_size: u32,
    moe_intermediate_size: u32,
    /// The routed experts' width between `routed_expert_down_proj` and `routed_expert_up_proj`.
    routed_hidden: u32,
    num_experts: u32,
    top_k: u32,
    routed_scale: f32,
    /// The routed experts' SwiGLU limit (exllamav3: `min(silu(g), L) * clamp(u, -L, L)`); 0 = none.
    swiglu_limit: f32,
    bos: i64 = -1,
    pad: u32 = 0,
    /// The Engram lookup's flattened width ((max_ngram - 1) x n_embed_per_ngram; 1536 on Hy4).
    engram_width: u32 = 0,
    /// The pack's DFly2 drafter, served where its config names one (`Options.dfly`); null = no drafter (the engine's
    /// PLD runs).
    dfly: ?Dfly = null,
    /// The options the parse took (`parseWith`); `configFor` derives a load's from them.
    opts: Options = .{},
    /// The pack's tensors the load turns into copies (`scanStored`, at a parse that reads the pack).
    stored: Stored = .{},
    /// The indexer's pooled group keys kept in the cache, one `.ssm` state per indexed layer (`model.cachedGroupKeys`);
    /// off, every forward pools them afresh.
    idx_cache: bool = false,
    /// The prompt pass's cadence, buffer reuse, router and selection depth (`Switches`).
    sw: Switches = .{},
    /// The variant `Model.sparse_sk`'s prompt kernel runs in (`sparse_sk.Occ`, `model.Model.sk_occ`; exact: the base
    /// kernel's words).
    sk_occ: SkOcc = .{},
    /// At a prompt's rows an attention layer's gate, a turboexl3_hy4f EXL3 linear, runs MLX's sigmoid and its product
    /// with o in its own finish, o_proj reading that product (`gate_fused.run`); the chain's words.
    gate_fused: bool = false,
    /// At a prompt's rows the shared expert's and the dense MLP's SwiGLU, its gate and up turboexl3_hy4f EXL3 linears,
    /// runs in up's finish, the down linear reading h (`swiglu_fused.run`); the chain's words.
    swiglu_fused: bool = false,
    /// The drafter's bf16 linears on the plugin's small-M GEMV (`src/small_gemv.zig`) in place of MLX's matmul (the sum
    /// reordered, the output MLX's bf16 class); off, MLX's.
    dfly_gemv: bool = false,
    /// At a prompt's rows an attention layer's q_b, a turboexl3_hy4f EXL3 linear, runs MLX's rope of each head's rope
    /// dims in its own finish, q in f32 (`qb_rope.run`); the chain's words.
    qb_rope_fused: bool = false,
    /// Each Engram layer's key and value projections kept bf16 as stored (one joined weight, no f32 copies) and its
    /// update at 1 ..= 6 rows in three launches (`engram/fused.zig`: the sums reordered, the elementwise steps MLX's);
    /// prompt rows widen the weight in the call and run MLX's op chain as with the option off.
    engram_gemv: bool = false,
    /// The Engram's table rows of a prompt's next chunk read into its LRU while this chunk runs (`engram_hook.Ahead`,
    /// `store.Store.readAhead`; the prompt from `CacheHooks.resume_prompt`), so a chunk's own read-ahead finds them
    /// there; the same rows, the same values. Off, each chunk reads its rows when it starts.
    engram_ahead: bool = false,
    /// (With `Model.kvb_pf`) a prompt chunk's absorb and un-absorb on kv_b take `kvb_mix`'s tile kernel where its tiling
    /// serves; `kvb_nax`'s words.
    kvb_tile: bool = false,
    /// (With `kvb_tile`; exact: the tile kernel's words) the un-absorb's tile launches in the kernel's 32-bit offset
    /// variant (`kvb_mix.Switches.tile_occ`, kernels/kvb_tile.metal's OCC 1): its staged A elements and B
    /// fragments addressed by 32-bit element offsets in place of 64-bit strides. The absorb's query launch keeps the
    /// base tile kernel.
    kvb_occ: bool = false,
    /// (With `Model.verify_idx` and `Model.pf_host`, where MLX's f32 matmuls run its NAX GEMMs; exact) a decode or
    /// verify forward's indexer logits in the score GEMM's launch with the heads' sum as its epilogue
    /// (`idx_sel.s2Logits`), then the top-k writing the clamped slots and their validity (`idx_sel.topkCv`), in place
    /// of the score matmul, `idx_sel.headSum`, the top-k, `maximum` and `greater_equal`.
    idx_s2: bool = false,
    /// (Where MLX's f32 matmuls run its NAX GEMMs; exact) a verify forward's (2 to 8 rows) indexer q projection from the
    /// stored bf16 weight (`idx_sel.qProj`, the weight kept beside its f32 copy, which the prompt's and one-row forwards
    /// still read) in place of MLX's matmul on the f32 copy.
    idx_qbf16: bool = false,
    /// (With `idx_cache`, where MLX's f32 matmuls run its NAX GEMMs; exact) where a group completes, the kept group
    /// keys' re-pool (`model.groupKeysAt`'s ops) and the concat with the kept prefix in one launch
    /// (`idx_sel.poolKeys`).
    idx_poolf: bool = false,
    /// (With `idx_cache`; exact) the kept group keys as a buffer in the cache's state, the re-pooled groups written into
    /// it in place (MLX's slice update takes the buffer over), no prefix copy (`model.cachedGroupKeysInPlace`);
    /// `idx_s2`'s score launch reads the buffer whole.
    idx_pooli: bool = false,
    /// Each Engram layer's update at prompt rows (7 and more) on the prologue and epilogue kernels around MLX's own two
    /// matmuls (`engram/fused.zig` `prompt`: each sum MLX's in MLX's order, each elementwise step MLX's), on the joined
    /// weight under `engram_gemv`, else on the f32 copies; off, MLX's op chain.
    engram_pf: bool = false,
    /// (Exact) the first Engram layer's row scales held in RAM, read once at load (`engram/table.zig`
    /// `Tables.holdScales`), so a read of one of its rows is one pread (the codes) instead of two; the same f32 values.
    /// The bill holds them (`engramScalesBytes`).
    engram_scales0: bool = false,
    /// Rows of the first Engram layer's table: the sum of its moduli (`engram_layer_head_vocab_sizes`), 0 where the
    /// config lists none.
    engram_rows0: u64 = 0,
    /// Each MoE layer's router fp16 as stored (transposed once, no f32 copy), its logits in MLX's kernel for the shape
    /// reading the fp16 (`router_nax.zig`); the composed router's logits bit for bit.
    router_nax: bool = false,
    /// With the fused finishes, each fused finish at a prompt's rows runs in one launch with its linear's product
    /// (turboexl3's pg2 at its Hy4 tiles, `t3.hy4f_pg2.serve` in this plugin's turboexl3: z never in device memory)
    /// where pg2 has the shape's tile and MLX runs its regular kernel, the same launches as without it elsewhere; the
    /// chain's words.
    pg2_arms: bool = false,
    /// At a prompt's rows the shared expert's down, a turboexl3_hy4f EXL3 linear, runs the add of the routed experts'
    /// up and the MLP post-norm in its finish (`norm_fused.rms`); the chain's words.
    addnorm_fused: bool = false,
    /// (With `qb_rope_fused`) at a prompt's rows q_a, a turboexl3_hy4f EXL3 linear, runs the q norm and q_b's prepare
    /// in its finish (`norm_fused.qnorm`), q_b's rope finish reading the prepared rows in pg2's launch; only where pg2
    /// takes q_b's shape; the chain's words.
    qnorm_fused: bool = false,
    /// At a prompt's rows kv_a, a turboexl3_hy4f EXL3 linear, runs the kv norm and k_pe's rope in its finish
    /// (`norm_fused.kvnorm`); the chain's words.
    kvnorm_fused: bool = false,
    /// (With `swiglu_fused`) at a prompt's rows the shared expert's SwiGLU finish writes the down linear's prepared rows
    /// (`norm_fused.downPrep`; `downPrepAt`: not layer 0's dense MLP, where pg2 on the plain rows is faster), the down
    /// (an EXL3 linear) reading them; the chain's words.
    down_prep_fused: bool = false,
    /// (With `gate_fused`) at a prompt's rows the gate's finish writes o_proj's prepared rows (`norm_fused.gatePrep`:
    /// turboexl3's linearGateMulPrep), o_proj (an EXL3 linear) reading them by `linear`'s prefill tail with pg2 and
    /// split K at its tiles (`norm_fused.prepared`); the chain's words.
    gate_prep_fused: bool = false,

    pub fn engramCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.engram[0..c.num_hidden_layers]) |e| n += @intFromBool(e);
        return n;
    }

    pub fn headsOf(c: *const Config, layer: u32) u32 {
        return if (c.indexed[layer]) c.heads else c.swa_heads;
    }
    pub fn thetaOf(c: *const Config, layer: u32) f32 {
        return if (c.indexed[layer]) c.theta_indexed else c.theta_sliding;
    }
    pub fn qkHead(c: *const Config) u32 {
        return c.qk_nope + c.qk_rope;
    }
    /// Keys up to which an indexed query reads every earlier key (`compressed_indexer_candidate_topk`).
    pub fn candidate(c: *const Config) u32 {
        return c.idx_group_topk * c.idx_ratio;
    }
    pub fn indexedCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (c.indexed[0..c.num_hidden_layers]) |f| n += @intFromBool(f);
        return n;
    }
    /// The rows a sliding layer's ring keeps: its window plus the engine's slack for a prompt chunk.
    pub fn ring(c: *const Config) u32 {
        return c.sliding_window + 2048;
    }
    /// An indexed layer's cache row: the kv_a-normed latent and the roped key (`k`), the indexer's normed token key (`v`).
    pub fn indexedK(c: *const Config) u32 {
        return c.kv_lora_rank + c.qk_rope;
    }
    pub fn indexedV(c: *const Config) u32 {
        return c.idx_head_dim;
    }
    /// A sliding layer's cache row: the latent (`k`) and the roped key (`v`); the same 576 values as an indexed
    /// layer's `k`, split so neither side is empty.
    pub fn slidingK(c: *const Config) u32 {
        return c.kv_lora_rank;
    }
    pub fn slidingV(c: *const Config) u32 {
        return c.qk_rope;
    }
};

// ── the forward's options ──

/// The prompt pass's settings (`Config.sw`). Each level gives the same values as its 0 (src/pf_test.zig).
pub const Switches = struct {
    /// (`model.promptEnd`) 0 evaluates each prompt layer's output and waits for it; 1 hands every prompt layer's output
    /// to the GPU without the host's wait (as glm53f's prompt cadence does), at the cut points 0 has.
    cadence: u8 = 0,
    /// (`src/pf_reuse.zig`) 0 leaves MLX's cache limit alone; 3 raises it, by `reuseCap`, through one run of every
    /// layer from layer 0 of a prompt forward of 2048 rows or more, so a layer takes back the buffers the layers before
    /// it freed; the run is carried across a prompt's consecutive prompt forwards and ended at its last chunk (the
    /// prompt's length from `CacheHooks.resume_prompt`; without it no run carries).
    reuse: u8 = 0,
    /// (`model.routeKit`) the MoE router on the kit's fused kernel (`moeRouterTopK`, one launch) in place of the
    /// composed f32 chain (`model.route`): the same experts in the same slot order and the same weights, bit for bit
    /// (MLX's GPU argpartition is its merge sort; src/router_kit_test.zig).
    router_kit: bool = false,
    /// (`model.selectRows` under `Model.pf_host`; 1 to `max_sel_depth`) after handing selection piece `i` to the GPU
    /// the host waits for piece `i - sel_depth`, so up to `sel_depth` pieces run while it builds the next. 1 waits on
    /// the piece before. The same kernels in the same order on one stream. The working set carries the pieces in flight
    /// (`selectionBytes`).
    sel_depth: u8 = 1,
};

/// The deepest `Switches.sel_depth`: MLX waits for a command buffer once more than 10 are in flight
/// (transforms.cpp `MAX_ACTIVE_TASKS`), and a selection piece commits up to two.
pub const max_sel_depth: u8 = 8;

/// Every option of the forward, as the parse and the load set it (`options`). `served` is what the plugin runs. The
/// default (every option off) is the composed MLX op chain that each fused path is proved against: the tests start
/// from it and turn on the options they prove. Each field's effect is documented where it lands (`Config`, `Switches`,
/// `Dfly`, `model.Model`, `engram.store.Options`).
pub const Options = struct {
    idx_cache: bool = false,
    sw: Switches = .{},
    sk_occ: SkOcc = .{},
    gate_fused: bool = false,
    swiglu_fused: bool = false,
    qb_rope_fused: bool = false,
    addnorm_fused: bool = false,
    qnorm_fused: bool = false,
    kvnorm_fused: bool = false,
    down_prep_fused: bool = false,
    gate_prep_fused: bool = false,
    pg2_arms: bool = false,
    router_nax: bool = false,
    kvb_tile: bool = false,
    kvb_occ: bool = false,
    idx_s2: bool = false,
    idx_qbf16: bool = false,
    idx_poolf: bool = false,
    idx_pooli: bool = false,
    engram_gemv: bool = false,
    engram_ahead: bool = false,
    engram_pf: bool = false,
    engram_scales0: bool = false,
    /// `engram.store.Options.adopt` (with `engram_ahead`).
    engram_adopt: bool = false,
    /// The pack's drafter, where its config names one.
    dfly: bool = false,
    dfly_gemv: bool = false,
    dfly_sparse: bool = false,
    dfly_lean: bool = false,
    dfly_kvb16: bool = false,
    dfly_rows: bool = false,
    // `model.Model`'s, set by the load.
    hc_fused: bool = false,
    hc_onepass: bool = false,
    attn_sparse: bool = false,
    sparse_sk: bool = false,
    pf_host: bool = false,
    idx_kernels: bool = false,
    verify_attn: bool = false,
    verify_idx: bool = false,
    verify_gemm: bool = false,
    kvb_mix: bool = false,
    kvb_pf: bool = false,

    /// The configuration the plugin serves.
    pub const served: Options = .{
        .idx_cache = true,
        .sw = .{ .cadence = 1, .reuse = 3, .router_kit = true, .sel_depth = 2 },
        .sk_occ = SkOcc.served,
        .gate_fused = true,
        .swiglu_fused = true,
        .qb_rope_fused = true,
        .addnorm_fused = true,
        .qnorm_fused = true,
        .kvnorm_fused = true,
        .down_prep_fused = true,
        .gate_prep_fused = true,
        .pg2_arms = true,
        .router_nax = true,
        .kvb_tile = true,
        .kvb_occ = true,
        .idx_s2 = true,
        .idx_qbf16 = true,
        .idx_poolf = true,
        .idx_pooli = true,
        .engram_gemv = true,
        .engram_ahead = true,
        .engram_pf = true,
        .engram_scales0 = true,
        .engram_adopt = true,
        .dfly = true,
        .dfly_gemv = true,
        .dfly_sparse = true,
        .dfly_lean = true,
        .dfly_kvb16 = true,
        .dfly_rows = true,
        .hc_fused = true,
        .hc_onepass = true,
        .attn_sparse = true,
        .sparse_sk = true,
        .pf_host = true,
        .idx_kernels = true,
        .verify_attn = true,
        .verify_idx = true,
        .verify_gemm = true,
        .kvb_mix = true,
        .kvb_pf = true,
    };
};

/// The options the next parse and load take: `Options.served` in the plugin; in a test binary every option off, which
/// each test changes for the paths it proves (and puts back).
pub var options: Options = if (@import("builtin").is_test) .{} else Options.served;

/// Why `o` cannot load, or null: an option that builds on another needs it.
pub fn optionsConflict(o: *const Options) ?[]const u8 {
    if (o.qnorm_fused and !o.qb_rope_fused) return "hy4f: the fused q norm needs the fused q_b rope (q_b's rope finish keeps pg2's launch from the prepared rows)";
    if (o.down_prep_fused and !o.swiglu_fused) return "hy4f: the fused down prepare needs the fused SwiGLU (the SwiGLU finish writes the down linear's prepared rows)";
    if (o.gate_prep_fused and !o.gate_fused) return "hy4f: the fused o_proj prepare needs the fused gate (the gate's finish writes o_proj's prepared rows)";
    if (o.kvb_tile and !o.kvb_pf) return "hy4f: kv_b's tile kernel needs kv_b's prompt-chunk kernels";
    if (o.kvb_occ and !o.kvb_tile) return "hy4f: kv_b's 32-bit offset tile variant needs kv_b's tile kernel";
    if (o.sw.sel_depth < 1 or o.sw.sel_depth > max_sel_depth) return "hy4f: the selection depth is outside 1 to 8";
    if (o.sw.cadence > 1 or (o.sw.reuse != 0 and o.sw.reuse != 3)) return "hy4f: a prompt pass level outside its range";
    return null;
}

/// `o`'s parse-level options into `c` (not the kept group keys, which shape the cache layout, nor the drafter's, which
/// its parse reads).
pub fn applyOptions(c: *Config, o: Options) void {
    c.sw = o.sw;
    c.gate_fused = o.gate_fused;
    c.swiglu_fused = o.swiglu_fused;
    c.dfly_gemv = o.dfly_gemv;
    c.qb_rope_fused = o.qb_rope_fused;
    c.engram_gemv = o.engram_gemv;
    c.engram_ahead = o.engram_ahead;
    c.engram_pf = o.engram_pf;
    c.engram_scales0 = o.engram_scales0;
    c.router_nax = o.router_nax;
    c.pg2_arms = o.pg2_arms;
    c.addnorm_fused = o.addnorm_fused;
    c.qnorm_fused = o.qnorm_fused;
    c.kvnorm_fused = o.kvnorm_fused;
    c.down_prep_fused = o.down_prep_fused;
    c.gate_prep_fused = o.gate_prep_fused;
    c.sk_occ = o.sk_occ;
    c.kvb_tile = o.kvb_tile;
    c.kvb_occ = o.kvb_occ;
    c.idx_s2 = o.idx_s2;
    c.idx_qbf16 = o.idx_qbf16;
    c.idx_poolf = o.idx_poolf;
    c.idx_pooli = o.idx_pooli;
}

/// The stream a load runs on.
pub const StreamKind = enum { gpu, cpu };

/// The options a load on a `kind` stream runs: `o` on the GPU. Off it every fused path declines to the composed MLX
/// ops, since each launches Metal kernels; the kept group keys (which shape the cache layout the parse declared, and
/// run on MLX's ops) and the drafter stay.
pub fn effective(o: Options, kind: StreamKind) Options {
    return switch (kind) {
        .gpu => o,
        .cpu => .{ .idx_cache = o.idx_cache, .dfly = o.dfly },
    };
}

/// `c` as a load on a `kind` stream runs it: its options `effective` for the stream. The load builds from it and the
/// bill (`residentFor`) counts it, so the two agree.
pub fn configFor(c: Config, kind: StreamKind) Config {
    const e = effective(c.opts, kind);
    var r = c;
    applyOptions(&r, e);
    if (r.dfly) |*d| {
        d.sparse = e.dfly_sparse;
        d.lean = e.dfly_lean;
        d.kvb16 = e.dfly_kvb16;
        d.rows = e.dfly_rows;
    }
    r.opts = e;
    return r;
}

/// The resident bytes of a load of `c` on a `kind` stream: the engine's shard bytes less their headers and the tensors
/// the load never keeps or frees for its own copies, the copies the load makes (`derivedHeld`), the drafter's
/// (`dflyHeld`), the Engram's LRU (`lru` where the pack has Engram layers) and the first Engram layer's row scales where
/// they are held (both in host RAM).
pub fn residentFor(c: *const Config, kind: StreamKind, shards: u64, lru: u64) u64 {
    const r = configFor(c.*, kind);
    const s = if (r.stored.read) r.stored else publishedStored(&r);
    const k = derivedHeld(&r, &s);
    const d = dflyHeld(&r, &s);
    const engram_lru: u64 = if (r.engramCount() > 0) lru else 0;
    return (shards + k.plus + d.plus + engram_lru + engramScalesBytes(&r)) -| (k.minus + d.minus + s.headers + s.dropped);
}

/// The cache rows' bytes per value: f32.
pub const kv_elem: u64 = 4;

// ── the DFly2 drafter ──

pub const max_dfly_layers = 8;
pub const dfly_file = "dfly.safetensors";
/// Drafts a round proposes: the verify is the bonus token and these (vLLM's `num_speculative_tokens`).
pub const dfly_drafts = 5;
/// The draft block's rows and the verify's width: the bonus token, then `dfly_drafts` mask tokens.
pub const dfly_block = dfly_drafts + 1;

/// The drafter as vLLM's `HYV4FlashDFlySpeculatorConfig` derives it (`hy_v4/dfly_config.py` `_derive_dfly_config`):
/// `layers` plain (non-HC) MLA layers of the target's indexed geometry with a dense SwiGLU MLP, each attending to target
/// layer `kv_layers[i]`'s latent cache at target layer `index_layers[i]`'s selection for the source row.
pub const Dfly = struct {
    layers: u32,
    mask_id: u32,
    kv_layers: [max_dfly_layers]u32 = @splat(0),
    index_layers: [max_dfly_layers]u32 = @splat(0),
    /// The dense MLP's width (the header's `mlp.gate_proj` rows, or `dfly_intermediate_size`).
    mlp: u32,
    /// `hidden_correction`'s width (`dfly_hidden_correction_intermediate_size`, default the hidden size).
    hc_inter: u32,
    /// `dfly.safetensors`' bytes (0 for a fixture whose drafter rides its shards).
    file_bytes: u64 = 0,
    /// Drafts a round verifies (1 ..= `dfly_drafts`): the first ones of the correction chain; the block's forward is the
    /// checkpoint's 6 rows whatever it is. The verify is these and the bonus token.
    drafts: u32 = dfly_drafts,
    /// Each draft layer's attention reads only the source row's selected history rows (at most `candidate()`) and the
    /// block's own, never every history key under a mask.
    sparse: bool = false,
    /// (Exact) the drafter's fewest launches: the projections that read one input fused into one matmul each (q_a |
    /// kv_a | linear_gate; mlp gate | up; hidden_correction gate | up), kv_b's halves widened to f32 once at the load,
    /// the input cast to bf16 once. The load keeps the fused copies and the f32 halves in place of the parts they come
    /// from: the same resident bytes as off (`dflyHeld`).
    lean: bool = false,
    /// (Exact) the drafter's kv_b matmuls on its halves as stored (bf16) in MLX's NAX GEMM with the weight tiles
    /// widened in registers (`kvb_mix.matmulBf16`, where MLX's f32 matmuls run that GEMM: TF32 on), in place of the f32
    /// copies; with `lean` the load keeps the bf16 halves and not the f32 ones (`dflyHeld`). Elsewhere the
    /// forward widens them a call, as without `lean`.
    kvb16: bool = false,
    /// (Exact) each draft layer's selected history rows in one launch (`src/dfly_rows.zig`) in place of MLX's
    /// ArgPartition (its full merge sort); the same words.
    rows: bool = false,
    /// `dfly.safetensors`' tensors as stored, from its header (`checkDflyHeader`).
    stored: DflyStored = .{},
};

/// A `dfly_*` key at the config's root (the pack's) or in `text_config`.
fn dflyField(root: Obj, t: Obj, k: []const u8) ?std.json.Value {
    return field(root, k) orelse field(t, k);
}

fn layerList(v: ?std.json.Value, n: u32, out: *[max_dfly_layers]u32) bool {
    const x = v orelse return false;
    switch (x) {
        .integer => {
            const i = int(x) orelse return false;
            for (out[0..n]) |*o| o.* = i;
        },
        .array => |a| {
            if (a.items.len != n) return false;
            for (a.items, out[0..n]) |item, *o| o.* = int(item) orelse return false;
        },
        else => return false,
    }
    return true;
}

const DflyParse = union(enum) { ok: Dfly, refused: abi.Verdict };

/// The drafter's facts from `dfly_*` (vLLM's checks: `_derive_dfly_config`, `adapt_draft_model_config`, and the Flash
/// policy `hy_v4_flash/dfly_config.py`: every target layer indexed, one distinct KV layer each). A pack's
/// `dfly.safetensors` header is checked against them (`checkDflyHeader`).
fn parseDfly(root: Obj, t: Obj, c: *const Config, dir: *const abi.PackDir, o: *const Options) DflyParse {
    const R = struct {
        fn no(comptime why: []const u8) DflyParse {
            return .{ .refused = unsupported("the drafter: " ++ why) };
        }
    };
    const n = int(dflyField(root, t, "dfly_num_hidden_layers")) orelse return R.no("config.json has no dfly_num_hidden_layers");
    if (n == 0 or n > max_dfly_layers) return R.no("dfly_num_hidden_layers out of range");
    var d: Dfly = .{
        .layers = n,
        .mask_id = int(dflyField(root, t, "dfly_mask_token_id")) orelse return R.no("no dfly_mask_token_id"),
        .mlp = 0,
        .hc_inter = c.hidden_size,
        .sparse = o.dfly_sparse,
        .lean = o.dfly_lean,
        .kvb16 = o.dfly_kvb16,
        .rows = o.dfly_rows,
    };
    if (d.mask_id >= c.vocab_size) return R.no("dfly_mask_token_id is outside the vocabulary");
    if ((int(dflyField(root, t, "dfly_target_index_topk")) orelse return R.no("no dfly_target_index_topk")) != c.candidate())
        return R.no("a dfly_target_index_topk other than the target's selection (group_topk x compress_ratio)");
    if (dflyField(root, t, "dfly_context_local_window")) |w| if ((int(w) orelse return R.no("dfly_context_local_window")) != 0)
        return R.no("a dfly_context_local_window (not modelled)");
    if (dflyField(root, t, "dfly_mtp_fusion")) |v| if (v != .string or !std.mem.eql(u8, v.string, "slot0")) return R.no("a dfly_mtp_fusion other than slot0");
    if (dflyField(root, t, "dfly_mlp_type")) |v| if (v != .string or !std.mem.eql(u8, v.string, "dense")) return R.no("a dfly_mlp_type other than dense");
    inline for (.{ .{ "dfly_enable_hidden_correction", true }, .{ "dfly_enable_ihc", false }, .{ "dfly_attn_causal", true }, .{ "dfly_attn_post_proj_norm", true } }) |b| {
        if (dflyField(root, t, b[0])) |v| if (v != .bool or v.bool != b[1]) return R.no("a " ++ b[0] ++ " the drafter does not model");
    }
    if (dflyField(root, t, "dfly_hidden_correction_intermediate_size")) |v| d.hc_inter = int(v) orelse return R.no("dfly_hidden_correction_intermediate_size");
    if (dflyField(root, t, "dfly_intermediate_size")) |v| d.mlp = int(v) orelse return R.no("dfly_intermediate_size");
    if (!layerList(dflyField(root, t, "dfly_target_kv_layers"), n, &d.kv_layers)) return R.no("dfly_target_kv_layers needs one target layer per draft layer");
    if (!layerList(dflyField(root, t, "dfly_target_index_layer"), n, &d.index_layers)) return R.no("dfly_target_index_layer needs one target layer per draft layer");
    for (d.kv_layers[0..n], d.index_layers[0..n], 0..) |kl, il, i| {
        if (kl < 1 or kl >= c.num_hidden_layers or il < 1 or il >= c.num_hidden_layers) return R.no("a dfly target layer out of range");
        if (!c.indexed[kl] or !c.indexed[il]) return R.no("a dfly target layer that slides (Flash requires indexed layers)");
        for (d.kv_layers[0..i]) |prev| if (prev == kl) return R.no("dfly_target_kv_layers are not distinct");
    }
    if (dir.has(dfly_file)) {
        d.file_bytes = dir.fileBytes(dfly_file);
        const buf = gpa.alloc(u8, 1 << 20) catch return .{ .refused = abi.Verdict.refuse(.failed, "hy4f: out of memory") };
        defer gpa.free(buf);
        var len: usize = 0;
        const v = dir.safetensors_header(dir.ctx, abi.Str.of(dfly_file), buf.ptr, buf.len, &len);
        if (!v.isOk()) return R.no("dfly.safetensors' header does not read");
        if (checkDflyHeader(c, &d, buf[0..len])) |why| {
            kit.log.err("hy4f: the drafter: dfly.safetensors: {s}\n", .{why});
            return R.no("dfly.safetensors does not hold the drafter the config names");
        }
    } else if (d.mlp == 0) return R.no("the pack has no dfly.safetensors");
    return .{ .ok = d };
}

/// One drafter tensor: its name after `model.dfly_layers.` and its shape (`[out, in]` as stored).
pub const DflyTensor = struct { name: []const u8, shape: [2]u64, rank: u8 = 2 };

/// Every tensor the drafter reads, as `dfly.safetensors` names them; `confidence_head.*` is the only other (vLLM ignores
/// it: `dfly.py` `_ignored_prefixes`). The caller frees the names (`a`).
pub fn dflyTensors(a: std.mem.Allocator, c: *const Config, d: *const Dfly) ![]DflyTensor {
    const h: u64 = c.hidden_size;
    const nh: u64 = c.heads;
    const ql: u64 = c.q_lora_rank;
    const lat: u64 = c.kv_lora_rank;
    const qk: u64 = c.qkHead();
    var out: std.ArrayList(DflyTensor) = .empty;
    const V = struct {
        fn one(x: u64) DflyTensor {
            return .{ .name = "", .shape = .{ x, 0 }, .rank = 1 };
        }
        fn two(o: u64, i: u64) DflyTensor {
            return .{ .name = "", .shape = .{ o, i } };
        }
    };
    const per = [_]struct { []const u8, DflyTensor }{
        .{ "input_layernorm.weight", V.one(h) },
        .{ "post_attention_layernorm.weight", V.one(h) },
        .{ "mlp.gate_proj.weight", V.two(d.mlp, h) },
        .{ "mlp.up_proj.weight", V.two(d.mlp, h) },
        .{ "mlp.down_proj.weight", V.two(h, d.mlp) },
        .{ "self_attn.q_a_proj.weight", V.two(ql, h) },
        .{ "self_attn.q_a_layernorm.weight", V.one(ql) },
        .{ "self_attn.q_b_proj.weight", V.two(nh * qk, ql) },
        .{ "self_attn.kv_a_proj_with_mqa.weight", V.two(lat + c.qk_rope, h) },
        .{ "self_attn.kv_a_layernorm.weight", V.one(lat) },
        .{ "self_attn.kv_b_proj.weight", V.two(nh * (c.qk_nope + c.v_head), lat) },
        .{ "self_attn.linear_gate.weight", V.two(nh * c.v_head, h) },
        .{ "self_attn.o_proj.weight", V.two(h, nh * c.v_head) },
        .{ "self_attn.post_proj_norm.weight", V.one(h) },
        .{ "self_attn.learnable_sink_param", V.one(nh) },
    };
    for (0..d.layers) |l| for (per) |p| {
        var x = p[1];
        x.name = try std.fmt.allocPrint(a, "{d}.{s}", .{ l, p[0] });
        try out.append(a, x);
    };
    const glob = [_]struct { []const u8, DflyTensor }{
        .{ "mtp_fusion.enorm.weight", V.one(h) },
        .{ "mtp_fusion.hnorm.weight", V.one(h) },
        .{ "mtp_fusion.eh_proj.weight", V.two(h, 2 * h) },
        .{ "mtp_fusion.gate", V.one(h) },
        .{ "hidden_correction.hidden_norm.weight", V.one(h) },
        .{ "hidden_correction.embed_norm.weight", V.one(h) },
        .{ "hidden_correction.gate_proj.weight", V.two(d.hc_inter, 2 * h) },
        .{ "hidden_correction.up_proj.weight", V.two(d.hc_inter, 2 * h) },
        .{ "hidden_correction.down_proj.weight", V.two(h, d.hc_inter) },
        .{ "final_norm.weight", V.one(h) },
    };
    for (glob) |p| {
        var x = p[1];
        x.name = try a.dupe(u8, p[0]);
        try out.append(a, x);
    }
    return out.toOwnedSlice(a);
}

pub const dfly_prefix = "model.dfly_layers.";

/// `dfly.safetensors`' header against the drafter the config names: the MLP's width from layer 0's `gate_proj` (it
/// must agree with `dfly_intermediate_size` when that is set), then every tensor `dflyTensors` lists present with its
/// shape in bf16/f16/f32, and nothing else but `confidence_head.*`. Null when it holds; else why not.
pub fn checkDflyHeader(c: *const Config, d: *Dfly, json: []const u8) ?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return "the header is not JSON";
    if (doc != .object) return "the header is not an object";
    const hdr = doc.object;
    const g0 = field(hdr, dfly_prefix ++ "0.mlp.gate_proj.weight") orelse return "no layer 0 mlp.gate_proj";
    if (g0 != .object) return "layer 0 mlp.gate_proj";
    const sh0 = field(g0.object, "shape") orelse return "layer 0 mlp.gate_proj has no shape";
    if (sh0 != .array or sh0.array.items.len != 2) return "layer 0 mlp.gate_proj is not a matrix";
    const width = int(sh0.array.items[0]) orelse return "layer 0 mlp.gate_proj";
    if (d.mlp != 0 and d.mlp != width) return "dfly_intermediate_size disagrees with the weights";
    d.mlp = width;
    const want = dflyTensors(a, c, d) catch return "out of memory";
    var seen: usize = 0;
    var it = hdr.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (std.mem.eql(u8, k, "__metadata__")) continue;
        if (!std.mem.startsWith(u8, k, dfly_prefix)) return "a tensor outside model.dfly_layers.";
        const local = k[dfly_prefix.len..];
        if (std.mem.startsWith(u8, local, "confidence_head.")) continue;
        const w = for (want) |x| {
            if (std.mem.eql(u8, x.name, local)) break x;
        } else return "a tensor the drafter does not read (or a layer past dfly_num_hidden_layers)";
        if (e.value_ptr.* != .object) return "a tensor entry is not an object";
        const dt = field(e.value_ptr.object, "dtype") orelse return "a tensor has no dtype";
        if (dt != .string or !(std.mem.eql(u8, dt.string, "BF16") or std.mem.eql(u8, dt.string, "F16") or std.mem.eql(u8, dt.string, "F32"))) return "a tensor is not bf16, f16 or f32";
        const sh = field(e.value_ptr.object, "shape") orelse return "a tensor has no shape";
        if (sh != .array or sh.array.items.len != w.rank) return "a tensor's rank differs";
        for (sh.array.items, 0..) |dim, i| if ((int(dim) orelse return "a tensor's shape") != w.shape[i]) return "a tensor's shape differs";
        _ = classifyDfly(&d.stored, local, tensorOf(e.value_ptr.*) orelse return "a tensor has no data offsets");
        seen += 1;
    }
    if (seen != want.len) return "a tensor the drafter reads is missing";
    return null;
}

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "hy4f: " ++ why);
}

const Obj = std.json.ObjectMap;

fn field(o: Obj, k: []const u8) ?std.json.Value {
    const v = o.get(k) orelse return null;
    return if (v == .null) null else v;
}

fn int(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn float(v: ?std.json.Value) ?f32 {
    const x = v orelse return null;
    const f: f64 = switch (x) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return null,
    };
    return if (std.math.isFinite(f)) @floatCast(f) else null;
}

/// A boolean key the forward fixes: absent keeps it, another value is refused.
fn boolIs(o: Obj, k: []const u8, want: bool) bool {
    const v = field(o, k) orelse return true;
    return v == .bool and v.bool == want;
}

/// A string key the forward fixes: absent keeps it, another value is refused.
fn strIs(o: Obj, k: []const u8, want: []const u8) bool {
    const v = field(o, k) orelse return true;
    return v == .string and std.mem.eql(u8, v.string, want);
}

/// `rope_parameters[t].rope_theta` (default type only), else `dflt`; null for another rope type.
fn theta(t: Obj, layer_type: []const u8, dflt: f32) ?f32 {
    const rp = field(t, "rope_parameters") orelse return dflt;
    if (rp != .object) return null;
    const d = field(rp.object, layer_type) orelse return dflt;
    if (d != .object) return null;
    if (!strIs(d.object, "rope_type", "default")) return null;
    return float(field(d.object, "rope_theta")) orelse dflt;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    return parseWith(dir, config_json, settings_json, span, stub, options, out);
}

/// `parse` with the options given (the tests set them).
pub fn parseWith(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, o: Options, out: *abi.Parsed) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch
        return abi.Verdict.refuse(.failed, "hy4f: config.json does not parse");
    if (doc != .object) return abi.Verdict.refuse(.failed, "hy4f: config.json is not an object");
    const root = doc.object;
    const mt = field(root, "model_type") orelse return unsupported("no model_type");
    if (mt != .string or !std.mem.eql(u8, mt.string, model_types[0])) return unsupported("another model_type");
    const tc = field(root, "text_config") orelse return unsupported("no text_config");
    if (tc != .object) return unsupported("text_config is not an object");
    const t = tc.object;

    var c: Config = .{
        .vocab_size = int(field(t, "vocab_size")) orelse return unsupported("vocab_size"),
        .hidden_size = int(field(t, "hidden_size")) orelse return unsupported("hidden_size"),
        .num_hidden_layers = int(field(t, "num_hidden_layers")) orelse return unsupported("num_hidden_layers"),
        .rms_norm_eps = float(field(t, "rms_norm_eps")) orelse return unsupported("rms_norm_eps"),
        .heads = int(field(t, "num_attention_heads")) orelse return unsupported("num_attention_heads"),
        .swa_heads = int(field(t, "swa_num_attention_heads")) orelse return unsupported("swa_num_attention_heads"),
        .q_lora_rank = int(field(t, "q_lora_rank")) orelse return unsupported("q_lora_rank"),
        .kv_lora_rank = int(field(t, "kv_lora_rank")) orelse return unsupported("kv_lora_rank"),
        .qk_nope = int(field(t, "qk_nope_head_dim")) orelse return unsupported("qk_nope_head_dim"),
        .qk_rope = int(field(t, "qk_rope_head_dim")) orelse return unsupported("qk_rope_head_dim"),
        .v_head = int(field(t, "v_head_dim")) orelse return unsupported("v_head_dim"),
        .sliding_window = int(field(t, "sliding_window")) orelse return unsupported("sliding_window"),
        .theta_indexed = theta(t, "deepseek_sparse_attention", 1e7) orelse return unsupported("a rope type other than default"),
        .theta_sliding = theta(t, "sliding_attention", 1e4) orelse return unsupported("a rope type other than default"),
        .idx_heads = int(field(t, "compressed_indexer_num_attention_heads")) orelse return unsupported("compressed_indexer_num_attention_heads"),
        .idx_head_dim = int(field(t, "compressed_indexer_head_dim")) orelse return unsupported("compressed_indexer_head_dim"),
        .idx_ratio = int(field(t, "compressed_indexer_compress_ratio")) orelse return unsupported("compressed_indexer_compress_ratio"),
        .idx_group_topk = int(field(t, "compressed_indexer_group_topk")) orelse return unsupported("compressed_indexer_group_topk"),
        .hc_eps = float(field(t, "hc_eps")) orelse return unsupported("hc_eps"),
        .hc_magnitude = float(field(t, "hc_magnitude")) orelse return unsupported("hc_magnitude"),
        .intermediate_size = int(field(t, "intermediate_size")) orelse return unsupported("intermediate_size"),
        .moe_intermediate_size = int(field(t, "moe_intermediate_size")) orelse return unsupported("moe_intermediate_size"),
        .routed_hidden = 0,
        .num_experts = int(field(t, "n_routed_experts")) orelse return unsupported("n_routed_experts"),
        .top_k = int(field(t, "num_experts_per_tok")) orelse return unsupported("num_experts_per_tok"),
        .routed_scale = float(field(t, "routed_scaling_factor")) orelse return unsupported("routed_scaling_factor"),
        .swiglu_limit = float(field(t, "swiglu_limit")) orelse 0,
        .pad = int(field(t, "pad_token_id")) orelse 0,
    };
    c.routed_hidden = if (field(t, "routed_expert_hidden_size")) |v| int(v) orelse return unsupported("routed_expert_hidden_size") else c.hidden_size;

    // The forward's fixed choices (exllamav3's HyV4FlashConfig asserts the same).
    inline for (.{ .{ "use_mla", true }, .{ "gated_mla", true }, .{ "learnable_sink", true }, .{ "sandwich_norm", true }, .{ "enable_ihc", true }, .{ "use_compressed_indexer", true }, .{ "compressed_indexer_skip_fine_select", true }, .{ "moe_router_use_sigmoid", true }, .{ "moe_router_enable_expert_bias", true }, .{ "norm_topk_prob", true }, .{ "attention_bias", false }, .{ "tie_word_embeddings", false } }) |b| {
        if (!boolIs(t, b[0], b[1])) return unsupported("a " ++ b[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "gating_type", "elementwise" }, .{ "hidden_act", "silu" }, .{ "compressed_indexer_key_pooling", "gated" } }) |b| {
        if (!strIs(t, b[0], b[1])) return unsupported("a " ++ b[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "n_group", 1 }, .{ "topk_group", 1 }, .{ "n_shared_experts", 1 }, .{ "hc_mult", hc_streams } }) |f| {
        if (field(t, f[0])) |v| if ((int(v) orelse return unsupported(f[0])) != f[1]) return unsupported("a " ++ f[0] ++ " the forward does not model");
    }
    inline for (.{ .{ "swa_qk_nope_head_dim", c.qk_nope }, .{ "swa_qk_rope_head_dim", c.qk_rope }, .{ "swa_v_head_dim", c.v_head } }) |f| {
        if (field(t, f[0])) |v| if ((int(v) orelse return unsupported(f[0])) != f[1]) return unsupported("a sliding head geometry other than the indexed one");
    }
    if (field(t, "compressed_indexer_candidate_topk")) |v| if ((int(v) orelse return unsupported("compressed_indexer_candidate_topk")) != c.candidate())
        return unsupported("a compressed_indexer_candidate_topk other than group_topk x compress_ratio");
    if (field(t, "qk_head_dim")) |v| if ((int(v) orelse return unsupported("qk_head_dim")) != c.qkHead()) return unsupported("qk_head_dim is not nope + rope");

    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers or c.heads == 0 or c.swa_heads == 0 or
        c.heads > 256 or c.swa_heads > 256 or c.q_lora_rank == 0 or c.kv_lora_rank == 0 or c.qk_nope == 0 or
        c.qk_rope == 0 or c.qk_rope % 2 != 0 or c.v_head == 0 or c.sliding_window == 0 or c.sliding_window > 1 << 20 or
        c.idx_heads == 0 or c.idx_head_dim < c.qk_rope or c.idx_ratio == 0 or c.idx_group_topk < 2 or
        c.intermediate_size == 0 or c.moe_intermediate_size == 0 or c.routed_hidden == 0 or c.num_experts == 0 or
        c.num_experts > 4096 or c.top_k == 0 or c.top_k > c.num_experts or !(c.routed_scale > 0) or c.swiglu_limit < 0 or
        !(c.rms_norm_eps > 0) or !(c.hc_eps >= 0) or !(c.hc_magnitude > 0) or !(c.theta_indexed > 0) or !(c.theta_sliding > 0))
        return unsupported("dimensions out of range");

    const n = c.num_hidden_layers;
    const lt = field(t, "layer_types") orelse return unsupported("no layer_types");
    if (lt != .array or lt.array.items.len < n) return unsupported("layer_types");
    for (lt.array.items[0..n], 0..) |item, i| {
        if (item != .string) return unsupported("layer_types");
        if (std.mem.eql(u8, item.string, "deepseek_sparse_attention") or std.mem.eql(u8, item.string, "indexed_attention")) {
            c.indexed[i] = true;
        } else if (!std.mem.eql(u8, item.string, "sliding_attention")) return unsupported("a layer type other than deepseek_sparse_attention and sliding_attention");
    }
    if (field(t, "swa_pattern")) |sp| {
        if (sp != .array or sp.array.items.len < n) return unsupported("swa_pattern");
        for (sp.array.items[0..n], 0..) |item, i| {
            const v = int(item) orelse return unsupported("swa_pattern");
            if ((v == 0) != c.indexed[i]) return unsupported("swa_pattern disagrees with layer_types");
        }
    }
    const mlt = field(t, "mlp_layer_types") orelse return unsupported("no mlp_layer_types");
    if (mlt != .array or mlt.array.items.len < n) return unsupported("mlp_layer_types");
    for (mlt.array.items[0..n], 0..) |item, i| {
        if (item != .string) return unsupported("mlp_layer_types");
        if (std.mem.eql(u8, item.string, "dense")) {
            c.dense_mlp[i] = true;
        } else if (!std.mem.eql(u8, item.string, "sparse")) return unsupported("an mlp layer type other than dense and sparse");
    }
    if (field(t, "engram_layer_ids")) |ev| {
        if (ev != .array) return unsupported("engram_layer_ids");
        for (ev.array.items) |item| {
            const id = int(item) orelse return unsupported("engram_layer_ids");
            if (id == 0) return unsupported("engram_layer_ids are one-based");
            if (id - 1 < n) c.engram[id - 1] = true;
        }
        const ng = int(field(t, "engram_max_ngram_size")) orelse 3;
        const per = int(field(t, "engram_n_embed_per_ngram")) orelse 768;
        if (ng < 2 or per == 0) return unsupported("engram sizes");
        c.engram_width = (ng - 1) * per;
        c.engram_rows0 = engramRows0(t, ev) orelse return unsupported("engram_layer_head_vocab_sizes");
    }

    // A prompt read at its last row asks for that row alone; the head runs on the chunk's last `head_tail_rows` rows,
    // so that row keeps its `.all_rows` bytes (`Caps.prompt_last_row`), as inkling2's head does.
    var p: abi.Parsed = .{ .caps = .{ .moe = true, .prompt_last_row = true } };
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.moe_intermediate_size,
        .num_hidden_layers = n,
        .num_attention_heads = c.heads,
        .num_key_value_heads = 1,
        .head_dim = c.qkHead(),
        .num_experts_per_tok = c.top_k,
        .moe_intermediate_size = c.moe_intermediate_size,
        .act_dtype = .bf16,
        .state_dtype = .f32,
        .model_type = abi.Str.of(model_types[0]),
    };
    if (int(field(t, "max_position_embeddings"))) |m| {
        s.max_position_embeddings = m;
        s.context_cap = m;
    }
    if (field(t, "bos_token_id")) |v| {
        const b = int(v) orelse return unsupported("bos_token_id");
        s.bos = b;
        c.bos = b;
    }
    const eos_v = field(t, "eos_token_id") orelse field(root, "eos_token_id");
    if (eos_v) |v| {
        switch (v) {
            .integer => {
                s.eos[0] = int(v) orelse return unsupported("eos_token_id");
                s.eos_count = 1;
            },
            .array => |a| for (a.items) |e| {
                if (s.eos_count == abi.max_eos) break;
                s.eos[s.eos_count] = int(e) orelse return unsupported("eos_token_id");
                s.eos_count += 1;
            },
            else => return unsupported("eos_token_id"),
        }
    }
    if (optionsConflict(&o)) |why| return abi.Verdict.named(.failed, why);
    applyOptions(&c, o);
    c.opts = o;
    if (c.engram_scales0 and c.engramCount() > 0 and c.engram_rows0 == 0) return unsupported("the first Engram layer's row scales need its table sizes (engram_layer_head_vocab_sizes)");
    // The pack's tensors the load turns into copies, for the resident bytes (discovery's stub parse reads none).
    if (!stub) c.stored = scanStored(dir) orelse blk: {
        kit.log.warn("hy4f: the shards' safetensors headers do not read: the resident bytes assume the published packs' dtypes\n", .{});
        break :blk .{};
    };
    p.cache.sliding_ring = c.ring();
    c.idx_cache = o.idx_cache;
    // The Engram's id history rides layer 0's recurrent entry (`engram_hook.history_layer`); the indexer's kept group
    // keys ride each indexed layer's (`.ssm`).
    if (c.engramCount() > 0 or c.idx_cache) p.cache.ssm_state = .{ .entries = n, .dtype = .f32 };
    if (!stub) kit.generation.apply(dir, s);
    // The drafter, where the config names one: its facts, and the engine's native rounds (`SpecFacts.native_stages`
    // arms them; block = the verify).
    if (o.dfly and dflyField(root, t, "dfly_num_hidden_layers") != null) {
        switch (parseDfly(root, t, &c, dir, &o)) {
            .ok => |d| c.dfly = d,
            .refused => |v| return v,
        }
        p.spec = .{ .native_stages = c.dfly.?.layers, .native_block = c.dfly.?.drafts + 1 };
    }

    const cfg_out = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "hy4f: out of memory");
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

/// One entry per layer, the latent form (never expanded per head): an indexed layer keeps every key as one `[576]`
/// row (latent + roped key) and the indexer's `[128]` token key; a sliding layer keeps its window (a ring) of the
/// same 576 values as latent `k` and roped `v`. The keys are roped by the forward (`nope`: the engine ropes nothing).
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], c.indexed[0..n]) |*o, ix| o.* = .{
        .kind = if (ix) .full else .sliding,
        .nope = true,
        .window = if (ix) 0 else c.sliding_window,
        .kv_heads = 1,
        .k_dim = if (ix) c.indexedK() else c.slidingK(),
        .v_dim = if (ix) c.indexedV() else c.slidingV(),
    };
    return n;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| gpa.destroy(@as(*Config, @ptrCast(@alignCast(ptr))));
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── the bill ──
//
// hy4f prices its requests (`BillFlags.prices_request`): its Bill gives byte rates and the engine owns every count
// (KV rows, ring rows, checkpoint positions, copies; mlx-serve's `admission/price.zig`). Each rate is priced for `c` as
// its load runs it (`configFor` of the load's stream kind, `load.streamKind`).

/// One indexed layer's cache bytes per token: its f32 row of the latent and the roped key (`indexedK`) and of the
/// indexer's token key (`indexedV`).
pub fn indexedRowBytes(c: *const Config) u64 {
    return @as(u64, c.indexedK() + c.indexedV()) * kv_elem;
}

/// `Bill.kv_per_token`: the bytes one token adds to the slot's KV buffers, the indexed layers' rows. The indexer's kept
/// group keys are the slot's state (`stateBytes`), not a KV row.
pub fn kvPerToken(c: *const Config) u64 {
    return c.indexedCount() * indexedRowBytes(c);
}

/// `Bill.fixed_slot_bytes`: the bytes one ring row adds over the sliding layers, each an f32 row of the latent and the
/// roped key (`slidingK`, `slidingV`). The engine counts the rings' rows.
pub fn ringRowBytes(c: *const Config) u64 {
    return (c.num_hidden_layers - c.indexedCount()) * @as(u64, c.slidingK() + c.slidingV()) * kv_elem;
}

/// The kept group keys' buffer under `Config.idx_pooli` (`model.cachedGroupKeysInPlace`): an allocation for `groups`
/// complete groups holds `groups + pooli_slack` rows rounded up to `pooli_block`.
pub const pooli_slack: u64 = 512;
pub const pooli_block: u64 = 1024;

pub fn pooliRows(groups: u64) u64 {
    return (groups + pooli_slack + pooli_block - 1) / pooli_block * pooli_block;
}

/// One indexed layer's kept group keys at position `p` (`Config.idx_cache`), f32 `[rows, idx_head_dim]`: none at or
/// below the threshold, where the forward drops them; under `idx_pooli` the buffer's rows at the groups of `p`
/// (`pooliRows`; the buffer last grew at an earlier position, so it holds at most this many rows and fewer than one
/// `pooli_block` less), else the groups alone.
pub fn groupKeysBytes(c: *const Config, p: u64) u64 {
    if (!c.idx_cache or p <= c.candidate()) return 0;
    const groups = p / c.idx_ratio;
    const rows = if (c.idx_pooli) pooliRows(groups) else groups;
    return rows * c.idx_head_dim * 4;
}

/// The Engram's id history (`engram_hook.setHistory`): f32 `[1, 3]` in layer 0's `.conv` state.
pub const engram_history_bytes: u64 = 3 * 4;

/// The drafter's source row of the slot at position `p` (`round.keepTail`, `dfly.Dfly.setTail`): its hidden f32
/// `[1, H]` and, past the threshold, each draft layer's selection bool `[1, p]`; 0 without the drafter.
pub fn dflyTailBytes(c: *const Config, p: u64) u64 {
    const d = c.dfly orelse return 0;
    if (p == 0) return 0;
    return @as(u64, c.hidden_size) * 4 + (if (p > c.candidate()) @as(u64, d.layers) * p else 0);
}

/// `Bill.ssm_checkpoint` at `Shape.context` = `p`: one copy of the slot's state at `p`: the indexed layers' kept group
/// keys, the Engram's id history and the drafter's source row. The engine counts the live copy and each checkpoint.
pub fn stateBytes(c: *const Config, p: u64) u64 {
    const history: u64 = if (c.engramCount() > 0 and p > 0) engram_history_bytes else 0;
    return c.indexedCount() * groupKeysBytes(c, p) + history + dflyTailBytes(c, p);
}

/// How the load's forward runs where a runtime fact decides it, read from the predicates the forward reads (plugin.zig
/// `serveOf`), so the bill and the forward take one decision.
pub const Serve = struct {
    /// The prompt attention kernel (`sparse_sk.available` and `sparse_sk.fits`) at an indexed and at a sliding layer.
    sk_indexed: bool = false,
    sk_sliding: bool = false,
    /// Prompt forwards of fewer rows raise no cache limit (`pf_reuse.min_rows`).
    reuse_min_rows: u64 = 2048,
};

/// hy4f's Bill at `shape` for `c` as its load runs it (`configFor` of the load's stream kind). `prefill` is the working
/// set's hook (plugin.zig's, over `workingSet`). The forward forms no score sheet (`prefill_score_width` 0); the state is
/// all in `ssm_checkpoint` (`state_per_token` 0).
pub fn billFor(c: *const Config, shape: *const abi.Shape, prefill: @FieldType(abi.Bill, "prefill_bytes")) abi.Bill {
    return .{
        .kv_per_token = kvPerToken(c),
        .fixed_slot_bytes = ringRowBytes(c),
        .ssm_checkpoint = stateBytes(c, shape.context),
        .prefill_score_width = 0,
        .prefill_bytes = prefill,
        .flags = .{ .cp_stride_on_chunk = true, .prefill_keep_cache = true, .prices_request = true },
    };
}

// ── the working set ──

/// The bytes of one attention piece's `[heads, rows, keys]` f32 scores: the forward cuts a chunk's query rows to it.
pub const attn_piece_bytes: u64 = 256 << 20;

/// Query rows of one attention piece at `keys` keys (the sink's column included), `heads` query heads.
pub fn pieceRows(heads: u64, keys: u64, budget: u64) u64 {
    return std.math.clamp(budget / @max(heads * keys * 4, 1), 1, 1 << 16);
}

/// Query rows of one gathered piece (`model.attendSparse`) at `w` slots of `d` gathered values and `heads` heads: the
/// gathered rows and about six score-sized copies within `budget`.
pub fn gatherRows(heads: u64, w: u64, d: u64, budget: u64) u64 {
    return std.math.clamp(budget / @max(w * 4 * (d + 6 * heads), 1), 1, 1 << 16);
}

/// The sparse path's query block on the sliding band and the causal prefix (`model.Model.sparse_rows`).
pub const sparse_rows: u64 = 256;

/// Forwards of more rows than this take the prompt routes (`model.nax_min_rows`); this many or fewer are a decode
/// step or a verify window.
pub const prompt_min_rows: u64 = 8;

/// The streams a forward carries across its layers: a layer's input and output `[rows, 4, H]` f32.
pub fn streamsBytes(c: *const Config, rows: u64) u64 {
    return rows * hc_streams * @as(u64, c.hidden_size) * 4 * 2;
}

/// One layer's transient outside attention and the experts, at `rows` rows: the streams `[rows, 4, H]` f32 (4
/// copies: the input, the flat stack, the update, the result), `[rows, H]` f32 arrays (12: the collapse, norms, gate,
/// outputs), the q/gate projections `[rows, heads x 256]` f32 (3), the dense MLP's `[rows, intermediate]` (3), and
/// the router's `[rows, E]` f32 (4).
pub fn layerTransient(c: *const Config, rows: u64) u64 {
    const h: u64 = c.hidden_size;
    const qw: u64 = @as(u64, @max(c.heads, c.swa_heads)) * @max(c.qkHead(), c.v_head);
    return rows * hc_streams * h * 4 * 4 + rows * h * 4 * 12 + rows * qw * 4 * 3 + rows * c.intermediate_size * 4 * 3 +
        rows * c.num_experts * 4 * 4;
}

/// One routed-experts call at `rows` rows: the latent input, `P = rows x top_k` pairs' gate, up and activation
/// `[P, moe_inter]` f32, their outputs `[P, routed_hidden]` f32, the sum.
pub fn moeCallBytes(c: *const Config, rows: u64) u64 {
    const pairs = rows * c.top_k;
    return rows * c.routed_hidden * 4 * 2 + pairs * (3 * @as(u64, c.moe_intermediate_size) + c.routed_hidden) * 4;
}

/// The head at `rows` rows: the hidden and the logits `[rows, vocab]` f32, 4 copies.
pub fn headBytes(c: *const Config, rows: u64) u64 {
    return rows * @as(u64, c.hidden_size) * 4 * 2 + rows * @as(u64, c.vocab_size) * 4 * 4;
}

/// An attention call's query side at `rows` rows: the absorbed query and the latent output `[heads, rows, kv_lora +
/// rope]` f32 (2 copies each: the pieces' outputs and their join, or the prompt kernel's output) and, without `kvb_mix`,
/// kv_b's f32 head-split weights `[heads, nope + v, kv_lora]`.
fn attnQuery(c: *const Config, heads: u64, rows: u64) u64 {
    const kvb: u64 = if (c.opts.kvb_mix) 0 else heads * (c.qk_nope + c.v_head) * @as(u64, c.kv_lora_rank) * 4;
    return heads * rows * (c.kv_lora_rank + c.qk_rope) * 4 * 4 + kvb;
}

/// The composed core's pieces (`model.attendPieces`) at `rows` queries against `keys` keys, per piece of `pieceRows`
/// rows: `[heads, p, keys]` f32, 6 copies (the scores, the masked scores, the sink's concat, the softmax, its slice, the
/// mask's broadcast), and `[p, keys]` 4 copies (the masks, i32 and bool).
fn attnPieces(heads: u64, rows: u64, keys: u64) u64 {
    const p = @min(rows, pieceRows(heads, keys, attn_piece_bytes));
    return heads * p * keys * 4 * 6 + p * keys * 4 * 4;
}

/// `model.foldedCore` (`model.attendSparse` without a selection: an indexed layer below the threshold, a sliding
/// layer's band) at `rows` queries over `keys` keys, `window` the keys a query reads at most (null: every earlier one):
/// per block of rows, the scores `[1, heads x n, L + 1]` f32 (6 copies) and the masks `[n, L]` (i32, bool and the heads'
/// broadcast).
fn foldedBytes(heads: u64, rows: u64, keys: u64, window: ?u64) u64 {
    const span = if (window) |w| sparse_rows + w else keys;
    const n = @min(rows, @min(sparse_rows, pieceRows(heads, span + 1, attn_piece_bytes)));
    const l = if (window) |w| @min(keys, w - 1 + n) else keys;
    return heads * n * (l + 1) * 4 * 6 + n * l * (4 + 1) + heads * n * l;
}

/// `model.gatherCore` over each query's `w` selected rows (`model.attendSparse`'s gathered route: decode and verify
/// rows, or a prompt where the kernel does not run) at `rows` queries, per piece of `gatherRows` rows: the rows
/// `[n, w, kv_lora + rope]` f32, the scores `[n, heads, w + 1]` f32 (6 copies) and the slots' validity.
fn gatherBytes(c: *const Config, heads: u64, rows: u64, w: u64) u64 {
    const d: u64 = c.kv_lora_rank + c.qk_rope;
    const n = @min(rows, gatherRows(heads, w, d + c.kv_lora_rank, attn_piece_bytes));
    return n * w * d * 4 + n * heads * (w + 1) * 4 * 6 + n * w;
}

/// A query's selected slots at `groups` complete groups (`idx_sel.outWidth` of `idx_sel.selK`): the top groups' tokens
/// and its own group's.
pub fn pickWidth(c: *const Config, groups: u64) u64 {
    return (@min(@as(u64, c.idx_group_topk) - 1, groups) + 1) * c.idx_ratio;
}

/// One composed selection piece's transient at `rows` queries against `keys` keys: the per-head scores
/// `[rows, idx_heads, G]` f32 (2 copies), the logits and selection `[rows, G]` (4 copies) and the token mask
/// `[rows, keys]` (2 copies). An upper bound of both composed routes' pieces (`model.selectGather`'s and, smaller,
/// `model.selectMask`'s).
pub fn indexerPiece(c: *const Config, rows: u64, keys: u64) u64 {
    const groups = keys / c.idx_ratio + 1;
    return 2 * rows * c.idx_heads * groups * 4 + 4 * rows * groups * 4 + 2 * rows * keys * 4;
}

/// The selection at `rows` queries whose keys end at `seq`, past the threshold (`model.selectRows`). Under
/// `Model.pf_host` each piece of `pieceRows` rows holds the heads' scores `[idx_heads, n, G]` f32, their sum `[n, G]` and
/// its picks `[n, W]` (the top-k's slots, their clamp and validity), with up to `Switches.sel_depth` pieces on the GPU
/// beside the one the host builds; every row's picks are kept, joined and made the kernel's slot list. Without it, one
/// composed piece at a time (`indexerPiece`).
fn selectionBytes(c: *const Config, rows: u64, seq: u64) u64 {
    const keys = seq + 1;
    const p = @min(rows, pieceRows(c.heads, keys, attn_piece_bytes));
    if (!c.opts.pf_host) return indexerPiece(c, p, keys);
    const groups = seq / c.idx_ratio;
    const w = pickWidth(c, groups);
    const piece = p * groups * 4 * (@as(u64, c.idx_heads) + 1) + p * w * (4 + 4 + 1);
    const live = @min((rows + p - 1) / p, @as(u64, @max(c.sw.sel_depth, 1)) + 1);
    return live * piece + rows * w * (4 + 1) * 2 + rows * w * 4;
}

/// The group keys' pooling at `seq` keys on an indexed layer past the threshold. A new buffer (the first forward past
/// it, the buffer outgrown, a restored state) pools every group: `idx_sel.poolFresh`'s one launch, `[G, idx_dim]` f32,
/// under `idx_poolf`, else `model.groupKeysAt`'s op chain (6 copies of the `[keys, idx_dim]` token keys, and the keys),
/// beside the buffer or keys it replaces. Without `idx_cache` every forward pools them afresh.
fn repoolBytes(c: *const Config, seq: u64) u64 {
    const hd4: u64 = @as(u64, c.idx_head_dim) * 4;
    const groups = seq / c.idx_ratio;
    const chain = 6 * seq * hd4 + groups * hd4;
    if (!c.idx_cache) return chain;
    const fresh = if (c.idx_poolf) groups * hd4 else chain;
    const old = if (c.idx_pooli) groupKeysBytes(c, seq) else groups * hd4;
    return fresh + old;
}

/// An indexed layer's attention at `rows` queries whose keys end at `seq`, on the route the load's options and `sv`
/// pick (`model.attention`): the query side, then below the threshold the core over every key, past it the selection,
/// the group keys' pooling and the core over the selected rows (at a prompt where the kernel runs, its output alone, in
/// the query side; else the gathered pieces; the composed pieces without `attn_sparse`).
fn indexedSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    const heads: u64 = c.heads;
    const keys = seq + 1;
    const sk = rows > prompt_min_rows and sv.sk_indexed;
    const q = attnQuery(c, heads, rows);
    if (seq <= c.candidate()) {
        if (!c.opts.attn_sparse) return q + attnPieces(heads, rows, keys);
        return q + (if (sk) 0 else foldedBytes(heads, rows, seq, null));
    }
    const ix = selectionBytes(c, rows, seq) + repoolBytes(c, seq);
    if (!c.opts.attn_sparse) return q + ix + attnPieces(heads, rows, keys);
    const core = if (sk) 0 else gatherBytes(c, heads, rows, pickWidth(c, seq / c.idx_ratio));
    return q + ix + core;
}

/// A sliding layer's attention at `rows` queries whose keys end at `seq` (`model.attention`): the query side, the ring
/// view's latent and roped key joined into one key row `[view, kv_lora + rope]` f32, and the core over the band (at a
/// prompt where the kernel runs, its output alone, in the query side; else the folded blocks; the composed pieces
/// without `attn_sparse`).
fn slidingSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    const heads: u64 = c.swa_heads;
    const w: u64 = c.sliding_window;
    const view = @min(seq, w - 1 + rows);
    const q = attnQuery(c, heads, rows) + view * (c.kv_lora_rank + c.qk_rope) * 4;
    if (!c.opts.attn_sparse) return q + attnPieces(heads, rows, view + 1);
    return q + (if (rows > prompt_min_rows and sv.sk_sliding) 0 else foldedBytes(heads, rows, view, w));
}

/// An Engram layer's update at `rows` rows (`engram/layer.zig` `applyRows`, `engram/fused.zig` `prompt`): under
/// `engram_gemv` the joined weight's projections widened to f32 in the call (without it the f32 copies are resident),
/// the embedding `[rows, E]` f32 (2 copies) and `[rows, 4, H]` f32 arrays (8: the streams' f32 view, the key, the query
/// and its norm, their product, the delta, the output and its cast). 0 without an Engram.
fn engramSet(c: *const Config, rows: u64) u64 {
    if (c.engramCount() == 0) return 0;
    const h: u64 = c.hidden_size;
    const e: u64 = c.engram_width;
    const widened: u64 = if (c.engram_gemv) (hc_streams + 1) * h * e * 4 else 0;
    return widened + rows * (e * 2 + hc_streams * h * 8) * 4;
}

/// One layer's working set at `rows` rows whose keys end at `seq`: its transients outside attention and the experts
/// (`layerTransient`), the wider of an indexed and a sliding layer's attention, one routed call and an Engram layer's
/// update.
fn layerSet(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    return layerTransient(c, rows) + @max(indexedSet(c, sv, rows, seq), slidingSet(c, sv, rows, seq)) + moeCallBytes(c, rows) + engramSet(c, rows);
}

/// One forward of `rows` rows whose keys end at `seq`: the streams it carries, one layer's working set and the head on
/// its last rows (`head_tail_rows` of a prompt chunk; every row of a decode step or a verify window).
pub fn forwardBytes(c: *const Config, sv: Serve, rows: u64, seq: u64) u64 {
    return streamsBytes(c, rows) + layerSet(c, sv, rows, seq) + headBytes(c, @min(rows, head_tail_rows));
}

/// One draft round's transient after `seq` context tokens (0 without the drafter), every draft layer's terms live at
/// once (the draft is one graph): each layer's attention over the history (`dfly.attention`: under `Dfly.sparse` the
/// source row's at most `candidate()` selected rows gathered and joined to the block's, their positions sorted out of
/// the selection, and `model.foldedCore`'s scores; else every history row joined to the block's, `model.attendPieces`'
/// scores and the history mask) and the block's own rows; then the verify forward of `dfly_block` rows and the heads of
/// the drafts.
pub fn dflyRoundBytes(c: *const Config, sv: Serve, seq: u64) u64 {
    const d = c.dfly orelse return 0;
    const b: u64 = dfly_block;
    const row: u64 = (c.kv_lora_rank + c.qk_rope) * 4;
    const heads: u64 = c.heads;
    const own = b * (@as(u64, d.mlp) * 3 + heads * (c.qkHead() + c.v_head) * 2 + c.hidden_size * 8) * 4;
    const per = if (d.sparse and seq > c.candidate()) sparse: {
        const w = @min(@as(u64, c.candidate()), seq);
        const keys = w + b;
        // MLX's argpartition over the selection (`dfly.sortedRows`; `Dfly.rows` compacts it in one launch)
        const sort: u64 = if (d.rows) 0 else seq * 4 * 3;
        break :sparse w * row + keys * row + sort + w * 5 + heads * b * (keys + 1) * 4 * 6 + b * keys * 2;
    } else dense: {
        const keys = seq + b;
        break :dense keys * row + heads * b * keys * 4 * 6 + b * keys * 4;
    };
    return d.layers * (per + own) + forwardBytes(c, sv, b, seq + b) + headBytes(c, b + dfly_drafts);
}

/// Layer 0's dense MLP set that no MoE layer reuses (`reuseCap`'s addend): the gate, up and activation
/// `[rows, intermediate]` f32; 0 without a dense layer.
pub fn denseSet(c: *const Config, rows: u64) u64 {
    for (c.dense_mlp[0..c.num_hidden_layers]) |d| {
        if (d) return rows * c.intermediate_size * 4 * 3;
    }
    return 0;
}

/// `Switches.reuse` 3's raise of MLX's cache limit for a prompt forward of `rows` rows from `pos` (`pf_reuse.begin`):
/// what MLX's cache may hold above its base limit through the run, so the working set counts it (`workingSet`). Its
/// value is the limit the run was tuned at, kept as it is: the composed op chain's one-layer bound at these rows and keys
/// (`attnPieces`, the query side with kv_b's f32 weights, two copies of the cache view, the selection and the group
/// keys' op chain), one routed call and layer 0's dense MLP set (`denseSet`); not a count of a served forward.
pub fn reuseCap(c: *const Config, rows: u64, pos: u64) u64 {
    const Cap = struct {
        fn core(cc: *const Config, heads: u64, r: u64, keys: u64) u64 {
            const lat: u64 = cc.kv_lora_rank;
            return attnPieces(heads, r, keys) + heads * r * (lat + cc.qk_rope) * 4 * 4 + heads * (cc.qk_nope + cc.v_head) * lat * 4 +
                2 * keys * (lat + cc.qk_rope + cc.idx_head_dim) * 4;
        }
    };
    const seq = pos + rows;
    const ix_keys = seq + 1;
    var ix = Cap.core(c, c.heads, rows, ix_keys);
    if (seq > c.candidate()) {
        const p = @min(rows, pieceRows(c.heads, ix_keys, attn_piece_bytes));
        ix += 6 * ix_keys * c.idx_head_dim * 4 + indexerPiece(c, p, ix_keys) + (@as(u64, @max(c.sw.sel_depth, 1)) - 1) * indexerPiece(c, p, ix_keys);
    }
    const sl_keys = @min(seq, c.sliding_window - 1 + rows) + 1;
    const sliding = Cap.core(c, c.swa_heads, rows, sl_keys);
    return layerTransient(c, rows) + @max(ix, sliding) + moeCallBytes(c, rows) + denseSet(c, rows);
}

/// `Bill.prefill_bytes`: the working set of one forward of `chunk` rows whose keys end at `seq`, with no KV, ring,
/// state, floor or margin (those are the engine's counts of the Bill's rates): `forwardBytes`; at a decode step or a
/// verify window the draft round where it is wider (`dflyRoundBytes`); at a prompt forward the cache limit it raises
/// (`reuseCap`, where `pf_reuse.begin` raises it).
pub fn workingSet(c: *const Config, sv: Serve, seq: u64, chunk: u64) u64 {
    const rows = @max(@min(seq, chunk), 1);
    const fwd = forwardBytes(c, sv, rows, seq);
    if (rows <= prompt_min_rows) return @max(fwd, dflyRoundBytes(c, sv, seq));
    const raise = if (c.sw.reuse == 3 and rows >= sv.reuse_min_rows) reuseCap(c, rows, seq - rows) else 0;
    return fwd + raise;
}

/// The layout `Model.sparse_sk`'s prompt kernel is compiled in (src/kernels/sparse_sk.metal's UNROLL and OFF32
/// templates): how the compiler is asked to lay out the kernel's work, never what it computes. `.{}` is the base
/// kernel (the QK k-loop 4 deep, 64-bit row pointers), the words the served layout is proved against (src/sk_test.zig);
/// `served` is the plugin's.
pub const SkOcc = struct {
    /// the QK k-loop unrolled this deep (2 or 4)
    unroll: u8 = 4,
    /// the q, key and value rows as 32-bit element offsets from their buffers in place of 64-bit pointers
    off32: bool = false,

    pub const served: SkOcc = .{ .unroll = 2, .off32 = true };

    pub fn base(o: SkOcc) bool {
        return o.unroll == 4 and !o.off32;
    }

    /// The layout's name (the logs'): u<unroll>, then _off32 where set.
    pub fn name(o: SkOcc, buf: []u8) []const u8 {
        return std.fmt.bufPrint(buf, "u{d}{s}", .{ o.unroll, if (o.off32) "_off32" else "" }) catch "?";
    }
};

/// The rows a last-row prompt's head runs on (`Caps.prompt_last_row`): its chunk's last 64, past turboexl3's 32-row
/// register path, so the head's linear takes the chunk's own path (inkling2's `head_tail_rows`).
pub const head_tail_rows: u64 = 64;

// ── the resident bytes ──

/// One class of the pack's tensors as stored: their bytes and elements.
pub const Tensors = struct {
    bytes: u64 = 0,
    elems: u64 = 0,

    pub fn add(t: *Tensors, x: Tensor) void {
        t.bytes += x.bytes;
        t.elems += x.elems;
    }
};

/// One tensor of a safetensors header: its bytes, elements and dtype.
pub const Tensor = struct { bytes: u64, elems: u64, dtype: []const u8 };

/// The pack's tensors the load does more with than keep, by what it does (`load.zig`), from the shards' safetensors
/// headers (`scanStored`); without them (discovery's stub parse) the published packs' at the config's geometry
/// (`publishedStored`). The engine's map of the shards' tensors goes once the load has read it, so a tensor the load
/// keeps no reference to is not held.
pub const Stored = struct {
    /// Read from the headers.
    read: bool = false,
    /// The shards' header bytes (each the 8-byte length and the JSON): in the engine's shard bytes, never held.
    headers: u64 = 0,
    /// Tensors the load never keeps: keys outside the text model and the Engram's tables (`keeps`), the Engram's token
    /// maps (read to the host), a drafter's confidence head.
    dropped: u64 = 0,
    /// The MoE routers `[E, hidden]`: an f32 `[hidden, E]` copy (`load.f32TOf`) or, under `router_nax` with every one
    /// fp16 (`router_f16`), an fp16 transpose; the stored ones freed.
    router: Tensors = .{},
    router_f16: bool = false,
    /// The indexer's query projection (an f32 copy; under `idx_qbf16` the stored one kept too) and its head-weight,
    /// token-key, key-value and key-gate projections (f32 copies; the stored ones freed).
    idx_q: Tensors = .{},
    idx_f32t: Tensors = .{},
    /// Every hyper-connection site's mix `hc_fn`: an f32 `[in, out]` copy and, under `hc_fused`, its rows f32 as well
    /// (the stored rows where they are f32).
    hc_fn: Tensors = .{},
    /// Each layer's kv_b: its per-head k and v copies as stored, beside it.
    kvb: Tensors = .{},
    /// Tensors the load reads as f32 (`load.f32Copy`): the norms, biases and sinks, the indexer's ape, the
    /// hyper-connections' base and scale; an f32 one kept, another widened and freed.
    widened: Tensors = .{},
    /// The Engram's key and value projections: under `engram_gemv` with every one bf16 (`engram_w_bf16`) one joined
    /// weight as stored, else f32 copies; and its biases, norms, scales and gamma (f32 copies). The stored ones freed.
    engram_w: Tensors = .{},
    engram_w_bf16: bool = false,
    engram_f32: Tensors = .{},
    /// A dense pack's projections where no quant plugin claims one (`load.Loader.linear`: a transposed copy as stored,
    /// beside it) and its routed experts (`load.stackExperts`: f32 `[E, out, in]` stacks beside each expert's f32 form).
    linears: Tensors = .{},
    experts: Tensors = .{},
    /// A drafter that rides the shards (a fixture's).
    dfly: DflyStored = .{},
};

/// The drafter's tensors as stored (`dfly.load`): the bytes of every tensor it reads, its kv_b (the lean load's
/// per-head copies replace it: as stored under `kvb16`, else f32; without `lean` the copies sit beside it) and the
/// tensors it reads as f32 (norms, sinks, the fusion gate).
pub const DflyStored = struct {
    read: bool = false,
    weights: u64 = 0,
    kvb: Tensors = .{},
    widened: Tensors = .{},
};

/// Whether the load keeps the pack's tensor `key`: the text model only, never an Engram table (the Engram reads its
/// rows from the SSD).
pub fn keeps(key: []const u8) bool {
    if (isEngramTableKey(key)) return false;
    return std.mem.startsWith(u8, key, "model.") or std.mem.startsWith(u8, key, "lm_head.");
}

/// Whether `key` is one of the Engram's table tensors, which it reads from the SSD (`engram.isTableKey`).
pub fn isEngramTableKey(key: []const u8) bool {
    return std.mem.indexOf(u8, key, ".engram_layer.multi_head_embedding.embedding.") != null;
}

/// The stored bytes the load holds beyond the shards' tensors: its copies (`plus`) and the stored tensors it frees
/// (`minus`).
pub const Held = struct { plus: u64 = 0, minus: u64 = 0 };

/// An f32 copy of `t` in place of it (`plus` its f32 bytes, `minus` the stored ones): nothing for an f32 tensor the load
/// keeps as is.
fn widen(h: *Held, t: Tensors) void {
    h.plus += t.elems * 4;
    h.minus += t.bytes;
}

/// What a load of `r` (a config as its load runs it) holds of `s` beyond the shards' tensors (`load.zig`).
pub fn derivedHeld(r: *const Config, s: *const Stored) Held {
    var h: Held = .{};
    if (r.router_nax and s.router_f16) {
        // the fp16 transpose in place of the stored fp16
    } else widen(&h, s.router);
    widen(&h, s.idx_q);
    if (r.idx_qbf16) h.minus -= s.idx_q.bytes;
    widen(&h, s.idx_f32t);
    widen(&h, s.hc_fn);
    if (r.opts.hc_fused) h.plus += s.hc_fn.elems * 4;
    h.plus += s.kvb.bytes;
    widen(&h, s.widened);
    if (!(r.engram_gemv and s.engram_w_bf16)) widen(&h, s.engram_w);
    widen(&h, s.engram_f32);
    // the e4m3 code values (`engram.layer.Engram.lut`)
    if (r.engramCount() > 0) h.plus += 256 * 4;
    h.plus += s.linears.bytes;
    widen(&h, s.experts);
    h.plus += s.experts.elems * 4;
    return h;
}

/// What the drafter holds beyond the shards' tensors (none without it): a pack's `dfly.safetensors` tensors it reads
/// (the file's map freed after its load; a drafter riding the shards adds none), its kv_b copies and its f32 forms.
pub fn dflyHeld(r: *const Config, s: *const Stored) Held {
    const d = r.dfly orelse return .{};
    const ds = if (d.stored.read) d.stored else if (s.dfly.read) s.dfly else publishedDfly(r, &d);
    var h: Held = .{ .plus = if (d.file_bytes > 0) ds.weights else 0 };
    widen(&h, ds.widened);
    if (d.lean) {
        h.plus += if (d.kvb16) ds.kvb.bytes else ds.kvb.elems * 4;
        h.minus += ds.kvb.bytes;
    } else h.plus += ds.kvb.bytes;
    return h;
}

/// `Stored` for a config parsed without its headers: the published packs' dtypes at its geometry (the routers fp16; the
/// indexer's query, head-weight and token-key projections bf16, its key-value and key-gate projections, ape and every
/// hyper-connection mix f32; kv_b fp16; the Engram's projections and biases bf16; the rest kept as stored). No header
/// or dropped bytes are known.
pub fn publishedStored(c: *const Config) Stored {
    var s: Stored = .{ .router_f16 = true, .engram_w_bf16 = true };
    const h: u64 = c.hidden_size;
    const hd: u64 = c.idx_head_dim;
    const ix: u64 = c.indexedCount();
    const T = struct {
        fn of(elems: u64, elem: u64) Tensor {
            return .{ .bytes = elems * elem, .elems = elems, .dtype = "" };
        }
    };
    var moe_layers: u64 = 0;
    for (c.dense_mlp[0..c.num_hidden_layers]) |d| moe_layers += @intFromBool(!d);
    s.router.add(T.of(moe_layers * c.num_experts * h, 2));
    s.idx_q.add(T.of(ix * c.idx_heads * hd * c.q_lora_rank, 2));
    s.idx_f32t.add(T.of(ix * (@as(u64, c.idx_heads) + hd) * h, 2));
    s.idx_f32t.add(T.of(ix * 2 * hd * hd, 4));
    s.widened.add(T.of(ix * c.idx_ratio * hd, 4));
    s.hc_fn.add(T.of(hc_streams * hc_streams * h + @as(u64, c.num_hidden_layers) * 2 * (2 * hc_streams) * hc_streams * h, 4));
    for (0..c.num_hidden_layers) |li| s.kvb.add(T.of(@as(u64, c.headsOf(@intCast(li))) * (c.qk_nope + c.v_head) * c.kv_lora_rank, 2));
    const eng: u64 = c.engramCount();
    s.engram_w.add(T.of(eng * (hc_streams + 1) * h * c.engram_width, 2));
    s.engram_f32.add(T.of(eng * (hc_streams + 1) * h, 2));
    return s;
}

/// `DflyStored` for a drafter parsed without its header: bf16 as published, `dfly.safetensors`' bytes its weights.
fn publishedDfly(c: *const Config, d: *const Dfly) DflyStored {
    const h: u64 = c.hidden_size;
    const kvb: u64 = @as(u64, d.layers) * c.heads * (c.qk_nope + c.v_head) * c.kv_lora_rank;
    const widened: u64 = @as(u64, d.layers) * (3 * h + c.q_lora_rank + c.kv_lora_rank + c.heads) + 6 * h;
    return .{ .read = true, .weights = d.file_bytes, .kvb = .{ .bytes = kvb * 2, .elems = kvb }, .widened = .{ .bytes = widened * 2, .elems = widened } };
}

/// Files the engine counts in a pack's shard bytes: those `model.safetensors.index.json` names, else
/// `model.safetensors`.
const index_file = "model.safetensors.index.json";

/// `rel` read whole (`what` the file, or its safetensors header) into `a`, its bound grown while the read is refused as
/// too large; null where it does not read.
fn readAll(a: std.mem.Allocator, dir: *const abi.PackDir, rel: []const u8, comptime what: enum { file, header }) ?[]u8 {
    var cap: usize = 8 << 20;
    while (cap <= 1 << 30) : (cap *= 4) {
        const buf = a.alloc(u8, cap) catch return null;
        var len: usize = 0;
        const f = if (what == .file) dir.read else dir.safetensors_header;
        const v = f(dir.ctx, abi.Str.of(rel), buf.ptr, buf.len, &len);
        if (v.isOk()) return buf[0..len];
        a.free(buf);
        if (v.code != .too_large) return null;
    }
    return null;
}

fn int64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

/// A header entry's bytes (`data_offsets`), elements (`shape`) and dtype; null where it is not one.
pub fn tensorOf(v: std.json.Value) ?Tensor {
    if (v != .object) return null;
    const dt = field(v.object, "dtype") orelse return null;
    const sh = field(v.object, "shape") orelse return null;
    const off = field(v.object, "data_offsets") orelse return null;
    if (dt != .string or sh != .array or off != .array or off.array.items.len != 2) return null;
    var n: u64 = 1;
    for (sh.array.items) |d| n *= int64(d) orelse return null;
    const lo = int64(off.array.items[0]) orelse return null;
    const hi = int64(off.array.items[1]) orelse return null;
    if (hi < lo) return null;
    return .{ .bytes = hi - lo, .elems = n, .dtype = dt.string };
}

fn ends(k: []const u8, suffixes: []const []const u8) bool {
    for (suffixes) |s| if (std.mem.endsWith(u8, k, s)) return true;
    return false;
}

/// The projections `load.Loader.linear` reads: a dense pack's `.weight` (a quant plugin claims a pack's own form).
const linear_suffixes = [_][]const u8{
    ".q_a_proj.weight",                  ".q_b_proj.weight",                  ".kv_a_proj_with_mqa.weight",
    ".linear_gate.weight",               ".o_proj.weight",                    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",               ".mlp.down_proj.weight",             ".routed_expert_down_proj.weight",
    ".routed_expert_up_proj.weight",     ".shared_experts.gate_proj.weight",  ".shared_experts.up_proj.weight",
    ".shared_experts.down_proj.weight",
};

/// The tensors `load.zig` reads as f32 (`f32Of`) outside the indexer and the hyper-connections.
const widened_suffixes = [_][]const u8{
    "input_layernorm.weight", "post_attention_layernorm.weight", "q_a_layernorm.weight",    "kv_a_layernorm.weight",
    "post_proj_norm.weight",  "learnable_sink_param",            "post_fc2_norm.weight",    "e_score_correction_bias",
    "combine_output_norm.weight",
};

/// The drafter's tensors `dfly.load` reads as f32 (its `f32Of`), by their names after `dfly_prefix`.
const dfly_widened_suffixes = [_][]const u8{
    "input_layernorm.weight",       "post_attention_layernorm.weight",     "q_a_layernorm.weight",                 "kv_a_layernorm.weight",
    "post_proj_norm.weight",        "learnable_sink_param",                "mtp_fusion.enorm.weight",              "mtp_fusion.hnorm.weight",
    "mtp_fusion.gate",              "hidden_correction.hidden_norm.weight", "hidden_correction.embed_norm.weight", "final_norm.weight",
};

/// The drafter's tensor `local` (its name after `dfly_prefix`) into `ds`; false for one it does not read (the confidence
/// head, which vLLM ignores too).
fn classifyDfly(ds: *DflyStored, local: []const u8, t: Tensor) bool {
    if (std.mem.startsWith(u8, local, "confidence_head.")) return false;
    ds.read = true;
    ds.weights += t.bytes;
    if (std.mem.endsWith(u8, local, ".self_attn.kv_b_proj.weight")) ds.kvb.add(t) else if (ends(local, &dfly_widened_suffixes)) ds.widened.add(t);
    return true;
}

/// The pack's tensor `k` into `s` by what the load does with it (`Stored`); a tensor in no class is kept as stored (the
/// embedding, a quant plugin's tensors).
pub fn classify(s: *Stored, k: []const u8, t: Tensor) void {
    const has = struct {
        fn in(x: []const u8, part: []const u8) bool {
            return std.mem.indexOf(u8, x, part) != null;
        }
    }.in;
    if (!keeps(k)) {
        s.dropped += t.bytes;
    } else if (std.mem.startsWith(u8, k, dfly_prefix)) {
        if (!classifyDfly(&s.dfly, k[dfly_prefix.len..], t)) s.dropped += t.bytes;
    } else if (has(k, ".engram_layer.")) {
        if (std.mem.endsWith(u8, k, ".lookup_table")) {
            s.dropped += t.bytes;
        } else if ((has(k, ".key_projs.") or has(k, ".value_proj.")) and std.mem.endsWith(u8, k, ".weight")) {
            s.engram_w.add(t);
            if (!std.mem.eql(u8, t.dtype, "BF16")) s.engram_w_bf16 = false;
        } else if (has(k, ".key_projs.") or has(k, ".value_proj.") or has(k, ".lookup_per_head_norms.") or has(k, ".norm_key.") or
            has(k, ".norm_query.") or has(k, ".unified_per_hc_scales.") or std.mem.endsWith(u8, k, ".unified_pre_gamma"))
        {
            s.engram_f32.add(t);
        }
    } else if (std.mem.endsWith(u8, k, ".mlp.gate.weight")) {
        s.router.add(t);
        if (!std.mem.eql(u8, t.dtype, "F16")) s.router_f16 = false;
    } else if (has(k, ".compressed_indexer.")) {
        if (std.mem.endsWith(u8, k, ".query_projection.weight")) {
            s.idx_q.add(t);
        } else if (ends(k, &.{ ".head_weight_projection.weight", ".token_key_projection.weight", ".key_value_projection.weight", ".key_gate_projection.weight" })) {
            s.idx_f32t.add(t);
        } else if (ends(k, &.{ ".token_key_norm.weight", ".intra_group_ape", ".key_norm.weight" })) {
            s.widened.add(t);
        }
    } else if (std.mem.endsWith(u8, k, "_fn")) {
        s.hc_fn.add(t);
    } else if (ends(k, &.{ "_base", "_scale" })) {
        s.widened.add(t);
    } else if (std.mem.endsWith(u8, k, ".self_attn.kv_b_proj.weight")) {
        s.kvb.add(t);
    } else if (has(k, ".mlp.experts.") and std.mem.endsWith(u8, k, ".weight")) {
        s.experts.add(t);
    } else if (ends(k, &linear_suffixes) or std.mem.eql(u8, k, "lm_head.weight")) {
        s.linears.add(t);
    } else if (ends(k, &widened_suffixes) or std.mem.eql(u8, k, "model.norm.weight")) {
        s.widened.add(t);
    }
}

/// `Stored` from the pack's shards' safetensors headers (the files the engine counts in its shard bytes, `index_file`);
/// null where the index or a header does not read.
pub fn scanStored(dir: *const abi.PackDir) ?Stored {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var files: std.ArrayList([]const u8) = .empty;
    if (dir.has(index_file)) {
        const text = readAll(a, dir, index_file, .file) orelse return null;
        const doc = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch return null;
        if (doc != .object) return null;
        const wm = field(doc.object, "weight_map") orelse return null;
        if (wm != .object) return null;
        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return null;
            const f = e.value_ptr.string;
            for (files.items) |have| {
                if (std.mem.eql(u8, have, f)) break;
            } else files.append(a, f) catch return null;
        }
    } else if (dir.has("model.safetensors")) {
        files.append(a, "model.safetensors") catch return null;
    } else return null;
    var s: Stored = .{ .read = true, .router_f16 = true, .engram_w_bf16 = true };
    for (files.items) |f| {
        var fa = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer fa.deinit();
        const hdr = readAll(fa.allocator(), dir, f, .header) orelse return null;
        s.headers += 8 + hdr.len;
        const doc = std.json.parseFromSliceLeaky(std.json.Value, fa.allocator(), hdr, .{}) catch return null;
        if (doc != .object) return null;
        var it = doc.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            classify(&s, e.key_ptr.*, tensorOf(e.value_ptr.*) orelse return null);
        }
    }
    return s;
}

/// What the load holds beyond the shards' bytes, `derivedHeld`'s copies alone (the tests' and the logs' view).
pub fn derivedBytes(c: *const Config) u64 {
    const s = if (c.stored.read) c.stored else publishedStored(c);
    const h = derivedHeld(c, &s);
    return h.plus -| h.minus;
}

/// The first listed Engram layer's table rows: the sum of its moduli, 0 where the config gives no sizes; null where
/// they are not whole numbers in nested arrays.
fn engramRows0(t: Obj, ids: std.json.Value) ?u64 {
    if (ids.array.items.len == 0) return 0;
    const first = ids.array.items[0];
    if (first != .integer) return null;
    const sizes = field(t, "engram_layer_head_vocab_sizes") orelse return 0;
    if (sizes != .object) return null;
    var nb: [24]u8 = undefined;
    const per = sizes.object.get(std.fmt.bufPrint(&nb, "{d}", .{first.integer}) catch return null) orelse return 0;
    if (per != .array) return null;
    var rows: u64 = 0;
    for (per.array.items) |order| {
        if (order != .array) return null;
        for (order.array.items) |m| rows += int(m) orelse return null;
    }
    return rows;
}

/// `Config.engram_scales0`'s resident bytes: the first Engram layer's f32 row scales (4 B a table row); 0 off or
/// without an Engram.
pub fn engramScalesBytes(c: *const Config) u64 {
    return if (c.engram_scales0 and c.engramCount() > 0) c.engram_rows0 * 4 else 0;
}

/// Whether the linears' rows are f32 (`Model.act`): an f32 pack's (its embedding f32); a bf16 pack's are bf16.
pub fn linearsF32(embed_f32: bool) bool {
    return embed_f32;
}

// ── tests ──

const testing = std.testing;
const fixture = kit.sdk.fixture;

fn parseJson(json: []const u8, out: *abi.Parsed) abi.Verdict {
    return parseJsonWith(json, options, out);
}

fn parseJsonWith(json: []const u8, o: Options, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    return parseWith(&dir, abi.Str.of(json), .{}, null, true, o, out);
}

/// OpensourceWTF/Hy4-flash-exl3's config.json (branch 2.25bpw) as published.
pub const pack_config = @embedFile("src/testdata/pack_config_2.25bpw.json");

const pack_indexed = [_]u32{ 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41 };

test "hy4f config: the 2.25bpw pack's geometry, 12 indexed layers, one dense layer, Engram before layers 1/11/21/31" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 42), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 3072), c.hidden_size);
    try testing.expectEqual(@as(u32, 120832), c.vocab_size);
    try testing.expectEqual(@as(f32, 1e-5), c.rms_norm_eps);
    try testing.expectEqual(@as(u32, 32), c.heads);
    try testing.expectEqual(@as(u32, 64), c.swa_heads);
    try testing.expectEqual(@as(u32, 1024), c.q_lora_rank);
    try testing.expectEqual(@as(u32, 512), c.kv_lora_rank);
    try testing.expectEqual(@as(u32, 192), c.qk_nope);
    try testing.expectEqual(@as(u32, 64), c.qk_rope);
    try testing.expectEqual(@as(u32, 256), c.v_head);
    try testing.expectEqual(@as(u32, 512), c.sliding_window);
    try testing.expectEqual(@as(f32, 1e7), c.theta_indexed);
    try testing.expectEqual(@as(f32, 1e4), c.theta_sliding);
    try testing.expectEqual(@as(u32, 16), c.idx_heads);
    try testing.expectEqual(@as(u32, 128), c.idx_head_dim);
    try testing.expectEqual(@as(u32, 4), c.idx_ratio);
    try testing.expectEqual(@as(u32, 512), c.idx_group_topk);
    try testing.expectEqual(@as(u32, 2048), c.candidate());
    try testing.expectEqual(@as(f32, 1e-6), c.hc_eps);
    try testing.expectEqual(@as(f32, 2.0), c.hc_magnitude);
    try testing.expectEqual(@as(u32, 13824), c.intermediate_size);
    try testing.expectEqual(@as(u32, 1536), c.moe_intermediate_size);
    try testing.expectEqual(@as(u32, 1536), c.routed_hidden);
    try testing.expectEqual(@as(u32, 512), c.num_experts);
    try testing.expectEqual(@as(u32, 16), c.top_k);
    try testing.expectEqual(@as(f32, 3.998), c.routed_scale);
    try testing.expectEqual(@as(f32, 10), c.swiglu_limit);
    try testing.expectEqual(@as(u32, 120002), c.pad);
    var ix: [max_layers]bool = @splat(false);
    for (pack_indexed) |l| ix[l] = true;
    try testing.expectEqualSlices(bool, ix[0..42], c.indexed[0..42]);
    try testing.expectEqual(@as(u32, 12), c.indexedCount());
    for (0..42) |l| try testing.expectEqual(l == 0, c.dense_mlp[l]);
    for (0..42) |l| try testing.expectEqual(l == 1 or l == 11 or l == 21 or l == 31, c.engram[l]);
    try testing.expectEqual(@as(u32, 120025), p.shell.eos[0]);
    try testing.expectEqual(@as(u32, 1), p.shell.eos_count);
    try testing.expectEqual(@as(i64, 120000), p.shell.bos);
    try testing.expect(p.caps.moe and p.caps.prompt_last_row and !p.caps.streamed_weights);
    // the Engram's id history: one recurrent entry per layer (layer 0's carries it); its projections in the bill
    try testing.expectEqual(@as(u32, 42), p.cache.ssm_state.entries);
    try testing.expectEqual(@as(u32, 1536), c.engram_width);
    const eg: u64 = 4 * 5 * (1536 * 3072 + 3072) * 4;
    try testing.expect(derivedBytes(c) > eg and derivedBytes(c) < eg + (2 << 30));
}

// The resident bytes against what the load holds at the 2.08 pack's shapes and stored dtypes (its safetensors headers;
// this config's geometry: the same model). The engine's map of the shards' tensors goes once the load has read it, so
// each f32T site's f32 `[in, out]` copy (`load.f32TOf`) stands in place of the stored tensor: it adds its f32 bytes and
// frees the stored ones (an f32 site adds nothing), except the indexer's query under `idx_qbf16`, whose stored bf16 the
// load keeps. kv_b's per-head copies (fp16 as stored) sit beside it. The Engram's projections and biases (bf16): f32
// copies in their place, or under `engram_gemv` one joined bf16 weight in place of the projections. Under `router_nax`
// each fp16 router's fp16 transpose takes its place; under `hc_fused` each mix also keeps its stored f32 rows.
test "hy4f config: f32t: the derived bytes are the load's copies less the stored tensors it frees, at the 2.08bpw pack's shapes and dtypes, with every option off and as served" {
    // count, stored [out, in], stored element bytes
    const Site = struct { what: []const u8, n: u64, out: u64, in: u64, elem: u64 };
    const router: Site = .{ .what = "router (fp16)", .n = 41, .out = 512, .in = 3072, .elem = 2 };
    const q: Site = .{ .what = "indexer q (bf16)", .n = 12, .out = 2048, .in = 1024, .elem = 2 };
    const rest = [_]Site{
        .{ .what = "indexer hw (bf16)", .n = 12, .out = 16, .in = 3072, .elem = 2 },
        .{ .what = "indexer tk (bf16)", .n = 12, .out = 128, .in = 3072, .elem = 2 },
        .{ .what = "indexer kv (f32)", .n = 12, .out = 128, .in = 128, .elem = 4 },
        .{ .what = "indexer kg (f32)", .n = 12, .out = 128, .in = 128, .elem = 4 },
    };
    const hc = [_]Site{
        .{ .what = "hc site fn (f32)", .n = 84, .out = 8, .in = 12288, .elem = 4 },
        .{ .what = "hc head fn (f32)", .n = 1, .out = 4, .in = 12288, .elem = 4 },
    };
    const S = struct {
        fn elems(x: Site) u64 {
            return x.n * x.out * x.in;
        }
        /// An f32 copy in place of the stored tensor.
        fn net(x: Site) u64 {
            return elems(x) * (4 - x.elem);
        }
    };
    var rest_net: u64 = 0;
    for (rest) |x| rest_net += S.net(x);
    var hc_elems: u64 = 0;
    for (hc) |x| hc_elems += S.elems(x);
    // kv_b: 12 indexed layers of 32 heads and 30 sliding of 64, (nope 192 + v 256) x lat 512 each, fp16
    const kvb: u64 = (12 * 32 + 30 * 64) * (192 + 256) * 512 * 2;
    // the Engram: 4 layers of 5 projections [3072, 1536] and their biases [3072], bf16; the e4m3 code table
    const ew: u64 = 4 * 5 * 1536 * 3072;
    const eb: u64 = 4 * 5 * 3072;
    const lut: u64 = 256 * 4;
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const off = derivedBytes(of(&p));
    const want_off = S.net(router) + S.net(q) + rest_net + kvb + ew * 2 + eb * 2 + lut;
    var served = Options.served;
    served.dfly = false;
    var ps: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, served, &ps).isOk());
    defer freeParsed(&ps);
    const gpu = configFor(of(&ps).*, .gpu);
    const on = derivedBytes(&gpu);
    const want_on = S.elems(q) * 4 + rest_net + hc_elems * 4 + kvb + eb * 2 + lut;
    std.debug.print("hy4f config: f32t: every option off {d} B (router {d}, indexer q {d}, the rest {d}, kv_b {d}, Engram {d}); served {d} B (hc rows {d})\n", .{ off, S.net(router), S.net(q), rest_net, kvb, ew * 2 + eb * 2, on, hc_elems * 4 });
    try testing.expectEqual(@as(u64, 128_974_848), S.net(router));
    try testing.expectEqual(want_off, off);
    try testing.expectEqual(want_on, on);
}

// `engram_scales0`'s share of the bill: the first Engram layer's f32 row scales, its table's rows (the 2.08bpw pack's
// ngram_embedding.safetensors header: model.layers.1 ... embedding.scale F32 [164994380, 1]) x 4 B; nothing off.
test "hy4f config: scales0: the held row scales bill the first Engram layer's 164,994,380 rows x 4 B, and nothing off" {
    for ([_]bool{ false, true }) |on| {
        var o: Options = .{};
        o.engram_scales0 = on;
        var p: abi.Parsed = .{};
        try testing.expect(parseJsonWith(pack_config, o, &p).isOk());
        defer freeParsed(&p);
        const c = of(&p);
        try testing.expectEqual(@as(u64, 164_994_380), c.engram_rows0);
        try testing.expectEqual(on, c.engram_scales0);
        try testing.expectEqual(@as(u64, if (on) 659_977_520 else 0), engramScalesBytes(c));
    }
}

test "hy4f config: the served options are the plugin's default and load as one consistent set; the tests start from every option off" {
    try testing.expect(optionsConflict(&Options.served) == null);
    try testing.expect(optionsConflict(&Options{}) == null);
    try testing.expectEqualDeep(Options{}, options);
    // the pack's config names the drafter: without a dfly.safetensors beside it the parse refuses (the drafter's tests
    // below read one)
    var nd: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJsonWith(pack_config, Options.served, &nd).code);
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, served, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(c.idx_cache and c.gate_fused and c.swiglu_fused and c.qb_rope_fused and c.addnorm_fused and c.qnorm_fused and c.kvnorm_fused);
    try testing.expect(c.down_prep_fused and c.gate_prep_fused and c.pg2_arms and c.router_nax and c.kvb_tile and c.kvb_occ);
    try testing.expect(c.idx_s2 and c.idx_qbf16 and c.idx_poolf and c.idx_pooli and c.engram_gemv and c.engram_ahead and c.engram_pf);
    try testing.expect(c.engram_scales0 and c.dfly_gemv);
    try testing.expectEqualDeep(Switches{ .cadence = 1, .reuse = 3, .router_kit = true, .sel_depth = 2 }, c.sw);
    try testing.expectEqualDeep(SkOcc{ .unroll = 2, .off32 = true }, c.sk_occ);
    // an option without the one it builds on is refused by name
    var o = served;
    o.swiglu_fused = false;
    var q: abi.Parsed = .{};
    const v = parseJsonWith(pack_config, o, &q);
    try testing.expectEqual(abi.Verdict.Code.failed, v.code);
    try testing.expect(std.mem.indexOf(u8, v.why.slice(), "SwiGLU") != null);
    try testing.expect(q.private == null);
}

test "hy4f config: the kept group keys are the slot's state, not KV: none at or below the threshold, then the buffer's rows; the state entries declared without Engram" {
    const proof = @import("src/reference.zig").proof_config_json;
    var off: abi.Parsed = .{};
    try testing.expect(parseJson(proof, &off).isOk());
    defer freeParsed(&off);
    try testing.expect(!of(&off).idx_cache);
    try testing.expectEqual(@as(u32, 0), off.cache.ssm_state.entries);
    try testing.expectEqual(@as(u64, 0), stateBytes(of(&off), 30));
    const o: Options = .{ .idx_cache = true, .idx_pooli = true };
    var on: abi.Parsed = .{};
    try testing.expect(parseJsonWith(proof, o, &on).isOk());
    defer freeParsed(&on);
    const c = of(&on);
    try testing.expect(c.idx_cache and c.idx_pooli);
    try testing.expectEqual(@as(u32, 4), on.cache.ssm_state.entries);
    try testing.expectEqual(kvPerToken(of(&off)), kvPerToken(c));
    // the proof's indexer: 8 dims at ratio 4 past 12 keys, on 2 layers: at 30 tokens 7 groups in a buffer of 1,024 rows,
    // at 2,400 tokens 600 groups in 2,048 (600 + 512 rounded up to 1,024), f32
    try testing.expectEqual(@as(u64, 0), stateBytes(c, 12));
    try testing.expectEqual(@as(u64, 2 * 1024 * 8 * 4), stateBytes(c, 30));
    try testing.expectEqual(@as(u64, 2 * 2048 * 8 * 4), stateBytes(c, 2400));
    // the pack: 12 layers of 128 dims; at 256K tokens 65,536 groups in 66,560 rows, and the Engram's id history
    var pk: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, o, &pk).isOk());
    defer freeParsed(&pk);
    try testing.expectEqual(@as(u64, 12 * 704 * kv_elem), kvPerToken(of(&pk)));
    try testing.expectEqual(@as(u64, 12 * 66_560 * 128 * 4 + engram_history_bytes), stateBytes(of(&pk), 262_144));
}

test "hy4f config: the fp16 router's transpose stands in place of the stored fp16 (no bytes); off, its f32 copy adds 2 B a weight on the pack's 41 MoE layers" {
    var off: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &off).isOk());
    defer freeParsed(&off);
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, .{ .router_nax = true }, &p).isOk());
    defer freeParsed(&p);
    try testing.expect(of(&p).router_nax);
    try testing.expectEqual(derivedBytes(of(&off)) - 41 * 3072 * 512 * 2, derivedBytes(of(&p)));
}

test "hy4f config: the cache layout keeps the latent form, an indexed layer's 576 + 128 and a sliding ring of 512 + 64" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    var lc: [max_layers]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 42), layout(&p, null, &lc, max_layers));
    for (lc[0..42], 0..) |l, i| {
        const ixd = std.mem.indexOfScalar(u32, &pack_indexed, @intCast(i)) != null;
        try testing.expectEqual(if (ixd) abi.LayerKind.full else .sliding, l.kind);
        try testing.expect(l.nope and l.kv_heads == 1 and l.kv_source == -1);
        try testing.expectEqual(@as(u32, if (ixd) 0 else 512), l.window);
        try testing.expectEqual(@as(u32, if (ixd) 576 else 512), l.k_dim);
        try testing.expectEqual(@as(u32, if (ixd) 128 else 64), l.v_dim);
    }
    try testing.expect(p.cache.sliding_ring >= 512);
    // 12 x (576 + 128) values a token; a ring row of (512 + 64) values on each of 30 sliding layers; f32.
    const c = of(&p);
    try testing.expectEqual(@as(u64, 12 * 704) * kv_elem, kvPerToken(c));
    try testing.expectEqual(@as(u64, 30 * 576) * kv_elem, ringRowBytes(c));
}

// The Bill's rates at the conformance fixture's geometry (`reference.proofConfig`: 2 indexed and 2 sliding layers, an
// indexer of 8 dims at ratio 4 past 12 keys) as the plugin serves it, against the bytes the forward's buffers hold: the
// rows the forward appends (`model.attention`: each layer's layout row, f32), the rings', and the kept group keys'
// buffer as the forward grows it (`model.cachedGroupKeysInPlace`: a new buffer of `pooliRows` rows whenever the groups
// pass its capacity) over a prompt in chunks of each width, then verify windows. The buffer's rows depend on where it
// last grew, so the state copy at a position is the most it can hold there: at most one `pooli_block` above it.
test "hy4f config: price: the Bill's rates at the fixture's geometry are the bytes its forward holds, term by term" {
    const proof = @import("src/reference.zig").proof_config_json;
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(proof, served, &p).isOk());
    defer freeParsed(&p);
    const c = configFor(of(&p).*, .gpu);
    var lc: [max_layers]abi.LayerCache = undefined;
    const n = layout(&p, null, &lc, max_layers);
    var full_row: u64 = 0;
    var ring_row: u64 = 0;
    for (lc[0..n]) |l| {
        const row = @as(u64, l.k_dim + l.v_dim) * kv_elem;
        if (l.kind == .full) full_row += row else ring_row += row;
    }
    const b = billFor(&c, &.{ .context = 0 }, null);
    try testing.expectEqual(full_row, b.kv_per_token);
    try testing.expectEqual(ring_row, b.fixed_slot_bytes);
    try testing.expectEqual(@as(u64, 2 * (16 + 4 + 8) * 4), b.kv_per_token);
    try testing.expectEqual(@as(u64, 2 * (16 + 4) * 4), b.fixed_slot_bytes);
    try testing.expectEqual(@as(u64, 0), b.state_per_token);
    try testing.expectEqual(@as(u32, 0), b.prefill_score_width);
    try testing.expect(b.flags.prices_request and !b.flags.reserves_request and b.flags.decode_room == .by_name);
    try testing.expect(b.flags.cp_stride_on_chunk and b.flags.prefill_keep_cache);
    const block: u64 = c.indexedCount() * pooli_block * c.idx_head_dim * 4;
    for ([_]u64{ 1, 3, 6, 7, 64, 512, 4096 }) |chunk| {
        var cap: u64 = 0;
        var pos: u64 = 0;
        while (pos < 6000) {
            const end = pos + @as(u64, if (pos < 5000) chunk else 6);
            if (end > c.candidate()) {
                const groups = end / c.idx_ratio;
                if (groups > cap) cap = pooliRows(groups);
            } else cap = 0;
            const held = c.indexedCount() * cap * c.idx_head_dim * 4;
            const bill = billFor(&c, &.{ .context = end }, null).ssm_checkpoint;
            try testing.expect(held <= bill and bill <= held + block);
            if (held == 0) try testing.expectEqual(@as(u64, 0), bill);
            pos = end;
        }
    }
    // the keys alone (without the in-place buffer): the bill is the held bytes at every position
    var keys_only = c;
    keys_only.idx_pooli = false;
    for ([_]u64{ 12, 13, 30, 4097, 6000 }) |end| {
        const held: u64 = if (end > 12) 2 * (end / 4) * 8 * 4 else 0;
        try testing.expectEqual(held, stateBytes(&keys_only, end));
    }
}

// At the pack's geometry as served (the kernels' route where they run, `Serve`): the working set of one forward holds no
// KV (a 128K longer prompt adds far less than its 4.1 GiB of rows), is below the composed chain's a CPU load runs, prices
// a verify window's draft round on the source row's selected rows (the dense round a CPU load runs: GiBs), and adds the
// reuse raise at a prompt chunk of 2,048 rows or more.
test "hy4f config: price: the working set is the served forward's: no KV, the sparse draft round at a verify window, the reuse raise at a wide prompt chunk" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, Options.served, &p)).isOk());
    defer freeParsed(&p);
    const c = configFor(of(&p).*, .gpu);
    const cpu = configFor(of(&p).*, .cpu);
    const sv: Serve = .{ .sk_indexed = true, .sk_sliding = true };
    const gib: u64 = 1 << 30;
    for ([_][2]u64{ .{ 16384, 4096 }, .{ 131072, 512 }, .{ 262144, 512 }, .{ 262144, 6 } }) |x| {
        const ws = workingSet(&c, sv, x[0], x[1]);
        const kernels_off = workingSet(&c, .{}, x[0], x[1]);
        const composed = workingSet(&cpu, .{}, x[0], x[1]);
        const raise = ws - @max(forwardBytes(&c, sv, @min(x[0], x[1]), x[0]), if (x[1] <= prompt_min_rows) dflyRoundBytes(&c, sv, x[0]) else 0);
        std.debug.print("hy4f config: price: working set at {d} keys, {d} rows: served {d} MiB (the reuse raise {d} MiB), without the prompt kernel {d} MiB, a CPU load's {d} MiB\n", .{ x[0], x[1], ws >> 20, raise >> 20, kernels_off >> 20, composed >> 20 });
        try testing.expect(ws <= kernels_off);
    }
    try testing.expect(workingSet(&c, sv, 262144, 512) < workingSet(&cpu, .{}, 262144, 512));
    try testing.expect(workingSet(&c, sv, 262144, 512) - workingSet(&c, sv, 131072, 512) < kvPerToken(&c) * 131072 / 8);
    // a verify window: the sparse round under 1 GiB; a CPU load's dense round over 8 GiB at 256K
    const round = dflyRoundBytes(&c, sv, 262144);
    try testing.expect(round < gib and dflyRoundBytes(&cpu, .{}, 262144) > 8 * gib);
    try testing.expectEqual(@max(forwardBytes(&c, sv, 6, 262144), round), workingSet(&c, sv, 262144, 6));
    // the reuse raise at a 4,096-row chunk of a 16K prompt, none below `reuse_min_rows`
    try testing.expectEqual(@as(u8, 3), c.sw.reuse);
    try testing.expectEqual(forwardBytes(&c, sv, 4096, 16384) + reuseCap(&c, 4096, 12288), workingSet(&c, sv, 16384, 4096));
    try testing.expectEqual(forwardBytes(&c, sv, 4096, 16384), workingSet(&c, .{ .sk_indexed = true, .sk_sliding = true, .reuse_min_rows = 4097 }, 16384, 4096));
}

// Selection depth d under `pf_host`: up to d pieces on the GPU beside the one the host builds. At a 17,492-token
// prompt in 512-row chunks a piece is 119 rows against 17,493 keys (4,373 groups, 2,048 slots a query): 119 x 4,373 x
// 4 x 17 (the heads' scores and their sum) + 119 x 2,048 x 9 (the picks) = 37,579,724 B, and 5 pieces.
test "hy4f config: price: the selection depth's pieces exactly" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJsonWith(pack_config, .{ .pf_host = true }, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expect(c.opts.pf_host);
    const seq: u64 = 17_492;
    try testing.expectEqual(@as(u64, 119), pieceRows(c.heads, seq + 1, attn_piece_bytes));
    try testing.expectEqual(@as(u64, 2048), pickWidth(c, seq / c.idx_ratio));
    const piece: u64 = 37_579_724;
    var cd = c.*;
    for ([_]u8{ 1, 2, 4, 8 }) |d| {
        cd.sw.sel_depth = d;
        const live = @min(@as(u64, d) + 1, 5);
        try testing.expectEqual(selectionBytes(c, 512, seq) + (live - 2) * piece, selectionBytes(&cd, 512, seq));
    }
    // without the host's pieces: one composed piece
    var composed = c.*;
    composed.opts.pf_host = false;
    try testing.expectEqual(indexerPiece(c, 119, seq + 1), selectionBytes(&composed, 512, seq));
}

// `Switches.reuse` 3's raise stays the limit its runs were tuned at (the composed chain's one-layer bound before the
// bill priced the served forward): the same bytes at the pack's geometry, so the cache a run holds is as before.
test "hy4f config: price: the reuse raise is the limit the run was tuned at, byte for byte" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(pack_config, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u64, 8_427_044_928), reuseCap(c, 3584, 0));
    try testing.expectEqual(@as(u64, 8_432_648_192), reuseCap(c, 3584, 13908));
    try testing.expectEqual(@as(u64, 17_087_666_160), reuseCap(c, 8192, 0));
    try testing.expectEqual(@as(u64, 17_096_704_000), reuseCap(c, 8192, 8192));
    var d2 = c.*;
    d2.sw.sel_depth = 2;
    try testing.expectEqual(@as(u64, 5_537_247_216), reuseCap(&d2, 2048, 0));
}

// The resident bytes of the conformance fixture's pack (dense, f32: no quant plugin claims a projection) read from its
// safetensors header at a parse that reads the pack: the engine's file bytes less the header, each projection's
// transposed copy beside it, the routed experts' f32 stacks, kv_b's per-head copies, the hyper-connections' f32 rows
// beside their transposed copies (`hc_fused`) and the indexer query's f32 copy beside the stored one (`idx_qbf16`). Every
// other f32 tensor the load reads stays as stored.
test "hy4f config: price: the resident bytes of the fixture's pack from its header: the load's copies beside the tensors it keeps" {
    const reference = @import("src/reference.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = reference.proofConfig();
    const w = try reference.randomWeights(a, &cfg, 7);
    const st = try fixture.safetensors(a, try reference.packTensors(a, &cfg, &w));
    const mem: fixture.MemDir = .{ .files = &.{
        .{ .name = "config.json", .bytes = reference.proof_config_json },
        .{ .name = "model.safetensors", .bytes = st },
    } };
    const dir = mem.packDir();
    var served = Options.served;
    served.dfly = false;
    var p: abi.Parsed = .{};
    try testing.expect(parseWith(&dir, abi.Str.of(reference.proof_config_json), .{}, null, false, served, &p).isOk());
    defer freeParsed(&p);
    const s = of(&p).stored;
    try testing.expect(s.read and !s.router_f16);
    try testing.expectEqual(@as(u64, 8 + std.mem.readInt(u64, st[0..8], .little)), s.headers);
    try testing.expectEqual(@as(u64, 0), s.dropped);
    // the geometry's projections (kv_a with its pad rows) and lm_head, f32
    const c = &cfg;
    const h: u64 = c.hidden_size;
    var lin: u64 = @as(u64, c.vocab_size) * h;
    var kvb: u64 = 0;
    var moe_layers: u64 = 0;
    for (0..c.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        const heads: u64 = c.headsOf(l);
        lin += c.q_lora_rank * h + heads * c.qkHead() * c.q_lora_rank + (c.kv_lora_rank + c.qk_rope + reference.kv_a_pad) * h + 2 * heads * c.v_head * h;
        kvb += heads * (c.qk_nope + c.v_head) * c.kv_lora_rank;
        if (c.dense_mlp[l]) {
            lin += 3 * @as(u64, c.intermediate_size) * h;
        } else {
            lin += 2 * @as(u64, c.routed_hidden) * h + 3 * @as(u64, c.moe_intermediate_size) * h;
            moe_layers += 1;
        }
    }
    const experts: u64 = moe_layers * c.num_experts * 3 * c.moe_intermediate_size * c.routed_hidden;
    try testing.expectEqual(lin * 4, s.linears.bytes);
    try testing.expectEqual(kvb * 4, s.kvb.bytes);
    try testing.expectEqual(experts, s.experts.elems);
    try testing.expectEqual(experts * 4, s.experts.bytes);
    const shards: u64 = st.len;
    const want = shards - s.headers + lin * 4 + experts * 4 + kvb * 4 + s.hc_fn.elems * 4 + s.idx_q.elems * 4;
    try testing.expectEqual(want, residentFor(of(&p), .gpu, shards, 256 << 20));
    std.debug.print("hy4f config: price: the fixture pack's resident bytes {d} B (shards {d}, header {d}, projections {d}, experts {d}, kv_b {d})\n", .{ want, shards, s.headers, lin * 4, experts * 4, kvb * 4 });
}

fn swappedConfig(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]const u8 {
    const i = std.mem.indexOf(u8, pack_config, from) orelse return error.NoSuchText;
    return std.mem.concat(a, u8, &.{ pack_config[0..i], to, pack_config[i + from.len ..] });
}

test "hy4f config: a variant the forward does not model is refused unsupported" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "\"gating_type\": \"elementwise\"", "\"gating_type\": \"headwise\"" },
        .{ "\"n_shared_experts\": 1", "\"n_shared_experts\": 2" },
        .{ "\"hc_mult\": 4", "\"hc_mult\": 8" },
        .{ "\"compressed_indexer_key_pooling\": \"gated\"", "\"compressed_indexer_key_pooling\": \"max\"" },
        .{ "\"swa_v_head_dim\": 256", "\"swa_v_head_dim\": 128" },
        .{ "\"learnable_sink\": true", "\"learnable_sink\": false" },
        .{ "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"" },
        .{ "\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"" },
    };
    for (cases) |cs| {
        var p: abi.Parsed = .{};
        const v = parseJson(try swappedConfig(a, cs[0], cs[1]), &p);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expect(p.private == null);
    }
}

test "hy4f config: claims model_type hy_v4_flash by type, refuses broken JSON and another type" {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = pack_config }} };
    const dir = mem.packDir();
    try testing.expect(claims(abi.Str.of("hy_v4_flash"), abi.Str.of(pack_config), &dir) != .no);
    try testing.expect(claims(abi.Str.of("hy_v3"), abi.Str.of("{}"), &dir) == .no);
    var p: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parseJson("{", &p).code);
    try testing.expectEqual(abi.Verdict.Code.unsupported, parseJson("{\"model_type\":\"hy_v3\"}", &p).code);
    try testing.expect(p.private == null);
}

/// The real 2.25bpw pack's `dfly.safetensors` header (87 tensors, bf16).
const dfly_header = @embedFile("src/testdata/dfly_header_2.25bpw.json");

/// A pack dir holding `config` and a `dfly.safetensors` that is `header` alone (the parse reads headers only).
fn dflyParse(a: std.mem.Allocator, cfg: []const u8, header: ?[]const u8, on: bool, out: *abi.Parsed) !abi.Verdict {
    var o = options;
    o.dfly = on;
    return dflyParseWith(a, cfg, header, o, out);
}

/// `dflyParse` with the options given.
fn dflyParseWith(a: std.mem.Allocator, cfg: []const u8, header: ?[]const u8, o: Options, out: *abi.Parsed) !abi.Verdict {
    var files: std.ArrayList(fixture.File) = .empty;
    try files.append(a, .{ .name = "config.json", .bytes = cfg });
    if (header) |h| {
        const bytes = try a.alloc(u8, 8 + h.len);
        std.mem.writeInt(u64, bytes[0..8], h.len, .little);
        @memcpy(bytes[8..], h);
        try files.append(a, .{ .name = dfly_file, .bytes = bytes });
    }
    const mem: fixture.MemDir = .{ .files = files.items };
    const dir = mem.packDir();
    return parseWith(&dir, abi.Str.of(cfg), .{}, null, true, o, out);
}

// A load off the GPU runs the composed options (`configFor`), and the resident bytes count that load: for the published
// pack config with its drafter, the CPU load's are those of a parse with only the kept group keys and the drafter.
test "hy4f config: the resident bytes off the GPU are the composed load's: the router's and the Engram's f32 copies, the drafter's kv_b copies, no held row scales" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lru: u64 = 256 << 20;
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, Options.served, &p)).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    var q: abi.Parsed = .{};
    try testing.expect((try dflyParseWith(a, pack_config, dfly_header, .{ .idx_cache = true, .dfly = true }, &q)).isOk());
    defer freeParsed(&q);
    const cpu = configFor(c.*, .cpu);
    try testing.expect(!cpu.router_nax and !cpu.engram_scales0 and !cpu.gate_fused and cpu.idx_cache);
    try testing.expect(!cpu.dfly.?.lean and !cpu.dfly.?.kvb16 and !cpu.dfly.?.sparse and !cpu.dfly.?.rows);
    try testing.expectEqualDeep(Options{ .idx_cache = true, .dfly = true }, cpu.opts);
    try testing.expectEqual(residentFor(of(&q), .gpu, 0, lru), residentFor(c, .cpu, 0, lru));
    try testing.expectEqual(derivedBytes(of(&q)), derivedBytes(&cpu));
    // the GPU's served load against it: the routers' fp16 transposes, the lean drafter's kv_b copies in place of its
    // kv_b and the Engram's joined weight in place of the projections add nothing; the held row scales, the indexer
    // query's stored bf16 (`idx_qbf16`) and the hyper-connections' f32 rows (`hc_fused`) are held beside the rest
    const d = c.dfly.?;
    const s = publishedStored(c);
    const router: u64 = 41 * @as(u64, c.hidden_size) * c.num_experts * 2;
    const kvb: u64 = @as(u64, d.layers) * c.heads * (c.qk_nope + c.v_head) * c.kv_lora_rank * 2;
    try testing.expectEqual(kvb, d.stored.kvb.bytes);
    const engram = s.engram_w.elems * 4 - s.engram_w.bytes;
    try testing.expectEqual(residentFor(c, .cpu, 0, lru) + engramScalesBytes(c) + s.idx_q.bytes + s.hc_fn.elems * 4, residentFor(c, .gpu, 0, lru) + router + kvb + engram);
}

fn swapped(a: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]const u8 {
    const i = std.mem.indexOf(u8, text, from) orelse return error.NoSuchText;
    return std.mem.concat(a, u8, &.{ text[0..i], to, text[i + from.len ..] });
}

test "hy4f config: the drafter is read from the pack against its dfly.safetensors header; off serves none" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, pack_config, dfly_header, true, &p)).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    const d = c.dfly.?;
    try testing.expectEqual(@as(u32, 5), d.layers);
    try testing.expectEqual(@as(u32, 120009), d.mask_id);
    try testing.expectEqualSlices(u32, &.{ 25, 29, 33, 37, 41 }, d.kv_layers[0..5]);
    try testing.expectEqualSlices(u32, &.{ 25, 29, 33, 37, 41 }, d.index_layers[0..5]);
    try testing.expectEqual(@as(u32, 9216), d.mlp);
    try testing.expectEqual(@as(u32, 3072), d.hc_inter);
    try testing.expectEqual(@as(u64, dfly_header.len + 8), d.file_bytes);
    // the engine's native rounds: 5 stages, a verify of the bonus token and 5 drafts
    try testing.expectEqual(@as(u32, 5), p.spec.native_stages);
    try testing.expectEqual(@as(u32, 6), p.spec.native_block);
    // the header's 87 tensors: every one but confidence_head's two is read, each once
    const want = try dflyTensors(a, c, &d);
    try testing.expectEqual(@as(usize, 85), want.len);
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, dfly_header, "confidence_head."));
    for (want) |w| try testing.expectEqual(@as(usize, 1), std.mem.count(u8, dfly_header, try std.mem.concat(a, u8, &.{ "\"", dfly_prefix, w.name, "\"" })));
    // what the load holds of the file: every tensor it reads (all but the confidence head) and, without the lean
    // load, kv_b's per-head copies beside them; its norms, sinks and fusion gate widened to f32
    try testing.expectEqual(@as(u64, 1_691_372_866 - 6_146), d.stored.weights);
    try testing.expectEqual(@as(u64, 5 * 32 * 448 * 512 * 2), d.stored.kvb.bytes);
    const ps = publishedStored(c);
    const held = dflyHeld(c, &ps);
    try testing.expectEqual(d.stored.weights + d.stored.kvb.bytes + d.stored.widened.elems * 4, held.plus);
    try testing.expectEqual(d.stored.widened.bytes, held.minus);
    // the round's terms reach the working set
    try testing.expect(dflyRoundBytes(c, .{}, 17500) > 5 * 32 * 6 * 17500 * 4 * 6);
    // off: no drafter, no stages
    var q: abi.Parsed = .{};
    try testing.expect((try dflyParse(a, pack_config, dfly_header, false, &q)).isOk());
    defer freeParsed(&q);
    try testing.expect(of(&q).dfly == null);
    try testing.expectEqual(@as(u32, 0), q.spec.native_stages);
    try testing.expectEqual(@as(u64, 0), dflyRoundBytes(of(&q), .{}, 17500));
}

test "hy4f config: the parse refuses a drafter the config or the header does not match, by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg_cases = [_][2][]const u8{
        .{ "\"dfly_target_index_topk\": 2048", "\"dfly_target_index_topk\": 1024" },
        .{ "\"dfly_mtp_fusion\": \"slot0\"", "\"dfly_mtp_fusion\": \"all\"" },
        .{ "\"dfly_context_local_window\": null", "\"dfly_context_local_window\": 64" },
        .{ "\"dfly_enable_hidden_correction\": true", "\"dfly_enable_hidden_correction\": false" },
        .{ "\"dfly_mask_token_id\": 120009", "\"dfly_mask_token_id\": 120832" },
        // a sliding target layer, a repeated KV layer, too few layers
        .{ "\"dfly_target_kv_layers\": [\n        25,", "\"dfly_target_kv_layers\": [\n        26," },
        .{ "\"dfly_target_kv_layers\": [\n        25,\n        29,", "\"dfly_target_kv_layers\": [\n        25,\n        25," },
        .{ "\"dfly_num_hidden_layers\": 5", "\"dfly_num_hidden_layers\": 4" },
    };
    for (cfg_cases) |cs| {
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, try swapped(a, pack_config, cs[0], cs[1]), dfly_header, true, &p)).code);
        try testing.expect(p.private == null);
    }
    const q_b = "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[8192,1024]";
    const hdr_cases = [_][2][]const u8{
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[8192,1023]" },
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[8192,1024]" },
        .{ q_b, "\"model.dfly_layers.0.self_attn.q_b_proj.weight_x\":{\"dtype\":\"BF16\",\"shape\":[8192,1024]" },
        .{ "\"model.dfly_layers.4.mlp.down_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[3072,9216]", "\"model.dfly_layers.4.mlp.down_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[3072,9215]" },
    };
    for (hdr_cases) |cs| {
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, pack_config, try swapped(a, dfly_header, cs[0], cs[1]), true, &p)).code);
    }
    // a pack without the file
    var p: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.unsupported, (try dflyParse(a, pack_config, null, true, &p)).code);
}
