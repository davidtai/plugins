//! Exact pinned C-ABI mirror of `quicksilver`'s `qs_engine_v1` / `mlx_serve_engine_v1`
//! (`packages/quickengine/src/engine_abi.zig`, origin/main @ 7dd2ab5 / 849042c).
//!
//! Zero `mlx-serve-kit`, zero `libmlx`, zero `libmlxc`. Every `extern struct` byte size,
//! field offset, `packed struct(u64)` bit position, enum backing integer & tag value, and
//! exported symbol name is verified at comptime to match bit-for-bit.

const std = @import("std");

pub const version: u32 = 1;
pub const no_token: u32 = 0xffff_ffff;
pub const kv_configured: u8 = 0xff;

/// Primary C symbol exported by every `mlx-serve` engine plugin.
pub const entry_symbol = "mlx_serve_engine_v1";
/// Quicksilver alias exported alongside `mlx_serve_engine_v1` for standalone hosts (`qsrv`).
pub const qs_entry_symbol = "qs_engine_v1";

/// A borrowed slice crossing the C ABI: pointer and length. Freed, if ever, by whoever allocated it.
pub fn Span(comptime T: type) type {
    return extern struct {
        ptr: ?[*]const T = null,
        len: usize = 0,

        pub fn of(s: []const T) @This() {
            return .{ .ptr = if (s.len > 0) s.ptr else null, .len = s.len };
        }

        pub fn slice(self: @This()) []const T {
            return if (self.ptr) |p| p[0..self.len] else &.{};
        }
    };
}

/// UTF-8 text, never NUL-terminated.
pub const Str = Span(u8);

/// The answer of every fallible call: a status code and a static reason string.
pub const Verdict = extern struct {
    code: Code = .ok,
    why: Str = .{},

    pub const Code = enum(u8) { ok, unsupported, too_large, busy, failed };

    pub const ok: Verdict = .{};

    /// A refusal whose reason is guaranteed static text by comptime construction.
    pub fn refuse(code: Code, comptime why: []const u8) Verdict {
        return .{ .code = code, .why = Str.of(why) };
    }

    /// A refusal whose reason is chosen at runtime from static text (e.g. `@errorName`).
    pub fn named(code: Code, why: []const u8) Verdict {
        return .{ .code = code, .why = Str.of(why) };
    }

    pub fn isOk(self: Verdict) bool {
        return self.code == .ok;
    }
};

/// What this opened model supports beyond the required core (sampling, seed, EOS, cancel).
/// Returned by `open`; the host refuses by name any request requiring an undeclared capability.
pub const Caps = packed struct(u64) {
    penalties: bool = false,
    logit_bias: bool = false,
    logprobs: bool = false,
    grammar: bool = false,
    think_budget: bool = false,
    tool_gate: bool = false,
    images: bool = false,
    video: bool = false,
    audio: bool = false,
    embed: bool = false,
    decide: bool = false,
    owns_tokenizer: bool = false,
    owns_template: bool = false,
    batches: bool = false,
    drafts: bool = false,
    prefix_cache: bool = false,
    distributed: bool = false,
    prompt_logprobs: bool = false,
    _: u46 = 0,
};

/// Engines with their own GPU runtime (such as Quicksilver) run on `.own_thread`.
pub const Threading = enum(u8) { own_thread, host_gpu_thread };

/// Progress deltas reported from any engine thread while loading or prefilling.
pub const Progress = enum(u8) {
    load_total,
    load_done,
    load_slow,
    prefill_todo,
    prefill_done,
};

pub const Host = extern struct {
    size: u32 = @sizeOf(Host),
    ctx: *anyopaque,
    log: *const fn (ctx: *anyopaque, level: u8, msg: Str) callconv(.c) void,
    wake: *const fn (ctx: *anyopaque) callconv(.c) void,
    progress: ?*const fn (ctx: *anyopaque, what: Progress, n: i64) callconv(.c) void = null,
};

pub const Open = extern struct {
    size: u32 = @sizeOf(Open),
    model_dir: Str,
    model_type: Str,
    config_json: Str,
    context: u32,
    max_concurrent: u32,
    memory_budget: u64,
    settings_json: Str,
    options_json: Str,
    host: *const Host,
};

pub const Info = extern struct {
    size: u32 = @sizeOf(Info),
    name: Str,
    version: Str,
    caps: Caps,
    threading: Threading,
    context_window: u32,
    max_concurrent: u32,
    embedding_dims: u32,
    eos: Span(u32),
    startup: Str,
    vocab_size: u32 = 0,
};

pub const Bias = extern struct {
    token: u32,
    bias: f32,
};

pub const Sampling = extern struct {
    temperature: f32 = 1,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    seed: u64 = 0,
    seeded: bool = false,
    repeat_penalty: f32 = 1,
    frequency_penalty: f32 = 0,
    presence_penalty: f32 = 0,
    logit_bias: Span(Bias) = .{},
};

pub const GrammarKind = enum(u8) { json_object, json_schema, regex, choice, ebnf };
pub const MediaKind = enum(u8) { image, video_frame, audio };
pub const EventKind = enum(u8) { prefilled, tokens, finished, audio };
pub const Reason = enum(u8) { stop, length, cancelled, failed };
pub const Report = enum(u8) { props, metrics };

pub const Grammar = extern struct {
    size: u32 = @sizeOf(Grammar),
    kind: GrammarKind,
    text: Str,
    after: u32 = no_token,
};

pub const Think = extern struct {
    size: u32 = @sizeOf(Think),
    budget: u32,
    open: Span(u32),
    opened_in_prompt: bool,
    close: Span(u32),
    end: u32,
};

pub const ToolGate = extern struct {
    size: u32 = @sizeOf(ToolGate),
    opener: Span(u32),
    names: Span(Str),
    think_end: u32 = no_token,
};

pub const Media = extern struct {
    kind: MediaKind,
    at: u32,
    width: u32,
    height: u32,
    data: Span(u8),
    hash: u64,
};

pub const CacheHint = extern struct {
    history_len: u32 = 0,
    key: u64 = 0,
    keep: bool = true,
    cold: bool = false,
};

/// Valid only during `submit`: the engine deep-copies everything it retains.
pub const Request = extern struct {
    size: u32 = @sizeOf(Request),
    prompt: Span(u32),
    media: Span(Media) = .{},
    max_tokens: u32,
    sampling: Sampling = .{},
    eos: Span(u32) = .{},
    logprobs: u8 = 0,
    grammar: ?*const Grammar = null,
    think: ?*const Think = null,
    tool_gate: ?*const ToolGate = null,
    cache: CacheHint = .{},
    background: bool = false,
    options_json: Str = .{},
    no_drafts: bool = false,
    prompt_logprobs: bool = false,
};

pub const Logprob = extern struct {
    token: u32,
    logprob: f32,
    top: Span(Bias),
};

pub const Stats = extern struct {
    size: u32 = @sizeOf(Stats),
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_mode: Str = .{},
    telemetry_json: Str = .{},
};

pub const Event = extern struct {
    size: u32 = @sizeOf(Event),
    kind: EventKind,
    cached: u32 = 0,
    tokens: Span(u32) = .{},
    logprobs: Span(Logprob) = .{},
    reason: Reason = .stop,
    stats: ?*const Stats = null,
    verdict: Verdict = .{},
    prompt_tokens: u32 = 0,
    prompt_logprobs: Span(Logprob) = .{},
    constraint_at: u32 = std.math.maxInt(u32),
    constraint_offset: u32 = 0,
    finish_details: Str = .{},
    loop_trim_start: u64 = std.math.maxInt(u64),
    refused_needed: u64 = 0,
    refused_available: u64 = 0,
    codes: Span(u32) = .{},
    samples: Span(f32) = .{},
    sample_rate: u32 = 0,
};

pub const Action = enum(u8) { go, stop };

pub const Sink = extern struct {
    ctx: *anyopaque,
    event: *const fn (ctx: *anyopaque, id: u64, ev: *const Event) callconv(.c) Action,
};

pub const Status = extern struct {
    size: u32 = @sizeOf(Status),
    running: u32 = 0,
    waiting: u32 = 0,
    decode_tps: f64 = 0,
    prefill_tps: f64 = 0,
};

pub const Memory = extern struct {
    size: u32 = @sizeOf(Memory),
    active: u64 = 0,
    cache: u64 = 0,
    peak: u64 = 0,
};

pub const Bill = extern struct {
    size: u32 = @sizeOf(Bill),
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,
};

pub const Admission = extern struct {
    size: u32 = @sizeOf(Admission),
    context: *const fn (model: *const anyopaque) callconv(.c) u32,
    pin_context: *const fn (model: *anyopaque, announce: bool) callconv(.c) u32,
    max_safe_context: *const fn (model: *const anyopaque) callconv(.c) u32,
    cache_budget: *const fn () callconv(.c) u64,
    admit: *const fn (model: *const anyopaque, keep: Str, prompt: Span(u32), max_tokens: u32, kv_bits: u8, mtp: bool, media_bytes: u64, out: *Bill) callconv(.c) bool,
};

pub const Engine = extern struct {
    size: u32 = @sizeOf(Engine),
    version: u32 = version,

    // lifecycle
    probe: *const fn (model_dir: Str, config_json: Str, out: *Verdict) callconv(.c) bool,
    load_bytes: *const fn (o: *const Open, bytes: *u64) callconv(.c) Verdict,
    open: *const fn (o: *const Open, info: *Info, out: *Verdict) callconv(.c) ?*anyopaque,
    close: *const fn (e: *anyopaque) callconv(.c) void,

    // generation
    submit: *const fn (e: *anyopaque, id: u64, r: *const Request, sink: Sink) callconv(.c) Verdict,
    cancel: *const fn (e: *anyopaque, id: u64) callconv(.c) void,
    step: ?*const fn (e: *anyopaque, until_ns: u64) callconv(.c) bool,

    // host-observable state (any thread; never touches GPU)
    status: *const fn (e: *anyopaque, out: *Status) callconv(.c) void,
    memory: *const fn (e: *anyopaque, out: *Memory) callconv(.c) void,
    report_json: ?*const fn (e: *anyopaque, what: Report, out: *Str) callconv(.c) void,
    trim: ?*const fn (e: *anyopaque, want_bytes: u64) callconv(.c) u64,

    // optional capability-gated entry points
    media_rows: ?*const fn (e: *anyopaque, m: *const Media) callconv(.c) u32,
    embed: ?*const fn (e: *anyopaque, inputs: Span(Span(u32)), out: [*]f32) callconv(.c) Verdict,
    decide: ?*const fn (e: *anyopaque, request_json: Str, out_json: *Str) callconv(.c) Verdict,
    tokenize: ?*const fn (e: *anyopaque, text: Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize,
    token_bytes: ?*const fn (e: *anyopaque, token: u32) callconv(.c) Str,
    chat_template: ?*const fn (e: *anyopaque) callconv(.c) Str,
    render: ?*const fn (e: *anyopaque, chat_json: Str, out: [*]u32, cap: usize) callconv(.c) usize,

    // host_gpu_thread admission (null for own_thread engines)
    admission: ?*const Admission = null,

    // appended field (checked via `contextFor`)
    context_for: ?*const fn (o: *const Open, out: *u32) callconv(.c) Verdict = null,

    pub const min_size: u32 = @offsetOf(Engine, "context_for");

    pub fn contextFor(t: *const Engine) ?*const fn (o: *const Open, out: *u32) callconv(.c) Verdict {
        if (t.size < @offsetOf(Engine, "context_for") + @sizeOf(usize)) return null;
        return t.context_for;
    }
};

// ── Zig-side helpers ─────────────────────────────────────────────────────────

pub fn span(comptime T: type, s: []const T) Span(T) {
    return .{ .ptr = if (s.len > 0) s.ptr else null, .len = s.len };
}

pub fn items(comptime T: type, s: Span(T)) []const T {
    return if (s.ptr) |p| p[0..s.len] else &.{};
}

/// Capabilities required by request `r`. Neutral field values request no extra capability.
pub fn needs(r: *const Request) Caps {
    var c: Caps = .{
        .penalties = r.sampling.repeat_penalty != 1 or r.sampling.frequency_penalty != 0 or r.sampling.presence_penalty != 0,
        .logit_bias = r.sampling.logit_bias.len > 0,
        .logprobs = r.logprobs > 0,
        .grammar = r.grammar != null,
        .think_budget = r.think != null,
        .tool_gate = r.tool_gate != null,
        .prompt_logprobs = r.prompt_logprobs,
    };
    for (items(Media, r.media)) |m| switch (m.kind) {
        .image => c.images = true,
        .video_frame => c.video = true,
        .audio => c.audio = true,
    };
    return c;
}

/// Static refusal `Verdict` naming the first missing capability, or `null` if all are supported.
pub fn refusal(have: Caps, need: Caps) ?Verdict {
    const info = @typeInfo(Caps).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        if (T == bool and @field(need, name) and !@field(have, name)) {
            const why = "Caps." ++ name ++ " is not declared by this engine for this model";
            return .{ .code = .unsupported, .why = span(u8, why) };
        }
    }
    return null;
}

// ── Compile-time ABI layout verification (64-bit) ────────────────────────────

fn assertLayoutComptime(comptime T: type, comptime expected_size: usize, comptime offsets: anytype) void {
    if (@sizeOf(T) != expected_size) {
        @compileError(std.fmt.comptimePrint(
            "ABI size mismatch for {s}: got {d}, expected {d}",
            .{ @typeName(T), @sizeOf(T), expected_size },
        ));
    }
    inline for (@typeInfo(@TypeOf(offsets)).@"struct".field_names) |name| {
        const expected_off: usize = @field(offsets, name);
        const actual_off: usize = @offsetOf(T, name);
        if (actual_off != expected_off) {
            @compileError(std.fmt.comptimePrint(
                "ABI offset mismatch for {s}.{s}: got {d}, expected {d}",
                .{ @typeName(T), name, actual_off, expected_off },
            ));
        }
    }
}

comptime {
    if (@sizeOf(usize) == 8) {
        assertLayoutComptime(Str, 16, .{ .ptr = 0, .len = 8 });
        assertLayoutComptime(Verdict, 24, .{ .code = 0, .why = 8 });
        assertLayoutComptime(Host, 40, .{ .size = 0, .ctx = 8, .log = 16, .wake = 24, .progress = 32 });
        assertLayoutComptime(Open, 112, .{
            .size = 0,
            .model_dir = 8,
            .model_type = 24,
            .config_json = 40,
            .context = 56,
            .max_concurrent = 60,
            .memory_budget = 64,
            .settings_json = 72,
            .options_json = 88,
            .host = 104,
        });
        assertLayoutComptime(Info, 104, .{
            .size = 0,
            .name = 8,
            .version = 24,
            .caps = 40,
            .threading = 48,
            .context_window = 52,
            .max_concurrent = 56,
            .embedding_dims = 60,
            .eos = 64,
            .startup = 80,
            .vocab_size = 96,
        });
        assertLayoutComptime(Sampling, 56, .{
            .temperature = 0,
            .top_p = 4,
            .top_k = 8,
            .min_p = 12,
            .seed = 16,
            .seeded = 24,
            .repeat_penalty = 28,
            .frequency_penalty = 32,
            .presence_penalty = 36,
            .logit_bias = 40,
        });
        assertLayoutComptime(Bias, 8, .{ .token = 0, .bias = 4 });
        assertLayoutComptime(Grammar, 32, .{ .size = 0, .kind = 4, .text = 8, .after = 24 });
        assertLayoutComptime(Think, 56, .{ .size = 0, .budget = 4, .open = 8, .opened_in_prompt = 24, .close = 32, .end = 48 });
        assertLayoutComptime(ToolGate, 48, .{ .size = 0, .opener = 8, .names = 24, .think_end = 40 });
        assertLayoutComptime(Media, 40, .{ .kind = 0, .at = 4, .width = 8, .height = 12, .data = 16, .hash = 32 });
        assertLayoutComptime(CacheHint, 24, .{ .history_len = 0, .key = 8, .keep = 16, .cold = 17 });
        assertLayoutComptime(Request, 208, .{
            .size = 0,
            .prompt = 8,
            .media = 24,
            .max_tokens = 40,
            .sampling = 48,
            .eos = 104,
            .logprobs = 120,
            .grammar = 128,
            .think = 136,
            .tool_gate = 144,
            .cache = 152,
            .background = 176,
            .options_json = 184,
            .no_drafts = 200,
            .prompt_logprobs = 201,
        });
        assertLayoutComptime(Logprob, 24, .{ .token = 0, .logprob = 4, .top = 8 });
        assertLayoutComptime(Stats, 80, .{
            .size = 0,
            .rounds = 8,
            .drafted = 16,
            .accepted = 24,
            .prefill_ns = 32,
            .decode_ns = 40,
            .spec_mode = 48,
            .telemetry_json = 64,
        });
        assertLayoutComptime(Event, 200, .{
            .size = 0,
            .kind = 4,
            .cached = 8,
            .tokens = 16,
            .logprobs = 32,
            .reason = 48,
            .stats = 56,
            .verdict = 64,
            .prompt_tokens = 88,
            .prompt_logprobs = 96,
            .constraint_at = 112,
            .constraint_offset = 116,
            .finish_details = 120,
            .loop_trim_start = 136,
            .refused_needed = 144,
            .refused_available = 152,
            .codes = 160,
            .samples = 176,
            .sample_rate = 192,
        });
        assertLayoutComptime(Sink, 16, .{ .ctx = 0, .event = 8 });
        assertLayoutComptime(Status, 32, .{ .size = 0, .running = 4, .waiting = 8, .decode_tps = 16, .prefill_tps = 24 });
        assertLayoutComptime(Memory, 32, .{ .size = 0, .active = 8, .cache = 16, .peak = 24 });
        assertLayoutComptime(Admission, 48, .{
            .size = 0,
            .context = 8,
            .pin_context = 16,
            .max_safe_context = 24,
            .cache_budget = 32,
            .admit = 40,
        });
        assertLayoutComptime(Bill, 48, .{
            .size = 0,
            .needed = 8,
            .available = 16,
            .evictable = 24,
            .reclaimable = 32,
            .chunk = 40,
        });
        assertLayoutComptime(Engine, 168, .{
            .size = 0,
            .version = 4,
            .probe = 8,
            .load_bytes = 16,
            .open = 24,
            .close = 32,
            .submit = 40,
            .cancel = 48,
            .step = 56,
            .status = 64,
            .memory = 72,
            .report_json = 80,
            .trim = 88,
            .media_rows = 96,
            .embed = 104,
            .decide = 112,
            .tokenize = 120,
            .token_bytes = 128,
            .chat_template = 136,
            .render = 144,
            .admission = 152,
            .context_for = 160,
        });
        if (Engine.min_size != 160) @compileError("Engine.min_size must be 160");
    }
}
