//! Root entrypoint for the standalone Zero-MLX Quicksilver `qs_engine_v1` / `mlx_serve_engine_v1`
//! shared library (`libqwen4_hint8_qs.dylib`). Lives at package root beside `plugin.zig` so
//! `config.zig`, `src/*`, and `qwen4_hint*.env` stay inside the module path.

pub const impl = @import("src/qs_engine_v1.zig");

comptime {
    _ = &impl.qs_engine_v1;
    _ = &impl.mlx_serve_engine_v1;
}
