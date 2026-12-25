//! Builds qwen4_hint8 against the public mlx-serve plugin kit and TurboNAX (`turbonax`).
//! - `zig build` / `zig build install`: ReleaseFast dylib (`zig-out/lib/libqwen4_hint8.dylib`).
//! - `zig build check`: semantic analysis only (`-fno-emit-bin`), rooted at the served dylib's exports (no link, no mlx libs, no GPU).
//! - `zig build test`: config.zig's MLX-free tests.
//! - `zig build mlx-free-test`: config.zig and plugin-rooted MLX-free tests.
//! - `zig build gpu-test -Dmlx-lib=<dir>` / `gpu-test-build`: GPU parity & HINT8 tests against the server's MLX.
//!
//! Offline / Quicksilver options:
//! - `-Dquicksilver=true`: build against the pinned Quicksilver package in `build.zig.zon`.
//! - `--fork=<cwd-relative path> -Dquicksilver=true`: override the Quicksilver dependency with a local checkout
//!   (zero network fetch; Zig resolves `--fork` against the current working directory, e.g. `realpath --relative-to="$PWD" <qs>`).
//!   Note: Zig resolves `--fork` across the whole package graph even when `-Dquicksilver=false` or unset (so a stale or
//!   absolute `--fork` fails non-Quicksilver builds too), and `--fork` matches by package fingerprint/hash in `build.zig.zon`
//!   (a mismatched `.hash` fails with "matched no quicksilver packages").
//! - `-Dprecompile-metal=<bool>`: optional override forwarded to Quicksilver only when set (otherwise uses Quicksilver's default).
//! - `-Dverify-readonly-inputs=<bool>`: optional override forwarded to Quicksilver only when set (enables CbC read-only input checksum verification).
//! - `-Dturbonax=<path>`: local TurboNAX checkout (zero network fetch; never touches `b.lazyDependency("turbonax", ...)`).
//!   Without it, TurboNAX comes from `build.zig.zon`, pinned by URL and hash. `-Dquicksilver=true` always takes the
//!   session router from that pin, so it needs the package in the Zig cache.
//! - `-Dmlx-serve-kit=<path>`: staged kit folder overriding `../../.kit/kit`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const kit_opt = b.option([]const u8, "mlx-serve-kit", "Staged mlx-serve plugin kit directory (overrides ../../.kit/kit)");
    const kit_root: std.Build.LazyPath = if (kit_opt) |kp|
        .{ .cwd_relative = kp }
    else
        (b.lazyDependency("mlx_serve_kit", .{}) orelse return).path("");

    const steel = b.createModule(.{
        .root_source_file = kit_root.path(b, "lib/mlx_steel_sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const mlx_serve_raw = b.createModule(.{
        .root_source_file = kit_root.path(b, "src/kit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "mlx_steel_sources", .module = steel }},
    });
    const tc = b.addTranslateC(.{
        .root_source_file = kit_root.path(b, "include/mlx/c/mlx.h"),
        .target = target,
        .optimize = optimize,
    });
    tc.addIncludePath(kit_root.path(b, "include"));
    const mlx_c = tc.createModule();

    const qs_opt = b.option(
        []const u8,
        "quicksilver",
        "Enable Quicksilver backend (true|false; for a local checkout use --fork=<cwd-relative path> -Dquicksilver=true)",
    );
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "Override Quicksilver's AOT Metal shader precompilation (forwarded only when set)",
    );
    const verify_readonly_inputs = b.option(
        bool,
        "verify-readonly-inputs",
        "Override Quicksilver's read-only custom-kernel input verification (forwarded only when set)",
    );
    const tnx_opt = b.option([]const u8, "turbonax", "Local TurboNAX checkout path (offline build, zero network fetch)");
    const mlx_lib = b.option([]const u8, "mlx-lib", "Directory holding libmlx.dylib and libmlxc.dylib");
    const gpu_filter_opt = b.option([]const u8, "gpu-filter", "Override gpu-test filter substring (default: gpu-q4h8:)");
    const has_quicksilver: bool = if (qs_opt) |raw| blk: {
        if (std.mem.eql(u8, raw, "true")) break :blk true;
        if (std.mem.eql(u8, raw, "false")) break :blk false;
        std.log.err("invalid -Dquicksilver='{s}': use --fork=<cwd-relative path> -Dquicksilver=true", .{raw});
        b.invalid_user_input = true;
        return;
    } else false;
    const qs_options = b.addOptions();
    qs_options.addOption(bool, "has_quicksilver", has_quicksilver);
    qs_options.addOption(bool, "zero_mlx_only", false);
    const qs_opts_mod = qs_options.createModule();
    const qs_mods = buildQuicksilverModules(b, has_quicksilver, precompile_metal, verify_readonly_inputs, mlx_serve_raw, mlx_c, target, optimize) orelse return;
    const qs_mod = qs_mods.qs_mod;
    const qs_bridge_mod = qs_mods.bridge_mod;

    // Single-seam wrapper over `mlx_serve_raw` routing custom Metal kernels
    // through Host.kernel/mlxlc, Quicksilver bridge, and 100% Native Metal (Zero-MLX) when enabled.
    const mlx_serve = b.createModule(.{
        .root_source_file = b.path("src/sdk_mlx_wrap.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver_bridge", .module = qs_bridge_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_opts_mod },
        },
    });

    const turbonax_mod = resolveTurbonax(b, tnx_opt, mlx_serve, target, optimize) orelse return;

    const root = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "turbonax", .module = turbonax_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_opts_mod },
        },
    });

    const wf = b.addWriteFiles();
    _ = wf.addCopyFile(kit_root.path(b, "mlx.version"), "mlx.version");
    const entry = wf.add("dylib.zig",
        \\comptime {
        \\    @import("mlx_serve").dylib.exportManifest(@import("plugin"), @embedFile("mlx.version"));
        \\}
        \\
    );
    const lib_mod = b.createModule(.{
        .root_source_file = entry,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve_raw },
            .{ .name = "plugin", .module = root },
        },
    });
    const lib = b.addLibrary(.{
        .name = "qwen4_hint8",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    lib.linker_allow_shlib_undefined = true;
    b.installArtifact(lib);

    // Semantic-only check rooted at the exact same entry module and exports as the served dylib.
    // Because this Compile step is never installed (getEmittedBin is not requested), Zig passes
    // -fno-emit-bin: all reachable plugin and Quicksilver code is type-checked with no link or GPU.
    const check_lib = b.addLibrary(.{
        .name = "qwen4_hint8-check",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    check_lib.linker_allow_shlib_undefined = true;
    const check_step = b.step("check", "Type-check the served plugin library without emitting a binary");
    check_step.dependOn(&check_lib.step);

    const cfg_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("config.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "mlx_serve", .module = mlx_serve },
                .{ .name = "mlx_c", .module = mlx_c },
                .{ .name = "turbonax", .module = turbonax_mod },
            },
        }),
    });
    const test_step = b.step("test", "Run config.zig MLX-free tests");
    test_step.dependOn(&b.addRunArtifact(cfg_test).step);

    const mlx_free_tests = b.addTest(.{
        .name = "mlx-free-test",
        .root_module = root,
        .filters = &mlx_free_filters,
    });
    mlx_free_tests.linker_allow_shlib_undefined = true;
    const mlx_free = b.step("mlx-free-test", "Run MLX-free unit tests");
    mlx_free.dependOn(test_step);
    mlx_free.dependOn(&b.addRunArtifact(mlx_free_tests).step);

    addGpuTests(b, target, optimize, mlx_serve, mlx_c, turbonax_mod, qs_mod, qs_opts_mod, mlx_lib, gpu_filter_opt);
    addQsEngineTarget(b, target, optimize, has_quicksilver, mlx_serve_raw, mlx_c, qs_mod, tnx_opt);
}

/// Standalone zero-MLX Quicksilver `qs_engine_v1` / `mlx_serve_engine_v1` dylib (`libqwen4_hint8_qs.dylib`),
/// pure-Zig `RoundSession` scheduler unit tests (`qs-spec-test`), and plain zero-MLX `dlopen` ABI &
/// fail-closed contract test (`qs-engine-test`).
fn addQsEngineTarget(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    has_quicksilver: bool,
    mlx_serve_raw: *std.Build.Module,
    mlx_c: *std.Build.Module,
    qs_mod: *std.Build.Module,
    tnx_opt: ?[]const u8,
) void {
    const qs_step = b.step("qs-engine", "Build zero-MLX Quicksilver qs_engine_v1 dylib (requires -Dquicksilver=true)");
    const qs_spec_test_step = b.step("qs-spec-test", "Run pure-Zig RoundSession scheduler unit tests (uses kit rounds.zig + qpk-installed mtp_lookup.zig)");
    const qs_cpu_test_step = b.step("qs-cpu-test", "Run pure-Zig CPU tests (qs_engine_abi, qs_sampler, qs_inbox, spec_session; works with -Dquicksilver=false)");
    const qs_test_step = b.step("qs-engine-test", "Run CPU tests + plain zero-MLX dlopen ABI test on libqwen4_hint8_qs.dylib");

    const mlx_serve_spec_opt = b.option(
        []const u8,
        "mlx-serve-spec",
        "Path to qpk-installed mlx_serve_spec package (default: .quickpack/libs/mlx_serve_spec)",
    );
    const mtp_lookup_path: std.Build.LazyPath = if (mlx_serve_spec_opt) |sp|
        .{ .cwd_relative = b.pathJoin(&.{ sp, "src/engines/mlx/spec/mtp_lookup.zig" }) }
    else
        b.path(".quickpack/libs/mlx_serve_spec/src/engines/mlx/spec/mtp_lookup.zig");

    const qs_engine_abi_opt = b.option(
        []const u8,
        "qs-engine-abi",
        "Path to qpk-installed quicksilver_engine_abi package (default: .quickpack/libs/quicksilver_engine_abi)",
    );
    const engine_abi_path: std.Build.LazyPath = if (qs_engine_abi_opt) |ap|
        .{ .cwd_relative = b.pathJoin(&.{ ap, "packages/quickengine/src/engine_abi.zig" }) }
    else
        b.path(".quickpack/libs/quicksilver_engine_abi/packages/quickengine/src/engine_abi.zig");

    const qs_engine_abi_mod = b.createModule(.{
        .root_source_file = engine_abi_path,
        .target = target,
        .optimize = optimize,
    });

    // Direct 0-MLX import of the kit's `sdk/spec/rounds.zig` (via `mlx_serve_raw.spec.rounds`)
    // + `qpk`-installed `mtp_lookup.zig`.
    const mtp_lookup_mod = b.createModule(.{
        .root_source_file = mtp_lookup_path,
        .target = target,
        .optimize = optimize,
    });
    const spec_session_test = b.addTest(.{
        .name = "qs-spec-session-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec_session.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "mlx_serve", .module = mlx_serve_raw },
                .{ .name = "mtp_lookup", .module = mtp_lookup_mod },
            },
        }),
    });
    const run_spec_test = b.addRunArtifact(spec_session_test);
    qs_spec_test_step.dependOn(&run_spec_test.step);

    // Pure-Zig CPU unit tests for single-owner `qs_engine_abi`, `qs_sampler.zig`, and `qs_inbox.zig`.
    const sampler_test = b.addTest(.{
        .name = "qs-sampler-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/qs_sampler.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qs_engine_abi", .module = qs_engine_abi_mod },
            },
        }),
    });
    const run_sampler_test = b.addRunArtifact(sampler_test);

    const inbox_test = b.addTest(.{
        .name = "qs-inbox-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/qs_inbox.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qs_engine_abi", .module = qs_engine_abi_mod },
            },
        }),
    });
    const run_inbox_test = b.addRunArtifact(inbox_test);

    const abi_test = b.addTest(.{
        .name = "qs-engine-abi-test",
        .root_module = qs_engine_abi_mod,
    });
    const run_abi_test = b.addRunArtifact(abi_test);

    qs_cpu_test_step.dependOn(&run_abi_test.step);
    qs_cpu_test_step.dependOn(&run_sampler_test.step);
    qs_cpu_test_step.dependOn(&run_inbox_test.step);
    qs_cpu_test_step.dependOn(&run_spec_test.step);

    if (!has_quicksilver) {
        const fail = b.addFail("qs-engine requires -Dquicksilver=true");
        qs_step.dependOn(&fail.step);
        qs_test_step.dependOn(&fail.step);
        return;
    }

    const qs_only_opts = b.addOptions();
    qs_only_opts.addOption(bool, "has_quicksilver", true);
    qs_only_opts.addOption(bool, "zero_mlx_only", true);
    const qs_only_opts_mod = qs_only_opts.createModule();

    const bridge_noop = b.createModule(.{
        .root_source_file = b.path("src/quicksilver_bridge_noop.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "mlx_serve_raw", .module = mlx_serve_raw }},
    });

    const mlx_serve_qs = b.createModule(.{
        .root_source_file = b.path("src/sdk_mlx_wrap.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver_bridge", .module = bridge_noop },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_only_opts_mod },
        },
    });

    const turbonax_qs = resolveTurbonax(b, tnx_opt, mlx_serve_qs, target, optimize) orelse return;

    const qs_engine_mod = b.createModule(.{
        .root_source_file = b.path("qs_engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve_qs },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "turbonax", .module = turbonax_qs },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_only_opts_mod },
            .{ .name = "mtp_lookup", .module = mtp_lookup_mod },
            .{ .name = "qs_engine_abi", .module = qs_engine_abi_mod },
        },
    });

    if (target.result.os.tag == .macos) {
        for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| qs_engine_mod.linkFramework(f, .{});
    }

    // Built WITHOUT `linker_allow_shlib_undefined = true` so the linker proves at build time
    // that ZERO `_mlx_*` / `libmlx` / `libmlxc` symbols leak into `libqwen4_hint8_qs.dylib`.
    const qs_lib = b.addLibrary(.{
        .name = "qwen4_hint8_qs",
        .linkage = .dynamic,
        .root_module = qs_engine_mod,
    });
    const install_qs = b.addInstallArtifact(qs_lib, .{});
    qs_step.dependOn(&install_qs.step);

    // Plain zero-MLX Zig test binary that dlopens `libqwen4_hint8_qs.dylib` and verifies ABI + probe + fail-closed open/submit.
    const dlopen_opts = b.addOptions();
    dlopen_opts.addOptionPath("dylib_path", qs_lib.getEmittedBin());
    const dlopen_test = b.addTest(.{
        .name = "qs-engine-dlopen-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/qs_engine_dlopen_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "qs_dlopen_test_opts", .module = dlopen_opts.createModule() },
                .{ .name = "qs_engine_abi", .module = qs_engine_abi_mod },
            },
        }),
    });
    const run_dlopen = b.addRunArtifact(dlopen_test);
    run_dlopen.step.dependOn(&install_qs.step);
    qs_test_step.dependOn(&run_abi_test.step);
    qs_test_step.dependOn(&run_sampler_test.step);
    qs_test_step.dependOn(&run_inbox_test.step);
    qs_test_step.dependOn(&run_spec_test.step);
    qs_test_step.dependOn(&run_dlopen.step);
}

const QuicksilverModules = struct {
    qs_mod: *std.Build.Module,
    bridge_mod: *std.Build.Module,
};

/// Quicksilver runtime + bridge modules: consumes `quicksilver`'s single-owner module graph via
/// `build.zig.zon` `lazyDependency` (overridable offline with `--fork=<relative path>`) when
/// `-Dquicksilver=true` is supplied; clean zero-overhead stub + `src/quicksilver_bridge_noop.zig` otherwise.
fn buildQuicksilverModules(
    b: *std.Build,
    has_quicksilver: bool,
    precompile_metal: ?bool,
    verify_readonly_inputs: ?bool,
    mlx_serve_raw: *std.Build.Module,
    mlx_c: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?QuicksilverModules {
    if (!has_quicksilver) {
        const wf_qs = b.addWriteFiles();
        const stub_src = wf_qs.add("quicksilver_stub.zig", "pub const has_quicksilver: bool = false;\n");
        const stub_mod = b.createModule(.{
            .root_source_file = stub_src,
            .target = target,
            .optimize = optimize,
        });
        const bridge = b.createModule(.{
            .root_source_file = b.path("src/quicksilver_bridge_noop.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "mlx_serve_raw", .module = mlx_serve_raw }},
        });
        return .{ .qs_mod = stub_mod, .bridge_mod = bridge };
    }
    const qs_dep = (if (precompile_metal) |pm|
        if (verify_readonly_inputs) |vri|
            b.lazyDependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = pm,
                .@"verify-readonly-inputs" = vri,
            })
        else
            b.lazyDependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = pm,
            })
    else if (verify_readonly_inputs) |vri|
        b.lazyDependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
            .@"verify-readonly-inputs" = vri,
        })
    else
        b.lazyDependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
        })) orelse return null;
    const qs_mod = qs_dep.module("quicksilver");
    const tnx_nax_int8 = turbonaxNaxInt8(b, qs_dep, target, optimize) orelse return null;
    const bridge = b.createModule(.{
        .root_source_file = b.path("src/quicksilver_bridge.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve_raw", .module = mlx_serve_raw },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_nax_int8", .module = tnx_nax_int8 },
        },
    });
    return .{ .qs_mod = qs_mod, .bridge_mod = bridge };
}

/// TurboNAX's Quicksilver group `turbonax_nax_int8` from the `build.zig.zon` pin (also with `-Dturbonax=<path>`),
/// built on this plugin's Quicksilver so that the bridge's tensors and encoder have one type.
fn turbonaxNaxInt8(
    b: *std.Build,
    qs_dep: *std.Build.Dependency,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?*std.Build.Module {
    const tnx_dep = b.lazyDependency("turbonax", .{ .target = target, .optimize = optimize }) orelse return null;
    const mod = tnx_dep.module("turbonax_nax_int8");
    mod.addImport("quicksilver", qs_dep.module("quicksilver"));
    mod.addImport("quickgroup_fusion", qs_dep.module("quickgroup_fusion"));
    mod.import_table.get("turbonax_fusion_generated").?.addImport("quicksilver", qs_dep.module("quicksilver"));
    return mod;
}

/// TurboNAX: `-Dturbonax=<path>` first, then the URL + hash pin in `build.zig.zon`.
fn resolveTurbonax(
    b: *std.Build,
    tnx_opt: ?[]const u8,
    mlx_serve: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) ?*std.Build.Module {
    const tnx_root: std.Build.LazyPath = if (tnx_opt) |tp|
        .{ .cwd_relative = tp }
    else
        (b.lazyDependency("turbonax", .{ .target = target, .optimize = optimize }) orelse return null).path("");

    return b.createModule(.{
        .root_source_file = tnx_root.path(b, "src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = mlx_serve }},
    });
}

const mlx_free_filters = [_][]const u8{
    "qwen4_hint8:",
    "mtp:",
};

const gpu_filters = [_][]const u8{
    "gpu-q4h8:",
};

fn addGpuTests(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mlx_serve: *std.Build.Module,
    mlx_c: *std.Build.Module,
    turbonax_mod: *std.Build.Module,
    qs_mod: *std.Build.Module,
    qs_opts_mod: *std.Build.Module,
    mlx_lib_opt: ?[]const u8,
    gpu_filter_opt: ?[]const u8,
) void {
    const run_step = b.step("gpu-test", "Run HINT8 GPU tests against server MLX: -Dmlx-lib=<dir>");
    const build_step = b.step("gpu-test-build", "Compile HINT8 GPU tests: -Dmlx-lib=<dir>");
    const mlx_lib = mlx_lib_opt orelse {
        const fail = b.addFail("gpu-test needs -Dmlx-lib=<directory holding libmlx.dylib and libmlxc.dylib>");
        run_step.dependOn(&fail.step);
        build_step.dependOn(&fail.step);
        return;
    };
    const mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "mlx_serve", .module = mlx_serve },
            .{ .name = "mlx_c", .module = mlx_c },
            .{ .name = "turbonax", .module = turbonax_mod },
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "qs_options", .module = qs_opts_mod },
        },
    });
    mod.addLibraryPath(.{ .cwd_relative = mlx_lib });
    mod.addRPath(.{ .cwd_relative = mlx_lib });
    mod.linkSystemLibrary("mlxc", .{});
    mod.linkSystemLibrary("mlx", .{});
    if (mod.resolved_target.?.result.os.tag == .macos) {
        for ([_][]const u8{ "CoreFoundation", "IOKit" }) |f| mod.linkFramework(f, .{});
    }
    const active_filters: []const []const u8 = if (gpu_filter_opt) |f| blk: {
        const s = b.allocator.alloc([]const u8, 1) catch @panic("oom");
        s[0] = f;
        break :blk s;
    } else &gpu_filters;
    const t = b.addTest(.{
        .name = "gpu-test",
        .root_module = mod,
        .filters = active_filters,
    });
    run_step.dependOn(&b.addRunArtifact(t).step);
    build_step.dependOn(&b.addInstallArtifact(t, .{}).step);
}
