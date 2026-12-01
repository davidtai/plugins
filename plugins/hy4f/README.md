# hy4f

Serves Tencent Hy4-flash (`model_type` `hy_v4_flash`) as a text model. The forward is this plugin's. An EXL3 pack
(OpensourceWTF/Hy4-flash-exl3, codebook mcg, or turboderp/Hy4-flash-exl3 sc_2.00bpw repacked, codebook mul1) runs its
projections and routed experts through the turboexl3_hy4f quant plugin, which must be installed beside it. The pack's
codebook (`quantization_config.codebook`) is read at the parse; the fused finishes decode with it. An exllamav3 pack
that names another codebook, or none, is refused.

    scripts/build.sh hy4f                               # from the repo root: the MLX-free tests, then ReleaseFast
    zig build gpu-test -Dmlx-lib=<dir>                  # in the plugin's folder, against the server's MLX (libmlx, libmlxc)
    zig build check                                     # the dylib and every GPU test analysed, nothing run

Apple GPUs with the tensor units (M5 class) run the fast paths. Elsewhere, and with `MLX_ENABLE_TF32=0`, those paths
decline and the composed MLX ops run.

## Requirements

- mlx-serve 26.11.3 or later, with the native drafter hook (`SpecHooks.native_drafter`, a native round on the engine's
  cache that the host settles after the round, `Forward.settles_round`; on a host without it the drafter stays off),
  the plugin ABI's prefill options (`BillFlags.cp_stride_on_chunk`, `BillFlags.prefill_keep_cache`) and its request
  price (`BillFlags.prices_request`). The plugin's bill asks for both prefill options, so the server needs no extra
  flags or environment words for them. It gives the request's byte rates (KV and ring rows, the slot's state at a
  position, one prompt forward's and one decode step's working set) and the engine counts the rows, positions and
  copies. The server hands it the stream kind it serves on and serves its f32 KV rows at every `--kv-quant`.
- turboexl3 (davidtai/turboexl3) at the line build.zig.zon names; turboexl3_hy4f pins the same line.

## What it runs

- The 4-stream hyper-connections, gated MLA with one learned sink per head on a latent KV cache, the compressed indexer
  past 2048 keys, the 512-key sliding layers, the latent 512-expert MoE and the Engram memories (read from the pack's
  tables on the SSD through a 256 MiB LRU).
- The pack's DFly2 drafter, where the pack carries one (`dfly.safetensors`), as the engine's native drafter: rounds of
  5 drafts, for greedy requests (`step`, the drafter's argmax accept) and sampled ones (`verify` and `finish`: the
  engine accepts the drafts, point masses, under the request's sampling). A pack without one runs the engine's PLD.
- One configuration, `config.Options.served`: the fused paths for the prompt and decode (hyper-connections, sparse
  attention and its kernels, the indexer's kernels and kept group keys, kv_b as stored, the fused EXL3 finishes with
  pg2, the fp16 router, the Engram's kernels and read-ahead, the drafter's kernels). It has no environment switches.
  Each fused path is proved against the composed MLX op chain it replaces, in the GPU tests: bit for bit where the path
  keeps the words, within the float64 reference's bar where it reorders a sum.

`HY4F_DUMP=<dir>` (with `HY4F_DUMP_EVERY=1` and `HY4F_DUMP_LAYERS=<list>`) writes a forward's hidden states and logits
to a folder, for comparing two builds byte for byte. It is a diagnostic and costs one check a forward when unset.

The Engram store's keep-warm read (`src/engram/store.zig`, on by default; `HY4F_ENGRAM_WARM=0` turns it off for a
diagnosis): while forwards run, one table row is read into the store's own buffer whenever no read has ended for 20 ms,
so the SSD does not idle between a decode's rounds. It moves no value the forward reads.

## Lossy options (not exact, off by default)

The served default is exact. An option trades exactness for prefill speed; it is read at load, and any value other
than those below refuses the load by name. It prints a line at load.

- `HY4F_PF_KVB_HALF=1`: kv_b's absorb and un-absorb at prompt rows (the tile kernel) take fp16 operands instead of
  TF32-rounded f32, with f32 accumulation (`Hy4fPfFlag`). Needs the tile kernel (on by default).

## Tests

- `zig build mlx-free-test` (plugin.json's `test_step`): the parse, the cache layout, the bill, the float64 reference's
  own checks and the Engram, indexer and kv_b host logic.
- `zig build gpu-test -Dmlx-lib=<dir>`: the forward against the float64 reference on the GPU, then each fused path
  against the composed chain with its planted-fault red checks, in several processes (TF32 off and on, the kept group
  keys on, the fused finishes on at load). `-Dgpu-filter=<text>` runs only the tests whose names hold the text.
- `zig build t3-test -Dmlx-lib=<dir>`: turboexl3's own suite over this plugin's SDK (`TURBOEXL3_GPU=1` runs its GPU
  tests).

Tested on Apple M5 Max, 128 GB.
