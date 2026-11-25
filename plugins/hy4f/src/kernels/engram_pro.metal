// The Engram's prologue (`Opts.gemv`, src/engram/fused.zig): a forward's rows to the lookup's embedding,
// emb[t, n * HD + j] = rms(v[t, n, :])[j] * n_head[n, j] with v[t, n, j] = bf16(lut[codes[u, j]] * scales[u]) widened,
// u = slot[t * N + n]: `layer.applyRows`' op chain (take, mul, the bf16 round trip, take, square, mean, + eps, rsqrt,
// mul, mul) in one launch, bit for bit: each elementwise step is MLX's op (the f32 products, the bf16 cast as MLX's
// round to nearest even, sgemv_bf16), and the sum of squares is MLX's own row sum in MLX's order
// (mlx/backend/metal/reduce.cpp `row_reduce_general_dispatch`, kernels/reduction/reduce_row.h@c69303b0):
// - HD <= 64 (`row_reduce_small`, one thread a row): `thread_reduce`, blocks of 4 then the rest, each added to the
//   running total (total = x + total from 0);
// - 64 < HD <= 512 (`row_reduce_simple` at 32 rows and more, `row_reduce_looped` below; one simdgroup a row): lane l
//   adds the squares of its 4 consecutive elements l * 4 .. (`per_thread_row_reduce`, blocks of 128 then the
//   remainder), then `simd_sum`. The looped kernel's `0 + total` changes no sum of squares (never -0).
// Then mean = sum * (1 / HD) (MLX's `mean`), + eps, precise::rsqrt, x * r, then * n_head. No product is fused into an
// add (contract off), as MLX's separate ops round each.
// Inputs: codes uint8 [U, HD], scales f32 [U], slot uint32 [T * N], lut f32 [256], n_head f32 [N, HD], consts f32
// (`fused.consts`: [0] eps, [1] 1 / HD). Output emb f32 [T, N * HD]. Ints: N heads, HD head dim (at most 512), FAULT
// (the tests' planted defect; 0 served). One simdgroup a (token, head): grid T * N * 32 threads, threadgroups of 32.
#pragma clang fp contract(off)
constexpr uint NC = uint(N);
constexpr uint HDC = uint(HD);
const uint head = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint n = head % NC;
const uint u = slot[head];
const device uchar* row = codes + ulong(u) * HDC;
const float sc = scales[u];
float ss;
if (HDC <= 64u) {
    // row_reduce_small: one thread's sequential sum (every lane makes the same one)
    float total = 0.0f;
    for (uint b = 0; b < HDC / 4u; ++b) {
        float vals[4];
        SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) {
            const float e = sgemv_bf16(lut[row[b * 4u + j]] * sc);
            vals[j] = e * e;
        }
        SGEMV_UNROLL for (uint j = 0; j < 4u; ++j) total = vals[FAULT == 1 ? 3u - j : j] + total;
    }
    for (uint i = (HDC / 4u) * 4u; i < HDC; ++i) {
        const float e = sgemv_bf16(lut[row[i]] * sc);
        total = e * e + total;
    }
    ss = total;
} else {
    // per_thread_row_reduce over 32 lanes, 4 reads each, then simd_sum
    constexpr uint BLOCKS = HDC / 128u;
    constexpr uint EXTRA = HDC - BLOCKS * 128u;
    float total = 0.0f;
    for (uint b = 0; b < BLOCKS; ++b) {
        SGEMV_UNROLL for (uint i = 0; i < 4u; ++i) {
            const float e = sgemv_bf16(lut[row[b * 128u + lane * 4u + (FAULT == 1 ? 3u - i : i)]] * sc);
            total = e * e + total;
        }
    }
    const uint index = lane * 4u;
    // FAULT 1 (another sum order): each group of four reads added last to first
    if (index + 4u <= EXTRA) {
        SGEMV_UNROLL for (uint i = 0; i < 4u; ++i) {
            const uint ii = FAULT == 1 ? 3u - i : i;
            const float e = sgemv_bf16(lut[row[BLOCKS * 128u + index + ii]] * sc);
            total = e * e + total;
        }
    } else {
        for (uint i = 0; index + i < EXTRA; ++i) {
            const float e = sgemv_bf16(lut[row[BLOCKS * 128u + index + i]] * sc);
            total = e * e + total;
        }
    }
    ss = simd_sum(total);
}
const float r = metal::precise::rsqrt(ss * consts[1] + consts[0]);
for (uint j = lane; j < HDC; j += 32u) {
    const float e = sgemv_bf16(lut[row[j]] * sc);
    emb[ulong(head) * HDC + j] = (e * r) * n_head[n * HDC + j];
}
