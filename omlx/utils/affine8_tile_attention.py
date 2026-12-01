# SPDX-License-Identifier: Apache-2.0
"""Causal attention of a few rows at the end of a long history (speculative verify, short tails) over the affine8 KV
cache, on the Metal 4 tensor ops.

Design credit: Splash (https://github.com/incoai/splash, Apache-2.0), runtime/metal/kernels/common/paged_attention_tile.h
(splash_paged_attention_tile, splash_attention_page_softmax) and the history split of kernels/prefill/paged_attention.metal.
This is an independent re-implementation of that design for oMLX's layout; no Splash code is compiled or linked.

One tile: a threadgroup (256 threads, 8 simdgroups) owns one KV head and a block of rows, fused with the GQA group of that
KV head into one [M, D] block of bf16 query rows (M = rows x G, padded to a multiple of 8). Per 64-key page: S = Q . K (MPP
matmul2d, bf16 queries x int8 keys, fp32 scores), stored to threadgroup memory; a few lanes per fused row apply the key
scale, run the online softmax (the running output is rescaled only when some row max grew), fold the value scale into P
and store P as bf16; then O += P . V (MPP, fp32 accumulator). K and V are read in place through the strided views
``update_and_fetch`` returns. The history is split across threadgroups so the few rows fill the GPU; the splits of a
tile write their partials with their row max and sum, and a combine kernel merges them.

oMLX affine8 cache: Hadamard-rotated, signed int8 codes (uint32 words viewed as int8), one scale per (token, KV head),
token-major K and V. Queries come in rotated; the output is fp32 in the rotated space.
"""

from functools import cache

import mlx.core as mx

D = 256
PAGE = 64
MAX_FUSED_ROWS = (
    48  # rows x G per tile; more no longer keeps the accumulator in registers
)
MAX_SPLITS = 64
MIN_SPLIT_PAGES = 16
THREADGROUPS_PER_CORE = 8
TWO_ROW_MIN_PAGES_PER_CORE = 100

HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

namespace affine8_tile {

// q: the tile's fused bf16 query rows (M x D).
// kb / vb: the KV head's codes, token stride kts / vts bytes, T tokens. ksp / vsp: the KV head's scales, token stride sst.
// Rows of the tile sit at positions first_pos .. first_pos + valid - 1 of a causal history; fused row f is row f / G.
// The tile reads pages [page_lo, page_hi) of the pages it can see and writes its output to out (M x D): normalized
// (NORM), or, for a split, unnormalized with its row max and sum.
template <int G, int ROWS, int M, int D, int N, int LPR, typename ST, bool NORM>
METAL_FUNC void tile(
    const device bfloat* q,
    const device int8_t* kb, int kts, const device int8_t* vb, int vts, int T,
    const device ST* ksp, const device ST* vsp, int sst,
    device float* out, device float* stats_m, device float* stats_l,
    int first_pos, int valid, int page_lo, int page_hi, float sm_scale,
    threadgroup float* scores, threadgroup bfloat* probs,
    threadgroup float* row_max, threadgroup float* row_sum, threadgroup float* prev,
    threadgroup atomic_uint* rescale, uint tid) {
  constexpr int TPL = N / LPR;   // tokens per lane
  static_assert(N == LPR * TPL && TPL % 4 == 0, "lanes span a page");
  static_assert(LPR * M <= 256, "softmax lanes fit the threadgroup");
  static_assert(M % 8 == 0 && ROWS * G <= M, "padded tile");

  const int pages = (first_pos + valid + N - 1) / N;

  // Softmax lane geometry.
  const uint fr = tid / LPR;
  const uint column = (tid % LPR) * TPL;
  const bool lane = tid < uint(LPR * M);
  int limit = 0;                                 // causal end of this fused row; 0 for padding
  if (lane && int(fr) / G < valid) limit = first_pos + int(fr) / G + 1;
  if (tid < uint(M)) { row_max[tid] = -INFINITY; row_sum[tid] = 0.0f; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using QT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
  using KT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
  using SCT = tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
  using PT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
  using OT = tensor<device float, dextents<int, 2>, tensor_inline>;
  QT qt((device bfloat*)q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  KT kt((device int8_t*)kb, dextents<int, 2>{D, T}, array<int, 2>{1, kts});
  KT vt((device int8_t*)vb, dextents<int, 2>{D, T}, array<int, 2>{1, vts});
  SCT st(scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  PT pt(probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});

  constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  auto v0 = vt.template slice<D, N>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
  const bool full = uint(running.get_capacity()) * 256u == uint(M * D);
  for (ushort i = 0; i < running.get_capacity(); ++i)
    if (full || running.is_valid_element(i)) running[i] = 0.0f;

  const int page_end = min(pages, page_hi);
  for (int page = page_lo; page < page_end; ++page) {
    const int t0 = page * N;
    auto kp = kt.template slice<D, N>(0, t0);
    auto sc = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    qk.run(q0, kp, sc);
    sc.store(st.template slice<N, M>(0, 0));
    if (tid == 0) atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane) {
      const int token = t0 + int(column);
      threadgroup const float4* s4 = reinterpret_cast<threadgroup const float4*>(scores + fr * N + column);
      float s[TPL];
      for (int q = 0; q < TPL / 4; ++q) {
        float4 x = s4[q] * sm_scale;
        s[4 * q] = x.x; s[4 * q + 1] = x.y; s[4 * q + 2] = x.z; s[4 * q + 3] = x.w;
      }
      for (int j = 0; j < TPL; ++j) s[j] = token + j < limit ? s[j] * float(ksp[(token + j) * sst]) : -INFINITY;
      float lmax = -INFINITY;
      for (int j = 0; j < TPL; ++j) lmax = max(lmax, s[j]);
      for (int o = 1; o < LPR; o <<= 1) lmax = max(lmax, simd_shuffle_xor(lmax, ushort(o)));
      const float pmax = row_max[fr];
      const float nmax = max(pmax, lmax);
      float p[TPL]; float lsum = 0.0f;
      for (int j = 0; j < TPL; ++j) { p[j] = token + j < limit ? fast::exp(s[j] - nmax) : 0.0f; lsum += p[j]; }
      for (int o = 1; o < LPR; o <<= 1) lsum += simd_shuffle_xor(lsum, ushort(o));
      if (column == 0) {
        const float scale = (nmax == -INFINITY || nmax == pmax) ? 1.0f : fast::exp(pmax - nmax);
        prev[fr] = scale;
        row_sum[fr] = row_sum[fr] * scale + lsum;
        row_max[fr] = nmax;
        if (scale != 1.0f) atomic_store_explicit(rescale, 1u, memory_order_relaxed);
      }
      threadgroup vec<bfloat, 4>* p4 = reinterpret_cast<threadgroup vec<bfloat, 4>*>(probs + fr * N + column);
      for (int q = 0; q < TPL / 4; ++q) {
        const int b = 4 * q;
        float4 pp;
        for (int e = 0; e < 4; ++e)
          pp[e] = token + b + e < limit ? p[b + e] * float(vsp[(token + b + e) * sst]) : 0.0f;
        p4[q] = vec<bfloat, 4>(pp);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
      for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!full && !running.is_valid_element(i)) continue;
        auto c = running.get_multidimensional_index(i);
        running[i] *= prev[c[1]];
      }
    }
    auto vp = vt.template slice<D, N>(0, t0);
    pv.run(p0, vp, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // A whole history normalizes here; a split leaves that to the combine, which also weighs it.
  if constexpr (NORM) {
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      if (!full && !running.is_valid_element(i)) continue;
      auto c = running.get_multidimensional_index(i);
      running[i] /= row_sum[c[1]];   // padding rows (sum 0) are dropped by the caller
    }
  }
  OT ot(out, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(ot.template slice<D, M>(0, 0));
  if (!NORM && tid < uint(M)) { stats_m[tid] = row_max[tid]; stats_l[tid] = row_sum[tid]; }
}

// Pages [lo, hi) of split s of S: the history pages (wholly before the rows) in equal shares; the last split also
// takes the pages of the rows themselves.
inline int2 split_pages(int history_pages, int s, int S) {
  const int lo = (history_pages * s) / S;
  const int hi = s + 1 < S ? (history_pages * (s + 1)) / S : (1 << 30);
  return int2(lo, hi);
}

}  // namespace affine8_tile
"""

# Grid: x = 256 threads per split (neighbouring threadgroups read neighbouring pages of one KV head), y = row tile,
# z = KV head. prm: n (rows), T (keys), split count. K, V and their scales are the cache views [1, Hk, T, ...], read
# through their strides.
_ENTRY = r"""
  constexpr int M = {M};
  alignas(16) threadgroup float scores[M * {N}];
  alignas(16) threadgroup bfloat probs[M * {N}];
  threadgroup float row_max[M];
  threadgroup float row_sum[M];
  threadgroup float prev[M];
  threadgroup atomic_uint rescale;
  const int s = int(threadgroup_position_in_grid.x);
  const uint ti = threadgroup_position_in_grid.y;
  const uint kvh = threadgroup_position_in_grid.z;
  const uint kv_heads = threadgroups_per_grid.z;
  const int n = prm[0], T = prm[1], S = prm[2];
  const uint tiles = threadgroups_per_grid.y;
  const int committed = T - n;                   // the rows are the last n keys
  const int first_pos = committed + int(ti) * {ROWS};
  const int valid = min({ROWS}, n - int(ti) * {ROWS});
  const int2 pr = affine8_tile::split_pages(committed / {N}, s, S);
  const ulong fused = (ulong(kvh) * tiles + ti) * M;   // the tile's first fused row
  const ulong rows_all = ulong(kv_heads) * tiles * M;
  const int kts = int(kc_strides[2]) * int(sizeof(kc[0]));
  const int vts = int(vc_strides[2]) * int(sizeof(vc[0]));
  const device int8_t* kb = reinterpret_cast<const device int8_t*>(kc) + ulong(kvh) * ulong(kc_strides[1]) * sizeof(kc[0]);
  const device int8_t* vb = reinterpret_cast<const device int8_t*>(vc) + ulong(kvh) * ulong(vc_strides[1]) * sizeof(vc[0]);
  affine8_tile::tile<{G}, {ROWS}, M, 256, {N}, {LPR}, {ST}, {NORM}>(
      reinterpret_cast<const device bfloat*>(q) + fused * 256,
      kb, kts, vb, vts, T,
      ks + ulong(kvh) * ulong(ks_strides[1]), vs + ulong(kvh) * ulong(vs_strides[1]), int(ks_strides[2]),
      out + (ulong(s) * rows_all + fused) * 256,
      sm + ulong(s) * rows_all + fused, sl + ulong(s) * rows_all + fused,
      first_pos, valid, pr.x, pr.y, scl[0],
      scores, probs, row_max, row_sum, prev, &rescale, thread_index_in_threadgroup);
"""

# Merge the splits' partials (unnormalized, with their row max and sum) into [1, H, n, D]: thread (d, fused row, tile of a
# KV head). prm: S, n, tiles.
_COMBINE = r"""
  const uint d = thread_position_in_grid.x;
  const uint f = thread_position_in_grid.y;
  const uint ht = thread_position_in_grid.z;
  const int S = prm[0], n = prm[1], tiles = prm[2];
  const int kvh = int(ht) / tiles, ti = int(ht) % tiles;
  const int r = int(f) / {G}, g = int(f) % {G};
  const int row = ti * {ROWS} + r;
  if (r >= {ROWS} || row >= n) return;
  const ulong R = ulong(threads_per_grid.z) * {M};
  const ulong fr = ulong(ht) * {M} + f;
  float top = -INFINITY;
  for (int s = 0; s < S; ++s) top = max(top, sm[ulong(s) * R + fr]);
  float acc = 0.0f, den = 0.0f;
  for (int s = 0; s < S; ++s) {
    const ulong b = ulong(s) * R + fr;
    const float w = sl[b] > 0.0f ? fast::exp(sm[b] - top) : 0.0f;
    den += w * sl[b];
    acc += w * part[b * 256 + d];
  }
  y[(ulong(kvh * {G} + g) * n + row) * 256 + d] = den > 0.0f ? acc / den : 0.0f;
"""

# bf16 queries [1, H, n, D] -> KV-head-major fused rows [Hk][tiles][M][D], zero padded: one simdgroup per fused row.
_LAYOUT = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint f = threadgroup_position_in_grid.y;
  const uint ht = threadgroup_position_in_grid.z;
  const int n = prm[0], tiles = prm[1];
  const int kvh = int(ht) / tiles, ti = int(ht) % tiles;
  const int r = int(f) / {G}, g = int(f) % {G};
  const int row = ti * {ROWS} + r;
  device bfloat* dst = fq + (ulong(ht) * {M} + f) * 256 + lane * 8;
  if (r >= {ROWS} || row >= n) {
    for (int j = 0; j < 8; ++j) dst[j] = bfloat(0.0f);
    return;
  }
  const device bfloat* src = q + (ulong(kvh * {G} + g) * n + row) * 256 + lane * 8;
  for (int j = 0; j < 8; ++j) dst[j] = src[j];
"""


def _fill(src, **kw):
    for k, v in kw.items():
        src = src.replace("{" + k + "}", str(v))
    return src


@cache
def _kernel(g, rows, m, scale_type, norm):
    lpr = 4 if 4 * m <= 256 else 2
    return mx.fast.metal_kernel(
        name=f"omlx_affine8_tile_g{g}_r{rows}_m{m}_{scale_type}_n{int(norm)}",
        input_names=["q", "kc", "ks", "vc", "vs", "prm", "scl"],
        output_names=["out", "sm", "sl"],
        header=HEADER,
        source=_fill(
            _ENTRY,
            G=g,
            ROWS=rows,
            M=m,
            N=PAGE,
            LPR=lpr,
            ST=scale_type,
            NORM="true" if norm else "false",
        ),
        ensure_row_contiguous=False,
    )


@cache
def _combine_kernel(g, rows, m):
    return mx.fast.metal_kernel(
        name=f"omlx_affine8_tile_combine_g{g}_r{rows}_m{m}",
        input_names=["part", "sm", "sl", "prm"],
        output_names=["y"],
        source=_fill(_COMBINE, G=g, ROWS=rows, M=m),
    )


@cache
def _layout_kernel(g, rows, m):
    return mx.fast.metal_kernel(
        name=f"omlx_affine8_tile_layout_g{g}_r{rows}_m{m}",
        input_names=["q", "prm"],
        output_names=["fq"],
        source=_fill(_LAYOUT, G=g, ROWS=rows, M=m),
    )


def tile_rows(n: int, group: int) -> int:
    """Rows per tile for ``n`` rows and a GQA group of ``group`` query heads."""
    return max(1, min(n, MAX_FUSED_ROWS // group))


def verify_splits(
    tokens: int, groups: int, cores: int | None, *, rows: int
) -> int | None:
    """Choose splits per tile, or return None to use native attention. Groups count KV heads times row tiles."""
    pages = -(-tokens // PAGE)
    if rows == 2 and (not cores or pages * groups < TWO_ROW_MIN_PAGES_PER_CORE * cores):
        return None
    by_pages = max(1, pages // MIN_SPLIT_PAGES)
    if rows == 3 and cores and by_pages * groups < cores:
        by_pages = min(2 * by_pages, pages)
    by_cores = -(-THREADGROUPS_PER_CORE * cores // groups) if cores else MAX_SPLITS
    return max(1, min(by_pages, by_cores, MAX_SPLITS))


def verify(rq, keys, values, scale, *, split):
    """Causal attention of rotated bf16 queries [1, H, n, 256] (the last n keys) over affine8 states (indices
    [1, Hk, T, 64] uint32, norms [1, Hk, T], the strided views ``update_and_fetch`` returns are fine); fp32 output
    [1, H, n, 256] in the rotated space."""
    _, heads, n, dim = rq.shape
    kv_heads = int(keys.indices.shape[1])
    tokens = int(keys.indices.shape[2])
    assert dim == D and n <= tokens
    group = heads // kv_heads
    rows = tile_rows(n, group)
    m = (rows * group + 7) // 8 * 8
    tiles = -(-n // rows)
    (fq,) = _layout_kernel(group, rows, m)(
        inputs=[
            mx.contiguous(rq.astype(mx.bfloat16)),
            mx.array([n, tiles], dtype=mx.int32),
        ],
        grid=(32, m, kv_heads * tiles),
        threadgroup=(32, 1, 1),
        output_shapes=[(kv_heads * tiles * m * D,)],
        output_dtypes=[mx.bfloat16],
    )
    scale_type = "half" if keys.norms.dtype == mx.float16 else "float"
    rows_all = kv_heads * tiles * m
    out, row_max, row_sum = _kernel(group, rows, m, scale_type, split == 1)(
        inputs=[
            fq,
            keys.indices,
            keys.norms,
            values.indices,
            values.norms,
            mx.array([n, tokens, split], dtype=mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        grid=(256 * split, tiles, kv_heads),
        threadgroup=(256, 1, 1),
        output_shapes=[(split, rows_all, D), (split, rows_all), (split, rows_all)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    if split > 1:
        (y,) = _combine_kernel(group, rows, m)(
            inputs=[out, row_max, row_sum, mx.array([split, n, tiles], dtype=mx.int32)],
            grid=(D, m, kv_heads * tiles),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, heads, n, D)],
            output_dtypes=[mx.float32],
        )
        return y
    out = out.reshape(kv_heads, tiles, m, D)[:, :, : rows * group]
    out = out.reshape(kv_heads, tiles * rows, group, D)[:, :n]
    return out.transpose(0, 2, 1, 3).reshape(1, heads, n, D)
