# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) sparse MQA attention over per-query top-k key indices.

Each threadgroup is one (query, 16-head group). The 16 query heads that share
the single KV head are the rows of one 16-row tensor-unit tile, two
simdgroups split the 256-wide head dim, and the threadgroup walks the query's
own top-k key indices 32 keys per step with an online fp32 softmax, so the
selected K/V rows are read in place instead of gathered into a copy.
"""

import functools

import mlx.core as mx

HEAD_DIM = 256
HEADS_PER_TILE = 16

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_SOURCE = r"""
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 32;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int hg = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const int H = params[2];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int h0 = hg * 16 + fm;
    const int h1 = h0 + 8;

    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* sel = idx + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      of1[i] = 0.0f;
      of2[i] = 0.0f;
      of3[i] = 0.0f;
    }
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    int nrow[4];
    int ncol[2][4];
    auto fetch = [&](int s0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        nrow[r] = sel[s0 + 16 * (r >> 1) + fm + 8 * (r & 1)];
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          ncol[f][j] = sel[s0 + 16 * f + fn + j];
        }
      }
    };
    fetch(0);

    for (int s0 = 0; s0 < TOPK; s0 += SB) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(clamp(nrow[r], 0, kL - 1));
      }
      bool vis[2][4];
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          vis[f][j] = ncol[f][j] >= 0 && ncol[f][j] <= p && ncol[f][j] < kL;
        }
      }
      if (s0 + SB < TOPK) {
        fetch(s0 + SB);
      }

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = *(const device vec<bfloat, 8>*)(qp1 + 32 * jj);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow[0] * skl + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow[1] * skl + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow[2] * skl + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow[3] * skl + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) {
        s[0][i] = s_ct[i];
        s[1][i] = s_ct[8 + i];
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh];
        const threadgroup float* peer = xchg[1 - dh];
        UNROLL for (short i = 0; i < 8; ++i) {
          mine[lane * 8 + i] = s[f][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) {
          s[f][i] += peer[lane * 8 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = vis[f][j];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float m = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float new_max = max(max_s[i], m);
        float rs = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
            rs += s[f][4 * i + j];
          }
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        factor[i] = fast::exp2(max_s[i] - new_max);
        max_s[i] = new_max;
        sum_s[i] = sum_s[i] * factor[i] + rs;
      }
      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0];
            of0[8 * h + 4 + j] *= factor[1];
            of1[8 * h + j] *= factor[0];
            of1[8 * h + 4 + j] *= factor[1];
            of2[8 * h + j] *= factor[0];
            of2[8 * h + 4 + j] *= factor[1];
            of3[8 * h + j] *= factor[0];
            of3[8 * h + 4 + j] *= factor[1];
          }
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<half, 8> hi;
        vec<half, 8> lo;
        UNROLL for (short i = 0; i < 8; ++i) {
          hi[i] = half(s[f][i]);
          lo[i] = half(s[f][i] - float(hi[i]));
        }
        UNROLL for (short i = 0; i < 8; ++i) {
          pa_ct[i] = hi[i];
          pa_ct[8 + i] = lo[i];
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            vb_ct[16 + j] = ra[j];
            vb_ct[20 + j] = rb[j];
            vb_ct[24 + j] = ra[4 + j];
            vb_ct[28 + j] = rb[4 + j];
          }
          if (id == 0) {
            pv_op.run(pa_ct, vb_ct, of0);
          } else if (id == 2) {
            pv_op.run(pa_ct, vb_ct, of1);
          } else if (id == 4) {
            pv_op.run(pa_ct, vb_ct, of2);
          } else {
            pv_op.run(pa_ct, vb_ct, of3);
          }
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * H + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        vec<bfloat, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) {
            e0 = of0[4 * i + j];
            e1 = of0[8 + 4 * i + j];
          } else if (jj == 1) {
            e0 = of1[4 * i + j];
            e1 = of1[8 + 4 * i + j];
          } else if (jj == 2) {
            e0 = of2[4 * i + j];
            e1 = of2[8 + 4 * i + j];
          } else {
            e0 = of3[4 * i + j];
            e1 = of3[8 + 4 * i + j];
          }
          w[j] = bfloat(e0 * rr);
          w[4 + j] = bfloat(e1 * rr);
        }
        *(device vec<bfloat, 8>*)(o + 32 * jj) = w;
      }
    }
"""


@functools.lru_cache(maxsize=None)
def _kernel():
    return mx.fast.metal_kernel(
        name="ml5_sparse_mqa_nax",
        input_names=["q", "k", "v", "idx", "params", "scale"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
        ensure_row_contiguous=False,
    )


def supports(
    queries: mx.array, keys: mx.array, values: mx.array, topk_idx: mx.array
) -> bool:
    """Whether the tensor-unit kernel takes this sparse MQA call."""
    return (
        queries.shape[0] == 1
        and keys.shape[1] == 1
        and queries.shape[1] % HEADS_PER_TILE == 0
        and queries.shape[-1] == HEAD_DIM
        and values.shape[-1] == HEAD_DIM
        and queries.dtype == mx.bfloat16
        and keys.dtype == mx.bfloat16
        and topk_idx.shape[-1] % 32 == 0
    )


def sparse_mqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    topk_idx: mx.array,
    scale: float,
) -> mx.array:
    """Attention of ``queries`` [1, H, L, 256] over their own top-k keys.

    ``keys``/``values`` are [1, 1, kL, 256] (strided cache views allowed),
    ``topk_idx`` [1, L, topk] key positions; query row ``i`` sits at absolute
    position ``kL - L + i`` and sees a selected key only at or before it.
    Returns [1, H, L, 256].
    """
    n_heads, q_len = queries.shape[1], queries.shape[2]
    kv_len = keys.shape[2]
    topk = topk_idx.shape[-1]
    idx = mx.contiguous(topk_idx.reshape(q_len, topk).astype(mx.int32))
    params = mx.array([kv_len - q_len, kv_len, n_heads], dtype=mx.int32)
    (out,) = _kernel()(
        inputs=[queries, keys, values, idx, params, mx.array([scale], dtype=mx.float32)],
        template=[("TOPK", topk)],
        grid=(q_len * 64, n_heads // HEADS_PER_TILE, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, q_len, n_heads, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out.transpose(0, 2, 1, 3)
