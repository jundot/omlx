# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) QSA main attention, one query per threadgroup.

Qwen4-Exp QSA lets every query attend its own top-512 four-token key blocks
plus the zero-to-three token causal tail. Each threadgroup here is one
(query, KV head): its 8 or 12 grouped heads are the rows of one 16-row
tensor-unit tile (the rest idle) and two simdgroups split the head dim (MLX
attention_nax_dsplit organization: each owns 128 of the 256 dims of Q K^T and
of P V, and they add their partial scores through threadgroup memory). The
threadgroup walks the query's ascending selection list 8 blocks (32 keys) per
step, then its tail block, so every step is exactly the query's own keys: no
block unions, no per-row masks (only tail tokens past the query and the slots
past the list are -inf).

Throughput: the key loop is latency bound, so the kernel keeps its register
and threadgroup-memory footprint small for occupancy: Q is re-read from
device memory (L1) each step instead of held in registers, S and O live in
persistent tensor-unit cooperative tensors (no per-MMA operand copies),
tensor ops are 16x32x32 (Q K^T over 32 head dims; P V with the fp16 hi and lo
pieces of P packed along K), and O is only rescaled when a row max changed.

Numerics: scores are bf16 x bf16 products accumulated in fp32 and
the online softmax runs in fp32. The tensor unit truncates a float operand to
tf32, so ``P @ V`` takes the fp32 probabilities as two fp16 pieces, hi =
fp16(P) and lo = fp16(P - hi), whose sum is P within 2^-24 absolute (the size
of P's own fp32 rounding); the softmax denominator uses the fp32 P. Only the
fp32 summation grouping differs from the native kernel.
"""

from __future__ import annotations

import functools
import logging

import mlx.core as mx

logger = logging.getLogger(__name__)

# How P (fp32 probabilities) enters the P @ V tensor-unit MMA (see module doc):
#   "half2" (default): fp16 hi + fp16 lo pieces, |error| <= 2^-24 per probability.
#   "bf16x3": three bf16 pieces (8+8+8 mantissa bits), fp32-exact for normal P;
#             slower (three 16x32x16 P V ops per fragment instead of one 16x32x32).
PV_MODE = "half2"
_PV_MODES = {
    "half2": (mx.float16, 2),
    "bf16x3": (mx.bfloat16, 3),
}
HEAD_DIM = 256
COMPRESS = 4
TOPK = 512


@functools.lru_cache(maxsize=None)
def nax_available() -> bool:
    """The kernel is built for the tensor units; other GPUs keep the native kernel."""
    try:
        from omlx.custom_kernels.nax import is_nax_available

        return bool(is_nax_available())
    except Exception:
        return False


_ATTN_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_ATTN_SOURCE = r"""
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // Tensor-unit fragments (MLX NAX layout): each lane holds rows (fm, fm + 8)
    // x columns (fn .. fn + 3) of a 16x16 fragment. Rows are the GQA heads of
    // one KV head (rows GQA..15 idle); columns of S are keys.
    constexpr int D = 256;
    constexpr int TDH = 8;      // 16-wide head-dim fragments per half
    constexpr int SB = 8;       // blocks (4 tokens each) per step: 32 keys
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);        // valid selected blocks
    const int ntail = p + 1 - (complete << 2);   // 0..3 tail tokens
    const int U = nsel + (ntail > 0 ? 1 : 0);    // blocks: selection, then tail
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;             // row fm + 8 is a real head
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    // Strides (elements): q [1, H, Lq, D], k/v [1, KVH, kL, D]; the last dim is
    // contiguous and rows are 16-byte aligned. Head dims are permuted per lane:
    // fragment pair (2j, 2j + 1) covers the 8 contiguous dims 32 j + 2 fn .. + 7
    // (the first four in fragment 2j) of Q/K and of V/O, so one 16-byte load
    // feeds both fragments. Q and K share the permutation (only the Q K^T
    // summation order changes); O undoes V's at the store.
    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const short fcol = 2 * fn;
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + dh * 128 + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + dh * 128 + fcol;
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    // Cooperative tensors: element 8 c + i is element i of the c-th 16x16
    // fragment along K (left) / along (K, N) (right) / along N (destination).
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    // O over this half of D: of<j> holds dim fragments (2 j, 2 j + 1).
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

    // Step metadata, prefetched one step ahead: the block of each key row this
    // lane loads (keys 16 (r / 2) + fm + 8 (r % 2) -> slot key / 4) and the
    // number of visible tokens of this lane's S column block (slot 4 f + fn / 4).
    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      // The tail block can extend up to three rows past kL: those keys are
      // masked, but P = 0 must never meet unwritten V (0 * NaN = NaN), so
      // they re-read the last valid row instead.
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = uint(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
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

      // Add the other half's partial scores, one 16-key fragment at a time.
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

      // Scale and mask: this lane's columns fn..fn+3 of fragment f are the four
      // tokens of one block; the first nvis of them are visible.
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const bool ok = j < nvis[f];
          s[f][j] = ok ? s[f][j] * scale2 : -INFINITY;
          s[f][4 + j] = ok ? s[f][4 + j] * scale2 : -INFINITY;
        }
      }
      // Online softmax per row (rows fm and fm + 8 of the fragments).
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
      // O *= factor (exact no-op when every factor of the simdgroup is 1).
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
      // O += P V over this half of D (V fragments are [16 keys x 16 dims]).
      // The tensor unit takes P as PV_TERMS pieces of type PT whose sum is P;
      // two pieces are packed along K into one 16x32x32 op.
      UNROLL for (short f = 0; f < 2; ++f) {
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f] * svl + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (krow[2 * f + 1] * svl + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            if (PV_K == 32) {
              vb_ct[16 + j] = ra[j];
              vb_ct[20 + j] = rb[j];
              vb_ct[24 + j] = ra[4 + j];
              vb_ct[28 + j] = rb[4 + j];
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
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
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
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
def _attn_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention",
        input_names=["q", "k", "v", "sel", "params", "scale"],
        output_names=["out"],
        source=_ATTN_SOURCE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
) -> mx.array:
    """QSA main attention for ``queries`` [1, H, Lq, 256] at absolute rows
    ``q_offset ..``, K/V [1, 2, kL, 256], chronological ``selected_blocks``
    [1, Lq, 512]. Returns [1, Lq, H, 256].

    Q/K/V may be strided views (cache buffers with spare capacity, sequence
    slices) but their head dim must be contiguous and 16-byte aligned, as for
    the native kernel.
    """

    lq = queries.shape[2]
    kl = keys.shape[2]
    gqa = queries.shape[1] // keys.shape[1]
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    params = mx.array([q_offset, kl], dtype=mx.int32)
    (out,) = _attn_kernel()(
        inputs=[
            queries,
            keys,
            values,
            sel,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
        ],
        grid=(lq * 64, keys.shape[1], 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, lq, queries.shape[1], HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out


_NVFP4_PLAIN_HEADER = r"""
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

inline half qsa_e2m1_to_half(uint nib) {
    half v = as_type<half>(ushort((nib & 7u) << 9)) * 16384.0h;
    return (nib & 8u) ? -v : v;
}

inline half qsa_e4m3_pos_to_half(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return half(NAN);
    }
    return as_type<half>(ushort((bits & 127u) << 7)) * 256.0h;
}

inline float qsa_e4m3_scale_14(uchar bits) {
    return float(as_type<half>(ushort((bits & 127u) << 7))) * 4194304.0f;
}

inline float qsa_nvfp4_mag_raw(uint nib) {
    const float mag = float(as_type<half>(ushort((nib & 7u) << 9)));
    return (nib & 8u) ? -mag : mag;
}

inline uchar qsa_f32_to_e4m3_pos(float x) {
    if (x < 0.015625f) {
        uint m = uint(rint(x * 512.0f));
        m = clamp(m, 1u, 8u);
        return uchar(m == 8u ? 0x08u : m);
    }
    uint u = as_type<uint>(x);
    int e_fp8 = int((u >> 23) & 0xFFu) - 120;
    uint mant = u & 0x7FFFFFu;
    uint lsb = (mant >> 20) & 1u;
    uint sticky = mant & 0x7FFFFu;
    uint inc = ((mant & 0x80000u) != 0u && (sticky != 0u || lsb != 0u)) ? 1u : 0u;
    uint code = ((uint(e_fp8) << 3) | (mant >> 20)) + inc;
    return uchar(min(code, 0x7Eu));
}
"""


_QUANTIZE_NVFP4_QAT_SOURCE = r"""
    const uint gid = thread_position_in_grid.x;
    const uint num_groups = uint(x_shape[0]);
    if (gid >= num_groups) {
        return;
    }
    const device T* src = x + size_t(gid) * 16;
    float g[16];
    float amax = 0.0f;
    bool bad = false;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float v = float(src[i]);
        g[i] = v;
        if (isnan(v) || isinf(v)) {
            bad = true;
        } else {
            amax = max(amax, fabs(v));
        }
    }
    const uchar sb = bad
        ? uchar(0x7Fu)
        : qsa_f32_to_e4m3_pos(clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f));
    const float s = float(qsa_e4m3_pos_to_half(sb));
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float a = fabs(g[i]);
        const uint code =
            uint(a > 0.25f * s)
            + uint(a >= 0.75f * s)
            + uint(a > 1.25f * s)
            + uint(a >= 1.75f * s)
            + uint(a > 2.5f * s)
            + uint(a >= 3.5f * s)
            + uint(a > 5.0f * s);
        const uint sign = (as_type<uint>(g[i]) >> 31) & 1u;
        const uint nib = code | (sign << 3);
        if (i < 8) {
            w0 |= nib << (4 * i);
        } else {
            w1 |= nib << (4 * (i - 8));
        }
    }
    out_w[size_t(gid) * 2 + 0] = w0;
    out_w[size_t(gid) * 2 + 1] = w1;
    out_s[size_t(gid)] = sb;
"""


@functools.cache
def _quantize_nvfp4_qat_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_quantize_nvfp4_qat",
        input_names=["x"],
        output_names=["out_w", "out_s"],
        header=_NVFP4_PLAIN_HEADER,
        source=_QUANTIZE_NVFP4_QAT_SOURCE,
        ensure_row_contiguous=True,
    )


def quantize_nvfp4_qat(x: mx.array) -> tuple[mx.array, mx.array]:
    """Quantize ``x`` [..., D] (D % 16 == 0) to vLLM-exact QAT NVFP4 (gs=16).

    Matches vLLM ``qsa_nvfp4._store_qat_row`` bit for bit: per-16-value E4M3FN
    block scale clamped to ``[2^-9, 448.0]`` (no global scale, no bias) and
    round-to-nearest-even E2M1 nibble packing compatible with
    ``mx.dequantize(..., group_size=16, bits=4, mode="nvfp4")``.
    """

    if x.ndim < 1 or int(x.shape[-1]) % 16 != 0:
        raise ValueError(
            f"quantize_nvfp4_qat requires last dim divisible by 16, got {x.shape}"
        )
    dim = int(x.shape[-1])
    out_w_shape = (*x.shape[:-1], dim // 8)
    out_s_shape = (*x.shape[:-1], dim // 16)
    num_groups = x.size // 16
    if num_groups == 0:
        return (
            mx.zeros(out_w_shape, dtype=mx.uint32),
            mx.zeros(out_s_shape, dtype=mx.uint8),
        )
    if not mx.metal.is_available() or x.dtype not in (
        mx.bfloat16,
        mx.float16,
        mx.float32,
    ):
        return mx.quantize(x, group_size=16, bits=4, mode="nvfp4")
    flat = x.reshape(num_groups, 16)
    tg = min(256, num_groups)
    grid_x = ((num_groups + tg - 1) // tg) * tg
    out_w, out_s = _quantize_nvfp4_qat_kernel()(
        inputs=[flat],
        template=[("T", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(num_groups, 2), (num_groups,)],
        output_dtypes=[mx.uint32, mx.uint8],
    )
    return out_w.reshape(out_w_shape), out_s.reshape(out_s_shape)


_QUANTIZE_KV_NVFP4_FUSED_SOURCE = r"""
    const uint gid = thread_position_in_grid.x;
    const uint is_v = thread_position_in_grid.y;
    const uint B = uint(k_shape[0]);
    const uint H = uint(k_shape[1]);
    const uint S = uint(k_shape[2]);
    const uint D = uint(k_shape[3]);
    const uint G = D >> 4;
    const uint total = B * H * S * G;
    if (gid >= total) {
        return;
    }
    const uint g_idx = gid % G;
    uint tmp = gid / G;
    const uint s_idx = tmp % S;
    tmp /= S;
    const uint h_idx = tmp % H;
    const uint b_idx = tmp / H;

    const device T* src;
    device uint32_t* dst_w;
    device uchar* dst_s;
    if (is_v == 0u) {
        const size_t in_off =
            size_t(b_idx) * size_t(k_strides[0])
            + size_t(h_idx) * size_t(k_strides[1])
            + size_t(s_idx) * size_t(k_strides[2])
            + size_t(g_idx) * 16;
        src = k + in_off;
        dst_w = kw + size_t(gid) * 2;
        dst_s = ks + size_t(gid);
    } else {
        const size_t in_off =
            size_t(b_idx) * size_t(v_strides[0])
            + size_t(h_idx) * size_t(v_strides[1])
            + size_t(s_idx) * size_t(v_strides[2])
            + size_t(g_idx) * 16;
        src = v + in_off;
        dst_w = vw + size_t(gid) * 2;
        dst_s = vs + size_t(gid);
    }

    float vals[16];
    float amax = 0.0f;
    bool bad = false;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float val = float(src[i]);
        vals[i] = val;
        if (isnan(val) || isinf(val)) {
            bad = true;
        } else {
            amax = max(amax, fabs(val));
        }
    }
    const uchar sb = bad
        ? uchar(0x7Fu)
        : qsa_f32_to_e4m3_pos(clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f));
    const float sc = float(qsa_e4m3_pos_to_half(sb));
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    UNROLL for (int i = 0; i < 16; ++i) {
        const float a = fabs(vals[i]);
        const uint code =
            uint(a > 0.25f * sc)
            + uint(a >= 0.75f * sc)
            + uint(a > 1.25f * sc)
            + uint(a >= 1.75f * sc)
            + uint(a > 2.5f * sc)
            + uint(a >= 3.5f * sc)
            + uint(a > 5.0f * sc);
        const uint sign = (as_type<uint>(vals[i]) >> 31) & 1u;
        const uint nib = code | (sign << 3);
        if (i < 8) {
            w0 |= nib << (4 * i);
        } else {
            w1 |= nib << (4 * (i - 8));
        }
    }
    dst_w[0] = w0;
    dst_w[1] = w1;
    dst_s[0] = sb;
"""


@functools.cache
def _quantize_kv_nvfp4_fused_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_quantize_kv_nvfp4_fused",
        input_names=["k", "v"],
        output_names=["kw", "ks", "vw", "vs"],
        header=_NVFP4_PLAIN_HEADER,
        source=_QUANTIZE_KV_NVFP4_FUSED_SOURCE,
        ensure_row_contiguous=False,
    )


def quantize_kv_nvfp4_fused(
    k: mx.array, v: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Quantize K and V [B, H, S, D] in one launch without transposing views.

    Reads arbitrary outer strides (e.g., ``transpose(0, 2, 1, 3)`` outputs of
    ``v_proj``) directly as long as the last dim is contiguous and divisible
    by 16. Outputs are bit-exact with calling ``quantize_nvfp4_qat`` on K and V.
    """
    if (
        k.ndim != 4
        or v.shape != k.shape
        or k.dtype != v.dtype
        or int(k.shape[-1]) % 16 != 0
        or not mx.metal.is_available()
        or k.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        kw, ks = quantize_nvfp4_qat(k)
        vw, vs = quantize_nvfp4_qat(v)
        return kw, ks, vw, vs
    B, H, S, D = (int(x) for x in k.shape)
    out_w_shape = (B, H, S, D // 8)
    out_s_shape = (B, H, S, D // 16)
    num_groups = B * H * S * (D // 16)
    if num_groups == 0:
        return (
            mx.zeros(out_w_shape, dtype=mx.uint32),
            mx.zeros(out_s_shape, dtype=mx.uint8),
            mx.zeros(out_w_shape, dtype=mx.uint32),
            mx.zeros(out_s_shape, dtype=mx.uint8),
        )
    tg = min(256, num_groups)
    grid_x = ((num_groups + tg - 1) // tg) * tg
    kw, ks, vw, vs = _quantize_kv_nvfp4_fused_kernel()(
        inputs=[k, v],
        template=[("T", k.dtype)],
        grid=(grid_x, 2, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[out_w_shape, out_s_shape, out_w_shape, out_s_shape],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint32, mx.uint8],
    )
    return kw, ks, vw, vs


_ATTN_NVFP4_SOURCE = r"""
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // On-chip QAT NVFP4 (group_size=16, E2M1 + E4M3FN) dequantization of K/V:
    //   w: [1, KVH, kL, 32] uint32 (8 E2M1 nibbles per uint32)
    //   s: [1, KVH, kL, 16] uint8  (16 E4M3FN block scales per 256 dims)
    // Each lane's 8-element fragment load (fcol = 2 * fn in {0, 8, 16, 24})
    // lies entirely inside a single 16-dim NVFP4 group; each simdgroup's 128
    // dims own 8 contiguous scale bytes loaded once per step via vec<uchar, 8>.
    constexpr int D = 256;
    constexpr int TDH = 8;
    constexpr int SB = 8;
    constexpr int PV_K = PV_TERMS == 2 ? 32 : 16;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = kvh * GQA + fm;
    const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

    const int64_t sqh = int64_t(q_strides[1]), sql = int64_t(q_strides[2]);
    const int64_t kw_row_words = int64_t(k_w_strides[2]);
    const int64_t vw_row_words = int64_t(v_w_strides[2]);
    const int64_t sks = int64_t(k_s_strides[2]);
    const int64_t svs = int64_t(v_s_strides[2]);
    const short fcol = 2 * fn;
    const short fword = fcol >> 3;
    const short fg = fcol >> 4;

    const device uint32_t* kw_base = (const device uint32_t*)k_w
        + int64_t(kvh) * int64_t(k_w_strides[1]) + dh * 16 + fword;
    const device uint32_t* vw_base = (const device uint32_t*)v_w
        + int64_t(kvh) * int64_t(v_w_strides[1]) + dh * 16 + fword;
    const device uchar* ks_base = (const device uchar*)k_s
        + int64_t(kvh) * int64_t(k_s_strides[1]) + dh * 8;
    const device uchar* vs_base = (const device uchar*)v_s
        + int64_t(kvh) * int64_t(v_s_strides[1]) + dh * 8;
    const device bfloat* qp0 = (const device bfloat*)q + int64_t(h0) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + int64_t(h1) * sqh + int64_t(tq) * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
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

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      int64_t krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = int64_t(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) {
        fetch((step + 1) * SB);
      }

      // S = Q K^T over this half of D with on-chip NVFP4 dequantization.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const short lg = 2 * jj + fg;
        const float ks0 = qsa_e4m3_scale_14(ks_base[krow[0] * sks + lg]);
        const float ks1 = qsa_e4m3_scale_14(ks_base[krow[1] * sks + lg]);
        const float ks2 = qsa_e4m3_scale_14(ks_base[krow[2] * sks + lg]);
        const float ks3 = qsa_e4m3_scale_14(ks_base[krow[3] * sks + lg]);
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
        const uint32_t p0 = kw_base[krow[0] * kw_row_words + 4 * jj];
        const uint32_t p1 = kw_base[krow[1] * kw_row_words + 4 * jj];
        const uint32_t p2 = kw_base[krow[2] * kw_row_words + 4 * jj];
        const uint32_t p3 = kw_base[krow[3] * kw_row_words + 4 * jj];
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = qb[j];
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = qb[4 + j];
          const uint sh_lo = uint(4 * j);
          const uint sh_hi = uint(16 + 4 * j);
          kb_ct[j] = qsa_nvfp4_unpack_bf16(p0 >> sh_lo, ks0);
          kb_ct[4 + j] = qsa_nvfp4_unpack_bf16(p1 >> sh_lo, ks1);
          kb_ct[8 + j] = qsa_nvfp4_unpack_bf16(p2 >> sh_lo, ks2);
          kb_ct[12 + j] = qsa_nvfp4_unpack_bf16(p3 >> sh_lo, ks3);
          kb_ct[16 + j] = qsa_nvfp4_unpack_bf16(p0 >> sh_hi, ks0);
          kb_ct[20 + j] = qsa_nvfp4_unpack_bf16(p1 >> sh_hi, ks1);
          kb_ct[24 + j] = qsa_nvfp4_unpack_bf16(p2 >> sh_hi, ks2);
          kb_ct[28 + j] = qsa_nvfp4_unpack_bf16(p3 >> sh_hi, ks3);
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
          const bool ok = j < nvis[f];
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
        vec<PT, 8> pc[PV_TERMS];
        {
          vec<float, 8> rest = s[f];
          UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
            UNROLL for (short i = 0; i < 8; ++i) {
              const PT piece = PT(rest[i]);
              pc[tt][i] = piece;
              rest[i] -= float(piece);
            }
          }
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const short lg = id + fg;
          const float vs0 = qsa_e4m3_scale_14(vs_base[krow[2 * f] * svs + lg]);
          const float vs1 = qsa_e4m3_scale_14(vs_base[krow[2 * f + 1] * svs + lg]);
          const uint32_t pa_v = vw_base[krow[2 * f] * vw_row_words + 2 * id];
          const uint32_t pb_v = vw_base[krow[2 * f + 1] * vw_row_words + 2 * id];
          UNROLL for (short j = 0; j < 4; ++j) {
            const uint sh_lo = uint(4 * j);
            const uint sh_hi = uint(16 + 4 * j);
            const bfloat ra_lo = qsa_nvfp4_unpack_bf16(pa_v >> sh_lo, vs0);
            const bfloat rb_lo = qsa_nvfp4_unpack_bf16(pb_v >> sh_lo, vs1);
            const bfloat ra_hi = qsa_nvfp4_unpack_bf16(pa_v >> sh_hi, vs0);
            const bfloat rb_hi = qsa_nvfp4_unpack_bf16(pb_v >> sh_hi, vs1);
            vb_ct[j] = ra_lo;
            vb_ct[4 + j] = rb_lo;
            vb_ct[8 + j] = ra_hi;
            vb_ct[12 + j] = rb_hi;
            if (PV_K == 32) {
              vb_ct[16 + j] = ra_lo;
              vb_ct[20 + j] = rb_lo;
              vb_ct[24 + j] = ra_hi;
              vb_ct[28 + j] = rb_hi;
            }
          }
          UNROLL for (short tt = 0; tt < PV_TERMS; tt += PV_K / 16) {
            UNROLL for (short i = 0; i < 8; ++i) {
              pa_ct[i] = pc[tt][i];
              if (PV_K == 32) {
                pa_ct[8 + i] = pc[tt + 1][i];
              }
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
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if (i == 1 && !r1_ok) {
        continue;
      }
      const float rr = 1.0f / sum_s[i];
      device bfloat* o = (device bfloat*)out + (size_t(tq) * (2 * GQA) + (i == 0 ? h0 : h1)) * D + dh * 128 + fcol;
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


_ATTN_NVFP4_HEADER = _ATTN_HEADER + r"""
inline float qsa_e4m3_scale_14(uchar bits) {
    if ((bits & 0x7Fu) == 0x7Fu) {
        return NAN;
    }
    return float(as_type<half>(ushort((bits & 127u) << 7))) * 4194304.0f;
}

inline bfloat qsa_nvfp4_unpack_bf16(uint nib, float s_14) {
    const float mag = float(as_type<half>(ushort((nib & 7u) << 9)));
    return bfloat(((nib & 8u) ? -s_14 : s_14) * mag);
}
"""


@functools.cache
def _attn_nvfp4_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_nax_query_attention_nvfp4",
        input_names=[
            "q",
            "k_w",
            "k_s",
            "v_w",
            "v_s",
            "sel",
            "params",
            "scale",
        ],
        output_names=["out"],
        source=_ATTN_NVFP4_SOURCE,
        header=_ATTN_NVFP4_HEADER,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention_nvfp4(
    queries: mx.array,
    keys: tuple[mx.array, mx.array],
    values: tuple[mx.array, mx.array],
    selected_blocks: mx.array,
    *,
    q_offset: int,
    scale: float | None = None,
) -> mx.array:
    """QSA main attention with on-chip QAT NVFP4 (group_size=16) K/V dequantization.

    ``queries`` [1, H, Lq, 256] (bf16), ``keys``/``values`` are 2-tuples
    ``(w [1, 2, kL, 32] uint32, s [1, 2, kL, 16] uint8)``, chronological
    ``selected_blocks`` [1, Lq, 512]. Returns [1, Lq, H, 256].
    """

    k_w, k_s = keys
    v_w, v_s = values
    lq = queries.shape[2]
    kvh = k_w.shape[1]
    kl = k_w.shape[2]
    if kvh != 2 or k_w.shape[-1] != 32 or k_s.shape[-1] != 16:
        raise ValueError(
            "sparse_gqa_attention_nvfp4 requires KVH=2, HEAD_DIM=256, group_size=16, bits=4"
        )
    if (
        v_w.shape != k_w.shape
        or v_s.shape != k_s.shape
        or k_s.shape[:3] != k_w.shape[:3]
    ):
        raise ValueError("sparse_gqa_attention_nvfp4 K/V packed shapes mismatch")
    if (
        queries.dtype != mx.bfloat16
        or k_w.dtype != mx.uint32
        or v_w.dtype != mx.uint32
        or k_s.dtype != mx.uint8
        or v_s.dtype != mx.uint8
    ):
        raise ValueError(
            "sparse_gqa_attention_nvfp4 requires bf16 queries, uint32 weights, and uint8 scales"
        )
    gqa = queries.shape[1] // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = selected_blocks.reshape(lq, TOPK)
    if sel.dtype != mx.int32:
        sel = sel.astype(mx.int32)
    sel = mx.contiguous(sel)
    pt, terms = _PV_MODES[PV_MODE]
    params = mx.array([q_offset, kl], dtype=mx.int32)
    (out,) = _attn_nvfp4_kernel()(
        inputs=[
            queries,
            k_w,
            k_s,
            v_w,
            v_s,
            sel,
            params,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("GQA", gqa),
            ("TOPK", TOPK),
            ("PT", pt),
            ("PV_TERMS", terms),
        ],
        grid=(lq * 64, kvh, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, lq, queries.shape[1], HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out


_DECODE_NVFP4_PASS1_SOURCE = r"""
    // Fused split-K decode over gathered NVFP4 K/V rows (no BF16 gather buffer).
    // Threadgroup: (32, GQA, 1); Grid: (KVH * 32, GQA, BLOCKS).
    // Lane simd_lid owns elements [8 * simd_lid .. +7], matching 1 uint32 word
    // and 1 E4M3FN scale byte (simd_lid >> 1).
    constexpr int D = 256;
    const int kv_head_idx = int(threadgroup_position_in_grid.x);
    const int local_h = int(thread_position_in_threadgroup.y);
    const int block_idx = int(threadgroup_position_in_grid.z);
    const int q_head_idx = GQA * kv_head_idx + local_h;
    const uint simd_lid = thread_position_in_threadgroup.x;
    const int M = int(sel_shape[1]);

    const int64_t kw_row_words = int64_t(k_w_strides[2]);
    const int64_t vw_row_words = int64_t(v_w_strides[2]);
    const int64_t sks = int64_t(k_s_strides[2]);
    const int64_t svs = int64_t(v_s_strides[2]);

    const device uint32_t* kw_base = (const device uint32_t*)k_w
        + int64_t(kv_head_idx) * int64_t(k_w_strides[1]) + simd_lid;
    const device uint32_t* vw_base = (const device uint32_t*)v_w
        + int64_t(kv_head_idx) * int64_t(v_w_strides[1]) + simd_lid;
    const device uchar* ks_base = (const device uchar*)k_s
        + int64_t(kv_head_idx) * int64_t(k_s_strides[1]) + (simd_lid >> 1);
    const device uchar* vs_base = (const device uchar*)v_s
        + int64_t(kv_head_idx) * int64_t(v_s_strides[1]) + (simd_lid >> 1);

    const float sc = scale[0];
    const int64_t q_base = int64_t(q_head_idx) * int64_t(q_strides[1]) + int64_t(simd_lid) * 8;
    float qv[8];
    float ov[8];
    UNROLL for (int i = 0; i < 8; ++i) {
        qv[i] = sc * float(q[q_base + i]);
        ov[i] = 0.0f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    for (int step = block_idx; step < M; step += BLOCKS) {
        const int64_t row = int64_t(sel[step]);
        const uint32_t kp = kw_base[row * kw_row_words];
        const float ks = qsa_e4m3_scale_14(ks_base[row * sks]);
        float dot = 0.0f;
        UNROLL for (int i = 0; i < 8; ++i) {
            dot += qv[i] * qsa_nvfp4_mag_raw(kp >> (4 * i));
        }
        float score = simd_sum(dot * ks);

        const float new_max = max(max_score, score);
        const float factor = (max_score > -1e37f) ? fast::exp(max_score - new_max) : 0.0f;
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_score;

        const uint32_t vp = vw_base[row * vw_row_words];
        const float wv = exp_score * qsa_e4m3_scale_14(vs_base[row * svs]);
        UNROLL for (int i = 0; i < 8; ++i) {
            ov[i] = ov[i] * factor + wv * qsa_nvfp4_mag_raw(vp >> (4 * i));
        }
    }

    if (simd_lid == 0) {
        sums[q_head_idx * BLOCKS + block_idx] = sum_exp;
        maxs[q_head_idx * BLOCKS + block_idx] = max_score;
    }
    const size_t p_off = (size_t(q_head_idx) * BLOCKS + size_t(block_idx)) * D + size_t(simd_lid) * 8;
    UNROLL for (int i = 0; i < 8; ++i) {
        partials[p_off + i] = ov[i];
    }
"""

_DECODE_NVFP4_PASS2_SOURCE = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int D = 256;
    constexpr int ELEM = D / BD;

    thread float o[ELEM] = {0.0f};
    threadgroup float outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int q_head = int(threadgroup_position_in_grid.x);

    const device float* pp = partials + (size_t(q_head) * BLOCKS + size_t(simd_gid)) * D
        + size_t(simd_lid) * ELEM;
    const device float* sp = sums + size_t(q_head) * BLOCKS;
    const device float* mp = maxs + size_t(q_head) * BLOCKS;

    float max_score = -FLT_MAX;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.0f;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float m = mp[simd_lid + BN * b];
        const float factor = (m > -1e37f) ? fast::exp(m - max_score) : 0.0f;
        sum_exp += factor * sp[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float m = mp[simd_gid + BN * b];
        const float factor = (m > -1e37f) ? fast::exp(m - max_score) : 0.0f;
        const device float* pb = pp + size_t(b * BN) * D;
        UNROLL for (int i = 0; i < ELEM; ++i) {
            o[i] += factor * pb[i];
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    UNROLL for (int i = 0; i < ELEM; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]) * inv_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        device T* dst = out + size_t(q_head) * D + size_t(simd_gid) * ELEM;
        UNROLL for (int i = 0; i < ELEM; ++i) {
            dst[i] = static_cast<T>(o[i]);
        }
    }
"""


@functools.cache
def _decode_nvfp4_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_decode_nvfp4_pass1",
        input_names=["q", "k_w", "k_s", "v_w", "v_s", "sel", "scale"],
        output_names=["partials", "sums", "maxs"],
        header=_NVFP4_PLAIN_HEADER,
        source=_DECODE_NVFP4_PASS1_SOURCE,
        ensure_row_contiguous=False,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_decode_nvfp4_pass2",
        input_names=["partials", "sums", "maxs"],
        output_names=["out"],
        header=_NVFP4_PLAIN_HEADER,
        source=_DECODE_NVFP4_PASS2_SOURCE,
        ensure_row_contiguous=True,
    )
    return p1, p2


def sparse_gqa_decode_nvfp4(
    queries: mx.array,
    keys: tuple[mx.array, mx.array],
    values: tuple[mx.array, mx.array],
    selected_tokens: mx.array,
    *,
    scale: float | None = None,
    blocks: int = 64,
) -> mx.array:
    """Fused 2-pass split-K decode SDPA directly over packed NVFP4 K/V.

    ``queries`` [1, H, 1, 256] (bf16/fp16), ``keys``/``values`` are 2-tuples
    ``(w [1, KVH, kL, 32] uint32, s [1, KVH, kL, 16] uint8)``,
    ``selected_tokens`` [1, M] int32. Returns [1, H, 1, 256].
    """

    k_w, k_s = keys
    v_w, v_s = values
    h = int(queries.shape[1])
    kvh = int(k_w.shape[1])
    gqa = h // kvh
    if scale is None:
        scale = HEAD_DIM**-0.5
    sel = mx.contiguous(selected_tokens.astype(mx.int32).reshape(1, -1))
    p1, p2 = _decode_nvfp4_kernels()
    partials, sums, maxs = p1(
        inputs=[
            mx.contiguous(queries),
            k_w,
            k_s,
            v_w,
            v_s,
            sel,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("GQA", gqa), ("BLOCKS", blocks)],
        grid=(kvh * 32, gqa, blocks),
        threadgroup=(32, gqa, 1),
        output_shapes=[(h, blocks, HEAD_DIM), (h, blocks), (h, blocks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = p2(
        inputs=[partials, sums, maxs],
        template=[("T", queries.dtype), ("BLOCKS", blocks)],
        grid=(h * 32, 32, 1),
        threadgroup=(32, 32, 1),
        output_shapes=[(1, h, 1, HEAD_DIM)],
        output_dtypes=[queries.dtype],
    )
    return out
