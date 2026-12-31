# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) kernels for the Qwen4 hyper-connection prefill.

The MLX-matmul prefill path (``hc_fused._mlx_prefill``) runs each
hyper-connection as six dispatches: the stream norm (with the pending
residual write), MLX's quantized matmul for the 10240 -> 320 down projection,
an eager divide by the stream count, the compiled SiLU, MLX's quantized
matmul for the 320 -> 10240 up projection (writing [rows, 10240]) and a tail
kernel that gates, multiplies and averages the four streams and computes the
inject weights. Here it takes three:

1. ``norm_inject``: the same stream norm; it also computes the inject
   projection's per-simdgroup partial sums with the tail kernel's thread
   layout.
2. ``down_silu``: MLX's NAX ``affine_qmm_t_nax`` tile loop for the down
   projection with the divide and SiLU in its epilogue.
3. ``up_tail``: the same tile loop for the up projection over column tiles
   that hold 16 hidden columns of all four streams, with the sigmoid gate,
   the stream product and the four-stream mean in its epilogue (only
   [rows, hidden] is written), plus the final inject reduction.

Every value is rounded where the six-dispatch path rounds it, so outputs are
bit-identical: the tile loops issue the same ``matmul2d`` (16x32x16) calls in
the same K order on the same bf16 dequantized weights as MLX's kernel (only
which output columns share a tile changes), the epilogues repeat the
eager/compiled operations' bf16 expressions and the tail kernel's fp32 ones.
They are only used where MLX's ``QuantizedMatmul`` itself takes the unsplit
NAX kernel (see ``plain_qmm_nax``), and ``hc_fused`` checks the first call of
each specialization against the MLX path bit for bit.

When both projections take the tile loops, the norm writes only its fp32
inverse RMS per row and stream instead of the normed [rows, width] stream: the
down and up kernels rebuild each normed element from the (written) residual
with the norm's own expression, T(y * inv * (1 + w)).

The NAX fragment/mma helpers and the weight dequantization below are
transcribed from MLX v0.32.2 (``mlx/backend/metal/kernels/steel/gemm/nax.h``
and ``quantized_nax.h``). MLX is Copyright © 2023-2025 Apple Inc. and licensed
under the MIT License:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.custom_kernels import nax_skinny_qmm

from .hc_projection import _HEADER as _QDOT_HEADER

_KERNELS: dict[str, object] = {}

# MLX's affine_qmm_t_nax tile: 64x64 outputs, 2x2 simdgroups of 32x32, K
# steps of 64 (one quantization group).
_BM = 64
_BN = 64
# Hidden columns per stream in one up-projection tile (4 streams x 16 = 64).
UP_COLS = 16
# Each K step loads one quantization group's scale and bias.
GROUP_SIZE = 64

_NAX_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

// ---- MLX quantized_nax.h: 8-bit-word packing -------------------------------
template <int bits>
inline constexpr short hcn_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 8 / bits);
}

template <int bits>
inline constexpr short hcn_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? 1 : (bits == 5 ? 5 : 3);
}

// QuantizedBlockLoader<T, 64, 64, BKP, 1, 128, 64, bits>: thread t
// dequantizes NR packs of weight-tile row t / 2 (one scale per row and K
// step since the group size is the K step).
template <int bits>
struct HcnLoader {
  static constant constexpr short PF = hcn_pack_factor<bits>();
  static constant constexpr short BPP = hcn_bytes_per_pack<bits>();
  static constant constexpr short BCP = 64 / PF;
  static constant constexpr short NR = BCP * 64 / 128;
  static_assert(NR * BPP % 4 == 0, "whole 32-bit words per loader thread");
};

inline uint hcn_byte(thread const uint32_t* wv, int k) {
  return (wv[k >> 2] >> ((k & 3) * 8)) & 0xffu;
}

// The loader thread's NR packs, read as 32-bit words and stored as vectors.
// Each value is MLX's dequantize() expression on the same integer (scale * q
// is exact in fp32, so the single rounding of the add is the same).
template <typename T, int bits>
inline void hcn_load_w(
    const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
  using L = HcnLoader<bits>;
  constexpr int NW = L::NR * L::BPP / 4;
  const float s = float(scale);
  const float b = float(bias);
  uint32_t wv[NW];
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < NW; i++) {
    wv[i] = ((const device uint32_t*)src)[i];
  }
  if (bits == 4) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      vec<T, 8> v;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 8; j++) {
        v[j] = static_cast<T>(s * float((wv[i] >> (4 * j)) & 0xfu) + b);
      }
      *(threadgroup vec<T, 8>*)(dst + 8 * i) = v;
    }
  } else if (bits == 8) {
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < NW; i++) {
      vec<T, 4> v;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 4; j++) {
        v[j] = static_cast<T>(s * float((wv[i] >> (8 * j)) & 0xffu) + b);
      }
      *(threadgroup vec<T, 4>*)(dst + 4 * i) = v;
    }
  } else if (bits == 5) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 5 * p);
      const uint w1 = hcn_byte(wv, 5 * p + 1);
      const uint w2 = hcn_byte(wv, 5 * p + 2);
      const uint w3 = hcn_byte(wv, 5 * p + 3);
      const uint w4 = hcn_byte(wv, 5 * p + 4);
      vec<T, 8> v;
      v[0] = static_cast<T>(float(w0 & 0x1f) * s + b);
      v[1] = static_cast<T>(float(((w0 & 0xe0) >> 5) + ((w1 & 0x3) << 3)) * s + b);
      v[2] = static_cast<T>(float((w1 & 0x7c) >> 2) * s + b);
      v[3] = static_cast<T>(float(((w1 & 0x80) >> 7) + ((w2 & 0xf) << 1)) * s + b);
      v[4] = static_cast<T>(float(((w2 & 0xf0) >> 4) + ((w3 & 0x1) << 4)) * s + b);
      v[5] = static_cast<T>(float((w3 & 0x3e) >> 1) * s + b);
      v[6] = static_cast<T>(float(((w3 & 0xc0) >> 6) + ((w4 & 0x7) << 2)) * s + b);
      v[7] = static_cast<T>(float((w4 & 0xf8) >> 3) * s + b);
      *(threadgroup vec<T, 8>*)(dst + 8 * p) = v;
    }
  } else if (bits == 6) {
    _Pragma("clang loop unroll(full)")
    for (int p = 0; p < L::NR; p++) {
      const uint w0 = hcn_byte(wv, 3 * p);
      const uint w1 = hcn_byte(wv, 3 * p + 1);
      const uint w2 = hcn_byte(wv, 3 * p + 2);
      vec<T, 4> v;
      v[0] = static_cast<T>(float(w0 & 0x3f) * s + b);
      v[1] = static_cast<T>(float(((w0 >> 6) & 0x03) + ((w1 & 0x0f) << 2)) * s + b);
      v[2] = static_cast<T>(float(((w1 >> 4) & 0x0f) + ((w2 & 0x03) << 4)) * s + b);
      v[3] = static_cast<T>(float((w2 >> 2) & 0x3f) * s + b);
      *(threadgroup vec<T, 4>*)(dst + 4 * p) = v;
    }
  }
}

// ---- MLX steel/gemm/nax.h: 16x16 fragments and the 16x32x16 matmul ------
inline short2 hcn_frag_coord(ushort lane) {
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

typedef vec<float, 8> hcn_acc;

// BaseNAXFrag::mma: C[0..1] += A * B[0..1]^T over one 16-deep K slice.
template <typename T>
inline void hcn_mma(
    thread hcn_acc& c0,
    thread hcn_acc& c1,
    thread const vec<T, 8>& a,
    thread const vec<T, 8>& b0,
    thread const vec<T, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_a[i] = a[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

// A fragment (rows fm, fm + 8; columns fn .. fn + 3) of a row-major device
// matrix; unless FULL, rows at or past `rows` read as zero (load_safe).
template <typename T, bool FULL>
inline vec<T, 8> hcn_load_a(const device T* src, int ld, short2 fc, int rows) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int row = fc.y + r * 8;
    vec<T, 4> q = vec<T, 4>(0);
    if (FULL || row < rows) {
      q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
    }
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

template <typename T, bool FULL, int HC>
inline vec<T, 8> hcn_load_a_normed(
    const device T* src, int ld, short2 fc, int rows,
    const device float* invp, int s, const device T* nw) {
  vec<T, 8> v;
  float wv[4];
  _Pragma("clang loop unroll(full)")
  for (short c = 0; c < 4; c++) {
    wv[c] = 1.0f + float(nw[fc.x + c]);
  }
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int row = fc.y + r * 8;
    vec<T, 4> q = vec<T, 4>(0);
    if (FULL || row < rows) {
      const vec<T, 4> y = *(const device vec<T, 4>*)(src + row * ld + fc.x);
      const float iv = invp[row * HC + s];
      _Pragma("clang loop unroll(full)")
      for (short c = 0; c < 4; c++) {
        q[c] = T(float(y[c]) * iv * wv[c]);
      }
    }
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

template <typename T, int LD>
inline vec<T, 8> hcn_load_b(const threadgroup T* src, short2 fc) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> q =
        *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

// qmm_t_nax_tgp_impl's K loop for one 32x32 simdgroup tile: per 64-deep K
// step the weight tile is dequantized between two barriers, then kk1 = 0,
// 32 each run tile_matmad_nax's (mm, kk) sequence of 16x32x16 matmuls.
// With HC > 0, A is the residual and is normed on load (hcn_load_a_normed;
// a K step never straddles two streams of width K / HC).
template <typename T, int bits, int BKP, bool FULL, int HC = 0>
inline void hcn_gemm(
    thread hcn_acc (&C)[2][2],
    const device T* xa,
    int K,
    const threadgroup T* wt,
    const device uint8_t* wsrc,
    const device T* ssrc,
    const device T* bsrc,
    threadgroup T* wdst,
    short2 fc,
    int rows,
    const device float* invp = nullptr,
    const device T* nw = nullptr) {
  using L = HcnLoader<bits>;
  constexpr int HCN = HC > 0 ? HC : 1;
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hcn_load_w<T, bits>(wsrc + k * L::BPP / L::PF, ssrc[k / 64], bsrc[k / 64], wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(disable)")
    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
      vec<T, 8> A[2][2];
      vec<T, 8> B[2][2];
      volatile int compiler_barrier;
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          if (HC > 0) {
            A[i][j] = hcn_load_a_normed<T, FULL, HCN>(
                xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16,
                invp + (i * 16) * HCN, k / (K / HCN), nw + k + kk1 + j * 16);
          } else {
            A[i][j] = hcn_load_a<T, FULL>(
                xa + (i * 16) * K + k + kk1 + j * 16, K, fc, rows - i * 16);
          }
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          B[i][j] = hcn_load_b<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short mm = 0; mm < 2; mm++) {
        _Pragma("clang loop unroll(full)")
        for (short kk = 0; kk < 2; kk++) {
          hcn_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
        }
      }
      (void)compiler_barrier;
    }
  }
}

// MLX's Sigmoid functor (unary_ops.h): the compiled nn.silu is x * sigmoid(x)
// on the same bf16 expressions.
template <typename T>
inline T hcn_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// BaseNAXFrag::mma with K=32 for dense BF16/FP16 matmul (matches MLX gemm_nax).
template <typename T>
inline void hcn_mma32(
    thread hcn_acc& c0,
    thread hcn_acc& c1,
    thread const vec<T, 8>& a0,
    thread const vec<T, 8>& a1,
    thread const vec<T, 8>& b00,
    thread const vec<T, 8>& b01,
    thread const vec<T, 8>& b10,
    thread const vec<T, 8>& b11) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      32,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_a[i] = a0[i];
    ct_a[8 + i] = a1[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_b[i] = b00[i];
    ct_b[8 + i] = b01[i];
    ct_b[16 + i] = b10[i];
    ct_b[24 + i] = b11[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

inline half hcn_sigmoid_exact(half x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

inline bfloat hcn_sigmoid_exact(bfloat x) {
  const float g = float(x);
  const bfloat e = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
  const bfloat sy = bfloat(metal::precise::divide(1.0f, float(e)));
  return g < 0.0f ? sy : bfloat(1.0f - float(sy));
}
"""

# hc_projection's hc_load_vector reading from threadgroup memory (same
# arithmetic on the same bf16 values).
_TG_LOAD = r"""
template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
"""

# Stream norm, optionally applying the pending residual write first
# (hc_fused._WN_SOURCE / _NP_SOURCE, same expressions), plus the inject
# projection's partial sums. The tail kernel's thread t < 256 dots elements
# [t * K / 256, (t + 1) * K / 256) of the row, so stream s holds its threads
# 64 s .. 64 s + 63 (simdgroups 2 s and 2 s + 1). The up kernel adds the eight
# per-simdgroup sums of each inject row in order.
_NORM_TEMPLATE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];
    threadgroup T xs[H];
    constexpr int PER = (H + 255) / 256;
    const size_t base = (size_t)row * K + (size_t)s * H;
    const device T* wp = w + (size_t)s * H;
    float v[PER];
    float ss = 0.0f;
@LOAD@    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T o = T(v[i] * inv * (1.0f + float(wp[k])));
            xn[base + k] = o;
            xs[k] = o;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Thread t works for inject row r = t / 64 (HC * 64 == 256 threads) as
    // the tail kernel's thread 64 s + t % 64: the rows are independent sums,
    // each accumulated in the tail kernel's order.
    constexpr int PF = hc_pack_factor<BITS_I>();
    constexpr int BP = hc_bytes_per_pack<BITS_I>();
    constexpr int ROW_BYTES = K * BP / PF;
    constexpr int GROUPS = K / 64;
    constexpr int PERI = K / 256;
    const int r = int(t) / 64;
    const int vt = int(t) % 64;
    float res = 0.0f;
    float xv[PF];
    const int e0 = (64 * int(s) + vt) * PERI;
    const device uint8_t* wr = (const device uint8_t*)inject_w + r * ROW_BYTES;
    for (int e = e0; e < e0 + PERI; e += PF) {
        const float sum = hc_load_vector_tg<T, PF, BITS_I>(xs + (e - int(s) * H), xv);
        const int gi = e / 64;
        res += hc_qdot<PF, BITS_I>(
            wr + e * BP / PF, xv, float(inject_s[r * GROUPS + gi]),
            float(inject_b[r * GROUPS + gi]), sum);
    }
    const float vv = simd_sum(res);
    if (lane == 0) {
        inj_part[((size_t)row * HC + r) * 8 + 2 * s + (vt / 32)] = vv;
    }
"""

_WRITE_LOAD = r"""
    const device T* bp = branch + (size_t)row * H;
    const float g = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bp[k]) * g)));
            y_out[base + k] = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""
_PLAIN_LOAD = r"""
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(x[base + k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""
_NORM_SOURCES = {
    True: _NORM_TEMPLATE.replace("@LOAD@", _WRITE_LOAD),
    False: _NORM_TEMPLATE.replace("@LOAD@", _PLAIN_LOAD),
}


def _inv_norm_source(source: str) -> str:
    store = "            xn[base + k] = o;\n"
    inv = "    const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);\n"
    assert source.count(store) == 1 and source.count(inv) == 1
    return source.replace(store, "").replace(
        inv, inv + "    if (t == 0) inv_out[(size_t)row * HC + s] = inv;\n"
    )


_INV_NORM_SOURCES = {write: _inv_norm_source(src) for write, src in _NORM_SOURCES.items()}


# Down projection (x [M, K] @ dequant(w)[N, K]^T) with the eager divide by HC
# and the compiled SiLU applied to the bf16 product.
_DOWN_SOURCE = r"""
    constexpr int BKP = 64 + 16 / sizeof(T);
    using L = HcnLoader<BITS>;
    constexpr int KW = K * L::BPP / L::PF;
    constexpr int KG = K / 64;
    threadgroup T Ws[64 * BKP];
    const int M = int(x_shape[0]);
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int y_row = int(threadgroup_position_in_grid.y) * 64;
    const int y_col = int(threadgroup_position_in_grid.x) * 64;
    const int bi = (L::NR * int(t)) / L::BCP;
    const int bj = (L::NR * int(t)) % L::BCP;
    const device uint8_t* wsrc =
        (const device uint8_t*)w + (size_t)(y_col + bi) * KW + bj * L::BPP;
    const device T* ssrc = scales + (size_t)(y_col + bi) * KG;
    const device T* bsrc = biases + (size_t)(y_col + bi) * KG;
    threadgroup T* wdst = Ws + bi * BKP + bj * L::PF;
    const short tm = 32 * short(sg / 2);
    const short tn = 32 * short(sg % 2);
    const short2 fc = hcn_frag_coord(lane);
    const int rows = M - (y_row + tm);
    const device T* xa = x + (size_t)(y_row + tm) * K;
    hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
    if (y_row + 64 <= M) {
        hcn_gemm<T, BITS, BKP, true>(
            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
    } else {
        hcn_gemm<T, BITS, BKP, false>(
            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
    }
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            const int lr = mm * 16 + fc.y + r * 8;
            if (lr >= rows) continue;
            device T* op = act + (size_t)(y_row + tm + lr) * N + y_col + tn + fc.x;
            for (short nn = 0; nn < 2; nn++) {
                for (short c = 0; c < 4; c++) {
                    const T v = static_cast<T>(C[mm][nn][r * 4 + c]);
                    const T q = v / T(HC);
                    const T sgm = hcn_sigmoid(q);
                    op[nn * 16 + c] = q * sgm;
                }
            }
        }
    }
"""

# Up projection over column tiles {s * H + h0 + j : s < 4, j < 16}: simdgroup
# column half 0 holds streams 0 and 1, half 1 streams 2 and 3, each as one
# 16-column fragment. The epilogue repeats the tail kernel per element:
# g = T(sigmoid(T(up))), p = T(g * xn), acc = p0, T(acc + p1), T(. + p2),
# T(. + p3), mixed = T(acc / HC). Threadgroups of the first column tile also
# finish the inject weights from the norm kernel's partial sums.
_UP_SOURCE = r"""
    constexpr int BKP = 64 + 16 / sizeof(T);
    using L = HcnLoader<BITS>;
    constexpr int KW = R * L::BPP / L::PF;
    constexpr int KG = R / 64;
    constexpr int WIDTH = HC * H;
    threadgroup T Ws[64 * BKP];
    threadgroup T half01[64 * 16];
    const int M = int(act_shape[0]);
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int y_row = int(threadgroup_position_in_grid.y) * 64;
    const int h0 = int(threadgroup_position_in_grid.x) * 16;
    const int bi = (L::NR * int(t)) / L::BCP;
    const int bj = (L::NR * int(t)) % L::BCP;
    const int wrow = (bi / 16) * H + h0 + (bi % 16);
    const device uint8_t* wsrc =
        (const device uint8_t*)w + (size_t)wrow * KW + bj * L::BPP;
    const device T* ssrc = scales + (size_t)wrow * KG;
    const device T* bsrc = biases + (size_t)wrow * KG;
    threadgroup T* wdst = Ws + bi * BKP + bj * L::PF;
    const short tm = 32 * short(sg / 2);
    const short tn = 32 * short(sg % 2);
    const short2 fc = hcn_frag_coord(lane);
    const int rows = M - (y_row + tm);
    const device T* xa = act + (size_t)(y_row + tm) * R;
    // This simdgroup's epilogue holds streams s0 and s0 + 1; their normed
    // inputs are fetched before the K loop.
    const int s0 = 2 * int(sg % 2);
    vec<T, 4> xq[2][2][2];
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            const int lr = mm * 16 + fc.y + r * 8;
            const int row = lr < rows ? y_row + tm + lr : 0;
            const device T* xr = xn + (size_t)row * WIDTH + h0 + fc.x;
            for (short nn = 0; nn < 2; nn++) {
                xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);
            }
        }
    }
    hcn_acc C[2][2] = {{hcn_acc(0), hcn_acc(0)}, {hcn_acc(0), hcn_acc(0)}};
    if (y_row + 64 <= M) {
        hcn_gemm<T, BITS, BKP, true>(
            C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
    } else {
        hcn_gemm<T, BITS, BKP, false>(
            C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
    }
    float p[2][2][8];
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            for (short nn = 0; nn < 2; nn++) {
                for (short c = 0; c < 4; c++) {
                    const T up = static_cast<T>(C[mm][nn][r * 4 + c]);
                    const T g = T(1.0f / (1.0f + metal::exp(-float(up))));
                    p[mm][nn][r * 4 + c] =
                        float(T(float(g) * float(xq[mm][r][nn][c])));
                }
            }
        }
    }
    if (s0 == 0) {
        for (short mm = 0; mm < 2; mm++) {
            for (short r = 0; r < 2; r++) {
                const int lr = mm * 16 + fc.y + r * 8;
                if (lr >= rows) continue;
                for (short c = 0; c < 4; c++) {
                    const int e = r * 4 + c;
                    half01[(tm + lr) * 16 + fc.x + c] = T(p[mm][0][e] + p[mm][1][e]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s0 != 0) {
        for (short mm = 0; mm < 2; mm++) {
            for (short r = 0; r < 2; r++) {
                const int lr = mm * 16 + fc.y + r * 8;
                if (lr >= rows) continue;
                device T* op = mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x;
                for (short c = 0; c < 4; c++) {
                    const int e = r * 4 + c;
                    float acc = float(half01[(tm + lr) * 16 + fc.x + c]);
                    acc = float(T(acc + p[mm][0][e]));
                    acc = float(T(acc + p[mm][1][e]));
                    op[c] = T(acc * (1.0f / float(HC)));
                }
            }
        }
    }
    if (threadgroup_position_in_grid.x == 0) {
        for (int i = int(t); i < 64 * HC; i += 128) {
            const int row = y_row + i / HC;
            if (row >= M) continue;
            const int r = i % HC;
            const device float* pp = inj_part + ((size_t)row * HC + r) * 8;
            float v = 0.0f;
            for (int j = 0; j < 8; ++j) v += pp[j];
            const float q = float(T(float(T(v)) / float(HC)));
            const float gate = float(T(1.0f / (1.0f + metal::exp(-q))));
            inj[(size_t)row * HC + r] = T(2.0f * gate);
        }
    }
"""

# Dense BF16/FP16 up projection fused with the four-stream sigmoid-mix tail.
# Each of two simdgroups owns 32 rows x 16 hidden columns across all 4 streams
# so no threadgroup exchange or barrier is needed; matches MLX gemm_nax + _tail
# bit for bit.
_UP_DENSE_SOURCE = r"""
    constexpr int WIDTH = HC * H;
    const int M = int(act_shape[0]);
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int y_row = int(threadgroup_position_in_grid.y) * 64;
    const int h0 = int(threadgroup_position_in_grid.x) * 16;
    const short tm = 32 * short(sg);
    const short2 fc = hcn_frag_coord(lane);
    const int rows = M - (y_row + tm);
    const device T* xa = act + (size_t)(y_row + tm) * R;
    const device T* w0 = w + (size_t)(0 * H + h0) * R;
    const device T* w1 = w + (size_t)(1 * H + h0) * R;
    const device T* w2 = w + (size_t)(2 * H + h0) * R;
    const device T* w3 = w + (size_t)(3 * H + h0) * R;
    hcn_acc C[2][4];
    _Pragma("clang loop unroll(full)")
    for (short m = 0; m < 2; m++) {
        C[m][0] = hcn_acc(0);
        C[m][1] = hcn_acc(0);
        C[m][2] = hcn_acc(0);
        C[m][3] = hcn_acc(0);
    }
    if (y_row + 64 <= M) {
        for (int k = 0; k < R; k += 32) {
            vec<T, 8> A00 = hcn_load_a<T, true>(xa + k, R, fc, rows);
            vec<T, 8> A01 = hcn_load_a<T, true>(xa + k + 16, R, fc, rows);
            vec<T, 8> A10 = hcn_load_a<T, true>(xa + 16 * R + k, R, fc, rows - 16);
            vec<T, 8> A11 = hcn_load_a<T, true>(xa + 16 * R + k + 16, R, fc, rows - 16);
            vec<T, 8> B00 = hcn_load_a<T, true>(w0 + k, R, fc, 16);
            vec<T, 8> B01 = hcn_load_a<T, true>(w1 + k, R, fc, 16);
            vec<T, 8> B10 = hcn_load_a<T, true>(w0 + k + 16, R, fc, 16);
            vec<T, 8> B11 = hcn_load_a<T, true>(w1 + k + 16, R, fc, 16);
            hcn_mma32<T>(C[0][0], C[0][1], A00, A01, B00, B01, B10, B11);
            hcn_mma32<T>(C[1][0], C[1][1], A10, A11, B00, B01, B10, B11);
            vec<T, 8> B20 = hcn_load_a<T, true>(w2 + k, R, fc, 16);
            vec<T, 8> B21 = hcn_load_a<T, true>(w3 + k, R, fc, 16);
            vec<T, 8> B30 = hcn_load_a<T, true>(w2 + k + 16, R, fc, 16);
            vec<T, 8> B31 = hcn_load_a<T, true>(w3 + k + 16, R, fc, 16);
            hcn_mma32<T>(C[0][2], C[0][3], A00, A01, B20, B21, B30, B31);
            hcn_mma32<T>(C[1][2], C[1][3], A10, A11, B20, B21, B30, B31);
        }
    } else {
        for (int k = 0; k < R; k += 32) {
            vec<T, 8> A00 = hcn_load_a<T, false>(xa + k, R, fc, rows);
            vec<T, 8> A01 = hcn_load_a<T, false>(xa + k + 16, R, fc, rows);
            vec<T, 8> A10 = hcn_load_a<T, false>(xa + 16 * R + k, R, fc, rows - 16);
            vec<T, 8> A11 = hcn_load_a<T, false>(xa + 16 * R + k + 16, R, fc, rows - 16);
            vec<T, 8> B00 = hcn_load_a<T, true>(w0 + k, R, fc, 16);
            vec<T, 8> B01 = hcn_load_a<T, true>(w1 + k, R, fc, 16);
            vec<T, 8> B10 = hcn_load_a<T, true>(w0 + k + 16, R, fc, 16);
            vec<T, 8> B11 = hcn_load_a<T, true>(w1 + k + 16, R, fc, 16);
            hcn_mma32<T>(C[0][0], C[0][1], A00, A01, B00, B01, B10, B11);
            hcn_mma32<T>(C[1][0], C[1][1], A10, A11, B00, B01, B10, B11);
            vec<T, 8> B20 = hcn_load_a<T, true>(w2 + k, R, fc, 16);
            vec<T, 8> B21 = hcn_load_a<T, true>(w3 + k, R, fc, 16);
            vec<T, 8> B30 = hcn_load_a<T, true>(w2 + k + 16, R, fc, 16);
            vec<T, 8> B31 = hcn_load_a<T, true>(w3 + k + 16, R, fc, 16);
            hcn_mma32<T>(C[0][2], C[0][3], A00, A01, B20, B21, B30, B31);
            hcn_mma32<T>(C[1][2], C[1][3], A10, A11, B20, B21, B30, B31);
        }
    }
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            const int lr = mm * 16 + fc.y + r * 8;
            if (lr >= rows) continue;
            const device T* xr = xn + (size_t)(y_row + tm + lr) * WIDTH + h0 + fc.x;
            const vec<T, 4> x0 = *(const device vec<T, 4>*)(xr + 0 * H);
            const vec<T, 4> x1 = *(const device vec<T, 4>*)(xr + 1 * H);
            const vec<T, 4> x2 = *(const device vec<T, 4>*)(xr + 2 * H);
            const vec<T, 4> x3 = *(const device vec<T, 4>*)(xr + 3 * H);
            vec<T, 4> outv;
            for (short c = 0; c < 4; c++) {
                const int e = r * 4 + c;
                const T p0 = T(float(hcn_sigmoid_exact(static_cast<T>(C[mm][0][e]))) * float(x0[c]));
                const T p1 = T(float(hcn_sigmoid_exact(static_cast<T>(C[mm][1][e]))) * float(x1[c]));
                const T p2 = T(float(hcn_sigmoid_exact(static_cast<T>(C[mm][2][e]))) * float(x2[c]));
                const T p3 = T(float(hcn_sigmoid_exact(static_cast<T>(C[mm][3][e]))) * float(x3[c]));
                float acc = float(T(float(p0) + float(p1)));
                acc = float(T(acc + float(p2)));
                acc = float(T(acc + float(p3)));
                outv[c] = T(acc * (1.0f / float(HC)));
            }
            *(device vec<T, 4>*)(mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x) = outv;
        }
    }
"""


def _normed_input_sources() -> tuple[str, str]:
    down = _DOWN_SOURCE
    for a, b in (
        (
            "    const device T* xa = x + (size_t)(y_row + tm) * K;\n",
            "    const device T* xa = x + (size_t)(y_row + tm) * K;\n"
            "    const device float* invp = inv + (size_t)(y_row + tm) * HC;\n",
        ),
        (
            "hcn_gemm<T, BITS, BKP, true>(\n            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);",
            "hcn_gemm<T, BITS, BKP, true, HC>(\n            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows, invp, nw);",
        ),
        (
            "hcn_gemm<T, BITS, BKP, false>(\n            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);",
            "hcn_gemm<T, BITS, BKP, false, HC>(\n            C, xa, K, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows, invp, nw);",
        ),
    ):
        assert down.count(a) == 1
        down = down.replace(a, b)
    load = "                xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);\n"
    normed = (
        "                {\n"
        "                    const vec<T, 4> y = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);\n"
        "                    const float iv = inv[(size_t)row * HC + s0 + nn];\n"
        "                    const device T* wq = nw + (s0 + nn) * H + h0 + fc.x;\n"
        "                    for (short c = 0; c < 4; c++) {\n"
        "                        xq[mm][r][nn][c] = T(float(y[c]) * iv * (1.0f + float(wq[c])));\n"
        "                    }\n"
        "                }\n"
    )
    assert _UP_SOURCE.count(load) == 1
    return down, _UP_SOURCE.replace(load, normed)


_DOWN_NORMED_SOURCE, _UP_NORMED_SOURCE = _normed_input_sources()


def _kernel(name, input_names, output_names, source, header):
    kernel = _KERNELS.get(name)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        _KERNELS[name] = kernel
    return kernel


def plain_qmm_nax(rows: int, n_out: int) -> bool:
    """Whether MLX's QuantizedMatmul uses the unsplit NAX qmm for this shape.

    MLX 0.32 splits K for few output tiles (``qmm_splitk``: fewer than ~512
    32x32 tiles; M5 source builds also split on the NAX path below 256 64x64
    tiles), which sums in a different order. Stay on MLX's kernel there.
    """
    t64 = -(-n_out // 64) * -(-rows // 64)
    t32 = -(-n_out // 32) * -(-rows // 32)
    return rows > 64 and t64 >= 256 and 512 // t32 <= 1


def norm_inject(module, flat, write, rows, hc, hidden, dtype, eps, inject, inv=False):
    """Stream norm (+ pending write) and the inject projection's partial sums.

    Returns ``(written or None, normed [rows, width], inj_part [rows, hc, 8])``;
    with ``inv`` the middle output is the fp32 inverse RMS [rows, hc] instead.
    """
    width = hc * hidden
    inputs = [flat]
    names = ["x"]
    if write is not None:
        inputs += [write[0], write[1]]
        names += ["branch", "gate"]
    inputs += [module.hc_norm.weight, eps, inject.weight, inject.scales, inject.biases]
    names += ["w", "eps", "inject_w", "inject_s", "inject_b"]
    out_names = (["y_out"] if write is not None else []) + [
        "inv_out" if inv else "xn",
        "inj_part",
    ]
    shapes = ([(rows, width)] if write is not None else []) + [
        (rows, hc) if inv else (rows, width),
        (rows, hc, 8),
    ]
    dtypes = ([dtype] if write is not None else []) + [
        mx.float32 if inv else dtype,
        mx.float32,
    ]
    name = (
        "omlx_qwen4_hc_prefill_norm_inject"
        + ("_inv" if inv else "")
        + ("_write" if write is not None else "")
    )
    source = (_INV_NORM_SOURCES if inv else _NORM_SOURCES)[write is not None]
    outs = _kernel(name, names, out_names, source, _QDOT_HEADER + _TG_LOAD)(
        inputs=inputs,
        template=[
            ("T", dtype),
            ("K", width),
            ("H", hidden),
            ("HC", hc),
            ("BITS_I", inject.bits),
        ],
        grid=(256, hc, rows),
        threadgroup=(256, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    if write is not None:
        return outs[0], outs[1], outs[2]
    return None, outs[0], outs[1]


def down_silu(normed, down, rows, hc, inv=None, norm_w=None):
    """silu(down(normed) / hc) with MLX's rounding, [rows, lowrank].

    With ``inv`` (from ``norm_inject(inv=True)``) and the norm weight,
    ``normed`` is the residual and is normed on load.
    """
    width = normed.shape[-1]
    lowrank = down.weight.shape[0]
    inputs = [normed, down.weight, down.scales, down.biases]
    names = ["x", "w", "scales", "biases"]
    if inv is not None:
        inputs += [inv, norm_w]
        names += ["inv", "nw"]
    return _kernel(
        "omlx_qwen4_hc_prefill_down_silu" + ("_normed" if inv is not None else ""),
        names,
        ["act"],
        _DOWN_SOURCE if inv is None else _DOWN_NORMED_SOURCE,
        _NAX_HEADER,
    )(
        inputs=inputs,
        template=[
            ("T", normed.dtype),
            ("BITS", down.bits),
            ("K", width),
            ("N", lowrank),
            ("HC", hc),
        ],
        grid=(128 * (lowrank // _BN), -(-rows // _BM), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, lowrank)],
        output_dtypes=[normed.dtype],
    )[0]


_DOWN_PARTS = 16


def few_rows_down_silu(normed, down, rows, hc):
    """``down_silu`` for a verify's rows, or None. Its few output tiles would leave
    most cores idle, so K and the rows are split too; sums can round differently."""
    lowrank, width = down.weight.shape[0], normed.shape[-1]
    if (
        rows > nax_skinny_qmm.MAX_ROWS
        or down.bits not in nax_skinny_qmm.BITS
        or lowrank % 32
        or width % (64 * _DOWN_PARTS)
    ):
        return None
    scaled = f"v / T({hc})"
    sigmoid = f"1 / (1 + metal::precise::exp(metal::abs({scaled})))"
    return nax_skinny_qmm.skinny_qmm(
        normed,
        down.weight,
        down.scales,
        down.biases,
        width,
        lowrank,
        bits=down.bits,
        parts=_DOWN_PARTS,
        row_frags=1,
        finish=(
            f"omlx_qwen4_hc_few_rows_down_silu_{hc}",
            f"({scaled}) * T(v < T(0) ? {sigmoid} : 1 - {sigmoid})",
        ),
    )


def up_tail(act, up, normed, inj_part, rows, hc, hidden, inv=None, norm_w=None):
    """Mixed input [rows, hidden] and inject weights [rows, hc] (from ``inj_part``).

    ``inv`` and ``norm_w`` as for ``down_silu``.
    """
    lowrank = act.shape[-1]
    dtype = act.dtype
    inputs = [act, up.weight, up.scales, up.biases, normed, inj_part]
    names = ["act", "w", "scales", "biases", "xn", "inj_part"]
    if inv is not None:
        inputs += [inv, norm_w]
        names += ["inv", "nw"]
    return _kernel(
        "omlx_qwen4_hc_prefill_up_tail" + ("_normed" if inv is not None else ""),
        names,
        ["mixed", "inj"],
        _UP_SOURCE if inv is None else _UP_NORMED_SOURCE,
        _NAX_HEADER,
    )(
        inputs=inputs,
        template=[
            ("T", dtype),
            ("BITS", up.bits),
            ("R", lowrank),
            ("H", hidden),
            ("HC", hc),
        ],
        grid=(128 * (hidden // UP_COLS), -(-rows // _BM), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )


def up_tail_dense(act, up, normed, rows, hc, hidden):
    """Mixed input [rows, hidden] for dense BF16/FP16 up projection + tail."""
    lowrank = act.shape[-1]
    dtype = act.dtype
    return _kernel(
        "omlx_qwen4_hc_prefill_up_tail_dense",
        ["act", "w", "xn"],
        ["mixed"],
        _UP_DENSE_SOURCE,
        _NAX_HEADER,
    )(
        inputs=[act, up.weight, normed],
        template=[
            ("T", dtype),
            ("R", lowrank),
            ("H", hidden),
            ("HC", hc),
        ],
        grid=(64 * (hidden // UP_COLS), -(-rows // _BM), 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )[0]


# ---------------------------------------------------------------------------
# Q8 A8 NAX hyper-connection prefill (opt-in via oQ A8 model tagging)
# ---------------------------------------------------------------------------

_A8_HC_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define HCA8_UNROLL _Pragma("clang loop unroll(full)")

inline short2 hca8_frag_coord(ushort lane) {
  const short qid = lane >> 2;
  const short y = (qid & 4) | ((lane >> 1) & 3);
  const short x = ((qid & 2) | (lane & 1)) * 4;
  return short2(x, y);
}

template <typename T>
inline T hca8_sigmoid(T x) {
  const float g = float(x);
  const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
  const T sy = T(metal::precise::divide(1.0f, float(e)));
  return g < 0.0f ? sy : T(1.0f - float(sy));
}
"""

_A8_NORM_INJ_SA_SRC = r"""
    const int M = int(x_shape[0]);
    const uint s = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int hsg = int(tid) >> 4;    // 0..7 half-simdgroups
    const int hl = int(tid) & 15;     // 0..15 -> 4 elems each = 64 = 1 GS64 group
    constexpr int GROUPS_H = H / 64;
    constexpr int GROUPS_W = K / 64;
    constexpr int GPS = GROUPS_H / 8;

    threadgroup float npart[4];
    threadgroup float ipart[4][4];

    const size_t base = size_t(row) * size_t(K) + size_t(s) * size_t(H);
    const device T* xp = x + base;
    const device T* nwp = nw + size_t(s) * size_t(H);

    float4 vals[GPS];
    float ss = 0.0f;
    float g_s = 0.0f;
    const device T* bp = nullptr;
    if constexpr (HAS_WRITE) {
      g_s = float(gate[size_t(row) * HC + s]);
      bp = branch + size_t(row) * size_t(H);
    }

    HCA8_UNROLL for (int gi = 0; gi < GPS; ++gi) {
      const int g_local = hsg * GPS + gi;
      const int k0 = g_local * 64 + hl * 4;
      const vec<T, 4> xv = *(const device vec<T, 4>*)(xp + k0);
      if constexpr (HAS_WRITE) {
        const vec<T, 4> bv = *(const device vec<T, 4>*)(bp + k0);
        vec<T, 4> yv;
        HCA8_UNROLL for (int j = 0; j < 4; ++j) {
          yv[j] = T(float(xv[j]) + float(T(float(bv[j]) * g_s)));
        }
        *(device vec<T, 4>*)(y_out + base + k0) = yv;
        vals[gi] = float4(yv);
      } else {
        vals[gi] = float4(xv);
      }
      ss = fma(vals[gi].x, vals[gi].x, ss);
      ss = fma(vals[gi].y, vals[gi].y, ss);
      ss = fma(vals[gi].z, vals[gi].z, ss);
      ss = fma(vals[gi].w, vals[gi].w, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) {
      npart[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = npart[0] + npart[1] + npart[2] + npart[3];
    const float inv_rms = metal::rsqrt(tot / float(H) + eps[0]);
    if (sg == 0 && lane == 0) {
      inv[size_t(row) * HC + s] = inv_rms;
    }

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device int8_t* qr = qa + base;
    const device uint32_t* iw32 = reinterpret_cast<const device uint32_t*>(inj_w);
    const int k_words = K / 4;

    HCA8_UNROLL for (int gi = 0; gi < GPS; ++gi) {
      const int g_local = hsg * GPS + gi;
      const int g_global = int(s) * GROUPS_H + g_local;
      const int k0 = g_local * 64 + hl * 4;
      const vec<T, 4> wv = *(const device vec<T, 4>*)(nwp + k0);
      vec<T, 4> xnt;
      HCA8_UNROLL for (int j = 0; j < 4; ++j) {
        xnt[j] = T(vals[gi][j] * inv_rms * (1.0f + float(wv[j])));
      }
      const float4 xn = float4(xnt);

      const float4 ax = abs(xn);
      float amax = max(max(ax.x, ax.y), max(ax.z, ax.w));
      amax = max(amax, simd_shuffle_xor(amax, 1));
      amax = max(amax, simd_shuffle_xor(amax, 2));
      amax = max(amax, simd_shuffle_xor(amax, 4));
      amax = max(amax, simd_shuffle_xor(amax, 8));
      const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const char4 q4 = char4(int4(clamp(rint(xn * inv_sc), -127.0f, 127.0f)));
      *reinterpret_cast<device uint32_t*>(qr + k0) = as_type<uint32_t>(q4);
      int qsum = int(q4.x) + int(q4.y) + int(q4.z) + int(q4.w);
      qsum += simd_shuffle_xor(qsum, 1);
      qsum += simd_shuffle_xor(qsum, 2);
      qsum += simd_shuffle_xor(qsum, 4);
      qsum += simd_shuffle_xor(qsum, 8);
      if (hl == 0) {
        const size_t at = size_t(g_global) * size_t(M) + size_t(row);
        sa[at] = sc;
        ra[at] = short(qsum);
      }

      if constexpr (HAS_INJ) {
        const int w_off = g_global * 16 + hl;
        HCA8_UNROLL for (int c = 0; c < 4; ++c) {
          const uint32_t pk = iw32[size_t(c) * size_t(k_words) + w_off];
          const uchar4 b4 = as_type<uchar4>(pk);
          const float isc = float(inj_s[size_t(c) * GROUPS_W + g_global]);
          const float ibi = float(inj_b[size_t(c) * GROUPS_W + g_global]);
          const float4 wf = fma(float4(b4), isc, ibi);
          inj_acc[c] = fma(
              xn.x,
              wf.x,
              fma(xn.y, wf.y, fma(xn.z, wf.z, fma(xn.w, wf.w, inj_acc[c]))));
        }
      }
    }
    if constexpr (HAS_INJ) {
      HCA8_UNROLL for (int c = 0; c < 4; ++c) {
        const float v = simd_sum(inj_acc[c]);
        if (lane == 0) {
          ipart[sg][c] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0 && lane < 4) {
        inj_part[(size_t(row) * HC + s) * HC + lane] =
            ipart[0][lane] + ipart[1][lane] + ipart[2][lane] + ipart[3][lane];
      }
    }
"""

_A8_DOWN_SK_SRC = r"""
    constexpr int kFragM = 16;
    constexpr int kFragN = 32;
    constexpr int kWords64 = 16;
    constexpr uint32_t kCenter = 0x80808080u;
    constexpr int BM = kFragN * WM;
    constexpr int BN = 2 * kFragM * 2;  // 64 cols = 1 GS64 group

    const int M = int(qa_shape[0]);
    const int K = int(qa_shape[1]);
    const int N = int(w_shape[0]);
    const int groups = K / 64;

    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg % WM;
    const int sg_n = sg / WM;
    const int g_out = int(threadgroup_position_in_grid.x);
    const int tok_base = int(threadgroup_position_in_grid.y) * BM + sg_m * kFragN;
    const int sk_idx = int(threadgroup_position_in_grid.z);
    const int n_base = g_out * BN + sg_n * (2 * kFragM);

    const int g_per_sk = (groups + SK - 1) / SK;
    const int g_start = sk_idx * g_per_sk;
    const int g_end = min(groups, g_start + g_per_sk);

    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 coord = hca8_frag_coord(lane);
    const int y = int(coord.y);
    const int x = int(coord.x);
    const int cx = x >> 2;

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

    auto ct_a =
        op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b =
        op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ta_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using tb_t = metal::remove_addrspace_t<decltype(ct_b)>;

    auto acc0 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float Cf[2][16];
    HCA8_UNROLL for (int i = 0; i < 2; ++i)
      HCA8_UNROLL for (int e = 0; e < 16; ++e) Cf[i][e] = 0.0f;

    const int n_lane = n_base + y;
    const int w_row = groups * kWords64;
    const device uint32_t* wbase = w + size_t(n_lane) * size_t(w_row);
    const size_t w_s8 = size_t(8) * size_t(w_row);
    const size_t w_s16 = size_t(16) * size_t(w_row);
    const device T* srow = scales + size_t(n_lane) * size_t(groups);
    const device T* brow = biases + size_t(n_lane) * size_t(groups);
    const size_t m_s8 = size_t(8) * size_t(groups);
    const size_t m_s16 = size_t(16) * size_t(groups);

    if (tok_base < M) {
      for (int g = g_start; g < g_end; ++g) {
        const size_t w_off = size_t(g) * kWords64;
        const size_t k_off = size_t(g) * 64 + size_t(cx) * 16;
        uint4 wg[4];
        HCA8_UNROLL for (int q = 0; q < 4; ++q) {
          const device uint32_t* wr =
              wbase + (q & 1) * w_s8 + (q >> 1) * w_s16 + w_off;
          wg[q] = reinterpret_cast<const device uint4*>(wr)[cx];
        }
        HCA8_UNROLL for (int s = 0; s < 2; ++s) {
          HCA8_UNROLL for (int q = 0; q < 4; ++q) {
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
            const uint2 pair = *reinterpret_cast<const device uint2*>(
                qa + size_t(m) * size_t(K) + k_off + size_t(s) * 8);
            const char4 q0 = as_type<char4>(pair.x);
            const char4 q1 = as_type<char4>(pair.y);
            ct_b[base + 0] = q0.x;
            ct_b[base + 1] = q0.y;
            ct_b[base + 2] = q0.z;
            ct_b[base + 3] = q0.w;
            ct_b[16 + base + 0] = q1.x;
            ct_b[16 + base + 1] = q1.y;
            ct_b[16 + base + 2] = q1.z;
            ct_b[16 + base + 3] = q1.w;
          }
          HCA8_UNROLL for (int i = 0; i < 2; ++i) {
            HCA8_UNROLL for (int r = 0; r < 2; ++r) {
              const char4 q0 = as_type<char4>(wg[i * 2 + r][s * 2 + 0] ^ kCenter);
              const char4 q1 = as_type<char4>(wg[i * 2 + r][s * 2 + 1] ^ kCenter);
              ct_a[r * 4 + 0] = q0.x;
              ct_a[r * 4 + 1] = q0.y;
              ct_a[r * 4 + 2] = q0.z;
              ct_a[r * 4 + 3] = q0.w;
              ct_a[8 + r * 4 + 0] = q1.x;
              ct_a[8 + r * 4 + 1] = q1.y;
              ct_a[8 + r * 4 + 2] = q1.z;
              ct_a[8 + r * 4 + 3] = q1.w;
            }
            if (s == 0) {
              if (i == 0) op_set.run(ct_a, ct_b, acc0);
              else op_set.run(ct_a, ct_b, acc1);
            } else {
              if (i == 0) op_acc.run(ct_a, ct_b, acc0);
              else op_acc.run(ct_a, ct_b, acc1);
            }
          }
        }
        const device short* rrow = ra + size_t(g) * size_t(M);
        const device float* arow = sa + size_t(g) * size_t(M);
        float r_g[2][4], r_c[2][4], s_g[2][4];
        HCA8_UNROLL for (int h = 0; h < 2; ++h) {
          const int t0 = tok_base + h * kFragM + x;
          if constexpr (VEC_META != 0) {
            const short4 rv =
                *reinterpret_cast<const device short4*>(rrow + min(t0, M - 4));
            const float4 sv =
                *reinterpret_cast<const device float4*>(arow + min(t0, M - 4));
            HCA8_UNROLL for (int c = 0; c < 4; ++c) {
              r_g[h][c] = float(rv[c]);
              r_c[h][c] = 128.0f * r_g[h][c];
              s_g[h][c] = sv[c];
            }
          } else {
            HCA8_UNROLL for (int c = 0; c < 4; ++c) {
              const int tm = min(t0 + c, M - 1);
              r_g[h][c] = float(rrow[tm]);
              r_c[h][c] = 128.0f * r_g[h][c];
              s_g[h][c] = arow[tm];
            }
          }
        }
        float swv[2][2], bwv[2][2];
        HCA8_UNROLL for (int i = 0; i < 2; ++i)
          HCA8_UNROLL for (int r = 0; r < 2; ++r) {
            const size_t off = size_t(r) * m_s8 + size_t(i) * m_s16;
            swv[i][r] = float(srow[off + g]);
            bwv[i][r] = float(brow[off + g]);
          }
        HCA8_UNROLL for (int e = 0; e < 16; ++e) {
          const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
          Cf[0][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[0][r], float(acc0[e]) + r_c[h][c], bwv[0][r] * r_g[h][c]),
              Cf[0][e]);
          Cf[1][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[1][r], float(acc1[e]) + r_c[h][c], bwv[1][r] * r_g[h][c]),
              Cf[1][e]);
        }
      }
    }

    threadgroup float sm_p[WM][32][64];
    if (tok_base < M) {
      HCA8_UNROLL for (int i = 0; i < 2; ++i) {
        HCA8_UNROLL for (int e = 0; e < 16; ++e) {
          const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
          const int rl = h * kFragM + x + c;
          const int cl = sg_n * 32 + i * kFragM + y + r * 8;
          sm_p[sg_m][rl][cl] = Cf[i][e];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tl = int(thread_index_in_threadgroup);
    const int row_in_tg = tl >> 1;
    const int half_c = tl & 1;
    const int mr = int(threadgroup_position_in_grid.y) * BM + row_in_tg;
    if (mr < M) {
      const int sm_r = row_in_tg & 31;
      const int sm_m = row_in_tg >> 5;
      const threadgroup float4* src =
          reinterpret_cast<const threadgroup float4*>(&sm_p[sm_m][sm_r][half_c * 32]);
      device float4* dst = reinterpret_cast<device float4*>(
          part_out + ((size_t(sk_idx) * size_t(M) + size_t(mr)) * size_t(N)) +
          size_t(g_out) * 64 + size_t(half_c) * 32);
      HCA8_UNROLL for (int u = 0; u < 8; ++u) dst[u] = src[u];
    }
"""

_A8_SK_REDUCE_SILU_SA_SRC = r"""
    const int M = int(part_in_shape[1]);
    const int mr = int(threadgroup_position_in_grid.y);
    if (mr >= M) {
      return;
    }
    const int tid = int(thread_index_in_threadgroup);
    const int total_slots = 4 * (N / 64);
    for (int idx = tid; idx < total_slots; idx += 32) {
      const int g_out = idx >> 2;
      const int gl = idx & 3;
      const int c0 = g_out * 64 + gl * 16;
      float4 v[4];
      HCA8_UNROLL for (int u = 0; u < 4; ++u) v[u] = float4(0.0f);
      HCA8_UNROLL for (int sk = 0; sk < SK; ++sk) {
        const device float4* src = reinterpret_cast<const device float4*>(
            part_in + (size_t(sk) * size_t(M) + size_t(mr)) * size_t(N) + size_t(c0));
        HCA8_UNROLL for (int u = 0; u < 4; ++u) v[u] += src[u];
      }
      float amax = 0.0f;
      HCA8_UNROLL for (int u = 0; u < 4; ++u) {
        const float4 q = v[u] * (1.0f / float(HC));
        v[u] = q / (1.0f + metal::fast::exp(-q));
        const float4 a = abs(v[u]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
      }
      amax = max(amax, simd_shuffle_xor(amax, 1));
      amax = max(amax, simd_shuffle_xor(amax, 2));
      const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
      const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      uint32_t pk[4];
      int qsum = 0;
      HCA8_UNROLL for (int u = 0; u < 4; ++u) {
        const char4 q4 = char4(int4(clamp(rint(v[u] * inv_sc), -127.0f, 127.0f)));
        pk[u] = as_type<uint32_t>(q4);
        qsum += int(q4.x) + int(q4.y) + int(q4.z) + int(q4.w);
      }
      qsum += simd_shuffle_xor(qsum, 1);
      qsum += simd_shuffle_xor(qsum, 2);
      *reinterpret_cast<device uint4*>(qa_out + size_t(mr) * size_t(N) + size_t(c0)) =
          uint4(pk[0], pk[1], pk[2], pk[3]);
      if (gl == 0) {
        const size_t at = size_t(g_out) * size_t(M) + size_t(mr);
        sa_out[at] = sc;
        ra_out[at] = short(qsum);
      }
    }
"""

_A8_UP_TAIL_SRC = r"""
    constexpr int kFragM = 16;
    constexpr int kFragN = 32;
    constexpr int kWords64 = 16;
    constexpr uint32_t kCenter = 0x80808080u;
    constexpr int BM = kFragN * WM;

    const int M = int(qa_shape[0]);
    const int R = int(qa_shape[1]);
    const int groups = R / 64;

    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg % WM;
    const int sg_n = sg / WM;  // 0 -> streams 0,1; 1 -> streams 2,3
    const int h_tile = int(threadgroup_position_in_grid.x);
    const int h_base = h_tile * 16;
    const int tg_row0 = int(threadgroup_position_in_grid.y) * BM;
    const int tok_base = tg_row0 + sg_m * kFragN;

    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 coord = hca8_frag_coord(lane);
    const int y = int(coord.y);
    const int x = int(coord.x);
    const int cx = x >> 2;

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        kFragM, kFragN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

    auto ct_a =
        op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b =
        op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using ta_t = metal::remove_addrspace_t<decltype(ct_a)>;
    using tb_t = metal::remove_addrspace_t<decltype(ct_b)>;

    auto acc0 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();
    auto acc1 = op_acc.template get_destination_cooperative_tensor<ta_t, tb_t, int32_t>();

    float Cf[2][16];
    HCA8_UNROLL for (int i = 0; i < 2; ++i)
      HCA8_UNROLL for (int e = 0; e < 16; ++e) Cf[i][e] = 0.0f;

    const int s0 = sg_n * 2;
    const int s1 = s0 + 1;
    const int w_row = groups * kWords64;
    const device uint32_t* wb0 = w + size_t(s0 * H + h_base + y) * size_t(w_row);
    const device uint32_t* wb1 = w + size_t(s1 * H + h_base + y) * size_t(w_row);
    const size_t w_s8 = size_t(8) * size_t(w_row);
    const device T* sc0 = scales + size_t(s0 * H + h_base + y) * size_t(groups);
    const device T* sc1 = scales + size_t(s1 * H + h_base + y) * size_t(groups);
    const device T* bi0 = biases + size_t(s0 * H + h_base + y) * size_t(groups);
    const device T* bi1 = biases + size_t(s1 * H + h_base + y) * size_t(groups);
    const size_t m_s8 = size_t(8) * size_t(groups);

    if (tok_base < M) {
      for (int g = 0; g < groups; ++g) {
        const size_t w_off = size_t(g) * kWords64;
        const size_t k_off = size_t(g) * 64 + size_t(cx) * 16;
        uint4 wg[4];
        wg[0] = reinterpret_cast<const device uint4*>(wb0 + w_off)[cx];
        wg[1] = reinterpret_cast<const device uint4*>(wb0 + w_s8 + w_off)[cx];
        wg[2] = reinterpret_cast<const device uint4*>(wb1 + w_off)[cx];
        wg[3] = reinterpret_cast<const device uint4*>(wb1 + w_s8 + w_off)[cx];

        HCA8_UNROLL for (int s = 0; s < 2; ++s) {
          HCA8_UNROLL for (int q = 0; q < 4; ++q) {
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            const int m = min(tok_base + y + (q & 1) * 8 + (q >> 1) * 16, M - 1);
            const uint2 pair = *reinterpret_cast<const device uint2*>(
                qa + size_t(m) * size_t(R) + k_off + size_t(s) * 8);
            const char4 q0 = as_type<char4>(pair.x);
            const char4 q1 = as_type<char4>(pair.y);
            ct_b[base + 0] = q0.x;
            ct_b[base + 1] = q0.y;
            ct_b[base + 2] = q0.z;
            ct_b[base + 3] = q0.w;
            ct_b[16 + base + 0] = q1.x;
            ct_b[16 + base + 1] = q1.y;
            ct_b[16 + base + 2] = q1.z;
            ct_b[16 + base + 3] = q1.w;
          }
          HCA8_UNROLL for (int i = 0; i < 2; ++i) {
            HCA8_UNROLL for (int r = 0; r < 2; ++r) {
              const char4 q0 = as_type<char4>(wg[i * 2 + r][s * 2 + 0] ^ kCenter);
              const char4 q1 = as_type<char4>(wg[i * 2 + r][s * 2 + 1] ^ kCenter);
              ct_a[r * 4 + 0] = q0.x;
              ct_a[r * 4 + 1] = q0.y;
              ct_a[r * 4 + 2] = q0.z;
              ct_a[r * 4 + 3] = q0.w;
              ct_a[8 + r * 4 + 0] = q1.x;
              ct_a[8 + r * 4 + 1] = q1.y;
              ct_a[8 + r * 4 + 2] = q1.z;
              ct_a[8 + r * 4 + 3] = q1.w;
            }
            if (s == 0) {
              if (i == 0) op_set.run(ct_a, ct_b, acc0);
              else op_set.run(ct_a, ct_b, acc1);
            } else {
              if (i == 0) op_acc.run(ct_a, ct_b, acc0);
              else op_acc.run(ct_a, ct_b, acc1);
            }
          }
        }
        const device short* rrow = ra + size_t(g) * size_t(M);
        const device float* arow = sa + size_t(g) * size_t(M);
        float r_g[2][4], r_c[2][4], s_g[2][4];
        HCA8_UNROLL for (int h = 0; h < 2; ++h) {
          const int t0 = tok_base + h * kFragM + x;
          if constexpr (VEC_META != 0) {
            const short4 rv =
                *reinterpret_cast<const device short4*>(rrow + min(t0, M - 4));
            const float4 sv =
                *reinterpret_cast<const device float4*>(arow + min(t0, M - 4));
            HCA8_UNROLL for (int c = 0; c < 4; ++c) {
              r_g[h][c] = float(rv[c]);
              r_c[h][c] = 128.0f * r_g[h][c];
              s_g[h][c] = sv[c];
            }
          } else {
            HCA8_UNROLL for (int c = 0; c < 4; ++c) {
              const int tm = min(t0 + c, M - 1);
              r_g[h][c] = float(rrow[tm]);
              r_c[h][c] = 128.0f * r_g[h][c];
              s_g[h][c] = arow[tm];
            }
          }
        }
        float swv[2][2], bwv[2][2];
        swv[0][0] = float(sc0[g]);
        bwv[0][0] = float(bi0[g]);
        swv[0][1] = float(sc0[m_s8 + g]);
        bwv[0][1] = float(bi0[m_s8 + g]);
        swv[1][0] = float(sc1[g]);
        bwv[1][0] = float(bi1[g]);
        swv[1][1] = float(sc1[m_s8 + g]);
        bwv[1][1] = float(bi1[m_s8 + g]);
        HCA8_UNROLL for (int e = 0; e < 16; ++e) {
          const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
          Cf[0][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[0][r], float(acc0[e]) + r_c[h][c], bwv[0][r] * r_g[h][c]),
              Cf[0][e]);
          Cf[1][e] = metal::fma(
              s_g[h][c],
              metal::fma(swv[1][r], float(acc1[e]) + r_c[h][c], bwv[1][r] * r_g[h][c]),
              Cf[1][e]);
        }
      }
    }

    threadgroup half sm_gate[BM][4][16];
    if (tok_base < M) {
      HCA8_UNROLL for (int e = 0; e < 16; ++e) {
        const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
        const int rl = sg_m * 32 + h * kFragM + x + c;
        const int cl = y + r * 8;
        sm_gate[rl][s0][cl] = half(1.0f / (1.0f + metal::fast::exp(-Cf[0][e])));
        sm_gate[rl][s1][cl] = half(1.0f / (1.0f + metal::fast::exp(-Cf[1][e])));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int tl = int(thread_index_in_threadgroup);
    const int rl = tl >> 1;
    const int h_off = (tl & 1) * 8;
    const int mr = tg_row0 + rl;
    if (mr < M) {
      const float4 inv4 = *reinterpret_cast<const device float4*>(inv + size_t(mr) * HC);
      const device T* res_row =
          residual + size_t(mr) * size_t(HC * H) + size_t(h_base + h_off);
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      HCA8_UNROLL for (int s = 0; s < 4; ++s) {
        const vec<T, 8> rv =
            *reinterpret_cast<const device vec<T, 8>*>(res_row + size_t(s) * size_t(H));
        const vec<T, 8> nwv = *reinterpret_cast<const device vec<T, 8>*>(
            nw + size_t(s) * size_t(H) + size_t(h_base + h_off));
        const vec<half, 8> gv =
            *reinterpret_cast<const threadgroup vec<half, 8>*>(&sm_gate[rl][s][h_off]);
        const float is = inv4[s];
        HCA8_UNROLL for (int j = 0; j < 8; ++j) {
          const float xn = float(T(float(rv[j]) * is * (1.0f + float(nwv[j]))));
          acc[j] = fma(float(gv[j]), xn, acc[j]);
        }
      }
      vec<T, 8> out8;
      HCA8_UNROLL for (int j = 0; j < 8; ++j) {
        out8[j] = T(acc[j] * (1.0f / float(HC)));
      }
      *reinterpret_cast<device vec<T, 8>*>(
          mixed + size_t(mr) * size_t(H) + size_t(h_base + h_off)) = out8;
    }

    if constexpr (HAS_INJ) {
      if (h_tile == 0 && tl < BM) {
        const int mr_i = tg_row0 + tl;
        if (mr_i < M) {
          const size_t ip_base = size_t(mr_i) * 16;
          HCA8_UNROLL for (int c = 0; c < 4; ++c) {
            const float s_val = inj_part[ip_base + c] +
                inj_part[ip_base + 4 + c] + inj_part[ip_base + 8 + c] +
                inj_part[ip_base + 12 + c];
            const T q = T(s_val * (1.0f / float(HC)));
            inj[size_t(mr_i) * HC + c] = T(2.0f * float(hca8_sigmoid(q)));
          }
        }
      }
    }
"""


def a8_prefill_supported(module, rows: int, hc: int, hidden: int, dtype, inject) -> bool:
    """Whether the Q8 A8 NAX hyper-connection prefill kernels cover ``module``."""
    if rows < 256 or hc != 4 or hidden % 512 != 0:
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    if module.hc_lowrank < 64 or module.hc_lowrank % 64 != 0:
        return False
    if module.hc_norm.weight.dtype != dtype:
        return False
    projs = [module.input_mix_weight_down, module.input_mix_weight_up]
    if inject is not None:
        projs.append(inject)
    for proj in projs:
        if (
            getattr(proj, "bits", None) != 8
            or getattr(proj, "group_size", None) != GROUP_SIZE
            or getattr(proj, "mode", None) != "affine"
            or "bias" in proj
        ):
            return False
        if proj.scales.dtype != dtype or proj.biases.dtype != dtype:
            return False
    return True


def prefill_a8(
    module,
    flat,
    pending,
    rows: int,
    hc: int,
    hidden: int,
    dtype,
    eps_arr,
    inject,
):
    """Q8 INT8-activation NAX hyper-connection prefill (fused norm+StageA,
    Split-K down+SiLU+StageA, coalesced up+tail+inject).

    Returns ``(mixed, written_or_None, injection_or_None)``.
    """
    width = hc * hidden
    lowrank = module.hc_lowrank
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    nw = module.hc_norm.weight
    has_write = pending is not None
    has_inj = inject is not None
    branch = pending[0] if has_write else flat
    gate = pending[1] if has_write else flat
    inj_w = inject.weight if has_inj else down.weight
    inj_s = inject.scales if has_inj else down.scales
    inj_b = inject.biases if has_inj else down.biases

    k_n = _kernel(
        "omlx_qwen4_hc_a8_norm_inj_sa",
        ["x", "branch", "gate", "nw", "eps", "inj_w", "inj_s", "inj_b"],
        ["y_out", "inv", "qa", "sa", "ra", "inj_part"],
        _A8_NORM_INJ_SA_SRC,
        _A8_HC_HEADER,
    )
    y_out, inv, qa_in, sa_in, ra_in, inj_part = k_n(
        inputs=[flat, branch, gate, nw, eps_arr, inj_w, inj_s, inj_b],
        template=[
            ("T", dtype),
            ("K", width),
            ("H", hidden),
            ("HC", hc),
            ("HAS_WRITE", 1 if has_write else 0),
            ("HAS_INJ", 1 if has_inj else 0),
        ],
        grid=(128, hc, rows),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (rows, width) if has_write else (1,),
            (rows, hc),
            (rows, width),
            (width // GROUP_SIZE, rows),
            (width // GROUP_SIZE, rows),
            (rows, hc, hc) if has_inj else (1,),
        ],
        output_dtypes=[dtype, mx.float32, mx.int8, mx.float32, mx.int16, mx.float32],
    )
    residual = y_out if has_write else flat
    vec_meta = 1 if (rows >= 4 and (rows & 3) == 0) else 0
    sk = 4
    wm_d, wm_u = 1, 2
    bm_d, bm_u = 32 * wm_d, 32 * wm_u

    k_d = _kernel(
        "omlx_qwen4_hc_a8_down_sk",
        ["qa", "sa", "ra", "w", "scales", "biases"],
        ["part_out"],
        _A8_DOWN_SK_SRC,
        _A8_HC_HEADER,
    )
    (part,) = k_d(
        inputs=[qa_in, sa_in, ra_in, down.weight, down.scales, down.biases],
        template=[
            ("T", dtype),
            ("WM", wm_d),
            ("HC", hc),
            ("SK", sk),
            ("VEC_META", vec_meta),
        ],
        grid=((lowrank // 64) * 32, ((rows + bm_d - 1) // bm_d) * 2, sk * wm_d),
        threadgroup=(32, 2, wm_d),
        output_shapes=[(sk, rows, lowrank)],
        output_dtypes=[mx.float32],
    )

    k_sk = _kernel(
        "omlx_qwen4_hc_a8_sk_reduce_silu_sa",
        ["part_in"],
        ["qa_out", "sa_out", "ra_out"],
        _A8_SK_REDUCE_SILU_SA_SRC,
        _A8_HC_HEADER,
    )
    qa_act, sa_act, ra_act = k_sk(
        inputs=[part],
        template=[("N", lowrank), ("SK", sk), ("HC", hc)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (rows, lowrank),
            (lowrank // GROUP_SIZE, rows),
            (lowrank // GROUP_SIZE, rows),
        ],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )

    k_u = _kernel(
        "omlx_qwen4_hc_a8_up_tail",
        ["qa", "sa", "ra", "w", "scales", "biases", "residual", "inv", "nw", "inj_part"],
        ["mixed", "inj"],
        _A8_UP_TAIL_SRC,
        _A8_HC_HEADER,
    )
    mixed, inj_out = k_u(
        inputs=[
            qa_act,
            sa_act,
            ra_act,
            up.weight,
            up.scales,
            up.biases,
            residual,
            inv,
            nw,
            inj_part if has_inj else inv,
        ],
        template=[
            ("T", dtype),
            ("WM", wm_u),
            ("H", hidden),
            ("HC", hc),
            ("HAS_INJ", 1 if has_inj else 0),
            ("VEC_META", vec_meta),
        ],
        grid=((hidden // UP_COLS) * 32, ((rows + bm_u - 1) // bm_u) * 2, wm_u),
        threadgroup=(32, 2, wm_u),
        output_shapes=[(rows, hidden), (rows, hc) if has_inj else (1,)],
        output_dtypes=[dtype, dtype],
    )
    return mixed, (y_out if has_write else None), (inj_out if has_inj else None)
