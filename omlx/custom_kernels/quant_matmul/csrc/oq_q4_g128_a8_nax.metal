// SPDX-License-Identifier: Apache-2.0
// Q4 GS128 A8 GEMM on the M5 NAX tensor units.
//
// The packed codes and the [N, K/128] scales and biases are read as the
// checkpoint stores them, so a projection needs no second copy of either.
// Activations come from Stage A v8, which GS64 projections of the same input
// share: Qa holds the even codes of every eight before the odd ones, and Ra
// has one sum per 64 inputs, two of which make a group here.
//
// The tensor op computes C[16 x 32] = A[16 x 32] * B[32 x 32]^T per step.
// Weights are A (16 rows) and activations are B (32 tokens): a lane's
// accumulator elements sit in the weight rows whose codes it loads, so its
// scales and biases are scalar loads, and Ra and Sa are four-wide loads.

#if __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)

// clang-format off
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
// clang-format on

using namespace metal;
using namespace mlx::steel;

namespace {
constant constexpr int kGroup = 128;
constant constexpr int kFragM = 16;
constant constexpr int kFragN = 32;
constant constexpr int kFragK = 32;
constant constexpr int kFrags = 2; // weight fragments per simdgroup
constant constexpr int kDestElems = 16;
// A lane owns 32 consecutive codes of a group: one uint4 of weights and eight
// char4 of activations, consumed in four steps.
constant constexpr int kSteps = kGroup / kFragK;
constant constexpr int kLaneQuads = 8;
} // namespace

// One simdgroup owns 32 weight rows x 32 tokens. WM simdgroups tile tokens and
// WN tile weight rows.
template <typename T, int WM, int WN>
[[kernel]] void oq_q4_g128_a8_qmm_t_nax(
    const device int8_t* qa [[buffer(0)]],
    const device float* sa [[buffer(1)]],
    const device short* ra [[buffer(2)]], // [K/64, M]
    const device uint32_t* w [[buffer(3)]],
    const device T* scales [[buffer(4)]], // [N, K/128]
    const device T* biases [[buffer(5)]], // [N, K/128]
    device T* out [[buffer(6)]],
    const constant int& K [[buffer(7)]],
    const constant int& N [[buffer(8)]],
    const constant int& M [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr int BM = kFragN * WM;
  constexpr int BN = kFrags * kFragM * WN;

  const int groups = K / kGroup;
  const short2 coord = BaseNAXFrag::get_coord();
  const int x = int(coord.x);
  const int y = int(coord.y);
  const int tok_base = int(tid.y) * BM + (int(simd_gid) % WM) * kFragN;
  const int n_lane =
      int(tid.x) * BN + (int(simd_gid) / WM) * (kFrags * kFragM) + y;

  constexpr auto desc = matmul2d_descriptor(
      kFragM,
      kFragN,
      kFragK,
      /* transpose_left = */ false,
      /* transpose_right = */ true,
      /* relaxed_precision = */ false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(
      kFragM,
      kFragN,
      kFragK,
      /* transpose_left = */ false,
      /* transpose_right = */ true,
      /* relaxed_precision = */ false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, metal::execution_simdgroup> op;
  matmul2d<desc_set, metal::execution_simdgroup> op_set;

  auto ct_a =
      op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      int32_t>();

  float Cf[kFrags][kDestElems];
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < kFrags; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kDestElems; ++e) {
      Cf[i][e] = 0.0f;
    }
  }

  // Weight row q of the lane is n_lane + 8 q, with fragment i = q >> 1.
  const int lane = x >> 2;
  const size_t row_quads = size_t(8) * size_t(groups) * 4;
  const device uint4* wl =
      reinterpret_cast<const device uint4*>(w) + size_t(n_lane) * groups * 4 + lane;
  const device char4* ql =
      reinterpret_cast<const device char4*>(qa) + lane * kLaneQuads;
  const device T* srow = scales + size_t(n_lane) * groups;
  const device T* brow = biases + size_t(n_lane) * groups;
  const size_t meta_stride8 = size_t(8) * groups;
  const bool vec_ok = (M & 3) == 0;

  for (int g = 0; g < groups; ++g) {
    uint4 wg[2 * kFrags];
    STEEL_PRAGMA_UNROLL
    for (int q = 0; q < 2 * kFrags; ++q) {
      wg[q] = wl[size_t(q) * row_quads + size_t(g) * 4];
    }

    STEEL_PRAGMA_UNROLL
    for (int t = 0; t < kSteps; ++t) {
      // Rows past M read row M-1 and are never stored.
      STEEL_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const int m = min(tok_base + y + 8 * q, M - 1);
        const device char4* qr =
            ql + size_t(m) * (K / 4) + size_t(g) * (kGroup / 4) + 2 * t;
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          const char4 quad = qr[h];
          STEEL_PRAGMA_UNROLL
          for (int j = 0; j < 4; ++j) {
            ct_b[16 * h + 4 * q + j] = quad[j];
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < kFrags; ++i) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          const uint32_t word = wg[2 * i + r][t];
          const char4 even = as_type<char4>(word & 0x0f0f0f0fu);
          const char4 odd = as_type<char4>((word >> 4) & 0x0f0f0f0fu);
          STEEL_PRAGMA_UNROLL
          for (int j = 0; j < 4; ++j) {
            ct_a[4 * r + j] = even[j];
            ct_a[8 + 4 * r + j] = odd[j];
          }
        }
        if (t == 0) {
          if (i == 0) {
            op_set.run(ct_a, ct_b, acc0);
          } else {
            op_set.run(ct_a, ct_b, acc1);
          }
        } else {
          if (i == 0) {
            op.run(ct_a, ct_b, acc0);
          } else {
            op.run(ct_a, ct_b, acc1);
          }
        }
      }
    }

    // Element e is weight row 8 r + 16 i and token x + c + 16 h, with
    // h = e >> 3, r = (e & 7) >> 2 and c = e & 3.
    const device short* r0 = ra + size_t(2 * g) * M;
    const device short* r1 = r0 + M;
    float4 r_g[2];
    STEEL_PRAGMA_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int t0 = tok_base + h * kFragM + x;
      if (vec_ok) {
        const int m = min(t0, M - 4);
        r_g[h] = float4(
            int4(*reinterpret_cast<const device short4*>(r0 + m)) +
            int4(*reinterpret_cast<const device short4*>(r1 + m)));
      } else {
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          const int m = min(t0 + c, M - 1);
          r_g[h][c] = float(int(r0[m]) + int(r1[m]));
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const float s0 = float(srow[r * meta_stride8 + g]);
      const float b0 = float(brow[r * meta_stride8 + g]);
      const float s1 = float(srow[(r + 2) * meta_stride8 + g]);
      const float b1 = float(brow[(r + 2) * meta_stride8 + g]);
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          const int e = 8 * h + 4 * r + c;
          Cf[0][e] = metal::fma(
              s0, float(acc0[e]), metal::fma(b0, r_g[h][c], Cf[0][e]));
          Cf[1][e] = metal::fma(
              s1, float(acc1[e]), metal::fma(b1, r_g[h][c], Cf[1][e]));
        }
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (int e = 0; e < kDestElems; ++e) {
    const int m = tok_base + (e >> 3) * kFragM + x + (e & 3);
    if (m < M) {
      const int n = n_lane + ((e & 7) >> 2) * 8;
      out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(sa[m] * Cf[0][e]);
      out[size_t(m) * size_t(N) + size_t(n + kFragM)] =
          static_cast<T>(sa[m] * Cf[1][e]);
    }
  }
}

#define instantiate_oq_q4_g128_a8_qmm_t_nax(type, wm, wn)                     \
  instantiate_kernel(                                                         \
      "oq_q4_g128_a8_qmm_t_nax_" #type "_wm_" #wm "_wn_" #wn,                 \
      oq_q4_g128_a8_qmm_t_nax,                                                \
      type,                                                                   \
      wm,                                                                     \
      wn)

instantiate_oq_q4_g128_a8_qmm_t_nax(float16_t, 1, 2);
instantiate_oq_q4_g128_a8_qmm_t_nax(bfloat16_t, 1, 2);

#endif // __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
