# SPDX-License-Identifier: Apache-2.0
"""0-ULP CSR expert deduplication and Split-TG down combine for wide
Qwen3.5/Qwen4 MoE verify windows (M >= 24).

During wide speculative verification or batched MoE decode (M >= 16 rows),
multiple rows routinely route to the same experts and every row evaluates the
same shared expert. The baseline per-row window down projection streams each
routed expert's down weights once per (row, slot) and the shared expert's down
weights M times.

This module deduplicates the down projection while preserving 0-ULP bit
identity to one-token decode and keeping the existing RPS=2 gate+up kernel
untouched:

1. 1-TG heavy-first CSR compaction + 8-token packet emitter over (M, TOPK)
   assignments into (pkt_count, pkt_eid, pkt_span, u_slots). Splitting hot
   experts into <=8-token packets prevents tail serialization when a popular
   expert is hit by many tokens in the window.
2. High-occupancy 2-pass Split-TG down projection (split_v2: 4 routed rows per
   SG loaded once per packet, 2-row sub-passes for shared expert, 0 B TGP, 0
   barriers, packed_ushort4 loads directly consuming the existing gate+up
   output buffer without repacking).
3. Vectorized ushort4 L2-resident combine summing the TOPK slot outputs in
   exact ascending slot order and adding the sigmoid-gated shared projection.
"""

from __future__ import annotations

import os
from functools import cache

import mlx.core as mx

from .moe_verify_gather import _HEADER as _QMV_HEADER

DEDUP_MIN_ROWS = 24
_MAX_EXPERTS = 512


def is_dedup_enabled() -> bool:
    raw = os.environ.get("OMLX_QWEN35_MOE_VERIFY_DEDUP", "").strip().lower()
    return raw not in ("0", "false", "off", "no")


_DOWN_HELPERS = r"""
template <typename T, int K>
METAL_FUNC void qmv_down_4rows_stream(
    const device uint8_t* w0, const device T* s0, const device T* b0,
    size_t base_row,
    const device T* x_base,
    uint XW, int TOPK,
    const device uint* u_slots, uint p0, uint p1,
    const device T* scores,
    device T* slot_out, int N,
    uint simd_lid) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  constexpr int WBYTES = PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_w = int(simd_lid) * WBYTES;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  w0 += base_row * in_vec_size_w + lane_w;
  s0 += base_row * in_vec_size_g + lane_g;
  b0 += base_row * in_vec_size_g + lane_g;
  const int x_lane = int(simd_lid) * VALUES_PER_THREAD;

  if constexpr (BITS == 4 && FAST == 1 && K == BLOCK_SIZE) {
    // K == 512 (Qwen3.5/Qwen4-35B-A3B): entire row fits in one k-block.
    // Load all 4 rows' weights, scales, and biases once and reuse across p0..p1.
    const uint2 pw0 = *(const device uint2*)(w0 + 0 * in_vec_size_w);
    const uint2 pw1 = *(const device uint2*)(w0 + 1 * in_vec_size_w);
    const uint2 pw2 = *(const device uint2*)(w0 + 2 * in_vec_size_w);
    const uint2 pw3 = *(const device uint2*)(w0 + 3 * in_vec_size_w);
    const float sc0 = float(s0[0 * in_vec_size_g]), bs0 = float(b0[0 * in_vec_size_g]);
    const float sc1 = float(s0[1 * in_vec_size_g]), bs1 = float(b0[1 * in_vec_size_g]);
    const float sc2 = float(s0[2 * in_vec_size_g]), bs2 = float(b0[2 * in_vec_size_g]);
    const float sc3 = float(s0[3 * in_vec_size_g]), bs3 = float(b0[3 * in_vec_size_g]);
    #pragma clang loop unroll(disable)
    for (uint pi = p0; pi < p1; ++pi) {
      const uint sl = u_slots[pi];
      const uint row_t = sl / uint(TOPK), k_idx = sl % uint(TOPK);
      const device packed_ushort4* xa =
          (const device packed_ushort4*)(x_base + size_t(row_t) * XW + size_t(k_idx) * K + x_lane);
      float sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 4; ++j) {
        const vec<T, 4> vx = as_type<vec<T, 4>>(ushort4(xa[j]));
        sum += float(vx[0]) + float(vx[1]) + float(vx[2]) + float(vx[3]);
        const float x0 = float(vx[0]), x1 = float(vx[1]) / 16.0f,
                    x2 = float(vx[2]) / 256.0f, x3 = float(vx[3]) / 4096.0f;
        const uint sh = uint(j & 1) * 16u;
        const uint wv0 = ((j < 2) ? pw0.x : pw0.y) >> sh;
        const uint wv1 = ((j < 2) ? pw1.x : pw1.y) >> sh;
        const uint wv2 = ((j < 2) ? pw2.x : pw2.y) >> sh;
        const uint wv3 = ((j < 2) ? pw3.x : pw3.y) >> sh;
        a0 += x0 * (wv0 & 0x000fu) + x1 * (wv0 & 0x00f0u) + x2 * (wv0 & 0x0f00u) + x3 * (wv0 & 0xf000u);
        a1 += x0 * (wv1 & 0x000fu) + x1 * (wv1 & 0x00f0u) + x2 * (wv1 & 0x0f00u) + x3 * (wv1 & 0xf000u);
        a2 += x0 * (wv2 & 0x000fu) + x1 * (wv2 & 0x00f0u) + x2 * (wv2 & 0x0f00u) + x3 * (wv2 & 0xf000u);
        a3 += x0 * (wv3 & 0x000fu) + x1 * (wv3 & 0x00f0u) + x2 * (wv3 & 0x0f00u) + x3 * (wv3 & 0xf000u);
      }
      const float r0 = simd_sum(sc0 * a0 + sum * bs0);
      const float r1 = simd_sum(sc1 * a1 + sum * bs1);
      const float r2 = simd_sum(sc2 * a2 + sum * bs2);
      const float r3 = simd_sum(sc3 * a3 + sum * bs3);
      if (simd_lid == 0u) {
        const float sc = float(scores[sl]);
        const size_t dst = size_t(sl) * N + (base_row % uint(N));
        slot_out[dst + 0] = T(float(static_cast<T>(r0)) * sc);
        slot_out[dst + 1] = T(float(static_cast<T>(r1)) * sc);
        slot_out[dst + 2] = T(float(static_cast<T>(r2)) * sc);
        slot_out[dst + 3] = T(float(static_cast<T>(r3)) * sc);
      }
    }
    return;
  }

  // General affine quantization (e.g. 5-bit K=640, 6-bit, 8-bit): process up to
  // 2 tokens per pass across 4 output rows.
  #pragma clang loop unroll(disable)
  for (uint pi = p0; pi < p1; pi += 2u) {
    const bool has1 = (pi + 1u) < p1;
    const uint sl0 = u_slots[pi];
    const uint sl1 = has1 ? u_slots[pi + 1u] : sl0;
    const device T* xp0 = x_base + size_t(sl0 / uint(TOPK)) * XW + size_t(sl0 % uint(TOPK)) * K + x_lane;
    const device T* xp1 = x_base + size_t(sl1 / uint(TOPK)) * XW + size_t(sl1 % uint(TOPK)) * K + x_lane;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f, b3v = 0.0f;
    const device uint8_t* wp = w0;
    const device T* sp = s0;
    const device T* bp = b0;
    int k = 0;
    #pragma clang loop unroll(disable)
    for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
      float xt0[VALUES_PER_THREAD];
      const float sum0 = load_vector<T>(xp0 + k, xt0);
      a0 += qdot_n(wp + 0 * in_vec_size_w, xt0, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum0, VALUES_PER_THREAD);
      a1 += qdot_n(wp + 1 * in_vec_size_w, xt0, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum0, VALUES_PER_THREAD);
      a2 += qdot_n(wp + 2 * in_vec_size_w, xt0, float(sp[2 * in_vec_size_g]), float(bp[2 * in_vec_size_g]), sum0, VALUES_PER_THREAD);
      a3 += qdot_n(wp + 3 * in_vec_size_w, xt0, float(sp[3 * in_vec_size_g]), float(bp[3 * in_vec_size_g]), sum0, VALUES_PER_THREAD);
      if (has1) {
        float xt1[VALUES_PER_THREAD];
        const float sum1 = load_vector<T>(xp1 + k, xt1);
        b0v += qdot_n(wp + 0 * in_vec_size_w, xt1, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum1, VALUES_PER_THREAD);
        b1v += qdot_n(wp + 1 * in_vec_size_w, xt1, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum1, VALUES_PER_THREAD);
        b2v += qdot_n(wp + 2 * in_vec_size_w, xt1, float(sp[2 * in_vec_size_g]), float(bp[2 * in_vec_size_g]), sum1, VALUES_PER_THREAD);
        b3v += qdot_n(wp + 3 * in_vec_size_w, xt1, float(sp[3 * in_vec_size_g]), float(bp[3 * in_vec_size_g]), sum1, VALUES_PER_THREAD);
      }
      wp += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sp += BLOCK_SIZE / GS;
      bp += BLOCK_SIZE / GS;
    }
    if constexpr (!FAST) {
      const int rem = clamp(int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
      if (rem > 0) {
        float xt0[VALUES_PER_THREAD];
        const float sum0 = load_vector_safe<T>(xp0 + k, xt0, rem);
        a0 += qdot_n(wp + 0 * in_vec_size_w, xt0, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum0, rem);
        a1 += qdot_n(wp + 1 * in_vec_size_w, xt0, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum0, rem);
        a2 += qdot_n(wp + 2 * in_vec_size_w, xt0, float(sp[2 * in_vec_size_g]), float(bp[2 * in_vec_size_g]), sum0, rem);
        a3 += qdot_n(wp + 3 * in_vec_size_w, xt0, float(sp[3 * in_vec_size_g]), float(bp[3 * in_vec_size_g]), sum0, rem);
        if (has1) {
          float xt1[VALUES_PER_THREAD];
          const float sum1 = load_vector_safe<T>(xp1 + k, xt1, rem);
          b0v += qdot_n(wp + 0 * in_vec_size_w, xt1, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum1, rem);
          b1v += qdot_n(wp + 1 * in_vec_size_w, xt1, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum1, rem);
          b2v += qdot_n(wp + 2 * in_vec_size_w, xt1, float(sp[2 * in_vec_size_g]), float(bp[2 * in_vec_size_g]), sum1, rem);
          b3v += qdot_n(wp + 3 * in_vec_size_w, xt1, float(sp[3 * in_vec_size_g]), float(bp[3 * in_vec_size_g]), sum1, rem);
        }
      }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (has1) { b0v = simd_sum(b0v); b1v = simd_sum(b1v); b2v = simd_sum(b2v); b3v = simd_sum(b3v); }
    if (simd_lid == 0u) {
      const float sc0 = float(scores[sl0]);
      const size_t dst0 = size_t(sl0) * N + (base_row % uint(N));
      slot_out[dst0 + 0] = T(float(static_cast<T>(a0)) * sc0);
      slot_out[dst0 + 1] = T(float(static_cast<T>(a1)) * sc0);
      slot_out[dst0 + 2] = T(float(static_cast<T>(a2)) * sc0);
      slot_out[dst0 + 3] = T(float(static_cast<T>(a3)) * sc0);
      if (has1) {
        const float sc1 = float(scores[sl1]);
        const size_t dst1 = size_t(sl1) * N + (base_row % uint(N));
        slot_out[dst1 + 0] = T(float(static_cast<T>(b0v)) * sc1);
        slot_out[dst1 + 1] = T(float(static_cast<T>(b1v)) * sc1);
        slot_out[dst1 + 2] = T(float(static_cast<T>(b2v)) * sc1);
        slot_out[dst1 + 3] = T(float(static_cast<T>(b3v)) * sc1);
      }
    }
  }
}

template <typename T, int KS>
METAL_FUNC void qmv_shared_down_2rows_stream(
    const device uint8_t* w0, const device T* s0, const device T* b0,
    size_t base_row,
    const device T* x_base, uint XW, int TOPK, int K, int M,
    device T* shared_out, int N,
    uint simd_lid) {
  constexpr int in_vec_size_w = KS * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = KS / GS;
  constexpr int WBYTES = PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_w = int(simd_lid) * WBYTES;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  w0 += base_row * in_vec_size_w + lane_w;
  s0 += base_row * in_vec_size_g + lane_g;
  b0 += base_row * in_vec_size_g + lane_g;
  const int x_lane = int(simd_lid) * VALUES_PER_THREAD;

  if constexpr (BITS == 8 && FAST == 1 && KS == 2 * BLOCK_SIZE) {
    // KS == 512, 8-bit (2 blocks of 256): unpack both blocks for 2 rows once
    // and stream all M tokens through registers.
    constexpr int blk_w = BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    constexpr int blk_g = BLOCK_SIZE / GS;
    const uint2 a0 = *(const device uint2*)(w0 + 0 * in_vec_size_w);
    const uint2 a1 = *(const device uint2*)(w0 + 0 * in_vec_size_w + blk_w);
    const uint2 b0w = *(const device uint2*)(w0 + 1 * in_vec_size_w);
    const uint2 b1w = *(const device uint2*)(w0 + 1 * in_vec_size_w + blk_w);
    const half4 lo0_0 = half4(as_type<uchar4>(a0.x)), hi0_0 = half4(as_type<uchar4>(a0.y));
    const half4 lo1_0 = half4(as_type<uchar4>(a1.x)), hi1_0 = half4(as_type<uchar4>(a1.y));
    const half4 lo0_1 = half4(as_type<uchar4>(b0w.x)), hi0_1 = half4(as_type<uchar4>(b0w.y));
    const half4 lo1_1 = half4(as_type<uchar4>(b1w.x)), hi1_1 = half4(as_type<uchar4>(b1w.y));
    const float s0_0 = float(s0[0 * in_vec_size_g]), bs0_0 = float(b0[0 * in_vec_size_g]);
    const float s1_0 = float(s0[0 * in_vec_size_g + blk_g]), bs1_0 = float(b0[0 * in_vec_size_g + blk_g]);
    const float s0_1 = float(s0[1 * in_vec_size_g]), bs0_1 = float(b0[1 * in_vec_size_g]);
    const float s1_1 = float(s0[1 * in_vec_size_g + blk_g]), bs1_1 = float(b0[1 * in_vec_size_g + blk_g]);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < M; ++t) {
      float acc0 = 0.0f, acc1 = 0.0f;
      const device T* xt = x_base + size_t(t) * XW + TOPK * K + x_lane;
      _Pragma("clang loop unroll(full)")
      for (int blk = 0; blk < 2; ++blk) {
        const device packed_ushort4* xa = (const device packed_ushort4*)(xt + uint(blk) * uint(BLOCK_SIZE));
        const vec<T, 4> v0 = as_type<vec<T, 4>>(ushort4(xa[0]));
        const vec<T, 4> v1 = as_type<vec<T, 4>>(ushort4(xa[1]));
        float sum = 0.0f;
        sum += float(v0[0]); sum += float(v0[1]); sum += float(v0[2]); sum += float(v0[3]);
        sum += float(v1[0]); sum += float(v1[1]); sum += float(v1[2]); sum += float(v1[3]);
        const half4 l0 = blk == 0 ? lo0_0 : lo1_0, h0 = blk == 0 ? hi0_0 : hi1_0;
        const half4 l1 = blk == 0 ? lo0_1 : lo1_1, h1 = blk == 0 ? hi0_1 : hi1_1;
        float d0 = 0.0f, d1 = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) { d0 += float(v0[i]) * float(l0[i]); d1 += float(v0[i]) * float(l1[i]); }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) { d0 += float(v1[i]) * float(h0[i]); d1 += float(v1[i]) * float(h1[i]); }
        acc0 += (blk == 0 ? s0_0 : s1_0) * d0 + sum * (blk == 0 ? bs0_0 : bs1_0);
        acc1 += (blk == 0 ? s0_1 : s1_1) * d1 + sum * (blk == 0 ? bs0_1 : bs1_1);
      }
      const float r0 = simd_sum(acc0), r1 = simd_sum(acc1);
      if (simd_lid == 0u) {
        const T gate_val = x_base[size_t(t) * XW + TOPK * K + KS];
        T sg = omlx_dedup_sigmoid_exact<T>(gate_val);
        shared_out[size_t(t) * N + base_row + 0] = T(float(sg) * float(static_cast<T>(r0)));
        shared_out[size_t(t) * N + base_row + 1] = T(float(sg) * float(static_cast<T>(r1)));
      }
    }
    return;
  }

  // General shared expert down (2 rows at once)
  #pragma clang loop unroll(disable)
  for (int t = 0; t < M; ++t) {
    const device T* xp = x_base + size_t(t) * XW + TOPK * K + x_lane;
    float a0 = 0.0f, a1 = 0.0f;
    const device uint8_t* wp = w0;
    const device T* sp = s0;
    const device T* bp = b0;
    int k = 0;
    #pragma clang loop unroll(disable)
    for (; k < (FAST ? KS : KS - BLOCK_SIZE); k += BLOCK_SIZE) {
      float xt[VALUES_PER_THREAD];
      const float sum = load_vector<T>(xp + k, xt);
      a0 += qdot_n(wp + 0 * in_vec_size_w, xt, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum, VALUES_PER_THREAD);
      a1 += qdot_n(wp + 1 * in_vec_size_w, xt, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum, VALUES_PER_THREAD);
      wp += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sp += BLOCK_SIZE / GS;
      bp += BLOCK_SIZE / GS;
    }
    if constexpr (!FAST) {
      const int rem = clamp(int(KS - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
      if (rem > 0) {
        float xt[VALUES_PER_THREAD];
        const float sum = load_vector_safe<T>(xp + k, xt, rem);
        a0 += qdot_n(wp + 0 * in_vec_size_w, xt, float(sp[0 * in_vec_size_g]), float(bp[0 * in_vec_size_g]), sum, rem);
        a1 += qdot_n(wp + 1 * in_vec_size_w, xt, float(sp[1 * in_vec_size_g]), float(bp[1 * in_vec_size_g]), sum, rem);
      }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (simd_lid == 0u) {
      const T gate_val = x_base[size_t(t) * XW + TOPK * K + KS];
      T sg = omlx_dedup_sigmoid_exact<T>(gate_val);
      shared_out[size_t(t) * N + base_row + 0] = T(float(sg) * float(static_cast<T>(a0)));
      shared_out[size_t(t) * N + base_row + 1] = T(float(sg) * float(static_cast<T>(a1)));
    }
  }
}
"""

_DEDUP_COMMON = r"""
using namespace metal;

template <typename T>
inline T omlx_dedup_sigmoid_exact(T gate_val) {
  if constexpr (metal::is_same<T, half>::value) {
    auto y = half(1.0f) / (half(1.0f) + metal::precise::exp(metal::abs(gate_val)));
    return (gate_val < half(0.0f)) ? y : half(1.0f) - y;
  } else {
    const float g = float(gate_val);
    const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
    const T sy = T(metal::precise::divide(1.0f, float(e)));
    return g < 0.0f ? sy : T(1.0f - float(sy));
  }
}
"""


def _dedup_format_header(namespace: str, fmt) -> str:
    qmv = (
        _QMV_HEADER.replace("__BITS__", str(fmt.bits))
        .replace("__GS__", str(fmt.group_size))
        .replace("__FAST__", "1" if fmt.fast else "0")
    )
    return (
        f"namespace {namespace} {{\n"
        + qmv
        + _DOWN_HELPERS
        + f"\n}}  // namespace {namespace}\n"
    )


def _fmt_tag(fmt) -> str:
    return f"b{fmt.bits}_g{fmt.group_size}_{'f' if fmt.fast else 's'}"


_CSR_PKT8_SOURCE = r"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    constexpr uint SLOTS = uint(M * TOPK);
    threadgroup atomic_uint tg_cnt[512];
    threadgroup uint tg_ord[512];
    threadgroup uint tg_hcnt[512];
    threadgroup uint tg_ueid[512];
    threadgroup atomic_uint tg_cur[512];
    threadgroup uint sg_cnt[80];
    threadgroup uint sg_sum[16];

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < SLOTS; s += 512u) {
      atomic_fetch_add_explicit(&tg_cnt[uint(rhs[s])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = tid < uint(NE) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    const uint bk = cnt >= 5u ? 0u : (cnt == 0u ? 5u : 5u - cnt);
    uint my_off = 0u;
    const uint lane_mask = (1u << lane) - 1u;
    _Pragma("clang loop unroll(full)")
    for (uint b = 0u; b < 5u; ++b) {
      const bool ok = (cnt != 0u) && (bk == b);
      const uint bt = uint(simd_vote::vote_t(simd_ballot(ok)));
      if (ok) { my_off = popcount(bt & lane_mask); }
      if (lane == 0u) { sg_cnt[b * 16u + sg] = popcount(bt); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint c0 = sg_cnt[lane], p0 = simd_prefix_exclusive_sum(c0);
      sg_cnt[lane] = p0;
      const uint s0 = simd_broadcast(p0 + c0, ushort(31));
      const uint c1 = sg_cnt[32u + lane], p1 = simd_prefix_exclusive_sum(c1);
      sg_cnt[32u + lane] = s0 + p1;
      const uint s1 = s0 + simd_broadcast(p1 + c1, ushort(31));
      const uint c2 = lane < 16u ? sg_cnt[64u + lane] : 0u;
      const uint p2 = simd_prefix_exclusive_sum(c2);
      if (lane < 16u) { sg_cnt[64u + lane] = s1 + p2; }
    }
    tg_hcnt[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt != 0u) {
      const uint o = sg_cnt[bk * 16u + sg] + my_off;
      tg_ueid[o] = tid;
      tg_ord[tid] = o;
      tg_hcnt[o] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hc = tg_hcnt[tid];
    const uint hp = simd_prefix_exclusive_sum(hc);
    if (lane == 31u) { sg_sum[sg] = hp + hc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint sc = lane < 16u ? sg_sum[lane] : 0u;
      const uint sp = simd_prefix_exclusive_sum(sc);
      if (lane < 16u) { sg_sum[lane] = sp; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off_o = sg_sum[sg] + hp;
    atomic_store_explicit(&tg_cur[tid], off_o, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < SLOTS; s += 512u) {
      const uint o = tg_ord[uint(rhs[s])];
      const uint pos = atomic_fetch_add_explicit(&tg_cur[o], 1u, memory_order_relaxed);
      u_slots[pos] = s;
    }
    // Split each expert into <=8-token work packets (prevents hot-expert tail serialization).
    const uint npkt = (hc + 7u) >> 3;
    const uint pp = simd_prefix_exclusive_sum(npkt);
    if (lane == 31u) { sg_sum[sg] = pp + npkt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint pc = lane < 16u ? sg_sum[lane] : 0u;
      const uint ps = simd_prefix_exclusive_sum(pc);
      if (lane < 16u) { sg_sum[lane] = ps; }
      if (lane == 15u) { pkt_count[0] = ps + pc; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (npkt != 0u) {
      const uint pbase = sg_sum[sg] + pp;
      const uint my_eid = tg_ueid[tid];
      for (uint j = 0u; j < npkt; ++j) {
        const uint p0 = off_o + j * 8u;
        const uint p1 = min(off_o + hc, p0 + 8u);
        pkt_eid[pbase + j] = my_eid;
        pkt_span[pbase + j] = p0 | (p1 << 16u);
      }
    }
"""


@cache
def _csr_pkt8_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_window_csr_pkt8",
        input_names=["rhs"],
        output_names=["pkt_count", "pkt_eid", "pkt_span", "u_slots"],
        header="using namespace metal;\n",
        source=_CSR_PKT8_SOURCE,
    )


_DOWN_SPLIT_DEDUP_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr uint XW = uint(TOPK * K + KS + 1);
    constexpr uint NTILES = uint(N / 16);
    const uint tile = threadgroup_position_in_grid.y;

    if (tile < NTILES) {
      const size_t base_row = size_t(tile * 4u + simd_gid) * 4u;
      sd::qmv_shared_down_2rows_stream<T, KS>(
          (const device uint8_t*)sd_w, sd_s, sd_b, base_row,
          x, XW, TOPK, K, M, shared_out, N, simd_lid);
      sd::qmv_shared_down_2rows_stream<T, KS>(
          (const device uint8_t*)sd_w, sd_s, sd_b, base_row + 2u,
          x, XW, TOPK, K, M, shared_out, N, simd_lid);
      return;
    }

    const uint n_items = min(pkt_count[0], uint(M * TOPK)) * NTILES;
    constexpr uint STRIDE = uint(STRIDE_E) * NTILES;
    for (uint item = tile - NTILES; item < n_items; item += STRIDE) {
      const uint pk = item / NTILES;
      const uint nt = item % NTILES;
      const size_t base_row = size_t(pkt_eid[pk]) * uint(N) + size_t(nt * 4u + simd_gid) * 4u;
      const uint span = pkt_span[pk];
      const uint p0 = span & 0xFFFFu, p1 = span >> 16u;
      rd::qmv_down_4rows_stream<T, K>(
          (const device uint8_t*)w, scales, biases, base_row,
          x, XW, TOPK, u_slots, p0, p1, scores, slot_out, N, simd_lid);
    }
"""


@cache
def _down_split_dedup_kernel(routed, shared):
    header = (
        _DEDUP_COMMON
        + _dedup_format_header("rd", routed)
        + _dedup_format_header("sd", shared)
    )
    return mx.fast.metal_kernel(
        name=f"omlx_qwen35_moe_down_split_pkt8_{_fmt_tag(routed)}_shared_{_fmt_tag(shared)}",
        input_names=[
            "x", "w", "scales", "biases",
            "sd_w", "sd_s", "sd_b",
            "pkt_count", "pkt_eid", "pkt_span", "u_slots", "scores",
        ],
        output_names=["shared_out", "slot_out"],
        header=header,
        source=_DOWN_SPLIT_DEDUP_SOURCE,
    )


_DOWN_SPLIT_REDUCE_SOURCE = r"""
    const uint t = threadgroup_position_in_grid.y;
    const uint col4 = (threadgroup_position_in_grid.z * 32u + thread_index_in_simdgroup) * 4u;
    if (col4 >= uint(N)) { return; }
    const vec<T, 4> sh = as_type<vec<T, 4>>(*(const device ushort4*)(shared_out + size_t(t) * N + col4));
    // Exact MLX col_reduce_small order: fold slots j, j + 8 onto lane[j % 8],
    // then reduce lanes 1..7 onto lane 0 in ascending order.
    vec<T, 4> lanes[8];
    _Pragma("clang loop unroll(full)")
    for (uint l = 0u; l < 8u; ++l) { lanes[l] = vec<T, 4>(T(0.0f)); }
    _Pragma("clang loop unroll(full)")
    for (uint k = 0u; k < uint(TOPK); ++k) {
      const vec<T, 4> v = as_type<vec<T, 4>>(*(const device ushort4*)(slot_out + (size_t(t) * uint(TOPK) + k) * N + col4));
      const uint l = k & 7u;
      lanes[l][0] = T(float(v[0]) + float(lanes[l][0]));
      lanes[l][1] = T(float(v[1]) + float(lanes[l][1]));
      lanes[l][2] = T(float(v[2]) + float(lanes[l][2]));
      lanes[l][3] = T(float(v[3]) + float(lanes[l][3]));
    }
    vec<T, 4> acc = lanes[0];
    _Pragma("clang loop unroll(full)")
    for (uint l = 1u; l < 8u; ++l) {
      acc[0] = T(float(lanes[l][0]) + float(acc[0]));
      acc[1] = T(float(lanes[l][1]) + float(acc[1]));
      acc[2] = T(float(lanes[l][2]) + float(acc[2]));
      acc[3] = T(float(lanes[l][3]) + float(acc[3]));
    }
    const vec<T, 4> res = vec<T, 4>(
        T(float(acc[0]) + float(sh[0])),
        T(float(acc[1]) + float(sh[1])),
        T(float(acc[2]) + float(sh[2])),
        T(float(acc[3]) + float(sh[3])));
    *(device ushort4*)(y + size_t(t) * N + col4) = as_type<ushort4>(res);
"""


@cache
def _down_split_reduce_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen35_moe_down_split_reduce_v2",
        input_names=["shared_out", "slot_out"],
        output_names=["y"],
        header="using namespace metal;\n",
        source=_DOWN_SPLIT_REDUCE_SOURCE,
    )


def can_dedup_formats(
    d_fmt, sd_fmt, hidden: int, inter: int, shared_width: int, num_experts: int
) -> bool:
    return (
        d_fmt.mode == "affine"
        and sd_fmt.mode == "affine"
        and hidden % 16 == 0
        and inter % 16 == 0
        and shared_width % 16 == 0
        and 1 <= num_experts <= _MAX_EXPERTS
    )


def build_dedup_kernels(
    d_fmt, sd_fmt, num_experts: int, hidden: int, inter: int, shared_width: int
):
    if not can_dedup_formats(d_fmt, sd_fmt, hidden, inter, shared_width, num_experts):
        return None
    return (
        _csr_pkt8_kernel(),
        _down_split_dedup_kernel(d_fmt, sd_fmt),
        _down_split_reduce_kernel(),
        num_experts,
        inter,
        shared_width,
    )


def run_dedup_down(plan, h, indices, scores):
    """Run 0-ULP 8-token packet CSR + Split-TG deduplicated down + combine."""
    csr_k, down_k, red_k, num_experts, inter, shared_width = plan.dedup
    rows = h.shape[0]
    top_k = plan.top_k
    slots = rows * top_k
    pkt_count, pkt_eid, pkt_span, u_slots = csr_k(
        inputs=[indices],
        template=[("NE", num_experts), ("M", rows), ("TOPK", top_k)],
        grid=(32, 16, 1),
        threadgroup=(32, 16, 1),
        output_shapes=[(1,), (slots,), (slots,), (slots,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )
    ntiles = plan.hidden // 16
    stride_e = min(slots, 64 if rows <= 16 else 96)
    shared_out, slot_out = down_k(
        inputs=[
            h, *plan.down_operands, *plan.shared_down_operands,
            pkt_count, pkt_eid, pkt_span, u_slots, scores,
        ],
        template=[
            ("T", plan.dtype), ("K", inter), ("KS", shared_width), ("N", plan.hidden),
            ("TOPK", top_k), ("M", rows), ("STRIDE_E", stride_e),
        ],
        grid=(32, 4 * ntiles * (1 + stride_e), 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, plan.hidden), (slots, plan.hidden)],
        output_dtypes=[plan.dtype, plan.dtype],
    )
    col_groups = (plan.hidden // 4 + 31) // 32
    return red_k(
        inputs=[shared_out, slot_out],
        template=[("T", plan.dtype), ("N", plan.hidden), ("TOPK", top_k)],
        grid=(32, rows, col_groups),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]
