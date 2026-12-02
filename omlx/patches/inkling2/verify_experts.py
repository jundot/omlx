# SPDX-License-Identifier: Apache-2.0
"""NVFP4, MXFP8 and affine routed experts for row-exact verify blocks, by expert.

A row-exact verify block keeps ``gather_qmm``'s unsorted per-pair gather, so
every (row, expert) pair streams and decodes its expert's weights on its own.
Consecutive tokens share experts (20 to 37% of the pairs of 2 to 4 rows of
code), and those repeats cost almost as much as a new expert.

This runs the same pairs in expert order, one threadgroup per output tile
and either one pair or, in blocks of ``GROUP_ROWS`` rows and more, a group of
up to ``GROUP`` pairs that share an expert. A group decodes each K block of
weights once and applies it to each of its pairs. Every pair keeps its
one-row arithmetic: each accumulator sums its K blocks in the same order with
the same terms and finishes with the same ``simd_sum``.

NVFP4 and MXFP8 pairs follow MLX 0.32.5's ``fp_qmv_fast_impl`` or
``fp_qmv_impl`` (``fp_quantized.h``), picked by MLX's one-row rule
(``qmv_fast_layout``) as ``gather_qmm`` picks it. Affine groups follow
``qmv_fast`` or ``qmv`` as transcribed in ``moe_verify_gather``, with the
decoded terms of ``row_exact_qmv``. So each output equals the ``gather_qmm``
output bit for bit; the match depends on the kernels repeating that
arithmetic, so rerun tests/test_inkling2_verify_experts.py after an MLX pin
change.

One-row decode steps take the NVFP4/MXFP8 kernel too, with the same bits.
Their experts are distinct, so the grid covers every tile of a pair before
the next pair. With float16 activations the NVFP4 tensor scale is applied in
the epilogue, as ``gather_qmm`` does when it is passed ``global_scale``.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from .. import moe_verify_gather
from ..row_exact_qmv import _DECODED_DOT

# Lightning MTP verifies up to 16 rows.
MAX_ROWS = 16
# MLX 0.32.4's gather_qmm runs sorted one-row pairs one at a time below four
# pairs per expert.
PAIRS_PER_EXPERT = 4
# Pairs per group: each pair adds accumulators, and on the M5 Pro three or
# more cost more occupancy than the shared decode saves.
GROUP = 2
# Fewer rows share too few experts to pay for the groups.
GROUP_ROWS = 4

# The pairs of the threadgroup at sorted position ``pos`` and its output
# ``tile``: one (DIRECT: pair ``pos``; GROUP 1: ``order[pos]``) or the ``counts[pos]`` pairs of ``order``
# from ``pos`` on (0 inside a group, which exits). ``xo`` holds each pair's
# input row offset.
_PAIRS = r"""
    const int pos = DIRECT ? int(threadgroup_position_in_grid.z)
                           : int(threadgroup_position_in_grid.y);
    const int tile = DIRECT ? int(threadgroup_position_in_grid.y)
                            : int(threadgroup_position_in_grid.z);
    int count = 1;
    if (!DIRECT && GROUP > 1) {
      count = int(counts[pos]);
      if (count == 0) {
        return;
      }
    }
    // An expert stack can pass 2 GiB, so its offsets need 64 bits.
    const size_t expert = size_t(rhs[DIRECT ? pos : int(order[pos])]);
    const device T* x0 = x + int(simd_lid) * VALUES_PER_THREAD;
    uint xo[GROUP];
    for (int c = 0; c < GROUP; c++) {
      const int pair = DIRECT ? pos : int(order[pos + (c < count ? c : 0)]);
      xo[c] = uint(pair / LHS_DIV) * uint(K_SIZE);
    }
"""

_STORE = r"""
    for (int c = 0; c < GROUP; c++) {
      if (c < count) {
        const int pair = DIRECT ? pos : int(order[pos + c]);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          float v = simd_sum(result[c][row]);
          if (simd_lid == 0) {
            y[pair * N_SIZE + out_row + row] = static_cast<T>(v * tensor_scale);
          }
        }
      }
    }
"""

# One thread per pair: its rank by (expert, pair index) is its sorted
# position, and the first of every GROUP pairs of an expert records how many
# pairs its group takes.
_PLAN_SOURCE = r"""
    const uint p = thread_position_in_grid.x;
    if (p >= N_PAIRS) return;
    const uint e = rhs[p];
    uint below = 0;
    uint before = 0;
    uint same = 0;
    for (uint q = 0; q < N_PAIRS; ++q) {
      const uint f = rhs[q];
      below += f < e ? 1u : 0u;
      same += f == e ? 1u : 0u;
      before += (f == e && q < p) ? 1u : 0u;
    }
    order[below + before] = p;
    counts[below + before] =
        before % GROUP == 0 ? min(uint(GROUP), same - before) : 0u;
"""
_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int FAST = __FAST__;
constant constexpr int GS = BITS == 4 ? 16 : 32;
constant constexpr int VALUES_PER_THREAD = (32 / BITS) * (FAST ? 2 : 1);
constant constexpr int BYTES_PER_THREAD = VALUES_PER_THREAD * BITS / 8;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;
// 1 when the NVFP4 tensor scale is applied in the kernel (float16).
constant constexpr int GLOBAL = __GLOBAL__;
// 1 for a decode row: its experts are distinct, so pairs run in order.
constant constexpr int DIRECT = __DIRECT__;
// 1 to decode the codes through a threadgroup byte table (M1 and M2).
constant constexpr int TG_TABLE = __TG_TABLE__;

// fp4_e2m1 -> float, as fp4.h converts it (through half).
inline float fp4_value(uint8_t bits) {
  half converted = as_type<half>(ushort((bits & 7) << 9));
  converted *= 16384.0;
  return static_cast<float>(bits & 8 ? -converted : converted);
}

// fp8_e4m3 -> float, as fp8.h converts it (through half).
inline float fp8_value(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  return static_cast<float>(converted * 256.0);
}

inline float scale_value(uint8_t bits) {
  if (BITS == 4) {
    return fp8_value(bits);
  }
  return as_type<float>(
      bits == 0 ? 0x400000u : (bits == 0xFF ? 0x7FC00000u : uint(bits) << 23));
}

// qdot / qdot_safe of fp_quantized.h over the first n values.
// With TG_TABLE, lut[b] holds byte b's two fp4 values (low nibble first), or
// its fp8 value in x, as fp4_value and fp8_value decode them; both are exact
// in float, so the bits match.
inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    int n,
    threadgroup const float2* lut) {
  float accum = 0;
  if (BITS == 8) {
    for (int i = 0; i < n; i++) {
      accum += x_thread[i] * (TG_TABLE ? lut[w[i]].x : fp8_value(w[i]));
    }
    return scale * accum;
  }
  if (TG_TABLE) {
    for (int i = 0; i < (n / 4); i++) {
      float2 lo = lut[w[2 * i]];
      float2 hi = lut[w[2 * i + 1]];
      accum +=
          (x_thread[4 * i] * lo.x + x_thread[4 * i + 1] * lo.y +
           x_thread[4 * i + 2] * hi.x + x_thread[4 * i + 3] * hi.y);
    }
    return scale * accum;
  }
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (n / 4); i++) {
    accum +=
        (x_thread[4 * i] * fp4_value(ws[i]) +
         x_thread[4 * i + 1] * fp4_value(ws[i] >> 4) +
         x_thread[4 * i + 2] * fp4_value(ws[i] >> 8) +
         x_thread[4 * i + 3] * fp4_value(ws[i] >> 12));
  }
  return scale * accum;
}
// qdot_n split in two for a group: the codes decoded once (as halves, which
// hold fp4 and fp8 values exactly), then qdot's terms against each pair's
// inputs.
inline void decode_n(
    const device uint8_t* w,
    thread half* wq,
    int n,
    threadgroup const float2* lut) {
  if (BITS == 8) {
    for (int i = 0; i < n; i++) {
      wq[i] = half(TG_TABLE ? lut[w[i]].x : fp8_value(w[i]));
    }
    return;
  }
  if (TG_TABLE) {
    for (int i = 0; i < (n / 4); i++) {
      float2 lo = lut[w[2 * i]];
      float2 hi = lut[w[2 * i + 1]];
      wq[4 * i] = half(lo.x);
      wq[4 * i + 1] = half(lo.y);
      wq[4 * i + 2] = half(hi.x);
      wq[4 * i + 3] = half(hi.y);
    }
    return;
  }
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (n / 4); i++) {
    wq[4 * i] = half(fp4_value(ws[i]));
    wq[4 * i + 1] = half(fp4_value(ws[i] >> 4));
    wq[4 * i + 2] = half(fp4_value(ws[i] >> 8));
    wq[4 * i + 3] = half(fp4_value(ws[i] >> 12));
  }
}

inline float qdot_decoded(
    const thread half* wq,
    const thread float* x_thread,
    float scale,
    int n) {
  float accum = 0;
  if (BITS == 8) {
    for (int i = 0; i < n; i++) {
      accum += x_thread[i] * float(wq[i]);
    }
    return scale * accum;
  }
  for (int i = 0; i < (n / 4); i++) {
    accum +=
        (x_thread[4 * i] * float(wq[4 * i]) +
         x_thread[4 * i + 1] * float(wq[4 * i + 1]) +
         x_thread[4 * i + 2] * float(wq[4 * i + 2]) +
         x_thread[4 * i + 3] * float(wq[4 * i + 3]));
  }
  return scale * accum;
}
"""

# Per pair this is the full-tile branch of fp_qmv_impl or fp_qmv_fast_impl
# (FAST; N is a multiple of 8, so no tile is moved back), with its
# ``has_global_scale`` epilogue when GLOBAL is set.
_SOURCE = (
    r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
"""
    + _PAIRS
    + r"""
    threadgroup float2 lut[TG_TABLE ? 256 : 1];
    if (TG_TABLE) {
      for (uint b = simd_gid * SIMD_SIZE + simd_lid; b < 256;
           b += 2 * SIMD_SIZE) {
        lut[b] = BITS == 4
            ? float2(fp4_value(uint8_t(b & 15)), fp4_value(uint8_t(b >> 4)))
            : float2(fp8_value(uint8_t(b)), 0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int in_vec_size_w = K_SIZE * BITS / 8;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = tile * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * BYTES_PER_THREAD;
    const device uint8_t* sc = scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    half wq[GROUP > 1 ? RESULTS_PER_SIMDGROUP : 1][VALUES_PER_THREAD];
    float s[RESULTS_PER_SIMDGROUP];
    float result[GROUP][RESULTS_PER_SIMDGROUP] = {{0}};

    int k = 0;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
    for (; GROUP == 1 && k < full_limit; k += BLOCK_SIZE) {
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = x0[xo[0] + k + i];
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[0][row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD, lut);
      }
      ws += BLOCK_SIZE * BITS / 8;
      sc += BLOCK_SIZE / GS;
    }
    for (; GROUP > 1 && k < full_limit; k += BLOCK_SIZE) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        decode_n(ws + row * in_vec_size_w, wq[row], VALUES_PER_THREAD, lut);
        s[row] = scale_value(sc[row * in_vec_size_g]);
      }
      for (int c = 0; c < GROUP; c++) {
        if (c < count) {
          for (int i = 0; i < VALUES_PER_THREAD; i++) {
            x_thread[i] = x0[xo[c] + k + i];
          }
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
            result[c][row] +=
                qdot_decoded(wq[row], x_thread, s[row], VALUES_PER_THREAD);
          }
        }
      }
      ws += BLOCK_SIZE * BITS / 8;
      sc += BLOCK_SIZE / GS;
    }
    const int remaining = FAST ? 0 : clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
        0,
        VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int c = 0; c < GROUP; c++) {
        if (c < count) {
          for (int i = 0; i < remaining; i++) {
            x_thread[i] = x0[xo[c] + k + i];
          }
          for (int i = remaining; i < VALUES_PER_THREAD; i++) {
            x_thread[i] = 0;
          }
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
            const device uint8_t* wl = ws + row * in_vec_size_w;
            float s = scale_value(sc[row * in_vec_size_g]);
            result[c][row] += qdot_n(wl, x_thread, s, remaining, lut);
          }
        }
      }
    }

    const float tensor_scale = GLOBAL ? gscale[expert] / (448.0f * 6.0f) : 1.0f;
"""
    + _STORE
)

# Per pair this is qmv_fast_impl (FAST) or the full-tile branch of qmv_impl
# as moe_verify_gather runs it; full blocks use row_exact_qmv's decoded terms.
_AFFINE_SOURCE = (
    r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int DIRECT = 0;
"""
    + _PAIRS
    + r"""
    const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = tile * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (N_SIZE * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc = scales + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs = biases + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float wq[RESULTS_PER_SIMDGROUP][W_TERMS];
    float s[RESULTS_PER_SIMDGROUP];
    float b[RESULTS_PER_SIMDGROUP];
    float result[GROUP][RESULTS_PER_SIMDGROUP] = {{0}};

    int k = 0;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
    for (; k < full_limit; k += BLOCK_SIZE) {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        decode_w(ws + row * in_vec_size_w, wq[row]);
        s[row] = sc[row * in_vec_size_g];
        b[row] = bs[row * in_vec_size_g];
      }
      for (int c = 0; c < GROUP; c++) {
        if (c < count) {
          float sum = load_vector<T>(x0 + xo[c] + k, x_thread);
          for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
            result[c][row] += s[row] * wdot(wq[row], x_thread) + sum * b[row];
          }
        }
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
    }
    if (!FAST) {
      const int remaining = clamp(
          int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
          0,
          VALUES_PER_THREAD);
      if (remaining > 0) {
        for (int c = 0; c < GROUP; c++) {
          if (c < count) {
            float sum = load_vector_safe<T>(x0 + xo[c] + k, x_thread, remaining);
            for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
              result[c][row] += qdot_n(
                  ws + row * in_vec_size_w,
                  x_thread,
                  sc[row * in_vec_size_g],
                  bs[row * in_vec_size_g],
                  sum,
                  remaining);
            }
          }
        }
      }
    }

    const float tensor_scale = 1.0f;
"""
    + _STORE
)


@cache
def _threadgroup_table() -> bool:
    arch = mx.device_info().get("architecture", "")
    digits = "".join(c for c in arch.rsplit("_g", 1)[-1] if c.isdigit())
    return bool(digits) and int(digits) <= 14


@cache
def _kernel(bits: int, fast: bool, global_scale: bool, direct: bool):
    tg = _threadgroup_table()
    header = (
        _HEADER.replace("__BITS__", str(bits))
        .replace("__FAST__", str(int(fast)))
        .replace("__GLOBAL__", str(int(global_scale)))
        .replace("__DIRECT__", str(int(direct)))
        .replace("__TG_TABLE__", str(int(tg)))
    )
    flags = f"{int(fast)}{int(global_scale)}{int(direct)}{int(tg)}"
    return mx.fast.metal_kernel(
        name=f"omlx_inkling2_verify_experts_b{bits}_{flags}",
        input_names=["x", "w", "scales", "gscale", "rhs", "order", "counts"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


@cache
def _affine_kernel(bits: int, group_size: int, fast: bool):
    header = (
        (moe_verify_gather._HEADER + _DECODED_DOT)
        .replace("__BITS__", str(bits))
        .replace("__GS__", str(group_size))
        .replace("__FAST__", str(int(fast)))
    )
    return mx.fast.metal_kernel(
        name=f"omlx_inkling2_verify_experts_affine_b{bits}_gs{group_size}_{int(fast)}",
        input_names=["x", "w", "scales", "biases", "rhs", "order", "counts"],
        output_names=["y"],
        header=header,
        source=_AFFINE_SOURCE,
    )


@cache
def _plan_kernel():
    return mx.fast.metal_kernel(
        name="omlx_inkling2_verify_experts_plan",
        input_names=["rhs"],
        output_names=["order", "counts"],
        source=_PLAN_SOURCE,
    )


def plan(rhs: mx.array, rows: int):
    """The grouping ``gather`` takes for the pairs ``rhs`` of ``rows`` rows:
    pair positions sorted by expert, then by pair index, the pairs of the
    group at each sorted position (0 inside a group), and the group size."""
    if rows < GROUP_ROWS:
        order = moe_verify_gather.pair_order(rhs)
        return order, order, 1
    pairs = int(rhs.shape[0])
    order, counts = _plan_kernel()(
        inputs=[rhs],
        template=[("N_PAIRS", pairs), ("GROUP", GROUP)],
        grid=(((pairs + 31) // 32) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(pairs,), (pairs,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return order, counts, GROUP


def supported(proj, dtype) -> bool:
    """True when ``proj`` is an NVFP4 or MXFP8 expert stack this kernel matches.

    BF16 or FP16 activations (FP16 applies the NVFP4 tensor scale in the
    kernel, as ``gather_qmm`` does with ``global_scale``) and whole 8-column
    output tiles.
    """
    if mx.default_device() != mx.gpu or proj.mode not in ("nvfp4", "mxfp8"):
        return False
    return dtype in (mx.bfloat16, mx.float16) and proj.weight.shape[-2] % 8 == 0


def affine_supported(proj, dtype) -> bool:
    """True when ``proj`` is an affine expert stack in a layout that
    ``moe_verify_gather`` transcribes."""
    return mx.default_device() == mx.gpu and moe_verify_gather.supported(proj, dtype)


def gather(proj, x: mx.array, rhs: mx.array, pairs_per_row: int, groups):
    """``gather_qmm`` over P (row, expert) pairs, pairs grouped by expert.

    ``rhs`` holds the expert of each pair; pair ``p`` reads row
    ``p // pairs_per_row`` of ``x`` (``[R, K]``). ``groups`` is ``plan(rhs,
    R)``, or None for one decode row (NVFP4 and MXFP8 only). Returns ``[P, N]``.
    """
    order, counts, group = groups or (rhs, rhs, 1)
    k = int(x.shape[-1])
    n = int(proj.weight.shape[-2])
    pairs = int(rhs.shape[0])
    fast = moe_verify_gather.qmv_fast_layout(k, n, proj.bits, gathered=True)
    if proj.mode == "affine":
        kernel = _affine_kernel(proj.bits, proj.group_size, fast)
        inputs = [x, proj.weight, proj.scales, proj.biases, rhs, order, counts]
    else:
        in_kernel = proj.scales_in_kernel(x.dtype)
        # Unused without the in-kernel tensor scale.
        gscale = proj.global_scale if in_kernel else proj.scales
        kernel = _kernel(proj.bits, fast, in_kernel, groups is None)
        inputs = [x, proj.weight, proj.scales, gscale, rhs, order, counts]
    return kernel(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
            ("GROUP", group),
        ],
        grid=(32, 2 * (n // 8), pairs) if groups is None else (32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]
