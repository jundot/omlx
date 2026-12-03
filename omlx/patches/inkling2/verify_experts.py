# SPDX-License-Identifier: Apache-2.0
"""NVFP4 and MXFP8 routed experts for row-exact verify blocks, by expert.

A row-exact verify block keeps ``gather_qmm``'s unsorted per-pair gather, so
every (row, expert) pair streams its expert's weights on its own. Consecutive
tokens share experts (20 to 37% of the pairs of 2 to 4 rows of code), and
those repeats cost almost as much as a new expert.

This runs the same pairs in expert order, like ``moe_verify_gather`` does for
affine experts: one threadgroup per pair and output tile, the grid covering
every pair of a tile before the next tile, so pairs that share an expert run
back to back and read the tile from cache. Per pair the arithmetic is MLX
0.32.5's ``fp_qmv_fast_impl`` or ``fp_qmv_impl`` (``fp_quantized.h``), picked
by MLX's one-row rule (``qmv_fast_layout``) as ``gather_qmm`` picks it, so
each output equals the ``gather_qmm`` output bit for bit. The match depends on
the kernel repeating that arithmetic, so rerun
tests/test_inkling2_verify_experts.py after an MLX pin change.

One-row decode steps take it too, with the same bits. Their experts are
distinct, so the grid covers every tile of a pair before the next pair. With
float16 activations the NVFP4 tensor scale is applied in the epilogue, as
``gather_qmm`` does when it is passed ``global_scale``.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from ..moe_verify_gather import qmv_fast_layout

# Lightning MTP verifies up to 16 rows.
MAX_ROWS = 16
# MLX 0.32.4's gather_qmm runs sorted one-row pairs one at a time below four
# pairs per expert.
PAIRS_PER_EXPERT = 4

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
"""

_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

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

    const int pair = DIRECT ? int(threadgroup_position_in_grid.z)
                            : int(order[threadgroup_position_in_grid.y]);
    const int tile = DIRECT ? int(threadgroup_position_in_grid.y)
                            : int(threadgroup_position_in_grid.z);
    // An expert stack can pass 2 GiB, so its offsets need 64 bits.
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BITS / 8;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = tile * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * BYTES_PER_THREAD;
    const device uint8_t* sc = scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < (FAST ? K_SIZE : K_SIZE - BLOCK_SIZE); k += BLOCK_SIZE) {
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD, lut);
      }
      ws += BLOCK_SIZE * BITS / 8;
      sc += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = FAST ? 0 : clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
        0,
        VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < remaining; i++) {
        x_thread[i] = xp[i];
      }
      for (int i = remaining; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = 0;
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, remaining, lut);
      }
    }

    const float tensor_scale = GLOBAL ? gscale[expert] / (448.0f * 6.0f) : 1.0f;
    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[pair * N_SIZE + out_row + row] = static_cast<T>(v * tensor_scale);
      }
    }
"""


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
        input_names=["x", "w", "scales", "gscale", "rhs", "order"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


def supported(proj, dtype) -> bool:
    """True when ``proj`` is an NVFP4 or MXFP8 expert stack this kernel matches.

    BF16 or FP16 activations (FP16 applies the NVFP4 tensor scale in the
    kernel, as ``gather_qmm`` does with ``global_scale``) and whole 8-column
    output tiles.
    """
    if mx.default_device() != mx.gpu or proj.mode not in ("nvfp4", "mxfp8"):
        return False
    return dtype in (mx.bfloat16, mx.float16) and proj.weight.shape[-2] % 8 == 0


def gather(
    proj, x: mx.array, rhs: mx.array, pairs_per_row: int, order: mx.array | None
):
    """``gather_qmm`` over P (row, expert) pairs, pairs grouped by expert.

    ``rhs`` holds the expert of each pair; pair ``p`` reads row
    ``p // pairs_per_row`` of ``x`` (``[R, K]``). ``order`` is
    ``pair_order(rhs)``, or None for one decode row. Returns ``[P, N]``.
    """
    k = int(x.shape[-1])
    n = int(proj.weight.shape[-2])
    pairs = int(rhs.shape[0])
    in_kernel = proj.scales_in_kernel(x.dtype)
    # Unused without the in-kernel tensor scale.
    gscale = proj.global_scale if in_kernel else proj.scales
    fast = qmv_fast_layout(k, n, proj.bits, gathered=True)
    return _kernel(proj.bits, fast, in_kernel, order is None)(
        inputs=[
            x,
            proj.weight,
            proj.scales,
            gscale,
            rhs,
            rhs if order is None else order,
        ],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * (n // 8), pairs) if order is None else (32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]
