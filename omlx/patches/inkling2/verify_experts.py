# SPDX-License-Identifier: Apache-2.0
"""NVFP4 and 4-bit affine routed-expert projections for Inkling 2.

A row-exact verify block keeps ``gather_qmm``'s unsorted per-pair gather, so
every (row, expert) pair streams its expert's weights on its own. Consecutive
tokens share experts, and those repeats cost almost as much as a new expert.

This runs the same pairs in expert order: one threadgroup per pair and output
tile, the grid covering every pair of a tile before the next tile, so pairs
that share an expert run back to back and read the tile from cache. Supports
NVFP4 (group_size=16) and 4-bit affine (group_size 32, 64, 128), plus fused
``w13`` + interleaved softcapped SwiGLU via ``gather_swiglu``.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

MAX_ROWS = 16
PAIRS_PER_EXPERT = 4

_NVFP4_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int GS = 16;
constant constexpr int VALUES_PER_THREAD = 8;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;
constant constexpr int GLOBAL = __GLOBAL__;
constant constexpr int DIRECT = __DIRECT__;
constant constexpr int TG_TABLE = __TG_TABLE__;
#define FUSE_SWIGLU __FUSE_SWIGLU__

inline float fp4_value(uint8_t bits) {
  half converted = as_type<half>(ushort((bits & 7) << 9));
  converted *= 16384.0;
  return static_cast<float>(bits & 8 ? -converted : converted);
}

inline float fp8_value(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  return static_cast<float>(converted * 256.0);
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    int n,
    threadgroup const float2* lut) {
  float accum = 0;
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

_NVFP4_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    threadgroup float2 lut[TG_TABLE ? 256 : 1];
    if (TG_TABLE) {
      for (uint b = simd_gid * SIMD_SIZE + simd_lid; b < 256;
           b += 2 * SIMD_SIZE) {
        lut[b] = float2(fp4_value(uint8_t(b & 15)), fp4_value(uint8_t(b >> 4)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int pair = DIRECT ? int(threadgroup_position_in_grid.y)
                            : int(order[threadgroup_position_in_grid.y]);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE / 2;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * 4;
    const device uint8_t* sc = scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < K_SIZE - BLOCK_SIZE; k += BLOCK_SIZE) {
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = fp8_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD, lut);
      }
      ws += BLOCK_SIZE / 2;
      sc += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = clamp(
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
        float s = fp8_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, remaining, lut);
      }
    }

    const float tensor_scale = GLOBAL ? gscale[expert] / (448.0f * 6.0f) : 1.0f;
#if FUSE_SWIGLU
    {
      const float gcap = caps[0];
      const float ucap = caps[1];
      const int out_half = out_row / 2;
      const int half_n = N_SIZE / 2;
      for (int p = 0; p < RESULTS_PER_SIMDGROUP / 2; p++) {
        float g = simd_sum(result[2 * p]) * tensor_scale;
        float u = simd_sum(result[2 * p + 1]) * tensor_scale;
        if (simd_lid == 0) {
          float sg = metal::tanh(g / gcap) * gcap * (1.0f / (1.0f + metal::exp(-g)));
          float su = metal::tanh(u / ucap) * ucap;
          y[pair * half_n + out_half + p] = static_cast<T>(sg * su);
        }
      }
    }
#else
    {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        float v = simd_sum(result[row]);
        if (simd_lid == 0) {
          y[pair * N_SIZE + out_row + row] = static_cast<T>(v * tensor_scale);
        }
      }
    }
#endif
"""

_AFFINE4_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int GS = __GS__;
constant constexpr int VALUES_PER_THREAD = 8;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;
constant constexpr int DIRECT = __DIRECT__;
#define FUSE_SWIGLU __FUSE_SWIGLU__

inline float qdot_affine4_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    int n) {
  float accum = 0.0f;
  float sum_x = 0.0f;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (n / 4); i++) {
    uint16_t packed = ws[i];
    float x0 = x_thread[4 * i];
    float x1 = x_thread[4 * i + 1];
    float x2 = x_thread[4 * i + 2];
    float x3 = x_thread[4 * i + 3];
    sum_x += x0 + x1 + x2 + x3;
    accum +=
        x0 * float(packed & 15u) +
        x1 * float((packed >> 4) & 15u) +
        x2 * float((packed >> 8) & 15u) +
        x3 * float((packed >> 12) & 15u);
  }
  return scale * accum + bias * sum_x;
}
"""

_AFFINE4_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    const int pair = DIRECT ? int(threadgroup_position_in_grid.y)
                            : int(order[threadgroup_position_in_grid.y]);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE / 2;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * 4;
    const device S* sc = scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device S* bi = biases +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < K_SIZE - BLOCK_SIZE; k += BLOCK_SIZE) {
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bi[row * in_vec_size_g]);
        result[row] += qdot_affine4_n(wl, x_thread, s, b, VALUES_PER_THREAD);
      }
      ws += BLOCK_SIZE / 2;
      sc += BLOCK_SIZE / GS;
      bi += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = clamp(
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
        float s = float(sc[row * in_vec_size_g]);
        float b = float(bi[row * in_vec_size_g]);
        result[row] += qdot_affine4_n(wl, x_thread, s, b, remaining);
      }
    }

#if FUSE_SWIGLU
    {
      const float gcap = caps[0];
      const float ucap = caps[1];
      const int out_half = out_row / 2;
      const int half_n = N_SIZE / 2;
      for (int p = 0; p < RESULTS_PER_SIMDGROUP / 2; p++) {
        float g = simd_sum(result[2 * p]);
        float u = simd_sum(result[2 * p + 1]);
        if (simd_lid == 0) {
          float sg = metal::tanh(g / gcap) * gcap * (1.0f / (1.0f + metal::exp(-g)));
          float su = metal::tanh(u / ucap) * ucap;
          y[pair * half_n + out_half + p] = static_cast<T>(sg * su);
        }
      }
    }
#else
    {
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        float v = simd_sum(result[row]);
        if (simd_lid == 0) {
          y[pair * N_SIZE + out_row + row] = static_cast<T>(v);
        }
      }
    }
#endif
"""


@cache
def _threadgroup_table() -> bool:
    """M1 and M2 GPUs (applegpu_g13*, g14*) decode the fp4 codes faster
    through a threadgroup table; on M3 and later the table is slower."""
    arch = mx.device_info().get("architecture", "")
    digits = "".join(c for c in arch.rsplit("_g", 1)[-1] if c.isdigit())
    return bool(digits) and int(digits) <= 14


@cache
def _nvfp4_kernel(global_scale: bool, direct: bool, fuse_swiglu: bool):
    tg = _threadgroup_table()
    header = (
        _NVFP4_HEADER.replace("__GLOBAL__", str(int(global_scale)))
        .replace("__DIRECT__", str(int(direct)))
        .replace("__TG_TABLE__", str(int(tg)))
        .replace("__FUSE_SWIGLU__", str(int(fuse_swiglu)))
    )
    inputs = ["x", "w", "scales", "gscale", "rhs", "order"]
    if fuse_swiglu:
        inputs.append("caps")
    return mx.fast.metal_kernel(
        name=(
            f"omlx_inkling2_verify_nvfp4_"
            f"{int(global_scale)}{int(direct)}{int(tg)}{int(fuse_swiglu)}"
        ),
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_NVFP4_SOURCE,
    )


@cache
def _affine4_kernel(group_size: int, direct: bool, fuse_swiglu: bool):
    header = (
        _AFFINE4_HEADER.replace("__GS__", str(int(group_size)))
        .replace("__DIRECT__", str(int(direct)))
        .replace("__FUSE_SWIGLU__", str(int(fuse_swiglu)))
    )
    inputs = ["x", "w", "scales", "biases", "rhs", "order"]
    if fuse_swiglu:
        inputs.append("caps")
    return mx.fast.metal_kernel(
        name=(
            f"omlx_inkling2_verify_affine4_g{int(group_size)}_"
            f"{int(direct)}{int(fuse_swiglu)}"
        ),
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_AFFINE4_SOURCE,
    )


def _kernel(global_scale: bool, direct: bool):
    return _nvfp4_kernel(global_scale, direct, False)


_kernel.cache_clear = _nvfp4_kernel.cache_clear


def supported(proj, dtype) -> bool:
    """True when ``proj`` is an NVFP4 or 4-bit affine expert stack supported by
    this kernel."""
    if mx.default_device() != mx.gpu or dtype not in (mx.bfloat16, mx.float16):
        return False
    n, k = proj.weight.shape[-2], proj.weight.shape[-1] * 8
    if n % 8 != 0:
        return False
    if proj.mode == "nvfp4":
        return k % 512 != 0
    if (
        proj.mode == "affine"
        and proj.bits == 4
        and proj.group_size in (32, 64, 128)
    ):
        return proj.get("biases") is not None and k % proj.group_size == 0
    return False


def _launch(
    proj,
    x: mx.array,
    rhs: mx.array,
    pairs_per_row: int,
    order: mx.array | None,
    *,
    fuse_swiglu: bool = False,
    caps: mx.array | None = None,
):
    k = int(x.shape[-1])
    n = int(proj.weight.shape[-2])
    pairs = int(rhs.shape[0])
    out_n = n // 2 if fuse_swiglu else n
    direct = order is None
    ord_in = rhs if direct else order

    if proj.mode == "nvfp4":
        in_kernel = True if fuse_swiglu else proj.scales_in_kernel(x.dtype)
        gscale = proj.global_scale if in_kernel else proj.scales
        inputs = [x, proj.weight, proj.scales, gscale, rhs, ord_in]
        if fuse_swiglu:
            inputs.append(caps)
        return _nvfp4_kernel(in_kernel, direct, fuse_swiglu)(
            inputs=inputs,
            template=[
                ("T", x.dtype),
                ("K_SIZE", k),
                ("N_SIZE", n),
                ("LHS_DIV", int(pairs_per_row)),
            ],
            grid=(32, 2 * pairs, n // 8),
            threadgroup=(32, 2, 1),
            output_shapes=[(pairs, out_n)],
            output_dtypes=[x.dtype],
        )[0]

    inputs = [x, proj.weight, proj.scales, proj.biases, rhs, ord_in]
    if fuse_swiglu:
        inputs.append(caps)
    return _affine4_kernel(proj.group_size, direct, fuse_swiglu)(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("S", proj.scales.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, out_n)],
        output_dtypes=[x.dtype],
    )[0]


def gather(
    proj, x: mx.array, rhs: mx.array, pairs_per_row: int, order: mx.array | None
):
    """``gather_qmm`` over P (row, expert) pairs, pairs grouped by expert."""
    return _launch(proj, x, rhs, pairs_per_row, order, fuse_swiglu=False)


def gather_swiglu(
    proj,
    x: mx.array,
    rhs: mx.array,
    pairs_per_row: int,
    order: mx.array | None,
    caps: mx.array,
):
    """Fused ``w13`` projection + interleaved softcapped SwiGLU returning ``[P, N/2]``."""
    return _launch(
        proj, x, rhs, pairs_per_row, order, fuse_swiglu=True, caps=caps
    )
