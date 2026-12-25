# SPDX-License-Identifier: Apache-2.0
"""Fused routed and shared experts for one-token Qwen3.5-MoE-family decode.

After the fused router, a one-token MoE block runs its routed experts as the
gate+up ``gather_qmm``, the compiled SwiGLU and the down ``gather_qmm`` (each
``gather_qmm`` behind an ``arange`` for its row indices), the shared expert
as three ``quantized_matmul`` launches and a SwiGLU, the shared-expert gate
as one more ``quantized_matmul``, and one combine launch for the
score-weighted sum plus the gated shared expert. At batch-one decode these
launches are short and mostly depend on each other, so this patch runs the
same arithmetic in two launches after the router:

1. gate+up with a SwiGLU epilogue, for the selected experts and the
   shared expert, plus the shared-expert gate row. Each simdgroup computes
   the gate rows and the matching up rows of one expert with MLX's
   ``qmv_fast`` lane partition and add order, rounds both to the activation
   dtype, then applies MLX's ``Sigmoid`` and the two multiplies of the
   compiled ``swiglu`` in its order. The gate row follows MLX's ordinary
   one-row QMV dispatch; its threadgroup comes first in the grid.
2. down with the combine. Simdgroup ``j`` of a threadgroup runs the stock
   ``qmv_fast`` or ``qmv`` work of selected expert ``j`` for
   the threadgroup's rows, one more simdgroup the shared expert's. Each row
   is rounded, then the combine of ``qwen35_moe_router.fused_moe_combine``
   follows: score products summed in MLX's ``col_reduce_small`` order, plus
   ``sigmoid(shared_gate) * shared``.

The router ahead of them (gate linear, precise softmax, fused top-k) runs
the gate linear as MLX's one-row gemv spread over one simdgroup per expert
(``qwen35_moe_router.router_gemv``; MLX's own launch has 32 threadgroups).
Its softmax and top-k run inside the gate+up launch where the shapes allow
(``qwen35_moe_router.softmax_topk_eligible``): the launch's first block
stores the row's selection and scores for the down launch, and every
simdgroup of an expert block recomputes the selection it serves from the
router logits with ``softmax_topk_row``'s arithmetic, so the block is three
dependent launches instead of four. Other shapes run the softmax and top-k
as their own launch (``qwen35_moe_router.softmax_topk_row``).

The result is bit-identical to the composed path. The quantized dot products
reuse the MLX 0.32.4 transcription in ``moe_verify_gather`` (3, 4, 5, 6
and 8 bits; group size 32, 64 or 128), one instantiation per weight format. MLX
picks ``qmv_fast`` when K is a multiple of its kernel block
(512 for 3/4/5-bit, 256 for 6/8-bit weights) and ``qmv`` otherwise. Gathered
expert projections also require N % 8 == 0; shared projections do not.
Routed experts are taken where gate+up takes ``qmv_fast``: one bf16 or fp16
token, top-k 8 or 10, affine experts with scales in the activation dtype
(Qwen3.5/3.6-35B-A3B: hidden 2048, intermediate 512; Qwen3.8-Flash-Next: 2560
and 640). Down takes ``qmv_fast`` or ``qmv``. A shared expert or gate outside
that format (unquantized, packed, ...) runs as composed launches and only its outputs
enter the combine. Prefill, multi-row calls and every other shape keep the
original body. If the first launch fails, the patch disables itself and the
block keeps its composed body.

MTP verify windows (1..16 rows) run the same arithmetic for the whole window
in the same launches: the router gemv over all rows
(``qwen35_moe_router.router_gemv``, or the block's quantized gate through
``row_exact_qmv``), then
window variants of the launches above in which each threadgroup serves one
row with the one-token source verbatim (threadgroups of one weight block for
consecutive rows are adjacent, so shared experts are fetched once through
the cache). Up to three rows select inside the gate+up launch; from four
rows on the recomputed selections cost more than the routing launch
(``softmax_topk_rows``) they save, so it runs on its own. Every row is
bit-identical to the fused one-token call on that row. This replaces the
verifier's composed MoE (about fifteen launches, two of them binding the
whole stacked experts) in every armed verify, row-exact or not, when the
block folds its shared expert; one-row windows run the one-token launches.
If the first window launch fails, the verifier keeps its composed MoE.

MLX commits a command buffer once the inputs bound to it exceed its size cap
(50 MB by default), counting each input array whole. The stacked expert
weights are hundreds of MB, so every launch that binds them ends a command
buffer (~10-20 us of host CPU and a GPU gap per commit, and the host blocks
once too many are in flight). The kernels therefore bind a one-expert view
that shares the stacked array's buffer at offset 0 and index the other
experts from it. The weights are resident model parameters, so the cap has
nothing to bound here. Only scheduling changes.
"""

from __future__ import annotations

import logging
from functools import cache, wraps
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import live_rows
from .module_cache import cached_per_module
from .moe_verify_gather import _GROUP_SIZES, qmv_fast_layout
from .moe_verify_gather import _HEADER as _QMV_HEADER
from .qwen35_moe_router import (
    TOPK_HEADER,
    fused_router_topk,
    router_eligible,
    router_gemv,
    softmax_topk_eligible,
    softmax_topk_row,
    softmax_topk_rows,
)
from .qwen35_moe_weighted_sum import routed_nax_moe
from .qwen35_verify_qmm import _is_armed as is_verify_armed
from .qwen35_verify_qmm import is_row_exact_armed
from .row_exact_qmv import MAX_ROWS as _ROW_EXACT_MAX_ROWS
from .row_exact_qmv import quantized_linear as row_exact_linear

logger = logging.getLogger(__name__)

# Top-k widths whose k-sum order in the combine matches MLX's reduction.
TOP_KS = (8, 10)
_BITS = (3, 4, 5, 6, 8)
_GATE_UP_ROWS = 2  # gate rows (and as many up rows) per simdgroup
_GATE_UP_SIMDGROUPS = 2
_DOWN_ROWS = 4  # down rows per simdgroup unless tuned by window width
_DISABLED = False
_PROVEN = False
# Every gate+up simdgroup recomputes its row's selection, so the folded
# routing's ALU grows with the rows while the launch it saves does not: from
# four rows on the gate+up launch runs out of ALU headroom and the separate
# routing launch is as fast or faster (M5 Ultra, oQ5e shapes).
_TOPK_FOLD_MAX_ROWS = 3
WINDOW_MAX_ROWS = 64
_WINDOW_DISABLED = False
_WINDOW_PROVEN = False


def _down_rows(rows: int) -> int:
    """Down rows per simdgroup for a ``rows``-row launch. Every output row keeps
    its arithmetic under any grouping, so this only shapes the grid: one-token
    decode runs faster on more, smaller threadgroups (two rows); verify windows
    keep four, which served windows measured fastest on (M5 Ultra, oQ5e)."""
    return 2 if rows == 1 else _DOWN_ROWS


class _Format(NamedTuple):
    """One weight format: affine qmv(_fast), mxfp8 qmv(_fast), or dense gemv."""

    bits: int
    group_size: int
    fast: bool
    mode: str = "affine"


# MXFP8 (E4M3 weights, E8M0 group-32 scales) rows matching MLX 0.32.5
# fp_qmv_fast_impl (FAST=1, K % 256 == 0) and fp_qmv_impl (FAST=0).
_MXFP8_ROWS = r"""
constant constexpr int FAST = __FAST__;
constant constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = 4 * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
constant constexpr int SCALE_STEP_PER_THREAD = 32 / VALUES_PER_THREAD;

inline float omlx_e8m0_to_float(uint8_t bits) {
  uint32_t out = (bits == 0)
      ? 0x400000u
      : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
  return as_type<float>(out);
}

inline float omlx_e4m3_to_float(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half scaled = as_type<half>(u) * 256.0;
  return static_cast<float>(scaled);
}

template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device uint8_t* sa,
    const device uint8_t* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device uint8_t* sb,
    const device uint8_t* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  (void)ba;
  (void)bb;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 32;
  const int lane_w = int(simd_lid) * VALUES_PER_THREAD;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * size_t(in_vec_size_w) + lane_w;
  sa += row_a * size_t(in_vec_size_g) + lane_g;
  wb += row_b * size_t(in_vec_size_w) + lane_w;
  sb += row_b * size_t(in_vec_size_g) + lane_g;
  x += lane_w;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0.0f;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      x_thread[i] = float(x[i]);
    }
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = omlx_e8m0_to_float((a ? sa : sb)[r * in_vec_size_g]);
      float accum = 0.0f;
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        accum += x_thread[i] * omlx_e4m3_to_float(wl[i]);
      }
      result[row] += s * accum;
    }
    wa += BLOCK_SIZE;
    wb += BLOCK_SIZE;
    sa += BLOCK_SIZE / 32;
    sb += BLOCK_SIZE / 32;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < remaining; i++) {
        x_thread[i] = float(x[i]);
      }
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = omlx_e8m0_to_float((a ? sa : sb)[r * in_vec_size_g]);
        float accum = 0.0f;
        for (int i = 0; i < remaining; i++) {
          accum += x_thread[i] * omlx_e4m3_to_float(wl[i]);
        }
        result[row] += s * accum;
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}

template <typename T, int K, int NA, int NB, int MAX_C>
METAL_FUNC void qmv_rows_multi(
    const device uint8_t* wa,
    const device uint8_t* sa,
    const device uint8_t* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device uint8_t* sb,
    const device uint8_t* bb,
    size_t row_b,
    const device T* x_base,
    const thread size_t* x_offs,
    int tc,
    uint simd_lid,
    thread float result[MAX_C][NA + NB]) {
  (void)ba;
  (void)bb;
  constexpr int in_vec_size_w = K;
  constexpr int in_vec_size_g = K / 32;
  const int lane_w = int(simd_lid) * VALUES_PER_THREAD;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * size_t(in_vec_size_w) + lane_w;
  sa += row_a * size_t(in_vec_size_g) + lane_g;
  wb += row_b * size_t(in_vec_size_w) + lane_w;
  sb += row_b * size_t(in_vec_size_g) + lane_g;

  float x_thread[VALUES_PER_THREAD];
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      result[c][row] = 0.0f;
    }
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float w_dq[NA + NB][VALUES_PER_THREAD];
    float s_reg[NA + NB];
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      s_reg[row] = omlx_e8m0_to_float((a ? sa : sb)[r * in_vec_size_g]);
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        w_dq[row][i] = omlx_e4m3_to_float(wl[i]);
      }
    }
    for (int c = 0; c < tc; c++) {
      const device T* xp = x_base + x_offs[c] + k + lane_w;
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = float(xp[i]);
      }
      for (int row = 0; row < NA + NB; row++) {
        float accum = 0.0f;
        for (int i = 0; i < VALUES_PER_THREAD; i++) {
          accum += x_thread[i] * w_dq[row][i];
        }
        result[c][row] += s_reg[row] * accum;
      }
    }
    wa += BLOCK_SIZE;
    wb += BLOCK_SIZE;
    sa += BLOCK_SIZE / 32;
    sb += BLOCK_SIZE / 32;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float w_dq[NA + NB][VALUES_PER_THREAD];
      float s_reg[NA + NB];
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        s_reg[row] = omlx_e8m0_to_float((a ? sa : sb)[r * in_vec_size_g]);
        for (int i = 0; i < remaining; i++) {
          w_dq[row][i] = omlx_e4m3_to_float(wl[i]);
        }
      }
      for (int c = 0; c < tc; c++) {
        const device T* xp = x_base + x_offs[c] + k + lane_w;
        for (int i = 0; i < remaining; i++) {
          x_thread[i] = float(xp[i]);
        }
        for (int row = 0; row < NA + NB; row++) {
          float accum = 0.0f;
          for (int i = 0; i < remaining; i++) {
            accum += x_thread[i] * w_dq[row][i];
          }
          result[c][row] += s_reg[row] * accum;
        }
      }
    }
  }
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      result[c][row] = simd_sum(result[c][row]);
    }
  }
}
"""

# Dense bf16/fp16 rows matching MLX gemv_t (BN=1, SN=32, TN=4, K % 128 == 0).
_DENSE_ROWS = r"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa_u8,
    const constant T* sa,
    const constant T* ba,
    size_t row_a,
    const device uint8_t* wb_u8,
    const constant T* sb,
    const constant T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  (void)sa;
  (void)ba;
  (void)sb;
  (void)bb;
  const device T* wa = ((const device T*)wa_u8) + row_a * size_t(K);
  const device T* wb = ((const device T*)wb_u8) + row_b * size_t(K);
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0.0f;
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(simd_lid) * 4 + i * 128;
    float v_coeff[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device T* wl = (a ? wa : wb) + r * size_t(K) + bn;
      T inter[4];
      for (int tn = 0; tn < 4; tn++) {
        inter[tn] = wl[tn];
      }
      for (int tn = 0; tn < 4; tn++) {
        result[row] += inter[tn] * v_coeff[tn];
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[row] += simd_shuffle_down(result[row], sn);
    }
  }
}

template <typename T, int K, int NA, int NB, int MAX_C>
METAL_FUNC void qmv_rows_multi(
    const device uint8_t* wa_u8,
    const constant T* sa,
    const constant T* ba,
    size_t row_a,
    const device uint8_t* wb_u8,
    const constant T* sb,
    const constant T* bb,
    size_t row_b,
    const device T* x_base,
    const thread size_t* x_offs,
    int tc,
    uint simd_lid,
    thread float result[MAX_C][NA + NB]) {
  (void)sa;
  (void)ba;
  (void)sb;
  (void)bb;
  const device T* wa = ((const device T*)wa_u8) + row_a * size_t(K);
  const device T* wb = ((const device T*)wb_u8) + row_b * size_t(K);
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      result[c][row] = 0.0f;
    }
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(simd_lid) * 4 + i * 128;
    T inter[NA + NB][4];
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device T* wl = (a ? wa : wb) + r * size_t(K) + bn;
      for (int tn = 0; tn < 4; tn++) {
        inter[row][tn] = wl[tn];
      }
    }
    for (int c = 0; c < tc; c++) {
      const device T* xc = x_base + x_offs[c] + bn;
      float v_coeff[4];
      for (int tn = 0; tn < 4; tn++) {
        v_coeff[tn] = static_cast<float>(xc[tn]);
      }
      for (int row = 0; row < NA + NB; row++) {
        for (int tn = 0; tn < 4; tn++) {
          result[c][row] += inter[row][tn] * v_coeff[tn];
        }
      }
    }
  }
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      for (ushort sn = 16; sn >= 1; sn >>= 1) {
        result[c][row] += simd_shuffle_down(result[c][row], sn);
      }
    }
  }
}
"""

# Dense bf16/fp16 rows matching MLX gemv_t split-K (BN=8, SN=32, TN=4,
# K >= 16 * N and K % 1024 == 0) used for shared_expert_gate (N=1).
_DENSE_SPLIT8_ROWS = r"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa_u8,
    const constant T* sa,
    const constant T* ba,
    size_t row_a,
    const device uint8_t* wb_u8,
    const constant T* sb,
    const constant T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  (void)sa;
  (void)ba;
  (void)wb_u8;
  (void)sb;
  (void)bb;
  (void)row_b;
  const device T* wa = ((const device T*)wa_u8) + row_a * size_t(K);
  for (int row = 0; row < NA; row++) {
    const device T* wl = wa + row * size_t(K);
    float acc[8];
    for (int sgn = 0; sgn < 8; sgn++) {
      acc[sgn] = 0.0f;
    }
    for (int i = 0; i < K / 1024; i++) {
      for (int sgn = 0; sgn < 8; sgn++) {
        const int bn = i * 1024 + (sgn * 32 + int(simd_lid)) * 4;
        float v_coeff[4];
        for (int tn = 0; tn < 4; tn++) {
          v_coeff[tn] = static_cast<float>(x[bn + tn]);
        }
        T inter[4];
        for (int tn = 0; tn < 4; tn++) {
          inter[tn] = wl[bn + tn];
        }
        for (int tn = 0; tn < 4; tn++) {
          acc[sgn] += inter[tn] * v_coeff[tn];
        }
      }
    }
    for (int sgn = 0; sgn < 8; sgn++) {
      for (ushort sn = 16; sn >= 1; sn >>= 1) {
        acc[sgn] += simd_shuffle_down(acc[sgn], sn);
      }
    }
    float total = acc[0];
    for (int sgn = 1; sgn < 8; sgn++) {
      total += acc[sgn];
    }
    result[row] = total;
  }
}

template <typename T, int K, int NA, int NB, int MAX_C>
METAL_FUNC void qmv_rows_multi(
    const device uint8_t* wa_u8,
    const constant T* sa,
    const constant T* ba,
    size_t row_a,
    const device uint8_t* wb_u8,
    const constant T* sb,
    const constant T* bb,
    size_t row_b,
    const device T* x_base,
    const thread size_t* x_offs,
    int tc,
    uint simd_lid,
    thread float result[MAX_C][NA + NB]) {
  (void)sa;
  (void)ba;
  (void)wb_u8;
  (void)sb;
  (void)bb;
  (void)row_b;
  const device T* wa = ((const device T*)wa_u8) + row_a * size_t(K);
  for (int row = 0; row < NA; row++) {
    const device T* wl = wa + row * size_t(K);
    float acc[MAX_C][8];
    for (int c = 0; c < tc; c++) {
      for (int sgn = 0; sgn < 8; sgn++) {
        acc[c][sgn] = 0.0f;
      }
    }
    for (int i = 0; i < K / 1024; i++) {
      for (int sgn = 0; sgn < 8; sgn++) {
        const int bn = i * 1024 + (sgn * 32 + int(simd_lid)) * 4;
        T inter[4];
        for (int tn = 0; tn < 4; tn++) {
          inter[tn] = wl[bn + tn];
        }
        for (int c = 0; c < tc; c++) {
          const device T* xc = x_base + x_offs[c] + bn;
          for (int tn = 0; tn < 4; tn++) {
            acc[c][sgn] += inter[tn] * static_cast<float>(xc[tn]);
          }
        }
      }
    }
    for (int c = 0; c < tc; c++) {
      for (int sgn = 0; sgn < 8; sgn++) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
          acc[c][sgn] += simd_shuffle_down(acc[c][sgn], sn);
        }
      }
      float total = acc[c][0];
      for (int sgn = 1; sgn < 8; sgn++) {
        total += acc[c][sgn];
      }
      result[c][row] = total;
    }
  }
}
"""


# Rows of one mat-vec, per format namespace: MLX's qmv_fast (FAST) or qmv
# traversal (full K blocks, then the guarded tail) of one input vector. Rows
# [0, NA) are rows row_a.. of (wa, sa, ba), rows [NA, NA + NB) rows row_b..
# of (wb, sb, bb); result[row] ends as the row's simd_sum.
_ROWS = r"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += int(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = (a ? sa : sb)[r * in_vec_size_g];
      float b = (a ? ba : bb)[r * in_vec_size_g];
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = (a ? sa : sb)[r * in_vec_size_g];
        float b = (a ? ba : bb)[r * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}

inline float qdot_n_thread(
    const thread uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const thread uint8_t* wt = w + 3 * i;
      accum += (wt[0] & 0x07) * xt[0];
      accum += (wt[0] & 0x38) * xt[1];
      accum += (wt[0] & 0xc0) * xt[2];
      accum += (wt[1] & 0x01) * (xt[2] * 256.0f);
      accum += (wt[1] & 0x0e) * xt[3];
      accum += (wt[1] & 0x70) * xt[4];
      accum += (wt[1] & 0x80) * xt[5];
      accum += (wt[2] & 0x03) * (xt[5] * 256.0f);
      accum += (wt[2] & 0x1c) * xt[6];
      accum += (wt[2] & 0xe0) * xt[7];
    }
  } else if (BITS == 4) {
    for (int i = 0; i < (N / 4); i++) {
      uint16_t wi = uint16_t(w[2 * i]) | (uint16_t(w[2 * i + 1]) << 8);
      accum +=
          (x_thread[4 * i] * (wi & 0x000f) +
           x_thread[4 * i + 1] * (wi & 0x00f0) +
           x_thread[4 * i + 2] * (wi & 0x0f00) +
           x_thread[4 * i + 3] * (wi & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      const thread float* xt = x_thread + 8 * i;
      const thread uint8_t* wt = w + 5 * i;
      accum += (wt[0] & 0x1f) * xt[0];
      accum += (wt[0] & 0xe0) * xt[1];
      accum += (wt[1] & 0x3) * (xt[1] * 256.0f);
      accum += (wt[1] & 0x7c) * xt[2];
      accum += (wt[1] & 0x80) * xt[3];
      accum += (wt[2] & 0xf) * (xt[3] * 256.0f);
      accum += (wt[2] & 0xf0) * xt[4];
      accum += (wt[3] & 0x1) * (xt[4] * 256.0f);
      accum += (wt[3] & 0x3e) * xt[5];
      accum += (wt[3] & 0xc0) * xt[6];
      accum += (wt[4] & 0x7) * (xt[6] * 256.0f);
      accum += (wt[4] & 0xf8) * xt[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      const thread float* xt = x_thread + 4 * i;
      const thread uint8_t* wt = w + 3 * i;
      accum += (wt[0] & 0x3f) * xt[0];
      accum += (wt[0] & 0xc0) * xt[1];
      accum += (wt[1] & 0x0f) * (xt[1] * 256.0f);
      accum += (wt[1] & 0xf0) * xt[2];
      accum += (wt[2] & 0x03) * (xt[2] * 256.0f);
      accum += (wt[2] & 0xfc) * xt[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}

template <typename T, int K, int NA, int NB, int MAX_C>
METAL_FUNC void qmv_rows_multi(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x_base,
    const thread size_t* x_offs,
    int tc,
    uint simd_lid,
    thread float result[MAX_C][NA + NB]) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  constexpr int bytes_per_thread = PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_w = int(simd_lid) * bytes_per_thread;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  const int lane_x = int(simd_lid) * VALUES_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;

  float x_thread[VALUES_PER_THREAD];
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      result[c][row] = 0;
    }
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    thread uint8_t w_reg[NA + NB][bytes_per_thread];
    float s_reg[NA + NB];
    float b_reg[NA + NB];
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      for (int j = 0; j < bytes_per_thread; j++) {
        w_reg[row][j] = wl[j];
      }
      s_reg[row] = (a ? sa : sb)[r * in_vec_size_g];
      b_reg[row] = (a ? ba : bb)[r * in_vec_size_g];
    }
    for (int c = 0; c < tc; c++) {
      float sum = load_vector<T>(x_base + x_offs[c] + k + lane_x, x_thread);
      for (int row = 0; row < NA + NB; row++) {
        result[c][row] += qdot_n_thread(
            w_reg[row], x_thread, s_reg[row], b_reg[row], sum, VALUES_PER_THREAD);
      }
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      thread uint8_t w_reg[NA + NB][bytes_per_thread];
      float s_reg[NA + NB];
      float b_reg[NA + NB];
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        for (int j = 0; j < bytes_per_thread; j++) {
          w_reg[row][j] = wl[j];
        }
        s_reg[row] = (a ? sa : sb)[r * in_vec_size_g];
        b_reg[row] = (a ? ba : bb)[r * in_vec_size_g];
      }
      for (int c = 0; c < tc; c++) {
        float sum = load_vector_safe<T>(
            x_base + x_offs[c] + k + lane_x, x_thread, remaining);
        for (int row = 0; row < NA + NB; row++) {
          result[c][row] += qdot_n_thread(
              w_reg[row], x_thread, s_reg[row], b_reg[row], sum, remaining);
        }
      }
    }
  }
  for (int c = 0; c < tc; c++) {
    for (int row = 0; row < NA + NB; row++) {
      result[c][row] = simd_sum(result[c][row]);
    }
  }
}
"""

_COMMON = r"""
using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * omlx_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}
"""

# One threadgroup of NSG simdgroups (each RPS gate + RPS up rows) per row
# block b = threadgroup y, blocks in order: [the shared-expert gate row, the
# NS / (NSG * RPS) shared-expert blocks,] then NI / (NSG * RPS) blocks per
# selected expert. Output y holds silu(gate) * up of the TOPK experts ([TOPK,
# NI]), then [those NS rows of the shared expert, then the gate row].
_GATE_UP_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    int b = int(threadgroup_position_in_grid.y);
    float result[2 * RPS];
"""

_GATE_UP_SHARED = r"""
    if (b == 0) {
      // shared_expert_gate: MLX's qmv for its one output row. First in the
      // grid, so its serial K walk overlaps the expert blocks.
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;
"""

_GATE_UP_ROUTED = r"""
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[slot]);
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
"""

# Threadgroup (32, NPART): simdgroup j < TOPK computes RPS rows of selected
# expert j (simdgroup TOPK the shared expert's), then simdgroup 0 combines.
# Output is [N].
_DOWN_HEAD = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(tid.y) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
"""

_DOWN_SHARED_ROWS = r"""
    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          x + TOPK * K, simd_lid, result);
    } else
"""

_DOWN_TAIL = r"""
    {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      // fused_moe_combine's arithmetic: each product and each add rounds to
      // T; the k-sum is MLX's one-row col_reduce_small (lane j % 8 folds
      // rows j, j + 8 onto +0, then lanes 1..7 add onto lane 0 in order).
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = omlx_mlx_sigmoid<T>(GATE_VALUE);
      } else {
        const float g = float(GATE_VALUE);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(SHARED_VALUE));
      y[h] = T(float(acc) + float(sh));
    }
"""

# Verify-window variants: row ``window_row`` of an M-row window runs the
# one-token source verbatim on its own input, routing and output (the kernel
# pointers are rebound in an inner scope). Threadgroup y is
# ``block * M + window_row``, so the rows of one weight block run back to
# back and share its fetch through the cache.
_GATE_UP_WINDOW_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto rhs_row = rhs + window_row * TOPK;
    const auto y_row = y + window_row * (TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;
"""

_DOWN_WINDOW_HEAD = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = int(tid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x_row = x + window_row * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * N;
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto scores = scores_row;
    const auto y = y_row;
"""

# Gate+up with the softmax + top-k folded in, for one-token decode (M = 1)
# and verify windows alike: threadgroup y = block * M + window_row serves row
# window_row with the blocks above, whose first block also selects that
# row's experts: its simdgroup 1 stores the TOPK experts and their scores
# from the row's router logits (softmax_topk_row's outputs, which the down
# launch reads). Every simdgroup of an expert block recomputes selection
# ``slot`` from the logits with the same arithmetic before streaming its
# rows, so no launch sits between the router gemv and the experts.
_GATE_UP_TOPK_HEAD = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto logits_row = logits + window_row * NE;
    const auto indices_row = indices + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * YW;
    {
    const auto x = x_row;
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;
    const auto y = y_row;
    if (b == 0 && simd_gid == 1) {
      omlx_router_topk<T, NE>::template write<TOPK>(logits, simd_lid, indices, scores);
      return;
    }
"""

# Without a folded shared expert the first block only selects.
_GATE_UP_TOPK_UNSHARED = r"""
    if (b == 0) {
      return;
    }
    b -= 1;
"""

_GATE_UP_TOPK_ROUTED = _GATE_UP_ROUTED.replace(
    "size_t(rhs[slot])", "size_t(omlx_router_topk<T, NE>::nth(logits, simd_lid, slot))"
)


def _group_routes_source(live: bool) -> str:
    active_expr = (
        "min(uint(S), uint(live_row_count[0]) * uint(TOPK))"
        if live
        else "uint(S)"
    )
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint active_s = {active_expr};
    threadgroup uint64_t keys[NT];
    if (tid < active_s) {{
      uint exp_id = uint(indices[tid]);
      keys[tid] = (uint64_t(exp_id) << 16) | uint64_t(tid);
    }} else {{
      keys[tid] = 0xFFFFFFFFFFFFFFFFULL;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 2u; size <= uint(NT); size <<= 1) {{
      const bool asc = ((tid & size) == 0u);
      for (uint stride = size >> 1; stride > 0u; stride >>= 1) {{
        const uint partner = tid ^ stride;
        if (partner > tid) {{
          uint64_t a = keys[tid];
          uint64_t b = keys[partner];
          if (asc ? (a > b) : (a < b)) {{
            keys[tid] = b;
            keys[partner] = a;
          }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}

    threadgroup uint is_start[NT];
    uint my_exp = 0xFFFFFFFFu;
    if (tid < active_s) {{
      uint64_t kv = keys[tid];
      my_exp = uint(kv >> 16);
      sorted_slots[tid] = uint(kv & 0xFFFFu);
      uint prev_exp = (tid == 0u) ? 0xFFFFFFFFu : uint(keys[tid - 1u] >> 16);
      is_start[tid] = (tid == 0u || my_exp != prev_exp) ? 1u : 0u;
    }} else {{
      if (tid < uint(S)) {{
        sorted_slots[tid] = 0u;
      }}
      is_start[tid] = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint NSG = uint(NT) / 32u;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint v = is_start[tid];
    const uint sg_incl = simd_prefix_inclusive_sum(v);
    threadgroup uint sg_totals[8];
    if (lane == 31u) {{
      sg_totals[sg] = sg_incl;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_offset = 0u;
    for (uint s = 0u; s < sg; ++s) {{
      sg_offset += sg_totals[s];
    }}
    const uint incl = sg_offset + sg_incl;
    uint total_groups = 0u;
    for (uint s = 0u; s < NSG; ++s) {{
      total_groups += sg_totals[s];
    }}

    if (tid < uint(S) && tid >= total_groups) {{
      unique_experts[tid] = 0xFFFFFFFFu;
      group_offsets[tid] = active_s;
    }}
    if (tid == 0u) {{
      group_offsets[S] = active_s;
      group_count[0] = total_groups;
    }}
    if (tid < active_s && v == 1u) {{
      const uint g = incl - 1u;
      unique_experts[g] = my_exp;
      group_offsets[g] = tid;
    }}
"""


def _gate_up_grouped_window_source(live: bool) -> str:
    live_m = "min(M, int(live_row_count[0]))" if live else "M"
    return f"""
    constexpr int MAX_C = 4;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    constexpr int YW = TOPK * NI + NS + 1;
    const int live_m = {live_m};
    int b = int(threadgroup_position_in_grid.y);

    if (b == 0) {{
      if (simd_gid == 0) {{
        for (int t0 = 0; t0 < live_m; t0 += MAX_C) {{
          const int tc = min(MAX_C, live_m - t0);
          size_t x_offs[MAX_C];
          float result[MAX_C][1];
          for (int c = 0; c < tc; c++) {{
            x_offs[c] = size_t(t0 + c) * K;
          }}
          gt::qmv_rows_multi<T, K, 1, 0, MAX_C>(
              (const device uint8_t*)g_w, g_s, g_b, 0,
              (const device uint8_t*)g_w, g_s, g_b, 0,
              x, x_offs, tc, simd_lid, result);
          if (simd_lid == 0) {{
            for (int c = 0; c < tc; c++) {{
              y[size_t(t0 + c) * YW + TOPK * NI + NS] = static_cast<T>(result[c][0]);
            }}
          }}
        }}
      }}
      return;
    }}

    if (b <= NS / ROWS) {{
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      for (int t0 = 0; t0 < live_m; t0 += MAX_C) {{
        const int tc = min(MAX_C, live_m - t0);
        size_t x_offs[MAX_C];
        float result[MAX_C][2 * RPS];
        for (int c = 0; c < tc; c++) {{
          x_offs[c] = size_t(t0 + c) * K;
        }}
        st::qmv_rows_multi<T, K, RPS, RPS, MAX_C>(
            (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
            (const device uint8_t*)su_w, su_s, su_b, out_row,
            x, x_offs, tc, simd_lid, result);
        for (int c = 0; c < tc; c++) {{
          swiglu_store<T, RPS>(
              result[c], y + size_t(t0 + c) * YW + TOPK * NI + out_row, simd_lid);
        }}
      }}
      return;
    }}

    const int rb = b - (1 + NS / ROWS);
    const int g = rb % S;
    if (uint(g) >= group_count[0]) return;
    const int tile = rb / S;
    const int out_row = tile * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(unique_experts[g]);
    const int start = int(group_offsets[g]);
    const int end = int(group_offsets[g + 1]);

    for (int c0 = start; c0 < end; c0 += MAX_C) {{
      const int tc = min(MAX_C, end - c0);
      int tok_c[MAX_C];
      int slot_c[MAX_C];
      size_t x_offs[MAX_C];
      float result[MAX_C][2 * RPS];
      for (int c = 0; c < tc; c++) {{
        const int sl = int(sorted_slots[c0 + c]);
        const int tok = sl / TOPK;
        tok_c[c] = tok;
        slot_c[c] = sl - tok * TOPK;
        x_offs[c] = size_t(tok) * K;
      }}
      rt::qmv_rows_multi<T, K, RPS, RPS, MAX_C>(
          (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
          (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
          x, x_offs, tc, simd_lid, result);
      for (int c = 0; c < tc; c++) {{
        swiglu_store<T, RPS>(
            result[c],
            y + size_t(tok_c[c]) * YW + size_t(slot_c[c]) * NI + out_row,
            simd_lid);
      }}
    }}
"""


def _down_grouped_window_source(live: bool) -> str:
    live_m = "min(M, int(live_row_count[0]))" if live else "M"
    return f"""
    constexpr int MAX_C = 4;
    constexpr int NSG = 4;
    constexpr int RPS = 4;
    constexpr int YW = TOPK * K + KS + 1;
    constexpr int OUT_RT = TOPK + 1;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int z = int(threadgroup_position_in_grid.y);
    const int tile = int(threadgroup_position_in_grid.z);
    const int out_row = (tile * NSG + int(simd_gid)) * RPS;
    const int live_m = {live_m};

    if (z == S) {{
      for (int t0 = 0; t0 < live_m; t0 += MAX_C) {{
        const int tc = min(MAX_C, live_m - t0);
        size_t x_offs[MAX_C];
        float result[MAX_C][RPS];
        for (int c = 0; c < tc; c++) {{
          x_offs[c] = size_t(t0 + c) * YW + TOPK * K;
        }}
        sd::qmv_rows_multi<T, KS, RPS, 0, MAX_C>(
            (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
            (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
            x, x_offs, tc, simd_lid, result);
        if (simd_lid == 0) {{
          for (int c = 0; c < tc; c++) {{
            device T* o = slot_out + (size_t(t0 + c) * OUT_RT + TOPK) * N + out_row;
            for (int row = 0; row < RPS; row++) {{
              o[row] = static_cast<T>(result[c][row]);
            }}
          }}
        }}
      }}
      return;
    }}

    if (uint(z) >= group_count[0]) return;
    const size_t expert = size_t(unique_experts[z]);
    const int start = int(group_offsets[z]);
    const int end = int(group_offsets[z + 1]);

    for (int c0 = start; c0 < end; c0 += MAX_C) {{
      const int tc = min(MAX_C, end - c0);
      int tok_c[MAX_C];
      int slot_c[MAX_C];
      size_t x_offs[MAX_C];
      float result[MAX_C][RPS];
      for (int c = 0; c < tc; c++) {{
        const int sl = int(sorted_slots[c0 + c]);
        const int tok = sl / TOPK;
        tok_c[c] = tok;
        slot_c[c] = sl - tok * TOPK;
        x_offs[c] = size_t(tok) * YW + size_t(slot_c[c]) * K;
      }}
      rd::qmv_rows_multi<T, K, RPS, 0, MAX_C>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x, x_offs, tc, simd_lid, result);
      if (simd_lid == 0) {{
        for (int c = 0; c < tc; c++) {{
          device T* o =
              slot_out + (size_t(tok_c[c]) * OUT_RT + slot_c[c]) * N + out_row;
          for (int row = 0; row < RPS; row++) {{
            o[row] = static_cast<T>(result[c][row]);
          }}
        }}
      }}
    }}
"""


_DOWN_COMBINE_WINDOW_SOURCE = r"""
    const uint h = thread_position_in_grid.x;
    const int window_row = int(threadgroup_position_in_grid.y);
    if (h >= uint(N)) return;
    constexpr int YW = TOPK * K + KS + 1;
    constexpr int OUT_RT = TOPK + 1;
    const device T* s_row = slot_out + size_t(window_row) * OUT_RT * N;
    const device T* sc_row = scores + size_t(window_row) * TOPK;
    T lane[8];
    for (int l = 0; l < 8; ++l) {
      lane[l] = T(0.0f);
    }
    for (int j = 0; j < TOPK; ++j) {
      const T p = T(float(s_row[size_t(j) * N + h]) * float(sc_row[j]));
      lane[j % 8] = T(float(p) + float(lane[j % 8]));
    }
    T acc = lane[0];
    for (int l = 1; l < 8; ++l) {
      acc = T(float(lane[l]) + float(acc));
    }
    const T gate_val = x[size_t(window_row) * YW + TOPK * K + KS];
    T sg;
    if (metal::is_same<T, half>::value) {
      sg = omlx_mlx_sigmoid<T>(gate_val);
    } else {
      const float g = float(gate_val);
      const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
      const T sy = T(metal::precise::divide(1.0f, float(e)));
      sg = g < 0.0f ? sy : T(1.0f - float(sy));
    }
    const T sh = T(float(sg) * float(s_row[size_t(TOPK) * N + h]));
    y[size_t(window_row) * N + h] = T(float(acc) + float(sh));
"""


def _format_header(namespace: str, fmt: _Format) -> str:
    if fmt.mode == "mxfp8":
        body = _MXFP8_ROWS.replace("__FAST__", "1" if fmt.fast else "0")
        return f"namespace {namespace} {{\n{body}\n}}  // namespace {namespace}\n"
    if fmt.mode == "dense":
        return f"namespace {namespace} {{\n{_DENSE_ROWS}\n}}  // namespace {namespace}\n"
    if fmt.mode == "dense_split8":
        return f"namespace {namespace} {{\n{_DENSE_SPLIT8_ROWS}\n}}  // namespace {namespace}\n"
    header = (
        _QMV_HEADER.replace("__BITS__", str(fmt.bits))
        .replace("__GS__", str(fmt.group_size))
        .replace("__FAST__", "1" if fmt.fast else "0")
    )
    return f"namespace {namespace} {{\n{header}\n{_ROWS}\n}}  // namespace {namespace}\n"


def _name(fmt: _Format) -> str:
    if fmt.mode == "mxfp8":
        return f"mxfp8_b{fmt.bits}g{fmt.group_size}{'f' if fmt.fast else 's'}"
    if fmt.mode in ("dense", "dense_split8"):
        return fmt.mode
    return f"b{fmt.bits}g{fmt.group_size}{'f' if fmt.fast else 's'}"


@cache
def _gate_up_kernel(routed: _Format, shared: _Format | None, gate: _Format | None):
    """Gate+up/SwiGLU launch; with ``shared`` (and ``gate``) it also runs the
    shared expert's gate+up and the shared-expert gate row."""
    header = _COMMON + _format_header("rt", routed)
    inputs = ["x", "w", "scales", "biases", "rhs"]
    source = _GATE_UP_HEAD
    name = f"omlx_qwen35_moe_gate_up_decode_{_name(routed)}"
    if shared is not None:
        header += _format_header("st", shared) + _format_header("gt", gate)
        inputs += ["sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b"]
        source += _GATE_UP_SHARED
        name += f"_shared_{_name(shared)}_gate_{_name(gate)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=source + _GATE_UP_ROUTED,
    )


@cache
def _down_kernel(routed: _Format, shared: _Format | None):
    """Down/combine launch; with ``shared`` it also runs the shared expert's
    down rows, otherwise the shared expert's output is an input."""
    header = _COMMON + _format_header("rd", routed)
    name = f"omlx_qwen35_moe_down_combine_decode_{_name(routed)}"
    if shared is None:
        inputs = ["shared", "gate", "x", "w", "scales", "biases", "rhs", "scores"]
        source = _DOWN_HEAD + _DOWN_TAIL.replace("SHARED_VALUE", "shared[h]").replace(
            "GATE_VALUE", "gate[0]"
        )
    else:
        header += _format_header("sd", shared)
        # x is the gate+up output: expert rows, shared rows, gate row.
        inputs = ["x", "w", "scales", "biases", "sd_w", "sd_s", "sd_b", "rhs", "scores"]
        source = (
            _DOWN_HEAD
            + _DOWN_SHARED_ROWS
            + _DOWN_TAIL.replace("SHARED_VALUE", "part[TOPK * RPS + int(simd_lid)]").replace(
                "GATE_VALUE", "x[TOPK * K + KS]"
            )
        )
        name += f"_shared_{_name(shared)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=source,
    )


@cache
def _gate_up_window_kernel(routed: _Format, shared: _Format, gate: _Format):
    """The folded gate+up/SwiGLU launch for every row of a verify window."""
    header = (
        _COMMON
        + _format_header("rt", routed)
        + _format_header("st", shared)
        + _format_header("gt", gate)
    )
    return live_rows.kernel(
        row="int(threadgroup_position_in_grid.y) % M",
        rows=live_rows.template_rows("M"),
        name=(
            f"omlx_qwen35_moe_gate_up_window_{_name(routed)}"
            f"_shared_{_name(shared)}_gate_{_name(gate)}"
        ),
        input_names=[
            "x", "w", "scales", "biases", "rhs",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b",
        ],
        output_names=["y"],
        header=header,
        source=_GATE_UP_WINDOW_HEAD + _GATE_UP_SHARED + _GATE_UP_ROUTED + "    }\n",
    )


@cache
def _down_window_kernel(routed: _Format, shared: _Format):
    """The folded down/combine launch for every row of a verify window."""
    header = _COMMON + _format_header("rd", routed) + _format_header("sd", shared)
    tail = _DOWN_TAIL.replace("SHARED_VALUE", "part[TOPK * RPS + int(simd_lid)]").replace(
        "GATE_VALUE", "x[TOPK * K + KS]"
    )
    return live_rows.kernel(
        row="int(threadgroup_position_in_grid.y) % M",
        rows=live_rows.template_rows("M"),
        name=f"omlx_qwen35_moe_down_combine_window_{_name(routed)}_shared_{_name(shared)}",
        input_names=["x", "w", "scales", "biases", "sd_w", "sd_s", "sd_b", "rhs", "scores"],
        output_names=["y"],
        header=header,
        source=_DOWN_WINDOW_HEAD + _DOWN_SHARED_ROWS + tail + "    }\n",
    )


@cache
def _group_expert_routes_kernel():
    return live_rows.kernel(
        name="omlx_qwen35_group_expert_routes",
        input_names=["indices"],
        output_names=["unique_experts", "group_offsets", "sorted_slots", "group_count"],
        source=_group_routes_source(False),
        live_source=_group_routes_source(True),
        rows=live_rows.template_rows("M"),
    )


@cache
def _gate_up_grouped_window_kernel(routed: _Format, shared: _Format, gate: _Format):
    header = (
        _COMMON
        + _format_header("rt", routed)
        + _format_header("st", shared)
        + _format_header("gt", gate)
    )
    return live_rows.kernel(
        name=(
            f"omlx_qwen35_moe_gate_up_grouped_window_{_name(routed)}"
            f"_shared_{_name(shared)}_gate_{_name(gate)}"
        ),
        input_names=[
            "x", "w", "scales", "biases",
            "unique_experts", "group_offsets", "sorted_slots", "group_count",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b",
        ],
        output_names=["y"],
        header=header,
        source=_gate_up_grouped_window_source(False),
        live_source=_gate_up_grouped_window_source(True),
        rows=live_rows.template_rows("M"),
    )


@cache
def _down_grouped_window_kernel(routed: _Format, shared: _Format):
    header = _COMMON + _format_header("rd", routed) + _format_header("sd", shared)
    return live_rows.kernel(
        name=(
            f"omlx_qwen35_moe_down_grouped_window_{_name(routed)}"
            f"_shared_{_name(shared)}"
        ),
        input_names=[
            "x", "w", "scales", "biases",
            "unique_experts", "group_offsets", "sorted_slots", "group_count",
            "sd_w", "sd_s", "sd_b",
        ],
        output_names=["slot_out"],
        header=header,
        source=_down_grouped_window_source(False),
        live_source=_down_grouped_window_source(True),
        rows=live_rows.template_rows("M"),
    )


@cache
def _down_combine_window_kernel():
    return live_rows.kernel(
        name="omlx_qwen35_moe_down_combine_slots_window",
        input_names=["slot_out", "x", "scores"],
        output_names=["y"],
        header=_COMMON,
        source=_DOWN_COMBINE_WINDOW_SOURCE,
        row="int(threadgroup_position_in_grid.y)",
        rows=live_rows.grid_rows(1),
    )


def _group_expert_routes(indices: mx.array, rows: int):
    s = int(indices.size)
    top_k = int(indices.shape[-1])
    nt = 64 if s <= 64 else (128 if s <= 128 else 256)
    return _group_expert_routes_kernel()(
        inputs=[mx.contiguous(indices.reshape(-1).astype(mx.uint32))],
        template=[("NT", nt), ("S", s), ("TOPK", top_k), ("M", rows)],
        grid=(nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(s,), (s + 1,), (s,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )


@cache
def _gate_up_topk_kernel(routed: _Format, shared: _Format | None, gate: _Format | None):
    """Gate+up/SwiGLU with the router softmax + top-k folded in, for M rows;
    with ``shared`` (and ``gate``) it also runs the shared expert's gate+up
    and the shared-expert gate row."""
    header = _COMMON + TOPK_HEADER + _format_header("rt", routed)
    inputs = ["x", "w", "scales", "biases", "logits"]
    source = _GATE_UP_TOPK_HEAD
    name = f"omlx_qwen35_moe_gate_up_topk_{_name(routed)}"
    if shared is None:
        source += _GATE_UP_TOPK_UNSHARED
    else:
        header += _format_header("st", shared) + _format_header("gt", gate)
        inputs += ["sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b"]
        source += _GATE_UP_SHARED
        name += f"_shared_{_name(shared)}_gate_{_name(gate)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y", "indices", "scores"],
        header=header,
        source=source + _GATE_UP_TOPK_ROUTED + "    }\n",
    )


def _quantized_ok(layer, cls) -> bool:
    # Exactly the class whose call is a bare quantized_matmul / gather_qmm;
    # subclasses and repacked layers may compute differently.
    return (
        type(layer) is cls
        and layer.bits in _BITS
        and layer.group_size in _GROUP_SIZES
        and layer.mode == "affine"
        and "biases" in layer
        and "bias" not in layer
        and layer["scales"].dtype in (mx.bfloat16, mx.float16)
        and layer["biases"].dtype == layer["scales"].dtype
    )


def _mxfp8_ok(layer, cls) -> bool:
    return (
        type(layer) is cls
        and layer.bits == 8
        and layer.group_size == 32
        and layer.mode == "mxfp8"
        and layer.get("biases") is None
        and "bias" not in layer
        and "global_scale" not in layer
        and layer["scales"].dtype == mx.uint8
    )


def _dense_linear_ok(layer, dtype: mx.Dtype) -> bool:
    return (
        type(layer) is nn.Linear
        and "bias" not in layer
        and layer["weight"].ndim == 2
        and layer["weight"].dtype == dtype
    )


@cache
def _dense_stub(dtype: mx.Dtype) -> mx.array:
    stub = mx.zeros((1,), dtype=dtype)
    mx.eval(stub)
    return stub


def _mlx_format(layer, k: int, n: int) -> _Format | None:
    """The format MLX's one-row mat-vec runs for ``layer`` ([n, k] weights),
    or None when the packed shape does not match."""
    if layer["weight"].shape[-2:] != (n, k * layer.bits // 32) or k % layer.group_size:
        return None
    if layer["scales"].shape[-2:] != (n, k // layer.group_size):
        return None
    return _Format(
        layer.bits,
        layer.group_size,
        qmv_fast_layout(k, n, layer.bits, gathered=layer["weight"].ndim == 3),
        layer.mode,
    )


def _address(a: mx.array) -> int:
    return np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data


def _expert_view(a: mx.array) -> mx.array:
    """``a[:1]`` when it shares ``a``'s buffer at offset 0, else ``a``.

    The kernels index every expert from the bound pointer, so a view that
    were copied (or offset) would read the wrong bytes; keep the whole array
    unless the first-expert slice provably aliases it."""
    view = a[:1]
    mx.eval(view)
    whole, first = memoryview(a), memoryview(view)
    if whole.c_contiguous and first.c_contiguous and _address(view) == _address(a):
        return view
    return a


class _Plan(NamedTuple):
    hidden: int
    dtype: mx.Dtype  # activations, outputs and quantization scales
    top_k: int
    fold: bool  # shared expert and its gate run inside the two launches
    gate_up_kernel: object
    gate_up_operands: tuple
    gate_up_template: list
    gate_up_grid: tuple
    gate_up_output: tuple
    down_kernel: object
    down_operands: tuple
    down_template: list
    down_threadgroup: tuple
    shared_gate_up_operands: tuple = ()  # gate_proj, up_proj, gate (fold)
    shared_down_operands: tuple = ()  # down_proj (fold)
    router_logits: object = None  # qwen35_moe_router.router_gemv launcher
    window_gate_up_kernel: object = None  # verify-window launches (fold)
    window_down_kernel: object = None
    grouped_gate_up_kernel: object = None  # zero-sync expert-grouped verify window
    grouped_down_kernel: object = None
    inter: int = 0
    shared_width: int = 0
    topk_kernel: object = None  # gate+up with the router top-k folded in
    topk_blocks: int = 0  # its blocks per row
    topk_width: int = 0  # its gate+up output per row


def _mxfp8_activation_dtype(block) -> mx.Dtype | None:
    """Activation dtype for an mxfp8 block whose expert scales are uint8."""
    gate = block.get("gate")
    if type(gate) is nn.Linear and gate["weight"].dtype in (mx.bfloat16, mx.float16):
        return gate["weight"].dtype
    if type(gate) is nn.QuantizedLinear and gate["scales"].dtype in (mx.bfloat16, mx.float16):
        return gate["scales"].dtype
    shared = block.get("shared_expert")
    gp = shared.get("gate_proj") if shared is not None else None
    if type(gp) is nn.Linear and gp["weight"].dtype in (mx.bfloat16, mx.float16):
        return gp["weight"].dtype
    if type(gp) is nn.QuantizedLinear and gp["scales"].dtype in (mx.bfloat16, mx.float16):
        return gp["scales"].dtype
    return None


def _shared_formats(block, hidden: int, dtype: mx.Dtype, *, allow_dense: bool = False):
    """(gate+up, down, gate) formats and operands of a foldable shared
    expert and gate, or None."""
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP

    shared, gate = block.get("shared_expert"), block.get("shared_expert_gate")
    if type(shared) is not Qwen3_5MLP:
        return None
    layers = (shared.get("gate_proj"), shared.get("up_proj"), shared.get("down_proj"), gate)
    gate_proj, up_proj, down_proj, _ = layers
    if all(
        _quantized_ok(layer, nn.QuantizedLinear) and layer["scales"].dtype == dtype
        for layer in layers
    ):
        width = gate_proj["weight"].shape[0]
        gu_fmt = _mlx_format(gate_proj, hidden, width)
        d_fmt = _mlx_format(down_proj, width, hidden)
        g_fmt = _mlx_format(gate, hidden, 1)
        if (
            gu_fmt is None
            or d_fmt is None
            or g_fmt is None
            or _mlx_format(up_proj, hidden, width) != gu_fmt
            or width % (_GATE_UP_ROWS * _GATE_UP_SIMDGROUPS)
        ):
            return None
        operands = lambda layer: tuple(layer[k] for k in ("weight", "scales", "biases"))
        return (
            width,
            gu_fmt,
            d_fmt,
            g_fmt,
            operands(gate_proj) + operands(up_proj) + operands(gate),
            operands(down_proj),
        )
    if not allow_dense or not all(_dense_linear_ok(layer, dtype) for layer in layers):
        return None
    width = gate_proj["weight"].shape[0]
    if (
        gate_proj["weight"].shape != (width, hidden)
        or up_proj["weight"].shape != (width, hidden)
        or down_proj["weight"].shape != (hidden, width)
        or gate["weight"].shape != (1, hidden)
        or width % (_GATE_UP_ROWS * _GATE_UP_SIMDGROUPS)
        or not (64 < hidden < 16 * width and hidden % 128 == 0)
        or not (64 < width < 16 * hidden and width % 128 == 0)
        or not (hidden >= 16 and hidden % 1024 == 0)
    ):
        return None
    stub = _dense_stub(dtype)
    dense_fmt = _Format(0, 0, True, "dense")
    gate_fmt = _Format(0, 0, True, "dense_split8")
    operands = lambda layer: (layer["weight"], stub, stub)
    return (
        width,
        dense_fmt,
        dense_fmt,
        gate_fmt,
        operands(gate_proj) + operands(up_proj) + operands(gate),
        operands(down_proj),
    )


def _build_plan(block) -> _Plan | None:
    """Kernels and operands for one MoE block, or None outside the layout."""
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

    switch_mlp = block.get("switch_mlp")
    if block.training or switch_mlp is None or block.top_k not in TOP_KS:
        return None
    if type(switch_mlp.get("activation")) is not SwiGLU:
        return None
    gate_up = switch_mlp.get("gate_up_proj")
    down = switch_mlp.get("down_proj")
    is_affine = _quantized_ok(gate_up, QuantizedSwitchLinear) and _quantized_ok(
        down, QuantizedSwitchLinear
    )
    is_mxfp8 = (
        not is_affine
        and _mxfp8_ok(gate_up, QuantizedSwitchLinear)
        and _mxfp8_ok(down, QuantizedSwitchLinear)
    )
    if not (is_affine or is_mxfp8):
        return None
    hidden = down["weight"].shape[1]
    inter = down["weight"].shape[-1] * 32 // down.bits
    gu_fmt = _mlx_format(gate_up, hidden, 2 * inter)
    d_fmt = _mlx_format(down, inter, hidden)
    if (
        gu_fmt is None
        or d_fmt is None
        or not gu_fmt.fast
        or gate_up["weight"].shape[0] != down["weight"].shape[0]
        or down["scales"].dtype != gate_up["scales"].dtype
    ):
        return None
    if is_mxfp8:
        dtype = _mxfp8_activation_dtype(block)
        if dtype is None:
            return None
        gu_scales = _expert_view(gate_up["scales"])
        d_scales = _expert_view(down["scales"])
        gate_up_operands = (_expert_view(gate_up["weight"]), gu_scales, gu_scales)
        down_operands = (_expert_view(down["weight"]), d_scales, d_scales)
    else:
        dtype = gate_up["scales"].dtype
        gate_up_operands = tuple(
            _expert_view(gate_up[k]) for k in ("weight", "scales", "biases")
        )
        down_operands = tuple(_expert_view(down[k]) for k in ("weight", "scales", "biases"))
    top_k = block.top_k
    shared = _shared_formats(block, hidden, dtype, allow_dense=is_mxfp8)
    gate = block.get("gate")
    router_logits = None
    if (
        type(gate) is nn.Linear
        and "bias" not in gate
        and gate["weight"].shape[-1] == hidden
        and gate["weight"].dtype == dtype
    ):
        router_logits = router_gemv(gate["weight"])
    rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    gate_up_template = [
        ("T", dtype),
        ("K", hidden),
        ("NI", inter),
        ("RPS", _GATE_UP_ROWS),
        ("NSG", _GATE_UP_SIMDGROUPS),
        ("TOPK", top_k),
    ]
    down_template = [
        ("T", dtype),
        ("K", inter),
        ("N", hidden),
        ("TOPK", top_k),
    ]
    if shared is None:
        return _Plan(
            hidden=hidden,
            dtype=dtype,
            top_k=top_k,
            router_logits=router_logits,
            fold=False,
            gate_up_kernel=_gate_up_kernel(gu_fmt, None, None),
            gate_up_operands=gate_up_operands,
            gate_up_template=gate_up_template,
            gate_up_grid=(32, _GATE_UP_SIMDGROUPS * top_k * inter // rows, 1),
            gate_up_output=(top_k, inter),
            down_kernel=_down_kernel(d_fmt, None),
            down_operands=down_operands,
            down_template=down_template + [("NPART", top_k)],
            down_threadgroup=(32, top_k, 1),
            topk_kernel=_gate_up_topk_kernel(gu_fmt, None, None),
            topk_blocks=1 + top_k * inter // rows,
            topk_width=top_k * inter,
        )
    width, sgu_fmt, sd_fmt, g_fmt, shared_gate_up, shared_down = shared
    return _Plan(
        hidden=hidden,
        dtype=dtype,
        top_k=top_k,
        router_logits=router_logits,
        fold=True,
        gate_up_kernel=_gate_up_kernel(gu_fmt, sgu_fmt, g_fmt),
        gate_up_operands=gate_up_operands,
        gate_up_template=gate_up_template + [("NS", width)],
        gate_up_grid=(
            32,
            _GATE_UP_SIMDGROUPS * (1 + width // rows + top_k * inter // rows),
            1,
        ),
        gate_up_output=(top_k * inter + width + 1,),
        down_kernel=_down_kernel(d_fmt, sd_fmt),
        down_operands=down_operands,
        down_template=down_template + [("KS", width), ("NPART", top_k + 1)],
        down_threadgroup=(32, top_k + 1, 1),
        shared_gate_up_operands=shared_gate_up,
        shared_down_operands=shared_down,
        window_gate_up_kernel=_gate_up_window_kernel(gu_fmt, sgu_fmt, g_fmt),
        window_down_kernel=_down_window_kernel(d_fmt, sd_fmt),
        grouped_gate_up_kernel=_gate_up_grouped_window_kernel(gu_fmt, sgu_fmt, g_fmt),
        grouped_down_kernel=_down_grouped_window_kernel(d_fmt, sd_fmt),
        inter=inter,
        shared_width=width,
        topk_kernel=_gate_up_topk_kernel(gu_fmt, sgu_fmt, g_fmt),
        topk_blocks=1 + width // rows + top_k * inter // rows,
        topk_width=top_k * inter + width + 1,
    )


def routed_decode_plan(block, x) -> _Plan | None:
    """The block's cached plan when ``x`` is one bf16 or fp16 token it can route."""
    if (
        _DISABLED
        or x.dtype not in (mx.bfloat16, mx.float16)
        or block.top_k not in TOP_KS
    ):
        return None
    hidden = x.shape[-1]
    if x.size != hidden:
        return None
    # Depth 2 keys the plan on the expert and shared-expert weight arrays.
    plan = cached_per_module(block, "_omlx_routed_decode_plan", _build_plan, depth=2)
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype:
        return None
    return plan


def _down(plan: _Plan, h, indices, scores, shape, shared=None, gate=None):
    """The one-token down/combine launch over gate+up output ``h``."""
    if plan.fold:
        down_inputs = [h, *plan.down_operands, *plan.shared_down_operands, indices, scores]
    else:
        # The shared expert comes first in the inputs, so its launches are
        # encoded (and can run) before the router's.
        down_inputs = [shared, gate, h, *plan.down_operands, indices, scores]
    rps = _down_rows(1)
    return plan.down_kernel(
        inputs=down_inputs,
        template=plan.down_template + [("RPS", rps)],
        grid=(32, plan.down_threadgroup[1] * plan.hidden // rps, 1),
        threadgroup=plan.down_threadgroup,
        output_shapes=[shape],
        output_dtypes=[plan.dtype],
    )[0]


def routed_decode(plan: _Plan, x, indices, scores, shared=None, gate=None):
    """``(switch_mlp(x, indices) * scores[..., None]).sum(axis=-2)
    + mx.sigmoid(shared_expert_gate(x)) * shared_expert(x)`` for one token
    in two launches. ``shared`` and ``gate`` are the composed shared expert
    and gate outputs, used only when the plan does not fold them."""
    h = plan.gate_up_kernel(
        inputs=[x, *plan.gate_up_operands, indices, *plan.shared_gate_up_operands],
        template=plan.gate_up_template,
        grid=plan.gate_up_grid,
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[plan.gate_up_output],
        output_dtypes=[plan.dtype],
    )[0]
    return _down(plan, h, indices, scores, x.shape, shared, gate)


def _topk_folds(plan: _Plan, logits) -> bool:
    return (
        plan.topk_kernel is not None
        and logits.size // logits.shape[-1] <= _TOPK_FOLD_MAX_ROWS
        and softmax_topk_eligible(logits)
    )


def _gate_up_topk(plan: _Plan, x, logits):
    """Gate+up output, indices and scores of every row of ``x`` from its
    router ``logits`` (the rows' softmax + top-k run inside the launch)."""
    rows = x.size // plan.hidden
    return plan.topk_kernel(
        inputs=[x, *plan.gate_up_operands, logits, *plan.shared_gate_up_operands],
        template=plan.gate_up_template
        + [("NE", logits.shape[-1]), ("M", rows), ("YW", plan.topk_width)],
        grid=(32, _GATE_UP_SIMDGROUPS * plan.topk_blocks * rows, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, plan.topk_width), (rows, plan.top_k), (rows, plan.top_k)],
        output_dtypes=[plan.dtype, mx.uint32, plan.dtype],
    )


def routed_decode_logits(plan: _Plan, x, logits, shared=None, gate=None):
    """``routed_decode`` on the routing of one token's router ``logits``
    (``softmax_topk_row``'s), selected inside the gate+up launch."""
    h, indices, scores = _gate_up_topk(plan, x, logits)
    return _down(plan, h, indices, scores, x.shape, shared, gate)


def _window_down(plan: _Plan, h, indices, scores):
    rows = indices.shape[0]
    rps = _down_rows(rows)
    return plan.window_down_kernel(
        inputs=[h, *plan.down_operands, *plan.shared_down_operands, indices, scores],
        template=plan.down_template + [("RPS", rps), ("M", rows)],
        grid=(32, plan.down_threadgroup[1] * plan.hidden // rps * rows, 1),
        threadgroup=plan.down_threadgroup,
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]


def routed_window_grouped(plan: _Plan, x, indices, scores):
    """Zero-sync GPU expert-grouped MoE deduplication for 2 <= M <= 16 (0.0-ULP)."""
    rows = x.shape[0]
    s = rows * plan.top_k
    unique_experts, group_offsets, sorted_slots, group_count = _group_expert_routes(
        indices, rows
    )
    gu_rows = _GATE_UP_ROWS * _GATE_UP_SIMDGROUPS
    gu_blocks = 1 + plan.shared_width // gu_rows + s * (plan.inter // gu_rows)
    h = plan.grouped_gate_up_kernel(
        inputs=[
            x,
            *plan.gate_up_operands,
            unique_experts,
            group_offsets,
            sorted_slots,
            group_count,
            *plan.shared_gate_up_operands,
        ],
        template=plan.gate_up_template + [("M", rows), ("S", s)],
        grid=(32, _GATE_UP_SIMDGROUPS * gu_blocks, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, *plan.gate_up_output)],
        output_dtypes=[plan.dtype],
    )[0]
    (slot_out,) = plan.grouped_down_kernel(
        inputs=[
            h,
            *plan.down_operands,
            unique_experts,
            group_offsets,
            sorted_slots,
            group_count,
            *plan.shared_down_operands,
        ],
        template=plan.down_template + [("M", rows), ("S", s)],
        grid=(32, (s + 1) * 4, plan.hidden // 16),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, plan.top_k + 1, plan.hidden)],
        output_dtypes=[plan.dtype],
    )
    grid_x = ((plan.hidden + 255) // 256) * 256
    return _down_combine_window_kernel()(
        inputs=[slot_out, h, scores],
        template=[
            ("T", plan.dtype),
            ("K", plan.inter),
            ("KS", plan.shared_width),
            ("N", plan.hidden),
            ("TOPK", plan.top_k),
        ],
        grid=(grid_x, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, plan.hidden)],
        output_dtypes=[plan.dtype],
    )[0]


def routed_window(plan: _Plan, x, indices, scores):
    """``routed_decode`` for each row of ``x`` ([M, hidden], 2..M rows,
    ``indices`` / ``scores`` [M, top-k]) in the same two launches: row r
    runs the one-token arithmetic on its own routing. Needs a folded plan."""
    rows = x.shape[0]
    if (
        plan.grouped_gate_up_kernel is not None
        and plan.grouped_down_kernel is not None
        and 2 <= rows <= 16
        and rows * plan.top_k <= 256
        and plan.hidden % 16 == 0
    ):
        return routed_window_grouped(plan, x, indices, scores)
    h = plan.window_gate_up_kernel(
        inputs=[x, *plan.gate_up_operands, indices, *plan.shared_gate_up_operands],
        template=plan.gate_up_template + [("M", rows)],
        grid=(32, plan.gate_up_grid[1] * rows, 1),
        threadgroup=(32, _GATE_UP_SIMDGROUPS, 1),
        output_shapes=[(rows, *plan.gate_up_output)],
        output_dtypes=[plan.dtype],
    )[0]
    return _window_down(plan, h, indices, scores)


def routed_window_logits(plan: _Plan, x, logits):
    """``routed_window`` on the routing of the rows' router ``logits``,
    selected inside the gate+up launch."""
    h, indices, scores = _gate_up_topk(plan, x, logits)
    return _window_down(plan, h, indices, scores)


def routed_verify_window(block, x):
    """The block's output for a verify window ``x`` ([B, L, hidden],
    1..``WINDOW_MAX_ROWS`` rows), each row bit-identical to the fused
    one-token call on that row, or None outside the fused layout.

    Router gemv, gate+up (with the softmax + top-k folded in) and
    down/combine each run once for the whole window."""
    global _WINDOW_DISABLED, _WINDOW_PROVEN
    if (
        _WINDOW_DISABLED
        or _DISABLED
        or x.ndim != 3
        or x.dtype not in (mx.bfloat16, mx.float16)
        or block.top_k not in TOP_KS
    ):
        return None
    hidden = x.shape[-1]
    rows = x.size // hidden
    if not 1 <= rows <= WINDOW_MAX_ROWS or not router_eligible(
        x, block.num_experts, WINDOW_MAX_ROWS
    ):
        return None
    plan = cached_per_module(block, "_omlx_routed_decode_plan", _build_plan, depth=2)
    if plan is None or plan.hidden != hidden or plan.dtype != x.dtype or not plan.fold:
        return None
    gate = block.get("gate")
    if plan.router_logits is None and (
        rows > _ROW_EXACT_MAX_ROWS or not _quantized_ok(gate, nn.QuantizedLinear)
    ):
        return None
    x = x.reshape(rows, hidden)
    if plan.router_logits is not None:
        logits = plan.router_logits(x)
    elif rows == 1:
        logits = gate(x)
    else:
        # Stock quantized_matmul changes kernels with the row count.
        logits = row_exact_linear(gate, x)
    folded = _topk_folds(plan, logits)
    if not folded:
        routing = softmax_topk_rows(logits, plan.top_k, WINDOW_MAX_ROWS)
        if routing is None:
            routing = fused_router_topk(mx.softmax(logits, axis=-1, precise=True), plan.top_k)
        inds, scores = routing
    try:
        if folded:
            y = (routed_decode_logits if rows == 1 else routed_window_logits)(plan, x, logits)
        elif rows == 1:
            y = routed_decode(plan, x, inds, scores)
        else:
            y = routed_window(plan, x, inds, scores)
        if not _WINDOW_PROVEN:
            mx.eval(y)
            _WINDOW_PROVEN = True
            logger.info("Qwen MoE fused verify-window experts engaged")
    except Exception:
        _WINDOW_DISABLED = True
        logger.warning("fused verify-window experts failed; verifier fallback", exc_info=True)
        return None
    return y


def _ensure_verify_window_patch(cls) -> None:
    """Serve verify MoE blocks through ``routed_verify_window``.

    Wraps the mlx-vlm verifier's ``_feed_forward`` (the router patch's verify
    entry) for ``cls`` blocks while a verify is armed; other blocks and shapes
    keep the wrapped body."""
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    original = Qwen3_5BatchInvariantForward._feed_forward
    if getattr(original, "_omlx_routed_verify_window", False):
        return

    @wraps(original)
    def verify_window(self, feed_forward, x):
        row_exact = is_row_exact_armed()
        if (row_exact or is_verify_armed()) and isinstance(feed_forward, cls):
            y = None if row_exact else routed_nax_moe(feed_forward, x)
            if y is None:
                y = routed_verify_window(feed_forward, x)
            if y is not None:
                return y.reshape(x.shape)
            if not row_exact and x.size > _ROW_EXACT_MAX_ROWS * x.shape[-1]:
                return feed_forward(x)
        return original(self, feed_forward, x)

    verify_window._omlx_routed_verify_window = True
    Qwen3_5BatchInvariantForward._feed_forward = verify_window


def apply_qwen35_moe_routed_decode_patch() -> bool:
    """Wrap the router-fused mlx-vlm ``Qwen3_5MoeSparseMoeBlock`` call.

    Needs ``qwen35_moe_router`` applied first: the fast arm reuses its fused
    routing launch, so it selects the same experts with the same scores as
    the body it replaces."""
    if not mx.metal.is_available():
        return False
    try:
        from mlx_vlm.models.qwen3_5_moe import language as vlm_moe
    except ImportError:
        return False
    cls = getattr(vlm_moe, "Qwen3_5MoeSparseMoeBlock", None)
    if cls is None or not getattr(cls, "_omlx_router_fused", False):
        return False
    if getattr(cls, "_omlx_routed_decode", False):
        return True
    orig_call = cls.__call__

    def patched_call(self, x):
        global _DISABLED, _PROVEN
        plan = routed_decode_plan(self, x)
        if plan is None and x.ndim == 3 and x.shape[1] == 1 and x.shape[0] > 1:
            # Batched one-token decode: every row runs the one-token
            # arithmetic of its own stream in the window launches.
            y = routed_verify_window(self, x)
            if y is not None:
                return y.reshape(x.shape)
        if plan is None or not router_eligible(x, self.num_experts):
            return orig_call(self, x)
        shared = shared_gate = None
        if not plan.fold:
            # Children by item: this runs for every MoE layer of every decode step.
            shared = self["shared_expert"](x)
            shared_gate = self["shared_expert_gate"](x)
            if shared.dtype != x.dtype or shared_gate.dtype != x.dtype:
                return orig_call(self, x)
        if plan.router_logits is not None:
            logits = plan.router_logits(x)
        else:
            logits = self["gate"](x)
        folded = _topk_folds(plan, logits)
        if not folded:
            routing = softmax_topk_row(logits, self.top_k)
            if routing is None:
                routing = fused_router_topk(mx.softmax(logits, axis=-1, precise=True), self.top_k)
            inds, scores = routing
            if scores.dtype != x.dtype:
                return orig_call(self, x)
        try:
            if folded:
                y = routed_decode_logits(plan, x, logits, shared, shared_gate)
            else:
                y = routed_decode(plan, x, inds, scores, shared, shared_gate)
            if not _PROVEN:
                # Surface a kernel build failure while the call can still
                # fall back, once per process.
                mx.eval(y)
                _PROVEN = True
                logger.info("Qwen MoE fused routed-expert decode engaged")
        except Exception:
            _DISABLED = True
            logger.warning(
                "fused routed-expert decode failed; composed fallback",
                exc_info=True,
            )
            return orig_call(self, x)
        return y

    patched_call._omlx_routed_decode_original = orig_call
    cls.__call__ = patched_call
    cls._omlx_routed_decode = True
    _ensure_verify_window_patch(cls)
    logger.info("Qwen MoE fused routed-expert decode patch applied")
    return True
