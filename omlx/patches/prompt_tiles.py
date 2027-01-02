# SPDX-License-Identifier: Apache-2.0
"""Quantized products of a long prompt with their operands in registers.

For routed experts the stock sorted products cut the rows into tiles of 32
whatever their experts and run a tile once for each expert in it, on copies of
the rows. Here a tile holds up to 32 rows of one expert, read in place, and only
as many 8-row fragments are multiplied as they fill. Q6 keeps a 32 by 32
product in registers, pairing gate and up columns for the activation. The
4-bit and 8-bit products also serve narrow dense layers.
"""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

from omlx.custom_kernels import matrix_rows_qmm
from omlx.custom_kernels.fragments import HEADER, LANE, operand
from omlx.utils.hardware import get_apple_gpu_generation

from .m5_gather_qmm import _swiglu_limit
from .m5_gather_qmm_nax import _get_kernel
from .qwen35_moe_grouped_rows import M1_GENERATION

_TILE_ROWS = 32
_COLUMNS = 16
_SIMDGROUPS = 4
_SCAN_THREADS = 256
_MAX_EXPERTS = 512
_NARROW = 256

_SOURCE = (
    LANE
    + """
    constexpr int TILES = 4, BLOCKS = 2, WORDS = BITS / 4;
    const int index = threadgroup_position_in_grid.y;
    if (index >= int(tile_count[0])) return;
    const device uint* tile = tiles + 4 * index;
    const int first = tile[0], count = tile[2], filled = (count + 7) / 8;
    const size_t expert = tile[1];
    const int part = threadgroup_position_in_grid.x * SIMDGROUPS + simdgroup_index_in_threadgroup;
    const int column = part * 8 * (GATED ? 1 : BLOCKS);
    const device ushort* rows[TILES];
    UNROLL for (int i = 0; i < TILES; i++) {
        const int at = first + min(8 * i + r, count - 1);
        rows[i] = (const device ushort*)x + (size_t)(GATED ? int(row_map[at]) : at) * K + 16 * c;
    }
    const device uint* codes[BLOCKS][2];
    const device T* scale[BLOCKS][2];
    const device T* bias[BLOCKS][2];
    UNROLL for (int j = 0; j < BLOCKS; j++) UNROLL for (int e = 0; e < 2; e++) {
        const size_t n = expert * N + column + 2 * c + e + (GATED ? j * (N / 2) : 8 * j);
        codes[j][e] = weights + n * (K / 8 * WORDS) + r * WORDS;
        scale[j][e] = scales + n * (K / GS);
        bias[j][e] = biases + n * (K / GS);
    }
    float2 sums[TILES][BLOCKS] = {};
    const auto multiply = [&](auto filled_tiles) {
        constexpr int FILLED = decltype(filled_tiles)::value;
        for (int k = 0; k < K; k += 64) {
            uint4 even[FILLED], odd[FILLED];
            uint2 packed[BLOCKS][WORDS];
            float2 s[BLOCKS], b[BLOCKS];
            UNROLL for (int i = 0; i < FILLED; i++) {
                even[i] = *(const device uint4*)(rows[i] + k);
                odd[i] = *(const device uint4*)(rows[i] + k + 8);
            }
            UNROLL for (int j = 0; j < BLOCKS; j++) UNROLL for (int e = 0; e < 2; e++) {
                UNROLL for (int h = 0; h < WORDS; h++) packed[j][h][e] = codes[j][e][k / 8 * WORDS + h];
                s[j][e] = float(scale[j][e][k / GS]);
                b[j][e] = float(bias[j][e][k / GS]);
            }
            UNROLL for (int f = 0; f < 8; f++) {
                vec<W, 2> right[BLOCKS];
                UNROLL for (int j = 0; j < BLOCKS; j++) {
                    const uint2 q = packed[j][f * WORDS / 8] >> (BITS * f % 32) & ((1u << BITS) - 1);
                    right[j] = vec<W, 2>(fma(float2(q), s[j], b[j]));
                }
                UNROLL for (int i = 0; i < FILLED; i++) {
                    const vec<W, 2> u = ranged<T, W>(even[i][f / 2]), v = ranged<T, W>(odd[i][f / 2]);
                    const vec<W, 2> left(u[f % 2], v[f % 2]);
                    UNROLL for (int j = 0; j < BLOCKS; j++) mma<W, W>(sums[i][j], left, right[j]);
                }
            }
        }
    };
    if (filled == 1) multiply(integral_constant<int, 1>());
    else if (filled == 2) multiply(integral_constant<int, 2>());
    else if (filled == 3) multiply(integral_constant<int, 3>());
    else multiply(integral_constant<int, 4>());
    UNROLL for (int i = 0; i < TILES; i++) {
        const int row = 8 * i + r;
        if (row >= count) continue;
        UNROLL for (int j = 0; j < BLOCKS; j++) sums[i][j] *= RANGE<T, W>;
        device T* out = y + (size_t)(first + row) * (GATED ? N / 2 : N) + column + 2 * c;
        if (GATED) {
            const float2 value = sums[i][0] / (1.0f + exp(-sums[i][0])) * sums[i][1];
            out[0] = T(value.x);
            out[1] = T(value.y);
        } else UNROLL for (int j = 0; j < BLOCKS; j++) {
            out[8 * j] = T(sums[i][j].x);
            out[8 * j + 1] = T(sums[i][j].y);
        }
    }
"""
)


_Q6_SOURCE = LANE + r"""
    const uint tile_id = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
    if (tile_id >= tile_count[0]) return;
    const device uint* tile = tiles + 4 * tile_id;
    const uint start = tile[0], expert = tile[1], count = tile[2];
    const uint row = r, col = 2 * c;
    constexpr uint COLS = GATED ? 16 : 32;
    constexpr uint STRIDE = K / 4 * 3;
    const uint first = threadgroup_position_in_grid.y * COLS;
    const device uchar* data = (const device uchar*)weights;

    // W is on the left. Visit the same consecutive 8-wide K fragments as
    // MLX's sorted QMM, rounding dequantized weights to T before the MMA.
    const auto multiply = [&](auto filled) {
        constexpr int FRAGS = decltype(filled)::value;
        uint src[FRAGS][2];
        UNROLL for (uint i = 0; i < FRAGS; ++i) {
            UNROLL for (uint t = 0; t < 2; ++t) {
                const uint rid = start + min(i * 8 + col + t, count - 1);
                src[i][t] = (GATED ? row_map[rid] : rid) * K;
            }
        }
        uint out[4];
        UNROLL for (uint j = 0; j < 4; ++j) {
            const uint channel = GATED ? 8 * (j % 2) + (j / 2) * (N / 2) : 8 * j;
            out[j] = expert * N + first + row + channel;
        }
        simdgroup_float8x8 acc[4][FRAGS];
        UNROLL for (uint j = 0; j < 4; ++j) UNROLL for (uint i = 0; i < FRAGS; ++i) {
            acc[j][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint base = 0; base < K; base += 64) {
            float scale[4], bias[4];
            UNROLL for (uint j = 0; j < 4; ++j) {
                const uint offset = out[j] * (K / 64) + base / 64;
                scale[j] = float(scales[offset]);
                bias[j] = float(biases[offset]);
            }
            UNROLL for (uint s = 0; s < 64; s += 8) {
                const uint k = base + s;
                simdgroup_float8x8 w[4], a[FRAGS];
                UNROLL for (uint j = 0; j < 4; ++j) {
                    // Two adjacent 6-bit codes start at bit 0 or bit 4.
                    const uint offset = out[j] * STRIDE + k / 4 * 3 + col * 3 / 4;
                    const packed_uchar2 p = *(const device packed_uchar2*)(data + offset);
                    const uint q = (uint(p.x) | (uint(p.y) << 8)) >> ((col & 2) * 2);
                    w[j].thread_elements()[0] = float(T(float(q & 63u) * scale[j] + bias[j]));
                    w[j].thread_elements()[1] = float(T(float((q >> 6) & 63u) * scale[j] + bias[j]));
                }
                UNROLL for (uint i = 0; i < FRAGS; ++i) {
                    a[i].thread_elements()[0] = float(x[src[i][0] + k + row]);
                    a[i].thread_elements()[1] = float(x[src[i][1] + k + row]);
                }
                UNROLL for (uint j = 0; j < 4; ++j) UNROLL for (uint i = 0; i < FRAGS; ++i) {
                    simdgroup_multiply_accumulate(acc[j][i], w[j], a[i], acc[j][i]);
                }
            }
        }
        UNROLL for (uint i = 0; i < FRAGS; ++i) UNROLL for (uint t = 0; t < 2; ++t) {
            const uint rid = 8 * i + col + t;
            if (rid >= count) continue;
            device T* dst = y + (start + rid) * (GATED ? N / 2 : N) + first + row;
            UNROLL for (uint j = 0; j < COLS / 8; ++j) {
                const T g = T(acc[j][i].thread_elements()[t]);
                if constexpr (GATED) {
                    const T u = T(acc[j + 2][i].thread_elements()[t]);
                    auto p = 1 / (1 + metal::precise::exp(metal::abs(g)));
                    const T sig = g < 0 ? p : 1 - p;
                    const T silu = g * sig;
                    dst[j * 8] = silu * u;
                } else {
                    dst[j * 8] = g;
                }
            }
        }
    };
    if (count <= 8) multiply(integral_constant<int, 1>());
    else if (count <= 16) multiply(integral_constant<int, 2>());
    else if (count <= 24) multiply(integral_constant<int, 3>());
    else multiply(integral_constant<int, 4>());
"""


_INPUTS = [
    "x",
    "row_map",
    "tiles",
    "tile_count",
    "weights",
    "scales",
    "biases",
]
_multiply = mx.fast.metal_kernel(
    name="omlx_prompt_tiles",
    input_names=_INPUTS,
    output_names=["y"],
    header=HEADER,
    source=_SOURCE,
)
_q6_multiply = mx.fast.metal_kernel(
    name="omlx_prompt_tiles_q6",
    input_names=_INPUTS,
    output_names=["y"],
    header=HEADER,
    source=_Q6_SOURCE,
)


def _operands(weights, bits, group_size, dtype):
    if bits not in (4, 8) or group_size not in (64, 128) or weights[2] is None:
        return None
    if not weights[1].dtype == weights[2].dtype == dtype:
        return None
    width = weights[0].shape[2] * 32 // bits
    if width % 128 or weights[0].shape[1] % (2 * _COLUMNS * _SIMDGROUPS):
        return None
    return weights, bits, group_size, width


def _expert_operands(linear, dtype):
    if linear is None or "bias" in linear or "global_scale" in linear:
        return None
    if getattr(linear, "mode", None) != "affine":
        return None
    weights = tuple(linear.get(name) for name in ("weight", "scales", "biases"))
    bits = getattr(linear, "bits", None)
    group_size = getattr(linear, "group_size", None)
    if bits == 6:
        w, scales, biases = weights
        if (
            type(linear) is not QuantizedSwitchLinear
            or group_size != 64
            or w is None
            or w.ndim != 3
            or w.dtype != mx.uint32
            or w.shape[2] % 12
            or scales is None
            or biases is None
            or not scales.dtype == biases.dtype == dtype
            or not scales.shape == biases.shape == (*w.shape[:2], w.shape[2] // 12)
        ):
            return None
        return weights, 6, 64, w.shape[2] // 12 * 64
    return _operands(weights, bits, group_size, dtype)


def _product(x, row_map, tiles, count, operands, gated: bool, rows: int):
    weights, bits, group_size, width = operands
    outputs = weights[0].shape[1]
    columns = outputs // 2 if gated else outputs
    if bits == 6:
        groups = (tiles.shape[0] // 4 + 1) // 2
        return _q6_multiply(
            inputs=[x, row_map, tiles, count, *weights],
            template=[("T", x.dtype), ("K", width), ("N", outputs), ("GATED", gated)],
            grid=(groups * 64, columns // (16 if gated else 32), 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(rows, 1, columns)],
            output_dtypes=[x.dtype],
        )[0]
    return _multiply(
        inputs=[x, row_map, tiles, count, *weights],
        template=[
            ("T", x.dtype),
            ("W", operand(x.dtype)),
            ("BITS", bits),
            ("GS", group_size),
            ("K", width),
            ("N", outputs),
            ("GATED", gated),
            ("SIMDGROUPS", _SIMDGROUPS),
        ],
        grid=(32 * columns // (8 if gated else _COLUMNS), tiles.shape[0] // 4, 1),
        threadgroup=(32 * _SIMDGROUPS, 1, 1),
        output_shapes=[(rows, 1, columns)],
        output_dtypes=[x.dtype],
    )[0]


@cache
def _log_q6():
    logging.getLogger(__name__).info(
        "Q6 tiled expert prefill active (BF16, group size 64)"
    )


def _q6_eligible(x, row_map, indices, gate_up, down):
    return (
        x.dtype == mx.bfloat16
        and x.ndim == 3
        and x.shape[1:] == (1, 2560)
        and 0 < x.size < 2**32
        and row_map.ndim == 1
        and row_map.shape == indices.shape
        and row_map.dtype == indices.dtype == mx.uint32
        and row_map.size >= 4 * _MAX_EXPERTS
        and row_map.size * 2560 < 2**32
        and gate_up[1:] == (6, 64, 2560)
        and down[1:] == (6, 64, 640)
        and gate_up[0][0].shape[:2] == (512, 1280)
        and down[0][0].shape[:2] == (512, 2560)
        and get_apple_gpu_generation() == 15
        and mx.default_device() == mx.gpu
    )


def sorted_switch(switch_mlp, x, row_map, indices):
    """The sorted expert rows ``[M, 1, hidden]`` of a gate+up fused ``SwitchGLU``
    for the token rows ``x[row_map]``, or None where the stock kernels run."""
    gate_up = _expert_operands(switch_mlp.get("gate_up_proj"), x.dtype)
    down = _expert_operands(switch_mlp.get("down_proj"), x.dtype)
    if (
        gate_up is None
        or down is None
        or x.dtype not in (mx.bfloat16, mx.float16)
        or _swiglu_limit(switch_mlp.activation) is not None
        or gate_up[0][0].shape[0] > _MAX_EXPERTS
    ):
        return None
    if gate_up[1] == 6 or down[1] == 6:
        if type(switch_mlp.activation) is not SwiGLU or not _q6_eligible(
            x, row_map, indices, gate_up, down
        ):
            return None
    elif not (
        matrix_rows_qmm.runs_here() or get_apple_gpu_generation() == M1_GENERATION
    ):
        return None
    rows, experts = row_map.shape[0], gate_up[0][0].shape[0]
    most = rows // _TILE_ROWS + experts + 1
    scan = _get_kernel("scan")
    if scan is None:
        return None
    tiles, count = scan(
        inputs=[indices, mx.array([rows, experts, most], dtype=mx.int32)],
        template=[("BM", _TILE_ROWS), ("MAXE", _MAX_EXPERTS)],
        grid=(_SCAN_THREADS, 1, 1),
        threadgroup=(_SCAN_THREADS, 1, 1),
        output_shapes=[(4 * most,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    row_map = row_map.astype(mx.uint32)
    inner = _product(x, row_map, tiles, count, gate_up, True, rows)
    output = _product(inner, row_map, tiles, count, down, False, rows)
    if gate_up[1] == 6:
        _log_q6()
    return output


def narrow_product(x, weights, scales, biases, *, bits: int, group_size: int):
    """``mx.quantized_matmul`` with transposed weights that have at most 256
    inputs or outputs, or None where the stock kernel runs."""
    rows, width = x.size // x.shape[-1], x.shape[-1]
    if (
        min(width, weights.shape[0]) > _NARROW
        or not matrix_rows_qmm.runs_here()
        or x.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    expert = tuple(part[None] for part in (weights, scales, biases))
    operands = _operands(expert, bits, group_size, x.dtype)
    if operands is None:
        return None
    first = mx.arange(0, rows, _TILE_ROWS, dtype=mx.uint32)
    none = mx.zeros_like(first)
    tiles = mx.stack([first, none, mx.minimum(_TILE_ROWS, rows - first), none], axis=1)
    count = mx.array([first.size], dtype=mx.uint32)
    row_map = mx.zeros((1,), dtype=mx.uint32)
    out = _product(x, row_map, tiles.reshape(-1), count, operands, False, rows)
    return out.reshape(*x.shape[:-1], -1)
