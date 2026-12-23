# SPDX-License-Identifier: Apache-2.0
"""4-bit matmuls of 9 to 32 rows on GPUs without tensor units.

A first launch writes the rows as a table in the order the matmul lanes read them,
with the sum of every 32 inputs. The matmul then loads eight values at a time, reads
each weight once for all rows, and adds up in fp32. Projections of one input share
the table and one launch.
"""

from __future__ import annotations

import functools

import mlx.core as mx

from omlx.utils.hardware import get_apple_gpu_generation

from .launch import launches

MIN_ROWS = 9
MAX_ROWS = 32
BITS = 4
GROUP_SIZE = 64
_PARTS = 8
_TILES = 2
_NATIVE_BF16_GENERATION = 15

_LANES = """
    const uint lane = thread_index_in_simdgroup;
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 1) & 4) | ((lane & 1) << 1);
"""

_TABLE = """
    const int block = int(threadgroup_position_in_grid.x) * 8
        + int(simdgroup_index_in_threadgroup);
    if (block * 32 >= K) return;
    const int row = int(threadgroup_position_in_grid.y) * 8 + int(fn);
    const device T* from = x + block * 32 + (fm >> 1) * 8 + (fm & 1u) * 4;
    float4 pair[2] = {float4(0.0f), float4(0.0f)};
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i)
        if (row + i < x_shape[0])
            pair[i] = float4(*(const device vec<T, 4>*)(from + long(row + i) * K));
    vec<O, 8> values;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        // Metal: fast math narrows a plain product to fp16, which overflows.
        values[2 * j] = O(fma(pair[0][j], 1.0f / GAIN, 0.0f));
        values[2 * j + 1] = O(fma(pair[1][j], 1.0f / GAIN, 0.0f));
    }
    const long at = long(row / 8) * (K / 32) + block;
    ((device vec<O, 8>*)table)[at * 32 + fm * 4 + (fn >> 1)] = values;
    float2 sum = float2(dot(pair[0], float4(1.0f)), dot(pair[1], float4(1.0f)));
    sum += simd_shuffle_xor(sum, ushort(2));
    sum += simd_shuffle_xor(sum, ushort(4));
    sum += simd_shuffle_xor(sum, ushort(16));
    if (fm == 0) ((device float2*)sums)[at * 4 + (fn >> 1)] = sum;
"""

_PRODUCT = """
    #define EACH(i, n) _Pragma("clang loop unroll(full)") for (int i = 0; i < n; ++i)
    typedef simdgroup_matrix<O, 8, 8> Operand;
    typedef simdgroup_matrix<float, 8, 8> Total;
    constexpr int GROUPS = K / 64;
    constexpr int PER = GROUPS / PARTS;
    constexpr uint CODE = HALF ? 0x58005800u : 0x43004300u;
    const int sg = int(simdgroup_index_in_threadgroup);
    int tile = int(threadgroup_position_in_grid.y);
    const device uint* w;
    const device T* scales;
    const device T* biases;
    device T* y;
    int columns;
    SELECT
    const int column = tile * 8 * TILES;
    const device vec<O, 8>* values = (const device vec<O, 8>*)table + fm * 4 + (fn >> 1);
    const device float2* rowsums = (const device float2*)sums + (fn >> 1);
    float2 out[TILES][TALL];
    EACH(c, TILES) EACH(r, TALL) out[c][r] = float2(0.0f);
    for (int g = sg * PER; g < (sg + 1) * PER; ++g) {
        Total total[TILES][TALL];
        float2 sum[TALL];
        EACH(r, TALL) sum[r] = float2(0.0f);
        EACH(c, TILES) EACH(r, TALL) total[c][r] = Total(0.0f);
        EACH(half_group, 2) {
            const int block = g * 2 + half_group;
            vec<O, 8> x[TALL];
            uint codes[TILES];
            EACH(r, TALL) {
                x[r] = values[(r * (K / 32) + block) * 32];
                sum[r] += rowsums[(r * (K / 32) + block) * 4];
            }
            EACH(c, TILES)
                codes[c] = w[long(column + c * 8 + int(fm)) * (K / 8) + block * 4 + (fn >> 1)];
            EACH(j, 4) {
                Operand right[TALL];
                EACH(r, TALL) {
                    right[r].thread_elements()[0] = x[r][2 * j];
                    right[r].thread_elements()[1] = x[r][2 * j + 1];
                }
                EACH(c, TILES) {
                    const uint pair =
                        (((codes[c] >> (4 * j)) & 0x000F000Fu) << (HALF ? 3 : 0)) | CODE;
                    Operand left;
                    left.thread_elements()[0] = as_type<O>(ushort(pair));
                    left.thread_elements()[1] = as_type<O>(ushort(pair >> 16));
                    EACH(r, TALL)
                        simdgroup_multiply_accumulate(total[c][r], left, right[r], total[c][r]);
                }
            }
        }
        EACH(c, TILES) {
            const long at = long(column + c * 8 + int(fm)) * GROUPS + g;
            const float scale = float(scales[at]);
            const float offset = float(biases[at]) - 128.0f * scale;
            EACH(r, TALL) {
                const float2 part =
                    float2(total[c][r].thread_elements()[0], total[c][r].thread_elements()[1]);
                out[c][r] += scale * GAIN * part + offset * sum[r];
            }
        }
    }
    threadgroup float2 parts[PARTS * TILES * TALL * 32];
    EACH(c, TILES) EACH(r, TALL)
        parts[((c * TALL + r) * PARTS + sg) * 32 + int(lane)] = out[c][r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg; i < TILES * TALL; i += PARTS) {
        float2 value = float2(0.0f);
        EACH(p, PARTS) value += parts[(i * PARTS + p) * 32 + int(lane)];
        const int row = (i % TALL) * 8 + int(fn);
        const int at = column + (i / TALL) * 8 + int(fm);
        y[long(row) * columns + at] = T(value.x);
        y[long(row + 1) * columns + at] = T(value.y);
    }
    #undef EACH
"""


@functools.cache
def _operand(dtype) -> tuple:
    emulated = get_apple_gpu_generation() < _NATIVE_BF16_GENERATION
    if dtype == mx.bfloat16 and emulated:
        return mx.float16, 16
    return dtype, 1


@functools.cache
def _table_kernel():
    return mx.fast.metal_kernel(
        name="omlx_row_table",
        input_names=["x"],
        output_names=["table", "sums"],
        source=_LANES + _TABLE,
    )


@functools.cache
def _product_kernel(columns: tuple):
    select = []
    for i, count in enumerate(columns):
        tiles = count // (8 * _TILES)
        select.append(
            f"if (tile < {tiles}) {{ w = w{i}; scales = s{i}; biases = b{i};"
            f" y = y{i}; columns = {count}; }} else"
        )
        select.append(f"{{ tile -= {tiles};")
    source = " ".join(select) + " }" * len(columns)
    return mx.fast.metal_kernel(
        name="omlx_row_table_qmm_" + "_".join(map(str, columns)),
        input_names=["table", "sums"]
        + [f"{name}{i}" for i in range(len(columns)) for name in "wsb"],
        output_names=[f"y{i}" for i in range(len(columns))],
        source=_LANES + _PRODUCT.replace("SELECT", source),
    )


def eligible(linears, rows: int, dtype) -> bool:
    width = linears[0].weight.shape[-1] * 32 // BITS
    return (
        MIN_ROWS <= rows <= MAX_ROWS
        and dtype in (mx.bfloat16, mx.float16)
        and width % (GROUP_SIZE * _PARTS) == 0
        and all(
            linear.bits == BITS
            and linear.group_size == GROUP_SIZE
            and getattr(linear, "mode", "affine") == "affine"
            and "bias" not in linear
            and linear.weight.shape[-1] * 32 // BITS == width
            and linear.scales.shape[0] % (8 * _TILES) == 0
            and linear.scales.dtype == linear.biases.dtype == dtype
            for linear in linears
        )
    )


def runs(linears, dtype) -> bool:
    """Whether this GPU launches ``linears`` for 16 rows and for ``MAX_ROWS``, which
    take the most registers."""
    width = linears[0].weight.shape[-1] * 32 // BITS
    columns = tuple(linear.scales.shape[0] for linear in linears)
    rows = mx.zeros((MAX_ROWS, width), dtype=dtype)
    key = ("row_table", columns, width, dtype)
    return launches(key, lambda: [multiply(rows[:n], linears) for n in (16, MAX_ROWS)])


def multiply(x: mx.array, linears) -> list:
    """The ``(rows, K)`` input ``x`` through every linear, in two launches."""
    rows, width = x.shape
    operand, gain = _operand(x.dtype)
    tall = (rows + 7) // 8
    blocks = width // 32
    shared = [("T", x.dtype), ("O", operand), ("K", width), ("GAIN", gain)]
    table = _table_kernel()(
        inputs=[x],
        template=shared,
        grid=(-(-blocks // 8) * 256, tall, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(tall, blocks, 256), (tall, blocks, 8)],
        output_dtypes=[operand, mx.float32],
    )
    columns = tuple(linear.scales.shape[0] for linear in linears)
    weights = [
        array
        for linear in linears
        for array in (linear.weight, linear.scales, linear.biases)
    ]
    outs = _product_kernel(columns)(
        inputs=[*table, *weights],
        template=shared
        + [("TALL", tall), ("PARTS", _PARTS), ("TILES", _TILES)]
        + [("HALF", operand == mx.float16)],
        grid=(32 * _PARTS, sum(columns) // (8 * _TILES), 1),
        threadgroup=(32 * _PARTS, 1, 1),
        output_shapes=[(8 * tall, count) for count in columns],
        output_dtypes=[x.dtype] * len(columns),
    )
    return [out[:rows] for out in outs] if rows % 8 else outs
