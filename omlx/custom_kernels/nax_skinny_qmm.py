# SPDX-License-Identifier: Apache-2.0
"""Skinny tensor-unit (NAX) matmul for verify-width rows against affine weights.

``y[M, N] = x[M, K] @ dequant(W[N, K])^T`` for M up to 48, group size 64 or 128, on M5 GPUs.
A threadgroup owns 32 output columns and all rows, so each weight is read and
dequantized once per call. Its S simdgroups split K by quant group and reduce in
threadgroup memory; each issues 16x32x16 ``matmul2d`` ops with x on the left and the
dequantized weight rows as the transposed right operand.

Three weight layouts:

- Interleaved 4-bit group 128: each lane reads two output columns eight
  rows apart in a single vector. The K fragments stay in MLX order.

- MLX's (``packed=False``): 4-, 5-, 6- and 8-bit rows, 8 codes in ``bits`` bytes.
- ``qwen35_packed_linear``'s tile layout (``packed=True``, 4-bit): codes
  [tile][group][column][32 B], scales/biases [tile][group / 4][column][4].

For group 64, K is permuted (identically for x and w) so a lane's 16 codes of a
weight row are one contiguous ``2 * bits``-byte load. Dequantization matches stock MLX:
fp32 ``scale * q + bias``, rounded once to the activation dtype; float32 accumulation.
Group 128 follows the contiguous K partitions and 16-column steps of MLX NAX qmm.

A few output columns make few such threadgroups. ``row_frags`` then tiles the rows too, and
``parts`` splits K further, so the launch still fills the GPU.
"""

from __future__ import annotations

import functools
import logging

import mlx.core as mx

from ..utils.hardware import get_gpu_core_count
from .nax_tiles import NAX_TILE_HEADER

logger = logging.getLogger(__name__)

_SOURCE = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const int M = x_shape[0];
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    int tile = int(threadgroup_position_in_grid.x);
    const int m0 = int(threadgroup_position_in_grid.y) * 16 * RF;

    const device T* xrow[RF][2];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            xrow[t][i] = x + ulong(min(m0 + 16 * t + fm + 8 * i, M - 1)) * K;
        }
    }

    Frag::dtype_frag_t<float> acc[RF][2];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        acc[t][0] = Frag::dtype_frag_t<float>(0);
        acc[t][1] = Frag::dtype_frag_t<float>(0);
    }

    auto walk = [&](auto bits, auto spans, const device uchar* w, const device T* sc, const device T* bi) {
        constexpr int BITS = decltype(bits)::value;
        constexpr int SPANS = decltype(spans)::value;   // 64-code steps per quant group
        constexpr bool ORDERED = SPANS == 2;
        // qmv_nax visits 128-column groups cyclically across eight simdgroups.
        constexpr bool SHORT = PACKED && ORDERED && RF == 1;
        constexpr int STEPS = SHORT ? 8 : 4;
        constexpr int WORDS = ORDERED ? STEPS : (2 * BITS + 3) / 4;
        constexpr uint MASK = (1u << BITS) - 1u;
        // The lane's weight rows: columns 32 tile + 16 f + fm + 8 i.
        const device uchar* wrow[2][2];
        const device T* srow[2][2];
        const device T* brow[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int n = tile * 32 + 16 * f + fm + 8 * i;
                if (PACKED && !ORDERED) {
                    const ulong at = ulong(n / TILE_N) * GROUPS * TILE_N;
                    const int col = n % TILE_N;
                    wrow[f][i] = w + (at + col) * 32 + 8 * q4;
                    srow[f][i] = sc + at + col * 4;
                    brow[f][i] = bi + at + col * 4;
                } else {
                    wrow[f][i] = w + ulong(n) * (K / 8 * BITS) + (ORDERED ? 0 : 2 * BITS * q4);
                    srow[f][i] = sc + ulong(n) * (GROUPS / SPANS);
                    brow[f][i] = bi + ulong(n) * (GROUPS / SPANS);
                }
            }
        }
        const int first = SHORT ? sg * 2 : ORDERED ? sg * (GROUPS / S) : sg;
        const int end = ORDERED && !SHORT ? first + GROUPS / S : GROUPS;
        for (int g = first; g < end; g += (SHORT ? S * 2 : ORDERED ? 1 : S)) {
            using Word = metal::conditional_t<PACKED && ORDERED, ushort, uint>;
            Word wv[2][2][WORDS];
            float s[2][2];
            float b[2][2];
            if (PACKED && ORDERED) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    const device uint4* pairs = (const device uint4*)w;
                    const ulong pos = (ulong(tile) * GROUPS + g) * 16 + f * 8 + fm;
                    const device uint* row = (const device uint*)(pairs + pos * 4);
                    if (SHORT) row += (q4 / 2) * 256 + 2 * (q4 % 2);
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        OMLX_NAX_UNROLL
                        for (int j = 0; j < STEPS; ++j) {
                            const uint pair = SHORT ? row[(j % 4) * 4 + j / 4] : pairs[pos * 4 + q4][j];
                            wv[f][i][j] = ushort(pair >> (16 * i));
                        }
                        const int at = (tile * (GROUPS / 2) + g / 2) * 16 + f * 8 + fm;
                        s[f][i] = float(((const device vec<T, 2>*)sc)[at][i]);
                        b[f][i] = float(((const device vec<T, 2>*)bi)[at][i]);
                    }
                }
            } else {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const device uchar* p = wrow[f][i] + (PACKED ? g * TILE_N * 32 : g * 8 * BITS);
                        if (ORDERED) {
                            OMLX_NAX_UNROLL
                            for (int j = 0; j < 4; ++j) {
                                const int bit = (16 * j + fn) * BITS;
                                const device uchar* col = p + bit / 8;
                                uint v;
                                if (BITS == 4) v = *(const device ushort*)col;
                                else if (BITS == 8) v = *(const device uint*)col;
                                else v = (uint(col[0]) | (uint(col[1]) << 8) | (uint(col[2]) << 16)) >> (bit & 7);
                                wv[f][i][j] = v;
                            }
                        } else if (BITS == 4) {
                            const uint2 v = *(const device uint2*)p;
                            wv[f][i][0] = v.x;
                            wv[f][i][1] = v.y;
                        } else if (BITS == 8) {
                            const uint4 v = *(const device uint4*)p;
                            wv[f][i][0] = v.x;
                            wv[f][i][1] = v.y;
                            wv[f][i][2] = v.z;
                            wv[f][i][3] = v.w;
                        } else if (BITS == 6) {
                            OMLX_NAX_UNROLL
                            for (int h = 0; h < WORDS; ++h) wv[f][i][h] = ((const device uint*)p)[h];
                        } else {
                            // 5-bit: 10 bytes at an even offset.
                            const device ushort* hp = (const device ushort*)p;
                            OMLX_NAX_UNROLL
                            for (int h = 0; h < WORDS; ++h) {
                                const uint lo = hp[2 * h];
                                const uint hi = (2 * h + 1 < BITS) ? uint(hp[2 * h + 1]) : 0u;
                                wv[f][i][h] = lo | (hi << 16);
                            }
                        }
                        const int at = PACKED ? (g >> 2) * TILE_N * 4 + (g & 3) : g / SPANS;
                        s[f][i] = float(srow[f][i][at]);
                        b[f][i] = float(brow[f][i][at]);
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int j = 0; j < STEPS; ++j) {
                Frag::dtype_frag_t<T> A[RF];
                OMLX_NAX_UNROLL
                for (int t = 0; t < RF; ++t) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const int col = SHORT ? 32 * q4 + 4 * j : ORDERED ? fn + 16 * j : 16 * q4 + 4 * j;
                        const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[t][i] + 64 * g + col);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            A[t][4 * i + c] = xv[c];
                        }
                    }
                }
                Frag::dtype_frag_t<T> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const int bit = ORDERED ? 32 * j + BITS * c : BITS * (4 * j + c);
                            const int word = bit >> 5;
                            const int sh = bit & 31;
                            uint v = wv[f][i][word] >> sh;
                            if (sh + BITS > 32) {
                                v |= wv[f][i][word + 1] << (32 - sh);
                            }
                            const float q = PACKED && ORDERED ? float(ushort(v & MASK)) : float(v & MASK);
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                OMLX_NAX_UNROLL
                for (int t = 0; t < RF; ++t) {
                    Frag::mma(
                        acc[t][0], acc[t][1], A[t], metal::false_type{},
                        B[0], B[1], metal::true_type{});
                }
            }
        }
    };
    device T* y = y0;
    int N = 0;
    SELECT

    // Sum the S partials one 16-row fragment at a time and store from simdgroup 0.
    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    OMLX_NAX_UNROLL
    for (int t = 0; t < RF; ++t) {
        if (S > 1) {
            if (sg > 0) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[t][f][e];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (int o = 0; o < S - 1; ++o) {
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int e = 0; e < 8; ++e) {
                            acc[t][f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg == 0) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int r = m0 + 16 * t + fm + 8 * i;
                if (r < M) {
                    device T* yp = y + ulong(r) * N + tile * 32 + fn;
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f) {
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const T v = static_cast<T>(acc[t][f][4 * i + c]);
                            yp[16 * f + c] = FINISH;
                        }
                    }
                }
            }
        }
    }
"""

BITS = (4, 5, 6, 8)
MIN_ROWS = 9
MAX_ROWS = 48

_SIMDGROUPS_PER_CORE = 16
_WIDE_N = 65536
_PROMPT_FRAGS = 2


@functools.cache
def _kernel(shapes: tuple, name: str = "omlx_nax_skinny_qmm", finish: str = "v"):
    select = ""
    for i, (columns, bits, group) in enumerate(shapes):
        tiles = columns // 32
        select += (
            f"if (tile < {tiles}) {{ y = y{i}; N = {columns};"
            f" walk(Int<{bits}>{{}}, Int<{group // 64}>{{}}, (const device uchar*)w{i}, sc{i},"
            f" bi{i}); }}"
            f" else {{ tile -= {tiles}; "
        )
    count = range(len(shapes))
    return mx.fast.metal_kernel(
        name="_".join(
            [name, *(f"{columns}q{bits}g{group}" for columns, bits, group in shapes)]
        ),
        input_names=["x"] + [f"{kind}{i}" for i in count for kind in ("w", "sc", "bi")],
        output_names=[f"y{i}" for i in count],
        header=NAX_TILE_HEADER,
        source=_SOURCE.replace("FINISH", finish).replace(
            "SELECT", select + "}" * len(shapes)
        ),
    )


# Core count assumed when it cannot be read (M5 Max). It changes speed, not results.
FALLBACK_GPU_CORES = 32


@functools.cache
def gpu_cores() -> int:
    cores = get_gpu_core_count()
    if cores:
        return cores
    logger.warning(
        "GPU core count unavailable; sizing the skinny kernel's K split for %d cores",
        FALLBACK_GPU_CORES,
    )
    return FALLBACK_GPU_CORES


@functools.cache
def split(N: int) -> int:
    """Simdgroups splitting K. A core holds a fixed number of simdgroups, so a launch runs
    in waves of whole threadgroups. This is the split that leaves the fewest places empty,
    the last wave included. Eight pay only where one wave holds the launch, and
    vocabulary-size outputs take at least 4.
    """
    tiles = N // 32
    places = _SIMDGROUPS_PER_CORE * gpu_cores()

    def idle(s: int) -> float:
        waves = -(-tiles // (_SIMDGROUPS_PER_CORE // s * gpu_cores()))
        return waves * places / (tiles * s)

    if N >= _WIDE_N:
        return 4
    return min((2, 3, 4, 5) if tiles * 8 > places else (2, 3, 4, 5, 8), key=idle)


def reads(linear, dtype, group_size=64) -> bool:
    """Whether the kernel takes this ``nn.QuantizedLinear`` for rows of ``dtype``."""
    columns, groups = linear.scales.shape
    return (
        linear.mode == "affine"
        and "bias" not in linear
        and linear.bits in BITS
        and linear.group_size == group_size
        and columns % 32 == 0
        and groups * group_size * linear.bits == 32 * linear.weight.shape[1]
        and linear.scales.dtype == linear.biases.dtype == dtype
    )


@functools.cache
def ordered_parts(K: int, N: int, rows: int = 32) -> int:
    """Match MLX qmm_nax_k_partitions for the full launch. A different split
    rounds the partial sums differently before the output cast.
    """
    cores = get_gpu_core_count()
    budget = min(256, 6 * cores * max(K, 2048) // 2048) if cores else 256
    tiles = N // 64 * -(-rows // 64)
    for parts in (4, 2):
        if tiles * parts <= budget and K % (128 * parts) == 0 and K >= 256 * parts:
            return parts
    return 1


def skinny_qmm(
    x2: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    K: int,
    N: int,
    *,
    bits: int,
    packed: bool = False,
    tile_n: int = 128,
    parts: int | None = None,
    row_frags: int | None = None,
    finish: tuple[str, str] = (),
) -> mx.array:
    """``x2`` (M, K) times affine weights (N, K) -> (M, N) in x2's dtype.

    ``finish`` names a kernel that stores its Metal expression of the output ``v``.
    """
    layout = [("PACKED", int(packed)), ("TILE_N", tile_n)]
    group = 64 if packed else K // scales.shape[1]
    shapes = ((N, bits, group),)
    if group == 128:
        parts = ordered_parts(K, N)
    return _launch(
        x2, [w, scales, biases], K, shapes, layout, parts, row_frags, finish
    )[0]


def underfills_gpu(linears, rows: int) -> bool:
    """Whether one launch of ``linears`` ends in one wave of at least four K splits.

    Stock MLX leaves cores idle there.
    """
    tiles = sum(one.scales.shape[0] for one in linears) // 32
    return tiles * -(-rows // (16 * _PROMPT_FRAGS)) <= 4 * gpu_cores()


def multiply(x2: mx.array, linears) -> list[mx.array]:
    """``x2`` (M, K) through every compatible projection of ``linears`` in one launch."""
    rows, width = x2.shape
    frags = _PROMPT_FRAGS if rows > MAX_ROWS else -(-rows // 16)
    weights = [a for one in linears for a in (one.weight, one.scales, one.biases)]
    shapes = tuple(
        (int(one.scales.shape[0]), int(one.bits), int(one.group_size))
        for one in linears
    )
    columns = sum(n for n, *_ in shapes) * -(-rows // (16 * frags))
    layout = [("PACKED", 0), ("TILE_N", 128)]
    parts = ordered_parts(width, shapes[0][0]) if shapes[0][2] == 128 else max(4, split(columns))
    return _launch(x2, weights, width, shapes, layout, parts, frags)


def _launch(x2, weights, K, shapes, layout, parts, row_frags, finish=()):
    M = int(x2.shape[0])
    N = sum(columns for columns, *_ in shapes)
    s = parts or split(N)
    frags = row_frags or -(-M // 16)
    return _kernel(shapes, *finish)(
        inputs=[mx.contiguous(x2), *weights],
        template=[("T", x2.dtype), ("K", K), *layout, ("RF", frags), ("S", s)],
        grid=(32 * s * (N // 32), -(-M // (16 * frags)), 1),
        threadgroup=(32 * s, 1, 1),
        output_shapes=[(M, columns) for columns, *_ in shapes],
        output_dtypes=[x2.dtype] * len(shapes),
    )


_REORDER = """

    const uint idx = thread_position_in_grid.x;
    const uint g = idx % G;
    const uint r = idx / G;
    const uint n = (r / 8) * 16 + r % 8;
    const uint row = n * G + g;
    const uint tile = ((r / 16) * G + g) * 16 + r % 16;
    if (REVERSE) {
        const device uint4 *src = (const device uint4 *)x + tile * 4;
        device ushort *dst = (device ushort *)y + row * 16;
        ushort a[16], b[16];
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            uint4 v = src[q];
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                a[4 * j + q] = ushort(v[j]);
                b[4 * j + q] = ushort(v[j] >> 16);
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 16; ++i) {
            dst[i] = a[i];
            dst[8 * G * 16 + i] = b[i];
        }
    } else {
        const device ushort *src = (const device ushort *)x + row * 16;
        device uint4 *dst = (device uint4 *)y + tile * 4;
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            uint4 v;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                v[j] = uint(src[4 * j + q]) | (uint(src[8 * G * 16 + 4 * j + q]) << 16);
            }
            dst[q] = v;
        }
    }
"""


@functools.cache
def _reorder_kernel():
    return mx.fast.metal_kernel(
        name="omlx_reorder_q4",
        input_names=["x"],
        output_names=["y"],
        source=_REORDER,
    )


def _reorder(weight, reverse):
    n, words = weight.shape
    return _reorder_kernel()(
        inputs=[weight],
        template=[("G", words // 8), ("REVERSE", reverse)],
        grid=(n * words // 16, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[weight.shape],
        output_dtypes=[weight.dtype],
    )[0]


def interleave_q4(weight, scales, biases):
    """Pair output columns eight apart in each 32-column tile."""
    n, words = weight.shape
    tiled = _reorder(weight, False).reshape(n // 32, words // 8, 16, 4, 4)

    def metadata(a):
        return mx.contiguous(a.reshape(n // 32, 2, 2, 8, -1).transpose(0, 4, 1, 3, 2))

    return tiled, metadata(scales), metadata(biases)


def restore_q4(weight, scales, biases):
    """Recover the original quantized buffers without dequantizing."""
    n = weight.shape[0] * 32

    def metadata(a):
        return mx.contiguous(a.transpose(0, 2, 4, 3, 1)).reshape(n, -1)

    return _reorder(weight.reshape(n, -1), True), metadata(scales), metadata(biases)


# MLX uses 16 consecutive inputs per lane for qmv_fast and eight lanes per
# output for qmv_wide. The different summation orders affect greedy ties.
_TINY = """

    const int lane = thread_index_in_simdgroup;
    constexpr int LANES = M == 1 ? 32 : 8;
    const int l = lane % LANES;
    const int r = thread_position_in_grid.x / LANES;
    const int tile = r / 16;
    const int f = (r / 8) % 2;
    const int n = tile * 32 + f * 16 + r % 8;
    float out[M][2] = {};
    for (int base = l * (M == 1 ? 16 : 128); base < K; base += M == 1 ? 512 : 1024) {
        int group = (tile * (K / 128) + base / 128) * 32 + 2 * (r % 16);
        float scale[2], bias[2];
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; i++) {
            scale[i] = float(s[group + i]);
            bias[i] = float(b[group + i]);
        }
        if (M == 1) {
            const int off =
                ((tile * (K / 64) + base / 64) * 16 + r % 16) * 16 + (base / 16) % 4;
            float sum = 0, a[2] = {};
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                uint codes = w[off + 4 * j];
                const float4 v = float4(*(const device vec<T, 4> *)(x + base + 4 * j));
                sum += v[0] + v[1] + v[2] + v[3];
#pragma clang loop unroll(full)
                for (int i = 0; i < 2; i++) {
                    uint u = codes >> (i * 16);
                    a[i] += v[0] * (u & 15u) + v[1] / 16.f * (u & 240u) +
                            v[2] / 256.f * (u & 3840u) + v[3] / 4096.f * (u & 61440u);
                }
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 2; i++)
                out[0][i] += scale[i] * a[i] + sum * bias[i];
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; j++) {
                const int off = ((tile * (K / 64) + base / 64 + j / 8) * 16 + r % 16) * 16 +
                                (j / 2) % 4 + (j % 2) * 8;
                uint lo = w[off], hi = w[off + 4];
#pragma clang loop unroll(full)
                for (int i = 0; i < 2; i++) {
                    const uint u = ((lo >> (i * 16)) & 65535u) | ((hi >> (i * 16)) << 16);
#pragma clang loop unroll(full)
                    for (int t = 0; t < M; t++) {
                        float partial = 0;
#pragma clang loop unroll(full)
                        for (int c = 0; c < 8; c++)
                            partial += float(x[t * K + base + 8 * j + c]) *
                                       (scale[i] * float((u >> (4 * c)) & 15u) + bias[i]);
                        out[t][i] += partial;
                    }
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < M; t++) {
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; i++) {
            float v = out[t][i];
            if (M == 1)
                v = simd_sum(v);
            else {
                v += simd_shuffle_down(v, 4);
                v += simd_shuffle_down(v, 2);
                v += simd_shuffle_down(v, 1);
            }
            if (l == 0)
                y[t * N + n + i * 8] = T(v);
        }
    }
"""


@functools.cache
def _tiny_kernel():
    return mx.fast.metal_kernel(
        name="omlx_interleaved_qmv",
        input_names=["x", "w", "s", "b"],
        output_names=["y"],
        source=_TINY,
    )


def interleaved_qmm(x, weights):
    """Multiply one, two or at least six rows against interleaved 4-bit affine group-128 weights."""
    width = x.shape[-1]
    columns = weights[0].shape[0] * 32
    rows = x.shape[0]
    if rows <= 2:
        return _tiny_kernel()(
            inputs=[x, *weights],
            template=[("T", x.dtype), ("K", width), ("N", columns), ("M", rows)],
            grid=(columns * (16 if rows == 1 else 4), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, columns)],
            output_dtypes=[x.dtype],
        )[0]
    return _launch(
        x,
        weights,
        width,
        ((columns, 4, 128),),
        [("PACKED", 1), ("TILE_N", 32)],
        8 if rows <= 16 else ordered_parts(width, columns, rows),
        1 if rows <= 16 else 2,
    )[0]
