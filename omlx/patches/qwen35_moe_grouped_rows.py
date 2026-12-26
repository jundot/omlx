# SPDX-License-Identifier: Apache-2.0
"""Routed experts of a few rows, each expert read once, on M2.

The rows of a verify step share experts: 24 rows with 8 experts each touch
about 50 different ones. The one-row kernels stream an expert once per row
that picked it, and the sorted prefill kernel multiplies whole 16-row tiles.
Here a first launch turns the routes into tiles, one expert and a place in the
list of its rows, and a simdgroup multiplies up to 8 rows of a tile by its
output columns in one pass over the weights. One or two rows take dot products
instead of an 8-row matrix. The shared expert runs as further tiles of the same
launches.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from omlx.custom_kernels import matrix_rows_qmm

from . import live_rows
from .qwen35_moe_router import TOPK_HEADER

_MIN_ROWS = 16
_ROUTE_WORDS = 4096
_TILE_ROWS = 8
_COLUMNS = 32
_TILE_THREADS = 256
_GATE_UP_SIMDGROUPS = 2
_DOWN_SIMDGROUPS = 2
_BITS = (4, 5, 6, 8)
_GROUP_SIZES = (64, 128)

_TILES_SOURCE = """
    const uint M = logits_shape[0];
    const uint WORDS = (M + 31) / 32;
    const uint lid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint picked[ROUTE_WORDS];
    threadgroup uint2 totals[THREADS / 32];
    for (uint i = lid; i < E * WORDS; i += THREADS) {
        atomic_store_explicit(&picked[i], 0u, memory_order_relaxed);
    }
    for (uint row = sg; row < M; row += THREADS / 32) {
        omlx_router_topk<T, E>::template write<TOPK>(
            logits + row * E, lane, routes + row * TOPK, scores + row * TOPK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = lid; i < M * TOPK; i += THREADS) {
        const uint row = i / TOPK;
        atomic_fetch_or_explicit(&picked[routes[i] * WORDS + row / 32], 1u << (row % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* members = tiles + 2 * tile_slots(M, TOPK, E);
    uint2 before = 0;
    for (uint base = 0; base < E; base += THREADS) {
        const uint e = base + lid;
        uint count = 0;
        for (uint w = 0; e < E && w < WORDS; ++w) {
            count += popcount(atomic_load_explicit(&picked[e * WORDS + w], memory_order_relaxed));
        }
        const uint2 here = uint2((count + ROWS - 1) / ROWS, count);
        const uint2 within = simd_prefix_exclusive_sum(here);
        const uint2 total = simd_sum(here);
        if (lane == 0) totals[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 at = before + within;
        for (uint s = 0; s < THREADS / 32; ++s) {
            at += s < sg ? totals[s] : uint2(0);
            before += totals[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < here.x; ++t) {
            tiles[2 * (at.x + t)] = e;
            tiles[2 * (at.x + t) + 1] = (at.y + ROWS * t) << 5 | min(uint(ROWS), count - ROWS * t);
        }
        for (uint w = 0; count != 0 && w < WORDS; ++w) {
            uint rest = atomic_load_explicit(&picked[e * WORDS + w], memory_order_relaxed);
            for (; rest != 0; rest &= rest - 1) members[at.y++] = 32 * w + ctz(rest);
        }
    }
    if (lid == 0) tile_count[0] = before.x;
"""

_TILE_HEADER = """
inline int tile_slots(int rows, int top_k, int experts) {
    return metal::min(rows * top_k, experts + rows * top_k / 8);
}
"""

_HEADER = matrix_rows_qmm.HEADER + _TILE_HEADER + """
using namespace metal;

using Wide = simdgroup_matrix<float, 8, 8>;
constant constexpr int TILE_ROWS = 8;
constant constexpr int BLOCKS = 4;

struct TileRows {
    const device uint* list;
    int count;
    TileRows(const device uint* tile, const device uint* members) {
        list = members + (tile[1] >> 5);
        count = int(tile[1] & 31);
    }
    int at(int n) const thread { return int(list[min(n, count - 1)]); }
};

template <int TOPK>
inline int route_slot(const device uint* routes, uint expert) {
    int slot = 0;
    for (; slot < TOPK - 1 && routes[slot] != expert; ++slot) {}
    return slot;
}

template <typename T, int K, int BITS, int GS>
struct Product {
    const device uint* codes[BLOCKS];
    const device T* scales[BLOCKS];
    const device T* biases[BLOCKS];
    Wide acc[BLOCKS];

    void weights(int f, const device uint* w, const device T* sc, const device T* bi, ulong n) thread {
        codes[f] = w + n * (K / 32 * BITS);
        scales[f] = sc + n * (K / GS);
        biases[f] = bi + n * (K / GS);
    }

    void run(MatrixLane at, const device T* x, thread const int (&rows)[2], int count, thread float (&sums)[BLOCKS][2]) thread {
        if (BITS % 4 == 0 && count == 1) {
            dots<1>(at, x, rows);
        } else if (BITS % 4 == 0 && count == 2) {
            dots<2>(at, x, rows);
        } else {
            matrix(at, x, rows);
        }
        OMLX_UNROLL
        for (int e = 0; e < 2 * BLOCKS; ++e) sums[e / 2][e % 2] = acc[e / 2].thread_elements()[e % 2];
    }

    // Invariant: a half holds 2^BITS + q exactly; the offset leaves with the input sum.
    template <int R>
    void dots(MatrixLane at, const device T* x, thread const int (&rows)[2]) thread {
        constexpr float OFFSET = float(1 << BITS);
        constexpr int WORDS = BITS / 4;
        const int first[2] = {simd_broadcast_first(rows[0]), simd_broadcast_first(rows[1])};
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) {
            float sums[8][R];
            OMLX_UNROLL
            for (int i = 0; i < 8 * R; ++i) sums[i / R][i % R] = 0.0f;
            for (int p = __metal_get_thread_index_in_simdgroup(ushort()); p < K / 8; p += 32) {
                float4 v[R][2];
                float total[R];
                OMLX_UNROLL
                for (int r = 0; r < R; ++r) {
                    const device vec<T, 4>* at_p = (const device vec<T, 4>*)(x + ulong(first[r]) * K + 8 * p);
                    v[r][0] = float4(at_p[0]);
                    v[r][1] = float4(at_p[1]);
                    total[r] = dot(v[r][0] + v[r][1], float4(1.0f));
                }
                OMLX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const device uint* w = codes[f] + c * (K / 32 * BITS) + p * WORDS;
                    const float s = float(scales[f][c * (K / GS) + p / (GS / 8)]);
                    const float b = float(biases[f][c * (K / GS) + p / (GS / 8)]);
                    float4 q[2];
                    if (BITS == 4) {
                        const half2 q0 = as_type<half2>((w[0] << 6 & 0x03C003C0u) | 0x4C004C00u);
                        const half2 q1 = as_type<half2>((w[0] << 2 & 0x03C003C0u) | 0x4C004C00u);
                        const half2 q2 = as_type<half2>((w[0] >> 2 & 0x03C003C0u) | 0x4C004C00u);
                        const half2 q3 = as_type<half2>((w[0] >> 6 & 0x03C003C0u) | 0x4C004C00u);
                        q[0] = float4(q0.x, q1.x, q2.x, q3.x);
                        q[1] = float4(q0.y, q1.y, q2.y, q3.y);
                    } else {
                        OMLX_UNROLL
                        for (int h = 0; h < 2; ++h) {
                            const uint u = w[h];
                            const half2 even = as_type<half2>((u << 2 & 0x03FC03FCu) | 0x5C005C00u);
                            const half2 odd = as_type<half2>((u >> 6 & 0x03FC03FCu) | 0x5C005C00u);
                            q[h] = float4(even.x, odd.x, even.y, odd.y);
                        }
                    }
                    OMLX_UNROLL
                    for (int r = 0; r < R; ++r) {
                        float t = 0;
                        OMLX_UNROLL
                        for (int j = 0; j < 8; ++j) t = fma(v[r][j / 4][j % 4], q[j / 4][j % 4], t);
                        sums[c][r] += s * t + (b - OFFSET * s) * total[r];
                    }
                }
            }
            OMLX_UNROLL
            for (int i = 0; i < 8 * R; ++i) {
                const float v = simd_sum(sums[i / R][i % R]);
                if (i / R == at.column) acc[f].thread_elements()[i % R] = v;
            }
        }
    }

    void matrix(MatrixLane at, const device T* x, thread const int (&rows)[2]) thread {
        const int from = at.column * (K / 32 * BITS) + at.row / 2 * BITS;
        const int group = at.column * (K / GS) + 16 * at.row / GS;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) acc[f] = Wide(0.0f);
        for (int k = 0; k < K; k += 128) {
            vec<T, 8> xs[2][2];
            WeightSpan<T, BITS> w[BLOCKS];
            OMLX_UNROLL
            for (int i = 0; i < 4; ++i) {
                xs[i / 2][i % 2] = ((const device vec<T, 8>*)(x + ulong(rows[i / 2]) * K + k + 16 * at.column))[i % 2];
            }
            OMLX_UNROLL
            for (int f = 0; f < BLOCKS; ++f) {
                w[f].read(codes[f] + from + k / 32 * BITS, scales[f] + group + k / GS, biases[f] + group + k / GS);
            }
            OMLX_UNROLL
            for (int j = 0; j < 16; ++j) {
                Wide X;
                X.thread_elements()[0] = float(xs[0][j / 8][j % 8]);
                X.thread_elements()[1] = float(xs[1][j / 8][j % 8]);
                OMLX_UNROLL
                for (int f = 0; f < BLOCKS; ++f) {
                    simdgroup_multiply_accumulate(acc[f], w[f].pair(j), X, acc[f]);
                }
            }
        }
    }
};
"""

_GATE_UP_SOURCE = """
    const int M = x_shape[0];
    const int SHARED = (M + TILE_ROWS - 1) / TILE_ROWS;
    constexpr int HALF = BLOCKS / 2;
    constexpr int PARTS = NI / (8 * HALF);
    const int GATES = (M + PARTS - 1) / PARTS;
    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= SHARED + GATES + int(tile_count[0])) return;
    const int part = int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup);
    if (tile >= SHARED && tile < SHARED + GATES) {
        const int row = (tile - SHARED) * PARTS + part;
        if (row >= M) return;
        const int lane = int(thread_index_in_simdgroup);
        const device uchar* q = (const device uchar*)g_w;
        float dot = 0;
        for (int k = 2 * lane; k < K; k += 64) {
            const float2 v(x[row * K + k], x[row * K + k + 1]);
            const float2 w = float(g_s[k / GATE_GS]) * float2(q[k], q[k + 1]) + float(g_b[k / GATE_GS]);
            dot += v.x * w.x + v.y * w.y;
        }
        dot = simd_sum(dot);
        if (lane == 0) gate[row] = 1.0f / (1.0f + metal::precise::exp(-dot));
        return;
    }
    const MatrixLane at;
    const int n0 = part * HALF * 8;
    int rows[2], slots[2] = {TOPK, TOPK}, count;
    float sums[BLOCKS][2];
    if (tile < SHARED) {
        count = min(TILE_ROWS, M - TILE_ROWS * tile);
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) rows[i] = TILE_ROWS * tile + min(at.row + i, count - 1);
        Product<T, K, SB, SG> p;
        OMLX_UNROLL
        for (int f = 0; f < HALF; ++f) {
            p.weights(f, sg_w, sg_s, sg_b, ulong(n0 + 8 * f));
            p.weights(HALF + f, su_w, su_s, su_b, ulong(n0 + 8 * f));
        }
        p.run(at, x, rows, count, sums);
    } else {
        const device uint* routed = tiles + 2 * (tile - SHARED - GATES);
        const TileRows live(routed, tiles + 2 * tile_slots(M, TOPK, E));
        count = live.count;
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
            rows[i] = live.at(at.row + i);
            slots[i] = route_slot<TOPK>(routes + rows[i] * TOPK, routed[0]);
        }
        const ulong first = ulong(routed[0]) * (2 * NI) + n0;
        Product<T, K, RB, RG> p;
        OMLX_UNROLL
        for (int f = 0; f < HALF; ++f) {
            p.weights(f, rt_w, rt_s, rt_b, first + 8 * f);
            p.weights(HALF + f, rt_w, rt_s, rt_b, first + NI + 8 * f);
        }
        p.run(at, x, rows, count, sums);
    }
    OMLX_UNROLL
    for (int i = 0; i < 2; ++i) {
        if (at.row + i >= count) continue;
        device T* out = y + (rows[i] * (TOPK + 1) + slots[i]) * NI + n0 + at.column;
        OMLX_UNROLL
        for (int f = 0; f < HALF; ++f) {
            out[8 * f] = T(sums[f][i] / (1.0f + metal::exp(-sums[f][i])) * sums[HALF + f][i]);
        }
    }
"""

_DOWN_SOURCE = """
    const int M = x_shape[0];
    const int SHARED = (M + TILE_ROWS - 1) / TILE_ROWS;
    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= SHARED + int(tile_count[0])) return;
    const MatrixLane at;
    const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * BLOCKS * 8;
    int from[2], count;
    float sums[BLOCKS][2];
    if (tile < SHARED) {
        count = min(TILE_ROWS, M - TILE_ROWS * tile);
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
            from[i] = (TILE_ROWS * tile + min(at.row + i, count - 1)) * (TOPK + 1) + TOPK;
        }
        Product<T, NI, SB, SG> p;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) p.weights(f, sd_w, sd_s, sd_b, ulong(n0 + 8 * f));
        p.run(at, x, from, count, sums);
    } else {
        const device uint* routed = tiles + 2 * (tile - SHARED);
        const TileRows live(routed, tiles + 2 * tile_slots(M, TOPK, E));
        count = live.count;
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int row = live.at(at.row + i);
            from[i] = row * (TOPK + 1) + route_slot<TOPK>(routes + row * TOPK, routed[0]);
        }
        Product<T, NI, RB, RG> p;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) p.weights(f, rt_w, rt_s, rt_b, ulong(routed[0]) * N + n0 + 8 * f);
        p.run(at, x, from, count, sums);
    }
    OMLX_UNROLL
    for (int e = 0; e < 2 * BLOCKS; ++e) {
        if (at.row + e % 2 < count) y[ulong(from[e % 2]) * N + n0 + at.column + 8 * (e / 2)] = T(sums[e / 2][e % 2]);
    }
"""

_COMBINE_SOURCE = """
    const uint row = thread_position_in_grid.y;
    const uint n = thread_position_in_grid.x;
    float4 sum = gate[row] * float4(((const device vec<T, 4>*)(x + (row * (TOPK + 1) + TOPK) * N))[n]);
    for (int j = 0; j < TOPK; ++j) {
        sum += float(scores[row * TOPK + j]) * float4(((const device vec<T, 4>*)(x + (row * (TOPK + 1) + j) * N))[n]);
    }
    ((device vec<T, 4>*)(y + row * N))[n] = vec<T, 4>(sum);
"""


@cache
def _kernels():
    make = mx.fast.metal_kernel
    return (
        make(
            name="omlx_moe_route_tiles",
            input_names=["logits"],
            output_names=["routes", "scores", "tiles", "tile_count"],
            header=TOPK_HEADER + _TILE_HEADER,
            source=_TILES_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_gate_up",
            input_names=[
                "x",
                "routes",
                "tiles",
                "tile_count",
                "rt_w",
                "rt_s",
                "rt_b",
                "sg_w",
                "sg_s",
                "sg_b",
                "su_w",
                "su_s",
                "su_b",
                "g_w",
                "g_s",
                "g_b",
            ],
            output_names=["y", "gate"],
            header=_HEADER,
            source=_GATE_UP_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_down",
            input_names=[
                "x",
                "routes",
                "tiles",
                "tile_count",
                "rt_w",
                "rt_s",
                "rt_b",
                "sd_w",
                "sd_s",
                "sd_b",
            ],
            output_names=["y"],
            header=_HEADER,
            source=_DOWN_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_combine",
            input_names=["x", "gate", "scores"],
            output_names=["y"],
            source=_COMBINE_SOURCE,
        ),
    )


def beats_stock_kernels(rows: int, experts: int) -> bool:
    """Whether this GPU runs ``rows`` rows faster with the grouped launches.

    A row's last bits depend on the rows it shares experts with, so a live window
    keeps the one-row kernels.
    """
    return (
        matrix_rows_qmm.runs_here()
        and _MIN_ROWS <= rows <= _ROUTE_WORDS // experts * 32
        and not live_rows.active(rows)
    )


def grouped_formats(gate_up, down, shared_gate_up, shared_down, gate, inner: int):
    """The formats ``grouped_rows`` takes, or None for weights it does not read."""
    if inner % 128:
        return None
    for fmt in (gate_up, shared_gate_up):
        if (
            fmt.mode != "affine"
            or fmt.bits not in _BITS
            or fmt.group_size not in _GROUP_SIZES
        ):
            return None
    routed, shared = tuple(gate_up[:2]), tuple(shared_gate_up[:2])
    if tuple(down[:2]) != routed or tuple(shared_down[:2]) != shared or gate.bits != 8:
        return None
    return routed, shared, gate.group_size


def grouped_rows(x, logits, top_k: int, routed, shared, formats):
    """The expert block's output for rows ``x`` ([M, K]).

    ``logits`` are the rows' router scores [M, experts]. ``routed`` holds the operands of
    the fused gate and up and of the down projection, ``shared`` those of the
    shared expert's gate, up, scalar gate and down, and ``formats`` the
    ``(bits, group size)`` of both and the group size of the scalar gate.
    """
    rows, hidden = x.shape
    experts = logits.shape[-1]
    (gate_up, down), (shared_gate_up, shared_down) = routed, shared
    (bits, group), (shared_bits, shared_group), gate_group = formats
    inner = down[0].shape[-1] * 32 // bits
    slots = min(rows * top_k, experts + rows * top_k // _TILE_ROWS)
    make_tiles, run_gate_up, run_down, combine = _kernels()
    routes, scores, tiles, tile_count = make_tiles(
        inputs=[logits],
        template=[
            ("T", x.dtype),
            ("TOPK", top_k),
            ("E", experts),
            ("THREADS", _TILE_THREADS),
            ("ROWS", _TILE_ROWS),
            ("ROUTE_WORDS", _ROUTE_WORDS),
        ],
        grid=(_TILE_THREADS, 1, 1),
        threadgroup=(_TILE_THREADS, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k), (2 * slots + rows * top_k,), (1,)],
        output_dtypes=[mx.uint32, x.dtype, mx.uint32, mx.uint32],
    )
    extra = -(-rows // _TILE_ROWS)
    gates = -(-rows * _COLUMNS // (2 * inner))
    template = [
        ("T", x.dtype),
        ("NI", inner),
        ("TOPK", top_k),
        ("E", experts),
        ("RB", bits),
        ("RG", group),
        ("SB", shared_bits),
        ("SG", shared_group),
    ]
    hidden_rows, gate = run_gate_up(
        inputs=[x, routes, tiles, tile_count, *gate_up, *shared_gate_up],
        template=[
            *template,
            ("K", hidden),
            ("GATE_GS", gate_group),
            ("NSG", _GATE_UP_SIMDGROUPS),
        ],
        grid=(2 * inner // _COLUMNS * 32, extra + gates + slots, 1),
        threadgroup=(32 * _GATE_UP_SIMDGROUPS, 1, 1),
        output_shapes=[(rows, top_k + 1, inner), (rows,)],
        output_dtypes=[x.dtype, mx.float32],
    )
    outputs = run_down(
        inputs=[hidden_rows, routes, tiles, tile_count, *down, *shared_down],
        template=[*template, ("N", hidden), ("NSG", _DOWN_SIMDGROUPS)],
        grid=(hidden // _COLUMNS * 32, extra + slots, 1),
        threadgroup=(32 * _DOWN_SIMDGROUPS, 1, 1),
        output_shapes=[(rows, top_k + 1, hidden)],
        output_dtypes=[x.dtype],
    )[0]
    return combine(
        inputs=[outputs, gate, scores],
        template=[("T", x.dtype), ("N", hidden), ("TOPK", top_k)],
        grid=(hidden // 4, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[x.dtype],
    )[0]
