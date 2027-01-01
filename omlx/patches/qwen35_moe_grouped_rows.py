# SPDX-License-Identifier: Apache-2.0
"""Routed experts of a few rows, each expert read once.

The rows of a verify step share experts: 24 rows with 8 experts each touch
50 to 80 different ones. The one-row kernels stream an expert once per row
that picked it, and the sorted prefill kernel multiplies whole 16-row tiles.
Here a first launch turns the routes into tiles, one expert and a place in the
list of its rows, and a simdgroup multiplies the rows of a tile by its output
columns in one pass over the weights: up to 16 on tensor units, up to 8 as a
simdgroup matrix. One row, without tensor units also two, takes dot products.
The shared expert runs as further tiles of the same launch.

The down projection of a tile starts as soon as its gate and up are done, next
to other experts' gate and up. It waits on a counter for a bounded time, then
leaves its columns to the threadgroup that finishes the tile's gate and up. The M1
and the M2 run the down projections in a launch of their own.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from omlx.custom_kernels import matrix_rows_qmm
from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.utils.hardware import get_apple_gpu_generation, get_gpu_core_count

from . import live_rows
from .qwen35_moe_router import TOPK_HEADER

_M1_ROWS = 12
# ``prompt_tiles`` takes longer M1 prompts at 4 and 8 bits.
M1_MOST_ROWS = 160
_M2_ROWS = 8
_M3_ROWS = 16
_NAX_ROWS = 10
_ANY_VERIFY_ROWS = 16
M1_GENERATION = 13
_M3_GENERATION = 15
_ROUTE_WORDS = 4096
_NAX_TILE_ROWS = 16
_MATRIX_TILE_ROWS = 8
_TILE_THREADS = 256
_SIMDGROUPS = 4
_ULTRA_CORES = 60
_GROUP_COLUMNS = 32 * _SIMDGROUPS
_WAITS = 1024
_BITS = (4, 5, 6, 8)
_GROUP_SIZES = (64, 128)

_TILES_SOURCE = """
    const uint M = logits_shape[0];
    const uint LIVE = M;
    const uint WORDS = (M + 31) / 32;
    const uint lid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint picked[ROUTE_WORDS];
    threadgroup uint2 totals[THREADS / 32];
    for (uint i = lid; i < E * WORDS; i += THREADS) {
        atomic_store_explicit(&picked[i], 0u, memory_order_relaxed);
    }
    for (uint row = sg; row < LIVE; row += THREADS / 32) {
        omlx_router_topk<T, E>::template write<TOPK>(
            logits + row * E, lane, routes + row * TOPK, scores + row * TOPK);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = lid; i < LIVE * TOPK; i += THREADS) {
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
    const uint counters = (tile_slots(M, TOPK, E) + (M + ROWS - 1) / ROWS) * COUNTERS;
    for (uint i = lid; i < counters; i += THREADS) passes[i] = 0;
"""

_TILE_HEADER = """
inline int tile_slots(int rows, int top_k, int experts) {
    return metal::min(rows * top_k, experts + rows * top_k / 8);
}
"""

_HEADER = matrix_rows_qmm.HEADER + _TILE_HEADER + """
using namespace metal;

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

template <int LANES, typename T>
inline vec<T, LANES> load(const device T* p) { return *(const device vec<T, LANES>*)p; }
template <int LANES, typename T>
inline vec<T, LANES> load(const device coherent(device) T* p) {
    return *(const device coherent(device) vec<T, LANES>*)p;
}

// Invariant: a half holds 2^BITS + q exactly; the offset leaves with the input sum.
template <int R, int K, int BITS, int GS, typename T, typename In>
inline void dots(const device uint* codes, const device T* scales, const device T* biases, In x,
    thread const int (&rows)[2], thread float (&sums)[8][R]) {
    constexpr float OFFSET = float(1 << BITS);
    constexpr int WORDS = BITS / 4;
    const int first[2] = {simd_broadcast_first(rows[0]), simd_broadcast_first(rows[1])};
    OMLX_UNROLL
    for (int i = 0; i < 8 * R; ++i) sums[i / R][i % R] = 0.0f;
    for (int p = __metal_get_thread_index_in_simdgroup(ushort()); p < K / 8; p += 32) {
        float4 v[R][2];
        float total[R];
        OMLX_UNROLL
        for (int r = 0; r < R; ++r) {
            const In at_p = x + ulong(first[r]) * K + 8 * p;
            v[r][0] = float4(load<4>(at_p));
            v[r][1] = float4(load<4>(at_p + 4));
            total[r] = dot(v[r][0] + v[r][1], float4(1.0f));
        }
        OMLX_UNROLL
        for (int c = 0; c < 8; ++c) {
            const device uint* w = codes + c * (K / 32 * BITS) + p * WORDS;
            const float s = float(scales[c * (K / GS) + p / (GS / 8)]);
            const float b = float(biases[c * (K / GS) + p / (GS / 8)]);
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
    for (int i = 0; i < 8 * R; ++i) sums[i / R][i % R] = simd_sum(sums[i / R][i % R]);
}
"""

_WEIGHTS = """
    const device uint* codes[BLOCKS];
    const device T* scales[BLOCKS];
    const device T* biases[BLOCKS];

    void weights(int f, const device uint* w, const device T* sc, const device T* bi, ulong n) thread {
        codes[f] = w + n * (K / 32 * BITS);
        scales[f] = sc + n * (K / GS);
        biases[f] = bi + n * (K / GS);
    }
"""

_MATRIX_LANES = """
using Lane = MatrixLane;
constant constexpr int TILE_ROWS = 8;
constant constexpr int BLOCK = 8;
constant constexpr int BLOCKS = 4;
constant constexpr int LANE_COLUMNS = 1;

template <typename T, int K, int BITS, int GS>
struct Product {
    using Wide = simdgroup_matrix<float, 8, 8>;
WEIGHTS

    template <typename In>
    void run(Lane at, In x, thread const int (&rows)[2], int count, thread float (&sums)[BLOCKS][2][LANE_COLUMNS]) const thread {
        if (BITS % 4 == 0 && count == 1) {
            few<1>(at, x, rows, sums);
        } else if (BITS % 4 == 0 && count == 2) {
            few<2>(at, x, rows, sums);
        } else {
            matrix(at, x, rows, sums);
        }
    }

    template <int R, typename In>
    void few(Lane at, In x, thread const int (&rows)[2], thread float (&sums)[BLOCKS][2][LANE_COLUMNS]) const thread {
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) {
            float parts[8][R];
            dots<R, K, BITS, GS>(codes[f], scales[f], biases[f], x, rows, parts);
            OMLX_UNROLL
            for (int i = 0; i < 8 * R; ++i) {
                if (i / R == at.column) sums[f][i % R][0] = parts[i / R][i % R];
            }
        }
    }

    template <typename In>
    void matrix(Lane at, In x, thread const int (&rows)[2], thread float (&sums)[BLOCKS][2][LANE_COLUMNS]) const thread {
        Wide acc[BLOCKS];
        const int from = at.column * (K / 32 * BITS) + at.row / 2 * BITS;
        const int group = at.column * (K / GS) + 16 * at.row / GS;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) acc[f] = Wide(0.0f);
        for (int k = 0; k < K; k += 128) {
            vec<T, 8> xs[2][2];
            WeightSpan<T, BITS> w[BLOCKS];
            OMLX_UNROLL
            for (int i = 0; i < 4; ++i) {
                xs[i / 2][i % 2] = load<8>(x + ulong(rows[i / 2]) * K + k + 16 * at.column + 8 * (i % 2));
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
        OMLX_UNROLL
        for (int e = 0; e < 2 * BLOCKS; ++e) sums[e / 2][e % 2][0] = acc[e / 2].thread_elements()[e % 2];
    }
};
""".replace("WEIGHTS", _WEIGHTS)

_NAX_LANES = """
using Frag = omlx_nax::BaseNAXFrag;
constant constexpr int TILE_ROWS = 16;
constant constexpr int BLOCK = 16;
constant constexpr int BLOCKS = 2;
constant constexpr int LANE_COLUMNS = 4;

struct Lane {
    int row = Frag::get_coord().y;
    int column = Frag::get_coord().x;
    int line(int i) const thread { return row + 8 * i; }
};

template <typename T, int K, int BITS, int GS>
struct WeightRows {
    static constant constexpr int WORDS = (BITS + 1) / 2;
    const device ushort* codes[2];
    const device T* scales[2];
    const device T* biases[2];
    uint words[2][WORDS];
    float2 s;
    float2 b;

    void at(Lane lane, const device uint* w, const device T* sc, const device T* bi) thread {
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = lane.line(i);
            codes[i] = (const device ushort*)w + n * (K / 16 * BITS) + lane.column / 4 * BITS;
            scales[i] = sc + n * (K / GS);
            biases[i] = bi + n * (K / GS);
        }
    }

    void fetch(int g) thread {
        OMLX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const device ushort* p = codes[i] + 4 * BITS * g;
            OMLX_UNROLL
            for (int h = 0; h < WORDS; ++h) {
                words[i][h] = BITS % 2 == 0 ? ((const device uint*)p)[h] : p[2 * h] | (h + 1 < WORDS ? p[2 * h + 1] << 16 : 0);
            }
            s[i] = float(scales[i][g / (GS / 64)]);
            b[i] = float(biases[i][g / (GS / 64)]);
        }
    }

    float value(int i, int c) const thread {
        const int bit = BITS * c, sh = bit & 31;
        uint v = words[i][bit >> 5] >> sh;
        if (sh + BITS > 32) v |= words[i][(bit >> 5) + 1] << (32 - sh);
        return fma(s[i], float(v & ((1u << BITS) - 1u)), b[i]);
    }
};

template <typename T, int K, int BITS, int GS>
struct Product {
WEIGHTS

    template <typename In>
    void run(Lane at, In x, thread const int (&rows)[2], int count, thread float (&sums)[BLOCKS][2][LANE_COLUMNS]) const thread {
        if (BITS % 4 == 0 && count == 1) {
            OMLX_UNROLL
            for (int o = 0; o < 2 * BLOCKS; ++o) {
                const int f = o / 2, n = o % 2 * 8;
                const int g = n * (K / GS);
                float parts[8][1];
                dots<1, K, BITS, GS>(codes[f] + n * (K / 32 * BITS), scales[f] + g, biases[f] + g, x, rows, parts);
                OMLX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    if (n + c / 4 * 4 == at.column) sums[f][0][c % 4] = parts[c][0];
                }
            }
        } else {
            matrix(at, x, rows, sums);
        }
    }

    template <typename In>
    void matrix(Lane at, In x, thread const int (&rows)[2], thread float (&sums)[BLOCKS][2][LANE_COLUMNS]) const thread {
        WeightRows<T, K, BITS, GS> w[BLOCKS];
        Frag::dtype_frag_t<float> acc[BLOCKS];
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) {
            w[f].at(at, codes[f], scales[f], biases[f]);
            acc[f] = Frag::dtype_frag_t<float>(0);
        }
        const In x0 = x + ulong(rows[0]) * K + 4 * at.column;
        const In x1 = x + ulong(rows[1]) * K + 4 * at.column;
        for (int g = 0; g < K / 64; ++g) {
            w[0].fetch(g);
            w[1].fetch(g);
            OMLX_UNROLL
            for (int j = 0; j < 4; ++j) {
                const Frag::dtype_frag_t<T> A(load<4>(x0 + 64 * g + 4 * j), load<4>(x1 + 64 * g + 4 * j));
                Frag::dtype_frag_t<T> B[2];
                OMLX_UNROLL
                for (int e = 0; e < 16; ++e) B[e / 8][e % 8] = T(w[e / 8].value(e / 4 % 2, 4 * j + e % 4));
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
        OMLX_UNROLL
        for (int e = 0; e < 8 * BLOCKS; ++e) sums[e / 8][e / 4 % 2][e % 4] = acc[e / 8][e % 8];
    }
};
""".replace("WEIGHTS", _WEIGHTS)

_LAYOUT_SOURCE = """
    const int M = routes_shape[0];
    constexpr int HALF = BLOCKS / 2;
    constexpr int GATE_UPS = 2 * NI / (BLOCKS * BLOCK * NSG);
    constexpr int DOWNS = N / (BLOCKS * BLOCK * NSG);
    const int SHARED = (M + TILE_ROWS - 1) / TILE_ROWS;
    const int live = SHARED + int(tile_count[0]);
    const int first_gate = live * GATE_UPS;
    const int first_down = first_gate + (M + NSG - 1) / NSG;
    const int index = int(threadgroup_position_in_grid.x);
    const int sg = int(simdgroup_index_in_threadgroup);
"""

_SCALAR_GATE_SOURCE = """
    if (index >= first_gate && index < first_down) {
        const int row = (index - first_gate) * NSG + sg;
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
"""

_TILE_SOURCE = """
    const bool routed = tile >= SHARED;
    const Lane at;
    int rows[2], places[2], count = min(TILE_ROWS, M - TILE_ROWS * tile);
    uint expert = 0;
    OMLX_UNROLL
    for (int i = 0; i < 2; ++i) {
        int slot = TOPK;
        if (routed) {
            const device uint* own = tiles + 2 * (tile - SHARED);
            const TileRows members(own, tiles + 2 * tile_slots(M, TOPK, E));
            expert = own[0];
            count = members.count;
            rows[i] = members.at(at.line(i));
            slot = route_slot<TOPK>(routes + rows[i] * TOPK, expert);
        } else {
            rows[i] = TILE_ROWS * tile + min(at.line(i), count - 1);
        }
        places[i] = rows[i] * (TOPK + 1) + slot;
    }
"""

_GATE_UP_SOURCE = """
    const int n0 = (part * NSG + sg) * HALF * BLOCK;
    float sums[BLOCKS][2][LANE_COLUMNS];
    if (routed) {
        const ulong first = ulong(expert) * (2 * NI) + n0;
        Product<T, K, RB, RG> p;
        OMLX_UNROLL
        for (int f = 0; f < HALF; ++f) {
            p.weights(f, rt_w, rt_s, rt_b, first + f * BLOCK);
            p.weights(HALF + f, rt_w, rt_s, rt_b, first + NI + f * BLOCK);
        }
        p.run(at, x, rows, count, sums);
    } else {
        Product<T, K, SB, SG> p;
        OMLX_UNROLL
        for (int f = 0; f < HALF; ++f) {
            p.weights(f, sg_w, sg_s, sg_b, ulong(n0 + f * BLOCK));
            p.weights(HALF + f, su_w, su_s, su_b, ulong(n0 + f * BLOCK));
        }
        p.run(at, x, rows, count, sums);
    }
    OMLX_UNROLL
    for (int e = 0; e < HALF * 2 * LANE_COLUMNS; ++e) {
        const int f = e / (2 * LANE_COLUMNS), i = e / LANE_COLUMNS % 2, c = e % LANE_COLUMNS;
        const float g = sums[f][i][c];
        if (at.line(i) < count) {
            inner[places[i] * NI + n0 + at.column + f * BLOCK + c] = T(g / (1.0f + metal::exp(-g)) * sums[HALF + f][i][c]);
        }
    }
"""

_DOWN_SOURCE = """
    const int n0 = (down * NSG + sg) * BLOCKS * BLOCK;
    float sums[BLOCKS][2][LANE_COLUMNS];
    if (routed) {
        Product<T, NI, RB, RG> p;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) p.weights(f, rd_w, rd_s, rd_b, ulong(expert) * N + n0 + f * BLOCK);
        p.run(at, from, places, count, sums);
    } else {
        Product<T, NI, SB, SG> p;
        OMLX_UNROLL
        for (int f = 0; f < BLOCKS; ++f) p.weights(f, sd_w, sd_s, sd_b, ulong(n0 + f * BLOCK));
        p.run(at, from, places, count, sums);
    }
    OMLX_UNROLL
    for (int e = 0; e < BLOCKS * 2 * LANE_COLUMNS; ++e) {
        const int f = e / (2 * LANE_COLUMNS), i = e / LANE_COLUMNS % 2, c = e % LANE_COLUMNS;
        if (at.line(i) < count) y[ulong(places[i]) * N + n0 + at.column + f * BLOCK + c] = T(sums[f][i][c]);
    }
"""

_ONE_LAUNCH_SOURCE = (
    _LAYOUT_SOURCE
    + """
    if (index >= first_down + live * DOWNS) return;
"""
    + _SCALAR_GATE_SOURCE
    + """
    const bool gate_up = index < first_gate;
    const int tile = gate_up ? index / GATE_UPS : (index - first_down) / DOWNS;
    const int part = gate_up ? index % GATE_UPS : (index - first_down) % DOWNS;
"""
    + _TILE_SOURCE
    + """
    constexpr int WORDS = (DOWNS + 31) / 32;
    device coherent(device) T* inner = (device coherent(device) T*)hidden;
    const device coherent(device) T* from = inner;
    device atomic_uint* done = (device atomic_uint*)passes + tile * (1 + WORDS);
    threadgroup uint todo[WORDS];
    if (gate_up) {
"""
    + _GATE_UP_SOURCE
    + """
        threadgroup_barrier(mem_flags::mem_device);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (thread_index_in_threadgroup == 0) {
            const bool last = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == uint(GATE_UPS - 1);
            for (int w = 0; w < WORDS; ++w) {
                todo[w] = last ? atomic_exchange_explicit(done + 1 + w, ~0u, memory_order_relaxed) : 0u;
            }
        }
    } else if (thread_index_in_threadgroup == 0) {
        bool ready = false;
        for (int i = 0; i < WAITS && !ready; ++i) {
            ready = atomic_load_explicit(done, memory_order_relaxed) == uint(GATE_UPS);
        }
        const uint own = 1u << (part % 32);
        for (int w = 0; w < WORDS; ++w) todo[w] = 0;
        ready = ready || atomic_fetch_or_explicit(done + 1 + part / 32, own, memory_order_relaxed) == ~0u;
        todo[part / 32] = ready ? own : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (int w = 0; w < WORDS; ++w) {
        for (uint rest = todo[w]; rest != 0; rest &= rest - 1) {
            const int down = 32 * w + int(ctz(rest));
"""
    + _DOWN_SOURCE
    + """
        }
    }
"""
)

# Metal: before macOS 27, coherent(device) memory can hang M1 and M2 GPUs.
_GATE_UP_LAUNCH_SOURCE = (
    _LAYOUT_SOURCE
    + """
    if (index >= first_down) return;
"""
    + _SCALAR_GATE_SOURCE
    + """
    const int tile = index / GATE_UPS;
    const int part = index % GATE_UPS;
"""
    + _TILE_SOURCE
    + _GATE_UP_SOURCE
)

_DOWN_LAUNCH_SOURCE = (
    _LAYOUT_SOURCE
    + """
    if (index >= live * DOWNS) return;
    const int tile = index / DOWNS;
    const int down = index % DOWNS;
"""
    + _TILE_SOURCE
    + _DOWN_SOURCE
)

_COMBINE_SOURCE = """
    const uint row = thread_position_in_grid.y;
    const uint n = thread_position_in_grid.x;
    float4 sum = gate[row] * float4(((const device vec<T, 4>*)(x + (row * (TOPK + 1) + TOPK) * N))[n]);
    for (int j = 0; j < TOPK; ++j) {
        sum += float(scores[row * TOPK + j]) * float4(((const device vec<T, 4>*)(x + (row * (TOPK + 1) + j) * N))[n]);
    }
    ((device vec<T, 4>*)(y + row * N))[n] = vec<T, 4>(sum);
"""


_ROUTES = ["routes", "tiles", "tile_count"]
_GATE_UP_WEIGHTS = "rt_w rt_s rt_b sg_w sg_s sg_b su_w su_s su_b g_w g_s g_b".split()
_DOWN_WEIGHTS = "rd_w rd_s rd_b sd_w sd_s sd_b".split()


@cache
def _kernels(nax: bool):
    make = mx.fast.metal_kernel
    lanes = NAX_TILE_HEADER + _HEADER + _NAX_LANES if nax else _HEADER + _MATRIX_LANES
    return (
        live_rows.kernel(
            name="omlx_moe_route_tiles",
            input_names=["logits"],
            output_names=["routes", "scores", "tiles", "tile_count", "passes"],
            header=TOPK_HEADER + _TILE_HEADER,
            source=_TILES_SOURCE,
            live_source=_TILES_SOURCE.replace("LIVE = M", "LIVE = min(M, live_row_count[0])"),
            rows=lambda launch: launch["inputs"][0].shape[0],
        ),
        make(
            name="omlx_moe_grouped_experts",
            input_names=["x", *_ROUTES, *_GATE_UP_WEIGHTS, *_DOWN_WEIGHTS, "passes"],
            output_names=["y", "gate", "hidden"],
            header=lanes,
            source=_ONE_LAUNCH_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_gate_up",
            input_names=["x", *_ROUTES, *_GATE_UP_WEIGHTS],
            output_names=["inner", "gate"],
            header=lanes,
            source=_GATE_UP_LAUNCH_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_down",
            input_names=["from", *_ROUTES, *_DOWN_WEIGHTS],
            output_names=["y"],
            header=lanes,
            source=_DOWN_LAUNCH_SOURCE,
        ),
        make(
            name="omlx_moe_grouped_combine",
            input_names=["x", "gate", "scores"],
            output_names=["y"],
            source=_COMBINE_SOURCE,
        ),
    )


def beats_stock_kernels(
    rows: int, experts: int, prompt: bool = False, sampled: bool = False
) -> bool:
    """Whether this GPU runs ``rows`` rows faster with the grouped launch.

    The M1 and the M3 have faster kernels for verify steps, but none for a
    ``prompt`` of these sizes. A verify step that is not known to be ``sampled``
    keeps the bits of one-row decode below ``_ANY_VERIFY_ROWS`` rows.
    """
    if is_nax_available():
        ultra = (get_gpu_core_count() or 0) >= _ULTRA_CORES
        fewest = _NAX_ROWS if ultra else _M2_ROWS
    elif matrix_rows_qmm.runs_here():
        fewest = _M2_ROWS
    elif prompt and get_apple_gpu_generation() == M1_GENERATION:
        return _M1_ROWS <= rows <= min(M1_MOST_ROWS, _ROUTE_WORDS // experts * 32)
    elif prompt and get_apple_gpu_generation() == _M3_GENERATION:
        fewest = _M3_ROWS
    else:
        return False
    if not (prompt or sampled):
        fewest = max(fewest, _ANY_VERIFY_ROWS)
    return fewest <= rows <= _ROUTE_WORDS // experts * 32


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
    nax = is_nax_available()
    tile_rows = _NAX_TILE_ROWS if nax else _MATRIX_TILE_ROWS
    slots = min(rows * top_k, experts + rows * top_k // 8)
    tiles_at_most = slots - (-rows // tile_rows)
    downs = hidden // _GROUP_COLUMNS
    counters = 1 - (-downs // 32)
    make_tiles, run_experts, run_gate_up, run_down, combine = _kernels(nax)
    routes, scores, tiles, tile_count, passes = make_tiles(
        inputs=[logits],
        template=[
            ("T", x.dtype),
            ("TOPK", top_k),
            ("E", experts),
            ("THREADS", _TILE_THREADS),
            ("ROWS", tile_rows),
            ("ROUTE_WORDS", _ROUTE_WORDS),
            ("COUNTERS", counters),
        ],
        grid=(_TILE_THREADS, 1, 1),
        threadgroup=(_TILE_THREADS, 1, 1),
        output_shapes=[
            (rows, top_k),
            (rows, top_k),
            (2 * slots + rows * top_k,),
            (1,),
            (tiles_at_most * counters,),
        ],
        output_dtypes=[mx.uint32, x.dtype, mx.uint32, mx.uint32, mx.uint32],
    )
    template = [
        ("T", x.dtype),
        ("K", hidden),
        ("NI", inner),
        ("N", hidden),
        ("TOPK", top_k),
        ("E", experts),
        ("RB", bits),
        ("RG", group),
        ("SB", shared_bits),
        ("SG", shared_group),
        ("GATE_GS", gate_group),
        ("NSG", _SIMDGROUPS),
    ]
    threads = 32 * _SIMDGROUPS
    gate_ups = tiles_at_most * (2 * inner // _GROUP_COLUMNS) - (-rows // _SIMDGROUPS)
    routing = [routes, tiles, tile_count]
    gate_up_inputs = [x, *routing, *gate_up, *shared_gate_up]
    inner_shape, output_shape = (rows, top_k + 1, inner), (rows, top_k + 1, hidden)
    if matrix_rows_qmm.runs_here() or get_apple_gpu_generation() == M1_GENERATION:
        inner_rows, gate = run_gate_up(
            inputs=gate_up_inputs,
            template=template,
            grid=(threads * gate_ups, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[inner_shape, (rows,)],
            output_dtypes=[x.dtype, mx.float32],
        )
        (outputs,) = run_down(
            inputs=[inner_rows, *routing, *down, *shared_down],
            template=template,
            grid=(threads * tiles_at_most * downs, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[output_shape],
            output_dtypes=[x.dtype],
        )
    else:
        outputs, gate, _ = run_experts(
            inputs=[*gate_up_inputs, *down, *shared_down, passes],
            template=[*template, ("WAITS", _WAITS)],
            grid=(threads * (gate_ups + tiles_at_most * downs), 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[output_shape, (rows,), inner_shape],
            output_dtypes=[x.dtype, mx.float32, x.dtype],
        )
    return combine(
        inputs=[outputs, gate, scores],
        template=[("T", x.dtype), ("N", hidden), ("TOPK", top_k)],
        grid=(hidden // 4, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[x.dtype],
    )[0]
