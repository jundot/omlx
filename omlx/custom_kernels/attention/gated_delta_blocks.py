# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet prefill in blocks of 16 rows.

One row of the recurrence decays the state, reads it with the key, writes the
key times the scaled error and reads it with the query:

    S = g S;  d = b (v - S k);  S = S + d k;  y = S q

Within a block the state only enters through the products of the state before
the block with the keys and queries of its rows. The rest are 16x16
coefficients of the block's keys, queries and gates, the same for all value
rows of a head, so ``_SOLVE`` finds them for every block at once:

    P = S K^T;  D = (V - P G) A;  Y = S Q^T G + D M;  S = S g + (D R) K

``_SCAN`` then walks the blocks with eight value rows of the state in the
registers of one simdgroup. All sums are fp32.
"""

from __future__ import annotations

import mlx.core as mx

from ..fragments import HEADER, LANE, operand
from .gated_delta import gated_delta_pipelined

_BLOCK = 16
_DIM = 128
_VALUE_ROWS = 8
_COEFFICIENTS = 2 * _BLOCK * _BLOCK + 2 * _BLOCK

_SOLVE = (
    LANE
    + """
    const int block = threadgroup_position_in_grid.x, hk = threadgroup_position_in_grid.y;
    const int blocks = threadgroups_per_grid.x;
    const int first = BLOCK * block, rows = min(BLOCK, q_shape[1] - first);
    const size_t stride = (size_t)HK * 64;
    const device uint* key = (const device uint*)k + ((size_t)first * HK + hk) * 64;
    const device uint* query = (const device uint*)q + ((size_t)first * HK + hk) * 64;
    const auto word = [&](const device uint* from, int row, int at) {
        return row < rows ? pair<T, W>(from[row * stride + at]) : vec<W, 2>(0);
    };
    float2 keys[2][2] = {}, reads[2][2] = {};
    UNROLL for (int f = 0; f < 16; f++) {
        vec<W, 2> left[2], asked[2], right[2];
        UNROLL for (int i = 0; i < 2; i++) {
            left[i] = word(key, 8 * i + r, 4 * f + c);
            asked[i] = word(query, 8 * i + r, 4 * f + c);
            const vec<W, 2> x = word(key, 8 * i + 2 * c, 4 * f + (r >> 1));
            const vec<W, 2> y = word(key, 8 * i + 2 * c + 1, 4 * f + (r >> 1));
            right[i] = r & 1 ? vec<W, 2>(x.y, y.y) : vec<W, 2>(x.x, y.x);
        }
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 2; j++) {
            mma<W, W>(keys[i][j], left[i], right[j]);
            mma<W, W>(reads[i][j], asked[i], right[j]);
        }
    }
    threadgroup float2 kk[BLOCK][BLOCK / 2], qk[BLOCK][BLOCK / 2];
    UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 2; j++) {
        kk[8 * i + r][4 * j + c] = keys[i][j];
        qk[8 * i + r][4 * j + c] = reads[i][j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int heads = HV / HK;
    const int from = lane % BLOCK;
    for (int head = lane / BLOCK; head < heads; head += 32 / BLOCK) {
        const int hv = hk * heads + head;
        float gate[BLOCK], rate[BLOCK], kept[BLOCK], solved[BLOCK], fall = 1, fallen = 1;
        UNROLL for (int i = 0; i < BLOCK; i++) {
            const size_t at = (size_t)(first + i) * HV + hv;
            gate[i] = i < rows ? g[at] : 1.0f;
            rate[i] = i < rows ? beta[at] : 0.0f;
            kept[i] = i < from ? 0.0f : i == from ? 1.0f : kept[i - 1] * gate[i];
            fall *= gate[i];
            fallen = i == from ? fall : fallen;
        }
        for (int i = 0; i < BLOCK; i++) {
            float value = i == from, along = 1;
            for (int j = i - 1; j >= from; j--) {
                along *= gate[j + 1];
                value -= rate[i] * along * kk[i][j >> 1][j & 1] * solved[j];
            }
            solved[i] = i < from ? 0.0f : value;
        }
        device float* out = coefficients + ((size_t)hv * blocks + block) * COEFFICIENTS;
        UNROLL for (int i = 0; i < BLOCK; i++) {
            out[BLOCK * from + i] = rate[from] * solved[i];
            out[BLOCK * (BLOCK + from) + i] = kept[i] * qk[i][from >> 1][from & 1];
        }
        out[2 * BLOCK * BLOCK + from] = fallen;
        out[2 * BLOCK * BLOCK + BLOCK + from] = kept[BLOCK - 1];
    }
"""
)

_SCAN = (
    LANE
    + """
    const int hv = threadgroup_position_in_grid.y, hk = hv / (HV / HK);
    const int rows = q_shape[1], blocks = coefficients_shape[1];
    const size_t value_row = (size_t)hv * 128 + 8 * (thread_position_in_grid.x / 32) + r;
    const size_t stride = (size_t)HK * 128, value_stride = (size_t)HV * 128;
    const device ushort* key = (const device ushort*)k + hk * 128;
    const device ushort* query = (const device ushort*)q + hk * 128;
    const device float* before = state + value_row * 128 + 32 * c;
    float2 s[16];
    UNROLL for (int f = 0; f < 16; f++) s[f] = float2(before[f], before[16 + f]);
    for (int block = 0; block < blocks; block++) {
        const int first = BLOCK * block;
        const device float* in = coefficients + ((size_t)hv * blocks + block) * COEFFICIENTS;
        const device float2* a = (const device float2*)in;
        const device float2* m = a + BLOCK * BLOCK / 2;
        const device float2* fall = m + BLOCK * BLOCK / 2;
        const device float2* kept = fall + BLOCK / 2;
        float2 read[2] = {}, asked[2] = {}, error[2], delta[2] = {};
        UNROLL for (int i = 0; i < 2; i++) {
            const int even = min(first + 8 * i + 2 * c, rows - 1), odd = min(even + 1, rows - 1);
            const device uint4* k0 = (const device uint4*)(key + even * stride + 16 * r);
            const device uint4* k1 = (const device uint4*)(key + odd * stride + 16 * r);
            const device uint4* q0 = (const device uint4*)(query + even * stride + 16 * r);
            const device uint4* q1 = (const device uint4*)(query + odd * stride + 16 * r);
            UNROLL for (int j = 0; j < 8; j++) {
                const vec<W, 2> x = pair<T, W>(k0[j / 4][j % 4]), y = pair<T, W>(k1[j / 4][j % 4]);
                const vec<W, 2> z = pair<T, W>(q0[j / 4][j % 4]), w = pair<T, W>(q1[j / 4][j % 4]);
                mma<float, W>(read[i], s[2 * j], vec<W, 2>(x.x, y.x));
                mma<float, W>(read[i], s[2 * j + 1], vec<W, 2>(x.y, y.y));
                mma<float, W>(asked[i], s[2 * j], vec<W, 2>(z.x, w.x));
                mma<float, W>(asked[i], s[2 * j + 1], vec<W, 2>(z.y, w.y));
            }
        }
        UNROLL for (int i = 0; i < 2; i++) {
            const int row = first + 8 * i + 2 * c;
            const float2 value(row < rows ? float(v[row * value_stride + value_row]) : 0.0f,
                row + 1 < rows ? float(v[(row + 1) * value_stride + value_row]) : 0.0f);
            error[i] = value - fall[4 * i + c] * read[i];
            asked[i] *= fall[4 * i + c];
        }
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j <= i; j++)
            mma<float, float>(delta[i], error[j], a[(8 * j + r) * BLOCK / 2 + 4 * i + c]);
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j <= i; j++)
            mma<float, float>(asked[i], delta[j], m[(8 * j + r) * BLOCK / 2 + 4 * i + c]);
        const float decay = in[2 * BLOCK * BLOCK + BLOCK - 1];
        UNROLL for (int f = 0; f < 16; f++) s[f] *= decay;
        UNROLL for (int i = 0; i < 2; i++) {
            const int row = first + 8 * i + 2 * c;
            if (row < rows) y[row * value_stride + value_row] = T(asked[i].x);
            if (row + 1 < rows) y[(row + 1) * value_stride + value_row] = T(asked[i].y);
            delta[i] *= kept[4 * i + c];
            const device uint4* from = (const device uint4*)(
                key + min(first + 8 * i + r, rows - 1) * stride + 32 * c);
            UNROLL for (int j = 0; j < 8; j++) {
                const vec<W, 2> x = pair<T, W>(from[j / 4][j % 4]);
                const vec<W, 2> z = pair<T, W>(from[2 + j / 4][j % 4]);
                mma<float, W>(s[2 * j], delta[i], vec<W, 2>(x.x, z.x));
                mma<float, W>(s[2 * j + 1], delta[i], vec<W, 2>(x.y, z.y));
            }
        }
    }
    device float* after = next_state + value_row * 128 + 32 * c;
    UNROLL for (int f = 0; f < 16; f++) {
        after[f] = s[f].x;
        after[16 + f] = s[f].y;
    }
"""
)

_solve = mx.fast.metal_kernel(
    name="omlx_gdn_block_solve",
    input_names=["q", "k", "g", "beta"],
    output_names=["coefficients"],
    header=HEADER,
    source=_SOLVE,
)
_scan = mx.fast.metal_kernel(
    name="omlx_gdn_block_scan",
    input_names=["q", "k", "v", "state", "coefficients"],
    output_names=["y", "next_state"],
    header=HEADER,
    source=_SCAN,
)


def takes(q: mx.array, k: mx.array, v: mx.array) -> bool:
    """Whether ``gated_delta_blocks`` is built for one prompt of this layout."""
    return (
        q.shape[0] == 1
        and q.shape[-1] == v.shape[-1] == _DIM
        and v.shape[2] % q.shape[2] == 0
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (mx.bfloat16, mx.float16)
    )


def gated_delta_blocks(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """``q``, ``k`` [1, T, Hk, 128], ``v`` [1, T, Hv, 128], ``g``, ``beta``
    [1, T, Hv], ``state`` [1, Hv, 128, 128] -> ``y`` like ``v`` and the state.
    Other layouts run ``gated_delta_pipelined``."""
    if not takes(q, k, v):
        return gated_delta_pipelined(q, k, v, g, beta, state)
    _, rows, hk, _ = q.shape
    hv = v.shape[2]
    if state is None:
        state = mx.zeros((1, hv, _DIM, _DIM), dtype=mx.float32)
    blocks = (rows + _BLOCK - 1) // _BLOCK
    template = [
        ("T", q.dtype),
        ("W", operand(q.dtype)),
        ("HK", hk),
        ("HV", hv),
        ("BLOCK", _BLOCK),
        ("COEFFICIENTS", _COEFFICIENTS),
    ]
    coefficients = _solve(
        inputs=[q, k, g.astype(mx.float32), beta.astype(mx.float32)],
        template=template,
        grid=(32 * blocks, hk, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(hv, blocks, _COEFFICIENTS)],
        output_dtypes=[mx.float32],
    )[0]
    y, state = _scan(
        inputs=[q, k, v, state.astype(mx.float32), coefficients],
        template=template,
        grid=(32 * _DIM // _VALUE_ROWS, hv, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[v.shape, state.shape],
        output_dtypes=[v.dtype, mx.float32],
    )
    return y, state
