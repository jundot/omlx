# SPDX-License-Identifier: Apache-2.0
"""Metal helpers for matrix products whose operands never leave registers.

A lane of a simdgroup holds two neighbouring columns of one row of every 8x8
fragment: row ``4 * (lane >> 4) + (lane >> 1 & 3)``, columns ``2 * c`` and
``2 * c + 1`` with ``c = 2 * (lane >> 3 & 1) + (lane & 1)``. ``pair`` turns a
32-bit word of two 16-bit floats into such an operand, ``mma`` adds the product
of two fragments onto an fp32 one. ``ranged`` is ``pair`` for values of any size:
divided by ``RANGE``, so that fp16 holds them, which the fp32 sum has to undo.
"""

from __future__ import annotations

import mlx.core as mx

from ..utils.hardware import get_apple_gpu_generation

_NATIVE_BF16_GENERATION = 15

HEADER = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

template <typename T, typename W>
inline vec<W, 2> pair(uint word) {
    if (is_same_v<T, W>) return as_type<vec<W, 2>>(word);
    return vec<W, 2>(as_type<float2>(uint2(word << 16, word & 0xffff0000u)));
}

template <typename T, typename W>
constant constexpr float RANGE = is_same_v<T, W> ? 1.0f : 16.0f;

template <typename T, typename W>
inline vec<W, 2> ranged(uint word) {
    if (is_same_v<T, W>) return as_type<vec<W, 2>>(word);
    return vec<W, 2>(as_type<float2>(uint2(word << 16, word & 0xffff0000u)) / RANGE<T, W>);
}

template <typename A, typename B>
inline void mma(thread float2& total, vec<A, 2> left, vec<B, 2> right) {
    simdgroup_matrix<A, 8, 8> a;
    simdgroup_matrix<B, 8, 8> b;
    simdgroup_matrix<float, 8, 8> c, d;
    reinterpret_cast<thread vec<A, 2>&>(a.thread_elements()) = left;
    reinterpret_cast<thread vec<B, 2>&>(b.thread_elements()) = right;
    reinterpret_cast<thread float2&>(c.thread_elements()) = total;
    simdgroup_multiply_accumulate(d, a, b, c);
    total = reinterpret_cast<thread float2&>(d.thread_elements());
}
"""

LANE = """
    const uint lane = thread_index_in_simdgroup;
    const int r = 4 * (lane >> 4) + (lane >> 1 & 3), c = 2 * (lane >> 3 & 1) + (lane & 1);
"""


def operand(dtype: mx.Dtype) -> mx.Dtype:
    """The type ``pair`` makes of ``dtype``: float16 where the GPU emulates bfloat16."""
    if dtype == mx.bfloat16 and get_apple_gpu_generation() < _NATIVE_BF16_GENERATION:
        return mx.float16
    return dtype
