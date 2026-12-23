# SPDX-License-Identifier: Apache-2.0
"""Tensor-unit (NAX) attention for a few query rows that each read one key span.

Sixteen query heads share a key head. One simdgroup takes a query row of all
sixteen and a chunk of its keys, so each key is read once per row, not once per
query head. Causality, a sliding window, left padding and a shorter row are all
the row's own ``[start, end)``, so no mask is built or read. Chunks keep their
softmax maximum and sum, and a second launch joins them.
"""

from __future__ import annotations

import functools
import struct

import mlx.core as mx

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.utils.hardware import get_gpu_core_count

GROUP = 16
MAX_ROWS = 16
_PAGE = 32
_UNITS_PER_CORE = 10

_PARTIAL = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int DF = D / 16;
    const int row = int(threadgroup_position_in_grid.x);
    const int part = int(threadgroup_position_in_grid.y);
    const int site = int(threadgroup_position_in_grid.z);
    const int batch = site / KVH;
    const int head = site % KVH;
    const int rows = q_shape[2];
    const int chunk = params[0];
    const int parts = params[1];
    const float scale = as_type<float>(params[2]);
    const int lo = max(int(spans[(batch * rows + row) * 2]), part * chunk);
    const int hi = min(int(spans[(batch * rows + row) * 2 + 1]), (part + 1) * chunk);
    const long slot = (long(site) * rows + row) * parts + part;
    const short2 at = Frag::get_coord();

    float top[2] = {-INFINITY, -INFINITY};
    float mass[2] = {0.0f, 0.0f};
    Frag::dtype_frag_t<float> acc[DF];
    OMLX_NAX_UNROLL
    for (int d = 0; d < DF; ++d) acc[d] = Frag::dtype_frag_t<float>(0);

    if (lo < hi) {
        const device T* qh = q + ((long(batch) * KVH + head) * 16 * rows + row) * D;
        const device T* kh = k + batch * k_strides[0] + head * k_strides[1];
        const device T* vh = v + batch * v_strides[0] + head * v_strides[1];
        const int kst = int(k_strides[2]);
        const int vst = int(v_strides[2]);
        Frag::dtype_frag_t<T> Q[DF];
        OMLX_NAX_UNROLL
        for (int d = 0; d < DF; ++d) Frag::load<T>(Q[d], qh + 16 * d, rows * D, Int<1>{});
        for (int page = lo; page < hi; page += 32) {
            const int held = hi - page;
            Frag::dtype_frag_t<float> S[2] = {
                Frag::dtype_frag_t<float>(0), Frag::dtype_frag_t<float>(0)};
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; ++d) {
                Frag::dtype_frag_t<T> K0, K1;
                Frag::load_rows<T>(K0, kh + long(page) * kst + 16 * d, kst, Int<1>{}, held);
                Frag::load_rows<T>(
                    K1, kh + long(page + 16) * kst + 16 * d, kst, Int<1>{}, held - 16);
                Frag::mma(S[0], S[1], Q[d], metal::false_type{}, K0, K1, metal::true_type{});
            }
            Frag::dtype_frag_t<T> P[2];
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float s[8];
                float best = -INFINITY;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const int key = (c >> 2) * 16 + at.x + (c & 3);
                    s[c] = key < held ? S[c >> 2][4 * i + (c & 3)] * scale : -INFINITY;
                    best = max(best, s[c]);
                }
                best = max(best, simd_shuffle_xor(best, ushort(1)));
                best = max(best, simd_shuffle_xor(best, ushort(8)));
                best = max(best, top[i]);
                const float keep = exp(top[i] - best);
                float sum = 0.0f;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const T p = T(exp(s[c] - best));
                    P[c >> 2][4 * i + (c & 3)] = p;
                    sum += float(p);
                }
                sum += simd_shuffle_xor(sum, ushort(1));
                sum += simd_shuffle_xor(sum, ushort(8));
                mass[i] = mass[i] * keep + sum;
                top[i] = best;
                OMLX_NAX_UNROLL
                for (int d = 0; d < DF; ++d) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) acc[d][4 * i + c] *= keep;
                }
            }
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; d += 2) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    Frag::dtype_frag_t<T> V0, V1;
                    const device T* vp = vh + long(page + 16 * f) * vst + 16 * d;
                    Frag::load_rows<T>(V0, vp, vst, Int<1>{}, held - 16 * f);
                    Frag::load_rows<T>(V1, vp + 16, vst, Int<1>{}, held - 16 * f);
                    Frag::mma(
                        acc[d], acc[d + 1], P[f], metal::false_type{}, V0, V1,
                        metal::false_type{});
                }
            }
        }
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            device float* to = o_part + (slot * 16 + at.y + 8 * i) * D + at.x;
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; ++d) {
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) to[16 * d + c] = acc[d][4 * i + c];
            }
        }
    }
    if (at.x == 0) {
        for (int i = 0; i < 2; ++i) {
            stats[(slot * 16 + at.y + 8 * i) * 2] = top[i];
            stats[(slot * 16 + at.y + 8 * i) * 2 + 1] = mass[i];
        }
    }
"""

_JOIN = """
    const uint d = thread_position_in_threadgroup.x;
    const int line = int(threadgroup_position_in_grid.y);
    const int site = int(threadgroup_position_in_grid.z);
    const int rows = params[3];
    const int parts = params[1];
    const int row = line / 16;
    const int lane = line % 16;
    const long first = (long(site) * rows + row) * parts;
    float top = -INFINITY;
    for (int p = 0; p < parts; ++p) top = max(top, stats[((first + p) * 16 + lane) * 2]);
    float mass = 0.0f, value = 0.0f;
    for (int p = 0; p < parts; ++p) {
        const long at = (first + p) * 16 + lane;
        if (stats[at * 2] == -INFINITY) continue;
        const float w = exp(stats[at * 2] - top);
        mass += w * stats[at * 2 + 1];
        value += w * o_part[at * D + d];
    }
    out[((long(site) * 16 + lane) * rows + row) * D + d] = T(value / mass);
"""


@functools.cache
def _kernels():
    return (
        mx.fast.metal_kernel(
            name="omlx_span_attention",
            input_names=["q", "k", "v", "spans", "params"],
            output_names=["o_part", "stats"],
            header=NAX_TILE_HEADER,
            source=_PARTIAL,
            ensure_row_contiguous=False,
        ),
        mx.fast.metal_kernel(
            name="omlx_span_attention_join",
            input_names=["o_part", "stats", "params"],
            output_names=["out"],
            source=_JOIN,
        ),
    )


def chunk_keys(keys: int, sites: int) -> int:
    budget = _UNITS_PER_CORE * (get_gpu_core_count() or 32)
    parts = max(1, min(budget // sites, -(-keys // 64)))
    return -(-keys // (parts * _PAGE)) * _PAGE


def available() -> bool:
    return mx.default_device() == mx.gpu and is_nax_available()


def fits(queries: mx.array, keys: mx.array) -> bool:
    return (
        available()
        and queries.shape[2] <= MAX_ROWS
        and queries.shape[1] == GROUP * keys.shape[1]
        and queries.shape[-1] % 32 == 0
        and queries.dtype == keys.dtype
        and queries.dtype in (mx.bfloat16, mx.float16)
    )


@functools.lru_cache(maxsize=16)
def query_spans(rows: tuple, length: int, window: int | None) -> mx.array:
    """Each query row's keys when batch row ``b`` holds ``rows[b]`` after the update."""
    spans = []
    for start, end in rows:
        ends = range(end - length + 1, end + 1)
        spans.append([(max(start, e - window) if window else start, e) for e in ends])
    return mx.array(spans, dtype=mx.int32)


def span_attention(queries, keys, values, scale: float, spans) -> mx.array:
    batch, heads, rows, width = queries.shape
    kv_heads, total = keys.shape[1], keys.shape[2]
    sites = batch * kv_heads
    chunk = chunk_keys(total, sites * rows)
    parts = -(-total // chunk)
    bits = struct.unpack("<i", struct.pack("<f", scale))[0]
    params = mx.array([chunk, parts, bits, rows], dtype=mx.int32)
    partial, join = _kernels()
    template = [("T", queries.dtype), ("D", width), ("KVH", kv_heads)]
    lines = sites * rows * parts * GROUP
    o_part, stats = partial(
        inputs=[mx.contiguous(queries), keys, values, spans, params],
        template=template,
        grid=(32 * rows, parts, sites),
        threadgroup=(32, 1, 1),
        output_shapes=[(lines, width), (lines, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return join(
        inputs=[o_part, stats, params],
        template=template[:2],
        grid=(width, GROUP * rows, sites),
        threadgroup=(width, 1, 1),
        output_shapes=[(batch, heads, rows, width)],
        output_dtypes=[queries.dtype],
    )[0]
