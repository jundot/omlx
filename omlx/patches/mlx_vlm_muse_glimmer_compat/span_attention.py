# SPDX-License-Identifier: Apache-2.0
"""Attention for a few query rows that each read one key span.

Eight or sixteen query heads share a key head. On tensor units (NAX) one simdgroup
takes sixteen of its queries, one or two rows, and a chunk of their keys, so each key
is read once for them, not once per query head. Other GPUs stage 32 keys at a time for
the heads of two rows and multiply with simdgroup matrices. Causality, a sliding window,
left padding and a shorter row are all the row's own ``[start, end)``, so no mask is
built or read. Bit ``i`` of a span's last number hides the key ``i``
places before the span's last key, for rows that are not each other's context. Chunks
keep their softmax maximum and sum, and a second launch joins them.
"""

from __future__ import annotations

import functools
import struct

import mlx.core as mx

from omlx.custom_kernels.launch import launches
from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.utils.hardware import get_gpu_core_count

GROUPS = (8, 16)
MAX_ROWS = 32
_PAGE = 32
_UNITS_PER_CORE = 10
_STAGED_UNITS_PER_CORE = 2
_STAGED_ROWS = 2
_VECTOR_LINES = 32
_SPLIT_ROWS = 8

_PARTIAL = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int DF = D / 16;
    const int lead = leads[threadgroup_position_in_grid.x];
    if (lead < 0) return;
    const int part = int(threadgroup_position_in_grid.y);
    const int site = int(threadgroup_position_in_grid.z);
    const int batch = site / KVH;
    const int head = site % KVH;
    const int rows = q_shape[2];
    const int chunk = params[0];
    const int parts = params[1];
    const float scale = as_type<float>(params[2]);
    const int first = (batch * rows + lead) * 4;
    const int bank = spans[first + 2];
    const bool pair = lead + 1 < rows && spans[first + 6] == bank;
    const short2 at = Frag::get_coord();
    int row[2], line[2], lo[2], hi[2], last[2], hidden[2];
    bool live[2];
    // Ordered single-row loads partition relative to the visible window.
    const int origin = params[6] ? spans[first] : 0;
    int begin = origin + (part + 1) * chunk, end = 0;
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        row[i] = lead + (at.y + 8 * i) / G;
        line[i] = (at.y + 8 * i) % G;
        live[i] = row[i] == lead || pair;
        const int span = first + (live[i] ? row[i] - lead : 0) * 4;
        last[i] = spans[span + 1] - 1;
        hidden[i] = spans[span + 3];
        lo[i] = max(int(spans[span]), origin + part * chunk);
        hi[i] = live[i] ? min(int(spans[span + 1]), origin + (part + 1) * chunk) : 0;
        if (lo[i] < hi[i]) {
            begin = min(begin, lo[i]);
            end = max(end, hi[i]);
        }
    }

    float top[2] = {-INFINITY, -INFINITY};
    float mass[2] = {0.0f, 0.0f};
    Frag::dtype_frag_t<float> acc[DF];
    OMLX_NAX_UNROLL
    for (int d = 0; d < DF; ++d) acc[d] = Frag::dtype_frag_t<float>(0);

    if (begin < end) {
        const device T* qh = q + (long(batch) * KVH + head) * G * rows * D + at.x;
        const device T* kh = k + bank * k_strides[0] + head * k_strides[1];
        const device T* vh = v + bank * v_strides[0] + head * v_strides[1];
        const int kst = int(k_strides[2]);
        const int vst = int(v_strides[2]);
        Frag::dtype_frag_t<T> Q[DF];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const device T* from = qh + (long(line[i]) * rows + (live[i] ? row[i] : lead)) * D;
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; ++d) {
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) Q[d][4 * i + c] = from[16 * d + c];
            }
        }
        for (int page = begin; page < end; page += 32) {
            // Each lane reads two rows per fragment. Only the last pages can branch.
            int column[4];
            OMLX_NAX_UNROLL
            for (int r = 0; r < 4; ++r) {
                int logical = page + at.y + 8 * r;
                column[r] = logical >= end ? 0 :
                    (params[5] && logical >= params[4]
                        ? int(columns[lead * params[5] + logical - params[4]])
                        : logical);
            }
            Frag::dtype_frag_t<float> S[2] = {
                Frag::dtype_frag_t<float>(0), Frag::dtype_frag_t<float>(0)};
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; ++d) {
                Frag::dtype_frag_t<T> K0, K1;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const int x = 16 * d + at.x + c;
                        K0[4 * i + c] = kh[long(column[i]) * kst + x];
                        K1[4 * i + c] = kh[long(column[i + 2]) * kst + x];
                    }
                }
                Frag::mma(S[0], S[1], Q[d], metal::false_type{}, K0, K1, metal::true_type{});
            }
            Frag::dtype_frag_t<T> P[2];
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float s[8];
                float best = -INFINITY;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const int key = page + (c >> 2) * 16 + at.x + (c & 3);
                    const bool seen = key >= lo[i] && key < hi[i] &&
                        !((hidden[i] >> clamp(last[i] - key, 0, 31)) & 1);
                    s[c] = seen ? S[c >> 2][4 * i + (c & 3)] * scale : -INFINITY;
                    best = max(best, s[c]);
                }
                best = max(best, simd_shuffle_xor(best, ushort(1)));
                best = max(best, simd_shuffle_xor(best, ushort(8)));
                best = max(best, top[i]);
                const bool seen = best > -INFINITY;
                const float keep = seen ? exp(top[i] - best) : 1.0f;
                float sum = 0.0f;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 8; ++c) {
                    const T p = seen ? T(exp(s[c] - best)) : T(0);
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
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const device T* vp = vh + long(column[2 * f + i]) * vst + 16 * d + at.x;
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            V0[4 * i + c] = vp[c];
                            V1[4 * i + c] = vp[c + 16];
                        }
                    }
                    Frag::mma(
                        acc[d], acc[d + 1], P[f], metal::false_type{}, V0, V1,
                        metal::false_type{});
                }
            }
        }
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            if (!live[i]) continue;
            const long slot = (long(site) * rows + row[i]) * parts + part;
            device float* to = o_part + (slot * G + line[i]) * D + at.x;
            OMLX_NAX_UNROLL
            for (int d = 0; d < DF; ++d) {
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) to[16 * d + c] = acc[d][4 * i + c];
            }
        }
    }
    if (at.x == 0) {
        for (int i = 0; i < 2; ++i) {
            if (!live[i]) continue;
            const long slot = (long(site) * rows + row[i]) * parts + part;
            stats[(slot * G + line[i]) * 2] = top[i];
            stats[(slot * G + line[i]) * 2 + 1] = mass[i];
        }
    }
"""

_STAGED_HEADER = """
#define OMLX_UNROLL _Pragma("clang loop unroll(full)")
"""

_STAGED_PARTIAL = """
    using Wide = simdgroup_matrix<float, 8, 8>;
    using Tile = simdgroup_matrix<T, 8, 8>;
    constexpr int DH = D / 2;
    constexpr int DF = DH / 8;
    constexpr int LD = D + 8;
    constexpr int VECTORS = D / (2 * G);
    const int lane = int(thread_index_in_simdgroup);
    const int group = int(simdgroup_index_in_threadgroup);
    const int thread_id = int(thread_position_in_threadgroup.x);
    const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const int side = (group % 2) * DH;
    const int lead = leads[threadgroup_position_in_grid.x];
    const int line = lead * G + group / 2 * 8 + fm;
    const int part = int(threadgroup_position_in_grid.y);
    const int site = int(threadgroup_position_in_grid.z);
    const int batch = site / KVH;
    const int head = site % KVH;
    const int rows = q_shape[2];
    const int total = k_shape[2];
    const int chunk = params[0];
    const int parts = params[1];
    const float scale = as_type<float>(params[2]);
    if (lead < 0) return;
    const int first = (batch * rows + lead) * 4;
    const int bank = spans[first + 2];
    const bool pair = lead + 1 < rows && spans[first + 6] == bank;
    const bool live = line < G * (lead + 1) || pair;
    const int row = live ? line / G : lead;
    const int lo = spans[(batch * rows + row) * 4];
    const int hi = spans[(batch * rows + row) * 4 + 1];
    const int hidden = spans[(batch * rows + row) * 4 + 3];
    const int opens = pair ? min(int(spans[first]), int(spans[first + 4])) : int(spans[first]);
    const int begin = max(part * chunk, opens / 32 * 32);
    const int end = min((part + 1) * chunk, int(spans[first + (pair ? 5 : 1)]));
    const long slot = (long(site) * rows + row) * parts + part;
    const device T* qh = q + batch * q_strides[0] +
        (head * G + line % G) * q_strides[1] + row * q_strides[2] + side + fn;
    const device T* kh = k + bank * k_strides[0] + head * k_strides[1];
    const device T* vh = v + bank * v_strides[0] + head * v_strides[1];
    const long kst = k_strides[2];
    const long vst = v_strides[2];
    threadgroup T stage[32 * (LD > 128 ? LD : 128)];

    Tile Q[DF];
    Wide acc[DF];
    OMLX_UNROLL
    for (int d = 0; d < DF; ++d) {
        Q[d].thread_elements()[0] = qh[8 * d];
        Q[d].thread_elements()[1] = qh[8 * d + 1];
        acc[d] = Wide(0.0f);
    }
    float top = -INFINITY;
    float mass = 0.0f;
    const int put = thread_id * VECTORS;
    for (int page = begin; page < end; page += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        OMLX_UNROLL
        for (int e = 0; e < VECTORS; ++e) {
            const int key = (put + e) / (D / 4);
            const int at = (put + e) % (D / 4) * 4;
            *(threadgroup vec<T, 4>*)(stage + key * LD + at) = page + key < total
                ? *(const device vec<T, 4>*)(kh + (page + key) * kst + at)
                : vec<T, 4>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Wide S[4];
        OMLX_UNROLL
        for (int f = 0; f < 4; ++f) {
            S[f] = Wide(0.0f);
            OMLX_UNROLL
            for (int d = 0; d < DF; ++d) {
                Tile K;
                const threadgroup T* from = stage + (8 * f + fn) * LD + side + 8 * d + fm;
                K.thread_elements()[0] = from[0];
                K.thread_elements()[1] = from[LD];
                simdgroup_multiply_accumulate(S[f], Q[d], K, S[f]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float2* halves = (threadgroup float2*)stage;
        OMLX_UNROLL
        for (int f = 0; f < 4; ++f)
            halves[(group * 4 + f) * 32 + lane] =
                float2(S[f].thread_elements()[0], S[f].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 s[4];
        OMLX_UNROLL
        for (int f = 0; f < 4; ++f)
            s[f] = scale * (halves[(group * 4 + f) * 32 + lane] +
                            halves[((group ^ 1) * 4 + f) * 32 + lane]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        OMLX_UNROLL
        for (int e = 0; e < VECTORS; ++e) {
            const int key = (put + e) / (D / 4);
            const int at = (put + e) % (D / 4) * 4;
            *(threadgroup vec<T, 4>*)(stage + key * LD + at) = page + key < total
                ? *(const device vec<T, 4>*)(vh + (page + key) * vst + at)
                : vec<T, 4>(0);
        }
        if (page < lo || page + 64 > hi) {
            OMLX_UNROLL
            for (int f = 0; f < 4; ++f) {
                const int2 key = page + 8 * f + fn + int2(0, 1);
                const int2 off = (int2(hidden) >> clamp(hi - 1 - key, 0, 31)) & 1;
                s[f] = select(float2(-INFINITY), s[f], key >= lo && key < hi && off == 0);
            }
        }
        float best = -INFINITY;
        OMLX_UNROLL
        for (int f = 0; f < 4; ++f) best = max(best, max(s[f].x, s[f].y));
        best = max(best, simd_shuffle_xor(best, ushort(1)));
        best = max(best, simd_shuffle_xor(best, ushort(8)));
        best = max(best, top);
        const bool seen = best > -INFINITY;
        const float keep = top > -INFINITY ? exp(top - best) : 0.0f;
        float sum = 0.0f;
        OMLX_UNROLL
        for (int f = 0; f < 4; ++f) {
            const float2 p = seen ? exp(s[f] - best) : float2(0.0f);
            sum += p.x + p.y;
            S[f].thread_elements()[0] = p.x;
            S[f].thread_elements()[1] = p.y;
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        mass = mass * keep + sum;
        top = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        OMLX_UNROLL
        for (int d = 0; d < DF; ++d) {
            acc[d].thread_elements()[0] *= keep;
            acc[d].thread_elements()[1] *= keep;
            OMLX_UNROLL
            for (int f = 0; f < 4; ++f) {
                Tile V;
                const threadgroup T* from = stage + (8 * f + fm) * LD + side + 8 * d + fn;
                V.thread_elements()[0] = from[0];
                V.thread_elements()[1] = from[1];
                simdgroup_multiply_accumulate(acc[d], S[f], V, acc[d]);
            }
        }
    }
    if (live) {
        device float* to = o_part + (slot * G + line % G) * D + side + fn;
        OMLX_UNROLL
        for (int d = 0; d < DF; ++d) {
            to[8 * d] = acc[d].thread_elements()[0];
            to[8 * d + 1] = acc[d].thread_elements()[1];
        }
        if (fn == 0 && side == 0) {
            stats[(slot * G + line % G) * 2] = top;
            stats[(slot * G + line % G) * 2 + 1] = mass;
        }
    }
"""

_JOIN = """
    const uint d = thread_position_in_threadgroup.x;
    const int line = int(threadgroup_position_in_grid.y);
    const int site = int(threadgroup_position_in_grid.z);
    const int rows = params[3];
    const int parts = params[1];
    const int row = line / G;
    const int lane = line % G;
    const long first = (long(site) * rows + row) * parts;
    float top = -INFINITY;
    for (int p = 0; p < parts; ++p) top = max(top, stats[((first + p) * G + lane) * 2]);
    float mass = 0.0f, value = 0.0f;
    for (int p = 0; p < parts; ++p) {
        const long at = (first + p) * G + lane;
        if (stats[at * 2] == -INFINITY) continue;
        const float w = exp(stats[at * 2] - top);
        mass += w * stats[at * 2 + 1];
        value += w * o_part[at * D + d];
    }
    STORE
"""

_BY_HEAD = "out[((long(site) * G + lane) * rows + row) * D + d] = T(value / mass);"
_GATED_BY_ROW = """
    const long at = ((long(site / KVH) * rows + row) * KVH * G + site % KVH * G + lane) * D + d;
    out[at] = T(value / mass / (1.0f + exp(-float(gate[at]))));
"""


@functools.cache
def _kernels(staged: bool, gated: bool):
    return (
        mx.fast.metal_kernel(
            name="omlx_span_attention" + ("_staged" if staged else ""),
            input_names=["q", "k", "v", "spans", "params", "leads", "columns"],
            output_names=["o_part", "stats"],
            header=_STAGED_HEADER if staged else NAX_TILE_HEADER,
            source=_STAGED_PARTIAL if staged else _PARTIAL,
            ensure_row_contiguous=False,
        ),
        mx.fast.metal_kernel(
            name="omlx_span_attention_join" + ("_gated" if gated else ""),
            input_names=["o_part", "stats", "params"] + ["gate"] * gated,
            output_names=["out"],
            source=_JOIN.replace("STORE", _GATED_BY_ROW if gated else _BY_HEAD),
        ),
    )


def chunk_keys(keys: int, sites: int, units_per_core: int = _UNITS_PER_CORE) -> int:
    budget = units_per_core * (get_gpu_core_count() or 32)
    parts = max(1, min(budget // sites, -(-keys // 64)))
    return -(-keys // (parts * _PAGE)) * _PAGE


def available() -> bool:
    return mx.default_device() == mx.gpu and is_nax_available()


def takes(heads: int, kv_heads: int, width: int, dtype: mx.Dtype) -> bool:
    """Whether the kernels take this head layout, width and dtype on this GPU."""
    return (
        mx.default_device() == mx.gpu
        and heads / kv_heads in GROUPS
        and width % 32 == 0
        and dtype in (mx.bfloat16, mx.float16)
        and (is_nax_available() or _staged_launches(kv_heads, width, dtype))
    )


def reads(queries: mx.array, keys: mx.array) -> bool:
    """``takes`` for projected queries and the keys they read."""
    _, heads, _, width = queries.shape
    return queries.dtype == keys.dtype and takes(
        heads, keys.shape[1], width, keys.dtype
    )


def _staged_launches(kv_heads: int, width: int, dtype) -> bool:
    def launch():
        queries = mx.zeros((1, 16 * kv_heads, 1, width), dtype=dtype)
        keys = mx.zeros((1, kv_heads, _PAGE, width), dtype=dtype)
        spans = query_spans(((0, _PAGE),), 1, None)
        return span_attention(queries, keys, keys, 1.0, spans)

    return launches(("span_attention", kv_heads, width, dtype), launch)


def fits(queries: mx.array, keys: mx.array, window: int | None = None) -> bool:
    batch, _, rows, _ = queries.shape
    return (
        rows <= MAX_ROWS
        and (available() or _stock_is_slower(batch, rows, keys.shape[2], window))
        and reads(queries, keys)
    )


def _stock_is_slower(batch: int, rows: int, keys: int, window: int | None) -> bool:
    # mlx: the split SDPA kernel takes 8 rows, no window and no ranges per row.
    windowed = rows * GROUPS[-1] > _VECTOR_LINES and keys > (window or keys)
    return batch > 1 or rows > _SPLIT_ROWS or windowed


@functools.lru_cache(maxsize=16)
def query_spans(rows: tuple, length: int, window: int | None) -> mx.array:
    """Each query row's keys when batch row ``b`` holds ``rows[b]`` after the update.

    A span is the first key, the key after the last, the batch row of the keys and 0.
    """
    spans = []
    for bank, (start, end) in enumerate(rows):
        ends = range(end - length + 1, end + 1)
        spans.append(
            [(max(start, e - window) if window else start, e, bank, 0) for e in ends]
        )
    return mx.array(spans, dtype=mx.int32)


@functools.lru_cache(maxsize=16)
def _every(rows: int, step: int) -> mx.array:
    return mx.arange(0, rows, step, dtype=mx.int32)


def span_attention(
    queries,
    keys,
    values,
    scale: float,
    spans,
    leads=None,
    gate=None,
    *,
    ordered=None,
    columns=None,
) -> mx.array:
    """Attend each query row to its span.

    One batch of queries may read several batches of keys. ``leads`` then names the
    rows that start a pair reading the same keys, padded with ``-1``. With a ``gate``,
    ``(batch, rows, heads * width)``, the output has its shape, times its sigmoid.
    """
    batch, heads, rows, width = queries.shape
    kv_heads, total = keys.shape[1], keys.shape[2]
    sites = batch * kv_heads
    group = heads // kv_heads
    staged = not is_nax_available()
    tall = _STAGED_ROWS if staged else GROUPS[-1] // group
    if leads is None or tall == 1:
        leads = _every(rows, tall)
    groups = int(leads.shape[0])
    units = _STAGED_UNITS_PER_CORE if staged else _UNITS_PER_CORE
    total, cut, stride = ordered or (total, 0, 0)
    chunk = chunk_keys(total, sites * groups, units)
    parts = -(-total // chunk)
    bits = struct.unpack("<i", struct.pack("<f", scale))[0]
    params = mx.array(
        [chunk, parts, bits, rows, cut, stride, int(ordered is not None)],
        dtype=mx.int32,
    )
    partial, join = _kernels(staged, gate is not None)
    threads = 16 * group if staged else 32
    template = [("T", queries.dtype), ("D", width), ("G", group), ("KVH", kv_heads)]
    lines = sites * rows * parts * group
    queries = queries if staged else mx.contiguous(queries)
    o_part, stats = partial(
        inputs=[
            queries,
            keys,
            values,
            spans,
            params,
            leads,
            leads if columns is None else columns,
        ],
        template=template,
        grid=(threads * groups, parts, sites),
        threadgroup=(threads, 1, 1),
        output_shapes=[(lines, width), (lines, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    by_head = (batch, heads, rows, width)
    return join(
        inputs=[o_part, stats, params] + ([] if gate is None else [gate]),
        template=template,
        grid=(width, group * rows, sites),
        threadgroup=(width, 1, 1),
        output_shapes=[by_head if gate is None else gate.shape],
        output_dtypes=[queries.dtype],
    )[0]
