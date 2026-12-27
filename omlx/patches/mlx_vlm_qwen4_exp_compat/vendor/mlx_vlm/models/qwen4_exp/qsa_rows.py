# SPDX-License-Identifier: Apache-2.0
"""Sparse attention that reads each query row's selected blocks in place.

``select_blocks`` scores the pooled blocks and keeps the best of every row,
``attend_blocks`` attends to them. A row's bits depend on that row alone, so a
decode step and a verify window of any length agree.

A simdgroup serves the eight query heads of one key/value head for one row.
Key and value rows go from device memory straight into 8x8 fragments: the
head dimension is permuted so that every lane reads one contiguous run.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.custom_kernels.fragments import HEADER, LANE, operand
from omlx.patches import live_rows

RATIO = 4
_HEADS = 8
_KV_HEADS = 2
_DIM = 256
_DECODE_SPLITS = 32
_SELECT_THREADS = 512
_PART_BLOCKS = 12288

_SCORE = """
    const uint block = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const device vec<T, 4>* key = (const device vec<T, 4>*)(pooled + (size_t)block * DIM);
    float score = 0;
    for (uint h = 0; h < HEADS; h++) {
        const device vec<T, 4>* query =
            (const device vec<T, 4>*)(queries + ((size_t)h * queries_shape[2] + row) * DIM);
        float sum = 0;
        for (uint i = 0; i < DIM / 4; i++) sum += dot(float4(query[i]), float4(key[i]));
        score += max(sum, 0.0f);
    }
    scores[(size_t)row * scores_width[0] + block] = score;
"""

_SELECT_PART = """
    const uint row = threadgroup_position_in_grid.y, width = scores_shape[1];
    const uint part = SPLIT ? threadgroup_position_in_grid.x : 0;
    const uint parts = SPLIT ? threadgroups_per_grid.x : 1;
    const uint part_blocks = (width + parts - 1) / parts, first = part * part_blocks;
    const uint blocks = min(min(width, (uint(first_seen[0]) + row) / RATIO) - first, part_blocks);
    const device uint* bits = (const device uint*)scores + (size_t)row * width + first;
    const auto key = [&](uint i) { return bits[i] & 0x7fffffffu; };
    const auto block = [&](uint i) { return first + i; };
    device uint* out = selected + ((size_t)row * parts + part) * TOPK;
"""

_SELECT_MERGE = """
    const uint row = threadgroup_position_in_grid.y;
    const uint blocks = candidates_shape[1];
    const device uint* bits = (const device uint*)scores + (size_t)row * scores_shape[1];
    const device uint* from = candidates + (size_t)row * blocks;
    const auto key = [&](uint i) { return bits[from[i]] & 0x7fffffffu; };
    const auto block = [&](uint i) { return from[i]; };
    device uint* out = selected + (size_t)row * TOPK;
"""

_SELECT = """
    constexpr uint BINS = 2048, GROUPS = THREADS / 32, OWNED = BINS / THREADS;
    const uint thread_id = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
    const uint chunk = (blocks + THREADS - 1) / THREADS * 32;
    const uint begin = group * chunk + lane, end = min(blocks, (group + 1) * chunk);
    threadgroup atomic_uint bins[BINS];
    threadgroup uint sums[GROUPS + 2];
    uint prefix = 0, wanted = TOPK;
    for (int shift = 20; shift >= -2; shift -= 11) {
        const uint low = uint(max(shift, 0)), digits = shift < 0 ? 9 : 11;
        for (uint i = thread_id; i < BINS; i += THREADS)
            atomic_store_explicit(&bins[i], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = begin; i < end; i += 32)
            if (shift == 20 || key(i) >> (low + digits) == prefix)
                atomic_fetch_add_explicit(
                    &bins[key(i) >> low & ((1u << digits) - 1)], 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint counts[OWNED], owned = 0;
        for (uint i = 0; i < OWNED; i++) {
            counts[i] = atomic_load_explicit(
                &bins[BINS - 1 - thread_id * OWNED - i], memory_order_relaxed);
            owned += counts[i];
        }
        const uint total = simd_sum(owned);
        if (lane == 0) sums[group] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = simd_prefix_exclusive_sum(owned);
        for (uint i = 0; i < group; i++) above += sums[i];
        if (above < wanted && wanted <= above + owned)
            for (uint i = 0; i < OWNED; i++) {
                if (above + counts[i] >= wanted) {
                    sums[GROUPS] = prefix << digits | (BINS - 1 - thread_id * OWNED - i);
                    sums[GROUPS + 1] = wanted - above;
                    break;
                }
                above += counts[i];
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = sums[GROUPS];
        wanted = sums[GROUPS + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint higher = 0, ties = 0;
    for (uint i = begin; i < end; i += 32) {
        higher += key(i) > prefix;
        ties += key(i) == prefix;
    }
    const uint group_higher = simd_sum(higher), group_ties = simd_sum(ties);
    if (lane == 0) {
        sums[group] = group_higher;
        atomic_store_explicit(&bins[group], group_ties, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint skipped = 0;
    for (uint i = 0; i < GROUPS; i++)
        skipped += atomic_load_explicit(&bins[i], memory_order_relaxed);
    skipped -= wanted;
    uint slot = 0, tie = 0;
    for (uint i = 0; i < group; i++) {
        slot += sums[i];
        tie += atomic_load_explicit(&bins[i], memory_order_relaxed);
    }
    slot += tie > skipped ? tie - skipped : 0;
    for (uint i = begin - lane; i < end; i += 32) {
        const uint at = i + lane, value = at < end ? key(at) : 0;
        const uint tied = at < end && value == prefix;
        const uint tie_rank = tie + simd_prefix_exclusive_sum(tied);
        const uint hit = at < end && (value > prefix || (tied && tie_rank >= skipped));
        const uint rank = slot + simd_prefix_exclusive_sum(hit);
        if (hit) out[rank] = block(at);
        slot += simd_sum(hit);
        tie += simd_sum(tied);
    }
"""

_DENSE_KV_INIT = """
    const device ushort* key = (const device ushort*)keys + (size_t)kv * keys_strides[1] + 32 * r;
    const device ushort* value =
        (const device ushort*)values + (size_t)kv * values_strides[1] + 64 * c;
"""

_DENSE_K_DOT = """
            const device uint4* k =
                (const device uint4*)(key + ((size_t)block * RATIO + token.x) * keys_strides[2]);
            s[g] = 0;
            UNROLL for (int i = 0; i < 4; i++) {
                const uint4 even = k[i], odd = k[keys_strides[2] / 8 + i];
                UNROLL for (int j = 0; j < 4; j++) {
                    const vec<W, 2> x = pair<T, W>(even[j]), y = pair<T, W>(odd[j]);
                    mma<W, W>(s[g], q[8 * i + 2 * j], vec<W, 2>(x.x, y.x));
                    mma<W, W>(s[g], q[8 * i + 2 * j + 1], vec<W, 2>(x.y, y.y));
                }
            }
"""

_DENSE_V_ACCUM = """
            const device uint4* v = (const device uint4*)(value + (size_t)token * values_strides[2]);
            UNROLL for (int i = 0; i < 8; i++) {
                const uint4 word = v[i];
                UNROLL for (int j = 0; j < 4; j++)
                    mma<float, W>(o[4 * i + j], s[g], ranged<T, W>(word[j]));
            }
"""

_AFFINE_HEADER = HEADER + """
template <typename T, typename W>
inline vec<W, 2> affine_pair(float a, float b) {
    return pair<T, W>(as_type<uint>(vec<T, 2>(T(a), T(b))));
}

template <typename T, typename W>
inline vec<W, 2> affine_ranged(float a, float b) {
    return ranged<T, W>(as_type<uint>(vec<T, 2>(T(a), T(b))));
}
"""

_AFFINE_KV_INIT = """
    const device uint* kwp = (const device uint*)kw + (size_t)kv * kw_strides[1] + (size_t)r * BITS;
    const device T* ksp = (const device T*)ks + (size_t)kv * ks_strides[1] + (r >> 1);
    const device T* kbp = (const device T*)kb + (size_t)kv * kb_strides[1] + (r >> 1);
    const device uint* vwp = (const device uint*)vw + (size_t)kv * vw_strides[1] + (size_t)c * (2 * BITS);
    const device T* vsp = (const device T*)vs + (size_t)kv * vs_strides[1] + c;
    const device T* vbp = (const device T*)vb + (size_t)kv * vb_strides[1] + c;
    const size_t kwl = kw_strides[2], ksl = ks_strides[2], kbl = kb_strides[2];
    const size_t vwl = vw_strides[2], vsl = vs_strides[2], vbl = vb_strides[2];
"""

_AFFINE_K_DOT = """
            const size_t k0 = (size_t)min(block * RATIO + token.x, seen - 1);
            const size_t k1 = (size_t)min(block * RATIO + token.y, seen - 1);
            const float se = float(ksp[k0 * ksl]), be = float(kbp[k0 * kbl]);
            const float so = float(ksp[k1 * ksl]), bo = float(kbp[k1 * kbl]);
            const device uint4* ke = (const device uint4*)(kwp + k0 * kwl);
            const device uint4* ko = (const device uint4*)(kwp + k1 * kwl);
            s[g] = 0;
            if (BITS == 4) {
                const uint4 we = ke[0], wo = ko[0];
                UNROLL for (int i = 0; i < 4; i++) {
                    const uint ew = we[i], ow = wo[i];
                    UNROLL for (int j = 0; j < 4; j++) {
                        const float2 ef = float2((ew >> (8 * j)) & 15u, (ew >> (8 * j + 4)) & 15u) * se + be;
                        const float2 of = float2((ow >> (8 * j)) & 15u, (ow >> (8 * j + 4)) & 15u) * so + bo;
                        const vec<W, 2> x = affine_pair<T, W>(ef.x, ef.y);
                        const vec<W, 2> y = affine_pair<T, W>(of.x, of.y);
                        mma<W, W>(s[g], q[8 * i + 2 * j], vec<W, 2>(x.x, y.x));
                        mma<W, W>(s[g], q[8 * i + 2 * j + 1], vec<W, 2>(x.y, y.y));
                    }
                }
            } else {
                UNROLL for (int p = 0; p < 2; p++) {
                    const uint4 we = ke[p], wo = ko[p];
                    UNROLL for (int w = 0; w < 4; w++) {
                        const float4 ef = float4(as_type<uchar4>(we[w])) * se + be;
                        const float4 of = float4(as_type<uchar4>(wo[w])) * so + bo;
                        const vec<W, 2> x0 = affine_pair<T, W>(ef.x, ef.y);
                        const vec<W, 2> y0 = affine_pair<T, W>(of.x, of.y);
                        const vec<W, 2> x1 = affine_pair<T, W>(ef.z, ef.w);
                        const vec<W, 2> y1 = affine_pair<T, W>(of.z, of.w);
                        const int base = 16 * p + 4 * w;
                        mma<W, W>(s[g], q[base], vec<W, 2>(x0.x, y0.x));
                        mma<W, W>(s[g], q[base + 1], vec<W, 2>(x0.y, y0.y));
                        mma<W, W>(s[g], q[base + 2], vec<W, 2>(x1.x, y1.x));
                        mma<W, W>(s[g], q[base + 3], vec<W, 2>(x1.y, y1.y));
                    }
                }
            }
"""

_AFFINE_V_ACCUM = """
            const float sv = float(vsp[(size_t)token * vsl]), bv = float(vbp[(size_t)token * vbl]);
            const device uint4* vp = (const device uint4*)(vwp + (size_t)token * vwl);
            if (BITS == 4) {
                UNROLL for (int p = 0; p < 2; p++) {
                    const uint4 vw4 = vp[p];
                    UNROLL for (int w = 0; w < 4; w++) {
                        const uint bits = vw4[w];
                        const int base = 16 * p + 4 * w;
                        UNROLL for (int j = 0; j < 4; j++) {
                            const float2 vf = float2((bits >> (8 * j)) & 15u, (bits >> (8 * j + 4)) & 15u) * sv + bv;
                            mma<float, W>(o[base + j], s[g], affine_ranged<T, W>(vf.x, vf.y));
                        }
                    }
                }
            } else {
                UNROLL for (int p = 0; p < 4; p++) {
                    const uint4 vw4 = vp[p];
                    UNROLL for (int w = 0; w < 4; w++) {
                        const float4 vf = float4(as_type<uchar4>(vw4[w])) * sv + bv;
                        const int base = 8 * p + 2 * w;
                        mma<float, W>(o[base], s[g], affine_ranged<T, W>(vf.x, vf.y));
                        mma<float, W>(o[base + 1], s[g], affine_ranged<T, W>(vf.z, vf.w));
                    }
                }
            }
"""

_ATTEND_BODY = LANE + """
    constexpr int STEP = 2 * FRAGMENTS, STEPS = TOPK / STEP + 1;
    constexpr int STEPS_A_SPLIT = (STEPS + SPLITS - 1) / SPLITS;
    const int split = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y, kv = threadgroup_position_in_grid.z;
    const int seen = first_seen[0] + row, complete = seen / RATIO, tail = seen % RATIO;
    const int blocks = min(TOPK, complete), slots = blocks + (tail > 0);
    const device uint* list = selected + (size_t)row * TOPK;
    const device ushort* query = (const device ushort*)queries
        + (size_t)(8 * kv + r) * queries_strides[1] + (size_t)row * queries_strides[2] + 64 * c;
@KV_INIT@    vec<W, 2> q[32];
    float2 o[32];
    UNROLL for (int f = 0; f < 32; f++) {
        q[f] = pair<T, W>(uint(query[f]) | uint(query[32 + f]) << 16);
        o[f] = 0;
    }
    float top = -INFINITY, sum = 0;
    const int stop = min(slots, (split + 1) * STEPS_A_SPLIT * STEP);
    for (int at = split * STEPS_A_SPLIT * STEP; at < stop; at += STEP) {
        float2 s[FRAGMENTS];
        float best = -INFINITY;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            const int slot = at + 2 * g + (c >> 1);
            const int block = slot < blocks ? int(list[slot]) : slot < slots ? complete : 0;
            const int2 token = 2 * (c & 1) + int2(0, 1);
@K_DOT@            const bool2 visible = bool2(slot < blocks) || (bool2(slot < slots) && token < tail);
            s[g] = select(float2(-INFINITY), s[g] * scale[0], visible);
            best = max(best, max(s[g].x, s[g].y));
        }
        best = max(best, simd_shuffle_xor(best, 1));
        best = max(top, max(best, simd_shuffle_xor(best, 8)));
        const float decay = fast::exp(top - best);
        top = best;
        float part = 0;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            s[g] = fast::exp(s[g] - top);
            part += s[g].x + s[g].y;
        }
        part += simd_shuffle_xor(part, 1);
        sum = sum * decay + part + simd_shuffle_xor(part, 8);
        UNROLL for (int f = 0; f < 32; f++) o[f] *= decay;
        UNROLL for (int g = 0; g < FRAGMENTS; g++) {
            const int slot = at + 2 * g + (r >> 2);
            const int block = slot < blocks ? int(list[slot]) : slot < slots ? complete : 0;
            const int token = min(block * RATIO + (r & 3), seen - 1);
@V_ACCUM@        }
    }
"""

_ATTEND = (
    _ATTEND_BODY.replace("@KV_INIT@", _DENSE_KV_INIT)
    .replace("@K_DOT@", _DENSE_K_DOT)
    .replace("@V_ACCUM@", _DENSE_V_ACCUM)
)
_ATTEND_AFFINE = (
    _ATTEND_BODY.replace("@KV_INIT@", _AFFINE_KV_INIT)
    .replace("@K_DOT@", _AFFINE_K_DOT)
    .replace("@V_ACCUM@", _AFFINE_V_ACCUM)
)

_STORE_ROW = """
    device T* out = output + ((size_t)row * HEADS * KV_HEADS + 8 * kv + r) * 256 + 64 * c;
    UNROLL for (int f = 0; f < 32; f++) {
        const float2 x = o[f] / sum * RANGE<T, W>;
        out[2 * f] = T(x.x);
        out[2 * f + 1] = T(x.y);
    }
"""

_STORE_SPLIT = """
    const size_t part = (((size_t)row * KV_HEADS + kv) * SPLITS + split) * 8 + r;
    device float* out = parts + part * 256 + 64 * c;
    UNROLL for (int f = 0; f < 32; f++) {
        out[2 * f] = o[f].x * RANGE<T, W>;
        out[2 * f + 1] = o[f].y * RANGE<T, W>;
    }
    if (c == 0) {
        tops[2 * part] = top;
        tops[2 * part + 1] = sum;
    }
"""

_COMBINE = """
    const uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
    const uint head = thread_position_in_grid.z;
    const size_t part = ((size_t)row * KV_HEADS + head / 8) * SPLITS * 8 + head % 8;
    float top = -INFINITY, sum = 0, total = 0;
    for (uint i = 0; i < SPLITS; i++) top = max(top, tops[2 * (part + 8 * i)]);
    for (uint i = 0; i < SPLITS; i++) {
        const size_t at = part + 8 * i;
        const float weight = fast::exp(tops[2 * at] - top);
        sum += weight * tops[2 * at + 1];
        total += weight * parts[at * 256 + d];
    }
    output[((size_t)row * HEADS * KV_HEADS + head) * 256 + d] = T(total / sum);
"""


def _kernel(name, inputs, outputs, source, row, header="", contiguous=True):
    return live_rows.kernel(
        name=f"omlx_qwen4_qsa_rows_{name}",
        input_names=inputs,
        output_names=outputs,
        source=source,
        header=header,
        row=f"int({row}.y)",
        rows=live_rows.grid_rows(1),
        ensure_row_contiguous=contiguous,
    )


_ATTEND_INPUTS = ["queries", "keys", "values", "selected", "first_seen", "scale"]
_ATTEND_AFFINE_INPUTS = [
    "queries",
    "kw",
    "ks",
    "kb",
    "vw",
    "vs",
    "vb",
    "selected",
    "first_seen",
    "scale",
]
_score = _kernel(
    "score",
    ["queries", "pooled", "scores_width"],
    ["scores"],
    _SCORE,
    "thread_position_in_grid",
)
_select = _kernel(
    "select",
    ["scores", "first_seen"],
    ["selected"],
    _SELECT_PART + _SELECT,
    "threadgroup_position_in_grid",
)
_select_merge = _kernel(
    "select_merge",
    ["scores", "candidates"],
    ["selected"],
    _SELECT_MERGE + _SELECT,
    "threadgroup_position_in_grid",
)
_attend = _kernel(
    "attend",
    _ATTEND_INPUTS,
    ["output"],
    _ATTEND + _STORE_ROW,
    "threadgroup_position_in_grid",
    HEADER,
    contiguous=False,
)
_attend_split = _kernel(
    "attend_split",
    _ATTEND_INPUTS,
    ["parts", "tops"],
    _ATTEND + _STORE_SPLIT,
    "threadgroup_position_in_grid",
    HEADER,
    contiguous=False,
)
_attend_affine = _kernel(
    "attend_affine",
    _ATTEND_AFFINE_INPUTS,
    ["output"],
    _ATTEND_AFFINE + _STORE_ROW,
    "threadgroup_position_in_grid",
    _AFFINE_HEADER,
    contiguous=False,
)
_attend_affine_split = _kernel(
    "attend_affine_split",
    _ATTEND_AFFINE_INPUTS,
    ["parts", "tops"],
    _ATTEND_AFFINE + _STORE_SPLIT,
    "threadgroup_position_in_grid",
    _AFFINE_HEADER,
    contiguous=False,
)
_combine = _kernel(
    "combine", ["parts", "tops"], ["output"], _COMBINE, "thread_position_in_grid"
)


def takes(heads: int, kv_heads: int, dim: int, ratio: int, dtype: mx.Dtype) -> bool:
    """Whether ``attend_blocks`` is built for this attention."""
    return (heads, kv_heads, dim, ratio) == (
        _HEADS * _KV_HEADS,
        _KV_HEADS,
        _DIM,
        RATIO,
    ) and dtype in (mx.bfloat16, mx.float16)


def select_blocks(
    index_queries: mx.array, pooled: mx.array, past: int, topk: int
) -> mx.array:
    """The ``topk`` best complete blocks of each row, ascending: [rows, topk].

    ``index_queries`` is [1, heads, rows, dim], ``pooled`` [1, blocks, dim].
    Row ``i`` sees ``past + i + 1`` tokens, more than ``topk`` blocks of them.
    """
    _, heads, rows, dim = index_queries.shape
    blocks = (past + rows) // RATIO
    scores = _score(
        inputs=[index_queries, pooled, mx.array([blocks], dtype=mx.uint32)],
        template=[
            ("T", index_queries.dtype),
            ("HEADS", heads),
            ("DIM", dim),
        ],
        grid=(blocks, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.float32],
    )[0]
    # Invariant: every part holds at least topk full blocks.
    parts = max(1, blocks // max(_PART_BLOCKS, 2 * topk))
    launch = {
        "threadgroup": (_SELECT_THREADS, 1, 1),
        "output_dtypes": [mx.uint32],
    }
    selected = _select(
        inputs=[scores, mx.array([past + 1], dtype=mx.int32)],
        template=[
            ("TOPK", topk),
            ("RATIO", RATIO),
            ("THREADS", _SELECT_THREADS),
            ("SPLIT", parts > 1),
        ],
        grid=(_SELECT_THREADS * parts, rows, 1),
        output_shapes=[(rows, parts * topk)],
        **launch,
    )[0]
    if parts == 1:
        return selected
    return _select_merge(
        inputs=[scores, selected],
        template=[("TOPK", topk), ("THREADS", _SELECT_THREADS)],
        grid=(_SELECT_THREADS, rows, 1),
        output_shapes=[(rows, topk)],
        **launch,
    )[0]


def attend_blocks(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected: mx.array,
    past: int,
    scale: float,
    *,
    prompt: bool = False,
) -> mx.array:
    """[1, rows, heads, dim] of rows that attend ``selected`` and their open block.

    ``prompt`` keeps a row in one simdgroup, for launches with many rows.
    """
    return _attend_blocks(
        queries, (keys, values), selected, past, scale, prompt=prompt, bits=None
    )


def attend_blocks_affine(
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    selected: mx.array,
    past: int,
    scale: float,
    *,
    bits: int,
    prompt: bool = False,
) -> mx.array:
    """:func:`attend_blocks` over MLX affine-quantized (group 64) K/V."""
    if bits not in (4, 8):
        raise ValueError("affine QSA K/V must be 4 or 8 bit")
    return _attend_blocks(
        queries, (*keys, *values), selected, past, scale, prompt=prompt, bits=bits
    )


def _attend_blocks(
    queries: mx.array,
    kv: tuple[mx.array, ...],
    selected: mx.array,
    past: int,
    scale: float,
    *,
    prompt: bool,
    bits: int | None,
) -> mx.array:
    rows, topk = selected.shape
    dtype = queries.dtype
    splits = 1 if prompt else _DECODE_SPLITS
    template = [
        ("T", dtype),
        ("W", operand(dtype)),
        ("TOPK", topk),
        ("RATIO", RATIO),
        ("HEADS", _HEADS),
        ("KV_HEADS", _KV_HEADS),
        ("SPLITS", splits),
        ("FRAGMENTS", 4 if prompt else 2),
    ]
    if bits is not None:
        template.append(("BITS", bits))
    launch = {
        "inputs": [
            queries,
            *kv,
            selected,
            mx.array([past + 1], dtype=mx.int32),
            mx.array([scale], dtype=mx.float32),
        ],
        "template": template,
        "grid": (32 * splits, rows, _KV_HEADS),
        "threadgroup": (32, 1, 1),
    }
    shape = (1, rows, _HEADS * _KV_HEADS, _DIM)
    if prompt:
        kernel = _attend if bits is None else _attend_affine
        return kernel(**launch, output_shapes=[shape], output_dtypes=[dtype])[0]
    kernel = _attend_split if bits is None else _attend_affine_split
    parts, tops = kernel(
        **launch,
        output_shapes=[
            (rows, _KV_HEADS * splits, _HEADS, _DIM),
            (rows, _KV_HEADS * splits, _HEADS, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _combine(
        inputs=[parts, tops],
        template=[
            ("T", dtype),
            ("HEADS", _HEADS),
            ("KV_HEADS", _KV_HEADS),
            ("SPLITS", splits),
        ],
        grid=(_DIM, rows, _HEADS * _KV_HEADS),
        threadgroup=(_DIM, 1, 1),
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]
