# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 oMLX contributors
# Verification kernels adapted from suntp/vllm-metal, Qwen4 QSA.
"""Packed Qwen4 verification with the serving path's native attention reduction."""

from functools import cache

import mlx.core as mx

from . import qsa_fast, qsa_nax

# Each independent row binds a K and V buffer plus both stride arrays.
_MAX_SEPARATE_ROWS = 4
_MAX_SCORE_BYTES = 128 * 1024**2
_MAX_BLOCKS = 1 << 18  # Qwen4's 1M-token context, compressed four to one.


_INDEX = r"""
#pragma clang fp reassociate(off) contract(off)
const uint lane = thread_index_in_simdgroup;
// A tile packs four index heads for each of up to four verify positions.
const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint pair = ((lane >> 2) & 2) | (lane & 1);
const uint first = threadgroup_position_in_grid.y * 32;
const uint head = row & 3;
constexpr uint chunks = (WINDOW + 3) / 4;
const uint request = threadgroup_position_in_grid.z / chunks;
const uint start = (threadgroup_position_in_grid.z % chunks) * 4;
const uint base = request * WINDOW + start;
const uint pitch = lengths[0];
const uint rows = min(4u, uint(WINDOW) - start);
const uint length = uint(lengths[base + rows]);
// The selector reads only complete blocks, and none on all-visible rows.
if (first >= length || length <= TOPK) return;
const uint depth = row / 4;
const device bfloat* q = query + request * query_strides[0]
    + (start + min(depth, rows - 1)) * query_strides[2] + head * query_strides[1];
constexpr uint width = 4, tiles = 2;
constexpr auto desc = matmul2d_descriptor(
    16, 32, 16, false, true, true,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto lhs = op.template get_left_input_cooperative_tensor<float, float, float>();
auto rhs = op.template get_right_input_cooperative_tensor<float, float, float>();
auto acc = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(lhs)>,
    metal::remove_addrspace_t<decltype(rhs)>, float>();
for (uint i = 0; i < 16; ++i) acc[i] = 0.0f;
ulong offsets[4];
for (uint i = 0; i < 4; ++i) {
    const uint col = min(first + row + 8 * i, length - 1u);
    offsets[i] = request * keys_strides[0] + col * keys_strides[1];
}
for (uint k = 0; k < 128; k += 16) {
    for (uint j = 0; j < width; ++j) {
        const uint d = k + pair * width + j;
        lhs[j] = float(q[d * query_strides[3]]);
        lhs[j + 4] = depth + 2 < rows ? float(q[2 * query_strides[2] + d * query_strides[3]]) : 0.0f;
        for (uint i = 0; i < 4; ++i) {
            rhs[i * 4 + j] = float(keys[offsets[i] + d * keys_strides[2]]);
        }
    }
    op.run(lhs, rhs, acc);
}
for (uint half_tile = 0; half_tile < 2; ++half_tile) {
    const uint token = depth + 2 * half_tile;
    for (uint tile = 0; tile < tiles; ++tile) {
        for (uint j = 0; j < width; ++j) {
            const float dot = acc[tile * 8 + half_tile * 4 + j];
            const float value = (isnan(dot) || dot > 0.0f) ? dot : 0.0f;
            float sum = value;
            for (ushort h = 1; h < 4; ++h) {
                sum += simd_shuffle(value, ushort((lane & 25) + 2 * h));
            }
            const uint col = first + 16 * tile + pair * width + j;
            if (head == 0 && token < rows && col < pitch) {
                const uint pos = base + token;
                scores[size_t(pos) * pitch + col] =
                    col < lengths[1 + pos] ? metal::precise::divide(sum, divisor[0]) : 0.0f;
            }
        }
    }
}
"""

_SELECT = r"""
constexpr uint THREADS = 256;
constexpr uint GROUPS = THREADS / 32;
constexpr uint RADIX = 256;

const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
const uint width = scores_shape[1];
const uint valid = uint(visible[row]) / 4;
const device float* row_scores = scores + size_t(row) * width;
device int* row_indices = selected + size_t(row) * TOPK;
if (valid <= TOPK) {
    for (uint i = tid; i < TOPK; i += THREADS) row_indices[i] = i < valid ? int(i) : 0;
    return;
}
threadgroup atomic_uint histogram[GROUPS][RADIX];
threadgroup uint group_totals[GROUPS];
threadgroup uint selected_digit, selected_rank, selected_count;
// The shortlist contains keys, not positions. Resolve ties in index order.
constexpr uint CAPACITY = 4 * TOPK;
threadgroup uint candidates[CAPACITY];
threadgroup atomic_uint stored;

auto exclusive_sum = [&](uint count) -> uint {
    const uint position = simd_prefix_exclusive_sum(count);
    if (lane == 31) group_totals[group] = position + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint earlier = 0;
    for (uint i = 0; i < group; ++i) earlier += group_totals[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return earlier + position;
};

auto clear_histogram = [&]() {
    for (uint i = 0; i < GROUPS; ++i) {
        atomic_store_explicit(&histogram[i][tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
};

auto select_digit = [&](uint rank) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bin = 255 - tid;
    uint count = 0;
    for (uint i = 0; i < GROUPS; ++i) {
        count += atomic_load_explicit(&histogram[i][bin], memory_order_relaxed);
    }
    const uint larger = exclusive_sum(count);
    if (larger < rank && rank <= larger + count) {
        selected_digit = bin;
        selected_rank = rank - larger;
        selected_count = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
};

uint prefix = 0;
uint filter = 0;
uint rank = TOPK;
int shift = 24;
bool compact = false;
uint size = valid;
{
    // Coarse order-preserving bins span the common range around 1.0.
    // The two saturated bins restart from the full FP32 key.
    constexpr int origin = int(0x3f800000u >> 20) - 128;
    if (tid == 0) atomic_store_explicit(&stored, 0, memory_order_relaxed);
    clear_histogram();
    for (uint i = tid; i < valid; i += THREADS) {
        uint key = qsa_order_key(row_scores[i]);
        uint bin = uint(clamp(int(key >> 20) - origin, 0, 255));
        atomic_fetch_add_explicit(&histogram[group][bin], 1, memory_order_relaxed);
    }
    select_digit(rank);
    if (selected_digit != 0 && selected_digit != 255) {
        prefix = (selected_digit + origin) << 20;
        filter = 0xfff00000u;
        rank = selected_rank;
        shift = 16;
        compact = selected_count <= CAPACITY;
        size = compact ? selected_count : valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (; shift >= 0; shift -= 8) {
    clear_histogram();
    // Bins exceeding CAPACITY stay in the original score row.
    const bool collect = compact && shift == 16;
    const bool cached = compact && !collect;
    const uint end = cached ? size : valid;
    for (uint i = tid; i < end; i += THREADS) {
        const uint key = cached ? candidates[i] : qsa_order_key(row_scores[i]);
        if ((key & filter) != prefix) continue;
        if (collect) {
            const uint at = atomic_fetch_add_explicit(&stored, 1, memory_order_relaxed);
            candidates[at] = key;
        }
        atomic_fetch_add_explicit(
            &histogram[group][(key >> shift) & 255u], 1, memory_order_relaxed
        );
    }
    select_digit(rank);
    prefix |= selected_digit << shift;
    filter |= 255u << shift;
    rank = selected_rank;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Compact in index order. MLX's increasing stable sort keeps the last
// indices at the threshold when the top-K slice intersects a tie.
const uint per_thread = (valid + THREADS - 1) / THREADS;
const uint start = tid * per_thread;
const uint length = start < valid ? min(per_thread, valid - start) : 0;
uint keep_masks[MASK_WORDS];
uint equal_masks[MASK_WORDS];
uint equals = 0;
for (uint word = 0; word < MASK_WORDS; ++word) {
    const uint base = word * 32;
    uint larger = 0;
    uint equal = 0;
    for (uint bit = 0; bit < 32 && base + bit < length; ++bit) {
        const uint key = qsa_order_key(row_scores[start + base + bit]);
        if (key > prefix) larger |= 1u << bit;
        if (key == prefix) equal |= 1u << bit;
    }
    keep_masks[word] = larger;
    equal_masks[word] = equal;
    equals += popcount(equal);
}
const uint earlier_equals = exclusive_sum(equals);
uint equal_total = 0;
for (uint i = 0; i < GROUPS; ++i) equal_total += group_totals[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint skip = equal_total - rank;
// Drop the earliest tied indices across all words of this thread's slice.
uint remove = skip > earlier_equals ? min(skip - earlier_equals, equals) : 0;
uint count = 0;
for (uint word = 0; word < MASK_WORDS; ++word) {
    uint equal = equal_masks[word];
    while (remove && equal) {
        equal &= equal - 1;
        --remove;
    }
    keep_masks[word] |= equal;
    count += popcount(keep_masks[word]);
}
uint pos = exclusive_sum(count);
for (uint word = 0; word < MASK_WORDS; ++word) {
    uint keep = keep_masks[word];
    while (keep) {
        row_indices[pos++] = int(start + word * 32 + ctz(keep));
        keep &= keep - 1;
    }
}
"""

_GATHER = r"""
const uint row = threadgroup_position_in_grid.z;
const uint head = threadgroup_position_in_grid.y;
const uint token = thread_position_in_grid.x / 32;
if (token >= LENGTH) return;
const uint d = thread_index_in_simdgroup * 8;
const uint batch = row / WINDOW;
const uint end = ends[row];
const uint tail = end & 3;
const bool full = token < min(uint(TOPK * 4), end - tail);
const bool partial = token >= TOPK * 4 && token < TOPK * 4 + tail;
uint pos = 0;
if (full) {
    pos = uint(sel[row * TOPK + token / 4]) * 4 + (token & 3);
} else if (partial) {
    pos = end - tail + token - TOPK * 4;
}
if (head == 0 && d == 0) mask[row * LENGTH + token] = full || partial;
const uint dst = ((row * 2 + head) * LENGTH + token) * 256 + d;
"""


@cache
def _gather_kernel(separate_rows):
    source = _GATHER
    names = []
    for i in range(separate_rows or 1):
        k, v = f"k{i}", f"v{i}"
        names.extend((k, v))
        if separate_rows:
            source += f"if (batch == {i}) "
        row = "0" if separate_rows else "batch"
        col = "pos" if separate_rows else "pads[batch] + pos"
        source += f"""
{{
    const uint col = {col};
    const size_t key_base = {row} * {k}_strides[0] + head * {k}_strides[1] + col * {k}_strides[2];
    const size_t value_base = {row} * {v}_strides[0] + head * {v}_strides[1] + col * {v}_strides[2];
    for (uint j = 0; j < 8; ++j) {{
        keys[dst + j] = {k}[key_base + (d + j) * {k}_strides[3]];
        values[dst + j] = {v}[value_base + (d + j) * {v}_strides[3]];
    }}
}}
"""
    names.extend(["sel", "ends"])
    if not separate_rows:
        names.append("pads")
    return mx.fast.metal_kernel(
        name=f"omlx_qwen4_verify_gather_{separate_rows}",
        input_names=names,
        output_names=["keys", "values", "mask"],
        source=source,
        ensure_row_contiguous=False,
    )


@cache
def _kernels():
    index = mx.fast.metal_kernel(
        name="omlx_qwen4_verify_index",
        input_names=["query", "keys", "lengths", "divisor"],
        output_names=["scores"],
        header=qsa_nax._ATTN_HEADER + "\nusing namespace mpp::tensor_ops;\n",
        source=_INDEX,
        ensure_row_contiguous=False,
    )
    select = mx.fast.metal_kernel(
        name="omlx_qwen4_verify_select",
        input_names=["scores", "visible"],
        output_names=["selected"],
        header=qsa_fast._DECODE_SELECT_HEADER,
        source=_SELECT,
    )
    return index, select


def _select_blocks(query, pooled, ends):
    blocks = [n // qsa_nax.COMPRESS for n in ends]
    batch, _, window, dim = query.shape
    width = max(blocks)
    index, select = _kernels()
    if window == 1:
        # MLX uses a different dot-product reduction for single-token GEMV.
        scores = qsa_fast.batched_block_scores(query, pooled, dim).reshape(batch, -1)
    else:
        lengths = mx.array([width, *blocks], dtype=mx.int32)
        scores = index(
            inputs=[query, pooled, lengths, mx.array([dim**0.5], dtype=mx.float32)],
            template=[("WINDOW", window), ("TOPK", qsa_nax.TOPK)],
            grid=(32, (width + 31) // 32, batch * ((window + 3) // 4)),
            threadgroup=(32, 1, 1),
            output_shapes=[(len(blocks), width)],
            output_dtypes=[mx.float32],
        )[0]
    return select(
        inputs=[scores, mx.array(ends, dtype=mx.int32)],
        template=[("TOPK", qsa_nax.TOPK), ("MASK_WORDS", (width + 8191) // 8192)],
        grid=(256, len(blocks), 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(len(blocks), qsa_nax.TOPK)],
        output_dtypes=[mx.int32],
    )[0]


def _attend(queries, keys, values, selected, ends, paddings, scale):
    batch, heads, window, dim = queries.shape
    rows = batch * window
    topk = qsa_nax.TOPK
    length = (topk + 1) * qsa_nax.COMPRESS - 1
    shape = (rows, 2, length, dim)
    separate = isinstance(keys, tuple)
    gather = _gather_kernel(batch if separate else 0)
    banks = (
        [x for pair in zip(keys, values) for x in pair] if separate else [keys, values]
    )
    inputs = [*banks, selected, mx.array(ends, dtype=mx.int32)]
    if not separate:
        inputs.append(mx.array(paddings, dtype=mx.int32))
    k, v, valid = gather(
        inputs=inputs,
        template=[("TOPK", topk), ("WINDOW", window), ("LENGTH", length)],
        grid=(32 * length, 2, rows),
        threadgroup=(128, 1, 1),
        output_shapes=[shape, shape, (rows, 1, 1, length)],
        output_dtypes=[queries.dtype, queries.dtype, mx.bool_],
    )
    # MLX dispatches a different reduction when a batch entry has multiple queries.
    q = queries.transpose(0, 2, 1, 3).reshape(rows, heads, 1, dim)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=valid
    ).reshape(batch, window, heads, dim)


def long_batch_attention(
    index_queries: mx.array,
    pooled: mx.array,
    queries: mx.array,
    keys: mx.array | tuple[mx.array, ...],
    values: mx.array | tuple[mx.array, ...],
    paddings: list[int],
    ends: list[int],
    compress_ratio: int,
    block_topk: int,
    scale: float,
) -> mx.array | None:
    """Verify long Qwen4 batches outside the standard selector's range."""
    batch, heads, window, dim = queries.shape
    if (
        batch < 2
        or (heads, dim) != (16, qsa_nax.HEAD_DIM)
        or (compress_ratio, block_topk) != (qsa_nax.COMPRESS, qsa_nax.TOPK)
        or index_queries.shape != (batch, 4, window, 128)
        or pooled.shape[::2] != (batch, 128)
        or len(ends) != batch * window
        or len(paddings) != batch
        or min(paddings) < 0
        or min(ends) < 1
        or any(x.dtype != mx.bfloat16 for x in (queries, index_queries, pooled))
    ):
        return None
    last = ends[window - 1 :: window]
    if isinstance(keys, tuple):
        if batch > _MAX_SEPARATE_ROWS or len(keys) != batch or len(values) != batch:
            return None
        banks = zip(keys, values, last)
        rows = 1
    else:
        width = max(pad + end for pad, end in zip(paddings, last))
        banks = [(keys, values, width)]
        rows = batch
    if any(
        k.shape[:2] != (rows, 2)
        or k.shape[-1] != dim
        or k.shape[2] < end
        or k.shape != v.shape
        or k.dtype != mx.bfloat16
        or v.dtype != mx.bfloat16
        for k, v, end in banks
    ):
        return None
    blocks = max(ends) // compress_ratio
    if (
        not block_topk < blocks <= min(pooled.shape[1], _MAX_BLOCKS)
        or blocks * len(ends) * 4 > _MAX_SCORE_BYTES
        or not mx.config.get("MLX_ENABLE_TF32", 1)
        or not qsa_nax.nax_available()
    ):
        return None
    selected = _select_blocks(index_queries, pooled, ends)
    return _attend(queries, keys, values, selected, ends, paddings, scale)
