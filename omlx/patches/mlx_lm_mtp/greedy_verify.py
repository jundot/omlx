# SPDX-License-Identifier: Apache-2.0
"""Single-request BF16 verification on a tiled vocabulary."""

from functools import cache

import mlx.core as mx

_ITEMS = 16
_TILE = 32 * _ITEMS

_NORMALIZE = r"""
    constexpr uint TILE = ITEMS * 32;
    const uint lane = thread_index_in_simdgroup;
    const uint at = thread_position_in_grid.x * ITEMS;
    const uint row = thread_position_in_grid.y;
    const uint start = row * V + at;
    const T n = normalizer[row];
    uint winner = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < ITEMS; ++j) {
        T lp = T(logits[start + j] - n);
        probs[start + j] = lp;
        // MLX argmax sees the rounded BF16 value. The first NaN wins,
        // signed zeros tie, and the inverted offset favors the lower ID.
        uint bits = as_type<uint>(float(lp)) >> 16;
        if (bits == 0x8000u) bits = 0;
        uint key = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
        if ((bits & 0x7fffu) > 0x7f80u) key = 0xffffu;
        winner = max(winner, (key << 16) | (0xffffu - (lane * ITEMS + j)));
    }
    winner = simd_max(winner);
    if (lane == 0) tiles[start / TILE] = winner;
"""

_PACKET = r"""
    constexpr uint TILE = ITEMS * 32;
    constexpr uint COUNT = V / TILE;
    const uint row = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    // Every tile precedes all IDs in the next tile.
    uint best = 0;
    for (uint j = lane; j < COUNT; j += 32) {
        uint score = tiles[row * COUNT + j] & 0xffff0000u;
        best = max(best, score | (65535u - j));
    }
    best = simd_max(best);
    const uint block = 65535u - (best & 65535u);
    threadgroup uint mismatch[ROWS];
    if (!lane) {
        uint target = block * TILE + 65535u - (tiles[row * COUNT + block] & 65535u);
        packet[1 + row] = int(target);
        if (row < ROWS - 1) {
            packet[1 + ROWS + row] = int(drafts[row]);
            mismatch[row] = (target == uint(drafts[row])) ? ROWS - 1 : row;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row == 0) {
        uint accepted = simd_min(lane < ROWS - 1 ? mismatch[lane] : uint(ROWS - 1));
        if (!lane) packet[0] = int(accepted);
    }
"""


@cache
def _kernels():
    normalize = mx.fast.metal_kernel(
        name="omlx_mtp_greedy_verify_normalize",
        input_names=["logits", "normalizer"],
        output_names=["probs", "tiles"],
        source=_NORMALIZE,
    )
    packet = mx.fast.metal_kernel(
        name="omlx_mtp_greedy_verify_packet",
        input_names=["tiles", "drafts"],
        output_names=["packet"],
        source=_PACKET,
    )
    return normalize, packet


def greedy_verify(rows: mx.array, drafts: mx.array) -> tuple[mx.array, mx.array] | None:
    """Return log-probabilities and [accepted, targets..., drafts...] for a supported window."""
    count, vocab = rows.shape
    if (
        vocab != 248320
        or rows.dtype != mx.bfloat16
        or not 2 <= count <= 16
        or drafts.shape != (count - 1,)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None

    normalize, merge = _kernels()
    constants = [("V", vocab), ("ITEMS", _ITEMS)]
    normalizer = mx.logsumexp(rows, axis=-1, keepdims=True)
    logprobs, tiles = normalize(
        inputs=[rows, normalizer],
        template=[("T", rows.dtype), *constants],
        grid=(vocab // _ITEMS, count, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[rows.shape, (count, vocab // _TILE)],
        output_dtypes=[rows.dtype, mx.uint32],
    )
    packet = merge(
        inputs=[tiles, drafts],
        template=[*constants, ("ROWS", count)],
        grid=(32 * count, 1, 1),
        threadgroup=(32 * count, 1, 1),
        output_shapes=[(2 * count,)],
        output_dtypes=[mx.int32],
    )[0]
    return logprobs, packet
