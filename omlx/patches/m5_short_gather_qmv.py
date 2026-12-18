# SPDX-License-Identifier: Apache-2.0
"""Run neighboring sorted Qwen4 expert rows together on the M5 Pro."""

from functools import cache

import mlx.core as mx

from .moe_verify_gather import _HEADER

_SOURCE = """
    const uint row = threadgroup_position_in_grid.z * ROWS + simdgroup_index_in_threadgroup;
    if (row >= uint(x_shape[0])) return;
    const uint lane = thread_index_in_simdgroup;
    const uint col = threadgroup_position_in_grid.y * COLS;
    const size_t weight_row = size_t(experts[row]) * N + col;
    constexpr int row_bytes = K * BYTES_PER_PACK / PACK_FACTOR;
    auto wp = reinterpret_cast<const device uint8_t*>(weights)
            + weight_row * row_bytes + lane * PACKS_PER_THREAD * BYTES_PER_PACK;
    auto sp = scales + weight_row * (K / GS) + lane / SCALE_STEP_PER_THREAD;
    auto bp = biases + weight_row * (K / GS) + lane / SCALE_STEP_PER_THREAD;
    auto xp = x + row * K + lane * VALUES_PER_THREAD;

    float sums[COLS] = {};
    for (int k = 0; k < K; k += BLOCK_SIZE) {
        float values[VALUES_PER_THREAD];
        float input_sum = load_vector<T>(xp, values);
        for (int c = 0; c < COLS; c++) {
            sums[c] += qdot_n(wp + c * row_bytes, values,
                              float(sp[c * (K / GS)]), float(bp[c * (K / GS)]),
                              input_sum, VALUES_PER_THREAD);
        }
        xp += BLOCK_SIZE;
        wp += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
        sp += BLOCK_SIZE / GS;
        bp += BLOCK_SIZE / GS;
    }
    for (int c = 0; c < COLS; c++) {
        float value = simd_sum(sums[c]);
        if (lane == 0) y[row * N + col + c] = T(value);
    }
"""


@cache
def _kernel():
    header = (
        _HEADER.replace("__BITS__", "4")
        .replace("__GS__", "64")
        .replace("__FAST__", "1")
    )
    return mx.fast.metal_kernel(
        name="omlx_m5_sparse_sorted_qmv",
        input_names=["x", "weights", "scales", "biases", "experts"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


@cache
def _on_m5_pro():
    return mx.device_info().get("device_name") == "Apple M5 Pro"


def sorted_qmv(x, w, scales, biases, indices, stream):
    """Sparse Qwen4 gate/up and down projections using the stock QMV dot and reduction."""
    if (
        x.ndim != 3
        or x.shape[1] != 1
        or w.ndim != 3
        or w.shape[0] != 256
        or x.dtype != mx.bfloat16
        or w.dtype != mx.uint32
    ):
        return None
    rows, _, k = x.shape
    _, n, packed_k = w.shape
    if (
        not 128 <= rows < 1024
        or (k, n) not in ((2048, 1024), (512, 2048))
        or packed_k != k // 8
        or indices.shape != (rows,)
        or indices.dtype != mx.uint32
        or not isinstance(scales, mx.array)
        or not isinstance(biases, mx.array)
        or scales.shape != (256, n, k // 64)
        or biases.shape != scales.shape
        or scales.dtype != x.dtype
        or biases.dtype != x.dtype
    ):
        return None
    device = (
        mx.default_device() if stream is None else getattr(stream, "device", stream)
    )
    if device != mx.gpu or not _on_m5_pro():
        return None

    # Each SIMD group keeps MLX's one-row reduction. Neighboring groups request
    # the same four output columns for adjacent rows in the sorted expert list.
    tile_rows, cols = 8, 4
    return _kernel()(
        inputs=[x, w, scales, biases, indices],
        template=[
            ("T", x.dtype),
            ("K", k),
            ("N", n),
            ("ROWS", tile_rows),
            ("COLS", cols),
        ],
        grid=(32, tile_rows * (n // cols), (rows + tile_rows - 1) // tile_rows),
        threadgroup=(32, tile_rows, 1),
        output_shapes=[(rows, 1, n)],
        output_dtypes=[x.dtype],
        stream=stream,
    )[0]
