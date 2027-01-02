from __future__ import annotations

import logging
import struct
from functools import cache, lru_cache, partial

import mlx.core as mx
from mlx_vlm.turboquant import (
    TurboQuantKVCache,
    TurboQuantMSEState,
    _pack_lowbit,
    _QuantizedStateProxy,
    _reserve_state_capacity,
    _rht_forward,
    _rht_inverse,
    _rht_sign_vector,
    _rotation_matrix,
    _slice_state,
    _state_length,
    _state_nbytes,
    _unpack_lowbit,
)

from .custom_kernels.nax import is_nax_available
from .turboquant_kv import BatchTurboQuantKVCache, _growth_step, quantize_kv
from .utils.fatal import is_command_buffer_error
from .utils.gpu_timing import faster_on_this_gpu

logger = logging.getLogger(__name__)

AFFINE4_SCHEME = "affine4"
AFFINE8_SCHEME = "affine8"

__all__ = [
    "AFFINE4_SCHEME",
    "AFFINE8_SCHEME",
    "Affine4Codec",
    "Affine8Codec",
    "Affine4KVCache",
    "Affine8KVCache",
    "BatchAffine4KVCache",
    "BatchAffine8KVCache",
]

_BITS = 4
_MIN_NATIVE_TOKENS = 256
# Query rows per threadgroup; a KV head with more rows runs as chunks in one launch.
# 16-row chunks were faster than 32 rows on M3 Ultra and M5 Max and 24 rows on M5 Pro.
# 16 rows at dim 512 use 23 KiB of the 32 KiB threadgroup memory.
_MAX_PADDED_ROWS = 16
_ROWS_SIMDGROUPS = 320
_ROWS_MAX_DIM = 128
# Longer query blocks keep the dequantized fused-SDPA route.
_MAX_NATIVE_QUERY_LENGTH = 39
_MAX_NATIVE_QUERY_LENGTH_SMALL_DIM = 48
# Bound each unfused float32 score matrix to 64 MiB, or one query row.
_MAX_SCORE_ELEMENTS = 16 * 1024 * 1024
_MAX_LAZY_UNPACKED_BYTES = 1024 * 1024
_NATIVE_LAUNCHABLE = {}
_FUSED_QUANTIZE_LAUNCHABLE = {}
_DEQUANTIZE_LAUNCHABLE = {}


@cache
def _dequantize_rotated_kernel(bits: int = _BITS):
    if not (hasattr(mx, "metal") and mx.metal.is_available()):
        return None
    values_per_word = 32 // bits
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    return mx.fast.metal_kernel(
        name=f"affine{bits}_dequantize_rotated",
        input_names=["packed", "scales"],
        output_names=["output"],
        ensure_row_contiguous=False,
        source=f"""
            uint index = thread_position_in_grid.x;
            uint size = Dim;
            for (int axis = 0; axis < Rank; ++axis) size *= scales_shape[axis];
            if (index >= size) return;
            uint row = index / Dim;
            uint dimension = index % Dim;
            long packed_offset = long(dimension / {values_per_word}) * long(packed_strides[Rank]);
            long scale_offset = 0;
            for (int axis = Rank - 1; axis >= 0; --axis) {{
                uint coordinate = row % scales_shape[axis];
                row /= scales_shape[axis];
                packed_offset += long(coordinate) * long(packed_strides[axis]);
                scale_offset += long(coordinate) * long(scales_strides[axis]);
            }}
            uint encoded = (packed[packed_offset] >> ({bits} * (dimension % {values_per_word}))) & {mask}u;
            int code = int(encoded ^ {sign}u) - {sign};
            output[index] = static_cast<Output>(float(code) * float(scales[scale_offset]));
        """,
    )


class Affine4Codec:
    """Signed affine codec with deterministic orthonormal rotation."""

    bits = _BITS

    @property
    def values_per_word(self) -> int:
        return 32 // self.bits

    @property
    def minimum_code(self) -> int:
        return -(1 << (self.bits - 1))

    @property
    def maximum_code(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def __init__(self, dim: int, seed: int = 0):
        if int(dim) != dim or dim <= 0:
            raise ValueError(
                f"affine{self.bits} requires a positive head dimension, got {dim}"
            )
        self.dim = int(dim)
        self.seed = int(seed)
        dim = self.dim
        self.use_rht = (dim & (dim - 1)) == 0
        if self.use_rht:
            self.signs = _rht_sign_vector(dim, seed)
            self.rotation = None
            self.rotation_t = None
        else:
            self.signs = None
            self.rotation = _rotation_matrix(dim, seed)
            self.rotation_t = self.rotation.transpose()

    def _rotate_forward(self, x: mx.array) -> mx.array:
        x = x.astype(mx.float32)
        if self.use_rht:
            return _rht_forward(x, self.signs)
        return mx.matmul(x, self.rotation_t)

    def _rotate_inverse(self, x: mx.array) -> mx.array:
        if self.use_rht:
            return _rht_inverse(x, self.signs)
        return mx.matmul(x, self.rotation)

    def quantize(self, vectors: mx.array) -> TurboQuantMSEState:
        rotated = self._rotate_forward(vectors)
        scales = mx.maximum(
            mx.max(rotated, axis=-1) / self.maximum_code,
            -mx.min(rotated, axis=-1) / -self.minimum_code,
        )
        divisor = mx.where(scales > 0, scales, 1)[..., None]
        codes = mx.clip(
            mx.round(rotated / divisor), self.minimum_code, self.maximum_code
        ).astype(mx.int8)
        encoded = codes.astype(mx.uint32) & ((1 << self.bits) - 1)
        if mx.default_device() == mx.cpu:
            width = (self.dim + self.values_per_word - 1) // self.values_per_word
            encoded = mx.pad(
                encoded,
                [(0, 0)] * (encoded.ndim - 1)
                + [(0, width * self.values_per_word - self.dim)],
            )
            words = encoded.reshape(
                *encoded.shape[:-1], width, self.values_per_word
            )
            packed = mx.sum(
                words
                << (
                    mx.arange(self.values_per_word, dtype=mx.uint32) * self.bits
                ),
                axis=-1,
            )
        else:
            packed = _pack_lowbit(encoded, self.bits)
        return TurboQuantMSEState(scales, packed)

    def _codes(self, state: TurboQuantMSEState) -> mx.array:
        if mx.default_device() == mx.cpu:
            dimensions = mx.arange(self.dim, dtype=mx.uint32)
            words = mx.take(state.indices, dimensions // self.values_per_word, axis=-1)
            encoded = (
                (
                    words
                    >> ((dimensions % self.values_per_word) * self.bits)
                )
                & ((1 << self.bits) - 1)
            ).astype(mx.int16)
        else:
            encoded = _unpack_lowbit(
                state.indices, self.bits, self.dim
            ).astype(mx.int16)
        sign = 1 << (self.bits - 1)
        return ((encoded ^ sign) - sign).astype(mx.float32)

    def dequantize_rotated(
        self, state: TurboQuantMSEState, dtype=mx.float32
    ) -> mx.array:
        if state.norms.ndim == 0:
            expanded = TurboQuantMSEState(state.norms[None], state.indices[None])
            return self.dequantize_rotated(expanded, dtype)[0]
        signature = (
            (self.dim, state.norms.ndim, state.norms.dtype, dtype)
            if self.bits == 4
            else (self.dim, self.bits, state.norms.ndim, state.norms.dtype, dtype)
        )
        if (
            mx.default_device() == mx.gpu
            and _DEQUANTIZE_LAUNCHABLE.get(signature) is not False
            and state.norms.size
        ):
            try:
                kernel = (
                    _dequantize_rotated_kernel()
                    if self.bits == 4
                    else _dequantize_rotated_kernel(self.bits)
                )
                if kernel is not None:
                    output = kernel(
                        inputs=[state.indices, state.norms],
                        template=[
                            ("Dim", self.dim),
                            ("Rank", state.norms.ndim),
                            ("Output", dtype),
                        ],
                        output_shapes=[(*state.norms.shape, self.dim)],
                        output_dtypes=[dtype],
                        grid=(state.norms.size * self.dim, 1, 1),
                        threadgroup=(256, 1, 1),
                    )[0]
                    if signature not in _DEQUANTIZE_LAUNCHABLE:
                        mx.eval(output)
                        _DEQUANTIZE_LAUNCHABLE[signature] = True
                    return output
            except (RuntimeError, ValueError) as error:
                if is_command_buffer_error(error):
                    raise
                _DEQUANTIZE_LAUNCHABLE[signature] = False
        return (self._codes(state) * state.norms.astype(mx.float32)[..., None]).astype(
            dtype
        )

    def dequantize(self, state: TurboQuantMSEState) -> mx.array:
        return self._rotate_inverse(self.dequantize_rotated(state))

    def prepare_queries(self, queries: mx.array) -> mx.array:
        return self._rotate_forward(queries)


class Affine8Codec(Affine4Codec):
    """Signed int8 codec with deterministic orthonormal rotation."""

    bits = 8


_FUSED_QUANTIZE_SOURCE = r"""
    constexpr int kBits = Bits;
    constexpr int kValuesPerWord = 32 / Bits;
    constexpr uint kCodeMask = (1u << Bits) - 1u;
    constexpr int kMinCode = -(1 << (Bits - 1));
    constexpr int kMaxCode = (1 << (Bits - 1)) - 1;
    uint d = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    uint is_value = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    float input_value = is_value
        ? static_cast<float>(values[row * Dim + d])
        : static_cast<float>(keys[row * Dim + d]);
    float sign = is_value ? value_signs[d] : key_signs[d];
    threadgroup float rotated[Dim];
    rotated[d] = sign * input_value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = 1; stride < Dim; stride *= 2) {
        int base = int(d) & ~stride;
        float low = rotated[base];
        float high = rotated[base | stride];
        float transformed = (int(d) & stride) ? low - high : low + high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rotated[d] = transformed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float value = rotated[d] * rsqrt(float(Dim));

    float sg_positive = simd_max(value);
    float sg_negative = simd_max(-value);
    threadgroup float extrema[2 * SimdGroups];
    if (lane == 0) {
        extrema[sg] = sg_positive;
        extrema[SimdGroups + sg] = sg_negative;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float positive = (sg == 0 && lane < SimdGroups) ? extrema[lane] : 0.0f;
    float negative =
        (sg == 0 && lane < SimdGroups) ? extrema[SimdGroups + lane] : 0.0f;
    positive = simd_max(positive);
    negative = simd_max(negative);
    if (sg == 0 && lane == 0)
        extrema[0] = max(positive / float(kMaxCode), negative / float(-kMinCode));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float quant_scale = extrema[0];
    if (d == 0) {
        if (is_value) value_scales[row] = quant_scale;
        else key_scales[row] = quant_scale;
    }
    float divisor = quant_scale;
    int code = divisor > 0.0f
        ? int(rint(clamp(value / divisor, float(kMinCode), float(kMaxCode))))
        : 0;
    threadgroup uint codes[Dim];
    codes[d] = uint(code) & kCodeMask;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d < PackedWidth) {
        uint word = 0u;
        for (int i = 0; i < kValuesPerWord; ++i)
            word |= codes[d * kValuesPerWord + i] << (i * kBits);
        if (is_value) value_packed[row * PackedWidth + d] = word;
        else key_packed[row * PackedWidth + d] = word;
    }
"""


@cache
def _fused_quantize_kernel(dim: int, bits: int = _BITS):
    if (
        not hasattr(mx, "metal")
        or not mx.metal.is_available()
        or dim < 32
        or dim > 512
        or dim % 8
        or (dim & (dim - 1)) != 0
    ):
        return None
    return mx.fast.metal_kernel(
        name=f"affine{bits}_fused_kv_quantize_d{dim}",
        input_names=["keys", "values", "key_signs", "value_signs"],
        output_names=[
            "key_scales",
            "key_packed",
            "value_scales",
            "value_packed",
        ],
        source=_FUSED_QUANTIZE_SOURCE,
    )


_MPP_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <int Dim, int Repeats, int QueryLength, int ChunkRows, int Chunks,
          int PaddedRows, int Warps, int NumKvHeads, int Bits, int ValuesPerWord,
          typename Accumulator, bool HasMask, typename ScalePtr>
METAL_FUNC void affine_attention_impl(
    device uchar* keys,
    ScalePtr key_scales,
    device uchar* values,
    ScalePtr value_scales,
    device float* partials,
    device float* sums,
    device float* maxs,
    int tokens,
    int blocks,
    int valid_start,
    int valid_end,
    int key_token_stride,
    int value_token_stride,
    int key_scale_stride,
    int value_scale_stride,
    const device bool* mask,
    int mask_head_stride,
    int mask_query_stride,
    int mask_token_stride,
    int hidden,
    bool causal,
    float attention_scale,
    uint tid,
    uint sg,
    uint3 group,
    threadgroup half* q_tile,
    threadgroup float* scores,
    threadgroup half* probabilities,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup float* row_factor,
    threadgroup float* value_scale_max,
    threadgroup float* query_scales) {
    // A threadgroup scores ChunkRows consecutive rows of its KV head's
    // (repeat, position) rows; the last chunk may be partly padding.
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr int BK = 64;
    constexpr int OutDim = Dim / Warps;
    int row_base = (int(group.x) % Chunks) * ChunkRows;

    int bh = int(group.y) * NumKvHeads + int(group.x);
    int block = int(group.z);
    int ntiles = (tokens + BK - 1) / BK;
    int tiles_per_block = (ntiles + blocks - 1) / blocks;
    int tile_begin = block * tiles_per_block;
    int tile_end = min(ntiles, tile_begin + tiles_per_block);

    if (tile_begin >= tile_end) {
        for (int i = int(tid); i < ActiveRows * Dim; i += 32 * Warps) {
            int row = bh * ActiveRows + i / Dim;
            partials[(row * blocks + block) * Dim + i % Dim] = 0.0f;
        }
        for (int row = int(tid); row < ActiveRows; row += 32 * Warps) {
            int idx = (bh * ActiveRows + row) * blocks + block;
            sums[idx] = 0.0f;
            maxs[idx] = 0.0f;
        }
        return;
    }

    for (int row = int(tid); row < PaddedRows; row += 32 * Warps) {
        row_m[row] = -INFINITY;
        row_l[row] = 0.0f;
        row_factor[row] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using QTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using KVFormat = metal::conditional_t<Bits == 4, int4b_format, int8_t>;
    using KVStorage = metal::conditional_t<Bits == 4, uchar, int8_t>;
    using KVTensor = tensor<device KVFormat, dextents<int, 2>, tensor_inline>;
    using PTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    QTensor q_tensor(q_tile, dextents<int, 2>{Dim, PaddedRows});
    auto key_data = reinterpret_cast<device KVStorage*>(keys);
    auto value_data = reinterpret_cast<device KVStorage*>(values);
    KVTensor k_tensor(key_data, dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, key_token_stride * ValuesPerWord});
    KVTensor v_tensor(value_data, dextents<int, 2>{Dim, tokens},
        array<int, 2>{1, value_token_stride * ValuesPerWord});
    PTensor p_tensor(probabilities, dextents<int, 2>{BK, PaddedRows});

    constexpr auto av_desc = matmul2d_descriptor(
        PaddedRows, OutDim, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<av_desc, execution_simdgroup> av_op;
    auto v_first = v_tensor.template slice<OutDim, BK>(
        int(sg) * OutDim, tile_begin * BK);
    auto output_tile = av_op.template get_destination_cooperative_tensor<
        decltype(p_tensor), decltype(v_first), Accumulator>();
    for (short i = 0; i < output_tile.get_capacity(); ++i)
        output_tile[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_scale = 0.0f;
    // Unseen values must not change the rounding of visible probabilities.
    for (int t = max(valid_start, tile_begin * BK) + int(tid);
         t < min(valid_end, tile_end * BK); t += 32 * Warps) {
        if (!((uint(hidden) >> min(valid_end - 1 - t, 31)) & 1u))
            local_scale = max(local_scale, float(value_scales[t * value_scale_stride]));
    }
    local_scale = simd_max(local_scale);
    if (tid % 32 == 0) value_scale_max[sg] = local_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float block_scale = 0.0f;
    for (int w = 0; w < Warps; ++w)
        block_scale = max(block_scale, value_scale_max[w]);
    block_scale = block_scale > 0.0f ? block_scale : 1.0f;
    threadgroup float* tile_key_scales = value_scale_max + 8;
    threadgroup float* tile_value_scales = value_scale_max + 8 + BK;

    for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
        int token = tile_idx * BK;
        int tile_valid_start = max(token, valid_start);
        int tile_valid_end = min(min(token + BK, tokens), valid_end);
        if (tile_valid_start >= tile_valid_end)
            continue;
        // Stage the tile's scales once per token instead of once per element.
        for (int c = int(tid); c < BK; c += 32 * Warps) {
            int t = token + c;
            bool in_range = t < tokens;
            tile_key_scales[c] = in_range
                ? float(key_scales[t * key_scale_stride]) : 0.0f;
            tile_value_scales[c] = in_range
                ? float(value_scales[t * value_scale_stride]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Simdgroups score BK / QKWarps columns each; QKWarps is the largest of
        // Warps, 2, 1 that divides the tile (3 warps for dim 96 -> 2 score).
        constexpr int QKWarps = BK % Warps == 0 ? Warps : (Warps >= 2 ? 2 : 1);
        if (int(sg) < QKWarps) {
            constexpr int QKCols = BK / QKWarps;
            constexpr auto qk_desc = matmul2d_descriptor(
                PaddedRows, QKCols, Dim, false, true, false);
            matmul2d<qk_desc, execution_simdgroup> qk_op;
            auto q_slice = q_tensor.template slice<Dim, PaddedRows>(0, 0);
            auto k_slice = k_tensor.template slice<Dim, QKCols>(
                0, token + int(sg) * QKCols);
            auto score_tile = qk_op.template get_destination_cooperative_tensor<
                decltype(q_slice), decltype(k_slice), float>();
            qk_op.run(q_slice, k_slice, score_tile);
            for (short i = 0; i < score_tile.get_capacity(); ++i) {
                auto coord = score_tile.get_multidimensional_index(i);
                if (score_tile.is_valid_element(i)) {
                    int column = int(sg) * QKCols + coord[0];
                    int row = coord[1];
                    int absolute_token = token + column;
                    int global_row = row_base + row;
                    int position = global_row % QueryLength;
                    int row_valid_end = causal
                        ? valid_end - QueryLength + position + 1 : valid_end;
                    scores[row * BK + column] = row < ActiveRows &&
                            global_row < TotalRows &&
                            absolute_token >= tile_valid_start &&
                            absolute_token < tile_valid_end &&
                            absolute_token < row_valid_end &&
                            (!HasMask || mask[(global_row / QueryLength) * mask_head_stride +
                                 position * mask_query_stride +
                                 absolute_token * mask_token_stride]) &&
                            !((hidden >> clamp(valid_end - 1 - absolute_token, 0, 31)) & 1)
                        ? score_tile[i] * query_scales[row] * attention_scale *
                              tile_key_scales[column]
                        : -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            // Online softmax with SoftmaxLanes threads per row (half a simdgroup); the
            // row max and sum are reduced with shuffles inside that half.
            constexpr int SoftmaxLanes = 16;
            constexpr int ColsPerLane = BK / SoftmaxLanes;
            constexpr int RowsPerPass = (32 * Warps) / SoftmaxLanes;
            static_assert(BK % SoftmaxLanes == 0, "tile width must split across lanes");
            int lane = int(tid) % SoftmaxLanes;
            int first_column = lane * ColsPerLane;
            for (int row = int(tid) / SoftmaxLanes; row < PaddedRows; row += RowsPerPass) {
                if (row >= ActiveRows) {
                    for (int c = 0; c < ColsPerLane; ++c)
                        probabilities[row * BK + first_column + c] = half(0.0f);
                    continue;
                }
                float tile_m = -INFINITY;
                for (int c = 0; c < ColsPerLane; ++c)
                    tile_m = max(tile_m, scores[row * BK + first_column + c]);
                for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                    tile_m = max(tile_m, simd_shuffle_xor(tile_m, offset));
                float old_m = row_m[row];
                if (isinf(tile_m)) {
                    for (int c = 0; c < ColsPerLane; ++c)
                        probabilities[row * BK + first_column + c] = half(0.0f);
                    if (lane == 0)
                        row_factor[row] = 1.0f;
                } else {
                    float new_m = max(old_m, tile_m);
                    float factor = isinf(old_m) ? 0.0f : fast::exp(old_m - new_m);
                    float part = 0.0f;
                    for (int c = 0; c < ColsPerLane; ++c) {
                        int column = first_column + c;
                        float score = scores[row * BK + column];
                        bool active = !isinf(score);
                        float weight = active ? fast::exp(score - new_m) : 0.0f;
                        part += weight;
                        probabilities[row * BK + column] = half(
                            weight * (active ? tile_value_scales[column] / block_scale : 0.0f));
                    }
                    for (ushort offset = SoftmaxLanes / 2; offset > 0; offset >>= 1)
                        part += simd_shuffle_xor(part, offset);
                    if (lane == 0) {
                        row_m[row] = new_m;
                        row_l[row] = row_l[row] * factor + part;
                        row_factor[row] = factor;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short i = 0; i < output_tile.get_capacity(); ++i) {
            auto coord = output_tile.get_multidimensional_index(i);
            if (output_tile.is_valid_element(i))
                output_tile[i] *= row_factor[coord[1]];
        }
        auto v_slice = v_tensor.template slice<OutDim, BK>(
            int(sg) * OutDim, token);
        av_op.run(p_tensor, v_slice, output_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < ActiveRows) {
        int idx = (bh * ActiveRows + int(tid)) * blocks + block;
        sums[idx] = row_l[tid];
        maxs[idx] = row_m[tid];
    }
    for (short i = 0; i < output_tile.get_capacity(); ++i) {
        auto coord = output_tile.get_multidimensional_index(i);
        if (output_tile.is_valid_element(i) && coord[1] < ActiveRows) {
            int row = bh * ActiveRows + coord[1];
            int dimension = int(sg) * OutDim + coord[0];
            partials[(row * blocks + block) * Dim + dimension] = output_tile[i] * block_scale;
        }
    }
}
"""


_MPP_ATTENTION_SOURCE = r"""
    uint tid = thread_index_in_threadgroup;
    uint3 group = threadgroup_position_in_grid;
    constexpr int ActiveRows = ChunkRows;
    constexpr int TotalRows = Repeats * QueryLength;
    threadgroup half q_tile[PaddedRows * Dim];
    threadgroup float scores[PaddedRows * 64];
    threadgroup half probabilities[PaddedRows * 64];
    threadgroup float row_m[PaddedRows];
    threadgroup float row_l[PaddedRows];
    threadgroup float row_factor[PaddedRows];
    // Per-warp scale maxima, then the tile's key and value scales.
    threadgroup float value_scale_max[8 + 2 * 64];
    threadgroup float query_scales[PaddedRows];

    int batch = int(group.y);
    int kv_head = int(group.x) / Chunks;
    int row_base = (int(group.x) % Chunks) * ChunkRows;
    if (int(tid) < PaddedRows) {
        int row = int(tid);
        float maximum = 0.0f;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            for (int d = 0; d < Dim; ++d)
                maximum = max(maximum, abs(float(queries[
                    batch * queries_strides[0] + head * queries_strides[1] +
                    position * queries_strides[2] + d])));
        }
        query_scales[row] = max(1.0f, maximum / 60000.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < PaddedRows * Dim; i += 32 * Warps) {
        int row = i / Dim;
        if (row < ActiveRows && row_base + row < TotalRows) {
            int head = kv_head * Repeats + (row_base + row) / QueryLength;
            int position = (row_base + row) % QueryLength;
            q_tile[i] = half(queries[
                batch * queries_strides[0] + head * queries_strides[1] +
                position * queries_strides[2] + i % Dim] / query_scales[row]);
        } else {
            q_tile[i] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tokens = int(params[0]);
    int blocks = int(params[1]);
    float attention_scale = as_type<float>(params[2]);
    int bank = int(banks[batch]);
    int key_word_offset = bank * int(keys_strides[0]) +
        kv_head * int(keys_strides[1]);
    int value_word_offset = bank * int(values_strides[0]) +
        kv_head * int(values_strides[1]);
    int key_scale_offset = bank * int(key_scales_strides[0]) +
        kv_head * int(key_scales_strides[1]);
    int value_scale_offset = bank * int(value_scales_strides[0]) +
        kv_head * int(value_scales_strides[1]);
    affine_attention_impl<
        Dim, Repeats, QueryLength, ChunkRows, Chunks, PaddedRows, Warps,
        NumKvHeads, Bits, ValuesPerWord, Accumulator, HasMask>(
        (device uchar*)(keys + key_word_offset),
        key_scales + key_scale_offset,
        (device uchar*)(values + value_word_offset),
        value_scales + value_scale_offset,
        partials,
        sums,
        maxs,
        tokens,
        blocks,
        int(valid_starts[batch]),
        int(valid_ends[batch]),
        int(keys_strides[2]),
        int(values_strides[2]),
        int(key_scales_strides[2]),
        int(value_scales_strides[2]),
        mask + batch * mask_strides[0] + kv_head * Repeats * mask_strides[1],
        int(mask_strides[1]),
        int(mask_strides[2]),
        int(mask_strides[3]),
        int(hidden[batch]),
        bool(params[3]),
        attention_scale,
        tid,
        simdgroup_index_in_threadgroup,
        group,
        q_tile,
        scores,
        probabilities,
        row_m,
        row_l,
        row_factor,
        value_scale_max,
        query_scales);
"""


_MPP_REDUCE_SOURCE = r"""
    uint dimension = thread_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.x;
    int blocks = int(params[1]);
    threadgroup float global_m;
    threadgroup float global_l;
    if (dimension == 0) {
        // A sink is one extra logit in the softmax denominator with no value.
        float maximum = HasSinks ? row_sinks[row] : -INFINITY;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                maximum = max(maximum, maxs[idx]);
        }
        float normalizer = HasSinks ? fast::exp(row_sinks[row] - maximum) : 0.0f;
        for (int block = 0; block < blocks; ++block) {
            int idx = int(row) * blocks + block;
            if (sums[idx] > 0.0f)
                normalizer += sums[idx] * fast::exp(maxs[idx] - maximum);
        }
        global_m = maximum;
        global_l = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float value = 0.0f;
    for (int block = 0; block < blocks; ++block) {
        int idx = int(row) * blocks + block;
        if (sums[idx] > 0.0f)
            value += partials[idx * Dim + int(dimension)] *
                fast::exp(maxs[idx] - global_m);
    }
    output[int(row) * Dim + int(dimension)] = global_l > 0.0f
        ? value / global_l : 0.0f;
"""


_MPP_ROWS_SOURCE = r"""
    // One simdgroup scores 16 of its KV head's (repeat, position) rows; scores and
    // value accumulators stay in its registers. On the tensor unit a lane owns rows
    // {fm, fm + 8} and columns fn..fn+3 of every 16 of a matmul2d destination.
    constexpr int BK = 64;
    constexpr int PD = Dim % 64 == 0 ? 64 : 32;
    constexpr int Slots = BK / 4;
    constexpr int OCap = PD / 2;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr float Masked = -3.0e38f;
    constexpr float Live = -1.0e38f;
    uint lane = thread_index_in_simdgroup;
    uint3 group = threadgroup_position_in_grid;
    int fm = int(((lane >> 2) & 4) | ((lane >> 1) & 3));
    int fn = int((((lane >> 2) & 2) | (lane & 1)) * 4);

    int batch = int(group.y);
    int bank = int(banks[batch]);
    int kv_head = int(group.x) / Chunks;
    int row_base = (int(group.x) % Chunks) * 16;
    int block = int(group.z);
    int tokens = int(params[0]);
    int blocks = int(params[1]);
    float attention_scale = as_type<float>(params[2]);
    bool causal = bool(params[3]);
    int valid_start = int(valid_starts[batch]);
    int valid_end = int(valid_ends[batch]);
    int ntiles = (tokens + BK - 1) / BK;
    int tiles_per_block = params[4] ? int(params[4]) : (ntiles + blocks - 1) / blocks;
    const int cut = int(params[5]);
    const int shift = batch * int(params[6]);
    int tile_begin = block * tiles_per_block;
    int tile_end = min(ntiles, tile_begin + tiles_per_block);

    auto key_scale = key_scales + bank * int(key_scales_strides[0]) +
        kv_head * int(key_scales_strides[1]);
    auto value_scale = value_scales + bank * int(value_scales_strides[0]) +
        kv_head * int(value_scales_strides[1]);
    int key_scale_stride = int(key_scales_strides[2]);
    int value_scale_stride = int(value_scales_strides[2]);
    int mask_stride = int(mask_strides[3]);

    using KVFormat = metal::conditional_t<Bits == 4, int4b_format, int8_t>;
    using KVStorage = metal::conditional_t<Bits == 4, uchar, int8_t>;
    using KVTensor = tensor<device KVFormat, dextents<int, 2>, tensor_inline>;
    using RowTensor = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    KVTensor k_tensor(
        reinterpret_cast<device KVStorage*>((device uchar*)(keys +
            bank * int(keys_strides[0]) + kv_head * int(keys_strides[1]))),
        dextents<int, 2>{Dim, int(params[7])},
        array<int, 2>{1, int(keys_strides[2]) * ValuesPerWord});
    KVTensor v_tensor(
        reinterpret_cast<device KVStorage*>((device uchar*)(values +
            bank * int(values_strides[0]) + kv_head * int(values_strides[1]))),
        dextents<int, 2>{Dim, int(params[7])},
        array<int, 2>{1, int(values_strides[2]) * ValuesPerWord});

    threadgroup half q_tile[16 * Dim];
    threadgroup half p_tile[16 * BK];
    threadgroup float query_scales[16];
    if (lane < 16) {
        int row = row_base + int(lane);
        float maximum = 0.0f;
        if (row < TotalRows) {
            int offset = batch * int(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * int(queries_strides[1]) +
                (row % QueryLength) * int(queries_strides[2]);
            for (int d = 0; d < Dim; ++d)
                maximum = max(maximum, abs(float(queries[offset + d])));
        }
        query_scales[lane] = max(1.0f, maximum / 60000.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(lane); i < 16 * Dim; i += 32) {
        int row = row_base + i / Dim;
        if (row < TotalRows) {
            int offset = batch * int(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * int(queries_strides[1]) +
                (row % QueryLength) * int(queries_strides[2]);
            q_tile[i] = half(float(queries[offset + i % Dim]) / query_scales[i / Dim]);
        } else {
            q_tile[i] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    RowTensor q_tensor(q_tile, dextents<int, 2>{Dim, 16});
    RowTensor p_tensor(p_tile, dextents<int, 2>{BK, 16});
    auto q_slice = q_tensor.template slice<Dim, 16>(0, 0);
    auto p_slice = p_tensor.template slice<BK, 16>(0, 0);

    float gain[2];
    int row_end[2];
    bool live[2];
    long mask_row[2];
    uint unread = uint(hidden[batch]);
    int unmasked_end = valid_end - 32 + int(clz(unread));
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        int row = row_base + fm + 8 * i;
        int position = row % QueryLength;
        live[i] = row < TotalRows;
        gain[i] = query_scales[fm + 8 * i] * attention_scale;
        row_end[i] = causal ? valid_end - QueryLength + position + 1 : valid_end;
        mask_row[i] = batch * long(mask_strides[0]) +
            (kv_head * Repeats + row / QueryLength) * long(mask_strides[1]) +
            position * long(mask_strides[2]);
        if (live[i])
            unmasked_end = min(unmasked_end, row_end[i]);
    }
    unmasked_end = HasMask ? 0 : simd_min(unmasked_end);

    constexpr auto qk_desc = matmul2d_descriptor(16, BK, Dim, false, true, false);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, PD, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto k_first = k_tensor.template slice<Dim, BK>(0, tile_begin * BK);
    auto v_first = v_tensor.template slice<PD, BK>(0, tile_begin * BK);
    using STile = decltype(qk_op.template get_destination_cooperative_tensor<
        decltype(q_slice), decltype(k_first), float>());
    using OTile = decltype(pv_op.template get_destination_cooperative_tensor<
        decltype(p_slice), decltype(v_first), float>());
    if (LaneLayout) {
        STile s_ct;
        OTile o_ct;
        #pragma clang loop unroll(full)
        for (short e = 0; e < BK / 2; ++e) {
            auto at = s_ct.get_multidimensional_index(e);
            partials[int(lane) * (BK / 2 + OCap) + e] = float(at[1] * BK + at[0]);
        }
        #pragma clang loop unroll(full)
        for (short e = 0; e < OCap; ++e) {
            auto at = o_ct.get_multidimensional_index(e);
            partials[int(lane) * (BK / 2 + OCap) + BK / 2 + e] =
                float(at[1] * BK + at[0]);
        }
        return;
    }
    float o[(Dim / PD) * OCap];
    #pragma clang loop unroll(full)
    for (short k = 0; k < (Dim / PD) * OCap; ++k) o[k] = 0.0f;

    // The partition's largest value scale keeps the FP16 probabilities <= 1.
    float block_scale = 0.0f;
    // Unseen values must not change the rounding of visible probabilities.
    for (int t = max(valid_start, tile_begin * BK) + int(lane);
         t < min(valid_end, tile_end * BK); t += 32) {
        if (!((unread >> min(valid_end - 1 - t, 31)) & 1u))
            block_scale = max(block_scale, float(value_scale[(t + (t >= cut ? shift : 0)) * value_scale_stride]));
    }
    block_scale = simd_max(block_scale);
    block_scale = block_scale > 0.0f ? block_scale : 1.0f;

    float row_m[2] = {Masked, Masked};
    float row_l[2] = {0.0f, 0.0f};
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        int token = tile * BK;
        if (token + BK <= valid_start || token >= valid_end)
            continue;

        const int offset = token >= cut ? shift : 0;
        STile s_ct;
        auto k_slice = k_tensor.template slice<Dim, BK>(0, token + offset);
        qk_op.run(q_slice, k_slice, s_ct);
        float s[2][Slots];
        #pragma clang loop unroll(full)
        for (short e = 0; e < BK / 2; ++e) {
            auto at = s_ct.get_multidimensional_index(e);
            s[at[1] >> 3][(at[0] >> 4) * 4 + (at[0] & 3)] = s_ct[e];
        }

        float value_gain[Slots];
        float tile_m[2] = {Masked, Masked};
        if (token >= valid_start && token + BK <= unmasked_end) {
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                int t = token + (k / 4) * 16 + fn + k % 4;
                float ks = float(key_scale[(t + offset) * key_scale_stride]);
                value_gain[k] = float(value_scale[(t + offset) * value_scale_stride]) / block_scale;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    s[i][k] *= gain[i] * ks;
                    tile_m[i] = max(tile_m[i], s[i][k]);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                int t = token + (k / 4) * 16 + fn + k % 4;
                int stored = min(t, tokens - 1);
                float ks = float(key_scale[(stored + offset) * key_scale_stride]);
                value_gain[k] =
                    float(value_scale[(stored + offset) * value_scale_stride]) / block_scale;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    bool on = live[i] && t >= valid_start && t < row_end[i] &&
                        !((unread >> clamp(valid_end - 1 - t, 0, 31)) & 1);
                    if (HasMask)
                        on = on && mask[mask_row[i] + t * mask_stride];
                    s[i][k] = on ? s[i][k] * gain[i] * ks : Masked;
                    tile_m[i] = max(tile_m[i], s[i][k]);
                }
            }
        }

        // Online softmax; the four lanes of a row differ in lane bits 0 and 3.
        float factor[2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            tile_m[i] = max(tile_m[i], simd_shuffle_xor(tile_m[i], ushort(1)));
            tile_m[i] = max(tile_m[i], simd_shuffle_xor(tile_m[i], ushort(8)));
            float new_m = max(row_m[i], tile_m[i]);
            factor[i] = row_m[i] > Live ? fast::exp(row_m[i] - new_m) : 0.0f;
            row_m[i] = new_m;
            float part = 0.0f;
            #pragma clang loop unroll(full)
            for (short k = 0; k < Slots; ++k) {
                float weight = s[i][k] > Live ? fast::exp(s[i][k] - new_m) : 0.0f;
                part += weight;
                p_tile[(fm + 8 * i) * BK + (k / 4) * 16 + fn + k % 4] =
                    half(weight * value_gain[k]);
            }
            part += simd_shuffle_xor(part, ushort(1));
            part += simd_shuffle_xor(part, ushort(8));
            row_l[i] = row_l[i] * factor[i] + part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short d = 0; d < Dim / PD; ++d) {
            OTile o_ct;
            #pragma clang loop unroll(full)
            for (short e = 0; e < OCap; ++e) {
                auto at = o_ct.get_multidimensional_index(e);
                o_ct[e] = o[d * OCap + e] * factor[at[1] >> 3];
            }
            auto v_slice = v_tensor.template slice<PD, BK>(PD * d, token + offset);
            pv_op.run(p_slice, v_slice, o_ct);
            #pragma clang loop unroll(full)
            for (short e = 0; e < OCap; ++e) o[d * OCap + e] = o_ct[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int out_row = (int(group.y) * NumKvHeads + int(group.x)) * 16;
    OTile o_ct;
    #pragma clang loop unroll(full)
    for (short d = 0; d < Dim / PD; ++d) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < OCap; ++e) {
            auto at = o_ct.get_multidimensional_index(e);
            partials[((out_row + at[1]) * blocks + block) * Dim + PD * d + at[0]] =
                o[d * OCap + e] * block_scale;
        }
    }
    if (fn == 0) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            int idx = (out_row + fm + 8 * i) * blocks + block;
            sums[idx] = row_l[i];
            maxs[idx] = row_m[i];
        }
    }
"""


_SIMD_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;

inline uint4 load4(const device uint *p, int group, long stride) {
    p += 4 * group * stride;
    if (stride == 1)
        return uint4(*reinterpret_cast<const device packed_uint4*>(p));
    return uint4(p[0], p[stride], p[2 * stride], p[3 * stride]);
}
"""


@cache
def _simd_lanes_as_assumed() -> bool:
    try:
        probe = mx.fast.metal_kernel(
            name="affine8_simd_matrix_layout",
            input_names=["tile"],
            output_names=["owned"],
            header="#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
            source="""
                simdgroup_float8x8 m;
                simdgroup_load(m, tile, 8);
                uint i = thread_index_in_simdgroup * 2;
                owned[i] = m.thread_elements()[0];
                owned[i + 1] = m.thread_elements()[1];
            """,
        )
        owned = probe(
            inputs=[mx.arange(64, dtype=mx.float32)],
            output_shapes=[(32, 2)],
            output_dtypes=[mx.float32],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
        )[0].tolist()
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        logger.debug("SIMD matrix probe failed", exc_info=True)
        return False
    for lane, pair in enumerate(owned):
        row = 4 * (lane >> 4) + ((lane >> 1) & 3)
        column = 4 * ((lane >> 3) & 1) + 2 * (lane & 1)
        start = 8 * row + column
        if pair != [start, start + 1]:
            return False
    return True


_SIMD_ATTENTION_SOURCE = r"""
    constexpr int D = 128;
    constexpr int TokFrags = 4;
    constexpr int SimdGroups = 2;
    constexpr int TotalRows = Repeats * QueryLength;
    constexpr int BT = 8 * TokFrags;
    constexpr float Masked = -3.0e38f;
    constexpr float Live = -1.0e38f;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint3 group = threadgroup_position_in_grid;
    // Apple's 8x8 simdgroup matrix layout: a lane owns (fm, fn) and (fm, fn + 1).
    const int fm = int(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
    const int fn = int(((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
    const int batch = int(group.y);
    const int bank = int(banks[batch]);
    const int kv_head = int(group.x) / Chunks;
    const int row_base = (int(group.x) % Chunks) * 16;
    const int block = int(group.z);
    const int tokens = int(params[0]);
    const int blocks = int(params[1]) / SimdGroups;
    // Scores use log2 units. The partial maxima return to natural units.
    const float qgain = as_type<float>(params[2]) * 1.4426950408889634f;
    const bool causal = bool(params[3]);
    const int valid_start = int(valid_starts[batch]);
    const int valid_end = int(valid_ends[batch]);

    threadgroup float qp[16 * 8 * 16];
    for (int i = int(sg * 32u + lane); i < 2048; i += 32 * SimdGroups) {
        int f = i >> 7;
        int k = (i >> 4) & 7;
        int n = i & 15;
        int row = row_base + n;
        float value = 0.0f;
        if (row < TotalRows) {
            int dim = 64 * (f >> 3) + 16 * (k >> 1) + 2 * (f & 7) + (k & 1);
            value = float(queries[
                batch * long(queries_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * long(queries_strides[1]) +
                (row % QueryLength) * long(queries_strides[2]) +
                dim * long(queries_strides[3])]) * qgain;
        }
        qp[i] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row_end[2][2];
    bool live[2][2];
    long mask_row[2][2];
    const uint unread = uint(hidden[batch]);
    // RowLayout.seen clamps every distance past 31 to bit 31.
    int unmasked_end = (unread >> 31) ? 0 : valid_end - 32 + int(clz(unread));
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 2; ++e) {
            int row = row_base + 8 * j + fn + e;
            int position = row % QueryLength;
            live[j][e] = row < TotalRows;
            row_end[j][e] = causal ? valid_end - QueryLength + position + 1 : valid_end;
            mask_row[j][e] = batch * long(mask_strides[0]) +
                (kv_head * Repeats + row / QueryLength) * long(mask_strides[1]) +
                position * long(mask_strides[2]);
            if (live[j][e])
                unmasked_end = min(unmasked_end, row_end[j][e]);
        }
    }
    // Tiles inside [valid_start, unmasked_end) skip the per-element tests.
    unmasked_end = HasMask ? 0 : simd_min(unmasked_end);

    const device uint* kbase = keys + bank * long(keys_strides[0]) +
        kv_head * long(keys_strides[1]);
    const device uint* vbase = values + bank * long(values_strides[0]) +
        kv_head * long(values_strides[1]);
    const long kstride = long(keys_strides[2]);
    const long vstride = long(values_strides[2]);
    auto kscale = key_scales + bank * long(key_scales_strides[0]) +
        kv_head * long(key_scales_strides[1]);
    auto vscale = value_scales + bank * long(value_scales_strides[0]) +
        kv_head * long(value_scales_strides[1]);
    const long kss = long(key_scales_strides[2]);
    const long vss = long(value_scales_strides[2]);
    const long mask_stride = long(mask_strides[3]);

    simdgroup_float8x8 o[16][2];
    #pragma clang loop unroll(full)
    for (short g = 0; g < 16; ++g) {
        o[g][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o[g][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m[2][2] = {{Masked, Masked}, {Masked, Masked}};
    float l[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    const int ntiles = (tokens + BT - 1) / BT;
    const int tiles_per_block = (ntiles + blocks - 1) / blocks;
    const int tile_begin = block * tiles_per_block;
    const int tile_end = min(ntiles, tile_begin + tiles_per_block);
    for (int tile = tile_begin + int(sg); tile < tile_end; tile += SimdGroups) {
        const int t0 = tile * BT;
        if (t0 + BT <= valid_start || t0 >= valid_end)
            continue;
        const bool full = t0 >= valid_start && t0 + BT <= unmasked_end;

        uint4 kw[TokFrags][2];
        float ks[TokFrags];
        float vs[TokFrags];
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int t = min(t0 + 8 * tf + fm, tokens - 1);
            auto kr = kbase + long(t) * kstride;
            kw[tf][0] = load4(kr, fn >> 1, keys_strides[3]);
            kw[tf][1] = load4(kr, (fn >> 1) + 4, keys_strides[3]);
            ks[tf] = float(kscale[long(t) * kss]);
            vs[tf] = float(vscale[long(t) * vss]);
        }

        simdgroup_float8x8 s[TokFrags][2];
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            s[tf][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s[tf][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (short f = 0; f < 16; ++f) {
            simdgroup_float8x8 qb0, qb1;
            simdgroup_load(qb0, qp + f * 128, 16);
            simdgroup_load(qb1, qp + f * 128 + 8, 16);
            #pragma clang loop unroll(full)
            for (short tf = 0; tf < TokFrags; ++tf) {
                char4 c = as_type<char4>(kw[tf][f >> 3][(f & 7) >> 1]);
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(c[(f & 1) * 2]);
                a.thread_elements()[1] = float(c[(f & 1) * 2 + 1]);
                simdgroup_multiply_accumulate(s[tf][0], a, qb0, s[tf][0]);
                simdgroup_multiply_accumulate(s[tf][1], a, qb1, s[tf][1]);
            }
        }

        float tile_m[2][2] = {{Masked, Masked}, {Masked, Masked}};
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int t = t0 + 8 * tf + fm;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 2; ++e) {
                    float x = s[tf][j].thread_elements()[e] * ks[tf];
                    if (!full) {
                        bool on = live[j][e] && t >= valid_start &&
                            t < row_end[j][e] && t < tokens &&
                            !((unread >> clamp(valid_end - 1 - t, 0, 31)) & 1u);
                        if (HasMask)
                            on = on && mask[mask_row[j][e] +
                                long(min(t, tokens - 1)) * mask_stride];
                        x = on ? x : Masked;
                    }
                    s[tf][j].thread_elements()[e] = x;
                    tile_m[j][e] = max(tile_m[j][e], x);
                }
            }
        }
        float factor[2][2];
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                float x = tile_m[j][e];
                x = max(x, simd_shuffle_xor(x, ushort(2)));
                x = max(x, simd_shuffle_xor(x, ushort(4)));
                x = max(x, simd_shuffle_xor(x, ushort(16)));
                float new_m = max(m[j][e], x);
                factor[j][e] = m[j][e] > Live ? fast::exp2(m[j][e] - new_m) : 0.0f;
                m[j][e] = new_m;
                l[j][e] *= factor[j][e];
            }
        }
        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 2; ++e) {
                    float x = s[tf][j].thread_elements()[e];
                    float p = x > Live ? fast::exp2(x - m[j][e]) : 0.0f;
                    l[j][e] += p;
                    s[tf][j].thread_elements()[e] = p * vs[tf];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (short g = 0; g < 16; ++g) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                o[g][j].thread_elements()[0] *= factor[j][0];
                o[g][j].thread_elements()[1] *= factor[j][1];
            }
        }

        #pragma clang loop unroll(full)
        for (short tf = 0; tf < TokFrags; ++tf) {
            int ta = min(t0 + 8 * tf + fn, tokens - 1);
            int tb = min(t0 + 8 * tf + fn + 1, tokens - 1);
            uint4 va = load4(vbase + long(ta) * vstride, fm, values_strides[3]);
            uint4 vb = load4(vbase + long(tb) * vstride, fm, values_strides[3]);
            #pragma clang loop unroll(full)
            for (short g = 0; g < 16; ++g) {
                char4 ca = as_type<char4>(va[g >> 2]);
                char4 cb = as_type<char4>(vb[g >> 2]);
                simdgroup_float8x8 a;
                a.thread_elements()[0] = float(ca[g & 3]);
                a.thread_elements()[1] = float(cb[g & 3]);
                simdgroup_multiply_accumulate(o[g][0], a, s[tf][0], o[g][0]);
                simdgroup_multiply_accumulate(o[g][1], a, s[tf][1], o[g][1]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 2; ++e) {
            float x = l[j][e];
            x += simd_shuffle_xor(x, ushort(2));
            x += simd_shuffle_xor(x, ushort(4));
            x += simd_shuffle_xor(x, ushort(16));
            l[j][e] = x;
        }
    }
    const int total_blocks = blocks * SimdGroups;
    const int out_block = block * SimdGroups + int(sg);
    const long out_row = long(batch * NumKvHeads * Chunks + int(group.x)) * 16;
    #pragma clang loop unroll(full)
    for (short g = 0; g < 16; ++g) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                long row = out_row + 8 * j + fn + e;
                partials[(row * total_blocks + out_block) * D + 16 * fm + g] =
                    o[g][j].thread_elements()[e];
            }
        }
    }
    if ((lane & 22u) == 0u) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (short e = 0; e < 2; ++e) {
                long idx = (out_row + 8 * j + fn + e) * total_blocks + out_block;
                sums[idx] = l[j][e];
                maxs[idx] = m[j][e] * 0.6931471805599453f;
            }
        }
    }
"""


@cache
def _mpp_attention_kernel(
    dim: int,
    repeats: int,
    query_length: int,
    chunk_rows: int,
    chunks: int,
    padded_rows: int,
    warps: int,
    kv_heads: int,
    bits: int = _BITS,
    rows: bool = False,
    *,
    simd: bool = False,
):
    variant = "simd" if simd else "rows" if rows else "mpp"
    source = _MPP_ROWS_SOURCE if rows else _MPP_ATTENTION_SOURCE
    return mx.fast.metal_kernel(
        name=(
            f"affine{bits}_{variant}_d{dim}_r{repeats}_"
            f"l{query_length}_c{chunk_rows}x{chunks}_m{padded_rows}_w{warps}_"
            f"h{kv_heads}"
        ),
        input_names=[
            "queries",
            "keys",
            "key_scales",
            "values",
            "value_scales",
            "valid_starts",
            "valid_ends",
            "banks",
            "hidden",
            "mask",
            "params",
        ],
        output_names=["partials", "sums", "maxs"],
        header=_SIMD_HEADER if simd else _MPP_HEADER,
        source=_SIMD_ATTENTION_SOURCE if simd else source,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


@cache
def _mpp_reduce_kernel(dim: int):
    return mx.fast.metal_kernel(
        name=f"affine_mpp_reduce_d{dim}",
        input_names=["partials", "sums", "maxs", "row_sinks", "params"],
        output_names=["output"],
        header="using namespace metal;\n",
        source=_MPP_REDUCE_SOURCE,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "fast"},
    )


def _float_bits(value: float) -> int:
    return struct.unpack("I", struct.pack("f", value))[0]


@lru_cache(maxsize=1)
def _tensor_ops_available() -> bool:
    # Systems without Metal TensorOps fail the first launch and use the portable path.
    return hasattr(mx, "metal") and mx.metal.is_available()


def _padded_rows(active_rows: int) -> int:
    return max(8, ((active_rows + 7) // 8) * 8)


def _attention_blocks(tokens: int, kv_heads: int, dim: int) -> int:
    token_tiles = (tokens + 63) // 64
    target_groups = 256 if dim <= 64 else 168
    return min(token_tiles, max(1, (target_groups + kv_heads - 1) // kv_heads))


def _attention_warps(dim: int) -> int:
    if dim <= 64:
        return 1
    if dim == 96:
        return 3
    return 4


@cache
def _rows_lanes_as_assumed(dim: int, bits: int) -> bool:
    values_per_word = 32 // bits
    packed = mx.zeros((1, 1, 64, dim // values_per_word), dtype=mx.uint32)
    scales = mx.ones((1, 1, 64))
    columns = 64 if dim % 64 == 0 else 32
    try:
        owned = _mpp_attention_kernel(dim, 1, 1, 16, 1, 16, 1, 1, bits, True)(
            inputs=[
                mx.zeros((1, 1, 1, dim), dtype=mx.float16),
                packed,
                scales,
                packed,
                scales,
                mx.zeros((1,), dtype=mx.int32),
                mx.full((1,), 64, dtype=mx.int32),
                mx.zeros((1,), dtype=mx.int32),
                mx.zeros((1,), dtype=mx.int32),
                mx.ones((1, 1, 1, 64), dtype=mx.bool_),
                mx.array([64, 1, 0, 0, 0, 0, 0, 64], dtype=mx.uint32),
            ],
            template=[
                ("Dim", dim),
                ("Repeats", 1),
                ("QueryLength", 1),
                ("ChunkRows", 16),
                ("Chunks", 1),
                ("PaddedRows", 16),
                ("Warps", 1),
                ("NumKvHeads", 1),
                ("Bits", bits),
                ("ValuesPerWord", values_per_word),
                ("Accumulator", mx.float32),
                ("HasMask", False),
                ("LaneLayout", True),
            ],
            output_shapes=[(32, 32 + columns // 2), (1,), (1,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
        )[0].tolist()
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        owned = []
    holds = len(owned) == 32
    for lane, elements in enumerate(owned):
        fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
        fn = (((lane >> 2) & 2) | (lane & 1)) * 4
        assumed = [
            row * 64 + block + fn + column
            for width in (64, columns)
            for row in (fm, fm + 8)
            for block in range(0, width, 16)
            for column in range(4)
        ]
        holds = holds and sorted(elements[:32]) + sorted(elements[32:]) == assumed
    if not holds:
        logger.warning(
            "Affine%d rows attention is off for d=%d: its lane layout check "
            "failed; using the chunked kernel",
            bits,
            dim,
        )
    return holds


def _takes_simd(cache) -> bool:
    codec = cache.key_codec
    return (
        isinstance(codec, Affine8Codec)
        and codec.dim == 128
        and _simd_lanes_as_assumed()
    )


def _unpacks_lazily(keys: int, dim: int) -> bool:
    return 2 * keys * dim * mx.float32.size <= _MAX_LAZY_UNPACKED_BYTES


def _native_attention(
    cache,
    queries: mx.array,
    keys_state: TurboQuantMSEState,
    values_state: TurboQuantMSEState,
    scale: float,
    mask,
    sinks: mx.array | None = None,
    ordered: tuple[int, int, int] | None = None,
    rows_kernel: bool | None = None,
    spans: mx.array | None = None,
    *,
    simd: bool = False,
) -> mx.array | None:
    if (
        mx.default_device() != mx.gpu
        or (not simd and not _tensor_ops_available())
        or queries.ndim != 4
        or queries.dtype not in (mx.float16, mx.bfloat16)
    ):
        return None
    if (
        not isinstance(cache.key_codec, (Affine4Codec, Affine8Codec))
        or not isinstance(cache.value_codec, (Affine4Codec, Affine8Codec))
        or cache.key_codec.bits != cache.value_codec.bits
        or not isinstance(keys_state, TurboQuantMSEState)
        or not isinstance(values_state, TurboQuantMSEState)
        or keys_state.indices.ndim != 4
        or values_state.indices.ndim != 4
        or keys_state.norms.ndim != 3
        or values_state.norms.ndim != 3
    ):
        return None
    batch, query_heads, query_length, dim = queries.shape
    kv_heads = keys_state.norms.shape[1]
    if (
        dim != cache.key_codec.dim
        or dim != cache.value_codec.dim
        or kv_heads <= 0
        or (spans is None and keys_state.norms.shape[0] != batch)
        or values_state.norms.shape != keys_state.norms.shape
        or keys_state.indices.shape[:3] != keys_state.norms.shape
        or values_state.indices.shape != keys_state.indices.shape
        or keys_state.indices.shape[-1]
        != (dim + cache.key_codec.values_per_word - 1)
        // cache.key_codec.values_per_word
        or keys_state.indices.dtype != mx.uint32
        or values_state.indices.dtype != mx.uint32
        or keys_state.norms.dtype not in (mx.float16, mx.float32)
        or values_state.norms.dtype != keys_state.norms.dtype
        or dim % 32
        or dim > 512
        or query_heads % kv_heads
        or query_length < 1
        or (sinks is not None and sinks.size != query_heads)
    ):
        return None
    if simd and (
        not _takes_simd(cache)
        or (
            spans is None
            and query_length <= 4
            and _unpacks_lazily(keys_state.norms.size, dim)
        )
    ):
        return None
    repeats = query_heads // kv_heads
    warps = 1 if rows_kernel or simd else _attention_warps(dim)
    total_rows = repeats * query_length
    group = 16 if rows_kernel or simd else min(total_rows, _MAX_PADDED_ROWS)
    max_query_length = (
        _MAX_NATIVE_QUERY_LENGTH if dim > 128 else _MAX_NATIVE_QUERY_LENGTH_SMALL_DIM
    )
    if not group or dim % warps or query_length > max_query_length:
        return None
    chunks = (total_rows + group - 1) // group
    padded_rows = _padded_rows(group)
    physical = _state_length(keys_state)
    tokens, cut, stride = ordered or (physical, 0, 0)
    if (
        (tokens < _MIN_NATIVE_TOKENS and not ordered)
        or keys_state.indices.nbytes <= 4096
        or _state_length(values_state) != physical
    ):
        return None

    is_batch = isinstance(cache, (BatchAffine4KVCache, BatchAffine8KVCache))
    valid_starts = (
        cache.left_padding.astype(mx.int32)
        if is_batch
        else mx.zeros((batch,), dtype=mx.int32)
    )
    causal = isinstance(mask, str) and mask == "causal"
    has_mask = isinstance(mask, mx.array)
    if isinstance(mask, mx.array):
        if mask.dtype != mx.bool_:
            return None
    elif mask is None or causal:
        mask = mx.array(True)
    else:
        return None
    # After trim_rows each row stops at its own end, also for a mask-less decode.
    row_ends = getattr(cache, "_row_ends", None) if is_batch else None
    if row_ends is not None and len(row_ends) == batch:
        valid_ends = mx.array([min(int(e), tokens) for e in row_ends], dtype=mx.int32)
    else:
        valid_ends = mx.full((batch,), tokens, dtype=mx.int32)
    banks = mx.array(list(range(batch)), dtype=mx.int32)
    hidden = mx.array([0] * batch, dtype=mx.int32)
    if spans is not None:
        valid_starts, valid_ends, banks, hidden = mx.contiguous(spans.T)

    if (
        not simd
        and rows_kernel is None
        and dim <= _ROWS_MAX_DIM
        and is_nax_available()
        and _rows_lanes_as_assumed(dim, cache.key_codec.bits)
    ):
        candidate, stock = (
            partial(
                _native_attention,
                cache,
                queries,
                keys_state,
                values_state,
                scale,
                "causal" if causal else mask if has_mask else None,
                sinks,
                rows_kernel=choice,
                spans=spans,
            )
            for choice in (True, False)
        )
        shape = (batch, kv_heads, repeats, query_length, dim, cache.key_codec.bits)
        if faster_on_this_gpu(
            ("affine_rows", shape, has_mask, tokens.bit_length()), candidate, stock
        ):
            return candidate()

    if simd:
        blocks = 2 * max(1, min(tokens // 128, 512 // (batch * kv_heads * chunks)))
    elif rows_kernel:
        blocks = min(
            (tokens + 63) // 64, max(1, _ROWS_SIMDGROUPS // (batch * kv_heads * chunks))
        )
    else:
        blocks = _attention_blocks(tokens, kv_heads, dim)
    partition_tiles = ((tokens + 63) // 64 + blocks - 1) // blocks
    if ordered:
        blocks = (tokens + 1023) // 1024
        partition_tiles = ((tokens + 63) // 64 + blocks - 1) // blocks
    # Normalized probabilities are <= 1. Keep FP16 partials only when the
    # signed-code bound leaves headroom below 65,504.
    max_code = -cache.value_codec.minimum_code
    accumulator = (
        mx.float16 if partition_tiles * 64 * max_code <= 49_152 else mx.float32
    )
    params = mx.array(
        [
            tokens,
            blocks,
            _float_bits(float(scale)),
            int(causal),
            16 if ordered else 0,
            cut,
            stride,
            physical,
        ],
        dtype=mx.uint32,
    )
    grouped = queries.reshape(batch, kv_heads, repeats, query_length, dim)
    rotated = cache.key_codec.prepare_queries(grouped)
    has_sinks = sinks is not None
    row_sinks = (
        mx.broadcast_to(
            sinks.astype(mx.float32).reshape(1, kv_heads, repeats, 1),
            (batch, kv_heads, repeats, query_length),
        )
        if has_sinks
        else mx.zeros((1,), dtype=mx.float32)
    )
    # Output rows per KV head: every chunk's rows, padding included.
    head_rows = chunks * group
    rows = batch * kv_heads * head_rows
    geometry = (dim, repeats, query_length, group, chunks, padded_rows, warps, kv_heads)
    signature = (
        *geometry,
        cache.key_codec.bits,
        keys_state.norms.dtype,
        accumulator,
        has_mask,
        has_sinks,
        bool(rows_kernel),
        simd,
    )
    if _NATIVE_LAUNCHABLE.get(signature) is False:
        return None

    try:
        pass1 = (
            _mpp_attention_kernel(*geometry, cache.key_codec.bits, simd=True)
            if simd
            else _mpp_attention_kernel(
                *geometry, cache.key_codec.bits, bool(rows_kernel)
            )
        )
        # One launch: threadgroup x = kv_head * chunks + chunk, chunk fastest,
        # so the chunks of a KV head stream the same K/V tiles together.
        partials, sums, maxs = pass1(
            inputs=[
                rotated.reshape(batch, query_heads, query_length, dim),
                keys_state.indices,
                keys_state.norms,
                values_state.indices,
                values_state.norms,
                valid_starts,
                valid_ends,
                banks,
                hidden,
                mx.broadcast_to(mask, (batch, query_heads, query_length, tokens)),
                params,
            ],
            template=[
                ("Dim", dim),
                ("Repeats", repeats),
                ("QueryLength", query_length),
                ("ChunkRows", group),
                ("Chunks", chunks),
                ("PaddedRows", padded_rows),
                ("Warps", warps),
                ("NumKvHeads", kv_heads if simd else kv_heads * chunks),
                ("Bits", cache.key_codec.bits),
                ("ValuesPerWord", cache.key_codec.values_per_word),
                ("Accumulator", accumulator),
                ("HasMask", has_mask),
                ("LaneLayout", False),
            ],
            output_shapes=[
                (rows, blocks, dim),
                (rows, blocks),
                (rows, blocks),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(
                (kv_heads * chunks * 64, batch, blocks // 2)
                if simd
                else (kv_heads * chunks * 32, batch * warps, blocks)
            ),
            threadgroup=(64, 1, 1) if simd else (32, warps, 1),
        )
        if has_sinks:
            if head_rows > total_rows:
                row_sinks = mx.concatenate(
                    [
                        row_sinks.reshape(batch, kv_heads, total_rows),
                        mx.zeros(
                            (batch, kv_heads, head_rows - total_rows), dtype=mx.float32
                        ),
                    ],
                    axis=-1,
                )
            row_sinks = mx.contiguous(row_sinks).reshape(-1)
        rotated_output = _mpp_reduce_kernel(dim)(
            inputs=[partials, sums, maxs, row_sinks, params],
            template=[("Dim", dim), ("HasSinks", has_sinks)],
            output_shapes=[(batch, kv_heads, head_rows, dim)],
            output_dtypes=[mx.float32],
            grid=(rows * dim, 1, 1),
            threadgroup=(dim, 1, 1),
        )[0]
        if head_rows > total_rows:
            rotated_output = rotated_output[:, :, :total_rows]
        rotated_output = rotated_output.reshape(
            batch, kv_heads, repeats, query_length, dim
        )
        output = cache.value_codec._rotate_inverse(rotated_output)
        output = output.reshape(batch, query_heads, query_length, dim).astype(
            queries.dtype
        )
        if signature not in _NATIVE_LAUNCHABLE:
            mx.eval(output)
            _NATIVE_LAUNCHABLE[signature] = True
            logger.info(
                "Affine%d %s attention active (d=%d, repeats=%d, rows=%d)",
                cache.key_codec.bits,
                "simdgroup" if simd else "TensorOps",
                dim,
                repeats,
                query_length,
            )
        return output
    except (RuntimeError, ValueError) as error:
        if is_command_buffer_error(error):
            raise
        _NATIVE_LAUNCHABLE[signature] = False
        logger.warning(
            "Affine%d %s attention unavailable for d=%d r=%d l=%d",
            cache.key_codec.bits,
            "simdgroup" if simd else "TensorOps",
            dim,
            repeats,
            query_length,
        )
        logger.debug("Packed attention launch failure", exc_info=True)
        return None


class Affine4KVCache(TurboQuantKVCache):
    """Rotated signed-affine cache using TurboQuant's packed-state lifecycle.

    Float32 scales preserve the range of BF16 and float32 activations. Native
    specializations are evaluated on first use so deferred compilation failures
    can select the portable path. Warm calls stay asynchronous; execution errors
    from those calls propagate at the caller's evaluation boundary.
    """

    bits = 4
    codec_class = Affine4Codec
    quantization_scheme = AFFINE4_SCHEME
    final_layer = False

    def __init__(self, bits: float | None = None, seed: int = 0):
        bits = self.bits if bits is None else bits
        if float(bits) != self.bits:
            raise ValueError(
                f"{self.quantization_scheme} requires exactly {self.bits} bits, "
                f"got {bits}"
            )
        super().__init__(bits=self.bits, seed=int(seed))
        self._key_dim = self._value_dim = 0

    @property
    def cache_step(self):
        return _growth_step(_state_length(self.keys) if self.keys is not None else 0)

    def _bytes_per_token(self) -> int:
        state_bytes = _state_nbytes(self.keys) + _state_nbytes(self.values)
        return state_bytes // max(1, _state_length(self.keys))

    def prefill_capacity_bytes(self, tokens: int) -> int:
        """Bytes ``reserve_prefill_capacity(tokens)`` would add."""
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        rows = int(tokens) - _state_length(self.keys)
        return max(0, rows) * self._bytes_per_token()

    def prefill_spare_bytes(self) -> int:
        """Bytes of packed capacity beyond the tokens written so far."""
        if self.keys is None or not isinstance(self.offset, int):
            return 0
        return (_state_length(self.keys) - self.offset) * self._bytes_per_token()

    def reserve_prefill_capacity(self, tokens: int) -> list:
        """Size the packed state for ``tokens`` in one allocation."""
        if not self.prefill_capacity_bytes(tokens):
            return []
        rows, step = int(tokens), self.cache_step
        self.keys = _reserve_state_capacity(self.keys, self.offset, rows, step)
        self.values = _reserve_state_capacity(self.values, self.offset, rows, step)
        self._cached_state = None
        self._cached_state_offset = -1
        return [*self.keys, *self.values]

    @classmethod
    def _contiguous_packed_state(cls, state):
        state = cls._unwrap(state)
        if state is None:
            return None
        return TurboQuantMSEState(state.norms, mx.contiguous(state.indices))

    @TurboQuantKVCache.state.setter
    def state(self, value):
        if value is not None:
            value = tuple(self._contiguous_packed_state(s) for s in value)
        TurboQuantKVCache.state.fset(self, value)

    @classmethod
    def from_state(cls, state, meta_state=None):
        if meta_state is None:
            raise ValueError(f"{cls.quantization_scheme} restoration requires metadata")
        result = cls()
        result.state = state
        result.meta_state = meta_state
        result.rebuild_codecs(*result.state)
        return result

    @classmethod
    def from_cache(cls, cache, bits: float | None = None, seed: int = 0):
        result = cls(bits=bits, seed=seed)
        if cache.empty():
            return result
        if callable(getattr(cache, "keys_and_values", None)):
            keys, values = (
                cache.keys_and_values() if cache.keys is not None else (None, None)
            )
        else:
            keys, values = cache.state
        if keys is None:
            return result
        if type(cache) is cls and cache.seed == result.seed:
            result.meta_state = cache.meta_state
            result.state = (cls._unwrap(keys), cls._unwrap(values))
            result.rebuild_codecs(*result.state)
        else:
            if isinstance(cache, TurboQuantKVCache):
                keys, values = cache.dequantize(keys, values)
            result.update_and_fetch(keys, values)
        return result

    @classmethod
    def merge(cls, caches):
        batch_class = (
            BatchAffine8KVCache if cls is Affine8KVCache else BatchAffine4KVCache
        )
        return batch_class.merge(caches)

    def _ensure_codecs(self, keys: mx.array, values: mx.array):
        if keys.ndim != 4 or values.ndim != 4 or keys.shape[:3] != values.shape[:3]:
            raise ValueError(
                f"{self.quantization_scheme} keys and values must have matching B,H,T axes"
            )
        for name, tensor, seed in (
            ("key", keys, self.seed),
            ("value", values, self.seed + 1),
        ):
            dim = tensor.shape[-1]
            codec = getattr(self, f"{name}_codec")
            if codec is None:
                stored_dim = getattr(self, f"_{name}_dim", 0)
                if stored_dim and stored_dim != dim:
                    raise ValueError(
                        f"{self.quantization_scheme} {name} dimension differs from metadata"
                    )
                setattr(self, f"{name}_codec", self.codec_class(dim, seed))
                setattr(self, f"_{name}_dim", dim)
            elif codec.dim != dim:
                raise ValueError(
                    f"{self.quantization_scheme} {name} head dimension changed"
                )

    @property
    def meta_state(self):
        offset = self._phys_end if isinstance(self.offset, mx.array) else self.offset
        key_dim = self.key_codec.dim if self.key_codec is not None else self._key_dim
        value_dim = (
            self.value_codec.dim if self.value_codec is not None else self._value_dim
        )
        return tuple(
            map(
                str,
                (
                    offset,
                    self.bits,
                    self.seed,
                    self.quantization_scheme,
                    key_dim,
                    value_dim,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, value):
        if len(value) != 6 or value[3] != self.quantization_scheme:
            raise ValueError(
                f"{self.quantization_scheme} metadata requires scheme and key/value dimensions"
            )
        offset, bits, seed = int(value[0]), float(value[1]), int(value[2])
        key_dim, value_dim = int(value[4]), int(value[5])
        if bits != self.bits or offset < 0 or min(key_dim, value_dim) < 0:
            raise ValueError(f"Invalid {self.quantization_scheme} cache metadata")
        if (offset > 0 and min(key_dim, value_dim) == 0) or bool(key_dim) != bool(
            value_dim
        ):
            raise ValueError(
                f"{self.quantization_scheme} nonempty metadata requires positive dimensions"
            )
        self.bits, self.seed = bits, seed
        self._key_dim, self._value_dim = key_dim, value_dim
        self.key_codec = self.codec_class(key_dim, seed) if key_dim else None
        self.value_codec = self.codec_class(value_dim, seed + 1) if value_dim else None
        if hasattr(self, "left_padding"):
            self._row_ends = None
            self._phys_end = offset
            self.offset = offset - self.left_padding
        else:
            self.offset = offset
        self._cached_state = None
        self._cached_state_offset = -1
        self._shadow_keys = self._shadow_values = None

    def rebuild_codecs(self, keys_state, values_state):
        """Validate packed states against explicit dimensions before SSD reuse."""
        keys_state, values_state = self._unwrap(keys_state), self._unwrap(values_state)
        if keys_state is None and values_state is None:
            return
        dimensions = (
            self.key_codec.dim if self.key_codec is not None else self._key_dim,
            self.value_codec.dim if self.value_codec is not None else self._value_dim,
        )
        for name, state, dim in zip(
            ("key", "value"), (keys_state, values_state), dimensions
        ):
            if dim <= 0:
                raise ValueError(
                    f"{self.quantization_scheme} {name} dimension is missing from metadata"
                )
            if not isinstance(state, TurboQuantMSEState):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state must contain scales "
                    f"and packed int{self.bits}"
                )
            values_per_word = 32 // self.bits
            packed_width = (dim + values_per_word - 1) // values_per_word
            if (
                state.norms.ndim != 3
                or state.indices.shape != (*state.norms.shape, packed_width)
                or state.indices.dtype != mx.uint32
                or state.norms.dtype not in (mx.float16, mx.float32)
            ):
                raise ValueError(
                    f"{self.quantization_scheme} {name} state shape/dtype disagrees "
                    "with metadata"
                )
        if keys_state.norms.shape != values_state.norms.shape:
            raise ValueError(
                f"{self.quantization_scheme} key/value state axes disagree"
            )
        self._key_dim, self._value_dim = dimensions
        self.key_codec = self.codec_class(dimensions[0], self.seed)
        self.value_codec = self.codec_class(dimensions[1], self.seed + 1)

    def _try_fused_kv_quantize(self, keys, values):
        self._ensure_codecs(keys, values)
        if mx.default_device() != mx.gpu:
            return None, None
        dim = keys.shape[-1]
        signature = (
            (dim, keys.dtype, values.dtype)
            if self.bits == 4
            else (dim, self.bits, keys.dtype, values.dtype)
        )
        if _FUSED_QUANTIZE_LAUNCHABLE.get(signature) is False:
            return None, None
        if values.shape != keys.shape:
            return None, None
        try:
            kernel = (
                _fused_quantize_kernel(dim)
                if self.bits == 4
                else _fused_quantize_kernel(dim, self.key_codec.bits)
            )
        except (RuntimeError, ValueError):
            _FUSED_QUANTIZE_LAUNCHABLE[signature] = False
            return None, None
        if kernel is None:
            return None, None
        flat_keys = keys.reshape(-1, dim)
        flat_values = values.reshape(-1, dim)
        rows = flat_keys.shape[0]
        packed_width = (dim + self.key_codec.values_per_word - 1) // self.key_codec.values_per_word
        try:
            outputs = kernel(
                inputs=[
                    flat_keys,
                    flat_values,
                    self.key_codec.signs,
                    self.value_codec.signs,
                ],
                template=[
                    ("Dim", dim),
                    ("SimdGroups", (dim + 31) // 32),
                    ("PackedWidth", packed_width),
                    ("Bits", self.key_codec.bits),
                ],
                output_shapes=[
                    (rows,),
                    (rows, packed_width),
                    (rows,),
                    (rows, packed_width),
                ],
                output_dtypes=[
                    mx.float32,
                    mx.uint32,
                    mx.float32,
                    mx.uint32,
                ],
                grid=(dim * rows, 2, 1),
                threadgroup=(dim, 1, 1),
            )
            key_scales, key_packed, value_scales, value_packed = outputs
            if signature not in _FUSED_QUANTIZE_LAUNCHABLE:
                mx.eval(*outputs)
                _FUSED_QUANTIZE_LAUNCHABLE[signature] = True
            shape = keys.shape[:-1]
            return (
                TurboQuantMSEState(
                    key_scales.reshape(shape),
                    key_packed.reshape(*shape, packed_width),
                ),
                TurboQuantMSEState(
                    value_scales.reshape(shape),
                    value_packed.reshape(*shape, packed_width),
                ),
            )
        except (RuntimeError, ValueError) as error:
            if is_command_buffer_error(error):
                raise
            _FUSED_QUANTIZE_LAUNCHABLE[signature] = False
            return None, None

    def _attention_mask(self, mask, query_length, tokens):
        if isinstance(mask, str) and mask != "causal":
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        return mask

    def _mlx_fused_attention_available(
        self, queries, keys_state, values_state
    ) -> bool:
        query_length = queries.shape[-2]
        query_dim = queries.shape[-1]
        value_dim = self.value_codec.dim
        key_length = _state_length(keys_state)
        kv_heads = keys_state.norms.shape[-2]
        if (
            query_dim != self.key_codec.dim
            or key_length != _state_length(values_state)
            or query_length > key_length
            or kv_heads <= 0
            or queries.shape[-3] % kv_heads
        ):
            return False
        if query_length <= 8:
            return (
                query_dim == value_dim
                and query_dim in (64, 96, 128, 192, 256)
                and query_length * (queries.shape[-3] // kv_heads) <= 32
            )
        return query_dim == value_dim and query_dim in (64, 72, 80, 96, 128, 192, 256)

    def _portable_attention(self, queries, keys, values, scale, mask, sinks):
        batch, heads, query_length, _ = queries.shape
        tokens = keys.shape[-2]
        step = max(1, _MAX_SCORE_ELEMENTS // max(1, batch * heads * tokens))
        sinks = None if sinks is None else sinks.astype(queries.dtype)
        if query_length <= step:
            return mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=self._attention_mask(mask, query_length, tokens),
                sinks=sinks,
            )

        outputs = []
        for start in range(0, query_length, step):
            end = min(start + step, query_length)
            tile_mask = mask
            if isinstance(mask, str) and mask == "causal":
                positions = mx.arange(
                    tokens - query_length + start, tokens - query_length + end
                )
                tile_mask = positions[:, None] >= mx.arange(tokens)[None, :]
            elif isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] != 1:
                tile_mask = mask[..., start:end, :]
            output = mx.fast.scaled_dot_product_attention(
                queries[..., start:end, :],
                keys,
                values,
                scale=scale,
                mask=self._attention_mask(tile_mask, end - start, tokens),
                sinks=sinks,
            )
            # Retire each tile's score buffer before scheduling the next tile.
            mx.eval(output)
            outputs.append(output)
        return mx.concatenate(outputs, axis=-2)

    def attention(
        self,
        queries,
        keys_state=None,
        values_state=None,
        scale=1,
        mask=None,
        sinks=None,
        *,
        rows_kernel=None,
    ):
        if keys_state is None or values_state is None:
            keys_state, values_state = self.state
        else:
            if not isinstance(keys_state, _QuantizedStateProxy):
                keys_state = self._contiguous_packed_state(keys_state)
            if not isinstance(values_state, _QuantizedStateProxy):
                values_state = self._contiguous_packed_state(values_state)
        keys_state, values_state = self._unwrap(keys_state), self._unwrap(values_state)
        if keys_state is None or values_state is None:
            raise ValueError(
                f"Cannot attend to an empty {self.quantization_scheme} cache"
            )
        if self.key_codec is None or self.value_codec is None:
            self.rebuild_codecs(keys_state, values_state)
        output = _native_attention(
            self,
            queries,
            keys_state,
            values_state,
            scale,
            mask,
            sinks,
            rows_kernel=rows_kernel,
        )
        if output is None:
            output = _native_attention(
                self, queries, keys_state, values_state, scale, mask, sinks, simd=True
            )
        if output is not None:
            return output
        effective_mask = self._attention_mask(
            mask, queries.shape[-2], _state_length(keys_state)
        )
        if (
            mx.default_device() == mx.gpu
            and queries.dtype == mx.bfloat16
            and queries.shape[-2] > 4
            and _state_length(keys_state) >= _MIN_NATIVE_TOKENS
            and self.key_codec.dim == self.value_codec.dim
            and self.key_codec.dim in (64, 72, 80, 96, 128, 256)
            and (effective_mask is None or isinstance(effective_mask, str))
        ):
            # Attention sinks add one logit per head to the softmax denominator. They
            # do not depend on K/V, so the orthonormal rotation leaves them unchanged.
            fused_sinks = None if sinks is None else sinks.astype(mx.bfloat16)
            rotated_queries = self.key_codec.prepare_queries(queries).astype(
                mx.bfloat16
            )
            rotated_keys = self.key_codec.dequantize_rotated(
                keys_state, mx.bfloat16
            )
            rotated_values = self.value_codec.dequantize_rotated(
                values_state, mx.bfloat16
            )
            if self._mlx_fused_attention_available(
                queries, keys_state, values_state
            ):
                rotated_output = mx.fast.scaled_dot_product_attention(
                    rotated_queries,
                    rotated_keys,
                    rotated_values,
                    scale=scale,
                    mask=effective_mask,
                    sinks=fused_sinks,
                    force_fused=True,
                )
            else:
                rotated_output = self._portable_attention(
                    rotated_queries,
                    rotated_keys,
                    rotated_values,
                    scale,
                    effective_mask,
                    fused_sinks,
                )
            output = self.value_codec._rotate_inverse(
                rotated_output.astype(mx.float32)
            ).astype(queries.dtype)
            if self.final_layer:
                return output
            # Copy evaluated output into a graph leaf so later layers do not
            # retain this layer's unpacked KV workspace.
            mx.eval(output)
            output = mx.array(output)
            mx.eval(output)
            return output
        rotated_keys = self.key_codec.dequantize_rotated(keys_state)
        rotated_values = self.value_codec.dequantize_rotated(values_state)
        rotated_output = self._portable_attention(
            self.key_codec.prepare_queries(queries),
            rotated_keys,
            rotated_values,
            scale,
            mask,
            sinks,
        )
        output = self.value_codec._rotate_inverse(rotated_output).astype(queries.dtype)
        if rotated_keys.nbytes + rotated_values.nbytes <= _MAX_LAZY_UNPACKED_BYTES:
            return output
        # Copy evaluated output into a graph leaf so later layers do not
        # retain this layer's unpacked KV workspace.
        mx.eval(output)
        output = mx.array(output)
        mx.eval(output)
        return output

    def attends_rows(self) -> bool:
        """Whether a packed kernel runs here. Without one, rows cost more than a block."""
        failed = [key for key, runs in _NATIVE_LAUNCHABLE.items() if not runs]
        if not failed:
            return True
        if not _takes_simd(self) or any(key[-1] is True for key in failed):
            return False
        requests, heads = self.keys.norms.shape[:2]
        end = max(self._ends())
        return end >= _MIN_NATIVE_TOKENS and not _unpacks_lazily(
            requests * heads * end, self.key_codec.dim
        )

    def _ends(self) -> list[int]:
        return [self.offset]

    def open_rows(self, rows: int) -> tuple:
        """Make room for ``rows`` tokens per request; return each one's columns."""
        self.reserve_prefill_capacity(self.offset + rows)
        self._cached_state, self._cached_state_offset = None, -1
        return (0,), (self.offset,)

    def append_rows(self, keys, values, layout) -> tuple:
        """Write a packed step's rows, each behind its own request's last token."""
        ends = tuple(self._ends())
        states = quantize_kv(self, keys[:, :, None], values[:, :, None])
        width = max(ends) + layout.cap
        proxies = []
        for bank, state in zip((self.keys, self.values), states):
            for field, rows in zip(bank, state):
                layout.write(field, rows[:, :, 0], ends)
            live = _slice_state(bank, width)
            proxies.append(_QuantizedStateProxy(live, width, keys.shape[1]))
        return tuple(proxies)

    def commit_rows(self, kept, path=None) -> None:
        """Keep the first ``kept[r]`` rows a packed step wrote for request ``r``.

        ``path`` (``packed_rows.KeptPath``) first puts the rows a lone request keeps there.
        """
        if path is not None:
            path.close_up(self.offset, *self.keys, *self.values)
        self.offset += kept[0]

    def attend_path(self, queries, keys, values, scale, spans, layout) -> mx.array:
        """Read one contiguous ancestor path per query in an ordered verify."""
        cols, ordered_spans, ordered = layout.view(self._ends()[0], None)
        k, v = (
            TurboQuantMSEState(
                layout.banks(bank.norms, cols, ordered[1]),
                layout.banks(bank.indices, cols, ordered[1]),
            )
            for bank in (self._unwrap(keys), self._unwrap(values))
        )
        output = _native_attention(
            self,
            queries,
            k,
            v,
            scale,
            None,
            spans=ordered_spans,
            rows_kernel=True,
            ordered=ordered,
        )
        if output is not None:
            return output
        return self.attend_rows(queries, keys, values, scale, spans, layout)

    def attend_rows(self, queries, keys, values, scale, spans, layout) -> mx.array:
        """Attend ``(rows, heads, 1, width)`` queries of a packed step to their spans."""
        args = (self, queries, self._unwrap(keys), self._unwrap(values), scale, None)
        output = _native_attention(*args, spans=spans)
        if output is None:
            output = _native_attention(*args, spans=spans, simd=True)
        if output is not None:
            return output
        block = layout.spread(queries[:, :, 0]).transpose(0, 2, 1, 3)
        mask = layout.spread(layout.seen(spans, keys.shape[2]))[:, None]
        single = Affine8KVCache() if self.bits == 8 else Affine4KVCache()
        single.key_codec, single.value_codec = self.key_codec, self.value_codec
        output = single.attention(block, keys, values, scale, mask)
        return layout.pack(output.transpose(0, 2, 1, 3))[:, :, None]

    decode_attention = attention
    prefill_attention = attention
    quantized_attention = attention


class Affine8KVCache(Affine4KVCache):
    """Rotated signed-int8 cache with incremental prefill compression."""

    bits = 8
    codec_class = Affine8Codec
    quantization_scheme = AFFINE8_SCHEME


class BatchAffine4KVCache(BatchTurboQuantKVCache, Affine4KVCache):
    """Signed-affine cache with oMLX continuous-batching operations."""

    def __init__(self, left_padding, bits: float | None = None, seed: int = 0):
        if not left_padding:
            raise ValueError(
                f"{self.quantization_scheme} batch requires at least one row"
            )
        bits = self.bits if bits is None else bits
        super().__init__(left_padding, bits=bits, seed=seed)
        self.offset = -self.left_padding

    @BatchTurboQuantKVCache.state.setter
    def state(self, value):
        Affine4KVCache.state.fset(self, value)
        self._row_ends = None
        self._phys_end = self.offset
        self.offset = self._phys_end - self.left_padding

    @classmethod
    def _validate_dimensions(cls, caches):
        dimensions = {
            c.meta_state[4:]
            for c in caches
            if getattr(c, "quantization_scheme", None) == cls.quantization_scheme
            and c.key_codec is not None
        }
        if len(dimensions) > 1:
            raise ValueError(
                f"Cannot batch {cls.quantization_scheme} caches with different "
                "key/value dimensions"
            )

    @classmethod
    def merge(cls, caches):
        cls._validate_dimensions(caches)
        return super().merge(caches)

    def extend(self, other):
        self._validate_dimensions((self, other))
        return super().extend(other)

    def _new_single_cache(self):
        cache_class = Affine8KVCache if self.bits == 8 else Affine4KVCache
        return cache_class(bits=self.bits, seed=self.seed)

    def open_rows(self, rows: int) -> tuple:
        self._reserve_columns(self._phys_end + rows)
        return tuple(self.left_padding.tolist()), tuple(self._ends())

    def commit_rows(self, kept, path=None) -> None:
        ends = self._ends()
        if path is not None:
            path.close_up(ends[0], *self.keys, *self.values)
        self.offset = self.offset + mx.array(kept, dtype=self.offset.dtype)
        self._set_ends([end + count for end, count in zip(ends, kept)])

    def _attention_mask(self, mask, query_length, tokens):
        causal = isinstance(mask, str) and mask == "causal"
        if isinstance(mask, str) and not causal:
            raise ValueError(
                f"Unsupported {self.quantization_scheme} attention mask: {mask}"
            )
        # After trim_rows the routes below need each row's end in the mask.
        row_ends = getattr(self, "_row_ends", None)
        ends = None
        if row_ends is not None and len(row_ends) == self.left_padding.shape[0]:
            if min(int(e) for e in row_ends) < tokens:
                ends = mx.array([min(int(e), tokens) for e in row_ends])
        # Without left padding the plain mask is exact; keeping it a string lets the
        # bf16 prefill use the fused kernel instead of a (query x cache) mask array.
        if (
            (mask is None or causal)
            and ends is None
            and not self._has_left_padding()
        ):
            return mask
        columns = mx.arange(tokens)
        allowed = columns[None, None, None, :] >= self.left_padding[:, None, None, None]
        if causal:
            if ends is None:
                last = mx.arange(tokens - query_length, tokens)[None, :]
            else:
                last = ends[:, None] - query_length + mx.arange(query_length)[None, :]
            allowed = allowed & (columns[None, None, None, :] <= last[:, None, :, None])
        elif ends is not None:
            allowed = allowed & (columns[None, None, None, :] < ends[:, None, None, None])
        if mask is None or isinstance(mask, str):
            return allowed
        if mask.dtype == mx.bool_:
            return allowed & mask
        return mx.where(allowed, mask, -float("inf"))


class BatchAffine8KVCache(BatchAffine4KVCache, Affine8KVCache):
    """Affine8 cache with oMLX continuous-batching operations."""

    @BatchTurboQuantKVCache.state.setter
    def state(self, value):
        Affine8KVCache.state.fset(self, value)
        self._row_ends = None
        self._phys_end = self.offset
        self.offset = self._phys_end - self.left_padding
