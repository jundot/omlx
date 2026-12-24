# SPDX-License-Identifier: Apache-2.0
"""Packed CSA2 Metal kernels, following local DSV4 WSDPA and DSA scan patterns.

BF16 attention uses 64-key online maxima and BF16 PV probabilities.
Other floating-point inputs retain the split-K FP32 probability path.
Index scoring fuses the head reduction and optionally visits explicit candidates.
The matrix fragment layout follows MLX-derived Bonsai kernels (Apple Inc.). No checkpoint or
compiled extension is required; compilation/dispatch errors propagate.
"""

from functools import cache

import mlx.core as mx

from ..glm_moe_dsa.indexer_nax import indexer_scores_nax, nax_indexer_available
from .packed_attention import rounded_packed_attention

_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
inline float v41_fp8(uchar code) {
    const uint a = code & 127, exponent = a >> 3, mantissa = a & 7;
    const float value = exponent == 0 ? ldexp(float(mantissa), -9)
        : ldexp(1.0f + float(mantissa) * 0.125f, int(exponent) - 7);
    return code & 128 ? -value : value;
}
inline float v41_fp4(uchar code) {
    const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8 ? -1.0f : 1.0f) * table[code & 7];
}
"""

_ATTENTION = r"""
    const uint lane = thread_index_in_threadgroup % 32;
    const uint head = threadgroup_position_in_grid.x * 4
        + thread_index_in_threadgroup / 32;
    const uint query = threadgroup_position_in_grid.y;
    const uint split = threadgroup_position_in_grid.z;
    const int H = meta[0], W = meta[1], C = meta[2];
    const int NW = meta[3], NC = meta[4], NS = meta[5];
    if (head >= H) return;
    // Contiguous lanes stay inside one quantization group at these widths.
    constexpr bool REUSE_SCALE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
    float query_values[D / 32], acc[D / 32];
    for (int v = 0; v < D / 32; ++v) {
        query_values[v] = float(q[(query * H + head) * D + (REUSE_SCALE ? lane * (D / 32) + v : lane + v * 32)]);
        acc[v] = 0.0f;
    }
    float maximum = -INFINITY, denominator = 0.0f;
    const int end = min(int((split + 1) * CHUNK), W + C);
    for (int j = split * CHUNK; j < end; ++j) {
        const bool compressed = j >= W;
        const int row = compressed ? ci[query * C + j - W] : wi[query * W + j];
        if (row < 0 || row >= (compressed ? NC : NW)) continue;
        const size_t base = size_t(row) * (compressed
            ? (D / 2 + D / 16) : (D + D / 32));
        const uint first = lane * (D / 32);
        const float pooled_scale = REUSE_SCALE && compressed
            ? v41_fp8(pooled[base + D / 2 + first / 16]) : 0.0f;
        const int window_exp = REUSE_SCALE && !compressed
            ? int(window[base + D + first / 32]) - 127 : 0;
        float values[D / 32], dot = 0.0f;
        for (int v = 0; v < D / 32; ++v) {
            const uint d = (REUSE_SCALE ? lane * (D / 32) + v : lane + v * 32);
            float value;
            if (compressed) {
                const uchar code = (pooled[base + d / 2] >> ((d % 2) * 4)) & 15;
                value = v41_fp4(code) * (REUSE_SCALE ? pooled_scale : v41_fp8(pooled[base + D / 2 + d / 16]));
            } else {
                value = ldexp(v41_fp8(window[base + d]), REUSE_SCALE ? window_exp : int(window[base + D + d / 32]) - 127);
            }
            values[v] = value;
            dot += query_values[v] * value;
        }
        const float score = simd_sum(dot) * scalep[0];
        const float next_maximum = max(maximum, score);
        const float correction = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        denominator = denominator * correction + probability;
        for (int v = 0; v < D / 32; ++v)
            acc[v] = acc[v] * correction + probability * values[v];
        maximum = next_maximum;
    }
    const size_t base = ((size_t(query) * H + head) * NS + split) * (D + 2);
    for (int v = 0; v < D / 32; ++v) partial[base + (REUSE_SCALE ? lane * (D / 32) + v : lane + v * 32)] = acc[v];
    if (lane == 0) {
        partial[base + D] = maximum;
        partial[base + D + 1] = denominator;
    }
"""

_ATTENTION_MMA = r"""
    const uint tid = thread_index_in_threadgroup, lane = tid % 32, sg = tid / 32;
    const uint query = threadgroup_position_in_grid.y, split = threadgroup_position_in_grid.z;
    const uint first_head = threadgroup_position_in_grid.x * 8;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4], NS = meta[5];
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    threadgroup float tile[8 * D], dots[4 * 64], probability[64];
    threadgroup float maxima[8], denominator[8], correction[8];
    threadgroup bool valid[8];
    simdgroup_matrix<float, 8, 8> output[D / 32];
    for (int v = 0; v < D / 32; ++v) {
        output[v].thread_elements()[0] = 0.0f;
        output[v].thread_elements()[1] = 0.0f;
    }
    if (tid < 8) { maxima[tid] = -INFINITY; denominator[tid] = 0.0f; }
    const int end = min(int((split + 1) * CHUNK), W + C);
    for (int begin = split * CHUNK; begin < end; begin += 8) {
        for (uint i = tid; i < 8 * D; i += 128) {
            const uint r = i / D, d = i % D, j = begin + r;
            const bool compressed = j >= W;
            int row = -1;
            if (j < end) row = compressed ? ci[query * C + j - W] : wi[query * W + j];
            const bool ok = row >= 0 && row < (compressed ? NC : NW);
            float value = 0.0f;
            if (ok) {
                if (compressed) {
                    const size_t base = size_t(row) * (D / 2 + D / 16);
                    const uchar code = (pooled[base + d / 2] >> ((d % 2) * 4)) & 15;
                    value = v41_fp4(code) * v41_fp8(pooled[base + D / 2 + d / 16]);
                } else {
                    const size_t base = size_t(row) * (D + D / 32);
                    value = ldexp(v41_fp8(window[base + d]), int(window[base + D + d / 32]) - 127);
                }
            }
            tile[i] = value;
            if (d == 0) valid[r] = ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Four simdgroups split the QK dot product's channel dimension.
        simdgroup_matrix<float, 8, 8> score, a, b;
        score.thread_elements()[0] = 0.0f;
        score.thread_elements()[1] = 0.0f;
        for (int k = sg * (D / 4); k < (sg + 1) * (D / 4); k += 8) {
            const uint head = first_head + fm;
            a.thread_elements()[0] = head < H ? float(q[(query * H + head) * D + k + fn]) : 0.0f;
            a.thread_elements()[1] = head < H ? float(q[(query * H + head) * D + k + fn + 1]) : 0.0f;
            b.thread_elements()[0] = tile[fn * D + k + fm];
            b.thread_elements()[1] = tile[(fn + 1) * D + k + fm];
            simdgroup_multiply_accumulate(score, a, b, score);
        }
        dots[sg * 64 + fm * 8 + fn] = score.thread_elements()[0];
        dots[sg * 64 + fm * 8 + fn + 1] = score.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8) {
            float values[8], next_max = maxima[tid];
            for (uint r = 0; r < 8; ++r) {
                float sum = dots[tid * 8 + r] + dots[64 + tid * 8 + r]
                    + dots[128 + tid * 8 + r] + dots[192 + tid * 8 + r];
                values[r] = valid[r] ? sum * scalep[0] : -INFINITY;
                next_max = max(next_max, values[r]);
            }
            correction[tid] = maxima[tid] == -INFINITY ? 0.0f : exp(maxima[tid] - next_max);
            float total = denominator[tid] * correction[tid];
            for (uint r = 0; r < 8; ++r) {
                const float prob = valid[r] ? exp(values[r] - next_max) : 0.0f;
                probability[tid * 8 + r] = prob;
                total += prob;
            }
            maxima[tid] = next_max;
            denominator[tid] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // PV reuses the decoded tile. Float matrices retain FP32 probabilities.
        a.thread_elements()[0] = probability[fm * 8 + fn];
        a.thread_elements()[1] = probability[fm * 8 + fn + 1];
        for (int v = 0; v < D / 32; ++v) {
            const uint d = sg * (D / 4) + v * 8 + fn;
            b.thread_elements()[0] = tile[fm * D + d];
            b.thread_elements()[1] = tile[fm * D + d + 1];
            output[v].thread_elements()[0] *= correction[fm];
            output[v].thread_elements()[1] *= correction[fm];
            simdgroup_multiply_accumulate(output[v], a, b, output[v]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint head = first_head + fm;
    if (head < H) {
        const size_t base = ((size_t(query) * H + head) * NS + split) * (D + 2);
        for (int v = 0; v < D / 32; ++v) {
            const uint d = sg * (D / 4) + v * 8 + fn;
            partial[base + d] = output[v].thread_elements()[0];
            partial[base + d + 1] = output[v].thread_elements()[1];
        }
    }
    if (tid < 8 && first_head + tid < H) {
        const size_t base = ((size_t(query) * H + first_head + tid) * NS + split) * (D + 2);
        partial[base + D] = maxima[tid];
        partial[base + D + 1] = denominator[tid];
    }
"""

_INDEX = r"""
    const uint lane = thread_index_in_threadgroup % 32;
    const uint position = threadgroup_position_in_grid.x * 4
        + thread_index_in_threadgroup / 32;
    const uint query = threadgroup_position_in_grid.y;
    const int H = HEADS, N = meta[1], M = meta[2], start = meta[3], ratio = RATIO;
    if (position >= M) return;
    const int row = CANDIDATES ? candidates[query * M + position] : int(position);
    if (row < 0 || row >= N || row + meta[5] >= (start + int(query) + 1) / ratio) {
        if (lane == 0) scores[query * M + position] = -INFINITY;
        return;
    }
    const size_t base = size_t(row) * (D / 2 + D / 32);
    float key[D / 32];
    for (int v = 0; v < D / 32; ++v) {
        const uint d = lane + v * 32;
        const uchar code = (keys[base + d / 2] >> ((d % 2) * 4)) & 15;
        key[v] = ldexp(v41_fp4(code), int(keys[base + D / 2 + d / 32]) - 127);
    }
    float result = 0.0f;
    for (int h = 0; h < H; ++h) {
        float dot = 0.0f;
        for (int v = 0; v < D / 32; ++v)
            dot += float(q[(query * H + h) * D + lane + v * 32]) * key[v];
        // DeepSeek-V4.1-Flash-1017 Indexer: the einsum output and relu(s) * w are tensors of
        // the activation dtype R (bf16 for the released checkpoints); the head sum
        // accumulates in fp32 (order free) and is stored as R.
        const float s = float(R(simd_sum(dot)));
        result += float(R(max(s, 0.0f) * weights[query * H + h]));
    }
    if (lane == 0) scores[query * M + position] = float(R(result));
"""


_INDEX_MMA = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = tid % 32, sg = tid / 32;
    const uint query = threadgroup_position_in_grid.y;
    constexpr uint COLS = HEAD_SPLIT ? 16 : 32;
    const uint key_group = HEAD_SPLIT ? sg % 2 : sg;
    const uint block = threadgroup_position_in_grid.x * COLS;
    const int H = HEADS, MS = meta[2], ratio = RATIO;
    // This query row's key count N, score width M (of the row stride MS), causal key
    // count and key buffer kp: one request's (meta), or each row its own request's.
    ROW_GEOMETRY
    if (int(block) >= M) return;   // A shorter row's tiles past its own width.
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    threadgroup float tile[D * COLS];
    for (uint i = tid; i < D * COLS; i += 128) {
        const uint d = i / COLS, col = i % COLS, pos = block + col;
        const int row = pos < M ? (CANDIDATES ? candidates[query * MS + pos] : int(pos)) : -1;
        float value = 0.0f;
        if (row >= 0 && row < N && row + meta[5] < visible) {
            const size_t base = size_t(row) * (D / 2 + D / 32);
            const uchar code = (kp[base + d / 2] >> ((d % 2) * 4)) & 15;
            value = ldexp(v41_fp4(code), int(kp[base + D / 2 + d / 32]) - 127);
        }
        tile[i] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total0 = 0.0f, total1 = 0.0f;
    for (int h = HEAD_SPLIT ? int(sg / 2) * 8 : 0; h < H; h += HEAD_SPLIT ? 16 : 8) {
        simdgroup_matrix<float, 8, 8> acc, a, b;
        acc.thread_elements()[0] = 0.0f;
        acc.thread_elements()[1] = 0.0f;
        #pragma clang loop unroll(full)
        for (int d = 0; d < D; d += 8) {
            a.thread_elements()[0] = h + fm < H ? float(q[(query * H + h + fm) * D + d + fn]) : 0.0f;
            a.thread_elements()[1] = h + fm < H ? float(q[(query * H + h + fm) * D + d + fn + 1]) : 0.0f;
            b.thread_elements()[0] = tile[(d + fm) * COLS + key_group * 8 + fn];
            b.thread_elements()[1] = tile[(d + fm) * COLS + key_group * 8 + fn + 1];
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        const float weight = h + fm < H ? weights[query * H + h + fm] : 0.0f;
        // Reference rounding points (einsum output and relu * weight in the activation dtype
        // R); the cross-head sum below is fp32 in any order and rounded to R when stored.
        float v0 = float(R(max(float(R(acc.thread_elements()[0])), 0.0f) * weight));
        float v1 = float(R(max(float(R(acc.thread_elements()[1])), 0.0f) * weight));
        // Lane bits 1, 2 and 4 span the eight head rows of each column.
        for (uint i = 0; i < 3; ++i) {
            const uint mask = i == 0 ? 2 : (i == 1 ? 4 : 16);
            v0 += simd_shuffle_xor(v0, mask);
            v1 += simd_shuffle_xor(v1, mask);
        }
        total0 += v0;
        total1 += v1;
    }
    threadgroup float head_totals[32];
    if (HEAD_SPLIT) {
        if (fm == 0) {
            head_totals[sg * 8 + fn] = total0;
            head_totals[sg * 8 + fn + 1] = total1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < COLS && block + tid < M) {
            const uint pos = block + tid;
            const int row = CANDIDATES ? candidates[query * MS + pos] : int(pos);
            const bool valid = row >= 0 && row < N && row + meta[5] < visible;
            scores[query * MS + pos] = valid ? float(R(head_totals[tid] + head_totals[tid + COLS])) : -INFINITY;
        }
    } else if (fm == 0) {
        for (uint j = 0; j < 2; ++j) {
            const uint pos = block + sg * 8 + fn + j;
            if (pos >= M) continue;
            const int row = CANDIDATES ? candidates[query * MS + pos] : int(pos);
            const bool valid = row >= 0 && row < N && row + meta[5] < visible;
            scores[query * MS + pos] = valid ? float(R(j == 0 ? total0 : total1)) : -INFINITY;
        }
    }
"""

_MERGE = r"""
    const uint lane = thread_index_in_threadgroup % 32;
    const uint head = threadgroup_position_in_grid.x * 4
        + thread_index_in_threadgroup / 32;
    const uint query = threadgroup_position_in_grid.y;
    const int H = meta[0], NS = meta[1];
    if (head >= H) return;
    const size_t base = (size_t(query) * H + head) * NS * (D + 2);
    float maximum = float(sink[head]);
    for (int s = 0; s < NS; ++s)
        maximum = max(maximum, partial[base + s * (D + 2) + D]);
    float denominator = exp(float(sink[head]) - maximum);
    float acc[D / 32];
    for (int v = 0; v < D / 32; ++v) acc[v] = 0.0f;
    for (int s = 0; s < NS; ++s) {
        const size_t pos = base + s * (D + 2);
        const float correction = exp(partial[pos + D] - maximum);
        denominator += partial[pos + D + 1] * correction;
        for (int v = 0; v < D / 32; ++v)
            acc[v] += partial[pos + lane + v * 32] * correction;
    }
    for (int v = 0; v < D / 32; ++v)
        out[(query * H + head) * D + lane + v * 32] = T(acc[v] / denominator);
"""


@cache
def _kernel(kind):
    if kind in ("attention", "attention_mma"):
        inputs = ["q", "window", "pooled", "wi", "ci", "meta", "scalep"]
        outputs, source = (
            ["partial"],
            (_ATTENTION_MMA if kind == "attention_mma" else _ATTENTION),
        )
    elif kind == "merge":
        inputs = ["partial", "sink", "meta"]
        outputs, source = ["out"], _MERGE
    elif kind.startswith("index_mma_rows"):
        # One query row per request of a decode batch, each scoring its own key buffer.
        b_n = int(kind[len("index_mma_rows"):])
        keys = [f"keys{r}" for r in range(b_n)]
        chain = " : ".join(f"query == {r} ? {k}" for r, k in enumerate(keys[:-1]))
        geometry = (
            "const int N = rows[query * 3], M = rows[query * 3 + 1];\n"
            "    const int visible = (rows[query * 3 + 2] + 1) / ratio;\n"
            f"    const device uint8_t* kp = {chain + ' : ' if chain else ''}{keys[-1]};"
        )
        inputs = ["q", *keys, "weights", "candidates", "meta", "rows"]
        outputs, source = ["scores"], _INDEX_MMA.replace("ROW_GEOMETRY", geometry)
    else:
        inputs = ["q", "keys", "weights", "candidates", "meta"]
        geometry = (
            "const int N = meta[1], M = MS, visible = (meta[3] + int(query) + 1) / ratio;\n"
            "    const auto kp = keys;   // constant space when MLX binds an empty cache's stand-in"
        )
        outputs, source = ["scores"], _INDEX_MMA.replace("ROW_GEOMETRY", geometry) if kind == "index_mma" else _INDEX
    return mx.fast.metal_kernel(
        name="deepseek_v41_packed_" + kind,
        input_names=inputs,
        output_names=outputs,
        source=source,
        header=_HEADER,
    )


def packed_sparse_attention(q, window, pooled, wi, ci, sink, scale):
    """Read packed rows directly; scratch scales with split count, not selected D."""
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] % 32:
        raise ValueError("Prepare one request with 32-aligned attention heads")
    _, length, heads, dim = q.shape
    if not length or not heads or not dim or sink.shape != (heads,):
        raise ValueError("Invalid query or attention sink shape")
    if any(x.ndim != 3 or x.shape[:2] != (1, length) for x in (wi, ci)):
        raise ValueError("Sparse indices must match the query sequence")
    if any(x.ndim != 3 or x.shape[0] != 1 for x in (window, pooled)):
        raise ValueError("Prepare one request's KV rows")
    if window.dtype != mx.uint8 or pooled.dtype != mx.uint8:
        raise ValueError("Expected packed uint8 KV")
    if window.shape[-1] != dim + dim // 32 or pooled.shape[-1] != dim // 2 + dim // 16:
        raise ValueError("Invalid packed KV row width")
    if q.dtype == mx.bfloat16:
        return rounded_packed_attention(q, window, pooled, wi, ci, sink, scale)

    # Short verification blocks share the decode reduction and split geometry.
    # Each query owns its causal indices while all rows share one dispatch.
    chunk = 32 if length <= 8 else 128
    splits = max(1, (wi.shape[-1] + ci.shape[-1] + chunk - 1) // chunk)
    mma = length > 8 and dim <= 512
    head_group = 8 if mma else 4
    partial = _kernel("attention_mma" if mma else "attention")(
        inputs=[
            q,
            window if window.size else mx.zeros((1,), mx.uint8),
            pooled if pooled.size else mx.zeros((1,), mx.uint8),
            wi.astype(mx.int32) if wi.size else mx.zeros((1,), mx.int32),
            ci.astype(mx.int32) if ci.size else mx.zeros((1,), mx.int32),
            mx.array(
                [
                    heads,
                    wi.shape[-1],
                    ci.shape[-1],
                    window.shape[1],
                    pooled.shape[1],
                    splits,
                ],
                mx.int32,
            ),
            mx.array([scale]),
        ],
        template=[("D", dim), ("CHUNK", chunk)],
        grid=((heads + head_group - 1) // head_group * 128, length, splits),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, heads, splits, dim + 2)],
        output_dtypes=[mx.float32],
    )[0]
    return _kernel("merge")(
        inputs=[partial, sink, mx.array([heads, splits], mx.int32)],
        template=[("D", dim), ("T", q.dtype)],
        grid=((heads + 3) // 4 * 128, length, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


# One thread per value: 64 FP4 code bytes, then 4 power-of-two scale bytes.
_INDEX_UNPACK = r"""
    const uint i = thread_position_in_grid.x;
    if (i >= uint(rows[0]) * D) return;
    const uint row = i / D, d = i % D;
    const size_t base = size_t(row) * (D / 2 + D / 32);
    const uchar code = (keys[base + d / 2] >> ((d % 2) * 4)) & 15;
    out[i] = bfloat16_t(ldexp(v41_fp4(code), int(keys[base + D / 2 + d / 32]) - 127));
"""

# Shorter query blocks (decode, verify) stay on the native kernel.
_NAX_INDEX_MIN_ROWS = 64
_NAX_CANDIDATE_KEYS = 4
_CANDIDATE_ROWS = 512


@cache
def _index_unpack_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_unpack_index_keys",
        input_names=["keys", "rows"],
        output_names=["out"],
        source=_INDEX_UNPACK,
        header=_HEADER,
    )


def _nax_index_scores(q, keys, weights, start, ratio, key_start):
    """Source-key scores on the tensor units, or None.

    FP4 values with power-of-two scales are exact in bf16, so the head dot
    products match the native kernel and only the FP32 head sum order differs.
    """
    rows, dim = keys.shape[1], q.shape[-1]
    unpacked = _index_unpack_kernel()(
        inputs=[keys, mx.array([rows], mx.int32)],
        template=[("D", dim)],
        grid=(rows * dim, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    scores = indexer_scores_nax(
        q[0],
        unpacked,
        weights[0].astype(mx.float32),
        start - key_start * ratio,
        rows,
        ratio,
        rounded=True,
    )
    return None if scores is None else scores[None]


def packed_index_scores(
    q, keys, weights, start, ratio, candidates=None, *, key_start=0
):
    """Fuse dot/ReLU/weighted-head reduction without [query, head, context] scratch."""
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] % 32 or keys.dtype != mx.uint8:
        raise ValueError("Expected one request and packed FP4 index keys")
    _, length, heads, dim = q.shape
    if not length or not heads or not dim or ratio <= 0 or start < 0 or key_start < 0:
        raise ValueError("Invalid index query geometry or cache position")
    if keys.ndim != 3 or keys.shape[0] != 1 or weights.shape != (1, length, heads):
        raise ValueError("Index keys or weights do not match the query")
    if candidates is not None and (
        candidates.ndim != 3 or candidates.shape[:2] != (1, length)
    ):
        raise ValueError("Candidate rows must match the query sequence")
    width = keys.shape[1] if candidates is None else candidates.shape[-1]
    if keys.shape[-1] != dim // 2 + dim // 32:
        raise ValueError("Invalid packed index row width")
    if not width:
        return mx.zeros((1, length, 0), mx.float32)
    if (
        candidates is None
        and dim == 128
        and length >= _NAX_INDEX_MIN_ROWS
        and q.dtype == mx.bfloat16
        and nax_indexer_available()
    ):
        scores = _nax_index_scores(q, keys, weights, start, ratio, key_start)
        if scores is not None:
            return scores
    mma = dim <= 128 and heads >= 8
    head_split = mma and heads >= 32
    cols = 16 if head_split else 32
    return _kernel("index_mma" if mma else "index")(
        inputs=[
            q,
            keys if keys.size else mx.zeros((1,), mx.uint8),
            weights.astype(mx.float32),
            (
                mx.zeros((1,), mx.int32)
                if candidates is None
                else candidates.astype(mx.int32)
            ),
            mx.array([heads, keys.shape[1], width, start, ratio, key_start], mx.int32),
        ],
        template=[
            ("D", dim),
            ("CANDIDATES", candidates is not None),
            ("HEAD_SPLIT", head_split),
            ("HEADS", heads),
            ("RATIO", ratio),
            ("R", q.dtype),
        ],
        grid=(
            ((width + cols - 1) // cols if mma else (width + 3) // 4) * 128,
            length,
            1,
        ),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, width)],
        output_dtypes=[mx.float32],
    )[0]


def candidate_index_topk(q, keys, weights, start, ratio, candidates, count):
    """The ``count`` best candidate key ids of each query row, ascending, -1 where masked.

    Tensor units score every key faster than the native kernel scores the candidates,
    until the keys outnumber them ``_NAX_CANDIDATE_KEYS`` times."""
    length, width = q.shape[1], keys.shape[1]
    all_keys = (
        length >= _NAX_INDEX_MIN_ROWS
        and q.shape[-1] == 128
        and q.dtype == mx.bfloat16
        and width <= _NAX_CANDIDATE_KEYS * candidates.shape[-1]
        and nax_indexer_available()
    )
    picked = []
    for begin in range(0, length, _CANDIDATE_ROWS):
        rows = slice(begin, begin + _CANDIDATE_ROWS)
        ids, at = candidates[:, rows], start + begin
        if all_keys:
            full = packed_index_scores(q[:, rows], keys, weights[:, rows], at, ratio)
            held = (ids >= 0) & (ids < width)
            scores = mx.take_along_axis(full, mx.where(held, ids, 0), axis=-1)
            scores = mx.where(held, scores, -mx.inf)
        else:
            scores = packed_index_scores(
                q[:, rows], keys, weights[:, rows], at, ratio, ids
            )
        picked.append(index_select(scores, count, ids))
    return mx.concatenate(picked, axis=1)


def packed_index_scores_rows(q, keys, weights, positions, ratio, widths, candidates=None):
    """packed_index_scores of B decode requests in one kernel: query row r of q
    [1, B, H, D] / weights [1, B, H] (one token at positions[r]) scores its own request's
    keys[r] ([1, N_r, row]) over its first widths[r] keys, or over its row of candidates
    ([1, B, MS], MS = max(widths)). Returns [1, B, MS] fp32: row r's first widths[r]
    scores are those packed_index_scores gives the request alone, the rest unset."""
    _, b_n, heads, dim = q.shape
    if not (dim <= 128 and heads >= 8 and dim % 32 == 0) or len(keys) != b_n or b_n > 16:
        raise ValueError("Row-batched index scores need the MMA geometry and one key buffer per row")
    if any(k.ndim != 3 or k.dtype != mx.uint8 or k.shape[-1] != dim // 2 + dim // 32 for k in keys):
        raise ValueError("Expected packed FP4 index keys")
    ms = max(widths)
    head_split = heads >= 32
    cols = 16 if head_split else 32
    return _kernel(f"index_mma_rows{b_n}")(
        inputs=[
            q,
            # An empty cache's stand-in stays in device memory (tiny inputs bind as constant).
            *(k if k.size else mx.zeros((dim,), mx.uint8) for k in keys),
            weights.astype(mx.float32),
            mx.zeros((1,), mx.int32) if candidates is None else candidates.astype(mx.int32),
            mx.array([heads, 0, ms, 0, ratio, 0], mx.int32),
            mx.array([[k.shape[1], w, p] for k, w, p in zip(keys, widths, positions)], mx.int32),
        ],
        template=[
            ("D", dim),
            ("CANDIDATES", candidates is not None),
            ("HEAD_SPLIT", head_split),
            ("HEADS", heads),
            ("RATIO", ratio),
            ("R", q.dtype),
        ],
        grid=((ms + cols - 1) // cols * 128, b_n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, b_n, ms)],
        output_dtypes=[mx.float32],
    )[0]


def index_select_rows(scores, widths, counts, candidates=None):
    """index_select of each row r of scores [1, B, MS] over its first widths[r] scores
    (and candidates), with counts[r] slots: one kernel, row r's ids [1, 1, counts[r]] as
    index_select gives them for that row alone (widths and counts positive)."""
    b_n, ms = scores.shape[1], scores.shape[2]
    ks = max(counts)
    ids = _index_select_kernel(rows=True)(
        inputs=[
            scores.astype(mx.float32),
            mx.zeros((8,), mx.int32) if candidates is None else candidates.astype(mx.int32),
            mx.array([ms, ks, 0, 0, 0, 0, 0, 0], mx.uint32),
            mx.array([[w, k] for w, k in zip(widths, counts)], mx.uint32),
        ],
        template=[("CAND", candidates is not None)],
        grid=(1024 * b_n, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, b_n, ks)],
        output_dtypes=[mx.int32],
    )[0]
    return [ids[:, r : r + 1, :k] for r, k in enumerate(counts)]


_TOPK = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint query = threadgroup_position_in_grid.y;
    const uint tile = threadgroup_position_in_grid.x;
    const int width = meta[0], base = meta[1];
    // Runtime counts keep one pipeline as the causal key count grows.
    const uint K = uint(meta[5]), NT = uint(meta[6]);
    threadgroup float exchange_values[TILE];
    threadgroup int exchange_ids[TILE];
    float values[TILE / THREADS], next_values[TILE / THREADS];
    int indices[TILE / THREADS], next_ids[TILE / THREADS];
    for (uint j = 0; j < TILE / THREADS; ++j) {
        const uint i = tid + j * THREADS, pos = tile * TILE + i;
        float value = -INFINITY;
        if (pos < width) {
            for (uint k = 0; k < BLOCK; ++k) {
                const uint src = pos * BLOCK + k;
                if (src < uint(meta[2])) value = max(value, scores[query * meta[2] + src]);
            }
            const int length = (meta[3] + int(query) + 1) / RATIO;
            if (FORCE && length > 0 && int(pos) + base == (length - 1) / BLOCK)
                value = INFINITY;
        }
        values[j] = value;
        indices[j] = pos < width ? (EXPLICIT ? ids[query * width + pos] : base + int(pos)) : INT_MAX;
    }
    // Only cross-SIMD exchanges need threadgroup storage and barriers.
    for (uint size = 2; size <= TILE; size <<= 1) {
        for (uint stride = size >> 1; stride; stride >>= 1) {
            const bool cross_simd = stride >= 32 && stride < THREADS;
            if (cross_simd) {
                for (uint j = 0; j < TILE / THREADS; ++j) {
                    exchange_values[tid + j * THREADS] = values[j];
                    exchange_ids[tid + j * THREADS] = indices[j];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint j = 0; j < TILE / THREADS; ++j) {
                const uint i = tid + j * THREADS;
                float other;
                int other_id;
                if (stride < 32) {
                    other = simd_shuffle_xor(values[j], stride);
                    other_id = simd_shuffle_xor(indices[j], stride);
                } else if (cross_simd) {
                    other = exchange_values[i ^ stride];
                    other_id = exchange_ids[i ^ stride];
                } else {
                    other = values[j ^ (stride / THREADS)];
                    other_id = indices[j ^ (stride / THREADS)];
                }
                const bool better = other > values[j] || (other == values[j] && other_id < indices[j]);
                const bool worse = other < values[j] || (other == values[j] && other_id > indices[j]);
                const bool descending = ((i & size) == 0) == ((i & stride) == 0);
                const bool take = descending ? better : worse;
                next_values[j] = take ? other : values[j];
                next_ids[j] = take ? other_id : indices[j];
            }
            if (cross_simd) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < TILE / THREADS; ++j) {
                values[j] = next_values[j]; indices[j] = next_ids[j];
            }
        }
    }
    for (uint j = 0; j < TILE / THREADS; ++j) {
        const uint i = tid + j * THREADS;
        if (i < K) {
            const size_t out = (size_t(query) * NT + tile) * K + i;
            selected_scores[out] = values[j];
            selected_ids[out] = indices[j];
        }
    }

"""


@cache
def _topk_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_tile_topk",
        input_names=["scores", "ids", "meta"],
        output_names=["selected_scores", "selected_ids"],
        source=_TOPK,
        header=_HEADER,
    )


_TOPK_MERGE = r"""
    const uint pos = thread_position_in_grid.x;
    const uint query = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint na = meta[0], nb = meta[1], runs = meta[2], K = meta[3];
    const uint groups = GROUPED ? (runs + FANIN - 1) / FANIN : 1;
    if (GROUPED) {
        const uint source = pos / K, own = pos % K;
        const uint first = group * FANIN, n = min(uint(FANIN), runs - first);
        if (source >= n) return;
        const size_t base = (size_t(query) * runs + first) * K;
        const float value = a_scores[base + source * K + own];
        const int id = a_ids[base + source * K + own];
        uint rank = own;
        for (uint run = 0; run < n; ++run) {
            if (run == source) continue;
            uint lo = 0, hi = K - rank;
            while (lo < hi) {
                const uint mid = (lo + hi) / 2;
                const float other = a_scores[base + run * K + mid];
                const int other_id = a_ids[base + run * K + mid];
                const bool before = other > value || (other == value &&
                    (other_id < id || (run < source && other_id == id)));
                if (before) lo = mid + 1; else hi = mid;
            }
            rank += lo;
            // Once K entries precede this item, later runs cannot rescue it.
            if (rank >= K) return;
        }
        const size_t out = (size_t(query) * groups + group) * K + rank;
        selected_scores[out] = value;
        selected_ids[out] = id;
        return;
    }
    const uint left_n = na, right_n = nb;
    if (pos >= left_n + right_n) return;
    const size_t abase = size_t(query) * na, bbase = size_t(query) * nb;
    const bool right = pos >= left_n;
    const uint own = right ? pos - left_n : pos;
    const float value = right ? b_scores[bbase + own] : a_scores[abase + own];
    const int id = right ? b_ids[bbase + own] : a_ids[abase + own];
    if (own >= K) return;
    uint lo = 0, hi = min(right ? left_n : right_n, uint(K) - own);
    while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        const float other = right ? a_scores[abase + mid] : b_scores[bbase + mid];
        const int other_id = right ? a_ids[abase + mid] : b_ids[bbase + mid];
        // Identical entries in the left run precede those in the right run.
        const bool before = other > value || (other == value &&
            (other_id < id || (right && other_id == id)));
        if (before) lo = mid + 1; else hi = mid;
    }
    const uint rank = own + lo;
    if (rank < K) {
        const size_t out = (size_t(query) * groups + group) * K + rank;
        selected_scores[out] = value;
        selected_ids[out] = id;
    }
"""


@cache
def _topk_merge_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_sorted_topk_merge",
        input_names=["a_scores", "a_ids", "b_scores", "b_ids", "meta"],
        output_names=["selected_scores", "selected_ids"],
        source=_TOPK_MERGE,
        header=_HEADER,
    )


def _merge_topk(a, b, count, *, runs=0):
    """Merge sorted winners by parallel rank search, without concatenation."""
    if not count:
        return a
    na, nb = a[0].shape[-1], b[0].shape[-1]
    if count > 2048:
        return _tile_topk(
            mx.concatenate([a[0], b[0]], -1),
            count,
            ids=mx.concatenate([a[1], b[1]], -1),
        )
    fanin = 4 if count <= 512 else 2
    groups = (runs + fanin - 1) // fanin if runs else 1
    width = fanin * count if runs else na + nb
    return tuple(
        _topk_merge_kernel()(
            inputs=[*a, *b, mx.array([na, nb, runs, count], mx.int32)],
            template=[("GROUPED", bool(runs)), ("FANIN", fanin)],
            grid=((width + 255) // 256 * 256, a[0].shape[1], groups),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, a[0].shape[1], groups * count)] * 2,
            output_dtypes=[mx.float32, mx.int32],
        )
    )


def _tile_topk(
    scores,
    count,
    *,
    offset=0,
    ids=None,
    block_size=1,
    force_latest=False,
    start=0,
    ratio=1,
):
    """Sort each initial tile once, then merge sorted winners by rank."""
    score_width = scores.shape[-1]
    width = (score_width + block_size - 1) // block_size
    count = min(count, width)
    if count <= 0:
        return scores[..., :0], mx.zeros((*scores.shape[:-1], 0), mx.int32)
    if count > 2048:
        if block_size != 1 or force_latest:
            padded = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, -score_width % block_size)],
                constant_values=-float("inf"),
            )
            scores = padded.reshape(1, scores.shape[1], -1, block_size).max(-1)
            lengths = (mx.arange(start + 1, start + scores.shape[1] + 1) // ratio)[
                None, :, None
            ]
            if force_latest:
                scores = mx.where(
                    (lengths > 0)
                    & (mx.arange(width) + offset == (lengths - 1) // block_size),
                    float("inf"),
                    scores,
                )
        if ids is None:
            ids = mx.broadcast_to(
                mx.arange(width, dtype=mx.int32) + offset, scores.shape
            )
        order = mx.argpartition(-scores, kth=count - 1, axis=-1)[..., :count]
        return mx.take_along_axis(scores, order, -1), mx.take_along_axis(ids, order, -1)
    tile_limit = 4096 if scores.shape[1] == 1 else max(1024, 2 * count)
    tile = max(32, 1 << (min(width, tile_limit) - 1).bit_length())
    tiles = (width + tile - 1) // tile
    threads = min(256, tile)
    winners = tuple(
        _topk_kernel()(
            inputs=[
                scores,
                ids if ids is not None else mx.zeros((1,), mx.int32),
                mx.array(
                    [width, offset, score_width, start, ratio, count, tiles], mx.int32
                ),
            ],
            template=[
                ("TILE", tile),
                ("EXPLICIT", ids is not None),
                ("BLOCK", block_size),
                ("FORCE", force_latest),
                ("THREADS", threads),
                ("RATIO", ratio),
            ],
            grid=(tiles * threads, scores.shape[1], 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(1, scores.shape[1], tiles * count)] * 2,
            output_dtypes=[mx.float32, mx.int32],
        )
    )
    while tiles > 1:
        winners = _merge_topk(winners, winners, count, runs=tiles)
        fanin = 4 if count <= 512 else 2
        tiles = (tiles + fanin - 1) // fanin
    return winners


_RADIX_HEADER = r"""
// Order-preserving key: larger scores give larger keys, and -0 equals +0.
inline uint v41_score_key(float x) {
    const uint u = as_type<uint>(x == 0.0f ? 0.0f : x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
"""

# Exact top-k of each score row with two reads of the row:
# - Pass 1 builds a histogram of the top 12 key bits and finds the bin that
#   holds the K-th largest key.
# - Pass 2 writes every id above that bin and gathers the bin members, which
#   are sorted by (key desc, id asc) in threadgroup memory.
# - A threshold bin larger than CAP falls back to four 8-bit radix passes.
# The selected set equals a full sort with ties broken by the lower id.
_RADIX_TOPK = r"""
    constexpr uint CAP = 2048, BINS = 4096;
    const uint tid = thread_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint n = scores_shape[2], K = meta[0];
    const device float* s = scores + size_t(row) * n;
    device int* out = ids + size_t(row) * K;
    threadgroup ulong buf[CAP];
    threadgroup atomic_uint* hist = (threadgroup atomic_uint*)buf;
    threadgroup atomic_uint counters[2];
    threadgroup uint part[256];
    threadgroup uint threshold_bin, above, need;
    for (uint b = tid; b < BINS; b += 256)
        atomic_store_explicit(hist + b, 0, memory_order_relaxed);
    if (tid < 2) atomic_store_explicit(counters + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += 256)
        atomic_fetch_add_explicit(
            hist + (v41_score_key(s[i]) >> 20), 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Thread t owns 16 bins counted down from the top bin.
    uint local = 0;
    for (uint j = 0; j < 16; ++j)
        local += atomic_load_explicit(
            hist + (BINS - 1 - (tid * 16 + j)), memory_order_relaxed);
    part[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0, t = 0;
        for (; t < 255; ++t) {
            if (acc + part[t] >= K) break;
            acc += part[t];
        }
        for (uint j = 0; j < 16; ++j) {
            const uint bin = BINS - 1 - (t * 16 + j);
            const uint c = atomic_load_explicit(hist + bin, memory_order_relaxed);
            if (acc + c >= K || j == 15) {
                threshold_bin = bin;
                above = acc;
                need = K - acc;
                break;
            }
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bin = threshold_bin;
    for (uint i = tid; i < n; i += 256) {
        const uint key = v41_score_key(s[i]), high = key >> 20;
        if (high > bin) {
            out[atomic_fetch_add_explicit(counters, 1, memory_order_relaxed)] = int(i);
        } else if (high == bin) {
            const uint c = atomic_fetch_add_explicit(counters + 1, 1, memory_order_relaxed);
            if (c < CAP) buf[c] = (ulong(key) << 32) | ulong(0xFFFFFFFFu - i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint count = atomic_load_explicit(counters + 1, memory_order_relaxed);
    if (count <= CAP) {
        uint size = 1;
        while (size < count) size <<= 1;
        for (uint i = count + tid; i < size; i += 256) buf[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Bitonic sort, descending by key, then ascending by id.
        for (uint k = 2; k <= size; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = tid; i < size; i += 256) {
                    const uint l = i ^ j;
                    if (l > i) {
                        const ulong a = buf[i], b = buf[l];
                        if ((i & k) == 0 ? a < b : a > b) {
                            buf[i] = b;
                            buf[l] = a;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint r = tid; r < need; r += 256)
            out[above + r] = int(0xFFFFFFFFu - uint(buf[r] & 0xFFFFFFFFul));
        return;
    }
    threadgroup uint prefix, remaining, greater[256], equal[256];
    if (tid == 0) {
        prefix = 0;
        remaining = K;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(hist + tid, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += 256) {
            const uint key = v41_score_key(s[i]);
            if (shift == 24 || (key >> (shift + 8)) == prefix)
                atomic_fetch_add_explicit(
                    hist + ((key >> shift) & 255u), 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(hist + b, memory_order_relaxed);
                if (remaining > c) {
                    remaining -= c;
                } else {
                    prefix = (prefix << 8) | uint(b);
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // prefix is now the K-th largest key. Write greater keys, then equal keys
    // by ascending id, using per-thread ranges for a stable order.
    const uint first = (n * tid) / 256, last = (n * (tid + 1)) / 256;
    uint ng = 0, ne = 0;
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        ng += key > prefix;
        ne += key == prefix;
    }
    greater[tid] = ng;
    equal[tid] = ne;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint g = 0, e = 0;
        for (uint t = 0; t < 256; ++t) {
            const uint a = greater[t], b = equal[t];
            greater[t] = g;
            equal[t] = e;
            g += a;
            e += b;
        }
        remaining = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g = greater[tid], e = equal[tid];
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        if (key > prefix) {
            out[g++] = int(i);
        } else if (key == prefix) {
            if (remaining + e < K) out[remaining + e] = int(i);
            ++e;
        }
    }
"""

# Below this many visible keys the tile sort is as fast.
_RADIX_MIN_KEYS = 4096


@cache
def _radix_topk_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_radix_topk",
        input_names=["scores", "meta"],
        output_names=["ids"],
        source=_RADIX_TOPK,
        header=_RADIX_HEADER,
    )


def _radix_topk(scores, count):
    """Unordered ids of each row's top ``count`` scores, ties by lower id."""
    return _radix_topk_kernel()(
        inputs=[scores, mx.array([count], mx.uint32)],
        grid=(256 * scores.shape[0] * scores.shape[1], 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*scores.shape[:2], count)],
        output_dtypes=[mx.int32],
    )[0]


# Exact top K of each score row in one threadgroup, written the way the selection pipelines
# return it: -1 for each selected -inf score (and for K beyond the row) first, then the
# selected ids ascending (ids are row positions, or candidates[position], which ascend with
# the position). Ties go to the lower position, as in a stable sort.
# - Three histogram passes over key bits 31..20, 19..8 and 7..0 find the K-th largest key T.
# - A last pass over contiguous per-thread ranges writes the keys above T and the first ties
#   at T in position order.
_INDEX_SELECT = r"""
    constexpr uint TPG = 1024, BINS = 4096;
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.x;
    // Row width n and count K; SN / KS: the row strides of scores (and cand) / ids.
    ROW_SELECT
    const uint k = min(K, n);
    const auto s = scores + size_t(row) * SN;
    device int* out = ids + size_t(row) * KS;
    threadgroup atomic_uint hist[BINS];
    threadgroup uint part[32];
    threadgroup uint found_bin, found_above;
    uint prefix = 0, above = 0;
    for (uint p = 0; p < 3; ++p) {
        const uint shift = p == 0 ? 20u : p == 1 ? 8u : 0u, bits = p == 2 ? 8u : 12u, nb = 1u << bits;
        for (uint b = tid; b < nb; b += TPG) atomic_store_explicit(hist + b, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += TPG) {
            const uint key = v41_score_key(s[i]);
            if (p == 0 || (key >> (shift + bits)) == prefix)
                atomic_fetch_add_explicit(hist + ((key >> shift) & (nb - 1u)), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Thread t owns bins counted down from the top: nb - 1 - (t * per) - j.
        const uint per = nb / TPG > 0 ? nb / TPG : 1u;
        uint local = 0;
        if (tid * per < nb)
            for (uint j = 0; j < per; ++j) local += atomic_load_explicit(hist + (nb - 1u - (tid * per + j)), memory_order_relaxed);
        const uint incl = simd_prefix_inclusive_sum(local);
        if (lane == 31) part[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = incl - local;
        for (uint q = 0; q < sg; ++q) before += part[q];
        const uint want = k - above;
        if (tid * per < nb && before < want && before + local >= want) {
            uint acc = before;
            for (uint j = 0; j < per; ++j) {
                const uint bin = nb - 1u - (tid * per + j);
                const uint c = atomic_load_explicit(hist + bin, memory_order_relaxed);
                if (acc + c >= want) { found_bin = bin; found_above = acc; break; }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << bits) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // prefix = T, the k-th largest key; above = keys > T; take k - above ties at T by position.
    const uint kinf = v41_score_key(-INFINITY);
    const uint ties = prefix == kinf ? 0u : k - above;
    const uint lead = (K - k) + (prefix == kinf ? k - above : 0u);
    const uint first = uint((ulong(n) * tid) / TPG), last = uint((ulong(n) * (tid + 1)) / TPG);
    uint ng = 0, ne = 0;
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        ng += key > prefix;
        ne += key == prefix;
    }
    const uint ig = simd_prefix_inclusive_sum(ng), ie = simd_prefix_inclusive_sum(ne);
    threadgroup uint pg[32], pe[32];
    if (lane == 31) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, eb = ie - ne;
    for (uint q = 0; q < sg; ++q) { gb += pg[q]; eb += pe[q]; }
    for (uint i = tid; i < lead; i += TPG) out[i] = -1;
    uint o = lead + gb + min(eb, ties), r = eb;
    for (uint i = first; i < last; ++i) {
        const uint key = v41_score_key(s[i]);
        const bool take = key > prefix || (key == prefix && r < ties);
        r += key == prefix;
        if (take) out[o++] = CAND ? cand[size_t(row) * SN + i] : int(i);
    }
"""


@cache
def _index_select_kernel(rows=False):
    """rows: each row has its own width and count (rows[2r], rows[2r + 1]); the row strides
    are meta[0] (scores, candidates) and meta[1] (ids)."""
    select = (
        "const uint n = rows[row * 2], K = rows[row * 2 + 1], SN = meta[0], KS = meta[1];"
        if rows
        else "const uint n = meta[0], K = meta[1], SN = n, KS = K;"
    )
    return mx.fast.metal_kernel(
        name="deepseek_v41_index_select" + ("_rows" if rows else ""),
        input_names=["scores", "cand", "meta"] + (["rows"] if rows else []),
        output_names=["ids"],
        source=_INDEX_SELECT.replace("ROW_SELECT", select),
        header=_RADIX_HEADER,
    )


def index_select(scores, count, candidates=None):
    """Top ``count`` of each row of ``scores`` ([1, rows, n]) as the selection pipelines
    give it: ``sort(where(selected score > -inf, id, -1))`` with ties to the lower position;
    ids are positions, or ``candidates[position]`` (ascending in position)."""
    rows, n = scores.shape[1], scores.shape[2]
    if not min(n, count):
        return mx.full((1, rows, count), -1, mx.int32)
    return _index_select_kernel()(
        inputs=[
            scores.astype(mx.float32),
            mx.zeros((8,), mx.int32) if candidates is None else candidates.astype(mx.int32),
            mx.array([n, count, 0, 0, 0, 0, 0, 0], mx.uint32),
        ],
        template=[("CAND", candidates is not None)],
        grid=(1024 * rows, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(1, rows, count)],
        output_dtypes=[mx.int32],
    )[0]


def _radix_index_topk(
    q, keys, weights, start, ratio, count, block_count=0, block_size=0
):
    """Score bounded query groups, then select with the radix kernel."""
    # At most 64 MiB of FP32 scores per group.
    group = min(1024, max(1, (64 << 20) // (4 * keys.shape[1])))
    results, block_results, pending = [], [], ()
    for begin in range(0, q.shape[1], group):
        end = min(begin + group, q.shape[1])
        scores = packed_index_scores(
            q[:, begin:end], keys, weights[:, begin:end], start + begin, ratio
        )
        ids = _radix_topk(scores, count)
        valid = mx.take_along_axis(scores, ids, -1) > -float("inf")
        ids = mx.sort(mx.where(valid, ids, -1), axis=-1)
        if block_count:
            values, blocks = _tile_topk(
                scores,
                block_count,
                block_size=block_size,
                force_latest=True,
                start=start + begin,
                ratio=ratio,
            )
            blocks = mx.sort(mx.where(values > -float("inf"), blocks, -1), axis=-1)
        else:
            blocks = mx.zeros((1, end - begin, 0), mx.int32)
        # Build the next group while this one runs; keep one group in flight.
        if pending:
            mx.eval(*pending)
        pending = (ids, blocks)
        mx.async_eval(*pending)
        results.append(ids)
        block_results.append(blocks)
    if pending:
        mx.eval(*pending)
    return mx.concatenate(results, 1), mx.concatenate(block_results, 1)


def packed_index_topk(
    q,
    keys,
    weights,
    start,
    ratio,
    count,
    *,
    block_count=0,
    block_size=0,
    chunk_size=None,
    query_chunk_size=None,
):
    """Stream exact source top-k and optional block maxima with bounded scratch.

    All causally visible source keys are scanned. A single bounded tile remains
    lazy so decode can submit it with the rest of the layer. Larger scans use
    GPU batches that overlap CPU construction of the next batch.
    The prior batch is drained before
    submitting another, and the final batch is drained before returning.
    Returns chronological IDs, with -1 padding.
    """
    if query_chunk_size is None:
        # Fill the score budget with queries when the key prefix is short.
        # A fixed 16-query tile creates many unnecessary submission barriers.
        query_chunk_size = min(512, max(16, 1048576 // max(1, keys.shape[1])))
    if count < 0 or block_count < 0 or query_chunk_size <= 0:
        raise ValueError("Invalid index selection budget")
    if chunk_size is None:
        chunk_size = min(
            524288 if q.shape[1] == 1 else 262144,
            1048576 // max(1, min(q.shape[1], query_chunk_size)),
        )
    if chunk_size <= 0:
        raise ValueError("Invalid index selection budget")
    if block_count and block_size <= 0:
        raise ValueError("Candidate block size must be positive")
    # Validate even an empty source through the scoring entry point.
    packed_index_scores(q, keys[:, :0], weights, start, ratio)
    width = keys.shape[1]
    count = min(count, width)
    visible = min(width, (start + q.shape[1]) // ratio)
    if block_count:
        block_count = min(block_count, (width + block_size - 1) // block_size)
        chunk_size = max(block_size, chunk_size // block_size * block_size)
    if (
        q.shape[1] > 8
        and count
        and block_count <= 2048
        and visible >= max(_RADIX_MIN_KEYS, count, block_count * block_size)
    ):
        # Candidate-source layers share the same bounded score scan. Only
        # block maxima need tile sorting; sorting every source key is wasted.
        return _radix_index_topk(
            q, keys[:, :visible], weights, start, ratio, count, block_count, block_size
        )
    results, block_results = [], []
    batch_chunks = 1 if q.shape[1] == 1 else 2
    pending = ()
    single_tile = (
        q.shape[1] <= query_chunk_size
        and min(width, (start + q.shape[1]) // ratio) <= chunk_size
    )
    for begin in range(0, q.shape[1], query_chunk_size):
        end = min(begin + query_chunk_size, q.shape[1])
        running = (
            mx.full((1, end - begin, count), -float("inf")),
            mx.full((1, end - begin, count), 2147483647, mx.int32),
        )
        blocks = (
            mx.full((1, end - begin, block_count), -float("inf")),
            mx.full((1, end - begin, block_count), 2147483647, mx.int32),
        )
        visible = min(width, (start + end) // ratio)
        for first in range(0, visible, chunk_size):
            stop = min(first + chunk_size, visible)
            scores = packed_index_scores(
                q[:, begin:end],
                keys[:, first:stop],
                weights[:, begin:end],
                start + begin,
                ratio,
                key_start=first,
            )
            if single_tile and q.shape[1] <= 8:
                # Decode and verify rows: one selection kernel, already in the final form.
                running = None
                selected = index_select(scores, count)
            else:
                values, ids = _tile_topk(scores, count, offset=first)
                running = (
                    (values, ids)
                    if first == 0 and values.shape[-1] == count
                    else _merge_topk(running, (values, ids), count)
                )
            if block_count:
                values, ids = _tile_topk(
                    scores,
                    block_count,
                    offset=first // block_size,
                    block_size=block_size,
                    force_latest=True,
                    start=start + begin,
                    ratio=ratio,
                )
                blocks = (
                    (values, ids)
                    if first == 0 and values.shape[-1] == block_count
                    else _merge_topk(blocks, (values, ids), block_count)
                )
            if not single_tile and (
                stop == visible or (first // chunk_size + 1) % batch_chunks == 0
            ):
                # Prepare this bounded graph while the previous batch runs;
                # drain it before submission to keep only one GPU batch active.
                if pending:
                    mx.eval(*pending)
                pending = (*running, *blocks)
                mx.async_eval(*pending)
        results.append(
            selected
            if running is None
            else mx.sort(mx.where(running[0] > -float("inf"), running[1], -1), axis=-1)
        )
        block_results.append(
            mx.sort(mx.where(blocks[0] > -float("inf"), blocks[1], -1), axis=-1)
        )
    if pending:
        mx.eval(*pending)
    return mx.concatenate(results, 1), mx.concatenate(block_results, 1)
