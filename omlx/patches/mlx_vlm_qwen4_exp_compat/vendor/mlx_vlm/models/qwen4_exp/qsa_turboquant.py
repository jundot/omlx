# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA decode and verify rows over TurboQuant-packed K/V.

A window attends in four launches: head scores against the pooled bank, block
selection per row (the masked decode arm's tokens), then a two-pass SDPA that
reads the packed codes in place. A row's arithmetic depends only on its
position, so a verify row has the bits of its decode step.
"""

from __future__ import annotations

import functools
import math

import mlx.core as mx

DISABLED = False
_FAILED: dict[tuple, str] = {}
_VALIDATED: set[tuple] = set()

_SELECT_THREADS = 1024
# 128 keys per thread: 524,288 tokens; the tie and hit counts fill 16 KB of
# threadgroup memory.
_SELECT_MAX_PER_THREAD = 128
_SCORE_SIMDGROUPS = 4

# 8x8 simdgroup-MMA chains over the index dims: the order of MLX's GEMM for the
# indexer's one-row product, so the scores keep that product's bits.
_SCORES_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nb = uint(bank_shape[1]);
    const uint b0 = (threadgroup_position_in_grid.x * SGS + sg) * 8;
    if (b0 >= nb) {
        return;
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    const uint ba = b0 + fn;
    const uint bb = b0 + fn + 1;
    for (uint t0 = 0; t0 < NQ; t0 += 8) {
        const uint qa = t0 + fm;
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0; k0 < D; k0 += 8) {
            simdgroup_matrix<float, 8, 8> a;
            simdgroup_matrix<float, 8, 8> b;
            a.thread_elements()[0] = qa < NQ ? float(queries[qa * D + k0 + fn]) : 0.0f;
            a.thread_elements()[1] = qa < NQ ? float(queries[qa * D + k0 + fn + 1]) : 0.0f;
            b.thread_elements()[0] = ba < nb ? float(bank[ulong(ba) * D + k0 + fm]) : 0.0f;
            b.thread_elements()[1] = bb < nb ? float(bank[ulong(bb) * D + k0 + fm]) : 0.0f;
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        if (qa < NQ) {
            if (ba < nb) {
                scores[ulong(qa) * nb + ba] = acc.thread_elements()[0];
            }
            if (bb < nb) {
                scores[ulong(qa) * nb + bb] = acc.thread_elements()[1];
            }
        }
    }
"""

# qsa_fast's decode selection kernel with a row axis.
_SELECT_HEADER = r"""
// MLX's sum(maximum(head_scores, 0), axis=heads) / divisor for one block.
// (MLX hands a kernel arrays of a few elements in the constant address space.)
template <typename Scores>
inline float qsa_rows_block_score(
    Scores row_scores, uint stride, uint e, uint heads, float divisor) {
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        const float v = row_scores[h * stride + e];
        total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
    }
    return metal::precise::divide(total, divisor);
}

inline uint qsa_rows_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
"""

_SELECT_SOURCE = r"""
    constexpr uint TG = 1024;
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(head_scores_shape[1]);
    const uint key_tokens = uint(past[0]) + row + 1;
    const uint n = key_tokens / R;
    const uint tail = key_tokens - n * R;
    const auto row_scores = head_scores + ulong(row) * H * stride;
    device int* row_tokens = tokens + ulong(row) * (K * R + R - 1);
    const uint tid = thread_position_in_threadgroup.x;
    if (n <= K) {
        // Inside the budget the row attends every key (n <= K means
        // key_tokens <= K * R + R - 1, the row's width). Uniform per row.
        for (uint t = tid; t < K * R + R - 1; t += TG) {
            row_tokens[t] = t < key_tokens ? int(t) : 0;
        }
        return;
    }
    const float div = divisor[0];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32];

    uint keys[PER];
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n
            ? qsa_rows_order_key(qsa_rows_block_score(row_scores, stride, e, H, div))
            : 0u;
    }

    uint prefix = 0;
    uint remaining = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            if (e < n && (pass == 0 || (keys[j] >> (shift + 8)) == prefix)) {
                atomic_fetch_add_explicit(
                    &hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    // Keys equal to the threshold tie; the lowest-index `skip` of them stay out.
    const uint threshold = prefix;
    const uint skip =
        atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    // One bit per held key, PER bits in 32-bit words.
    constexpr uint WORDS = (PER + 31) / 32;
    uint hits[WORDS];
    for (uint w = 0; w < WORDS; ++w) {
        hits[w] = 0;
    }
    if (skip == 0) {
        for (uint j = 0; j < PER; ++j) {
            hits[j >> 5] |= uint(j * TG + tid < n && keys[j] >= threshold) << (j & 31u);
        }
    } else {
        uint ties[WORDS];
        for (uint w = 0; w < WORDS; ++w) {
            ties[w] = 0;
        }
        for (uint j = 0; j < PER; ++j) {
            const uint tie = uint(j * TG + tid < n && keys[j] == threshold);
            ties[j >> 5] |= tie << (j & 31u);
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = (ties[j >> 5] >> (j & 31u)) & 1u;
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            const bool won = keys[j] > threshold || (tie && rank >= skip);
            hits[j >> 5] |= uint(j * TG + tid < n && won) << (j & 31u);
            carry += simd_sum(v);
        }
    }

    // Winning blocks in increasing order, widened to their R tokens, then the tail.
    if (skip != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < PER; ++j) {
        const uint simd_hits = simd_sum((hits[j >> 5] >> (j & 31u)) & 1u);
        if (lane == 0) {
            sg_counts[j][sg] = simd_hits;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint carry = 0;
    for (uint j = 0; j < PER; ++j) {
        const uint v = sg_counts[j][lane];
        const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
        const uint hit = (hits[j >> 5] >> (j & 31u)) & 1u;
        const uint rank = carry + before + simd_prefix_exclusive_sum(hit);
        if (hit) {
            const uint e = j * TG + tid;
            for (uint r = 0; r < R; ++r) {
                row_tokens[rank * R + r] = int(e * R + r);
            }
        }
        carry += simd_sum(v);
    }
    if (tid < R - 1) {
        row_tokens[K * R + tid] = tid < tail ? int(n * R + tid) : 0;
    }
"""

# omlx_sdpa_decode_2pass_2 with a row axis, then R_v^-1 = signs * H(.) / sqrt(D).
_TQ_PASS2_SOURCE = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const long q_offset = threadgroup_position_in_grid.x;
    const device float* pp = partials + q_offset * BLOCKS * D + simd_gid * D
        + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * pp[i];
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }
    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Every lane of simdgroup g holds rotated coordinates [g * 8, g * 8 + 8):
    // gather them, then simdgroup 0 applies R_v^-1 = signs * H(.) / sqrt(D).
    threadgroup U rotated[D];
    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            rotated[simd_gid * elem_per_thread + i] = o[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
        U x[elem_per_thread];
        for (int i = 0; i < elem_per_thread; i++) {
            x[i] = rotated[simd_lid * elem_per_thread + i];
        }
        qsa_tq_hadamard<elem_per_thread>(x, simd_lid);
        const U inv = metal::rsqrt(U(D));
        for (int i = 0; i < elem_per_thread; i++) {
            const int c = simd_lid * elem_per_thread + i;
            out[q_offset * D + c] = static_cast<T>(x[i] * inv * v_signs[c]);
        }
    }
"""


_HADAMARD_HEADER = r"""
// Sylvester-ordered Hadamard butterflies (mx.hadamard_transform's order) of a
// 32 * PL vector, lane l holding coordinates [l * PL, (l + 1) * PL).
template <int PL>
inline void qsa_tq_hadamard(thread float* x, uint lane) {
    for (int h = 1; h < PL; h <<= 1) {
        for (int j = 0; j < PL; j++) {
            if ((j & h) == 0) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (uint m = 1; m < 32; m <<= 1) {
        const bool high = (lane & m) != 0;
        for (int j = 0; j < PL; j++) {
            const float other = simd_shuffle_xor(x[j], m);
            x[j] = high ? other - x[j] : x[j] + other;
        }
    }
}
"""


# Scores and the value sum stay in the rotated bases:
# q . k = R_k(q) . (n_k cb_k[idx]).
_TQ_PASS1_SOURCE = r"""
    constexpr int BD = 32;
    constexpr int TK = 4;
    constexpr int per_lane = D / BD;
    constexpr int WK = D * KBITS / 32;
    constexpr int WV = D * VBITS / 32;
    typedef float U;

    thread U q[per_lane];
    thread U o[per_lane] = {0};

    const uint simd_lid = thread_index_in_simdgroup;
    const int kv_head_idx = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int block_idx = threadgroup_position_in_grid.z;
    const int gqa_factor = threads_per_threadgroup.y;
    const int num_q_heads = threadgroups_per_grid.x * gqa_factor;
    const int q_head_idx = gqa_factor * kv_head_idx + thread_position_in_threadgroup.y;
    const long o_offset = long(row) * num_q_heads + q_head_idx;
    const int S = tokens_shape[1];

    // Row r attends past + r + 1 keys: its K * R selected tokens and the
    // incomplete tail (every key while inside the budget).
    const int key_tokens = past[0] + row + 1;
    const int N = key_tokens / R <= K ? key_tokens : K * R + key_tokens % R;
    const int chunk = (N + BLOCKS - 1) / BLOCKS;
    const int k_start = block_idx * chunk;
    const int k_end = min(N, k_start + chunk);
    // DENSE windows read token i as i. (A one-element dummy token list
    // arrives in the constant address space.)
    const auto idx = tokens + long(row) * S;

    const device uint* head = kv + kv_head_idx * kv_strides[1];
    const long seq = kv_strides[2];

    // R_k(q) = H(signs * q) / sqrt(D), with the softmax scale folded in.
    const device T* qp = queries + q_head_idx * queries_strides[1]
        + row * queries_strides[2];
    for (int i = 0; i < per_lane; i++) {
        const int c = simd_lid * per_lane + i;
        q[i] = static_cast<U>(qp[c * queries_strides[3]]) * k_signs[c];
    }
    qsa_tq_hadamard<per_lane>(q, simd_lid);
    const U q_scale = scale[0] * metal::rsqrt(U(D));
    for (int i = 0; i < per_lane; i++) {
        q[i] *= q_scale;
    }

    U max_score = Limits<U>::finite_min;
    U sum_exp_score = 0;

    // Each tile of TK tokens is decoded once for the threadgroup's query
    // heads: the codebook values of its K and V codes, and its two norms.
    constexpr int KCW = 32 / KBITS;
    constexpr int VCW = 32 / VBITS;
    constexpr uint k_mask = (1u << KBITS) - 1u;
    constexpr uint v_mask = (1u << VBITS) - 1u;
    threadgroup float tile_k[TK * D];
    threadgroup float tile_v[TK * D];
    threadgroup float tile_norms[TK * 2];
    const uint tid = thread_position_in_threadgroup.y * BD + simd_lid;
    const uint n_threads = threads_per_threadgroup.y * BD;

    for (int i = k_start; i < k_end; i += TK) {
        const int nt = min(TK, k_end - i);
        for (uint w = tid; w < uint(nt * (WK + WV)); w += n_threads) {
            const int t = w / (WK + WV);
            const int x = w % (WK + WV);
            const uint word = head[long(DENSE ? i + t : idx[i + t]) * seq + x];
            if (x < WK) {
                for (int c = 0; c < KCW; c++) {
                    tile_k[t * D + x * KCW + c] = k_codebook[(word >> (c * KBITS)) & k_mask];
                }
            } else {
                for (int c = 0; c < VCW; c++) {
                    tile_v[t * D + (x - WK) * VCW + c] =
                        v_codebook[(word >> (c * VBITS)) & v_mask];
                }
            }
        }
        if (tid < uint(nt * 2)) {
            const int t = tid >> 1;
            tile_norms[tid] = as_type<float>(
                head[long(DENSE ? i + t : idx[i + t]) * seq + WK + WV + (tid & 1)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        U scores[TK];
        U tile_max = Limits<U>::finite_min;
        for (int t = 0; t < nt; t++) {
            const threadgroup float* kp = tile_k + t * D + simd_lid * per_lane;
            U score = 0;
            for (int j = 0; j < per_lane; j++) {
                score += q[j] * kp[j];
            }
            scores[t] = simd_sum(score) * tile_norms[2 * t];
            tile_max = max(tile_max, scores[t]);
        }
        U new_max = max(max_score, tile_max);
        if (new_max > max_score) {
            U factor = fast::exp(max_score - new_max);
            sum_exp_score *= factor;
            for (int j = 0; j < per_lane; j++) {
                o[j] *= factor;
            }
            max_score = new_max;
        }
        for (int t = 0; t < nt; t++) {
            U p = fast::exp(scores[t] - max_score);
            sum_exp_score += p;
            const U w = p * tile_norms[2 * t + 1];
            const threadgroup float* vp = tile_v + t * D + simd_lid * per_lane;
            for (int j = 0; j < per_lane; j++) {
                o[j] += w * vp[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
        maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    device float* outp = partials + (o_offset * BLOCKS + block_idx) * D + simd_lid * per_lane;
    for (int j = 0; j < per_lane; j++) {
        outp[j] = o[j];
    }
"""


# The codes, and the FP16 norm, that mlx-vlm's MSE codec stores.
_TQ_PACK_SOURCE = r"""
    constexpr int per_lane = D / 32;
    constexpr int WK = D * KBITS / 32;
    constexpr int WV = D * VBITS / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint vec = threadgroup_position_in_grid.y;
    const bool is_value = threadgroup_position_in_grid.z == 1;
    const device T* src = (is_value ? values : keys) + ulong(vec) * D + lane * per_lane;
    const device float* signs = is_value ? v_signs : k_signs;
    const device float* mids = is_value ? v_mids : k_mids;
    const uint bits = is_value ? VBITS : KBITS;
    const uint n_mids = (1u << bits) - 1u;

    float x[per_lane];
    float sumsq = 0.0f;
    for (int j = 0; j < per_lane; j++) {
        x[j] = float(src[j]);
        sumsq += x[j] * x[j];
    }
    const float norm = metal::sqrt(simd_sum(sumsq));
    const float inv = 1.0f / metal::max(norm, 1e-6f);
    for (int j = 0; j < per_lane; j++) {
        x[j] = x[j] * inv * signs[lane * per_lane + j];
    }
    qsa_tq_hadamard<per_lane>(x, lane);
    const float scale = metal::rsqrt(float(D));
    uint words[per_lane * 8 / 32 > 0 ? per_lane * 8 / 32 : 1] = {0};
    for (int j = 0; j < per_lane; j++) {
        const float y = x[j] * scale;
        uint lo = 0;
        uint hi = n_mids;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if (y > mids[mid]) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint bit = uint(j) * bits;
        words[bit >> 5] |= lo << (bit & 31u);
    }
    device uint* row = packed + ulong(vec) * W;
    const uint lane_words = (per_lane * bits) >> 5;
    device uint* dst = row + (is_value ? WK : 0) + lane * lane_words;
    for (uint w = 0; w < lane_words; w++) {
        dst[w] = words[w];
    }
    if (lane == 0) {
        row[WK + WV + (is_value ? 1 : 0)] = as_type<uint>(float(half(norm)));
        if (!is_value) {
            for (int w = WK + WV + 2; w < W; w++) {
                row[w] = 0u;
            }
        }
    }
"""


# mlx-vlm's MSE dequantize, without its FP32 intermediates.
_TQ_UNPACK_SOURCE = r"""
    constexpr int per_lane = D / 32;
    constexpr int WK = D * KBITS / 32;
    constexpr int WV = D * VBITS / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint vec = threadgroup_position_in_grid.y;
    const bool is_value = threadgroup_position_in_grid.z == 1;
    const uint heads = uint(packed_shape[1]);
    const uint tokens = uint(packed_shape[2]);
    const uint batch_head = vec / tokens;
    const uint token = vec - batch_head * tokens;
    const uint batch = batch_head / heads;
    const uint head = batch_head - batch * heads;
    const device uint* row = packed + batch * packed_strides[0]
        + head * packed_strides[1] + token * packed_strides[2];
    const uint bits = is_value ? VBITS : KBITS;
    const uint mask = (1u << bits) - 1u;
    const device uint* codes = row + (is_value ? WK : 0);
    // (Codebooks of a few entries arrive in the constant address space.)
    const auto codebook = is_value ? v_codebook : k_codebook;
    const device float* signs = is_value ? v_signs : k_signs;

    float x[per_lane];
    const uint lane_bit = lane * per_lane * bits;
    for (int j = 0; j < per_lane; j++) {
        const uint bit = lane_bit + uint(j) * bits;
        x[j] = codebook[(codes[bit >> 5] >> (bit & 31u)) & mask];
    }
    qsa_tq_hadamard<per_lane>(x, lane);
    const float scale = as_type<float>(row[WK + WV + (is_value ? 1 : 0)]) * metal::rsqrt(float(D));
    device T* dst = (is_value ? values : keys) + ulong(vec) * D + lane * per_lane;
    for (int j = 0; j < per_lane; j++) {
        dst[j] = static_cast<T>(x[j] * scale * signs[lane * per_lane + j]);
    }
"""


@functools.cache
def _kernels():
    return {
        "scores": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_scores",
            input_names=["queries", "bank"],
            output_names=["scores"],
            source=_SCORES_SOURCE,
            ensure_row_contiguous=True,
        ),
        "select": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_select",
            input_names=["head_scores", "divisor", "past"],
            output_names=["tokens"],
            header=_SELECT_HEADER,
            source=_SELECT_SOURCE,
            ensure_row_contiguous=True,
        ),
        "tq_pack": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_pack",
            input_names=["keys", "values", "k_signs", "v_signs", "k_mids", "v_mids"],
            output_names=["packed"],
            header=_HADAMARD_HEADER,
            source=_TQ_PACK_SOURCE,
            ensure_row_contiguous=True,
        ),
        "tq_unpack": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_unpack",
            input_names=["packed", "k_codebook", "v_codebook", "k_signs", "v_signs"],
            output_names=["keys", "values"],
            header=_HADAMARD_HEADER,
            source=_TQ_UNPACK_SOURCE,
            ensure_row_contiguous=False,
        ),
        "tq_pass1": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_sdpa_1",
            input_names=[
                "queries",
                "k_signs",
                "kv",
                "k_codebook",
                "v_codebook",
                "tokens",
                "past",
                "scale",
            ],
            output_names=["partials", "sums", "maxs"],
            header=_HADAMARD_HEADER,
            source=_TQ_PASS1_SOURCE,
            ensure_row_contiguous=False,
        ),
        "tq_pass2": mx.fast.metal_kernel(
            name="omlx_qwen4_qsa_tq_sdpa_2",
            input_names=["partials", "sums", "maxs", "v_signs"],
            output_names=["out"],
            header=_HADAMARD_HEADER,
            source=_TQ_PASS2_SOURCE,
            ensure_row_contiguous=True,
        ),
    }


_SCALARS: dict[tuple, mx.array] = {}


def _scalar(value: float) -> mx.array:
    key = ("f32", value)
    array = _SCALARS.get(key)
    if array is None:
        array = mx.array([value], dtype=mx.float32)
        mx.eval(array)
        _SCALARS[key] = array
    return array


def _select_plan(
    queries: mx.array,
    index_queries: mx.array,
    pooled_keys: mx.array,
    kv_heads: int,
    kv_tokens: int,
    past_len: int,
    ratio: int,
    block_topk: int,
):
    if (
        pooled_keys is None
        or queries.ndim != 4
        or index_queries.ndim != 4
        or pooled_keys.ndim != 3
    ):
        return None
    batch, query_heads, rows, head_dim = queries.shape
    index_dim = index_queries.shape[3]
    blocks = pooled_keys.shape[1]
    last_keys = past_len + rows
    dtype = queries.dtype
    if (
        batch != 1
        or rows < 1
        or dtype not in (mx.bfloat16, mx.float16)
        or index_queries.dtype != dtype
        or pooled_keys.dtype != dtype
        or head_dim % 32
        or head_dim > 256
        or kv_heads < 1
        or query_heads % kv_heads
        or kv_tokens < last_keys
        or index_queries.shape[0] != 1
        or index_queries.shape[2] != rows
        or index_dim % 8
        or pooled_keys.shape[0] != 1
        or pooled_keys.shape[2] != index_dim
        or ratio <= 0
        or blocks != last_keys // ratio
        or blocks < 1
    ):
        return None
    per_thread = 1
    while per_thread * _SELECT_THREADS < blocks:
        per_thread *= 2
    if per_thread > _SELECT_MAX_PER_THREAD:
        return None
    return per_thread


# One partition count for every row keeps a row's arithmetic independent of its
# window.
_TQ_PARTITIONS = 32


@functools.cache
def _dense_tokens() -> mx.array:
    tokens = mx.zeros((1, 1), dtype=mx.int32)
    mx.eval(tokens)
    return tokens


def _past(past_len: int) -> mx.array:
    return mx.array([past_len], dtype=mx.int32)


def _select(kernels, index_queries, pooled_keys, past, ratio, block_topk, per_thread):
    _, index_heads, rows, index_dim = index_queries.shape
    blocks = pooled_keys.shape[1]
    vectors = rows * index_heads
    head_scores = kernels["scores"](
        inputs=[
            index_queries[0].transpose(1, 0, 2).reshape(vectors, index_dim),
            pooled_keys,
        ],
        template=[("NQ", vectors), ("D", index_dim), ("SGS", _SCORE_SIMDGROUPS)],
        grid=(-(-blocks // (8 * _SCORE_SIMDGROUPS)) * 32 * _SCORE_SIMDGROUPS, 1, 1),
        threadgroup=(32 * _SCORE_SIMDGROUPS, 1, 1),
        output_shapes=[(vectors, blocks)],
        output_dtypes=[mx.float32],
    )[0]
    return kernels["select"](
        inputs=[head_scores, _scalar(math.sqrt(index_dim)), past],
        template=[
            ("H", index_heads),
            ("K", block_topk),
            ("R", ratio),
            ("PER", per_thread),
        ],
        grid=(_SELECT_THREADS, rows, 1),
        threadgroup=(_SELECT_THREADS, 1, 1),
        output_shapes=[(rows, block_topk * ratio + ratio - 1)],
        output_dtypes=[mx.int32],
    )[0]


def _run(signature, build):
    if DISABLED or signature in _FAILED:
        return None
    try:
        output = build()
        if signature not in _VALIDATED:
            # Metal compiles lazily: surface a pipeline failure while the caller
            # can still fall back.
            mx.eval(output)
            _VALIDATED.add(signature)
        return output
    except Exception as error:
        _FAILED[signature] = str(error)
        return None


def packed_row_words(
    head_dim: int, key_bits: int, value_bits: int
) -> tuple[int, int, int]:
    """``(key words, value words, row words)`` of a packed K/V row: the K
    codes, the V codes, the K and V norms (FP32 words), padded to 16 bytes."""

    key_words = head_dim * key_bits // 32
    value_words = head_dim * value_bits // 32
    return key_words, value_words, -(-(key_words + value_words + 2) // 4) * 4


def _codec_plan(key_codec, value_codec):
    head_dim = key_codec.dim
    if (
        not key_codec.use_rht
        or not value_codec.use_rht
        or value_codec.dim != head_dim
        or head_dim < 32
    ):
        return None
    return (
        head_dim,
        key_codec.bits,
        value_codec.bits,
        key_codec.signs,
        value_codec.signs,
    )


def qsa_turboquant_attention(
    queries: mx.array,
    packed: mx.array,
    key_codec,
    value_codec,
    index_queries: mx.array,
    pooled_keys: mx.array,
    *,
    past_len: int,
    compress_ratio: int,
    block_topk: int,
    scale: float,
) -> mx.array | None:
    """``[rows, query_heads, head_dim]`` attention of the rows at ``past_len``,
    ``past_len + 1``, ... over ``packed`` (``[1, kv_heads, tokens, words]``,
    ``packed_row_words``), or None where the kernels do not apply.
    ``index_queries`` and ``pooled_keys`` may be None when every row is inside
    the block budget.
    """

    if DISABLED:
        return None
    codecs = _codec_plan(key_codec, value_codec)
    if codecs is None:
        return None
    head_dim, k_bits, v_bits, k_signs, v_signs = codecs
    if (
        queries.ndim != 4
        or queries.shape[3] != head_dim
        or k_bits not in (1, 2, 4, 8)
        or v_bits not in (1, 2, 4, 8)
        or packed is None
        or packed.ndim != 4
        or packed.dtype != mx.uint32
        or packed.shape[0] != 1
        or packed.shape[3] != packed_row_words(head_dim, k_bits, v_bits)[2]
    ):
        return None
    kv_heads = packed.shape[1]
    dtype = queries.dtype
    _, query_heads, rows, _ = queries.shape
    dense = (past_len + rows) // compress_ratio <= block_topk
    if dense:
        if (
            dtype not in (mx.bfloat16, mx.float16)
            or queries.shape[0] != 1
            or rows < 1
            or query_heads % kv_heads
            or packed.shape[2] < past_len + rows
            or compress_ratio <= 0
        ):
            return None
        per_thread = 0
        index_shape = ()
    else:
        plan = _select_plan(
            queries,
            index_queries,
            pooled_keys,
            kv_heads,
            packed.shape[2],
            past_len,
            compress_ratio,
            block_topk,
        )
        if plan is None:
            return None
        per_thread = plan
        index_shape = (index_queries.shape[1], index_queries.shape[3])
    sdpa_blocks = _TQ_PARTITIONS
    signature = (
        "tq",
        dtype,
        rows,
        query_heads,
        kv_heads,
        head_dim,
        k_bits,
        v_bits,
        index_shape,
        compress_ratio,
        block_topk,
        per_thread,
        dense,
    )

    def build():
        kernels = _kernels()
        past = _past(past_len)
        tokens = (
            _dense_tokens()
            if dense
            else _select(
                kernels,
                index_queries,
                pooled_keys,
                past,
                compress_ratio,
                block_topk,
                per_thread,
            )
        )
        partials, sums, maxs = kernels["tq_pass1"](
            inputs=[
                queries,
                k_signs.astype(mx.float32),
                packed,
                key_codec.codebook.astype(mx.float32),
                value_codec.codebook.astype(mx.float32),
                tokens,
                past,
                _scalar(scale),
            ],
            template=[
                ("T", dtype),
                ("D", head_dim),
                ("KBITS", k_bits),
                ("VBITS", v_bits),
                ("BLOCKS", sdpa_blocks),
                ("K", block_topk),
                ("R", compress_ratio),
                ("DENSE", dense),
            ],
            grid=(32 * kv_heads, (query_heads // kv_heads) * rows, sdpa_blocks),
            threadgroup=(32, query_heads // kv_heads, 1),
            output_shapes=[
                (rows * query_heads, sdpa_blocks, head_dim),
                (rows * query_heads, sdpa_blocks),
                (rows * query_heads, sdpa_blocks),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        return kernels["tq_pass2"](
            inputs=[partials, sums, maxs, v_signs.astype(mx.float32)],
            template=[("T", dtype), ("D", head_dim), ("BLOCKS", sdpa_blocks)],
            grid=(rows * query_heads * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(rows, query_heads, head_dim)],
            output_dtypes=[dtype],
        )[0]

    return _run(signature, build)


def turboquant_pack(keys: mx.array, values: mx.array, key_codec, value_codec):
    """Packed rows ``[batch, kv_heads, rows, words]`` of new K/V in one
    launch, or None where the kernel does not apply."""

    if DISABLED:
        return None
    plan = _codec_plan(key_codec, value_codec)
    if plan is None:
        return None
    head_dim, k_bits, v_bits, k_signs, v_signs = plan
    k_mids, v_mids = key_codec._midpoints, value_codec._midpoints
    if (
        keys.ndim != 4
        or keys.shape != values.shape
        or keys.dtype != values.dtype
        or keys.dtype not in (mx.bfloat16, mx.float16)
        or keys.shape[3] != head_dim
        or k_bits not in (4, 8)
        or v_bits not in (4, 8)
        or k_mids.shape[0] != (1 << k_bits) - 1
        or v_mids.shape[0] != (1 << v_bits) - 1
    ):
        return None
    batch, heads, rows, dim = keys.shape
    words = packed_row_words(dim, k_bits, v_bits)[2]
    signature = ("pack", keys.dtype, dim, k_bits, v_bits)

    def build():
        packed = _kernels()["tq_pack"](
            inputs=[
                keys,
                values,
                k_signs.astype(mx.float32),
                v_signs.astype(mx.float32),
                k_mids.astype(mx.float32),
                v_mids.astype(mx.float32),
            ],
            template=[
                ("T", keys.dtype),
                ("D", dim),
                ("KBITS", k_bits),
                ("VBITS", v_bits),
                ("W", words),
            ],
            grid=(32, batch * heads * rows, 2),
            threadgroup=(32, 1, 1),
            output_shapes=[(batch * heads * rows, words)],
            output_dtypes=[mx.uint32],
        )[0]
        return packed.reshape(batch, heads, rows, words)

    return _run(signature, build)


def turboquant_unpack(packed: mx.array, key_codec, value_codec, dtype):
    """Dense ``(keys, values)`` of packed rows in one launch, or None where
    the kernel does not apply."""

    if DISABLED:
        return None
    plan = _codec_plan(key_codec, value_codec)
    if plan is None:
        return None
    head_dim, k_bits, v_bits, k_signs, v_signs = plan
    if (
        packed.shape[2] < 1
        or packed.shape[3] != packed_row_words(head_dim, k_bits, v_bits)[2]
        or k_bits not in (1, 2, 4, 8)
        or v_bits not in (1, 2, 4, 8)
        or dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    batch, heads, tokens, _ = packed.shape
    signature = ("unpack", dtype, head_dim, k_bits, v_bits)

    def build():
        return tuple(
            _kernels()["tq_unpack"](
                inputs=[
                    packed,
                    key_codec.codebook.astype(mx.float32),
                    value_codec.codebook.astype(mx.float32),
                    k_signs.astype(mx.float32),
                    v_signs.astype(mx.float32),
                ],
                template=[
                    ("T", dtype),
                    ("D", head_dim),
                    ("KBITS", k_bits),
                    ("VBITS", v_bits),
                ],
                grid=(32, batch * heads * tokens, 2),
                threadgroup=(32, 1, 1),
                output_shapes=[(batch, heads, tokens, head_dim)] * 2,
                output_dtypes=[dtype, dtype],
            )
        )

    return _run(signature, build)


__all__ = [
    "packed_row_words",
    "qsa_turboquant_attention",
    "turboquant_pack",
    "turboquant_unpack",
]
