// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"

using namespace mlx::steel;

constant bool do_causal [[function_constant(300)]];
constant bool weights_lh [[function_constant(301)]];
constant bool bucketed_topk_output [[function_constant(302)]];

template <typename T>
METAL_FUNC uint dsa_ordered_key_16(T x) {
  const ushort bits = as_type<ushort>(x);
  return (bits & 0x8000) ? uint((~bits) & 0xffff) : uint(bits | 0x8000);
}

METAL_FUNC uint dsa_ordered_key_16_bits(ushort bits) {
  return (bits & 0x8000) ? uint((~bits) & 0xffff) : uint(bits | 0x8000);
}

// finfo(T).min as an exact bit pattern: bf16 0xFF7F (-3.3895313892515355e38),
// fp16 0xFBFF (-65504). This is the sentinel the call site's mx.where pass
// writes (mx.finfo(dtype).min) — finite, and distinct from the -inf the
// kernel's own causal path uses. Bit-exact by construction.
template <typename T>
METAL_FUNC T dsa_finfo_min() {
  return as_type<T>(
      ushort(metal::is_same<T, bfloat16_t>::value ? 0xFF7F : 0xFBFF));
}

template <typename T, typename O, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_indices_16bit(
    const device T* scores [[buffer(0)]],
    device O* out [[buffer(1)]],
    const constant DSATopKParams* params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (row >= uint(params->rows)) {
    return;
  }

  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint counters[2];
  threadgroup uint state[4];

  if (tid < 256) {
    atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
  }
  if (tid < 2) {
    atomic_store_explicit(&counters[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* row_scores = scores + size_t(row) * params->K;
  device O* row_out = out + size_t(row) * TOPK;

  int scan_limit = params->K;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= TOPK) {
      for (int i = int(tid); i < TOPK; i += THREADS) {
        row_out[i] = O(i < valid_length ? i : 0);
      }
      return;
    }
    scan_limit = valid_length;
  }

  for (int i = int(tid); i < scan_limit; i += THREADS) {
    const uint key = dsa_ordered_key_16(row_scores[i]);
    atomic_fetch_add_explicit(&hist[key >> 8], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    uint greater = 0;
    uint threshold_hi = 0;
    for (int h = 255; h >= 0; --h) {
      const uint count = atomic_load_explicit(&hist[h], memory_order_relaxed);
      if (greater + count >= uint(TOPK)) {
        threshold_hi = uint(h);
        break;
      }
      greater += count;
    }
    state[0] = threshold_hi;
    state[1] = greater;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 256) {
    atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint threshold_hi = state[0];
  for (int i = int(tid); i < scan_limit; i += THREADS) {
    const uint key = dsa_ordered_key_16(row_scores[i]);
    if ((key >> 8) == threshold_hi) {
      atomic_fetch_add_explicit(&hist[key & 0xff], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    uint greater = state[1];
    uint threshold_lo = 0;
    for (int l = 255; l >= 0; --l) {
      const uint count = atomic_load_explicit(&hist[l], memory_order_relaxed);
      if (greater + count >= uint(TOPK)) {
        threshold_lo = uint(l);
        break;
      }
      greater += count;
    }
    const uint threshold_key = (threshold_hi << 8) | threshold_lo;
    state[2] = threshold_key;
    state[3] = greater;
    atomic_store_explicit(&counters[0], 0, memory_order_relaxed);
    atomic_store_explicit(&counters[1], greater, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint threshold_key = state[2];
  if (bucketed_topk_output) {
    for (int base = 0; base < scan_limit; base += THREADS) {
      const int i = base + int(tid);
      if (i < scan_limit) {
        const uint key = dsa_ordered_key_16(row_scores[i]);
        if (key > threshold_key) {
          const uint pos =
              atomic_fetch_add_explicit(&counters[0], 1, memory_order_relaxed);
          if (pos < uint(TOPK)) {
            row_out[pos] = O(i);
          }
        } else if (key == threshold_key) {
          const uint pos =
              atomic_fetch_add_explicit(&counters[1], 1, memory_order_relaxed);
          if (pos < uint(TOPK)) {
            row_out[pos] = O(i);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    // Deterministic output pass (replaces the atomic-race append, which made both
    // tie MEMBERSHIP and output ORDER GPU-scheduling-dependent — measured: the
    // selected set changed on ~80% of realistic rows across re-runs, so replicated
    // TP ranks could pick different tie-band keys). Raking scan: each thread owns
    // one contiguous segment of the row (count pass -> one threadgroup-wide
    // exclusive scan of per-thread totals, ~3 barriers total -> emit pass).
    // Strictly-greater entries fill [0, n_greater) and threshold ties fill
    // [n_greater, TOPK) lowest-index-first — membership and order are functions of
    // the scores alone. Costs one extra read of the score row vs the racy append.
    constexpr uint kSimdgroups = THREADS / 32;
    threadgroup uint tg_partials_g[kSimdgroups];
    threadgroup uint tg_partials_t[kSimdgroups];
    const uint simd_id = tid / 32;
    const uint lane_id = tid % 32;
    const int seg = (scan_limit + THREADS - 1) / THREADS;
    const int s0 = int(tid) * seg;
    const int s1 = metal::min(s0 + seg, scan_limit);

    uint local_g = 0;
    uint local_t = 0;
    for (int i = s0; i < s1; ++i) {
      const uint key = dsa_ordered_key_16(row_scores[i]);
      local_g += key > threshold_key ? 1u : 0u;
      local_t += key == threshold_key ? 1u : 0u;
    }

    // Exclusive scan of the 1024 per-thread (greater, tie) totals.
    uint pre_g = metal::simd_prefix_exclusive_sum(local_g);
    uint pre_t = metal::simd_prefix_exclusive_sum(local_t);
    if (lane_id == 31) {
      tg_partials_g[simd_id] = pre_g + local_g;
      tg_partials_t[simd_id] = pre_t + local_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
      const uint pg = lane_id < kSimdgroups ? tg_partials_g[lane_id] : 0u;
      const uint pt = lane_id < kSimdgroups ? tg_partials_t[lane_id] : 0u;
      const uint sg = metal::simd_prefix_exclusive_sum(pg);
      const uint st = metal::simd_prefix_exclusive_sum(pt);
      if (lane_id < kSimdgroups) {
        tg_partials_g[lane_id] = sg;
        tg_partials_t[lane_id] = st;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos_g = tg_partials_g[simd_id] + pre_g;
    uint pos_t = uint(state[3]) + tg_partials_t[simd_id] + pre_t;
    if (local_g > 0 || (local_t > 0 && pos_t < uint(TOPK))) {
      for (int j = s0; j < s1; ++j) {
        const uint key = dsa_ordered_key_16(row_scores[j]);
        if (key > threshold_key) {
          row_out[pos_g++] = O(j);
        } else if (key == threshold_key) {
          if (pos_t < uint(TOPK)) {
            row_out[pos_t++] = O(j);
          }
        }
      }
    }
  }
}

template <int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_clear(
    device uint* hist_hi [[buffer(0)]],
    const constant DSATopKParams* params [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (row >= uint(params->rows)) {
    return;
  }
  device uint* row_hi = hist_hi + size_t(row) * 256;
  for (uint i = tid; i < 256; i += THREADS) {
    row_hi[i] = 0;
  }
}

template <typename T, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_hist_hi(
    const device T* scores [[buffer(0)]],
    device atomic_uint* hist_hi [[buffer(1)]],
    const constant DSATopKParams* params [[buffer(2)]],
    const constant int& nb [[buffer(3)]],
    uint2 tid_vec [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint tid = tid_vec.x;
  const uint block = gid.x;
  const uint row = gid.y;
  if (row >= uint(params->rows) || int(block) >= nb) {
    return;
  }

  int scan_limit = params->K;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= TOPK) {
      return;
    }
    scan_limit = valid_length;
  }

  const int block_size = (scan_limit + nb - 1) / nb;
  const int start = int(block) * block_size;
  const int end = metal::min(start + block_size, scan_limit);
  if (start >= end) {
    return;
  }

  threadgroup atomic_uint local_hist[256];
  if (tid < 256) {
    atomic_store_explicit(&local_hist[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device T* row_scores = scores + size_t(row) * params->K;
  for (int i = start + int(tid); i < end; i += THREADS) {
    const uint key = dsa_ordered_key_16(row_scores[i]);
    atomic_fetch_add_explicit(&local_hist[key >> 8], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device atomic_uint* row_hist = hist_hi + size_t(row) * 256;
  if (tid < 256) {
    const uint count = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
    if (count != 0) {
      atomic_fetch_add_explicit(&row_hist[tid], count, memory_order_relaxed);
    }
  }
}

template <int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_reduce_hi(
    device uint* hist_hi [[buffer(0)]],
    device uint* hist_lo [[buffer(1)]],
    device uint* state [[buffer(2)]],
    const constant DSATopKParams* params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (row >= uint(params->rows)) {
    return;
  }

  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= params->topk) {
      return;
    }
  }

  device uint* row_hi = hist_hi + size_t(row) * 256;
  device uint* row_lo = hist_lo + size_t(row) * 256;
  device uint* row_state = state + size_t(row) * 4;

  for (uint i = tid; i < 256; i += THREADS) {
    row_lo[i] = 0;
  }

  if (tid == 0) {
    uint greater = 0;
    uint threshold_hi = 0;
    for (int h = 255; h >= 0; --h) {
      const uint count = row_hi[h];
      if (greater + count >= uint(params->topk)) {
        threshold_hi = uint(h);
        break;
      }
      greater += count;
    }
    row_state[0] = threshold_hi;
    row_state[1] = greater;
  }
}

template <typename T, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_hist_lo(
    const device T* scores [[buffer(0)]],
    device atomic_uint* hist_lo [[buffer(1)]],
    const device uint* state [[buffer(2)]],
    const constant DSATopKParams* params [[buffer(3)]],
    const constant int& nb [[buffer(4)]],
    uint2 tid_vec [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint tid = tid_vec.x;
  const uint block = gid.x;
  const uint row = gid.y;
  if (row >= uint(params->rows) || int(block) >= nb) {
    return;
  }

  int scan_limit = params->K;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= TOPK) {
      return;
    }
    scan_limit = valid_length;
  }

  const int block_size = (scan_limit + nb - 1) / nb;
  const int start = int(block) * block_size;
  const int end = metal::min(start + block_size, scan_limit);
  if (start >= end) {
    return;
  }

  threadgroup atomic_uint local_hist[256];
  if (tid < 256) {
    atomic_store_explicit(&local_hist[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint threshold_hi = state[size_t(row) * 4 + 0];
  const device T* row_scores = scores + size_t(row) * params->K;
  for (int i = start + int(tid); i < end; i += THREADS) {
    const uint key = dsa_ordered_key_16(row_scores[i]);
    if ((key >> 8) == threshold_hi) {
      atomic_fetch_add_explicit(&local_hist[key & 0xff], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device atomic_uint* row_hist = hist_lo + size_t(row) * 256;
  if (tid < 256) {
    const uint count = atomic_load_explicit(&local_hist[tid], memory_order_relaxed);
    if (count != 0) {
      atomic_fetch_add_explicit(&row_hist[tid], count, memory_order_relaxed);
    }
  }
}

template <int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_reduce_lo(
    device uint* hist_lo [[buffer(0)]],
    device uint* state [[buffer(1)]],
    const constant DSATopKParams* params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (row >= uint(params->rows)) {
    return;
  }

  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= params->topk) {
      return;
    }
  }

  device uint* row_lo = hist_lo + size_t(row) * 256;
  device uint* row_state = state + size_t(row) * 4;
  if (tid == 0) {
    uint greater = row_state[1];
    const uint threshold_hi = row_state[0];
    uint threshold_lo = 0;
    for (int l = 255; l >= 0; --l) {
      const uint count = row_lo[l];
      if (greater + count >= uint(params->topk)) {
        threshold_lo = uint(l);
        break;
      }
      greater += count;
    }
    row_state[2] = (threshold_hi << 8) | threshold_lo;
    row_state[3] = greater;
  }
}

template <typename T, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_count(
    const device T* scores [[buffer(0)]],
    const device uint* state [[buffer(1)]],
    device uint* block_counts [[buffer(2)]],
    device uint* thread_counts [[buffer(3)]],
    const constant DSATopKParams* params [[buffer(4)]],
    const constant int& nb [[buffer(5)]],
    uint2 tid_vec [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint tid = tid_vec.x;
  const uint block = gid.x;
  const uint row = gid.y;
  if (row >= uint(params->rows) || int(block) >= nb) {
    return;
  }

  int scan_limit = params->K;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= TOPK) {
      return;
    }
    scan_limit = valid_length;
  }

  const int block_size = (scan_limit + nb - 1) / nb;
  const int start = int(block) * block_size;
  const int end = metal::min(start + block_size, scan_limit);
  const uint threshold_key = state[size_t(row) * 4 + 2];
  const device T* row_scores = scores + size_t(row) * params->K;

  const int local_n = metal::max(0, end - start);
  const int seg = (local_n + THREADS - 1) / THREADS;
  const int s0 = start + int(tid) * seg;
  const int s1 = metal::min(s0 + seg, end);

  uint local_g = 0;
  uint local_t = 0;
  for (int i = s0; i < s1; ++i) {
    const uint key = dsa_ordered_key_16(row_scores[i]);
    local_g += key > threshold_key ? 1u : 0u;
    local_t += key == threshold_key ? 1u : 0u;
  }

  const size_t tc_base = ((size_t(row) * nb + block) * THREADS + tid) * 2;
  thread_counts[tc_base + 0] = local_g;
  thread_counts[tc_base + 1] = local_t;

  threadgroup uint tg_g[THREADS / 32];
  threadgroup uint tg_t[THREADS / 32];
  const uint simd_id = tid / 32;
  const uint lane_id = tid % 32;
  const uint sg = metal::simd_sum(local_g);
  const uint st = metal::simd_sum(local_t);
  if (lane_id == 0) {
    tg_g[simd_id] = sg;
    tg_t[simd_id] = st;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_id == 0) {
    const uint v_g = lane_id < (THREADS / 32) ? tg_g[lane_id] : 0u;
    const uint v_t = lane_id < (THREADS / 32) ? tg_t[lane_id] : 0u;
    const uint sum_g = metal::simd_sum(v_g);
    const uint sum_t = metal::simd_sum(v_t);
    if (lane_id == 0) {
      const size_t base = (size_t(row) * nb + block) * 2;
      block_counts[base + 0] = sum_g;
      block_counts[base + 1] = sum_t;
    }
  }
}

template <typename T, typename O, int TOPK, int THREADS>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void dsa_topk_rp_emit(
    const device T* scores [[buffer(0)]],
    device O* out [[buffer(1)]],
    const device uint* state [[buffer(2)]],
    const device uint* thread_counts [[buffer(3)]],
    const device uint* block_counts [[buffer(4)]],
    const constant DSATopKParams* params [[buffer(5)]],
    const constant int& nb [[buffer(6)]],
    uint2 tid_vec [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]) {
  const uint tid = tid_vec.x;
  const uint block = gid.x;
  const uint row = gid.y;
  if (row >= uint(params->rows) || int(block) >= nb) {
    return;
  }

  const device T* row_scores = scores + size_t(row) * params->K;
  device O* row_out = out + size_t(row) * TOPK;

  int scan_limit = params->K;
  if (params->causal_valid_prefix) {
    const int q = int(row % uint(params->L));
    const int valid_length =
        metal::min(params->K, metal::max(0, params->K - params->L + q + 1));
    if (valid_length <= TOPK) {
      if (block == 0) {
        for (int i = int(tid); i < TOPK; i += THREADS) {
          row_out[i] = O(i < valid_length ? i : 0);
        }
      }
      return;
    }
    scan_limit = valid_length;
  }

  const int block_size = (scan_limit + nb - 1) / nb;
  const int start = int(block) * block_size;
  const int end = metal::min(start + block_size, scan_limit);
  if (start >= end) {
    return;
  }

  const uint threshold_key = state[size_t(row) * 4 + 2];
  const uint greater_total = state[size_t(row) * 4 + 3];
  uint block_g_base = 0;
  uint block_t_base = 0;
  for (int b = 0; b < int(block); ++b) {
    const size_t base = (size_t(row) * nb + b) * 2;
    block_g_base += block_counts[base + 0];
    block_t_base += block_counts[base + 1];
  }

  constexpr uint kSimdgroups = THREADS / 32;
  threadgroup uint tg_partials_g[kSimdgroups];
  threadgroup uint tg_partials_t[kSimdgroups];
  const uint simd_id = tid / 32;
  const uint lane_id = tid % 32;
  const int local_n = end - start;
  const int seg = (local_n + THREADS - 1) / THREADS;
  const int s0 = start + int(tid) * seg;
  const int s1 = metal::min(s0 + seg, end);

  const size_t tc_base = ((size_t(row) * nb + block) * THREADS + tid) * 2;
  const uint local_g = thread_counts[tc_base + 0];
  const uint local_t = thread_counts[tc_base + 1];

  uint pre_g = metal::simd_prefix_exclusive_sum(local_g);
  uint pre_t = metal::simd_prefix_exclusive_sum(local_t);
  if (lane_id == 31) {
    tg_partials_g[simd_id] = pre_g + local_g;
    tg_partials_t[simd_id] = pre_t + local_t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_id == 0) {
    const uint pg = lane_id < kSimdgroups ? tg_partials_g[lane_id] : 0u;
    const uint pt = lane_id < kSimdgroups ? tg_partials_t[lane_id] : 0u;
    const uint sg = metal::simd_prefix_exclusive_sum(pg);
    const uint st = metal::simd_prefix_exclusive_sum(pt);
    if (lane_id < kSimdgroups) {
      tg_partials_g[lane_id] = sg;
      tg_partials_t[lane_id] = st;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint pos_g = block_g_base + tg_partials_g[simd_id] + pre_g;
  uint pos_t = greater_total + block_t_base + tg_partials_t[simd_id] + pre_t;
  if (local_g > 0 || (local_t > 0 && pos_t < uint(TOPK))) {
    for (int j = s0; j < s1; ++j) {
      const uint key = dsa_ordered_key_16(row_scores[j]);
      if (key > threshold_key) {
        row_out[pos_g++] = O(j);
      } else if (key == threshold_key) {
        if (pos_t < uint(TOPK)) {
          row_out[pos_t++] = O(j);
        }
      }
    }
  }
}

// Qwen4 QSA's indexer has only four heads, but its portable score expression
// casts both operands to fp32 and materializes [B,M,H,N] before the ReLU/head
// reduction. This kernel keeps the same fp32 accumulation and final score
// dtype while carrying only one MMA tile per thread. The input layout is the
// natural GEMM-friendly [B,H,M,D] view; the public ABI fixes B=1,H=4,D=128.
template <typename T, int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void
qwen4_qsa_indexer_score(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    device float* O [[buffer(2)]],
    const constant GEMMParams* params [[buffer(3)]],
    const constant int& mask_ratio [[buffer(4)]],
    const constant int& mask_q_offset [[buffer(5)]],
    const constant float& score_divisor [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  (void)lid;

  using gemm_kernel = GEMMKernel<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      true,
      true,
      true,
      float>;
  using loader_a_t = typename gemm_kernel::loader_a_t;
  using loader_b_t = typename gemm_kernel::loader_b_t;
  using mma_t = typename gemm_kernel::mma_t;

  const int tid_y = ((tid.y) << params->swizzle_log) +
      ((tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = (tid.x) >> params->swizzle_log;
  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }

  constexpr int H = 4;
  const int M = params->M;
  const int N = params->N;
  const int D = params->K;
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  const short tgp_bm = short(metal::min(BM, M - c_row));
  const short tgp_bn = short(metal::min(BN, N - c_col));

  Q += size_t(tid.z) * H * M * D;
  K += size_t(tid.z) * N * D;
  O += size_t(tid.z) * M * N + size_t(c_row) * params->ldd + c_col;

  threadgroup T As[gemm_kernel::tgp_mem_size_a];
  threadgroup T Bs[gemm_kernel::tgp_mem_size_b];
  thread mma_t mma_op(simd_group_id, simd_lane_id);

  float accum[decltype(mma_op.Ctile)::kElemsPerTile];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; ++i) {
    accum[i] = 0.0f;
  }

  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < H; ++h) {
    mma_op.Ctile.clear();
    const device T* A = Q + size_t(h) * M * D + size_t(c_row) * D;
    const device T* B = K + size_t(c_col) * D;
    thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);

    for (int d = 0; d < params->gemm_k_iterations_aligned; ++d) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tgp_bm == BM) {
        loader_a.load_unsafe();
      } else {
        loader_a.load_safe(short2(BK, tgp_bm));
      }
      if (tgp_bn == BN) {
        loader_b.load_unsafe();
      } else {
        loader_b.load_safe(short2(BK, tgp_bn));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    threadgroup_barrier(mem_flags::mem_none);

    short ai = 0;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
        thread const auto& frag = mma_op.Ctile.frag_at(i, j);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
          accum[ai++] += metal::max(frag[e], 0.0f);
        }
      }
    }
  }

  const float pooled_sentinel = as_type<float>(uint(0xFF7FFFFF));
  device float* Dst = O + size_t(mma_op.sm) * params->ldd + mma_op.sn;
  short ai = 0;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
    const int row = c_row + mma_op.sm + i * mma_t::TM_stride;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
      const int col_base = c_col + mma_op.sn + j * mma_t::TN_stride;
      const int out_base =
          (i * decltype(mma_op.Ctile)::kFragRows) * WM * params->ldd +
          (j * decltype(mma_op.Ctile)::kFragCols) * WN;
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
        const int col = col_base + e;
        const bool pooled_masked =
            col >= (mask_q_offset + row + 1) / mask_ratio;
        const float value = pooled_masked
            ? pooled_sentinel
            : accum[ai] / score_divisor;
        if (row < M && col < N) {
          Dst[out_base + e] = value;
        }
        ai++;
      }
    }
  }
}

template <bool NUMERIC_ZERO_TIES>
METAL_FUNC uint dsa_ordered_key_32(float x) {
  uint bits = as_type<uint>(x);
  if (NUMERIC_ZERO_TIES && (bits & 0x7fffffffu) == 0u) {
    bits = 0u;
  }
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact FP32 selection for DSpark's decode-consistent index scores and Qwen4
// QSA block scores. Four byte-wise radix passes identify the cutoff, then a
// deterministic segmented scan writes the selected set without materializing
// an O(K) index sheet. DSpark keeps the historical lowest-index-first cutoff
// tie policy. Qwen4 uses HIGHEST_INDEX_TIES because
//
//   mx.argpartition(scores, kth=-TOPK)[..., -TOPK:]
//
// retains the highest-index members when an exact tie straddles the cutoff.
// Reversing both segment ownership and each segment's scan makes that policy
// deterministic without another row pass or a score perturbation.
template <int TOPK, int THREADS, bool HIGHEST_INDEX_TIES>
[[kernel, max_total_threads_per_threadgroup(THREADS)]] void
dspark_fp32_topk_indices(
    const device float* scores [[buffer(0)]],
    device uint* out [[buffer(1)]],
    const constant DSATopKParams* params [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]) {
  if (row >= uint(params->rows)) {
    return;
  }

  constexpr uint kSimdgroups = THREADS / 32;
  threadgroup atomic_uint hist[256];
  threadgroup uint state[2];
  threadgroup uint partial_a[kSimdgroups];
  threadgroup uint partial_b[kSimdgroups];

  if (tid == 0) {
    state[0] = 0;
    state[1] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint K = uint(params->K);
  const uint segment = (K + THREADS - 1) / THREADS;
  const uint logical_tid = HIGHEST_INDEX_TIES ? THREADS - 1 - tid : tid;
  const uint start = logical_tid * segment;
  const uint stop = metal::min(start + segment, K);
  const uint count = start < K ? stop - start : 0u;
  const device float* row_scores = scores + size_t(row) * K;

  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) {
      atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint prefix = state[0];
    for (uint step = 0; step < count; ++step) {
      const uint index = HIGHEST_INDEX_TIES ? stop - 1 - step : start + step;
      const uint key =
          dsa_ordered_key_32<HIGHEST_INDEX_TIES>(row_scores[index]);
      const bool prefix_match = shift == 24 ||
          (key >> uint(shift + 8)) == (prefix >> uint(shift + 8));
      if (prefix_match) {
        atomic_fetch_add_explicit(
            &hist[(key >> uint(shift)) & 255u], 1, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      uint greater = state[1];
      uint selected_byte = 0;
      for (int byte = 255; byte >= 0; --byte) {
        const uint count =
            atomic_load_explicit(&hist[byte], memory_order_relaxed);
        if (greater + count >= uint(TOPK)) {
          selected_byte = uint(byte);
          break;
        }
        greater += count;
      }
      state[0] |= selected_byte << uint(shift);
      state[1] = greater;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint threshold = state[0];
  const uint greater_total = state[1];
  uint local_greater = 0;
  uint local_ties = 0;
  for (uint step = 0; step < count; ++step) {
    const uint index = HIGHEST_INDEX_TIES ? stop - 1 - step : start + step;
    const uint key =
        dsa_ordered_key_32<HIGHEST_INDEX_TIES>(row_scores[index]);
    local_greater += key > threshold ? 1u : 0u;
    local_ties += key == threshold ? 1u : 0u;
  }

  const uint lane = tid & 31u;
  const uint simd = tid >> 5;
  uint pre_greater = metal::simd_prefix_exclusive_sum(local_greater);
  uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
  if (lane == 31) {
    partial_a[simd] = pre_greater + local_greater;
    partial_b[simd] = pre_ties + local_ties;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0) {
    const uint group_greater = lane < kSimdgroups ? partial_a[lane] : 0u;
    const uint group_ties = lane < kSimdgroups ? partial_b[lane] : 0u;
    const uint group_pre_greater =
        metal::simd_prefix_exclusive_sum(group_greater);
    const uint group_pre_ties = metal::simd_prefix_exclusive_sum(group_ties);
    if (lane < kSimdgroups) {
      partial_a[lane] = group_pre_greater;
      partial_b[lane] = group_pre_ties;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pre_greater += partial_a[simd];
  pre_ties += partial_b[simd];

  const uint tie_budget = uint(TOPK) - greater_total;
  const uint selected_ties = pre_ties >= tie_budget
      ? 0u
      : metal::min(local_ties, tie_budget - pre_ties);
  const uint local_selected = local_greater + selected_ties;

  uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
  if (lane == 31) {
    partial_a[simd] = pre_selected + local_selected;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0) {
    const uint group_selected = lane < kSimdgroups ? partial_a[lane] : 0u;
    const uint group_pre_selected =
        metal::simd_prefix_exclusive_sum(group_selected);
    if (lane < kSimdgroups) {
      partial_a[lane] = group_pre_selected;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint output_pos = partial_a[simd] + pre_selected;
  uint ties_seen = pre_ties;
  device uint* row_out = out + size_t(row) * TOPK;
  for (uint step = 0; step < count; ++step) {
    const uint index = HIGHEST_INDEX_TIES ? stop - 1 - step : start + step;
    const uint key =
        dsa_ordered_key_32<HIGHEST_INDEX_TIES>(row_scores[index]);
    bool selected = key > threshold;
    if (key == threshold) {
      selected = ties_seen < tie_budget;
      ties_seen++;
    }
    if (selected) {
      // The reversed traversal emits descending indices; mirror them so the
      // Qwen4 caller receives the chronological order without a sort.
      row_out[HIGHEST_INDEX_TIES ? uint(TOPK) - 1u - output_pos : output_pos] = index;
      output_pos++;
    }
  }
}

template <typename T, typename Out, int BM, int BN, int BK, int WM, int WN>
[[kernel, max_total_threads_per_threadgroup(WM* WN * 32)]] void
dsa_indexer_score(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* W [[buffer(2)]],
    device Out* O [[buffer(3)]],
    const constant GEMMParams* params [[buffer(4)]],
    const constant int& H [[buffer(5)]],
    const constant int& unused_causal_prefix_topk [[buffer(6)]],
    const constant bool& skip_causal_future_store [[buffer(7)]],
    const constant int& causal_q_offset [[buffer(8)]],
    const constant int& mask_ratio [[buffer(9)]],
    const constant int& mask_q_offset [[buffer(10)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  (void)lid;

  using gemm_kernel = GEMMKernel<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      true,
      true,
      true,
      float>;

  using loader_a_t = typename gemm_kernel::loader_a_t;
  using loader_b_t = typename gemm_kernel::loader_b_t;
  using mma_t = typename gemm_kernel::mma_t;

  const int tid_y = ((tid.y) << params->swizzle_log) +
      ((tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = (tid.x) >> params->swizzle_log;

  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }

  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;

  const int M = params->M;
  const int N = params->N;
  const int D = params->K;
  const short tgp_bm = short(metal::min(BM, M - c_row));
  const short tgp_bn = short(metal::min(BN, N - c_col));
  const int q_offset = causal_q_offset >= 0 ? causal_q_offset : N - M;
  constexpr int THREADS = WM * WN * 32;
  const int thread_idx = int(simd_group_id) * 32 + int(simd_lane_id);

  if (do_causal) {
    const int row_limit = metal::min(c_row + BM, M);
    if (c_col > q_offset + row_limit - 1) {
      if (skip_causal_future_store) {
        return;
      }
      device Out* Dst = O + size_t(tid.z) * M * N + size_t(c_row) * params->ldd +
          c_col;
      for (int e = thread_idx; e < BM * BN; e += THREADS) {
        const int row = e / BN;
        const int col = e - row * BN;
        if (c_row + row < M && c_col + col < N) {
          Dst[size_t(row) * params->ldd + col] = static_cast<Out>(-INFINITY);
        }
      }
      return;
    }
  }

  if (do_causal && unused_causal_prefix_topk > 0) {
    const int row_limit = metal::min(c_row + BM, M);
    if (q_offset + row_limit <= unused_causal_prefix_topk) {
      return;
    }
  }

  Q += size_t(tid.z) * H * M * D;
  K += size_t(tid.z) * N * D;
  W += size_t(tid.z) * H * M;
  O += size_t(tid.z) * M * N + size_t(c_row) * params->ldd + c_col;

  threadgroup T As[gemm_kernel::tgp_mem_size_a];
  threadgroup T Bs[gemm_kernel::tgp_mem_size_b];

  thread mma_t mma_op(simd_group_id, simd_lane_id);

  float accum[decltype(mma_op.Ctile)::kElemsPerTile];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; ++i) {
    accum[i] = 0.0f;
  }

  for (int h = 0; h < H; ++h) {
    mma_op.Ctile.clear();

    const device T* A = Q + size_t(h) * M * D + size_t(c_row) * D;
    const device T* B = K + size_t(c_col) * D;

    thread loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
    thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);

    for (int d = 0; d < params->gemm_k_iterations_aligned; ++d) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tgp_bm == BM) {
        loader_a.load_unsafe();
      } else {
        loader_a.load_safe(short2(BK, tgp_bm));
      }
      if (tgp_bn == BN) {
        loader_b.load_unsafe();
      } else {
        loader_b.load_safe(short2(BK, tgp_bn));
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);

      loader_a.next();
      loader_b.next();
    }

    threadgroup_barrier(mem_flags::mem_none);

    short ai = 0;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
      const int row = c_row + mma_op.sm + i * mma_t::TM_stride;
      const float weight = row < M
          ? (weights_lh ? static_cast<float>(W[size_t(row) * H + h])
                        : static_cast<float>(W[size_t(h) * M + row]))
          : 0.0f;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
        thread const auto& frag = mma_op.Ctile.frag_at(i, j);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
          accum[ai++] += max(frag[e], 0.0f) * weight;
        }
      }
    }
  }

  const Out pooled_sentinel = static_cast<Out>(dsa_finfo_min<T>());
  device Out* Dst = O + size_t(mma_op.sm) * params->ldd + mma_op.sn;
  short ai = 0;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(mma_op.Ctile)::kTileRows; ++i) {
    const int row = c_row + mma_op.sm + i * mma_t::TM_stride;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < decltype(mma_op.Ctile)::kTileCols; ++j) {
      const int col_base = c_col + mma_op.sn + j * mma_t::TN_stride;
      const int out_base =
          (i * decltype(mma_op.Ctile)::kFragRows) * WM * params->ldd +
          (j * decltype(mma_op.Ctile)::kFragCols) * WN;
      STEEL_PRAGMA_UNROLL
      for (short e = 0; e < decltype(mma_op.Ctile)::kElemsPerFrag; ++e) {
        const int col = col_base + e;
        const bool future = do_causal && col > q_offset + row;
        // ── Pooled-ratio causal mask (lossless opt 3) ─────────────────────
        // Folds the call site's separate mx.where pass into the epilogue.
        // Validity rule (cache_extras.py PoolingCache.make_mask): pooled
        // column `col` is visible to query row `row` iff
        //   col < (mask_q_offset + row + 1) // mask_ratio
        // so masked iff col >= that bound (int operands are non-negative,
        // C++ truncation == Python floor). Masked positions receive the SAME
        // sentinel the where pass wrote — finfo(T).min, not -inf — so the
        // post-mask output is bit-identical to the old two-step path.
        // mask_ratio == 0 disables the mode (pmask == None callers).
        const bool pooled_masked = mask_ratio > 0 &&
            col >= (mask_q_offset + row + 1) / mask_ratio;
        const Out value = future ? static_cast<Out>(-INFINITY)
            : pooled_masked    ? pooled_sentinel
                               : static_cast<Out>(accum[ai]);
        if (row < M && col < N) {
          Dst[out_base + e] = value;
        }
        ai++;
      }
    }
  }
}
