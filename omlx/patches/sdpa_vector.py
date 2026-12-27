# SPDX-License-Identifier: Apache-2.0

import os
from functools import cache

import mlx.core as mx

_PASS2 = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = D / BD;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int blocks = n_blocks[0];
    float o[EPT] = {0};
    threadgroup float outputs[BN * BD];

    const int head_idx = int(threadgroup_position_in_grid.x);
    const int q_seq_idx = int(threadgroup_position_in_grid.y);
    const int q_offset = head_idx * L + q_seq_idx;
    const device T* pp = partials + q_offset * blocks * D + simd_gid * D +
        simd_lid * EPT;
    const device float* sp = sums + q_offset * blocks;
    const device float* mp = maxs + q_offset * blocks;
    device T* op = out + (q_seq_idx * HQ + head_idx) * D + simd_gid * EPT;

    float sum_exp_score = 0.0;
    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < blocks / BN; ++b) {
      max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < blocks / BN; ++b) {
      float factor = fast::exp(mp[simd_lid + BN * b] - max_score);
      sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < blocks / BN; ++b) {
      float factor = fast::exp(mp[simd_gid] - max_score);
      if constexpr (metal::is_same_v<T, half>) {
        factor *= sp[simd_gid];
      }
      for (int i = 0; i < EPT; i++) {
        o[i] += factor * static_cast<float>(pp[i]);
      }
      mp += BN;
      sp += BN;
      pp += BN * D;
    }
    for (int i = 0; i < EPT; i++) {
      outputs[simd_lid * BD + simd_gid] = o[i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
      o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
      for (int i = 0; i < EPT; i++) {
        op[i] = static_cast<T>(o[i]);
      }
    }
"""


@cache
def _pass2():
    return mx.fast.metal_kernel(
        name="omlx_sdpa_vector_reduce",
        input_names=["partials", "sums", "maxs", "n_blocks"],
        output_names=["out"],
        source=_PASS2,
    )


@cache
def architecture_suffix() -> str:
    """Return the Metal architecture suffix used by MLX attention."""
    return str(mx.device_info().get("architecture", ""))[-1:]


def uses_two_pass(n_keys: int, gqa: int) -> bool:
    """MLX 0.32.5's route to ``sdpa_vector_2pass`` for one decode row."""
    devc = architecture_suffix()
    return (devc in ("d", "s") and n_keys >= 1024) or (gqa > 1 and n_keys >= 4096)


def block_count(n_keys: int, gqa: int) -> int:
    """MLX 0.32.5's block count for a one-row (``n_simds == gqa``) call."""
    devc = architecture_suffix()
    n_simds = gqa
    if devc == "s":
        blocks = 64
        if n_keys > 1024 and n_simds > 4:
            if n_keys <= 8192:
                blocks = 128
            elif n_keys <= 32768:
                blocks = 256
            elif n_keys <= 65536:
                blocks = 512
            else:
                blocks = 1024
    elif devc == "d":
        blocks = 128
        if n_simds <= 2 and n_keys > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= n_keys < 65536:
                blocks = 512
            elif n_keys >= 65536:
                blocks = 1024
    else:
        blocks = 64 if n_simds >= 4 else 32
    env = int(os.environ.get("MLX_SDPA_BLOCKS", "0") or 0)
    if env > 0:
        blocks = ((env + 31) // 32) * 32
    return blocks


def reduce_partials(partials, sums, maxs, shape, blocks: int):
    """Combine partial results for a single stream in MLX reduction order."""
    b, hq, length, d = shape
    out = _pass2()(
        inputs=[partials, sums, maxs, mx.array([blocks], dtype=mx.int32)],
        template=[("T", partials.dtype), ("D", d), ("L", length), ("HQ", hq)],
        grid=(1024 * b * hq, length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[partials.dtype],
    )[0]
    return out.transpose(0, 2, 1, 3)
