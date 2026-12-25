# SPDX-License-Identifier: Apache-2.0
"""GPU 0.0-ULP parity tests for Qwen4 expert-grouped MoE decode/verify and 8-bit PLE."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches import live_rows
from omlx.patches import qwen35_moe_routed_decode as qmoe

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal GPU"
)


def _make_qwen_moe_block(
    *,
    hidden: int = 2048,
    inter: int = 512,
    shared_inter: int = 512,
    num_experts: int = 16,
    top_k: int = 8,
    bits: int = 4,
    group_size: int = 64,
    dtype=mx.bfloat16,
):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwiGLU

    class _SwitchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = SwiGLU()
            w_gu = (mx.random.normal((num_experts, 2 * inter, hidden)) * 0.04).astype(dtype)
            w_dn = (mx.random.normal((num_experts, hidden, inter)) * 0.04).astype(dtype)
            wq_gu, s_gu, b_gu = mx.quantize(w_gu, group_size=group_size, bits=bits)
            wq_dn, s_dn, b_dn = mx.quantize(w_dn, group_size=group_size, bits=bits)
            self.gate_up_proj = QuantizedSwitchLinear(
                hidden, 2 * inter, num_experts, bias=False, group_size=group_size, bits=bits
            )
            self.gate_up_proj.weight = wq_gu
            self.gate_up_proj.scales = s_gu
            self.gate_up_proj.biases = b_gu
            self.down_proj = QuantizedSwitchLinear(
                inter, hidden, num_experts, bias=False, group_size=group_size, bits=bits
            )
            self.down_proj.weight = wq_dn
            self.down_proj.scales = s_dn
            self.down_proj.biases = b_dn

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.gate = nn.Linear(hidden, num_experts, bias=False)
            self.gate.weight = (mx.random.normal((num_experts, hidden)) * 0.04).astype(dtype)
            self.switch_mlp = _SwitchMLP()
            self.shared_expert = Qwen3_5MLP(hidden, shared_inter)
            self.shared_expert.gate_proj.weight = (
                mx.random.normal((shared_inter, hidden)) * 0.04
            ).astype(dtype)
            self.shared_expert.up_proj.weight = (
                mx.random.normal((shared_inter, hidden)) * 0.04
            ).astype(dtype)
            self.shared_expert.down_proj.weight = (
                mx.random.normal((hidden, shared_inter)) * 0.04
            ).astype(dtype)
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
            self.shared_expert_gate.weight = (mx.random.normal((1, hidden)) * 0.04).astype(dtype)
            nn.quantize(
                self.shared_expert,
                group_size=group_size,
                bits=bits,
                class_predicate=lambda _, m: isinstance(m, nn.Linear),
            )
            self.shared_expert_gate = nn.QuantizedLinear.from_linear(
                self.shared_expert_gate, group_size=group_size, bits=bits
            )

    block = _Block()
    block.eval()
    mx.eval(block.parameters())
    return block


@needs_metal
@pytest.mark.parametrize("rows", [2, 4, 8, 16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("top_k", [8, 10])
def test_qwen35_moe_routed_window_grouped_bit_exact(
    rows: int, bits: int, top_k: int
) -> None:
    """Zero-sync GPU expert-grouped verify MoE matches serial routed_decode bit-for-bit (0.0 ULP)."""
    mx.random.seed(1234 + rows * 31 + bits * 7 + top_k)
    block = _make_qwen_moe_block(
        hidden=2048,
        inter=512,
        shared_inter=512,
        num_experts=16,
        top_k=top_k,
        bits=bits,
        group_size=64,
    )
    plan = qmoe._build_plan(block)
    assert plan is not None and plan.fold
    x = (mx.random.normal((rows, 2048)) * 0.3).astype(mx.bfloat16)
    # Deliberately create heavy expert co-activation across tokens.
    logits = mx.random.normal((rows, 16))
    indices = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.uint32)
    scores = mx.softmax(mx.random.normal((rows, top_k)), axis=-1).astype(mx.bfloat16)
    mx.eval(x, indices, scores)

    ref_rows = [
        qmoe.routed_decode(plan, x[r : r + 1], indices[r : r + 1], scores[r : r + 1])
        for r in range(rows)
    ]
    ref = mx.concatenate(ref_rows, axis=0)
    got = qmoe.routed_window_grouped(plan, x, indices, scores)
    mx.eval(ref, got)
    assert mx.array_equal(got, ref).item()

    # Verify live_rows.window truncation preserves exact output on live prefix rows.
    if rows >= 4:
        live_count = mx.array([rows // 2], dtype=mx.uint32)
        with live_rows.window(live_count, rows):
            got_live = qmoe.routed_window_grouped(plan, x, indices, scores)
        mx.eval(got_live)
        assert mx.array_equal(got_live[: rows // 2], ref[: rows // 2]).item()


@needs_metal
def test_qwen4_8bit_ple_disk_and_resident_shard_gather_bit_exact(tmp_path: Path) -> None:
    """8-bit group_size=32 PLE disk gather (with dedup/prefetch) and 32-lane resident gather match bit-for-bit."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        DiskBackedShardedEmbedding,
        ShardedEmbedding,
    )

    dims, shard_rows, num_shards = 128, 16, 4
    mx.random.seed(404)
    full = (mx.random.normal((shard_rows * num_shards, dims)) * 0.5).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(full, group_size=32, bits=8, mode="affine")
    scale_factor = mx.array([0.75], dtype=mx.bfloat16)
    mx.eval(wq, sc, bi, scale_factor)
    ref_table = mx.dequantize(wq, sc, bi, group_size=32, bits=8, mode="affine").astype(
        mx.bfloat16
    ) * scale_factor

    # Build sharded checkpoint on disk for DiskBackedShardedEmbedding.
    weight_map = {}
    for s in range(num_shards):
        lo, hi = s * shard_rows, (s + 1) * shard_rows
        fname = f"ple_{s}.safetensors"
        prefix = f"table.shard_{s}"
        mx.save_safetensors(
            str(tmp_path / fname),
            {
                f"{prefix}.weight": wq[lo:hi],
                f"{prefix}.scales": sc[lo:hi],
                f"{prefix}.biases": bi[lo:hi],
            },
        )
        for field in ("weight", "scales", "biases"):
            weight_map[f"{prefix}.{field}"] = fname
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )

    # Indices with duplicates across shards (T=4 verify block, 4 heads).
    idx_np = np.array(
        [[0, 17, 33, 49], [1, 17, 33, 63], [0, 18, 34, 49], [15, 31, 47, 63]],
        dtype=np.int32,
    )
    idx_mx = mx.array(idx_np)
    expected = mx.take(ref_table, idx_mx.reshape(-1), axis=0).reshape(4, 4, dims)

    disk_emb = DiskBackedShardedEmbedding(
        tmp_path, "table", (shard_rows,) * num_shards, dims
    )
    disk_emb.weight_scale = scale_factor
    try:
        got_disk = disk_emb.gather_host(idx_np.reshape(-1).astype(np.int64), idx_np.shape)
        mx.eval(got_disk, expected)
        assert mx.array_equal(got_disk, expected).item()
        assert disk_emb.rows_read == 16
        assert disk_emb.unique_rows_read < 16

        disk_emb.prefetch_host(idx_np.reshape(-1).astype(np.int64), small=True)
        got_pref = disk_emb.gather_host(idx_np.reshape(-1).astype(np.int64), idx_np.shape)
        mx.eval(got_pref)
        assert disk_emb.last_prefetch_hit
        assert mx.array_equal(got_pref, expected).item()
    finally:
        disk_emb.close()

    # Resident 32-lane coalesced _windowed_lookup parity.
    res_emb = ShardedEmbedding((shard_rows,) * num_shards, dims)
    res_emb.weight_scale = scale_factor
    res_emb.shards = []
    for s in range(num_shards):
        lo, hi = s * shard_rows, (s + 1) * shard_rows
        qe = nn.QuantizedEmbedding(shard_rows, dims, group_size=32, bits=8, mode="affine")
        qe.weight, qe.scales, qe.biases = wq[lo:hi], sc[lo:hi], bi[lo:hi]
        res_emb.shards.append(qe)
    col_ranges = tuple((s * shard_rows, (s + 1) * shard_rows) for s in range(num_shards))
    got_res = res_emb(idx_mx, column_ranges=col_ranges)
    mx.eval(got_res)
    assert mx.array_equal(got_res, expected).item()
