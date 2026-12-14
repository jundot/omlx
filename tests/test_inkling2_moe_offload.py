# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 MoE expert offload."""

from __future__ import annotations

import json

import mlx.core as mx
import pytest

from omlx.patches import moe_expert_offload as offload_mod
from omlx.patches.inkling2 import model as inkling2
from omlx.patches.inkling2.moe_offload import (
    OffloadedInkling2Experts,
    apply_inkling2_moe_expert_offload,
)
from omlx.patches.moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    releasable_moe_offload_bytes,
    release_moe_offload_slots,
    restore_moe_offload_slots,
)

E, H, INTER, K = 16, 64, 32, 4


def _make_experts(seed: int = 0, n_experts: int = E):
    mx.random.seed(seed)
    args = inkling2.TextArgs(
        hidden_size=H,
        intermediate_size=INTER,
        n_routed_experts=n_experts,
        num_experts_per_tok=K,
    )
    spec = {"mode": "affine", "bits": 4, "group_size": 32}
    mod = inkling2.Inkling2Experts(args, spec, spec)
    for proj, out_dims, in_dims in ((mod.w13, 2 * INTER, H), (mod.w2, H, INTER)):
        w = (mx.random.normal((n_experts, out_dims, in_dims)) * 0.05).astype(
            mx.bfloat16
        )
        q, s, b = mx.quantize(w, group_size=32, bits=4)
        proj.weight, proj.scales, proj.biases = q, s, b
    mx.eval(mod.parameters())
    return mod


def _copy_experts(ref: inkling2.Inkling2Experts) -> inkling2.Inkling2Experts:
    twin = _make_experts(seed=99)
    for proj in ("w13", "w2"):
        for field in ("weight", "scales", "biases"):
            setattr(twin[proj], field, mx.array(ref[proj][field]))
    mx.eval(twin.parameters())
    return twin


def _write_checkpoint(tmp_path, experts_list, loop_config=None):
    tensors = {}
    for idx, mod in enumerate(experts_list):
        prefix = f"model.layers.{idx}.mlp.experts"
        for proj in ("w13", "w2"):
            for field in ("weight", "scales", "biases"):
                tensors[f"{prefix}.{proj}.{field}"] = mod[proj][field]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    cfg = {
        "model_type": "inkling2_loop",
        "num_experts_per_tok": K,
    }
    if loop_config is not None:
        cfg["loop_config"] = loop_config
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_slot_cache_release_and_restore_preserves_hot_experts(tmp_path):
    ref = _make_experts()
    _write_checkpoint(tmp_path, [ref])
    store = CheckpointExpertStore(tmp_path)
    view = _GLUStoreView(store, "model.layers.0.mlp.experts")
    wrapped = OffloadedInkling2Experts(_copy_experts(ref), 8, view, floor=4)
    cache = wrapped.cache

    cache.ensure_ids([0, 1, 2, 3, 4, 5, 6, 7])
    for _ in range(4):
        cache.ensure_ids([6, 7])
    assert releasable_moe_offload_bytes([cache]) == 4 * cache.expert_bytes

    freed = release_moe_offload_slots([cache])
    assert freed == 4 * cache.expert_bytes
    assert cache.capacity == 4
    assert 6 in cache.slot_of and 7 in cache.slot_of

    restore_moe_offload_slots([cache])
    assert cache.capacity == 8
    assert 6 in cache.slot_of and 7 in cache.slot_of


def test_slot_cache_read_ahead_consumes_pending(tmp_path):
    ref = _make_experts()
    _write_checkpoint(tmp_path, [ref])
    store = CheckpointExpertStore(tmp_path)
    view = _GLUStoreView(store, "model.layers.0.mlp.experts")
    wrapped = OffloadedInkling2Experts(_copy_experts(ref), 8, view, floor=4)
    cache = wrapped.cache

    pending = cache.read_ahead([0, 1, 2, 3], limit=4)
    assert set(pending) == {0, 1, 2, 3}
    cache.ensure_ids([0, 1, 2, 3], pending=pending)
    assert cache.misses == 4
    assert all(e in cache.slot_of for e in (0, 1, 2, 3))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("sorted_rows", [False, True])
def test_overlapped_decode_bit_exact_with_stock(tmp_path, monkeypatch, sorted_rows):
    ref = _make_experts()
    _write_checkpoint(tmp_path, [ref])
    store = CheckpointExpertStore(tmp_path)
    view = _GLUStoreView(store, "model.layers.0.mlp.experts")
    wrapped = OffloadedInkling2Experts(_copy_experts(ref), 8, view, floor=4)

    monkeypatch.setattr(offload_mod, "_OVERLAP_GRACE_S", 0.0)
    wrapped.cache.ensure_ids([0, 1])

    mx.random.seed(7)
    x = mx.random.normal((1, H)).astype(mx.bfloat16)
    inds = mx.array([[0, 1, 8, 9]], dtype=mx.uint32)
    weights = mx.full((1, K), 0.25, dtype=mx.float32)

    ref_z, ref_w = ref.unreduced(x, inds, weights)
    got = wrapped.unreduced(x, inds, weights, sorted_rows=sorted_rows)
    if sorted_rows:
        got_z, got_w, rows = got
        assert rows is None
    else:
        got_z, got_w = got
    mx.eval(ref_z, ref_w, got_z, got_w)
    assert bool(mx.array_equal(ref_z, got_z))
    assert bool(mx.array_equal(ref_w, got_w))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("sorted_rows", [False, True])
def test_over_capacity_prefill_matches_stock(tmp_path, sorted_rows):
    ref = _make_experts()
    _write_checkpoint(tmp_path, [ref])
    store = CheckpointExpertStore(tmp_path)
    view = _GLUStoreView(store, "model.layers.0.mlp.experts")
    wrapped = OffloadedInkling2Experts(_copy_experts(ref), 6, view, floor=4)

    mx.random.seed(11)
    x = mx.random.normal((20, H)).astype(mx.bfloat16)
    inds = mx.random.randint(0, E, (20, K)).astype(mx.uint32)
    weights = mx.full((20, K), 0.25, dtype=mx.float32)

    ref_z, ref_w = ref.unreduced(x, inds, weights)
    got = wrapped.unreduced(x, inds, weights, sorted_rows=sorted_rows)
    if sorted_rows:
        got_z, got_w, rows = got
        assert rows is None
    else:
        got_z, got_w = got
    mx.eval(ref_z, ref_w, got_z, got_w)
    assert float(mx.abs(ref_z - got_z).max()) < 2e-2
    assert bool(mx.array_equal(ref_w, got_w))


def test_asymmetric_looped_core_residency_and_acyclic_tree(tmp_path):
    n_experts = 32
    loop_cfg = {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16}
    args = inkling2.TextArgs(
        hidden_size=H,
        intermediate_size=INTER,
        num_hidden_layers=24,
        n_routed_experts=n_experts,
        num_experts_per_tok=K,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        loop_config=loop_cfg,
    )
    spec = {"mode": "affine", "bits": 4, "group_size": 32}
    model = inkling2.Inkling2TextModel(args, quant=spec)
    experts_list = []
    for layer in model.layers:
        exp = _make_experts(seed=layer.layer_idx, n_experts=n_experts)
        layer.mlp.experts = exp
        experts_list.append(exp)
    _write_checkpoint(tmp_path, experts_list, loop_config=loop_cfg)

    n = apply_inkling2_moe_expert_offload(model, tmp_path, resident_fraction=0.5)
    assert n == 24
    # Module tree traversal must remain acyclic and wrapped experts hold no params.
    assert len(list(model.modules())) > 0
    for layer in model.layers:
        assert not layer.mlp.experts.parameters()

    core_caps = {
        layer.mlp.experts.cache.capacity
        for layer in model.layers
        if 6 <= layer.layer_idx < 18
    }
    outer_caps = {
        layer.mlp.experts.cache.capacity
        for layer in model.layers
        if not (6 <= layer.layer_idx < 18)
    }
    assert len(core_caps) == 1 and len(outer_caps) == 1
    core_cap = next(iter(core_caps))
    outer_cap = next(iter(outer_caps))
    assert core_cap > outer_cap
    assert 12 * core_cap + 12 * outer_cap == 24 * 16
