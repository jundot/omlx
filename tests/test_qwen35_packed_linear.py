# SPDX-License-Identifier: Apache-2.0
"""Tests for the packed 4-bit projections' skinny (9..48 row) kernel."""

from __future__ import annotations

import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import qwen35_packed_linear as pl
from omlx.patches import qwen35_verify_qmm as vq
from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)

pytestmark = pytest.mark.skipif(not is_nax_available(), reason="needs an M5 (NAX) GPU")


def _linear(K: int, N: int, seed: int) -> nn.QuantizedLinear:
    layer = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=4)
    w = (mx.random.normal((N, K), key=mx.random.key(seed)) * 0.02).astype(mx.bfloat16)
    layer.weight, scales, biases = mx.quantize(w, group_size=64, bits=4)
    layer.scales = scales.astype(mx.bfloat16)
    layer.biases = biases.astype(mx.bfloat16)
    mx.eval(layer.parameters())
    return layer


def _rows(M: int, K: int, seed: int) -> mx.array:
    return (mx.random.normal((M, K), key=mx.random.key(seed)) * 0.1).astype(mx.bfloat16)


def _max_rel(y: mx.array, ref: mx.array) -> float:
    return (mx.abs(y.astype(mx.float32) - ref).max() / mx.abs(ref).max()).item()


# N = 384 splits K across 8 simdgroups on every M5 GPU, N = 25600 across 2.
@pytest.mark.parametrize("K,N", [(1024, 384), (512, 25600)])
def test_skinny_matches_reference_at_every_row_count(K, N):
    layer = _linear(K, N, seed=K + N)
    w, s, b = layer.weight, layer.scales, layer.biases
    packed = pl._pack([layer])[0]
    x = _rows(pl._SKINNY_MAX_ROWS, K, seed=4)
    truth = (
        x.astype(mx.float32)
        @ mx.dequantize(w, s, b, group_size=64, bits=4).astype(mx.float32).T
    )
    stock = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=64, bits=4)
    full = packed(x)
    assert full.shape == (pl._SKINNY_MAX_ROWS, N) and full.dtype == mx.bfloat16
    assert _max_rel(full, truth) <= 1.25 * _max_rel(stock, truth) + 1e-4
    # Rows keep their bits at every row count, across 16-row fragment edges.
    for M in (9, 16, 17, 33):
        assert mx.array_equal(packed(x[:M]), full[:M]).item(), M


def test_dispatch_keeps_small_and_wide_calls_off_the_skinny_kernel(monkeypatch):
    calls = []
    original = pl._skinny

    def spy(x2, *args):
        calls.append(int(x2.shape[0]))
        return original(x2, *args)

    monkeypatch.setattr(pl, "_skinny", spy)
    K, N = 512, 25600
    packed = pl._pack([_linear(K, N, seed=5)])[0]
    for M in (2, 8, 9, 48, 49):
        mx.eval(packed(_rows(M, K, seed=M)))
    assert calls == [9, 48]


def test_armed_verify_rows_take_the_skinny_kernel_and_keep_their_bits():
    K, N = 512, 25600
    packed = pl._pack([_linear(K, N, seed=6)])[0]
    x = _rows(9, K, seed=7)
    full = packed(x)
    vq.set_verify_qmm_armed(True)
    try:
        verify = {M: packed(x[:M]) for M in (1, 2, 5, 8)}
        mx.eval(full, *verify.values())
    finally:
        vq.set_verify_qmm_armed(False)
    for M in (2, 5, 8):
        assert mx.array_equal(verify[M], full[:M]).item(), M
    assert mx.array_equal(verify[1], packed(x[:1])).item()


def test_muse_packs_projections_and_keeps_the_draft_vocabulary_head():
    apply_mlx_vlm_muse_glimmer_compat_patch()
    muse = importlib.import_module("mlx_vlm.models.muse_glimmer")
    model = muse.LanguageModel(
        muse.TextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
        )
    )
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=4, group_size=64)
    layer = model.layers[0]
    head = model.lm_head
    gate = layer.self_attn.gate_proj
    ids = mx.arange(9)[None]
    x = _rows(2 * 513, 256, seed=42).reshape(2, 513, 256)
    logits = model(ids).logits
    hidden = layer.mlp(x)
    mx.eval(logits, hidden)

    assert pl.enabled(model)
    assert pl.pack_model(model) == 8
    assert model.lm_head is head
    assert isinstance(layer.self_attn.gate_proj, pl.PackedLinear)
    rows = layer.self_attn.gate_proj.quantized_rows(ids[0])
    assert mx.array_equal(rows[0], gate.weight[:9]).item()
    assert mx.array_equal(rows[1], gate.scales[:9]).item()
    assert mx.array_equal(rows[2], gate.biases[:9]).item()
    assert _max_rel(model(ids).logits, logits) < 0.03
    assert _max_rel(layer.mlp(x), hidden) < 0.03


def test_muse_packed_mlp_chunks_batched_and_partially_packed_calls(monkeypatch):
    apply_mlx_vlm_muse_glimmer_compat_patch()
    muse = importlib.import_module("mlx_vlm.models.muse_glimmer")
    model = muse.LanguageModel(
        muse.TextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
        )
    )
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=4, group_size=64)
    mlp = model.layers[0].mlp
    orig_gate = mlp.gate_proj

    x_batched = _rows(2 * 512, 256, seed=11).reshape(2, 512, 256)
    ref_batched = mlp(x_batched)
    x_partial = _rows(513, 256, seed=12).reshape(1, 513, 256)
    ref_partial = mlp(x_partial)
    mx.eval(ref_batched, ref_partial)

    assert pl.pack_model(model) == 8

    seen = []
    original = pl.packed_matmul

    def spy(x2, *args):
        seen.append(int(x2.shape[0]))
        return original(x2, *args)

    monkeypatch.setattr(pl, "packed_matmul", spy)
    out_batched = mlp(x_batched)
    mx.eval(out_batched)
    assert seen and max(seen) <= 512
    assert _max_rel(out_batched, ref_batched) < 0.03

    seen.clear()
    mlp.gate_proj = orig_gate
    out_partial = mlp(x_partial)
    mx.eval(out_partial)
    assert seen and max(seen) <= 512
    assert _max_rel(out_partial, ref_partial) < 0.03


def test_pack_drafter_packs_projections_and_drains_buffer_cache():
    class _Attn(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.q_proj = _linear(256, 256, seed=seed)
            self.k_proj = _linear(256, 128, seed=seed + 1)
            self.v_proj = _linear(256, 128, seed=seed + 2)
            self.o_proj = _linear(256, 256, seed=seed + 3)

    class _MLP(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.gate_proj = _linear(256, 512, seed=seed)
            self.up_proj = _linear(256, 512, seed=seed + 1)
            self.down_proj = _linear(512, 256, seed=seed + 2)

    class _Layer(nn.Module):
        def __init__(self, seed: int):
            super().__init__()
            self.self_attn = _Attn(seed)
            self.mlp = _MLP(seed + 10)

    class _Drafter(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Layer(20), _Layer(40)]
            self.fc = _linear(512, 256, seed=60)

    drafter = _Drafter()
    x = _rows(9, 256, seed=70)
    ctx = _rows(9, 512, seed=71)
    ref_fc = drafter.fc(ctx)
    ref_q = drafter.layers[0].self_attn.q_proj(x)
    mx.eval(ref_fc, ref_q)

    prev_limit = mx.set_cache_limit(1 << 30)
    try:
        mx.synchronize()
        mx.clear_cache()
        count = pl.pack_drafter(drafter)
        cached_after = mx.get_cache_memory()
    finally:
        mx.set_cache_limit(prev_limit)

    assert count == 15
    assert isinstance(drafter.fc, pl.PackedLinear)
    assert isinstance(drafter.layers[0].self_attn.q_proj, pl.PackedLinear)
    assert cached_after == 0
    assert _max_rel(drafter.fc(ctx), ref_fc) < 0.03
    assert _max_rel(drafter.layers[0].self_attn.q_proj(x), ref_q) < 0.03
