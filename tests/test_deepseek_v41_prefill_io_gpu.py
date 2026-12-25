# SPDX-License-Identifier: MIT
"""GPU 0.0-ULP parity suite for DeepSeek-V4.1 prefill, short-suffix fast path,
fused hc_post_pre_norm, Indexer GPU selection, Engram upfront prefetch, and MoE offload.

Run on Apple Silicon GPU:
  pytest tests/test_deepseek_v41_prefill_io_gpu.py
"""

from __future__ import annotations

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_deepseek_v41 import write_checkpoint
from test_deepseek_v41_fused_decode import build as build_quantized

from omlx.patches.deepseek_v4 import moe_offload as dsv4_offload
from omlx.patches.deepseek_v4.switch_layers import SwitchGLU
from omlx.patches.deepseek_v41 import loading
from omlx.patches.deepseek_v41.convert import convert
from omlx.patches.deepseek_v41.hyper_connection import (
    fused_hc_post,
    fused_hc_post_pre_norm,
    fused_hc_pre_norm,
)
from omlx.patches.deepseek_v41.kernels import index_select, packed_index_scores
from omlx.patches.deepseek_v41.language import hc_post_pre_norm
from omlx.patches.deepseek_v41.quantization import pack_activation, quantize_activation


def _assert_bit_equal(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert bool(mx.array_equal(a, b).item())


# ---- 1. Fused hc_post_pre_norm 0.0-ULP bit-exact parity --------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("dim", [1024, 5120])
def test_fused_hc_post_pre_norm_bit_exact(dtype, dim):
    rng = np.random.default_rng(1401 + dim)
    b, length = 1, 37
    eps = 1e-6
    x = mx.array(rng.normal(size=(b, length, dim)).astype(np.float32)).astype(dtype)
    res = mx.array(rng.normal(size=(b, length, 4, dim)).astype(np.float32)).astype(dtype)
    post = mx.array(rng.uniform(0.1, 2.0, size=(b, length, 4)).astype(np.float32))
    comb = mx.array(rng.uniform(0.0, 1.0, size=(b, length, 4, 4)).astype(np.float32))
    pre = mx.array(rng.uniform(0.1, 1.0, size=(b, length, 4)).astype(np.float32))
    weight = mx.array(rng.normal(size=(dim,)).astype(np.float32)).astype(dtype)

    h_ref = fused_hc_post(x, res, post, comb)
    y_ref = fused_hc_pre_norm(h_ref, pre, weight, eps)
    h_got, y_got = fused_hc_post_pre_norm(x, res, post, comb, pre, weight, eps)
    mx.eval(h_ref, y_ref, h_got, y_got)

    _assert_bit_equal(h_got, h_ref)
    _assert_bit_equal(y_got, y_ref)

    # Wrapper helper must match bit-for-bit as well.
    h_w, y_w = hc_post_pre_norm(x, res, post, comb, pre, weight, eps)
    mx.eval(h_w, y_w)
    _assert_bit_equal(h_w, h_ref)
    _assert_bit_equal(y_w, y_ref)


# ---- 2. Short-suffix prefill (T=2..16) 0.0-ULP parity vs 1-token decode ----


@pytest.mark.parametrize("prefix_len,suffix_len", [(0, 6), (5, 7), (20, 12)])
def test_short_suffix_prefill_bit_exact_with_single_token_decode(prefix_len, suffix_len):
    """Short-suffix prefill (T=2..16) through decode_block_verify must match
    sequential 1-token decode bit-for-bit, both while the window is filling
    (old_len < window_size) and once full (old_len == window_size)."""
    model = build_quantized(seed=1410 + prefix_len + suffix_len)
    c = model._config
    rng = np.random.default_rng(1420 + prefix_len)
    total = prefix_len + suffix_len
    tokens = rng.integers(0, c.vocab_size, size=(1, total), dtype=np.int32)

    cache_seq = model.make_cache()
    cache_short = model.make_cache()

    if prefix_len > 0:
        pref = mx.array(tokens[:, :prefix_len])
        mx.eval(model(pref, cache=cache_seq))
        mx.eval(model(pref, cache=cache_short))

    # Reference: sequential 1-token decode over the suffix
    seq_logits = []
    for t in range(prefix_len, total):
        out = model(mx.array(tokens[:, t : t + 1]), cache=cache_seq)
        mx.eval(out)
        seq_logits.append(out)
    expected = mx.concatenate(seq_logits, axis=1)

    # Candidate: short-suffix prefill in one fused call
    actual = model(mx.array(tokens[:, prefix_len:total]), cache=cache_short)
    mx.eval(actual)
    _assert_bit_equal(actual, expected)

    # Next single-token decode must also stay bit-exact (cache state parity).
    nxt = mx.array([[int(tokens[0, -1])]], dtype=mx.int32)
    next_ref = model(nxt, cache=cache_seq)
    next_got = model(nxt, cache=cache_short)
    mx.eval(next_ref, next_got)
    _assert_bit_equal(next_got, next_ref)


def test_batched_short_suffix_prefill_matches_per_request_decode():
    """Batched short-suffix prefill (B=2, T=4 -> 8 rows) shares weight reads across
    requests and matches each request's single-request fused short-suffix output."""
    model = build_quantized(seed=1430)
    c = model._config
    rng = np.random.default_rng(1431)
    pref0 = mx.array(rng.integers(0, c.vocab_size, size=(1, 18), dtype=np.int32))
    pref1 = mx.array(rng.integers(0, c.vocab_size, size=(1, 22), dtype=np.int32))
    suf0 = mx.array(rng.integers(0, c.vocab_size, size=(1, 4), dtype=np.int32))
    suf1 = mx.array(rng.integers(0, c.vocab_size, size=(1, 4), dtype=np.int32))

    c0_ref, c1_ref = model.make_cache(), model.make_cache()
    mx.eval(model(pref0, cache=c0_ref), model(pref1, cache=c1_ref))
    c0_b, c1_b = model.make_cache(), model.make_cache()
    mx.eval(model(pref0, cache=c0_b), model(pref1, cache=c1_b))

    ref0 = model(suf0, cache=c0_ref)
    ref1 = model(suf1, cache=c1_ref)
    mx.eval(ref0, ref1)

    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    merged = [DeepseekV41Cache.merge([a, b]) for a, b in zip(c0_b, c1_b)]
    got = model(mx.concatenate([suf0, suf1], axis=0), cache=merged)
    mx.eval(got)
    np.testing.assert_allclose(
        np.asarray(got[0:1].astype(mx.float32)),
        np.asarray(ref0.astype(mx.float32)),
        atol=2e-2,
        rtol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(got[1:2].astype(mx.float32)),
        np.asarray(ref1.astype(mx.float32)),
        atol=2e-2,
        rtol=1e-2,
    )


# ---- 3. Prefill Indexer.select GPU index_select parity ---------------------


@pytest.mark.parametrize("length", [16, 64, 192])
def test_prefill_indexer_select_gpu_matches_argsort_reference(length):
    rng = np.random.default_rng(1440 + length)
    n_keys, n_cand, topk = 2048, 512, 128
    q = quantize_activation(
        mx.array(rng.normal(size=(1, length, 16, 64)).astype(np.float32)).astype(mx.bfloat16),
        bits=4,
    )
    keys = pack_activation(
        mx.array(rng.normal(size=(1, n_keys, 64)).astype(np.float32)).astype(mx.bfloat16),
        bits=4,
    )
    weights = mx.array(rng.normal(size=(1, length, 16)).astype(np.float32))
    # Ascending candidate IDs with leading -1 padding on some rows
    cand_np = np.full((1, length, n_cand), -1, dtype=np.int32)
    for row in range(length):
        valid_n = n_cand - (row % 37)
        chosen = np.sort(rng.choice(n_keys, size=valid_n, replace=False)).astype(np.int32)
        cand_np[0, row, n_cand - valid_n :] = chosen
    candidates = mx.array(cand_np)

    scores = packed_index_scores(q, keys, weights, n_keys - length, 1, candidates)
    order = mx.argsort(-scores, axis=-1)[..., :topk].astype(mx.int32)
    valid = mx.take_along_axis(scores, order, axis=-1) > -float("inf")
    expected = mx.sort(mx.where(valid, mx.take_along_axis(candidates, order, -1), -1), axis=-1)
    actual = index_select(scores, topk, candidates)
    mx.eval(expected, actual)
    _assert_bit_equal(actual, expected)


# ---- 4. Engram upfront multi-table prefetch end-to-end ---------------------


def test_engram_upfront_prefetch_matches_resident_for_prefill_and_short_suffix(tmp_path):
    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        engram_layer_ids=(1, 3),
        engram_num_embeddings=(72, 204),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    target = tmp_path / "converted"
    convert(source, target)
    resident, _ = loading.load(target, engram_ssd_offload=False)
    disk, _ = loading.load(target, engram_ssd_offload=True)
    try:
        c_res, c_disk = resident.language_model.make_cache(), disk.language_model.make_cache()
        for chunk in (
            list(range(3, 27)),       # 24-token prefill
            [4, 5, 6, 4, 5, 6, 7, 8, 9, 10, 11, 12],  # 12-token short suffix with duplicates
            [13],
        ):
            inp = mx.array([chunk], dtype=mx.int32)
            out_r = resident(inp, cache=c_res)
            out_d = disk(inp, cache=c_disk)
            mx.eval(out_r, out_d)
            _assert_bit_equal(out_d, out_r)
    finally:
        resident.close()
        disk.close()


# ---- 5. DeepSeek-V4 OffloadedSwitchGLU resident-first + read-ahead ---------


def test_dsv4_offloaded_switch_glu_resident_first_preserves_hits_and_accuracy(tmp_path):
    mx.random.seed(1450)
    e, d, inter, k = 32, 64, 32, 6
    glu = SwitchGLU(d, inter, e)
    for lin in glu.values():
        if isinstance(lin, nn.Module) and "weight" in lin:
            lin.weight = lin.weight.astype(mx.bfloat16)
    nn.quantize(glu, group_size=32, bits=4)
    mx.eval(glu.parameters())

    prefix = "model.layers.0.ffn.switch_mlp"
    tensors = {
        f"{prefix}.{proj}.{field}": getattr(glu, proj)[field]
        for proj in ("gate_proj", "up_proj", "down_proj")
        for field in ("weight", "scales", "biases")
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4", "num_experts_per_tok": k})
    )

    twin = SwitchGLU(d, inter, e)
    for lin in twin.values():
        if isinstance(lin, nn.Module) and "weight" in lin:
            lin.weight = lin.weight.astype(mx.bfloat16)
    nn.quantize(twin, group_size=32, bits=4)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for field in ("weight", "scales", "biases"):
            setattr(twin[proj], field, mx.array(glu[proj][field]))
    mx.eval(twin.parameters())

    layer = nn.Module()
    layer.ffn = nn.Module()
    layer.ffn.switch_mlp = twin
    inner = nn.Module()
    inner.layers = [layer]
    model = nn.Module()
    model.model = inner

    assert dsv4_offload.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.25) == 1
    wrapped = model.model.layers[0].ffn.switch_mlp

    # Warm slots with 8 experts, then run over-capacity prefill covering all 32 experts:
    # resident-first ordering must record hits (not evict them before reaching them).
    x_warm = mx.random.normal((1, 2, d)).astype(mx.bfloat16)
    i_warm = mx.array([[[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]], dtype=mx.int32)
    mx.eval(wrapped(x_warm, i_warm))
    hits_before = wrapped.cache.hits

    x = mx.random.normal((1, 48, d)).astype(mx.bfloat16)
    idx = mx.random.randint(0, e, (1, 48, k))
    scores = mx.random.uniform(shape=idx.shape)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    ref = glu(x, idx, scores=scores, weighted_sum=True)
    got = wrapped(x, idx, scores=scores, weighted_sum=True)
    mx.eval(ref, got)
    assert float(mx.abs(ref - got).max().item()) < 2e-2
    assert wrapped.cache.hits > hits_before


def test_dsv41_offloaded_expert_routed_resident_first_bit_exact(tmp_path):
    """OffloadedExpert._routed with resident-first token split + capacity-packed
    read-ahead must be 0.0-ULP bit-exact vs fully resident Expert across NB=2..12."""
    source, _ = write_checkpoint(tmp_path, vision=False)
    target = tmp_path / "converted"
    convert(source, target)
    full, _ = loading.load(target)
    off, _ = loading.load(target, moe_expert_offload_resident_fraction=0.5)
    try:
        c_full = full.language_model.make_cache()
        c_off = off.language_model.make_cache()
        for seq in ([3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]):
            inp = mx.array([seq], dtype=mx.int32)
            out_f = full(inp, cache=c_full)
            out_o = off(inp, cache=c_off)
            mx.eval(out_f, out_o)
            _assert_bit_equal(out_o, out_f)
    finally:
        full.close()
        off.close()
