# SPDX-License-Identifier: Apache-2.0
"""A prefill chunk that passes tails keeps the Gated DeltaNet state at each."""

import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import qwen35_gdn_tail_capture as tail_capture

lang = pytest.importorskip("mlx_vlm.models.qwen3_5.language")
qconfig = pytest.importorskip("mlx_vlm.models.qwen3_5.config")
vcache = pytest.importorskip("mlx_vlm.models.cache")


def layer_cfg():
    return types.SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )


def _bf16(module):
    module.update(
        nn.utils.tree_map(
            lambda p: p.astype(mx.bfloat16) if p.ndim > 1 else p, module.parameters()
        )
    )
    mx.eval(module.parameters())
    return module


@pytest.fixture(scope="module")
def layer():
    assert tail_capture.apply_qwen35_gdn_tail_capture_patch()
    mx.random.seed(0)
    return _bf16(lang.Qwen3_5GatedDeltaNet(layer_cfg()))


@pytest.fixture(scope="module")
def tiny():
    assert tail_capture.apply_qwen35_gdn_tail_capture_patch()
    mx.random.seed(1)
    args = qconfig.TextConfig(
        model_type="qwen3_5",
        hidden_size=128,
        intermediate_size=256,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_hidden_layers=4,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=300,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        head_dim=64,
    )
    return _bf16(lang.LanguageModel(args))


def _cache(gdn, history):
    cache = vcache.ArraysCache(size=2)
    if history is not None:
        gdn(history, cache=cache)
    return cache


def _run(model, ids, start, end, cache):
    positions = mx.broadcast_to(mx.arange(start, end)[None, None], (3, 1, end - start))
    model(ids[:, start:end], cache=cache, position_ids=positions)


def _close(a, b, atol):
    return mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item() <= atol


@pytest.mark.parametrize(
    "prefix,length,offsets",
    [
        (0, 32, [26]),
        (100, 33, [26]),
        (500, 40, [1]),
        (500, 40, [39]),
        (100, 40, [9, 33]),
    ],
)
def test_capture_matches_the_stock_forward(layer, prefix, length, offsets):
    history = mx.random.normal((1, prefix, 256)).astype(mx.bfloat16) if prefix else None
    x = mx.random.normal((1, length, 256)).astype(mx.bfloat16)

    stock = _cache(layer, history)
    out_stock = layer(x, cache=stock)

    captured = _cache(layer, history)
    captured._omlx_capture_at = offsets
    out = layer(x, cache=captured)
    kept = captured._omlx_captured
    mx.eval(out, out_stock, kept)

    # The whole chunk's output and final state are the stock forward's.
    assert _close(out, out_stock, 4e-3)
    assert mx.array_equal(captured[0], stock[0]).item()
    assert _close(captured[1], stock[1], 1e-3)
    # The state at each offset is what a chunk ending there leaves.
    assert len(kept) == len(offsets)
    for offset, (conv_at, state_at) in zip(offsets, kept):
        head = _cache(layer, history)
        layer(x[:, :offset], cache=head)
        assert _close(conv_at, head[0], 4e-3)
        assert _close(state_at, head[1], 1e-3)
    # The request is one-shot.
    assert "_omlx_capture_at" not in captured.__dict__


def test_offsets_outside_the_chunk_run_the_stock_forward(layer):
    x = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
    cache = _cache(layer, None)
    cache._omlx_capture_at = [8]
    layer(x, cache=cache)
    assert "_omlx_captured" not in cache.__dict__
    assert "_omlx_capture_at" not in cache.__dict__


def test_language_model_tail_capture_is_the_state_a_stop_there_leaves(tiny):
    ids = mx.random.randint(0, 300, (1, 70))
    offsets = [9, 33]
    captured = tiny.make_cache()
    _run(tiny, ids, 0, 20, captured)
    assert tiny.can_capture_tail(captured)
    tiny.arm_tail_capture(captured, offsets)
    _run(tiny, ids, 20, 66, captured)
    tails = tiny.take_tail_capture(captured)
    assert len(tails) == len(offsets)
    for offset, tail in zip(offsets, tails):
        stopped = tiny.make_cache()
        _run(tiny, ids, 0, 20, stopped)
        _run(tiny, ids, 20, 20 + offset, stopped)
        for got, want, live in zip(tail, stopped, captured):
            if isinstance(want, vcache.KVCache):
                assert got is live
                continue
            assert got is not live
            assert _close(got[0], want[0], 4e-3)
            assert _close(got[1], want[1], 1e-3)
    assert not any("_omlx_captured" in c.__dict__ for c in captured)


def test_language_model_keeps_the_stop_for_other_recurrent_layers(tiny):
    cache = tiny.make_cache()
    assert not tiny.can_capture_tail(cache[:-1])
    linear = next(layer for layer in tiny.layers if layer.is_linear)
    gdn = linear.linear_attn
    linear.linear_attn = nn.Linear(4, 4)
    try:
        assert not tiny.can_capture_tail(cache)
    finally:
        linear.linear_attn = gdn
