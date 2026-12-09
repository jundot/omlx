# SPDX-License-Identifier: Apache-2.0
"""Row-exact Lightning MTP verify rows through Qwen4 attention.

Every verify row must get the bits of the serial one-row decode step at its
position and leave the cache exactly as the serial steps would. Past the QSA
block budget (rank-three positions, below the gathered crossover) a serial
step attends through ``_masked_decode``: one-row block scores, the one-launch
selection kernel and the selected-keys SDPA. Below the budget it runs MLX's
vector SDPA over its whole prefix, on a kernel plan that depends on its key
count. Real attention shapes (2560 hidden, 24/2 heads of 256, a 4x128
indexer, 2048-token budget), synthetic 6-bit weights.
"""

from __future__ import annotations

import dataclasses
import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")

from omlx.patches import qwen35_verify_qmm  # noqa: E402
from omlx.patches.mlx_vlm_mtp import qwen35_verify_linear  # noqa: E402
from omlx.patches.qwen35_verify_sdpa_split import (  # noqa: E402
    apply_qwen35_verify_sdpa_split_patch,
)

qwen35_verify_qmm.apply_verify_qmm_patch()
qwen35_verify_linear.apply()
apply_qwen35_verify_sdpa_split_patch()
q35_language = importlib.import_module("mlx_vlm.models.qwen3_5.language")
q35_verifier = importlib.import_module("mlx_vlm.models.qwen3_5.speculative_verifier")


def _float_cache_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    """mlx-vlm's SDPA helper without external test wrapper contamination."""
    if hasattr(cache, "bits"):
        import mlx_vlm.models.base as mlx_vlm_base

        return mlx_vlm_base.quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=cache.group_size,
            bits=cache.bits,
        )
    return mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=scale, mask=mask, sinks=sinks
    )


@pytest.fixture(autouse=True, scope="module")
def _stock_sdpa_helper():
    # Other suites install SDPA wrappers around fakes into these module
    # globals and leave them behind; pin the stock float-cache behavior.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(q35_language, "scaled_dot_product_attention", _float_cache_sdpa)
        patch.setattr(
            q35_verifier,
            "scaled_dot_product_attention",
            _float_cache_sdpa,
            raising=False,
        )
        yield


def _text_config():
    return qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=2560,
        num_hidden_layers=4,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=262144,
        hc_count=2,
        hc_lowrank=8,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        ple_layer_ids=[],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "type": "default",
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
        },
    )


_CONFIG = _text_config()


def _attention(seed: int):
    mx.random.seed(seed)
    attn = language.Qwen4ExpAttention(_CONFIG)
    for _, module in attn.named_modules():
        if isinstance(module, nn.Linear):
            fan_in = module.weight.shape[1]
            module.weight = (mx.random.normal(module.weight.shape) * fan_in**-0.5).astype(
                mx.bfloat16
            )
    for norm in (attn.q_norm, attn.k_norm, attn.indexer.q_layernorm, attn.indexer.k_layernorm):
        norm.weight = mx.random.normal(norm.weight.shape) * 0.1
    nn.quantize(attn, group_size=64, bits=6, class_predicate=lambda _, m: isinstance(m, nn.Linear))
    for _, module in attn.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            module.scales = module.scales.astype(mx.bfloat16)
            module.biases = module.biases.astype(mx.bfloat16)
    mx.eval(attn.parameters())
    return attn


def _positions(start: int, length: int) -> mx.array:
    """The served rank-three text positions below the gathered crossover."""
    seq = mx.arange(start, start + length, dtype=mx.int32)[None]
    return mx.broadcast_to(seq[None], (3, 1, length))


def _prefill(attn, tokens: int, seed: int, chunk: int = 4096):
    cache = language.QSAKVCache()
    mx.random.seed(seed)
    done = 0
    while done < tokens:
        size = min(chunk, tokens - done)
        x = mx.random.normal((1, size, _CONFIG.hidden_size)).astype(mx.bfloat16)
        attn(x, mask="causal", cache=cache, position_ids=_positions(done, size))
        mx.eval([a for a in cache.state if a is not None])
        done += size
    return cache


def _copy_cache(cache):
    """``cache`` with its own array objects (cache writes update arrays in place)."""
    copy = language.QSAKVCache.__new__(language.QSAKVCache)
    copy.__dict__.update(
        (name, mx.array(value) if isinstance(value, mx.array) else value)
        for name, value in vars(cache).items()
    )
    return copy


@pytest.fixture(scope="module")
def shared_prefill(_stock_sdpa_helper):
    """``(attn, cache)`` for a context: one prefill per context, a copy per case.

    Trimming a verify window restores the offsets, not the position rank or
    buffer capacities, so every case starts from a copy of the prefill.
    """
    attn = _attention(seed=3)
    prefills = {}

    def prefilled(context):
        if context not in prefills:
            prefills[context] = _prefill(attn, context, seed=4)
        return attn, _copy_cache(prefills[context])

    return prefilled


def _verify(attn, cache, x, *, text_positions=False):
    qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=True)
    try:
        out = attn(
            x,
            mask="causal",
            cache=cache,
            position_ids=(
                None if text_positions else _positions(cache.offset, x.shape[1])
            ),
            target_verify=True,
        )
        mx.eval(out)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
    return out


def _serial(attn, cache, x, *, text_positions=False):
    rows = []
    for row in range(x.shape[1]):
        out = attn(
            x[:, row : row + 1],
            mask=None,
            cache=cache,
            position_ids=None if text_positions else _positions(cache.offset, 1),
        )
        mx.eval(out)
        rows.append(out)
    return mx.concatenate(rows, axis=1)


def _state(cache):
    arrays = [
        cache.keys[..., : cache.offset, :],
        cache.values[..., : cache.offset, :],
        cache.index_keys,
        cache.index_position_ids,
    ]
    copies = [mx.array(a) for a in arrays]
    mx.eval(copies)
    return copies


def _record_selection(monkeypatch):
    """Every one-row selection (FP32 head scores, key count, token mask)."""
    calls = []
    original = language.Qwen4ExpQSAIndexer.aligned_row_mask

    def recording(self, scores, key_len):
        mask = original(self, scores, key_len)
        mx.eval(scores, mask)
        calls.append((mx.array(scores), key_len, mx.array(mask)))
        return mask

    monkeypatch.setattr(language.Qwen4ExpQSAIndexer, "aligned_row_mask", recording)
    return calls


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a, b).item()


@pytest.mark.parametrize(
    "context,rows",
    [(2060, 2), (2060, 3), (2060, 16), (16382, 2), (16382, 3), (16382, 8)],
)
def test_masked_verify_rows_equal_serial_decode_steps(
    shared_prefill, monkeypatch, context, rows
):
    attn, cache = shared_prefill(context)
    selections = _record_selection(monkeypatch)
    mx.random.seed(11 + rows)
    x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _verify(attn, cache, x)
    verified_state = _state(cache)
    verified_selections = selections[:]
    selections.clear()
    cache.trim(rows)

    serial = _serial(attn, cache, x)
    serial_state = _state(cache)

    assert _bit_equal(verified, serial)
    for got, want in zip(verified_state, serial_state):
        assert _bit_equal(got, want)
    assert len(verified_selections) == len(selections) == rows
    for (scores, keys, mask), (want_scores, want_keys, want_mask) in zip(
        verified_selections, selections
    ):
        assert keys == want_keys
        assert _bit_equal(scores, want_scores)
        assert _bit_equal(mask, want_mask)


def test_masked_verify_rollback_then_decode_matches_serial():
    """Accept one draft of a four-row window, roll the rest back, decode on."""
    attn = _attention(seed=5)
    # Past the block budget and two tokens into a block: the accepted rows
    # complete it and the rollback lands on its boundary.
    reference = _prefill(attn, 2062, seed=6)
    cache = _prefill(attn, 2062, seed=6)
    mx.random.seed(21)
    window = (mx.random.normal((1, 4, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)
    follow = (mx.random.normal((1, 3, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _verify(attn, cache, window)
    cache.trim(2)  # rows 2 and 3 rejected
    resumed = _serial(attn, cache, follow)

    expected = _serial(attn, reference, window[:, :2])
    expected_resumed = _serial(attn, reference, follow)
    assert _bit_equal(verified[:, :2], expected)
    assert _bit_equal(resumed, expected_resumed)
    for got, want in zip(_state(cache), _state(reference)):
        assert _bit_equal(got, want)


# Below the block budget: 700 keys stays on MLX's one-pass vector kernel;
# windows at 1020/1022 put rows on both sides of its two-pass switch at 1024
# keys, which a shared multi-row call would hide.
@pytest.mark.parametrize(
    "context,rows",
    [(700, 3), (700, 8), (1020, 4), (1020, 16), (1022, 2), (1022, 3)],
)
def test_dense_verify_rows_equal_serial_decode_steps(shared_prefill, context, rows):
    attn, cache = shared_prefill(context)
    mx.random.seed(31 + rows)
    x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)
    verified = _verify(attn, cache, x)
    verified_state = _state(cache)
    cache.trim(rows)
    serial = _serial(attn, cache, x)
    serial_state = _state(cache)
    assert _bit_equal(verified, serial)
    for got, want in zip(verified_state, serial_state):
        assert _bit_equal(got, want)


# Production fast path (no monkeypatch on aligned_row_mask): exercises fused
# score+select or batched 4-D scores + multi-row radix-select + multi-row
# masked SDPA across block boundaries (2062) and partition boundaries
# (8190 on 's', 16382 on 'd').
@pytest.mark.parametrize(
    "context,rows",
    [(2062, 3), (2062, 4), (2062, 8), (8190, 4), (16382, 4)],
)
def test_masked_verify_fast_multi_row_matches_serial(shared_prefill, context, rows):
    attn, cache = shared_prefill(context)
    mx.random.seed(41 + rows)
    x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _verify(attn, cache, x)
    verified_state = _state(cache)
    cache.trim(rows)

    serial = _serial(attn, cache, x)
    serial_state = _state(cache)

    assert _bit_equal(verified, serial)
    for got, want in zip(verified_state, serial_state):
        assert _bit_equal(got, want)


def test_dense_masked_verify_rejects_unaligned_fused_projections():
    def dense_attn(cfg, dtype=mx.bfloat16):
        attn = language.Qwen4ExpAttention(cfg)
        attn.set_dtype(dtype)
        mx.eval(attn.parameters())
        return attn

    unaligned = dense_attn(dataclasses.replace(_CONFIG, hidden_size=192))
    assert (
        unaligned._fused_projections_ready(mx.zeros((1, 4, 192), dtype=mx.bfloat16), None)
        is False
    )

    split_k = dense_attn(
        dataclasses.replace(
            _CONFIG, hidden_size=4096, num_key_value_heads=1, head_dim=256
        )
    )
    assert (
        split_k._fused_projections_ready(mx.zeros((1, 4, 4096), dtype=mx.bfloat16), None)
        is False
    )

    fp32 = dense_attn(_CONFIG, dtype=mx.float32)
    assert (
        fp32._fused_projections_ready(
            mx.zeros((1, 4, _CONFIG.hidden_size), dtype=mx.float32), None
        )
        is False
    )

    valid = dense_attn(_CONFIG)
    x = mx.zeros((1, 4, _CONFIG.hidden_size), dtype=mx.bfloat16)
    assert valid._fused_projections_ready(x, None) is True
    assert valid._fused_projections_ready(x, mx.zeros((1, 4), dtype=mx.int32)) is True
    assert valid._fused_projections_ready(x, mx.zeros((3, 1, 4), dtype=mx.int32)) is True
    assert valid._fused_projections_ready(x, mx.zeros((3, 2, 4), dtype=mx.int32)) is False
    assert valid._fused_projections_ready(x, mx.zeros((1, 3), dtype=mx.int32)) is False
    assert valid._fused_projections_ready(x, mx.zeros((2, 4), dtype=mx.int32)) is False


@pytest.mark.parametrize("width", [2, 3, 4])
def test_gathered_verify_keeps_causal_rows_after_rollback(shared_prefill, width):
    attn, cache = shared_prefill(32770)
    reference = _copy_cache(cache)
    mx.random.seed(108 + width)
    for _ in range(2):
        x = mx.random.normal((1, width, _CONFIG.hidden_size)).astype(mx.bfloat16)
        verified = _verify(attn, cache, x, text_positions=True)
        expected = _serial(attn, reference, x, text_positions=True)
        assert _bit_equal(verified, expected)
        for actual, wanted in zip(_state(cache), _state(reference)):
            assert _bit_equal(actual, wanted)
        cache.trim(width - 1)
        reference.trim(width - 1)


def _copy_quant_cache(cache):
    copy = language.QSAQuantizedKVCache(group_size=cache.group_size, bits=cache.bits)
    copy.keys = (
        None if cache.keys is None else tuple(mx.array(p) for p in cache.keys)
    )
    copy.values = (
        None if cache.values is None else tuple(mx.array(p) for p in cache.values)
    )
    copy.offset = cache.offset
    copy._geometric_capacity_managed = cache._geometric_capacity_managed
    copy._restore_indexer_state(
        None if cache.index_keys is None else mx.array(cache.index_keys),
        None
        if cache.index_position_ids is None
        else mx.array(cache.index_position_ids),
    )
    return copy


def _quant_state(cache):
    arrays = [
        *[p[..., : cache.offset, :] for p in cache.keys],
        *[p[..., : cache.offset, :] for p in cache.values],
        cache.index_keys,
        cache.index_position_ids,
    ]
    copies = [mx.array(a) for a in arrays]
    mx.eval(copies)
    return copies


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(
    "context,rows",
    [(2062, 2), (2062, 3), (2062, 4), (32000, 2), (32000, 4)],
)
def test_quantized_masked_verify_rows_equal_serial_decode_steps(
    shared_prefill, bits, context, rows
):
    attn, bf16_cache = shared_prefill(context)
    cache = bf16_cache.to_quantized(group_size=64, bits=bits)
    reference = _copy_quant_cache(cache)
    mx.random.seed(211 + rows + bits)
    x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _verify(attn, cache, x)
    serial = _serial(attn, reference, x)

    assert _bit_equal(verified, serial)
    for got, want in zip(_quant_state(cache), _quant_state(reference)):
        assert _bit_equal(got, want)

    # Verify rollback trim + follow-up decode matches serial.
    if rows == 4:
        follow = (
            mx.random.normal((1, 2, _CONFIG.hidden_size)) * 0.5
        ).astype(mx.bfloat16)
        cache.trim(2)
        reference.trim(2)
        followup_cache = _copy_quant_cache(cache)
        expected_follow = _serial(attn, followup_cache, follow)
        actual_follow = _serial(attn, cache, follow)
        assert _bit_equal(actual_follow, expected_follow)
        for got, want in zip(_quant_state(cache), _quant_state(followup_cache)):
            assert _bit_equal(got, want)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("width", [2, 4])
def test_quantized_gathered_verify_keeps_causal_rows_after_rollback(
    shared_prefill, bits, width
):
    attn, bf16_cache = shared_prefill(32770)
    cache = bf16_cache.to_quantized(group_size=64, bits=bits)
    reference = _copy_quant_cache(cache)
    mx.random.seed(308 + width + bits)
    for _ in range(2):
        x = mx.random.normal((1, width, _CONFIG.hidden_size)).astype(mx.bfloat16)
        verified = _verify(attn, cache, x, text_positions=True)
        expected = _serial(attn, reference, x, text_positions=True)
        assert _bit_equal(verified, expected)
        for actual, wanted in zip(_quant_state(cache), _quant_state(reference)):
            assert _bit_equal(actual, wanted)
        cache.trim(width - 1)
        reference.trim(width - 1)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("context,rows", [(700, 2), (700, 4), (1020, 4)])
def test_quantized_dense_verify_rows_equal_serial_decode_steps(
    shared_prefill, bits, context, rows
):
    attn, bf16_cache = shared_prefill(context)
    cache = bf16_cache.to_quantized(group_size=64, bits=bits)
    reference = _copy_quant_cache(cache)
    mx.random.seed(411 + rows + bits)
    x = (mx.random.normal((1, rows, _CONFIG.hidden_size)) * 0.5).astype(mx.bfloat16)

    verified = _verify(attn, cache, x)
    serial = _serial(attn, reference, x)

    assert _bit_equal(verified, serial)
    for got, want in zip(_quant_state(cache), _quant_state(reference)):
        assert _bit_equal(got, want)
