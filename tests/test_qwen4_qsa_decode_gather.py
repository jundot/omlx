# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA decode gather regression tests, batch-one and batched."""

from __future__ import annotations

import dataclasses
import importlib
import math
import random
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_map
from mlx_vlm.models.cache import ArraysCache
from mlx_lm.generate import GenerationBatch
from mlx_vlm.speculative import cache_state

from omlx import memory_monitor, scheduler
from omlx.custom_kernels.attention import fast as attn_fast
from omlx.patches import kv_roll
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_deferred_realign as deferred
from omlx.patches import vlm_batch_kv_capacity
from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch
from omlx.patches.mlx_vlm_mtp import qwen35_verify_attention
from omlx.scheduler import Scheduler
from test_mlx_vlm_qwen4_exp_compat import _tiny_config

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qsa_batch_rows = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_batch_rows")


@pytest.fixture(autouse=True)
def _vendored_qwen4(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_FAILED", {})


def _tiny_text_config(budget=8, ratio=2, max_positions=128):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import TextConfig

    return TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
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
        num_key_value_heads=2,
        max_position_embeddings=max_positions,
        hc_count=2,
        hc_lowrank=8,
        head_dim=8,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=budget,
        indexer_compress_ratio=ratio,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )


def test_qwen4_decode_gathers_budget_and_tail_and_matches_official(monkeypatch):
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    config = _tiny_text_config()
    import mlx_vlm.models.qwen4_exp.language as language
    import mlx_vlm.models.qwen4_exp.qsa_fast as qsa_fast

    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    fast_cache = language.QSAKVCache()
    reference_cache = language.QSAKVCache()

    mx.random.seed(19)
    prefix = mx.random.normal((1, 10, config.hidden_size))
    decode = mx.random.normal((1, 1, config.hidden_size))
    fast_prefix = attention(prefix, mask="causal", cache=fast_cache)
    reference_prefix = attention(prefix, mask="causal", cache=reference_cache)
    mx.eval(fast_prefix, reference_prefix)

    gathered_lengths = []
    original_sdpa = qsa_fast._decode_qsa_sdpa

    def tracked_sdpa(queries, keys, values, scale):
        gathered_lengths.append(int(keys.shape[2]))
        return original_sdpa(queries, keys, values, scale)

    monkeypatch.setattr(qsa_fast, "_decode_qsa_sdpa", tracked_sdpa)
    actual = attention(decode, cache=fast_cache)

    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_decode_eligible",
        lambda *args, **kwargs: False,
    )
    expected = attention(decode, cache=reference_cache)
    mx.eval(actual, expected)

    # key_len=11, budget=8, incomplete causal tail=1.
    assert gathered_lengths == [9]
    assert mx.allclose(actual, expected, rtol=2e-5, atol=2e-5).item()
    assert mx.array_equal(
        mx.argmax(actual, axis=-1),
        mx.argmax(expected, axis=-1),
    ).item()
    assert fast_cache.offset == reference_cache.offset == 11
    assert fast_cache._omlx_last_prefill_gathered is True
    assert reference_cache._omlx_last_prefill_gathered is True
    for fast_value, reference_value in zip(
        fast_cache.state,
        reference_cache.state,
    ):
        assert mx.array_equal(fast_value, reference_value).item()


def test_qwen4_language_wrapper_routes_2d_text_positions_to_gather(monkeypatch):
    # The fixture prefill is 10 rows; lower the gathered width gate for it.
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    config = _tiny_text_config()
    import mlx_vlm.models.qwen4_exp.language as language

    root_config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=58,
    )
    model = language.LanguageModel(config, root_config)
    mx.eval(model.parameters())
    fast_cache = model.make_cache()
    reference_cache = model.make_cache()
    calls = []

    original_prefill = language.Qwen4ExpAttention._gathered_text_prefill
    original_decode = language.Qwen4ExpAttention._gathered_text_decode
    original_prefill_eligible = (
        language.Qwen4ExpAttention._gathered_text_prefill_eligible
    )

    def tracked_prefill(self, x, cache, position_ids=None):
        calls.append(("prefill", position_ids.ndim, position_ids.shape))
        return original_prefill(self, x, cache, position_ids)

    def tracked_decode(self, x, cache, position_ids=None):
        calls.append(("decode", position_ids.ndim, position_ids.shape))
        return original_decode(self, x, cache, position_ids)

    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_prefill",
        tracked_prefill,
    )
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_decode",
        tracked_decode,
    )

    prefix = mx.arange(2, 12, dtype=mx.int32)[None]
    fast_prefix = model(prefix, cache=fast_cache)

    # Replay the same wrapper-owned text sequence through the official path.
    model._position_ids = None
    model._rope_deltas = None
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_prefill_eligible",
        lambda *args, **kwargs: False,
    )
    reference_prefix = model(prefix, cache=reference_cache)
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_prefill_eligible",
        original_prefill_eligible,
    )

    decode_token = mx.array([[12]], dtype=mx.int32)
    position_ids = model._position_ids
    rope_deltas = model._rope_deltas
    actual = model(decode_token, cache=fast_cache)
    model._position_ids = position_ids
    model._rope_deltas = rope_deltas
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_decode_eligible",
        lambda *args, **kwargs: False,
    )
    expected = model(decode_token, cache=reference_cache)
    mx.eval(fast_prefix.logits, reference_prefix.logits, actual.logits, expected.logits)

    assert calls == [
        ("prefill", 2, (1, 10)),
        ("decode", 2, (1, 1)),
    ]
    assert mx.allclose(
        fast_prefix.logits,
        reference_prefix.logits,
        rtol=2e-4,
        atol=2e-4,
    ).item()
    assert mx.allclose(actual.logits, expected.logits, rtol=2e-4, atol=2e-4).item()
    assert mx.array_equal(
        mx.argmax(actual.logits[:, -1], axis=-1),
        mx.argmax(expected.logits[:, -1], axis=-1),
    ).item()


def test_qwen4_decode_keeps_official_path_until_complete_block_crossover(
    monkeypatch,
):
    config = _tiny_text_config()
    import mlx_vlm.models.qwen4_exp.language as language

    attention = language.Qwen4ExpAttention(config)
    cache = language.QSAKVCache()
    prefix = mx.random.normal((1, 8, config.hidden_size))
    attention(prefix, mask="causal", cache=cache)

    def must_not_gather(*args, **kwargs):
        raise AssertionError("decode at the QSA block budget must stay official")

    monkeypatch.setattr(
        language,
        "contiguous_causal_gathered_qsa_decode",
        must_not_gather,
    )
    output = attention(mx.random.normal((1, 1, config.hidden_size)), cache=cache)
    mx.eval(output)

    # Nine visible rows still contain only four complete two-token blocks.
    assert cache.offset == 9
    assert output.shape == (1, 1, config.hidden_size)


def test_qwen4_decode_gather_eligibility_fails_closed_for_general_paths():
    config = _tiny_text_config()
    import mlx_vlm.models.qwen4_exp.language as language

    attention = language.Qwen4ExpAttention(config)
    cache = language.QSAKVCache()
    prefix = mx.random.normal((1, 10, config.hidden_size))
    mx.eval(attention(prefix, mask="causal", cache=cache))
    token = mx.random.normal((1, 1, config.hidden_size))

    assert attention._gathered_text_decode_eligible(
        token, None, cache, None, None, False
    )
    assert not attention._gathered_text_decode_eligible(
        token, "left_padded_decode", cache, None, None, False
    )
    assert attention._gathered_text_decode_eligible(
        token, None, cache, mx.array([[10]], dtype=mx.int32), None, False
    )
    assert not attention._gathered_text_decode_eligible(
        token,
        None,
        cache,
        mx.array([[[10]], [[10]], [[10]]], dtype=mx.int32),
        None,
        False,
    )
    assert not attention._gathered_text_decode_eligible(
        token, None, cache, None, None, True
    )
    assert not attention._gathered_text_decode_eligible(
        mx.broadcast_to(token, (2, 1, config.hidden_size)),
        None,
        cache,
        None,
        None,
        False,
    )

    incomplete = language.QSAKVCache()
    incomplete.offset = cache.offset
    assert not attention._gathered_text_decode_eligible(
        token, None, incomplete, None, None, False
    )


@pytest.mark.parametrize("key_tokens", [4097, 32769])
def test_qwen4_decode_gather_stays_budget_bounded_at_long_cache(
    monkeypatch,
    key_tokens,
):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx_vlm.models.qwen4_exp.qsa_fast as qsa_fast

    mx.random.seed(23)
    queries = mx.random.normal((1, 4, 1, 8)).astype(mx.float32)
    keys = mx.random.normal((1, 2, key_tokens, 8)).astype(mx.float32)
    values = mx.random.normal((1, 2, key_tokens, 8)).astype(mx.float32)
    index_queries = mx.random.normal((1, 1, 2, 8)).astype(mx.float32)
    pooled = mx.random.normal((1, key_tokens // 2, 8)).astype(mx.float32)

    gathered_lengths = []
    original_sdpa = qsa_fast._decode_qsa_sdpa

    def tracked_sdpa(q, k, v, scale):
        gathered_lengths.append(int(k.shape[2]))
        return original_sdpa(q, k, v, scale)

    monkeypatch.setattr(qsa_fast, "_decode_qsa_sdpa", tracked_sdpa)
    output = qsa_fast.contiguous_causal_gathered_qsa_decode(
        queries,
        keys,
        values,
        index_queries,
        pooled,
        num_query_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        indexer_head_dim=8,
        compress_ratio=2,
        token_budget=8,
    )
    mx.eval(output)

    assert gathered_lengths == [9]
    assert output.shape == (1, 1, 4, 8)


def test_qwen4_gathered_prefill_is_exact_across_uneven_query_chunks():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_fast

    mx.random.seed(29)
    key_tokens = 18
    query_tokens = 9
    queries = mx.random.normal((1, 4, query_tokens, 8)).astype(mx.bfloat16)
    keys = mx.random.normal((1, 2, key_tokens, 8)).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, key_tokens, 8)).astype(mx.bfloat16)
    index_queries = mx.random.normal((1, query_tokens, 2, 8)).astype(mx.bfloat16)
    index_keys = mx.random.normal((1, key_tokens, 8)).astype(mx.bfloat16)
    index_positions = mx.arange(key_tokens, dtype=mx.int32)[None]
    pooled_index_keys = mx.random.normal((1, key_tokens // 2, 8)).astype(mx.bfloat16)

    def gathered(query_chunk):
        return qsa_fast.contiguous_causal_gathered_qsa(
            queries,
            keys,
            values,
            index_queries,
            index_keys,
            index_positions,
            num_query_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            indexer_head_dim=8,
            compress_ratio=2,
            token_budget=8,
            index_key_norm=lambda value: value,
            apply_index_rope=lambda value, _: value,
            pooled_index_keys=pooled_index_keys,
            query_chunk=query_chunk,
        )

    reference = gathered(2)
    actual = gathered(5)
    mx.eval(reference, actual)

    assert reference.shape == actual.shape == (1, query_tokens, 4, 8)
    assert mx.array_equal(actual, reference).item()


def test_qwen4_decode_sdpa_fails_closed_when_native_shape_is_rejected(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx_vlm.models.qwen4_exp.qsa_fast as qsa_fast

    from omlx.custom_kernels.attention import fast

    q = mx.random.normal((1, 4, 1, 8))
    k = mx.random.normal((1, 2, 9, 8))
    v = mx.random.normal((1, 2, 9, 8))
    monkeypatch.setattr(fast, "NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        fast,
        "_ext",
        SimpleNamespace(sdpa_decode_supported=lambda *args: False),
    )

    def must_not_run(*args, **kwargs):
        raise AssertionError("rejected decode_fast shape must use MLX SDPA")

    monkeypatch.setattr(fast, "sdpa_decode", must_not_run)
    actual = qsa_fast._decode_qsa_sdpa(q, k, v, 8**-0.5)
    expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=8**-0.5)
    mx.eval(actual, expected)

    assert mx.array_equal(actual, expected).item()


def test_qwen4_decode_sdpa_uses_native_only_after_capability_accepts(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    import mlx_vlm.models.qwen4_exp.qsa_fast as qsa_fast

    from omlx.custom_kernels.attention import fast

    q = mx.random.normal((1, 24, 1, 256)).astype(mx.bfloat16)
    k = mx.random.normal((1, 2, 2051, 256)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 2051, 256)).astype(mx.bfloat16)
    calls = []

    def supported(queries, keys, values):
        calls.append((queries.shape, keys.shape, values.shape, "probe"))
        return True

    def native(queries, keys, values, scale, causal=False):
        calls.append((scale, causal, "native"))
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
        )

    monkeypatch.setattr(fast, "NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        fast,
        "_ext",
        SimpleNamespace(sdpa_decode_supported=supported),
    )
    monkeypatch.setattr(fast, "sdpa_decode", native)
    actual = qsa_fast._decode_qsa_sdpa(q, k, v, 256**-0.5)
    expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=256**-0.5)
    mx.eval(actual, expected)

    assert calls == [
        (q.shape, k.shape, v.shape, "probe"),
        (256**-0.5, False, "native"),
    ]
    assert mx.array_equal(actual, expected).item()


def _crossover_cache(config, attention, length=12, seed=23):
    """Prefill ``length`` tokens so completed blocks exceed the QSA budget."""
    mx.random.seed(seed)
    cache = _language().QSAKVCache()
    prefix = mx.random.normal((1, length, config.hidden_size))
    mx.eval(attention(prefix, mask="causal", cache=cache))
    return cache


def _language():
    import mlx_vlm.models.qwen4_exp.language as language

    return language


# Stored-layout row gather and Lightning MTP verification share the same QSA
# gather path as the decode tests above.


def _reference(kv, indices):
    rows = kv.transpose(0, 2, 1, 3)
    batch, tokens = rows.shape[:2]
    trailing = rows.shape[2:]
    offsets = mx.arange(batch, dtype=mx.int32).reshape(
        (batch,) + (1,) * (indices.ndim - 1)
    ) * tokens
    flat = (indices.astype(mx.int32) + offsets).reshape(-1)
    gathered = rows.reshape(batch * tokens, *trailing)[flat].reshape(
        *indices.shape, *trailing
    )
    axes = (0, 2, 1, 3) if indices.ndim == 2 else (0, 1, 3, 2, 4)
    return mx.contiguous(gathered.transpose(*axes))


def _dispatch_row_gather(monkeypatch, per_query, tokens):
    from mlx_vlm.models.qwen4_exp import qsa_fast

    picked = []
    for name in ("_gather_kv_rows_stored", "_gather_kv_rows_token_major"):
        monkeypatch.setattr(
            qsa_fast,
            name,
            lambda kv, idx, _name=name: picked.append(_name),
        )
    kv = mx.zeros((1, 2, tokens, 16), dtype=mx.bfloat16)
    indices = mx.zeros((1, per_query, 2051), dtype=mx.int32)
    qsa_fast._gather_kv_rows(kv, indices)
    return picked


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    "form",
    ["_gather_kv_rows", "_gather_kv_rows_stored", "_gather_kv_rows_token_major"],
)
def test_gather_kv_rows_matches_token_major_gather(batch, form):
    from mlx_vlm.models.qwen4_exp import qsa_fast

    mx.random.seed(3)
    kv = mx.random.normal((batch, 2, 300, 16)).astype(mx.bfloat16)
    indices = mx.sort(
        mx.random.randint(0, 300, (batch, 37)).astype(mx.int32), axis=-1
    )
    out = getattr(qsa_fast, form)(kv, indices)
    mx.eval(out)
    assert out.shape == (batch, 2, 37, 16)
    assert mx.array_equal(
        out.view(mx.uint16), _reference(kv, indices).view(mx.uint16)
    ).item()


@pytest.mark.parametrize("per_query", [1, 4, 16])
@pytest.mark.parametrize("tokens", [4096, 65536, 206848])
def test_gather_kv_rows_decode_and_verify_widths_use_stored_layout(
    monkeypatch, per_query, tokens
):
    assert _dispatch_row_gather(monkeypatch, per_query, tokens) == [
        "_gather_kv_rows_stored"
    ]


@pytest.mark.parametrize("tokens", [4096, 16384, 65536])
def test_gather_kv_rows_prefill_width_copies_token_major_below_threshold(
    monkeypatch, tokens
):
    assert _dispatch_row_gather(monkeypatch, 64, tokens) == [
        "_gather_kv_rows_token_major"
    ]


def test_gather_kv_rows_prefill_width_uses_stored_layout_at_long_context(monkeypatch):
    assert _dispatch_row_gather(monkeypatch, 64, 131072) == [
        "_gather_kv_rows_stored"
    ]


def test_gather_kv_rows_rank_three_forms_agree():
    from mlx_vlm.models.qwen4_exp import qsa_fast

    mx.random.seed(5)
    kv = mx.random.normal((2, 2, 500, 16)).astype(mx.bfloat16)
    indices = mx.sort(
        mx.random.randint(0, 500, (2, 8, 21)).astype(mx.int32), axis=-1
    )
    stored = qsa_fast._gather_kv_rows_stored(kv, indices)
    token_major = qsa_fast._gather_kv_rows_token_major(kv, indices)
    mx.eval(stored, token_major)
    assert stored.shape == token_major.shape == (2, 8, 2, 21, 16)
    assert mx.array_equal(
        stored.view(mx.uint16), token_major.view(mx.uint16)
    ).item()
    assert mx.array_equal(
        stored.view(mx.uint16), _reference(kv, indices).view(mx.uint16)
    ).item()


def _layer_and_prefix(seed: int = 19, prefix_tokens: int = 10):
    import mlx_vlm.models.qwen4_exp.language as language

    config = _tiny_text_config()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    fast_cache = language.QSAKVCache()
    reference_cache = language.QSAKVCache()
    mx.random.seed(seed)
    prefix = mx.random.normal((1, prefix_tokens, config.hidden_size))
    mx.eval(
        attention(prefix, mask="causal", cache=fast_cache),
        attention(prefix, mask="causal", cache=reference_cache),
    )
    return config, attention, fast_cache, reference_cache


@pytest.mark.parametrize("rows", [2, 4])
def test_qwen4_verify_rows_gather_selected_blocks_and_match_official(
    monkeypatch, rows
):
    import mlx_vlm.models.qwen4_exp.language as language

    config, attention, fast_cache, reference_cache = _layer_and_prefix()
    verify = mx.random.normal((1, rows, config.hidden_size))

    gathered_query_tokens = []
    original = language.contiguous_causal_gathered_qsa

    def tracked(queries, *args, **kwargs):
        gathered_query_tokens.append(int(queries.shape[2]))
        return original(queries, *args, **kwargs)

    monkeypatch.setattr(language, "contiguous_causal_gathered_qsa", tracked)
    actual = attention(verify, mask="causal", cache=fast_cache, target_verify=True)

    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_verify_eligible",
        lambda *a, **k: False,
        raising=False,
    )
    expected = attention(
        verify, mask="causal", cache=reference_cache, target_verify=True
    )
    mx.eval(actual, expected)

    assert gathered_query_tokens == [rows]
    assert mx.allclose(actual, expected, rtol=2e-5, atol=2e-5).item()
    assert mx.array_equal(
        mx.argmax(actual, axis=-1), mx.argmax(expected, axis=-1)
    ).item()
    assert fast_cache.offset == reference_cache.offset == 10 + rows
    for fast_value, reference_value in zip(fast_cache.state, reference_cache.state):
        assert mx.array_equal(fast_value, reference_value).item()


def test_qwen4_verify_rows_survive_rollback_like_official(monkeypatch):
    import mlx_vlm.models.qwen4_exp.language as language

    config, attention, fast_cache, reference_cache = _layer_and_prefix(seed=23)
    first = mx.random.normal((1, 4, config.hidden_size))
    mx.eval(attention(first, mask="causal", cache=fast_cache, target_verify=True))
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_verify_eligible",
        lambda *a, **k: False,
        raising=False,
    )
    mx.eval(
        attention(first, mask="causal", cache=reference_cache, target_verify=True)
    )
    monkeypatch.undo()
    for cache in (fast_cache, reference_cache):
        cache.trim(3)
    assert fast_cache.offset == reference_cache.offset == 11

    second = mx.random.normal((1, 4, config.hidden_size))
    actual = attention(second, mask="causal", cache=fast_cache, target_verify=True)
    monkeypatch.setattr(
        language.Qwen4ExpAttention,
        "_gathered_text_verify_eligible",
        lambda *a, **k: False,
        raising=False,
    )
    expected = attention(
        second, mask="causal", cache=reference_cache, target_verify=True
    )
    mx.eval(actual, expected)
    assert mx.allclose(actual, expected, rtol=2e-5, atol=2e-5).item()
    for fast_value, reference_value in zip(fast_cache.state, reference_cache.state):
        assert mx.array_equal(fast_value, reference_value).item()


def test_qwen4_verify_gather_requires_rank_two_positions():
    config, attention, fast_cache, _ = _layer_and_prefix()
    rows = 4
    verify = mx.random.normal((1, rows, config.hidden_size))
    text = mx.arange(fast_cache.offset, fast_cache.offset + rows)[None, :]
    planes = mx.broadcast_to(text[None, :, :], (3, 1, rows))

    def eligible(positions):
        return attention._gathered_text_verify_eligible(
            verify, "causal", fast_cache, positions, None, True
        )

    assert fast_cache.offset + rows > attention.indexer.token_budget
    assert eligible(text) is True
    assert eligible(None) is True
    assert eligible(planes) is False


def test_qwen4_gathered_prefill_requires_minimum_query_width(monkeypatch):
    """Narrow multi-row windows (MTP passes) stay on the cheaper official path."""
    config = _tiny_text_config()
    language = _language()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    cache = _crossover_cache(config, attention)
    narrow = mx.random.normal((1, 4, config.hidden_size))
    wide = mx.random.normal((1, 16, config.hidden_size))

    assert not attention._gathered_text_prefill_eligible(
        narrow, "causal", cache, None, None, False
    )
    assert attention._gathered_text_prefill_eligible(
        wide, "causal", cache, None, None, False
    )

    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    assert attention._gathered_text_prefill_eligible(
        narrow, "causal", cache, None, None, False
    )


def test_qwen4_trim_keeps_pooled_index_prefix_exact():
    """trim() clamps the pooled frontier instead of re-pooling every block."""
    config = _tiny_text_config()
    language = _language()
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    ratio = config.indexer_compress_ratio
    indexer = attention.indexer

    cache = _crossover_cache(config, attention, length=14, seed=51)
    pooled_before = cache.pooled_indexer_keys(
        ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    mx.eval(pooled_before)
    assert cache._pooled_index_offset == 14 // ratio

    # Speculative window of 3 rows, then reject two of them (MTP rollback).
    window = mx.random.normal((1, 3, config.hidden_size))
    mx.eval(attention(window, mask="causal", cache=cache, target_verify=True))
    assert cache.trim(2) == 2
    assert cache.offset == 15
    # Pooled blocks below the new complete count survive the trim.
    assert cache._pooled_index_keys is not None
    assert cache._pooled_index_offset == 15 // ratio

    incremental = cache.pooled_indexer_keys(
        ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    cache._invalidate_pooled_indexer()
    full = cache.pooled_indexer_keys(
        ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    mx.eval(incremental, full)
    assert incremental.shape == full.shape == (1, 15 // ratio, config.indexer_head_dim)
    assert mx.array_equal(incremental, full).item()

    # A trim that crosses a completed block boundary drops that block too.
    assert cache.trim(3) == 3
    assert cache._pooled_index_offset == 12 // ratio
    again = cache.pooled_indexer_keys(
        ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    cache._invalidate_pooled_indexer()
    again_full = cache.pooled_indexer_keys(
        ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    mx.eval(again, again_full)
    assert mx.array_equal(again, again_full).item()


def test_qwen4_trim_then_decode_matches_official_after_partial_invalidation(
    monkeypatch,
):
    """Verify -> rollback -> decode stays exact with the retained pooled prefix."""
    config = _tiny_text_config()
    language = _language()
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    attention = language.Qwen4ExpAttention(config)
    mx.eval(attention.parameters())
    fast_cache = _crossover_cache(config, attention, length=12, seed=61)
    reference_cache = _crossover_cache(config, attention, length=12, seed=61)

    window = mx.random.normal((1, 4, config.hidden_size))
    mx.eval(
        attention(window, mask="causal", cache=fast_cache, target_verify=True),
        attention(window, mask="causal", cache=reference_cache, target_verify=True),
    )
    assert fast_cache.trim(2) == reference_cache.trim(2) == 2
    # Reference: force a full re-pool as the previous behaviour did.
    reference_cache._invalidate_pooled_indexer()

    token = mx.random.normal((1, 1, config.hidden_size))
    actual = attention(token, mask=None, cache=fast_cache)
    expected = attention(token, mask=None, cache=reference_cache)
    mx.eval(actual, expected)
    assert mx.array_equal(actual, expected).item()


def test_qwen4_batched_decode_does_not_read_gpu_scalars(monkeypatch):
    config = _tiny_text_config()
    language = _language()
    attention = language.Qwen4ExpAttention(config)
    cache = language.BatchQSAKVCache([0, 0])
    hidden = mx.random.normal((2, 1, config.hidden_size))
    mx.eval(attention.parameters(), hidden)

    def unexpected_scalar_read(*args, **kwargs):
        raise AssertionError("Batched attention must not read GPU scalars")

    with monkeypatch.context() as patch:
        patch.setattr(mx.array, "item", unexpected_scalar_read)
        for _ in range(3):
            positions = mx.broadcast_to(cache.offset[None, :, None], (3, 2, 1))
            mx.eval(attention(hidden, cache=cache, position_ids=positions))

    assert cache.offset.tolist() == [3, 3]


def test_qwen4_prefill_memory_marker_tracks_query_width():
    config = _tiny_text_config()
    language = _language()
    attention = language.Qwen4ExpAttention(config)
    cache = _crossover_cache(config, attention)

    mx.eval(attention(mx.zeros((1, 4, config.hidden_size)), cache=cache))
    assert cache._omlx_last_prefill_gathered is False
    mx.eval(attention(mx.zeros((1, 16, config.hidden_size)), cache=cache))
    assert cache._omlx_last_prefill_gathered is True


# One-launch decode selection and selected-keys SDPA against MLX. The selection
# kernel must give the same mask as the argpartition path: same FP32 scores, the
# highest block indices on ties, NaN above +inf. The masked SDPA visits only the
# selected keys but keeps MLX's two-pass partitions, order and arithmetic.


TOPK = 512
RATIO = 4
HEAD_DIM = 128


def _official_mask(head_scores: mx.array, key_len: int) -> mx.array:
    """``Qwen4ExpQSAIndexer.from_projected`` after the matmul, seq_len 1, aligned."""
    batch, seq_len = 1, 1
    past_len = key_len - 1
    max_complete_blocks = key_len // RATIO
    complete_key_len = max_complete_blocks * RATIO
    scores = mx.sum(mx.maximum(head_scores, 0), axis=1)
    scores = scores / math.sqrt(HEAD_DIM)
    query_ends = past_len + mx.arange(seq_len) + 1
    complete_counts = query_ends // RATIO
    valid_blocks = (
        mx.arange(max_complete_blocks)[None, None, :] < complete_counts[None, :, None]
    )
    scores = mx.where(valid_blocks, scores, -mx.inf)
    selected_blocks = mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:]
    block_hits = mx.put_along_axis(
        mx.zeros((batch, seq_len, max_complete_blocks), dtype=mx.bool_),
        selected_blocks,
        mx.array(True),
        axis=-1,
    )
    selected_tokens = mx.repeat(block_hits, RATIO, axis=-1)
    if complete_key_len < key_len:
        selected_tokens = mx.concatenate(
            [
                selected_tokens,
                mx.zeros((batch, seq_len, key_len - complete_key_len), dtype=mx.bool_),
            ],
            axis=-1,
        )
    token_indices = mx.arange(key_len)
    tail_starts = complete_counts * RATIO
    tail = (token_indices[None, None, :] >= tail_starts[None, :, None]) & (
        token_indices[None, None, :] < query_ends[None, :, None]
    )
    causal = token_indices[None, None, :] < query_ends[None, :, None]
    use_sparse = complete_counts > TOPK
    selected_tokens = mx.where(use_sparse[None, :, None], selected_tokens | tail, causal)
    return selected_tokens[:, None]


def _head_scores(blocks: int, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "normal":
        return rng.standard_normal((4, blocks)).astype(np.float32)
    if kind == "magnitudes":
        # Sums whose value depends on the order the four heads are added.
        return (
            rng.standard_normal((4, blocks)) * np.exp2(rng.integers(-30, 30, (4, blocks)))
        ).astype(np.float32)
    if kind == "cutoff_ties":
        # 160 strict winners, then a tie that straddles the top-512 cutoff.
        scores = np.full((4, blocks), -1.0, dtype=np.float32)
        order = rng.permutation(blocks)
        tied = min(1400, blocks - 160)
        scores[:, order[:tied]] = 0.5
        scores[:, order[tied : tied + 160]] = 2.0
        return scores
    if kind == "specials":
        scores = rng.standard_normal((4, blocks)).astype(np.float32)
        for value, count in ((np.nan, 150), (np.inf, 150), (-np.inf, 150), (-0.0, 600)):
            scores[rng.integers(0, 4, count), rng.integers(0, blocks, count)] = value
        return scores
    raise ValueError(kind)


def _require_selection(result):
    """The selection kernel's result; skip where the GPU caps the pipeline
    below its 1024-thread threadgroup (larger PER on some GPUs)."""
    if result is None and any(
        "threads per threadgroup" in error for error in qsa_fast._DECODE_SELECT_FAILED.values()
    ):
        pytest.skip("decode selection threadgroup exceeds this GPU's pipeline limit")
    assert result is not None
    return result


@pytest.mark.parametrize(
    "key_len",
    [
        2052,  # 513 blocks: one above the budget, 1 per thread
        2055,  # three-token tail
        4096,  # 1024 blocks: largest bank held 1 per thread
        4100,  # 1025 blocks: 2 per thread
        8197,  # 2049 blocks, one-token tail: 4 per thread
        24003,  # 24K decode
        32768,  # 8192 blocks: largest bank held 8 per thread
        32773,  # 8193 blocks, one-token tail: 16 per thread
    ],
)
@pytest.mark.parametrize("kind", ["normal", "magnitudes", "cutoff_ties", "specials"])
def test_decode_mask_matches_the_official_indexer_ops(key_len, kind):
    blocks = key_len // RATIO
    head_scores = mx.array(_head_scores(blocks, kind, key_len).reshape(1, 4, 1, blocks))

    actual = qsa_fast.decode_block_selection_mask(
        head_scores,
        head_dim=HEAD_DIM,
        key_tokens=key_len,
        compress_ratio=RATIO,
        block_topk=TOPK,
    )
    expected = _official_mask(head_scores, key_len)

    _require_selection(actual)
    assert actual.shape == expected.shape == (1, 1, 1, key_len)
    assert actual.dtype == mx.bool_
    assert mx.array_equal(actual, expected).item()


def test_cutoff_tie_keeps_the_highest_block_indices():
    blocks, key_len = 2048, 8192
    scores = np.full((4, 1, blocks), -1.0, dtype=np.float32)
    strict = np.arange(0, 100)
    tied = np.arange(300, 1500)
    scores[0, 0, strict] = 3.0
    scores[0, 0, tied] = 1.0
    mask = qsa_fast.decode_block_selection_mask(
        mx.array(scores[None]),
        head_dim=HEAD_DIM,
        key_tokens=key_len,
        compress_ratio=RATIO,
        block_topk=TOPK,
    )
    selected = np.flatnonzero(np.asarray(_require_selection(mask)).reshape(-1)[::RATIO])
    expected = np.concatenate((strict, tied[-(TOPK - strict.size) :]))
    np.testing.assert_array_equal(selected, expected)


def test_pipeline_limit_keeps_the_kernel_for_smaller_banks(monkeypatch):
    """A PER the GPU cannot launch at 1024 threads falls back alone; smaller
    block banks keep the kernel."""

    def select(key_len):
        blocks = key_len // RATIO
        scores = mx.array(_head_scores(blocks, "normal", key_len).reshape(1, 4, 1, blocks))
        kwargs = dict(head_dim=HEAD_DIM, key_tokens=key_len, compress_ratio=RATIO, block_topk=TOPK)
        return qsa_fast.decode_block_selection_mask(scores, **kwargs), scores

    _require_selection(select(2052)[0])
    kernel = qsa_fast._DECODE_SELECT_KERNELS["mask"]
    launches = []

    def limited(*args, template, **kwargs):
        launches.append(dict(template)["PER"])
        if dict(template)["PER"] > 8:
            raise ValueError("maximum allowed threads per threadgroup (832)")
        return kernel(*args, template=template, **kwargs)

    monkeypatch.setitem(qsa_fast._DECODE_SELECT_KERNELS, "mask", limited)
    assert select(32773)[0] is None
    assert select(32773)[0] is None
    actual, scores = select(2055)
    assert actual is not None
    assert mx.array_equal(actual, _official_mask(scores, 2055)).item()
    assert launches == [16, 1]


def test_block_scores_round_like_maximum_sum_divide():
    """The kernel's score is bit-identical to MLX's three ops, NaN payloads included."""
    kernel = mx.fast.metal_kernel(
        name="test_qwen4_qsa_decode_block_score",
        input_names=["head_scores", "divisor"],
        output_names=["out"],
        header=qsa_fast._DECODE_SELECT_HEADER,
        source="""
            const uint n = uint(head_scores_shape[head_scores_ndim - 1]);
            const uint e = thread_position_in_grid.x;
            if (e < n) {
                out[e] = qsa_decode_block_score(head_scores, n, e, H, divisor[0]);
            }
        """,
    )
    blocks = 6000
    for kind in ("magnitudes", "specials"):
        head_scores = mx.array(_head_scores(blocks, kind, 7).reshape(1, 4, 1, blocks))
        expected = mx.sum(mx.maximum(head_scores, 0), axis=1) / math.sqrt(HEAD_DIM)
        actual = kernel(
            inputs=[head_scores, mx.array([math.sqrt(HEAD_DIM)], dtype=mx.float32)],
            template=[("H", 4)],
            grid=(blocks, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, blocks)],
            output_dtypes=[mx.float32],
        )[0]
        assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()


def _attention_and_caches(key_len: int):
    from mlx_vlm.models.qwen4_exp import TextConfig

    config = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=24,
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
        num_key_value_heads=2,
        max_position_embeddings=65536,
        head_dim=256,
        layer_types=["full_attention"],
        ple_layer_ids=[],
        ple_embed_dim=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=HEAD_DIM,
        indexer_budget=TOPK * RATIO,
        indexer_compress_ratio=RATIO,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    mx.random.seed(3)
    attention = language.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    mx.eval(attention.parameters())
    keys = mx.random.normal((1, 2, key_len, 256)).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, key_len, 256)).astype(mx.bfloat16)
    index_keys = mx.random.normal((1, key_len, HEAD_DIM)).astype(mx.bfloat16)
    positions = mx.arange(key_len, dtype=mx.int32)[None]
    caches = []
    for _ in range(2):
        cache = language.QSAKVCache()
        cache.update_and_fetch(keys, values)
        cache.update_indexer(index_keys, positions)
        caches.append(cache)
    mx.eval([c.state for c in caches])
    return config, attention, caches


def _set_kernels(monkeypatch, enabled: bool):
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_DISABLED", not enabled)
    monkeypatch.setattr(qsa_fast, "_DECODE_SDPA_DISABLED", not enabled)


@pytest.mark.parametrize("key_len", [3001, 16390])
def test_decode_steps_match_the_ops_path_bit_for_bit(monkeypatch, key_len):
    """Rank-three (served below the gathered crossover) decode through the
    module: outputs and every cache array equal, across block completions."""
    config, attention, (fast_cache, ops_cache) = _attention_and_caches(key_len)
    ran = {"mask": 0, "sdpa": 0}

    def recording(name, function):
        def wrapper(*args, **kwargs):
            result = function(*args, **kwargs)
            ran[name] += result is not None
            return result

        return wrapper

    monkeypatch.setattr(
        language,
        "decode_block_selection_mask",
        recording("mask", qsa_fast.decode_block_selection_mask),
    )
    monkeypatch.setattr(
        language, "masked_decode_sdpa", recording("sdpa", qsa_fast.masked_decode_sdpa)
    )
    for step in range(6):
        x = mx.random.normal((1, 1, config.hidden_size)).astype(mx.bfloat16)
        offset = fast_cache.offset
        positions = mx.broadcast_to(mx.array([[offset]], dtype=mx.int32)[None], (3, 1, 1))
        _set_kernels(monkeypatch, True)
        fast = attention(x, mask=None, cache=fast_cache, position_ids=positions)
        _set_kernels(monkeypatch, False)
        ops = attention(x, mask=None, cache=ops_cache, position_ids=positions)
        mx.eval(fast, ops)
        assert mx.array_equal(fast.view(mx.uint16), ops.view(mx.uint16)).item(), step
    assert ran["mask"] == 6
    assert ran["sdpa"] == (6 if qsa_fast._two_pass_blocks(12, key_len + 1) else 0)
    for fast_state, ops_state in zip(fast_cache.state, ops_cache.state):
        assert mx.array_equal(fast_state, ops_state).item()
    pooled = fast_cache._pooled_index_offset
    assert pooled == ops_cache._pooled_index_offset == (key_len + 6) // RATIO
    assert mx.array_equal(
        fast_cache._pooled_index_keys[:, :pooled], ops_cache._pooled_index_keys[:, :pooled]
    ).item()


@pytest.mark.parametrize(
    "key_len",
    [
        2052,
        8192,  # 's': MLX's own kernel through 8192 keys
        8193,  # 's': first 256-partition length
        16383,  # 'd': last 128-partition length
        16384,  # 'd': first 512-partition length
        32768,  # 's': last 256-partition length
        32769,  # 's': first 512-partition length
        65536,  # 'd': first 1024-partition length; 's': last 512
        65537,  # 's': first 1024-partition length
    ],
)
@pytest.mark.parametrize("kind", ["qsa", "sparse_head", "all"])
def test_masked_decode_sdpa_matches_mlx_bit_for_bit(key_len, kind):
    if qsa_fast._two_pass_blocks(12, key_len) is None:
        assert qsa_fast._gpu_class() != "d" and not (
            qsa_fast._gpu_class() == "s" and key_len > 8192
        )
        pytest.skip("MLX's own kernel runs this length on this GPU class")
    rng = np.random.default_rng(key_len)
    capacity = key_len + 777
    # Cache-shaped views: a prefix of a larger buffer, as update_and_fetch returns.
    keys = mx.random.normal((1, 2, capacity, 256), key=mx.random.key(1)).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, capacity, 256), key=mx.random.key(2)).astype(mx.bfloat16)
    keys, values = keys[:, :, :key_len], values[:, :, :key_len]
    queries = (4 * mx.random.normal((1, 24, 1, 256), key=mx.random.key(3))).astype(mx.bfloat16)
    selected = np.zeros(key_len, dtype=bool)
    if kind == "qsa":
        blocks = key_len // RATIO
        for block in rng.choice(blocks, TOPK, replace=False):
            selected[block * RATIO : (block + 1) * RATIO] = True
        selected[blocks * RATIO :] = True
    elif kind == "sparse_head":
        selected[:37] = True  # most partitions see no key at all
    else:
        selected[:] = True
    mask = mx.array(selected).reshape(1, 1, 1, key_len)

    actual = qsa_fast.masked_decode_sdpa(queries, keys, values, mask, 256**-0.5)
    expected = mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=256**-0.5, mask=mask
    )

    assert actual is not None
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()


def _official_gathered_tokens(head_scores: mx.array, key_len: int) -> mx.array:
    """``contiguous_causal_gathered_qsa_decode``'s argpartition path, verbatim."""
    blocks = key_len // RATIO
    scores = mx.sum(mx.maximum(head_scores, 0), axis=-2) / math.sqrt(HEAD_DIM)
    selected = mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:].astype(mx.int32)
    selected = mx.sort(selected, axis=-1)
    tokens = (selected[..., None] * RATIO + mx.arange(RATIO, dtype=mx.int32)).reshape(
        1, TOPK * RATIO
    )
    if blocks * RATIO < key_len:
        tail = mx.arange(blocks * RATIO, key_len, dtype=mx.int32)[None]
        tokens = mx.concatenate((tokens, tail), axis=-1)
    return tokens


@pytest.mark.parametrize("key_len", [2052, 4100, 8197, 32770, 65539])
@pytest.mark.parametrize("kind", ["normal", "cutoff_ties", "specials"])
def test_gathered_decode_tokens_match_the_argpartition_path(key_len, kind):
    blocks = key_len // RATIO
    head_scores = mx.array(_head_scores(blocks, kind, key_len).reshape(1, 1, 4, blocks))

    actual = qsa_fast.decode_block_selection_tokens(
        head_scores,
        head_dim=HEAD_DIM,
        key_tokens=key_len,
        compress_ratio=RATIO,
        block_topk=TOPK,
    )
    expected = _official_gathered_tokens(head_scores, key_len)

    _require_selection(actual)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert mx.array_equal(actual, expected).item()


# Batched decode and verify. Every row keeps its completed-block bank across
# steps (bit-identical to fresh per-row caches), and batched decode steps and
# verify windows attend only each query's selected K/V (close to the dense
# masked path, with identical cache state).


class _BankPair:
    """The same batch driven twice: banks on (fast) and off (reference)."""

    def __init__(self, monkeypatch, language, attention, config, prefixes, seed):
        self.monkeypatch = monkeypatch
        self.language = language
        self.attention = attention
        self.config = config
        mx.random.seed(seed)
        self.fast = self._batch(prefixes)
        self.reference = self._batch(prefixes, reuse=True)

    def _batch(self, prefixes, reuse=False):
        if not reuse:
            self._inputs = [
                mx.random.normal((1, n, self.config.hidden_size)) for n in prefixes
            ]
        rows = []
        for prefix in self._inputs:
            row = self.language.QSAKVCache()
            mx.eval(self.attention(prefix, mask="causal", cache=row))
            rows.append(row)
        return self.language.BatchQSAKVCache.merge(rows)

    def step(self, length=1, target_verify=False, positions="none"):
        batch = self.fast.offset.shape[0]
        x = mx.random.normal((batch, length, self.config.hidden_size))
        outputs = []
        for enabled, cache in ((True, self.fast), (False, self.reference)):
            self.monkeypatch.setattr(self.language, "_BATCH_ROW_BANKS_ENABLED", enabled)
            mask = self.language._create_qwen3_5_attention_mask(x, cache)
            position_ids = None
            if positions == "mrope":
                position_ids = mx.broadcast_to(
                    cache.offset[None, :, None] + mx.arange(length)[None, None],
                    (3, batch, length),
                )
            out = self.attention(
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                target_verify=target_verify,
            )
            mx.eval(out)
            outputs.append(out)
        assert mx.array_equal(outputs[0], outputs[1]).item()
        self.assert_same_state()

    def both(self, fn):
        fn(self.fast)
        fn(self.reference)
        self.assert_same_state()

    def assert_same_state(self):
        fast, reference = self.fast, self.reference
        assert fast.index_offset == reference.index_offset
        assert fast._idx == reference._idx
        assert fast.left_padding.tolist() == reference.left_padding.tolist()
        assert fast.offset.tolist() == reference.offset.tolist()
        for a, b in zip(fast.state[1:], reference.state[1:]):
            assert mx.array_equal(a, b).item()
        width = fast._idx
        assert mx.array_equal(
            fast.keys[..., :width, :], reference.keys[..., :width, :]
        ).item()


def _bank_setup(monkeypatch, prefixes=(12, 23, 5), seed=7, **config):
    language = _language()
    # The banks feed the dense masked path here; the gathered arm is tested below.
    monkeypatch.setattr(language, "_GATHERED_BATCH_DISABLED", True, raising=False)
    cfg = _tiny_text_config(**config)
    attention = language.Qwen4ExpAttention(cfg)
    mx.eval(attention.parameters())
    return language, _BankPair(monkeypatch, language, attention, cfg, prefixes, seed)


def _pooled_blocks(monkeypatch, language):
    """Count the blocks pooled through the shared pooling helper."""

    pooled = []
    original = language.pool_completed_index_keys

    def counting(*args, **kwargs):
        out = original(*args, **kwargs)
        pooled.append(int(out.shape[1]))
        return out

    monkeypatch.setattr(language, "pool_completed_index_keys", counting)
    return pooled


def _ragged_rollback(retained, window):
    """What mlx_vlm's vector rollback does for per-row accepted counts."""

    def apply(cache):
        keep = max(retained)
        if window - keep:
            cache.trim(window - keep)
        padding = [keep - value for value in retained]
        if any(padding):
            cache.prepare(right_padding=padding)
            cache.finalize()

    return apply


def _assert_bank_kept(pair):
    """The batch change kept the bank, with one entry per row."""

    bank = pair.fast._pooled_bank
    assert bank is not None
    assert len(bank.blocks) == int(pair.fast.offset.shape[0])


@pytest.mark.parametrize("positions", ["none", "mrope"])
def test_batch_banks_match_fresh_row_caches_through_a_running_batch(
    monkeypatch, positions
):
    language, pair = _bank_setup(monkeypatch)
    for _ in range(3):
        pair.step(positions=positions)
    # A Lightning MTP verify window, then ragged acceptance.
    pair.step(length=3, target_verify=True, positions=positions)
    pair.both(_ragged_rollback([3, 1, 2], 3))
    _assert_bank_kept(pair)
    for _ in range(2):
        pair.step(positions=positions)
    pair.step(length=3, target_verify=True, positions=positions)
    pair.both(_ragged_rollback([1, 2, 1], 3))
    _assert_bank_kept(pair)
    pair.step(positions=positions)
    # Rows keep their banks through rollback, reorder, drop, join and trim.
    pair.both(lambda cache: cache.filter(mx.array([2, 0, 1])))
    _assert_bank_kept(pair)
    pair.step(positions=positions)
    pair.both(lambda cache: cache.filter(mx.array([1, 2, 0])))
    pair.step(positions=positions)
    # The longest row (the smallest left padding) leaves: the rest shift left.
    pair.both(lambda cache: cache.filter(mx.array([0, 2])))
    _assert_bank_kept(pair)
    for _ in range(2):
        pair.step(positions=positions)
    # A new request joins.
    joiner = _BankPair(monkeypatch, language, pair.attention, pair.config, (17,), 3)
    pair.fast.extend(joiner.fast)
    pair.reference.extend(joiner.reference)
    pair.assert_same_state()
    _assert_bank_kept(pair)
    for _ in range(3):
        pair.step(positions=positions)
    # A plain trim, then different tokens in the trimmed columns.
    pair.both(lambda cache: cache.trim(2))
    _assert_bank_kept(pair)
    for _ in range(2):
        pair.step(positions=positions)
    _assert_bank_kept(pair)


def test_batch_banks_pool_only_new_blocks(monkeypatch):
    language, pair = _bank_setup(monkeypatch, prefixes=(40, 57, 31))
    pair.step()  # first step pools every row's history
    pooled = _pooled_blocks(monkeypatch, language)
    monkeypatch.setattr(language, "_BATCH_ROW_BANKS_ENABLED", True)
    batch = 3
    for _ in range(8):
        x = mx.random.normal((batch, 1, pair.config.hidden_size))
        mask = language._create_qwen3_5_attention_mask(x, pair.fast)
        mx.eval(pair.attention(x, mask=mask, cache=pair.fast))
    # Eight one-token steps complete at most four blocks per row (ratio 2).
    assert pooled and sum(pooled) <= batch * 4
    assert all(width <= 1 for width in pooled)


def test_batch_bank_rollback_repools_the_block_it_cut(monkeypatch):
    language, pair = _bank_setup(monkeypatch, prefixes=(21, 30))
    pair.step()
    pair.step(length=3, target_verify=True)
    banks = list(pair.fast._pooled_bank.blocks)
    pair.both(_ragged_rollback([1, 3], 3))
    clamped = list(pair.fast._pooled_bank.blocks)
    assert clamped[0] < banks[0] and clamped[1] == banks[1]
    pair.step()


def test_batch_bank_dropped_when_raw_bank_is_reassigned(monkeypatch):
    language, pair = _bank_setup(monkeypatch)
    pair.step()
    assert pair.fast._pooled_bank is not None
    pair.fast.state = pair.fast.state
    assert pair.fast._pooled_bank is None
    pair.reference.state = pair.reference.state
    pair.step()


def test_batch_bank_bytes_are_counted(monkeypatch):
    language, pair = _bank_setup(monkeypatch)
    before = pair.fast.nbytes
    pair.step()
    banks = pair.fast._pooled_bank.keys.nbytes
    assert banks and pair.fast.nbytes >= before + banks


def test_batch_banks_match_at_the_served_shape(monkeypatch):
    """ratio 4 / top-k 512 as served: the native decode selection applies."""

    language, pair = _bank_setup(
        monkeypatch,
        prefixes=(2100, 2600, 1900),
        seed=5,
        budget=2048,
        ratio=4,
        max_positions=8192,
    )
    for _ in range(3):
        pair.step()
    pair.step(length=4, target_verify=True)
    pair.both(_ragged_rollback([2, 4, 1], 4))
    for _ in range(2):
        pair.step()


def test_batch_banks_stay_exact_through_right_padded_prefill(monkeypatch):
    """Batched prompt processing right-pads the shorter prompt: prepare()
    runs before the chunks are appended and finalize() rolls the padding into
    left padding after the last one. Blocks pooled over that padding must not
    survive the roll."""

    language, pair = _bank_setup(monkeypatch, prefixes=(4, 4))
    lengths = (23, 9)
    width = max(lengths)
    prompts = [mx.random.normal((1, n, pair.config.hidden_size)) for n in lengths]
    padded = mx.concatenate(
        [mx.pad(p, [(0, 0), (0, width - p.shape[1]), (0, 0)]) for p in prompts]
    )
    caches = []
    for enabled in (True, False):
        monkeypatch.setattr(language, "_BATCH_ROW_BANKS_ENABLED", enabled)
        cache = language.BatchQSAKVCache([0, 0])
        cache.prepare(lengths=list(lengths), right_padding=[width - n for n in lengths])
        for start in range(0, width, 6):
            chunk = padded[:, start : start + 6]
            mask = language._create_qwen3_5_attention_mask(chunk, cache)
            mx.eval(pair.attention(chunk, mask=mask, cache=cache))
        cache.finalize()
        caches.append(cache)
    pair.fast, pair.reference = caches
    assert pair.fast._pooled_bank is not None
    pair.assert_same_state()
    for _ in range(4):
        pair.step()
    pair.step(length=3, target_verify=True)
    pair.both(_ragged_rollback([2, 1], 3))
    for _ in range(2):
        pair.step()


# budget 8 / ratio 2 -> sparse once a row holds more than 4 complete blocks
# (>= 10 tokens). The 5-token row stays below the crossover.
_GATHER_PREFIXES = (12, 23, 5)


class _GatherPair:
    """One attention layer and the same batch twice: gathered (fast) and the
    dense masked path (reference)."""

    def __init__(self, monkeypatch, prefixes=_GATHER_PREFIXES, seed=7, **config):
        self.monkeypatch = monkeypatch
        self.language = _language()
        self.config = _tiny_text_config(**config)
        self.attention = self.language.Qwen4ExpAttention(self.config)
        mx.eval(self.attention.parameters())
        mx.random.seed(seed)
        self.inputs = [
            mx.random.normal((1, n, self.config.hidden_size)) for n in prefixes
        ]
        self.fast = self.language.BatchQSAKVCache.merge(self.rows())
        self.reference = self.language.BatchQSAKVCache.merge(self.rows())
        self.calls = []
        original = self.language.Qwen4ExpAttention._gathered_batch

        def counted(attention, *args, **kwargs):
            self.calls.append(args[0].shape[1])
            return original(attention, *args, **kwargs)

        monkeypatch.setattr(self.language.Qwen4ExpAttention, "_gathered_batch", counted)

    def rows(self):
        rows = []
        for prefix in self.inputs:
            row = self.language.QSAKVCache()
            mx.eval(self.attention(prefix, mask="causal", cache=row))
            rows.append(row)
        return rows

    def forward(self, cache, x, gathered, target_verify=False, positions="none"):
        self.monkeypatch.setattr(
            self.language, "_GATHERED_BATCH_DISABLED", not gathered
        )
        batch, length = x.shape[:2]
        mask = self.language._create_qwen3_5_attention_mask(x, cache)
        position_ids = None
        if positions == "mrope":
            position_ids = mx.broadcast_to(
                cache.offset[None, :, None] + mx.arange(length)[None, None],
                (3, batch, length),
            )
        out = self.attention(
            x,
            mask=mask,
            cache=cache,
            position_ids=position_ids,
            target_verify=target_verify,
        )
        mx.eval(out)
        return out

    def step(self, length=1, target_verify=False, positions="none", tol=2e-5):
        batch = self.fast.offset.shape[0]
        x = mx.random.normal((batch, length, self.config.hidden_size))
        before = len(self.calls)
        actual = self.forward(self.fast, x, True, target_verify, positions)
        assert len(self.calls) == before + 1, "the gathered batch arm did not run"
        expected = self.forward(self.reference, x, False, target_verify, positions)
        assert len(self.calls) == before + 1
        assert (
            actual.shape == expected.shape == (batch, length, self.config.hidden_size)
        )
        assert mx.allclose(actual, expected, rtol=tol, atol=tol).item()
        self.assert_same_state()
        return actual

    def both(self, fn):
        fn(self.fast)
        fn(self.reference)
        self.assert_same_state()

    def assert_same_state(self):
        fast, reference = self.fast, self.reference
        assert fast._idx == reference._idx
        assert fast.index_offset == reference.index_offset
        assert fast.offset.tolist() == reference.offset.tolist()
        assert fast.left_padding.tolist() == reference.left_padding.tolist()
        for a, b in zip(fast.state[1:], reference.state[1:]):
            assert mx.array_equal(a, b).item()
        width = fast._idx
        for a, b in ((fast.keys, reference.keys), (fast.values, reference.values)):
            assert mx.array_equal(a[..., :width, :], b[..., :width, :]).item()


@pytest.mark.parametrize("positions", ["none", "mrope"])
def test_batch_gather_decode_verify_and_rollback_match_the_dense_path(
    monkeypatch, positions
):
    pair = _GatherPair(monkeypatch)
    for _ in range(3):
        pair.step(positions=positions)
    pair.step(length=3, target_verify=True, positions=positions)
    pair.both(_ragged_rollback([3, 1, 2], 3))
    for _ in range(2):
        pair.step(positions=positions)
    pair.step(length=4, target_verify=True, positions=positions)
    pair.both(_ragged_rollback([1, 4, 2], 4))
    pair.both(lambda cache: cache.filter(mx.array([1, 2])))
    for _ in range(2):
        pair.step(positions=positions)
    assert pair.fast._omlx_last_prefill_gathered is True


@pytest.mark.parametrize("length", [1, 3])
def test_batch_gather_reads_at_most_budget_plus_tail_keys(monkeypatch, length):
    pair = _GatherPair(monkeypatch)
    widths = []
    original = mx.fast.scaled_dot_product_attention

    def tracked(queries, keys, values, **kwargs):
        widths.append(int(keys.shape[2]))
        return original(queries, keys, values, **kwargs)

    for _ in range(2):
        pair.step()
    batch = len(_GATHER_PREFIXES)
    x = mx.random.normal((batch, length, pair.config.hidden_size))
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", tracked)
    pair.forward(pair.fast, x, True, target_verify=length > 1)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", original)
    # budget 8 + tail 1, never the padded width (> 25 here).
    assert widths and max(widths) <= 8 + 1


def test_batch_gather_row_does_not_depend_on_its_batch_mates(monkeypatch):
    pair = _GatherPair(monkeypatch, seed=5)
    singles = pair.rows()
    x = mx.random.normal((len(_GATHER_PREFIXES), 1, pair.config.hidden_size))
    batched = pair.forward(pair.fast, x, True)
    for i, single in enumerate(singles):
        alone = pair.attention(x[i : i + 1], cache=single)
        assert mx.allclose(batched[i : i + 1], alone, rtol=2e-5, atol=2e-5).item()


def test_batch_gather_served_shape_matches_the_dense_path(monkeypatch):
    """ratio 4 / top-k 512 as served: the native selection and decode kernels."""

    pair = _GatherPair(
        monkeypatch,
        prefixes=(2100, 2600, 1900),
        seed=5,
        budget=2048,
        ratio=4,
        max_positions=8192,
    )
    for _ in range(3):
        pair.step(tol=5e-5)
    pair.step(length=4, target_verify=True, tol=5e-5)
    pair.both(_ragged_rollback([2, 4, 1], 4))
    for _ in range(2):
        pair.step(tol=5e-5)


def _long_qsa_pair(monkeypatch, join, lengths):
    config = _tiny_text_config(budget=16, ratio=4, max_positions=1024)
    config.head_dim = 256
    config.indexer_head_dim = 128
    config.rope_parameters.update(partial_rotary_factor=0.25, mrope_section=[11, 11, 10])
    attention = language.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    mx.eval(attention.parameters())
    rows = []
    for seed, length in enumerate(lengths, 1):
        row = language.QSAKVCache()
        x = mx.random.normal((1, length, config.hidden_size), key=mx.random.key(seed))
        mx.eval(attention(x.astype(mx.bfloat16), mask="causal", cache=row))
        rows.append(row)

    reference = language.BatchQSAKVCache.merge(rows)
    monkeypatch.setattr(language, "_select_per_thread", lambda blocks: None)
    monkeypatch.setattr(language, "batched_rows_attention", lambda *args, **kw: None)
    if join == "merge":
        batch = language.BatchQSAKVCache.merge(rows)
    else:
        batch = rows[0].to_batch([0])
        for row in rows[1:]:
            batch.extend(row.to_batch([0]))

    return config, attention, rows, reference, batch


def test_long_qsa_dispatch_keeps_unpadded_rows(monkeypatch):
    config, attention, _, dense, batch = _long_qsa_pair(
        monkeypatch, "extend", (79, 71, 11)
    )
    x = mx.random.normal((3, 2, config.hidden_size), key=mx.random.key(89))
    x = x.astype(mx.bfloat16)
    expected = attention(x, cache=dense, target_verify=True)
    seen = []

    def dispatch(iq, pooled, q, keys, values, pads, width, **kwargs):
        assert isinstance(keys, tuple) and isinstance(values, tuple)
        seen.append((pads, width, [row.offset for row in batch._independent.rows]))
        for row, k, v in zip(batch._independent.rows, keys, values, strict=True):
            assert k is row.keys and v is row.values
        return qsa_batch_rows.batched_rows_attention(
            iq, pooled, q, keys, values, pads, width, **kwargs
        )

    monkeypatch.setattr(language, "batched_rows_attention", dispatch)
    actual = attention(x, cache=batch, target_verify=True)
    assert seen == [([0, 8, 68], 81, [81, 73, 13])]
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("join", ["merge", "extend"])
def test_long_qsa_rows_beyond_the_separate_gather_stay_dense(monkeypatch, join):
    config, attention, _, reference, batch = _long_qsa_pair(
        monkeypatch, join, (79, 71, 68, 73, 75)
    )
    assert batch._independent is None
    x = mx.random.normal((5, 2, config.hidden_size), key=mx.random.key(97))
    x = x.astype(mx.bfloat16)
    expected = attention(x, cache=reference, target_verify=True)
    actual = attention(x, cache=batch, target_verify=True)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("join", ["merge", "extend"])
def test_long_qsa_survivors_reorder_and_rejoin(monkeypatch, join):
    config, attention, rows, reference, batch = _long_qsa_pair(
        monkeypatch, join, (79, 71, 68, 73)
    )
    assert batch._independent is not None
    for i, row in enumerate(rows):
        assert np.shares_memory(
            np.asarray(batch.extract(i).keys.view(mx.uint16)),
            np.asarray(row.keys.view(mx.uint16)),
        )

    def verify(width):
        count = len(batch.offset)
        x = mx.random.normal(
            (count, width, config.hidden_size), key=mx.random.key(width)
        )
        x = x.astype(mx.bfloat16)
        expected = attention(x, cache=reference, target_verify=True)
        actual = attention(x, cache=batch, target_verify=True)
        assert mx.array_equal(actual, expected).item()
        assert batch._independent is not None
        assert batch._idx == reference._idx
        assert batch.left_padding.tolist() == reference.left_padding.tolist()
        assert batch.offset.tolist() == reference.offset.tolist()
        for i in range(count):
            for a, b in zip(
                batch.extract(i).state, reference.extract(i).state, strict=True
            ):
                assert mx.array_equal(a, b).item()

    verify(3)
    for cache in (batch, reference):
        cache.trim_right([3, 0, 1, 2])
        cache.filter(mx.array([3, 1, 2]))
    verify(1)
    for cache in (batch, reference):
        cache.trim_right([1, 2, 0])
        cache.extend(rows[2].to_batch([0]))
    verify(1)
    for cache in (batch, reference):
        cache.filter(mx.array([2, 0]))
    verify(3)


def test_long_qsa_join_existing_batches_without_packing(monkeypatch):
    _, _, rows, _, left = _long_qsa_pair(monkeypatch, "merge", (76, 68))
    right = language.BatchQSAKVCache.merge(rows[::-1])
    left.trim_right([3, 0])
    right.trim_right([1, 2])
    combined = language.BatchQSAKVCache.merge([left, right])
    assert left._independent is not None and right._independent is not None
    left.extend(right)
    assert right._independent is not None
    for cache in (combined, left):
        assert cache._independent is not None
        assert cache.offset.tolist() == [73, 68, 67, 74]
        for i, row in enumerate(rows + rows[::-1]):
            extracted = cache.extract(i)
            assert np.shares_memory(
                np.asarray(extracted.values.view(mx.uint16)),
                np.asarray(row.values.view(mx.uint16)),
            )


def test_long_qsa_empty_filter_drops_rows(monkeypatch):
    _, _, _, _, empty = _long_qsa_pair(monkeypatch, "merge", (79, 72, 65))
    empty.filter(mx.array([], dtype=mx.int32))
    assert empty.offset.size == empty.index_keys.shape[0] == 0
    assert empty.state[0][0].shape[0] == 0


@pytest.mark.parametrize("join", ["merge", "extend", "short_first"])
def test_mixed_qsa_keeps_long_rows_until_last_long_exit(monkeypatch, join):
    config, attention, rows, reference, _ = _long_qsa_pair(
        monkeypatch, "merge", (79, 73, 11, 16)
    )
    monkeypatch.setattr(
        language, "_select_per_thread", lambda blocks: 1 if blocks < 18 else None
    )
    merge = language.BatchQSAKVCache.merge
    if join == "merge":
        batch = merge(rows)
    elif join == "extend":
        batch = merge(rows[:2])
        for row in rows[2:]:
            batch.extend(row.to_batch([0]))
    else:
        batch = merge(rows[2:])
        assert batch._independent is None
        batch.extend(merge(rows[:2]))
        batch.filter(mx.array([2, 3, 0, 1]))

    assert batch._independent is not None
    assert np.shares_memory(
        np.asarray(batch.extract(0).keys.view(mx.uint16)),
        np.asarray(rows[0].keys.view(mx.uint16)),
    )
    for width in (3, 1):
        x = mx.random.normal((4, width, config.hidden_size), key=mx.random.key(width))
        x = x.astype(mx.bfloat16)
        expected = attention(x, cache=reference, target_verify=True)
        actual = attention(x, cache=batch, target_verify=True)
        assert mx.array_equal(actual, expected).item()
        if width == 3:
            for cache in (batch, reference):
                cache.trim_right([2, 1, 0, 2])
    for cache in (batch, reference):
        cache.filter(mx.array([3, 0, 2]))
    assert batch._independent is not None
    for cache in (batch, reference):
        cache.filter(mx.array([0, 2]))
    assert batch._independent is None
    assert batch.offset.tolist() == reference.offset.tolist()
    for i in range(2):
        for a, b in zip(
            batch.extract(i).state, reference.extract(i).state, strict=True
        ):
            assert mx.array_equal(a, b).item()


def test_single_token_verify_after_unequal_rollback(monkeypatch):
    config, attention, _, reference, batch = _long_qsa_pair(
        monkeypatch, "extend", (65, 55)
    )
    for cache in (batch, reference):
        cache.trim_right([3, 0])

    x = mx.random.normal((2, 1, config.hidden_size), key=mx.random.key(3))
    x = x.astype(mx.bfloat16)
    expected = attention(x, cache=reference, target_verify=True)
    actual = attention(x, cache=batch, target_verify=True)
    assert mx.array_equal(actual, expected).item()
    assert batch._independent is not None
    assert batch.left_padding.tolist() == [3, 10]
    assert batch._idx == 66
    assert batch.offset.tolist() == [63, 56]
    for i in (0, 1):
        for a, b in zip(
            batch.extract(i).state, reference.extract(i).state, strict=True
        ):
            assert mx.array_equal(a, b).item()


@pytest.mark.parametrize(
    "join, lengths", [("merge", (64, 64)), ("merge", (65, 64)), ("extend", (65, 64))]
)
def test_long_qsa_rows_reuse_kv_and_match_gather_after_rollback(
    monkeypatch, join, lengths
):
    config, attention, rows, reference, batch = _long_qsa_pair(
        monkeypatch, join, lengths
    )

    def memory(array):
        return np.asarray(array.view(mx.uint16))

    for i, row in enumerate(rows):
        (extracted,) = scheduler._detach_finished_row([batch.extract(i)])
        assert np.shares_memory(memory(extracted.keys), memory(row.keys))
        assert np.shares_memory(memory(extracted.values), memory(row.values))

    first = mx.ones((2, 1, config.hidden_size), dtype=mx.bfloat16)
    expected = attention(first, cache=reference, target_verify=True)
    actual = attention(first, cache=batch, target_verify=True)
    assert mx.array_equal(actual, expected).item()
    generator = SimpleNamespace(_generation_batch=SimpleNamespace(prompt_cache=[batch]))
    scheduler._eval_cache_layer(batch)
    assert batch._independent is not None
    assert scheduler._eval_generation_batch_cache(generator) == 8
    assert batch._independent is not None

    for step in range(6):
        x = mx.random.normal((2, 3, config.hidden_size), key=mx.random.key(step))
        x = x.astype(mx.bfloat16)
        expected = attention(x, mask="causal", cache=reference, target_verify=True)
        actual = attention(x, mask="causal", cache=batch, target_verify=True)
        assert mx.array_equal(actual, expected).item()
        for cache in (batch, reference):
            cache.trim_right([2, 0])
    assert batch._independent is not None
    for i in (0, 1):
        for a, b in zip(batch.extract(i).state, reference.extract(i).state):
            assert mx.array_equal(a, b).item()
    held = batch.extract(0)
    for cache in (batch, reference):
        cache.filter(mx.array([1]))
    assert batch.left_padding.tolist() == reference.left_padding.tolist()
    for a, b in zip(batch.extract(0).state, reference.extract(0).state):
        assert mx.array_equal(a, b).item()
    last = batch.extract(0)
    keys, values = last.keys, last.values
    (detached,) = scheduler._detach_finished_row([last])
    assert detached.keys is keys and detached.values is values
    for a, b in zip(detached.state, reference.extract(0).state):
        assert mx.array_equal(a, b).item()
    assert held.offset == lengths[0] + 7
    assert tuple(row.offset for row in rows) == lengths


def test_batch_gather_eligibility_fails_closed(monkeypatch):
    pair = _GatherPair(monkeypatch)
    language, attention, cache = pair.language, pair.attention, pair.fast
    monkeypatch.setattr(language, "_GATHERED_BATCH_DISABLED", False)
    batch = len(_GATHER_PREFIXES)
    decode = mx.zeros((batch, 1, pair.config.hidden_size))
    marker = language._create_qwen3_5_attention_mask(decode, cache)

    def paddings(
        x=decode, mask=marker, c=cache, positions=None, embeddings=None, verify=False
    ):
        return attention._gathered_batch_paddings(
            x, mask, c, positions, embeddings, verify
        )

    assert paddings() == cache.left_padding.tolist()
    # Narrow non-verify windows stay dense, exactly as for a batch-one row.
    narrow = mx.zeros((batch, 3, pair.config.hidden_size))
    assert paddings(x=narrow, mask=None) is None
    window_mask = language._create_qwen3_5_attention_mask(narrow, cache)
    assert paddings(x=narrow, mask=window_mask, verify=True)
    assert paddings(verify=True) is None
    # A caller-supplied mask of another shape (or an additive one) keeps its
    # meaning on the dense path; so do multimodal embeddings.
    assert paddings(x=narrow, mask=window_mask[..., 1:], verify=True) is None
    assert paddings(x=narrow, mask=window_mask.astype(mx.float16), verify=True) is None
    assert paddings(mask=mx.ones((batch, 1, 1, cache._idx + 1), dtype=mx.bool_)) is None
    assert paddings(embeddings=(mx.zeros((1,)), mx.zeros((1,)))) is None
    # Prefill-width windows keep the dense path.
    wide = mx.zeros(
        (batch, language._GATHERED_BATCH_MAX_QUERY + 1, pair.config.hidden_size)
    )
    assert paddings(x=wide, mask=None, verify=True) is None
    # Row-exact verify keeps its own arms.
    monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: True)
    assert paddings(x=narrow, mask=window_mask, verify=True) is None
    monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: False)
    # Singleton caches belong to the batch-one arms.
    assert paddings(x=decode[:1], mask=None, c=language.QSAKVCache()) is None
    # A misaligned indexer bank cannot be sliced per row.
    cache.index_offset = cache._idx - 1
    assert paddings() is None


def test_batch_gather_rows_below_the_crossover_keep_the_dense_path(monkeypatch):
    pair = _GatherPair(monkeypatch, prefixes=(5, 3))
    monkeypatch.setattr(pair.language, "_GATHERED_BATCH_DISABLED", False)
    x = mx.zeros((2, 1, pair.config.hidden_size))
    mask = pair.language._create_qwen3_5_attention_mask(x, pair.fast)
    assert (
        pair.attention._gathered_batch_paddings(x, mask, pair.fast, None, None, False)
        is None
    )


_SINGLE_ROW_ARMS = (
    "_gathered_text_decode",
    "_gathered_text_prefill",
    "_row_exact_gathered_verify",
    "_row_exact_masked_verify",
    "_gathered_batch",
    "_masked_decode",
    "_fused_rows",
)


def _recorded(arms, name, call=None):
    call = call or getattr(language.Qwen4ExpAttention, name)

    def recorded(*args, **kwargs):
        arms.append(name)
        return call(*args, **kwargs)

    return recorded


class _GenerationRows:
    model = None
    _ROWS = (
        "uids",
        "tokens",
        "samplers",
        "logits_processors",
        "max_tokens",
        "stop_sequences",
        "_next_logprobs",
        "_token_context",
        "_num_tokens",
        "_matchers",
    )

    def __init__(self, layers, uid):
        self.prompt_cache = layers
        for name in self._ROWS:
            setattr(self, name, [])
        self.add(uid)

    def add(self, uid):
        for name in self._ROWS:
            getattr(self, name).append(uid if name == "uids" else None)
        self._next_tokens = mx.zeros((len(self.uids),), mx.uint32)


@pytest.mark.parametrize("keep", [0, 1], ids=["first", "joined"])
@pytest.mark.parametrize(
    "kv, separate, media",
    [
        ("bfloat16", False, False),
        ("float16", False, False),
        ("affine8", False, False),
        ("affine4", False, False),
        ("bfloat16", True, False),
        ("float16", True, False),
        ("bfloat16", False, True),
    ],
)
def test_row_left_after_a_late_join_runs_as_a_singleton(
    monkeypatch, kv, separate, media, keep
):
    apply_mlx_lm_mtp_patch()
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    linear_cache = importlib.import_module("mlx_vlm.models.qwen4_exp.cache").ArraysCache
    dtype = mx.float16 if kv == "float16" else mx.bfloat16
    bits = {"affine8": 8, "affine4": 4}.get(kv)
    if separate:
        config = _tiny_text_config(budget=16, ratio=4, max_positions=1024)
        config.head_dim, config.indexer_head_dim = 256, 128
        config.rope_parameters.update(
            partial_rotary_factor=0.25, mrope_section=[11, 11, 10]
        )
        monkeypatch.setattr(language, "_select_per_thread", lambda blocks: None)
        monkeypatch.setattr(language, "batched_rows_attention", lambda *a, **k: None)
    else:
        config = _tiny_text_config()
        config.hidden_size = config.head_dim = config.ple_embed_dim = 64
        config.indexer_head_dim = 16
        config.rope_parameters = {
            "rope_type": "default",
            "mrope_section": [4, 2, 2],
            "rope_theta": 10_000,
            "partial_rotary_factor": 0.25,
        }
    mx.random.seed(23)
    attention = language.Qwen4ExpAttention(config)
    attention.set_dtype(dtype)
    mx.eval(attention.parameters())
    width = config.hidden_size

    def new_row(x, positions=None):
        if bits is None:
            row = language.QSAKVCache()
        else:
            row = language.QSAQuantizedKVCache(group_size=64, bits=bits)
        mx.eval(attention(x, mask="causal", cache=row, position_ids=positions))
        return row

    def new_linear(state):
        layer = linear_cache(size=2)
        layer[0], layer[1] = (mx.array(a) for a in state)
        return layer

    arms = []
    for name in _SINGLE_ROW_ARMS:
        if hasattr(language.Qwen4ExpAttention, name):
            monkeypatch.setattr(language.Qwen4ExpAttention, name, _recorded(arms, name))
    monkeypatch.setattr(
        language._VERIFIER,
        "_attention",
        _recorded(arms, "dense verify", language._VERIFIER._attention),
    )

    def run(x, cache, verify=False, positions=None):
        arms.clear()
        mask = language._create_qwen3_5_attention_mask(x, cache)
        out = attention(
            x, mask=mask, cache=cache, target_verify=verify, position_ids=positions
        )
        mx.eval(out)
        return out, list(arms) or ["dense"]

    def same(a, b):
        (out_a, arms_a), (out_b, arms_b) = a, b
        assert arms_a == arms_b
        assert mx.allclose(out_a, out_b, rtol=1e-3, atol=1e-3).item()

    prefix = mx.random.normal((1, 65, width)).astype(dtype)
    linear_state = (mx.random.normal((1, 2, 3)), mx.random.normal((1, 4)))
    alone = new_row(prefix)
    batch = _GenerationRows([new_linear(linear_state), new_row(prefix)], "long")
    batch._omlx_row_store_start = lambda uid, banks: 0
    for joined in (43, 37) if keep else (11, 7):
        x = mx.random.normal((1, joined, width)).astype(dtype)
        image = media and joined in (43, 11)
        positions = None
        if image:
            n = mx.arange(joined)
            positions = mx.stack([n, n // 2, n % 2])[:, None].astype(mx.int32)
        joiner_state = (mx.zeros((1, 2, 3)), mx.zeros((1, 4)))
        joiner = [new_linear(joiner_state), new_row(x, positions)]
        offsets = [alone.offset, joined]
        if keep:
            alone, linear_state = new_row(x, positions), joiner_state
        batch.prompt_cache = [
            scheduler._extend_cache_layer(a, b)
            for a, b in zip(batch.prompt_cache, joiner)
        ]
        batch.add("short")
        del joiner
        if separate:
            assert (batch.prompt_cache[1]._independent is not None) == (
                kv == "bfloat16"
            )
        step = mx.random.normal((2, 1, width)).astype(dtype)
        positions = None
        if media:
            at = mx.array(offsets, dtype=mx.int32)[:, None]
            positions = mx.broadcast_to(at, (3, 2, 1))
        run(step, batch.prompt_cache[1], positions=positions)
        run(step[keep : keep + 1], alone)
        survivor = batch.uids[keep]
        finished = GenerationBatch.extract_cache(batch, 1 - keep)
        before = [
            np.array(a.astype(mx.float32))
            for _, a in tree_flatten(finished[1].state)
        ]
        GenerationBatch.filter(batch, [keep])
        assert batch.uids == [survivor]
        linear, layer = batch.prompt_cache

        x = mx.random.normal((1, 1, width)).astype(dtype)
        same(run(x, layer), run(x, alone))
        for row_exact in (True, False):
            monkeypatch.setattr(
                language, "_row_exact_verify_armed", lambda armed=row_exact: armed
            )
            x = mx.random.normal((1, 3, width)).astype(dtype)
            same(run(x, layer, verify=True), run(x, alone, verify=True))
        monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: False)

        assert type(layer) is type(alone)
        assert layer.offset == alone.offset
        if not media:
            for (_, a), (_, b) in zip(
                tree_flatten(layer.state), tree_flatten(alone.state), strict=True
            ):
                assert a.shape == b.shape
                assert mx.allclose(a, b, rtol=1e-3, atol=1e-3).item()
        assert type(linear) is linear_cache
        assert all(mx.array_equal(a, b).item() for a, b in zip(linear, linear_state))
        stored = [c.extract(0) for c in batch.prompt_cache]
        assert type(stored[1]) is type(alone) and stored[1].offset == alone.offset
        after = [a for _, a in tree_flatten(finished[1].state)]
        for a, b in zip(after, before, strict=True):
            assert np.array_equal(np.array(a.astype(mx.float32)), b)

    monkeypatch.setattr(type(layer), "step", 32)
    layer.state = layer.state
    for _ in range(4):
        run(mx.random.normal((1, 32, width)).astype(dtype), layer)
        keys = layer.keys if bits is None else layer.keys[0]
        assert keys.shape[2] <= layer.offset + 2 * layer.step


def test_decode_block_selection_reuses_one_kernel_across_tail_lengths(monkeypatch):
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_VALIDATED", set())
    blocks = 2080 // RATIO
    scores = mx.array(_head_scores(blocks, "normal", 7).reshape(1, 4, 1, blocks))
    for tail in (0, 1, 2, RATIO - 1):
        key_len = blocks * RATIO + tail
        actual = qsa_fast.decode_block_selection_mask(
            scores,
            head_dim=HEAD_DIM,
            key_tokens=key_len,
            compress_ratio=RATIO,
            block_topk=TOPK,
        )
        _require_selection(actual)
        assert mx.array_equal(actual, _official_mask(scores, key_len)).item()
    assert len(qsa_fast._DECODE_SELECT_VALIDATED) == 1


def _make_stub_metal_kernel():
    def _stub(*, output_shapes, output_dtypes, **_kwargs):
        return [
            mx.zeros(shape, dtype=dtype)
            for shape, dtype in zip(output_shapes, output_dtypes)
        ]

    return _stub


def test_two_pass_blocks_rows_uses_64_at_1024_keys_on_s_class(monkeypatch):
    real_gpu_class = qsa_fast._gpu_class()
    monkeypatch.setattr(qsa_fast, "_gpu_class", lambda: "s")
    assert qsa_fast._two_pass_blocks_rows(8, 1023) is None
    assert qsa_fast._two_pass_blocks_rows(8, 1024) == 64
    assert qsa_fast._two_pass_blocks_rows(8, 1025) == 128
    assert qsa_fast._two_pass_blocks_rows(8, 8192) == 128
    assert qsa_fast._two_pass_blocks_rows(8, 8193) == 256

    if not mx.metal.is_available():
        return
    monkeypatch.setattr(qsa_fast, "_DECODE_SDPA_DISABLED", False)
    rows, kv_heads, query_heads, head_dim = 2, 2, 16, 256
    scale = head_dim**-0.5

    def call_at(past_len):
        n_last = past_len + rows
        mx.random.seed(past_len)
        q = mx.random.normal((1, query_heads, rows, head_dim)).astype(mx.bfloat16)
        k = mx.random.normal((1, kv_heads, n_last, head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((1, kv_heads, n_last, head_dim)).astype(mx.bfloat16)
        masks = mx.ones((rows, n_last), dtype=mx.bool_)
        gate = mx.sigmoid(
            mx.random.normal((1, rows, query_heads * head_dim))
        ).astype(mx.bfloat16)
        out = qsa_fast.masked_decode_sdpa_rows(q, k, v, masks, gate, scale, past_len)
        return out, q, k, v, masks, gate

    straddling, *_ = call_at(1023)
    assert straddling is None

    aligned, q, k, v, masks, gate = call_at(1024)
    assert aligned is not None
    refs = []
    for r in range(rows):
        nr = 1024 + r + 1
        row_out = mx.fast.scaled_dot_product_attention(
            q[:, :, r : r + 1],
            k[:, :, :nr],
            v[:, :, :nr],
            scale=scale,
            mask=masks[r : r + 1, :nr].reshape(1, 1, 1, nr),
        )
        refs.append(row_out.transpose(0, 2, 1, 3).reshape(1, 1, -1))
    expected = mx.concatenate(refs, axis=1) * gate
    mx.eval(aligned, expected)
    if real_gpu_class in ("s", "d"):
        assert mx.array_equal(aligned.view(mx.uint16), expected.view(mx.uint16)).item()
    else:
        assert mx.allclose(aligned, expected, rtol=1e-2, atol=1e-2).item()


ROWS_HEADS, ROWS_KV_HEADS, ROWS_DIM, ROWS_INDEX_HEADS = 16, 2, 256, 4


def _rows_inputs(batch, length, width, seed):
    keys = mx.random.split(mx.random.key(seed), 5)
    shapes = (
        (batch, ROWS_INDEX_HEADS, length, HEAD_DIM),
        (batch, width // RATIO, HEAD_DIM),
        (batch, ROWS_HEADS, length, ROWS_DIM),
        (batch, ROWS_KV_HEADS, width, ROWS_DIM),
        (batch, ROWS_KV_HEADS, width, ROWS_DIM),
    )
    return [
        mx.random.normal(shape, key=key).astype(mx.bfloat16)
        for shape, key in zip(shapes, keys)
    ]


def _rows_reference(inputs, paddings, width, topk):
    iq, pk, q, kk, vv = (
        np.array(a.astype(mx.float32), dtype=np.float64) for a in inputs
    )
    batch, _, length, _ = q.shape
    group = ROWS_HEADS // ROWS_KV_HEADS
    out = np.zeros((batch, length, ROWS_HEADS, ROWS_DIM))
    for b, pad in enumerate(paddings):
        for row in range(length):
            key_len = width - pad - length + 1 + row
            blocks = key_len // RATIO
            scores = np.maximum(iq[b, :, row] @ pk[b, :blocks].T, 0).sum(0)
            top = np.sort(np.argsort(-scores / np.sqrt(HEAD_DIM), kind="stable")[:topk])
            tokens = pad + np.concatenate(
                [
                    (top[:, None] * RATIO + np.arange(RATIO)).ravel(),
                    np.arange(blocks * RATIO, key_len),
                ]
            )
            for h in range(ROWS_HEADS):
                s = kk[b, h // group, tokens] @ q[b, h, row] / np.sqrt(ROWS_DIM)
                e = np.exp(s - s.max())
                out[b, row, h] = (e / e.sum()) @ vv[b, h // group, tokens]
    return out


def _assert_rows_match(out, inputs, paddings, width, topk):
    ref = _rows_reference(inputs, paddings, width, topk)
    got = np.array(out.astype(mx.float32))
    assert got.shape == ref.shape
    assert np.max(np.abs(got - ref) / (np.abs(ref) + 2.0**-6)) <= 2.0**-7


def _rows_attention(inputs, paddings, width, topk):
    return qsa_batch_rows.batched_rows_attention(
        *inputs,
        paddings,
        width,
        compress_ratio=RATIO,
        block_topk=topk,
        scale=ROWS_DIM**-0.5
    )


@pytest.mark.parametrize(
    ("length", "paddings", "width"), [(1, [0, 37, 120], 400), (3, [9, 0], 333)]
)
def test_batched_rows_attention_matches_fp64_reference(length, paddings, width):
    inputs = _rows_inputs(len(paddings), length, width, seed=length)
    out = _rows_attention(inputs, paddings, width, 16)
    assert out is not None
    _assert_rows_match(out, inputs, paddings, width, 16)


def test_batched_rows_attention_skips_selection_past_the_gpu_pipeline_limit():
    paddings, width = [0, 37], 40000
    inputs = _rows_inputs(len(paddings), 1, width, seed=4)
    out = _rows_attention(inputs, paddings, width, TOPK)
    if out is None:
        assert (TOPK, RATIO, 16) in qsa_batch_rows._SELECT_FAILED
        return
    _assert_rows_match(out, inputs, paddings, width, TOPK)


def test_batched_rows_attention_leaves_rows_within_the_block_budget():
    inputs = _rows_inputs(2, 1, 400, seed=3)
    assert _rows_attention(inputs, [0, 400 - 16 * RATIO], 400, 16) is None


@pytest.fixture
def nax_verify():
    if not qsa_fast.qsa_nax.nax_available():
        pytest.skip("requires NAX")
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        yield


@pytest.mark.usefixtures("nax_verify")
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize(
    "window,pads,tails",
    [
        (1, [3, 10], [0, 0]),
        (2, [0, 7, 2314], [3, 0, 1]),
        (8, [1, 0, 266, 1292], [2, 1, 0, 3]),
    ],
)
def test_long_qsa_rows_match_mlx_after_uneven_rollback(
    monkeypatch, window, pads, tails, separate
):
    batch, width = len(pads), 2317
    iq, pool, q, k, v = _rows_inputs(batch, window, width, seed=window)
    visible = mx.array([width - pad - tail for pad, tail in zip(pads, tails)])[:, None]
    visible = visible - mx.arange(window - 1, -1, -1)[None]
    tokens, mask = qsa_fast.batched_causal_block_selection(
        iq,
        pool,
        visible,
        compress_ratio=RATIO,
        block_topk=TOPK,
        indexer_head_dim=HEAD_DIM,
    )
    gather = (tokens + mx.array(pads)[:, None, None]).reshape(batch, 1, -1, 1)

    k = mx.repeat(mx.pad(k, [(0, 0), (0, 0), (3, 17), (0, 0)]), 2, axis=-1)[
        :, :, 3:-17, 1::2
    ]
    v = mx.repeat(v, 2, axis=2)[:, :, 1::2]

    def per_query(bank):
        rows = mx.take_along_axis(bank, gather, axis=2)
        return (
            rows.reshape(batch, ROWS_KV_HEADS, window, -1, ROWS_DIM)
            .transpose(0, 2, 1, 3, 4)
            .reshape(batch * window, ROWS_KV_HEADS, -1, ROWS_DIM)
        )

    scale = ROWS_DIM**-0.5
    reference = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3).reshape(batch * window, ROWS_HEADS, 1, ROWS_DIM),
        per_query(k),
        per_query(v),
        scale=scale,
        mask=mask.reshape(batch * window, 1, 1, -1),
    ).reshape(batch, window, ROWS_HEADS, ROWS_DIM)

    if separate:
        k = tuple(k[i : i + 1, :, pad:] for i, pad in enumerate(pads))
        v = tuple(v[i : i + 1, :, pad:] for i, pad in enumerate(pads))

    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_MAX_PER_THREAD", 0)
    output = qsa_batch_rows.batched_rows_attention(
        iq,
        pool,
        q,
        k,
        v,
        pads,
        width,
        compress_ratio=RATIO,
        block_topk=TOPK,
        scale=scale,
        tails=tails,
    )
    assert output is not None
    assert mx.array_equal(output.view(mx.uint16), reference.view(mx.uint16)).item()


@pytest.mark.usefixtures("nax_verify")
def test_long_qsa_selector_keeps_ties_in_mlx_order():
    blocks = [32769, 32770, 32768, 32768]
    iq = mx.zeros((2, ROWS_INDEX_HEADS, 2, HEAD_DIM), dtype=mx.bfloat16)
    pool = mx.ones((2, max(blocks), HEAD_DIM), dtype=mx.bfloat16)
    reference, _ = qsa_fast.batched_causal_block_selection(
        iq,
        pool,
        mx.array(blocks).reshape(2, 2) * RATIO,
        compress_ratio=RATIO,
        block_topk=TOPK,
        indexer_head_dim=HEAD_DIM,
    )
    selected = qsa_batch_rows.qsa_verify._select_blocks(
        iq, pool, [b * RATIO for b in blocks]
    )
    expected = reference[:, :, : TOPK * RATIO : RATIO] // RATIO
    assert mx.array_equal(selected, expected.reshape(4, TOPK)).item()


@pytest.mark.usefixtures("nax_verify")
def test_long_qsa_single_token_keeps_mlx_rounding_at_cutoff():
    blocks = 32769
    tiny = 2**-24
    bank = np.zeros((2, blocks, HEAD_DIM), dtype=np.float32)
    bank[:, : TOPK - 1] = 1
    bank[:, TOPK - 1, 1:4] = [1, tiny, tiny]
    bank[:, TOPK, :3] = [1, tiny, tiny]
    pooled = mx.array(bank, dtype=mx.bfloat16)
    query = mx.ones((2, ROWS_INDEX_HEADS, 1, HEAD_DIM), dtype=mx.bfloat16)
    ends = [blocks * RATIO] * 2
    tokens, _ = qsa_fast.batched_causal_block_selection(
        query,
        pooled,
        mx.array(ends)[:, None],
        compress_ratio=RATIO,
        block_topk=TOPK,
        indexer_head_dim=HEAD_DIM,
    )
    selected = qsa_batch_rows.qsa_verify._select_blocks(query, pooled, ends)
    assert mx.array_equal(
        selected, tokens[:, 0, : TOPK * RATIO : RATIO] // RATIO
    ).item()


@pytest.mark.usefixtures("nax_verify")
def test_long_qsa_dispatch_uses_completed_blocks_after_padding(monkeypatch):
    width = 131076
    iq = mx.zeros((2, ROWS_INDEX_HEADS, 2, HEAD_DIM), dtype=mx.bfloat16)
    pool = mx.ones((2, width // RATIO, HEAD_DIM), dtype=mx.bfloat16)
    q = mx.zeros((2, ROWS_HEADS, 2, ROWS_DIM), dtype=mx.bfloat16)
    bank = mx.broadcast_to(
        mx.ones((1, 1, 1, ROWS_DIM), dtype=mx.bfloat16),
        (2, ROWS_KV_HEADS, width, ROWS_DIM),
    )

    def run(pad):
        return _rows_attention((iq, pool, q, bank, bank), [pad, width - 3], width, TOPK)

    assert run(1) is None
    actual = run(0)
    assert actual is not None
    assert mx.array_equal(actual, mx.ones((2, 2, ROWS_HEADS, ROWS_DIM), mx.bfloat16)).item()
    monkeypatch.setattr(qsa_fast.qsa_nax, "nax_available", lambda: False)
    assert run(0) is None


def _stock_rollback(retained, window):
    def apply(cache):
        keep = max(retained)
        if window - keep:
            cache.trim(window - keep)
        padding = [keep - value for value in retained]
        if any(padding):
            cache.prepare(right_padding=padding)
            cache.finalize()

    return apply


def _served_rollback(retained, window):
    def apply(cache):
        cache_state._trim_append_caches([cache], retained, window)

    return apply


@pytest.fixture
def rolled(monkeypatch):
    moved = []
    original = kv_roll._roll_logical_prefix

    def counting(x, shifts, length, axis, max_shift=None):
        if max_shift != 0:
            moved.append(x.nbytes * length // x.shape[axis])
        return original(x, shifts, length, axis, max_shift=max_shift)

    language = _language()
    for module in (language, deferred, vlm_batch_kv_capacity):
        monkeypatch.setattr(module, "_roll_logical_prefix", counting)
    return moved


class _Pair:
    def __init__(
        self, monkeypatch, prefixes, seed=7, gathered=True, rolled=None, **config
    ):
        self.monkeypatch = monkeypatch
        self.rolled = [] if rolled is None else rolled
        self.moved = []
        self.step_moved = []
        self.language = _language()
        monkeypatch.setattr(self.language, "_BATCH_ROW_BANKS_ENABLED", True)
        self.gathered = gathered
        self.config = _tiny_text_config(**config)
        self.attention = self.language.Qwen4ExpAttention(self.config)
        mx.eval(self.attention.parameters())
        mx.random.seed(seed)
        self.inputs = [
            mx.random.normal((1, n, self.config.hidden_size)) for n in prefixes
        ]
        self.fast = self.language.BatchQSAKVCache.merge(self.rows())
        self.reference = self.language.BatchQSAKVCache.merge(self.rows())

    def rows(self):
        rows = []
        for prefix in self.inputs:
            row = self.language.QSAKVCache()
            mx.eval(self.attention(prefix, mask="causal", cache=row))
            rows.append(row)
        return rows

    def forward(self, cache, x, target_verify):
        self.monkeypatch.setattr(
            self.language, "_GATHERED_BATCH_DISABLED", not self.gathered
        )
        mask = self.language._create_qwen3_5_attention_mask(x, cache)
        out = self.attention(x, mask=mask, cache=cache, target_verify=target_verify)
        mx.eval(out)
        return out

    def step(self, length=1):
        batch = int(self.fast.offset.shape[0])
        x = mx.random.normal((batch, length, self.config.hidden_size))
        before = len(self.rolled)
        actual = self.forward(self.fast, x, length > 1)
        self.moved.append(sum(self.rolled[before:]))
        self.step_moved.append(self.moved[-1])
        expected = self.forward(self.reference, x, length > 1)
        assert mx.array_equal(actual, expected).item()
        assert self.fast.offset.tolist() == self.reference.offset.tolist()

    def rollback(self, retained, window):
        before = len(self.rolled)
        _served_rollback(retained, window)(self.fast)
        self.moved.append(sum(self.rolled[before:]))
        _stock_rollback(retained, window)(self.reference)
        assert self.fast.offset.tolist() == self.reference.offset.tolist()

    def assert_same_rows(self):
        batch = int(self.fast.offset.shape[0])
        for row in range(batch):
            a, b = self.fast.extract(row), self.reference.extract(row)
            assert a.offset == b.offset
            for x, y in (
                (a.keys, b.keys),
                (a.values, b.values),
                (a.index_keys, b.index_keys),
                (a.index_position_ids, b.index_position_ids),
            ):
                assert mx.array_equal(x, y).item()


def test_deferred_rollbacks_match_the_stock_roll_through_a_running_batch(
    monkeypatch, rolled
):
    rng = random.Random(3)
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15), rolled=rolled)
    for _ in range(2):
        pair.step()
    cycles = deferred_cycles = 0
    for _ in range(24):
        window = rng.choice((2, 3, 4))
        pair.step(length=window)
        retained = [rng.randint(1, window) for _ in range(3)]
        pair.rollback(retained, window)
        if len(set(retained)) > 1:
            cycles += 1
            deferred_cycles += not pair.moved[-1]
        tails = pair.fast.ragged_tails()
        assert tails is None or (min(tails) == 0 and max(tails) <= deferred._MAX_TAIL)
        pair.step()
    assert cycles and deferred_cycles > cycles // 2
    assert not any(pair.step_moved)
    pair.assert_same_rows()


def test_rollback_right_after_a_merge_keeps_the_exact_width_bank(monkeypatch):
    pair = _Pair(monkeypatch, prefixes=(24, 37))
    assert not pair.fast._index_capacity_managed
    for retained in ([1, 2], [2, 1]):
        pair.rollback(retained, 2)
    assert pair.fast.ragged_tails() is None
    assert pair.fast.index_keys.shape[1] == pair.fast.index_offset == pair.fast._idx
    pair.step()
    pair.step(length=3)
    pair.assert_same_rows()


def test_tails_survive_filter_extend_trim_and_state(monkeypatch):
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15))
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3, 2], 3)
    assert pair.fast.ragged_tails() == [2, 0, 1]
    pair.step()
    pair.fast.trim(1)
    pair.reference.trim(1)
    pair.step()
    pair.step(length=2)
    pair.rollback([2, 1, 1], 2)
    for cache in (pair.fast, pair.reference):
        cache.filter(mx.array([2, 0]))
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3], 3)
    assert pair.fast.ragged_tails() == [2, 0]
    joiner = _Pair(monkeypatch, prefixes=(29,), seed=3)
    joiner.step(length=2)
    joiner.rollback([1], 2)
    pair.fast.extend(joiner.fast)
    pair.reference.extend(joiner.reference)
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.step(length=2)
    pair.rollback([1, 2, 2], 2)
    assert pair.fast.ragged_tails() == [1, 0, 0]
    pair.fast.state
    assert pair.fast.ragged_tails() is None
    pair.step()
    pair.assert_same_rows()


def test_other_arms_realign_and_rebuild_the_mask(monkeypatch, rolled):
    pair = _Pair(monkeypatch, prefixes=(24, 37, 15), rolled=rolled)
    pair.step()
    pair.step(length=3)
    pair.rollback([1, 3, 2], 3)
    assert pair.fast.ragged_tails() is not None and not pair.moved[-1]
    pair.gathered = False
    pair.step()
    assert pair.fast.ragged_tails() is None and pair.moved[-1]
    pair.step(length=3)
    pair.rollback([3, 2, 1], 3)
    pair.step(length=2)
    pair.assert_same_rows()


def test_rows_below_the_crossover_realign(monkeypatch):
    pair = _Pair(monkeypatch, prefixes=(5, 3))
    pair.step(length=2)
    pair.rollback([1, 2], 2)
    assert pair.fast.ragged_tails() == [1, 0]
    pair.step()
    assert pair.fast.ragged_tails() is None
    pair.assert_same_rows()


def test_tails_past_the_limit_realign_in_one_roll(monkeypatch, rolled):
    pair = _Pair(monkeypatch, prefixes=(24, 37), rolled=rolled)
    rolls = 0
    for _ in range(deferred._MAX_TAIL + 1):
        pair.step(length=2)
        pair.rollback([1, 2], 2)
        rolls += bool(pair.moved[-1])
    assert rolls == 1 and pair.fast.ragged_tails() is None
    pair.step()
    pair.assert_same_rows()


def test_served_shape_matches_the_stock_roll(monkeypatch, rolled):
    pair = _Pair(
        monkeypatch,
        prefixes=(2100, 2600),
        seed=5,
        budget=2048,
        ratio=4,
        max_positions=8192,
        rolled=rolled,
    )
    pair.step()
    for retained in ([2, 4], [4, 1], [3, 3], [1, 2]):
        pair.step(length=4)
        pair.rollback(retained, 4)
        pair.step()
    assert not any(pair.moved)
    pair.assert_same_rows()


def _model_batch(model, prefixes):
    rows = []
    for prefix in prefixes:
        cache = model.make_cache()
        model(mx.array([prefix], dtype=mx.int32), cache=cache)
        rows.append(cache)
    merged = []
    for layer in zip(*rows):
        if isinstance(layer[0], ArraysCache):
            merged.append(type(layer[0]).merge(list(layer)))
        else:
            merged.append(_language().BatchQSAKVCache.merge(list(layer)))
    return merged


@pytest.mark.parametrize("gathered", [True, False])
def test_model_rollback_cycles_match_the_stock_roll(monkeypatch, rolled, gathered):
    language = _language()
    monkeypatch.setattr(language, "_GATHERED_BATCH_DISABLED", not gathered)
    config = _tiny_config("qwen_sparse_attention")
    config.text_config.ple_layer_ids = []
    mx.random.seed(0)
    model = language.LanguageModel(config.text_config, config)
    mx.eval(model.parameters())
    rng = random.Random(11)
    prefixes = [[rng.randrange(2, 64) for _ in range(n)] for n in (21, 14)]
    fast = _model_batch(model, prefixes)
    reference = _model_batch(model, prefixes)

    def run(cache, tokens, **kwargs):
        out = model(mx.array(tokens, dtype=mx.int32), cache=cache, **kwargs)
        mx.eval(out.logits)
        return out

    def rollback(cache, out, accepted, window, deferred_side):
        if deferred_side:
            model.rollback_speculative_cache(cache, out.gdn_states, accepted, window)
            return
        trim_right = language.BatchQSAKVCache.trim_right
        del language.BatchQSAKVCache.trim_right
        try:
            model.rollback_speculative_cache(cache, out.gdn_states, accepted, window)
        finally:
            language.BatchQSAKVCache.trim_right = trim_right

    deferred_rollbacks = 0
    for accepted in ([2, 0], [0, 1], [1, 2], [2, 2], [0, 2]):
        tokens = [[rng.randrange(2, 64) for _ in range(3)] for _ in range(2)]
        outs = [run(cache, tokens, return_hidden=True) for cache in (fast, reference)]
        assert mx.array_equal(outs[0].logits, outs[1].logits).item()
        before = len(rolled)
        rollback(fast, outs[0], accepted, 3, True)
        if len(set(accepted)) > 1 and not rolled[before:]:
            deferred_rollbacks += 1
        rollback(reference, outs[1], accepted, 3, False)
        step = [[rng.randrange(2, 64)] for _ in range(2)]
        a, b = run(fast, step), run(reference, step)
        assert mx.array_equal(a.logits, b.logits).item()
    if gathered:
        assert deferred_rollbacks == 4


@pytest.mark.parametrize("leaves", [0, 1])
def test_decode_pads_follow_the_rows_after_a_join(leaves):
    config = _tiny_config("qwen_sparse_attention")
    text = config.text_config
    text.num_hidden_layers = 3
    text.layer_types = ["linear_attention"] + ["qwen_sparse_attention"] * 2
    text.ple_layer_ids = []
    text.indexer_budget = 4096
    mx.random.seed(0)
    model = _language().LanguageModel(text, config)
    mx.eval(model.parameters())
    rng = random.Random(5)

    def tokens(*lengths):
        return [[rng.randrange(2, 64) for _ in range(n)] for n in lengths]

    rows = tokens(21, 14, 17)
    batch = _model_batch(model, rows)
    block, accepted = tokens(3, 3, 3), [2, 0, 1]
    out = model(mx.array(block), cache=batch, return_hidden=True)
    model.rollback_speculative_cache(batch, out.gdn_states, accepted, 3)
    step = tokens(1, 1, 1)
    mx.eval(model(mx.array(step), cache=batch).logits)
    rows = [r + b[: a + 1] + s for r, b, a, s in zip(rows, block, accepted, step)]
    if leaves:
        for cache in batch:
            cache.filter([0, 2])
        del rows[1]
    rows += tokens(12)
    for cache, extra in zip(batch, _model_batch(model, rows[-1:])):
        cache.extend(extra)
    step = tokens(*[1] * len(rows))
    got = model(mx.array(step), cache=batch).logits
    for row, (prefix, token) in enumerate(zip(rows, step)):
        want = model(mx.array([prefix + token]), cache=model.make_cache()).logits
        assert mx.allclose(got[row, -1], want[0, -1], atol=1e-4, rtol=1e-4).item(), row


@pytest.mark.parametrize("bits", [8, 4])
def test_qsa_quantized_gathered_prefill_decode_and_batch_parity(
    monkeypatch, bits
):
    monkeypatch.setattr(memory_monitor, "_QWEN4_GATHERED_MIN_QUERY_TOKENS", 2)
    config = _tiny_text_config()
    config.hidden_size = config.head_dim = config.ple_embed_dim = 64
    config.indexer_head_dim = 16
    config.rope_parameters = {
        "rope_type": "default",
        "mrope_section": [4, 2, 2],
        "rope_theta": 10_000,
        "partial_rotary_factor": 0.25,
    }

    mx.random.seed(23)
    attention = language.Qwen4ExpAttention(config)
    attention.update(tree_map(lambda w: w.astype(mx.bfloat16), attention.parameters()))
    mx.eval(attention.parameters())

    prefix = mx.random.normal((1, 14, 64)).astype(mx.bfloat16)
    step1 = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    tol = 0.01 if bits == 8 else 0.08

    q_cache = language.QSAQuantizedKVCache(group_size=64, bits=bits)
    fp_cache = language.QSAKVCache()
    q_prefill = attention(prefix, mask="causal", cache=q_cache)
    fp_prefill = attention(prefix, mask="causal", cache=fp_cache)
    mx.eval(q_prefill, fp_prefill)
    assert q_cache._omlx_last_prefill_gathered is True
    assert mx.max(mx.abs((q_prefill - fp_prefill).astype(mx.float32))).item() < tol

    assert attention._gathered_text_decode_eligible(
        step1, "causal", q_cache, None, None, False
    )
    q_dec = attention(step1, mask="causal", cache=q_cache)
    fp_dec = attention(step1, mask="causal", cache=fp_cache)
    mx.eval(q_dec, fp_dec)
    assert mx.max(mx.abs((q_dec - fp_dec).astype(mx.float32))).item() < tol

    q_cache2 = language.QSAQuantizedKVCache(group_size=64, bits=bits)
    mx.eval(
        attention(
            mx.random.normal((1, 11, 64)).astype(mx.bfloat16),
            mask="causal",
            cache=q_cache2,
        )
    )
    batch_cache = language.QSAQuantizedKVCache.merge(
        [q_cache.extract(0), q_cache2.extract(0)]
    )
    assert (
        qwen35_verify_attention.verify_attention(
            mx.zeros((2, 4, 2, 64), dtype=mx.bfloat16),
            batch_cache.keys,
            batch_cache.values,
            cache=batch_cache,
            scale=0.125,
            mask="causal",
        )
        is None
    )
    single = q_cache.extract(0)
    for step in (mx.random.normal((2, 1, 64)), mx.random.normal((1, 1, 64))):
        step = step.astype(mx.bfloat16)
        mask = language._create_qwen3_5_attention_mask(step, batch_cache)
        assert (
            attention._gathered_batch_paddings(step, mask, batch_cache, None, None, False)
            == batch_cache.left_padding.tolist()
        )
        out = attention(step, mask=mask, cache=batch_cache)
        ref = attention(step[:1], mask="causal", cache=single)
        mx.eval(out, ref)
        assert mx.array_equal(out[:1], ref).item()
        batch_cache.filter(mx.array([0]))


@pytest.mark.parametrize("bits", [8, 4])
def test_qwen4_qsa_quantized_native_sparse_gqa_parity(bits, monkeypatch):
    if not (
        attn_fast.is_native_available()
        and attn_fast.has_symbol("sparse_gqa_attention")
    ):
        pytest.skip("native sparse_gqa_attention extension not built")

    mx.random.seed(123 + bits)
    queries = mx.random.normal((1, 16, 32, 256)).astype(mx.bfloat16)
    kv_shape = (1, 2, 2112, 256)
    q_k = tuple(mx.quantize(mx.random.normal(kv_shape).astype(mx.bfloat16), 64, bits))
    q_v = tuple(mx.quantize(mx.random.normal(kv_shape).astype(mx.bfloat16), 64, bits))
    iq = mx.random.normal((1, 32, 4, 128)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 2112, 128)).astype(mx.bfloat16)
    ipos = mx.arange(2112, dtype=mx.int32)[None]
    kw = dict(
        num_query_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        compress_ratio=4,
        token_budget=2048,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, pos: x,
        kv_group_size=64,
        kv_bits=bits,
    )
    fn = qsa_fast.contiguous_causal_gathered_qsa
    native_out = fn(queries, q_k, q_v, iq, ik, ipos, **kw)
    monkeypatch.setattr(qsa_fast, "_NATIVE_QSA_MAIN_DISABLED", True)
    portable_out = fn(queries, q_k, q_v, iq, ik, ipos, **kw)
    mx.eval(native_out, portable_out)
    assert mx.max(mx.abs((native_out - portable_out).astype(mx.float32))).item() < 0.02


def _quantized_qsa_attention(budget, seed, mrope_section, **sizes):
    cfg = dataclasses.replace(
        _tiny_text_config(budget=budget, ratio=4, max_positions=4096),
        hidden_size=128,
        indexer_n_heads=4,
        rope_parameters={
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": mrope_section,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000,
        },
        **sizes,
    )
    mx.random.seed(seed)
    attn = language.Qwen4ExpAttention(cfg)
    attn.set_dtype(mx.bfloat16)
    mx.eval(attn.parameters())
    return attn, cfg.hidden_size


@pytest.mark.parametrize("bits", [4, 8])
def test_qwen4_quantized_batch_left_padded_decode_masks_padding(bits, monkeypatch):
    attn, hidden = _quantized_qsa_attention(
        2048,
        601 + bits,
        [11, 11, 10],
        num_attention_heads=24,
        head_dim=256,
        indexer_head_dim=128,
    )
    rows = []
    for length in (1800, 400):
        cache = language.QSAQuantizedKVCache(group_size=64, bits=bits)
        prompt = mx.random.normal((1, length, hidden)).astype(mx.bfloat16)
        mx.eval(attn(prompt, mask="causal", cache=cache))
        rows.append(cache)
    solo = rows[1].extract(0)
    monkeypatch.setattr(language, "_select_per_thread", lambda _: None)
    batch = language.QSAQuantizedKVCache.merge(rows[:1])
    batch.extend(language.QSAQuantizedKVCache.merge(rows[1:]))
    scheduler._eval_cache_layer(batch)
    assert not batch._omlx_row_local_kv
    assert batch.bits == bits
    step = mx.random.normal((2, 1, hidden)).astype(mx.bfloat16)
    mask = language._create_qwen3_5_attention_mask(step, batch)
    assert mask == "left_padded_decode"
    out = attn(step, mask=mask, cache=batch, position_ids=mx.array([[1800], [400]]))
    ref = attn(step[1:], mask=None, cache=solo, position_ids=mx.array([[400]]))
    mx.eval(out, ref)
    diff = (out[1:] - ref).astype(mx.float32)
    rel_err = mx.linalg.norm(diff) / mx.linalg.norm(ref.astype(mx.float32))
    assert rel_err.item() < 0.01


@pytest.mark.parametrize("bits", [None, 4, 8])
def test_qwen4_mrope_prefill_uses_gathered_path_and_matches_reference(bits):
    attn, hidden = _quantized_qsa_attention(
        32, 701 + (bits or 0), [3, 3, 2], head_dim=64, indexer_head_dim=32
    )
    prefix_len, query_len = 64, 32
    prefix_pos = mx.broadcast_to(
        mx.arange(prefix_len, dtype=mx.int32)[None, None, :], (3, 1, prefix_len)
    )
    q_cache = (
        language.QSAKVCache()
        if bits is None
        else language.QSAQuantizedKVCache(group_size=64, bits=bits)
    )
    attn(
        mx.random.normal((1, prefix_len, hidden)).astype(mx.bfloat16),
        mask="causal",
        cache=q_cache,
        position_ids=prefix_pos,
    )
    ref_cache = q_cache.extract(0)
    mx.eval(q_cache.state, ref_cache.state)

    grid = mx.arange(query_len, dtype=mx.int32)
    img_pos = mx.stack(
        [
            mx.full((query_len,), prefix_len, dtype=mx.int32),
            prefix_len + grid // 4,
            prefix_len + grid % 4,
        ]
    )[:, None]
    img_x = mx.random.normal((1, query_len, hidden)).astype(mx.bfloat16)
    pricing = SimpleNamespace(
        memory_monitor=SimpleNamespace(qwen4_gathered_prefill_route=lambda q, c: True)
    )
    assert Scheduler._qwen4_text_gathered_pricing(
        pricing,
        query_tokens=query_len,
        cache_tokens=prefix_len,
        prompt_cache=[q_cache],
    )

    actual = attn(img_x, mask="causal", cache=q_cache, position_ids=img_pos)
    dense_mask = mx.tril(
        mx.ones((query_len, prefix_len + query_len), dtype=mx.bool_), k=prefix_len
    )
    reference = attn(img_x, mask=dense_mask, cache=ref_cache, position_ids=img_pos)
    mx.eval(actual, reference)
    assert q_cache._omlx_last_prefill_gathered is True
    diff = (actual - reference).astype(mx.float32)
    rel_err = mx.linalg.norm(diff) / mx.linalg.norm(reference.astype(mx.float32))
    assert rel_err.item() < 1e-2


@pytest.mark.parametrize("tight", [False, True])
def test_detach_releases_shared_qsa_index_banks_layer_by_layer(monkeypatch, tight):
    normal = scheduler._RESTORE_POOL_FLUSH_BYTES
    budget = 3 * normal
    monkeypatch.setattr(scheduler, "get_max_working_set_bytes", lambda: budget)
    monkeypatch.setattr(mx, "get_active_memory", lambda: normal + int(tight))

    layers = []
    for i in range(3):
        cache = language.QSAKVCache()
        cache._omlx_row_local_kv = True
        cache.state = (
            mx.zeros((1, 2, 64, 256)),
            mx.ones((1, 2, 64, 256)),
            mx.full((2, 64, 128), i, dtype=mx.bfloat16)[:1],
            mx.arange(128).reshape(2, 64)[:1],
        )
        mx.eval(cache.state)
        layers.append(cache)

    original = [layer._index_keys for layer in layers]
    released = []

    def record(limit):
        replaced = sum(c._index_keys is not a for c, a in zip(layers, original))
        released.append((replaced, limit))

    monkeypatch.setattr(
        scheduler.BlockAwarePrefixCache, "_flush_restore_pool_if_over", record
    )
    detached = scheduler._detach_finished_row(layers)
    limit = layers[0].index_keys.nbytes if tight else normal
    assert released == [(i, limit) for i in range(1, 4)]
    for i, layer in enumerate(detached):
        assert mx.all(layer.index_keys == i).item()

    layers[0]._omlx_row_local_kv = False
    scheduler._eval_cache_layer(layers[0])
    assert released[-1] == (3, normal)


def test_gather_dequant_q8_kv_rows_bit_exact_strided():
    mx.random.seed(11)
    for batch, indices in (
        (1, mx.array([[0, 7, 15, 255, 511, 3]], dtype=mx.int32)),
        (2, mx.array([[0, 9, 128, 510], [5, 19, 300, 511]], dtype=mx.int32)),
        (1, mx.array([[[0, 2, 17, 500], [1, 3, 250, 511]]], dtype=mx.int32)),
    ):
        raw = mx.random.normal((batch, 2, 768, 256)).astype(mx.bfloat16)
        w, s, b = mx.quantize(raw, group_size=64, bits=8, mode="affine")
        strided_kv = (w[..., :512, :], s[..., :512, :], b[..., :512, :])
        actual = qsa_fast._gather_dequant_q8_kv_rows(
            strided_kv, indices, out_dtype=mx.bfloat16
        )
        expected = mx.dequantize(
            *(qsa_fast._gather_kv_rows(p, indices) for p in strided_kv),
            group_size=64,
            bits=8,
            dtype=mx.bfloat16,
        )
        assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_batch_one_token_verify_uses_packed_attention(monkeypatch, bits):
    attention, hidden = _quantized_qsa_attention(
        2048, 58 + bits, [11, 11, 10], head_dim=256, indexer_head_dim=128
    )
    rows = [
        language.QSAQuantizedKVCache(group_size=64, bits=bits),
        language.QSAQuantizedKVCache(group_size=64, bits=bits),
    ]
    lengths = (2101, 55)
    for length, cache in zip(lengths, rows, strict=True):
        prompt = (mx.random.normal((1, length, hidden)) * 0.08).astype(mx.bfloat16)
        mx.eval(attention(prompt, mask="causal", cache=cache))
    sparse_cache = language.BatchQSAQuantizedKVCache.merge(rows)
    dense_cache = language.BatchQSAQuantizedKVCache.merge(rows)
    x = (mx.random.normal((2, 1, hidden)) * 0.08).astype(mx.bfloat16)
    position_ids = mx.broadcast_to(mx.array(lengths)[None, :, None], (3, 2, 1))
    mask = language._create_qwen3_5_attention_mask(x, sparse_cache)
    assert mask == "left_padded_decode"

    monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: False)
    with monkeypatch.context() as m:
        m.setattr(language, "_GATHERED_BATCH_DISABLED", True)
        dense = attention(
            x,
            mask=mask,
            cache=dense_cache,
            position_ids=position_ids,
            target_verify=True,
        )
        mx.eval(dense)

    def _forbid_dense(*args, **kwargs):
        raise AssertionError("one-token batch verify fell back to dense attention")

    monkeypatch.setattr(language._VERIFIER, "_attention", _forbid_dense)
    monkeypatch.setattr(language.Qwen3_5Attention, "__call__", _forbid_dense)
    sparse = attention(
        x,
        mask=mask,
        cache=sparse_cache,
        position_ids=position_ids,
        target_verify=True,
    )
    mx.eval(sparse)

    tol = 0.002 if bits == 8 else 0.02
    assert mx.allclose(sparse, dense, atol=tol, rtol=0.01).item()
    assert sparse_cache.offset.tolist() == [2102, 56]
    assert sparse_cache.index_offset == sparse_cache._idx == 2102


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize(("width", "verify"), [(1, False), (3, True)])
def test_quantized_batch_survivor_matches_singleton_attention(
    monkeypatch, bits, width, verify
):
    attention, hidden = _quantized_qsa_attention(
        2048, 47 + bits, [11, 11, 10], head_dim=256, indexer_head_dim=128
    )
    long_cache = language.QSAQuantizedKVCache(group_size=64, bits=bits)
    short_cache = language.QSAQuantizedKVCache(group_size=64, bits=bits)
    for length, cache in ((2101, long_cache), (29, short_cache)):
        prompt = (mx.random.normal((1, length, hidden)) * 0.08).astype(mx.bfloat16)
        mx.eval(attention(prompt, mask="causal", cache=cache))
    survivor = language.BatchQSAQuantizedKVCache.merge([long_cache, short_cache])
    survivor.filter(mx.array([0]))
    assert survivor.left_padding.tolist() == [0]

    x = (mx.random.normal((1, width, hidden)) * 0.08).astype(mx.bfloat16)
    positions = mx.arange(2101, 2101 + width, dtype=mx.int32)[None, :]
    mask = language._create_qwen3_5_attention_mask(x, survivor)

    def _forbid_dense(*args, **kwargs):
        raise AssertionError("compact survivor fell back to dense attention")

    monkeypatch.setattr(language, "_row_exact_verify_armed", lambda: verify)
    monkeypatch.setattr(language._VERIFIER, "_attention", _forbid_dense)
    monkeypatch.setattr(language.Qwen3_5Attention, "__call__", _forbid_dense)
    single_result = attention(
        x,
        mask="causal",
        cache=long_cache,
        position_ids=positions,
        target_verify=verify,
    )
    batch_result = attention(
        x,
        mask=mask,
        cache=survivor,
        position_ids=mx.broadcast_to(positions, (3, 1, width)),
        target_verify=verify,
    )
    mx.eval(single_result, batch_result)

    assert mx.array_equal(single_result, batch_result).item()
    assert long_cache.offset == survivor._idx == 2101 + width
    assert survivor.index_offset == survivor._idx


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_batch_join_has_capacity_for_first_append(bits):
    mx.random.seed(124 + bits)
    lengths = (2101, 73)
    rows = [
        language.QSAQuantizedKVCache(group_size=64, bits=bits),
        language.QSAQuantizedKVCache(group_size=64, bits=bits),
    ]
    for length, row in zip(lengths, rows, strict=True):
        keys = mx.random.normal((1, 2, length, 256)).astype(mx.bfloat16)
        values = mx.random.normal((1, 2, length, 256)).astype(mx.bfloat16)
        row.update_and_fetch(keys, values)

    host = rows[0].to_batch([0]).kv_cache
    donor = rows[1].to_batch([0]).kv_cache
    host.extend(donor)
    before = host.keys[0].shape[2]
    assert host.offset.tolist() == list(lengths)
    assert host.left_padding.tolist() == [0, lengths[0] - lengths[1]]
    assert host.state[0][0].shape[2] == lengths[0]

    keys = mx.random.normal((2, 2, 1, 256)).astype(mx.bfloat16)
    values = mx.random.normal((2, 2, 1, 256)).astype(mx.bfloat16)
    host.update_and_fetch(keys, values)
    assert host.keys[0].shape[2] == before
    assert host.state[0][0].shape[2] == lengths[0] + 1

    for index, row in enumerate(rows):
        row.update_and_fetch(keys[index : index + 1], values[index : index + 1])
        survivor = host.extract(index)
        assert survivor.offset == lengths[index] + 1
        actual = (*survivor.state[0], *survivor.state[1])
        expected = (*row.state[0], *row.state[1])
        assert all(
            mx.array_equal(left, right).item()
            for left, right in zip(actual, expected, strict=True)
        )
