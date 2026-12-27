# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dropping historical raw Qwen4 QSA indexer keys."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.cache.type_handlers import (
    Qwen4QSAKVCacheHandler,
    Qwen4QSAQuantizedKVCacheHandler,
    TransformersQSAKVCache,
    TransformersQSAKVCacheHandler,
)
from omlx.memory_monitor import estimate_qwen4_exp_kv_bytes_per_token
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.scheduler import Scheduler, junction_end, system_prefix_end


def _load_qwen4_lang():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as q4_lang

    return q4_lang


class _Tag:
    pass


def _identity_norm(x):
    return x


def _identity_rope(x, pos):
    return x


def test_raw_indexer_keys_evicted_to_rolling_tail_and_trim_semantics():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    cache = q4_lang.QSAKVCache()
    ik = mx.random.normal((1, 8192, 128)).astype(mx.bfloat16)
    pos = mx.arange(8192, dtype=mx.int32)[None]
    cache.update_indexer(ik, pos)
    pooled = cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)
    mx.eval(pooled)

    assert pooled.shape == (1, 2048, 128)
    assert cache.index_keys.shape[1] == cache._raw_tail_tokens
    assert cache._raw_tail_start == 8192 - cache._raw_tail_tokens
    assert cache.indexer_nbytes < (8192 * 128 * 2) // 3

    cache._trim_indexer(8189)
    assert cache.indexer_length == 8189
    assert cache.pooled_index_keys.shape == (1, 2047, 128)

    cache._trim_indexer(256)
    assert cache.indexer_length == 256
    assert cache.pooled_index_keys.shape == (1, 64, 128)
    assert cache.index_keys is None

    with pytest.raises(ValueError, match="unaligned"):
        cache._trim_indexer(253)


def test_qsa_handlers_serialize_slice_concat_and_deserialize_stride4():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    k = mx.random.normal((1, 2, 128, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 128, 64)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 128, 128)).astype(mx.bfloat16)
    pos = mx.arange(128, dtype=mx.int32)[None]

    cache = q4_lang.QSAKVCache()
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    pooled = cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)
    mx.eval(pooled)

    handler = Qwen4QSAKVCacheHandler()
    extracted = handler.extract_state(cache)
    assert len(extracted["states"]) == 3
    assert extracted["pooled_index_keys"].shape == (1, 32, 128)

    s1 = handler.slice_state(extracted, 0, 64)
    s2 = handler.slice_state(extracted, 64, 128)
    assert s1["pooled_index_keys"].shape == (1, 16, 128)
    assert s2["pooled_index_keys"].shape == (1, 16, 128)
    with pytest.raises(ValueError, match="stride-4"):
        handler.slice_state(extracted, 0, 62)

    merged = handler.concatenate_states([s1, s2])
    restored = handler.reconstruct_cache(merged)
    assert restored.offset == 128
    assert restored.indexer_aligned_with(128)
    assert mx.array_equal(restored.pooled_index_keys, pooled).item()

    qcache = cache.to_quantized(group_size=64, bits=4)
    qhandler = Qwen4QSAQuantizedKVCacheHandler()
    qext = qhandler.extract_state(qcache)
    assert len(qext["states"]) == 7
    qrestored = qhandler.reconstruct_cache(qext, qext["meta_state"])
    assert qrestored.offset == 128
    assert qrestored.indexer_aligned_with(128)
    assert mx.array_equal(qrestored.pooled_index_keys, pooled).item()


def test_scheduler_tail_stride_and_memory_estimate():
    q4_lang = _load_qwen4_lang()
    caches = [q4_lang.QSAKVCache()]
    assert Scheduler._cache_tree_sequence_stride(caches[0]) == 4

    req = SimpleNamespace(
        system_prefix_ids=list(range(30)),
        prompt_token_ids=list(range(100)),
        generation_prompt_start=90,
        cached_tokens=0,
    )
    assert system_prefix_end(req, 64, tail_stride=4) == 28
    assert junction_end(req, 50, 64, 16, tail_stride=4) == 48

    cfg = SimpleNamespace(
        model_type="qwen4_exp",
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
    )
    est = estimate_qwen4_exp_kv_bytes_per_token(cfg, caches, 2)
    assert est == pytest.approx(2112.0)


def test_live_unaligned_qsa_cache_serializes_and_slices_blocks():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    k = mx.random.normal((1, 2, 130, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 130, 64)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 130, 128)).astype(mx.bfloat16)
    pos = mx.arange(130, dtype=mx.int32)[None]

    cache = q4_lang.QSAKVCache()
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    pooled = cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)
    mx.eval(cache.state)

    handler = Qwen4QSAKVCacheHandler()
    extracted = handler.extract_state(cache)
    assert extracted["pooled_index_keys"].shape == (1, 32, 128)
    s0 = handler.slice_state(extracted, 0, 64)
    s1 = handler.slice_state(extracted, 64, 128)
    merged = handler.concatenate_states([s0, s1])
    restored = handler.reconstruct_cache(merged)
    assert restored.offset == 128
    assert restored.indexer_aligned_with(128)
    assert mx.array_equal(restored.pooled_index_keys, pooled[:, :32]).item()

    with pytest.raises(ValueError, match="does not match"):
        handler.deserialize_state(extracted["states"])


def test_compress_ratio_2_slice_and_reconstruct():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    k = mx.random.normal((1, 2, 12, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 12, 64)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 12, 16)).astype(mx.bfloat16)
    pos = mx.arange(12, dtype=mx.int32)[None]

    cache = q4_lang.QSAKVCache()
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    pooled = cache.pooled_indexer_keys(2, _identity_norm, _identity_rope, cache_tag=tag)
    mx.eval(pooled)

    handler = Qwen4QSAKVCacheHandler()
    ext = handler.extract_state(cache)
    assert ext["pooled_index_keys"].shape == (1, 6, 16)
    s0 = handler.slice_state(ext, 0, 8)
    s1 = handler.slice_state(ext, 8, 12)
    assert s0["pooled_index_keys"].shape == (1, 4, 16)
    assert s1["pooled_index_keys"].shape == (1, 2, 16)
    restored = handler.reconstruct_cache(handler.concatenate_states([s0, s1]))
    assert restored.offset == 12
    assert mx.array_equal(restored.pooled_index_keys, pooled).item()


def test_qsa_prefix_snapshot_restore_and_to_quantized_multibatch():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    cache = q4_lang.QSAKVCache()
    k = mx.random.normal((2, 2, 10, 64)).astype(mx.bfloat16)
    v = mx.random.normal((2, 2, 10, 64)).astype(mx.bfloat16)
    ik = mx.random.normal((2, 10, 16)).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(10, dtype=mx.int32)[None], (2, 10))
    cache.update_and_fetch(k, v)
    cache.update_indexer(ik, pos)
    cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)

    snap = cache.prefix_cache_snapshot()
    fresh = q4_lang.QSAKVCache()
    fresh.prefix_cache_restore(snap)
    assert fresh.offset == 10
    assert fresh.indexer_aligned_with(10)
    assert mx.array_equal(fresh.index_keys, cache.index_keys).item()

    qcache = cache.to_quantized(group_size=64, bits=4)
    assert qcache.pooled_index_keys.shape == (2, 2, 16)
    assert qcache.index_keys.shape == (2, 10, 16)


def test_batch_qsa_filter_without_raw_tail_and_merge_isolation():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()

    restored = q4_lang.QSAKVCache()
    restored.state = (
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
        mx.ones((1, 32, 16), dtype=mx.bfloat16),
    )

    live = q4_lang.QSAKVCache()
    live.update_and_fetch(
        mx.zeros((1, 2, 100, 64), dtype=mx.bfloat16),
        mx.zeros((1, 2, 100, 64), dtype=mx.bfloat16),
    )
    live.update_indexer(
        mx.full((1, 100, 16), 2.0, dtype=mx.bfloat16),
        mx.arange(100, dtype=mx.int32)[None],
    )
    live.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)

    merged = q4_lang.BatchQSAKVCache.merge([restored, live])
    ext_restored = merged.extract(0)
    assert ext_restored.index_keys is None
    assert ext_restored.indexer_aligned_with(128)
    merged.filter([0])
    assert merged.index_keys is None
    assert merged._raw_tail_start == 128
    assert merged.indexer_aligned_with(128)
    with pytest.raises(ValueError, match="unaligned"):
        merged.trim(1)

    qbatch = q4_lang.BatchQSAQuantizedKVCache([0, 0], group_size=64, bits=4)
    qbatch.update_and_fetch(
        mx.zeros((2, 2, 16, 64), dtype=mx.bfloat16),
        mx.zeros((2, 2, 16, 64), dtype=mx.bfloat16),
    )
    q_live = qbatch.live_arrays()
    assert isinstance(q_live[0], tuple) and isinstance(q_live[1], tuple)

    solo_restored = q4_lang.BatchQSAKVCache([0])
    solo_restored._adopt_singleton_pooled_indexer(restored, 0)
    solo_restored.kv_cache.state = (
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
        mx.array([128], dtype=mx.int32),
        mx.array([0], dtype=mx.int32),
    )
    solo_restored.filter([0])
    assert solo_restored.indexer_aligned_with(128)

    longer = q4_lang.QSAKVCache()
    longer.state = (
        mx.zeros((1, 2, 160, 64), dtype=mx.bfloat16),
        mx.zeros((1, 2, 160, 64), dtype=mx.bfloat16),
        mx.ones((1, 40, 16), dtype=mx.bfloat16),
    )
    b = q4_lang.BatchQSAKVCache.merge([longer, restored])
    b.filter([1])
    assert b.indexer_aligned_with(128)


def test_qsa_reserve_prefill_capacity_does_not_regrow_raw_tail():
    q4_lang = _load_qwen4_lang()
    cache = q4_lang.QSAKVCache()
    cache.update_and_fetch(
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
        mx.zeros((1, 2, 128, 64), dtype=mx.bfloat16),
    )
    cache.update_indexer(
        mx.zeros((1, 128, 16), dtype=mx.bfloat16),
        mx.arange(128, dtype=mx.int32)[None],
    )
    cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=_Tag())
    cache.reserve_index_capacity(16384)
    old_raw = cache.index_keys.shape[1]
    assert cache._restored_index_growth() == 0
    cache.reserve_prefill_capacity(16384)
    assert cache.index_keys.shape[1] == old_raw


def test_transformers_qsa_cache_trim_and_serialize():
    k = mx.arange(1 * 2 * 6 * 4, dtype=mx.float16).reshape(1, 2, 6, 4)
    v = mx.arange(1 * 2 * 6 * 4, dtype=mx.float16).reshape(1, 2, 6, 4) + 100
    ik = mx.arange(1 * 6 * 8, dtype=mx.float16).reshape(1, 6, 8)
    pos = mx.broadcast_to(mx.arange(6, dtype=mx.int32)[None, None, :], (1, 3, 6))

    cache = TransformersQSAKVCache(k, v, ik, pos)
    assert cache.is_trimmable() is True
    assert cache.offset == 6
    assert cache.trim(0) == 0
    assert cache.offset == 6

    assert cache.trim(1) == 1
    assert cache.offset == 5
    assert cache.keys.shape == (1, 2, 5, 4)
    assert cache.values.shape == (1, 2, 5, 4)
    assert cache.index_keys.shape == (1, 5, 8)
    assert cache.index_position_ids.shape == (1, 3, 5)
    assert mx.array_equal(cache.keys, k[:, :, :5]).item()
    assert mx.array_equal(cache.index_position_ids, pos[:, :, :5]).item()

    handler = TransformersQSAKVCacheHandler()
    serialized = handler.serialize_state(cache)
    assert handler.get_state_seq_len_from_tuple(serialized) == 5

    assert cache.trim(10) == 5
    assert cache.offset == 0
    assert cache.state == (None, None, None, None)
    assert cache.trim(1) == 0


def test_sparse_rows_and_batch_takes_rows_with_restored_pooled_state():
    q4_lang = _load_qwen4_lang()
    config = q4_lang.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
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
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    mx.random.seed(5)
    attention = q4_lang.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    mx.eval(attention.parameters())

    key_len = 2052
    keys = mx.random.normal((1, 2, key_len, 256)).astype(mx.bfloat16)
    values = mx.random.normal((1, 2, key_len, 256)).astype(mx.bfloat16)
    index_keys = mx.random.normal((1, key_len, 128)).astype(mx.bfloat16)
    past_positions = mx.arange(key_len, dtype=mx.int32)[None]

    live = q4_lang.QSAKVCache()
    live.update_and_fetch(keys, values)
    live.update_indexer(index_keys, past_positions)
    pooled = live.pooled_indexer_keys(
        4, attention.indexer.k_layernorm, attention.indexer._apply_rope, cache_tag=attention.indexer
    )
    mx.eval(pooled)

    restored = q4_lang.QSAKVCache()
    restored.state = (keys, values, pooled)
    assert restored._index_keys is None
    assert attention._reads_blocks_in_place(restored) is True

    x = mx.random.normal((1, 1, config.hidden_size)).astype(mx.bfloat16)
    positions = mx.array([[key_len]], dtype=mx.int32)
    assert attention._sparse_rows_ready(x, None, restored, positions, None, False) is True
    out_restored = attention(x, cache=restored, position_ids=positions)
    out_live = attention(x, cache=live, position_ids=positions)
    mx.eval(out_restored, out_live)
    assert mx.array_equal(out_restored, out_live).item()
    assert restored.offset == key_len + 1
    assert restored.indexer_aligned_with(key_len + 1)

    batch_cache = q4_lang.BatchQSAKVCache.merge([restored])
    assert batch_cache._raw_tail_start > 0
    assert (
        batch_cache.takes_rows(mx.bfloat16, mx.array([key_len + 1], dtype=mx.int32))
        is True
    )


def test_qsa_wide_copy_trim_atomic_failure_and_unaligned_state_roundtrip():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    n = 2001
    kv = mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16)
    ik = mx.random.normal((1, n, 32)).astype(mx.bfloat16)
    pos = mx.arange(n, dtype=mx.int32)[None]

    cache = q4_lang.QSAKVCache()
    cache.update_and_fetch(kv, kv)
    cache.update_indexer(ik, pos)
    cache.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)

    restored = q4_lang.QSAKVCache()
    restored.state = cache.state
    assert restored.offset == n
    assert restored.indexer_aligned_with(n)
    assert mx.array_equal(restored.pooled_index_keys, cache.pooled_index_keys).item()

    qcache = cache.to_quantized(group_size=64, bits=4)
    qrestored = q4_lang.QSAQuantizedKVCache(group_size=64, bits=4)
    qrestored.state = qcache.state
    assert qrestored.offset == n
    assert qrestored.indexer_aligned_with(n)

    with pytest.raises(ValueError, match="unaligned"):
        cache.trim(1500)
    assert cache.offset == n
    assert cache._index_offset == n
    assert cache._pooled_index_offset == n // 4

    with pytest.raises(ValueError, match="unaligned"):
        qcache.trim(1500)
    assert qcache.offset == n
    assert qcache._index_offset == n

    assert cache.trim(511) == 511
    assert cache.offset == n - 511
    assert cache.indexer_aligned_with(n - 511)


def test_batch_qsa_takes_rows_append_rows_after_eviction_and_restore():
    q4_lang = _load_qwen4_lang()
    tag = _Tag()
    n = 1500
    kv = mx.random.normal((2, 2, n, 16)).astype(mx.bfloat16)
    ik = mx.random.normal((2, n, 32)).astype(mx.bfloat16)
    pos = mx.broadcast_to(mx.arange(n, dtype=mx.int32)[None], (2, n))

    batch = q4_lang.BatchQSAKVCache([0, 0])
    batch.update_and_fetch(kv, kv)
    batch.update_indexer(ik, pos)
    batch.pooled_indexer_rows([0, 0], 4, _identity_norm, _identity_rope, cache_tag=tag)
    assert batch._raw_tail_start > 0

    with pytest.raises(ValueError, match="unaligned"):
        batch.trim(1201)
    assert batch.size() == n
    assert batch.index_offset == n

    step_pos = mx.array([n, n + 1, n, n + 1], dtype=mx.int32)
    assert batch.takes_rows(mx.bfloat16, step_pos) is True
    layout = packed_rows.RowLayout(
        mx.array([0, 0, 1, 1], dtype=mx.int32),
        mx.array([0, 1, 0, 1], dtype=mx.int32),
        requests=2,
        cap=2,
    )
    step_k = mx.random.normal((4, 2, 16)).astype(mx.bfloat16)
    step_v = mx.random.normal((4, 2, 16)).astype(mx.bfloat16)
    step_ik = mx.random.normal((4, 32)).astype(mx.bfloat16)
    batch.append_rows(step_k, step_v, step_ik, step_pos, layout)
    assert batch.index_offset == n + 2
    assert batch.indexer_aligned_with(n + 2)

    restored_rows = []
    for r in range(2):
        rc = q4_lang.QSAKVCache()
        rc.state = (
            kv[r : r + 1],
            kv[r : r + 1],
            batch.pooled_index_keys[r : r + 1],
        )
        restored_rows.append(rc)
    restored_batch = q4_lang.BatchQSAKVCache.merge(restored_rows)
    assert restored_batch._index_keys is None
    assert restored_batch.takes_rows(mx.bfloat16, step_pos) is True
    restored_batch.append_rows(step_k, step_v, step_ik, step_pos, layout)
    assert restored_batch.index_offset == n + 2
    assert restored_batch.indexer_aligned_with(n + 2)
    p_live = batch.pooled_indexer_rows(
        [0, 0], 4, _identity_norm, _identity_rope, cache_tag=tag
    )
    p_rest = restored_batch.pooled_indexer_rows(
        [0, 0], 4, _identity_norm, _identity_rope, cache_tag=tag
    )
    mx.eval(p_live, p_rest)
    assert mx.array_equal(p_live, p_rest).item()


def test_dense_indexer_defers_pooling_and_materializes_on_serialize():
    q4_lang = _load_qwen4_lang()
    config = q4_lang.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=1,
        num_attention_heads=16,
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
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [3, 3, 2],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    mx.random.seed(7)
    attention = q4_lang.Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)
    mx.eval(attention.parameters())

    cache = q4_lang.QSAKVCache()
    x = mx.random.normal((1, 128, config.hidden_size)).astype(mx.bfloat16)
    attention(x, mask="causal", cache=cache)
    assert cache._pooled_index_keys is None
    assert cache._raw_tail_start == 0

    handler = Qwen4QSAKVCacheHandler()
    extracted = handler.extract_state(cache)
    assert extracted["pooled_index_keys"] is not None
    assert extracted["pooled_index_keys"].shape == (1, 32, 128)
    restored = handler.reconstruct_cache(extracted)
    assert restored.offset == 128
    assert restored.indexer_aligned_with(128)
