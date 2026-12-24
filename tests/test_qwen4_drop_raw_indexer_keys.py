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
