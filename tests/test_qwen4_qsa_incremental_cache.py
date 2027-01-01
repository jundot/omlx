"""Exactness and lifecycle tests for incremental Qwen4 QSA block caching."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import importlib
import io
import math

import mlx.core as mx
import pytest

from omlx import scheduler
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.mlx_lm_mtp import prompt_priming
from tests.test_mistral_large5 import _run_rounds
from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")


def _identity_rope(x, position_ids):
    del position_ids
    return x


def _append(cache, raw_keys, start, stop):
    length = stop - start
    keys = raw_keys[:, start:stop, :4].reshape(1, 1, length, 4)
    values = (keys + 1).astype(keys.dtype)
    cache.update_and_fetch(keys, values)
    cache.update_indexer(
        raw_keys[:, start:stop],
        mx.arange(start, stop, dtype=mx.int32)[None],
    )


def test_qsa_kv_and_raw_index_buffers_grow_geometrically_with_logical_views():
    cache = language.QSAKVCache()
    raw = mx.arange(8194 * 8, dtype=mx.float32).reshape(1, 8194, 8)

    _append(cache, raw, 0, 2050)
    kv_backing = cache.keys
    index_backing = cache._index_keys
    assert cache.keys.shape[2] == 8192
    assert cache._index_keys.shape[1] == 8192
    assert cache.index_keys.shape == (1, 2050, 8)

    _append(cache, raw, 2050, 4098)
    assert cache.keys is kv_backing
    assert cache._index_keys is index_backing
    assert cache.state[0].shape[2] == 4098
    assert cache.state[2].shape[1] == 4098

    _append(cache, raw, 4098, 8194)
    assert cache.keys.shape[2] == 16384
    assert cache._index_keys.shape[1] == 16384
    assert cache.state[0].shape[2] == 8194
    assert cache.state[2].shape[1] == 8194
    assert language.QSAQuantizedKVCache.step == 8192
    assert language.QSAQuantizedKVCache.geometric_growth is True


def test_mtp_prefix_snapshot_detaches_only_the_retained_qsa_rows():
    cache = language.QSAKVCache()
    raw = mx.arange(8194 * 8, dtype=mx.float32).reshape(1, 8194, 8)
    _append(cache, raw, 0, 8194)
    pooled = cache.pooled_indexer_keys(4, lambda x: x, _identity_rope, cache_tag=cache)
    length = 8191
    (snapshot,) = prompt_priming._cache_at_offset([cache], length)
    compact_pooled = snapshot.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=cache
    )

    logical_bytes = sum(x.nbytes for x in snapshot.state) + compact_pooled.nbytes
    assert snapshot.nbytes == logical_bytes
    assert mx.array_equal(compact_pooled, pooled[:, : length // 4]).item()
    assert mx.array_equal(snapshot.state[0], cache.state[0][..., :length, :]).item()
    assert mx.array_equal(snapshot.state[1], cache.state[1][..., :length, :]).item()
    assert mx.array_equal(snapshot.state[2], cache.state[2][:, :length]).item()
    assert mx.array_equal(snapshot.state[3], cache.state[3][..., :length]).item()


def test_qsa_pooled_bank_survives_cache_deepcopy():
    class _Indexer:
        def __init__(self):
            self._compiled_apply = {3: mx.compile(lambda x: x + 1)}

    cache = language.QSAKVCache()
    raw = mx.sin(mx.arange(13 * 8, dtype=mx.float32)).reshape(1, 13, 8)
    _append(cache, raw, 0, 13)
    indexer = _Indexer()
    pooled = cache.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=indexer
    )
    mx.eval(pooled)

    cloned = copy.deepcopy(cache)
    norm_calls = []

    def tracked_norm(x):
        norm_calls.append(int(x.shape[1]))
        return x

    cloned_pooled = cloned.pooled_indexer_keys(
        4, tracked_norm, _identity_rope, cache_tag=indexer
    )
    mx.eval(cloned_pooled)
    assert mx.array_equal(cloned_pooled, pooled).item()
    assert norm_calls == []


@pytest.mark.parametrize("chunks", [(2048, 2048, 2048), (2050, 2048, 2047)])
def test_completed_qsa_blocks_match_one_shot_and_only_compute_new_suffix(chunks):
    total = sum(chunks)
    raw = mx.sin(mx.arange(total * 8, dtype=mx.float32)).reshape(1, total, 8)
    incremental = language.QSAKVCache()
    block_calls = []

    def tracked_norm(x):
        block_calls.append(int(x.shape[1]))
        return x * mx.array(1.25, dtype=x.dtype)

    start = 0
    for length in chunks:
        stop = start + length
        incremental.update_indexer(
            raw[:, start:stop],
            mx.arange(start, stop, dtype=mx.int32)[None],
        )
        actual = incremental.pooled_indexer_keys(
            4,
            tracked_norm,
            _identity_rope,
            cache_tag=tracked_norm,
        )
        start = stop

    calls_before_noop = list(block_calls)
    cached_again = incremental.pooled_indexer_keys(
        4,
        tracked_norm,
        _identity_rope,
        cache_tag=tracked_norm,
    )
    assert block_calls == calls_before_noop
    assert block_calls == [512, 512, 512]

    one_shot = qsa_fast.pool_completed_index_keys(
        raw,
        mx.arange(total, dtype=mx.int32)[None],
        compress_ratio=4,
        index_key_norm=lambda x: x * mx.array(1.25, dtype=x.dtype),
        apply_index_rope=_identity_rope,
    )
    mx.eval(actual, cached_again, one_shot)
    assert mx.array_equal(actual, one_shot).item()
    assert mx.array_equal(cached_again, one_shot).item()


@pytest.mark.parametrize("chunks", [(8, 8, 8), (6, 7, 12)])
def test_gathered_qsa_one_shot_and_incremental_appends_are_exact(chunks, monkeypatch):
    total = sum(chunks)
    mx.random.seed(431)
    queries = mx.random.normal((1, 4, total, 8)).astype(mx.float16)
    keys = mx.random.normal((1, 2, total, 8)).astype(mx.float16)
    values = mx.random.normal((1, 2, total, 8)).astype(mx.float16)
    index_queries = mx.random.normal((1, total, 3, 8)).astype(mx.float16)
    index_keys = mx.random.normal((1, total, 8)).astype(mx.float16)
    positions = mx.arange(total, dtype=mx.int32)[None]
    kwargs = dict(
        num_query_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        indexer_head_dim=8,
        compress_ratio=4,
        token_budget=8,
        index_key_norm=lambda x: x,
        apply_index_rope=_identity_rope,
        query_chunk=3,
    )
    monkeypatch.setattr(qsa_fast, "_native_indexer_scores", lambda *a, **k: None)

    expected = qsa_fast.contiguous_causal_gathered_qsa(
        queries,
        keys,
        values,
        index_queries,
        index_keys,
        positions,
        **kwargs,
    )

    cache = language.QSAKVCache()
    outputs = []
    start = 0
    for length in chunks:
        stop = start + length
        cache.update_indexer(index_keys[:, start:stop], positions[:, start:stop])
        pooled = cache.pooled_indexer_keys(
            4,
            kwargs["index_key_norm"],
            kwargs["apply_index_rope"],
            cache_tag=kwargs["index_key_norm"],
        )
        outputs.append(
            qsa_fast.contiguous_causal_gathered_qsa(
                queries[:, :, start:stop],
                keys[:, :, :stop],
                values[:, :, :stop],
                index_queries[:, start:stop],
                cache.index_keys,
                cache.index_position_ids,
                pooled_index_keys=pooled,
                **kwargs,
            )
        )
        start = stop
    actual = mx.concatenate(outputs, axis=1)
    mx.eval(actual, expected)
    assert mx.array_equal(actual, expected).item()


def test_qsa_ephemeral_pool_rebuilds_after_restore_extract_and_trim():
    cache = language.QSAKVCache()
    raw = mx.sin(mx.arange(13 * 8, dtype=mx.float32)).reshape(1, 13, 8)
    _append(cache, raw, 0, 13)
    pooled = cache.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=cache
    )
    mx.eval(pooled)
    assert cache._pooled_index_offset == 3
    assert len(cache.state) == 4

    restored = language.QSAKVCache()
    restored.prefix_cache_restore(cache.prefix_cache_snapshot())
    assert restored._pooled_index_keys is None
    restored_pool = restored.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=restored
    )

    extracted = cache.extract(0)
    assert extracted._pooled_index_keys is None
    extracted_pool = extracted.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=extracted
    )
    mx.eval(restored_pool, extracted_pool, pooled)
    assert mx.array_equal(restored_pool, pooled).item()
    assert mx.array_equal(extracted_pool, pooled).item()

    assert cache.trim(3) == 3
    # trim keeps the pooled blocks below the new complete count (10 // 4 = 2)
    # and only clamps the pooled frontier; the tail is re-pooled lazily.
    assert cache._pooled_index_keys is not None
    assert cache._pooled_index_offset == 2
    replacement = mx.cos(mx.arange(3 * 8, dtype=mx.float32)).reshape(1, 3, 8)
    _append(cache, mx.concatenate([raw[:, :10], replacement], axis=1), 10, 13)
    rebuilt = cache.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=cache
    )
    expected = qsa_fast.pool_completed_index_keys(
        cache.index_keys,
        cache.index_position_ids,
        compress_ratio=4,
        index_key_norm=lambda x: x,
        apply_index_rope=_identity_rope,
    )
    mx.eval(rebuilt, expected)
    assert mx.array_equal(rebuilt, expected).item()


@pytest.mark.parametrize("cache_type", ["QSAKVCache", "QSAQuantizedKVCache"])
def test_evaluating_qsa_state_leaves_no_lazy_pooled_bank(cache_type):
    cache = getattr(language, cache_type)()
    cache.update_indexer(mx.ones((1, 8, 8)), mx.arange(8, dtype=mx.int32)[None])
    cache.pooled_indexer_keys(4, lambda x: x, _identity_rope, cache_tag=cache)
    mx.eval(cache.state)
    graph = io.StringIO()
    mx.export_to_dot(graph, cache._pooled_index_keys)
    assert "rectangle" not in graph.getvalue()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_portable_qsa_flattened_gemm_is_exactly_the_broadcast_reference(dtype):
    mx.random.seed(909)
    queries = mx.random.normal((1, 7, 4, 128)).astype(dtype)
    pooled = mx.random.normal((1, 19, 128)).astype(dtype)
    broadcast = queries.astype(mx.float32) @ pooled[:, None].astype(
        mx.float32
    ).swapaxes(-1, -2)
    expected = mx.sum(mx.maximum(broadcast, 0), axis=-2) / math.sqrt(128)
    actual = qsa_fast._portable_indexer_scores(queries, pooled, 128)
    mx.eval(actual, expected)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("bits", [4, 8])
def test_mtp_prefix_snapshot_detaches_quantized_qsa_rows(bits):
    cache = language.QSAQuantizedKVCache(group_size=64, bits=bits)
    raw = (
        mx.sin(mx.arange(8194 * 64, dtype=mx.float32))
        .reshape(1, 8194, 64)
        .astype(mx.bfloat16)
    )
    for start, stop in ((0, 4096), (4096, 8194)):
        length = stop - start
        keys = mx.broadcast_to(
            raw[:, start:stop, :].reshape(1, 1, length, 64), (1, 1, length, 64)
        )
        values = (keys + 1).astype(mx.bfloat16)
        cache.update_and_fetch(keys, values)
        cache.update_indexer(
            raw[:, start:stop, :8],
            mx.arange(start, stop, dtype=mx.int32)[None],
        )

    pooled = cache.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=cache
    )
    length = 8191
    (snapshot,) = prompt_priming._cache_at_offset([cache], length)
    assert type(snapshot) is language.QSAQuantizedKVCache
    assert (snapshot.group_size, snapshot.bits, snapshot.offset) == (
        64,
        bits,
        length,
    )
    compact_pooled = snapshot.pooled_indexer_keys(
        4, lambda x: x, _identity_rope, cache_tag=cache
    )
    assert mx.array_equal(compact_pooled, pooled[:, : length // 4]).item()
    for p_snap, p_orig in zip(snapshot.state[0], cache.state[0]):
        assert mx.array_equal(p_snap, p_orig[..., :length, :]).item()
    for p_snap, p_orig in zip(snapshot.state[1], cache.state[1]):
        assert mx.array_equal(p_snap, p_orig[..., :length, :]).item()
    assert mx.array_equal(snapshot.state[2], cache.state[2][:, :length]).item()
    assert mx.array_equal(snapshot.state[3], cache.state[3][..., :length]).item()

    snap_k0 = mx.array(snapshot.state[0][0])
    extra_k = mx.ones((1, 1, 2, 64), dtype=mx.bfloat16) * 7
    cache.update_and_fetch(extra_k, extra_k)
    cache.update_indexer(
        mx.ones((1, 2, 8), dtype=mx.bfloat16) * 7,
        mx.arange(8194, 8196, dtype=mx.int32)[None],
    )
    assert snapshot.offset == length
    assert mx.array_equal(snapshot.state[0][0], snap_k0).item()


@pytest.mark.parametrize(
    ("rounds", "kept_turns"), [([[0], [0], [0]], 2), ([[0], [0], [1], [0]], 1)]
)
def test_scheduler_hands_a_finished_qsa_turn_to_the_next_turn(
    tmp_path, monkeypatch, rounds, kept_turns
):
    config = _tiny_config("qwen_sparse_attention")
    config.text_config.vocab_size = config.vocab_size = 128
    config.text_config.max_position_embeddings = 2048
    config.image_token_id, config.video_token_id = 120, 121
    config.vision_start_token_id, config.vision_end_token_id = 118, 119
    mx.random.seed(7)
    model = importlib.import_module("mlx_vlm.models.qwen4_exp").Model(config)
    mx.eval(model.parameters())

    from_blocks, block_rebuilds = _run_rounds(
        model, str(tmp_path / "blocks"), rounds, keep=False
    )

    keep, sizes = scheduler._KeptTurnCache, []

    def weigh(**kept):
        live = [c for c, _ in kept["layers"] if c is not None]
        arrays = [a for _, s in kept["layers"] if s is not None for a in s["state"]]
        arrays += [a for c in live for a in (c.keys, c.values)]
        index = sum(c.indexer_nbytes for c in live)
        sizes.append((kept["nbytes"], sum(a.nbytes for a in arrays) + index, index))
        return keep(**kept)

    monkeypatch.setattr(scheduler, "_KeptTurnCache", weigh)
    kept, kept_rebuilds = _run_rounds(model, str(tmp_path / "kept"), rounds, keep=True)

    assert kept == from_blocks
    assert len(block_rebuilds) - len(kept_rebuilds) == kept_turns
    assert sizes and all(got == want and index for got, want, index in sizes)
