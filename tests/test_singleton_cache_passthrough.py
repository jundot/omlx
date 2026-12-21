"""Tests for singleton cache pass-through in mlx-lm BatchGenerator patches."""

import importlib

import mlx.core as mx
import pytest
from mlx_lm.generate import PromptProcessingBatch, StopSequences
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache
from mlx_vlm.models.cache import AttentionSinkKVCache
from mlx_vlm.models.cache import KVCache as VLMKVCache
from mlx_vlm.models.hy_v4.cache import HyV4KVCache
from mlx_vlm.models.mistral_large4.language import LatentCache
from mlx_vlm.models.ricursive.cache import KVCache as RicursiveKVCache
from mlx_vlm.turboquant import TurboQuantKVCache

import omlx.scheduler  # noqa: F401  (applies BatchGenerator cache patches)
from omlx.turboquant_kv import BatchTurboQuantKVCache


def _kv_cache(length: int, cache_type=KVCache):
    cache = cache_type()
    cache.update_and_fetch(
        mx.ones((1, 1, length, 4)),
        mx.ones((1, 1, length, 4)),
    )
    mx.eval(cache.keys, cache.values)
    return cache


def _arrays_cache(value: float = 1.0) -> ArraysCache:
    cache = ArraysCache(1)
    cache[0] = mx.full((1, 2, 3), value)
    mx.eval(cache[0])
    return cache


def _tq_cache(length: int) -> TurboQuantKVCache:
    fp_cache = _kv_cache(length)
    cache = TurboQuantKVCache.from_cache(fp_cache, bits=4.0)
    mx.eval(cache.keys, cache.values)
    return cache


def test_singleton_merge_preserves_regular_cache_objects():
    gen = importlib.import_module("mlx_lm.generate")
    arrays = _arrays_cache()
    kv = _kv_cache(4)

    merged = gen._merge_caches([[arrays, kv]])

    assert merged[0] is arrays
    assert merged[1] is kv


def test_extend_converts_singleton_kv_to_batched_cache():
    gen = importlib.import_module("mlx_lm.generate")
    kv_a = _kv_cache(4)
    kv_b = _kv_cache(2)

    extended = gen._extend_cache([kv_a], [kv_b])
    batch_kv = extended[0]
    mx.eval(batch_kv.offset, batch_kv.left_padding)

    assert isinstance(batch_kv, BatchKVCache)
    assert batch_kv.offset.tolist() == [4, 2]
    assert batch_kv.left_padding.tolist() == [0, 2]


def test_singleton_merge_preserves_plain_turboquant_cache():
    gen = importlib.import_module("mlx_lm.generate")
    tq = _tq_cache(4)

    merged = gen._merge_caches([[tq]])

    assert merged[0] is tq


def test_extend_converts_plain_turboquant_to_batched_cache():
    gen = importlib.import_module("mlx_lm.generate")
    tq_a = _tq_cache(4)
    tq_b = _tq_cache(2)

    extended = gen._extend_cache([tq_a], [tq_b])
    batch_tq = extended[0]
    mx.eval(batch_tq.offset, batch_tq.left_padding)

    assert isinstance(batch_tq, BatchTurboQuantKVCache)
    assert batch_tq.offset.tolist() == [4, 2]
    assert batch_tq.left_padding.tolist() == [0, 2]


def test_extend_keeps_arrays_cache_in_place():
    gen = importlib.import_module("mlx_lm.generate")
    arrays_a = _arrays_cache(1.0)
    arrays_b = _arrays_cache(2.0)

    extended = gen._extend_cache([arrays_a], [arrays_b])

    assert extended[0] is arrays_a
    assert arrays_a[0].shape[0] == 2


def test_join_finds_nested_model_owned_batch_conversion():

    class CustomCache:
        def to_batch(self, left_padding):
            return ("custom-batch", tuple(left_padding))

    class Model:
        layers = (object(),)

        def make_cache(self):
            return [CacheList(CacheList(CustomCache()))]

    caches = [omlx.scheduler._to_batched_cache_layer(c) for c in Model().make_cache()]

    nested = caches[0].caches[0].caches[0]
    assert nested == ("custom-batch", (0,))


def test_join_converts_vendored_qwen4_exp_linear_cache():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.cache import ArraysCache as Qwen4ArraysCache

    class Model:
        def make_cache(self):
            return [Qwen4ArraysCache(size=2)]

    caches = [omlx.scheduler._to_batched_cache_layer(c) for c in Model().make_cache()]

    assert isinstance(caches[0], Qwen4ArraysCache)
    assert caches[0].left_padding.tolist() == [0]


def test_join_leaves_running_qwen4_exp_linear_cache_unpadded():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.cache import ArraysCache as Qwen4ArraysCache

    warm = Qwen4ArraysCache(size=2)
    warm[0] = mx.ones((1, 2, 3))
    mx.eval(warm[0])

    class Model:
        def make_cache(self):
            return [warm]

    caches = [omlx.scheduler._to_batched_cache_layer(c) for c in Model().make_cache()]

    assert caches[0] is warm
    assert warm.left_padding is None


def test_prompt_batch_full_split_moves_cache_without_copy():
    arrays = _arrays_cache()
    kv = _kv_cache(3)
    batch = PromptProcessingBatch(
        model=object(),
        uids=[42],
        caches=[[arrays, kv]],
        tokens=[[1, 2, 3]],
        prefill_step_size=4,
        samplers=[None],
        fallback_sampler=lambda logits: logits,
        logits_processors=[[]],
        stop_sequences=[StopSequences()],
        max_tokens=[8],
    )

    moved = batch.split([0])

    assert batch.uids == []
    assert batch.prompt_cache == []
    assert moved.uids == [42]
    assert moved.prompt_cache[0] is arrays
    assert moved.prompt_cache[1] is kv


@pytest.mark.parametrize(
    "cache_type",
    [KVCache, VLMKVCache, HyV4KVCache, RicursiveKVCache, AttentionSinkKVCache],
)
def test_join_two_singletons_allocates_only_the_destination_bank(
    monkeypatch, cache_type
):
    gen = importlib.import_module("mlx_lm.generate")
    a = [_kv_cache(32768, cache_type)]
    b = [_kv_cache(32767, cache_type)]
    monkeypatch.setattr(omlx.scheduler, "_EARLY_GROWTH_MIN_BYTES", a[0].nbytes)
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()

    batch = gen._extend_cache(a, b)[0]
    mx.synchronize()
    peak = mx.get_peak_memory() - before
    pooled = mx.get_cache_memory()

    assert a == b == [None]
    assert batch.left_padding.tolist() == [0, 1]
    assert peak < batch.nbytes + batch.keys[0].nbytes
    assert pooled < batch.keys[0].nbytes


def test_nested_join_skips_one_row_banks():
    gen = importlib.import_module("mlx_lm.generate")
    a = [CacheList(_kv_cache(32768), _arrays_cache(2))]
    b = [CacheList(_kv_cache(32767), _arrays_cache(3))]
    mx.synchronize()
    before = mx.get_active_memory()
    mx.reset_peak_memory()

    kv, arrays = gen._extend_cache(a, b)[0].caches
    mx.synchronize()

    assert mx.get_peak_memory() - before < kv.nbytes + kv.keys[0].nbytes
    assert kv.left_padding.tolist() == [0, 1]
    assert arrays[0][:, 0, 0].tolist() == [2, 3]


def test_refill_uses_the_vacant_row_without_staging_a_bank(monkeypatch):
    gen = importlib.import_module("mlx_lm.generate")
    host = BatchKVCache.merge([_kv_cache(32768) for _ in range(3)])
    host.filter([0, 1])
    incoming = _kv_cache(32768)
    incoming.keys *= 3
    mx.eval(host.state, incoming.state)
    mx.synchronize()
    mx.clear_cache()
    size = incoming.nbytes
    monkeypatch.setattr(omlx.scheduler, "_EARLY_GROWTH_MIN_BYTES", size)
    donor = [incoming]
    del incoming
    before = mx.get_active_memory()
    mx.reset_peak_memory()

    batch = gen._extend_cache([host], donor)[0]
    mx.synchronize()

    assert mx.get_peak_memory() - before < size
    assert mx.get_cache_memory() < size
    assert batch.keys[:, 0, 32767, 0].tolist() == [1, 1, 3]


def test_latent_join_preserves_padding_and_reserves_the_next_token():
    gen = importlib.import_module("mlx_lm.generate")
    rows = [LatentCache(), LatentCache()]
    for row, length in zip(rows, (253, 256)):
        keys = mx.arange(length, dtype=mx.float16).reshape(1, 1, length, 1)
        row.update_latent(keys, keys + 1)
        row.update_index(keys[:, 0] + 2)
        row.advance(length)

    batch = gen._extend_cache([rows[0]], [rows[1]])[0]
    assert batch.left_padding.tolist() == [3, 0]
    assert batch.keys.shape[-2] > 256
    assert batch.index_keys.shape[-2] > 256
    for cache, count in ((batch, 2), (rows[0], 1), (rows[1], 1)):
        step = mx.ones((count, 1, 1, 1), mx.float16)
        cache.update_latent(step, step + 1)
        cache.update_index(step[:, 0] + 2)
        cache.advance(1)
    for i, row in enumerate(rows):
        extracted = batch.extract(i)
        assert extracted.offset == row.offset
        for got, expected in zip(extracted.state, row.state, strict=True):
            assert mx.array_equal(got, expected).item()

    third = rows[0].to_batch([0])
    joined = gen._extend_cache([batch], [third])[0]
    assert joined.offset.tolist() == [254, 257, 254]
    assert joined.left_padding.tolist() == [3, 0, 3]
    for i, row in enumerate([*rows, rows[0]]):
        for got, expected in zip(joined.extract(i).state, row.state, strict=True):
            assert mx.array_equal(got, expected).item()


def test_filter_evaluates_finished_and_live_rows_together(monkeypatch):
    import weakref

    kv = BatchKVCache.merge([_kv_cache(4), _kv_cache(4)])
    arrays = ArraysCache(1)
    arrays[0] = mx.ones((2, 3))
    batch = CacheList(kv, arrays)
    finished = batch.extract(0)
    original = finished.caches[0].keys
    view = finished.caches[1][0]
    layers = omlx.scheduler._EvalEachLayer([batch], [[weakref.ref(finished)]])
    calls = []
    evaluate = mx.eval

    def record(*args):
        calls.append(args)
        evaluate(*args)

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", record)
        for layer in layers:
            layer.filter([1])
            # The capacity-managed bank already settled the KV extract.
            calls.clear()
    assert len(calls) == 1
    assert finished.caches[0].keys is original
    assert finished.caches[1][0] is not view
    assert mx.array_equal(finished.caches[1][0], view)
    assert kv.keys.shape[0] == 1


def test_turboquant_filter_skips_empty_padding_slice(monkeypatch):
    import omlx.turboquant_kv as tq

    batch = BatchTurboQuantKVCache.merge([_tq_cache(4), _tq_cache(4)])
    with monkeypatch.context() as patch:
        patch.setattr(tq, "_slice_state_range", lambda *_: pytest.fail("zero pad"))
        batch.filter([1])
    assert batch.offset.tolist() == [4]
