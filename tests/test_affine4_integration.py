# SPDX-License-Identifier: Apache-2.0
"""Affine4 routing through model attention, batching, and scheduler admission."""

import importlib
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import BatchGenerator, GenerationBatch, StopSequences
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_vlm.turboquant import _reserve_state_capacity, _state_length

from omlx.affine4 import (
    Affine4KVCache,
    Affine8KVCache,
    BatchAffine4KVCache,
    BatchAffine8KVCache,
)
from omlx.cache.hybrid_cache import ModelCacheConfig
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.engine_pool import EnginePool
from omlx.model_settings import ModelSettings
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.mlx_lm_mtp import batch_generator as mtp_batch
from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
from omlx.patches.vlm_batch_kv_capacity import (
    _early_growth,
    _packed_growth,
    allow_early_kv_growth,
    take_early_kv_growth,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, _is_turboquant_kv_family_cache
from omlx.turboquant_kv import BatchTurboQuantKVCache, TurboQuantKVCache

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
qsa = importlib.import_module("mlx_vlm.models.qwen4_exp.language")


@pytest.fixture
def scheduler(mock_model, mock_tokenizer):
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler._turboquant_kv_bits = 4.0
    scheduler._turboquant_kv_scheme = "affine4"
    return scheduler


@pytest.mark.parametrize("populated", [False, True])
def test_scheduler_preserves_hybrid_layout_and_last_layer(scheduler, populated):
    caches = [KVCache(), ArraysCache(size=2), RotatingKVCache(max_size=32), KVCache()]
    if populated:
        for cache in (caches[0], caches[-1]):
            cache.update_and_fetch(mx.ones((1, 2, 7, 64)), mx.ones((1, 2, 7, 64)))
    untouched = caches[1:]
    assert scheduler._turboquant_eligible(caches)
    convert = (
        scheduler._apply_turboquant_kv_convert
        if populated
        else scheduler._apply_turboquant_kv_empty
    )
    convert(caches)
    assert type(caches[0]) is Affine4KVCache
    assert caches[1:] == untouched
    assert caches[0].offset == (7 if populated else 0)
    assert _is_turboquant_kv_family_cache(caches[0])
    assert scheduler._turboquant_eligible(caches)


def _attend_packed(inputs, cache):
    embed = mx.random.normal((32, 2, 1, 64), key=mx.random.key(7))
    head = mx.random.normal((128, 32), key=mx.random.key(8))
    hidden = embed[inputs[:, 0]]
    for layer in cache:
        mask = layer.make_mask(1)
        keys, values = layer.update_and_fetch(hidden, hidden)
        hidden = layer.attention(hidden, keys, values, scale=0.125, mask=mask)
    return hidden.reshape(hidden.shape[0], 1, -1) @ head


def _append_zeros(inputs, cache):
    token = mx.zeros((inputs.shape[0], 2, 1, 64), mx.float16)
    for layer in cache:
        layer.update_and_fetch(token, token)
    states = [part for layer in cache for state in layer.state for part in state]
    return mx.depends(mx.zeros((inputs.shape[0], 1, 32)), states)


def _three_row_batch(model, length, leavers, steps):
    lengths = [
        length if row == leavers[0] else length - 16 - 8 * row for row in range(3)
    ]
    layers = [
        BatchAffine8KVCache.merge(
            [_affine8_cache(n, 10 * i + row) for row, n in enumerate(lengths)]
        )
        for i in range(4)
    ]
    return GenerationBatch(
        model,
        [0, 1, 2],
        mx.array([1, 2, 3]),
        layers,
        [[], [], []],
        [None] * 3,
        lambda logprobs: mx.argmax(logprobs, axis=-1),
        [[], [], []],
        [StopSequences()] * 3,
        [steps if row in leavers else 100 for row in range(3)],
    )


@pytest.mark.parametrize("leavers", [(0,), (1,), (2,), (0, 2)])
def test_a_leave_peaks_at_one_packed_layer(monkeypatch, leavers):
    monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)
    batch = _three_row_batch(_append_zeros, 4096, leavers, steps=2)
    batch.next()
    mx.synchronize()
    mx.clear_cache()
    bank = sum(a.nbytes for s in batch.prompt_cache[0].state for a in s)

    def step():
        mx.synchronize()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        responses = batch.next()
        mx.synchronize()
        return responses, mx.get_peak_memory() - before

    responses, leave_peak = step()
    assert tuple(r.uid for r in responses if r.prompt_cache) == leavers
    assert leave_peak < 1.25 * bank
    _, append_peak = step()
    assert append_peak < 0.25 * bank


@pytest.mark.parametrize("leaver", [0, 1, 2])
def test_a_row_leaving_a_packed_batch_changes_no_row(scheduler, leaver):
    def decode(steps):
        batch = _three_row_batch(_attend_packed, 300, [leaver], steps)
        responses = [r for _ in range(12) for r in batch.next()]
        rows = [[r for r in responses if r.uid == uid] for uid in range(3)]
        return batch, rows

    with mx.stream(mx.cpu):
        whole, expected = decode(100)
        batch, rows = decode(3)
        expected[leaver] = expected[leaver][:3]
        for got, want in zip(rows, expected):
            assert [r.token for r in got] == [r.token for r in want]
            for a, b in zip(got, want):
                assert mx.allclose(a.logprobs, b.logprobs, atol=1e-4).item()

        stored, _ = scheduler._extract_cache_states(rows[leaver][-1].prompt_cache)
        for i, layer in enumerate(batch.prompt_cache):
            want = whole.prompt_cache[i]
            parts = [part for state in stored[i]["state"] for part in state]
            assert _fields_equal(parts, _row_fields(want, leaver, 0, 304))
            for row, uid in enumerate(batch.uids):
                length = layer.offset[row].item()
                start, end = layer.left_padding[row].item(), layer._phys_end
                assert end - start == length == want.offset[uid].item()
                assert _fields_equal(
                    _row_fields(layer, row, start, end),
                    _row_fields(want, uid, want._phys_end - length, want._phys_end),
                )


def test_a_snapshot_taken_between_steps_is_left_alone_when_a_row_leaves():
    batch = _three_row_batch(_append_zeros, 300, [0], steps=2)
    batch.next()
    generator = BatchGenerator(_append_zeros)
    generator._generation_batch = batch
    snapshot, _ = generator.extract_cache([1])[1]
    keys = snapshot[0].keys
    batch.next()
    assert batch.uids == [2, 1]
    assert snapshot[0].keys is keys
    generator.close()


def test_scheduler_signature_matches_selected_format(scheduler):
    scheduler.model = SimpleNamespace(make_cache=lambda: [KVCache(), KVCache()])
    types, bits, _ = scheduler._infer_live_layer_cache_types()
    assert types == ["Affine4KVCache", "KVCache"]
    assert bits == 4
    scheduler._turboquant_kv_scheme = "affine8"
    scheduler._turboquant_kv_bits = 8
    types, bits, _ = scheduler._infer_live_layer_cache_types()
    assert types == ["Affine8KVCache", "KVCache"]
    assert bits == 8
    scheduler._turboquant_kv_scheme = "turboquant"
    types, bits, _ = scheduler._infer_live_layer_cache_types()
    assert types == ["TurboQuantKVCache", "KVCache"]


def test_affine4_allows_attention_sink_models(scheduler):
    scheduler.model = SimpleNamespace(modules=lambda: [{"sinks": mx.zeros((4,))}])
    assert scheduler._turboquant_eligible([KVCache()])
    scheduler._turboquant_kv_scheme = "turboquant"
    assert not scheduler._turboquant_eligible([KVCache()])


@pytest.mark.parametrize("module", ["mlx_lm.models.base", "mlx_vlm.models.base"])
def test_attention_dispatch_bypasses_turboquant_codebook_kernels(module):
    snapshots = {
        mod: mod.scaled_dot_product_attention
        for name, mod in tuple(sys.modules.items())
        if mod is not None
        and name.startswith(("mlx_lm.models.", "mlx_vlm.models."))
        and hasattr(mod, "scaled_dot_product_attention")
    }
    try:
        apply_turboquant_attention_patch()
        dispatch = importlib.import_module(module).scaled_dot_product_attention
        cache = Affine4KVCache()
        q = mx.ones((1, 4, 3, 64))
        keys, values = cache.update_and_fetch(
            mx.ones((1, 2, 8, 64)), mx.ones((1, 2, 8, 64))
        )
        sinks = mx.zeros((4,))
        with patch.object(cache, "attention", return_value=q) as attention:
            assert dispatch(q, keys, values, cache, 0.125, "causal", sinks) is q
        attention.assert_called_once_with(
            q,
            keys_state=keys,
            values_state=values,
            scale=0.125,
            mask="causal",
            sinks=sinks,
        )
    finally:
        for mod, function in snapshots.items():
            mod.scaled_dot_product_attention = function
        import omlx.patches.turboquant_attention as turboquant_attention

        turboquant_attention._PATCHED = False


def test_batch_rejects_same_width_different_codecs():
    affine4 = Affine4KVCache()
    affine8 = Affine8KVCache()
    turbo4 = TurboQuantKVCache(bits=4)
    turbo8 = TurboQuantKVCache(bits=8)
    for cache in (affine4, affine8, turbo4):
        cache.update_and_fetch(mx.ones((1, 2, 8, 64)), mx.ones((1, 2, 8, 64)))
    for batch_class, caches in (
        (BatchAffine4KVCache, (affine4, turbo4)),
        (BatchAffine4KVCache, (affine4, affine8)),
        (BatchAffine8KVCache, (affine8, turbo8)),
        (BatchAffine8KVCache, (affine8, affine4)),
        (BatchTurboQuantKVCache, (turbo4, affine4)),
        (BatchTurboQuantKVCache, (turbo8, affine8)),
    ):
        with pytest.raises(ValueError, match="mixed quantization"):
            batch_class.merge(list(caches))
    a4_batch = BatchAffine4KVCache.merge([affine4])
    a8_batch = BatchAffine8KVCache.merge([affine8])
    with pytest.raises(ValueError, match="mixed quantization"):
        a4_batch.extend(a8_batch)
    with pytest.raises(ValueError, match="mixed quantization"):
        a8_batch.extend(a4_batch)


@pytest.mark.parametrize(
    "cache_class,batch_class",
    [
        (Affine4KVCache, BatchAffine4KVCache),
        (Affine8KVCache, BatchAffine8KVCache),
    ],
)
def test_singleton_cache_converts_when_another_request_joins(
    cache_class, batch_class
):
    generate = importlib.import_module("mlx_lm.generate")
    caches = [cache_class(), cache_class()]
    for cache in caches:
        cache.update_and_fetch(mx.ones((1, 2, 8, 64)), mx.ones((1, 2, 8, 64)))
    single = generate._merge_caches([[caches[0]]])
    assert single[0] is caches[0]
    joined = generate._extend_cache(single, [caches[1]])
    assert type(joined[0]) is batch_class
    assert joined[0].left_padding.shape == (2,)


def _affine8_cache(length, seed):
    cache = Affine8KVCache()
    keys = mx.random.normal((1, 2, length, 64), key=mx.random.key(seed))
    cache.update_and_fetch(keys.astype(mx.float16), keys.astype(mx.float16))
    return cache


def _row_fields(cache, row, start, end):
    return [
        part[row : row + 1, :, start:end] for state in cache.state for part in state
    ]


def _fields_equal(left, right):
    return all(mx.array_equal(a, b).item() for a, b in zip(left, right))


def test_one_row_merge_reuses_packed_storage_without_mutating_the_donor():
    source = _affine8_cache(300, 17)
    mx.eval(source.keys, source.values)
    batch = source.merge([source])
    mx.eval(batch.keys, batch.values)
    for side in ("keys", "values"):
        for src, dst in zip(getattr(source, side), getattr(batch, side)):
            assert np.shares_memory(np.asarray(src), np.asarray(dst))
    original = np.asarray(source.keys.indices).copy()
    batch.trim(1)
    update = mx.zeros((1, 2, 1, 64), mx.float16)
    batch.update_and_fetch(update, update)
    mx.eval(batch.keys, batch.values)
    assert batch.offset.tolist() == [300]
    written = np.asarray(batch.keys.indices)[..., 299, :]
    assert not np.array_equal(written, original[..., 299, :])
    np.testing.assert_array_equal(np.asarray(source.keys.indices), original)


def test_join_writes_end_aligned_rows_with_room_to_grow():
    generate = importlib.import_module("mlx_lm.generate")
    running, joining = _affine8_cache(300, 1), _affine8_cache(700, 2)
    expected = [_row_fields(running, 0, 0, 300), _row_fields(joining, 0, 0, 700)]
    cache_a, cache_b = [running], [joining]

    batch = generate._extend_cache(cache_a, cache_b)[0]

    assert cache_a == [None] and cache_b == [None]
    assert batch.left_padding.tolist() == [400, 0]
    capacity = _state_length(batch.keys)
    assert capacity > 700
    batch.update_and_fetch(
        mx.zeros((2, 2, 1, 64), mx.float16), mx.zeros((2, 2, 1, 64), mx.float16)
    )
    assert _state_length(batch.keys) == capacity
    assert _fields_equal(_row_fields(batch, 0, 400, 700), expected[0])
    assert _fields_equal(_row_fields(batch, 1, 0, 700), expected[1])


def test_merge_of_several_requests_drops_donors_and_keeps_empty_rows_zero():
    generate = importlib.import_module("mlx_lm.generate")
    requests = [
        [_affine8_cache(600, 3), _affine8_cache(600, 4)],
        [Affine8KVCache(), Affine8KVCache()],
        [_affine8_cache(300, 5), _affine8_cache(300, 6)],
    ]
    expected = [
        [_row_fields(c, 0, 0, c.offset) for c in requests[0]],
        [_row_fields(c, 0, 0, c.offset) for c in requests[2]],
    ]

    merged = generate._merge_caches(requests)

    assert all(layer is None for request in requests for layer in request)
    for i, batch in enumerate(merged):
        assert batch.left_padding.tolist() == [0, 600, 300]
        assert _fields_equal(_row_fields(batch, 0, 0, 600), expected[0][i])
        assert not mx.any(batch.keys.norms[1]).item()
        assert _fields_equal(_row_fields(batch, 2, 300, 600), expected[1][i])


@pytest.mark.parametrize("captures_last_layer", [False, True])
def test_external_prefill_updates_the_last_layer_state_in_place(
    scheduler, monkeypatch, apply_drafter_target, captures_last_layer
):
    module = importlib.import_module("mlx_lm.models.llama")
    model = module.Model(
        module.ModelArgs(
            model_type="llama",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
        )
    )
    model.set_dtype(mx.bfloat16)
    seeds = []
    if captures_last_layer:
        apply_drafter_target(model)
        model._omlx_drafter = SimpleNamespace(
            window=2048,
            target_layer_ids=[1],
            seed_request=lambda request_id, captured, position: seeds.append(captured),
        )
    scheduler.model = model
    scheduler._turboquant_kv_scheme = "affine8"
    scheduler._turboquant_kv_bits = 8
    scheduler._turboquant_skip_last = False
    scheduler.config.prefill_step_size = 256
    scheduler.config.paged_cache_block_size = 0
    apply_turboquant_attention_patch()
    prompt = [i % 64 for i in range(1025)]
    request = Request("in-place", prompt=prompt, sampling_params=SamplingParams())
    request.prompt_token_ids = prompt
    buffers = []
    original = Affine8KVCache.update_and_fetch

    def record(self, keys, values):
        if self.final_layer and self.offset >= 256:
            buffers.append(
                tuple(
                    np.asarray(state.indices).__array_interface__["data"][0]
                    for state in (self.keys, self.values)
                )
            )
        return original(self, keys, values)

    monkeypatch.setattr(Affine8KVCache, "update_and_fetch", record)
    scheduler._do_external_prefill(request, prompt, None)

    assert len(seeds) == (4 if captures_last_layer else 0)
    assert len(buffers) == 3
    assert buffers[1:] == buffers[:1] * 2


@pytest.fixture
def packed_growth(monkeypatch):
    monkeypatch.setitem(_early_growth, "allowed", False)
    monkeypatch.setitem(_early_growth, "grown", False)
    monkeypatch.setitem(_packed_growth, "tokens", 0)
    monkeypatch.setitem(_packed_growth, "lead", 0)


def test_large_packed_banks_grow_early_one_layer_per_step(monkeypatch, packed_growth):
    monkeypatch.setattr("omlx.turboquant_kv._EARLY_GROWTH_MIN_BYTES", 0)
    token = mx.zeros((2, 2, 1, 64), mx.float16)

    def banks():
        layers = [
            BatchAffine8KVCache.merge(
                [_affine8_cache(4032, 30 + i), _affine8_cache(4032, 40 + i)]
            )
            for i in range(4)
        ]
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return layers

    def step(layers):
        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([(layer.keys, layer.values) for layer in layers])

    # 64 spare columns: the 65th token grows every bank that has not grown.
    expected = banks()
    for _ in range(65):
        step(expected)
    layers = banks()
    capacity = _state_length(layers[0].keys)
    for n in range(1, 66):
        allow_early_kv_growth(True)
        step(layers)
        assert take_early_kv_growth() == (n <= 4)
        grown = min(n, 4)
        assert [_state_length(layer.keys) for layer in layers] == [
            capacity + 256
        ] * grown + [capacity] * (4 - grown)

    for layer, want in zip(layers, expected):
        assert layer.offset.tolist() == want.offset.tolist() == [4097, 4097]
        for row in range(2):
            assert _fields_equal(
                _row_fields(layer, row, 0, 4097), _row_fields(want, row, 0, 4097)
            )


def test_many_packed_layers_all_grow_early_in_turn(
    monkeypatch, packed_growth, scheduler
):
    monkeypatch.setattr("omlx.turboquant_kv._EARLY_GROWTH_MIN_BYTES", 1)
    layers = [
        BatchAffine8KVCache.merge([_affine8_cache(600, i), _affine8_cache(600, i)])
        for i in range(12)
    ]
    for layer in layers:
        layer.keys = _reserve_state_capacity(layer.keys, 600, 1400, 256)
        layer.values = _reserve_state_capacity(layer.values, 600, 1400, 256)
    tokens = mx.zeros((2, 2, 4, 64), mx.float16)
    turns = []
    for _ in range(400):
        before = [_state_length(layer.keys) for layer in layers]
        for layer in layers:
            layer.update_and_fetch(tokens, tokens)
        after = [_state_length(layer.keys) for layer in layers]
        turns += [[i for i in range(12) if after[i] != before[i]]]
        scheduler._step_counter += 1
        if scheduler._deferred_clear_at == scheduler._step_counter:
            scheduler._deferred_clear_at = None
        scheduler._pace_early_kv_growth()

    assert max(len(turn) for turn in turns) == 1
    assert {i for turn in turns for i in turn} == set(range(12))


def test_small_packed_banks_grow_only_when_full(packed_growth):
    batch = BatchAffine8KVCache.merge([_affine8_cache(448, 1), _affine8_cache(448, 2)])
    token = mx.zeros((2, 2, 1, 64), mx.float16)
    for _ in range(64):
        allow_early_kv_growth(True)
        batch.update_and_fetch(token, token)
        assert _state_length(batch.keys) == 512
    assert not take_early_kv_growth()
    assert _packed_growth["tokens"] == 0


@pytest.mark.parametrize("min_bytes,capacity", [(1, 1280), (1024**3, 768)])
def test_join_leaves_large_banks_room_for_every_layer_to_grow(
    monkeypatch, packed_growth, min_bytes, capacity
):
    monkeypatch.setattr("omlx.turboquant_kv._EARLY_GROWTH_MIN_BYTES", min_bytes)
    _packed_growth["lead"] = 500
    batch = BatchAffine8KVCache.merge([_affine8_cache(600, 1), _affine8_cache(600, 2)])
    batch.extend(BatchAffine8KVCache.merge([_affine8_cache(600, 3)]))
    assert _state_length(batch.keys) == capacity


@pytest.mark.parametrize(
    "scheme,bits,cache_class",
    [
        ("affine4", 4, Affine4KVCache),
        ("affine8", 8, Affine8KVCache),
    ],
)
def test_specprefill_cache_lifecycle_stays_affine(
    scheduler, scheme, bits, cache_class
):
    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits
    cold = [KVCache(), KVCache()]

    scheduler._prepare_affine_prefill_cache(cold)

    assert [type(cache) for cache in cold] == [cache_class, KVCache]
    cold[0].update_and_fetch(mx.ones((1, 2, 8, 64)), mx.ones((1, 2, 8, 64)))
    restored = [cache_class.from_state(cold[0].state, cold[0].meta_state), KVCache()]

    scheduler._prepare_affine_prefill_cache(restored)

    assert type(restored[0]) is cache_class
    assert restored[0].offset == 8
    restored[0].update_and_fetch(
        mx.ones((1, 2, 3, 64)), mx.ones((1, 2, 3, 64))
    )
    assert restored[0].offset == 11
    merged = importlib.import_module("mlx_lm.generate")._merge_caches([restored])
    assert type(merged[0]) is cache_class


def test_format_change_requires_engine_reload():
    pool = EnginePool.__new__(EnginePool)
    pool._entries = {}
    signatures = {
        pool._engine_runtime_signature(
            "model",
            ModelSettings(
                turboquant_kv_enabled=True,
                turboquant_kv_scheme=scheme,
                turboquant_kv_bits=bits,
            ),
        )
        for scheme, bits in (("turboquant", 4), ("affine4", 4), ("affine8", 8))
    }
    assert len(signatures) == 3


@pytest.mark.parametrize(
    "scheme,bits,cache_class,batch_class",
    [
        ("affine4", 4, Affine4KVCache, BatchAffine4KVCache),
        ("affine8", 8, Affine8KVCache, BatchAffine8KVCache),
    ],
)
def test_real_model_prefill_convert_and_batched_decode(
    scheduler, scheme, bits, cache_class, batch_class
):
    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits
    module = importlib.import_module("mlx_lm.models.llama")
    model = module.Model(
        module.ModelArgs(
            model_type="llama",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
        )
    )
    model.set_dtype(mx.float16)
    apply_turboquant_attention_patch()
    requests = []
    for length in (260, 256):
        caches = [KVCache(), KVCache()]
        mx.eval(model(mx.zeros((1, length), dtype=mx.int32), cache=caches))
        scheduler._apply_turboquant_kv_convert(caches)
        requests.append(caches)
    generate = importlib.import_module("mlx_lm.generate")
    batch = generate._merge_caches(requests)
    assert type(batch[0]) is batch_class
    logits = model(mx.ones((2, 1), dtype=mx.int32), cache=batch)
    mx.eval(logits)
    assert logits.shape == (2, 1, 64)
    assert bool(mx.all(mx.isfinite(logits)))
    assert type(batch[0].extract(1)) is cache_class
    assert batch[0].extract(1).offset == 257
    for cache in batch:
        cache.filter([1])
    logits = model(mx.ones((1, 3), dtype=mx.int32), cache=batch)
    mx.eval(logits)
    assert bool(mx.all(mx.isfinite(logits)))
    assert batch[0].extract(0).offset == 260


@pytest.mark.parametrize(
    "architecture,chunked,scheme,bits,cache_class",
    [
        ("llama", True, "affine4", 4, Affine4KVCache),
        ("qwen3_5", False, "affine4", 4, Affine4KVCache),
        ("qwen3_5", True, "affine8", 8, Affine8KVCache),
    ],
)
def test_incremental_prefill_matches_explicit_cache_updates(
    architecture, chunked, scheme, bits, cache_class, scheduler, monkeypatch
):
    module = importlib.import_module(f"mlx_lm.models.{architecture}")
    args = dict(
        model_type=architecture,
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    if architecture == "qwen3_5":
        args.update(
            full_attention_interval=2,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
        )
        model = module.TextModel(module.TextModelArgs(**args))
    else:
        model = module.Model(module.ModelArgs(**args))
    model.set_dtype(mx.bfloat16)
    scheduler.model = model
    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits
    scheduler.config.prefill_step_size = 128
    scheduler.config.paged_cache_block_size = 0
    apply_turboquant_attention_patch()
    prompt = [i % 64 for i in range(513)]
    request = Request("incremental", prompt=prompt, sampling_params=SamplingParams())
    reference = make_prompt_cache(model)
    scheduler._prepare_affine_prefill_cache(reference)
    for start in range(0, 512, 128):
        mx.eval(model(mx.array([prompt[start : start + 128]]), cache=reference))
    expected = model(mx.array([prompt[-1:]]), cache=reference)
    mx.eval(expected)
    updates = []
    original = cache_class.update_and_fetch

    def record(self, keys, values):
        updates.append((self.offset, keys.shape[-2]))
        return original(self, keys, values)

    monkeypatch.setattr(cache_class, "update_and_fetch", record)
    if chunked:
        state = scheduler._begin_prefill(request, prompt, None)
        while not scheduler._step_prefill_chunk(state):
            pass
        caches, last = state.cache, state.last_token
    else:
        caches, last = scheduler._do_external_prefill(request, prompt, None)
    packed = [cache for cache in caches if type(cache) is cache_class]
    assert packed
    assert all(cache.offset == 512 for cache in packed)
    assert {offset for offset, _ in updates} == {0, 128, 256, 384}
    assert all(count == 128 for _, count in updates)
    if architecture == "qwen3_5":
        assert [type(cache) for cache in caches] == [
            ArraysCache,
            cache_class,
            ArraysCache,
            KVCache,
        ]
    actual = model(mx.array([last]), cache=caches)
    mx.eval(actual)
    assert mx.all(mx.isfinite(actual)).item()
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("scheme", ["affine4", "turboquant"])
def test_unlimited_ocr_caches_are_not_packed(scheduler, scheme):
    from mlx_vlm.models.unlimited_ocr.dash import DashKVCache
    from mlx_vlm.models.unlimited_ocr.language import RingSlidingKVCache

    scheduler._turboquant_kv_scheme = scheme
    assert not scheduler._turboquant_eligible([DashKVCache(None)])
    assert not scheduler._turboquant_eligible([RingSlidingKVCache(128)])


def _qwen4_layers():
    return [ArraysCache(size=2), qsa.QSAKVCache(), ArraysCache(size=2), qsa.QSAKVCache()]


def _fill_qsa(cache, n, positions=None):
    cache.update_and_fetch(
        mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16),
        mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16),
    )
    cache.update_indexer(
        mx.random.normal((1, n, 16)).astype(mx.bfloat16),
        mx.arange(n, dtype=mx.int32)[None] if positions is None else positions,
    )


@pytest.mark.parametrize(("scheme", "bits"), [("affine8", 8.0), ("affine4", 4.0)])
@pytest.mark.parametrize("populated", [False, True])
def test_qwen4_qsa_uniform_quantization_converts_and_updates_signature(
    scheduler, scheme, bits, populated
):
    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits
    caches = _qwen4_layers()
    if populated:
        _fill_qsa(caches[1], 7)
        _fill_qsa(caches[3], 7)

    assert scheduler._turboquant_eligible(caches)
    (
        scheduler._apply_turboquant_kv_convert
        if populated
        else scheduler._apply_turboquant_kv_empty
    )(caches)
    assert type(caches[1]) is qsa.QSAQuantizedKVCache
    assert (caches[1].bits, caches[1].group_size, caches[1].offset) == (
        int(bits),
        64,
        7 if populated else 0,
    )
    assert type(caches[3]) is qsa.QSAKVCache

    scheduler.model = SimpleNamespace(make_cache=_qwen4_layers)
    types, sig_bits, _ = scheduler._infer_live_layer_cache_types()
    assert types == ["ArraysCache", "QSAQuantizedKVCache", "ArraysCache", "QSAKVCache"]
    assert sig_bits == bits
    scheduler._turboquant_kv_scheme = "turboquant"
    assert scheduler._infer_live_layer_cache_types()[1] is None

    if populated:
        other = qsa.QSAQuantizedKVCache(group_size=64, bits=int(bits))
        _fill_qsa(other, 4)
        merged = qsa.QSAQuantizedKVCache.merge([caches[1], other])
        assert type(merged) is qsa.BatchQSAQuantizedKVCache
        assert merged.extract(1).index_keys.shape == (1, 4, 16)
        handler = CacheTypeRegistry.get_handler_for_object(merged)
        restored = handler.deserialize_state(
            handler.serialize_state(merged),
            meta_state=handler.extract_state(merged)["meta_state"],
        )
        assert type(restored) is qsa.BatchQSAQuantizedKVCache
        assert restored.offset.tolist() == [7, 4]
        assert restored.left_padding.tolist() == [0, 3]
        for part, restored_part in zip(merged.keys, restored.keys):
            assert mx.array_equal(part, restored_part).item()


@pytest.mark.parametrize(("scheme", "bits"), [("affine8", 8.0), ("affine4", 4.0)])
def test_qwen4_qsa_quantized_ssd_prefix_cache_roundtrip_zero_shift(
    tmp_path, scheduler, scheme, bits
):
    block_size = 16
    tokens = list(range(100, 132))
    quantized_types = ["ArraysCache", "QSAQuantizedKVCache", "ArraysCache", "QSAKVCache"]

    def _prefix(cache_dir, expected_bits=bits, layer_types=quantized_types):
        ssd = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=32 * 1024**2,
            hot_cache_max_bytes=0,
            expected_model_name="qwen4-qsa-ssd-test",
            expected_num_layers=4,
            expected_block_size=block_size,
        )
        ssd.set_expected_layer_signature(
            list(layer_types), turboquant_kv_bits=expected_bits
        )
        paged = PagedCacheManager(
            block_size=block_size,
            max_blocks=16,
            initial_blocks=16,
            model_name="qwen4-qsa-ssd-test",
        )
        paged.set_paged_ssd_cache_manager(ssd)
        model = SimpleNamespace(layers=[object()] * 4)
        return BlockAwarePrefixCache(model, paged, ssd), ssd

    mx.random.seed(901 + int(bits))
    caches = _qwen4_layers()
    caches[1] = qsa.QSAQuantizedKVCache(group_size=64, bits=int(bits))
    for arrays in (caches[0], caches[2]):
        arrays[0] = mx.random.normal((1, 2, 4)).astype(mx.bfloat16)
        arrays[1] = mx.random.normal((1, 2, 4, 4)).astype(mx.bfloat16)
    image_positions = mx.stack(
        [
            mx.full((1, 16), 16, dtype=mx.int32),
            mx.arange(16, 32, dtype=mx.int32)[None],
            mx.arange(100, 116, dtype=mx.int32)[None],
        ]
    )
    for cache in (caches[1], caches[3]):
        _fill_qsa(cache, 16)
        _fill_qsa(cache, 16, image_positions)
    mx.eval([c.state for c in caches])

    extracted = []
    for cache in caches:
        handler = CacheTypeRegistry.get_handler_for_object(cache)
        extracted.append(
            {
                "state": handler.serialize_state(cache),
                "meta_state": handler.serialize_meta_state(cache),
                "class_name": type(cache).__name__,
                "cache_type": handler.cache_type.value,
            }
        )
    bf16_types = ["ArraysCache", "QSAKVCache", "ArraysCache", "QSAKVCache"]
    cache_dir = tmp_path / "ssd"
    prefix, ssd = _prefix(cache_dir)
    try:
        table = prefix.store_cache(
            "write",
            tokens,
            extracted,
            model_cache_config=ModelCacheConfig.from_type_list(
                bf16_types, model_name="qwen4-qsa-ssd-test"
            ),
        )
        assert table is not None and table.num_tokens == 32
        assert ssd.wait_for_pending_writes(timeout=10.0)
    finally:
        ssd.close()

    for name, expected_bits, layer_types, hit in (
        ("same", bits, quantized_types, True),
        ("bf16", None, bf16_types, False),
    ):
        read_dir = tmp_path / name
        shutil.copytree(cache_dir, read_dir)
        prefix, ssd = _prefix(read_dir, expected_bits, layer_types)
        try:
            table, _ = prefix.fetch_cache(name, tokens + [999])
            restored = None if table is None else prefix.reconstruct_cache(table)
        finally:
            ssd.close()
        if not hit:
            assert restored is None
            continue
        assert type(restored[1]) is qsa.QSAQuantizedKVCache
        assert type(restored[3]) is qsa.QSAKVCache
        assert (restored[1].group_size, restored[1].bits, restored[1].offset) == (
            64,
            int(bits),
            32,
        )
        for part, restored_part in zip(
            caches[1].keys + caches[1].values, restored[1].keys + restored[1].values
        ):
            assert mx.array_equal(part[..., :32, :], restored_part).item()
        assert mx.array_equal(caches[1].index_keys, restored[1].index_keys).item()
        assert restored[1].index_position_ids.shape == (3, 1, 32)
        assert mx.array_equal(
            caches[1].index_position_ids, restored[1].index_position_ids
        ).item()

        packed = mx.array(restored[1].keys[0])
        scheduler._turboquant_kv_scheme = scheme
        scheduler._turboquant_kv_bits = bits
        scheduler._apply_turboquant_kv_convert(restored)
        assert mx.array_equal(packed, restored[1].keys[0]).item()


def _cache_batch(layers):
    batch = SimpleNamespace(prompt_cache=layers, uids=[0, 1, 2])
    batch.extract_cache = lambda i: [c.extract(i) for c in batch.prompt_cache]
    return batch


def test_replacing_a_row_holds_one_layer_of_the_batch_at_a_time():
    kv = mx.zeros((1, 2, 2048, 64), dtype=mx.bfloat16)

    def row():
        cache = Affine8KVCache()
        cache.update_and_fetch(kv, kv)
        return cache

    batch = _cache_batch(
        [BatchAffine8KVCache.merge([row() for _ in range(3)]) for _ in range(4)]
    )
    replacement = [row() for _ in range(4)]
    mx.eval([c.state for c in [*batch.prompt_cache, *replacement]])
    bank = sum(c.nbytes for c in batch.prompt_cache)
    mx.synchronize()
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    mtp_batch._replace_cache_rows(batch, {1: replacement})
    assert mx.get_peak_memory() - active < bank // 2


def test_replacing_a_row_leaves_row_backed_caches_undensified():
    def row():
        cache = DeepseekV41Cache()
        cache[1] = mx.zeros((1, 8, 4))
        return cache

    batch = _cache_batch([DeepseekV41Cache.merge([row() for _ in range(3)])])
    mtp_batch._replace_cache_rows(batch, {1: [row()]})
    assert batch.prompt_cache[0]._dense is None
