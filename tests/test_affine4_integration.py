# SPDX-License-Identifier: Apache-2.0
"""Affine4 routing through model attention, batching, and scheduler admission."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_vlm.turboquant import _state_length

from omlx.affine4 import (
    Affine4KVCache,
    Affine8KVCache,
    BatchAffine4KVCache,
    BatchAffine8KVCache,
)
from omlx.engine_pool import EnginePool
from omlx.model_settings import ModelSettings
from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, _is_turboquant_kv_family_cache
from omlx.turboquant_kv import BatchTurboQuantKVCache, TurboQuantKVCache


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


@pytest.mark.parametrize(("scheme", "bits"), [("affine8", 8.0), ("affine4", 4.0)])
@pytest.mark.parametrize("populated", [False, True])
def test_qwen4_qsa_uniform_quantization_converts_and_updates_signature(
    scheduler, scheme, bits, populated
):
    from omlx.cache.paged_ssd_cache import _canonicalize_layer_cache_types
    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.memory_monitor import estimate_qwen4_exp_kv_bytes_per_token
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        BatchQSAQuantizedKVCache,
        QSAKVCache,
        QSAQuantizedKVCache,
    )

    def _fill(cache, n):
        cache.update_and_fetch(
            mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16),
            mx.random.normal((1, 2, n, 64)).astype(mx.bfloat16),
        )
        cache.update_indexer(
            mx.random.normal((1, n, 16)).astype(mx.bfloat16),
            mx.arange(n, dtype=mx.int32)[None],
        )

    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits
    caches = [ArraysCache(size=2), QSAKVCache(), ArraysCache(size=2), QSAKVCache()]
    if populated:
        _fill(caches[1], 7)
        _fill(caches[3], 7)

    assert scheduler._turboquant_eligible(caches)
    (
        scheduler._apply_turboquant_kv_convert
        if populated
        else scheduler._apply_turboquant_kv_empty
    )(caches)
    assert type(caches[1]) is QSAQuantizedKVCache
    assert (caches[1].bits, caches[1].group_size, caches[1].offset) == (
        int(bits),
        64,
        7 if populated else 0,
    )
    assert type(caches[3]) is QSAKVCache
    assert scheduler._turboquant_eligible(caches)

    scheduler.model = SimpleNamespace(
        make_cache=lambda: [
            ArraysCache(size=2),
            QSAKVCache(),
            ArraysCache(size=2),
            QSAKVCache(),
        ]
    )
    types, sig_bits, _ = scheduler._infer_live_layer_cache_types()
    assert types == ["ArraysCache", "QSAQuantizedKVCache", "ArraysCache", "QSAKVCache"]
    assert sig_bits == bits

    scheduler._turboquant_kv_scheme = "turboquant"
    assert not scheduler._turboquant_eligible([ArraysCache(size=2), QSAKVCache()])
    assert scheduler._infer_live_layer_cache_types()[1] is None

    cfg = SimpleNamespace(
        model_type="qwen4_moe",
        num_key_value_heads=2,
        head_dim=256,
        indexer_head_dim=128,
    )
    bf16_bpt = estimate_qwen4_exp_kv_bytes_per_token(cfg, [QSAKVCache()], 2.0)
    quant_dtype_size = ((256 * int(bits) + 31) // 32 * 4 + 2 * 4 * 2.0) / 256
    q_bpt = estimate_qwen4_exp_kv_bytes_per_token(
        cfg,
        [QSAQuantizedKVCache(group_size=64, bits=int(bits))],
        2.0,
        kv_dtype_size=quant_dtype_size,
    )
    assert q_bpt < bf16_bpt

    if populated:
        handler = CacheTypeRegistry.get_handler_for_object(caches[1])
        meta = handler.serialize_meta_state(caches[1])
        serialized = handler.serialize_state(caches[1])
        assert len(serialized) == 8 and serialized[0].dtype == mx.uint32
        restored = handler.deserialize_state(serialized, meta_state=meta)
        assert type(restored) is QSAQuantizedKVCache
        assert (restored.group_size, restored.bits, restored.offset) == (
            64,
            int(bits),
            7,
        )
        for p_orig, p_restored in zip(caches[1].keys, restored.keys):
            assert mx.array_equal(p_orig[..., :7, :], p_restored[..., :7, :]).item()
        for p_orig, p_restored in zip(caches[1].values, restored.values):
            assert mx.array_equal(p_orig[..., :7, :], p_restored[..., :7, :]).item()
        assert mx.array_equal(caches[1].index_keys, restored.index_keys).item()
        assert mx.array_equal(
            caches[1].index_position_ids, restored.index_position_ids
        ).item()

        other = QSAQuantizedKVCache(group_size=64, bits=int(bits))
        _fill(other, 4)
        merged = QSAQuantizedKVCache.merge([caches[1], other])
        assert type(merged) is BatchQSAQuantizedKVCache
        assert merged.offset.tolist() == [7, 4]
        assert merged.left_padding.tolist() == [0, 3]
        extracted = merged.extract(1)
        assert type(extracted) is QSAQuantizedKVCache
        assert extracted.offset == 4 and extracted.index_keys.shape == (1, 4, 16)
        b_handler = CacheTypeRegistry.get_handler_for_object(merged)
        b_meta = b_handler.serialize_meta_state(merged)
        b_ser = b_handler.serialize_state(merged)
        assert len(b_ser) == 10 and b_ser[0].dtype == mx.uint32
        assert b_ser[0].shape == (2, 2, 7, (64 * int(bits)) // 32)
        b_restored = b_handler.deserialize_state(b_ser, meta_state=b_meta)
        assert type(b_restored) is BatchQSAQuantizedKVCache
        assert b_restored.offset.tolist() == [7, 4]
        assert b_restored.left_padding.tolist() == [0, 3]
        for p_orig, p_restored in zip(merged.keys, b_restored.keys):
            assert mx.array_equal(p_orig, p_restored).item()
        assert _canonicalize_layer_cache_types(["BatchQSAQuantizedKVCache"]) == [
            "QSAQuantizedKVCache"
        ]


@pytest.mark.parametrize(("scheme", "bits"), [("affine8", 8.0), ("affine4", 4.0)])
def test_qwen4_qsa_quantized_ssd_prefix_cache_roundtrip_zero_shift(
    tmp_path, scheduler, scheme, bits
):
    from omlx.cache.hybrid_cache import ModelCacheConfig
    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache
    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, QSAQuantizedKVCache

    block_size = 16
    total_tokens = 32
    expected_types = [
        "ArraysCache",
        "QSAQuantizedKVCache",
        "ArraysCache",
        "QSAKVCache",
    ]

    def _new_prefix(cache_dir, expected_bits=bits, layer_types=expected_types):
        ssd = PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_size_bytes=32 * 1024**2,
            hot_cache_max_bytes=0,  # Force real safetensors disk load on fetch.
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
        dummy_model = SimpleNamespace(layers=[object()] * 4)
        return BlockAwarePrefixCache(dummy_model, paged, ssd), ssd

    mx.random.seed(901 + int(bits))
    scheduler._turboquant_kv_scheme = scheme
    scheduler._turboquant_kv_bits = bits

    caches = [
        ArraysCache(size=2),
        QSAQuantizedKVCache(group_size=64, bits=int(bits)),
        ArraysCache(size=2),
        QSAKVCache(),
    ]
    for arr_cache in (caches[0], caches[2]):
        arr_cache[0] = mx.random.normal((1, 2, 4)).astype(mx.bfloat16)
        arr_cache[1] = mx.random.normal((1, 2, 4, 4)).astype(mx.bfloat16)

    # Mix text [0:16] and 3D MRoPE [16:32] positions across two blocks.
    pos_text = mx.arange(0, 16, dtype=mx.int32)[None]
    pos_mrope = mx.stack(
        [
            mx.full((1, 16), 16, dtype=mx.int32),
            mx.arange(16, 32, dtype=mx.int32)[None],
            mx.arange(100, 116, dtype=mx.int32)[None],
        ],
        axis=0,
    )
    for qsa_cache in (caches[1], caches[3]):
        for seg_pos in (pos_text, pos_mrope):
            k_seg = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
            v_seg = mx.random.normal((1, 2, 16, 64)).astype(mx.bfloat16)
            qsa_cache.update_and_fetch(k_seg, v_seg)
            qsa_cache.update_indexer(
                mx.random.normal((1, 16, 16)).astype(mx.bfloat16), seg_pos
            )
    mx.eval([c.state for c in caches])

    # Extract per-layer state dicts the same way Scheduler._extract_cache_states does,
    # deliberately setting model_cache_config to base QSAKVCache to verify class_name wins.
    extracted = []
    for _layer_idx, cache_obj in enumerate(caches):
        handler = CacheTypeRegistry.get_handler_for_object(cache_obj)
        cls_name = type(cache_obj).__name__
        base_type = (
            "QSAKVCache"
            if cls_name == "QSAQuantizedKVCache"
            else cls_name
        )
        extracted.append(
            {
                "state": handler.serialize_state(cache_obj),
                "meta_state": handler.serialize_meta_state(cache_obj),
                "class_name": cls_name,
                "cache_type": base_type,
            }
        )
    model_cache_config = ModelCacheConfig.from_type_list(
        ["ArraysCache", "QSAKVCache", "ArraysCache", "QSAKVCache"],
        model_name="qwen4-qsa-ssd-test",
    )

    tokens = list(range(100, 100 + total_tokens))
    cache_dir = tmp_path / f"ssd_{int(bits)}"
    prefix_write, ssd_write = _new_prefix(cache_dir)
    try:
        table = prefix_write.store_cache(
            "req-write",
            tokens,
            extracted,
            model_cache_config=model_cache_config,
        )
        assert table is not None and table.num_tokens == total_tokens
        assert ssd_write.wait_for_pending_writes(timeout=10.0)
    finally:
        ssd_write.close()

    import shutil

    from omlx.cache.paged_cache import BlockTable

    # Reopen from cold disk (no hot cache, new PagedCacheManager & BlockAwarePrefixCache).
    prefix_read, ssd_read = _new_prefix(cache_dir)
    try:
        table, remaining = prefix_read.fetch_cache("req-read", tokens + [999])
        assert table is not None and table.num_tokens == total_tokens
        assert remaining == [999]
        restored = prefix_read.reconstruct_cache(table)
        assert restored is not None
        assert type(restored[1]) is QSAQuantizedKVCache
        assert (restored[1].group_size, restored[1].bits, restored[1].offset) == (
            64,
            int(bits),
            total_tokens,
        )
        assert type(restored[3]) is QSAKVCache

        for orig_part, rest_part in zip(caches[1].keys, restored[1].keys):
            assert mx.array_equal(orig_part[..., :total_tokens, :], rest_part).item()
        for orig_part, rest_part in zip(caches[1].values, restored[1].values):
            assert mx.array_equal(orig_part[..., :total_tokens, :], rest_part).item()
        assert mx.array_equal(caches[1].index_keys, restored[1].index_keys).item()
        # Mixed text + 3D MRoPE promotes index_position_ids to [3, 1, total_tokens].
        orig_pos = caches[1].index_position_ids
        rest_pos = restored[1].index_position_ids
        assert rest_pos.shape == (3, 1, total_tokens)
        assert mx.array_equal(orig_pos, rest_pos).item()

        # Re-running _apply_turboquant_kv_convert must be a strict no-op (0% shift).
        before_k_w = mx.array(restored[1].keys[0])
        scheduler._apply_turboquant_kv_convert(restored)
        assert type(restored[1]) is QSAQuantizedKVCache
        assert mx.array_equal(before_k_w, restored[1].keys[0]).item()
    finally:
        ssd_read.close()

    # Wrong bit depth or BF16 expected signature must reject/sweep cleanly.
    wrong_dir = tmp_path / f"ssd_wrong_{int(bits)}"
    shutil.copytree(cache_dir, wrong_dir)
    other_bits = 8.0 if bits == 4.0 else 4.0
    prefix_wrong_bits, ssd_wrong_bits = _new_prefix(
        wrong_dir, expected_bits=other_bits
    )
    try:
        wrong_table, _ = prefix_wrong_bits.fetch_cache(
            "req-wrong-bits", tokens + [999]
        )
        assert (
            wrong_table is None
            or prefix_wrong_bits.reconstruct_cache(wrong_table) is None
        )
    finally:
        ssd_wrong_bits.close()

    bf16_dir = tmp_path / f"ssd_bf16_{int(bits)}"
    shutil.copytree(cache_dir, bf16_dir)
    prefix_bf16, ssd_bf16 = _new_prefix(
        bf16_dir,
        expected_bits=None,
        layer_types=["ArraysCache", "QSAKVCache", "ArraysCache", "QSAKVCache"],
    )
    try:
        bf16_table, _ = prefix_bf16.fetch_cache("req-bf16", tokens + [999])
        assert (
            bf16_table is None or prefix_bf16.reconstruct_cache(bf16_table) is None
        )
    finally:
        ssd_bf16.close()

    # Legacy 4-element dense payload tagged with QSAQuantizedKVCache must miss cleanly.
    prefix_legacy, ssd_legacy = _new_prefix(tmp_path / f"legacy_{int(bits)}")
    try:
        block = prefix_legacy.paged_cache.allocate_block()
        block.block_hash = b"legacy-4elem-hash"
        block.token_count = 16

        table = BlockTable(
            request_id="req-legacy", block_ids=[block.block_id], num_tokens=16
        )
        legacy_layer = (
            "__nstate__",
            "QSAKVCache",
            [
                mx.zeros((1, 2, 16, 64), dtype=mx.bfloat16),
                mx.zeros((1, 2, 16, 64), dtype=mx.bfloat16),
                mx.zeros((1, 16, 16), dtype=mx.bfloat16),
                mx.zeros((1, 1, 16), dtype=mx.int32),
            ],
        )
        ssd_legacy.load_block_with_metadata = lambda h: (
            [
                (mx.zeros((1, 2, 4)), mx.zeros((1, 2, 4, 4))),
                legacy_layer,
                (mx.zeros((1, 2, 4)), mx.zeros((1, 2, 4, 4))),
                (
                    mx.zeros((1, 2, 16, 64)),
                    mx.zeros((1, 2, 16, 64)),
                    mx.zeros((1, 16, 16)),
                    mx.zeros((1, 1, 16), dtype=mx.int32),
                ),
            ],
            {
                "model_name": "qwen4-qsa-ssd-test",
                "num_layers": 4,
                "block_size": 16,
                "layer_cache_types": expected_types,
                "layer_meta_states": [(), ("16", "64", str(int(bits))), (), ()],
            },
        )
        assert prefix_legacy.reconstruct_cache(table) is None
    finally:
        ssd_legacy.close()
