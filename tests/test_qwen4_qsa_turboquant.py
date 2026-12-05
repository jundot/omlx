# SPDX-License-Identifier: Apache-2.0
"""TurboQuant-packed Qwen4 QSA caches (``QSATurboQuantKVCache``).

K/V are mlx-vlm TurboQuant MSE states; the indexer's raw keys, positions and
pooled block bank stay float. Decode and verify rows attend the packed states
with ``qsa_turboquant_attention``; every other caller sees dequantized float
K/V.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from omlx.cache.type_registry import CacheTypeRegistry
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.scheduler import Scheduler

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
qsa_turboquant = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_turboquant")

HQ, HKV, D, IH, ID, RATIO, TOPK = 16, 2, 256, 4, 128, 4, 512
SCALE = D**-0.5


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(qsa_turboquant, "DISABLED", False)
    monkeypatch.setattr(qsa_turboquant, "_FAILED", {})
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_DISABLED", False)
    monkeypatch.setattr(qsa_fast, "_DECODE_SELECT_FAILED", {})


def _float_cache(tokens: int, seed: int = 0, dtype=mx.bfloat16, rank: int = 3):
    """A float QSAKVCache with ``tokens`` random K/V and indexer rows."""
    mx.random.seed(seed)
    cache = language.QSAKVCache()
    keys = (mx.random.normal((1, HKV, tokens, D)) * 0.5).astype(dtype)
    values = mx.random.normal((1, HKV, tokens, D)).astype(dtype)
    cache.update_and_fetch(keys, values)
    positions = mx.arange(tokens, dtype=mx.int32)[None]
    if rank == 3:
        positions = mx.broadcast_to(positions[None], (3, 1, tokens))
    cache.update_indexer(mx.random.normal((1, tokens, ID)).astype(dtype), positions)
    mx.eval([a for a in cache.state if a is not None])
    return cache


def _bank(cache, blocks: int, seed: int = 1, dtype=mx.bfloat16):
    mx.random.seed(seed)
    return mx.random.normal((1, blocks, ID)).astype(dtype)


def _attend(cache, queries, index_queries, bank, past):
    return qsa_turboquant.qsa_turboquant_attention(
        queries,
        cache.packed,
        cache.key_codec,
        cache.value_codec,
        index_queries,
        bank,
        past_len=past,
        compress_ratio=RATIO,
        block_topk=TOPK,
        scale=SCALE,
    )


def _selected_tokens(index_queries, bank, key_tokens, row):
    blocks = key_tokens // RATIO
    if blocks <= TOPK:
        # Inside the block budget a row attends every key.
        return mx.arange(key_tokens, dtype=mx.int32)
    scores = index_queries[:, :, row : row + 1].astype(mx.float32) @ mx.expand_dims(
        bank[:, :blocks], 1
    ).astype(mx.float32).transpose(0, 1, 3, 2)
    mask = qsa_fast.decode_block_selection_mask(
        scores,
        head_dim=ID,
        key_tokens=key_tokens,
        compress_ratio=RATIO,
        block_topk=TOPK,
    )
    if mask is None:
        pytest.skip("decode selection kernel unavailable")
    flags = np.array(mask.reshape(-1)[:key_tokens])
    return mx.array(np.nonzero(flags)[0].astype(np.int32))


@pytest.mark.parametrize("bits", [8, 4, 2])
@pytest.mark.parametrize(
    "past,rows",
    # Inside the budget, a window across its edge, past it.
    [(3, 1), (700, 3), (2047, 4), (2051, 1), (9000, 3), (20001, 4)],
)
def test_packed_rows_match_float_attention_over_the_dequantized_cache(bits, past, rows):
    """FP32 SDPA over the dequantized selected K/V, to rounding."""
    cache = _float_cache(past + rows).to_turboquant(bits)
    mx.random.seed(7)
    queries = mx.random.normal((1, HQ, rows, D)).astype(mx.bfloat16)
    index_queries = mx.random.normal((1, IH, rows, ID)).astype(mx.bfloat16)
    bank = _bank(cache, (past + rows) // RATIO)
    output = _attend(cache, queries, index_queries, bank, past)
    assert output is not None, qsa_turboquant._FAILED
    assert output.shape == (rows, HQ, D) and output.dtype == mx.bfloat16
    keys, values = cache.dequantize_for_apc()
    for row in range(rows):
        tokens = _selected_tokens(index_queries, bank, past + row + 1, row)
        k = mx.take(keys, tokens, axis=2).astype(mx.float32)
        v = mx.take(values, tokens, axis=2).astype(mx.float32)
        q = queries[:, :, row : row + 1].astype(mx.float32)
        want = mx.fast.scaled_dot_product_attention(
            q,
            mx.repeat(k, HQ // HKV, axis=1),
            mx.repeat(v, HQ // HKV, axis=1),
            scale=SCALE,
        )[0, :, 0]
        np.testing.assert_allclose(
            np.array(output[row].astype(mx.float32)),
            np.array(want),
            rtol=2e-2,
            atol=2e-2,
        )


@pytest.mark.parametrize("past,rows", [(500, 3), (2046, 8), (2051, 4), (16383, 3)])
def test_a_packed_row_does_not_depend_on_its_window(past, rows):
    cache = _float_cache(past + rows, seed=3).to_turboquant(8)
    mx.random.seed(11)
    queries = mx.random.normal((1, HQ, rows, D)).astype(mx.bfloat16)
    index_queries = mx.random.normal((1, IH, rows, ID)).astype(mx.bfloat16)
    bank = _bank(cache, (past + rows) // RATIO)
    window = _attend(cache, queries, index_queries, bank, past)
    assert window is not None
    for row in range(rows):
        position = past + row
        single = _attend(
            cache,
            mx.contiguous(queries[:, :, row : row + 1]),
            mx.contiguous(index_queries[:, :, row : row + 1]),
            bank[:, : (position + 1) // RATIO],
            position,
        )
        assert single is not None
        assert mx.array_equal(window[row], single[0]).item(), row


def test_packed_rows_fail_closed():
    cache = _float_cache(2060).to_turboquant(8)
    queries = mx.zeros((1, HQ, 2, D), dtype=mx.bfloat16)
    index_queries = mx.zeros((1, IH, 2, ID), dtype=mx.bfloat16)
    bank = _bank(cache, 2060 // RATIO)
    assert _attend(cache, queries, index_queries, bank, 2058) is not None
    # Inside the budget too.
    assert (
        _attend(cache, queries, index_queries, _bank(cache, 2052 // RATIO), 2050)
        is not None
    )
    # A window inside the budget needs neither index queries nor a bank, even
    # before the first complete block.
    assert _attend(cache, queries, None, None, 1) is not None
    # A short bank, a dense-rotation codec.
    assert _attend(cache, queries, index_queries, bank[:, :-1], 2058) is None
    codec = cache.key_codec
    try:
        codec.use_rht = False
        assert _attend(cache, queries, index_queries, bank, 2058) is None
    finally:
        codec.use_rht = True


def test_conversion_packs_kv_and_keeps_the_indexer_state():
    source = _float_cache(5000, seed=4)
    bank = source.pooled_indexer_keys(RATIO, lambda x: x, lambda x, p: x, cache_tag="t")
    mx.eval(bank)
    keys, values = (mx.array(a) for a in source.state[:2])
    index_keys, positions = (mx.array(a) for a in source.state[2:])
    cache = source.to_turboquant(8)
    assert type(cache) is language.QSATurboQuantKVCache
    assert not hasattr(cache, "bits")
    assert cache.offset == 5000 and cache.size() == 5000
    assert mx.array_equal(cache.index_keys, index_keys).item()
    assert mx.array_equal(cache.index_position_ids, positions).item()
    # The pooled bank carries over: no re-pooling of completed blocks.
    assert cache._pooled_index_offset == 5000 // RATIO
    assert (
        cache.pooled_indexer_keys(RATIO, lambda x: x, lambda x, p: x, cache_tag="t")
        is not None
    )
    assert cache._pooled_index_offset == 5000 // RATIO
    restored_keys, restored_values = cache.dequantize_for_apc()
    assert restored_keys.dtype == keys.dtype
    for got, want in ((restored_keys, keys), (restored_values, values)):
        got, want = np.array(got.astype(mx.float32)), np.array(want.astype(mx.float32))
        cosine = (got * want).sum(-1) / (
            np.linalg.norm(got, axis=-1) * np.linalg.norm(want, axis=-1)
        )
        # mlx-vlm's 8-bit MSE codec: ~0.99992 on average; its codebook clips
        # the rare coordinate past ~3.7 sigma (worst vector here ~0.992).
        assert cosine.mean() > 0.9998 and cosine.min() > 0.99
    # K/V at about half the float bytes (8-bit codes plus FP16 norms).
    used = cache.packed[..., : cache.offset, :]
    assert used.nbytes < 0.6 * (keys.nbytes + values.nbytes)
    assert cache.packed.shape[2] % cache.step == 0
    assert cache.nbytes == cache.packed.nbytes + cache.indexer_nbytes


def test_appends_trim_and_extract():
    cache = _float_cache(3000, seed=5).to_turboquant(4)
    mx.random.seed(6)
    keys = mx.random.normal((1, HKV, 3, D)).astype(mx.bfloat16)
    values = mx.random.normal((1, HKV, 3, D)).astype(mx.bfloat16)
    fetched_keys, fetched_values = cache.update_and_fetch(keys, values)
    assert fetched_keys.shape == (1, HKV, 3003, D)
    assert mx.array_equal(fetched_keys[..., 3000:, :], keys).item()
    cache.update_indexer(
        mx.zeros((1, 3, ID), dtype=mx.bfloat16),
        mx.broadcast_to(mx.arange(3000, 3003, dtype=mx.int32)[None, None], (3, 1, 3)),
    )
    assert cache.offset == 3003
    assert cache.trim(2) == 2
    assert cache.offset == 3001 and cache.index_keys.shape[1] == 3001
    copy = cache.extract(0)
    assert copy.offset == 3001
    for a, b in zip(copy.dequantize_for_apc(), cache.dequantize_for_apc()):
        assert mx.array_equal(a, b).item()
    cache.filter([])
    assert cache.empty() and cache.offset == 0


def test_batching_joins_as_float_qsa_rows():
    packed = _float_cache(2100, seed=8).to_turboquant(8)
    keys, values = packed.dequantize_for_apc()
    batch = packed.to_batch([0])
    assert type(batch) is language.BatchQSAKVCache
    merged = language.QSATurboQuantKVCache.merge([packed, _float_cache(2100, seed=9)])
    assert type(merged) is language.BatchQSAKVCache
    merged_keys, merged_values = merged.kv_cache.state[:2]
    assert mx.array_equal(merged_keys[:1, :, -2100:], keys).item()
    assert mx.array_equal(merged_values[:1, :, -2100:], values).item()


def test_store_handler_persists_dense_blocks_and_restores_float():

    packed = _float_cache(1024, seed=10).to_turboquant(8)
    handler = CacheTypeRegistry.get_handler_by_class_name("QSATurboQuantKVCache")
    state = handler.serialize_state(packed)
    keys, values = packed.dequantize_for_apc()
    assert mx.array_equal(state[0], keys).item()
    assert mx.array_equal(state[1], values).item()
    restored = handler.deserialize_state(state)
    assert type(restored) is language.QSAKVCache
    assert restored.offset == 1024
    assert mx.array_equal(restored.index_keys, packed.index_keys).item()


def _scheduler(bits=8.0, scheme="turboquant", skip_last=True):

    stub = SimpleNamespace(
        _model_uses_mla=lambda: False,
        _model_uses_attention_sinks=lambda: False,
        _turboquant_kv_bits=bits,
        _turboquant_kv_scheme=scheme,
        _turboquant_skip_last=skip_last,
        model=None,
    )
    return Scheduler, stub


def _layers():
    return [
        language.ArraysCache(size=2),
        _float_cache(300, seed=12),
        language.ArraysCache(size=2),
        _float_cache(300, seed=13),
    ]


@pytest.mark.parametrize("skip_last", [True, False])
def test_scheduler_packs_qsa_layers_after_prefill(skip_last):
    scheduler, stub = _scheduler(skip_last=skip_last)
    layers = _layers()
    assert scheduler._turboquant_eligible(stub, layers) is True
    scheduler._apply_turboquant_kv_convert(stub, layers)
    assert type(layers[1]) is language.QSATurboQuantKVCache
    assert type(layers[3]) is (
        language.QSAKVCache if skip_last else language.QSATurboQuantKVCache
    )
    assert layers[1].turboquant_bits == 8.0
    # Already packed layers are left alone; the eligibility holds.
    assert scheduler._turboquant_eligible(stub, layers) is True
    packed = layers[1]
    scheduler._apply_turboquant_kv_convert(stub, layers)
    assert layers[1] is packed


@pytest.mark.parametrize(
    "bits,scheme", [(3.5, "turboquant"), (8.0, "affine8"), (4.0, "affine4")]
)
def test_scheduler_leaves_qsa_float_for_other_formats(bits, scheme):
    scheduler, stub = _scheduler(bits=bits, scheme=scheme)
    layers = _layers()
    assert scheduler._turboquant_eligible(stub, layers) is False


def test_empty_qsa_layers_pack_for_a_one_token_prompt():
    scheduler, stub = _scheduler(skip_last=False)
    layers = [language.ArraysCache(size=2), language.QSAKVCache()]
    scheduler._apply_turboquant_kv_empty(stub, layers)
    assert type(layers[1]) is language.QSATurboQuantKVCache
    assert layers[1].empty()


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("rows", [1, 4, 300])
def test_pack_kernel_codes_what_the_codec_codes(bits, rows):
    """One-launch packing against mlx-vlm's codec: the same norms and codes,
    up to coordinates a rounding step from a codebook midpoint."""
    cache = language.QSATurboQuantKVCache(bits)
    mx.random.seed(21)
    keys = (mx.random.normal((1, HKV, rows, D)) * 0.5).astype(mx.bfloat16)
    values = mx.random.normal((1, HKV, rows, D)).astype(mx.bfloat16)
    cache._ensure_codecs(keys)
    packed = qsa_turboquant.turboquant_pack(
        keys, values, cache.key_codec, cache.value_codec
    )
    assert packed is not None, qsa_turboquant._FAILED
    assert packed.shape == (1, HKV, rows, cache.row_words[2])
    # The pad words stay zero; the codec's own rows have the same layout.
    assert (packed[..., sum(cache.row_words[:2]) + 2 :] == 0).all().item()
    assert cache._codec_rows(keys, values).shape == packed.shape
    cache.packed, cache.offset = packed, rows
    for state, codec, vectors in (
        (cache.keys, cache.key_codec, keys),
        (cache.values, cache.value_codec, values),
    ):
        want = codec.quantize(vectors)
        assert state.norms.shape == want.norms.shape
        assert state.indices.shape == want.indices.shape
        np.testing.assert_allclose(
            np.array(state.norms.astype(mx.float32)),
            np.array(want.norms.astype(mx.float32)),
            rtol=1e-3,
        )
        got_codes = np.array(state.indices).view(np.uint8 if bits == 8 else np.uint32)
        want_codes = np.array(want.indices).view(np.uint8 if bits == 8 else np.uint32)
        assert (got_codes == want_codes).mean() > 0.995
        got = codec.dequantize(state)
        ref = codec.dequantize(want)
        assert (mx.abs(got - ref).max() < 0.05).item()


def test_generic_codec_never_takes_a_float_qsa_layer():
    """A QSA layer kept float (skip-last) stays QSAKVCache even when a plain
    KV layer follows it, and other schemes leave every QSA layer float."""

    plain = KVCache()
    plain.update_and_fetch(
        mx.random.normal((1, 2, 4, 32)), mx.random.normal((1, 2, 4, 32))
    )
    scheduler, stub = _scheduler(skip_last=True)
    layers = [_float_cache(300, seed=14), _float_cache(300, seed=15), plain]
    scheduler._apply_turboquant_kv_convert(stub, layers)
    assert type(layers[0]) is language.QSATurboQuantKVCache
    assert type(layers[1]) is language.QSAKVCache
    scheduler, stub = _scheduler(bits=4.0, scheme="affine4")
    layers = _layers()
    scheduler._apply_turboquant_kv_convert(stub, layers)
    assert type(layers[1]) is language.QSAKVCache
    assert type(layers[3]) is language.QSAKVCache


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_unpack_kernel_dequantizes_as_the_codec(bits):
    """One-launch dense K/V of packed rows: mlx-vlm's dequantize, to rounding
    of the FP32 transform and the cache dtype."""
    cache = _float_cache(700, seed=31).to_turboquant(bits)
    rows = cache.packed[..., : cache.offset, :]
    dense = qsa_turboquant.turboquant_unpack(
        rows, cache.key_codec, cache.value_codec, mx.bfloat16
    )
    assert dense is not None, qsa_turboquant._FAILED
    for got, state, codec in (
        (dense[0], cache.keys, cache.key_codec),
        (dense[1], cache.values, cache.value_codec),
    ):
        want = codec.dequantize(state).astype(mx.float32)
        assert got.shape == want.shape and got.dtype == mx.bfloat16
        err = mx.abs(got.astype(mx.float32) - want).max().item()
        assert err <= 1e-2 * (mx.abs(want).max().item() + 1e-6)
    # The cache's dense views use it.
    keys, values = cache.dequantize_for_apc()
    assert (
        mx.array_equal(keys, dense[0]).item()
        and mx.array_equal(values, dense[1]).item()
    )
