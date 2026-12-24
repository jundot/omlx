"""CED scheduler contracts, short suffixes, and DSpark context continuity."""

import mlx.core as mx
import numpy as np
import pytest
from test_deepseek_v41 import load_reference_weights, tiny_ced

from omlx.cache.paged_ssd_cache import (
    PagedSSDCacheManager,
    numerics_revision_for_model,
)
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.deepseek_v41 import language as v41_lang
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.language import Attention
from omlx.patches.deepseek_v41.model import Model
from omlx.patches.mlx_lm_mtp import prompt_priming
from omlx.prefill.packed import (
    PackedBatch,
    PackedRow,
    PackedRows,
    install_packed_prefill,
    run_packed_prefill,
)
from tests.test_deepseek_v41_fused_decode import build as build_fused_decode_model


def make_model(mtp=False, targets=(3, 4, 5), **config):
    kwargs = {}
    if mtp:
        kwargs = dict(
            preserve_mtp=True,
            n_mtp_layers=3,
            dspark_block_size=3,
            dspark_noise_token_id=2,
            dspark_target_layer_ids=targets,
            dspark_n_routed_experts=2,
            dspark_n_activated_experts=1,
            dspark_markov_rank=32,
            compress_ratios=(0, 2, 2, 1, 1, 1, 0, 0, 0),
        )
    model = Model(tiny_ced(**kwargs, **config))
    load_reference_weights(model.language_model)
    model.language_model.configure_mtp(mtp, 3)
    return model


@pytest.mark.parametrize("suffix", [1, 4])
def test_short_suffix_preserves_positions_and_window(suffix, monkeypatch):
    model = make_model().language_model
    prefix = mx.array([[5, 9, 3, 12, 20, 7]])
    cache, baseline = model.make_cache(), model.make_cache()
    model._omlx_prefill(prefix, cache=cache)
    model._omlx_prefill(prefix, cache=baseline)
    ids = mx.array([[21 + i for i in range(suffix)]])
    expected = model(ids, cache=baseline)
    seen = []
    original = Attention.__call__

    def observe(self, x, cache, shared, start, **kwargs):
        seen.append((self._layer, start, x.shape[1]))
        return original(self, x, cache, shared, start, **kwargs)

    monkeypatch.setattr(Attention, "__call__", observe)
    actual = model._omlx_prefill(ids, cache=cache)
    np.testing.assert_array_equal(actual, expected)
    assert seen == [(i, 6, suffix) for i in range(6)]
    for a, b in zip(cache, baseline):
        assert a.size() == b.size() == 6 + suffix
        assert a[1].shape[1] == 4
        for x, y in zip(a.cache, b.cache):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("follow", [7, 2])
def test_skipped_decoder_tail_matches_running_it(follow):
    """A cache-only chunk announced to be followed by another stops at the
    midpoint. A longer next chunk replaces the decoder windows; a shorter one
    than announced replays them. Later outputs and caches match running the
    decoder."""
    model = make_model().language_model
    first = mx.array([[5, 9, 3, 12, 20, 7, 4]])
    nxt = mx.array([[8, 2, 11, 6, 13, 10, 1][:follow]])
    skipped, baseline = model.make_cache(), model.make_cache()
    model._omlx_prefill(first, cache=skipped, next_prefill_tokens=7)
    model._omlx_prefill(first, cache=baseline)
    assert skipped[3].has_pending() and not baseline[3].has_pending()
    model._omlx_prefill(nxt, cache=skipped)
    model._omlx_prefill(nxt, cache=baseline)
    assert not skipped[3].has_pending()
    token = mx.array([[30]])
    np.testing.assert_array_equal(
        model(token, cache=skipped), model(token, cache=baseline)
    )
    for a, b in zip(skipped, baseline):
        assert len(a.cache) == len(b.cache) == 7
        for x, y in zip(a.cache, b.cache):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("pool, limit", [(0, 1 << 29), (3 << 28, 3 << 28), (1 << 31, 1 << 30)])
@pytest.mark.parametrize("last", [5, 2])
def test_a_short_chunk_that_runs_the_held_tail_bounds_the_pool(last, pool, limit, monkeypatch):
    model = make_model().language_model
    cache = model.make_cache()
    model._omlx_prefill(mx.array([[3, 9, 7, 12, 20, 7, 4]]), cache=cache, next_prefill_tokens=5)
    limits = []
    real = mx.set_cache_limit
    monkeypatch.setattr(v41_lang, "_prefill_cache_limit", lambda: 1 << 30)
    monkeypatch.setattr(v41_lang.mx, "set_cache_limit", lambda n: limits.append(n) or real(n))
    monkeypatch.setattr(v41_lang.mx, "get_cache_memory", lambda: pool)
    model._omlx_prefill(mx.array([[5, 9, 3, 12, 20][:last]]), cache=cache)
    assert limits[0] == limit and len(limits) == 2


@pytest.mark.parametrize("wide", [False, True])
def test_ced_prefill_matches_full_prefill(wide):
    config = dict(index_topk=64, candidate_topk_blocks=64) if wide else {}
    model = make_model(**config).language_model
    ids = mx.array([[3 + (7 * i) % 50 for i in range(20)]])
    sizes = [7, 7, 5]
    runs = []
    for ced in (True, False):
        model._config.ced_prefill = ced
        cache, start = model.make_cache(), 0
        for k, n in enumerate(sizes):
            out = model._omlx_prefill(
                ids[:, start : start + n],
                cache=cache,
                next_prefill_tokens=(sizes + [0])[k + 1],
                skip_logits=True,
            )
            assert ced or out.shape[1] == n
            start += n
        windows = [item[1] for item in cache]
        suffix = model(ids[:, 19:], cache=cache)
        decoded = model(mx.array([[30]]), cache=cache)
        runs.append(([*windows, suffix, decoded], cache))
    (logits, cache), (expected, baseline) = runs
    for x, y in zip(logits, expected):
        np.testing.assert_array_equal(x, y)
    for a, b in zip(cache, baseline):
        for x, y in zip(a.cache, b.cache):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("image", [False, True])
def test_ced_pending_text_after_cached_prefix(image):
    model = v41_lang.LanguageModel(
        tiny_ced(window_size=6, vision_n_layers=1, image_token_id=61)
    )
    load_reference_weights(model)
    prefix = mx.array([[3, 10, 17, 24]])
    text = mx.array([[31, 38, 45, 52, 9, 16, 23]])
    suffix = mx.array([[30, 61, 44, 51, 8, 15, 22]] if image else [[30, 37]])
    embeds = model.embed(suffix) if image else None

    def run(ced):
        model._config.ced_prefill = ced
        cache = model.make_cache()
        model._omlx_prefill(prefix, cache=cache)
        model._omlx_prefill(text, cache=cache, next_prefill_tokens=7)
        model._omlx_prefill(suffix, cache=cache, inputs_embeds=embeds)
        return model(mx.array([[44]]), cache=cache)

    np.testing.assert_array_equal(run(True), run(False))


@pytest.mark.parametrize("follow", [7, 2])
def test_skipped_decoder_tail_keeps_dspark_priming(follow):
    """With every DSpark target after the midpoint, a skipped chunk captures
    nothing and a replay captures its window, so the draft context matches."""
    model = make_model(mtp=True, targets=(4, 5)).language_model
    first = mx.array([[5, 9, 3, 12, 20, 7, 4]])
    nxt = mx.array([[8, 2, 11, 6, 13, 10, 1][:follow]])
    runs = []
    for announced in (7, 0):
        cache = model.make_cache()
        model._omlx_prefill(first, cache=cache, next_prefill_tokens=announced)
        assert cache[3].has_pending() == bool(announced)
        model._omlx_prefill(nxt, cache=cache)
        context = model._omlx_mtp_prime_ctx
        offset = context.expected_target_offset
        keys = [np.asarray(c.keys.astype(mx.float32)) for c in context.caches]
        logits = np.asarray(model(mx.array([[30]]), cache=cache))
        runs.append((offset, keys, logits))
    (offset, keys, logits), (expected_offset, expected_keys, expected) = runs
    assert offset == expected_offset == 7 + follow
    for a, b in zip(keys, expected_keys):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(logits, expected)


def test_dspark_drafts_keep_the_a16_path():
    model = make_model(mtp=True, a8_prefill=True).language_model
    assert model.layers[1].ffn._a8_min_tokens == 128
    assert model.mtp[0].ffn._a8_min_tokens is None


def test_pending_replay_survives_single_row_batches():
    """A one-row batch keeps the replay slots through a write; a write to a
    mixed batch would drop them, so it is refused."""
    pending = DeepseekV41Cache(1)
    pending.cache = [mx.array([4], mx.int32)] + [None] * 6
    pending.set_pending(
        (
            mx.zeros((1, 2, 4, 8)),
            mx.zeros((1, 2, 4)),
            mx.zeros((1, 2, 3), mx.int32),
            mx.zeros((1, 2, 0), mx.int32),
        )
    )
    batch = DeepseekV41Cache.merge([pending])
    batch[0] = mx.array([4], mx.int32)
    assert batch.has_pending() and len(batch.pending()) == 4
    plain = DeepseekV41Cache(1)
    plain.cache = [mx.array([3], mx.int32)] + [None] * 6
    mixed = DeepseekV41Cache.merge([pending, plain])
    with pytest.raises(ValueError, match="cannot be batched"):
        mixed[0] = mx.array([4, 3], mx.int32)


def test_scoring_and_explicit_capture_are_full_depth():
    model = make_model(mtp=True)
    adapter = VLMModelAdapter(model)
    ids = mx.array([[3 + i % 20 for i in range(13)]])
    baseline = adapter(ids, cache=adapter.make_cache())
    model.config.ced_prefill = False
    expected = adapter(ids, cache=adapter.make_cache())
    np.testing.assert_array_equal(baseline, expected)
    model.config.ced_prefill = True
    tail = adapter._omlx_prefill(ids, cache=adapter.make_cache())
    assert tail.shape == (1, 4, 64)
    logits, hidden = model.language_model(
        ids, cache=adapter.make_cache(), return_hidden=True
    )
    assert logits.shape[1] == hidden.shape[1] == 13
    cache = adapter.make_cache()
    with pytest.raises(ValueError, match="full hidden/verify"):
        adapter._omlx_prefill(ids, cache=cache, return_hidden=True)
    assert all(c.size() == 0 for c in cache)


def test_dspark_ring_and_rollback_after_ced_prefill():
    model = make_model(mtp=True).language_model
    cache = model.make_cache()
    for start, count in [(0, 13), (13, 9), (22, 2)]:
        model._omlx_prefill(mx.array([[3 + i % 20 for i in range(count)]]), cache=cache)
        context = model._omlx_mtp_prime_ctx
        assert context.expected_target_offset == start + count
        assert all(
            c.offset == start + count and c.keys.shape[2] == 4 for c in context.caches
        )
    reference = model.make_cache()
    for a, b in zip(cache, reference):
        b.cache = list(a.cache)
    ids = mx.array([[21, 22, 23]])
    logits, hidden = model(ids, cache=cache, return_hidden=True, n_confirmed=1)
    assert logits.shape[1] == hidden.shape[1] == 3
    assert model.mtp_partial_rollback(cache, 1, 2)
    model(ids[:, :2], cache=reference, return_hidden=True)
    for a, b in zip(cache, reference):
        for x, y in zip(a.cache, b.cache):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(
        model(mx.array([[25]]), cache=cache), model(mx.array([[25]]), cache=reference)
    )


def test_ced_and_full_prefill_blocks_share_one_ssd_budget(tmp_path):
    full = numerics_revision_for_model(
        VLMModelAdapter(Model(tiny_ced(ced_prefill=False)))
    )
    ced = numerics_revision_for_model(VLMModelAdapter(Model(tiny_ced())))
    assert full is None
    assert ced == "ced-prefill-2"

    data = [(mx.zeros((1, 2, 32, 8)), mx.zeros((1, 2, 32, 8)))]

    def open_manager(numerics, max_size):
        manager = PagedSSDCacheManager(
            cache_dir=tmp_path,
            max_size_bytes=max_size,
            expected_model_name="v41",
            expected_num_layers=1,
            expected_block_size=32,
        )
        manager.set_expected_layer_signature(["KVCache"], numerics=numerics)
        manager.invalidate_stale_layer_signature()
        return manager

    def save(manager, block_hash):
        assert manager.save_block(
            block_hash, data, 32, model_name="v41", layer_cache_types=["KVCache"]
        )

    manager = open_manager(ced, 1 << 30)
    save(manager, b"\x01" * 32)
    manager.close()
    (ced_file,) = tmp_path.glob("*/*.safetensors")
    block_size = ced_file.stat().st_size

    # Full prefill must not hit the CED block, but still counts and evicts it.
    manager = open_manager(full, block_size * 3 // 2)
    assert not manager.has_block(b"\x01" * 32)
    assert manager._directory_index.total_size == block_size
    save(manager, b"\x02" * 32)
    manager.close()
    assert not ced_file.exists()

    manager = open_manager(ced, 1 << 30)
    assert not manager.has_block(b"\x02" * 32)
    manager.close()


def test_a8_prefill_blocks_get_their_own_numerics_revision():
    def revision(**config):
        return numerics_revision_for_model(VLMModelAdapter(Model(tiny_ced(**config))))

    assert revision(ced_prefill=False, a8_prefill=True) == "a8-prefill-1"
    assert revision(a8_prefill=True) == "a8-prefill-1,ced-prefill-2"


def test_bos_sink_guard_blocks_get_their_own_numerics_revision():
    model = Model(tiny_ced(ced_prefill=False, bos_sink_guard=True))
    assert numerics_revision_for_model(VLMModelAdapter(model)) == "bos-sink-guard-1"


def test_vlm_adapter_skip_lm_head_skips_project_logits(monkeypatch):
    model = make_model(ced_prefill=False)
    adapter = VLMModelAdapter(model)
    assert adapter.supports_skip_lm_head is True
    calls = []
    orig = v41_lang.project_logits

    def record(x, w):
        calls.append(tuple(x.shape))
        return orig(x, w)

    monkeypatch.setattr(v41_lang, "project_logits", record)
    ids = mx.array([[3, 4, 5, 6, 7]])
    cache = adapter.make_cache()
    out = adapter._omlx_prefill(ids, cache=cache, skip_lm_head=True)
    mx.eval([c.state for c in cache], out)
    assert calls == []
    assert out.shape[-1] == model.config.dim


@pytest.mark.parametrize("mtp", [False, True])
def test_packed_prefill_ced_and_dspark_priming_match_single_chunks(mtp):
    model = make_model(mtp=mtp, targets=(4, 5))
    adapter = VLMModelAdapter(model)
    assert install_packed_prefill(adapter)

    seq_a = [5, 9, 3, 12, 20, 7, 4, 8, 2, 11, 6, 13, 10, 1]
    seq_b = [14, 15, 16, 17, 18, 19, 20, 21, 22]
    seq_c = [4, 7, 10, 13, 16, 19, 22, 2, 5]

    ref_caches = []
    ref_prime = []
    ref_logits = []
    for rid, chunks in [
        ("a", [(seq_a[:7], 7), (seq_a[7:], 0)]),
        ("b", [(seq_b[:2], 7), (seq_b[2:], 0)]),
        ("c", [(seq_c[:7], 7), (seq_c[7:], 0)]),
    ]:
        ca = adapter.make_cache()
        if mtp:
            prompt_priming.prepare_prefix_context(
                adapter,
                request_id=f"ref-{rid}",
                prompt_tokens=sum((c for c, _ in chunks), []),
                prefix_len=0,
            )
        for tok, nxt in chunks:
            if mtp:
                prompt_priming.activate_request(adapter, f"ref-{rid}")
            adapter._omlx_prefill(
                mx.array([tok], dtype=mx.int32),
                cache=ca,
                next_prefill_tokens=nxt,
                skip_lm_head=True,
            )
            mx.eval([x.state for x in ca])
        ref_caches.append(ca)
        if mtp:
            prompt_priming.activate_request(adapter, f"ref-{rid}")
            ctx = model.language_model._omlx_mtp_prime_ctx
            ref_prime.append(
                (ctx.expected_target_offset, [np.asarray(k.keys.astype(mx.float32)) for k in ctx.caches])
            )
            prompt_priming.release_request(adapter, f"ref-{rid}")
        dec = adapter(mx.array([[30]], dtype=mx.int32), cache=ca)
        mx.eval(dec)
        ref_logits.append(dec)

    ca_a, ca_b, ca_c = adapter.make_cache(), adapter.make_cache(), adapter.make_cache()
    if mtp:
        for rid, seq in (("pack-a", seq_a), ("pack-b", seq_b), ("pack-c", seq_c)):
            prompt_priming.prepare_prefix_context(
                adapter, request_id=rid, prompt_tokens=seq, prefix_len=0
            )

    run_packed_prefill(
        adapter,
        [
            PackedRow("pack-a", mx.array([seq_a[:7]], dtype=mx.int32), ca_a, next_prefill_tokens=7),
            PackedRow("pack-b", mx.array([seq_b[:2]], dtype=mx.int32), ca_b, next_prefill_tokens=7),
            PackedRow("pack-c", mx.array([seq_c[:7]], dtype=mx.int32), ca_c, next_prefill_tokens=7),
        ],
    )
    mx.eval([x.state for ca in (ca_a, ca_b, ca_c) for x in ca])
    assert ca_a[3].has_pending() and not ca_b[3].has_pending() and ca_c[3].has_pending()

    run_packed_prefill(
        adapter,
        [
            PackedRow("pack-a", mx.array([seq_a[7:]], dtype=mx.int32), ca_a, next_prefill_tokens=0),
            PackedRow("pack-b", mx.array([seq_b[2:]], dtype=mx.int32), ca_b, next_prefill_tokens=0),
            PackedRow("pack-c", mx.array([seq_c[7:]], dtype=mx.int32), ca_c, next_prefill_tokens=0),
        ],
    )
    mx.eval([x.state for ca in (ca_a, ca_b, ca_c) for x in ca])
    assert not ca_a[3].has_pending() and not ca_b[3].has_pending() and not ca_c[3].has_pending()

    for idx, (rid, ca, ref_ca, ref_dec) in enumerate(
        zip(("pack-a", "pack-b", "pack-c"), (ca_a, ca_b, ca_c), ref_caches, ref_logits)
    ):
        if mtp:
            prompt_priming.activate_request(adapter, rid)
            ctx = model.language_model._omlx_mtp_prime_ctx
            exp_off, exp_keys = ref_prime[idx]
            assert ctx.expected_target_offset == exp_off
            for actual_k, exp_k in zip(ctx.caches, exp_keys):
                np.testing.assert_array_equal(np.asarray(actual_k.keys.astype(mx.float32)), exp_k)
            prompt_priming.release_request(adapter, rid)
        for a, b in zip(ca, ref_ca):
            assert a.size() == b.size() - 1
        dec = adapter(mx.array([[30]], dtype=mx.int32), cache=ca)
        mx.eval(dec)
        np.testing.assert_array_equal(dec, ref_dec)
        for a, b in zip(ca, ref_ca):
            for x, y in zip(a.cache, b.cache):
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(
    "trellis",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                mx.default_device() != mx.gpu,
                reason="Trellis kernels are Metal-only",
            ),
            id="trellis",
        ),
    ],
)
def test_packed_prefill_packs_moe_above_min_row_tokens_and_requires_skip_logits(
    monkeypatch, trellis
):
    if trellis:
        language_model = build_fused_decode_model(
            fmt="trellis", ced_prefill=False, max_seq_len=128
        )
        model = Model(language_model._config)
        model.language_model = language_model
        len_a, len_b = 68, 72
    else:
        model = make_model(ced_prefill=False)
        len_a, len_b = 36, 40
    adapter = VLMModelAdapter(model)
    assert install_packed_prefill(adapter)

    seq_a = [3 + (i * 7) % 50 for i in range(len_a)]
    seq_b = [5 + (i * 11) % 50 for i in range(len_b)]
    ref_a, ref_b = adapter.make_cache(), adapter.make_cache()
    adapter._omlx_prefill(mx.array([seq_a], dtype=mx.int32), cache=ref_a, skip_lm_head=True)
    adapter._omlx_prefill(mx.array([seq_b], dtype=mx.int32), cache=ref_b, skip_lm_head=True)
    mx.eval([x.state for x in ref_a], [x.state for x in ref_b])

    seen_moe_widths = []
    orig_moe = v41_lang.MoE.__call__

    def record_moe(self, x, image_mask, *, routing=None):
        seen_moe_widths.append((int(x.shape[1]), routing is not None))
        return orig_moe(self, x, image_mask, routing=routing)

    monkeypatch.setattr(v41_lang.MoE, "__call__", record_moe)
    ca_a, ca_b = adapter.make_cache(), adapter.make_cache()
    run_packed_prefill(
        adapter,
        [
            PackedRow("a", mx.array([seq_a], dtype=mx.int32), ca_a),
            PackedRow("b", mx.array([seq_b], dtype=mx.int32), ca_b),
        ],
    )
    mx.eval([x.state for x in ca_a], [x.state for x in ca_b])
    assert seen_moe_widths == [(len_a + len_b, True)] * model.config.n_layers
    for actual, expected in ((ca_a, ref_a), (ca_b, ref_b)):
        for a, b in zip(actual, expected):
            for x, y in zip(a.cache, b.cache):
                if x is not None and x.dtype == mx.bfloat16:
                    assert y.dtype == mx.bfloat16
                    x, y = x.view(mx.uint16), y.view(mx.uint16)
                np.testing.assert_array_equal(x, y)

    batch = PackedBatch(
        [PackedRow("a", mx.array([[3, 4]], dtype=mx.int32), adapter.make_cache())]
    )
    packed_cache = [
        PackedRows(batch, [batch.rows[0].cache[layer]])
        for layer in range(model.config.n_layers)
    ]
    with pytest.raises(ValueError, match="skip_logits"):
        model.language_model(mx.array([[3, 4]], dtype=mx.int32), cache=packed_cache)
