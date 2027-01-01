# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MTP prompt priming (omlx/patches/mlx_lm_mtp/prompt_priming.py).

Uses a tiny random-weight qwen3_5 TextModel (mlx-lm path) so the capture hook
in the patched ``TextModel.__call__`` and the activation handoff in
``_post_init_mtp`` run for real. The mlx-vlm capture site shares
``maybe_capture`` / ``take_primed``, so the fold math is covered here; its
wiring is exercised by the real-model smoke test.
"""

import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_lm.models.cache import KVCache

from omlx.patches.deepseek_v4.cache_extras import PoolingCache
from omlx.patches.mlx_lm_mtp import prompt_priming
from omlx.prefill.packed import PackedBatch, PackedRow, PackedRows


TINY_CONFIG = {
    "model_type": "qwen3_5",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 256,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
    "full_attention_interval": 2,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-5,
    "head_dim": 32,
    "rope_theta": 1000.0,
    "partial_rotary_factor": 0.5,
    "max_position_embeddings": 128,
    "mtp_num_hidden_layers": 1,
}


def _make_tiny_model():
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    args = TextModelArgs.from_dict(TINY_CONFIG)
    model = TextModel(args)
    mx.eval(model.parameters())
    return model


def _make_cache(model):
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def _make_batch_cache(model):
    """The cache shape every request takes through ``BatchGenerator``.

    ``PromptProcessingBatch.__init__`` merges the per-request caches
    (mlx-lm ``_merge_caches``), so even a single request runs on ``Batch*``
    entries whose ``offset`` is a 1-element ``mx.array`` rather than an int.
    """
    from mlx_lm.models.cache import ArraysCache, BatchKVCache, KVCache

    batched = []
    for c in _make_cache(model):
        if isinstance(c, KVCache):
            batched.append(BatchKVCache.merge([c]))
        else:
            if isinstance(c, ArraysCache):
                c.left_padding = mx.array([0])
            batched.append(c)
    return batched


def _tokens(n, seed=0):
    mx.random.seed(seed)
    return mx.random.randint(0, TINY_CONFIG["vocab_size"], (n,)).astype(mx.uint32)


def _kv_entries(mtp_cache):
    out = []
    for c in mtp_cache:
        keys, values = c.keys_and_values()
        out.append((keys, values))
    return out


def _reference_head_cache(model, tokens, extra_tok=None):
    """Fold the whole prompt through the head in one shot (oracle)."""
    fresh = _make_cache(model)
    logits, hidden = model(tokens[None, :], cache=fresh, return_hidden=True)
    normed = model.model.norm(hidden)
    ref_cache = model.make_mtp_cache()
    pair_tokens = tokens[1:]
    pair_hidden = normed[:, :-1]
    if extra_tok is not None:
        pair_tokens = mx.concatenate([pair_tokens, extra_tok])
        pair_hidden = normed
    model.mtp(
        pair_hidden,
        pair_tokens[None, :].astype(mx.uint32),
        model.model.embed_tokens,
        ref_cache,
    )
    mx.eval([c.state for c in ref_cache])
    return ref_cache


class _MemoryMtpPrefixCache:
    """Minimal scheduler/cache contract for prompt-history integration tests."""

    def __init__(self, block_size=8):
        self.block_size = block_size
        self.snapshots = {}

    def _key(self, tokens, boundary):
        return tuple(tokens[:boundary]), int(boundary)

    def store_mtp_prefix_snapshot(self, tokens, boundary, snapshot, **kwargs):
        self.snapshots[self._key(tokens, boundary)] = snapshot
        return True

    def restore_mtp_prefix_snapshot(self, tokens, boundary, **kwargs):
        return self.snapshots.get(self._key(tokens, boundary))


@pytest.mark.parametrize("boundary", [8, 3, 7])
def test_block_prefix_cache_mtp_sidecar_uses_live_chain_hash_and_evicts(boundary):
    """The production sidecar is only visible while its backbone tip lives."""
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    class _HashMap:
        def __init__(self):
            self.blocks = {}

        def get_block(self, key):
            return self.blocks.get(key)

    hash_map = _HashMap()
    cache = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    cache.block_size = 4
    cache.paged_cache = SimpleNamespace(
        model_name="tiny-mtp-test",
        cache_revision=None,
        cached_block_hash_to_block=hash_map,
    )
    cache._prefix_index = {}
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()

    tokens = list(range(boundary + 2))
    snapshot = object()
    assert cache.store_mtp_prefix_snapshot(tokens, boundary, snapshot)
    tip = cache._mtp_prefix_chain_tip(tokens, boundary)
    from omlx.cache.paged_cache import compute_block_hash

    expected = None
    for start in range(0, boundary, 4):
        expected = compute_block_hash(
            expected,
            tokens[start : min(start + 4, boundary)],
            model_name="tiny-mtp-test",
        )
    assert tip == expected
    # Publishing precedes the async backbone store, so the snapshot must not
    # become restorable until the matching ordinary block is live.
    assert cache.restore_mtp_prefix_snapshot(tokens, boundary) is None
    hash_map.blocks[tip] = object()
    assert cache.restore_mtp_prefix_snapshot(tokens, boundary) is snapshot

    changed = list(tokens)
    changed[boundary - 1] += 100
    assert cache.restore_mtp_prefix_snapshot(changed, boundary) is None

    cache._on_block_hash_dropped(tip)
    assert cache.restore_mtp_prefix_snapshot(tokens, boundary) is None


def test_block_prefix_cache_mtp_sidecar_follows_media_key_ranges():
    """A sidecar of a prompt with media is keyed like its backbone blocks."""
    from omlx.cache.paged_cache import compute_block_hash
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    cache = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    cache.block_size = 4
    cache.paged_cache = SimpleNamespace(
        model_name="tiny-mtp-media-test",
        cache_revision=None,
        cached_block_hash_to_block=SimpleNamespace(get_block=lambda tip: tip),
        is_shared_tail=lambda tip: False,
    )
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()

    tokens = list(range(12))
    ranges = [(5, ("image-a",))]
    assert cache.store_mtp_prefix_snapshot(tokens, 10, "a", extra_key_ranges=ranges)
    first = compute_block_hash(None, tokens[:4], model_name="tiny-mtp-media-test")
    second = compute_block_hash(
        first, tokens[4:8], extra_keys=("image-a",), model_name="tiny-mtp-media-test"
    )
    tail = compute_block_hash(
        second, tokens[8:10], extra_keys=("image-a",), model_name="tiny-mtp-media-test"
    )
    assert list(cache._mtp_prefix_snapshots) == [tail]
    assert cache.restore_mtp_prefix_snapshot(tokens, 10, extra_key_ranges=ranges) == "a"
    assert cache.restore_mtp_prefix_snapshot(tokens, 10) is None
    assert (
        cache.restore_mtp_prefix_snapshot(
            tokens, 10, extra_key_ranges=[(5, ("image-b",))]
        )
        is None
    )


def test_block_prefix_cache_mtp_sidecar_lru_and_clear_lifecycle():
    """MTP sidecars remain bounded, a shared tail's sidecar does not take an
    ordinary slot, and sidecars follow wholesale cache clears."""
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    class _HashMap:
        def __init__(self):
            self.blocks = {}

        def get_block(self, key):
            return self.blocks.get(key)

    hash_map = _HashMap()
    shared = set()
    cache = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    cache.block_size = 4
    cache.paged_cache = SimpleNamespace(
        model_name="tiny-mtp-lru-test",
        cache_revision=None,
        cached_block_hash_to_block=hash_map,
        is_shared_tail=shared.__contains__,
    )
    cache._prefix_index = {}
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()

    entries = []
    for branch in range(10):
        tokens = [branch * 100 + i for i in range(8)]
        snapshot = object()
        assert cache.store_mtp_prefix_snapshot(tokens, 8, snapshot)
        tip = cache._mtp_prefix_chain_tip(tokens, 8)
        assert tip is not None
        hash_map.blocks[tip] = object()
        entries.append((tokens, tip, snapshot))
        if branch == 0:
            shared.add(tip)

    assert len(cache._mtp_prefix_snapshots) == 9
    assert cache.restore_mtp_prefix_snapshot(entries[0][0], 8) is entries[0][2]
    assert cache.restore_mtp_prefix_snapshot(entries[1][0], 8) is None
    assert cache.restore_mtp_prefix_snapshot(entries[-1][0], 8) is entries[-1][2]

    # Individual backbone eviction removes the matching sidecar even if a
    # stale test hash-map entry remains, then the wholesale clear drops all
    # remaining sidecars and the ordinary prefix index together.
    cache._on_block_hash_dropped(entries[-1][1])
    assert cache.restore_mtp_prefix_snapshot(entries[-1][0], 8) is None
    cache._prefix_index[b"ordinary"] = (1, 2, 3)
    cache._on_hash_map_cleared()
    assert not cache._mtp_prefix_snapshots
    assert not cache._prefix_index


def _snapshot_store(block_size):
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    cache = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    cache.block_size = block_size
    cache.paged_cache = SimpleNamespace(
        model_name="tiny-mtp-turns-test",
        cache_revision=None,
        cached_block_hash_to_block=SimpleNamespace(get_block=lambda tip: tip),
        is_shared_tail=lambda tip: False,
    )
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()
    return cache


def test_conversation_snapshots_give_way_to_its_own_newer_ones():
    cache = _snapshot_store(4)
    other = list(range(8))
    assert cache.store_mtp_prefix_snapshot(other, 7, "other")

    timeline = list(range(100, 124))
    # Three turns: each resumes at the previous tail, and the last prefill
    # also stops at 21, where another branch leaves this one.
    turns = {0: (9,), 9: (12, 14), 14: (16, 20, 21, 23)}
    for resumed_from, boundaries in turns.items():
        for boundary in boundaries:
            assert cache.store_mtp_prefix_snapshot(
                timeline, boundary, boundary, resumed_from=resumed_from
            )

    assert cache.restore_mtp_prefix_snapshot(other, 7) == "other"
    kept = [
        boundary
        for boundary in (9, 12, 14, 16, 20, 21, 23)
        if cache.restore_mtp_prefix_snapshot(timeline, boundary)
    ]
    assert kept == [16, 20, 21, 23]


def test_long_reply_keeps_other_conversation_snapshot():
    from omlx.cache.prefix_cache import BlockAwarePrefixCache

    cache = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
    cache.block_size = 4
    cache.paged_cache = SimpleNamespace(
        model_name="tiny-mtp-long-reply-test",
        cache_revision=None,
        cached_block_hash_to_block=SimpleNamespace(get_block=lambda tip: tip),
        is_shared_tail=lambda tip: False,
    )
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_lock = threading.RLock()
    other = list(range(8))
    assert cache.store_mtp_prefix_snapshot(other, 8, object())

    timeline = list(range(100, 128))
    plan = prompt_priming._PrimePlan("reply", tuple(timeline[:8]), 4, cache)
    head = KVCache()
    head.update_and_fetch(mx.zeros((1, 1, 28, 1)), mx.zeros((1, 1, 28, 1)))
    for boundary in range(12, 29, 4):
        assert prompt_priming.publish_decode_boundary(
            plan, timeline[:boundary], [head], mx.zeros((1, 1, 4)), boundary - 1
        )
    assert cache.restore_mtp_prefix_snapshot(other, 8) is not None
    assert cache.restore_mtp_prefix_snapshot(timeline, 28).head_len == 27
    assert cache.restore_mtp_prefix_snapshot(timeline, 24) is None


POOL_TOKENS = list(range(100, 140))


class PooledHead:
    """glm5_next-shaped head: a ``[KVCache, PoolingCache(4)]`` pair."""

    _omlx_mtp_decode_enabled = True
    _omlx_mtp_chain = True
    mtp = object()

    def make_mtp_cache(self):
        return [KVCache(), PoolingCache(4)]

    def mtp_forward(self, hidden, tokens, cache, logits_keep=0):
        x = hidden + tokens[..., None].astype(hidden.dtype)
        cache[0].update_and_fetch(x[:, None], x[:, None])
        ready, gate, _ = cache[1].accumulate_windows(x, 1 - x, 0)
        if ready.size:
            windows = mx.unflatten(ready + gate, 1, (-1, 4))
            cache[1].update_and_fetch(windows.mean(axis=2))


def _pooled_run(prefix_cache, request_id, chunks, *, cached=0, tail=None):
    """Prefill chunks in scheduler order, then fold the activation seam."""
    host = PooledHead()
    warm = prompt_priming.prepare_prefix_context(
        host,
        request_id=request_id,
        prompt_tokens=POOL_TOKENS,
        cached_tokens=cached,
        prefix_cache=prefix_cache,
    )
    end = cached
    for n in chunks:
        if end == tail:
            prompt_priming.capture_tail_boundary(host, request_id, tail)
        tokens = mx.array([POOL_TOKENS[end : end + n]])
        end += n
        hidden = tokens[..., None].astype(mx.float32)
        prompt_priming.maybe_capture(
            host, tokens, hidden, [SimpleNamespace(offset=end)]
        )
    main_tok = mx.array([POOL_TOKENS[end]])
    return warm, prompt_priming.take_primed(host, [], main_tok, cache_offset=end + 1)


def _pooled_reference(pairs):
    cache = PooledHead().make_mtp_cache()
    hidden = mx.array(POOL_TOKENS[:pairs], dtype=mx.float32)[None, :, None]
    tokens = mx.array([POOL_TOKENS[1 : pairs + 1]])
    PooledHead().mtp_forward(hidden, tokens, cache)
    return cache


def _pooled_state(cache):
    kv, pool = cache
    rem = pool.remainder
    return (
        kv.keys[..., : kv.offset, :].tolist(),
        pool.pooled.tolist(),
        pool.buf_kv[:, :rem].tolist(),
        pool.buf_gate[:, :rem].tolist(),
    )


def test_pooled_head_snapshot_publishes_and_restores_at_tail_boundary():
    # The seam leaves the head at 21 pairs. Rewinding it to C-1 = 19 crosses a
    # completed pooled window, so the snapshot must be taken at tail capture.
    sidecar = _MemoryMtpPrefixCache()
    _, cold = _pooled_run(sidecar, "cold", (16, 4, 1), tail=20)
    snapshot = sidecar.snapshots[sidecar._key(POOL_TOKENS, 20)]
    expected = _pooled_state(_pooled_reference(19))
    assert _pooled_state(snapshot.mtp_cache) == expected

    restored, warm = _pooled_run(sidecar, "warm", (1,), cached=20)
    assert restored and warm[1] == cold[1] == 21
    assert _pooled_state(warm[0]) == _pooled_state(cold[0])
    assert _pooled_state(snapshot.mtp_cache) == expected


def test_pooled_head_publishes_off_grid_tail_before_a_later_boundary():
    # A shared system-prefix tail (12) precedes block 16: both sidecars are
    # published, and a request resumed at the tail primes like the cold run.
    sidecar = _MemoryMtpPrefixCache()
    _, cold = _pooled_run(sidecar, "cold", (12, 4, 4, 1), tail=12)
    assert set(sidecar.snapshots) == {
        sidecar._key(POOL_TOKENS, 12),
        sidecar._key(POOL_TOKENS, 16),
    }
    restored, warm = _pooled_run(sidecar, "warm", (4, 4, 1), cached=12)
    assert restored and warm[1] == cold[1]
    assert _pooled_state(warm[0]) == _pooled_state(cold[0])


def test_pooled_head_keeps_older_snapshot_when_newer_boundary_cannot_rewind():
    # Block 32 lies 4 tokens behind the head after chunk 2, beyond the pooled
    # remainder and with no undo log for a 20-token update.
    sidecar = _MemoryMtpPrefixCache()
    _pooled_run(sidecar, "cold", (16, 20))
    assert list(sidecar.snapshots) == [sidecar._key(POOL_TOKENS, 16)]
    snapshot = sidecar.snapshots[sidecar._key(POOL_TOKENS, 16)]
    assert _pooled_state(snapshot.mtp_cache) == _pooled_state(_pooled_reference(15))


class IndexedHead:
    _omlx_mtp_decode_enabled = True
    _omlx_mtp_chain = True
    mtp = object()

    def make_mtp_cache(self):
        cache = KVCache()
        cache.index_keys = mx.zeros((1, 0, 8))
        return [cache]

    def mtp_forward(self, hidden, tokens, cache, logits_keep=0):
        x = hidden + tokens[..., None].astype(hidden.dtype)
        cache[0].update_and_fetch(x[:, None, :, :1], x[:, None, :, :1])
        cache[0].index_keys = mx.concatenate([cache[0].index_keys, x[..., :8]], axis=1)


def test_prefill_priming_frees_each_chunk_hidden_of_an_indexed_head():
    host = IndexedHead()
    chunk, width, chunks = 512, 4096, 16
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    for end in range(chunk, chunk * chunks + 1, chunk):
        tokens = mx.arange(end - chunk, end)[None]
        hidden = mx.random.normal((1, chunk, width))
        prompt_priming.maybe_capture(
            host, tokens, hidden, [SimpleNamespace(offset=end)]
        )
        del hidden
    mx.synchronize()
    head = prompt_priming._find_ctx(host).mtp_cache[0]
    held = head.keys.nbytes + head.values.nbytes + head.index_keys.nbytes
    assert mx.get_active_memory() - base < held + 2 * chunk * width * 4


@pytest.fixture(autouse=True)
def _apply_patch():
    try:
        from omlx.patches.mlx_lm_mtp import qwen35_model, set_mtp_active
    except ImportError:
        pytest.skip("omlx.patches.mlx_lm_mtp not importable")
    if not qwen35_model.apply():
        pytest.skip("qwen35_model patch refused to apply")
    prev = None
    from omlx.patches.mlx_lm_mtp import is_mtp_active

    prev = is_mtp_active()
    set_mtp_active(True)
    yield
    set_mtp_active(prev)


@pytest.fixture()
def model():
    return _make_tiny_model()


@pytest.fixture()
def strict_model():
    """Build and run the strict chunk/seam oracle with CPU reductions."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    try:
        yield _make_tiny_model()
    finally:
        mx.enable_compile()
        mx.set_default_device(previous)


def _chunked_prefill(model, cache, tokens, chunks):
    """Drive the patched TextModel.__call__ chunk by chunk (capture rides it)."""
    start = 0
    for size in chunks:
        chunk = tokens[start : start + size]
        model(chunk[None, :], cache=cache)
        start += size
    assert start == tokens.shape[0]


class TestCaptureFold:
    def test_chunked_capture_matches_oneshot_fold(self, model):
        n = 13
        tokens = _tokens(n)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [5, 5, 3])

        folded = prompt_priming.prime_ctx_stats(model)
        assert folded == n - 1

        ctx = prompt_priming._find_ctx(model)
        assert ctx is not None and ctx.valid
        assert ctx.mtp_cache[0].offset == n - 1
        mx.eval([c.state for c in ctx.mtp_cache])

        ref_cache = _reference_head_cache(model, tokens)
        for (k, v), (rk, rv) in zip(
            _kv_entries(ctx.mtp_cache), _kv_entries(ref_cache)
        ):
            assert mx.allclose(k, rk, rtol=1e-4, atol=1e-4)
            assert mx.allclose(v, rv, rtol=1e-4, atol=1e-4)

    def test_grid_boundary_below_a_tail_keeps_its_head_history(self, strict_model):
        model = strict_model
        tokens = _tokens(13, seed=40)
        sidecar = _MemoryMtpPrefixCache(block_size=8)
        cache = _make_cache(model)
        prompt_priming.prepare_prefix_context(
            model,
            request_id="cold",
            prompt_tokens=tokens.tolist(),
            cached_tokens=0,
            prefix_cache=sidecar,
        )
        _chunked_prefill(model, cache, tokens[:12], [12])
        prompt_priming.capture_tail_boundary(model, "cold", 12)
        model(tokens[12:][None, :], cache=cache, return_hidden=True)
        assert prompt_priming.take_primed(model, cache, tokens[12:]) is not None

        kept = {n: snap for (_, n), snap in sidecar.snapshots.items()}
        assert {n: snap.head_len for n, snap in kept.items()} == {8: 7, 12: 11}
        ref_cache = _reference_head_cache(model, tokens[:8])
        for (k, v), (rk, rv) in zip(
            _kv_entries(kept[8].mtp_cache), _kv_entries(ref_cache)
        ):
            assert mx.allclose(k, rk, rtol=1e-4, atol=1e-4)
            assert mx.allclose(v, rv, rtol=1e-4, atol=1e-4)

    def test_warm_prefill_keeps_its_shared_tail_stop(self, strict_model):
        model = strict_model
        tokens = _tokens(21, seed=40)
        store = _snapshot_store(8)
        cache = _make_cache(model)
        prompt_priming.prepare_prefix_context(
            model,
            request_id="cold",
            prompt_tokens=tokens[:11].tolist(),
            cached_tokens=0,
            prefix_cache=store,
        )
        _chunked_prefill(model, cache, tokens[:10], [10])
        prompt_priming.capture_tail_boundary(model, "cold", 10)
        model(tokens[10:11][None, :], cache=cache, return_hidden=True)
        assert prompt_priming.take_primed(model, cache, tokens[10:11]) is not None

        # The next turn resumes at that tail and stops at 14, a shared tail.
        warm = _make_cache(model)
        with prompt_priming.suppress_capture():
            model(tokens[:10][None, :], cache=warm)
        assert prompt_priming.prepare_prefix_context(
            model,
            request_id="warm",
            prompt_tokens=tokens.tolist(),
            cached_tokens=10,
            prefix_cache=store,
        )
        _chunked_prefill(model, warm, tokens[10:14], [4])
        prompt_priming.capture_tail_boundary(model, "warm", 14)
        _chunked_prefill(model, warm, tokens[14:20], [6])
        prompt_priming.capture_tail_boundary(model, "warm", 20)
        model(tokens[20:][None, :], cache=warm, return_hidden=True)
        assert prompt_priming.take_primed(model, warm, tokens[20:]) is not None

        kept = [
            boundary
            for boundary in (8, 10, 14, 16, 20)
            if store.restore_mtp_prefix_snapshot(tokens.tolist(), boundary)
        ]
        assert kept == [8, 14, 16, 20]

    @pytest.mark.parametrize("boundary, length", [(8, 13), (5, 7), (11, 13)])
    def test_warm_prefix_restores_exact_head_history_without_trunk_reforward(
        self, strict_model, boundary, length
    ):
        """A backbone hit at C restores MTP(C-1)+hidden(C-1), then folds
        only the uncached suffix and activation seam.  The resulting head
        cache must equal a one-shot cold oracle exactly within model dtype.
        Repeating scheduler preparation for the same request is idempotent.
        """
        model = strict_model
        tokens = _tokens(length, seed=40)
        main_tok = _tokens(1, seed=41)
        sidecar = _MemoryMtpPrefixCache(block_size=8)

        cold_cache = _make_cache(model)
        assert not prompt_priming.prepare_prefix_context(
            model,
            request_id="cold",
            prompt_tokens=tokens.tolist(),
            cached_tokens=0,
            prefix_cache=sidecar,
        )
        _chunked_prefill(model, cold_cache, tokens[:boundary], [boundary])
        if boundary % sidecar.block_size:
            ctx = prompt_priming._find_ctx(model)
            previous = ctx.snapshot_candidate
            prompt_priming.capture_tail_boundary(model, "other", boundary)
            assert ctx.snapshot_candidate is previous
            prompt_priming.capture_tail_boundary(model, "cold", boundary + 1)
            assert ctx.snapshot_candidate is previous
            prompt_priming.capture_tail_boundary(model, "cold", boundary)
        _chunked_prefill(model, cold_cache, tokens[boundary:], [length - boundary])
        cold_ctx = prompt_priming._find_ctx(model)
        assert cold_ctx is not None
        cold_final_pending = cold_ctx.pending_hidden + 0
        mx.eval(cold_final_pending)
        model(main_tok[None, :], cache=cold_cache, return_hidden=True)
        cold_primed = prompt_priming.take_primed(model, cold_cache, main_tok)
        assert cold_primed is not None
        snapshot_key = (tuple(tokens[:boundary].tolist()), boundary)
        assert snapshot_key in sidecar.snapshots
        boundary_pending = sidecar.snapshots[snapshot_key].pending_hidden

        # Trace only the suffix and seam; the cached trunk must not run again.
        warm_cache = _make_cache(model)
        with prompt_priming.suppress_capture():
            model(tokens[:boundary][None, :], cache=warm_cache)
        assert prompt_priming.prepare_prefix_context(
            model,
            request_id="warm",
            prompt_tokens=tokens.tolist(),
            cached_tokens=boundary,
            prefix_cache=sidecar,
        )
        warm_ctx = prompt_priming._find_ctx(model)
        assert warm_ctx is not None
        assert warm_ctx.folded == boundary - 1
        assert warm_ctx.expected_offset == boundary
        assert mx.array_equal(warm_ctx.pending_hidden, boundary_pending).item()

        # The scheduler's prepared-set normally prevents this second call;
        # the hook itself also guarantees it cannot reset/double-prime a live
        # request if invoked twice.
        assert prompt_priming.prepare_prefix_context(
            model,
            request_id="warm",
            prompt_tokens=tokens.tolist(),
            cached_tokens=boundary,
            prefix_cache=sidecar,
        )
        assert prompt_priming._find_ctx(model) is warm_ctx

        mtp_rows = []
        original_mtp_forward = model.mtp_forward

        def traced_mtp_forward(hidden, next_ids, cache, **kwargs):
            mtp_rows.append(int(next_ids.shape[1]))
            return original_mtp_forward(hidden, next_ids, cache, **kwargs)

        model.mtp_forward = traced_mtp_forward
        _chunked_prefill(model, warm_cache, tokens[boundary:], [length - boundary])
        warm_final_ctx = prompt_priming._find_ctx(model)
        assert warm_final_ctx is not None
        assert mx.array_equal(
            warm_final_ctx.pending_hidden, cold_final_pending
        ).item()
        model(main_tok[None, :], cache=warm_cache, return_hidden=True)
        warm_primed = prompt_priming.take_primed(model, warm_cache, main_tok)
        assert warm_primed is not None
        assert warm_primed[1] == len(tokens)
        assert mtp_rows == [length - boundary, 1]

        mx.eval(
            [c.state for c in cold_primed[0]],
            [c.state for c in warm_primed[0]],
        )
        for (k, v), (rk, rv) in zip(
            _kv_entries(warm_primed[0]), _kv_entries(cold_primed[0])
        ):
            assert mx.array_equal(k, rk).item()
            assert mx.array_equal(v, rv).item()

    def test_chunk_size_one_seam_is_dense(self, model):
        """A trailing S==1 forward (the __init__ _step seam) still folds."""
        n = 8
        tokens = _tokens(n, seed=1)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [4, 3, 1])
        assert prompt_priming.prime_ctx_stats(model) == n - 1

    def test_take_primed_completes_seam(self, strict_model):
        model = strict_model
        n = 9
        tokens = _tokens(n, seed=2)
        main_tok = _tokens(1, seed=3)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [6, 3])
        # Activation forward runs with return_hidden=True: capture skips it.
        model(main_tok[None, :], cache=cache, return_hidden=True)

        primed = prompt_priming.take_primed(model, cache, main_tok)
        assert primed is not None
        mtp_cache, hist_offset = primed
        assert hist_offset == n
        assert mtp_cache[0].offset == n
        assert prompt_priming._find_ctx(model) is None

        ref_cache = _reference_head_cache(model, tokens, extra_tok=main_tok)
        mx.eval([c.state for c in mtp_cache])
        for (k, v), (rk, rv) in zip(_kv_entries(mtp_cache), _kv_entries(ref_cache)):
            assert mx.allclose(k, rk, rtol=1e-4, atol=1e-4)
            assert mx.allclose(v, rv, rtol=1e-4, atol=1e-4)


    @pytest.mark.parametrize("cached", [0, 5])
    def test_decode_boundary_history_carries_to_next_turn(self, strict_model, cached):
        model = strict_model
        prompt, boundary = 13, 16
        timeline = _tokens(boundary + 3, seed=60)
        tokens = timeline[:prompt]
        sidecar = _MemoryMtpPrefixCache(block_size=8)
        cache = _make_cache(model)
        if cached:
            with prompt_priming.suppress_capture():
                model(tokens[:cached][None, :], cache=cache)
        assert not prompt_priming.prepare_prefix_context(
            model,
            request_id="turn1",
            prompt_tokens=tokens.tolist(),
            cached_tokens=cached,
            prefix_cache=sidecar,
        )
        _chunked_prefill(model, cache, tokens[cached:], [prompt - cached])
        prompt_priming.capture_tail_boundary(model, "turn1", prompt)
        main_tok = timeline[prompt : prompt + 1]
        _, hidden = model(main_tok[None, :], cache=cache, return_hidden=True)
        head, hist_offset = prompt_priming.take_primed(model, cache, main_tok)
        plan = prompt_priming.pop_history_target()
        assert hist_offset == prompt - cached
        tail = sidecar.snapshots[sidecar._key(tokens.tolist(), prompt)]
        assert tail.head_len == prompt - cached - 1

        rows = timeline[prompt + 1 : boundary]
        _, decode_hidden = model(rows[None, :], cache=cache, return_hidden=True)
        normed = model.model.norm(mx.concatenate([hidden, decode_hidden], axis=1))
        model.mtp_forward(normed[:, :-1], rows[None, :], head, logits_keep=1)
        head_len = boundary - 1 - cached
        expected = [(k + 0, v + 0) for k, v in _kv_entries(head)]
        model.mtp_forward(normed[:, -1:], rows[None, -1:], head, logits_keep=1)
        assert prompt_priming.publish_decode_boundary(
            plan, timeline[:boundary].tolist(), head, normed[:, -1:], head_len
        )
        assert head[0].offset == head_len + 1

        assert prompt_priming.prepare_prefix_context(
            model,
            request_id="turn2",
            prompt_tokens=timeline.tolist(),
            cached_tokens=boundary,
            prefix_cache=sidecar,
        )
        warm = prompt_priming._find_ctx(model)
        assert warm.folded == head_len and warm.expected_offset == boundary
        assert mx.array_equal(warm.pending_hidden, normed[:, -1:]).item()
        for (k, v), (rk, rv) in zip(_kv_entries(warm.mtp_cache), expected):
            assert mx.array_equal(k, rk).item() and mx.array_equal(v, rv).item()
        prompt_priming.drop_ctx(model)


class TestCaptureSkips:
    def test_suppress_capture(self, model):
        cache = _make_cache(model)
        with prompt_priming.suppress_capture():
            _chunked_prefill(model, cache, _tokens(6), [6])
        assert prompt_priming.prime_ctx_stats(model) is None

    def test_single_token_forward_does_not_start_ctx(self, model):
        cache = _make_cache(model)
        _chunked_prefill(model, cache, _tokens(1), [1])
        assert prompt_priming.prime_ctx_stats(model) is None

    def test_return_hidden_forward_skipped(self, model):
        cache = _make_cache(model)
        model(_tokens(6)[None, :], cache=cache, return_hidden=True)
        assert prompt_priming.prime_ctx_stats(model) is None

    def test_batch_forward_skipped(self, model):
        cache = _make_cache(model)
        toks = _tokens(12).reshape(2, 6)
        # Batched cache shapes differ; just assert no ctx is created.
        try:
            model(toks, cache=cache)
        except Exception:
            pass
        assert prompt_priming.prime_ctx_stats(model) is None

    def test_batch_forward_drops_pending_ctx(self, model):
        """A B>1 forward advances the anchor without capture seeing its
        tokens, so a later singleton chunk could read as contiguous across
        it. The pending timeline must not survive one."""
        tokens = _tokens(12, seed=31)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens[:6], [6])
        assert prompt_priming.prime_ctx_stats(model) == 5
        prompt_priming.maybe_capture(
            model,
            mx.zeros((2, 3), dtype=mx.uint32),
            mx.zeros((2, 3, TINY_CONFIG["hidden_size"])),
            cache,
        )
        assert prompt_priming.prime_ctx_stats(model) is None

    def test_offset_rewind_invalidates_and_restarts(self, model):
        tokens = _tokens(12, seed=4)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens[:8], [8])
        assert prompt_priming.prime_ctx_stats(model) == 7
        # External trim breaks contiguity: the old timeline must not survive.
        for c in cache:
            if hasattr(c, "trim") and type(getattr(c, "offset", None)) is int:
                c.trim(2)
        _chunked_prefill(model, cache, tokens[8:], [4])
        # Restarted mid-prompt: only the new chunk's internal pairs.
        assert prompt_priming.prime_ctx_stats(model) == 3

    def test_take_primed_requires_seam_offset(self, model):
        """No activation forward ran: seam mismatch must discard the ctx."""
        tokens = _tokens(7, seed=6)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [7])
        assert prompt_priming.take_primed(model, cache, _tokens(1, seed=7)) is None
        assert prompt_priming._find_ctx(model) is None

    def test_ctx_lives_on_host_not_cache(self, model):
        """The slot rides the model instance: cache entries are rebuilt by
        the insert merge (and TurboQuant conversion) on several families, so
        cache-attribute transport silently loses the context (found in the
        first real-server smokes: primed=0 with turboquant_kv / DeepSeek)."""
        cache = _make_cache(model)
        _chunked_prefill(model, cache, _tokens(6, seed=20), [6])
        assert getattr(model, "_omlx_mtp_prime_ctx", None) is not None
        assert all(
            getattr(c, "_omlx_mtp_prime_ctx", None) is None for c in cache
        )

    def test_interleaved_request_restarts_slot(self, model):
        """A second request's prefill on the same model can never continue
        the first request's timeline: its offsets restart at zero, which
        breaks contiguity and restarts the slot."""
        cache_a = _make_cache(model)
        _chunked_prefill(model, cache_a, _tokens(10, seed=23), [10])
        assert prompt_priming.prime_ctx_stats(model) == 9
        cache_b = _make_cache(model)
        _chunked_prefill(model, cache_b, _tokens(6, seed=24), [6])
        assert prompt_priming.prime_ctx_stats(model) == 5
        # Request A activating now must not see B's history.
        model(_tokens(1, seed=25)[None, :], cache=cache_a, return_hidden=True)
        assert prompt_priming.take_primed(model, cache_a, _tokens(1, seed=25)) is None

    def test_ctx_survives_kv_entry_replacement(self, model):
        """Simulate the TurboQuant convert: swap every KVCache entry for a
        fresh object carrying the same state, then finish activation."""
        from mlx_lm.models.cache import KVCache

        n = 9
        tokens = _tokens(n, seed=21)
        main_tok = _tokens(1, seed=22)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [6, 3])
        for i, c in enumerate(cache):
            if isinstance(c, KVCache):
                clone = KVCache()
                clone.keys, clone.values, clone.offset = c.keys, c.values, c.offset
                cache[i] = clone
        model(main_tok[None, :], cache=cache, return_hidden=True)
        primed = prompt_priming.take_primed(model, cache, main_tok)
        assert primed is not None
        assert primed[1] == n

    def test_drop_ctx(self, model):
        cache = _make_cache(model)
        _chunked_prefill(model, cache, _tokens(6, seed=8), [6])
        assert prompt_priming.prime_ctx_stats(model) is not None
        prompt_priming.drop_ctx(model)
        assert prompt_priming.prime_ctx_stats(model) is None


class TestBatchCacheAnchor:
    """Batch caches expose ``offset`` as a 1-element array even at B==1.

    The anchor probe used to require a plain int, so it found no anchor on
    any ``BatchGenerator`` prefill and capture bailed silently — priming
    never activated in the batch engine (#3079).
    """

    def test_anchor_unwraps_size_one_array_offset(self):
        from mlx_lm.models.cache import BatchKVCache

        entry = BatchKVCache([0])
        assert type(entry.offset) is not int
        anchor = prompt_priming._anchor([entry])
        assert anchor is not None
        assert anchor.offset == 0

    def test_anchor_finds_batch_sub_cache_in_container(self):
        """DeepSeek-V4 / GLM-5.2 wrap their layer caches in a CacheList."""
        from mlx_lm.models.cache import BatchKVCache, CacheList

        anchor = prompt_priming._anchor([CacheList(BatchKVCache([0]))])
        assert anchor is not None
        assert anchor.offset == 0

    def test_anchor_skips_multi_row_batch_offset(self):
        """A real B>1 cache has a vector offset: no singleton timeline to
        anchor on, so capture must find nothing rather than guess a row."""
        from mlx_lm.models.cache import BatchKVCache

        assert prompt_priming._anchor([BatchKVCache([0, 0])]) is None

    def test_anchor_view_tracks_the_live_offset(self):
        from mlx_lm.models.cache import BatchKVCache

        entry = BatchKVCache([0])
        anchor = prompt_priming._anchor([entry])
        entry.offset = entry.offset + 7
        assert anchor.offset == 7

    def test_batch_cache_prefill_primes_end_to_end(self, strict_model):
        """Legacy single-head activation over the batch-engine cache shape:
        capture through the seam, matching the one-shot oracle fold."""
        model = strict_model
        n = 9
        tokens = _tokens(n, seed=32)
        main_tok = _tokens(1, seed=33)
        cache = _make_batch_cache(model)
        _chunked_prefill(model, cache, tokens, [6, 3])
        assert prompt_priming.prime_ctx_stats(model) == n - 1

        model(main_tok[None, :], cache=cache, return_hidden=True)
        primed = prompt_priming.take_primed(model, cache, main_tok)
        assert primed is not None
        mtp_cache, hist_offset = primed
        assert hist_offset == n
        assert mtp_cache[0].offset == n
        assert prompt_priming._find_ctx(model) is None

        ref_cache = _reference_head_cache(model, tokens, extra_tok=main_tok)
        mx.eval([c.state for c in mtp_cache])
        for (k, v), (rk, rv) in zip(_kv_entries(mtp_cache), _kv_entries(ref_cache)):
            assert mx.allclose(k, rk, rtol=1e-4, atol=1e-4)
            assert mx.allclose(v, rv, rtol=1e-4, atol=1e-4)


class TestHookFallthrough:
    """``mtp_take_primed`` is registered on the class but answered by only
    some builds: the DeepSeek-V4 patch registers it unconditionally and
    returns None for everything that is not DSpark. Taking that None as the
    final answer made the generic seam unreachable, so priming was
    structurally dead for legacy single-head MTP models (#3079).
    """

    def _prefill_and_activate(self, model, n=9, seed=34):
        tokens = _tokens(n, seed=seed)
        main_tok = _tokens(1, seed=seed + 1)
        cache = _make_cache(model)
        _chunked_prefill(model, cache, tokens, [6, 3])
        assert prompt_priming.prime_ctx_stats(model) == n - 1
        # Activation forward runs with return_hidden=True: capture skips it.
        model(main_tok[None, :], cache=cache, return_hidden=True)
        return cache, main_tok, n

    def _register_hook(self, model, monkeypatch, hook):
        monkeypatch.setattr(
            type(model), "mtp_take_primed", hook, raising=False
        )

    def test_declining_hook_falls_through_to_generic_seam(
        self, model, monkeypatch
    ):
        self._register_hook(model, monkeypatch, lambda self, cache, tok: None)
        cache, main_tok, n = self._prefill_and_activate(model)
        primed = prompt_priming.take_primed(model, cache, main_tok)
        assert primed is not None
        assert primed[1] == n
        assert prompt_priming._find_ctx(model) is None

    def test_owning_hook_result_is_returned(self, model, monkeypatch):
        """A hook that answers owns the whole seam: its result passes
        through and the generic context is left for it to manage."""
        sentinel = (["head-cache"], 123)
        self._register_hook(
            model, monkeypatch, lambda self, cache, tok: sentinel
        )
        cache, main_tok, _ = self._prefill_and_activate(model)
        assert prompt_priming.take_primed(model, cache, main_tok) is sentinel
        assert prompt_priming._find_ctx(model) is not None

    def test_fallthrough_ignores_foreign_ctx(self, model, monkeypatch):
        """Hosts that share the slot (inkling's sliding-window context) pop
        it before declining. If one ever forgets, the generic seam must not
        adopt a context it did not build."""

        class _ForeignCtx:
            pass

        self._register_hook(model, monkeypatch, lambda self, cache, tok: None)
        cache, main_tok, _ = self._prefill_and_activate(model)
        setattr(model, prompt_priming._CTX_ATTR, _ForeignCtx())
        assert prompt_priming.take_primed(model, cache, main_tok) is None


class TestActivationHandoff:
    def _gen_batch(self, model, cache, tokens):
        def greedy(lp):
            return mx.argmax(lp, axis=-1).astype(mx.uint32)

        return SimpleNamespace(
            model=model,
            prompt_cache=cache,
            uids=[0],
            samplers=[None],
            fallback_sampler=greedy,
            logits_processors=[],
            tokens=[list(int(t) for t in tokens.tolist())],
            _next_tokens=None,
            _next_logprobs=None,
            _token_context=[None],
        )

    def test_post_init_uses_primed_cache(self, model):
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        n = 10
        tokens = _tokens(n, seed=10)
        cache = _make_cache(model)
        # Standard __init__ semantics: prefill everything, then _step on the
        # last token sampled main_tok. Emulate with a chunked prefill over
        # tokens[:-1] plus an S==1 step on tokens[-1].
        _chunked_prefill(model, cache, tokens[:-1], [6, 3])
        logits = model(tokens[-1:][None, :], cache=cache)
        lp = logits[0, -1] - mx.logsumexp(logits[0, -1])
        main_tok = mx.argmax(lp, keepdims=True).astype(mx.uint32)

        gen_batch = self._gen_batch(model, cache, tokens)
        gen_batch._next_tokens = main_tok
        gen_batch._next_logprobs = [lp]

        bg._post_init_mtp(gen_batch)
        state = getattr(gen_batch, "_omlx_mtp_state", None)
        assert state is not None
        # n prompt-pair folds via capture+seam, +1 from _chain_next_drafts.
        assert state.hist_offset == n + 1
        assert state.mtp_cache[0].offset >= n
        assert prompt_priming._find_ctx(model) is None

    def test_post_init_without_ctx_is_unprimed(self, model):
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        n = 10
        tokens = _tokens(n, seed=11)
        cache = _make_cache(model)
        with prompt_priming.suppress_capture():
            _chunked_prefill(model, cache, tokens[:-1], [9])
            logits = model(tokens[-1:][None, :], cache=cache)
        lp = logits[0, -1] - mx.logsumexp(logits[0, -1])
        main_tok = mx.argmax(lp, keepdims=True).astype(mx.uint32)

        gen_batch = self._gen_batch(model, cache, tokens)
        gen_batch._next_tokens = main_tok
        gen_batch._next_logprobs = [lp]

        bg._post_init_mtp(gen_batch)
        state = getattr(gen_batch, "_omlx_mtp_state", None)
        assert state is not None
        assert state.hist_offset == 1


def test_owned_batch_calibration_history_matches_full_prompt_fold(strict_model):
    """Five ordinary batch steps retain each UID's complete head history."""
    from mlx_lm.generate import _merge_caches

    model = strict_model
    histories = [_tokens(6, seed=81), _tokens(6, seed=82)]
    caches = []
    for uid, tokens in zip([11, 12], histories):
        prompt_priming.prepare_prefix_context(
            model,
            request_id=str(uid),
            prompt_tokens=tokens.tolist(),
            cached_tokens=0,
            prefix_cache=None,
        )
        cache = _make_cache(model)
        model(tokens[None, :], cache=cache)
        prompt_priming.bind_uid(model, str(uid), uid)
        caches.append(cache)
    merged = _merge_caches(caches[::-1])
    with prompt_priming.decode_scope(model, [12, 11]):
        for step in range(5):
            next_tokens = mx.array([[40 + step], [30 + step]])
            mx.eval(model(next_tokens, cache=merged))
            histories[0] = mx.concatenate([histories[0], next_tokens[1]])
            histories[1] = mx.concatenate([histories[1], next_tokens[0]])
    owned = prompt_priming._owned(model)[1]
    for uid, tokens in zip([11, 12], histories):
        ctx = owned.uids[uid][0]
        assert ctx.expected_offset == 11
        # Ordinary decode collects its pairs; they fold at activation.
        assert ctx.folded == 5 and len(ctx.deferred_pairs) == 5
        prompt_priming._flush_deferred_history(model, ctx)
        assert ctx.folded == 10
        ref = _reference_head_cache(model, tokens)
        for (keys, values), (ref_keys, ref_values) in zip(
            _kv_entries(ctx.mtp_cache), _kv_entries(ref)
        ):
            assert mx.allclose(keys, ref_keys, rtol=1e-4, atol=1e-4)
            assert mx.allclose(values, ref_values, rtol=1e-4, atol=1e-4)


class RecordingHead:
    _omlx_mtp_decode_enabled = True
    _omlx_mtp_chain = True
    mtp = object()

    def mtp_forward(self, hidden, tokens, cache, logits_keep=1):
        cache[0].pairs.extend(zip(hidden[0, :, 0].tolist(), tokens[0].tolist()))


def context(offset):
    ctx = prompt_priming._PrimeCtx(
        mtp_cache=[SimpleNamespace(pairs=[])], folded=offset, expected_offset=offset
    )
    ctx.deferred_pairs = []
    return ctx


@pytest.mark.parametrize("chunks", [(1, 1, 1, 1), (1, 3), (4,)])
@pytest.mark.parametrize("replay_chunk", [1, 2, 512])
def test_deferred_pairs_and_activation_seam(chunks, replay_chunk):
    host, ctx = RecordingHead(), context(10)
    setattr(host, prompt_priming._CTX_ATTR, ctx)
    position = 10
    for count in chunks:
        tokens = mx.arange(position, position + count)[None]
        hidden = (tokens * 10)[..., None]
        position += count
        prompt_priming._capture_single(
            host, tokens, hidden, [SimpleNamespace(offset=position)]
        )
        assert not ctx.mtp_cache[0].pairs
    prompt_priming._flush_deferred_history(host, ctx, chunk_size=replay_chunk)
    assert ctx.mtp_cache[0].pairs == [(100, 11), (110, 12), (120, 13)]
    assert ctx.folded == 13
    result = prompt_priming.take_primed(host, [], mx.array(14), cache_offset=15)
    assert result[1] == 14
    assert result[0][0].pairs == [(100, 11), (110, 12), (120, 13), (130, 14)]
    assert prompt_priming._find_ctx(host) is None


@pytest.mark.parametrize("actual_offset", [9, 10, 12])
def test_discontinuous_capture_rejected_without_mutation(actual_offset):
    host, ctx = RecordingHead(), context(10)
    setattr(host, prompt_priming._CTX_ATTR, ctx)
    with pytest.raises(RuntimeError, match="timeline"):
        prompt_priming._capture_single(
            host,
            mx.array([[10]]),
            mx.array([[[100]]]),
            [SimpleNamespace(offset=actual_offset)],
        )
    assert ctx.expected_offset == 10
    assert ctx.pending_hidden is None
    assert ctx.deferred_pairs == []


def test_uid_reorder_cancel_and_reactivation():
    host = RecordingHead()
    _, owned = prompt_priming._owned(host, create=True)
    first, second = context(10), context(30)
    owned.uids.update({3: (first, None), 7: (second, None)})
    with prompt_priming.decode_scope(host, [7, 3]):
        prompt_priming.maybe_capture(
            host,
            mx.array([[30], [10]]),
            mx.array([[[300]], [[100]]]),
            [SimpleNamespace(offset=mx.array([31, 11]))],
        )
        prompt_priming.maybe_capture(
            host,
            mx.array([[31], [11]]),
            mx.array([[[310]], [[110]]]),
            [SimpleNamespace(offset=mx.array([32, 12]))],
        )
    prompt_priming.release_uids(host, [7])
    assert 7 not in owned.uids
    assert prompt_priming._find_ctx(host) is None
    result = prompt_priming.take_primed(host, [], mx.array(12), uid=3, cache_offset=13)
    assert result[0][0].pairs == [(100, 11), (110, 12)]
    assert owned.uids == {}
    assert second.mtp_cache[0].pairs == []


def test_bad_activation_does_not_run_catchup():
    host, ctx = RecordingHead(), context(10)
    setattr(host, prompt_priming._CTX_ATTR, ctx)
    ctx.deferred_pairs = [(mx.array([[[90]]]), mx.array([[10]]))]
    with pytest.raises(RuntimeError, match="activation seam"):
        prompt_priming.take_primed(host, [], mx.array(11), cache_offset=13)
    assert ctx.mtp_cache[0].pairs == []


def parked_batch():
    host = RecordingHead()
    states = {
        uid: SimpleNamespace(
            chain=True,
            queue=[],
            next_main=mx.array([offset]),
            head_clone=True,
            hist_offset=offset,
            head_history_primed=True,
            mtp_cache=[SimpleNamespace(pairs=[])],
            history_target=prompt_priming._PrimePlan(str(uid), (1,), 8, object()),
        )
        for uid, offset in [(3, 10), (7, 30)]
    }
    batch = SimpleNamespace(
        model=host,
        uids=[3, 7],
        prompt_cache=[SimpleNamespace(offset=mx.array([10, 30]))],
    )
    return batch, SimpleNamespace(states=states, head=None)


def test_retained_cache_survives_handoff_without_duplicate_pair():
    batch, owner = parked_batch()
    prompt_priming.retain_batch_head_history(batch, owner)
    _, owned = prompt_priming._owned(batch.model)
    for uid in batch.uids:
        assert owned.uids[uid][0].mtp_cache is owner.states[uid].mtp_cache
    with prompt_priming.decode_scope(batch.model, batch.uids):
        prompt_priming.maybe_capture(
            batch.model,
            mx.array([[10], [30]]),
            mx.array([[[100]], [[300]]]),
            [SimpleNamespace(offset=mx.array([11, 31]))],
        )
        prompt_priming.maybe_capture(
            batch.model,
            mx.array([[11], [31]]),
            mx.array([[[110]], [[310]]]),
            [SimpleNamespace(offset=mx.array([12, 32]))],
        )
    for uid, offset in [(3, 10), (7, 30)]:
        result = prompt_priming.take_primed(
            batch.model, [], mx.array(offset + 2), uid=uid, cache_offset=offset + 3
        )
        assert result[0][0].pairs == [
            (offset * 10, offset + 1),
            ((offset + 1) * 10, offset + 2),
        ]
        assert result[1] == offset + 2
        target = prompt_priming.pop_history_target()
        assert target is owner.states[uid].history_target
    assert owned.uids == {}


def test_parked_singleton_reenters_with_its_head_history():
    """A park keeps the head cache; parked tokens fold in at the re-entry probe."""
    host = RecordingHead()
    head = [SimpleNamespace(pairs=[])]
    plan = prompt_priming._PrimePlan("parked", (1,), 8, object())
    # The park handoff fed token 10 (head input 100); the cache is now at 11.
    prompt_priming.retain_parked_head_history(
        host, 3, head, 10, mx.array([[[100]]]), [SimpleNamespace(offset=11)], plan
    )
    with prompt_priming.decode_scope(host, [3]):
        for token in (11, 12):
            prompt_priming.maybe_capture(
                host,
                mx.array([[token]]),
                mx.array([[[token * 10]]]),
                [SimpleNamespace(offset=token + 1)],
            )
    result = prompt_priming.take_primed(host, [], mx.array(13), uid=3, cache_offset=14)
    assert result[0] is head
    assert head[0].pairs == [(100, 11), (110, 12), (120, 13)]
    assert result[1] == 13
    assert prompt_priming.pop_history_target() is plan


@pytest.mark.parametrize("captured_offset, activation_offset", [(12, 12), (11, 14)])
def test_late_join_history_is_dropped_on_a_broken_timeline(
    captured_offset, activation_offset
):
    host = RecordingHead()
    head = [SimpleNamespace(pairs=[])]
    prompt_priming.retain_parked_head_history(
        host, 3, head, 10, None, [SimpleNamespace(offset=10)], None, fail_closed=True
    )
    with prompt_priming.decode_scope(host, [3]):
        prompt_priming.maybe_capture(
            host,
            mx.array([[10]]),
            mx.array([[[100]]]),
            [SimpleNamespace(offset=captured_offset)],
        )
    result = prompt_priming.take_primed(
        host, [], mx.array(11), uid=3, cache_offset=activation_offset
    )
    assert result is None
    assert head[0].pairs == []


@pytest.mark.parametrize("failure", ["queued", "owned"])
def test_retention_preflight_does_not_replace_another_row(failure):
    batch, owner = parked_batch()
    _, owned = prompt_priming._owned(batch.model, create=True)
    existing = context(30)
    if failure == "queued":
        owner.states[7].queue = [object()]
    else:
        owned.uids[7] = (existing, None)
    before = dict(owned.uids)
    with pytest.raises(RuntimeError):
        prompt_priming.retain_batch_head_history(batch, owner)
    assert owned.uids == before
    assert all(not state.mtp_cache[0].pairs for state in owner.states.values())


def test_retention_requires_an_observed_priming_context():
    batch, owner = parked_batch()
    owner.states[7].head_history_primed = False
    prompt_priming.retain_batch_head_history(batch, owner)
    _, owned = prompt_priming._owned(batch.model)
    assert set(owned.uids) == {3}
    assert not owner.states[7].mtp_cache[0].pairs


@pytest.mark.parametrize("frontier", ["queued", "legacy", "missing_main"])
def test_non_drained_handoff_does_not_start_history_retention(frontier, monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    batch, owner = parked_batch()
    if frontier == "queued":
        owner.states[7].queue = [object()]
    elif frontier == "legacy":
        owner.states[7].chain = False
    else:
        owner.states[7].next_main = None

    def unexpected(*args):
        raise AssertionError("History retention started outside its valid frontier")

    monkeypatch.setattr(prompt_priming, "retain_batch_head_history", unexpected)
    assert not bg._feed_batch_mains_to_standard(batch, owner)


class HeadHost:
    _omlx_mtp_decode_enabled = True
    _omlx_mtp_chain = True
    _omlx_mtp_multi_request = True
    mtp = object()

    def make_mtp_cache(self):
        return [SimpleNamespace(pairs=[])]

    def mtp_forward(self, hidden, tokens, cache, logits_keep=0):
        cache[0].pairs.extend(
            zip(hidden.reshape(-1).tolist(), tokens.reshape(-1).tolist())
        )


def test_chunked_ragged_prefill_ignores_padding_and_preserves_pending_request():
    host = HeadHost()
    prepare(host, "pending", [30, 31])
    capture(host, [30, 31], 2)
    pending = prompt_priming._find_ctx(host)
    cache = [SimpleNamespace(offset=mx.array([0, 0]))]
    with prompt_priming.prefill_scope(
        host, [11, 12], [[1, 2, 3, 4, 5], [9, 8, 7]], cache
    ):
        for tokens in ([[1, 2], [9, 8]], [[3, 4], [7, 0]], [[5], [0]]):
            inputs = mx.array(tokens)
            cache[0].offset += inputs.shape[1]
            prompt_priming.maybe_capture(host, inputs, inputs[..., None], cache)
    assert prompt_priming._find_ctx(host) is pending
    a = prompt_priming.take_primed(host, [], mx.array(6), uid=11, cache_offset=6)
    b = prompt_priming.take_primed(host, [], mx.array(6), uid=12, cache_offset=4)
    assert a[0][0].pairs == [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    assert b[0][0].pairs == [(9, 8), (8, 7), (7, 6)]
    assert prompt_priming._find_ctx(host) is pending


def test_prefill_scope_extends_owned_scheduler_histories_in_uid_order():
    host = HeadHost()
    for uid, tokens in [(11, [1, 2]), (12, [5, 6, 7])]:
        prepare(host, str(uid), tokens)
        capture(host, tokens, len(tokens))
        prompt_priming.bind_uid(host, str(uid), uid)
    cache = [SimpleNamespace(offset=mx.array([3, 2]))]
    with prompt_priming.prefill_scope(host, [12, 11], [[8, 9], [3]], cache):
        inputs = mx.array([[8, 9], [3, 0]])
        cache[0].offset += 2
        prompt_priming.maybe_capture(host, inputs, inputs[..., None], cache)
    a = prompt_priming.take_primed(host, [], mx.array(4), uid=11, cache_offset=4)
    b = prompt_priming.take_primed(host, [], mx.array(10), uid=12, cache_offset=6)
    assert a[0][0].pairs == [(1, 2), (2, 3), (3, 4)]
    assert b[0][0].pairs == [(5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]


def test_prefill_scope_restores_after_exception_and_skips_empty_batches():
    host = HeadHost()
    with prompt_priming.prefill_scope(host, [], [], []):
        assert prompt_priming._PREFILL_SCOPE.get() is None
    with pytest.raises(ValueError):
        with prompt_priming.prefill_scope(
            host, [11], [[1, 2]], [SimpleNamespace(offset=0)]
        ):
            assert prompt_priming._PREFILL_SCOPE.get() is not None
            raise ValueError("cancelled")
    assert prompt_priming._PREFILL_SCOPE.get() is None
    prompt_priming.release_uids(host, [11])
    assert not prompt_priming._owned(host)[1].uids


def test_single_stream_model_does_not_start_batched_head_prefill():
    host = HeadHost()
    host._omlx_mtp_multi_request = False
    with prompt_priming.prefill_scope(
        host, [11, 12], [[1, 2], [3, 4]], [SimpleNamespace(offset=mx.array([0, 0]))]
    ):
        assert prompt_priming._PREFILL_SCOPE.get() is None
    assert prompt_priming._owned(host)[1] is None
    with prompt_priming.prefill_scope(
        host, [11], [[1, 2]], [SimpleNamespace(offset=0)]
    ):
        assert prompt_priming._PREFILL_SCOPE.get() is not None


def test_generator_remove_and_close_release_prefill_uids_only():
    from collections import deque

    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    host = HeadHost()
    prepare(host, "waiting", [20, 21])
    capture(host, [20, 21], 2)
    with prompt_priming.prefill_scope(
        host, [11, 12], [[1, 2], [5, 6]], [SimpleNamespace(offset=mx.array([0, 0]))]
    ):
        inputs = mx.array([[1, 2], [5, 6]])
        prompt_priming.maybe_capture(
            host, inputs, inputs[..., None], [SimpleNamespace(offset=mx.array([2, 2]))]
        )

    class Batch:
        def __init__(self, uids):
            self.uids = uids

        def __len__(self):
            return len(self.uids)

        def filter(self, indices):
            self.uids = [self.uids[i] for i in indices]

    generator = BatchGenerator.__new__(BatchGenerator)
    generator.model = host
    generator._old_wired_limit = None
    generator._unprocessed_sequences = deque()
    generator._currently_processing = [object(), object()]
    generator._prompt_batch = Batch([11, 12])
    generator._generation_batch = Batch([])
    state = prompt_priming._owned(host)[1]
    try:
        generator.remove([11])
        assert set(state.uids) == {12}
        generator.close()
        assert not state.uids and set(state.requests) == {"waiting"}
    finally:
        generator.close()


def prepare(host, request_id, tokens):
    prompt_priming.prepare_prefix_context(
        host,
        request_id=request_id,
        prompt_tokens=tokens,
        cached_tokens=0,
        prefix_cache=None,
    )


def capture(host, tokens, offset):
    inputs = mx.array([tokens])
    prompt_priming.maybe_capture(
        host, inputs, inputs[..., None], [SimpleNamespace(offset=offset)]
    )


def test_packed_prefill_folds_each_row_into_its_own_request():

    host = HeadHost()
    prepare(host, "a", [1, 2, 3, 4])
    capture(host, [1, 2], 2)
    prepare(host, "b", [5, 6, 7, 8, 9])
    capture(host, [5, 6], 2)
    previous = prompt_priming._find_ctx(host)
    batch = PackedBatch(
        [
            PackedRow("a", mx.array([[3, 4]]), [SimpleNamespace(offset=4)]),
            PackedRow("b", mx.array([[7, 8, 9]]), [SimpleNamespace(offset=5)]),
        ]
    )
    inputs = mx.array([[3, 4, 7, 8, 9]])
    cache = [PackedRows(batch, [row.cache[0] for row in batch.rows])]
    prompt_priming.maybe_capture(host, inputs, inputs[..., None], cache)
    assert prompt_priming._find_ctx(host) is previous
    prompt_priming.bind_uid(host, "a", 11)
    prompt_priming.bind_uid(host, "b", 12)
    _, state = prompt_priming._owned(host)
    assert state.uids[11][0].mtp_cache[0].pairs == [(1, 2), (2, 3), (3, 4)]
    assert state.uids[12][0].mtp_cache[0].pairs == [(5, 6), (6, 7), (7, 8), (8, 9)]


def test_interleaved_equal_length_requests_keep_distinct_history():
    host = HeadHost()
    prepare(host, "a", [1, 2, 3, 4])
    capture(host, [1, 2], 2)
    prepare(host, "b", [5, 6, 7, 8])
    capture(host, [5, 6], 2)
    prompt_priming.activate_request(host, "a")
    capture(host, [3, 4], 4)
    prompt_priming.bind_uid(host, "a", 11)
    prompt_priming.activate_request(host, "b")
    capture(host, [7, 8], 4)
    prompt_priming.bind_uid(host, "b", 12)
    _, state = prompt_priming._owned(host)
    assert not state.requests
    assert state.uids[11][0] is not state.uids[12][0]
    assert state.uids[11][0].mtp_cache[0].pairs == [(1, 2), (2, 3), (3, 4)]
    assert state.uids[12][0].mtp_cache[0].pairs == [(5, 6), (6, 7), (7, 8)]


def test_decode_reordering_and_unequal_offsets_preserve_pending_request():
    host = HeadHost()
    for uid, tokens in [(11, [1, 2]), (12, [5, 6, 7])]:
        prepare(host, str(uid), tokens)
        capture(host, tokens, len(tokens))
        prompt_priming.bind_uid(host, str(uid), uid)
    prepare(host, "pending", [20, 21])
    capture(host, [20, 21], 2)
    previous = prompt_priming._find_ctx(host)
    with prompt_priming.decode_scope(host, [12, 11]):
        inputs = mx.array([[8], [3]])
        prompt_priming.maybe_capture(
            host, inputs, inputs[..., None], [SimpleNamespace(offset=mx.array([4, 3]))]
        )
    assert prompt_priming._find_ctx(host) is previous
    a = prompt_priming.take_primed(
        host, [SimpleNamespace(offset=4)], mx.array(4), uid=11
    )
    b = prompt_priming.take_primed(
        host, [SimpleNamespace(offset=5)], mx.array(9), uid=12
    )
    assert a[0][0].pairs == [(1, 2), (2, 3), (3, 4)]
    assert b[0][0].pairs == [(5, 6), (6, 7), (7, 8), (8, 9)]
    assert prompt_priming._find_ctx(host) is previous
    assert not prompt_priming._owned(host)[1].uids


def test_identical_prompts_have_separate_contexts_and_cancel_releases_only_owner():
    host = HeadHost()
    for uid in [11, 12]:
        prepare(host, str(uid), [1, 2])
        capture(host, [1, 2], 2)
        prompt_priming.bind_uid(host, str(uid), uid)
    prompt_priming.release_request(host, "11")
    state = prompt_priming._owned(host)[1]
    assert set(state.uids) == {12}
    prompt_priming.release_uids(host, [12])
    assert not state.uids
    prepare(host, "waiting", [1, 2])
    capture(host, [1, 2], 2)
    prompt_priming.clear_owned(host)
    assert not state.requests and not state.uids
    assert prompt_priming._find_ctx(host) is None


def test_missing_uid_does_not_steal_equal_offset_pending_context():
    host = HeadHost()
    prepare(host, "pending", [1, 2])
    capture(host, [1, 2], 2)
    previous = prompt_priming._find_ctx(host)
    assert (
        prompt_priming.take_primed(
            host, [SimpleNamespace(offset=3)], mx.array(3), uid=99
        )
        is None
    )
    assert prompt_priming._find_ctx(host) is previous


def test_offset_rewind_invalidates_head_without_adopting_other_history():
    host = HeadHost()
    prepare(host, "a", [1, 2])
    capture(host, [1, 2], 2)
    prompt_priming.bind_uid(host, "a", 11)
    with prompt_priming.decode_scope(host, [11]):
        capture(host, [3], 2)  # Offset did not advance.
    assert (
        prompt_priming.take_primed(
            host, [SimpleNamespace(offset=3)], mx.array(4), uid=11
        )
        is None
    )


def test_decode_scope_restores_after_exception_and_models_do_not_share_state():
    first, second = HeadHost(), HeadHost()
    prepare(first, "a", [1, 2])
    prepare(second, "a", [5, 6])
    with (
        pytest.raises(ValueError),
        prompt_priming.decode_scope(first, [1]),
    ):  # noqa: SIM117
        with prompt_priming.decode_scope(second, [2]):
            raise ValueError("cancelled")
    assert prompt_priming._DECODE_SCOPE.get() is None
    assert prompt_priming._owned(first)[1] is not prompt_priming._owned(second)[1]


def test_dspark_contexts_move_with_their_requests():
    host = HeadHost()
    host._omlx_dspark_decode_enabled = True
    first, second = object(), object()
    setattr(host, prompt_priming._CTX_ATTR, first)
    # Registration leaves the slot to the request that is still prefilling.
    prepare(host, "b", [3, 4])
    assert prompt_priming._find_ctx(host) is first
    prepare(host, "a", [1, 2])
    for request_id, ctx in (("a", first), ("b", second)):
        prompt_priming.activate_request(host, request_id)
        prompt_priming.owned_capture(
            host, lambda ctx=ctx: setattr(host, prompt_priming._CTX_ATTR, ctx)
        )
    prompt_priming.activate_request(host, "a")
    assert prompt_priming._find_ctx(host) is first
    prompt_priming.bind_uid(host, "a", 1)
    assert prompt_priming._find_ctx(host) is None
    state = prompt_priming._owned(host)[1]
    assert state.uids[1][0] is first and state.requests["b"][0] is second
    prompt_priming.clear_owned(host)
    assert not state.requests and not state.uids


@pytest.mark.parametrize("operation", ["reset", "deep_reset", "shutdown"])
def test_scheduler_teardown_releases_owned_histories(
    mock_model, mock_tokenizer, operation
):
    from omlx.scheduler import Scheduler

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    mock_model._omlx_mtp_decode_enabled = True
    mock_model._omlx_mtp_chain = True
    mock_model.mtp = object()
    prepare(mock_model, "waiting", [1, 2])
    prepare(mock_model, "inserted", [3, 4])
    prompt_priming.bind_uid(mock_model, "inserted", 11)
    state = prompt_priming._owned(mock_model)[1]
    assert state.requests and state.uids
    getattr(scheduler, operation)()
    assert not state.requests and not state.uids


def test_scheduler_abort_releases_only_cancelled_request(mock_model, mock_tokenizer):
    from omlx.request import Request, SamplingParams
    from omlx.scheduler import Scheduler

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    mock_model._omlx_mtp_decode_enabled = True
    mock_model._omlx_mtp_chain = True
    mock_model.mtp = object()
    scheduler.add_request(
        Request(request_id="waiting", prompt="Hello", sampling_params=SamplingParams())
    )
    prepare(mock_model, "waiting", [1, 2])
    prepare(mock_model, "inserted", [3, 4])
    prompt_priming.bind_uid(mock_model, "inserted", 11)
    state = prompt_priming._owned(mock_model)[1]
    scheduler.abort_request("waiting")
    scheduler._process_pending_aborts()
    assert not state.requests and set(state.uids) == {11}
    prompt_priming.clear_owned(mock_model)


def test_scheduler_completion_releases_unused_priming(mock_model, mock_tokenizer):
    from omlx.scheduler import Scheduler

    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    mock_model._omlx_mtp_decode_enabled = True
    mock_model._omlx_mtp_chain = True
    mock_model.mtp = object()
    prepare(mock_model, "finished", [1, 2])
    prompt_priming.bind_uid(mock_model, "finished", 11)
    state = prompt_priming._owned(mock_model)[1]
    scheduler._cleanup_finished({"finished"})
    assert not state.requests and not state.uids


def test_generation_scope_uses_uids_after_realignment(monkeypatch):
    from contextlib import contextmanager

    from mlx_lm.generate import GenerationBatch

    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    bg.apply()
    batch = SimpleNamespace(model=HeadHost(), uids=[11, 12])
    batch._omlx_realign_rows = lambda: setattr(batch, "uids", [12, 11])

    class ScopeReachedError(Exception):
        pass

    @contextmanager
    def capture_scope(model, uids):
        assert model is batch.model
        assert list(uids) == [12, 11]
        raise ScopeReachedError
        yield  # pragma: no cover

    monkeypatch.setattr(prompt_priming, "decode_scope", capture_scope)
    with pytest.raises(ScopeReachedError):
        GenerationBatch.next(batch)
