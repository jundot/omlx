# SPDX-License-Identifier: Apache-2.0
"""Packed V4.1 block persistence and physical SSD roundtrip regressions."""

import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from test_deepseek_v41 import tiny, tiny_ced

from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.deepseek_v41_delta import compact_snapshot, compact_state, restore_chain
from omlx.cache.paged_cache import BlockTable, PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.patches.deepseek_v41 import apply_patch
from omlx.patches.deepseek_v41.language import LanguageModel
from omlx.prefill_helper.adapters import adapter_for
from omlx.scheduler import Scheduler, _BoundarySnapshotProvider

META = ("deepseek_v41", "3", "2")


def _state(end):
    return (
        mx.array([end]),
        mx.zeros((1, 4, 8), mx.uint8),
        mx.zeros((1, end // 2, 8), mx.uint8),
        mx.zeros((1, end // 2, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    )


def _marker(start, end):
    return (
        "__nstate__",
        "DeepseekV41Delta",
        compact_state(_state(end), META, start, end),
    )


def _wait_empty(pending):
    deadline = time.monotonic() + 10
    while pending() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not pending(), "SSD writer did not finish"


def test_delta_growth_is_linear_and_terminal_partial_preserves_state():
    total = 0
    for end in range(3, 301, 3):
        state = _state(end)
        delta = compact_state(state, META, end - 3, end)
        assert compact_state(delta, META, end - 3, end) is delta
        for slot in (0, 1, 4, 5, 6):
            assert delta[slot] is state[slot]
        total += delta[2].shape[1]
    assert total == 150
    markers = [_marker(0, 3), _marker(3, 6), _marker(6, 7)]
    restored = restore_chain(markers, [META] * 3, 7)
    assert restored.size() == 7
    assert restored.cache[2].shape[1] == 3


@pytest.mark.parametrize("indices", [(1,), (0, 2), (1, 0), (0, 0)])
def test_missing_or_reordered_blocks_are_rejected(indices):
    markers = [_marker(0, 3), _marker(3, 6), _marker(6, 9)]
    with pytest.raises(ValueError):
        restore_chain([markers[i] for i in indices], [META] * len(indices), 9)


def test_legacy_anchor_and_invalid_metadata():
    old = ("__nstate__", "DeepseekV41Cache", _state(3))
    restored = restore_chain([old, _marker(3, 6)], [("deepseek_v41", "2"), META], 6)
    assert restored.cache[2].shape[1] == 3
    with pytest.raises(ValueError):
        compact_state(_state(3), ("deepseek_v41", "4"), 0, 3)
    with pytest.raises(ValueError):
        compact_state(_marker(0, 3)[2], META, 3, 6)
    with pytest.raises(ValueError):
        restore_chain([_marker(0, 3)], [("deepseek_v41", "3", "4")], 3)


@pytest.mark.parametrize(
    "block_size,engram,extend_prefix,decoder_replay",
    [
        (3, False, False, False),
        (4, True, True, False),
        (3, True, True, True),
        (4, False, False, True),
        (3, False, True, "skip"),
        (4, True, False, "skip"),
    ],
)
@pytest.mark.parametrize("staged_provider", [False, True])
def test_real_ssd_reopen_full_and_partial_prefix(
    tmp_path, block_size, engram, extend_prefix, decoder_replay, staged_provider
):
    """With "skip", every boundary but the last skips its decoder tail, so
    partial prefixes restore the replay slots and replay them."""
    apply_patch()
    mx.random.seed(18)
    cfg_args = (
        dict(
            engram_layer_ids=(1,),
            engram_num_embeddings=(72,),
            engram_vocab_size=5,
            engram_max_ngram_size=4,
            engram_n_heads=2,
            engram_head_dim=32,
            engram_compressed_vocab_size=64,
        )
        if engram
        else {}
    )
    if decoder_replay:
        cfg_args["window_size"] = 2  # Both block sizes must actually skip tokens.
    model = LanguageModel(tiny_ced(**cfg_args) if decoder_replay else tiny(**cfg_args))
    if engram:
        model.set_token_map(np.arange(64))
    state = model.make_cache()
    tokens = list(range(3, 15))
    name = "deepseek-v41-test"
    paged = PagedCacheManager(
        block_size=block_size, max_blocks=100, initial_blocks=100, model_name=name
    )

    def open_ssd():
        return PagedSSDCacheManager(
            cache_dir=tmp_path / "ssd",
            max_size_bytes=100 * 1024**2,
            hot_cache_max_bytes=0,
            hot_cache_only=False,
            expected_model_name=name,
        )

    def open_prefix(ssd):
        return BlockAwarePrefixCache(
            model=model,
            paged_cache_manager=paged,
            paged_ssd_cache_manager=ssd,
            gdn_ssd_split_enabled=True,
        )

    def extract(cache):
        return Scheduler._extract_cache_states(SimpleNamespace(model_name=name), cache)

    ssd = open_ssd()
    store = BoundarySnapshotSSDStore(tmp_path / "boundary")
    try:
        prefix = open_prefix(ssd)
        assert not prefix._gdn_split_layout_supported(["DeepseekV41Cache"] * len(model.layers))
        for end in range(block_size, 13, block_size):
            following = block_size if decoder_replay == "skip" and end < 12 else 0
            mx.eval(
                model._omlx_prefill(
                    mx.array([tokens[end - block_size : end]]),
                    cache=state,
                    next_prefill_tokens=following,
                )
            )
            assert state[3].has_pending() == bool(following)
            assert store.save("probe", end, state, extract, block_size=block_size)
        _wait_empty(lambda: store._pending_writes)
        snapshots = {
            end: store.load("probe", end) for end in range(block_size, 13, block_size)
        }
        full, cfg = extract(state)
        # Empty packed arrays must keep uint8 through the temporary SSD file.
        for layers in snapshots.values():
            for layer in layers:
                assert layer["state"][2].dtype == mx.uint8
                assert layer["state"][3].dtype == mx.uint8
        request_id = "probe"
        if extend_prefix:
            prefix.store_cache(
                request_id,
                tokens[: 2 * block_size],
                snapshots[2 * block_size],
                model_cache_config=cfg,
                boundary_snapshots=snapshots,
                hot_cache_write_back=False,
            )
            _wait_empty(lambda: ssd._pending_write_hashes)
            request_id = "extend"
            matched, remaining = prefix.fetch_cache(request_id, tokens)
            assert matched.num_tokens == 2 * block_size
            assert remaining == tokens[2 * block_size :]
            # Scheduler hands the final compact boundary to store_cache after
            # a prefix hit. Only newly traversed boundaries are captured.
            full = snapshots[12]
            snapshots = {
                end: value for end, value in snapshots.items() if end > 2 * block_size
            }
        if staged_provider:
            staged_counts = sorted(snapshots)
            snapshots = _BoundarySnapshotProvider(store, "probe", staged_counts, {})
        table = prefix.store_cache(
            request_id,
            tokens,
            full,
            model_cache_config=cfg,
            boundary_snapshots=snapshots,
            hot_cache_write_back=False,
        )
        assert table is not None
        assert table.num_tokens == 12
        if staged_provider:
            assert all(not store._file_path("probe", tc).exists() for tc in staged_counts)
            assert all(not store.has("probe", tc) for tc in staged_counts)
        _wait_empty(lambda: ssd._pending_write_hashes)
        ssd.close()
        del prefix, snapshots, full, state
        ssd = open_ssd()
        prefix = open_prefix(ssd)
        for count in (block_size, 2 * block_size, 12):
            partial = BlockTable(
                "restore", table.block_ids[: count // block_size], count
            )
            restored = prefix.reconstruct_cache(partial)
            assert restored is not None
            for cache in restored:
                assert cache.cache[2].dtype == mx.uint8
                assert cache.cache[3].dtype == mx.uint8
            actual = model(mx.array([[20, 21]]), cache=restored)
            # Compare restoration with the identical uncached execution, not a
            # one-shot prefill. Replay approximates each chunk boundary. Without
            # replay, prefill attention over more than 8 queries runs on simdgroup
            # matrices (kernels.packed_sparse_attention), so one-shot and chunked
            # outputs differ in the last bits, and DeepSeek-V4.1-Flash-1017 rounds
            # that output to FP8 (act_quant(o)): on some GPUs a code moves by one
            # step (8e-4 on these logits). test_chunk_boundaries_and_late_join
            # compares chunked with one-shot prefill on one kernel.
            fresh_cache = model.make_cache()
            for start in range(0, count, block_size):
                model._omlx_prefill(
                    mx.array([tokens[start : start + block_size]]),
                    cache=fresh_cache,
                )
            fresh = model(mx.array([[20, 21]]), cache=fresh_cache)
            np.testing.assert_allclose(actual, fresh, atol=1e-5)
    finally:
        store.shutdown()
        ssd.close()


@pytest.mark.parametrize("split", [None, 2])
def test_ced_rebuilds_only_the_missing_block(tmp_path, monkeypatch, split):
    apply_patch()
    mx.random.seed(18)
    model = LanguageModel(tiny_ced())
    paged = PagedCacheManager(block_size=24, max_blocks=64, initial_blocks=64)
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path, max_size_bytes=1024**2, hot_cache_max_bytes=0
    )
    prefix = BlockAwarePrefixCache(model, paged, paged_ssd_cache_manager=ssd)
    tokens = [3 + i % 40 for i in range(72)]
    cache = model.make_cache()
    scheduler = Scheduler.__new__(Scheduler)
    snapshots = {}

    def advance(state, start):
        model._omlx_prefill(
            mx.array([tokens[start : start + 12]]), cache=state, next_prefill_tokens=12
        )

    try:
        for start in range(0, 72, 12):
            advance(cache, start)
            if (start + 12) % 24 == 0:
                raw, cfg = scheduler._extract_snapshot_cache_states(cache)
                snapshots[start + 12] = compact_snapshot(raw, start + 12, 24)
        assert cache[3].has_pending()
        assert len(snapshots[48][3]["state"]) == 8
        prefix.store_cache(
            "source",
            tokens,
            snapshots[72],
            model_cache_config=cfg,
            boundary_snapshots=snapshots,
            hot_cache_write_back=False,
        )
        _wait_empty(lambda: ssd._pending_write_hashes)
        calls = []
        forward = LanguageModel._forward

        def observe(self, ids, *args, **kwargs):
            calls.append(ids.shape[1])
            return forward(self, ids, *args, **kwargs)

        monkeypatch.setattr(LanguageModel, "_forward", observe)
        for n in (24, 48, 72):
            for length in (0, 5, 10):
                ids = tokens[:n] + [6] * length + [41]
                table, _ = prefix.fetch_cache(f"{n}-{length}", ids)
                budget = []
                restored = prefix.reconstruct_cache(
                    table,
                    prompt_tokens=ids,
                    replay_guard=lambda step, offset: budget.append((step, offset)),
                )
                fresh = model.make_cache()
                for start in range(0, n, 12):
                    advance(fresh, start)

                def finish(state, k=None):
                    chunk = mx.array([ids[n:-1]])
                    if length and k is None:
                        model._omlx_prefill(chunk, cache=state)
                    elif length:
                        adapter = adapter_for("deepseek_v41")
                        with adapter.use_first(model, k):
                            first = model.make_cache()
                            adapter.load_prefix(first, adapter.prefix_state(state, k))
                            boundary, part = adapter.run_first(model, first, chunk, 0)
                        adapter.run_rest(
                            model._omlx_prefill, model, state, chunk, k, boundary, part
                        )
                        adapter.apply_state(state, k, part)
                    return model(mx.array([[ids[-1]]]), cache=state)

                expected = finish(fresh)
                calls.clear()
                np.testing.assert_array_equal(finish(restored, split), expected)
                expected_calls = [(12, n - 24), (12, n - 12)] if length < 10 else []
                assert budget == expected_calls
                assert calls.count(12) == len(expected_calls)
    finally:
        ssd.close()


def test_in_memory_boundary_compacts_and_rejects_corrupt_record():
    from omlx.scheduler import _compact_boundary_snapshot_value

    layer = {"class_name": "DeepseekV41Cache", "state": _state(6), "meta_state": META}
    value = ("__prefill_extracted__", [layer])
    assert (
        _compact_boundary_snapshot_value(value, 6, 3, mx.default_stream(mx.gpu))
        is value
    )
    assert layer["state"][2].shape[1] == 2
    bad = list(layer["state"])
    bad[7] = mx.array([1, 3, 6, 0, 3, 2], mx.int64)
    with pytest.raises(ValueError, match="out-of-order"):
        restore_chain(
            [_marker(0, 3), ("__nstate__", "DeepseekV41Delta", bad)], [META] * 2, 6
        )


def test_cache_size_single_row_and_unaligned_batch():
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    cache = DeepseekV41Cache()
    assert cache.size() == 0
    cache.cache[0] = mx.array([4096], mx.int32)
    assert cache.size() == 4096
    cache.cache[0] = mx.array([4096, 17, 8192], mx.int32)
    assert cache.size() == 8192
    assert cache.extract(1).size() == 17
    restored = DeepseekV41Cache.from_state(cache.cache, cache.meta_state)
    assert restored.size() == 8192


def test_covered_store_repairs_blocks_stored_without_boundary_state(tmp_path):
    apply_patch()
    mx.random.seed(18)
    model = LanguageModel(tiny())
    name = "deepseek-v41-test"
    tokens = list(range(3, 15))
    paged = PagedCacheManager(
        block_size=3, max_blocks=100, initial_blocks=100, model_name=name
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path,
        max_size_bytes=100 * 1024**2,
        hot_cache_max_bytes=0,
        hot_cache_only=False,
        expected_model_name=name,
    )
    prefix = BlockAwarePrefixCache(model, paged, paged_ssd_cache_manager=ssd)
    store = BoundarySnapshotSSDStore(tmp_path)

    def extract(cache):
        return Scheduler._extract_cache_states(SimpleNamespace(model_name=name), cache)

    def prefill_and_store(request_id, lose_snapshots=False):
        state = model.make_cache()
        for end in range(3, 13, 3):
            mx.eval(model._omlx_prefill(mx.array([tokens[end - 3 : end]]), cache=state))
            assert store.save(request_id, end, state, extract, block_size=3)
        _wait_empty(lambda: store._pending_writes)
        if lose_snapshots:
            store.cleanup_all()
        full, cfg = extract(state)
        prefix.store_cache(
            request_id,
            tokens,
            full,
            model_cache_config=cfg,
            boundary_snapshots=_BoundarySnapshotProvider(
                store, request_id, [3, 6, 9], {}
            ),
            hot_cache_write_back=False,
        )
        _wait_empty(lambda: ssd._pending_write_hashes)

    def restore(request_id):
        table, _ = prefix.fetch_cache(request_id, [*tokens, 20])
        return prefix.reconstruct_cache(table)

    try:
        prefill_and_store("lost", lose_snapshots=True)
        assert restore("broken") is None
        prefill_and_store("covered")
        restored = restore("repaired")
        assert restored[0].size() == 12
        fresh = model.make_cache()
        for end in range(3, 13, 3):
            model._omlx_prefill(mx.array([tokens[end - 3 : end]]), cache=fresh)
        np.testing.assert_allclose(
            model(mx.array([[20, 21]]), cache=restored),
            model(mx.array([[20, 21]]), cache=fresh),
            atol=1e-5,
        )
    finally:
        store.shutdown()
        ssd.close()


@pytest.mark.parametrize("hot", [0, 100 * 1024**2])
@pytest.mark.parametrize("source", ["lost_boundary", "poisoned_block"])
def test_block_without_boundary_state_keeps_the_prefix_before_it(tmp_path, hot, source):
    """One lost boundary costs one block, not the conversation, and heals."""
    apply_patch()
    mx.random.seed(18)
    model = LanguageModel(tiny())
    name = "deepseek-v41-test"
    tokens = list(range(3, 15))
    paged = PagedCacheManager(
        block_size=3, max_blocks=100, initial_blocks=100, model_name=name
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path,
        max_size_bytes=100 * 1024**2,
        hot_cache_max_bytes=hot,
        hot_cache_only=False,
        expected_model_name=name,
    )
    prefix = BlockAwarePrefixCache(model, paged, paged_ssd_cache_manager=ssd)
    store = BoundarySnapshotSSDStore(tmp_path)

    def extract(cache):
        return Scheduler._extract_cache_states(SimpleNamespace(model_name=name), cache)

    def park(request_id):
        table = paged.detach_block_table(request_id)
        if table:
            paged.release_for_eviction(table.block_ids)
        prefix.clear_request_entry(request_id)

    def prefill_and_store(request_id, boundaries):
        state = model.make_cache()
        for end in range(3, 13, 3):
            mx.eval(model._omlx_prefill(mx.array([tokens[end - 3 : end]]), cache=state))
            assert store.save(request_id, end, state, extract, block_size=3)
        _wait_empty(lambda: store._pending_writes)
        full, cfg = extract(state)
        table = prefix.store_cache(
            request_id,
            tokens,
            full,
            model_cache_config=cfg,
            boundary_snapshots=_BoundarySnapshotProvider(
                store, request_id, boundaries, {}
            ),
        )
        hashes = [paged.allocated_blocks[b].block_hash for b in table.block_ids]
        _wait_empty(lambda: ssd._pending_write_hashes)
        park(request_id)
        return hashes

    def restore(request_id):
        table, _ = prefix.fetch_cache(request_id, [*tokens, 20])
        restored = prefix.reconstruct_cache(table)
        park(request_id)
        return restored

    try:
        if source == "lost_boundary":
            assert len(prefill_and_store("lost", [3, 9])) == 1
        else:
            hashes = prefill_and_store("covered", [3, 6, 9])
            _, meta = ssd.load_block_with_metadata(hashes[1])
            ssd.delete_block(hashes[1])
            assert ssd.save_block(
                hashes[1],
                [(mx.zeros((1,)), mx.zeros((1,)))] * len(meta["layer_cache_types"]),
                3,
                model_name=name,
                layer_cache_types=meta["layer_cache_types"],
                layer_meta_states=meta["layer_meta_states"],
                parent_hash=hashes[0],
            )
            _wait_empty(lambda: ssd._pending_write_hashes)
        assert restore("short")[0].size() == 3
        assert len(prefill_and_store("healed", [3, 6, 9])) == 4
        restored = restore("whole")
        assert restored[0].size() == 12
        fresh = model.make_cache()
        for end in range(3, 13, 3):
            model._omlx_prefill(mx.array([tokens[end - 3 : end]]), cache=fresh)
        np.testing.assert_allclose(
            model(mx.array([[20, 21]]), cache=restored),
            model(mx.array([[20, 21]]), cache=fresh),
            atol=1e-5,
        )
    finally:
        store.shutdown()
        ssd.close()


@pytest.mark.parametrize("mode", ["hot", "ssd"])
@pytest.mark.parametrize("version", ["3", "4"])
def test_nonfinal_delta_omits_snapshot_tensors(tmp_path, mode, version):
    meta = ("deepseek_v41", version, "2")
    state = (
        *_state(6)[:4],
        mx.ones((1, 2, 8), mx.bfloat16),
        mx.ones((1, 2, 8), mx.float32),
        mx.array([[0, 1]], mx.int64),
    )
    if version == "4":
        state += (
            mx.arange(48).reshape(1, 3, 16),
            mx.ones((1, 3, 4)),
            mx.ones((1, 3, 8), mx.int32),
            mx.ones((1, 3, 16), mx.int32),
        )
    delta = compact_state(state, meta, 3, 6)
    marker = ("__nstate__", "DeepseekV41Delta", delta)
    manager = PagedSSDCacheManager(
        cache_dir=tmp_path,
        max_size_bytes=100 * 1024**2,
        hot_cache_max_bytes=1024**2 if mode == "hot" else 0,
        hot_cache_only=mode == "hot",
    )
    try:
        assert manager.save_block(
            b"v41-snapshot", [marker], 3,
            layer_cache_types=["DeepseekV41Cache"],
            layer_meta_states=[meta],
        )
        _wait_empty(lambda: manager._pending_write_hashes)
        partial, _ = manager.load_block_with_metadata(
            b"v41-snapshot", skip_rotating=True
        )
        elements = partial[0][2]
        for slot, expected in enumerate(delta):
            if 7 <= slot < len(delta) - 1:
                assert elements[slot] is None
            else:
                assert elements[slot].dtype == expected.dtype
                np.testing.assert_array_equal(
                    elements[slot].view(mx.uint8), expected.view(mx.uint8)
                )
        prefix = BlockAwarePrefixCache.__new__(BlockAwarePrefixCache)
        prefix.paged_ssd_cache = manager
        prefix.paged_cache = SimpleNamespace(
            allocated_blocks={0: SimpleNamespace(block_hash=b"v41-snapshot")}
        )
        blocks = [partial]
        prefix._load_final_windows(
            blocks, BlockTable("partial", [0, 1], 6), ["DeepseekV41Cache"], True, 1
        )
        for actual, expected in zip(blocks[0][0][2], delta, strict=True):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual.view(mx.uint8), expected.view(mx.uint8))
        complete, _ = manager.load_block_with_metadata(b"v41-snapshot")
        for actual, expected in zip(complete[0][2], delta, strict=True):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual.view(mx.uint8), expected.view(mx.uint8))
    finally:
        manager.close()
