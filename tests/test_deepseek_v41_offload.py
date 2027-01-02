# SPDX-License-Identifier: Apache-2.0
"""Resident/SSD equivalence and bounded Engram prefetch lifecycle."""

import json
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
from threading import enumerate as live_threads
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_deepseek_v41 import raw_safetensors, write_checkpoint

from omlx.oq import OQImatrixCollector
from omlx.patches.deepseek_v41 import loading, storage
from omlx.patches.deepseek_v41.convert import convert
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41.residency import deepseek_v41_residency_estimate
from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding, EngramPrefetch
from omlx.prefill_helper import streaming


def table(tmp_path):
    path = tmp_path / "rows.safetensors"
    raw = np.arange(16 * 64, dtype=np.uint8).reshape(16, 64) % 120
    scales = np.arange(32, dtype=np.uint8).reshape(16, 2) + 110
    raw_safetensors(path, {"w": (raw, "F8_E4M3"), "s": (scales, "F8_E8M0")})
    return DiskEngramEmbedding(path, "w", "s")


def test_packed_resident_and_prefetched_rows_match(tmp_path, monkeypatch):
    disk = table(tmp_path)
    resident = table(tmp_path)
    resident.make_resident()
    prefetch = EngramPrefetch()
    try:
        assert resident._weights._mapping is None
        assert resident._resident["w"][0].nbytes == 16 * 64
        ids = np.array([[5, 1, 5, 0]])
        expected = np.asarray(resident(mx.array(ids)).astype(mx.float32))
        original = disk._read_rows
        threads = []

        def read(rows):
            threads.append(current_thread().name)
            return original(rows)

        monkeypatch.setattr(disk, "_read_rows", read)
        with prefetch.forward():
            prefetch.submit(disk, ids)
            actual = disk(mx.array(ids))
        np.testing.assert_array_equal(actual.astype(mx.float32), expected)
        assert len(threads) == 1 and threads[0].startswith("v41-engram")
        assert disk._prefetched is None and prefetch._pending is None
        with prefetch.forward():
            prefetch.submit(disk, ids)
            # A mismatched request must never consume stale row data.
            actual = disk(mx.array([[2, 3]]))
        np.testing.assert_array_equal(
            actual.astype(mx.float32), resident(mx.array([[2, 3]])).astype(mx.float32)
        )
        monkeypatch.setattr(storage, "PREFETCH_BYTES", 1)
        prefetch.submit(disk, ids)
        assert prefetch._pending is None
        prefetch.submit(resident, ids)
        assert prefetch._pending is None
    finally:
        prefetch.close()
        disk.close()
        resident.close()


@pytest.mark.skipif(storage._READ_ROWS is None, reason="needs the built extension")
def test_started_rows_match_and_never_serve_other_ids(tmp_path):
    disk, resident = table(tmp_path), table(tmp_path)
    resident.make_resident()
    try:
        assert not resident.start([[5]])
        for asked in ([[5, 1, 5, 0]], [[2, 3]]):
            assert disk.start([[5, 1, 5, 0]])
            rows, expected = disk(mx.array(asked)), resident(mx.array(asked))
            np.testing.assert_array_equal(rows.astype(mx.float32), expected.astype(mx.float32))
    finally:
        disk.close()
        resident.close()
    raw = np.random.default_rng(3).integers(0, 120, (3, 16), dtype=np.uint8)
    for tag, dtype in storage.SAFETENSORS_NUMPY_DTYPES.items():
        by_host = storage.decode_array(raw.view(dtype), tag)
        by_mlx = storage.decode_array(mx.array(raw), tag)
        assert mx.array_equal(by_host.astype(mx.float32), by_mlx.astype(mx.float32)).item(), tag


@pytest.mark.skipif(storage._READ_ROWS is None, reason="needs the built extension")
def test_a_table_cut_short_fails_the_verify_even_when_its_read_ends_late(converted):
    model, _ = load(converted, engram_ssd_offload=True)
    path = converted / "engram" / "model.safetensors"
    whole = path.read_bytes()

    def verify():
        cache = model.language_model.make_cache()
        mx.eval(model.language_model(mx.array([[3, 4, 5, 6, 7]]), cache=cache))
        yield
        yield model.language_model(mx.array([[8, 9, 10]]), cache=cache, n_confirmed=1)

    try:
        _, expected = verify()
        broken = verify()
        next(broken)
        table = model.language_model.layers[3].engram.embed
        os.truncate(path, table._weights.row_offsets(table._weight_key, [0])[1][0])
        late = mx.sort(mx.random.uniform(shape=(1 << 23,), stream=mx.cpu), stream=mx.cpu)
        mx.async_eval(late)
        with pytest.raises(RuntimeError, match="n-gram"):
            next(broken)
        path.write_bytes(whole)
        _, again = verify()
        assert mx.array_equal(again, expected).item()
    finally:
        model.close()


def test_a_drafted_cycle_leaves_another_requests_prefill_alone(converted, monkeypatch):
    monkeypatch.setattr(storage, "_READ_ROWS", None)
    model, _ = load(converted, engram_ssd_offload=True)
    lm = model.language_model
    try:
        running, filling = lm.make_cache(), lm.make_cache()
        mx.eval(lm(mx.array([[3, 4, 5, 6]]), cache=running))
        first, second, third = (mx.array([[i, i + 1, i + 2]]) for i in (7, 10, 13))
        lm.prefetch_engram(first, first[:, :0], cache=filling)
        lm.prefetch_engram(second, first, cache=filling)
        mx.eval(lm(first, cache=filling))
        lm.dspark_expect(running, 7, mx.array([8, 9], mx.uint32))
        lm.prefetch_engram(third, second, cache=filling)
        mx.eval(lm(second, cache=filling))
        assert filling[0].size() == 6
    finally:
        model.close()


def test_prefetch_of_a_wide_verify_block_reads_the_rows_engram_asks_for(
    tmp_path, monkeypatch
):
    disk = table(tmp_path)
    prefetch = EngramPrefetch()
    try:
        ids = np.array([[[i % 5, (i + 1) % 5] for i in range(12)]])
        assert storage.dedupe_tuple_ids(ids)[1] is not None
        assert storage.dedupe_tuple_ids(ids, verify=True)[1] is None
        original = disk._read_rows
        threads = []

        def read(rows):
            threads.append(current_thread().name)
            return original(rows)

        monkeypatch.setattr(disk, "_read_rows", read)
        with prefetch.forward():
            prefetch.submit(disk, ids, verify=True)
            actual = disk(mx.array(ids))
        assert len(threads) == 1 and threads[0].startswith("v41-engram")
        np.testing.assert_array_equal(
            actual.astype(mx.float32), disk(mx.array(ids)).astype(mx.float32)
        )
    finally:
        prefetch.close()
        disk.close()


def test_prefetch_drains_before_unmap(tmp_path, monkeypatch):
    disk = table(tmp_path)
    prefetch = EngramPrefetch()
    entered, release, closing = Event(), Event(), Event()
    original = disk._read_rows

    def read(rows):
        entered.set()
        assert release.wait(5)
        assert disk._weights._mapping is not None
        return original(rows)

    monkeypatch.setattr(disk, "_read_rows", read)
    prefetch.submit(disk, np.array([1]))
    assert entered.wait(5)

    def close():
        closing.set()
        prefetch.close()
        disk.close()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(close)
        try:
            assert closing.wait(5)
            assert not future.done()
        finally:
            release.set()
        future.result(timeout=5)
    assert disk._weights._mapping is None
    assert prefetch._pending is None
    prefetch.close()
    disk.close()


@pytest.mark.parametrize("tokens,admitted", [(16645, True), (33289, False)])
def test_wide_affine_prefetch_keeps_rows_and_enforces_bound(
    tmp_path, monkeypatch, tokens, admitted
):
    # The 1017 converted checkpoint has 24 IDs/token and 160 packed bytes/row.
    path = tmp_path / "affine.safetensors"
    raw_safetensors(
        path,
        {
            "w": (np.arange(16 * 32, dtype=np.uint32).reshape(16, 32), "U32"),
            "s": (np.full((16, 8), 0x3F80, dtype=np.uint16), "BF16"),
            "b": (np.zeros((16, 8), dtype=np.uint16), "BF16"),
        },
    )
    disk = DiskEngramEmbedding(path, "w", "s", bias_key="b", bits=4)
    prefetch = EngramPrefetch()
    ids = np.random.default_rng(tokens).integers(0, 16, (1, tokens, 24), dtype=np.int64)
    unique_ids, _ = storage.dedupe_tuple_ids(ids)
    read = disk._read_rows
    threads = []

    def observe(rows):
        threads.append(current_thread().name)
        return read(rows)

    monkeypatch.setattr(disk, "_read_rows", observe)
    try:
        with prefetch.forward():
            prefetch.submit(disk, ids)
            assert (prefetch._pending is not None) is admitted
            if admitted:
                actual = prefetch._pending[1].result(timeout=10)
                np.testing.assert_array_equal(disk._prefetched[0], unique_ids)
                assert threads == ["v41-engram_0"]
                expected = read(unique_ids)
                for (got, got_dtype), (want, want_dtype) in zip(actual, expected):
                    assert got_dtype == want_dtype
                    np.testing.assert_array_equal(got, want)
            else:
                assert threads == []
        assert prefetch._pending is None and disk._prefetched is None
    finally:
        prefetch.close()
        disk.close()


def test_carry_survives_active_drain_and_activates(tmp_path):
    disk = table(tmp_path)
    active = EngramPrefetch()
    carry = EngramPrefetch()
    current_ids = np.array([[5, 1]])
    next_ids = np.array([[2, 3]])
    expected = np.asarray(disk(mx.array(next_ids)).astype(mx.float32))
    try:
        assert carry.submit_carry(disk, next_ids)
        assert disk._prefetched is None
        with active.forward():
            active.submit(disk, current_ids)
            actual = disk(mx.array(current_ids))
            mx.eval(actual)
        assert active._pending is None
        assert disk._prefetched is None
        assert carry.has_pending()
        assert disk._prefetched is None
        assert carry.activate()
        assert np.array_equal(disk._prefetched[0], next_ids)
        with carry.forward():
            actual = disk(mx.array(next_ids))
            mx.eval(actual)
        np.testing.assert_array_equal(actual.astype(mx.float32), expected)
        assert carry._pending is None and disk._prefetched is None
    finally:
        active.close()
        carry.close()
        disk.close()


def test_activated_carry_is_not_read_again(tmp_path, monkeypatch):
    disk = table(tmp_path)
    carry = EngramPrefetch()
    ids = np.array([[5, 1, 5, 0]])
    calls = []
    original = disk._read_rows

    def read(rows):
        calls.append(1)
        return original(rows)

    monkeypatch.setattr(disk, "_read_rows", read)
    try:
        assert carry.submit_carry(disk, ids)
        assert len(calls) == 1
        carry.activate()
        with carry.forward():
            carry.submit(disk, ids)
            actual = disk(mx.array(ids))
            mx.eval(actual)
        assert len(calls) == 1
        assert carry._pending is None and disk._prefetched is None
    finally:
        carry.close()
        disk.close()


def test_prefetch_forward_error_releases_pending_rows(tmp_path):
    disk = table(tmp_path)
    prefetch = EngramPrefetch()
    try:
        with pytest.raises(ValueError, match="cancelled"), prefetch.forward():
            prefetch.submit(disk, np.array([1, 2]))
            raise ValueError("cancelled")
        assert prefetch._pending is None and disk._prefetched is None
        # Subsequent requests remain usable.
        with prefetch.forward():
            prefetch.submit(disk, np.array([3]))
            mx.eval(disk(mx.array([3])))
    finally:
        prefetch.close()
        disk.close()


@pytest.fixture
def converted(tmp_path):
    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        engram_layer_ids=(1, 3),
        engram_num_embeddings=(72, 204),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    target = tmp_path / "converted"
    convert(source, target)
    return target


def test_converted_modes_match_chunked_prefill_decode_and_cleanup(converted):
    resident, _ = load(converted, engram_ssd_offload=False)
    disk, _ = load(converted, engram_ssd_offload=True)
    try:
        caches = [model.language_model.make_cache() for model in (resident, disk)]
        for ids in ([[3, 4, 5]], [[6, 7]], [[8]], [[9]], [[10]]):
            outputs = [
                model(mx.array(ids), cache=cache)
                for model, cache in zip((resident, disk), caches)
            ]
            mx.eval(outputs)
            np.testing.assert_array_equal(outputs[0], outputs[1])
            assert disk.language_model._engram_prefetch._pending is None
            assert resident.language_model._engram_prefetch._pending is None
            assert all(
                layer.engram.embed._resident is not None
                for layer in resident.language_model.layers
                if "engram" in layer
            )
        from omlx.models.vlm import VLMModelAdapter

        VLMModelAdapter(disk).release_resources()
        for layer in disk.language_model.layers:
            if "engram" in layer:
                assert layer.engram.embed._weights._mapping is None
        assert disk.language_model._engram_prefetch._closed
        assert disk.language_model._engram_next_prefetch._closed
    finally:
        resident.close()
        disk.close()


def test_engram_next_chunk_carry_activates_across_chunks(converted, monkeypatch):
    disk, _ = load(converted, engram_ssd_offload=True)
    language = disk.language_model
    cache = language.make_cache()
    first_embed = language.layers[1].engram.embed
    table_reads = []
    original = first_embed._read_rows

    def read(rows):
        table_reads.append(1)
        return original(rows)

    monkeypatch.setattr(first_embed, "_read_rows", read)
    empty = mx.zeros((1, 0), dtype=mx.int32)
    chunk1 = mx.array([[3, 4, 5]], dtype=mx.int32)
    chunk2 = mx.array([[6, 7]], dtype=mx.int32)
    chunk3 = mx.array([[8, 9]], dtype=mx.int32)
    try:
        # First chunk starts before the loop reaches it.
        language.prefetch_engram(chunk1, empty, cache=cache)
        assert language._engram_prefetch.has_pending()
        assert not language._engram_next_prefetch.has_pending()
        # While chunk 1 runs, gather chunk 2's first table.
        language.prefetch_engram(chunk2, chunk1, cache=cache)
        assert language._engram_prefetch.has_pending()
        assert language._engram_next_prefetch.has_pending()
        out = disk(chunk1, cache=cache)
        mx.eval(out)
        assert len(table_reads) == 2
        assert language._engram_prefetch._pending is None
        assert language._engram_next_prefetch.has_pending()
        # Chunk 2 activates the carry and starts chunk 3 during its GPU work.
        language.prefetch_engram(chunk3, chunk2, cache=cache)
        assert language._engram_prefetch.has_pending()
        assert language._engram_next_prefetch.has_pending()
        out = disk(chunk2, cache=cache)
        mx.eval(out)
        assert len(table_reads) == 3
        assert language._engram_prefetch._pending is None
        assert language._engram_next_prefetch.has_pending()
        # The final chunk activates the last carry even with no next chunk.
        language.prefetch_engram(empty, chunk3, cache=cache)
        assert language._engram_prefetch.has_pending()
        assert not language._engram_next_prefetch.has_pending()
        out = disk(chunk3, cache=cache)
        mx.eval(out)
        assert len(table_reads) == 3
        assert language._engram_prefetch._pending is None
        assert not language._engram_next_prefetch.has_pending()
    finally:
        disk.close()


def test_engram_carry_waits_for_active_chunk_last_table(converted, monkeypatch):
    disk, _ = load(converted, engram_ssd_offload=True)
    language = disk.language_model
    cache = language.make_cache()
    first_embed = language.layers[1].engram.embed
    second_embed = language.layers[3].engram.embed
    events = []
    orig_first = first_embed._read_rows
    orig_second = second_embed._read_rows

    def read_first(rows):
        events.append(("table0", int(rows.size)))
        return orig_first(rows)

    def read_second(rows):
        events.append(("table1", int(rows.size)))
        return orig_second(rows)

    monkeypatch.setattr(first_embed, "_read_rows", read_first)
    monkeypatch.setattr(second_embed, "_read_rows", read_second)
    empty = mx.zeros((1, 0), dtype=mx.int32)
    chunk1 = mx.array([[3, 4, 5]], dtype=mx.int32)
    chunk2 = mx.array([[6, 7]], dtype=mx.int32)
    try:
        language.prefetch_engram(chunk1, empty, cache=cache)
        language.prefetch_engram(chunk2, chunk1, cache=cache)
        assert language._engram_next_prefetch.has_pending()
        assert language._engram_next_prefetch._deferred is not None
        assert language._engram_next_prefetch._pending is None
        out = disk(chunk1, cache=cache)
        mx.eval(out)
        assert language._engram_next_prefetch._deferred is None
        assert language._engram_next_prefetch._pending is not None
        language.prefetch_engram(empty, chunk2, cache=cache)
        out2 = disk(chunk2, cache=cache)
        mx.eval(out2)
        assert [tag for tag, _ in events] == ["table0", "table1", "table0", "table1"]
    finally:
        disk.close()


def test_residency_counts_indexed_tensors_not_linked_shard_bytes(converted):
    estimate = deepseek_v41_residency_estimate(converted)
    spec = json.loads((converted / "config.json").read_text())["omlx_deepseek_v41"]
    expected = (72 + 204) * 32 * 4  # Fixture uses float32 embeddings.
    assert estimate.engram_bytes == expected
    assert estimate.supported
    assert estimate.resident_bytes > expected
    # Files copied from the source contain unrelated tensors too.
    assert (
        sum(
            (converted / t["weight_file"]).stat().st_size
            for t in spec["engram_tables"].values()
        )
        > expected
    )
    # Tiny fixtures cannot save enough RAM to cover the bounded I/O allowance.
    assert not estimate.force_ssd_offload(estimate.resident_bytes - 1)


@pytest.mark.parametrize(
    "ceiling,requested,expected,forced",
    [
        (0, False, False, False),
        (1000, False, False, False),
        (500, False, True, True),
        (300, False, False, False),
        (1000, True, True, False),
    ],
)
def test_memory_decision_and_reload_signature(
    monkeypatch, ceiling, requested, expected, forced
):
    from test_engine_pool import _make_pool

    from omlx.engine_pool import EngineEntry
    from omlx.model_settings import ModelSettings
    from omlx.patches.deepseek_v41.residency import EngramResidencyEstimate

    estimate = EngramResidencyEstimate(True, 1000, 400, 600)
    monkeypatch.setattr(
        "omlx.patches.deepseek_v41.residency.deepseek_v41_residency_estimate",
        lambda _: estimate,
    )
    pool = _make_pool(ceiling=ceiling)
    entry = EngineEntry(
        model_id="v41",
        model_path="/fixture",
        model_type="vlm",
        engine_type="vlm",
        config_model_type="deepseek_v41",
        estimated_size=10,
    )
    pool._entries["v41"] = entry
    settings = ModelSettings(deepseek_v41_engram_ssd_offload=requested)
    enabled, actual_forced, _ = pool._deepseek_v41_engram_offload_status(
        entry, settings
    )
    assert (enabled, actual_forced) == (expected, forced)
    assert pool._entry_runtime_resident_size(entry, settings) == (
        400 if expected else 1000
    )
    effective = pool._effective_deepseek_v41_model_settings(entry, settings)
    assert effective.deepseek_v41_engram_ssd_offload == expected
    assert settings.deepseek_v41_engram_ssd_offload == requested
    if forced:
        assert pool._effective_deepseek_v41_model_settings(
            entry, None
        ).deepseek_v41_engram_ssd_offload
    if ceiling == 1000:
        before = pool._engine_runtime_signature("v41", settings)
        settings.deepseek_v41_engram_ssd_offload = not requested
        assert before != pool._engine_runtime_signature("v41", settings)


def test_status_exports_planned_resident_size_for_unloaded_models(monkeypatch):
    from test_engine_pool import _make_pool

    from omlx.engine_pool import EngineEntry
    from omlx.model_settings import ModelSettings
    from omlx.patches.deepseek_v41.residency import EngramResidencyEstimate

    estimate = EngramResidencyEstimate(True, 1000, 400, 600)
    monkeypatch.setattr(
        "omlx.patches.deepseek_v41.residency.deepseek_v41_residency_estimate",
        lambda _: estimate,
    )

    def v41_entry():
        return EngineEntry(
            model_id="v41",
            model_path="/fixture",
            model_type="vlm",
            engine_type="vlm",
            config_model_type="deepseek_v41",
            estimated_size=1000,
        )

    def status_row(pool, model_id="v41"):
        return next(m for m in pool.get_status()["models"] if m["id"] == model_id)

    # Forced offload: the unloaded row publishes the mmap plan admission
    # would use, not the full footprint.
    pool = _make_pool(ceiling=500)
    pool._entries["v41"] = v41_entry()
    row = status_row(pool)
    assert row["resident_estimated_size"] == 400
    assert row["estimated_size"] == 1000
    assert row["loaded"] is False

    # Requested offload through saved settings publishes the same plan.
    pool = _make_pool(ceiling=1000)
    pool._settings_manager = SimpleNamespace(
        get_settings=lambda _: ModelSettings(deepseek_v41_engram_ssd_offload=True),
        get_exposed_profile_runtime_settings=lambda _: [],
    )
    pool._entries["v41"] = v41_entry()
    assert status_row(pool)["resident_estimated_size"] == 400

    # A loaded entry keeps the runtime size recorded at load time.
    pool = _make_pool(ceiling=500)
    loaded = v41_entry()
    loaded.runtime_estimated_size = 400
    pool._entries["v41"] = loaded
    assert status_row(pool)["resident_estimated_size"] == 400

    # An entry without any offload plan keeps its full estimate.
    pool = _make_pool(ceiling=500)
    pool._entries["plain"] = EngineEntry(
        model_id="plain",
        model_path="/fixture",
        model_type="llm",
        engine_type="batched",
        config_model_type="llama",
        estimated_size=1000,
    )
    assert status_row(pool, "plain")["resident_estimated_size"] == 1000

    # A sizing failure falls back to the full estimate instead of
    # failing the whole status payload.
    pool = _make_pool(ceiling=500)
    pool._entries["v41"] = v41_entry()

    def fail(*args, **kwargs):
        raise RuntimeError("geometry unreadable")

    monkeypatch.setattr(pool, "_entry_runtime_resident_size", fail)
    assert status_row(pool)["resident_estimated_size"] == 1000


def test_setting_roundtrip_excludes_shared_profile(tmp_path):
    from omlx.model_settings import ModelSettingsManager

    manager = ModelSettingsManager(tmp_path)
    settings = manager.get_settings("v41")
    settings.deepseek_v41_engram_ssd_offload = True
    manager.set_settings("v41", settings)
    restored = ModelSettingsManager(tmp_path).get_settings("v41")
    assert restored.deepseek_v41_engram_ssd_offload
    manager.save_profile("v41", "sample", "Sample", None, restored.to_dict())
    profile = manager.list_profiles("v41")[0]
    assert "deepseek_v41_engram_ssd_offload" not in profile["settings"]


def test_loader_failure_closes_all_tables(converted, monkeypatch):
    tables = []
    original = DiskEngramEmbedding.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        tables.append(self)

    def fail(*args, **kwargs):
        raise ValueError("tokenizer failure")

    monkeypatch.setattr(DiskEngramEmbedding, "__init__", init)
    monkeypatch.setattr(
        "omlx.patches.deepseek_v41.loading.PreTrainedTokenizerFast.from_pretrained",
        fail,
    )
    with pytest.raises(ValueError, match="tokenizer failure"):
        load(converted, engram_ssd_offload=True)
    assert len(tables) == 2
    assert all(t._closed and t._weights._mapping is None for t in tables)


def test_model_close_unmaps_even_after_prefetch_failure(converted, monkeypatch):
    model, _ = load(converted, engram_ssd_offload=True)
    prefetch = model.language_model._engram_prefetch
    embed = model.language_model.layers[1].engram.embed
    entered = Event()

    def fail(rows):
        entered.set()
        raise OSError("read failed")

    monkeypatch.setattr(embed, "_read_rows", fail)
    prefetch.submit(embed, np.array([1]))
    assert entered.wait(5)
    with pytest.raises(OSError, match="read failed"):
        model.close()
    for layer in model.language_model.layers:
        if "engram" in layer:
            assert layer.engram.embed._weights._mapping is None
    model.close()


@pytest.mark.parametrize(
    "failures", [("offload",), ("table0",), ("prefetch", "table0")]
)
def test_model_close_releases_all_resources_after_cleanup_error(
    converted, monkeypatch, failures
):
    model, _ = load(converted, engram_ssd_offload=True)
    prefetch = model.language_model._engram_prefetch
    tables = [
        layer.engram.embed for layer in model.language_model.layers if "engram" in layer
    ]
    original_prefetch_close = prefetch.close
    original_table_closes = [table.close for table in tables]
    errors = {name: OSError(f"{name} cleanup failed") for name in failures}
    closed = []

    def tracked_close(name, close):
        def wrapped():
            closed.append(name)
            close()
            if name in errors:
                raise errors[name]

        return wrapped

    monkeypatch.setattr(
        model,
        "_moe_offload_plan",
        SimpleNamespace(close=tracked_close("offload", lambda: None)),
        raising=False,
    )
    monkeypatch.setattr(
        prefetch, "close", tracked_close("prefetch", original_prefetch_close)
    )
    for i, (table, close) in enumerate(zip(tables, original_table_closes)):
        monkeypatch.setattr(table, "close", tracked_close(f"table{i}", close))

    try:
        # Start the real worker and retain a completed pending read to drain.
        prefetch.submit(tables[0], np.array([1]))
        prefetch._pending[1].result(timeout=5)
        with pytest.raises(OSError) as raised:
            model.close()
        assert raised.value is errors[failures[0]]
        assert closed == ["offload", "prefetch", "table0", "table1"]
        assert prefetch._closed and prefetch._pending is None
        assert all(not thread.is_alive() for thread in prefetch._executor._threads)
        for table in tables:
            assert table._closed and table._prefetched is None
            assert table._weights._mapping is None
            assert table._weights._file.closed

        # A repeated close still visits every resource, even after an error.
        errors.clear()
        closed.clear()
        model.close()
        assert closed == ["offload", "prefetch", "table0", "table1"]
    finally:
        original_prefetch_close()
        for close in original_table_closes:
            close()


@pytest.mark.parametrize("offload", [False, True])
def test_original_checkpoint_load_matches_export_without_writing(
    converted, offload, monkeypatch
):
    source = converted.parent / "source"
    before = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in source.rglob("*")
        if p.is_file()
    }
    exported, _ = load(converted, engram_ssd_offload=offload)

    def no_export(*args, **kwargs):
        raise AssertionError("Direct loading must not export tensors")

    monkeypatch.setattr(mx, "save_safetensors", no_export)
    original, _ = load(source, engram_ssd_offload=offload)
    try:
        caches = [m.language_model.make_cache() for m in (exported, original)]
        for ids in ([[3, 4, 5]], [[6]], [[7]]):
            actual = [
                m(mx.array(ids), cache=c) for m, c in zip((exported, original), caches)
            ]
            mx.eval(actual)
            np.testing.assert_array_equal(*actual)
        assert deepseek_v41_residency_estimate(
            source
        ) == deepseek_v41_residency_estimate(converted)
        after = {
            str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in source.rglob("*")
            if p.is_file()
        }
        assert before == after
    finally:
        exported.close()
        original.close()


@pytest.mark.parametrize("bits", [4, 8])
def test_direct_quantized_experts_and_dense_projection_match_export(converted, bits):
    source = converted.parent / "source"
    filename = source / "model.safetensors"
    data = mx.load(str(filename))
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    packed = {}
    for key in list(data):
        if not (
            (key.startswith("layers.0.ffn.experts.") and key.endswith(".w1.weight"))
            or key == "layers.0.attn.wo_a.weight"
        ):
            continue
        shape = data.pop(key).shape
        width = shape[1] // 2 if bits == 4 and ".experts." in key else shape[1]
        fp4 = width != shape[1]
        raw = np.full((shape[0], width), 0x22, dtype=np.int8 if fp4 else np.uint8)
        scale = np.full(
            (shape[0] if fp4 else (shape[0] + 31) // 32, shape[1] // 32),
            124,
            dtype=np.uint8,
        )
        scale_key = key.removesuffix(".weight") + ".scale"
        packed[key] = (raw, "I8" if fp4 else "F8_E4M3")
        packed[scale_key] = (scale, "F8_E8M0")
        index["weight_map"][key] = "quant.safetensors"
        index["weight_map"][scale_key] = "quant.safetensors"
    mx.eval(data)
    mx.save_safetensors(str(filename), data)
    raw_safetensors(source / "quant.safetensors", packed)
    index_path.write_text(json.dumps(index))
    target = converted.parent / f"quantized-{bits}"
    convert(source, target)
    direct, _ = load(source, engram_ssd_offload=True)
    exported, _ = load(target, engram_ssd_offload=True)
    try:
        assert direct.language_model.layers[0].ffn.experts.w1.bits == bits
        assert deepseek_v41_residency_estimate(
            source
        ) == deepseek_v41_residency_estimate(target)
        outputs = [m(mx.array([[3, 4, 5]])) for m in (direct, exported)]
        mx.eval(outputs)
        assert bool(mx.all(mx.isfinite(outputs[0])).item())
        np.testing.assert_array_equal(*outputs)
    finally:
        direct.close()
        exported.close()


@pytest.mark.parametrize("nax", [True, False])
def test_wo_a_loads_packed_only_with_nax(tmp_path, monkeypatch, nax):
    source, _ = write_checkpoint(tmp_path, vision=False)
    path = source / "model.safetensors"
    weights = mx.load(str(path))
    for key, value in weights.items():
        if key.endswith(".attn.wo_a.weight"):
            weights[key] = mx.ones(value.shape, mx.bfloat16)
    mx.save_safetensors(str(path), weights)
    monkeypatch.setattr(loading, "is_nax_available", lambda: nax)
    model, _ = load(source)
    try:
        layers = model.language_model.layers
        assert [hasattr(layer.attn.wo_a, "mode") for layer in layers] == [nax] * 5
        OQImatrixCollector().install(model)
        logits = model(mx.array([[3, 4]]), cache=model.language_model.make_cache())
        assert mx.isfinite(logits).all().item()
    finally:
        model.close()


def test_source_iterator_releases_mappings_before_yield(converted, monkeypatch):
    from omlx.patches.deepseek_v41 import convert as converter

    source = converted.parent / "source"
    config = json.loads((source / "config.json").read_text())
    mapping = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    readers = []
    original = converter.TensorFile

    def open_reader(path):
        reader = original(path)
        readers.append(reader)
        return reader

    monkeypatch.setattr(converter, "TensorFile", open_reader)
    stream = converter.iter_source_weights(source, config, mapping)
    try:
        for values, _ in stream:
            assert readers and all(reader._mapping is None for reader in readers)
            mx.eval(values)
    finally:
        stream.close()


def test_residency_tracks_stored_head_precision(converted):
    before = deepseek_v41_residency_estimate(converted)
    mapping = json.loads((converted / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    name = "language_model.head.weight"
    filename = converted / mapping[name]
    weights = mx.load(str(filename))
    assert weights[name].dtype == mx.float32
    weights[name] = weights[name].astype(mx.bfloat16)
    mx.eval(weights)
    mx.save_safetensors(str(filename), weights)
    after = deepseek_v41_residency_estimate(converted)
    assert before.resident_bytes > after.resident_bytes
    assert before.mmap_bytes > after.mmap_bytes
    assert before.engram_bytes == after.engram_bytes


@pytest.mark.parametrize("short_read", [False, True])
def test_resident_reads_are_bounded_and_preserve_bytes(
    tmp_path, monkeypatch, short_read
):
    disk = table(tmp_path)
    reader = disk._weights
    expected, dtype = reader.read("w", np.arange(16))
    original = streaming.os.preadv
    requests = []

    def preadv(fd, buffers, offset):
        requests.append(len(buffers[0]))
        return original(fd, [buffers[0][:7]] if short_read else buffers, offset)

    monkeypatch.setattr(streaming.os, "preadv", preadv)
    try:
        actual, actual_dtype = reader.read("w")
        assert actual_dtype == dtype
        np.testing.assert_array_equal(actual, expected)
        assert max(requests) <= actual.nbytes + 2 * storage.PAGE_SIZE
        assert actual.flags.owndata
    finally:
        disk.close()


@pytest.mark.parametrize("failed_key", ["w", "s"])
def test_resident_read_rejects_unexpected_eof(tmp_path, monkeypatch, failed_key):
    disk = table(tmp_path)
    reader = disk._weights
    original = storage.read_uncached
    fail_at = reader._start + reader.header[failed_key]["data_offsets"][0]

    def read_uncached(fd, offset, target):
        end = 1 << 40 if offset >= fail_at else 0
        original(fd, offset + end, target)

    monkeypatch.setattr(storage, "read_uncached", read_uncached)
    toggles = []
    original_fcntl = storage.fcntl.fcntl

    def tracked_fcntl(fd, command, value):
        toggles.append(value)
        return original_fcntl(fd, command, value)

    monkeypatch.setattr(storage.fcntl, "fcntl", tracked_fcntl)
    try:
        with pytest.raises(OSError, match="short read"):
            disk.make_resident()
        assert disk._resident is None
        if hasattr(storage.fcntl, "F_NOCACHE"):
            assert toggles and toggles == [1, 0] * (len(toggles) // 2)
    finally:
        disk.close()


def test_empty_resident_tensor(tmp_path):
    path = tmp_path / "empty.safetensors"
    raw_safetensors(path, {"w": (np.empty((0, 32), np.uint8), "U8")})
    reader = storage.TensorFile(path)
    try:
        result, dtype = reader.read("w")
        assert result.shape == (0, 32) and dtype == "U8"
    finally:
        reader.close()


@pytest.mark.parametrize("fail", [False, True])
def test_resident_load_restores_wired_limit(converted, monkeypatch, fail):
    def fail_tokenizer(*args, **kwargs):
        raise ValueError("tokenizer failure")

    if fail:
        monkeypatch.setattr(
            loading.PreTrainedTokenizerFast, "from_pretrained", fail_tokenizer
        )
    previous = mx.set_wired_limit(0)
    model = None
    try:
        if fail:
            with pytest.raises(ValueError, match="tokenizer failure"):
                load(converted, engram_ssd_offload=False)
        else:
            model, _ = load(converted, engram_ssd_offload=False)
        assert mx.set_wired_limit(0) == 0
    finally:
        if model is not None:
            model.close()
        mx.synchronize()
        mx.set_wired_limit(previous)


def test_resident_storage_counts_packed_bytes_and_releases_on_close(tmp_path):
    import gc

    path = tmp_path / "packed.safetensors"
    weight = np.arange(8192 * 32, dtype=np.uint32).reshape(8192, 32)
    scale = np.full((8192, 8), 0x3F80, dtype=np.uint16)
    raw_safetensors(path, {"w": (weight, "U32"), "s": (scale, "BF16")})
    disk = DiskEngramEmbedding(path, "w", "s")
    mx.synchronize()
    gc.collect()
    before = mx.get_active_memory()
    try:
        disk.make_resident()
        assert mx.get_active_memory() >= before + weight.nbytes + scale.nbytes
        assert not disk._resident["w"][0].flags.owndata
        np.testing.assert_array_equal(disk._resident["w"][0], weight)
        np.testing.assert_array_equal(disk._resident["s"][0], scale)
        assert disk._resident["s"][1] == "BF16"
        assert disk._weights._mapping is None
    finally:
        disk.close()
    mx.synchronize()
    gc.collect()
    assert mx.get_active_memory() <= before


def test_resident_engram_follows_backbone_load(converted, monkeypatch):
    events = []
    original_weights = loading.Model.load_weights
    original_resident = DiskEngramEmbedding.make_resident

    def weights(self, *args, **kwargs):
        result = original_weights(self, *args, **kwargs)
        events.append("weights")
        return result

    def resident(self):
        events.append("resident")
        return original_resident(self)

    monkeypatch.setattr(loading.Model, "load_weights", weights)
    monkeypatch.setattr(DiskEngramEmbedding, "make_resident", resident)
    model, _ = load(converted, engram_ssd_offload=False)
    try:
        assert "weights" in events and "resident" in events
        first_resident = events.index("resident")
        assert all(event == "weights" for event in events[:first_resident])
        assert all(event == "resident" for event in events[first_resident:])
        logits = model.language_model(mx.array([[3, 4, 5]]))
        assert mx.all(mx.isfinite(logits)).item()
    finally:
        model.close()


def test_shard_reader_preserves_packed_bytes_after_close(tmp_path, monkeypatch):
    path = tmp_path / "packed.safetensors"
    expected = {
        "weight": mx.arange(128, dtype=mx.uint32).reshape(4, 32),
        "scales": mx.array([[0.5, 1.0], [2.0, 4.0]], dtype=mx.bfloat16),
    }
    mx.save_safetensors(str(path), expected)
    original = mx.load
    readers = []

    def tracked_load(reader):
        readers.append(reader)
        assert not reader.closed
        return original(reader)

    monkeypatch.setattr(loading.mx, "load", tracked_load)
    actual = loading._load_shard(path)
    assert len(readers) == 1 and readers[0].closed
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype
        assert actual[name].shape == value.shape
        assert mx.array_equal(actual[name], value).item()


def test_shard_load_stays_out_of_the_file_cache(tmp_path):
    path = tmp_path / "shard.safetensors"
    values = {name: mx.arange(1 << 20) for name in ("a", "b")}
    mx.save_safetensors(str(path), values)
    with path.open("rb+") as file:
        os.fsync(file.fileno())
        streaming._drop_cached(file.fileno())

    loaded = loading._load_shard(path)

    pages = np.memmap(path, np.uint8, "r")
    cached = np.zeros(-(-len(pages) // storage.PAGE_SIZE), np.uint8)
    assert not storage._MINCORE(pages.ctypes.data, len(pages), cached.ctypes.data)
    assert not (cached & 1).any()
    assert all(mx.array_equal(loaded[k], v).item() for k, v in values.items())


def test_shard_reader_closes_on_invalid_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "invalid.safetensors"
    path.write_bytes(b"not a checkpoint")
    original = mx.load
    readers = []

    def tracked_load(reader):
        readers.append(reader)
        return original(reader)

    monkeypatch.setattr(loading.mx, "load", tracked_load)
    with pytest.raises((ValueError, RuntimeError)):
        loading._load_shard(path)
    assert len(readers) == 1 and readers[0].closed


def page_table(tmp_path):
    path = tmp_path / "pages.safetensors"
    raw = np.arange(4096 * 64, dtype=np.uint8).reshape(4096, 64)
    raw_safetensors(path, {"w": (raw, "U8")})
    return storage.TensorFile(path), raw


def test_parallel_pages_preserve_order_short_reads_and_warm_hits(tmp_path, monkeypatch):
    reader, raw = page_table(tmp_path)
    original = storage.os.pread
    calls = []

    def short_read(fd, count, offset):
        calls.append((count, offset))
        return original(fd, min(count, 4096), offset)

    monkeypatch.setattr(storage.os, "pread", short_read)
    ids = np.tile(np.array([4095, 0, 255, 256, 1023, 256]), 80)
    try:
        actual, dtype = reader.read("w", ids)
        assert dtype == "U8" and calls
        np.testing.assert_array_equal(actual, raw[ids])
        count = len(calls)
        repeated, _ = reader.read("w", ids)
        assert len(calls) == count
        np.testing.assert_array_equal(repeated, actual)
    finally:
        reader.close()
    # A returned row copy cannot retain or depend on the closed file mapping.
    np.testing.assert_array_equal(actual, raw[ids])
    assert reader._seen_pages is None


def test_decode_lookup_advises_every_page_before_copying(tmp_path, monkeypatch):
    path = tmp_path / "affine.safetensors"
    weights = np.arange(4096 * 16, dtype=np.uint32).reshape(4096, 16)
    tensors = {"w": (weights, "U32")}
    tensors |= {k: (np.ones((4096, 4), dtype=np.float16), "F16") for k in "sb"}
    raw_safetensors(path, tensors)
    events, reads = [], []
    advise, read = storage.TensorFile.advise_rows, storage.TensorFile.read

    def advised(self, key, rows):
        events.append(("advise", key))
        return advise(self, key, rows)

    def copied(self, key, *args, **kwargs):
        events.append(("read", key))
        return read(self, key, *args, **kwargs)

    monkeypatch.setattr(storage.TensorFile, "advise_rows", advised)
    monkeypatch.setattr(storage.TensorFile, "read", copied)
    monkeypatch.setattr(storage.os, "pread", lambda *args: reads.append(args))
    embed = storage.DiskEngramEmbedding(
        path, "w", "s", bias_key="b", bits=4, group_size=32
    )
    try:
        # A full decode or verify batch, spread over many pages.
        ids = np.arange(0, 3840, 10).reshape(16, 24)
        data = embed._read_rows(ids)
        np.testing.assert_array_equal(data[0][0], weights[ids.reshape(-1)])
        # The I/O pool reads one tensor at a time; advice starts all of them.
        assert not reads
        assert [kind for kind, _ in events] == ["advise"] * 3 + ["read"] * 3
    finally:
        embed.close()


def codable_table(tmp_path):
    rng = np.random.default_rng(5)
    kind = rng.integers(1000, size=(8192, 8), dtype=np.uint16)
    kind[rng.random(kind.shape) > 0.01] %= 150
    weights = rng.integers(1 << 30, size=(8192, 32), dtype=np.uint32)
    stored = [weights, 0x3C00 + kind, 0xBC00 + kind // 3]
    tensors = dict(zip("wsb", zip(stored, ("U32", "BF16", "BF16"))))
    raw_safetensors(tmp_path / "scales.safetensors", tensors)
    path = tmp_path / "scales.safetensors"
    return DiskEngramEmbedding(path, "w", "s", bias_key="b", bits=4), stored


def test_coded_scales_leave_one_read_for_a_cold_row(tmp_path, monkeypatch):
    embed, stored = codable_table(tmp_path)
    first_scale = embed._scales._start + stored[0].nbytes
    pread, offsets = storage.os.pread, []

    def counted(fd, count, offset):
        offsets.append(offset)
        return pread(fd, count, offset)

    def check(rows):
        for (part, _), whole in zip(embed._read_rows(rows), stored, strict=True):
            np.testing.assert_array_equal(part, whole[rows])

    no_room = SimpleNamespace(code_bytes=lambda: 1, code_scales=None)
    no_room.drop_codes = lambda: 0
    layers = [nn.Module() for _ in range(4)]
    for layer, table in zip(layers[1:], (nn.Embedding(1, 1), embed, no_room)):
        layer.engram = nn.Module()
        layer.engram.embed = table
    model = loading.Model.__new__(loading.Model)
    nn.Module.__init__(model)
    model.language_model = SimpleNamespace(pipeline_layers=layers)
    monkeypatch.setattr(storage, "CODE_ROWS", 500)
    try:
        model.code_engram_scales(0)
        assert embed._codes is None
        model.code_engram_scales(8192 * 8)
        for thread in live_threads():
            if thread.name == "v41-engram-codes":
                thread.join()
        rare = (embed._codes == 0).any(axis=1)
        assert 0 < rare.sum() < 1024
        monkeypatch.setattr(storage.os, "pread", counted)
        check(np.flatnonzero(~rare))
        assert offsets and max(offsets) < first_scale
        check(np.arange(8192))
        for rows in (np.flatnonzero(rare)[:3], np.flatnonzero(~rare)[:3]):
            expected = storage.decode_rows(
                embed._read_rows(rows), rows.shape, 4, 32, True
            )
            embed.start(rows)
            assert mx.array_equal(embed(mx.array(rows)), expected).item()
        assert model.drop_engram_codes() == 8192 * 8
        check(np.arange(8192))
    finally:
        embed.close()


@pytest.mark.parametrize("end", ["drop_codes", "close"])
def test_rows_read_while_scales_are_coded_match_and_ending_does_not_wait(
    tmp_path, monkeypatch, end
):
    embed, stored = codable_table(tmp_path)
    pread = storage.os.pread
    half, more = Event(), Event()
    blocks = []

    def paused(fd, count, offset):
        if count == 500 * 16:
            blocks.append(offset)
            if len(blocks) > 16:
                half.set()
                assert more.wait(5)
        return pread(fd, count, offset)

    monkeypatch.setattr(storage, "CODE_ROWS", 500)
    monkeypatch.setattr(storage, "CODE_WORKERS", 1)
    monkeypatch.setattr(storage.os, "pread", paused)
    rows = np.arange(8192)
    try:
        embed.code_scales()
        (coding,) = (t for t in live_threads() if t.name == "v41-engram-codes")
        assert half.wait(5)
        assert 0 < (embed._codes != 0).any(axis=1).sum() < 8192
        for (part, _), whole in zip(embed._read_rows(rows), stored, strict=True):
            np.testing.assert_array_equal(part, whole)
        codes = weakref.ref(embed._codes)
        getattr(embed, end)()
        assert coding.is_alive() and codes() is None
        more.set()
        coding.join(5)
        assert not coding.is_alive() and len(blocks) == 18
    finally:
        more.set()
        embed.close()


def test_cached_scales_leave_one_read_for_a_cold_row(tmp_path, monkeypatch):
    path = tmp_path / "scales.safetensors"
    raw = np.arange(8192 * 64, dtype=np.uint8).reshape(8192, 64) % 120
    scales = np.arange(8192 * 2, dtype=np.uint8).reshape(8192, 2) % 100 + 60
    raw_safetensors(path, {"a_weight": (raw, "F8_E4M3"), "b_scale": (scales, "F8_E8M0")})
    embed = DiskEngramEmbedding(path, "a_weight", "b_scale")
    first_scale = embed._scales._start + raw.nbytes
    original, offsets = storage.os.pread, []

    def counted(fd, count, offset):
        offsets.append(offset)
        return original(fd, count, offset)

    monkeypatch.setattr(storage.os, "pread", counted)
    try:
        enough = storage.SCALE_CACHE_SHARE * scales.nbytes
        assert storage.cache_scales([embed], enough - 1) is None
        storage.cache_scales([embed], enough).join()
        rows = np.arange(0, 8192, 8)
        (weight, _), (scale, _) = embed._read_rows(rows)
        np.testing.assert_array_equal(weight, raw[rows])
        np.testing.assert_array_equal(scale, scales[rows])
        assert offsets and max(offsets) < first_scale
    finally:
        embed.close()


def test_wide_mixed_reads_only_read_rows_on_new_pages(tmp_path, monkeypatch):
    path = tmp_path / "mixed.safetensors"
    row_bytes = 519
    raw = np.random.default_rng(19).integers(0, 256, (4096, row_bytes), dtype=np.uint8)
    raw_safetensors(path, {"w": (raw, "U8")})
    reader = storage.TensorFile(path)
    original = storage.os.pread
    calls = []

    def counted(fd, count, offset):
        calls.append((offset, offset + count))
        return original(fd, count, offset)

    try:
        reader.read("w", np.arange(24))
        # This row starts on the warm first page and ends on a new page.
        crossing = (storage.PAGE_SIZE - reader._start) // row_bytes
        offset = reader._start + crossing * row_bytes
        assert offset < storage.PAGE_SIZE < offset + row_bytes
        monkeypatch.setattr(storage.os, "pread", counted)
        rows = np.tile([0, crossing, 2, 15], 5000).reshape(4, -1)
        actual, _ = reader.read("w", rows)
        np.testing.assert_array_equal(actual, raw[rows])
        assert calls == [(offset, offset + row_bytes)]
        # Narrow reads, such as decode, copy every row from the mapping.
        calls.clear()
        narrow = np.array([2, 3000, 15])
        actual, _ = reader.read("w", narrow)
        np.testing.assert_array_equal(actual, raw[narrow])
        assert not calls
    finally:
        reader.close()


def test_evicted_warm_pages_keep_only_that_tensor_on_reads(tmp_path, monkeypatch):
    path = tmp_path / "evicted.safetensors"
    weights = np.arange(8192 * 64, dtype=np.uint8).reshape(8192, 64)
    scales = np.arange(8192, dtype=np.float16).reshape(8192, 1)
    raw_safetensors(path, {"w": (weights, "U8"), "s": (scales, "F16")})
    reader = storage.TensorFile(path)
    rows = np.tile([0, 255, 256, 4095], 4096)
    address = np.frombuffer(reader._mapping, dtype=np.uint8, count=1).ctypes.data
    first_scale_page = (reader._start + weights.nbytes) // storage.PAGE_SIZE
    scale_page = address + first_scale_page * storage.PAGE_SIZE
    original = storage.os.pread
    calls = []
    clock = [100.0]
    weights_cached = [False]

    def counted(fd, count, offset):
        calls.append(offset)
        return original(fd, count, offset)

    def mincore(page, length, state):
        state._obj.value = int(weights_cached[0] or page >= scale_page)
        return 0

    monkeypatch.setattr(storage.os, "pread", counted)
    monkeypatch.setattr(storage, "_MINCORE", mincore)
    monkeypatch.setattr(storage.time, "monotonic", lambda: clock[0])
    try:
        for key, raw in (("w", weights), ("s", scales)):
            np.testing.assert_array_equal(reader.read(key, rows)[0], raw[rows])
        calls.clear()
        np.testing.assert_array_equal(reader.read("w", rows)[0], weights[rows])
        assert calls
        calls.clear()
        np.testing.assert_array_equal(reader.read("s", rows)[0], scales[rows])
        assert not calls
        # The weight fallback holds without a new probe until it expires.
        weights_cached[0] = True
        reader.read("w", rows)
        assert calls
        calls.clear()
        clock[0] += storage.ROW_READ_RETRY_SECONDS
        np.testing.assert_array_equal(reader.read("w", rows)[0], weights[rows])
        assert not calls
    finally:
        reader.close()


def test_page_read_failure_drains_workers_before_close(tmp_path, monkeypatch):
    reader, _ = page_table(tmp_path)
    original = storage.os.pread
    entered, release, closing = Event(), Event(), Event()
    monkeypatch.setattr(storage, "PAGE_IO_WORKERS", 2)

    def blocked_read(fd, count, offset):
        if offset == reader._start:
            raise OSError("page read failed")
        entered.set()
        assert release.wait(5)
        assert not reader._file.closed
        return original(fd, count, offset)

    def close():
        closing.set()
        reader.close()

    monkeypatch.setattr(storage.os, "pread", blocked_read)
    with ThreadPoolExecutor(max_workers=2) as executor:
        reading = executor.submit(reader.read, "w", np.arange(4096))
        try:
            assert entered.wait(5)
            closed = executor.submit(close)
            assert closing.wait(5)
            with pytest.raises(TimeoutError):
                closed.result(timeout=0.1)
        finally:
            release.set()
        with pytest.raises(OSError, match="page read failed"):
            reading.result(timeout=5)
        closed.result(timeout=5)
    assert reader._file.closed and reader._mapping is None


def test_slow_warm_gather_rearms_page_prefetch(tmp_path, monkeypatch):
    reader, _ = page_table(tmp_path)
    ids = np.arange(512)
    try:
        reader.read("w", ids)
        assert reader._seen_pages is not None
        ticks = iter([0.0, 1.0])
        monkeypatch.setattr(storage.time, "perf_counter", lambda: next(ticks))
        monkeypatch.setattr(storage.time, "monotonic", lambda: 100.0)
        reader.read("w", ids)
        assert reader._seen_pages is None
        reader.read("w", ids)
        assert reader._seen_pages is not None
    finally:
        reader.close()
