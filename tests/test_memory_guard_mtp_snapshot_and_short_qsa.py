# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 short-chunk gathered pricing and MTP snapshot byte cap/reclaim."""

import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import mlx.core as mx
import pytest

from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.memory_monitor import MemoryMonitor, make_prefill_memory_profile


def _qwen4_monitor(*, kv_dtype_size: float) -> MemoryMonitor:
    monitor = MemoryMonitor(max_kv_cache_memory=1024**3)
    cfg = SimpleNamespace(
        model_type="qwen4_exp",
        num_hidden_layers=40,
        layer_types=["linear_attention"] * 30 + ["qwen_sparse_attention"] * 10,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    profile = make_prefill_memory_profile(
        cfg,
        compute_dtype_size=2.0,
        kv_dtype_size=kv_dtype_size,
    )
    monitor.set_model_info(
        num_layers=40,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=kv_dtype_size,
        compute_dtype_size=2.0,
        num_attention_heads=16,
        prefill_memory_profile=profile,
    )
    return monitor


def test_qwen4_short_chunk_gathered_pricing_matches_quantized_and_bf16_routes():
    quant_mon = _qwen4_monitor(kv_dtype_size=0.5625)
    bf16_mon = _qwen4_monitor(kv_dtype_size=2.0)

    assert quant_mon.qwen4_gathered_prefill_route(1, 100_000) is True
    assert quant_mon.qwen4_gathered_prefill_route(7, 1_000_000) is True
    assert quant_mon.qwen4_gathered_prefill_route(15, 1_000_000) is True
    assert quant_mon.qwen4_gathered_prefill_route(7, 512) is False

    assert bf16_mon.qwen4_gathered_prefill_route(1, 100_000) is True
    assert bf16_mon.qwen4_gathered_prefill_route(7, 1_000_000) is False
    assert bf16_mon.qwen4_gathered_prefill_route(16, 1_000_000) is True

    gathered_bytes = quant_mon.estimate_chunk_transient_bytes(
        7, 1_040_700, gathered_core=True
    )
    dense_bytes = quant_mon.estimate_chunk_transient_bytes(
        7, 1_040_700, gathered_core=False
    )
    assert gathered_bytes < dense_bytes


def test_mtp_prefix_snapshot_byte_cap_and_clear():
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
        is_shared_tail=lambda _h: False,
    )
    cache._prefix_index = {}
    cache._mtp_prefix_snapshots = OrderedDict()
    cache._mtp_prefix_snapshot_nbytes = {}
    cache._mtp_prefix_snapshot_lock = threading.RLock()
    cache._mtp_prefix_snapshot_max_bytes = 2500

    entries = []
    for idx in range(3):
        tokens = [idx + 1, 10, 20, 30]
        tip = cache._mtp_prefix_chain_tip(tokens, 4)
        hash_map.blocks[tip] = object()
        snap = SimpleNamespace(
            mtp_cache=[SimpleNamespace(keys=mx.zeros((1, 250), dtype=mx.float32))],
            pending_hidden=mx.zeros((1, 50), dtype=mx.float32),
        )
        assert cache.store_mtp_prefix_snapshot(tokens, 4, snap)
        entries.append((tokens, snap))

    assert cache.restore_mtp_prefix_snapshot(entries[0][0], 4) is None
    assert cache.restore_mtp_prefix_snapshot(entries[1][0], 4) is entries[1][1]
    assert cache.restore_mtp_prefix_snapshot(entries[2][0], 4) is entries[2][1]

    count, freed = cache.clear_mtp_prefix_snapshots()
    assert (count, freed) == (2, 2400)
    assert cache.clear_mtp_prefix_snapshots() == (0, 0)
    assert cache.restore_mtp_prefix_snapshot(entries[2][0], 4) is None

    # A snapshot that replaces an earlier boundary must also drop the old byte entry.
    longer = [9, 10, 20, 30, 40, 50, 60, 70]
    for boundary in (4, 8):
        hash_map.blocks[cache._mtp_prefix_chain_tip(longer, boundary)] = object()
    snap_4 = SimpleNamespace(
        mtp_cache=[SimpleNamespace(keys=mx.zeros((1, 250), dtype=mx.float32))],
        pending_hidden=mx.zeros((1, 50), dtype=mx.float32),
    )
    snap_8 = SimpleNamespace(
        mtp_cache=[SimpleNamespace(keys=mx.zeros((1, 250), dtype=mx.float32))],
        pending_hidden=mx.zeros((1, 50), dtype=mx.float32),
    )
    assert cache.store_mtp_prefix_snapshot(longer, 4, snap_4)
    assert cache.store_mtp_prefix_snapshot(longer, 8, snap_8, replaces=4)
    assert cache.restore_mtp_prefix_snapshot(longer, 4) is None
    assert cache.restore_mtp_prefix_snapshot(longer, 8) is snap_8
    assert cache.clear_mtp_prefix_snapshots() == (1, 1200)


@pytest.mark.asyncio
async def test_prefill_eviction_drops_mtp_snapshots_before_unloading_models(monkeypatch):
    pool = EnginePool()
    prefix_cache = MagicMock()
    prefix_cache.clear_mtp_prefix_snapshots.return_value = (1, 2 * 1024**3)
    scheduler = SimpleNamespace(block_aware_cache=prefix_cache)
    engine = SimpleNamespace(scheduler=scheduler)
    pool._entries["m1"] = EngineEntry(
        model_id="m1",
        engine=engine,
        model_path="/tmp/m1",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=14 * 1024**3,
        actual_size=14 * 1024**3,
    )
    pool._current_model_memory = 14 * 1024**3

    import omlx.engine_pool as ep

    readings = iter([int(17.7 * 1024**3), int(15.7 * 1024**3)])
    monkeypatch.setattr(ep.mx, "get_active_memory", lambda: int(14.8 * 1024**3))
    monkeypatch.setattr(ep.mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(ep, "_settled_phys_footprint", lambda: next(readings))
    reclaim_mock = AsyncMock(return_value=2 * 1024**3)
    monkeypatch.setattr(pool, "_reclaim_pooled_buffers_for_prefill", reclaim_mock)
    unload_mock = AsyncMock()
    monkeypatch.setattr(pool, "_unload_engine", unload_mock)

    req = SimpleNamespace(
        request_id="req-1m-follow",
        target_cap_bytes=int(28.2 * 1024**3),
        predicted_transient_bytes=int(10.7 * 1024**3),
        reason="prefill_preflight",
    )
    ok = await pool._evict_idle_lru_for_prefill("m1", req)
    assert ok is True
    prefix_cache.clear_mtp_prefix_snapshots.assert_called_once()
    reclaim_mock.assert_awaited_once_with("m1", "req-1m-follow")
    unload_mock.assert_not_awaited()
