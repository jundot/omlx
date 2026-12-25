# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the shared SlotCache (omlx/patches/moe_slot_cache.py).

Covers decayed-frequency LFU eviction (+1 per route, x0.7 every 4 calls,
LRU tie-breaking), same-call hit protection, slow-read overlap + GPU
keepalive, error recovery, and optional zero-copy Staging parity.
"""

from __future__ import annotations

import gc
import json
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches import moe_expert_offload as meo
from omlx.patches import moe_slot_cache as msc
from omlx.patches.deepseek_v4.switch_layers import SwitchGLU
from omlx.patches.moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    _configure_staging,
    _shutdown_io_pool,
)
from omlx.patches.moe_slot_cache import SlotCache

E, D, INTER, GROUP = 32, 64, 32, 32
PREFIX = "layers.0.mlp.switch_mlp"
PROJS = ("gate_proj", "up_proj", "down_proj")


def _make_glu(seed: int = 0, e: int = E, d: int = D, inter: int = INTER):
    mx.random.seed(seed)
    glu = SwitchGLU(d, inter, e)
    for lin in glu.values():
        if isinstance(lin, nn.Module) and "weight" in lin:
            lin.weight = lin.weight.astype(mx.bfloat16)
    nn.quantize(glu, group_size=GROUP, bits=4)
    mx.eval(glu.parameters())
    return glu


def _copy_glu(glu):
    twin = _make_glu(seed=99)
    for proj in PROJS:
        for field in ("weight", "scales", "biases"):
            setattr(twin[proj], field, mx.array(glu[proj][field]))
    mx.eval(twin.parameters())
    return twin


def _write_checkpoint(tmp_path, glu):
    tensors = {
        f"{PREFIX}.{proj}.{field}": glu[proj][field]
        for proj in PROJS
        for field in ("weight", "scales", "biases")
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v4", "num_experts_per_tok": 4})
    )


def _make_cache(tmp_path, glu, capacity: int = 8, workers: int = 4, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(meo, "_IO_WORKERS", workers)
    _shutdown_io_pool()
    store = CheckpointExpertStore(tmp_path)
    view = _GLUStoreView(store, PREFIX)
    copy = _copy_glu(glu)
    cache = SlotCache(copy, capacity, view, projs=PROJS)
    return cache, copy, store


def test_slot_backed_projections_are_marked(tmp_path):
    glu = _make_glu(seed=1)
    _write_checkpoint(tmp_path, glu)
    cache, copy, _ = _make_cache(tmp_path, glu, capacity=8)
    for proj in PROJS:
        assert getattr(copy[proj], "_omlx_slot_backed", False) is True
    assert cache.capacity == 8 and cache.n_experts == E


def test_decayed_lfu_frequent_expert_outlives_one_offs(tmp_path, monkeypatch):
    """An expert routed every third step outlives one-off experts that would
    push it out of a pure LRU cache."""
    glu = _make_glu(seed=2)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=8, workers=4, monkeypatch=monkeypatch)
    others = iter(list(range(1, E)) * 4)
    for step in range(30):
        ids = [0] if step % 3 == 0 else []
        ids += [next(others) for _ in range(3)]
        cache.ensure_ids(ids)
    assert 0 in cache.slot_of
    _shutdown_io_pool()


def test_score_decay_matches_expert_cache_schedule(tmp_path, monkeypatch):
    glu = _make_glu(seed=3)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=8, workers=1, monkeypatch=monkeypatch)
    cache.ensure_ids([0, 0, 1])  # call 1: score[0]=2, score[1]=1
    assert np.isclose(cache.score[0], 2.0) and np.isclose(cache.score[1], 1.0)
    cache.ensure_ids([2])  # call 2
    cache.ensure_ids([3])  # call 3
    assert np.isclose(cache.score[0], 2.0)
    cache.ensure_ids([4])  # call 4 -> decay by 0.7
    assert np.isclose(cache.score[0], 2.0 * msc._SCORE_DECAY)
    assert np.isclose(cache.score[1], 1.0 * msc._SCORE_DECAY)
    assert np.isclose(cache.score[4], 1.0 * msc._SCORE_DECAY)
    _shutdown_io_pool()


def test_lfu_ties_break_by_lru_order(tmp_path, monkeypatch):
    glu = _make_glu(seed=4)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=4, workers=1, monkeypatch=monkeypatch)
    cache.ensure_ids([0, 1, 2, 3])  # all score 1.0, LRU order 0,1,2,3
    cache.ensure_ids([0, 1])  # touch 0, 1 (score 2.0); 2, 3 still score 1.0 (2 oldest)
    cache.ensure_ids([4])  # evicts 2 (tied min score 1.0, oldest in LRU)
    assert 2 not in cache.slot_of
    assert {0, 1, 3, 4} == set(cache.slot_of)
    _shutdown_io_pool()


@pytest.mark.parametrize("workers", [1, 4])
def test_miss_never_evicts_same_call_hit(tmp_path, monkeypatch, workers):
    glu = _make_glu(seed=5)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=8, workers=workers, monkeypatch=monkeypatch)
    cache.ensure_ids(list(range(8, 16)))
    for _ in range(2):
        cache.ensure_ids(list(range(9, 16)))  # expert 8 keeps lowest score
    hits, misses = cache.hits, cache.misses
    cache.ensure_ids([0, 8])
    assert (cache.hits - hits, cache.misses - misses) == (1, 1)
    assert 8 in cache.slot_of and 0 in cache.slot_of
    _shutdown_io_pool()


def test_overlap_on_slow_read_runs_before_first_write_and_keeps_gpu_busy(
    tmp_path, monkeypatch
):
    glu = _make_glu(seed=6)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=8, workers=4, monkeypatch=monkeypatch)
    cache.ensure_ids([0, 1])

    read = CheckpointExpertStore.read

    def slow_read(plan):
        time.sleep(0.01)
        return read(plan)

    events = []
    async_eval, sync_eval, install = mx.async_eval, mx.eval, cache._install
    barrier = mx.zeros((4,), dtype=mx.float32) + 1

    def on_slow():
        events.append("on_slow_read")
        mx.async_eval(barrier)
        return barrier

    monkeypatch.setattr(CheckpointExpertStore, "read", staticmethod(slow_read))
    monkeypatch.setattr(
        msc.mx,
        "async_eval",
        lambda *a: (events.append(("async", a)), async_eval(*a))[1],
    )
    monkeypatch.setattr(
        msc.mx,
        "eval",
        lambda *a: (events.append(("eval", a)), sync_eval(*a))[1],
    )
    monkeypatch.setattr(
        cache,
        "_install",
        lambda e, *a, **kw: (events.append(("install", e)), install(e, *a, **kw))[1],
    )

    slow = cache.ensure_ids([0, 9], on_slow_read=on_slow)
    assert slow is True
    assert events[0] == "on_slow_read"
    first_install = next(i for i, ev in enumerate(events) if isinstance(ev, tuple) and ev[0] == "install")
    before_install = events[:first_install]
    # Barrier must be evaluated before the first slot write.
    assert any(
        isinstance(ev, tuple) and ev[0] == "eval" and any(a is barrier for a in ev[1])
        for ev in before_install
    )
    # Keepalive must have submitted extra async_eval pulses during the 10ms read.
    async_count = sum(1 for ev in before_install if isinstance(ev, tuple) and ev[0] == "async")
    assert async_count > 3
    _shutdown_io_pool()


def test_fast_read_skips_on_slow_read_and_keepalive(tmp_path, monkeypatch):
    glu = _make_glu(seed=7)
    _write_checkpoint(tmp_path, glu)
    monkeypatch.setattr(msc, "_OVERLAP_GRACE_S", 5.0)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=8, workers=4, monkeypatch=monkeypatch)
    cache.ensure_ids([0, 1])

    called = []
    slow = cache.ensure_ids([0, 9], on_slow_read=lambda: called.append(1))
    assert slow is False
    assert not called
    _shutdown_io_pool()


def test_read_failure_preserves_cache_and_partial_write_releases_slot(
    tmp_path, monkeypatch
):
    glu = _make_glu(seed=8)
    _write_checkpoint(tmp_path, glu)
    cache, _, _ = _make_cache(tmp_path, glu, capacity=4, workers=4, monkeypatch=monkeypatch)
    cache.ensure_ids([0, 1, 2, 3])
    before = (list(cache.slot_of.items()), list(cache.free), cache.map.tolist())

    fail_plan = cache.view.plan("gate_proj", "weight", 4)
    real_read = CheckpointExpertStore.read

    def fail_read(plan):
        if plan == fail_plan:
            raise OSError("injected read failure")
        return real_read(plan)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExpertStore, "read", staticmethod(fail_read))
        with pytest.raises(OSError, match="injected read failure"):
            cache.ensure_ids([4])
    assert (list(cache.slot_of.items()), list(cache.free), cache.map.tolist()) == before

    # Partial write failure must release the reserved slot back to free.
    resident = set(cache.slot_of)
    fail_convert_plan = cache.view.plan("gate_proj", "scales", 4)
    real_to_mx = CheckpointExpertStore.to_mx

    def fail_convert(plan, raw):
        if plan == fail_convert_plan:
            raise ValueError("injected conversion failure")
        return real_to_mx(plan, raw)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExpertStore, "to_mx", staticmethod(fail_convert))
        with pytest.raises(ValueError, match="injected conversion failure"):
            cache.ensure_ids([4])
    (victim,) = resident - set(cache.slot_of)
    assert 4 not in cache.slot_of
    assert cache.map[4].item() == cache.map[victim].item() == -1
    assert len(cache.free) == 1
    cache.ensure_ids([4, victim])
    assert 4 in cache.slot_of and victim in cache.slot_of
    _shutdown_io_pool()


@pytest.mark.skipif(not meo.STAGING_AVAILABLE, reason="native MoE staging not built")
@pytest.mark.parametrize("buffers", [9, 90])
def test_staging_matches_bytes_transport(tmp_path, monkeypatch, buffers):
    from collections import Counter

    glu = _make_glu(seed=9)
    _write_checkpoint(tmp_path, glu)
    calls = [[i % E, (i + 7) % E, (i + 15) % E] for i in range(12)]

    def run(staged: bool):
        cache, copy, store = _make_cache(
            tmp_path, glu, capacity=8, workers=4, monkeypatch=monkeypatch
        )
        if staged:
            counts = Counter(plan.nbytes for _, plan in cache._plans(0))
            _configure_staging(store, counts)
            assert store._staging is not None
            store._staging.sizes = [
                p.nbytes for e in range(10) for _, p in cache._plans(e)
            ][:buffers]
        for ids in calls:
            cache.ensure_ids(ids)
        mx.eval(
            cache.map,
            *(a for arrs in cache.resident.values() for a in arrs),
        )
        state = (
            dict(cache.slot_of),
            list(cache.free),
            cache.hits,
            cache.misses,
            np.array(cache.map).tolist(),
            [
                np.array(a.view(mx.uint8)).tobytes()
                for arrs in cache.resident.values()
                for a in arrs
            ],
        )
        staging = store._staging
        del cache, copy, store
        mx.synchronize()
        gc.collect()
        return state, (staging.pool.stats() if staging is not None else None)

    ref_state, _ = run(False)
    got_state, stats = run(True)
    assert got_state == ref_state
    assert stats["reads"] > 0 and stats["busy"] == 0
    assert (stats["fallbacks"] > 0) == (buffers == 9)
    _shutdown_io_pool()
