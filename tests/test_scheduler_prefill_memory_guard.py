# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests that the prefill memory guard is wired up.

Until 2026-05-15 the guard was dead code: ``Scheduler.memory_monitor`` was
left as ``None`` and ``_set_model_info_for_monitor`` had zero callers, so
``_preflight_memory_check`` short-circuited at the ``memory_monitor is None``
gate even when ``_prefill_memory_guard`` was flipped on by the enforcer.

These tests pin the wiring so a future refactor cannot silently revert it.
"""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

from omlx import memory_monitor as mm
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.exceptions import PrefillMemoryExceededError
from omlx.memory_monitor import MemoryMonitor
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


@pytest.fixture(autouse=True)
def _no_bounded_sdpa_routes(monkeypatch):
    # A route installed earlier in the worker would replace the unpriced fallback.
    monkeypatch.setattr(mm, "_SDPA_TILED_PREFILL_HEAD_DIMS", {})


class _ModelConfig:
    """Minimal config object exposing the fields the estimator reads."""

    def __init__(
        self,
        num_hidden_layers: int | None = 32,
        num_key_value_heads: int = 8,
        num_attention_heads: int = 32,
        head_dim: int = 192,  # > 128 → high-head-dim tiled SDPA scratch
    ) -> None:
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim


def _make_scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    model.config = _ModelConfig()
    # Strip make_cache so the KVCache-counting branch in
    # _set_model_info_for_monitor doesn't try to iterate a MagicMock.
    del model.make_cache

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2

    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=2048,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    # Admission also plans against hard limit * headroom safety; tests that
    # pin other terms keep that line at the hard limit.
    scheduler._prefill_headroom_safety = 1.0
    return scheduler


def _make_request(prompt_tokens: int = 65536) -> Request:
    req = Request(
        request_id="req-large",
        prompt=list(range(prompt_tokens)),
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = list(range(prompt_tokens))
    req.num_prompt_tokens = prompt_tokens
    return req


def test_scheduler_init_instantiates_memory_monitor():
    scheduler = _make_scheduler()
    assert isinstance(scheduler.memory_monitor, MemoryMonitor)


def test_scheduler_init_populates_estimator_dims():
    scheduler = _make_scheduler()
    monitor = scheduler.memory_monitor
    assert monitor is not None
    assert monitor._num_attention_heads == 32
    assert monitor._head_dim == 192
    assert monitor._num_layers == 32
    assert monitor._num_kv_heads == 8


def test_estimator_produces_nonzero_peak_after_init():
    scheduler = _make_scheduler()
    assert scheduler.memory_monitor is not None
    peak = scheduler.memory_monitor.estimate_prefill_peak_bytes(65536, 2048)
    assert peak > 0


def test_paused_request_hot_cache_blocks_stay_protected():
    """A request paused for prefill eviction waits in the queue with its block
    table. Releasing its prefix blocks would re-prefill it next turn (#4213)."""
    scheduler = _make_scheduler()
    scheduler.paged_cache_manager = SimpleNamespace(
        blocks={7: SimpleNamespace(block_hash=b"prefix")}
    )
    req = _make_request(1024)
    req.block_table = SimpleNamespace(block_ids=[7])
    scheduler.waiting.append(req)

    assert scheduler.get_active_hot_cache_block_hashes() == {b"prefix"}


def test_preflight_positive_control_passes_normal_request():
    """Positive-control: a normal prompt under a generous limit must NOT
    be rejected. Defends against an accidental sign-flip on the
    threshold comparison in _preflight_memory_check.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    # Huge limit — even a multi-GB peak fits comfortably.
    scheduler._memory_hard_limit_bytes = 10**18
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        assert scheduler._preflight_memory_check(_make_request(32768)) is None


def test_preflight_rejects_when_estimated_peak_exceeds_hard_limit():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1  # any allocation exceeds

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        rejection = scheduler._preflight_memory_check(_make_request(65536))

    assert rejection is not None
    assert "Prefill would require" in rejection.message
    assert "KV+SDPA" in rejection.message
    assert rejection.estimated_bytes > 0
    assert rejection.limit_bytes == 1


def test_preflight_does_not_charge_a_resumed_request_for_its_own_reserve():
    """A request resumed after an eviction pause keeps its reserved cache.

    That spare capacity is part of the KV the estimate prices, so it must
    not also count as current usage.
    """
    from mlx_lm.models.cache import KVCache

    from omlx import scheduler as sched_mod

    cache = KVCache()
    keys = mx.zeros((1, 1, 256, 8), dtype=mx.float16)
    cache.update_and_fetch(keys, keys)
    sched_mod.grow_kv_capacity(cache, 4096)
    spare = sched_mod._reserved_spare_bytes([cache])
    assert spare == (4096 - 256) * 8 * 2 * 2

    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    req = _make_request(65536)
    req.cached_tokens = 256
    est = scheduler._admission_estimate(
        num_prompt_tokens=65536, cached_tokens=256, current=0
    )
    scheduler._memory_hard_limit_bytes = est.estimated + spare // 2
    # Isolate the admission line from the physical safety cap.
    scheduler._memory_abort_limit_bytes = 10**18
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=spare),
    ):
        assert scheduler._preflight_memory_check(req) is not None
        req.prompt_cache = [cache]
        assert scheduler._preflight_memory_check(req) is None


def test_route_preflight_requests_eviction_before_safety_cap_rejection(monkeypatch):
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100
    scheduler._prefill_min_chunk_tokens = 4
    scheduler.memory_monitor.estimate_prefill_peak_bytes = MagicMock(return_value=10)
    scheduler.memory_monitor.estimate_prompt_kv_bytes = MagicMock(return_value=20)
    scheduler._predicted_chunk_transient = MagicMock(return_value=30)

    import omlx.scheduler as scheduler_mod

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 60)

    eviction = scheduler.preflight_eviction_request(
        num_prompt_tokens=128,
        request_id="req-safety",
    )

    assert eviction is not None
    assert eviction.reason == "prefill_safety_cap"
    assert eviction.request_id == "req-safety"
    assert eviction.current_bytes == 60
    assert eviction.predicted_transient_bytes == 50
    assert eviction.target_cap_bytes == 90
    assert eviction.requested_tokens == 4

    with pytest.raises(PrefillMemoryExceededError) as exc:
        scheduler.preflight_or_raise(
            num_prompt_tokens=128,
            request_id="req-safety",
        )

    assert "preflight safety guard" in str(exc.value)
    assert exc.value.request_id == "req-safety"
    assert exc.value.estimated_bytes == 110
    assert exc.value.limit_bytes == 90


def test_current_usage_subtracts_shared_hot_cache_bytes_from_phys_side():
    scheduler = _make_scheduler()
    scheduler.config.hot_cache_budget = SimpleNamespace(total_bytes=3 * 1024**3)

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=4 * 1024**3),
        patch("omlx.scheduler.get_phys_footprint", return_value=10 * 1024**3),
    ):
        assert scheduler._current_usage_bytes() == 7 * 1024**3


def test_current_usage_keeps_mlx_active_as_floor_after_hot_cache_subtract():
    scheduler = _make_scheduler()
    scheduler.config.hot_cache_budget = SimpleNamespace(total_bytes=9 * 1024**3)

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=6 * 1024**3),
        patch("omlx.scheduler.get_phys_footprint", return_value=10 * 1024**3),
    ):
        assert scheduler._current_usage_bytes() == 6 * 1024**3


def test_current_usage_discounts_pool_release_the_kernel_still_charges():
    """A just-cleared pool stays in phys_footprint for a moment (#3917)."""
    gb = 1024**3
    scheduler = _make_scheduler()
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=22 * gb),
        patch("omlx.scheduler.mx.get_cache_memory", side_effect=[8 * gb, 0]),
        patch("omlx.scheduler.get_phys_footprint", return_value=40 * gb),
        patch("omlx.utils.metal_sync.get_graphics_footprint", return_value=30.5 * gb),
    ):
        # Settled: 0.5 GB of Metal memory outside MLX, all of it charged.
        assert scheduler._current_usage_bytes() == 40 * gb
        # MLX released its 8 GB pool; the ledgers still charge it.
        assert scheduler._current_usage_bytes() == 32 * gb


def test_current_usage_counts_a_kept_turn_until_its_store_releases_it():
    gb = 1024**3
    scheduler = _make_scheduler()
    scheduler._kept_turn_cache = SimpleNamespace(request_id="turn", nbytes=4 * gb)
    scheduler.requests = {"turn": object()}
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=9 * gb),
        patch("omlx.scheduler.get_phys_footprint", return_value=10 * gb),
    ):
        assert scheduler._current_usage_bytes() == 10 * gb
        scheduler.requests.clear()
        assert scheduler._current_usage_bytes() == 6 * gb


def test_route_preflight_usage_does_not_double_subtract_settled_metal_lag():
    gb = 1024**3
    scheduler = _make_scheduler()
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=22 * gb),
        patch("omlx.scheduler.mx.get_cache_memory", side_effect=[8 * gb, 0]),
        patch("omlx.scheduler.get_phys_footprint", return_value=40 * gb) as phys,
        patch(
            "omlx.utils.metal_sync.get_graphics_footprint", return_value=30 * gb
        ) as graphics,
    ):
        scheduler._current_usage_bytes()
        assert scheduler._current_usage_bytes() == 32 * gb
        phys.return_value = 32 * gb
        graphics.return_value = 22 * gb
        assert scheduler._current_usage_bytes(refresh_mlx_active=False) == 32 * gb


def test_current_usage_falls_back_to_local_hot_cache_counter():
    scheduler = _make_scheduler()

    class _LocalHotCacheManager:
        _hot_cache_total_bytes = 2 * 1024**3

        def get_stats(self):
            raise RuntimeError("stats unavailable")

    scheduler.paged_ssd_cache_manager = _LocalHotCacheManager()

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=1 * 1024**3),
        patch("omlx.scheduler.get_phys_footprint", return_value=8 * 1024**3),
    ):
        assert scheduler._current_usage_bytes() == 6 * 1024**3


def test_preflight_returns_none_when_guard_disabled():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = False
    scheduler._memory_hard_limit_bytes = 1
    assert scheduler._preflight_memory_check(_make_request(65536)) is None


def test_preflight_returns_none_when_request_fully_cached():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1
    req = _make_request(1000)
    req.cached_tokens = 1000
    # Fully cached: no new tokens to prefill, no peak to estimate.
    assert scheduler._preflight_memory_check(req) is None


def test_preflight_rejects_heavily_cached_long_context():
    """Regression for M3: a request whose suffix is small but whose
    *full* prompt is long must still trip the guard, because the SDPA
    fallback score matrix spans the full prompt (cached + new), not just the
    new tokens. Previously the estimator passed only new_tokens to the
    fallback formula and the heavily-cached path slipped through.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    # Tight limit so even a partial prefill against a 100k KV trips it.
    scheduler._memory_hard_limit_bytes = 100 * 1024**2  # 100 MB
    req = _make_request(100_000)
    req.cached_tokens = 99_000  # only 1k new tokens but kv_len = 100k
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        error = scheduler._preflight_memory_check(req)
    assert error is not None, (
        "guard must trip on heavily-cached long-context: SDPA scores "
        "still span the full prompt"
    )


def test_preflight_rejects_uncached_long_context():
    """Symmetric to test_preflight_rejects_heavily_cached_long_context:
    a request with mostly NEW tokens (no cache) at a 100k prompt must
    also trip the guard. This locks in the high-head-dim SDPA span formula
    in both directions; if a future refactor regressed the cached path
    OR the uncached path, only one of these two tests would fail.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 100 * 1024**2  # 100 MB
    req = _make_request(100_000)
    req.cached_tokens = 1_000  # almost everything is new
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        error = scheduler._preflight_memory_check(req)
    assert error is not None, "guard must trip on uncached long-context too"


class _VLMConfig:
    """Top-level VLM config whose LM dims live under text_config (Qwen3.6-VL,
    Gemma-4 layout). The top-level surface deliberately has no num_hidden_layers,
    so this exercises the nested-config descent path."""

    def __init__(self):
        self.architectures = ["Qwen3_5MoeForConditionalGeneration"]
        self.model_type = "qwen3_5_moe"
        self.text_config = _ModelConfig(
            num_hidden_layers=40,
            num_key_value_heads=2,
            num_attention_heads=16,
            head_dim=256,  # > 128 → high-head-dim tiled SDPA scratch
        )


def _make_vlm_scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    model.config = _VLMConfig()
    del model.make_cache

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2

    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=2048,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    # Admission also plans against hard limit * headroom safety; tests that
    # pin other terms keep that line at the hard limit.
    scheduler._prefill_headroom_safety = 1.0
    return scheduler


def test_vlm_nested_config_populates_estimator_dims():
    """Regression: VLM models nest LM dims under config.text_config — the
    estimator must follow the sub-config or it stays silently dead at
    runtime (no Model info set log, peak == 0, guard short-circuits)."""
    scheduler = _make_vlm_scheduler()
    monitor = scheduler.memory_monitor
    assert monitor is not None
    assert monitor._num_layers == 40
    assert monitor._num_kv_heads == 2
    assert monitor._num_attention_heads == 16
    assert monitor._head_dim == 256


def test_vlm_estimator_produces_nonzero_peak():
    scheduler = _make_vlm_scheduler()
    assert scheduler.memory_monitor is not None
    # 90k tokens at head_dim=256 / n_q=16 should yield a multi-GiB peak:
    # KV growth plus a bounded tiled SDPA scratch term.
    peak = scheduler.memory_monitor.estimate_prefill_peak_bytes(90000, 2048)
    assert peak > 7 * 1024 * 1024 * 1024  # > 7 GiB


def test_dict_nested_config_populates_estimator_dims_and_preflight_rejects():
    """Real Qwen3.6 text-only packs can expose LM dims as a dict-valued
    ``text_config``. The guard must read that shape too; otherwise real
    servers keep the estimator dim-less and route preflight becomes a no-op.
    """
    model = MagicMock()
    model.layers = []
    model.config = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "num_attention_heads": 16,
            "head_dim": 256,
        },
    }
    del model.make_cache

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )

    monitor = scheduler.memory_monitor
    assert monitor is not None
    assert monitor._num_layers == 40
    assert monitor._num_kv_heads == 2
    assert monitor._num_attention_heads == 16
    assert monitor._head_dim == 256

    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 2 * 1024**3
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
        pytest.raises(PrefillMemoryExceededError),
    ):
        scheduler.preflight_or_raise(num_prompt_tokens=50_000, request_id="dict-cfg")


def test_rejection_releases_block_aware_cache_when_present():
    """Regression for the prefix-cache leak found in review: a request
    rejected by the prefill memory guard had its ref counts on every
    prefix-matched paged block (and its ``request_tables`` entry)
    incremented by ``add_request → fetch_cache``. Without releasing
    them on the rejection path, those refs pin the paged cache and
    compound the very memory pressure that triggered the rejection.
    """
    scheduler = _make_scheduler()
    block_aware_cache = MagicMock()
    paged_cache_manager = MagicMock()
    scheduler.block_aware_cache = block_aware_cache
    scheduler.paged_cache_manager = paged_cache_manager

    scheduler._release_paged_cache_for_request("req-leak")

    # When block_aware_cache is present, release_cache owns the cleanup.
    block_aware_cache.release_cache.assert_called_once_with("req-leak")
    paged_cache_manager.delete_block_table.assert_not_called()


def test_rejection_after_cache_hit_releases_prefix_blocks(tmp_path):
    """A rejected cache hit must not pin its prefix blocks (#4213).

    fetch_cache records the hit only in the paged manager. A pinned block
    keeps its hash after the hot-cache-only tier drops its payload, so the
    next store deduplicates against it and each turn regains one block.
    """
    paged = PagedCacheManager(
        block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "unused",
        max_size_bytes=100 * 1024**2,
        hot_cache_max_bytes=10 * 1024**2,
        hot_cache_only=True,
    )
    cache = BlockAwarePrefixCache(
        model=SimpleNamespace(layers=[object()]),
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
    )
    scheduler = _make_scheduler()
    scheduler.block_aware_cache = cache
    scheduler.paged_cache_manager = paged
    tokens = list(range(12))
    keys = mx.ones((1, 1, 12, 1))
    kv = [{"state": (keys, keys), "meta_state": (12,), "class_name": "KVCache"}]

    def finish(request_id):
        table = paged.get_block_table(request_id)
        paged.release_for_eviction(table.block_ids)
        cache.clear_request_entry(request_id)

    def restored_tokens(request_id):
        table, _ = cache.fetch_cache(request_id, tokens)
        restored = table is not None and cache.reconstruct_cache(table) is not None
        if table is not None and not restored:
            paged.delete_block_table(request_id)
        return table.num_tokens if restored else 0

    try:
        cache.store_cache("first", tokens, kv)
        finish("first")
        assert restored_tokens("rejected") == 12
        scheduler._release_paged_cache_for_request("rejected")
        blocks = paged.allocated_blocks.values()
        assert all(b.ref_count == 0 for b in blocks if not b.is_null)

        ssd.clear_hot_cache()
        assert restored_tokens("reprefill") == 0
        cache.store_cache("reprefill", tokens, kv)
        finish("reprefill")
        assert restored_tokens("next") == 12
    finally:
        ssd.close()


def test_rejection_releases_paged_cache_when_no_prefix_cache():
    """When block_aware_cache is absent but a paged_cache_manager is
    wired up, the rejection path must call ``delete_block_table``
    directly — otherwise the request's ``request_tables`` entry and
    every block ref it holds leaks for the process lifetime.
    """
    scheduler = _make_scheduler()
    scheduler.block_aware_cache = None
    paged_cache_manager = MagicMock()
    scheduler.paged_cache_manager = paged_cache_manager

    scheduler._release_paged_cache_for_request("req-leak")

    paged_cache_manager.delete_block_table.assert_called_once_with("req-leak")


def test_rejection_releases_draft_prefix_cache_for_specprefill_requests():
    """SpecPrefill primes an independent ``_draft_prefix_cache`` in
    ``_try_specprefill_scoring`` (via its own ``fetch_cache``).
    The rejection path must release that draft cache too, symmetric
    to the target cache — otherwise a rejected SpecPrefill request
    leaks every draft-block ref and orphans its ``_request_tables``
    entry exactly like the target-cache bug this commit fixes."""
    scheduler = _make_scheduler()
    scheduler.block_aware_cache = MagicMock()
    scheduler.paged_cache_manager = MagicMock()
    draft_cache = MagicMock()
    scheduler._draft_prefix_cache = draft_cache

    scheduler._release_paged_cache_for_request("req-spec-leak")

    draft_cache.release_cache.assert_called_once_with("req-spec-leak")


def test_rejection_helper_noop_without_caches():
    """No caches wired up → helper must not raise. Embedded test
    schedulers (this file's ``_make_scheduler``) build without paged
    caches; the helper must be safe to call unconditionally on the
    rejection path."""
    scheduler = _make_scheduler()
    scheduler.block_aware_cache = None
    scheduler.paged_cache_manager = None
    # Must not raise.
    scheduler._release_paged_cache_for_request("req-leak")


def test_preflight_rejection_path_invokes_release_helper():
    """End-to-end wiring: the preflight rejection in ``_schedule_waiting``
    must invoke the cache-release helper before popping
    ``self.requests``. Pins the call-site fix for the leak — without
    this hook the helper could exist but never be called from the hot
    path.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1  # forces rejection

    req = _make_request(65536)
    scheduler.requests[req.request_id] = req
    scheduler.waiting.append(req)

    # Make the rejection branch take effect even before
    # _ensure_batch_generator runs — patch the preflight check to
    # short-circuit on entry and keep this test independent of the
    # batch-generator construction path.
    from omlx.scheduler import _PreflightRejection

    def _force_reject(_request):
        return _PreflightRejection(
            message="forced rejection for test",
            estimated_bytes=1,
            limit_bytes=1,
        )

    with (
        patch.object(scheduler, "_release_paged_cache_for_request") as release_spy,
        patch.object(scheduler, "_preflight_memory_check", side_effect=_force_reject),
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        # Pretend a batch_generator exists so the loop continues past
        # the ``if self.batch_generator is None: break`` guard.
        scheduler.batch_generator = MagicMock()
        scheduler._schedule_waiting()

    release_spy.assert_any_call(req.request_id)
    assert req.request_id not in scheduler.requests


def _force_preflight_reject(scheduler, req):
    """Queue ``req`` and force the preflight check to reject it."""
    from omlx.scheduler import _PreflightRejection

    scheduler.requests[req.request_id] = req
    scheduler.waiting.append(req)
    scheduler.batch_generator = MagicMock()
    return patch.object(
        scheduler,
        "_preflight_memory_check",
        side_effect=lambda _r: _PreflightRejection(
            message="forced rejection for test",
            estimated_bytes=1,
            limit_bytes=1,
        ),
    )


def test_prefill_memory_rejection_defers_while_requests_are_admitted():
    """A guard rejection next to admitted work requeues instead of erroring.

    Running requests are about to free KV cache, so the request waits at the
    head of the queue with its prefix state attached rather than failing
    with prefill_memory_exceeded.
    """
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1  # forces rejection

    req = _make_request(65536)
    scheduler.running["first"] = _make_request(1)

    with (
        _force_preflight_reject(scheduler, req),
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == []
    assert rejected == []
    assert list(scheduler.waiting) == [req]
    assert req.request_id in scheduler.requests
    assert req.prefill_memory_wait_deadline is not None
    assert req.prefill_memory_wait_not_before > 0


def test_prefill_memory_wait_covers_cache_store_and_deferred_clear():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1
    scheduler._PREFILL_MEMORY_WAIT_RETRY_SECONDS = 0
    req = _make_request(65536)
    store = Future()
    scheduler._pending_async_removes.append((None, "finished", store))

    with (
        _force_preflight_reject(scheduler, req),
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        assert scheduler._schedule_waiting() == ([], [])
        assert list(scheduler.waiting) == [req]
        deadline = req.prefill_memory_wait_deadline
        assert deadline is not None

        store.set_result(None)
        scheduler._drain_pending_async_removes()
        assert scheduler._schedule_waiting() == ([], [])
        assert req.prefill_memory_wait_deadline == deadline

        scheduler._deferred_clear_at = None
        _, rejected = scheduler._schedule_waiting()

    assert [output.request_id for output in rejected] == [req.request_id]


def test_prefill_memory_rejection_fails_when_idle():
    """Reject immediately when neither active work nor cleanup can free memory."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    req = _make_request(65536)

    with (
        _force_preflight_reject(scheduler, req),
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == []
    assert len(rejected) == 1
    assert rejected[0].request_id == req.request_id
    assert rejected[0].finish_reason == "error"
    assert list(scheduler.waiting) == []
    assert req.request_id not in scheduler.requests
    assert req.prefill_memory_wait_deadline is None


@pytest.mark.parametrize("pending_store", [False, True], ids=["running", "cache-store"])
def test_prefill_memory_defer_rejects_after_deadline(pending_store):
    """An expired wait deadline falls through to the normal rejection."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    req = _make_request(65536)
    req.prefill_memory_wait_deadline = float("-inf")
    if pending_store:
        scheduler._pending_async_removes.append((None, "finished", Future()))
    else:
        scheduler.running["first"] = _make_request(1)

    with (
        _force_preflight_reject(scheduler, req),
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == []
    assert len(rejected) == 1
    assert list(scheduler.waiting) == []
    assert req.request_id not in scheduler.requests


def test_prefill_memory_wait_throttles_guard_retries():
    """Inside the retry interval the head request is not re-evaluated."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1

    req = _make_request(65536)
    scheduler.running["first"] = _make_request(1)

    with (
        _force_preflight_reject(scheduler, req) as check,
        patch.object(scheduler, "_ensure_batch_generator", return_value=None),
    ):
        scheduler._schedule_waiting()
        assert check.call_count == 1
        scheduler._schedule_waiting()
        # Still inside _PREFILL_MEMORY_WAIT_RETRY_SECONDS: the throttled head
        # breaks the pass before the guard runs again.
        assert check.call_count == 1
        assert list(scheduler.waiting) == [req]


def test_guard_pauses_a_request_before_restoring_its_prefix_next_to_another(tmp_path):
    paged = PagedCacheManager(
        block_size=4, max_blocks=100, model_name="test-model", initial_blocks=100
    )
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "unused",
        max_size_bytes=100 * 1024**2,
        hot_cache_max_bytes=10 * 1024**2,
        hot_cache_only=True,
    )
    cache = BlockAwarePrefixCache(
        model=SimpleNamespace(layers=[object()]),
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
    )
    scheduler = _make_scheduler()
    scheduler.model.restore_cache = None
    scheduler.block_aware_cache = cache
    scheduler.paged_cache_manager = paged
    scheduler.batch_generator = MagicMock()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1
    keys = mx.ones((1, 1, 8, 1))
    kv = [{"state": (keys, keys), "meta_state": (8,), "class_name": "KVCache"}]
    req = _make_request(16)
    scheduler.requests[req.request_id] = req
    scheduler.waiting.append(req)
    scheduler.running["first"] = _make_request(1)

    try:
        stored = cache.store_cache("stored", list(range(8)), kv)
        prefix_hashes = {paged.blocks[i].block_hash for i in stored.block_ids}
        cache.clear_request_entry("stored")
        paged.release_for_eviction(stored.block_ids)
        with (
            patch("omlx.scheduler.mx.get_active_memory", return_value=0),
            patch("omlx.scheduler.get_phys_footprint", return_value=0),
            patch.object(scheduler, "_ensure_batch_generator", return_value=None),
        ):
            scheduler._schedule_waiting()
            assert list(scheduler.waiting) == [req]
            assert req.cached_tokens == 0
            assert scheduler.get_active_hot_cache_block_hashes() == prefix_hashes

            scheduler._memory_hard_limit_bytes = 10**18
            scheduler._prepare_prefix_cache_for_request(req, admitted=1)

        assert req.cached_tokens == 8
    finally:
        ssd.close()


def test_vlm_preflight_rejects_oversize_request():
    scheduler = _make_vlm_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 36 * 1024 * 1024 * 1024  # 36 GiB hard limit

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=28 * 1024**3),
        patch("omlx.scheduler.get_phys_footprint", return_value=28 * 1024**3),
    ):
        # 100k tokens at head_dim=256 should push (28 GiB baseline + KV+SDPA
        # peak) past the 36 GiB limit.
        rejection = scheduler._preflight_memory_check(_make_request(100000))

    assert rejection is not None
    assert "KV+SDPA" in rejection.message


# ---------------------------------------------------------------------------
# Config-descent edge cases (M3 in the upstream review of this commit)
# ---------------------------------------------------------------------------


class _VLMTopLevelVisionConfig:
    """Top-level config has num_hidden_layers that refers to the *vision*
    encoder. The estimator must descend into text_config rather than
    accept the top-level value, otherwise it miscalibrates the SDPA peak.
    """

    def __init__(self):
        self.architectures = ["FakeVisionLM"]
        self.model_type = "fake_vlm"
        # Vision encoder block count surfaces at top-level on some
        # HF auto-wrapped packs — accepting this would silently use
        # 27 layers / wrong heads for the LM math.
        self.num_hidden_layers = 27
        self.num_attention_heads = 16  # vision attn heads
        self.head_dim = 80  # vision head_dim (< 128, different SDPA path)
        self.text_config = _ModelConfig(
            num_hidden_layers=40,
            num_key_value_heads=2,
            num_attention_heads=16,
            head_dim=256,  # LM head_dim → SDPA-fallback path
        )


def test_vlm_descent_prefers_text_config_over_top_level_vision_field():
    """Regression: top-level num_hidden_layers can refer to the vision
    encoder; the estimator must prefer text_config when present."""
    model = MagicMock()
    model.layers = []
    model.config = _VLMTopLevelVisionConfig()
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    cfg = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=2048,
        paged_cache_block_size=0,
    )
    sched = Scheduler(model=model, tokenizer=tokenizer, config=cfg)

    monitor = sched.memory_monitor
    assert monitor is not None
    # Must be the LM dims from text_config, NOT vision (27 / 80).
    assert monitor._num_layers == 40
    assert monitor._head_dim == 256


class _AltSubConfigContainer:
    """Some packs name the LM sub-config ``language_config`` (or
    ``llm_config``) instead of ``text_config``."""

    def __init__(self, sub_attr_name: str):
        self.architectures = ["AltSubConfigVLM"]
        sub = _ModelConfig(
            num_hidden_layers=24,
            num_key_value_heads=4,
            num_attention_heads=24,
            head_dim=192,
        )
        setattr(self, sub_attr_name, sub)


def test_vlm_descent_handles_language_config_alias():
    model = MagicMock()
    model.layers = []
    model.config = _AltSubConfigContainer("language_config")
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    sched = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    assert sched.memory_monitor._num_layers == 24
    assert sched.memory_monitor._head_dim == 192


def test_vlm_descent_handles_llm_config_alias():
    model = MagicMock()
    model.layers = []
    model.config = _AltSubConfigContainer("llm_config")
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    sched = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    assert sched.memory_monitor._num_layers == 24


class _LegacyLMConfig:
    """GPT-style legacy config exposing ``n_layer`` / ``n_head`` / ``n_embd``
    instead of HuggingFace's ``num_hidden_layers`` etc."""

    def __init__(self):
        self.n_layer = 12
        self.n_head = 12
        self.n_embd = 768  # head_dim derived as n_embd / n_head = 64


def test_legacy_n_layer_fallback_path():
    """The extractor falls back to ``n_layer`` / ``n_head`` / ``n_embd`` for
    GPT-style configs and derives head_dim when not directly present."""
    model = MagicMock()
    model.layers = []
    model.config = _LegacyLMConfig()
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    sched = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    monitor = sched.memory_monitor
    assert monitor is not None
    assert monitor._num_layers == 12
    assert monitor._num_kv_heads == 12  # falls back to n_head
    assert monitor._head_dim == 64  # n_embd / n_head


class _BrokenConfig:
    """A config whose attribute access raises — exercises the outer
    try/except wrap in _set_model_info_for_monitor."""

    @property
    def num_hidden_layers(self):
        raise RuntimeError("synthetic boom")


class _VLMWithNestedLegacyLayer:
    """Hypothetical VLM whose LM sub-config exposes only the legacy
    GPT-style ``n_layer`` (no ``num_hidden_layers``). The descent rule
    must accept this so the LM dims aren't shadowed by the top-level
    vision-encoder dims.
    """

    def __init__(self):
        self.architectures = ["LegacyNestedVLM"]
        # Top-level matches vision encoder dims that should be ignored.
        self.num_hidden_layers = 27
        self.num_key_value_heads = 16
        self.num_attention_heads = 16
        self.head_dim = 80
        self.text_config = _ModelConfig(
            num_hidden_layers=None,
            num_key_value_heads=8,
            num_attention_heads=32,
            head_dim=128,
        )
        # Force the sub-config to surface only n_layer, not
        # num_hidden_layers.
        self.text_config.num_hidden_layers = None
        self.text_config.n_layer = 36


def test_vlm_descent_prefers_text_config_via_legacy_n_layer():
    """Regression: the sub-config preference rule must accept legacy
    ``n_layer`` in addition to ``num_hidden_layers`` so the descent
    isn't silently skipped when only the legacy alias is present —
    otherwise the top-level (vision) dims leak into the SDPA-peak
    calculation.
    """
    model = MagicMock()
    model.layers = []
    model.config = _VLMWithNestedLegacyLayer()
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    sched = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    monitor = sched.memory_monitor
    assert monitor is not None
    # Must be the LM dims (n_layer=36, head_dim=128), NOT vision (27/80).
    assert monitor._num_layers == 36
    assert monitor._head_dim == 128


def test_exception_during_descent_is_swallowed():
    """The whole _set_model_info_for_monitor body is wrapped in
    try/except so a malformed config can't break Scheduler init."""
    model = MagicMock()
    model.layers = []
    model.config = _BrokenConfig()
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    # Must not raise.
    sched = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    # Monitor exists but dims stayed None — estimator returns 0 / guard skips.
    assert sched.memory_monitor is not None
    assert sched.memory_monitor._num_layers is None


def test_scheduler_init_populates_rotating_specs():
    """Hybrid make_cache classification reaches the monitor: full layers
    counted strictly, rotating layers grouped by window."""
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    model = MagicMock()
    model.layers = []
    model.config = _ModelConfig()
    model.make_cache = lambda: (
        [KVCache() for _ in range(5)]
        + [RotatingKVCache(max_size=1024) for _ in range(27)]
    )

    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8, prefill_step_size=2048, paged_cache_block_size=0
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)

    monitor = scheduler.memory_monitor
    assert monitor is not None
    assert monitor._num_kv_cache_layers == 5
    assert monitor._rotating_layer_specs == ((27, 1024),)
    # No ArraysCache layers: the fixed-state probe stays unarmed.
    assert scheduler._fixed_state_measure_armed is False


def test_admission_estimate_is_the_single_formula():
    """Every preflight path prices current + kv_exact + transient."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 10**18

    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        est = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
    assert est is not None
    floor = min(max(1, scheduler._prefill_min_chunk_tokens), 32767)
    pre_chunk_kv_len = 32767 - floor
    assert est.floor_chunk == floor
    assert est.kv_len == pre_chunk_kv_len
    assert est.kv_exact == int(
        scheduler.memory_monitor.estimate_resident_kv_bytes(
            32768, chunk_tokens=floor
        )
    )
    assert est.transient == int(
        scheduler._admission_transient_bound(floor, pre_chunk_kv_len)
    )
    assert est.estimated == est.kv_exact + est.transient


def test_admission_charges_full_step_under_speed_priority():
    """Speed priority prices the widest scheduled step instead of the
    throttle floor, so admission only accepts what completes at full speed."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 10**18

    patches = (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    )
    with patches[0], patches[1]:
        est_context = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )

    scheduler._prefill_speed_priority = True
    with patches[0], patches[1]:
        est_speed = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )

    assert est_context is not None and est_speed is not None
    assert est_context.floor_chunk == min(
        max(1, scheduler._prefill_min_chunk_tokens), 32768
    )
    assert est_speed.floor_chunk == scheduler.config.prefill_step_size
    assert est_speed.kv_exact == int(
        scheduler.memory_monitor.estimate_resident_kv_bytes(
            32768, chunk_tokens=scheduler.config.prefill_step_size
        )
    )
    assert est_speed.transient == int(
        scheduler._admission_transient_bound(
            scheduler.config.prefill_step_size,
            32767 - scheduler.config.prefill_step_size,
        )
    )
    # The full-step charge is strictly more conservative.
    assert est_speed.estimated > est_context.estimated

    # Prompts shorter than the step are charged at their own size.
    with patches[0], patches[1]:
        est_small = scheduler._admission_estimate(
            num_prompt_tokens=1024, cached_tokens=0, current=0
        )
    assert est_small is not None
    assert est_small.floor_chunk == 1023

    # Qwen4-Exp widens later chunks of a long prompt; the widest step is
    # charged, not the configured one.
    from omlx.scheduler import _QWEN4_WIDE_PREFILL_STEP

    scheduler._qwen4_wide_prefill_step = _QWEN4_WIDE_PREFILL_STEP
    with patches[0], patches[1]:
        est_wide = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
    assert est_wide.floor_chunk == _QWEN4_WIDE_PREFILL_STEP


def test_deepseek_v4_200k_native_admission_avoids_81_gib_dense_charge(
    monkeypatch,
):
    """Issue #2521: V4's local + pooled sparse cache must not be priced as
    43 full-context K/V layers followed by a dense 200K SDPA."""
    from mlx_lm.models.cache import RotatingKVCache

    import omlx.memory_monitor as memory_monitor
    from omlx.memory_monitor import estimate_unfused_sdpa_call_bytes
    from omlx.patches.deepseek_v4 import wsdpa_attention as wsdpa

    monkeypatch.setattr(
        memory_monitor,
        "native_indexer_eligible",
        lambda **kwargs: True,
    )
    monkeypatch.setattr(wsdpa, "_broken", False)
    monkeypatch.setattr(wsdpa, "_ready", False)
    monkeypatch.setattr(wsdpa, "_topk_ready", False)

    config = _ModelConfig(
        num_hidden_layers=43,
        num_key_value_heads=1,
        num_attention_heads=64,
        head_dim=512,
    )
    config.model_type = "deepseek_v4"
    config.sliding_window = 128
    config.index_n_heads = 64
    config.index_head_dim = 128
    config.index_topk = 512
    config.compress_ratios = [0, 0] + [4, 128] * 20 + [4]

    model = MagicMock()
    model.layers = []
    model.config = config
    del model.dtype
    model.model = SimpleNamespace(
        embed_tokens=SimpleNamespace(
            weight=mx.zeros((1,), dtype=mx.bfloat16),
        )
    )
    model.make_cache = lambda: [RotatingKVCache(max_size=128) for _ in range(43)]
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    scheduler = Scheduler(
        model=model,
        tokenizer=tokenizer,
        config=SchedulerConfig(
            max_num_seqs=8,
            prefill_step_size=2048,
            paged_cache_block_size=0,
        ),
    )
    scheduler._prefill_speed_priority = True

    monitor = scheduler.memory_monitor
    assert monitor is not None
    gib = 1024**3
    current = int(156.05 * gib)
    limit = int(235.96 * gib)
    cold_admission = scheduler._admission_estimate(
        num_prompt_tokens=200_000,
        cached_tokens=0,
        current=current,
    )
    assert cold_admission is not None
    assert cold_admission.estimated < limit

    cold_fallback = monitor.estimate_chunk_transient_bytes(2048, 66_000)
    monkeypatch.setattr(wsdpa, "_ready", True)
    monkeypatch.setattr(wsdpa, "_topk_ready", True)
    active = monitor.estimate_chunk_transient_bytes(2048, 66_000)
    monkeypatch.setattr(wsdpa, "_broken", True)
    failed_fallback = monitor.estimate_chunk_transient_bytes(2048, 66_000)
    assert active < cold_fallback
    assert failed_fallback == cold_fallback
    monkeypatch.setattr(wsdpa, "_broken", False)

    est = scheduler._admission_estimate(
        num_prompt_tokens=200_000,
        cached_tokens=0,
        current=current,
    )
    assert est is not None
    assert est.estimated < limit
    assert est.kv_exact < 2 * gib
    assert est.transient < 20 * gib

    old_kv = 200_000 * 43 * 512 * 2 * 2 + 43 * (128 + 2048 - 1) * 512 * 2 * 2
    old_sdpa = estimate_unfused_sdpa_call_bytes(64, 2048, 202_047, 512, 2)
    old_chunk_kv = 2048 * 43 * 512 * 2 * 2
    old_peak = old_kv + (old_sdpa + old_chunk_kv) * 1.3
    assert old_peak / gib == pytest.approx(81.25, abs=0.02)
    assert current + old_peak > limit


def test_prefill_scratch_prices_first_chunk_and_limits_adaptive_size():
    cached = 32768
    scheduler = _make_scheduler()
    scheduler._prefill_min_chunk_tokens = 32
    scheduler.model = SimpleNamespace(config=_ModelConfig(), layers=[])
    scheduler._set_model_info_for_monitor()
    scheduler._prefill_transient_tracker = None
    baseline = scheduler._predicted_chunk_transient(512, cached)
    reserve = 225 * 1024**2
    scheduler.model._language_model = SimpleNamespace(
        _omlx_prefill_scratch_bytes=reserve, _omlx_prefill_scratch_min_tokens=512
    )
    scheduler._set_model_info_for_monitor()

    assert scheduler._predicted_chunk_transient(512, cached) == pytest.approx(
        baseline + reserve * Scheduler._PREFILL_TRANSIENT_SAFETY
    )
    headroom = baseline + reserve / 2
    fitting = scheduler._largest_fitting_prefill_chunk(
        4096, 32, headroom, cached, gathered_core=False
    )
    assert fitting == 480
    assert scheduler._predicted_chunk_transient(fitting, cached) <= headroom
    assert scheduler._predicted_chunk_transient(fitting + 32, cached) > headroom


def test_preflight_charges_observed_max_transient():
    """A session's observed max chunk transient converts a would-be
    mid-prefill abort into an upfront 400."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    # Keep the safety cap out of the way so the hard limit drives.
    scheduler._memory_abort_limit_bytes = 10**18

    patches = (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    )
    with patches[0], patches[1]:
        est = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
    assert est is not None
    scheduler._memory_hard_limit_bytes = int(est.estimated) + 1

    with patches[0], patches[1]:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)  # fits

    scheduler._prefill_transient_tracker._dense_history.observed_max_bytes = (
        est.transient + 2 * 1024**3
    )
    with patches[0], patches[1], pytest.raises(PrefillMemoryExceededError):
        scheduler.preflight_or_raise(num_prompt_tokens=32768)


def test_admission_compares_against_hard_watermark():
    """The enforcer kills at the watermark, so admission must not admit
    into the watermark..hard-limit band."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_abort_limit_bytes = 10**18  # keep safety cap out

    patches = (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    )
    with patches[0], patches[1]:
        est = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
    assert est is not None

    # Watermark unset: falls back to the hard limit, request fits.
    scheduler._memory_hard_limit_bytes = int(est.estimated) + 1
    scheduler._memory_hard_watermark_bytes = 0
    with patches[0], patches[1]:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)

    # Watermark below the estimate: the same request is now an upfront 400.
    scheduler._memory_hard_watermark_bytes = int(est.estimated) - 1
    with patches[0], patches[1], pytest.raises(PrefillMemoryExceededError) as ei:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)
    assert ei.value.limit_bytes == int(est.estimated) - 1

    # Watermark above the estimate: admitted again.
    scheduler._memory_hard_watermark_bytes = int(est.estimated) + 1
    with patches[0], patches[1]:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)


def test_admission_plans_against_the_prefill_headroom_line():
    """A final KV above hard * headroom runs its tail at the floor chunk and
    dies in the watermark band, so admission stops at that line."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_abort_limit_bytes = 10**18  # keep safety cap out

    patches = (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    )
    with patches[0], patches[1]:
        est = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
    hard = int(est.estimated) + 100 * 1024**2
    scheduler._memory_hard_limit_bytes = hard
    scheduler._memory_hard_watermark_bytes = hard

    scheduler._prefill_headroom_safety = 0.9
    with patches[0], patches[1], pytest.raises(PrefillMemoryExceededError) as ei:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)
    assert ei.value.limit_bytes == int(hard * 0.9)

    scheduler._prefill_headroom_safety = 1.0
    with patches[0], patches[1]:
        scheduler.preflight_or_raise(num_prompt_tokens=32768)


def test_resumed_prefill_is_not_readmitted_against_the_full_prompt():
    """A request paused mid-prefill for eviction resumes its own prefill."""
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_hard_limit_bytes = 1
    req = _make_request(65536)
    req.cached_tokens = 16384
    req.prompt_cache = [object()]
    req._prefill_resumed = True
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        assert scheduler._preflight_memory_check(req) is None
        # One-shot: a later admission of the same request is checked again.
        assert scheduler._preflight_memory_check(req) is not None


def _qwen4_prefill_profile():
    from omlx.memory_monitor import make_prefill_memory_profile

    return make_prefill_memory_profile(
        SimpleNamespace(
            model_type="qwen4_exp",
            num_hidden_layers=48,
            num_attention_heads=24,
            num_key_value_heads=2,
            head_dim=256,
            indexer_n_heads=4,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            full_attention_interval=4,
            layer_types=None,
        ),
        compute_dtype_size=2,
    )


def _attach_qwen4_profile(scheduler: Scheduler) -> None:
    profile = _qwen4_prefill_profile()
    scheduler.memory_monitor.set_model_info(
        num_layers=48,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2,
        num_attention_heads=24,
        compute_dtype_size=2,
        prefill_memory_profile=profile,
    )


def test_qwen4_admission_prices_the_gathered_route():
    scheduler = _make_scheduler()
    _attach_qwen4_profile(scheduler)
    current = 147 * 1024**3
    est = scheduler._admission_estimate(
        num_prompt_tokens=233_472,
        cached_tokens=0,
        current=current,
    )
    assert est is not None
    assert est.kv_exact > 0
    assert est.transient == int(
        scheduler._admission_transient_bound(
            est.floor_chunk, est.kv_len, gathered_core=True
        )
    )


def test_qwen4_pricing_tracks_execution_route():
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        QSAKVCache,
        QSAQuantizedKVCache,
    )

    scheduler = _make_scheduler()
    _attach_qwen4_profile(scheduler)
    route = scheduler._qwen4_text_gathered_pricing

    assert route(query_tokens=2048, cache_tokens=0) is False
    assert route(query_tokens=2048, cache_tokens=2048) is True
    assert route(query_tokens=15, cache_tokens=2048) is False
    assert route(query_tokens=16, cache_tokens=2048) is True

    assert route(
        query_tokens=32, cache_tokens=2048, prompt_cache=[QSAKVCache()]
    ) is True
    assert route(
        query_tokens=32, cache_tokens=2048, prompt_cache=[QSAQuantizedKVCache()]
    ) is True


def test_qwen4_preflight_doors_admit_at_the_gathered_price():
    scheduler = _make_scheduler()
    _attach_qwen4_profile(scheduler)
    scheduler._prefill_memory_guard = True
    current = 147 * 1024**3
    est = scheduler._admission_estimate(
        num_prompt_tokens=233_472,
        cached_tokens=0,
        current=current,
    )
    assert est is not None
    scheduler._memory_hard_limit_bytes = current + est.estimated
    scheduler._memory_abort_limit_bytes = 10**18
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=current),
        patch("omlx.scheduler.get_phys_footprint", return_value=current),
    ):
        scheduler.preflight_or_raise(num_prompt_tokens=233_472)
        assert (
            scheduler.preflight_eviction_request(num_prompt_tokens=233_472)
            is None
        )


def test_qwen4_image_request_preflight_admits_at_gathered_price():
    scheduler = _make_scheduler()
    _attach_qwen4_profile(scheduler)
    scheduler._prefill_memory_guard = True
    current = 147 * 1024**3
    est = scheduler._admission_estimate(
        num_prompt_tokens=233_472,
        cached_tokens=0,
        current=current,
    )
    assert est is not None
    scheduler._memory_hard_limit_bytes = current + est.estimated
    scheduler._memory_abort_limit_bytes = 10**18
    request = _make_request(233_472)
    request.vlm_inputs_embeds = object()
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=current),
        patch("omlx.scheduler.get_phys_footprint", return_value=current),
    ):
        rejection = scheduler._preflight_memory_check(request)
    assert rejection is None


@pytest.mark.parametrize(
    "hard,abort,usage,reclaimed,raises,reclaims",
    [
        (200, 300, 250, 250, False, 0),  # Dynamic hard limit is not the abort cap.
        (400, 300, 300, 300, False, 0),  # At the physical cap is allowed.
        (400, 300, 301, 300, False, 1),  # Reclaim restores the physical bound.
        (400, 300, 301, 301, True, 1),
        (200, 0, 201, 201, True, 1),  # Before propagation, use the hard limit.
    ],
)
def test_post_prefill_guard_uses_stable_physical_cap(
    hard, abort, usage, reclaimed, raises, reclaims
):
    scheduler = SimpleNamespace(
        _memory_limit_bytes=100,
        _memory_hard_limit_bytes=hard,
        _memory_abort_limit_bytes=abort,
        _prefill_speed_priority=False,
        _current_usage_bytes=MagicMock(return_value=usage),
        _reclaim_prefill_headroom=MagicMock(return_value=reclaimed),
    )

    def check():
        Scheduler._check_post_prefill_memory(
            scheduler,
            request_id="row",
            chunk_tokens=4,
            processed_tokens=4,
            total_tokens=8,
            loop_label="test",
        )

    if raises:
        with pytest.raises(RuntimeError, match="Memory limit exceeded.*after reclaim"):
            check()
    else:
        check()
    assert scheduler._reclaim_prefill_headroom.call_count == reclaims


def test_hot_cache_credit_is_not_reduced_by_the_new_prefill_kv():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_abort_limit_bytes = 10**18
    scheduler._prefill_abort_margin = 1.0
    scheduler._prefill_headroom_safety = 1.0
    with (
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        patch("omlx.scheduler.get_phys_footprint", return_value=0),
    ):
        est = scheduler._admission_estimate(
            num_prompt_tokens=32768, cached_tokens=0, current=0
        )
        held = est.kv_exact
        scheduler._memory_hot_cache_reserved_bytes = held
        scheduler.config.hot_cache_budget = SimpleNamespace(
            total_bytes=held, releasable_bytes=lambda protected: held
        )
        scheduler._memory_hard_limit_bytes = est.estimated - held
        scheduler._memory_hard_watermark_bytes = est.estimated - held
        scheduler.preflight_or_raise(num_prompt_tokens=32768)


def test_route_preflight_lends_offload_slots_to_the_transient_only():
    scheduler = _make_scheduler()
    scheduler._prefill_memory_guard = True
    scheduler._memory_abort_limit_bytes = 10**18
    scheduler._current_usage_bytes = MagicMock(return_value=0)
    est = scheduler._admission_estimate(
        num_prompt_tokens=32768, cached_tokens=0, current=0
    )
    assert est.transient > 0
    scheduler._memory_hard_limit_bytes = est.kv_exact
    scheduler._memory_hard_watermark_bytes = est.kv_exact
    scheduler.moe_offload_releasable = lambda: est.estimated
    scheduler.preflight_or_raise(num_prompt_tokens=32768)
    scheduler._memory_hard_watermark_bytes = est.kv_exact - 1
    with pytest.raises(PrefillMemoryExceededError):
        scheduler.preflight_or_raise(num_prompt_tokens=32768)
