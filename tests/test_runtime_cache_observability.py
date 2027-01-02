# SPDX-License-Identifier: Apache-2.0
"""Tests for the admin runtime cache observability builder (#2396)."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from omlx.admin import routes as admin_routes
from omlx.api.thinking import ThinkingBudgetProcessor
from omlx.settings import GlobalSettings


def _global_settings(tmp_path):
    cache_dir = tmp_path / "ssd_cache"
    return SimpleNamespace(
        base_path=tmp_path,
        cache=SimpleNamespace(
            ssd_cache_max_size="auto",
            get_ssd_cache_dir=lambda base_path: cache_dir,
            is_ssd_cache_dir_unavailable=lambda: False,
            get_ssd_cache_max_size_bytes=lambda base_path: 0,
        ),
    )


class _Pool:
    def __init__(self, engine, model_id="model-a"):
        self._entries = {model_id: SimpleNamespace(engine=engine)}
        self._model_id = model_id

    def get_status(self):
        return {"models": [{"id": self._model_id, "loaded": True}]}


def _build(pool, tmp_path):
    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        return admin_routes._build_runtime_cache_observability(
            _global_settings(tmp_path)
        )


def test_dflash_engine_stats_populate_model_row(tmp_path):
    """An engine without an AsyncEngineCore contributes its own runtime
    cache stats through get_runtime_cache_stats()."""

    class Engine:
        scheduler = None

        def get_runtime_cache_stats(self):
            return {
                "ssd_cache": {
                    "num_files": 3,
                    "total_size_bytes": 300,
                    "max_size_bytes": 1000,
                    "hot_cache_max_bytes": 2048,
                    "hot_cache_size_bytes": 512,
                    "hot_cache_entries": 2,
                },
                "cache_rates": {"cumulative": {"prefix_hits": 5}},
            }

    payload = _build(_Pool(Engine()), tmp_path)

    assert len(payload["models"]) == 1
    row = payload["models"][0]
    assert row["num_files"] == 3
    assert row["total_size_bytes"] == 300
    assert row["hot_cache_max_bytes"] == 2048
    assert row["hot_cache_size_bytes"] == 512
    assert row["hot_cache_entries"] == 2
    assert row["cache_rates"] == {"cumulative": {"prefix_hits": 5}}
    # Aggregates drive the RAM chip visibility in the dashboard.
    assert payload["hot_cache_max_bytes"] == 2048
    assert payload["hot_cache_size_bytes"] == 512
    assert payload["hot_cache_entries"] == 2
    assert payload["total_num_files"] == 3
    assert payload["disk_max_bytes"] == 1000


def test_scheduler_property_resolved_without_async_core(tmp_path):
    """DFlash fallback mode: the fallback engine's scheduler is reachable
    through the engine's ``scheduler`` property."""

    class Engine:
        scheduler = SimpleNamespace(
            get_ssd_cache_stats=lambda: {
                "ssd_cache": {
                    "num_files": 1,
                    "total_size_bytes": 100,
                    "max_size_bytes": 0,
                    "hot_cache_max_bytes": 0,
                    "hot_cache_size_bytes": 0,
                    "hot_cache_entries": 0,
                },
            },
        )

    payload = _build(_Pool(Engine()), tmp_path)

    assert len(payload["models"]) == 1
    assert payload["models"][0]["num_files"] == 1


def test_scheduler_gdn_and_ssd_observability_is_mapped_to_model_row(tmp_path):
    class Engine:
        scheduler = SimpleNamespace(
            get_ssd_cache_stats=lambda: {
                "block_size": 2048,
                "indexed_blocks": 84,
                "prefix_cache": {
                    "block_size": 2048,
                    "gdn_checkpoint_loads": 3,
                    "gdn_checkpoint_walkbacks": 2,
                    "gdn_last_restore": {
                        "chosen_endpoint_tokens": 169984,
                        "checkpoint_load_latency_ms": 12.5,
                        "walkback_blocks": 2,
                        "source_block_hash": "0123456789abcdef",
                    },
                },
                "gdn_staging": {
                    "pending_bytes": 7,
                    "pending_peak_bytes": 19,
                    "backpressure_ms": 2.5,
                    "state_dtype": "rht_int8",
                    "state_dequantizations": 48,
                    "encode_failures": 1,
                    "decode_failures": 3,
                    "capability_fallbacks": 5,
                    "legacy_fp32_fallbacks": 2,
                    "sidecar_count": 84,
                    "sidecar_size_bytes": 4096,
                },
                "boundary_snapshots": {
                    "capture_attempts": 5,
                    "captures": 4,
                    "override_misses": 1,
                    "reasons": {"cache_offset_mismatch": 1},
                    "last_event": {
                        "event": "capture_skipped",
                        "reason": "cache_offset_mismatch",
                    },
                },
                "last_prefix_lookup": {
                    "request_id": "lookup-a",
                    "prompt_tokens": 20000,
                    "reused_kv_tokens": 16384,
                    "reprefill_tokens": 3616,
                    "common_prefix_tokens": 18000,
                    "unreused_common_prefix_tokens": 1616,
                    "block_size": 2048,
                },
                "ssd_cache": {
                    "num_files": 84,
                    "total_size_bytes": 5000,
                    "max_size_bytes": 10000,
                    "saves": 9,
                    "saves_persisted": 8,
                    "loads": 6,
                    "errors": 1,
                    "hot_cache_hits": 4,
                    "hot_cache_promotions": 2,
                    "hot_cache_max_bytes": 2048,
                    "hot_cache_size_bytes": 512,
                    "hot_cache_entries": 2,
                },
            },
        )

    row = _build(_Pool(Engine()), tmp_path)["models"][0]

    assert row["gdn_checkpoint_loads"] == 3
    assert row["gdn_checkpoint_walkbacks"] == 2
    assert row["gdn_last_restore"] == {
        "chosen_endpoint_tokens": 169984,
        "checkpoint_load_latency_ms": 12.5,
        "walkback_blocks": 2,
        "source_block_hash": "0123456789abcdef",
    }
    assert row["gdn_staging"] == {
        "pending_bytes": 7,
        "pending_peak_bytes": 19,
        "backpressure_ms": 2.5,
        "state_dtype": "rht_int8",
        "state_dequantizations": 48,
        "encode_failures": 1,
        "decode_failures": 3,
        "capability_fallbacks": 5,
        "legacy_fp32_fallbacks": 2,
        "sidecar_count": 84,
        "sidecar_size_bytes": 4096,
    }
    assert row["saves_persisted"] == 8
    assert row["loads"] == 6
    assert row["errors"] == 1
    assert row["hot_cache_hits"] == 4
    assert row["boundary_snapshots"]["capture_attempts"] == 5
    assert row["boundary_snapshots"]["reasons"] == {
        "cache_offset_mismatch": 1
    }
    assert row["last_prefix_lookup"]["reused_kv_tokens"] == 16384
    assert row["last_prefix_lookup"]["unreused_common_prefix_tokens"] == 1616


def test_engine_returning_none_stats_is_skipped(tmp_path):
    class Engine:
        scheduler = None

        def get_runtime_cache_stats(self):
            return None

    payload = _build(_Pool(Engine()), tmp_path)

    assert payload["models"] == []
    assert payload["hot_cache_max_bytes"] == 0


def test_unavailable_ssd_cache_dir_reports_ssd_cache_off(tmp_path):
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("")
    settings = GlobalSettings(base_path=tmp_path / "omlx")
    settings.cache.ssd_cache_dir = str(not_a_dir / "cache")
    settings.ensure_directories()

    pool = SimpleNamespace(get_status=lambda: {"models": []})
    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        payload = admin_routes._build_runtime_cache_observability(settings)

    assert payload["ssd_cache_unavailable"] is True
    assert payload["response_state_dir"] == ""
    # The auto limit would otherwise follow the free space of a parent disk.
    assert payload["disk_max_bytes"] == 0


# Live MTP observability: detached Python counters only, never model evaluation.
import asyncio
import concurrent.futures
import json
import threading
import unittest
from omlx.mtp_telemetry import MTPObserver


class TestRuntimeMTPTelemetry(unittest.TestCase):
    def stats(self, cycles=10):
        class Stats:
            pass
        value = Stats()
        value.cycles = cycles
        value.accepts = cycles * 2
        value.rejects = 0
        value.depth_drafted = [cycles, cycles]
        value.depth_accepted = [cycles, cycles]
        value.copy_cycles = 1
        value.copy_drafted = 2
        value.copy_accepted = 1
        value.backbone_ms = 1.5
        value.queue = "private prompt and token ids must never be copied"
        return value

    def generation(self, stats):
        state = SimpleNamespace(stats=stats, uid="private-request-id", queue="private text")
        return SimpleNamespace(_omlx_mtp_state=state)

    def test_numeric_detached_snapshot_and_no_identifiers(self):
        stats = self.stats()
        snap = MTPObserver().snapshot_generation(self.generation(stats))
        stats.depth_drafted[0] = 999
        self.assertEqual(snap["active_segment_sum"]["depth_drafted"], [10, 10])
        self.assertEqual(snap["segments"][0]["counters"]["accepts"], 20)
        self.assertNotIn("private", json.dumps(snap))
        self.assertNotIn("uid", json.dumps(snap))
        self.assertNotIn("queue", json.dumps(snap))

    def test_replacement_is_new_epoch_even_when_counters_are_higher(self):
        observer = MTPObserver()
        a, b = self.stats(10), self.stats(20)
        one = observer.snapshot_generation(self.generation(a))
        two = observer.snapshot_generation(self.generation(b))
        self.assertNotEqual(one["segments"][0]["epoch"], two["segments"][0]["epoch"])
        self.assertNotEqual(one["aggregate_epoch"], two["aggregate_epoch"])
        self.assertEqual(two["active_segment_sum"]["cycles"], 20)

    def test_counter_decrease_in_place_starts_new_segment(self):
        observer = MTPObserver()
        stats = self.stats()
        first = observer.snapshot_generation(self.generation(stats))
        same = observer.snapshot_generation(self.generation(stats))
        self.assertEqual(first["segments"][0]["epoch"], same["segments"][0]["epoch"])
        stats.cycles = 1
        reset = observer.snapshot_generation(self.generation(stats))
        self.assertNotEqual(first["segments"][0]["epoch"], reset["segments"][0]["epoch"])
        self.assertEqual(reset["active_segment_sum"]["cycles"], 1)

    def test_batch_precedence_deduplicates_singleton_alias(self):
        stats = self.stats()
        generation = self.generation(stats)
        generation._omlx_mtp_batch_state = SimpleNamespace(states={123: generation._omlx_mtp_state})
        snap = MTPObserver().snapshot_generation(generation)
        self.assertEqual(len(snap["segments"]), 1)
        self.assertEqual(snap["active_segment_sum"]["cycles"], 10)

    def test_empty_and_other_engines_are_absent(self):
        observer = MTPObserver()
        self.assertIsNone(observer.snapshot_generation(None))
        self.assertIsNone(observer.snapshot_generation(SimpleNamespace()))
        self.assertIsNone(observer.snapshot_scheduler(SimpleNamespace()))

    def test_nonprimitive_fields_are_not_coerced_or_evaluated(self):
        class Forbidden:
            def __float__(self):
                raise AssertionError("must not coerce")
            def item(self):
                raise AssertionError("must not evaluate")
            def tolist(self):
                raise AssertionError("must not evaluate")
        stats = self.stats()
        stats.backbone_ms = Forbidden()
        stats.depth_drafted = Forbidden()
        result = MTPObserver().snapshot_generation(self.generation(stats))
        self.assertNotIn("backbone_ms", result["active_segment_sum"])
        self.assertNotIn("depth_drafted", result["active_segment_sum"])

    def test_policy_is_current_gauges_without_eligibility_calls(self):
        policy = SimpleNamespace(cur=2, max_depth=3, depth_limit=3, remaining=128,
            decisions=0, fixed=False, uids=("private",), score=lambda: self.fail("eligibility call"))
        generation = self.generation(self.stats())
        generation._omlx_mtp_batch_policy = policy
        result = MTPObserver().snapshot_generation(generation)
        self.assertEqual(result["policy"]["cur"], 2)
        self.assertEqual(result["policy"]["remaining"], 128)
        self.assertNotIn("private", json.dumps(result))

    def test_collector_uses_core_executor_and_does_not_read_generation_on_loop(self):
        stats = self.stats()
        generation = self.generation(stats)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            owner = executor.submit(threading.get_ident).result()
            class Scheduler:
                @property
                def batch_generator(self):
                    assert threading.get_ident() == owner
                    return SimpleNamespace(_generation_batch=generation)
            class Core:
                pass
            core = Core()
            core._mlx_executor = executor
            with patch.object(admin_routes, "_iter_loaded_scheduler_records",
                    return_value=iter([("private-model", Scheduler(), core)])):
                result = asyncio.run(admin_routes._build_runtime_mtp_observability())
        self.assertEqual(len(result["engines"]), 1)
        self.assertEqual(result["engines"][0]["active_segment_sum"]["cycles"], 10)
        self.assertNotIn("private-model", json.dumps(result))

    def test_closed_executor_degrades_without_stats_failure(self):
        class Core:
            pass
        core = Core()
        core._mlx_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        core._mlx_executor.shutdown()
        with patch.object(admin_routes, "_iter_loaded_scheduler_records",
                return_value=iter([("private-model", SimpleNamespace(), core)])):
            result = asyncio.run(admin_routes._build_runtime_mtp_observability())
        self.assertEqual(result["unavailable_engines"], 1)
        self.assertEqual(result["engines"], [])

    def test_no_loaded_engine_retains_optional_absence(self):
        with patch.object(admin_routes, "_iter_loaded_scheduler_records", return_value=iter([])):
            self.assertIsNone(asyncio.run(admin_routes._build_runtime_mtp_observability()))

    def test_new_observer_context_cannot_reuse_previous_epoch_tuple(self):
        stats = self.stats()
        first = MTPObserver().snapshot_generation(self.generation(stats))
        second = MTPObserver().snapshot_generation(self.generation(stats))
        self.assertNotEqual(first.get("observer_epoch"), second.get("observer_epoch"))

    def test_unexpected_snapshot_failure_is_generic_unavailable(self):
        class Core:
            pass
        class Scheduler:
            @property
            def batch_generator(self):
                raise ValueError("private internal detail")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            core = Core()
            core._mlx_executor = executor
            with patch.object(admin_routes, "_iter_loaded_scheduler_records",
                    return_value=iter([("private-model", Scheduler(), core)])):
                result = asyncio.run(admin_routes._build_runtime_mtp_observability())
        self.assertEqual(result["unavailable_engines"], 1)
        self.assertNotIn("private", json.dumps(result))

    def test_busy_executor_wait_is_bounded_and_queued_copy_cancels(self):
        import time
        class Core:
            pass
        blocker = threading.Event()
        entered = threading.Event()
        calls = []
        class Scheduler:
            @property
            def batch_generator(self):
                calls.append(True)
                return None
        def hold():
            entered.set()
            blocker.wait(2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            core = Core()
            core._mlx_executor = executor
            executor.submit(hold)
            self.assertTrue(entered.wait(1))
            started = time.monotonic()
            try:
                with patch.object(admin_routes, "_iter_loaded_scheduler_records",
                        return_value=iter([("private-model", Scheduler(), core)])):
                    result = asyncio.run(admin_routes._build_runtime_mtp_observability())
            finally:
                blocker.set()
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(result["unavailable_engines"], 1)
        self.assertEqual(calls, [])

    def call_stats(self, **kwargs):
        import sys
        from unittest.mock import AsyncMock
        collector = AsyncMock(return_value={"engines": [], "unavailable_engines": 0})
        metrics = SimpleNamespace(get_snapshot=lambda **kw: {"existing_metric": 7})
        modules = {
            "omlx.server": SimpleNamespace(resolve_model_id=lambda value: "canonical"),
            "omlx.server_metrics": SimpleNamespace(get_server_metrics=lambda: metrics),
            "omlx.utils.install": SimpleNamespace(get_cli_prefix=lambda: "omlx"),
        }
        with patch.dict(sys.modules, modules), \
                patch.object(admin_routes, "_get_global_settings", return_value=None), \
                patch.object(admin_routes, "_build_active_models_data", return_value={"models": []}), \
                patch.object(admin_routes, "_build_runtime_cache_observability", return_value={"models": []}), \
                patch.object(admin_routes, "_get_engine_info", return_value=[]), \
                patch.object(admin_routes, "_build_runtime_mtp_observability", collector):
            result = asyncio.run(admin_routes.get_server_stats(is_admin=True, **kwargs))
        return result, collector

    def test_stats_default_response_does_not_invoke_mtp_collector(self):
        result, collector = self.call_stats()
        collector.assert_not_awaited()
        self.assertEqual(result, {"existing_metric": 7, "scheme": "http", "host": "127.0.0.1",
            "port": 8000, "api_key_set": False, "cli_prefix": "omlx", "engines": [],
            "active_models": {"models": []}, "runtime_cache": {"models": []}})

    def test_stats_explicit_include_mtp_invokes_collector(self):
        result, collector = self.call_stats(model="alias", include_mtp=True)
        collector.assert_awaited_once_with(model_filter="canonical")
        self.assertEqual(result["runtime_mtp"], {"engines": [], "unavailable_engines": 0})


class TestRuntimeRequestControls(unittest.TestCase):
    def request(self, budget=4096, max_tokens=262144, uid=None):
        return SimpleNamespace(
            sampling_params=SimpleNamespace(thinking_budget=budget, max_tokens=max_tokens),
            batch_uid=uid, requeue_row_state=None, needs_think_prefix=False,
            prompt="private prompt", output_text="private output", request_id="private-id")

    def scheduler(self, active=(), waiting=(), generation=None, prefilling=()):
        return SimpleNamespace(running={i: r for i, r in enumerate(active)},
            waiting=deque(waiting), prefilling=deque(prefilling),
            batch_generator=SimpleNamespace(_generation_batch=generation))

    def processor(self, budget=4096, count=12):
        value = ThinkingBudgetProcessor([42], budget, think_start_token_ids=[41])
        value._thinking_tokens = count
        return value

    def generation(self, uids, rows):
        return SimpleNamespace(uids=uids, logits_processors=rows)

    def controls(self, scheduler, observer=None):
        return (observer or MTPObserver()).snapshot_scheduler(scheduler)["request_controls"]

    def test_resolved_limits_preserve_large_zero_unset_and_queue_separation(self):
        active = self.request(uid=31)
        large = self.request(32768, 65536, uid=32)
        zero = self.request(0, 512)
        unset = self.request(None, 256)
        scheduler = self.scheduler([active, large], [zero, unset], prefilling=[active])
        result = self.controls(scheduler)
        self.assertEqual(result["active"]["request_count"], 2)
        self.assertEqual(result["waiting"]["request_count"], 2)
        self.assertEqual(result["active"]["resolved_sampling"], [
            {"thinking_budget": 4096, "max_tokens": 262144, "count": 1},
            {"thinking_budget": 32768, "max_tokens": 65536, "count": 1}])
        self.assertEqual(result["waiting"]["resolved_sampling"], [
            {"thinking_budget": None, "max_tokens": 256, "count": 1},
            {"thinking_budget": 0, "max_tokens": 512, "count": 1}])
        self.assertEqual(result["thinking_activation"], "unavailable_not_retained")

    def test_actual_processor_state_is_detached_without_private_fields(self):
        processor = self.processor()
        processor.snapshot_state = lambda: self.fail("must not copy token state")
        scheduler = self.scheduler([self.request(uid=31)],
            generation=self.generation([31], [[processor]]))
        result = self.controls(scheduler)
        state = result["active"]["processor_states"][0]
        self.assertEqual(state, {"budget": 4096, "thinking_tokens": 12,
            "in_thinking": True, "forcing": False, "done": False,
            "waiting_utf8": False, "count": 1})
        processor._thinking_tokens = 13
        self.assertEqual(state["thinking_tokens"], 12)
        encoded = json.dumps(result)
        for forbidden in ("private", "request_id", "uid", "token_ids", "force_sequence"):
            self.assertNotIn(forbidden, encoded)

    def test_empty_row_is_distinct_from_unavailable_and_not_disabled(self):
        scheduler = self.scheduler([self.request(uid=31), self.request(uid=32)],
            [self.request()], generation=self.generation([31], [[]]))
        result = self.controls(scheduler)
        self.assertEqual(result["active"]["processor_requests"], {
            "attached": 0, "saved_requeue": 0, "no_budget_processor": 1,
            "not_attached_waiting": 0, "unavailable": 1})
        self.assertEqual(result["waiting"]["processor_requests"]["not_attached_waiting"], 1)
        self.assertEqual(result["thinking_activation"], "unavailable_not_retained")

    def test_processor_rows_follow_uid_mapping_and_reject_misaligned_lists(self):
        low, high = self.processor(4096, 12), self.processor(32768, 20)
        scheduler = self.scheduler([self.request(uid=31)],
            generation=self.generation([32, 31], [[high], [low]]))
        result = self.controls(scheduler)
        self.assertEqual(result["active"]["processor_states"][0]["budget"], 4096)
        scheduler.batch_generator._generation_batch.logits_processors.pop()
        result = self.controls(scheduler)
        self.assertEqual(result["active"]["processor_requests"]["unavailable"], 1)
        self.assertEqual(result["active"]["processor_states"], [])

    def test_waiting_requeue_state_is_separate_from_generation_attachment(self):
        request = self.request()
        request.requeue_row_state = (object(), [self.processor()], object())
        result = self.controls(self.scheduler(waiting=[request]))
        self.assertEqual(result["waiting"]["processor_requests"]["saved_requeue"], 1)
        self.assertEqual(result["waiting"]["processor_requests"]["attached"], 0)
        self.assertEqual(result["waiting"]["processor_states"][0]["thinking_tokens"], 12)

    def test_malformed_waiting_row_is_unavailable_not_unattached(self):
        request = self.request(uid=31)
        result = self.controls(self.scheduler(waiting=[request],
            generation=self.generation([31], [])))
        self.assertEqual(result["waiting"]["processor_requests"]["unavailable"], 1)
        self.assertEqual(result["waiting"]["processor_requests"]["not_attached_waiting"], 0)
        self.assertFalse(result["processor_epoch_continuity_available"])

    def test_budget_like_object_is_not_mistaken_for_actual_processor(self):
        fake = SimpleNamespace(**self.processor().__dict__)
        result = self.controls(self.scheduler([self.request(uid=31)],
            generation=self.generation([31], [[fake]])))
        self.assertEqual(result["active"]["processor_requests"]["no_budget_processor"], 1)
        self.assertEqual(result["active"]["processor_states"], [])

    def test_counter_decrease_and_reentry_start_new_processor_set_epoch(self):
        observer = MTPObserver()
        processor = self.processor()
        scheduler = self.scheduler([self.request(uid=31)],
            generation=self.generation([31], [[processor]]))
        first = self.controls(scheduler, observer)["processor_set_epoch"]
        processor._thinking_tokens = 15
        self.assertEqual(self.controls(scheduler, observer)["processor_set_epoch"], first)
        processor._thinking_tokens = 0
        reset = self.controls(scheduler, observer)["processor_set_epoch"]
        self.assertGreater(reset, first)
        processor._done, processor._in_thinking = True, False
        ended = self.controls(scheduler, observer)["processor_set_epoch"]
        processor._done, processor._in_thinking = False, True
        self.assertGreater(self.controls(scheduler, observer)["processor_set_epoch"], ended)

    def test_replacement_and_removal_start_new_epochs_without_identifiers(self):
        observer = MTPObserver()
        scheduler = self.scheduler([self.request(uid=31)],
            generation=self.generation([31], [[self.processor()]]))
        first = self.controls(scheduler, observer)["processor_set_epoch"]
        scheduler.batch_generator._generation_batch.logits_processors = [[self.processor()]]
        second = self.controls(scheduler, observer)["processor_set_epoch"]
        self.assertGreater(second, first)
        scheduler.batch_generator._generation_batch.logits_processors = [[]]
        self.assertGreater(self.controls(scheduler, observer)["processor_set_epoch"], second)

    def test_nonprimitive_fields_are_unavailable_without_coercion_or_calls(self):
        class Forbidden:
            def __int__(self):
                raise AssertionError("must not coerce")
            def __float__(self):
                raise AssertionError("must not coerce")
            def item(self):
                raise AssertionError("must not evaluate")
        request = self.request(uid=31)
        request.sampling_params.thinking_budget = Forbidden()
        processor = self.processor()
        processor._budget = Forbidden()
        result = self.controls(self.scheduler([request],
            generation=self.generation([31], [[processor]])))
        self.assertEqual(result["active"]["unavailable_sampling_count"], 1)
        self.assertEqual(result["active"]["unavailable_processor_states"], 1)
        self.assertEqual(result["active"]["processor_states"], [])

    def test_empty_known_queues_and_unknown_containers_are_not_confused(self):
        self.assertEqual(self.controls(self.scheduler())["active"]["request_count"], 0)
        scheduler = self.scheduler()
        scheduler.running = object()
        result = self.controls(scheduler)
        self.assertFalse(result["active"]["available"])
        self.assertTrue(result["waiting"]["available"])

    def test_collector_returns_controls_without_mtp_on_owning_executor(self):
        class Core:
            pass
        scheduler = self.scheduler(waiting=[self.request(32768, 65536)])
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            owner = executor.submit(threading.get_ident).result()
            class Scheduler:
                running = property(lambda self: self.fail())
                @property
                def batch_generator(self):
                    assert threading.get_ident() == owner
                    return scheduler.batch_generator
            wrapped = Scheduler()
            wrapped.__dict__.update(scheduler.__dict__)
            core = Core()
            core._mlx_executor = executor
            with patch.object(admin_routes, "_iter_loaded_scheduler_records",
                    return_value=iter([("private-model", wrapped, core)])):
                result = asyncio.run(admin_routes._build_runtime_mtp_observability())
        self.assertEqual(result["engines"][0]["request_controls"]["waiting"]["resolved_sampling"],
            [{"thinking_budget": 32768, "max_tokens": 65536, "count": 1}])
        self.assertNotIn("private", json.dumps(result))
