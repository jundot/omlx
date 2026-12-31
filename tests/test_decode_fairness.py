# SPDX-License-Identifier: Apache-2.0
"""
Tests for decode fairness (SchedulerConfig.decode_fairness).

While decodes run (own engine or another engine on the shared GPU),
prefill is force-chunked, chunks are capped, and each chunk accrues a
decode time debt that must be repaid before the next chunk runs.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

import omlx.admin.routes as admin_routes
import omlx.server as server
from omlx.decode_activity import get_decode_activity
from omlx.scheduler import (
    _CONTENDED_PREFILL_CHUNK,
    Scheduler,
    SchedulerConfig,
    SchedulerOutput,
    _ChunkYield,
)
from omlx.settings import GlobalSettings


@pytest.fixture(autouse=True)
def _quiet_decode_activity():
    from omlx.prefill_progress import get_prefill_tracker

    get_decode_activity().clear()
    get_prefill_tracker().clear()
    yield
    get_decode_activity().clear()
    get_prefill_tracker().clear()


def _make_scheduler(**config_kwargs) -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        paged_cache_block_size=0,
        **config_kwargs,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    mock_bg = MagicMock()
    mock_bg.insert.return_value = [42]
    mock_bg.next_generated.return_value = iter([])
    scheduler.batch_generator = mock_bg
    scheduler._current_sampler_params = ()
    return scheduler


class TestPrefillGate:
    def test_open_when_fairness_disabled(self):
        s = _make_scheduler(decode_fairness=False)
        s.running = {"r1": MagicMock()}
        s._decode_time_owed_s = 1.0
        assert s._prefill_gate_open()

    def test_open_and_debt_reset_when_no_decode_running(self):
        s = _make_scheduler()
        s._decode_time_owed_s = 1.0
        assert s._prefill_gate_open()
        assert s._decode_time_owed_s == 0.0

    def test_closed_while_debt_outstanding(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._decode_time_owed_s = 0.5
        assert not s._prefill_gate_open()
        s._repay_decode_debt(0.2)
        assert not s._prefill_gate_open()
        s._repay_decode_debt(0.4)
        assert s._prefill_gate_open()

    def test_accrue_only_while_contended(self):
        s = _make_scheduler()
        s._accrue_decode_debt(0.5)
        assert s._decode_time_owed_s == 0.0
        assert s._prefill_hold_until == 0.0
        s.running = {"r1": MagicMock()}
        s._accrue_decode_debt(0.5)
        assert s._decode_time_owed_s > 0.0

    def test_accrue_sets_hold_deadline_for_other_engines(self):
        import time

        s = _make_scheduler()
        get_decode_activity().publish("other-engine", 1)
        s._accrue_decode_debt(0.5)
        assert s._decode_time_owed_s == 0.0
        assert s._prefill_hold_until > time.perf_counter()
        assert not s._prefill_gate_open()

    def test_hold_deadline_expires(self):
        import time

        s = _make_scheduler()
        s._prefill_hold_until = time.perf_counter() - 0.01
        assert s._prefill_gate_open()

    def test_shared_hold_blocks_other_prefillers(self):
        import time

        # Engine A accrues a hold; engine B (a different scheduler with no
        # local hold) must pause too, or B's chunks cover A's hold window.
        a = _make_scheduler()
        b = _make_scheduler()
        get_decode_activity().publish("victim-engine", 1)
        a._accrue_decode_debt(0.5)
        assert time.perf_counter() < a._prefill_hold_until
        assert not b._prefill_gate_open()
        assert b._prefill_hold_until == 0.0  # local stays untouched

    def test_shared_hold_keeps_max(self):
        import time

        reg = get_decode_activity()
        now = time.perf_counter()
        reg.extend_hold(now + 2.0)
        reg.extend_hold(now + 1.0)  # shorter deadline must not shrink it
        assert reg.hold_until() == pytest.approx(now + 2.0)
        reg.clear()
        assert reg.hold_until() == 0.0

    def test_accrue_noop_when_fairness_disabled(self):
        s = _make_scheduler(decode_fairness=False)
        s.running = {"r1": MagicMock()}
        s._accrue_decode_debt(0.5)
        assert s._decode_time_owed_s == 0.0


class TestContendedChunkCap:
    def test_no_cap_without_contention(self):
        s = _make_scheduler()
        assert s._contended_prefill_cap() == 0
        assert s._prefill_step_size_for_progress(0, 100000) == 2048

    def test_cap_with_own_running_decode(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        assert s._contended_prefill_cap() == _CONTENDED_PREFILL_CHUNK
        assert (
            s._prefill_step_size_for_progress(0, 100000)
            == _CONTENDED_PREFILL_CHUNK
        )

    def test_cap_with_other_engine_decoding(self):
        s = _make_scheduler()
        get_decode_activity().publish("other-engine", 1)
        assert s._contended_prefill_cap() == _CONTENDED_PREFILL_CHUNK

    def test_no_cap_when_fairness_disabled(self):
        s = _make_scheduler(decode_fairness=False)
        s.running = {"r1": MagicMock()}
        assert s._contended_prefill_cap() == 0

    def test_cap_never_grows_small_steps(self):
        s = _make_scheduler(prefill_step_size=256)
        s.running = {"r1": MagicMock()}
        assert s._prefill_step_size_for_progress(0, 100000) == 256


class TestQwen35PrefillFloor:
    """Qwen3.5/3.6 chunk floor (measured +3.2% prefill at 4k on the 27B)."""

    def test_floor_applies(self):
        s = _make_scheduler()
        s._qwen35_prefill_floor = 4096
        assert s._prefill_step_size_for_progress(0, 100000) == 4096

    def test_contended_cap_still_wins(self):
        s = _make_scheduler()
        s._qwen35_prefill_floor = 4096
        s.running = {"r1": MagicMock()}
        assert (
            s._prefill_step_size_for_progress(0, 100000)
            == _CONTENDED_PREFILL_CHUNK
        )

    def test_non_qwen_model_unaffected(self):
        s = _make_scheduler()
        assert s._qwen35_prefill_floor == 0
        assert s._prefill_step_size_for_progress(0, 100000) == 2048


class TestAdaptiveChunkCap:
    """Contended chunks are sized by stall time x measured prefill tps."""

    def test_fallback_before_first_measurement(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        assert s._contended_prefill_cap() == _CONTENDED_PREFILL_CHUNK

    def test_cap_derives_from_measured_prefill_tps(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        # 500ms stall target -> 500 tokens, floored to the 64-token grid.
        s._prefill_tps_best = 1000.0
        assert s._contended_prefill_cap() == 448

    def test_cap_stays_on_64_grid(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        # Keep scheduler chunk sizing stable even though model-specific native
        # kernels now handle partial tiles internally.
        for tps in (594.0, 733.0, 999.0, 1601.0, 5000.0):
            s._prefill_tps_best = tps
            assert s._contended_prefill_cap() % 64 == 0

    def test_cap_floors_for_slow_prefill(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._prefill_tps_best = 100.0
        assert s._contended_prefill_cap() == 256

    def test_cap_ceils_at_step_size_for_fast_prefill(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._prefill_tps_best = 100000.0
        assert s._contended_prefill_cap() == 2048

    def test_decode_rate_sampling_solo_vs_contended(self):
        from omlx.prefill_progress import get_prefill_tracker

        s = _make_scheduler()
        s._sample_decode_rate(10, 0.1)  # no prefill anywhere -> solo
        assert s._solo_decode_tps_ema == pytest.approx(100.0)
        assert s._contended_decode_tps_ema is None
        get_prefill_tracker().update("r", 10, 100, "m")
        s._sample_decode_rate(10, 0.2)  # prefill live -> contended
        assert s._contended_decode_tps_ema == pytest.approx(50.0)
        assert s._solo_decode_tps_ema == pytest.approx(100.0)

    def test_decode_rate_buckets_microsecond_steps(self):
        s = _make_scheduler()
        # MTP queue pops: absurd instantaneous rates must not leak into
        # the EMA until >=100ms of decode wall time accumulates.
        for _ in range(3):
            s._sample_decode_rate(1, 0.00005)
        assert s._solo_decode_tps_ema is None
        s._sample_decode_rate(4, 0.1)  # bucket now 7 tok / 0.10015s
        assert s._solo_decode_tps_ema == pytest.approx(7 / 0.10015, rel=0.01)

    def test_prefill_tps_best_only_ratchets_up(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._prefill_tps_best = 1000.0
        assert s._contended_prefill_cap() == 448
        # A contended (slower) measurement must not shrink the cap.
        s._prefill_tps_best = max(s._prefill_tps_best, 400.0)
        assert s._contended_prefill_cap() == 448


class TestConditionalChunkClear:
    def test_clears_when_fairness_disabled(self):
        s = _make_scheduler(decode_fairness=False)
        assert s._should_clear_after_chunk()

    def test_clears_without_contention(self):
        s = _make_scheduler()
        assert s._should_clear_after_chunk()

    @pytest.mark.parametrize(
        "bounds_pool, next_tokens, usage, clears",
        [
            (True, 512, 90, False),
            (True, 512, 110, True),
            (True, 0, 90, True),
            (False, 512, 90, True),
        ],
    )
    def test_lone_request_keeps_a_bounded_pool_while_the_next_chunk_fits(
        self, bounds_pool, next_tokens, usage, clears
    ):
        s = _make_scheduler()
        s.model.bounds_prefill_pool = bounds_pool
        s._current_usage_bytes = lambda: usage
        s._predicted_chunk_transient = lambda n, kv_len: 50
        with patch.object(Scheduler, "_prefill_peak_target", return_value=150):
            assert s._should_clear_after_chunk(next_tokens, 0) is clears
            s._memory_limit_bytes = usage - 1
            assert s._should_clear_after_chunk(next_tokens, 0)

    def test_clears_when_guard_off(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._memory_limit_bytes = 0
        assert s._should_clear_after_chunk()

    def test_skips_below_soft_watermark_under_contention(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._memory_limit_bytes = 100
        s._current_usage_bytes = lambda: 50
        assert not s._should_clear_after_chunk()

    def test_clears_at_soft_watermark(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._memory_limit_bytes = 100
        s._current_usage_bytes = lambda: 100
        assert s._should_clear_after_chunk()

    @pytest.mark.parametrize("usage, clears", [(99, False), (100, True)])
    def test_a_short_prompt_keeps_a_small_pool_below_the_soft_watermark(
        self, usage, clears
    ):
        s = _make_scheduler()
        s._memory_limit_bytes = 100
        s._current_usage_bytes = lambda: usage
        with patch("omlx.scheduler.mx.get_cache_memory", return_value=1):
            assert s._should_clear_prompt_pool(8) is clears


class TestStepGating:
    def test_step_skips_chunk_advance_while_debt_outstanding(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s.prefilling.append(MagicMock())
        s._decode_time_owed_s = 10.0
        with patch.object(s, "_advance_chunked_prefills") as advance:
            with patch.object(s, "_schedule_waiting", return_value=([], [])):
                s.step()
        advance.assert_not_called()

    def test_step_advances_chunks_when_debt_repaid(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s.prefilling.append(MagicMock())
        s._decode_time_owed_s = 0.0
        with patch.object(s, "_advance_chunked_prefills") as advance:
            with patch.object(s, "_schedule_waiting", return_value=([], [])):
                s.step()
        advance.assert_called_once()

    def test_step_repays_debt_from_decode_wall_time(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._decode_time_owed_s = 10.0
        s.batch_generator.next_generated.return_value = iter([])
        with patch.object(s, "_schedule_waiting", return_value=([], [])):
            s.step()
        assert s._decode_time_owed_s < 10.0

    def test_chunk_only_step_reports_has_work(self):
        s = _make_scheduler()
        s.prefilling.append(MagicMock())
        with patch.object(s, "_advance_chunked_prefills"):
            with patch.object(s, "_schedule_waiting", return_value=([], [])):
                out = s.step()
        assert out.has_work

    def test_step_publishes_decode_activity(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        with patch.object(s, "_schedule_waiting", return_value=([], [])):
            s.step()
        assert get_decode_activity().others_decoding("someone-else")


class TestAdmissionDeferral:
    def test_waiting_deferred_while_debt_outstanding(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock()}
        s._decode_time_owed_s = 10.0
        s.waiting.append(MagicMock())
        scheduled, rejected = s._schedule_waiting()
        assert scheduled == []
        assert rejected == []
        assert len(s.waiting) == 1

    def test_waiting_deferred_while_holding_for_other_engine(self):
        import time

        s = _make_scheduler()
        s._prefill_hold_until = time.perf_counter() + 5.0
        s.waiting.append(MagicMock())
        scheduled, rejected = s._schedule_waiting()
        assert scheduled == []
        assert len(s.waiting) == 1


class TestHoldStepBehavior:
    def test_holding_step_reports_no_work(self):
        import time

        s = _make_scheduler()
        s.prefilling.append(MagicMock())
        s._prefill_hold_until = time.perf_counter() + 5.0
        with patch.object(s, "_advance_chunked_prefills") as advance:
            with patch.object(s, "_schedule_waiting", return_value=([], [])):
                out = s.step()
        advance.assert_not_called()
        assert not out.has_work


class TestAdaptiveDecodeShare:
    @pytest.mark.parametrize(
        ("adaptive", "row_tps", "other_engine", "expected"),
        [
            (True, None, False, 0.5),  # no measurement yet
            (True, 20.0, False, 0.5),  # 1/3 of 20 tok/s is below the 10 tok/s floor
            (True, 100.0, False, 10.0 / 90.0),  # holds 100 tok/s rows at 10 tok/s
            (True, 100.0, True, 0.5),  # another engine's rate is not visible
            (False, 100.0, False, 0.5),  # Decode First keeps the fixed share
        ],
    )
    def test_own_engine_debt_ratio(self, adaptive, row_tps, other_engine, expected):
        s = _make_scheduler(adaptive_decode_share=adaptive)
        if other_engine:
            get_decode_activity().publish("other-engine", 1)
        s.running = {"r1": MagicMock()}
        s._row_decode_tps = row_tps
        s._accrue_decode_debt(1.0)
        assert s._decode_time_owed_s == pytest.approx(expected)

    def test_row_rate_is_per_row_in_100ms_buckets(self):
        s = _make_scheduler()
        s.running = {"r1": MagicMock(), "r2": MagicMock()}
        s._sample_row_decode_rate(2, 0.05)
        assert s._row_decode_tps is None
        s._sample_row_decode_rate(18, 0.05)
        assert s._row_decode_tps == pytest.approx(100.0)
        # Rows that start after an idle gap are measured again.
        s.running = {}
        s._prefill_gate_open()
        assert s._row_decode_tps is None


class TestDecodeInsidePrefillChunk:
    """A model that calls back between prefill layers lets decodes step there."""

    @staticmethod
    def _scheduler(clock, step_s=0.04, queued=()):
        s = _make_scheduler()
        s._yields_in_prefill = True
        s._qwen4_wide_prefill_step = 8192
        s.running = {"r1": MagicMock()}
        s._queued = list(queued)

        def next_generated():
            clock[0] += step_s
            return iter(["response"])

        s.batch_generator.next_generated.side_effect = next_generated
        s._process_batch_responses = MagicMock(
            side_effect=lambda responses: ([f"out@{clock[0]:.2f}"], set())
        )
        return s

    @pytest.fixture
    def clock(self):
        now = [100.0]
        with (
            patch("omlx.scheduler.time.perf_counter", lambda: now[0]),
            patch("omlx.scheduler.mx.eval"),
        ):
            yield now

    @pytest.fixture(autouse=True)
    def _no_queue(self):
        with patch("omlx.scheduler.mtp_tokens_queued", lambda generator: False):
            yield

    def test_contended_chunks_follow_the_longer_target(self):
        s = self._scheduler([0.0])
        s._prefill_tps_best = 1000.0
        # 2 s of prefill on the 64-token grid.
        assert s._contended_prefill_cap() == 1984
        s._prefill_tps_best = 100000.0
        assert s._contended_prefill_cap() == 8192
        # Another engine's decodes cannot step inside this engine's chunk.
        get_decode_activity().publish("other-engine", 1)
        s._prefill_tps_best = 1000.0
        assert s._contended_prefill_cap() == 448

    def test_models_without_the_hook_keep_the_stall_target(self):
        s = self._scheduler([0.0])
        s._yields_in_prefill = False
        s._prefill_tps_best = 1000.0
        assert s._contended_prefill_cap() == 448

    def test_steps_repay_the_layers_before_them(self, clock):
        s = self._scheduler(clock)
        sink = MagicMock(return_value=True)
        s._mid_step_output_sink = sink
        chunk = _ChunkYield(mark=clock[0] - 0.2)
        s._yield_to_decode(chunk)
        # 200 ms of prefill at the fixed half share owes 100 ms: three 40 ms steps.
        assert s.batch_generator.next_generated.call_count == 3
        assert s._decode_time_owed_s == 0.0
        sink.assert_called_once_with(["out@100.04", "out@100.08", "out@100.12"])
        assert s._yielded_outputs == []
        assert chunk.decode_s == pytest.approx(0.12)
        assert chunk.mark == pytest.approx(clock[0])
        # The next layers are charged from the end of the decode steps.
        clock[0] += 0.02
        s._yield_to_decode(chunk)
        assert s.batch_generator.next_generated.call_count == 3
        assert s._decode_time_owed_s == pytest.approx(0.01)

    def test_a_small_debt_waits_for_more_layers(self, clock):
        s = self._scheduler(clock)
        chunk = _ChunkYield(mark=clock[0] - 0.02)
        s._yield_to_decode(chunk)
        assert s.batch_generator.next_generated.call_count == 0
        assert s._decode_time_owed_s == pytest.approx(0.01)
        # A step is known to take 100 ms: it runs once half of that is owed.
        chunk.step_s = 0.1
        clock[0] += 0.06
        s._yield_to_decode(chunk)
        assert s.batch_generator.next_generated.call_count == 0
        clock[0] += 0.03
        s._yield_to_decode(chunk)
        assert s.batch_generator.next_generated.call_count == 2
        assert s._decode_time_owed_s == 0.0

    def test_the_remainder_of_a_yielding_chunk_keeps_the_gate_open(self, clock):
        s = self._scheduler(clock)
        s._yield_to_decode(_ChunkYield(mark=clock[0] - 0.2))
        assert s._yield_step_s == pytest.approx(0.04)
        # Less than one decode step is owed: the next chunk repays it inside.
        s._decode_time_owed_s = 0.03
        assert s._prefill_gate_open()
        s._decode_time_owed_s = 0.05
        assert not s._prefill_gate_open()
        # Without the hook any debt closes the gate.
        s._yields_in_prefill = False
        s._decode_time_owed_s = 0.001
        assert not s._prefill_gate_open()

    def test_a_waiting_request_goes_ahead_of_every_chunk(self, clock):
        s = self._scheduler(clock)
        s.prefilling.append(MagicMock())
        s.waiting.append(MagicMock())
        order = []
        s.batch_generator.next_generated.side_effect = lambda: iter([])
        with (
            patch.object(
                s, "_advance_chunked_prefills", lambda *a, **k: order.append("chunk")
            ),
            patch.object(
                s, "_schedule_waiting", lambda: order.append("admit") or ([], [])
            ),
        ):
            s.step()
            s.step()
        assert order == ["admit", "chunk", "admit", "chunk"]
        # Without the hook the two take turns at going first.
        s._yields_in_prefill = False
        order.clear()
        with (
            patch.object(
                s, "_advance_chunked_prefills", lambda *a, **k: order.append("chunk")
            ),
            patch.object(
                s, "_schedule_waiting", lambda: order.append("admit") or ([], [])
            ),
        ):
            s.step()
            s.step()
        assert order == ["chunk", "admit", "admit", "chunk"]

    def test_queued_tokens_leave_with_their_cycle(self, clock):
        s = self._scheduler(clock)
        left = [True, True, False]
        chunk = _ChunkYield(mark=clock[0] - 0.06)
        with patch("omlx.scheduler.mtp_tokens_queued", lambda generator: left.pop(0)):
            s._yield_to_decode(chunk)
        # One step repays the 30 ms; two more only empty the queue.
        assert s.batch_generator.next_generated.call_count == 3

    def test_outputs_wait_for_the_step_without_a_sink(self, clock):
        s = self._scheduler(clock)
        s._process_batch_responses = MagicMock(return_value=(["out"], {"r1"}))
        s._cleanup_finished = MagicMock()
        s._yield_to_decode(_ChunkYield(mark=clock[0] - 0.06))
        s._cleanup_finished.assert_not_called()
        output = SchedulerOutput()
        s._settle_yielded_decode(output)
        assert output.outputs == ["out"] and output.has_work
        assert output.finished_request_ids == {"r1"}
        s._cleanup_finished.assert_called_once_with({"r1"})
        s._settle_yielded_decode(SchedulerOutput())
        s._cleanup_finished.assert_called_once()

    def test_a_refusing_sink_leaves_outputs_for_the_step(self, clock):
        s = self._scheduler(clock)
        s._mid_step_output_sink = MagicMock(return_value=False)
        s._yield_to_decode(_ChunkYield(mark=clock[0] - 0.06))
        assert s._yielded_outputs == ["out@100.04"]

    def test_a_decode_error_surfaces_after_the_chunk(self, clock):
        s = self._scheduler(clock)
        s.batch_generator.next_generated.side_effect = ValueError("broken cache")
        chunk = _ChunkYield(mark=clock[0] - 0.06)
        s._yield_to_decode(chunk)
        clock[0] += 1.0
        s._yield_to_decode(chunk)
        assert s.batch_generator.next_generated.call_count == 1
        with pytest.raises(ValueError, match="broken cache"):
            s._settle_yielded_decode(SchedulerOutput())
        s._settle_yielded_decode(SchedulerOutput())


class TestConcurrentPrioritySetting:
    def test_admin_api_applies_priority_and_legacy_switch_live(
        self, tmp_path, monkeypatch
    ):
        gs = GlobalSettings(base_path=tmp_path)
        scheduler = _make_scheduler()
        engine = SimpleNamespace(
            _engine=SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
        )
        pool = SimpleNamespace(
            _scheduler_config=SchedulerConfig(),
            _entries={"m": SimpleNamespace(engine=engine)},
        )
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)
        monkeypatch.setattr(server._server_state, "engine_pool", pool)

        def post(**fields):
            request = admin_routes.GlobalSettingsRequest(**fields)
            return asyncio.run(
                admin_routes.update_global_settings(request=request, is_admin=True)
            )

        post(concurrent_priority="decode")
        assert scheduler._decode_fairness is True
        assert scheduler._adaptive_decode_share is False
        assert pool._scheduler_config.adaptive_decode_share is False

        # The old on/off switch keeps a chosen fairness mode.
        post(decode_fairness=False)
        assert gs.scheduler.concurrent_priority == "prefill"
        assert scheduler._decode_fairness is False
        post(decode_fairness=True)
        assert gs.scheduler.concurrent_priority == "balanced"
        assert scheduler._decode_fairness is True
        assert scheduler._adaptive_decode_share is True

        restored = GlobalSettings.load(base_path=tmp_path)
        assert restored.scheduler.concurrent_priority == "balanced"
        with pytest.raises(ValidationError):
            post(concurrent_priority="fast")
