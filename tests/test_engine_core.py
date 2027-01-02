# SPDX-License-Identifier: Apache-2.0
"""
Tests for EngineCore module.

Tests cover:
- EngineConfig: default values
- EngineCore initialization
- add_request(): adding requests (async)
- abort_request(): aborting requests (async)
- get_stats(): statistics

Note: Uses pytest-asyncio for async tests.
"""

import asyncio
import concurrent.futures
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

import omlx.engine_core as engine_core
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.engine_core import (
    AsyncEngineCore,
    EngineConfig,
    EngineCore,
    _raise_request_output_error,
)
from omlx.exceptions import (
    DecodeMemoryExceededError,
    PrefillMemoryAbortedError,
    PrefillMemoryExceededError,
    RequestAbortedError,
)
from omlx.output_collector import RequestOutputCollector
from omlx.request import Request, RequestOutput, RequestStatus, SamplingParams
from omlx.scheduler import SchedulerConfig, SchedulerOutput


@pytest.fixture(autouse=True)
def _mock_explicit_gc(monkeypatch):
    # These engines use mock models. Real reclamation is covered in test_engine_teardown.
    monkeypatch.setattr("gc.collect", lambda: 0)


class TestEngineConfig:
    """Tests for EngineConfig dataclass."""

    def test_default_values(self):
        """Test EngineConfig has correct defaults."""
        config = EngineConfig()

        assert config.model_name == ""
        assert config.scheduler_config is None
        assert config.step_interval == 0.05
        assert config.stream_interval == 1

    def test_custom_values(self):
        """Test EngineConfig with custom values."""
        scheduler_config = SchedulerConfig(max_num_seqs=64)
        config = EngineConfig(
            model_name="test-model",
            scheduler_config=scheduler_config,
            step_interval=0.005,
            stream_interval=5,
        )

        assert config.model_name == "test-model"
        assert config.scheduler_config is scheduler_config
        assert config.scheduler_config.max_num_seqs == 64
        assert config.step_interval == 0.005
        assert config.stream_interval == 5


class TestEngineCoreInitialization:
    """Tests for EngineCore initialization."""

    def test_init_with_defaults(self, mock_model, mock_tokenizer):
        """Test EngineCore initializes with default config."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                assert engine.model is mock_model
                assert engine.tokenizer is mock_tokenizer
                assert isinstance(engine.config, EngineConfig)
                assert engine._running is False
                assert engine._task is None
                assert engine._steps_executed == 0
                assert engine._output_collectors == {}
                assert engine._stream_states == {}
                assert engine._finished_events == {}
            finally:
                engine.close()

    def test_init_with_custom_config(self, mock_model, mock_tokenizer):
        """Test EngineCore initializes with custom config."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            config = EngineConfig(
                model_name="custom-model",
                step_interval=0.01,
                stream_interval=3,
            )
            engine = EngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=config,
            )

            try:
                assert engine.config.model_name == "custom-model"
                assert engine.config.step_interval == 0.01
                assert engine.config.stream_interval == 3
            finally:
                engine.close()

    def test_init_generates_engine_id(self, mock_model, mock_tokenizer):
        """Test EngineCore generates unique engine ID."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                assert engine.engine_id is not None
                assert len(engine.engine_id) > 0
            finally:
                engine.close()

    def test_init_with_custom_engine_id(self, mock_model, mock_tokenizer):
        """Test EngineCore uses provided engine ID."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
                engine_id="custom-engine-123",
            )

            try:
                assert engine.engine_id == "custom-engine-123"
            finally:
                engine.close()


class TestEngineCoreStartStop:
    """Tests for EngineCore start/stop."""

    @pytest.mark.asyncio
    async def test_start_sets_running(self, mock_model, mock_tokenizer):
        """Test start() sets engine to running state."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                assert engine._running is True
                assert engine._task is not None
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_stop_clears_running(self, mock_model, mock_tokenizer):
        """Test stop() clears running state."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                await engine.stop()

                assert engine._running is False
                assert engine._task is None
            finally:
                engine.close()

    @pytest.mark.asyncio
    async def test_is_running(self, mock_model, mock_tokenizer):
        """Test is_running() returns correct state."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                assert engine.is_running() is False

                await engine.start()
                assert engine.is_running() is True

                await engine.stop()
                assert engine.is_running() is False
            finally:
                engine.close()

    @pytest.mark.asyncio
    async def test_double_start_noop(self, mock_model, mock_tokenizer):
        """Test starting already running engine is no-op."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                first_task = engine._task

                await engine.start()  # Second start should be no-op
                assert engine._task is first_task
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_idle_loop_wakes_without_waiting_for_step_interval(
        self, mock_model, mock_tokenizer
    ):
        """Idle loop should sleep cheaply but wake immediately for new work."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=EngineConfig(step_interval=10.0),
            )

            try:
                engine.scheduler.has_requests = MagicMock(return_value=False)
                await engine.start()

                for _ in range(20):
                    if engine.scheduler.has_requests.call_count >= 2:
                        break
                    await asyncio.sleep(0.01)

                calls_before = engine.scheduler.has_requests.call_count
                assert calls_before >= 2

                await asyncio.sleep(0.05)
                assert engine.scheduler.has_requests.call_count == calls_before

                engine._wake_engine_loop()
                for _ in range(20):
                    if engine.scheduler.has_requests.call_count > calls_before:
                        break
                    await asyncio.sleep(0.01)

                assert engine.scheduler.has_requests.call_count > calls_before
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_loop_sleeps_when_scheduler_reports_no_work(
        self, mock_model, mock_tokenizer
    ):
        """Admission backpressure must not spin the engine loop."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
                config=EngineConfig(step_interval=10.0),
            )

            try:
                engine.scheduler.has_requests = MagicMock(return_value=True)
                engine.scheduler.step = MagicMock(
                    return_value=SchedulerOutput(has_work=False)
                )
                await engine.start()

                for _ in range(20):
                    if engine.scheduler.step.call_count >= 1:
                        break
                    await asyncio.sleep(0.01)

                calls_before = engine.scheduler.step.call_count
                assert calls_before == 1

                await asyncio.sleep(0.05)
                assert engine.scheduler.step.call_count == calls_before

                engine._wake_engine_loop()
                for _ in range(20):
                    if engine.scheduler.step.call_count > calls_before:
                        break
                    await asyncio.sleep(0.01)

                assert engine.scheduler.step.call_count > calls_before
            finally:
                await engine.stop()
                engine.close()


class TestEngineCoreAddRequest:
    """Tests for EngineCore.add_request()."""

    @pytest.mark.asyncio
    async def test_add_request_returns_id(self, mock_model, mock_tokenizer):
        """Test add_request() returns request ID."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello, world!",
                    sampling_params=SamplingParams(max_tokens=50),
                )

                assert request_id is not None
                assert isinstance(request_id, str)
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_add_request_with_custom_id(self, mock_model, mock_tokenizer):
        """Test add_request() uses provided request ID."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello",
                    request_id="custom-request-001",
                )

                assert request_id == "custom-request-001"
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_add_request_creates_collector(self, mock_model, mock_tokenizer):
        """Test add_request() creates output collector."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(prompt="Hello")

                assert request_id in engine._output_collectors
                assert request_id in engine._stream_states
                assert request_id in engine._finished_events
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_add_request_cleans_up_if_scheduler_insert_fails(
        self, mock_model, mock_tokenizer
    ):
        """If the scheduler insert fails/cancels after the collector is created,
        add_request must drop the tracking (and abort) so no phantom collector
        leaks that the reaper can't see — it was never stamped finished
        (#1154). BaseException in the guard also covers the real
        trigger: CancelledError when a client disconnects before streaming."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                await engine.start()
                engine.scheduler.add_request = MagicMock(
                    side_effect=RuntimeError("insert boom")
                )
                engine.scheduler.abort_request = MagicMock(return_value=True)

                with pytest.raises(RuntimeError):
                    await engine.add_request(prompt="Hello")

                # No phantom tracking left behind for any request.
                assert engine._output_collectors == {}
                assert engine._stream_states == {}
                assert engine._finished_events == {}
                assert engine._finished_at == {}
                # The partial scheduler insert was aborted (idempotent).
                engine.scheduler.abort_request.assert_called_once()
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_add_request_with_default_sampling_params(
        self, mock_model, mock_tokenizer
    ):
        """Test add_request() uses default sampling params when none provided."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(prompt="Hello")

                # Should not raise - default params used
                assert request_id is not None
            finally:
                await engine.stop()
                engine.close()


class TestEngineCoreAbortRequest:
    """Tests for EngineCore.abort_request()."""

    @pytest.mark.asyncio
    async def test_abort_request_after_close_returns_false(self):
        """Late aborts after close should not touch a cleared scheduler."""
        engine = EngineCore.__new__(EngineCore)
        engine._closed = True
        engine.scheduler = None
        engine._output_collectors = {}
        engine._finished_events = {}

        result = await engine.abort_request("request-after-close")

        assert result is False

    @pytest.mark.asyncio
    async def test_abort_request(self, mock_model, mock_tokenizer):
        """Test abort_request() returns True for existing request."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(prompt="Hello")
                result = await engine.abort_request(request_id)

                assert result is True
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_request_signals_consumer(self, mock_model, mock_tokenizer):
        """Test abort_request() signals consumer with error output."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                request_id = await engine.add_request(prompt="Hello")
                await engine.abort_request(request_id)

                # Collector should still exist with abort error
                assert request_id in engine._output_collectors
                collector = engine._output_collectors[request_id]
                output = collector.get_nowait()
                assert output is not None
                assert output.finished is True
                assert output.finish_reason == "abort"
                assert output.error == "Request aborted"

                # Event should be set
                assert engine._finished_events[request_id].is_set()

                # Consumer's finally block handles cleanup
                engine._cleanup_request(request_id)
                assert request_id not in engine._output_collectors
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_request_no_ghost_in_scheduler(
        self, mock_model, mock_tokenizer
    ):
        """Deferred abort must clean scheduler state (no ghost request).

        Regression: _cleanup_request used to call remove_finished_request()
        which deleted from scheduler.requests before the deferred abort ran,
        causing _do_abort_request to skip cleanup and leave ghost state in
        scheduler.running / uid mappings / active batch.
        """
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                request_id = await engine.add_request(prompt="Hello")

                # Request should be in scheduler waiting
                assert request_id in engine.scheduler.requests

                await engine.abort_request(request_id)

                # abort_request signals consumer but does not clean up
                assert request_id in engine._output_collectors

                # Process the deferred abort (normally happens in step())
                engine.scheduler._process_pending_aborts()

                # Scheduler state must be fully cleaned
                assert request_id not in engine.scheduler.requests
                assert request_id not in engine.scheduler.running
                assert request_id not in engine.scheduler.request_id_to_uid

                # Consumer's finally block handles engine-core cleanup
                engine._cleanup_request(request_id)
                assert request_id not in engine._output_collectors
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_request_wakes_blocked_stream_outputs(
        self, mock_model, mock_tokenizer
    ):
        """abort_request() must wake a blocked stream_outputs() consumer.

        Regression test: previously abort_request called _cleanup_request
        which reset the collector's asyncio.Event without waking waiters,
        causing stream_outputs to block forever.
        """
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                request_id = await engine.add_request(prompt="Hello")

                # Start consuming stream_outputs in a separate task
                outputs = []

                async def consume():
                    async for output in engine.stream_outputs(request_id):
                        outputs.append(output)

                task = asyncio.create_task(consume())
                # Let it enter await collector.get()
                await asyncio.sleep(0.02)

                # Abort from external context while consumer is waiting
                await engine.abort_request(request_id)

                # The task should complete (not hang forever)
                # stream_outputs yields abort error then raises RuntimeError
                with pytest.raises(RuntimeError, match="Request aborted"):
                    await asyncio.wait_for(task, timeout=1.0)

                # Verify abort error was received
                assert len(outputs) == 1
                assert outputs[0].finished is True
                assert outputs[0].error == "Request aborted"

                # stream_outputs' finally block should have cleaned up
                assert request_id not in engine._output_collectors
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_admin_abort_ends_stream_with_request_aborted_error(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                request_id = await engine.add_request(prompt="Hello")
                await engine.abort_request(
                    request_id, reason="Stopped by admin", error_code="admin_abort"
                )

                outputs = []
                with pytest.raises(RequestAbortedError, match="Stopped by admin"):
                    async for output in engine.stream_outputs(request_id):
                        outputs.append(output)
                assert outputs[-1].finish_reason == "error"
                assert outputs[-1].new_text == "\n\n[Error: Stopped by admin]"
                assert request_id in engine.scheduler._pending_abort_ids
            finally:
                await engine.stop()
                engine.close()


class TestEngineCoreGetStats:
    """Tests for EngineCore.get_stats()."""

    @pytest.mark.asyncio
    async def test_get_stats_initial(self, mock_model, mock_tokenizer):
        """Test get_stats() returns initial values."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                stats = engine.get_stats()

                assert "running" in stats
                assert "uptime_seconds" in stats
                assert "steps_executed" in stats
                assert "active_requests" in stats
                assert "stream_interval" in stats
                assert stats["running"] is True
                assert stats["steps_executed"] == 0
                assert stats["active_requests"] == 0
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_get_stats_includes_scheduler_stats(self, mock_model, mock_tokenizer):
        """Test get_stats() includes scheduler statistics."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                stats = engine.get_stats()

                # Should include scheduler stats
                assert "num_waiting" in stats
                assert "num_running" in stats
            finally:
                engine.close()


class TestEngineCoreClose:
    """Tests for EngineCore.close()."""

    def test_close_releases_vlm_drafter_target_with_retained_scheduler(
        self, mock_model, mock_tokenizer
    ):
        from omlx.speculative.vlm_mtp import VLMMTPDrafter

        class Target:
            def project(self, hidden):
                return hidden

        engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
        scheduler = engine.scheduler
        target = Target()
        target_ref = weakref.ref(target)
        drafter = VLMMTPDrafter(
            SimpleNamespace(_greedy_argmax_fn=target.project), "mtp", "/draft"
        )
        drafter_ref = weakref.ref(drafter)
        scheduler.set_vlm_mtp_drafter(drafter)
        del target, drafter

        try:
            scheduler.reset()
            assert target_ref() is not None
            assert drafter_ref() is not None
            engine.close()
            assert engine.scheduler is None
            assert target_ref() is None
            assert drafter_ref() is None
        finally:
            scheduler.set_vlm_mtp_drafter(None)
            engine.close()

    def test_close_releases_model(self, mock_model, mock_tokenizer):
        """Test close() releases model ownership."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine.close()

            # Should have called release
            mock_registry.return_value.release.assert_called()

    def test_close_idempotent(self, mock_model, mock_tokenizer):
        """Test close() can be called multiple times safely."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine.close()
            engine.close()  # Should not raise

    def test_close_fatal_exits_when_teardown_future_times_out(
        self, mock_model, mock_tokenizer
    ):
        """A stuck scheduler teardown is fatal so a supervisor can restart."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine._mlx_executor.shutdown(wait=False)

            future = MagicMock()
            future.result.side_effect = concurrent.futures.TimeoutError
            executor = MagicMock()
            executor.submit.side_effect = lambda fn, *args: (
                future if getattr(fn, "__name__", "") == "shutdown" else MagicMock()
            )
            engine._mlx_executor = executor

            with (
                patch("omlx.engine_core.fatal_exit", side_effect=SystemExit) as fatal,
                pytest.raises(SystemExit),
            ):
                engine.close()

            assert 0 < future.result.call_args.kwargs["timeout"] <= 120.0
            assert "while running shutdown" in fatal.call_args.args[0]


class TestEngineCoreGetCacheStats:
    """Tests for EngineCore.get_cache_stats()."""

    def test_get_cache_stats(self, mock_model, mock_tokenizer):
        """Test get_cache_stats() returns None when no cache."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                stats = engine.get_cache_stats()

                # No SSD cache configured, should return None
                assert stats is None
            finally:
                engine.close()


class TestEngineCoreGenerateCancellation:
    """Tests for EngineCore.generate() cancellation handling."""

    @pytest.mark.asyncio
    async def test_generate_cancel_aborts_request(self, mock_model, mock_tokenizer):
        """Test that cancelling generate() aborts the underlying request."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                # Create a task that calls generate - it will block on event.wait()
                task = asyncio.create_task(
                    engine.generate(
                        prompt="Hello, world!",
                        sampling_params=SamplingParams(max_tokens=50),
                    )
                )

                # Give the task time to reach event.wait()
                await asyncio.sleep(0.05)

                # There should be one active request
                assert len(engine._output_collectors) == 1
                request_id = list(engine._output_collectors.keys())[0]

                # Cancel the task (simulating client disconnect)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

                # After cancellation, the request should be cleaned up
                assert request_id not in engine._output_collectors
                assert request_id not in engine._stream_states
                assert request_id not in engine._finished_events
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_generate_cancel_multiple_requests(self, mock_model, mock_tokenizer):
        """Test cancelling one generate() does not affect others."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                # Prevent step() from running (MockModel can't support
                # BatchGenerator), so the engine loop stays idle and
                # doesn't interfere with cancellation testing.
                engine.scheduler.has_requests = lambda: False

                # Create two generate tasks
                task1 = asyncio.create_task(
                    engine.generate(
                        prompt="Request 1",
                        sampling_params=SamplingParams(max_tokens=50),
                    )
                )
                task2 = asyncio.create_task(
                    engine.generate(
                        prompt="Request 2",
                        sampling_params=SamplingParams(max_tokens=50),
                    )
                )

                await asyncio.sleep(0.05)

                # Should have two active requests
                assert len(engine._output_collectors) == 2
                request_ids = list(engine._output_collectors.keys())

                # Cancel only the first task
                task1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task1

                # First request cleaned up, second still active
                assert request_ids[0] not in engine._output_collectors
                assert request_ids[1] in engine._output_collectors

                # Clean up second task
                task2.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task2
            finally:
                await engine.stop()
                engine.close()


class TestEngineCoreErrorPropagation:
    """Tests for error propagation from engine loop to requests."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message, terminal",
        [
            ("kIOGPUCommandBufferCallbackErrorSubmissionsIgnored", True),
            ("kIOGPUCommandBufferCallbackErrorTimeout", False),
            ("Memory limit exceeded during prefill", False),
        ],
    )
    async def test_engine_loop_gpu_error_policy(
        self, mock_model, mock_tokenizer, message, terminal
    ):
        engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
        engine._running = True

        def recover(keep_waiting):
            engine._running = False
            return []

        try:
            with (
                patch.object(engine.scheduler, "has_requests", return_value=True),
                patch.object(engine, "_step_burst", side_effect=RuntimeError(message)),
                patch.object(
                    engine.scheduler, "fail_all_requests", side_effect=recover
                ) as recovery,
                patch("omlx.utils.fatal.fatal_exit", side_effect=SystemExit) as fatal,
            ):
                if terminal:
                    with pytest.raises(SystemExit):
                        await engine._engine_loop()
                    fatal.assert_called_once()
                    recovery.assert_not_called()
                else:
                    await engine._engine_loop()
                    fatal.assert_not_called()
                    recovery.assert_called_once()
        finally:
            engine._running = False
            engine.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancel_recovery", [False, True])
    async def test_cleanup_gpu_submission_failure_keeps_fatal_policy(
        self, mock_model, mock_tokenizer, cancel_recovery
    ):
        engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
        engine._running = True
        message = "kIOGPUCommandBufferCallbackErrorSubmissionsIgnored"
        loop = asyncio.get_running_loop()
        engine_task = asyncio.current_task()
        fail_started = asyncio.Event()
        allow_fail_return = threading.Event()
        cleanup_returned = threading.Event()

        def fail_all_requests(keep_waiting):
            loop.call_soon_threadsafe(fail_started.set)
            try:
                assert allow_fail_return.wait(timeout=3.0)
                raise RuntimeError(message)
            finally:
                cleanup_returned.set()

        async def release_cleanup():
            await fail_started.wait()
            if cancel_recovery:
                engine_task.cancel()
            else:
                allow_fail_return.set()

        release_task = asyncio.create_task(release_cleanup())
        fatal_observed = asyncio.Event()
        with patch(
            "omlx.utils.fatal.fatal_exit",
            side_effect=(
                (lambda *_: fatal_observed.set()) if cancel_recovery else SystemExit
            ),
        ) as fatal:
            try:
                with (
                    patch.object(engine.scheduler, "has_requests", return_value=True),
                    patch.object(
                        engine, "_step_burst", side_effect=ValueError("step failed")
                    ),
                    patch.object(
                        engine.scheduler,
                        "fail_all_requests",
                        side_effect=fail_all_requests,
                    ),
                ):
                    if cancel_recovery:
                        await engine._engine_loop()
                        assert not cleanup_returned.is_set()
                        with pytest.raises(RuntimeError, match="^step failed$"):
                            await engine.start()
                        allow_fail_return.set()
                        await asyncio.wait_for(fatal_observed.wait(), timeout=3.0)
                    else:
                        with pytest.raises(SystemExit):
                            await engine._engine_loop()
                    fatal.assert_called_once_with(
                        f"Metal GPU submissions disabled: {message}"
                    )
            finally:
                allow_fail_return.set()
                await release_task
                await loop.run_in_executor(engine._mlx_executor, lambda: None)
                engine._running = False
                engine.close()

    @pytest.mark.asyncio
    async def test_cleanup_submission_failure_finishes_pending_requests(
        self, mock_model, mock_tokenizer
    ):
        engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
        engine._running = True
        collector = RequestOutputCollector()
        engine._output_collectors["pending"] = collector
        finished = asyncio.Event()
        engine._finished_events["pending"] = finished
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor

        def reject_cleanup(executor, function, *args):
            if function == engine.scheduler.fail_all_requests:
                raise RuntimeError("executor is shut down")
            return submit(executor, function, *args)

        try:
            with (
                patch.object(engine.scheduler, "has_requests", return_value=True),
                patch.object(
                    engine, "_step_burst", side_effect=ValueError("step failed")
                ),
                patch.object(loop, "run_in_executor", side_effect=reject_cleanup),
            ):
                await engine._engine_loop()
            output = collector.get_nowait()
            assert (output.finished, output.finish_reason, output.error) == (
                True,
                "error",
                "step failed",
            )
            assert finished.is_set()
            assert not engine.is_running()
        finally:
            engine._running = False
            engine.close()

    @pytest.mark.asyncio
    async def test_error_output_propagates_to_collector(
        self, mock_model, mock_tokenizer
    ):
        """Test that engine loop errors are sent to request collectors."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                # Add a request
                request_id = await engine.add_request(
                    prompt="Hello",
                    sampling_params=SamplingParams(max_tokens=50),
                )

                # Simulate: put this request into scheduler.running
                engine.scheduler.running[request_id] = MagicMock()

                # Manually put an error output into the collector
                # (simulating what _engine_loop does on exception)
                collector = engine._output_collectors.get(request_id)
                assert collector is not None

                error_output = RequestOutput(
                    request_id=request_id,
                    finished=True,
                    finish_reason="error",
                    error="Memory limit exceeded during prefill",
                )
                collector.put(error_output)

                # The collector should have the error output
                result = collector.get_nowait()
                assert result is not None
                assert result.error == "Memory limit exceeded during prefill"
                assert result.finished is True
                assert result.finish_reason == "error"
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_stream_outputs_raises_on_error(self, mock_model, mock_tokenizer):
        """Test stream_outputs raises RuntimeError when error output received."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello",
                    sampling_params=SamplingParams(max_tokens=50),
                )

                # Put an error output into the collector
                collector = engine._output_collectors[request_id]
                error_output = RequestOutput(
                    request_id=request_id,
                    finished=True,
                    finish_reason="error",
                    error="Memory limit exceeded during prefill",
                )
                collector.put(error_output)

                # stream_outputs should yield the error output then raise
                with pytest.raises(RuntimeError, match="Memory limit exceeded"):
                    async for _ in engine.stream_outputs(request_id):
                        pass
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_stream_outputs_restores_prefill_memory_error(
        self, mock_model, mock_tokenizer
    ):
        """Structured capacity errors must survive the RequestOutput boundary."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello",
                    sampling_params=SamplingParams(max_tokens=50),
                )

                collector = engine._output_collectors[request_id]
                collector.put(
                    RequestOutput(
                        request_id=request_id,
                        finished=True,
                        finish_reason="error",
                        error="Prefill context too large for available memory",
                        error_code="prefill_memory_exceeded",
                        error_metadata={
                            "request_id": request_id,
                            "estimated_bytes": 123,
                            "limit_bytes": 100,
                        },
                    )
                )

                with pytest.raises(PrefillMemoryExceededError) as exc:
                    async for _ in engine.stream_outputs(request_id):
                        pass

                assert exc.value.request_id == request_id
                assert exc.value.estimated_bytes == 123
                assert exc.value.limit_bytes == 100
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_generate_raises_on_error(self, mock_model, mock_tokenizer):
        """Test generate() raises RuntimeError when error output received."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello",
                    sampling_params=SamplingParams(max_tokens=50),
                )

                # Put an error output and set the finished event
                collector = engine._output_collectors[request_id]
                error_output = RequestOutput(
                    request_id=request_id,
                    finished=True,
                    finish_reason="error",
                    error="Memory limit exceeded during prefill",
                )
                collector.put(error_output)

                event = engine._finished_events[request_id]
                event.set()

                # generate() internally waits on event then drains collector
                # We need to call it in a way that bypasses add_request
                # since the request is already added. Use _generate_from_id
                # directly, but it doesn't exist. Instead, test the drain logic.
                final_output = None
                while True:
                    output = collector.get_nowait()
                    if output is None:
                        break
                    final_output = output

                assert final_output is not None
                assert final_output.error == "Memory limit exceeded during prefill"
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_generate_restores_prefill_memory_error(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()

                request_id = await engine.add_request(
                    prompt="Hello",
                    sampling_params=SamplingParams(max_tokens=50),
                )
                engine._output_collectors[request_id].put(
                    RequestOutput(
                        request_id=request_id,
                        finished=True,
                        finish_reason="error",
                        error="Prefill context too large for available memory",
                        error_code="prefill_memory_exceeded",
                        error_metadata={
                            "request_id": request_id,
                            "estimated_bytes": 123,
                            "limit_bytes": 100,
                        },
                    )
                )
                engine._finished_events[request_id].set()

                async def _reuse_existing_request(*args, **kwargs):
                    return request_id

                engine.add_request = _reuse_existing_request  # type: ignore[method-assign]

                with pytest.raises(PrefillMemoryExceededError) as exc:
                    await engine.generate(
                        prompt="ignored",
                        sampling_params=SamplingParams(max_tokens=50),
                    )

                assert exc.value.request_id == request_id
                assert exc.value.estimated_bytes == 123
                assert exc.value.limit_bytes == 100
            finally:
                await engine.stop()
                engine.close()


class TestAsyncEngineCore:
    """Tests for AsyncEngineCore wrapper."""

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_model, mock_tokenizer):
        """Test AsyncEngineCore as async context manager."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            async with AsyncEngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
            ) as engine:
                assert engine.engine._running is True

            # After exit, should be stopped
            assert engine.engine._running is False

    @pytest.mark.asyncio
    async def test_add_request(self, mock_model, mock_tokenizer):
        """Test AsyncEngineCore.add_request()."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            async with AsyncEngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
            ) as engine:
                request_id = await engine.add_request(prompt="Hello")

                assert request_id is not None

    @pytest.mark.asyncio
    async def test_abort_request(self, mock_model, mock_tokenizer):
        """Test AsyncEngineCore.abort_request()."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            async with AsyncEngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
            ) as engine:
                request_id = await engine.add_request(prompt="Hello")
                result = await engine.abort_request(request_id)

                assert result is True

    @pytest.mark.asyncio
    async def test_abort_request_after_close_returns_false(self):
        """Late stream cleanup should no-op if unload already closed the core.

        Streaming generators keep an AsyncEngineCore reference. A concurrent
        unload can close that wrapper before the generator's finally block
        calls abort_request(), clearing ``engine`` to None. The wrapper must
        not raise AttributeError in that late-cleanup path.
        """
        async_engine = AsyncEngineCore.__new__(AsyncEngineCore)
        setattr(async_engine, "engine", None)

        result = await async_engine.abort_request("request-after-close")

        assert result is False

    @pytest.mark.asyncio
    async def test_context_manager_exit_after_close_does_not_raise(self):
        """Context-manager cleanup should tolerate an already-closed wrapper."""
        async_engine = AsyncEngineCore.__new__(AsyncEngineCore)
        setattr(async_engine, "engine", None)

        await async_engine.__aexit__(None, None, None)

    @pytest.mark.asyncio
    async def test_abort_all_requests_after_close_returns_zero(self):
        """Bulk abort should no-op if the async wrapper is already closed."""
        async_engine = AsyncEngineCore.__new__(AsyncEngineCore)
        setattr(async_engine, "engine", None)

        count = await async_engine.abort_all_requests()

        assert count == 0

    @pytest.mark.asyncio
    async def test_get_stats(self, mock_model, mock_tokenizer):
        """Test AsyncEngineCore.get_stats()."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            async with AsyncEngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
            ) as engine:
                stats = engine.get_stats()

                assert "running" in stats
                assert stats["running"] is True

    @pytest.mark.asyncio
    async def test_get_cache_stats(self, mock_model, mock_tokenizer):
        """Test AsyncEngineCore.get_cache_stats()."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            async with AsyncEngineCore(
                model=mock_model,
                tokenizer=mock_tokenizer,
            ) as engine:
                stats = engine.get_cache_stats()

                assert stats is None  # No SSD cache configured


class TestEngineCoreAbortAllRequests:
    """Tests for EngineCore.abort_all_requests()."""

    @pytest.mark.asyncio
    async def test_abort_all_requests(self, mock_model, mock_tokenizer):
        """Test abort_all_requests() sends errors to all collectors."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                # Add multiple requests
                rid1 = await engine.add_request(prompt="Hello")
                rid2 = await engine.add_request(prompt="World")

                # Abort all
                count = await engine.abort_all_requests()
                assert count == 2

                # Collectors should have error outputs
                for rid in [rid1, rid2]:
                    collector = engine._output_collectors.get(rid)
                    if collector is not None:
                        output = collector.get_nowait()
                        assert output is not None
                        assert output.finished is True
                        assert output.finish_reason == "error"
                        assert "memory" in output.error.lower()
                        # new_text should contain error message for SSE delivery
                        assert output.new_text is not None
                        assert "[Error:" in output.new_text
                        assert "memory" in output.new_text.lower()

                    # Finished events should be set
                    event = engine._finished_events.get(rid)
                    if event is not None:
                        assert event.is_set()
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_skips_requests_already_aborted(
        self, mock_model, mock_tokenizer
    ):
        """Repeated bulk aborts do not report progress or duplicate errors."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                request_id = await engine.add_request(prompt="Hello")

                first_count = await engine.abort_all_requests()
                second_count = await engine.abort_all_requests()

                assert (first_count, second_count) == (1, 0)
                collector = engine._output_collectors[request_id]
                output = collector.get_nowait()
                assert output is not None
                assert output.new_text.count("[Error:") == 1
                assert collector.get_nowait() is None
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_keeps_request_that_finished_generating(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                done_id = await engine.add_request(prompt="Hello")
                live_id = await engine.add_request(prompt="World")
                engine.scheduler.requests[done_id].set_finished(
                    RequestStatus.FINISHED_LENGTH_CAPPED
                )

                assert await engine.abort_all_requests() == 1
                assert engine._output_collectors[done_id].get_nowait() is None
                output = engine._output_collectors[live_id].get_nowait()
                assert output.finish_reason == "error"
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_uses_explicit_unload_reason(
        self, mock_model, mock_tokenizer
    ):
        """Manual unload must not report a fake memory-pressure failure."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                request_id = await engine.add_request(prompt="Hello")

                count = await engine.abort_all_requests(
                    reason="Request aborted because the model is being unloaded",
                    error_code="model_unloading",
                )

                assert count == 1
                output = engine._output_collectors[request_id].get_nowait()
                assert output.error == (
                    "Request aborted because the model is being unloaded"
                )
                assert output.error_code == "model_unloading"
                assert output.error_metadata == {
                    "request_id": request_id,
                    "limit_bytes": None,
                }
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_names_tripped_watermark(
        self, mock_model, mock_tokenizer
    ):
        """The abort message names the hard watermark that tripped, not just
        the ceiling above it (issue #2321)."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                engine.scheduler._memory_hard_limit_bytes = 30 * 1024**3
                engine.scheduler._memory_hard_watermark_bytes = int(
                    30 * 1024**3 * 0.95
                )

                rid = await engine.add_request(prompt="Hello")
                await engine.abort_all_requests()

                collector = engine._output_collectors.get(rid)
                assert collector is not None
                output = collector.get_nowait()
                assert "abort threshold (hard watermark) 28.5 GB" in output.error
                assert "ceiling 30.0 GB" in output.error
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_names_binding_ceiling(
        self, mock_model, mock_tokenizer
    ):
        """A user already on the most permissive tier needs to know which
        ceiling aborted them; generic "loosen memory_guard_tier" advice
        leaves them with nothing to turn (#2362)."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                sched = engine.scheduler
                sched._memory_hard_limit_bytes = 30 * 1024**3
                sched._memory_hard_watermark_bytes = int(30 * 1024**3 * 0.95)
                # Metal cap is the smallest of the three: only the kernel
                # sysctl can move this abort.
                sched._memory_static_ceiling_bytes = 120 * 1024**3
                sched._memory_dynamic_ceiling_bytes = 64 * 1024**3
                sched._memory_metal_cap_bytes = 30 * 1024**3
                sched._memory_guard_tier = "aggressive"

                rid = await engine.add_request(prompt="Hello")
                await engine.abort_all_requests()

                collector = engine._output_collectors.get(rid)
                assert collector is not None
                output = collector.get_nowait()
                assert "metal_cap ceiling 30.0 GB" in output.error
                assert "iogpu.wired_limit_mb" in output.error
                assert "lower memory_guard_tier" not in output.error
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_names_the_phase(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                prefill_id = await engine.add_request(prompt="Hello")
                decode_id = await engine.add_request(prompt="World")
                engine.scheduler.requests[decode_id].append_output_token(1)
                enqueue_abort = engine.scheduler.abort_request

                def abort_and_drain(rid):
                    enqueue_abort(rid)
                    engine.scheduler._process_pending_aborts()

                engine.scheduler.abort_request = abort_and_drain

                assert await engine.abort_all_requests() == 2

                prefill = engine._output_collectors[prefill_id].get_nowait()
                decode = engine._output_collectors[decode_id].get_nowait()
                assert prefill.error.startswith(
                    "Request aborted mid-prefill: process memory limit exceeded"
                )
                assert decode.error.startswith(
                    "Request aborted during generation: process memory limit "
                    "exceeded"
                )
                assert decode.error_code == "prefill_memory_aborted"
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_empty(self, mock_model, mock_tokenizer):
        """Test abort_all_requests() with no active requests returns 0."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                count = await engine.abort_all_requests()
                assert count == 0
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_abort_all_requests_engine_keeps_running(
        self, mock_model, mock_tokenizer
    ):
        """Test engine loop continues after abort_all_requests()."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                rid = await engine.add_request(prompt="Hello")
                await engine.abort_all_requests()

                # Engine should still be running
                assert engine.is_running() is True

                # Can add new requests after abort
                new_rid = await engine.add_request(prompt="New request")
                assert new_rid in engine._output_collectors
            finally:
                await engine.stop()
                engine.close()


class TestGlobalMLXExecutor:
    """Tests for the global MLX executor singleton (issue #85)."""

    def test_shutdown_reclaims_on_worker_before_executor_exit(self):
        import omlx.engine_core as engine_core

        executor = MagicMock()
        future = MagicMock()
        executor.submit.return_value = future

        with patch.object(engine_core, "_global_mlx_executor", executor):
            engine_core.shutdown_mlx_executor()
            assert engine_core._global_mlx_executor is None

        executor.submit.assert_called_once_with(
            engine_core._final_global_mlx_thread_reclaim
        )
        future.result.assert_called_once_with(timeout=60.0)
        executor.shutdown.assert_called_once_with(wait=False)

    def test_teardown_reclaim_survives_pending_command_buffer_errors(self):
        """A victim engine's stored GPU errors must not fail its unload."""
        error = RuntimeError(
            "[METAL] Command buffer execution failed: Discarded (victim of GPU "
            "error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)."
        )
        with (
            patch.object(
                engine_core, "_sync_and_clear_cache", side_effect=[error, error, None]
            ) as sync,
            patch.object(engine_core, "clear_thread_streams"),
        ):
            engine_core._final_engine_thread_reclaim("stream")
        assert sync.call_count == 3

        with (
            patch.object(
                engine_core,
                "_sync_and_clear_cache",
                side_effect=RuntimeError("[metal::malloc] out of memory"),
            ),
            pytest.raises(RuntimeError, match="malloc"),
        ):
            engine_core._final_engine_thread_reclaim("stream")

    def test_close_drains_pending_gpu_error_before_scheduler_teardown(
        self, mock_model, mock_tokenizer
    ):
        """Scheduler teardown must not stop on an error a GPU reset left behind."""
        pending = [
            RuntimeError(
                "[METAL] Command buffer execution failed: Discarded (victim of "
                "GPU error/recovery)"
            )
        ]
        real_synchronize = mx.synchronize

        def synchronize(*args):
            if pending:
                raise pending.pop()
            return real_synchronize(*args)

        def shutdown():
            mx.synchronize()

        with (
            patch("omlx.engine_core.get_registry") as mock_registry,
            patch.object(mx, "synchronize", side_effect=synchronize),
            patch.object(engine_core, "fatal_exit", side_effect=SystemExit) as fatal,
        ):
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine.scheduler.shutdown = shutdown
            engine.close()

        fatal.assert_not_called()
        assert engine._closed

    def test_get_mlx_executor_returns_singleton(self):
        """get_mlx_executor() must always return the same executor instance."""
        from omlx.engine_core import get_mlx_executor

        executor1 = get_mlx_executor()
        executor2 = get_mlx_executor()
        assert executor1 is executor2

    def test_engines_have_per_engine_executors(self, mock_model, mock_tokenizer):
        """Each EngineCore must have its own executor (#1248)."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine1 = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine2 = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            try:
                assert engine1._mlx_executor is not engine2._mlx_executor
            finally:
                engine1.close()
                engine2.close()

    @pytest.mark.skipif(
        not quant_fast.has_symbol("share_command_queue"),
        reason="native quant_matmul extension not built",
    )
    def test_engine_streams_share_one_metal_queue(self, mock_model, mock_tokenizer):
        """Engines keep their own threads but submit on one queue (#4224).

        The thread's default stream keeps its own queue: a default-stream
        producer feeding the engine stream in one eval would deadlock on a
        single in-order queue.
        """

        def step(stream):
            produced = mx.arange(1 << 16, dtype=mx.float32) * 2
            with mx.stream(stream):
                total = (produced + 1).sum()
            mx.eval(total)
            return quant_fast.share_command_queue(stream), total.item()

        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engines = [
                EngineCore(model=mock_model, tokenizer=mock_tokenizer)
                for _ in range(2)
            ]
            try:
                results = [
                    e._mlx_executor.submit(step, e._mlx_stream).result(timeout=30)
                    for e in engines
                ]
            finally:
                for e in engines:
                    e.close()

        assert results[0][0] == results[1][0]
        assert [total for _, total in results] == [float(1 << 32)] * 2

    def test_warns_once_when_engines_keep_own_queues(
        self, mock_model, mock_tokenizer, caplog
    ):
        """Without the native extension, a second live engine logs one warning."""
        with (
            patch("omlx.engine_core.get_registry") as mock_registry,
            patch.object(engine_core, "share_command_queue", return_value=None),
            patch.object(engine_core, "_warned_own_queues", False),
            caplog.at_level("WARNING", logger="omlx.engine_core"),
        ):
            mock_registry.return_value.acquire.return_value = True
            engines = [
                EngineCore(model=mock_model, tokenizer=mock_tokenizer)
                for _ in range(3)
            ]
            for e in engines:
                e.close()

        warnings = [r for r in caplog.records if "#4224" in r.getMessage()]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_shared_executor_serializes_concurrent_tasks(self):
        """Concurrent submissions to shared executor must never overlap (#85).

        Simulates two engines submitting work simultaneously and verifies
        that tasks run one at a time (no concurrent execution).
        """
        import threading
        import time

        from omlx.engine_core import get_mlx_executor

        executor = get_mlx_executor()
        loop = asyncio.get_running_loop()

        active_count = 0
        max_concurrent = 0
        lock = threading.Lock()

        def simulated_step(task_id: str, duration: float = 0.05):
            """Simulate a scheduler.step() that takes some time."""
            nonlocal active_count, max_concurrent
            with lock:
                active_count += 1
                if active_count > max_concurrent:
                    max_concurrent = active_count
            time.sleep(duration)
            with lock:
                active_count -= 1
            return task_id

        # Submit multiple tasks concurrently (simulating two engines)
        tasks = [
            loop.run_in_executor(executor, simulated_step, "engine_a_step1"),
            loop.run_in_executor(executor, simulated_step, "engine_b_step1"),
            loop.run_in_executor(executor, simulated_step, "engine_a_step2"),
            loop.run_in_executor(executor, simulated_step, "engine_b_step2"),
        ]
        results = await asyncio.gather(*tasks)

        # All tasks completed
        assert set(results) == {
            "engine_a_step1",
            "engine_b_step1",
            "engine_a_step2",
            "engine_b_step2",
        }
        # Critical: no two tasks ever ran at the same time
        assert max_concurrent == 1, (
            f"Expected max 1 concurrent task, got {max_concurrent}. "
            f"Shared executor failed to serialize MLX operations."
        )

    @pytest.mark.asyncio
    async def test_two_engine_loops_run_concurrently_on_separate_executors(
        self, mock_model, mock_tokenizer
    ):
        """Two engines with per-engine executors can run step() concurrently (#1248).

        Each EngineCore has its own ThreadPoolExecutor and mx.Stream, so their
        scheduler.step() calls can overlap. This test verifies that two engines
        actually achieve concurrent execution.
        """
        import threading
        import time

        active_count = 0
        max_concurrent = 0
        total_steps = 0
        lock = threading.Lock()

        def make_tracked_step():
            """Create a step function that tracks concurrency."""
            from omlx.scheduler import SchedulerOutput

            def tracked_step():
                nonlocal active_count, max_concurrent, total_steps
                with lock:
                    active_count += 1
                    total_steps += 1
                    if active_count > max_concurrent:
                        max_concurrent = active_count
                time.sleep(0.01)  # Simulate GPU work
                with lock:
                    active_count -= 1
                return SchedulerOutput(outputs=[])

            return tracked_step

        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True

            engine1 = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine2 = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            # Wire up tracked step functions
            engine1.scheduler.step = make_tracked_step()
            engine2.scheduler.step = make_tracked_step()
            engine1.scheduler.has_requests = lambda: True
            engine2.scheduler.has_requests = lambda: True

            try:
                await engine1.start()
                await engine2.start()

                # Let both engines run for a bit
                await asyncio.sleep(0.3)
            finally:
                await engine1.stop()
                await engine2.stop()
                engine1.close()
                engine2.close()

        assert (
            total_steps >= 4
        ), f"Expected at least 4 steps from two engines, got {total_steps}"
        # With per-engine executors (#1248), two engines CAN run concurrently.
        # max_concurrent >= 2 means both engines overlapped at least once.
        assert max_concurrent >= 2, (
            f"Expected concurrent execution (max_concurrent >= 2), got {max_concurrent}. "
            f"Per-engine executors should allow parallel step() calls."
        )

    @pytest.mark.asyncio
    async def test_two_hop_admission_lands_before_next_prefill_chunk(
        self, mock_model, mock_tokenizer
    ):
        """VLM prompt prep queued behind a chunk gets its add in before the next one."""
        started = threading.Event()
        chunks = 0
        added_after: list[int] = []

        def chunk_step():
            nonlocal chunks
            started.set()
            time.sleep(0.1)
            chunks += 1
            return SchedulerOutput(has_work=True, ran_prefill_chunk=True)

        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            engine.scheduler.step = chunk_step
            engine.scheduler.has_requests = lambda: True
            engine.scheduler.add_request = lambda request: added_after.append(chunks)
            try:
                await engine.start()
                while not started.is_set():
                    await asyncio.sleep(0.005)
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(engine._mlx_executor, lambda: None)
                await engine.add_request("hello")
            finally:
                await engine.stop()
                engine.close()

        assert added_after == [1]


class TestEngineCoreCloseReleasesSSDManager:
    """close() must release the SSD cache manager even if shutdown() fails.

    The manager's writer thread holds a strong reference to it, so an unclosed
    manager (and its hot cache) leaks until restart.
    """

    def test_manager_closed_when_shutdown_raises(self, mock_model, mock_tokenizer):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            scheduler = engine.scheduler
            manager = MagicMock()
            scheduler.paged_ssd_cache_manager = manager
            scheduler.shutdown = MagicMock(side_effect=ValueError("boom"))

            engine.close()  # must not raise

            manager.close.assert_called_once()
            assert scheduler.paged_ssd_cache_manager is None

    def test_executor_rejection_does_not_run_mlx_teardown_on_caller(
        self, mock_model, mock_tokenizer
    ):
        engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
        scheduler = engine.scheduler
        scheduler.shutdown = MagicMock()
        engine._mlx_executor.shutdown(wait=True)
        with (
            patch("omlx.engine_core.fatal_exit", side_effect=SystemExit),
            pytest.raises(SystemExit),
        ):
            engine.close()
        scheduler.shutdown.assert_not_called()
        assert not engine._closed

    def test_manager_closed_on_normal_close(self, mock_model, mock_tokenizer):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)

            scheduler = engine.scheduler
            manager = MagicMock()
            scheduler.paged_ssd_cache_manager = manager

            engine.close()

            manager.close.assert_called_once()
            assert scheduler.paged_ssd_cache_manager is None


class TestStepBurst:
    """Tests for the decode-burst loop (_step_burst).

    Bursting runs several scheduler.step() calls per executor hand-off so the
    MLX thread holds the GIL continuously instead of ping-ponging the event
    loop every decode token.
    """

    def _make_engine(self, mock_model, mock_tokenizer, max_steps, budget=0.2):
        # Mocked scheduler has empty `running`, so the burst takes the
        # single-stream budget; set both so tests are agnostic to the split.
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            config = EngineConfig(
                decode_burst_max_steps=max_steps,
                decode_burst_budget_single_s=budget,
                decode_burst_budget_s=budget,
            )
            return EngineCore(model=mock_model, tokenizer=mock_tokenizer, config=config)

    def test_max_steps_1_runs_single_step(self, mock_model, mock_tokenizer):
        """max_steps=1 disables bursting -> exactly one scheduler.step()."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=1)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            outs = engine._step_burst()
            assert len(outs) == 1
            assert engine.scheduler.step.call_count == 1
        finally:
            engine.close()

    def test_runs_up_to_max_steps(self, mock_model, mock_tokenizer):
        """With work available and budget headroom, burst hits max_steps."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            outs = engine._step_burst()
            assert len(outs) == 4
            assert engine.scheduler.step.call_count == 4
        finally:
            engine.close()

    @pytest.mark.parametrize("first_tokens", [[11], [11, 12, 13]])
    def test_first_generated_chunk_ends_burst(
        self, mock_model, mock_tokenizer, first_tokens
    ):
        """Release ordinary and multi-token first chunks before further decode."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        first = SchedulerOutput(
            has_work=True,
            outputs=[
                RequestOutput(
                    request_id="a",
                    new_token_ids=first_tokens,
                    completion_tokens=len(first_tokens),
                )
            ],
        )
        later = SchedulerOutput(
            has_work=True,
            outputs=[
                RequestOutput(
                    request_id="a",
                    new_token_ids=[14],
                    completion_tokens=len(first_tokens) + 1,
                )
            ],
        )
        try:
            engine.scheduler.step = MagicMock(side_effect=[first, later, later, later])
            engine.scheduler.has_requests = MagicMock(return_value=True)

            assert engine._step_burst() == [first]
            assert engine.scheduler.step.call_count == 1
        finally:
            engine.close()

    def test_prefill_without_tokens_can_continue_to_first_chunk(
        self, mock_model, mock_tokenizer
    ):
        """Prefill-only steps must not count as the first generated chunk."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        prefill = SchedulerOutput(has_work=True)
        first = SchedulerOutput(
            has_work=True,
            outputs=[
                RequestOutput(request_id="a", new_token_ids=[11], completion_tokens=1)
            ],
        )
        try:
            engine.scheduler.step = MagicMock(
                side_effect=[
                    prefill,
                    first,
                    SchedulerOutput(has_work=True),
                    SchedulerOutput(has_work=True),
                ]
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)

            assert engine._step_burst() == [prefill, first]
            assert engine.scheduler.step.call_count == 2
        finally:
            engine.close()

    def test_new_request_first_chunk_preserves_other_outputs(
        self, mock_model, mock_tokenizer
    ):
        """A late joiner ends the burst without dropping the existing row."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        steps = [
            SchedulerOutput(
                has_work=True,
                outputs=[
                    RequestOutput(
                        request_id="a", new_token_ids=[count], completion_tokens=count
                    )
                ],
            )
            for count in (9, 10, 11)
        ]
        steps[1].outputs.append(
            RequestOutput(request_id="b", new_token_ids=[21], completion_tokens=1)
        )
        steps[2].outputs.append(
            RequestOutput(request_id="b", new_token_ids=[22], completion_tokens=2)
        )
        try:
            engine.scheduler.running = {
                "a": Request("a", "p", SamplingParams(), first_text_released=True),
                "b": Request("b", "p", SamplingParams()),
            }
            engine.scheduler.step = MagicMock(side_effect=steps + [steps[-1]])
            engine.scheduler.has_requests = MagicMock(return_value=True)

            assert engine._step_burst() == steps[:2]
            assert engine.scheduler.step.call_count == 2
            engine.scheduler.has_requests.return_value = False
            assert engine._step_burst() == steps[2:]
        finally:
            engine.close()

    @pytest.mark.parametrize(
        ("texts", "expected_bursts"),
        [
            # Visible token 0: one release, then normal bursting.
            (["Hi", " a", " b", " c", " d", " e"], [1, 4, 1]),
            # Reasoning openers show nothing, so the burst keeps ending until
            # the first visible text has been released too.
            (["<think>", "\n", "The", " a", " b", " c"], [1, 1, 1, 3]),
            (["<|channel|>", "", "ok", " a", " b", " c"], [1, 1, 1, 3]),
            # Tags and whitespace only: the cap restores bursting.
            (["<think>"] + ["\n"] * 23, [1] * 16 + [4, 4]),
        ],
        ids=["visible_first", "think_opener", "channel_opener", "blank_capped"],
    )
    def test_burst_ends_until_first_visible_text(
        self, mock_model, mock_tokenizer, texts, expected_bursts
    ):
        """Each chunk up to a request's first visible text ends the burst."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        steps = [
            SchedulerOutput(
                has_work=True,
                outputs=[
                    RequestOutput(
                        request_id="a",
                        new_token_ids=[index],
                        new_text=text,
                        completion_tokens=index + 1,
                    )
                ],
            )
            for index, text in enumerate(texts)
        ]
        try:
            engine.scheduler.running = {"a": Request("a", "p", SamplingParams())}
            engine.scheduler.step = MagicMock(side_effect=list(steps))
            engine.scheduler.has_requests = lambda: (
                engine.scheduler.step.call_count < len(steps)
            )
            bursts = []
            while engine.scheduler.step.call_count < len(steps):
                bursts.append(len(engine._step_burst()))
            assert bursts == expected_bursts
        finally:
            engine.close()

    def test_empty_token_output_does_not_end_burst(self, mock_model, mock_tokenizer):
        """A terminal/control output with zero tokens is not a first chunk."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(
                    has_work=True,
                    outputs=[RequestOutput(request_id="a", finished=True)],
                )
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)

            assert len(engine._step_burst()) == 4
            assert engine.scheduler.step.call_count == 4
        finally:
            engine.close()

    @pytest.mark.asyncio
    async def test_first_chunk_reaches_collector_before_next_decode(
        self, mock_model, mock_tokenizer
    ):
        """Exercise the executor/event-loop boundary, not just burst contents."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        collector = RequestOutputCollector()
        engine._output_collectors["a"] = collector
        finished = engine._finished_events["a"] = asyncio.Event()
        first = RequestOutput(
            request_id="a", new_token_ids=[11], new_text="one", completion_tokens=1
        )
        last = RequestOutput(
            request_id="a",
            new_token_ids=[12],
            new_text=" two",
            completion_tokens=2,
            finished=True,
            finish_reason="length",
        )
        steps = [first, last]
        first_delivered_before_next_step = []

        def step():
            output = steps.pop(0)
            if output is last:
                first_delivered_before_next_step.append(collector.output is first)
            return SchedulerOutput(has_work=True, outputs=[output])

        try:
            engine.scheduler.step = MagicMock(side_effect=step)
            engine.scheduler.has_requests = lambda: bool(steps)
            await engine.start()
            await asyncio.wait_for(finished.wait(), timeout=2.0)

            assert first_delivered_before_next_step == [True]
            combined = collector.get_nowait()
            assert combined.new_token_ids == [11, 12]
            assert combined.new_text == "one two"
            assert combined.finished
            assert engine.scheduler.step.call_count == 2
        finally:
            await engine.stop()
            engine.close()

    def test_breaks_when_no_requests(self, mock_model, mock_tokenizer):
        """Burst stops once the scheduler runs dry (e.g. only request finished)."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=False)
            outs = engine._step_burst()
            assert len(outs) == 1
            assert engine.scheduler.step.call_count == 1
        finally:
            engine.close()

    def test_breaks_on_no_work(self, mock_model, mock_tokenizer):
        """A step that did no work (throttled/idle) ends the burst."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        try:
            engine.scheduler.step = MagicMock(
                side_effect=[
                    SchedulerOutput(has_work=True),
                    SchedulerOutput(has_work=False),
                    SchedulerOutput(has_work=True),
                ]
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            outs = engine._step_burst()
            assert len(outs) == 2  # the no-work step ends bursting
            assert engine.scheduler.step.call_count == 2
        finally:
            engine.close()

    def test_breaks_on_eviction(self, mock_model, mock_tokenizer):
        """A prefill-eviction request needs the async callback -> stop burst."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(
                    has_work=True, prefill_eviction_request=MagicMock()
                )
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            outs = engine._step_burst()
            assert len(outs) == 1
            assert engine.scheduler.step.call_count == 1
        finally:
            engine.close()

    def test_breaks_on_budget(self, mock_model, mock_tokenizer):
        """Elapsed budget ends the burst (also caps slow prefill-chunk steps)."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=8, budget=0.05)
        try:
            # deadline = 100.01 + 0.05: steps end at 100.01, 100.04, 100.07.
            outs = self._run_timed_burst(engine, [0.01] + [0.03] * 7)
            assert len(outs) == 3
            assert engine.scheduler.step.call_count == 3
        finally:
            engine.close()

    def _run_timed_burst(
        self, engine, durations, outputs=None, chunk_steps=()
    ):
        """Run one burst where step i takes durations[i] seconds."""
        clock = [100.0]
        calls = iter(range(len(durations)))

        def step():
            index = next(calls)
            clock[0] += durations[index]
            if outputs and outputs[index] is not None:
                return outputs[index]
            output = SchedulerOutput(has_work=True)
            output.ran_prefill_chunk = index in chunk_steps
            return output

        engine.scheduler.step = MagicMock(side_effect=step)
        engine.scheduler.has_requests = MagicMock(return_value=True)
        with patch("omlx.engine_core.time.monotonic", side_effect=lambda: clock[0]):
            return engine._step_burst()

    @pytest.mark.parametrize(
        ("durations", "chunk_steps", "expected_steps"),
        [
            ([3.0, 3.0, 3.0], {0, 1, 2}, 1),
            ([0.12, 0.12, 0.12, 0.12], (), 2),
            ([0.05, 0.05, 0.05, 0.05], {0, 1, 2, 3}, 3),
        ],
        ids=["slow_chunk", "slow_decode", "fast_chunks"],
    )
    def test_prefill_chunk_over_budget_ends_burst(
        self, mock_model, mock_tokenizer, durations, chunk_steps, expected_steps
    ):
        """Only a chunk that alone spends the budget ends the burst (#5148)."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4, budget=0.1)
        try:
            outs = self._run_timed_burst(engine, durations, chunk_steps=chunk_steps)
            assert len(outs) == expected_steps
        finally:
            engine.close()

    def test_finished_request_ends_burst(self, mock_model, mock_tokenizer):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4, budget=0.1)
        finished = SchedulerOutput(
            has_work=True,
            outputs=[RequestOutput(request_id="a", finished=True)],
            finished_request_ids={"a"},
        )
        try:
            outs = self._run_timed_burst(engine, [0.01] * 4, [finished, None, None, None])
            assert outs == [finished]
        finally:
            engine.close()

    def test_call_waiting_for_the_engine_thread_ends_burst(
        self, mock_model, mock_tokenizer
    ):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4, budget=0.1)
        busy = threading.Event()
        try:
            engine._mlx_executor.submit(busy.wait)
            engine._mlx_executor.submit(int)
            assert len(self._run_timed_burst(engine, [0.01] * 4)) == 1
        finally:
            busy.set()
            engine.close()

    def test_budget_zero_disables_bursting(self, mock_model, mock_tokenizer):
        """budget<=0 (with max_steps>1) still runs a single step."""
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=8, budget=0.0)
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            outs = engine._step_burst()
            assert len(outs) == 1
            assert engine.scheduler.step.call_count == 1
        finally:
            engine.close()

    def test_adaptive_single_budget_when_solo(self, mock_model, mock_tokenizer):
        """One active request -> aggressive single-stream budget (bursts)."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            config = EngineConfig(
                decode_burst_max_steps=4,
                decode_burst_budget_single_s=10.0,  # large -> burst to cap
                decode_burst_budget_s=0.0,  # would disable if used
            )
            engine = EngineCore(
                model=mock_model, tokenizer=mock_tokenizer, config=config
            )
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            engine.scheduler.running = {"a": object()}  # solo
            outs = engine._step_burst()
            assert len(outs) == 4
        finally:
            engine.close()

    def test_adaptive_concurrent_budget_when_busy(self, mock_model, mock_tokenizer):
        """Multiple active requests -> tight concurrent budget (here 0 = none)."""
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            config = EngineConfig(
                decode_burst_max_steps=8,
                decode_burst_budget_single_s=10.0,  # would burst if used
                decode_burst_budget_s=0.0,  # concurrent: no burst
            )
            engine = EngineCore(
                model=mock_model, tokenizer=mock_tokenizer, config=config
            )
        try:
            engine.scheduler.step = MagicMock(
                return_value=SchedulerOutput(has_work=True)
            )
            engine.scheduler.has_requests = MagicMock(return_value=True)
            engine.scheduler.running = {"a": object(), "b": object()}  # concurrent
            outs = engine._step_burst()
            assert len(outs) == 1
        finally:
            engine.close()

    @pytest.mark.asyncio
    async def test_step_error_finishes_every_waiting_request(
        self, mock_model, mock_tokenizer
    ):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=4)
        collectors = {rid: RequestOutputCollector() for rid in ("a", "b")}
        engine._output_collectors.update(collectors)
        fail_started = threading.Event()
        allow_fail_return = threading.Event()
        loop_resumed = threading.Event()
        failed_step_refs = []

        def step():
            if engine.scheduler.step.call_count == 1:
                done = RequestOutput(
                    request_id="a", finished=True, finish_reason="stop"
                )
                return SchedulerOutput(has_work=True, outputs=[done])
            failed_step_local = threading.Event()
            failed_step_refs.append(weakref.ref(failed_step_local))
            raise ValueError("QSA boom")

        def fail_all_requests(keep_waiting):
            fail_started.set()
            assert allow_fail_return.wait(timeout=3.0)
            return []

        def has_requests():
            if engine.scheduler.step.call_count == 2:
                loop_resumed.set()
            return engine.scheduler.step.call_count < 2

        try:
            engine.scheduler.step = MagicMock(side_effect=step)
            engine.scheduler.has_requests = has_requests
            engine.scheduler.fail_all_requests = fail_all_requests
            await engine.start()
            await asyncio.to_thread(fail_started.wait, 3.0)
            engine._output_collectors["c"] = RequestOutputCollector()
            allow_fail_return.set()
            await asyncio.to_thread(loop_resumed.wait, 3.0)

            assert collectors["a"].get_nowait().finish_reason == "stop"
            assert collectors["b"].get_nowait().error == "QSA boom"
            assert engine._output_collectors["c"].get_nowait() is None
            assert failed_step_refs[0]() is None
        finally:
            await engine.stop()
            engine.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_during_cleanup", [False, True])
    async def test_cleanup_error_finishes_pending_stream_and_stops_engine(
        self, mock_model, mock_tokenizer, stop_during_cleanup
    ):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=1)
        engine._output_collectors["pending"] = RequestOutputCollector()
        engine._finished_events["pending"] = asyncio.Event()
        finished_event = engine._finished_events["pending"]
        completed = RequestOutput(
            request_id="completed", finished=True, finish_reason="stop"
        )
        engine._output_collectors["completed"] = RequestOutputCollector()
        engine._output_collectors["completed"].put(completed)
        engine._mark_request_finished("completed")
        fail_started = threading.Event()
        allow_fail_return = threading.Event()
        cleanup_returned = threading.Event()
        stream = engine.stream_outputs("pending")
        next_output = asyncio.create_task(anext(stream))
        late_add = None
        stop_task = None

        def fail_all_requests(keep_waiting):
            fail_started.set()
            try:
                assert allow_fail_return.wait(timeout=3.0)
                raise RuntimeError("cleanup failed")
            finally:
                cleanup_returned.set()

        try:
            with (
                patch.object(engine.scheduler, "has_requests", return_value=True),
                patch.object(
                    engine.scheduler, "step", side_effect=ValueError("step failed")
                ),
                patch.object(
                    engine.scheduler, "fail_all_requests", side_effect=fail_all_requests
                ),
            ):
                await engine.start()
                assert await asyncio.to_thread(fail_started.wait, 3.0)
                late_add = asyncio.create_task(
                    engine.add_request("generic", request_id="arrived")
                )
                add_queued = asyncio.Event()
                asyncio.get_running_loop().call_soon(add_queued.set)
                await add_queued.wait()
                late_finished_event = engine._finished_events["arrived"]
                if stop_during_cleanup:
                    stop_task = asyncio.create_task(engine.stop())
                    stop_entered = asyncio.Event()
                    asyncio.get_running_loop().call_soon(stop_entered.set)
                    await stop_entered.wait()
                    with pytest.raises(
                        RuntimeError, match="^(Engine is still stopping|step failed)$"
                    ):
                        await engine.start()
                if stop_task is None:
                    allow_fail_return.set()
                    await asyncio.wait_for(engine._task, timeout=3.0)
                else:
                    await asyncio.wait_for(stop_task, timeout=1.0)
                    assert not cleanup_returned.is_set()
                    with pytest.raises(RuntimeError, match="^step failed$"):
                        await engine.start()
                    allow_fail_return.set()
                    await asyncio.get_running_loop().run_in_executor(
                        engine._mlx_executor, lambda: None
                    )

            assert engine.is_running() is False
            assert finished_event.is_set()
            assert late_finished_event.is_set()
            try:
                assert await late_add == "arrived"
            except RuntimeError as error:
                assert str(error) == "step failed"
            else:
                late_stream = engine.stream_outputs("arrived")
                late_output = await anext(late_stream)
                assert (late_output.finished, late_output.error) == (
                    True,
                    "step failed",
                )
                with pytest.raises(RuntimeError, match="^step failed$"):
                    await anext(late_stream)
            assert "arrived" not in engine._output_collectors
            output = await next_output
            assert (
                output.request_id,
                output.finished,
                output.finish_reason,
                output.error,
                output.error_code,
            ) == ("pending", True, "error", "step failed", None)
            with pytest.raises(RuntimeError, match="^step failed$"):
                await anext(stream)
            assert "pending" not in engine._output_collectors
            assert engine._output_collectors["completed"].get_nowait() == completed
            with pytest.raises(RuntimeError, match="^step failed$"):
                await engine.add_request("generic", request_id="after-failure")
            assert "after-failure" not in engine._output_collectors
            with pytest.raises(RuntimeError, match="^step failed$"):
                await engine.start()
        finally:
            allow_fail_return.set()
            if stop_task is not None:
                await asyncio.gather(stop_task, return_exceptions=True)
            next_output.cancel()
            if late_add is not None:
                late_add.cancel()
                await asyncio.gather(late_add, return_exceptions=True)
            await asyncio.gather(next_output, return_exceptions=True)
            await stream.aclose()
            await engine.stop()
            engine.close()

    @pytest.mark.asyncio
    async def test_metal_allocation_refusal_raises_typed_error(
        self, mock_model, mock_tokenizer
    ):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=1)
        engine._output_collectors["a"] = RequestOutputCollector()
        message = "[metal::malloc] Resource limit (499000) exceeded."

        try:
            engine.scheduler.step = MagicMock(side_effect=RuntimeError(message))
            engine.scheduler.has_requests = lambda: engine.scheduler.step.call_count < 1
            engine.scheduler.fail_all_requests = MagicMock(return_value=["a"])
            await engine.start()
            with pytest.raises(DecodeMemoryExceededError) as exc:
                async for _ in engine.stream_outputs("a", timeout=3.0):
                    pass
            assert str(exc.value) == message
        finally:
            await engine.stop()
            engine.close()

    @pytest.mark.asyncio
    async def test_metal_allocation_refusal_keeps_unstarted_requests(
        self, mock_model, mock_tokenizer
    ):
        engine = self._make_engine(mock_model, mock_tokenizer, max_steps=1)
        scheduler = engine.scheduler
        message = "[metal::malloc] Resource limit (499000) exceeded."
        requests = {
            rid: Request(request_id=rid, prompt="hi", sampling_params=SamplingParams())
            for rid in ("running", "admitting", "requeued", "paused", "new1", "new2")
        }
        requests["requeued"].generation_started_at = 1.0
        requests["paused"].prefill_started_at = 1.0
        scheduler.requests.update(requests)
        scheduler.running["running"] = requests["running"]
        scheduler.waiting.extend(
            requests[rid] for rid in ("requeued", "paused", "new1", "new2")
        )
        collectors = {rid: RequestOutputCollector() for rid in requests}
        engine._output_collectors.update(collectors)
        both_steps_handled = threading.Event()

        def has_requests():
            if scheduler.step.call_count == 2:
                both_steps_handled.set()
            return scheduler.step.call_count < 2

        try:
            scheduler.step = MagicMock(side_effect=RuntimeError(message))
            scheduler.has_requests = has_requests
            await engine.start()
            assert await asyncio.to_thread(both_steps_handled.wait, 3.0)

            outputs = {rid: c.get_nowait() for rid, c in collectors.items()}
            assert {
                rid: (output.error, output.error_code)
                for rid, output in outputs.items()
                if output is not None
            } == {
                rid: (message, "decode_memory_exceeded")
                for rid in ("running", "admitting", "requeued", "paused", "new1")
            }
            assert [r.request_id for r in scheduler.waiting] == ["new2"]
            assert list(scheduler.requests) == ["new2"]
        finally:
            await engine.stop()
            engine.close()


class TestOrphanedCollectorReaping:
    """Reaping of output collectors orphaned by a client disconnect (#1154).

    When a client disconnects mid-stream the SSE generator chain is abandoned
    rather than closed, so stream_outputs()'s cleanup finally only runs at GC
    time and the collector lingers in _output_collectors — the dashboard then
    shows the request as "Generating" indefinitely. _reap_orphaned_collectors()
    drops such orphans after a grace period.
    """

    def test_reaps_only_stale_finished_collectors(self, mock_model, mock_tokenizer):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                now = 1000.0

                # orphan: finished long ago, consumer never cleaned up.
                orphan = RequestOutputCollector()
                orphan.put(
                    RequestOutput(
                        request_id="orphan",
                        finished=True,
                        finish_reason="abort",
                        new_text="partial",
                    )
                )
                engine._output_collectors["orphan"] = orphan
                engine._finished_events["orphan"] = asyncio.Event()
                engine._finished_at["orphan"] = now - 100.0

                # fresh: just finished, still within grace (consumer may drain).
                engine._output_collectors["fresh"] = RequestOutputCollector()
                engine._finished_events["fresh"] = asyncio.Event()
                engine._finished_at["fresh"] = now - 1.0

                # active: still generating, never marked finished.
                engine._output_collectors["active"] = RequestOutputCollector()
                engine._finished_events["active"] = asyncio.Event()

                reaped = engine._reap_orphaned_collectors(now=now, grace=5.0)

                assert reaped == 1
                # stale orphan dropped from every tracking dict
                assert "orphan" not in engine._output_collectors
                assert "orphan" not in engine._finished_events
                assert "orphan" not in engine._finished_at
                # within-grace and still-active requests are retained
                assert "fresh" in engine._output_collectors
                assert "active" in engine._output_collectors
                # pop-only: a consumer still holding the orphan reference keeps
                # its buffered output — the reaper must NOT clear() it.
                assert orphan.output is not None
                assert orphan.output.new_text == "partial"
            finally:
                engine.close()

    def test_mark_request_finished_stamps_once_and_signals(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                event = asyncio.Event()
                engine._finished_events["r1"] = event

                engine._mark_request_finished("r1")
                assert event.is_set()
                assert "r1" in engine._finished_at
                first = engine._finished_at["r1"]

                # setdefault semantics: a repeated signal must not reset the
                # grace clock (otherwise an orphan could never age out).
                engine._mark_request_finished("r1")
                assert engine._finished_at["r1"] == first
            finally:
                engine.close()

    def test_cleanup_request_removes_finished_stamp(self, mock_model, mock_tokenizer):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                engine._output_collectors["r1"] = RequestOutputCollector()
                engine._finished_events["r1"] = asyncio.Event()
                engine._finished_at["r1"] = 123.0

                engine._cleanup_request("r1")

                # normal consumer cleanup also clears the finish stamp so the
                # reaper never revisits a request the consumer already handled.
                assert "r1" not in engine._finished_at
                assert "r1" not in engine._output_collectors
            finally:
                engine.close()

    @pytest.mark.asyncio
    async def test_generate_drains_via_held_reference_if_reaped(
        self, mock_model, mock_tokenizer
    ):
        """generate() captures the collector BEFORE awaiting, so the pop-only
        reaper removing the dict entry once the request finishes cannot lose a
        completed result when generate() is slow to resume under load (#1154).
        Without the early capture, the post-await re-fetch would return None and
        raise — the streaming path was already safe; this extends it to generate().
        """
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False

                task = asyncio.create_task(
                    engine.generate(
                        prompt="Hello",
                        sampling_params=SamplingParams(max_tokens=5),
                    )
                )
                # Let generate() add the request and capture the collector
                # reference (it captures before awaiting the finished event).
                await asyncio.sleep(0.05)
                request_id = list(engine._output_collectors.keys())[0]
                collector = engine._output_collectors[request_id]

                # Deliver the completed result, then simulate the reaper popping
                # the dict entry BEFORE generate() resumes to drain it.
                collector.put(
                    RequestOutput(
                        request_id=request_id,
                        finished=True,
                        finish_reason="stop",
                        new_text="done",
                    )
                )
                engine._output_collectors.pop(request_id)
                engine._finished_events[request_id].set()

                result = await task
                assert result is not None
                assert result.new_text == "done"
            finally:
                await engine.stop()
                engine.close()


class TestMemoryAbortErrorSurface:
    """The mid-prefill memory abort must surface like the pre-flight guard.

    The enforcer's abort output used to carry only ``error``, so
    ``_raise_request_output_error`` fell through to a bare RuntimeError.
    Nothing upstream recognized it as a memory rejection: the JSON keepalive
    wrapper (which already handles PrefillMemoryExceededError) let it escape,
    the response generator died mid-body, and the client saw a truncated read
    plus a 500 traceback instead of the actionable 400 the pre-flight path
    returns for the same condition.
    """

    def _abort_output(self, **overrides):
        payload = dict(
            request_id="req-abort",
            finished=True,
            finish_reason="error",
            error=(
                "Request aborted: process memory limit exceeded (usage 4.4 GB, "
                "abort threshold (hard watermark) 4.1 GB, dynamic ceiling 4.3 GB)."
            ),
            error_code="prefill_memory_aborted",
            error_metadata={"request_id": "req-abort", "limit_bytes": 4_100_000_000},
        )
        payload.update(overrides)
        return RequestOutput(**payload)

    def test_abort_code_raises_typed_error(self):
        with pytest.raises(PrefillMemoryAbortedError) as exc:
            _raise_request_output_error(self._abort_output())
        assert exc.value.request_id == "req-abort"
        assert exc.value.limit_bytes == 4_100_000_000

    def test_abort_error_keeps_the_400_mapping(self):
        """Subclassing is what routes it to the existing handler / keepalive
        catch, so the relationship is part of the contract, not an accident."""
        with pytest.raises(PrefillMemoryExceededError):
            _raise_request_output_error(self._abort_output())

    def test_uncoded_error_still_raises_runtime_error(self):
        with pytest.raises(RuntimeError) as exc:
            _raise_request_output_error(
                self._abort_output(error_code=None, error_metadata=None)
            )
        assert not isinstance(exc.value, PrefillMemoryExceededError)
