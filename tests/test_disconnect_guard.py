# SPDX-License-Identifier: Apache-2.0
"""
Tests for _run_with_disconnect_guard in server module.

Tests cover:
- Normal completion returns result
- Client disconnect cancels task
- Fast completion has no overhead from polling
"""

import asyncio
from contextlib import suppress
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest

import omlx.server as server
from omlx.engine_pool import EngineEntry, EnginePool


class TestDisconnectGuard:
    """Tests for _run_with_disconnect_guard."""

    @pytest.fixture
    def mock_request_connected(self):
        """Mock HTTP request that stays connected."""
        request = AsyncMock()
        request.is_disconnected = AsyncMock(return_value=False)
        return request

    @pytest.fixture
    def mock_request_disconnects(self):
        """Mock HTTP request that disconnects after first check."""
        request = AsyncMock()
        request.is_disconnected = AsyncMock(side_effect=[False, True])
        return request

    @pytest.mark.asyncio
    async def test_normal_completion(self, mock_request_connected):
        """Test that normal completion returns result."""
        from omlx.server import _run_with_disconnect_guard

        async def fake_generate():
            return "result"

        result = await _run_with_disconnect_guard(
            mock_request_connected, fake_generate(), poll_interval=0.1
        )
        assert result == "result"

    @pytest.mark.asyncio
    async def test_disconnect_cancels_task(self, mock_request_disconnects):
        """Test that disconnect cancels the running task."""
        from omlx.server import _run_with_disconnect_guard

        cancel_detected = False

        async def slow_generate():
            nonlocal cancel_detected
            try:
                await asyncio.sleep(10)
                return "should not reach"
            except asyncio.CancelledError:
                cancel_detected = True
                raise

        result = await _run_with_disconnect_guard(
            mock_request_disconnects, slow_generate(), poll_interval=0.1
        )

        assert result is None  # Client disconnected
        assert cancel_detected  # Task was actually cancelled

    @pytest.mark.asyncio
    async def test_fast_completion_no_disconnect_check(self, mock_request_connected):
        """Test that fast completions finish without disconnect check."""
        from omlx.server import _run_with_disconnect_guard

        async def fast_generate():
            return "fast_result"

        result = await _run_with_disconnect_guard(
            mock_request_connected, fast_generate(), poll_interval=1.0
        )
        assert result == "fast_result"
        # Task completed before poll interval, so is_disconnected should not be called
        mock_request_connected.is_disconnected.assert_not_called()

    @pytest.mark.asyncio
    async def test_disconnect_during_long_generation(self):
        """Test disconnect detection during a long-running generation."""
        from omlx.server import _run_with_disconnect_guard

        call_count = 0

        async def delayed_disconnect():
            nonlocal call_count
            call_count += 1
            # Stay connected for 2 checks, then disconnect
            return call_count > 2

        mock_request = AsyncMock()
        mock_request.is_disconnected = delayed_disconnect

        async def slow_generate():
            await asyncio.sleep(10)
            return "should not reach"

        result = await _run_with_disconnect_guard(
            mock_request, slow_generate(), poll_interval=0.05
        )

        assert result is None
        assert call_count == 3  # Connected, connected, disconnected

    @pytest.mark.asyncio
    async def test_task_exception_propagates(self, mock_request_connected):
        """Test that task exceptions propagate correctly."""
        from omlx.server import _run_with_disconnect_guard

        async def failing_generate():
            raise ValueError("generation failed")

        with pytest.raises(ValueError, match="generation failed"):
            await _run_with_disconnect_guard(
                mock_request_connected, failing_generate(), poll_interval=0.1
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pending_unload", [False, True])
    async def test_stream_disconnect_releases_lease_with_pool_lock_held(
        self, pending_unload, monkeypatch
    ):
        """ASGI cancellation must not permanently pin the streamed model."""
        pool = EnginePool()
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        pool._entries["model"] = EngineEntry(
            model_id="model",
            model_path="/models/model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1,
            engine=engine,
            last_access=1.0,
            in_use=1,
        )
        if pending_unload:
            pool._entries["model"].pending_unload_reason = "manual unload"
        unload = AsyncMock()
        lease = server._LLMEngineLease(model_id="model")

        async def blocked_stream():
            await anyio.sleep_forever()
            yield "unreachable"

        async def consume_stream():
            async for _ in server._release_after_stream(blocked_stream(), lease):
                pass

        monkeypatch.setattr(pool, "_unload_pending_if_idle_locked", unload)
        await pool._lock.acquire()
        try:
            with patch.object(server, "get_engine_pool", return_value=pool):
                async with anyio.create_task_group() as task_group:
                    task_group.start_soon(consume_stream)
                    await anyio.sleep(0.01)
                    task_group.cancel_scope.cancel()

            assert lease.released is True
            assert pool._entries["model"].in_use == int(pending_unload)
            if pending_unload:
                assert len(pool._lease_release_tasks) == 1
        finally:
            pool._lock.release()

        await pool._drain_lease_release_tasks()

        assert pool._entries["model"].in_use == 0
        if pending_unload:
            unload.assert_awaited_once_with("model")
        else:
            unload.assert_not_awaited()
            assert pool._find_lru_victim() == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_unstarted_keepalive_body_releases_lease_and_cancels(spec, monkeypatch):
    monkeypatch.setattr(server, "_JSON_KEEPALIVE_GRACE_S", 0)
    lease = MagicMock(release=AsyncMock())
    task = asyncio.ensure_future(asyncio.sleep(10))
    response = await server._json_response_or_keepalive(None, task, lease=lease)

    async def receive():
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    async def send(message):
        if spec == "2.4":
            raise OSError("client gone")
        await asyncio.Event().wait()

    scope = {"type": "http", "asgi": {"spec_version": spec}, "headers": []}
    with suppress(Exception):
        await response(scope, receive, send)

    lease.release.assert_awaited()
    assert task.cancelled()


@pytest.mark.asyncio
async def test_started_body_closes_before_the_lease_cleanup():
    events = []

    async def body():
        try:
            yield "data"
        finally:
            events.append("abort")

    lease = MagicMock(abort_reason=lambda: None)
    lease.release = AsyncMock(side_effect=lambda: events.append("release"))

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client gone")

    response = server._CleanupStreamingResponse(
        server._release_after_stream(body(), lease), lease.release
    )
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "headers": []}
    with suppress(Exception):
        await response(scope, AsyncMock(), send)

    assert events[:2] == ["abort", "release"]
