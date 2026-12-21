# SPDX-License-Identifier: Apache-2.0
"""Tests for _with_sse_keepalive SSE wrapper."""

import asyncio
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import anyio
import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from omlx import server
from omlx.api.responses_models import ResponsesRequest
from omlx.engine.base import GenerationOutput
from omlx.server import (
    ClientDisconnectTrackingMiddleware,
    _ResponsesStreamState,
    _with_json_keepalive,
    _with_request_disconnect_abort,
    _with_sse_keepalive,
)
from omlx.settings import GlobalSettings


async def _collect(gen):
    """Collect all items from an async generator."""
    items = []
    async for item in gen:
        items.append(item)
    return items


class TestSSEKeepaliveExceptionHandling:
    """Tests for exception handling in _with_sse_keepalive."""

    @pytest.mark.asyncio
    async def test_normal_generator_passes_through(self):
        """Normal generator items should pass through unchanged."""

        async def gen():
            yield "data: chunk1\n\n"
            yield "data: chunk2\n\n"

        items = await _collect(_with_sse_keepalive(gen()))
        # First item is always the initial keepalive
        assert items[0] == ": keep-alive\n\n"
        assert "data: chunk1\n\n" in items
        assert "data: chunk2\n\n" in items

    @pytest.mark.asyncio
    async def test_generator_exception_yields_error_sse(self):
        """When inner generator raises, keepalive wrapper should yield
        error SSE data and [DONE] instead of propagating the exception."""

        async def gen():
            yield "data: first_chunk\n\n"
            raise RuntimeError("Memory limit exceeded during prefill")

        items = await _collect(_with_sse_keepalive(gen()))

        # Should contain initial keepalive + first chunk + error + done
        assert items[0] == ": keep-alive\n\n"
        assert "data: first_chunk\n\n" in items

        # Find the error SSE event
        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 1
        error_data = json.loads(error_items[0].removeprefix("data: ").strip())
        assert "error" in error_data
        assert "Memory limit exceeded during prefill" in error_data["error"]["message"]
        assert error_data["error"]["type"] == "server_error"

        # Must end with [DONE]
        assert "data: [DONE]\n\n" in items

    @pytest.mark.asyncio
    async def test_generator_exception_before_any_yield(self):
        """Exception on first iteration should still produce error SSE."""

        async def gen():
            if True:
                raise ValueError("Block allocation failed")
            yield  # unreachable, but makes this an async generator

        items = await _collect(_with_sse_keepalive(gen()))

        assert items[0] == ": keep-alive\n\n"

        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 1
        error_data = json.loads(error_items[0].removeprefix("data: ").strip())
        assert "Block allocation failed" in error_data["error"]["message"]
        assert "data: [DONE]\n\n" in items

    @pytest.mark.asyncio
    async def test_empty_generator_completes_cleanly(self):
        """Empty generator should complete without errors."""

        async def gen():
            return
            yield  # make it an async generator

        items = await _collect(_with_sse_keepalive(gen()))
        assert items[0] == ": keep-alive\n\n"
        # No error items
        error_items = [i for i in items if i.startswith("data: {")]
        assert len(error_items) == 0

    @pytest.mark.asyncio
    async def test_fast_stream_disconnect_closes_upstream_generator(self):
        """Fast tokens must not bypass disconnect polling indefinitely."""
        closed = asyncio.Event()

        async def gen():
            try:
                while True:
                    yield "data: token\n\n"
            finally:
                closed.set()

        class Request:
            def __init__(self):
                self.checks = 0

            async def is_disconnected(self):
                self.checks += 1
                return self.checks > 1

        request = Request()
        items = await asyncio.wait_for(
            _collect(
                _with_sse_keepalive(
                    gen(),
                    http_request=request,
                    disconnect_poll=0.0,
                )
            ),
            timeout=1.0,
        )

        assert items[0] == ": keep-alive\n\n"
        assert request.checks == 2
        assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper", ["sse", "json"])
async def test_cancelled_response_scope_lets_upstream_cleanup_finish(wrapper):
    """Starlette cancels the response scope on disconnect; cleanup must finish."""
    cleaned = asyncio.Event()
    produced = asyncio.Event()

    async def gen():
        try:
            while True:
                await asyncio.sleep(0.01)
                produced.set()
                yield "data: token\n\n"
        finally:
            await asyncio.sleep(0.01)  # e.g. closing the upstream connection
            cleaned.set()

    async def drain():
        async for _ in gen():
            pass

    if wrapper == "sse":
        body = _with_sse_keepalive(gen(), keepalive_chunk=None)
    else:
        body = _with_json_keepalive(None, drain())

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(_collect, body)
        # Cancel after the upstream yields but before the wrapper resumes.
        await produced.wait()
        task_group.cancel_scope.cancel()

    assert cleaned.is_set()


@pytest.mark.asyncio
async def test_real_uvicorn_socket_disconnect_aborts_only_its_request():
    """Exercise the real Uvicorn/Starlette receive race, not a mocked Request."""

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse

    aborted: list[str] = []
    abort_seen = asyncio.Event()

    class Engine:
        supports_request_scoped_abort = True

        async def abort_request(self, request_id, **_kwargs):
            aborted.append(request_id)
            abort_seen.set()
            return True

    engine = Engine()
    socket_app = FastAPI()
    socket_app.add_middleware(ClientDisconnectTrackingMiddleware)

    @socket_app.get("/stream")
    async def stream(http_request: Request):
        async def prefill():
            while True:
                await asyncio.sleep(60)
                yield "data: token\n\n"

        body = _with_request_disconnect_abort(
            _with_sse_keepalive(
                prefill(),
                http_request=http_request,
                interval=60,
                disconnect_poll=60,
            ),
            http_request,
            engine,
            "transport-socket-owner",
        )
        return StreamingResponse(body, media_type="text/event-stream")

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    config = uvicorn.Config(socket_app, lifespan="off", log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"GET /stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        await asyncio.wait_for(reader.read(1024), timeout=2.0)  # initial keepalive
        writer.close()
        await writer.wait_closed()

        await asyncio.wait_for(abort_seen.wait(), timeout=2.0)
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)

    assert aborted == ["transport-socket-owner"]


@pytest.mark.asyncio
async def test_real_uvicorn_client_that_stops_reading_closes_the_stream(monkeypatch):
    monkeypatch.setattr(server, "_CLIENT_WRITE_STALL_S", 0.5, raising=False)
    closed = asyncio.Event()
    socket_app = FastAPI()
    socket_app.add_middleware(ClientDisconnectTrackingMiddleware)

    @socket_app.get("/stream")
    async def stream(http_request: Request):
        async def tokens():
            try:
                while True:
                    yield "data: " + "x" * 65536 + "\n\n"
            finally:
                closed.set()

        body = _with_sse_keepalive(
            tokens(), http_request=http_request, disconnect_poll=0.1
        )
        return StreamingResponse(body, media_type="text/event-stream")

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    config = uvicorn.Config(socket_app, lifespan="off", log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    server_task = asyncio.create_task(uvicorn_server.serve(sockets=[listener]))
    try:
        while not uvicorn_server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"GET /stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        writer.transport.pause_reading()

        await asyncio.wait_for(closed.wait(), timeout=5.0)
        writer.close()
    finally:
        uvicorn_server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)


class TestKeepaliveChunkFormats:
    """Tests for protocol-aware keepalive chunk emission."""

    @pytest.mark.asyncio
    async def test_chat_chunk_format_is_valid_chat_completion_chunk(self):
        from omlx.server import _KEEPALIVE_CHAT_CHUNK

        async def gen():
            yield "data: real\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_CHAT_CHUNK)
        )
        assert items[0] == _KEEPALIVE_CHAT_CHUNK
        body = items[0].removeprefix("data: ").strip()
        payload = json.loads(body)
        assert payload["object"] == "chat.completion.chunk"
        assert payload["choices"][0]["delta"]["role"] == "assistant"
        assert payload["choices"][0]["delta"]["content"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    @pytest.mark.asyncio
    async def test_completion_chunk_format_is_valid_text_completion(self):
        from omlx.server import _KEEPALIVE_COMPLETION_CHUNK

        async def gen():
            yield "data: real\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_COMPLETION_CHUNK)
        )
        body = items[0].removeprefix("data: ").strip()
        payload = json.loads(body)
        assert payload["object"] == "text_completion"
        assert payload["choices"][0]["text"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    @pytest.mark.asyncio
    async def test_anthropic_ping_event_format(self):
        from omlx.server import _KEEPALIVE_ANTHROPIC_PING

        async def gen():
            yield "event: message_start\ndata: {}\n\n"

        items = await _collect(
            _with_sse_keepalive(gen(), keepalive_chunk=_KEEPALIVE_ANTHROPIC_PING)
        )
        assert items[0].startswith("event: ping\n")
        assert 'data: {"type":"ping"}' in items[0]

    @pytest.mark.asyncio
    async def test_keepalive_off_skips_emission(self):
        async def gen():
            yield "data: real\n\n"

        items = await _collect(_with_sse_keepalive(gen(), keepalive_chunk=None))
        # No keepalive frame, just the real chunk passed through
        assert items == ["data: real\n\n"]


class TestCompletionKeepaliveSharesStreamId:
    def test_frame_uses_given_response_id(self):
        from omlx.server import _completion_keepalive_chunk

        frame = _completion_keepalive_chunk("cmpl-abc123", "test-model")
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert payload["id"] == "cmpl-abc123"
        assert payload["object"] == "text_completion"
        assert payload["choices"][0]["text"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    def test_frame_does_not_use_sentinel_id(self):
        from omlx.server import _completion_keepalive_chunk

        payload = json.loads(
            _completion_keepalive_chunk("cmpl-real", "test-model")
            .removeprefix("data: ")
            .strip()
        )
        assert payload["id"] != "cmpl-keepalive"


class TestChatKeepaliveSharesStreamId:
    """The chunk-form chat keepalive must reuse the stream's completion id.

    Strict OpenAI stream accumulators key on a single per-stream ``id`` and
    drop chunks whose id differs from the first. A keepalive carrying the
    sentinel ``chatcmpl-keepalive`` id therefore causes them to discard the
    real tool_calls/usage chunks. _chat_keepalive_chunk reuses the stream id so
    the frame is a true no-op for those clients.
    """

    def test_frame_uses_given_response_id(self):
        from omlx.server import _chat_keepalive_chunk

        frame = _chat_keepalive_chunk("chatcmpl-abc123", "test-model")
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert payload["id"] == "chatcmpl-abc123"
        assert payload["object"] == "chat.completion.chunk"
        assert payload["choices"][0]["delta"]["role"] == "assistant"
        assert payload["choices"][0]["delta"]["content"] == ""
        assert payload["choices"][0]["finish_reason"] is None

    def test_frame_does_not_use_sentinel_id(self):
        from omlx.server import _chat_keepalive_chunk

        payload = json.loads(
            _chat_keepalive_chunk("chatcmpl-real", "test-model")
            .removeprefix("data: ")
            .strip()
        )
        assert payload["id"] != "chatcmpl-keepalive"


_KEEPALIVE_BUILDERS = ["_chat_keepalive_chunk", "_completion_keepalive_chunk"]


class TestKeepaliveSharesModelAndCreated:
    """Id-sharing keepalive frames carry the stream's model and creation time.

    Every real chunk carries ``request.model``, and the keepalive is the first
    frame of the stream, so clients that latch the model (or ``created``) from
    the first chunk would otherwise report the sentinel ``"keepalive"`` model
    (or epoch 0). The model string is client-supplied: it must be JSON-escaped
    so a quote cannot break the frame and a newline cannot end the SSE data
    line early.
    """

    @pytest.mark.parametrize("builder", _KEEPALIVE_BUILDERS)
    @pytest.mark.parametrize(
        "model",
        [
            'GLM-5.3-Flash-oQ4e "quoted"',
            "back\\slash",
            "a\nb\r\x00",
            "unicode-é",
            '","model":"injected',
        ],
    )
    def test_frame_uses_given_model(self, builder, model):
        import omlx.server as server

        frame = getattr(server, builder)("stream-id", model)
        assert frame.startswith("data: ")
        assert frame.endswith("\n\n")
        body = frame.removeprefix("data: ")[:-2]
        assert "\n" not in body and "\r" not in body
        payload = json.loads(body)
        assert payload["id"] == "stream-id"
        assert payload["model"] == model

    @pytest.mark.parametrize("builder", _KEEPALIVE_BUILDERS)
    def test_frame_stamps_creation_time(self, builder):
        import omlx.server as server

        before = int(time.time())
        frame = getattr(server, builder)("stream-id", "test-model")
        after = int(time.time())
        payload = json.loads(frame.removeprefix("data: ").strip())
        assert isinstance(payload["created"], int)
        assert before <= payload["created"] <= after


class TestStreamingRoutesShareKeepaliveIdentity:
    """Every frame of a chunk-mode stream shares one id and ``request.model``.

    The routes build the keepalive frame themselves, apart from the real
    chunks, so the helper tests above cannot see a call site that skips the
    rewrite (the static frame carries the sentinel id and model) or passes the
    wrong model. The requested alias resolves to a different pool id here, as
    an exposed profile alias does, so a call site that passes the resolved id
    instead of ``request.model`` (which every real chunk carries) fails too.
    """

    REQUESTED = "test-alias:instruct"
    RESOLVED = "test-model"

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from omlx.server import ServerState, app
        from omlx.settings import GlobalSettings
        from tests.integration.test_e2e_streaming import (
            MockBaseEngine,
            MockEnginePool,
        )

        requested, resolved = self.REQUESTED, self.RESOLVED

        class AliasPool(MockEnginePool):
            def resolve_model_id(self, model_id_or_alias, settings_manager=None):
                if model_id_or_alias == requested:
                    return resolved
                return model_id_or_alias

        state = ServerState()
        state.engine_pool = AliasPool(MockBaseEngine(resolved))
        state.default_model = resolved
        state.global_settings = GlobalSettings()
        state.global_settings.server.sse_keepalive_mode = "chunk"
        with patch("omlx.server._server_state", state):
            yield TestClient(app)

    @staticmethod
    def _events(response) -> list:
        assert response.status_code == 200
        frames = [
            line.removeprefix("data: ")
            for line in response.text.split("\n")
            if line.startswith("data: ")
        ]
        assert frames[-1] == "[DONE]"
        # Parse strictly: a frame that fails to parse must fail the test, not
        # silently vanish from the identity check.
        events = [json.loads(frame) for frame in frames[:-1]]
        assert len(events) >= 2
        return events

    def _assert_one_identity(self, events, before, after):
        assert len({event["id"] for event in events}) == 1
        assert {event["model"] for event in events} == {self.REQUESTED}
        assert before <= events[0]["created"] <= after

    def test_chat_completion_stream(self, client):
        before = int(time.time())
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": self.REQUESTED,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        after = int(time.time())
        events = self._events(response)
        # The first frame is the chunk-mode keepalive, not the role chunk.
        assert events[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "",
        }
        self._assert_one_identity(events, before, after)

    def test_completion_stream(self, client):
        before = int(time.time())
        response = client.post(
            "/v1/completions",
            json={
                "model": self.REQUESTED,
                "prompt": "Once upon a time",
                "stream": True,
            },
        )
        after = int(time.time())
        events = self._events(response)
        # The first frame is the chunk-mode keepalive, not generated text.
        assert events[0]["object"] == "text_completion"
        assert events[0]["choices"][0]["text"] == ""
        assert any(event["choices"][0]["text"] for event in events[1:])
        self._assert_one_identity(events, before, after)


class TestChatKeepaliveCarriesRole:
    """Every chat keepalive delta must carry ``role: assistant``.

    The chunk-form keepalive is the first SSE event of every stream, and some
    accumulators type the whole stream from the first chunk's role.
    LangChain.js builds a generic ChatMessageChunk when the role is absent and
    then discards all tool_call_chunks when the real AI chunks merge into it,
    so streamed tool calls are silently lost (#2074, n8n AI Agent workflows).
    """

    def _first_chunk_role(self, frame: str):
        # Mirror the accumulator rule: the stream's type is decided by the
        # first chunk's delta.role alone.
        payload = json.loads(frame.removeprefix("data: ").strip())
        return payload["choices"][0]["delta"].get("role")

    def test_static_sentinel_frame_carries_assistant_role(self):
        from omlx.server import _KEEPALIVE_CHAT_CHUNK

        assert self._first_chunk_role(_KEEPALIVE_CHAT_CHUNK) == "assistant"

    def test_id_sharing_frame_carries_assistant_role(self):
        from omlx.server import _chat_keepalive_chunk

        assert (
            self._first_chunk_role(_chat_keepalive_chunk("chatcmpl-x", "test-model"))
            == "assistant"
        )


class TestResolveKeepalive:
    """Tests for _resolve_keepalive helper that maps settings to wire format."""

    def _set_mode(self, mode: str):
        from omlx.server import _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        _server_state.global_settings.server.sse_keepalive_mode = mode

    def test_chunk_mode_returns_protocol_specific_frames(self):
        from omlx.server import (
            _KEEPALIVE_ANTHROPIC_PING,
            _KEEPALIVE_CHAT_CHUNK,
            _KEEPALIVE_COMPLETION_CHUNK,
            _resolve_keepalive,
            _server_state,
        )

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("chunk")
            assert _resolve_keepalive("openai_chat") == _KEEPALIVE_CHAT_CHUNK
            assert (
                _resolve_keepalive("openai_completion") == _KEEPALIVE_COMPLETION_CHUNK
            )
            assert _resolve_keepalive("anthropic") == _KEEPALIVE_ANTHROPIC_PING
            # Responses keepalives require per-stream identity and ordering.
            assert _resolve_keepalive("openai_responses") is None
            assert callable(
                _resolve_keepalive(
                    "openai_responses", responses_state=_ResponsesStreamState()
                )
            )
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original

    def test_comment_mode_returns_legacy_comment(self):
        from omlx.server import _KEEPALIVE_COMMENT, _resolve_keepalive, _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("comment")
            for protocol in (
                "openai_chat",
                "openai_completion",
                "anthropic",
                "openai_responses",
            ):
                assert _resolve_keepalive(protocol) == _KEEPALIVE_COMMENT
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original

    def test_off_mode_returns_none(self):
        from omlx.server import _resolve_keepalive, _server_state

        if _server_state.global_settings is None:
            pytest.skip("global_settings not initialized")
        original = _server_state.global_settings.server.sse_keepalive_mode
        try:
            self._set_mode("off")
            for protocol in (
                "openai_chat",
                "openai_completion",
                "anthropic",
                "openai_responses",
            ):
                assert _resolve_keepalive(protocol) is None
        finally:
            _server_state.global_settings.server.sse_keepalive_mode = original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,error_type", [(400, "invalid_request_error"), (500, "server_error")]
)
async def test_json_keepalive_preserves_http_error_after_first_byte(
    status_code, error_type
):
    result = asyncio.get_running_loop().create_future()
    stream = _with_json_keepalive(None, result)
    assert await anext(stream) == " "
    result.set_exception(
        HTTPException(status_code=status_code, detail="Request failed")
    )

    chunks = [chunk async for chunk in stream]
    assert json.loads("".join(chunks)) == {
        "error": {
            "message": "Request failed",
            "type": error_type,
            "param": None,
            "code": None,
        }
    }


def _event(frame):
    return json.loads(frame.split("data: ", 1)[1])


@pytest.fixture
def responses_route(monkeypatch):
    ready = asyncio.Event()
    closed = asyncio.Event()
    started = asyncio.Event()
    requests = []
    finish = asyncio.Event()
    finish.set()
    output = GenerationOutput(
        text="Hello", new_text="Hello", prompt_tokens=10, completion_tokens=1
    )
    engine = SimpleNamespace(
        tokenizer=None,
        model_type="llama",
        start=AsyncMock(),
        count_chat_tokens=lambda *args, **kwargs: 10,
        preflight_chat=AsyncMock(),
        failure=None,
    )

    async def stream_chat(**kwargs):
        try:
            started.set()
            await ready.wait()
            if engine.failure:
                raise engine.failure
            yield output
            await finish.wait()
        finally:
            closed.set()

    engine.stream_chat = stream_chat
    monkeypatch.setattr(server, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(server, "get_server_metrics", Mock(return_value=Mock()))
    monkeypatch.setattr(
        server._server_state,
        "engine_pool",
        SimpleNamespace(
            get_entry=lambda _: None, resolve_model_id=lambda model, settings: model
        ),
    )
    for name in ("settings_manager", "mcp_manager", "oq_manager"):
        monkeypatch.setattr(server._server_state, name, None)
    release = AsyncMock()
    monkeypatch.setattr(server._LLMEngineLease, "release", release)

    # Exercise the route's actual wrapper selection with short test intervals.
    wrap = server._with_sse_keepalive

    def fast_keepalive(generator, **kwargs):
        return wrap(generator, interval=0.01, disconnect_poll=0.01, **kwargs)

    monkeypatch.setattr(server, "_with_sse_keepalive", fast_keepalive)

    async def create(mode="chunk", *, return_response=False, **kwargs):
        settings = GlobalSettings()
        settings.server.sse_keepalive_mode = mode
        monkeypatch.setattr(
            server._server_state, "global_settings", settings if mode else None
        )
        request = ResponsesRequest(
            model="test-model", input="Hello", stream=True, store=False, **kwargs
        )
        http_request = SimpleNamespace(
            headers={}, scope={}, is_disconnected=AsyncMock(return_value=False)
        )
        requests.append(http_request)
        response = await server.create_response(request, http_request)
        return response if return_response else response.body_iterator

    return SimpleNamespace(
        create=create,
        ready=ready,
        closed=closed,
        output=output,
        engine=engine,
        release=release,
        finish=finish,
        started=started,
        requests=requests,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chunk", None])
async def test_prefill_emits_response_events_before_model_output(
    responses_route, mode
):
    route = responses_route
    stream = await route.create(mode)
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        assert [e["type"] for e in events] == [
            "response.created",
            "response.in_progress",
        ]
        # No model token can arrive until ready is set. Require multiple real
        # data events, rather than comments ignored by event-level idle timers.
        for _ in range(2):
            events.append(_event(await asyncio.wait_for(anext(stream), timeout=1)))
        assert not route.ready.is_set()
        initial = events[0]["response"]
        for event in events[1:]:
            assert event["type"] == "response.in_progress"
            assert event["response"] == initial
            assert event["response"]["output"] == []
        route.ready.set()
        events.extend([_event(frame) async for frame in stream])
    finally:
        await stream.aclose()

    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    terminal = events[-1]
    assert terminal["type"] == "response.completed"
    assert terminal["response"]["id"] == initial["id"]
    assert terminal["response"]["model"] == "test-model"
    assert terminal["response"]["output"][0]["content"][0]["text"] == "Hello"
    assert terminal["response"]["usage"]["output_tokens"] == 1
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["comment", "off"])
async def test_responses_preserve_comment_and_off_modes(responses_route, mode):
    route = responses_route
    stream = await route.create(mode)
    timer = asyncio.get_running_loop().call_later(0.05, route.ready.set)
    try:
        frames = await asyncio.wait_for(_collect(stream), timeout=1)
    finally:
        timer.cancel()
        await stream.aclose()
    comments = [f for f in frames if f.startswith(":")]
    assert bool(comments) == (mode == "comment")
    events = [_event(f) for f in frames if not f.startswith(":")]
    assert sum(e["type"] == "response.in_progress" for e in events) == 1
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_at", ["headers", "body"])
async def test_failed_asgi_send_closes_response_before_release(
    responses_route, fail_at
):
    route = responses_route
    route.finish.clear()
    route.ready.set()
    response = await route.create("off", return_response=True)
    closed_at_release = []
    route.release.side_effect = lambda: closed_at_release.append(route.closed.is_set())

    async def send(message):
        body = message.get("body", b"")
        if fail_at == "headers" or b"response.output_text.delta" in body:
            raise BrokenPipeError

    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    with pytest.raises(ClientDisconnect):
        await response(scope, AsyncMock(), send)

    assert route.started.is_set() == (fail_at == "body")
    assert closed_at_release == [fail_at == "body"]


@pytest.mark.asyncio
async def test_cancel_during_prefill_closes_engine_and_releases_lease(responses_route):
    route = responses_route
    stream = await route.create()
    try:
        await anext(stream)  # response.created
        await anext(stream)  # initial response.in_progress
        heartbeat = _event(await asyncio.wait_for(anext(stream), timeout=1))
        assert heartbeat["type"] == "response.in_progress"
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        await stream.aclose()
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_prefill_failure_after_keepalive_keeps_response_identity(responses_route):
    route = responses_route
    route.engine.failure = RuntimeError("prefill failed")
    stream = await route.create()
    try:
        events = [_event(await anext(stream)), _event(await anext(stream))]
        events.append(_event(await asyncio.wait_for(anext(stream), timeout=1)))
        route.ready.set()
        events.extend([_event(frame) async for frame in stream])
    finally:
        await stream.aclose()
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["id"] == events[0]["response"]["id"]
    assert events[-1]["response"]["error"]["message"] == "prefill failed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    assert route.closed.is_set()
    route.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_failure_during_disconnect_poll_cannot_overtake_keepalive(
    responses_route,
):
    route = responses_route
    route.engine.failure = RuntimeError("prefill failed during disconnect check")
    stream = await route.create()

    async def is_disconnected():
        if route.started.is_set():
            route.ready.set()
            # Let the in-flight __anext__ produce response.failed while the
            # wrapper is awaiting its disconnect poll, before its next tick.
            await asyncio.sleep(0)
        return False

    route.requests[0].is_disconnected = is_disconnected
    try:
        events = [
            _event(frame) for frame in await asyncio.wait_for(_collect(stream), 1)
        ]
    finally:
        await stream.aclose()
    assert events[-1]["type"] == "response.failed"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))


@pytest.mark.asyncio
async def test_no_empty_response_snapshot_after_output_starts(responses_route):
    route = responses_route
    route.finish.clear()
    stream = await route.create()
    pending = None
    try:
        await anext(stream)
        await anext(stream)
        assert (
            _event(await asyncio.wait_for(anext(stream), 1))["type"]
            == "response.in_progress"
        )
        route.ready.set()
        while _event(await anext(stream))["type"] != "response.output_text.delta":
            pass
        pending = asyncio.create_task(anext(stream))
        done, _ = await asyncio.wait({pending}, timeout=0.05)
        assert not done, "Empty response snapshot emitted after output started"
        route.finish.set()
        assert (
            _event(await asyncio.wait_for(pending, 1))["type"]
            == "response.output_text.done"
        )
        events = [_event(frame) async for frame in stream]
        assert all(e["type"] != "response.in_progress" for e in events)
        assert events[-1]["type"] == "response.completed"
    finally:
        route.finish.set()
        if pending is not None and not pending.done():
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await stream.aclose()
