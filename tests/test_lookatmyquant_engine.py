# SPDX-License-Identifier: Apache-2.0
"""Tests for LookAtMyQuantEngine with a mocked runtime_mlx."""

import asyncio
import gc
import types
import weakref
from unittest.mock import MagicMock

import pytest

from omlx.engine import lookatmyquant as lookatmyquant_module
from omlx.engine.lookatmyquant import LookAtMyQuantEngine
from omlx.exceptions import RequestAbortedError


def _chunk(text, finish=None, token_ids=(7,)):
    return types.SimpleNamespace(
        text=text,
        token_ids=list(token_ids),
        finish_reason=finish,
        prompt_tokens=5,
        generation_tokens=2,
        prompt_tps=11.0,
        generation_tps=22.0,
        tokens_per_check=3.0,
        stats={},
    )


@pytest.fixture
def fake_runtime():
    runtime = MagicMock()
    runtime.encode_messages.return_value = [1, 2, 3]
    # The runtime's terminal chunk always carries an empty token_ids.
    chunks = [
        _chunk("Hel"),
        _chunk("lo"),
        _chunk("!", finish="stop", token_ids=()),
    ]
    runtime.stream_tokens.side_effect = lambda *a, **k: iter(chunks)
    return runtime


@pytest.fixture
def engine(fake_runtime, monkeypatch):
    monkeypatch.setattr(
        lookatmyquant_module,
        "Runtime",
        MagicMock(load=MagicMock(return_value=fake_runtime)),
    )

    async def run():
        eng = LookAtMyQuantEngine("/fake/model")
        await eng.start()
        return eng

    return asyncio.run(run())


class TestStart:
    def test_start_loads_runtime_off_loop(self, monkeypatch, fake_runtime):
        monkeypatch.setattr(
            lookatmyquant_module,
            "Runtime",
            MagicMock(load=MagicMock(return_value=fake_runtime)),
        )

        eng = LookAtMyQuantEngine("/fake/model")
        assert eng.get_stats()["loaded"] is False

        asyncio.run(eng.start())

        lookatmyquant_module.Runtime.load.assert_called_once_with("/fake/model")
        assert eng.get_stats()["loaded"] is True
        assert eng.model_name == "/fake/model"
        assert eng.model_type == "lookatmyquant"

        asyncio.run(eng.stop())
        assert eng.get_stats()["loaded"] is False

    def test_start_without_lookatmyquant_raises_clear_error(self, monkeypatch):
        monkeypatch.setattr(lookatmyquant_module, "Runtime", None)

        eng = LookAtMyQuantEngine("/fake/model")
        with pytest.raises(ImportError, match="lookatmyquant"):
            asyncio.run(eng.start())


class TestGeneration:
    async def test_chat_collects_stream_into_one_output(self, engine, fake_runtime):
        messages = [{"role": "user", "content": "hi"}]
        out = await engine.chat(messages, max_tokens=10, temperature=0.5)

        assert out.text == "Hello!"
        assert out.new_text == "Hello!"
        assert out.finished is True
        assert out.finish_reason == "stop"
        assert out.prompt_tokens == 5
        assert out.completion_tokens == 2
        fake_runtime.encode_messages.assert_called_once_with(messages, thinking=False)
        fake_runtime.stream_tokens.assert_called_once_with(
            [1, 2, 3], max_tokens=10, temp=0.5, top_p=0.9
        )

    async def test_stream_chat_maps_each_chunk(self, engine):
        outputs = [
            o async for o in engine.stream_chat([{"role": "user", "content": "hi"}])
        ]

        assert [o.text for o in outputs] == ["Hel", "lo", "!"]
        assert [o.new_text for o in outputs] == ["Hel", "lo", "!"]
        assert [o.finished for o in outputs] == [False, False, True]
        assert outputs[-1].finish_reason == "stop"
        assert outputs[0].tokens == [7]

    async def test_thinking_kwarg_reaches_encode_messages(self, engine, fake_runtime):
        await engine.chat(
            [{"role": "user", "content": "hi"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        fake_runtime.encode_messages.assert_called_once_with(
            [{"role": "user", "content": "hi"}], thinking=True
        )

        fake_runtime.encode_messages.reset_mock()
        await engine.chat([{"role": "user", "content": "hi"}])
        fake_runtime.encode_messages.assert_called_once_with(
            [{"role": "user", "content": "hi"}], thinking=False
        )

    async def test_stream_tokens_error_surfaces(self, engine, fake_runtime):
        fake_runtime.stream_tokens.side_effect = ValueError("boom")
        with pytest.raises(ValueError, match="boom"):
            async for _ in engine.stream_chat([{"role": "user", "content": "hi"}]):
                pass

    async def test_count_chat_tokens_uses_the_runtime_encoder(self, engine):
        count = engine.count_chat_tokens(
            [{"role": "user", "content": "hi"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        assert count == 3
        engine._runtime.encode_messages.assert_called_with(
            [{"role": "user", "content": "hi"}], thinking=True
        )

    async def test_load_runs_on_the_mlx_executor(self, monkeypatch, fake_runtime):
        used = []
        monkeypatch.setattr(
            lookatmyquant_module,
            "Runtime",
            MagicMock(load=MagicMock(return_value=fake_runtime)),
        )

        class RecordingExecutor:
            def submit(self, fn, *args):
                used.append(True)
                future = __import__("concurrent.futures").futures.Future()
                future.set_result(fn(*args))
                return future

        monkeypatch.setattr(
            lookatmyquant_module, "get_mlx_executor", lambda: RecordingExecutor()
        )
        eng = LookAtMyQuantEngine("/fake/model")
        await eng.start()
        assert used == [True]

    async def test_collect_accumulates_tokens_across_chunks(self, engine):
        # The terminal chunk has no ids, so taking them from it yields [].
        out = await engine.chat([{"role": "user", "content": "hi"}])
        assert out.text == "Hello!"
        assert out.tokens == [7, 7]

    async def test_the_server_request_id_reaches_the_cancel_registry(self, engine):
        # server.py passes the id as "_request_id"; a bare "request_id" key
        # leaves the registry empty and makes abort_request unreachable.
        seen = []

        async def consume():
            async for _ in engine.stream_chat(
                [{"role": "user", "content": "hi"}], _request_id="req-live"
            ):
                seen.append(engine._cancels.get("req-live") is not None)

        await consume()
        assert seen, "stream produced no chunks"
        assert any(seen), "the request id never reached _register_cancel"

    async def test_abort_request_stops_a_live_stream(self, engine):
        # A stream that never ends on its own: only the abort can stop it.
        def endless(*_args, **_kwargs):
            while True:
                yield _chunk("x")

        engine._runtime.stream_tokens.side_effect = endless

        seen = []

        async def consume():
            async for chunk in engine.stream_chat(
                [{"role": "user", "content": "hi"}], _request_id="req-live"
            ):
                seen.append(chunk.text)
                if len(seen) == 3:
                    assert await engine.abort_request("req-live") is True

        with pytest.raises(RequestAbortedError):
            await asyncio.wait_for(consume(), timeout=10)
        assert len(seen) >= 3

    async def test_an_abort_error_does_not_keep_the_weights_alive(self, monkeypatch):
        class EndlessRuntime:
            def encode_messages(self, messages, *, thinking):
                return [1]

            def stream_tokens(self, prompt_ids, **_kwargs):
                while True:
                    yield _chunk("x")

        monkeypatch.setattr(
            lookatmyquant_module,
            "Runtime",
            MagicMock(load=lambda _path: EndlessRuntime()),
        )
        eng = LookAtMyQuantEngine("/fake/model")
        await eng.start()
        runtime = weakref.ref(eng._runtime)
        request = asyncio.ensure_future(eng.generate("hi"))
        while not eng._cancels:
            await asyncio.sleep(0)

        await eng.abort_all_requests()
        with pytest.raises(RequestAbortedError):
            await request
        await eng.stop()

        # The finished task still holds the exception, as the server's does.
        gc.collect()
        assert runtime() is None

    async def test_stop_ends_a_stream_that_has_no_request_id(self, engine):
        def endless(*_args, **_kwargs):
            while True:
                yield _chunk("x")

        engine._runtime.stream_tokens.side_effect = endless
        stream = engine.stream_generate("hi")
        await anext(stream)

        await asyncio.wait_for(engine.stop(), timeout=10)

        assert engine.get_stats()["loaded"] is False
        await stream.aclose()

    async def test_abort_request_returns_false_for_an_unknown_id(self, engine):
        assert await engine.abort_request("never-registered") is False

    async def test_request_after_stop_raises_instead_of_attribute_error(self, engine):
        await engine.stop()
        with pytest.raises(RuntimeError, match="not loaded"):
            engine.count_chat_tokens([{"role": "user", "content": "hi"}])

    async def test_stats_carry_the_engine_type(self, engine):
        assert engine.get_stats()["engine_type"] == "lookatmyquant"

    async def test_stop_on_idle_engine_is_a_noop(self, engine, monkeypatch):
        calls = []
        engine._runtime = None
        monkeypatch.setattr(
            lookatmyquant_module, "get_mlx_executor", lambda: calls.append(True)
        )
        await engine.stop()
        assert calls == []

    async def test_get_stats_reports_last_request(self, engine):
        await engine.chat([{"role": "user", "content": "hi"}])
        stats = engine.get_stats()
        assert stats["loaded"] is True
        assert stats["last_request"] == {
            "prompt_tps": 11.0,
            "generation_tps": 22.0,
            "tokens_per_check": 3.0,
        }
