# SPDX-License-Identifier: Apache-2.0
"""
Tests for BatchedEngine and BaseEngine modules.

Tests cover:
- GenerationOutput: dataclass behavior
- BaseEngine ABC: interface verification
- BatchedEngine initialization
- _apply_chat_template(): chat template application
- _preprocess_messages(): Harmony preprocessing
- get_stats(), get_cache_stats()

Note: mlx_lm.load() is mocked to avoid loading real models.
"""

import asyncio
import threading
import time
from abc import ABC
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.api.grammar import GRAMMAR_CACHE_LIMIT_BYTES
from omlx.engine.base import BaseEngine, BaseNonStreamingEngine, GenerationOutput
from omlx.engine.batched import BatchedEngine
from omlx.model_settings import ModelSettings


class FakeStreamingCore:
    """Minimal async engine core for stream cleanup tests."""

    def __init__(self):
        self.aborted_request_id = None
        self.add_request_kwargs = None

    async def add_request(self, **kwargs):
        self.add_request_kwargs = kwargs
        return "request-1"

    async def stream_outputs(self, request_id):
        yield SimpleNamespace(
            output_text="partial",
            new_text="partial",
            prompt_tokens=1,
            completion_tokens=1,
            finished=False,
            finish_reason=None,
            tool_calls=None,
            logprobs=None,
            cached_tokens=0,
        )

    async def abort_request(self, request_id):
        self.aborted_request_id = request_id


class TestGenerationOutput:
    """Tests for GenerationOutput dataclass."""

    def test_default_values(self):
        """Test GenerationOutput has correct defaults."""
        output = GenerationOutput(text="Hello, world!")

        assert output.text == "Hello, world!"
        assert output.tokens == []
        assert output.prompt_tokens == 0
        assert output.completion_tokens == 0
        assert output.finish_reason == "stop"
        assert output.new_text == ""
        assert output.finished is True
        assert output.tool_calls is None

    def test_custom_values(self):
        """Test GenerationOutput with custom values."""
        output = GenerationOutput(
            text="Generated text",
            tokens=[100, 101, 102],
            prompt_tokens=10,
            completion_tokens=3,
            finish_reason="length",
            new_text="partial",
            finished=False,
            tool_calls=[{"name": "test_tool", "arguments": "{}"}],
        )

        assert output.text == "Generated text"
        assert output.tokens == [100, 101, 102]
        assert output.prompt_tokens == 10
        assert output.completion_tokens == 3
        assert output.finish_reason == "length"
        assert output.new_text == "partial"
        assert output.finished is False
        assert output.tool_calls == [{"name": "test_tool", "arguments": "{}"}]

    def test_streaming_output(self):
        """Test GenerationOutput for streaming use case."""
        output = GenerationOutput(
            text="",
            new_text="Hello",
            prompt_tokens=5,
            completion_tokens=1,
            finished=False,
            finish_reason=None,
        )

        assert output.text == ""
        assert output.new_text == "Hello"
        assert output.finished is False
        assert output.finish_reason is None


class TestBaseEngine:
    """Tests for BaseEngine ABC."""

    def test_is_abstract(self):
        """Test BaseEngine is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            BaseEngine()

    def test_abstract_methods(self):
        """Test BaseEngine defines required abstract methods."""
        abstract_methods = {
            "model_name",
            "tokenizer",
            "start",
            "stop",
            "generate",
            "stream_generate",
            "chat",
            "stream_chat",
            "model_type",
            "get_stats",
            "get_cache_stats",
        }

        # Check abstractmethods
        actual_methods = set()
        for name in dir(BaseEngine):
            if not name.startswith("_"):
                attr = getattr(BaseEngine, name)
                if getattr(attr, "__isabstractmethod__", False):
                    actual_methods.add(name)

        assert actual_methods == abstract_methods

    def test_concrete_implementation(self):
        """Test a concrete implementation can be created."""

        class ConcreteEngine(BaseEngine):
            @property
            def model_name(self) -> str:
                return "test-model"

            @property
            def tokenizer(self) -> Any:
                return None

            async def start(self) -> None:
                pass

            async def stop(self) -> None:
                pass

            async def generate(
                self,
                prompt: str,
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                stop: Optional[List[str]] = None,
                **kwargs,
            ) -> GenerationOutput:
                return GenerationOutput(text="test")

            async def stream_generate(
                self,
                prompt: str,
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                stop: Optional[List[str]] = None,
                **kwargs,
            ):
                yield GenerationOutput(text="test")

            async def chat(
                self,
                messages: List[Dict[str, Any]],
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                tools: Optional[List[dict]] = None,
                **kwargs,
            ) -> GenerationOutput:
                return GenerationOutput(text="test")

            async def stream_chat(
                self,
                messages: List[Dict[str, Any]],
                max_tokens: int = 256,
                temperature: float = 0.7,
                top_p: float = 0.9,
                tools: Optional[List[dict]] = None,
                **kwargs,
            ):
                yield GenerationOutput(text="test")

            @property
            def model_type(self) -> Optional[str]:
                return "test"

            def get_stats(self) -> Dict[str, Any]:
                return {}

            def get_cache_stats(self) -> Optional[Dict[str, Any]]:
                return None

        engine = ConcreteEngine()
        assert engine.model_name == "test-model"


class TestBaseNonStreamingEngine:
    """Tests for BaseNonStreamingEngine ABC."""

    def test_is_abstract(self):
        """Test BaseNonStreamingEngine is abstract."""
        with pytest.raises(TypeError):
            BaseNonStreamingEngine()

    def test_abstract_methods(self):
        """Test BaseNonStreamingEngine defines required abstract methods."""
        abstract_methods = {"model_name", "start", "stop", "get_stats"}

        actual_methods = set()
        for name in dir(BaseNonStreamingEngine):
            if not name.startswith("_"):
                attr = getattr(BaseNonStreamingEngine, name)
                if getattr(attr, "__isabstractmethod__", False):
                    actual_methods.add(name)

        assert actual_methods == abstract_methods


class TestBatchedEngineInitialization:
    """Tests for BatchedEngine initialization."""

    def test_init_stores_parameters(self):
        """Test BatchedEngine stores initialization parameters."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(
            model_name="test-model",
            trust_remote_code=False,
            stream_interval=5,
            enable_thinking=True,
        )

        assert engine._model_name == "test-model"
        assert engine._trust_remote_code is False
        assert engine._stream_interval == 5
        assert engine._enable_thinking is True
        assert engine._loaded is False
        assert engine._model is None
        assert engine._tokenizer is None
        assert engine._engine is None

    def test_init_default_values(self):
        """Test BatchedEngine default values."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Issue #926: default flipped to False so HF repos can't auto-execute custom Python.
        assert engine._trust_remote_code is False
        assert engine._scheduler_config is None
        assert engine._stream_interval == 1
        assert engine._enable_thinking is None

    def test_model_name_property(self):
        """Test model_name property."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="my-model")

        assert engine.model_name == "my-model"

    def test_tokenizer_property_before_load(self):
        """Test tokenizer property returns None before loading."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        assert engine.tokenizer is None

    def test_model_type_property_before_load(self):
        """Test model_type property returns None before loading."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        assert engine.model_type is None

    @pytest.mark.asyncio
    async def test_stop_clears_wrapper_teardown_references(self):
        """stop() releases wrapper-side native helper references."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        inner_engine = MagicMock()
        engine._engine = MagicMock()
        engine._engine.stop = AsyncMock()
        engine._engine.engine = inner_engine
        engine._model = object()
        engine._lora_switch = object()
        engine._tokenizer = object()
        engine._prefix_tokens = object()
        engine._grammar_compiler = object()
        engine._grammar_compiler_init_attempted = True
        engine._loaded = True

        await engine.stop()

        assert engine._engine is None
        assert engine._model is None
        assert engine._lora_switch is None
        assert engine._tokenizer is None
        assert engine._prefix_tokens is None
        assert engine._grammar_compiler is None
        assert engine._grammar_compiler_init_attempted is False
        assert engine._loaded is False
        inner_engine.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_drops_wrapper_refs_before_inner_close(self):
        """EngineCore.close() reclaims MLX memory only after the wrapper lets go."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        events = []
        seen_at_close = []
        engine._engine = MagicMock()
        engine._engine.stop = AsyncMock(side_effect=lambda: events.append("stop"))

        def close():
            events.append("close")
            seen_at_close.append(
                (engine._engine, engine._model, engine._tokenizer, engine._loaded)
            )

        engine._engine.engine.close.side_effect = close
        engine._model = object()
        engine._tokenizer = object()
        engine._loaded = True

        await engine.stop()

        assert events == ["stop", "close"]
        assert seen_at_close == [(None, None, None, False)]

    @pytest.mark.asyncio
    async def test_stop_releases_ane_state_before_dropping_model(self):
        """stop() releases ANE banks on the engine thread, after a step in flight."""
        import concurrent.futures

        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        model = object()
        events = []
        engine._model = model
        engine._engine = MagicMock()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        engine._engine.engine._mlx_executor = executor
        step_running = threading.Event()

        def step():
            step_running.set()
            time.sleep(0.05)
            events.append("step done")

        def stop_loop():
            # EngineCore.stop() cancels the await, not the step on the worker.
            executor.submit(step)
            step_running.wait()
            events.append("stop")

        engine._engine.stop = AsyncMock(side_effect=stop_loop)
        engine._engine.engine.close.side_effect = lambda: events.append("close")

        def release_ane_state(value):
            on_worker = threading.current_thread() is not threading.main_thread()
            events.append(("release", value is model, engine._model is model, on_worker))
            return 2, 4

        with patch(
            "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
            side_effect=release_ane_state,
        ):
            await engine.stop()
        executor.shutdown()

        assert events == ["stop", "step done", ("release", True, True, True), "close"]
        assert engine._model is None

    @pytest.mark.asyncio
    async def test_stop_cancelled_during_ane_release_still_closes(self):
        """Cancelling stop() mid-release still drops refs and closes the core."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = object()
        engine._engine = MagicMock()
        engine._engine.stop = AsyncMock()
        engine._engine.engine._mlx_executor = None
        closed_with_model = []
        engine._engine.engine.close.side_effect = lambda: closed_with_model.append(
            engine._model
        )
        releasing = threading.Event()
        finish_release = threading.Event()

        def release_ane_state(_model):
            releasing.set()
            finish_release.wait(5)
            return 0, 0

        with patch(
            "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
            side_effect=release_ane_state,
        ):
            task = asyncio.create_task(engine.stop())
            await asyncio.to_thread(releasing.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finish_release.set()

        assert closed_with_model == [None]
        assert engine._engine is None

    @pytest.mark.asyncio
    async def test_stop_cancelled_while_the_loop_stops_still_closes(self):
        """A cancel during the loop stop still drops refs and closes the core."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = object()
        engine._engine = MagicMock()
        engine._engine.stop = AsyncMock(side_effect=asyncio.CancelledError)
        engine._engine.engine._mlx_executor = None
        closed_with_model = []
        engine._engine.engine.close.side_effect = lambda: closed_with_model.append(
            engine._model
        )

        with patch(
            "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
            return_value=(0, 0),
        ):
            with pytest.raises(asyncio.CancelledError):
                await engine.stop()

        assert closed_with_model == [None]
        assert engine._engine is None

    @pytest.mark.asyncio
    async def test_stop_continues_when_ane_state_release_fails(self):
        """An optional ANE release failure does not block wrapper teardown."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = object()
        engine._engine = MagicMock()
        engine._engine.stop = AsyncMock()

        with patch(
            "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
            side_effect=RuntimeError("native release unavailable"),
        ):
            await engine.stop()

        assert engine._model is None
        assert engine._engine is None


class TestBatchedEngineAbortRequest:
    @pytest.mark.asyncio
    async def test_abort_request_only_reaches_owned_requests(self):
        from omlx.engine.batched import BatchedEngine

        core = MagicMock()
        core._output_collectors = {"req-1": object(), "done": object()}
        core._finished_at = {"done": 0.0}
        core.abort_request = AsyncMock(return_value=True)
        engine = BatchedEngine(model_name="test-model")
        engine._engine = SimpleNamespace(engine=core)

        assert await engine.abort_request("other") is False
        assert await engine.abort_request("done") is False
        core.abort_request.assert_not_awaited()

        assert await engine.abort_request(
            "req-1", reason="stop", error_code="admin_abort"
        )
        core.abort_request.assert_awaited_once_with(
            "req-1", reason="stop", error_code="admin_abort"
        )


class TestBatchedEngineStreamingCleanup:
    """Tests for streaming generator cleanup paths."""

    @pytest.mark.asyncio
    async def test_stream_abort_uses_captured_engine_if_engine_cleared(self):
        """Generator finalization aborts on the original engine reference."""
        from omlx.engine.batched import BatchedEngine

        fake_engine = FakeStreamingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = fake_engine

        stream = engine.stream_generate("hello")
        first = await stream.__anext__()
        assert first.text == "partial"

        engine._engine = None
        await stream.aclose()

        assert fake_engine.aborted_request_id == "request-1"

    @pytest.mark.asyncio
    async def test_stream_generate_forwards_tools_to_request(self):
        from omlx.engine.batched import BatchedEngine

        tools = [{"type": "function", "function": {"name": "weather"}}]
        fake_engine = FakeStreamingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = fake_engine

        stream = engine.stream_generate("hello", tools=tools)
        await stream.__anext__()
        await stream.aclose()

        assert fake_engine.add_request_kwargs["tools"] == tools

    @pytest.mark.asyncio
    async def test_stream_generate_uses_caller_request_id(self):
        from omlx.engine.batched import BatchedEngine

        fake_engine = FakeStreamingCore()
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = fake_engine

        stream = engine.stream_generate("hello", _request_id="req-progress")
        await stream.__anext__()
        await stream.aclose()

        assert fake_engine.add_request_kwargs["request_id"] == "req-progress"


class TestBatchedEngineApplyChatTemplate:
    """Tests for BatchedEngine._apply_chat_template()."""

    def test_apply_chat_template_with_tokenizer(self):
        """Test _apply_chat_template when tokenizer has apply_chat_template."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Mock tokenizer with apply_chat_template
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted prompt>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        result = engine._apply_chat_template(messages)

        assert result == "<formatted prompt>"
        mock_tokenizer.apply_chat_template.assert_called_once()

    def test_apply_chat_template_with_tools(self):
        """Test _apply_chat_template passes tools to tokenizer."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]
        tools = [{"type": "function", "function": {"name": "test"}}]

        engine._apply_chat_template(messages, tools=tools)

        # Verify tools were passed
        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert "tools" in call_kwargs
        assert call_kwargs["tools"] == tools

    def test_apply_chat_template_with_enable_thinking(self):
        """Test _apply_chat_template passes enable_thinking."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", enable_thinking=True)

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs.get("enable_thinking") is True

    def test_apply_chat_template_fallback(self):
        """Test _apply_chat_template fallback when tokenizer lacks method."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Tokenizer without apply_chat_template
        mock_tokenizer = MagicMock(spec=[])
        del mock_tokenizer.apply_chat_template  # Explicitly remove
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        result = engine._apply_chat_template(messages)

        assert "user: Hello" in result
        assert "assistant: Hi" in result
        assert result.endswith("assistant:")

    def test_apply_chat_template_handles_type_error(self):
        """Test _apply_chat_template handles TypeError from tokenizer."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", enable_thinking=True)

        # Tokenizer that raises TypeError for enable_thinking
        mock_tokenizer = MagicMock()
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1 and "enable_thinking" in kwargs:
                raise TypeError("enable_thinking not supported")
            return "<formatted>"

        mock_tokenizer.apply_chat_template.side_effect = side_effect
        engine._tokenizer = mock_tokenizer

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._apply_chat_template(messages)

        assert result == "<formatted>"
        assert call_count == 2  # Called twice (first fails, second succeeds)


class TestBatchedEnginePreprocessMessages:
    """Tests for BatchedEngine._preprocess_messages()."""

    def test_preprocess_messages_non_harmony(self):
        """Test _preprocess_messages returns unchanged for non-Harmony models."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = MagicMock()
        engine._model.config = MagicMock()
        engine._model.config.model_type = "llama"  # Not gpt_oss

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._preprocess_messages(messages)

        assert result == messages

    def test_preprocess_messages_model_type_none(self):
        """Test _preprocess_messages when model_type is None."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        # No model loaded

        messages = [{"role": "user", "content": "Hello"}]

        result = engine._preprocess_messages(messages)

        assert result == messages


class TestBatchedEngineStats:
    """Tests for BatchedEngine statistics methods."""

    def test_get_stats_before_load(self):
        """Test get_stats() before model is loaded."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model", stream_interval=3)

        stats = engine.get_stats()

        assert stats["engine_type"] == "batched"
        assert stats["model_name"] == "test-model"
        assert stats["loaded"] is False
        assert stats["stream_interval"] == 3

    def test_get_stats_includes_engine_stats(self):
        """Test get_stats() includes engine stats when loaded."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Mock loaded engine
        mock_engine = MagicMock()
        mock_engine.get_stats.return_value = {
            "running": True,
            "steps_executed": 100,
        }
        engine._engine = mock_engine
        engine._loaded = True

        stats = engine.get_stats()

        assert stats["loaded"] is True
        assert stats["running"] is True
        assert stats["steps_executed"] == 100

    def test_get_cache_stats_before_load(self):
        """Test get_cache_stats() before model is loaded."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        stats = engine.get_cache_stats()

        assert stats is None

    def test_get_cache_stats_after_load(self):
        """Test get_cache_stats() when engine is loaded."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_engine = MagicMock()
        mock_engine.get_cache_stats.return_value = {"entries": 10}
        engine._engine = mock_engine

        stats = engine.get_cache_stats()

        assert stats == {"entries": 10}


class TestBatchedEngineModelType:
    """Tests for BatchedEngine.model_type property."""

    def test_model_type_none_before_init(self):
        """Partially constructed engines have no model type yet."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine.__new__(BatchedEngine)

        assert engine.model_type is None

    def test_model_type_from_config(self):
        """Test model_type from model.config."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock()
        mock_model.config = MagicMock()
        mock_model.config.model_type = "llama"
        engine._model = mock_model

        assert engine.model_type == "llama"

    def test_model_type_from_config_dict(self):
        """Test model_type from dict-style config."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        # Create a mock model where config is a dict
        mock_model = MagicMock(spec=["config"])
        # Use a real dict for config
        mock_model.config = {"model_type": "qwen2"}
        engine._model = mock_model

        # The code checks hasattr(config, 'model_type') first,
        # dicts don't have model_type as attribute, so it checks isinstance(config, dict)
        assert engine.model_type == "qwen2"

    def test_model_type_from_args(self):
        """Test model_type from model.args."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock(spec=["args"])
        mock_model.args = MagicMock()
        mock_model.args.model_type = "gpt_oss"
        engine._model = mock_model

        assert engine.model_type == "gpt_oss"

    def test_model_type_none_when_not_available(self):
        """Test model_type returns None when not available."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_model = MagicMock(spec=[])
        engine._model = mock_model

        assert engine.model_type is None


class TestApplyChatTemplatePartialMode:
    """Tests for partial mode support in _apply_chat_template()."""

    def test_partial_mode_sets_continue_final_message(self):
        """Final assistant message with partial=True sets continue_final_message."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Generate JSON"},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True

    def test_partial_non_assistant_ignored(self):
        """partial=True on a non-assistant message does not trigger partial mode."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in call_kwargs

    def test_partial_field_stripped_before_template(self):
        """partial field is removed from messages before calling apply_chat_template."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Hello", "partial": False},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        engine._apply_chat_template(messages)

        # Check the messages passed to apply_chat_template
        call_args = mock_tokenizer.apply_chat_template.call_args[0][0]
        for msg in call_args:
            assert "partial" not in msg

    def test_partial_true_continues_vs_new_turn(self):
        """Verify the core partial toggle: partial=True continues, absent starts new turn.

        With partial=True on the final assistant message, the engine must pass
        add_generation_prompt=False and continue_final_message=True so the
        model continues from the assistant's content rather than starting a
        new turn.  Without partial, the default add_generation_prompt=True
        appends the generation prompt (e.g. <|im_start|>assistant) for a
        fresh response.

        NOTE: The `name` field is not tested here because its rendering is
        model-template-specific — many templates silently ignore it, so
        assertions on template output would be fragile and model-dependent.
        """
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        engine._tokenizer = mock_tokenizer

        base_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Return JSON with keys: name, age"},
        ]

        # --- partial=True: continue from prefill ---
        mock_tokenizer.apply_chat_template.return_value = "...assistant\n{"
        partial_messages = base_messages + [
            {"role": "assistant", "content": "{", "partial": True},
        ]
        engine._apply_chat_template(partial_messages)

        partial_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert partial_kwargs["add_generation_prompt"] is False
        assert partial_kwargs["continue_final_message"] is True

        # --- no partial: new turn ---
        mock_tokenizer.apply_chat_template.reset_mock()
        mock_tokenizer.apply_chat_template.return_value = "...<|im_start|>assistant\n"
        normal_messages = list(base_messages)  # no trailing assistant
        engine._apply_chat_template(normal_messages)

        normal_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert normal_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in normal_kwargs

    def test_partial_with_streaming(self):
        """partial mode kwargs are the same regardless of downstream streaming.

        The engine's _apply_chat_template is called identically for streaming
        and non-streaming — the partial toggle affects template kwargs only,
        not the generation path.  This test confirms the kwargs are set
        correctly when the messages would be used in a streaming context.
        """
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "...1."
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "List 3 colors"},
            {"role": "assistant", "content": "1.", "partial": True},
        ]

        engine._apply_chat_template(messages)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True
        # partial stripped from message dicts
        call_msgs = mock_tokenizer.apply_chat_template.call_args[0][0]
        assert "partial" not in call_msgs[-1]

    def test_count_then_apply_chat_template_idempotent_under_partial_mode(self):
        """Server flow: count_chat_tokens then _apply_chat_template on the
        same messages list must render with identical partial-mode flags.

        Mimics the post-fix server contract: detect_and_strip_partial once
        at the API boundary, forward the resolved value to engine methods
        via an explicit is_partial parameter, and assert both phases pass
        the same partial-mode flags to apply_chat_template.
        """
        from omlx.api.utils import detect_and_strip_partial
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        mock_tokenizer.encode.return_value = [1, 2, 3]
        engine._tokenizer = mock_tokenizer

        messages = [
            {"role": "user", "content": "Generate JSON"},
            {"role": "assistant", "content": "{", "partial": True},
        ]

        # Server flow: detect_and_strip_partial once at the API boundary,
        # forward the resolved value to all engine methods.
        is_partial = detect_and_strip_partial(messages)
        assert is_partial is True

        # Phase 1: count.
        engine.count_chat_tokens(messages, is_partial=is_partial)
        count_kwargs = dict(mock_tokenizer.apply_chat_template.call_args.kwargs)

        # Phase 2: chat.  Operates on the same (now-stripped) messages list.
        engine._apply_chat_template(messages, is_partial=is_partial)
        chat_kwargs = dict(mock_tokenizer.apply_chat_template.call_args.kwargs)

        # Both phases must render with identical partial-mode flags.
        assert count_kwargs.get("continue_final_message") == chat_kwargs.get(
            "continue_final_message"
        ), (
            "continue_final_message diverged across phases: "
            f"count={count_kwargs.get('continue_final_message')}, "
            f"chat={chat_kwargs.get('continue_final_message')}"
        )
        assert (
            count_kwargs["add_generation_prompt"]
            == chat_kwargs["add_generation_prompt"]
        ), (
            "add_generation_prompt diverged across phases: "
            f"count={count_kwargs['add_generation_prompt']}, "
            f"chat={chat_kwargs['add_generation_prompt']}"
        )

        # Specific contract: with partial=True forwarded, both phases use
        # continue_final_message=True (not add_generation_prompt=True).
        assert count_kwargs["continue_final_message"] is True
        assert count_kwargs["add_generation_prompt"] is False


class TestBatchedEngineSpecPrefillForwarding:
    """Non-streaming path must forward SpecPrefill overrides (issue #2274).

    The synchronous generate()/chat() methods previously dropped SpecPrefill
    kwargs, so a configured keep_pct silently fell back to the engine default.
    """

    @staticmethod
    def _fake_output():
        return SimpleNamespace(
            output_text="hi",
            prompt_tokens=5,
            completion_tokens=2,
            finish_reason="stop",
            tool_calls=None,
            logprobs=None,
            cached_tokens=0,
            first_token_at=None,
        )

    def test_pop_specprefill_kwargs_extracts_and_pops(self):
        from omlx.engine.batched import BatchedEngine

        kwargs = {
            "specprefill_keep_pct": 0.25,
            "specprefill_threshold": 100,
            "specprefill_system_end": 12,
            "specprefill": True,
            "temperature": 0.7,
        }
        extracted = BatchedEngine._pop_specprefill_kwargs(kwargs)

        assert extracted == {
            "specprefill_keep_pct": 0.25,
            "specprefill_threshold": 100,
            "specprefill_system_end": 12,
            "specprefill": True,
        }
        # Popped out of the original dict; unrelated kwargs are untouched.
        assert kwargs == {"temperature": 0.7}

    def test_pop_specprefill_kwargs_ignores_none_values(self):
        from omlx.engine.batched import BatchedEngine

        kwargs = {"specprefill_keep_pct": None, "specprefill": None}
        assert BatchedEngine._pop_specprefill_kwargs(kwargs) == {}

    @pytest.mark.asyncio
    async def test_generate_forwards_specprefill_kwargs(self):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate(
            "a prompt",
            specprefill_keep_pct=0.25,
            specprefill_threshold=100,
        )

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert call_kwargs["specprefill_keep_pct"] == 0.25
        assert call_kwargs["specprefill_threshold"] == 100

    @pytest.mark.asyncio
    async def test_generate_forwards_request_flags(self):
        """The non-streaming path must carry the flags the streaming path already does."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate(
            "a prompt",
            preserve_reasoning=True,
            skip_cache_store=True,
            _request_id="req-1",
        )

        kwargs = engine._engine.generate.call_args.kwargs
        assert kwargs["preserve_reasoning"] is True
        assert kwargs["skip_cache_store"] is True
        assert kwargs["request_id"] == "req-1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ignore_eos", [False, True])
    async def test_generate_forwards_ignore_eos(self, ignore_eos):
        """The non-streaming path must decode to max_tokens as the streaming one does."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate("a prompt", ignore_eos=ignore_eos)

        params = engine._engine.generate.call_args.kwargs["sampling_params"]
        assert params.ignore_eos is ignore_eos

    @pytest.mark.asyncio
    async def test_generate_forwards_tools(self):
        from omlx.engine.batched import BatchedEngine

        tools = [{"type": "function", "function": {"name": "weather"}}]
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate("a prompt", tools=tools)

        assert engine._engine.generate.call_args.kwargs["tools"] == tools

    @pytest.mark.asyncio
    async def test_generate_omits_specprefill_when_absent(self):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate("a prompt")

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert "specprefill_keep_pct" not in call_kwargs
        assert "specprefill_threshold" not in call_kwargs

    @pytest.mark.asyncio
    async def test_chat_injects_specprefill_system_end(self):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._model_settings = SimpleNamespace(specprefill_enabled=True)
        engine._preprocess_messages = lambda m: m
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        # Full (system+user) prompt renders longer than the non-system prompt,
        # so system_end = full_tokens - non_system_tokens = 10 - 4 = 6.
        def fake_template(msgs, *args, **kwargs):
            has_system = any(m["role"] == "system" for m in msgs)
            return "SYS_AND_USER" if has_system else "USER_ONLY"

        engine._apply_chat_template = fake_template
        engine._tokenizer = MagicMock()
        engine._tokenizer.encode.side_effect = lambda text: (
            [0] * 10 if "SYS" in text else [0] * 4
        )

        messages = [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hello"},
        ]
        await engine.chat(messages)

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert call_kwargs["specprefill_system_end"] == 6

    @pytest.mark.asyncio
    async def test_chat_skips_system_end_when_specprefill_disabled(self):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._model_settings = SimpleNamespace(specprefill_enabled=False)
        engine._preprocess_messages = lambda m: m
        engine._apply_chat_template = lambda msgs, *a, **k: "PROMPT"
        engine._tokenizer = MagicMock()
        engine._tokenizer.encode.side_effect = lambda text: [0] * 8
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
        await engine.chat(messages)

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert "specprefill_system_end" not in call_kwargs

    @pytest.mark.asyncio
    async def test_chat_injects_generation_prompt_text(self):
        """The suffix past the no-generation-prompt rendering reaches the engine."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._model_settings = SimpleNamespace(specprefill_enabled=False)
        engine._preprocess_messages = lambda m: m
        engine._tokenizer = MagicMock()
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        def fake_template(msgs, *args, **kwargs):
            # History renders the reply behind an empty think block, so the
            # generation prompt does not persist into the next turn.
            if any(m["role"] == "assistant" for m in msgs):
                return "PROMPT<|im_start|>assistant\nreply<|im_end|>"
            if kwargs.get("add_generation_prompt") is False:
                return "PROMPT"
            return "PROMPT<|im_start|>assistant\n<think>\n\n</think>\n\n"

        engine._apply_chat_template = fake_template
        messages = [{"role": "user", "content": "hi"}]

        await engine.chat(messages)
        call_kwargs = engine._engine.generate.call_args.kwargs
        assert (
            call_kwargs["generation_prompt_text"]
            == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        assert call_kwargs["generation_prompt_persists"] is False

        # A continued (partial) final message has no generation prompt.
        await engine.chat(messages, is_partial=True)
        call_kwargs = engine._engine.generate.call_args.kwargs
        assert "generation_prompt_text" not in call_kwargs

    @pytest.mark.asyncio
    async def test_chat_forwards_system_prefix_ids_once_seen(self):
        """A repeated system block reaches the engine as its rendered token ids."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._model_settings = SimpleNamespace(specprefill_enabled=False)
        engine._preprocess_messages = lambda m: m
        engine._tokenizer = MagicMock()
        engine._tokenizer.encode.side_effect = lambda text, **kw: [ord(c) for c in text]
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )
        engine._apply_chat_template = lambda msgs, *args, **kwargs: "".join(
            f"<{m['role']}>{m['content']}" for m in msgs
        )
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]

        await engine.chat(messages)
        assert "system_prefix_ids" not in engine._engine.generate.call_args.kwargs
        await engine.chat(messages)
        assert engine._engine.generate.call_args.kwargs["system_prefix_ids"] == [
            ord(c) for c in "<system>sys<user>"
        ]
        await engine.chat(messages[1:])
        assert "system_prefix_ids" not in engine._engine.generate.call_args.kwargs


class _TemplateTokenizer:
    """Renders a readable prompt and encodes one id per character."""

    bos_token_id = 1

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        continue_final_message=False,
        tools=None,
        **kwargs,
    ):
        text = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        if tools:
            text = f"tools={len(tools)}|{text}"
        if kwargs.get("enable_thinking") is False:
            text += "|nothink"
        if add_generation_prompt:
            text += "|assistant:"
        return text

    def encode(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return [self.bos_token_id, *ids] if add_special_tokens else ids


class TestBatchedEngineTokenizeChat:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_partial", [False, True])
    async def test_matches_prompt_submitted_by_chat(self, is_partial):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._tokenizer = _TemplateTokenizer()
        engine._engine = SimpleNamespace(
            generate=AsyncMock(
                return_value=TestBatchedEngineSpecPrefillForwarding._fake_output()
            )
        )
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        ct_kwargs = {"enable_thinking": False}

        def messages():
            return [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Sure,"},
            ]

        await engine.chat(
            messages(),
            tools=tools,
            chat_template_kwargs=ct_kwargs,
            is_partial=is_partial,
        )
        submitted = engine._engine.generate.call_args.kwargs["prompt"]
        token_ids = await engine.tokenize_chat(
            messages(), tools, chat_template_kwargs=ct_kwargs, is_partial=is_partial
        )

        assert token_ids == engine._tokenizer.encode(submitted)

    @pytest.mark.asyncio
    async def test_generation_prompt_and_special_token_overrides(self):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._tokenizer = _TemplateTokenizer()
        token_ids = await engine.tokenize_chat(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=False,
            add_special_tokens=False,
        )

        assert token_ids == [ord(c) for c in "user:hi"]


class TestBatchedEnginePreparedPrompt:
    @staticmethod
    def _engine():
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._preprocess_messages = lambda messages: messages
        engine._tokenizer = MagicMock()
        engine._tokenizer.apply_chat_template.return_value = "PREPARED"
        engine._tokenizer.encode.return_value = [11, 22, 33]
        # Generation-suffix probes render different, short prompts.
        engine._generation_prompt_text = MagicMock(return_value=("suffix", True))
        engine._system_prefix_ids = MagicMock(return_value=None)
        engine._engine = FakeStreamingCore()
        engine._engine.generate = AsyncMock(
            return_value=TestBatchedEngineSpecPrefillForwarding._fake_output()
        )
        engine._engine.engine = SimpleNamespace(scheduler=object())
        engine._preflight_or_raise_with_eviction = AsyncMock()
        return engine

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize(
        ("tools", "thinking", "partial"),
        [
            (None, True, False),
            ([{"type": "function", "function": {"name": "weather"}}], False, False),
            (None, False, True),
        ],
    )
    async def test_reuses_prepared_prompt_through_preflight_and_generation(
        self, streaming, tools, thinking, partial
    ):
        engine = self._engine()
        messages = [{"role": "assistant" if partial else "user", "content": "hello"}]
        options = {
            "chat_template_kwargs": {"enable_thinking": thinking},
            "is_partial": partial,
        }
        if partial:
            engine._generation_prompt_text.return_value = (None, False)
        prepared = engine.prepare_chat_prompt(messages, tools=tools, **options)

        await engine.preflight_chat(
            messages,
            tools=tools,
            request_id="prepared-request",
            _prepared_prompt=prepared,
            **options,
        )
        if streaming:
            outputs = [
                output
                async for output in engine.stream_chat(
                    messages, tools=tools, _prepared_prompt=prepared, **options
                )
            ]
            assert outputs
            generation = engine._engine.add_request_kwargs
        else:
            await engine.chat(
                messages, tools=tools, _prepared_prompt=prepared, **options
            )
            generation = engine._engine.generate.call_args.kwargs

        assert prepared == ("PREPARED", [11, 22, 33])
        assert generation["prompt"] == prepared[1]
        assert generation["tools"] == tools
        if partial:
            assert "generation_prompt_text" not in generation
        else:
            assert generation["generation_prompt_text"] == "suffix"
            assert generation["generation_prompt_persists"] is True
        engine._preflight_or_raise_with_eviction.assert_awaited_once_with(
            engine._engine.engine.scheduler,
            num_prompt_tokens=3,
            request_id="prepared-request",
        )
        engine._tokenizer.apply_chat_template.assert_called_once()
        rendered_options = engine._tokenizer.apply_chat_template.call_args.kwargs
        assert rendered_options["enable_thinking"] is thinking
        assert rendered_options["add_generation_prompt"] is not partial
        if tools:
            assert rendered_options["tools"][0]["function"]["name"] == "weather"
        engine._tokenizer.encode.assert_called_once_with("PREPARED")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_specprefill_keeps_boundary_without_reencoding_full_prompt(
        self, streaming
    ):
        engine = self._engine()
        engine._model_settings = SimpleNamespace(specprefill_enabled=True)
        engine._apply_chat_template = MagicMock(return_value="USER_ONLY")
        engine._tokenizer.encode.return_value = [1, 2, 3, 4]
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
        prepared = ("FULL_PROMPT", list(range(10)))

        if streaming:
            _ = [
                output
                async for output in engine.stream_chat(
                    messages, _prepared_prompt=prepared
                )
            ]
            generation = engine._engine.add_request_kwargs
        else:
            await engine.chat(messages, _prepared_prompt=prepared)
            generation = engine._engine.generate.call_args.kwargs

        assert generation["prompt"] == prepared[1]
        assert generation["specprefill_system_end"] == 6
        engine._apply_chat_template.assert_called_once()
        assert engine._apply_chat_template.call_args.args[0] == messages[1:]
        engine._tokenizer.encode.assert_called_once_with("USER_ONLY")

class TestBatchedEngineMoeOffloadWiring:
    """The text engine's offload call must carry the Lightning MTP residency flag.

    Admission prices the draft head as resident when MTP is on, so the wrapper
    must keep it resident on this path too (the VLM engine already does).
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mtp_enabled", "expected"), [(True, True), (False, False)]
    )
    async def test_offload_call_forwards_mtp_residency(self, mtp_enabled, expected):
        from omlx.engine.batched import BatchedEngine
        from omlx.model_settings import ModelSettings

        seen: dict = {}

        class _Abort(Exception):
            """Unwinds start() once the call site has been observed."""

        def _recorder(model, model_name, fraction, **kwargs):
            seen["kwargs"] = kwargs
            seen["args"] = (model_name, fraction)
            raise _Abort

        engine = BatchedEngine(
            model_name="test-model",
            model_settings=ModelSettings(
                moe_expert_offload_enabled=True, mtp_enabled=mtp_enabled
            ),
        )
        with (
            patch("omlx.engine.batched.get_tokenizer_config", return_value={}),
            patch("omlx.utils.model_loading.maybe_apply_pre_load_patches"),
            patch(
                "omlx.utils.model_loading.maybe_load_custom_quantization",
                return_value=(object(), object()),
            ),
            patch(
                "omlx.utils.model_loading.apply_post_load_transforms",
                side_effect=lambda model, settings: model,
            ),
            patch(
                "omlx.patches.moe_expert_offload.apply_moe_expert_offload", _recorder
            ),
            patch("omlx.engine_core.get_mlx_executor", return_value=None),
        ):
            with pytest.raises(_Abort):
                await engine.start()

        assert seen["kwargs"] == {"mtp_resident": expected}
        assert seen["args"] == (
            "test-model",
            engine._model_settings.moe_expert_offload_resident_fraction,
        )


class TestBatchedEngineToolParserRepair:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "template, expected, model_type",
        [
            ("'<tool_call><function=' ~ tool_call.name ~ '>'", "qwen3_coder", "mimo"),
            # Other stale labels keep their API parser at load.
            ("<tool_call>\n<function=", "json_tools", "qwen3"),
            ("<atem:function_calls>", "json_tools", "muse_glimmer"),
        ],
        ids=["mimo", "other-stale-label", "muse"],
    )
    async def test_api_tokenizer_repair_is_limited_to_mimo(
        self, template, expected, model_type
    ):
        """The scheduler repairs only its deep copy, so the engine tokenizer
        that API tool parsing reads is repaired at load for MiMo (#4933)."""
        from mlx_lm.tokenizer_utils import TokenizerWrapper
        from mlx_lm.tool_parsers import json_tools

        from omlx.engine.batched import BatchedEngine
        from omlx.model_settings import ModelSettings

        class _Abort(Exception):
            """Unwinds start() right after the model load."""

        tokenizer = TokenizerWrapper.__new__(TokenizerWrapper)
        tokenizer._tokenizer = SimpleNamespace(
            chat_template=template,
            encode=lambda text, **kwargs: list(text.encode()),
        )
        tokenizer._chat_template = None
        tokenizer._tool_parser = json_tools.parse_tool_call
        tokenizer._tool_call_start = "<tool_call>"
        tokenizer._tool_call_end = "</tool_call>"

        engine = BatchedEngine(model_name="test-model", model_settings=ModelSettings())
        with (
            patch("omlx.engine.batched.get_tokenizer_config", return_value={}),
            patch("omlx.utils.model_loading.maybe_apply_pre_load_patches"),
            patch(
                "omlx.utils.model_loading.maybe_load_custom_quantization",
                return_value=(
                    SimpleNamespace(args=SimpleNamespace(model_type=model_type)),
                    SimpleNamespace(tokenizer=tokenizer),
                ),
            ),
            patch(
                "omlx.utils.model_loading.apply_post_load_transforms",
                side_effect=_Abort,
            ),
            patch("omlx.engine_core.get_mlx_executor", return_value=None),
        ):
            with pytest.raises(_Abort):
                await engine.start()

        assert engine.tokenizer is tokenizer
        assert tokenizer.tool_parser.__module__ == f"mlx_lm.tool_parsers.{expected}"
        assert tokenizer.has_tool_calling is (model_type != "muse_glimmer")


class TestGrammarCompilerLazyInit:
    def test_concurrent_first_access_shares_one_compiler(self):
        """Concurrent first callers all get the compiler, built once."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = SimpleNamespace(config={"model_type": "k2_horizon"})
        engine._tokenizer = object()
        engine._engine = MagicMock()

        sentinel = object()
        calls: list[int] = []
        results: list[Any] = []
        start = threading.Barrier(8)

        def fake_create(tokenizer, model, **kwargs):
            calls.append(1)
            time.sleep(0.05)
            return sentinel

        def worker():
            start.wait(timeout=5)
            results.append(engine.grammar_compiler)

        with patch("omlx.api.grammar.create_grammar_compiler", side_effect=fake_create):
            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)

        assert len(results) == 8
        assert all(result is sentinel for result in results), results
        assert len(calls) == 1

    @pytest.mark.parametrize(
        ("model_type", "limit"),
        [("qwen3", GRAMMAR_CACHE_LIMIT_BYTES), ("k2_horizon", 64 * 1024**2)],
    )
    def test_compiler_cache_is_bounded(self, model_type, limit):
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine(model_name="test-model")
        engine._model = SimpleNamespace(config={"model_type": model_type})
        engine._tokenizer = object()
        engine._engine = MagicMock()
        stop_tokens = engine._engine.engine.scheduler._get_stop_tokens.return_value

        with patch("omlx.api.grammar.create_grammar_compiler") as create:
            assert engine.grammar_compiler is create.return_value

        assert create.call_args.kwargs == {
            "stop_token_ids": stop_tokens,
            "cache_limit_bytes": limit,
        }


class TestBatchedEngineA8ModelGuard:
    @pytest.mark.asyncio
    async def test_skips_oq_a8_patch_for_unsupported_model_type(self):
        engine = BatchedEngine(
            model_name="test-model",
            model_settings=ModelSettings(a8_prefill_enabled=True),
        )
        model = SimpleNamespace(config={"model_type": "hy_v4_flash"})
        with (
            patch("omlx.engine.batched.get_tokenizer_config", return_value={}),
            patch("omlx.utils.model_loading.maybe_apply_pre_load_patches"),
            patch(
                "omlx.utils.model_loading.maybe_load_custom_quantization",
                return_value=(model, object()),
            ),
            patch(
                "omlx.utils.model_loading.apply_post_load_transforms",
                return_value=model,
            ),
            patch("omlx.patches.sdpa256_attention.apply_sdpa256_attention_patch"),
            patch(
                "omlx.patches.qwen35_fa256_attention.apply_qwen35_fa256_attention_patch"
            ),
            patch("omlx.patches.qwen35_oq_a8.apply_qwen35_oq_a8_patch") as apply_a8,
            patch(
                "omlx.engine.batched.ane_prefill_backend",
                side_effect=InterruptedError,
            ),
            patch("omlx.engine_core.get_mlx_executor", return_value=None),
            pytest.raises(InterruptedError),
        ):
            await engine.start()

        apply_a8.assert_not_called()
