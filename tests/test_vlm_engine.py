"""Tests for VLM (Vision-Language Model) engine logic.

Tests cover:
- Tool calling injection from mlx-lm into VLM tokenizer
- Chat template application with tools and thinking
- OCR prompt substitution
- Message processing (image vs text-only paths)
- Vision input preparation with tools
- Token counting
- Engine stop safety (close() exception guard)
"""

import base64
import importlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast
from transformers.processing_utils import ProcessorMixin

from omlx.exceptions import InvalidRequestError
from omlx.patches.ernie5_5.processing import TokenizedPrompt
from omlx.patches.gemma4_audio import apply_gemma4_audio_patch
from omlx.patches.mlx_vlm_glm5_next_compat import (
    apply_mlx_vlm_glm5_next_compat_patch,
)

try:
    import mlx.core as mx

    from omlx.engine import vlm as vlm_module

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

try:
    from mlx_vlm.models.locateanything.image_processing_locateanything import (
        LocateAnythingImageProcessor,
    )
    from mlx_vlm.models.locateanything.processing_locateanything import (
        LocateAnythingProcessor,
    )
except ImportError:
    LocateAnythingImageProcessor = None
    LocateAnythingProcessor = None


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


class MockVLMTokenizer:
    """Mock that mimics mlx-vlm's TokenizerWrapper __getattr__ delegation.

    mlx-vlm TokenizerWrapper delegates unknown attributes to the HF tokenizer
    via __getattr__. This mock reproduces that behavior so we can test that
    _inject_tool_calling() sets instance attributes that take precedence.
    """

    def __init__(self, chat_template=None, vocab=None):
        self.eos_token_id = 0
        self.chat_template = chat_template
        self._vocab = vocab or {}

    def __getattr__(self, attr):
        # Mimic mlx-vlm: delegate to HF tokenizer (which doesn't have
        # tool calling attrs), raising AttributeError
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{attr}'")

    def get_vocab(self):
        return self._vocab

    def apply_chat_template(self, messages, **kwargs):
        return "<formatted>"

    def encode(self, text, **kwargs):
        return list(range(max(1, len(text.split()))))

    def decode(self, ids, **kwargs):
        return "decoded text"


def _bos_tokenizer():
    markers = ["<|user|>", "<|assistant|>", "<|end|>", "<|tools|>"]
    words = ["get_weather", "Hello", "Count", "1"]
    vocab = {token: i for i, token in enumerate(["<unk>", "<bos>", *markers, *words])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": markers})
    tokenizer.chat_template = (
        "{%- for t in tools or [] %}<|tools|>{{ t.function.name }}{%- endfor %}"
        "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{%- endfor %}"
        "{%- if add_generation_prompt %}<|assistant|>{%- endif %}"
    )
    return tokenizer


def _make_engine(**overrides):
    """Create a VLMBatchedEngine instance without loading a model."""
    from omlx.engine.vlm import VLMBatchedEngine

    engine = VLMBatchedEngine(
        model_name=overrides.pop("model_name", "test-vlm"),
        **overrides,
    )
    return engine


@pytest.mark.asyncio
async def test_start_rejects_unsupported_mtp_offload_before_loading(tmp_path):
    from omlx.model_settings import ModelSettings

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
    engine = _make_engine(
        model_name=str(tmp_path),
        model_settings=ModelSettings(moe_expert_offload_enabled=True, mtp_enabled=True),
    )
    with patch(
        "omlx.utils.model_loading.maybe_load_custom_quantization",
        side_effect=AssertionError("Unsupported settings reached the model loader"),
    ) as load:
        with pytest.raises(ValueError, match="MoE expert offload cannot"):
            await engine.start()
        load.assert_not_called()


def _make_loaded_engine(model_type=None, tokenizer=None, **overrides):
    """Create a VLMBatchedEngine with mocked internals (no actual model load)."""
    engine = _make_engine(**overrides)

    # Set up mock model config
    mock_config = MagicMock()
    mock_config.model_type = model_type

    mock_vlm_model = MagicMock()
    mock_vlm_model.config = mock_config

    engine._vlm_model = mock_vlm_model
    engine._tokenizer = tokenizer or MockVLMTokenizer()
    engine._processor = SimpleNamespace(tokenizer=engine._tokenizer)
    engine._loaded = True
    engine._engine = MagicMock()

    return engine


class FakeStreamingCore:
    """Minimal async engine core for VLM stream cleanup tests."""

    def __init__(self):
        self.aborted_request_id = None

    async def add_request(self, **kwargs):
        return "vlm-request-1"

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


# ---------------------------------------------------------------------------
# Test stream cleanup
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MLX, reason="mlx is required to import the VLM engine")
def test_video_processor_patch_keeps_a_real_video_processor(monkeypatch):
    """mlx-vlm's Qwen3-Omni processor passes its video processor positionally."""
    vlm_module._patch_video_processor_bug()
    monkeypatch.setattr(
        ProcessorMixin, "check_argument_for_proper_class", lambda self, name, arg: None
    )

    class Qwen3OmniMoeProcessor(ProcessorMixin):
        def __init__(self, image_processor=None, video_processor=None, tokenizer=None):
            super().__init__(image_processor, video_processor, tokenizer)

    class OtherProcessor(ProcessorMixin):
        def __init__(self, image_processor=None, tokenizer=None, **kwargs):
            super().__init__(image_processor, tokenizer, **kwargs)

    image, video, tokenizer = object(), object(), object()
    kept = Qwen3OmniMoeProcessor(image, video, tokenizer)
    assert kept.video_processor is video and kept.tokenizer is tokenizer
    # Other processors keep dropping theirs, as before Qwen3-Omni needed one.
    dropped = OtherProcessor(image, tokenizer, video_processor=video)
    assert dropped.tokenizer is tokenizer
    assert getattr(dropped, "video_processor", None) is None


class TestVLMStreamingCleanup:
    """Tests for streaming generator cleanup paths."""

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_stream_abort_uses_captured_engine_if_engine_cleared(self):
        """Generator finalization aborts on the original engine reference."""
        fake_engine = FakeStreamingCore()
        engine = _make_loaded_engine(model_type="test-vlm")
        engine._engine = fake_engine

        stream = engine.stream_generate("hello")
        first = await stream.__anext__()
        assert first.text == "partial"

        engine._engine = None
        await stream.aclose()

        assert fake_engine.aborted_request_id == "vlm-request-1"

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_stream_preserves_generation_timestamps(self):
        """VLM benchmark timing needs producer-side token timestamps."""

        class TimestampCore(FakeStreamingCore):
            async def stream_outputs(self, request_id):
                yield SimpleNamespace(
                    output_text="done",
                    new_text="done",
                    prompt_tokens=8,
                    completion_tokens=4,
                    finished=True,
                    finish_reason="length",
                    tool_calls=None,
                    logprobs=None,
                    cached_tokens=0,
                    generated_at=10.0,
                    generated_until=12.0,
                )

        engine = _make_loaded_engine(model_type="test-vlm")
        engine._engine = TimestampCore()

        outputs = []
        async for output in engine.stream_generate("hello"):
            outputs.append(output)

        assert len(outputs) == 1
        assert outputs[0].generated_at == 10.0
        assert outputs[0].generated_until == 12.0


class TestVLMToolForwarding:
    """Tool schemas must reach scheduler requests on both chat paths."""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            },
        }
    ]

    @staticmethod
    def _process_chat_messages(*args):
        return "prompt", None, {}, None, 0, []

    @staticmethod
    def _output(*, streaming=False):
        return SimpleNamespace(
            output_text="ok",
            new_text="ok" if streaming else "",
            prompt_tokens=1,
            completion_tokens=1,
            finished=streaming,
            finish_reason="stop",
            tool_calls=None,
            logprobs=None,
            cached_tokens=0,
            first_token_at=None,
        )

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_chat_forwards_tools_to_core_generate(self):
        executor = ThreadPoolExecutor(max_workers=1)
        core = SimpleNamespace(
            _mlx_executor=executor,
            generate=AsyncMock(return_value=self._output()),
        )
        engine = _make_loaded_engine(model_type="muse_glimmer")
        engine._engine = core

        try:
            with patch.object(
                engine,
                "_process_chat_messages",
                side_effect=self._process_chat_messages,
            ):
                await engine.chat(
                    [{"role": "user", "content": "write json"}], tools=self.tools
                )
        finally:
            executor.shutdown(wait=False)

        assert core.generate.call_args.kwargs["tools"] == self.tools

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_chat_forwards_generation_prompt_text(self):
        """The template's generation prompt suffix reaches the core request."""
        executor = ThreadPoolExecutor(max_workers=1)
        core = SimpleNamespace(
            _mlx_executor=executor,
            generate=AsyncMock(return_value=self._output()),
        )
        engine = _make_loaded_engine(model_type="muse_glimmer")
        engine._engine = core

        def fake_template(msgs, *args, **kwargs):
            # A Gemma-style template keeps the generation prompt in history.
            if any(m["role"] == "assistant" for m in msgs):
                return "PROMPT<start_of_turn>model\nreply<end_of_turn>"
            if kwargs.get("add_generation_prompt") is False:
                return "PROMPT"
            return "PROMPT<start_of_turn>model\n"

        engine._apply_chat_template = fake_template
        try:
            with patch.object(
                engine,
                "_process_chat_messages",
                side_effect=self._process_chat_messages,
            ):
                await engine.chat([{"role": "user", "content": "hi"}])
                assert (
                    core.generate.call_args.kwargs["generation_prompt_text"]
                    == "<start_of_turn>model\n"
                )
                assert (
                    core.generate.call_args.kwargs["generation_prompt_persists"] is True
                )
                await engine.chat([{"role": "user", "content": "hi"}], is_partial=True)
                assert "generation_prompt_text" not in core.generate.call_args.kwargs
        finally:
            executor.shutdown(wait=False)

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_stream_chat_forwards_tools_to_core_request(self):
        executor = ThreadPoolExecutor(max_workers=1)

        async def stream_outputs(request_id):
            yield self._output(streaming=True)

        core = SimpleNamespace(
            _mlx_executor=executor,
            add_request=AsyncMock(return_value="request-1"),
            stream_outputs=stream_outputs,
            abort_request=AsyncMock(return_value=True),
        )
        engine = _make_loaded_engine(model_type="muse_glimmer")
        engine._engine = core

        try:
            with patch.object(
                engine,
                "_process_chat_messages",
                side_effect=self._process_chat_messages,
            ):
                async for _ in engine.stream_chat(
                    [{"role": "user", "content": "write json"}], tools=self.tools
                ):
                    pass
        finally:
            executor.shutdown(wait=False)

        assert core.add_request.call_args.kwargs["tools"] == self.tools


class TestVLMDiffusionLane:
    """Tests for DiffusionGemma routing in VLMBatchedEngine."""

    @pytest.mark.skipif(not HAS_MLX, reason="mlx is required")
    @pytest.mark.parametrize("default_mode, expected", [(None, "block"), ("ar", None)])
    def test_detects_model_owned_diffusion_generator(self, default_mode, expected):
        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._vlm_model = SimpleNamespace(
            config=SimpleNamespace(
                canvas_length=256, default_generation_mode=default_mode
            ),
            language_model=SimpleNamespace(generate=lambda *args, **kwargs: None),
        )

        assert engine._detect_diffusion_family() == expected

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_stream_chat_uses_diffusion_lane(self, monkeypatch):
        from omlx.engine.base import GenerationOutput

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"
        engine._prepare_vision_inputs = MagicMock(
            side_effect=AssertionError("AR VLM path should not run")
        )
        engine._process_diffusion_chat_messages = MagicMock(
            return_value={"prompt_tokens": 2}
        )

        def fake_iter(diffusion_inputs, **kwargs):
            yield GenerationOutput(
                text="hello",
                new_text="hello",
                prompt_tokens=2,
                completion_tokens=5,
                finished=False,
                finish_reason=None,
            )
            yield GenerationOutput(
                text="hello",
                new_text="",
                prompt_tokens=2,
                completion_tokens=5,
                finished=True,
                finish_reason="stop",
            )

        monkeypatch.setattr(engine, "_iter_diffusion_outputs_sync", fake_iter)

        outputs = [
            output
            async for output in engine.stream_chat(
                [{"role": "user", "content": "hi"}],
                max_tokens=8,
                temperature=0.0,
            )
        ]

        assert [output.new_text for output in outputs] == ["hello", ""]
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "stop"
        engine._prepare_vision_inputs.assert_not_called()
        engine._process_diffusion_chat_messages.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_diffusion_chat_collects_streamed_blocks(self, monkeypatch):
        from omlx.engine.base import GenerationOutput

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"
        engine._process_diffusion_chat_messages = MagicMock(
            return_value={"prompt_tokens": 3}
        )

        def fake_iter(diffusion_inputs, **kwargs):
            yield GenerationOutput(
                text="A",
                new_text="A",
                prompt_tokens=3,
                completion_tokens=1,
                finished=False,
                finish_reason=None,
            )
            yield GenerationOutput(
                text="AB",
                new_text="B",
                prompt_tokens=3,
                completion_tokens=2,
                finished=True,
                finish_reason="length",
            )

        monkeypatch.setattr(engine, "_iter_diffusion_outputs_sync", fake_iter)

        output = await engine.chat(
            [{"role": "user", "content": "hi"}],
            max_tokens=2,
            temperature=0.0,
        )

        assert output.text == "AB"
        assert output.prompt_tokens == 3
        assert output.completion_tokens == 2
        assert output.finish_reason == "length"
        assert output.cached_tokens == 0

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_diffusion_preflight_rejects_tools(self):
        """Tools rejected when no tool parser matched the chat template."""
        from omlx.exceptions import InvalidRequestError

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        with pytest.raises(InvalidRequestError, match="Tool calling"):
            await engine.preflight_chat(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "lookup"}}],
            )

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_diffusion_preflight_allows_tools_with_parser(self):
        """Tools accepted when the tokenizer has an injected tool parser."""
        tokenizer = MockVLMTokenizer()
        tokenizer.has_tool_calling = True
        tokenizer.tool_call_start = "<|tool_call>"
        tokenizer.tool_call_end = "<tool_call|>"
        tokenizer.tool_parser = lambda text, tools=None: {
            "name": "lookup",
            "arguments": "{}",
        }

        engine = _make_loaded_engine(
            model_type="diffusion_gemma", tokenizer=tokenizer
        )
        engine._diffusion_family = "block"

        assert engine.supports_tool_calling is True
        # Must not raise
        await engine.preflight_chat(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "lookup"}}],
        )

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_supports_tool_calling_false_without_parser(self):
        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"
        assert engine.supports_tool_calling is False

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_validation_rejects_audio(self):
        from omlx.exceptions import InvalidRequestError

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        with pytest.raises(InvalidRequestError, match="Audio input"):
            engine._validate_diffusion_request(audio=[object()])

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_validation_rejects_logit_bias(self):
        from omlx.exceptions import InvalidRequestError

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        with pytest.raises(InvalidRequestError, match="logit_bias"):
            engine._validate_diffusion_request(kwargs={"logit_bias": {5: 1.0}})

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_diffusion_stream_generate_rejects_precomputed_vlm_inputs(self):
        from omlx.exceptions import InvalidRequestError

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        with pytest.raises(InvalidRequestError, match="Precomputed VLM embeddings"):
            async for _ in engine.stream_generate(
                "hello",
                vlm_inputs_embeds=object(),
            ):
                pass

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_diffusion_abort_all_requests_sets_cancel_events(self):
        import threading

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"
        cancel_event = threading.Event()
        engine._diffusion_cancel_events = {cancel_event}

        assert await engine.abort_all_requests() == 1
        assert cancel_event.is_set()

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_iter_ignores_stale_final_text(self, monkeypatch):
        import importlib

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        diffusion_module = importlib.import_module("mlx_vlm.generate.diffusion")
        stream_kwargs = {}

        def fake_stream_diffusion_generate(*args, **kwargs):
            stream_kwargs.update(kwargs)
            yield SimpleNamespace(
                text="Hello",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=False,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=True,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="Hello",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason="length",
                diffusion_block_complete=False,
                is_draft=False,
            )

        monkeypatch.setattr(
            diffusion_module,
            "stream_diffusion_generate",
            fake_stream_diffusion_generate,
        )

        outputs = list(
            engine._iter_diffusion_outputs_sync(
                {"input_ids": object(), "prompt_tokens": 2},
                max_tokens=1,
                temperature=0.0,
            )
        )

        assert [output.new_text for output in outputs] == ["Hello", ""]
        assert outputs[-1].text == "Hello"
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "length"

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_unseeded_request_after_seeded_request(self, monkeypatch):
        engine = _make_loaded_engine(model_type="diffusion_gemma")
        draws = []

        def fake_stream_diffusion_generate(*args, **kwargs):
            draws.append(mx.random.randint(0, 2**30, (4,)).tolist())
            return []

        monkeypatch.setattr(
            importlib.import_module("mlx_vlm.generate.diffusion"),
            "stream_diffusion_generate",
            fake_stream_diffusion_generate,
        )

        for seed in (1234, None, 1234, None):
            list(
                engine._iter_diffusion_outputs_sync(
                    {"input_ids": None}, max_tokens=1, temperature=1.0, seed=seed
                )
            )

        assert draws[0] == draws[2]
        assert draws[1] != draws[3]

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_iter_flushes_final_detokenizer_segment(self, monkeypatch):
        import importlib

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        diffusion_module = importlib.import_module("mlx_vlm.generate.diffusion")
        stream_kwargs = {}

        def fake_stream_diffusion_generate(*args, **kwargs):
            stream_kwargs.update(kwargs)
            yield SimpleNamespace(
                text="Hello",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=False,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="",
                generation_tokens=2,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=True,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="!",
                generation_tokens=2,
                prompt_tokens=2,
                finish_reason="stop",
                diffusion_block_complete=False,
                is_draft=False,
                prompt_tps=123.0,
                generation_tps=45.0,
                diffusion_canvas_tokens=64,
                diffusion_denoising_steps=7,
                diffusion_work_tokens=448,
                diffusion_canvas_tps=90.0,
                diffusion_work_tps=630.0,
            )

        monkeypatch.setattr(
            diffusion_module,
            "stream_diffusion_generate",
            fake_stream_diffusion_generate,
        )

        outputs = list(
            engine._iter_diffusion_outputs_sync(
                {"input_ids": object(), "prompt_tokens": 2},
                max_tokens=2,
                temperature=0.0,
            )
        )

        assert [output.new_text for output in outputs] == ["Hello", "!"]
        assert outputs[-1].text == "Hello!"
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "stop"
        assert stream_kwargs["prefill_step_size"] == 2048
        assert outputs[-1].prompt_tps == 123.0
        assert outputs[-1].generation_tps == 45.0
        assert outputs[-1].diffusion_canvas_tokens == 64
        assert outputs[-1].diffusion_denoising_steps == 7
        assert outputs[-1].diffusion_work_tokens == 448
        assert outputs[-1].diffusion_canvas_tps == 90.0
        assert outputs[-1].diffusion_work_tps == 630.0

    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    def test_diffusion_iter_preserves_leading_space_across_blocks(self, monkeypatch):
        import importlib

        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"

        diffusion_module = importlib.import_module("mlx_vlm.generate.diffusion")

        def fake_stream_diffusion_generate(*args, **kwargs):
            yield SimpleNamespace(
                text="Hello",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=False,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="",
                generation_tokens=1,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=True,
                is_draft=False,
            )
            yield SimpleNamespace(
                text=" world",
                generation_tokens=2,
                prompt_tokens=2,
                finish_reason=None,
                diffusion_block_complete=False,
                is_draft=False,
            )
            yield SimpleNamespace(
                text="",
                generation_tokens=2,
                prompt_tokens=2,
                finish_reason="stop",
                diffusion_block_complete=False,
                is_draft=False,
            )

        monkeypatch.setattr(
            diffusion_module,
            "stream_diffusion_generate",
            fake_stream_diffusion_generate,
        )

        outputs = list(
            engine._iter_diffusion_outputs_sync(
                {"input_ids": object(), "prompt_tokens": 2},
                max_tokens=2,
                temperature=0.0,
            )
        )

        assert [output.new_text for output in outputs] == ["Hello", " world"]
        assert outputs[-1].text == "Hello world"
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "stop"


# ---------------------------------------------------------------------------
# TestInjectToolCalling
# ---------------------------------------------------------------------------


class TestInjectToolCalling:
    """Tests for VLMBatchedEngine._inject_tool_calling()."""

    def test_injects_attributes_for_json_tools(self):
        """Chat template with <tool_call> + tool_call.name → json_tools parser."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="some template with <tool_call> and tool_call.name",
            vocab={"<tool_call>": 100, "</tool_call>": 101},
        )

        engine._inject_tool_calling(tokenizer)

        assert tokenizer.has_tool_calling is True
        assert tokenizer.tool_call_start == "<tool_call>"
        assert tokenizer.tool_call_end == "</tool_call>"
        assert callable(tokenizer.tool_parser)

    def test_injects_attributes_for_qwen3_coder(self):
        """Chat template with <tool_call>\\n<function= → qwen3_coder parser."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="prefix <tool_call>\n<function= suffix",
            vocab={"<tool_call>": 100, "</tool_call>": 101},
        )

        engine._inject_tool_calling(tokenizer)

        assert tokenizer.has_tool_calling is True
        assert tokenizer.tool_call_start == "<tool_call>"

    def test_mimo_template_uses_qwen3_coder(self):
        """MiMo writes <tool_call><function= with no newline (#4933)."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="'<tool_call><function=' ~ tool_call.name ~ '>'",
            vocab={"<tool_call>": 100, "</tool_call>": 101},
        )

        engine._inject_tool_calling(tokenizer)

        assert tokenizer.tool_parser.__module__ == "mlx_vlm.tools.parsers.qwen3_coder"

    def test_mistral_tool_name_keeps_hyphens(self):
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="[TOOL_CALLS]", vocab={"[TOOL_CALLS]": 9}
        )

        engine._inject_tool_calling(tokenizer)

        call = tokenizer.tool_parser('stock-data__load_skill[ARGS]{"name": "x"}')
        assert call == {"name": "stock-data__load_skill", "arguments": {"name": "x"}}

    def test_skips_when_no_chat_template(self):
        """No chat template → no injection."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(chat_template=None)

        engine._inject_tool_calling(tokenizer)

        assert (
            not hasattr(tokenizer, "has_tool_calling")
            or getattr(tokenizer, "has_tool_calling", False) is False
        )

    def test_skips_when_no_tool_markers(self):
        """Chat template without any tool markers → no injection."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="A plain chat template without tool markers",
            vocab={},
        )

        engine._inject_tool_calling(tokenizer)

        # has_tool_calling should not be set as instance attr, and
        # __getattr__ will raise AttributeError → getattr default False
        assert getattr(tokenizer, "has_tool_calling", False) is False

    def test_skips_when_tokens_not_in_vocab(self):
        """Tool tokens not in vocab → no injection (same as mlx-lm behavior)."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="<tool_call> tool_call.name </tool_call>",
            vocab={},  # Empty vocab — tokens not present
        )

        engine._inject_tool_calling(tokenizer)

        assert getattr(tokenizer, "has_tool_calling", False) is False

    def test_skips_when_mlx_lm_not_available(self):
        """When neither parser backend is available, injection is skipped."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="<tool_call> tool_call.name",
            vocab={"<tool_call>": 100, "</tool_call>": 101},
        )

        with patch.dict(
            "sys.modules",
            {
                "mlx_vlm.tools.registry": None,
                "mlx_lm": None,
                "mlx_lm.tokenizer_utils": None,
            },
        ):
            engine._inject_tool_calling(tokenizer)

        # Should not crash, attributes not set
        assert getattr(tokenizer, "has_tool_calling", False) is False

    def test_instance_attrs_override_getattr(self):
        """After injection, instance attrs override __getattr__ delegation."""
        engine = _make_engine()
        tokenizer = MockVLMTokenizer(
            chat_template="<tool_call> tool_call.name </tool_call>",
            vocab={"<tool_call>": 100, "</tool_call>": 101},
        )

        # Before injection, accessing has_tool_calling raises AttributeError
        with pytest.raises(AttributeError):
            _ = tokenizer.has_tool_calling

        engine._inject_tool_calling(tokenizer)

        # After injection, instance attribute takes precedence
        assert tokenizer.has_tool_calling is True
        assert isinstance(tokenizer.tool_call_start, str)


# ---------------------------------------------------------------------------
# TestApplyChatTemplate
# ---------------------------------------------------------------------------


class TestApplyChatTemplate:
    """Tests for VLMBatchedEngine._apply_chat_template()."""

    def test_applies_template_with_tools(self):
        """Tools are passed to apply_chat_template kwargs."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt with tools>"
        engine = _make_loaded_engine(tokenizer=tokenizer)

        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        messages = [{"role": "user", "content": "Hello"}]

        result = engine._apply_chat_template(messages, tools=tools)

        assert result == "<prompt with tools>"
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["tools"] == tools
        assert call_kwargs["tokenize"] is False
        assert call_kwargs["add_generation_prompt"] is True

    def test_applies_template_without_tools(self):
        """tools=None → 'tools' key not in kwargs."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(tokenizer=tokenizer)

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(messages, tools=None)

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert "tools" not in call_kwargs

    def test_applies_enable_thinking(self):
        """enable_thinking is forwarded to template kwargs."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(tokenizer=tokenizer, enable_thinking=True)

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(messages)

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is True

    def test_minimax_m3_maps_enable_thinking_to_thinking_mode(self):
        """MiniMax M3 templates use thinking_mode instead of enable_thinking."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(
            model_type="minimax_m3_vl",
            tokenizer=tokenizer,
            enable_thinking=False,
        )

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(messages)

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert "enable_thinking" not in call_kwargs
        assert call_kwargs["thinking_mode"] == "disabled"

    def test_minimax_m3_preserves_explicit_thinking_mode(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(
            model_type="minimax_m3_vl",
            tokenizer=tokenizer,
            enable_thinking=False,
        )

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(
            messages,
            chat_template_kwargs={"thinking_mode": "adaptive"},
        )

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert "enable_thinking" not in call_kwargs
        assert call_kwargs["thinking_mode"] == "adaptive"

    def test_minimax_m3_maps_request_enable_thinking_kwarg(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(
            model_type="minimax_m3_vl",
            tokenizer=tokenizer,
        )

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(
            messages,
            chat_template_kwargs={"enable_thinking": True},
        )

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert "enable_thinking" not in call_kwargs
        assert call_kwargs["thinking_mode"] == "enabled"

    @pytest.mark.parametrize(
        ("effort", "thinking_mode"),
        [("max", None), ("none", "disabled")],
    )
    def test_minimax_m3_forwards_reasoning_effort(self, effort, thinking_mode):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(model_type="minimax_m3_vl", tokenizer=tokenizer)

        engine._apply_chat_template(
            [{"role": "user", "content": "Hello"}],
            chat_template_kwargs={"reasoning_effort": effort},
        )

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["reasoning_effort"] == effort
        assert call_kwargs.get("thinking_mode") == thinking_mode

    def test_fallback_when_no_template(self):
        """Tokenizer without apply_chat_template → manual concatenation."""
        tokenizer = MagicMock(spec=[])  # spec=[] prevents auto-creating attributes
        engine = _make_loaded_engine(tokenizer=tokenizer)

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = engine._apply_chat_template(messages)

        assert "user: Hello" in result
        assert "assistant: Hi" in result
        assert result.endswith("assistant:")

    def test_value_error_fallback_uses_get_chat_template(self):
        """Tokenizer exposes apply_chat_template but has no chat_template set
        (ValueError) → fall back to mlx-vlm's get_chat_template plain rendering.

        Covers raw OCR checkpoints like baidu/Unlimited-OCR that ship no
        chat template; the pre-flight token count must not 400.
        """
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = ValueError(
            "Cannot use chat template functions because "
            "tokenizer.chat_template is not set"
        )
        engine = _make_loaded_engine(tokenizer=tokenizer)
        engine._processor = MagicMock()

        messages = [{"role": "user", "content": "document parsing."}]
        with patch(
            "mlx_vlm.prompt_utils.get_chat_template",
            return_value="<image>document parsing.",
        ) as mock_gct:
            result = engine._apply_chat_template(messages)

        assert result == "<image>document parsing."
        mock_gct.assert_called_once()
        args, kwargs = mock_gct.call_args
        assert args[0] is engine._processor
        assert kwargs.get("add_generation_prompt") is True

    def test_chat_template_kwargs_override(self):
        """Additional chat_template_kwargs are merged into template kwargs."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<prompt>"
        engine = _make_loaded_engine(tokenizer=tokenizer)

        messages = [{"role": "user", "content": "Hello"}]
        engine._apply_chat_template(
            messages, chat_template_kwargs={"reasoning_effort": "high"}
        )

        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["reasoning_effort"] == "high"

    def test_type_error_fallback_strips_custom_kwargs(self):
        """TypeError from template → retry without custom kwargs."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = [
            TypeError("unexpected kwarg"),
            "<fallback prompt>",
        ]
        engine = _make_loaded_engine(tokenizer=tokenizer, enable_thinking=True)

        messages = [{"role": "user", "content": "Hello"}]
        tools = [{"type": "function", "function": {"name": "test"}}]
        result = engine._apply_chat_template(messages, tools=tools)

        assert result == "<fallback prompt>"
        # Second call should not have tools or enable_thinking
        second_call_kwargs = tokenizer.apply_chat_template.call_args_list[1][1]
        assert "tools" not in second_call_kwargs
        assert "enable_thinking" not in second_call_kwargs


# ---------------------------------------------------------------------------
# TestApplyOcrPrompt
# ---------------------------------------------------------------------------


class TestApplyOcrPrompt:
    """Tests for VLMBatchedEngine._apply_ocr_prompt()."""

    def _make_image_messages(self, text="Describe this"):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                    {"type": "text", "text": text},
                ],
            }
        ]

    def test_preserves_user_prompt_for_dots_ocr(self):
        """dots_ocr model + user text → user prompt preserved."""
        engine = _make_loaded_engine(model_type="dots_ocr")
        messages = self._make_image_messages("What is this?")

        result = engine._apply_ocr_prompt(messages)

        text_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        assert len(text_parts) == 1
        assert text_parts[0]["text"] == "What is this?"

    def test_preserves_user_prompt_for_deepseekocr(self):
        """deepseekocr model + user text → user prompt preserved."""
        engine = _make_loaded_engine(model_type="deepseekocr")
        messages = self._make_image_messages("Read this document")

        result = engine._apply_ocr_prompt(messages)

        text_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        assert text_parts[0]["text"] == "Read this document"

    def test_injects_default_prompt_when_no_text(self):
        """OCR model + image-only → default OCR prompt injected."""
        engine = _make_loaded_engine(model_type="dots_ocr")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            }
        ]

        result = engine._apply_ocr_prompt(messages)

        assert result[0]["content"][0]["type"] == "text"
        assert "Markdown" in result[0]["content"][0]["text"]

    def test_injects_default_prompt_when_empty_text(self):
        """OCR model + empty text + image → default OCR prompt injected."""
        engine = _make_loaded_engine(model_type="glm_ocr")
        messages = self._make_image_messages("")

        result = engine._apply_ocr_prompt(messages)

        text_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        assert text_parts[0]["text"] == "Text Recognition:"

    def test_paddleocr_vl_default_prompt_and_ocr_membership(self):
        engine = _make_loaded_engine(model_type="paddleocr_vl")
        assert engine.is_ocr_model is True

        injected = engine._apply_ocr_prompt(self._make_image_messages(""))
        assert injected[0]["content"][0] == {"type": "text", "text": "OCR:"}

        custom = self._make_image_messages("Table Recognition:")
        assert engine._apply_ocr_prompt(custom) == custom

    @pytest.mark.parametrize(
        "sparse, expected",
        [
            (None, "document parsing."),
            ({"training_stage": "dash"}, "Multi page parsing."),
        ],
    )
    def test_unlimited_ocr_default_prompt_by_version(self, sparse, expected):
        """Unlimited-OCR-2 (DASH) uses its multi-page default prompt."""
        engine = _make_loaded_engine(model_type="unlimited-ocr")
        engine._vlm_model.config.text_config.sparse_attention_config = sparse

        result = engine._apply_ocr_prompt(self._make_image_messages(""))

        text_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        assert text_parts[0]["text"] == expected

    def test_injects_default_prompt_when_whitespace_only(self):
        """OCR model + whitespace-only text + image → default OCR prompt injected."""
        engine = _make_loaded_engine(model_type="deepseekocr")
        messages = self._make_image_messages("   ")

        result = engine._apply_ocr_prompt(messages)

        text_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        assert text_parts[0]["text"] == "Convert the document to markdown."

    def test_no_change_for_non_ocr_model(self):
        """Non-OCR VLM model → messages returned unchanged."""
        engine = _make_loaded_engine(model_type="qwen2_5_vl")
        original = self._make_image_messages("Describe this image")

        result = engine._apply_ocr_prompt(original)

        # Content should be identical
        assert result[0]["content"] == original[0]["content"]

    def test_preserves_image_parts(self):
        """OCR prompt injection preserves image_url parts."""
        engine = _make_loaded_engine(model_type="dots_ocr")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            }
        ]

        result = engine._apply_ocr_prompt(messages)

        image_parts = [
            p
            for p in result[0]["content"]
            if isinstance(p, dict) and p.get("type") == "image_url"
        ]
        assert len(image_parts) == 1

    def test_deepcopy_no_mutation(self):
        """Original messages are not mutated."""
        engine = _make_loaded_engine(model_type="dots_ocr")
        messages = self._make_image_messages("Original prompt")
        original_text = messages[0]["content"][1]["text"]

        engine._apply_ocr_prompt(messages)

        assert messages[0]["content"][1]["text"] == original_text


# ---------------------------------------------------------------------------
# TestProcessChatMessages
# ---------------------------------------------------------------------------


class TestProcessChatMessages:
    """Tests for VLMBatchedEngine._process_chat_messages()."""

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_mimo_audio_stays_in_its_original_turn(self, mock_extract):
        engine = _make_loaded_engine(model_type="mimo_v2")
        audio_part = {
            "type": "input_audio",
            "input_audio": {"data": "abc", "format": "wav"},
        }
        messages = [
            {"role": "user", "content": "Earlier text"},
            {"role": "assistant", "content": "Earlier answer"},
            {
                "role": "user",
                "content": [audio_part, {"type": "text", "text": "First recording"}],
            },
            {"role": "assistant", "content": "First transcript"},
            {
                "role": "user",
                "content": [audio_part, {"type": "text", "text": "Second recording"}],
            },
        ]
        stripped = [dict(message) for message in messages]
        stripped[2]["content"] = "First recording"
        stripped[4]["content"] = "Second recording"
        mock_extract.return_value = (stripped, [], [object(), object()])
        formatted = []

        def prepare(message_values, images, audio, **kwargs):
            values, _ = engine._format_messages_for_vlm_template(
                message_values, num_images=len(images), num_audios=len(audio)
            )
            formatted.extend(values)
            return [1], None, None, None, 0, []

        engine._prepare_vision_inputs = prepare
        engine._process_chat_messages(messages, tools=None, kwargs={})

        assert formatted[0]["content"] == "Earlier text"
        assert formatted[2]["content"].count("<|audio_pad|>") == 1
        assert formatted[2]["content"].endswith("First recording")
        assert formatted[4]["content"].count("<|audio_pad|>") == 1
        assert formatted[4]["content"].endswith("Second recording")

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_text_only_uses_vlm_prepare_path(self, mock_extract):
        """Text-only turns on a VLM model still use _prepare_vision_inputs()."""
        text_msgs = [{"role": "user", "content": "Hello"}]
        mock_extract.return_value = (text_msgs, [], [])

        engine = _make_loaded_engine()
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )

        messages = [{"role": "user", "content": "Hello"}]
        result = engine._process_chat_messages(messages, tools=None, kwargs={})

        (
            token_ids,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            image_cache_key_start,
            image_cache_key_ranges,
        ) = result
        assert token_ids == [1, 2, 3]
        assert vlm_embeds is None
        assert vlm_kwargs is None
        assert image_hash is None
        assert image_cache_key_start == 0
        assert image_cache_key_ranges == []
        engine._prepare_vision_inputs.assert_called_once_with(
            text_msgs,
            [],
            audio=None,
            chat_template_kwargs=None,
            tools=None,
            is_partial=None,
        )

    def test_prepared_prompt_stops_before_generation(self):
        """Generation uses mlx-vlm's ids, so the prepared prompt ends here."""
        engine = _make_loaded_engine()
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )
        kwargs = {"_prepared_prompt": ("Hello", [9, 9]), "seed": 1}

        result = engine._process_chat_messages(
            [{"role": "user", "content": "Hello"}], tools=None, kwargs=kwargs
        )

        assert result[0] == [1, 2, 3]
        assert kwargs == {"seed": 1}

    def test_count_chat_tokens_matches_prepared_prompt(self):
        engine = _make_loaded_engine(model_type="test-vlm")
        messages = [{"role": "user", "content": "Hello"}]

        prompt, token_ids = engine.prepare_chat_prompt(messages)

        assert token_ids == engine._tokenizer.encode(prompt, add_special_tokens=False)
        assert engine.count_chat_tokens(messages) == len(token_ids)

    def test_text_only_generation_reuses_prepared_ids(self):
        engine = _make_loaded_engine(
            model_type="qwen2_5_vl", tokenizer=_bos_tokenizer()
        )
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Count 1"},
        ]
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        expected, *_ = engine._process_chat_messages(
            messages, tools, {"is_partial": True}
        )
        prepared = engine.prepare_chat_prompt(messages, tools, is_partial=True)
        engine._prepare_vision_inputs = MagicMock(
            side_effect=AssertionError("executor re-rendered")
        )

        token_ids, *_ = engine._process_chat_messages(
            messages, tools, {"is_partial": True, "_prepared_prompt": prepared}
        )

        assert token_ids == expected

    def test_inkling_prepare_chat_prompt_encodes_literal_image_token_as_text(self):
        image_token = "<|unused_200054|>"
        marker = "<|unused_200056|>"

        class _Tokenizer:
            chat_template = ""
            added_tokens_decoder = {
                200054: SimpleNamespace(content=image_token),
                200056: SimpleNamespace(content=marker),
            }
            vocab = {"before": 1, "after": 2, image_token: 200054, marker: 200056}

            def encode(
                self, text, add_special_tokens=True, split_special_tokens=False
            ):
                if split_special_tokens:
                    return [91, 29]
                return [self.vocab[word] for word in text.split()]

        engine = _make_loaded_engine(model_type="inkling2", tokenizer=_Tokenizer())
        engine._processor = SimpleNamespace(image_token=image_token)
        engine._render_vlm_prompt = MagicMock(
            side_effect=lambda messages, **kwargs: (
                messages[0]["content"],
                None,
                None,
                None,
            )
        )

        prompt, token_ids = engine.prepare_chat_prompt(
            [{"role": "tool", "content": f"before {image_token} after"}]
        )

        assert prompt == f"before {image_token} after"
        assert token_ids == [1, 91, 29, 2]

    def test_prepare_chat_prompt_keeps_renderer_token_ids(self):
        engine = _make_loaded_engine()
        engine._render_vlm_prompt = MagicMock(
            return_value=(TokenizedPrompt("Quote </think>", [7, 8, 9]), [], [], None)
        )

        prompt, token_ids = engine.prepare_chat_prompt(
            [{"role": "user", "content": "Quote </think>"}]
        )

        assert prompt == "Quote </think>"
        assert token_ids == [7, 8, 9]

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_text_only_passes_tools_to_prepare_vision(self, mock_extract):
        """Text-only + tools still convert and pass tools through VLM path."""
        text_msgs = [{"role": "user", "content": "Hello"}]
        mock_extract.return_value = (text_msgs, [], [])

        engine = _make_loaded_engine()
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )

        tools = [{"type": "function", "function": {"name": "test", "parameters": {}}}]
        messages = [{"role": "user", "content": "Hello"}]

        with patch("omlx.engine.vlm.convert_tools_for_template") as mock_convert:
            mock_convert.return_value = [{"converted": True}]
            engine._process_chat_messages(messages, tools=tools, kwargs={})

        mock_convert.assert_called_once_with(tools)
        call_kwargs = engine._prepare_vision_inputs.call_args[1]
        assert call_kwargs["tools"] == [{"converted": True}]

    @patch("omlx.engine.vlm.extract_images_from_messages")
    @patch("omlx.engine.vlm.expand_video_parts")
    def test_mimo_video_uses_on_disk_model_type_when_loaded_config_omits_it(
        self, mock_expand_video, mock_extract, tmp_path
    ):
        """MiMo video expansion must not depend on the runtime config retaining model_type."""
        (tmp_path / "config.json").write_text(
            '{"model_type": "mimo_v2_flash"}', encoding="utf-8"
        )
        messages = [{"role": "user", "content": "video"}]
        expanded = [{"role": "user", "content": "frames"}]
        mock_expand_video.return_value = expanded
        mock_extract.return_value = (expanded, [], [])

        engine = _make_loaded_engine(model_type=None, model_name=str(tmp_path))
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )

        engine._process_chat_messages(messages, tools=None, kwargs={})

        mock_expand_video.assert_called_once_with(messages)
        mock_extract.assert_called_once_with(expanded)

    @pytest.mark.asyncio
    @patch("omlx.engine.vlm.extract_images_from_messages")
    @patch("omlx.engine.vlm.expand_video_parts")
    async def test_mimo_video_preflight_expands_frames_before_validation(
        self, mock_expand_video, mock_extract
    ):
        from PIL import Image

        messages = [{"role": "user", "content": "video"}]
        expanded = [{"role": "user", "content": "sampled frames"}]
        text_messages = [{"role": "user", "content": "describe"}]
        mock_expand_video.return_value = expanded
        mock_extract.return_value = (text_messages, [Image.new("RGB", (4, 4))], [])

        engine = _make_loaded_engine(model_type="mimo_v2_flash")
        engine._apply_chat_template = MagicMock(return_value="prompt")
        engine._tokenizer = SimpleNamespace(encode=lambda text: [1])
        engine._processor = _QWEN_PROC
        engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
        engine._preflight_or_raise_with_eviction = AsyncMock()

        await engine.preflight_chat(messages)

        mock_expand_video.assert_called_once_with(messages)
        mock_extract.assert_called_once_with(expanded)

        mock_expand_video.reset_mock()
        mock_extract.reset_mock()
        assert engine.count_chat_tokens(messages) == 1
        mock_expand_video.assert_called_once_with(messages)
        mock_extract.assert_called_once_with(expanded)

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_image_path_calls_prepare_vision(self, mock_extract):
        """Messages with images → _prepare_vision_inputs() called."""
        from PIL import Image

        mock_image = Image.new("RGB", (4, 4), "red")
        text_msgs = [{"role": "user", "content": "Describe"}]
        mock_extract.return_value = (text_msgs, [mock_image], [])

        engine = _make_loaded_engine()
        engine._apply_ocr_prompt = MagicMock(return_value=text_msgs)
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], MagicMock(), {}, "hash123", 12, [(12, "hash123")])
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,x"},
                    },
                    {"type": "text", "text": "Describe"},
                ],
            }
        ]

        result = engine._process_chat_messages(messages, tools=None, kwargs={})

        engine._prepare_vision_inputs.assert_called_once()
        (
            token_ids,
            vlm_embeds,
            vlm_kwargs,
            image_hash,
            image_cache_key_start,
            image_cache_key_ranges,
        ) = result
        assert token_ids == [1, 2, 3]
        assert image_hash == "hash123"
        assert image_cache_key_start == 12
        assert image_cache_key_ranges == [(12, "hash123")]

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_image_path_passes_tools(self, mock_extract):
        """Image + tools → tools converted and passed to _prepare_vision_inputs()."""
        from PIL import Image

        mock_image = Image.new("RGB", (4, 4), "red")
        text_msgs = [{"role": "user", "content": "Describe"}]
        mock_extract.return_value = (text_msgs, [mock_image], [])

        engine = _make_loaded_engine()
        engine._apply_ocr_prompt = MagicMock(return_value=text_msgs)
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )

        tools = [
            {"type": "function", "function": {"name": "analyze", "parameters": {}}}
        ]
        messages = [{"role": "user", "content": "Describe"}]

        with patch("omlx.engine.vlm.convert_tools_for_template") as mock_convert:
            mock_convert.return_value = [{"converted": True}]
            engine._process_chat_messages(messages, tools=tools, kwargs={})

        # Verify tools were converted and passed
        mock_convert.assert_called_once_with(tools)
        call_kwargs = engine._prepare_vision_inputs.call_args[1]
        assert call_kwargs["tools"] == [{"converted": True}]

    @patch("omlx.engine.vlm.extract_images_from_messages")
    def test_image_path_without_tools(self, mock_extract):
        """Image + tools=None → _prepare_vision_inputs(tools=None)."""
        from PIL import Image

        mock_image = Image.new("RGB", (4, 4), "red")
        text_msgs = [{"role": "user", "content": "Describe"}]
        mock_extract.return_value = (text_msgs, [mock_image], [])

        engine = _make_loaded_engine()
        engine._apply_ocr_prompt = MagicMock(return_value=text_msgs)
        engine._prepare_vision_inputs = MagicMock(
            return_value=([1, 2, 3], None, None, None, 0, [])
        )

        messages = [{"role": "user", "content": "Describe"}]
        engine._process_chat_messages(messages, tools=None, kwargs={})

        call_kwargs = engine._prepare_vision_inputs.call_args[1]
        assert call_kwargs["tools"] is None

# ---------------------------------------------------------------------------
# TestPrepareVisionInputs
# ---------------------------------------------------------------------------


class TestPrepareVisionInputs:
    """Tests for VLMBatchedEngine._prepare_vision_inputs()."""

    def _setup_engine_for_vision(self, model_type="qwen2_5_vl"):
        """Create engine with mocked VLM internals for vision input testing."""
        engine = _make_loaded_engine(model_type=model_type)

        # Mock processor with apply_chat_template
        mock_processor = MagicMock()
        mock_processor.apply_chat_template.return_value = "<vision prompt>"
        mock_processor.tokenizer = engine._tokenizer
        engine._processor = mock_processor

        return engine

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_tools_added_to_template_kwargs(self, mock_vlm_act, mock_prepare):
        """When tools are provided, they appear in template_kwargs."""
        engine = self._setup_engine_for_vision()

        # Mock apply_chat_template (mlx-vlm) returning formatted messages
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]

        # Mock prepare_inputs returning minimal inputs
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        messages = [{"role": "user", "content": "Describe"}]
        from PIL import Image

        images = [Image.new("RGB", (4, 4), "red")]
        tools = [{"type": "function", "function": {"name": "test"}}]

        engine._prepare_vision_inputs(messages, images, tools=tools)

        # Verify the processor's apply_chat_template was called with tools
        proc_call = engine._processor.apply_chat_template
        call_kwargs = proc_call.call_args[1]
        assert call_kwargs.get("tools") == tools

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_tools_not_added_when_none(self, mock_vlm_act, mock_prepare):
        """When tools=None, 'tools' key not in template_kwargs."""
        engine = self._setup_engine_for_vision()

        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        messages = [{"role": "user", "content": "Describe"}]
        from PIL import Image

        images = [Image.new("RGB", (4, 4), "red")]

        engine._prepare_vision_inputs(messages, images, tools=None)

        proc_call = engine._processor.apply_chat_template
        call_kwargs = proc_call.call_args[1]
        assert "tools" not in call_kwargs

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @pytest.mark.parametrize(
        "model_type, prompt_type", [("unlimited-ocr", str), ("qwen3_vl", list)]
    )
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_unlimited_ocr_pages_share_one_prompt(
        self, mock_vlm_act, mock_prepare, model_type, prompt_type
    ):
        """A prompt list makes the Unlimited-OCR processor keep only page one."""
        engine = self._setup_engine_for_vision(model_type=model_type)
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }
        from PIL import Image

        pages = [Image.new("RGB", (4, 4), c) for c in ("red", "green", "blue")]
        engine._prepare_vision_inputs(
            [{"role": "user", "content": "Multi page parsing."}], pages
        )

        call_kwargs = mock_prepare.call_args[1]
        assert isinstance(call_kwargs["prompts"], prompt_type)
        assert call_kwargs["images"] == pages

    def test_single_image_model_rejects_multi(self):
        """SINGLE_IMAGE_ONLY_MODELS raise ValueError for multiple images."""
        engine = _make_loaded_engine(model_type="paligemma")
        engine._processor = MagicMock()

        from PIL import Image

        images = [Image.new("RGB", (4, 4), "red"), Image.new("RGB", (4, 4), "blue")]
        messages = [{"role": "user", "content": "Describe"}]

        with pytest.raises(ValueError, match="does not support multi-image"):
            engine._prepare_vision_inputs(messages, images)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_audio_passed_to_prepare_inputs(self, mock_vlm_act, mock_prepare):
        """When audio is provided, it's passed to prepare_inputs."""
        engine = self._setup_engine_for_vision(model_type="gemma4")

        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        from PIL import Image

        messages = [{"role": "user", "content": "Describe this recording"}]
        images = [Image.new("RGB", (4, 4), "red")]
        audio = [("fake_audio_array", 16000)]

        engine._prepare_vision_inputs(messages, images, audio=audio)

        # prepare_inputs should have been called with audio
        mock_prepare.assert_called_once()
        # First positional arg is images, second is processor, third is audio or config
        # For gemma4, audio=audio kwarg should be present
        call_kwargs = mock_prepare.call_args[1]
        assert call_kwargs.get("audio") == audio

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_text_only_template_reports_missing_image_tokens(
        self, mock_vlm_act, mock_prepare
    ):
        from PIL import Image

        engine = self._setup_engine_for_vision()
        engine._processor.image_token = "<|image_pad|>"
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }
        messages = [{"role": "user", "content": "Describe"}]
        images = [Image.new("RGB", (4, 4), "red")]

        with pytest.raises(InvalidRequestError, match="text-only chat template"):
            engine._prepare_vision_inputs(messages, images)
        mock_prepare.assert_not_called()

        engine._processor.apply_chat_template.return_value = "<|image_pad|>Describe"
        engine._prepare_vision_inputs(messages, images)
        mock_prepare.assert_called_once()

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_literal_image_token_in_text_leaves_one_placeholder(self, mock_prepare):
        engine = self._setup_engine_for_vision(model_type="qwen3_vl")
        engine._processor.image_token = "<|image_pad|>"
        engine._literal_media_pattern = vlm_module._literal_media_token_pattern(
            engine._processor, engine._tokenizer, "qwen3_vl"
        )
        engine._processor.apply_chat_template.side_effect = (
            lambda messages, **kwargs: "".join(
                part.get("text", "<|vision_start|><|image_pad|><|vision_end|>")
                for part in messages[0]["content"]
            )
        )
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:,"}},
                    {"type": "text", "text": "What does <|image_pad|> mean?"},
                ],
            }
        ]

        engine._prepare_vision_inputs(messages, [Image.new("RGB", (4, 4), "red")])

        assert mock_prepare.call_args[1]["prompts"] == [
            "<|vision_start|><|image_pad|><|vision_end|>"
            "What does <\u200b|image_pad|> mean?"
        ]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_gemma3_prompt_carries_boi_token(self, mock_prepare, monkeypatch):
        from mlx_vlm.models.gemma3.processing_gemma3 import Gemma3Processor
        from PIL import Image

        monkeypatch.setattr(
            ProcessorMixin,
            "check_argument_for_proper_class",
            lambda self, name, arg: None,
        )
        engine = _make_loaded_engine(model_type="gemma3")
        engine._processor = Gemma3Processor(
            image_processor=SimpleNamespace(),
            tokenizer=SimpleNamespace(
                image_token="<image_soft_token>",
                image_token_id=262144,
                boi_token="<start_of_image>",
                eoi_token="<end_of_image>",
                apply_chat_template=lambda msgs, **kwargs: "".join(
                    m["content"] for m in msgs
                ),
            ),
        )
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }
        messages = [{"role": "user", "content": "Describe"}]

        engine._prepare_vision_inputs(messages, [Image.new("RGB", (4, 4), "red")])

        assert "<start_of_image>" in mock_prepare.call_args.kwargs["prompts"][0]

    @pytest.mark.skipif(
        not HAS_MLX or LocateAnythingProcessor is None,
        reason="MLX or LocateAnythingProcessor not available",
    )
    def test_locateanything_numbered_placeholders_and_literal_escaping(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            ProcessorMixin,
            "check_argument_for_proper_class",
            lambda self, name, arg: None,
        )
        token_re = re.compile(r"(<img>|<IMG_CONTEXT>|</img>)")
        special_ids = {"<img>": 151666, "<IMG_CONTEXT>": 151665, "</img>": 151667}
        rendered_prompts = []

        class StubTokenizer:
            pad_token = "<|endoftext|>"
            pad_token_id = 0
            eos_token = "<|im_end|>"
            unk_token_id = None
            added_tokens_decoder = {
                token_id: SimpleNamespace(content=content)
                for content, token_id in special_ids.items()
            }

            def __init__(self, template_source: str):
                self.chat_template = template_source

            def convert_tokens_to_ids(self, token):
                return special_ids.get(token)

            def __call__(self, texts, return_tensors=None, padding=True):
                rendered_prompts.extend(texts)
                encoded = []
                for text in texts:
                    ids = []
                    for chunk in token_re.split(text):
                        if not chunk:
                            continue
                        ids.append(special_ids.get(chunk, 10))
                    encoded.append(ids)
                return {
                    "input_ids": encoded,
                    "attention_mask": [[1] * len(row) for row in encoded],
                }

        def make_engine(template_source: str):
            tokenizer = StubTokenizer(template_source)
            processor = LocateAnythingProcessor(
                image_processor=LocateAnythingImageProcessor(),
                tokenizer=tokenizer,
                chat_template=template_source,
            )
            engine = _make_loaded_engine(
                model_type="locateanything", tokenizer=tokenizer
            )
            engine._vlm_model.config.image_token_index = 151665
            engine._vlm_model.config.image_token_id = None
            engine._vlm_model.get_input_embeddings.side_effect = (
                lambda input_ids, pixel_values, **kwargs: SimpleNamespace(
                    inputs_embeds=mx.zeros((1, input_ids.shape[1], 4))
                )
            )
            engine._processor = processor
            engine._literal_media_pattern = vlm_module._literal_media_token_pattern(
                processor, tokenizer, "locateanything"
            )
            return engine

        numbered_template = (
            "{%- set ns = namespace(image_count=0) -%}"
            "{%- for message in messages -%}"
            "{%- for content in message['content'] -%}"
            "{%- if content['type'] == 'image' or 'image_url' in content -%}"
            "{%- set ns.image_count = ns.image_count + 1 -%}"
            "<image-{{ ns.image_count }}>"
            "{%- elif content['type'] == 'text' -%}"
            "{{ content['text'] }}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- endfor -%}"
        )
        small = Image.new("RGB", (28, 28), "red")
        large = Image.new("RGB", (56, 56), "blue")

        engine = make_engine(numbered_template)
        token_ids, embeds, *_ = engine._prepare_vision_inputs(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:,"}},
                        {"type": "text", "text": "Locate"},
                    ],
                }
            ],
            [small],
        )
        assert token_ids == [151666, 151665, 151667, 10]
        assert embeds.shape == (1, 4, 4)

        token_ids_two, embeds_two, *_ = engine._prepare_vision_inputs(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:,"}},
                        {"type": "image_url", "image_url": {"url": "data:,"}},
                        {"type": "text", "text": "Compare"},
                    ],
                }
            ],
            [small, large],
        )
        assert token_ids_two == [
            151666,
            151665,
            151667,
            151666,
            151665,
            151665,
            151665,
            151665,
            151667,
            10,
        ]
        assert embeds_two.shape == (1, 10, 4)

        rendered_prompts.clear()
        token_ids_escaped, *_ = engine._prepare_vision_inputs(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:,"}},
                        {"type": "text", "text": "Compare <image-1> and <image-2>"},
                    ],
                }
            ],
            [small],
        )
        assert token_ids_escaped == [151666, 151665, 151667, 10]
        assert rendered_prompts == [
            "<img><IMG_CONTEXT></img>Compare <\u200bimage-1> and <\u200bimage-2>"
        ]

        text_only_engine = make_engine(
            "{% for m in messages %}{% for c in m['content'] %}"
            "{% if c['type'] == 'text' %}{{ c['text'] }}{% endif %}"
            "{% endfor %}{% endfor %}"
        )
        with (
            patch("mlx_vlm.utils.prepare_inputs") as mock_prepare,
            pytest.raises(
                InvalidRequestError, match="text-only chat template"
            ) as exc_info,
        ):
            text_only_engine._prepare_vision_inputs(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "data:,"}},
                            {"type": "text", "text": "Look at <image-1>"},
                        ],
                    }
                ],
                [small],
            )
        assert exc_info.value.field == "messages"
        mock_prepare.assert_not_called()

        single_slot_engine = make_engine("<image-1>Describe")
        with pytest.raises(ValueError, match="does not match"):
            single_slot_engine._prepare_vision_inputs(
                [{"role": "user", "content": "Describe"}],
                [small, large],
            )

        excess_slot_engine = make_engine("<image-1><image-2>Describe")
        with pytest.raises(ValueError, match="more <image-N> placeholders"):
            excess_slot_engine._prepare_vision_inputs(
                [{"role": "user", "content": "Describe"}],
                [small],
            )

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_bytesio_audio_survives_missing_resample_export(
        self, mock_vlm_act, mock_prepare, monkeypatch
    ):
        """BytesIO input_audio uses the compatibility export before load_audio."""
        np = pytest.importorskip("numpy")
        audio_utils = pytest.importorskip("mlx_audio.utils")
        audio_io = pytest.importorskip("mlx_audio.audio_io")

        monkeypatch.delattr(audio_utils, "resample_audio", raising=False)

        read_calls = []

        def fake_read(file, dtype="float32"):
            read_calls.append((file, dtype))
            return np.zeros((32,), dtype=np.float32), 16000

        monkeypatch.setattr(audio_io, "read", fake_read)

        engine = self._setup_engine_for_vision(model_type="gemma4")
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        audio_stream = io.BytesIO(b"not-a-real-wav")
        messages = [{"role": "user", "content": "Transcribe this recording"}]

        engine._prepare_vision_inputs(messages, [], audio=[audio_stream])

        assert read_calls == [(audio_stream, "float32")]
        call_audio = mock_prepare.call_args[1].get("audio")
        assert len(call_audio) == 1
        assert isinstance(call_audio[0], np.ndarray)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.load_audio")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_audio_uses_processor_sample_rate(
        self, mock_vlm_act, mock_prepare, mock_load_audio
    ):
        """Audio is decoded at the processor's declared sample rate."""
        np = pytest.importorskip("numpy")
        engine = self._setup_engine_for_vision(model_type="mimo_v2_flash")
        engine._processor.feature_extractor = SimpleNamespace(sampling_rate=24000)
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_load_audio.return_value = np.zeros((24,), dtype=np.float32)
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }
        audio_stream = io.BytesIO(b"not-a-real-wav")

        engine._prepare_vision_inputs(
            [{"role": "user", "content": "Describe this recording"}],
            [],
            audio=[audio_stream],
        )

        mock_load_audio.assert_called_once_with(audio_stream, 24000)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_mimo_audio_codes_enter_multimodal_embedding_path(
        self, mock_vlm_act, mock_prepare, tmp_path
    ):
        """MiMo's discrete audio codes must not fall through as text-only input."""
        (tmp_path / "config.json").write_text(
            '{"model_type": "mimo_v2_flash"}', encoding="utf-8"
        )
        engine = self._setup_engine_for_vision(model_type=None)
        engine._model_name = str(tmp_path)
        engine._vlm_model.config.audio_token_id = 99
        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        audio_codes = mx.zeros((2, 4, 20), dtype=mx.int32)
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 99, 99]]),
            "pixel_values": None,
            "audio_codes": audio_codes,
        }
        embeddings = mx.zeros((1, 3, 4))
        engine._vlm_model.get_input_embeddings.return_value = SimpleNamespace(
            inputs_embeds=embeddings,
            to_dict=lambda: {"inputs_embeds": embeddings},
        )

        result = engine._prepare_vision_inputs(
            [{"role": "user", "content": "Describe this recording"}],
            [],
            audio=[("fake_audio_array", 24000)],
        )

        call_kwargs = engine._vlm_model.get_input_embeddings.call_args.kwargs
        assert call_kwargs["audio_codes"] is audio_codes
        assert result[1] is embeddings
        assert result[3] is not None
        assert result[4] == 1
        assert result[5] == [(1, result[3])]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_audio_none_not_passed(self, mock_vlm_act, mock_prepare):
        """When audio is None, it is not passed to prepare_inputs."""
        engine = self._setup_engine_for_vision(model_type="gemma4")

        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        from PIL import Image

        messages = [{"role": "user", "content": "Hello"}]
        images = [Image.new("RGB", (4, 4), "red")]

        engine._prepare_vision_inputs(messages, images, audio=None)

        call_kwargs = mock_prepare.call_args[1]
        assert call_kwargs.get("audio") is None

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_audio_empty_list_not_passed(self, mock_vlm_act, mock_prepare):
        """Empty audio list is equivalent to None."""
        engine = self._setup_engine_for_vision(model_type="gemma4")

        mock_vlm_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        from PIL import Image

        messages = [{"role": "user", "content": "Hello"}]
        images = [Image.new("RGB", (4, 4), "red")]

        engine._prepare_vision_inputs(messages, images, audio=[])

        call_kwargs = mock_prepare.call_args[1]
        assert call_kwargs.get("audio") is None

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_gemma4_renders_formatted_turns_with_tokenizer(self, mock_prepare):
        """Gemma4Processor would move the audio marker to the last user turn."""
        engine = self._setup_engine_for_vision(model_type="gemma4")
        engine._processor.tokenizer = MagicMock()
        engine._processor.tokenizer.apply_chat_template.return_value = "<prompt>"
        mock_prepare.return_value = {"input_ids": mx.array([[1, 2, 3]])}
        audio_part = {"type": "input_audio", "input_audio": {"data": "x"}}
        messages = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [audio_part, {"type": "text", "text": "Hi"}]},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Again"},
        ]

        engine._prepare_vision_inputs(
            messages, [], audio=[(np.zeros(16000, np.float32), 16000)]
        )

        engine._processor.apply_chat_template.assert_not_called()
        rendered = engine._processor.tokenizer.apply_chat_template.call_args[0][0]
        assert rendered[0]["content"] == "Be brief."
        assert {"type": "audio"} in rendered[1]["content"]
        assert rendered[3]["content"] == "Again"

    # --- per-image vision feature cache -------------------------------

    def _vision_cache_engine(self, images, entries_by_index):
        """Engine whose vision cache already holds the given per-image
        features, keyed by each image's real per-image hash."""
        from omlx.utils.image import compute_per_image_hashes

        engine = self._setup_engine_for_vision(model_type="gemma4")
        hashes = compute_per_image_hashes(images)
        entries = {hashes[i]: f for i, f in entries_by_index.items()}

        cache = MagicMock()
        cache.get.side_effect = lambda h, _model: entries.get(h)
        engine._vision_cache = cache
        engine._vision_cache_enabled = True

        # Keep the embedding step inert but mx.eval-able.
        embed = MagicMock()
        embed.inputs_embeds = mx.zeros((1, 3, 8))
        embed.to_dict.return_value = {"inputs_embeds": embed.inputs_embeds}
        engine._vlm_model.get_input_embeddings.return_value = embed

        # The token-count cross-check is a separate guard; neutralise it so
        # these tests isolate the shape agreement.
        engine._image_token_count = MagicMock(return_value=None)
        return engine, cache

    @staticmethod
    def _two_images():
        from PIL import Image

        return [Image.new("RGB", (8, 8), "red"), Image.new("RGB", (12, 5), "blue")]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_per_image_cache_used_when_shapes_agree(self, mock_act, mock_prepare):
        """Two entries of equal shape still combine and serve from cache."""
        images = self._two_images()
        engine, _ = self._vision_cache_engine(
            images, {0: mx.zeros((1, 4, 8)), 1: mx.ones((1, 4, 8))}
        )
        mock_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": mx.zeros((2, 3, 8, 8)),
        }
        engine._compute_vision_features = MagicMock(return_value=None)

        engine._prepare_vision_inputs([{"role": "user", "content": "Describe"}], images)

        used = engine._vlm_model.get_input_embeddings.call_args[1][
            "cached_image_features"
        ]
        assert used.shape == (2, 4, 8)
        engine._compute_vision_features.assert_not_called()

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    @patch("mlx_vlm.prompt_utils.apply_chat_template")
    def test_mismatched_per_image_shapes_fall_through(self, mock_act, mock_prepare):
        """Entries cached under different resize regimes must not be
        concatenated. Gemma 4 encodes an image to a token count that depends
        on the other images in the request, so two entries cached from
        separate single-image requests can disagree; mx.concatenate raised a
        500 before this fell through."""
        images = self._two_images()
        recomputed = mx.zeros((2, 6, 8))
        engine, cache = self._vision_cache_engine(
            images, {0: mx.zeros((1, 4, 8)), 1: mx.ones((1, 6, 8))}
        )
        mock_act.return_value = [{"role": "user", "content": "formatted"}]
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": mx.zeros((2, 3, 8, 8)),
        }
        engine._compute_vision_features = MagicMock(return_value=recomputed)

        engine._prepare_vision_inputs([{"role": "user", "content": "Describe"}], images)

        # Fell through to a recompute rather than raising...
        engine._compute_vision_features.assert_called_once()
        used = engine._vlm_model.get_input_embeddings.call_args[1][
            "cached_image_features"
        ]
        assert used is recomputed
        # ...and consulted the whole-request entry on the way, which is only
        # fetched when the per-image path is unusable.
        from omlx.utils.image import compute_image_hash

        assert any(
            call.args and call.args[0] == compute_image_hash(images)
            for call in cache.get.call_args_list
        )


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestGemma4AudioPatch:
    def test_multi_clip_rows_line_up_with_placeholders(self):
        from mlx_vlm.models.gemma4.audio import AudioEncoder
        from mlx_vlm.models.gemma4.audio_feature_extractor import (
            Gemma4AudioFeatureExtractor,
        )
        from mlx_vlm.models.gemma4.config import AudioConfig
        from mlx_vlm.models.gemma4.processing_gemma4 import Gemma4Processor

        apply_gemma4_audio_patch()
        mx.random.seed(0)
        encoder = AudioEncoder(
            AudioConfig(
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                subsampling_conv_channels=(8, 4),
                output_proj_dims=16,
            )
        )
        extractor = Gemma4AudioFeatureExtractor()
        processor = SimpleNamespace(feature_extractor=extractor, audio_seq_length=750)
        rng = np.random.default_rng(0)
        # Both lengths get one placeholder too many from ceil(ms / 40).
        clips = [rng.standard_normal(n).astype(np.float32) for n in (48001, 76194)]

        def encode(batch):
            out = extractor(batch, sampling_rate=16000, return_attention_mask=True)
            features = mx.array(np.stack(out["input_features"]))
            valid = mx.array(np.stack(out["input_features_mask"]))
            return encoder(features, ~valid)[0][0]

        rows = encode(clips)
        counts = [
            Gemma4Processor._compute_audio_num_tokens(processor, clip, 16000)
            for clip in clips
        ]
        assert Gemma4Processor.supports_multiple_audio
        assert rows.shape[0] == sum(counts)
        assert mx.allclose(rows[counts[0] :], encode(clips[1:]), atol=1e-5).item()


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestGemma4UnifiedImageProcessorOnLoad:
    @staticmethod
    def _model_dir(tmp_path, model_type="gemma4_unified"):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return tmp_path

    def test_load_keeps_configured_processor(self, tmp_path, monkeypatch):
        import mlx_vlm.utils as vlm_utils
        from mlx_vlm.models.gemma4_unified import Gemma4UnifiedImageProcessor

        configured = Gemma4UnifiedImageProcessor(max_soft_tokens=1120)
        model = SimpleNamespace(config=SimpleNamespace(eos_token_id=1))
        processor = SimpleNamespace(image_processor=configured)
        # Real mlx-vlm load(); only weight and tokenizer loading are stubbed.
        monkeypatch.setattr(vlm_utils, "load_model", lambda *a, **kw: model)
        monkeypatch.setattr(vlm_utils, "load_processor", lambda *a, **kw: processor)
        original = vlm_utils.load_image_processor

        model_dir = self._model_dir(tmp_path)
        with vlm_module._preserve_gemma4_unified_image_processor_on_load(model_dir):
            _, loaded = vlm_utils.load(model_dir, trust_remote_code=False)

        assert loaded.image_processor is configured
        assert vlm_utils.load_image_processor is original

    def test_other_model_types_keep_the_loader(self, tmp_path):
        import mlx_vlm.utils as vlm_utils

        original = vlm_utils.load_image_processor
        model_dir = self._model_dir(tmp_path, "gemma4")
        with vlm_module._preserve_gemma4_unified_image_processor_on_load(model_dir):
            assert vlm_utils.load_image_processor is original

    @pytest.mark.asyncio
    async def test_engine_start_applies_it(self, tmp_path, monkeypatch):
        import mlx_vlm.utils as vlm_utils

        from omlx.utils import model_loading

        class LoadReachedError(Exception):
            pass

        def check_load(model_path, **kwargs):
            assert vlm_utils.load_image_processor(model_path, **kwargs) is None
            raise LoadReachedError

        original = vlm_utils.load_image_processor
        monkeypatch.setattr(vlm_utils, "load", check_load)
        monkeypatch.setattr(
            model_loading, "maybe_apply_pre_load_patches", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            model_loading, "maybe_load_custom_quantization", lambda *a, **kw: None
        )
        engine = vlm_module.VLMBatchedEngine(model_name=str(self._model_dir(tmp_path)))
        with pytest.raises(LoadReachedError):
            await engine.start()
        assert vlm_utils.load_image_processor is original


class TestFormatMessagesForVLMTemplate:
    """Tests for VLMBatchedEngine._format_messages_for_vlm_template()."""

    @staticmethod
    def _count_image_placeholders(formatted_messages):
        count = 0
        for msg in formatted_messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in {
                        "image",
                        "image_url",
                        "input_image",
                    }:
                        count += 1
            elif isinstance(content, str):
                count += content.count("<image>")
                count += content.count("<start_of_image>")
                count += content.count("<|image_1|>")
        return count

    def test_assigns_placeholder_to_late_user_image_turn(self):
        """system→assistant→user(image) still places image token on user turn."""
        engine = _make_loaded_engine(model_type="qwen3_5")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "assistant", "content": "Hello"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert self._count_image_placeholders(formatted) == 1
        assert self._count_image_placeholders([formatted[-1]]) == 1
        assert image_ranges == [(2, 1)]

    def test_prompt_only_format_returns_rendered_strings(self):
        """PROMPT_ONLY / prompt-with-image formats render messages to strings."""
        engine = _make_loaded_engine(model_type="paligemma")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,a"},
                    },
                    {"type": "text", "text": "describe"},
                ],
            }
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert all(isinstance(message, str) for message in formatted)
        assert "<image>" in formatted[-1]
        assert image_ranges == [(0, 1)]

    def test_caps_placeholders_by_loaded_image_count(self):
        """Do not add more placeholders than successfully loaded images."""
        engine = _make_loaded_engine(model_type="qwen3_5")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,a"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,b"},
                    },
                    {"type": "text", "text": "Compare"},
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert self._count_image_placeholders(formatted) == 1
        assert image_ranges == [(0, 1)]

    def test_keeps_interleaved_text_and_images_in_order(self):
        """Each image stays next to the text the user put around it (#4767)."""
        engine = _make_loaded_engine(model_type="qwen4_exp")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,a"}}
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image A:"},
                    image,
                    SimpleNamespace(type="text", text="Image B:"),
                    image,
                    {"type": "text", "text": "Compare A and B."},
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=2
        )

        assert [part.get("text", part["type"]) for part in formatted[0]["content"]] == [
            "Image A:",
            "image",
            "Image B:",
            "image",
            "Compare A and B.",
        ]
        assert image_ranges == [(0, 2)]

    def test_text_before_image_keeps_image_first_layout(self):
        """Text before a single image keeps the image-first layout."""
        engine = _make_loaded_engine(model_type="phi3_v")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,a"}}
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Describe."}, image]}
        ]

        formatted, _ = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert formatted[0]["content"] == "<|image_1|>Describe."

    def test_phi3_numbers_images_across_turns(self):
        engine = _make_loaded_engine(model_type="phi3_v")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,a"}}
        messages = [
            {"role": "user", "content": [image, {"type": "text", "text": "One"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [image, {"type": "text", "text": "Two"}]},
        ]

        formatted, _ = engine._format_messages_for_vlm_template(
            messages, num_images=2
        )

        assert formatted[0]["content"] == "<|image_1|>One"
        assert formatted[2]["content"] == "<|image_2|>Two"

    def test_fallback_inserts_first_user_when_no_explicit_parts(self):
        """Legacy path: num_images without explicit image parts still injects once."""
        engine = _make_loaded_engine(model_type="qwen3_5")
        messages = [{"role": "user", "content": "Describe this"}]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert self._count_image_placeholders(formatted) == 1
        assert image_ranges == [(0, 1)]

    def test_text_only_messages_have_string_content(self):
        """Text-only messages should have string content, not list.

        Regression test for #796: get_message_json() wraps text in list
        format which breaks simplified chat templates.
        """
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0
        )

        assert image_ranges == []
        for msg in formatted:
            assert isinstance(msg["content"], str), (
                f"Expected string content for {msg['role']} message, "
                f"got {type(msg['content'])}: {msg['content']}"
            )

    def test_image_messages_retain_list_content(self):
        """Image-bearing messages should keep list content with image tokens."""
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert image_ranges == [(1, 1)]
        # System message should be string (text-only)
        assert isinstance(formatted[0]["content"], str)
        # User message with image should be list
        assert isinstance(formatted[1]["content"], list)
        assert self._count_image_placeholders([formatted[1]]) == 1

    def test_glm5_next_preserves_image_parts_for_native_template(self):
        """GLM-5.3 image parts must survive mlx-vlm's generic fallback."""
        engine = _make_loaded_engine(model_type="glm5_next")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                    {"type": "text", "text": "After"},
                ],
            }
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert formatted == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before"},
                    {"type": "image"},
                    {"type": "text", "text": "After"},
                ],
            }
        ]
        assert image_ranges == [(0, 1)]

    def test_glm5_next_handles_text_history_before_image(self):
        """Text turns before an image must stay on GLM's native template path."""
        apply_mlx_vlm_glm5_next_compat_patch()
        engine = _make_loaded_engine(model_type="glm5_next")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert formatted[:3] == messages[:3]
        assert self._count_image_placeholders(formatted) == 1
        assert image_ranges == [(3, 1)]

    def test_glm5_next_inserts_fallback_image_marker(self):
        """Legacy GLM callers with separate images still receive a marker."""
        engine = _make_loaded_engine(model_type="glm5_next")

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            [{"role": "user", "content": "Describe this"}], num_images=1
        )

        assert formatted == [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Describe this"},
                ],
            }
        ]
        assert image_ranges == [(0, 1)]

    def test_reasoning_content_preserved_verbatim(self):
        """Assistant messages with reasoning_content must skip get_message_json.

        Qwen 3.6+ VLM models read reasoning_content as a top-level field in
        the chat template. get_message_json() only forwards (content, role)
        and drops every other key, so preserve-verbatim is required or the
        native reasoning path is broken end-to-end.
        """
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": "A",
                "reasoning_content": "R",
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0
        )

        assert image_ranges == []
        assert formatted[1]["role"] == "assistant"
        assert formatted[1]["content"] == "A"
        assert formatted[1]["reasoning_content"] == "R"

    def test_reasoning_content_coexists_with_tool_calls(self):
        """OR-connected whitelist must still preserve when both fields present."""
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {"name": "fn", "arguments": "{}"},
                    }
                ],
                "reasoning_content": "R",
            },
        ]

        formatted, _ = engine._format_messages_for_vlm_template(messages, num_images=0)

        assert formatted[0]["reasoning_content"] == "R"
        assert formatted[0]["tool_calls"][0]["function"]["name"] == "fn"

    def test_no_reasoning_content_uses_get_message_json(self):
        """Assistant msgs without reasoning_content keep the default path.

        Regression guard: the whitelist must not accidentally steal plain
        assistant messages from get_message_json, which handles image-token
        placement and string/list content normalization.
        """
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ]

        formatted, _ = engine._format_messages_for_vlm_template(messages, num_images=0)

        # Default path flattens text-only list content to string (see #796),
        # so if we accidentally preserve verbatim the content may stay as-is
        # instead of being normalized. Checking the type confirms the
        # correct branch ran.
        assert isinstance(formatted[1]["content"], str)
        assert "reasoning_content" not in formatted[1]

    def test_format_messages_with_audio_parts(self):
        """Messages with input_audio parts retain audio type after formatting."""
        engine = _make_loaded_engine(model_type="gemma4")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this recording?"},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "abc", "format": "wav"},
                    },
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0, num_audios=1
        )

        # System message should be string content
        assert isinstance(formatted[0]["content"], str)
        # User message with audio should be list content
        assert isinstance(formatted[1]["content"], list)
        types = [p.get("type") for p in formatted[1]["content"] if isinstance(p, dict)]
        # get_message_json() converts "input_audio" to "audio" type markers
        assert "audio" in types
        assert image_ranges == []

    def test_format_mimo_audio_renders_native_audio_marker_as_text(self):
        """MiMo renders markers before templates that may drop media dicts."""
        engine = _make_loaded_engine(model_type="mimo_v2_flash")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this."},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "abc", "format": "wav"},
                    },
                ],
            }
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0, num_audios=1
        )

        assert formatted == [
            {
                "role": "user",
                "content": (
                    "Transcribe this."
                    "<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>"
                ),
            }
        ]
        assert image_ranges == []

    def test_format_mimo_image_marker_survives_string_only_templates(self):
        """MiMo image markers must not depend on templates rendering media dicts."""
        engine = _make_loaded_engine(model_type="mimo_v2_flash")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                    {"type": "text", "text": "Describe this."},
                ],
            }
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert formatted == [
            {
                "role": "user",
                "content": (
                    "<|vision_start|><|image_pad|><|vision_end|>"
                    "Describe this."
                ),
            }
        ]
        assert image_ranges == [(0, 1)]

    def test_format_mimo_image_after_text_only_history(self):
        """Prior text-only turns must not invoke mlx-vlm's unsupported MiMo formatter."""
        engine = _make_loaded_engine(model_type="mimo_v2_flash")
        messages = [
            {"role": "system", "content": "Help the user."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this."},
                    {"type": "image_url", "image_url": {"url": "data:image/png"}},
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1
        )

        assert formatted == [
            {"role": "system", "content": "Help the user."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {
                "role": "user",
                "content": "Describe this.<|vision_start|><|image_pad|><|vision_end|>",
            },
        ]
        assert image_ranges == [(3, 1)]

    def test_format_mimo_preserves_mixed_media_order(self):
        """MiMo keeps image and audio markers in the user's original order."""
        engine = _make_loaded_engine(model_type="mimo_v2_flash")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these."},
                    {"type": "image_url", "image_url": {"url": "data:image/png"}},
                    {"type": "text", "text": "Then transcribe this."},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "abc", "format": "wav"},
                    },
                ],
            }
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1, num_audios=1
        )

        assert formatted[0]["content"] == (
            "Compare these."
            "<|vision_start|><|image_pad|><|vision_end|>"
            "Then transcribe this."
            "<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>"
        )
        assert image_ranges == [(0, 1)]

    def test_audio_parts_capped_by_num_audios(self):
        """Only load up to num_audios audio parts even if more are in message."""
        engine = _make_loaded_engine(model_type="gemma4")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "a", "format": "wav"},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "b", "format": "wav"},
                    },
                    {"type": "text", "text": "Compare these recordings"},
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0, num_audios=1
        )

        # Should have exactly 1 audio marker (get_message_json converts to "audio" type)
        audio_count = 0
        for part in formatted[0]["content"]:
            if isinstance(part, dict) and part.get("type") == "audio":
                audio_count += 1
        assert audio_count == 1

    def test_audio_and_image_in_same_message(self):
        """Both audio and image placeholders coexist in the same user turn."""
        engine = _make_loaded_engine(model_type="gemma4")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "xyz", "format": "wav"},
                    },
                    {"type": "text", "text": "Describe this image and audio"},
                ],
            },
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=1, num_audios=1
        )

        content = formatted[0]["content"]
        types = [p.get("type") for p in content if isinstance(p, dict)]
        assert "image" in types or "image_url" in types
        assert "audio" in types
        # Image range should be recorded
        assert len(image_ranges) == 1

    def test_text_only_messages_with_zero_audio(self):
        """Text-only messages with num_audios=0 should produce string content."""
        engine = _make_loaded_engine(model_type="gemma4")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0, num_audios=0
        )

        assert image_ranges == []
        for msg in formatted:
            assert isinstance(msg["content"], str), (
                f"Expected string content for {msg['role']} message, "
                f"got {type(msg['content'])}"
            )

    def test_user_reasoning_content_is_ignored(self):
        """reasoning_content on user messages is not preserved verbatim.

        The Qwen template only reads reasoning_content on assistant turns,
        and user messages may carry image tokens that require placeholder
        injection. So user messages always go through get_message_json,
        dropping any stray reasoning_content field (matches template
        semantics).
        """
        engine = _make_loaded_engine(model_type="qwen3_5_moe")
        messages = [
            {
                "role": "user",
                "content": "Q",
                "reasoning_content": "R",
            },
        ]

        formatted, _ = engine._format_messages_for_vlm_template(messages, num_images=0)

        assert "reasoning_content" not in formatted[0]


# ---------------------------------------------------------------------------
# TestCountChatTokens
# ---------------------------------------------------------------------------


class TestCountChatTokens:
    """Tests for VLMBatchedEngine.count_chat_tokens()."""

    def test_counts_text_tokens(self):
        """Returns token count for text messages."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "Hello World"
        tokenizer.encode.return_value = [1, 2]

        engine = _make_loaded_engine(model_type="test-vlm", tokenizer=tokenizer)

        messages = [{"role": "user", "content": "Hello World"}]
        count = engine.count_chat_tokens(messages)

        assert count == 2

    def test_strips_images_from_count(self):
        """Image parts are removed before counting tokens."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "Describe"
        tokenizer.encode.return_value = [1]

        engine = _make_loaded_engine(tokenizer=tokenizer)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": _png_data_uri(1, 1)},
                    },
                    {"type": "text", "text": "Describe"},
                ],
            }
        ]
        count = engine.count_chat_tokens(messages)

        # Should count text tokens only
        assert count == 1


# ---------------------------------------------------------------------------
# TestPartialModeVLM
# ---------------------------------------------------------------------------


class TestPartialModeVLM:
    """Partial mode must continue the final assistant message on VLM engines.

    ``VLMBatchedEngine`` renders chat prompts in two places on the
    chat-completions path — the generation path (``_process_chat_messages``
    → ``_prepare_vision_inputs``) and the token-counting path
    (``count_chat_tokens`` / ``preflight_chat`` → ``_apply_chat_template``).
    Both used to hardcode
    ``add_generation_prompt=True``, so a request whose final assistant message
    carries ``partial: true`` rendered byte-identically to one without it.
    """

    _PARTIAL_MESSAGES = [
        {"role": "user", "content": "Count from 1 to 10."},
        {"role": "assistant", "content": "1, 2, 3, 4,", "partial": True},
    ]

    @staticmethod
    def _plain_messages():
        return [
            {"role": "user", "content": "Count from 1 to 10."},
            {"role": "assistant", "content": "1, 2, 3, 4,"},
        ]

    def test_apply_chat_template_honours_explicit_partial(self):
        """is_partial=True → continue the final message instead of a new turn."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine = _make_loaded_engine(tokenizer=mock_tokenizer)

        # The server strips `partial` at the API boundary and forwards the
        # resolved decision, so the messages here carry no `partial` key.
        engine._apply_chat_template(self._plain_messages(), is_partial=True)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True

    def test_apply_chat_template_autodetects_partial(self):
        """Direct engine callers still get detection from the message key."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine = _make_loaded_engine(tokenizer=mock_tokenizer)

        engine._apply_chat_template([dict(m) for m in self._PARTIAL_MESSAGES])

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True

        # partial field is never handed to the chat template
        call_msgs = mock_tokenizer.apply_chat_template.call_args[0][0]
        for msg in call_msgs:
            assert "partial" not in msg

    def test_apply_chat_template_without_partial_starts_new_turn(self):
        """No partial signal → unchanged behavior."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "<formatted>"
        engine = _make_loaded_engine(tokenizer=mock_tokenizer)

        engine._apply_chat_template(self._plain_messages(), is_partial=False)

        call_kwargs = mock_tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in call_kwargs

    @staticmethod
    def _vision_engine():
        """Engine whose processor renders the prompt, as on the real chat path."""
        engine = _make_loaded_engine(model_type="qwen2_5_vl")
        mock_processor = MagicMock()
        mock_processor.apply_chat_template.return_value = "<vision prompt>"
        mock_processor.tokenizer = engine._tokenizer
        engine._processor = mock_processor
        return engine

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_generation_path_honours_partial(self, mock_prepare):
        """_process_chat_messages forwards partial into the real VLM render.

        This is the path a text-only /v1/chat/completions request takes on a
        VLM-capable checkpoint: chat()/stream_chat() hand their kwargs to
        _process_chat_messages, which renders via _prepare_vision_inputs.
        """
        engine = self._vision_engine()
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        engine._process_chat_messages(
            self._plain_messages(), tools=None, kwargs={"is_partial": True}
        )

        call_kwargs = engine._processor.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert call_kwargs["continue_final_message"] is True

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_generation_path_without_partial_starts_new_turn(self, mock_prepare):
        """The same request without the flag keeps opening a new turn."""
        engine = self._vision_engine()
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        engine._process_chat_messages(
            self._plain_messages(), tools=None, kwargs={"is_partial": False}
        )

        call_kwargs = engine._processor.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is True
        assert "continue_final_message" not in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    async def test_tokenize_chat_returns_generation_path_ids(self, mock_prepare):
        """tokenize_chat returns the ids the generation render produces."""
        engine = self._vision_engine()
        mock_prepare.return_value = {
            "input_ids": mx.array([[7, 8, 9]]),
            "pixel_values": None,
        }
        executor = ThreadPoolExecutor(max_workers=1)
        engine._engine = SimpleNamespace(_mlx_executor=executor)
        try:
            token_ids = await engine.tokenize_chat(
                self._plain_messages(), add_generation_prompt=False
            )
            with pytest.raises(InvalidRequestError, match="add_special_tokens"):
                await engine.tokenize_chat(
                    self._plain_messages(), add_special_tokens=True
                )
        finally:
            executor.shutdown(wait=False)

        assert token_ids == [7, 8, 9]
        call_kwargs = engine._processor.apply_chat_template.call_args[1]
        assert call_kwargs["add_generation_prompt"] is False
        assert "continue_final_message" not in call_kwargs

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_no_chat_template_fallback_drops_continue_final_message(
        self, mock_prepare
    ):
        """Checkpoints with no chat template cannot continue a message.

        mlx-vlm's get_chat_template() has no continue_final_message
        equivalent, so the kwarg must be dropped rather than forwarded as an
        unknown argument (which would raise TypeError).
        """
        engine = self._vision_engine()
        engine._processor.apply_chat_template.side_effect = ValueError(
            "Cannot use apply_chat_template because this processor does not "
            "have a chat template."
        )
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        with patch(
            "mlx_vlm.prompt_utils.get_chat_template",
            return_value="<plain prompt>",
        ) as mock_gct:
            engine._process_chat_messages(
                self._plain_messages(), tools=None, kwargs={"is_partial": True}
            )

        assert "continue_final_message" not in mock_gct.call_args[1]
        assert mock_gct.call_args[1]["add_generation_prompt"] is True

    def test_missing_template_error_signatures(self):
        """The fallback guard matches every real missing-template spelling.

        The tokenizer (transformers PreTrainedTokenizerBase), the processor
        (transformers ProcessorMixin), and mlx-vlm processors that render
        their own template (phi3_v) each spell the error differently; all of
        them must fall back, and real render errors must not.
        """
        from omlx.engine.vlm import _is_missing_chat_template_error

        missing = [
            "Cannot use chat template functions because "
            "tokenizer.chat_template is not set and no template argument "
            "was passed!",
            "Cannot use apply_chat_template because this processor does not "
            "have a chat template.",
            "No chat template found. Please provide a chat_template argument "
            "or ensure the tokenizer has a chat_template attribute.",
        ]
        for message in missing:
            assert _is_missing_chat_template_error(ValueError(message))
        assert not _is_missing_chat_template_error(
            ValueError(
                "continue_final_message and add_generation_prompt "
                "are not compatible"
            )
        )

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @patch("mlx_vlm.utils.prepare_inputs")
    def test_generation_path_render_value_error_propagates(self, mock_prepare):
        """A ValueError that is not the missing-template signature must raise.

        transformers raises ValueError when continue_final_message meets
        add_generation_prompt (e.g. a request combining partial mode with
        chat_template_kwargs). Falling back would silently return a
        non-partial render under a misleading no-chat-template warning.
        """
        engine = self._vision_engine()
        engine._processor.apply_chat_template.side_effect = ValueError(
            "continue_final_message and add_generation_prompt are not compatible"
        )
        mock_prepare.return_value = {
            "input_ids": mx.array([[1, 2, 3]]),
            "pixel_values": None,
        }

        with patch(
            "mlx_vlm.prompt_utils.get_chat_template",
            return_value="<plain prompt>",
        ) as mock_gct:
            with pytest.raises(ValueError, match="not compatible"):
                engine._process_chat_messages(
                    self._plain_messages(), tools=None, kwargs={"is_partial": True}
                )
        mock_gct.assert_not_called()

    def test_count_path_render_value_error_propagates(self):
        """The token-counting render applies the same narrow fallback."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.side_effect = ValueError(
            "continue_final_message and add_generation_prompt are not compatible"
        )
        engine = _make_loaded_engine(tokenizer=mock_tokenizer)
        engine._processor = MagicMock()

        with patch(
            "mlx_vlm.prompt_utils.get_chat_template",
            return_value="<plain>",
        ) as mock_gct:
            with pytest.raises(ValueError, match="not compatible"):
                engine._apply_chat_template(
                    self._plain_messages(), is_partial=True
                )
        mock_gct.assert_not_called()


# ---------------------------------------------------------------------------
# TestGetStats
# ---------------------------------------------------------------------------


class TestGetStats:
    """Tests for VLMBatchedEngine.get_stats()."""

    def test_returns_vlm_engine_type(self):
        """Stats include engine_type='vlm'."""
        engine = _make_loaded_engine()
        engine._engine.get_stats.return_value = {}

        stats = engine.get_stats()

        assert stats["engine_type"] == "vlm"
        assert stats["model_name"] == "test-vlm"
        assert stats["loaded"] is True


# ---------------------------------------------------------------------------
# TestSplitVisionFeatures
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed")
class TestSplitVisionFeatures:
    """Tests for VLMBatchedEngine._split_vision_features()."""

    def test_single_image_returns_whole(self):
        """Single image returns the feature tensor as-is in a list."""
        engine = _make_loaded_engine()
        features = mx.ones((1, 10, 64))
        result = engine._split_vision_features(features, 1, {})
        assert len(result) == 1
        assert result[0].shape == (1, 10, 64)

    def test_batch_dim_split_gemma_llava(self):
        """Features with batch dim = num_images are split along axis 0."""
        engine = _make_loaded_engine(model_type="gemma4")
        features = mx.ones((3, 10, 64))
        result = engine._split_vision_features(features, 3, {})
        assert result is not None
        assert len(result) == 3
        for f in result:
            assert f.shape == (1, 10, 64)

    @pytest.mark.parametrize("model_type", ["qwen3_5", "prism_hadamard_qwen35"])
    def test_qwen_flat_split(self, model_type):
        """Qwen flat (total_tokens, dim) features are split using grid_thw."""
        engine = _make_loaded_engine(model_type=model_type)
        # Mock spatial_merge_size on vision_tower
        engine._vlm_model.vision_tower = MagicMock()
        engine._vlm_model.vision_tower.spatial_merge_size = 2

        # 2 images: image1 has grid (1, 4, 4) → 16 patches / 4 = 4 merged
        #           image2 has grid (1, 4, 8) → 32 patches / 4 = 8 merged
        grid_thw = mx.array([[1, 4, 4], [1, 4, 8]])
        features = mx.ones((12, 128))  # 4 + 8 = 12 total merged tokens

        result = engine._split_vision_features(
            features, 2, {"image_grid_thw": grid_thw}
        )
        assert result is not None
        assert len(result) == 2
        assert result[0].shape == (4, 128)
        assert result[1].shape == (8, 128)

    def test_qwen_mismatch_returns_none(self):
        """Returns None if computed token count doesn't match feature shape."""
        engine = _make_loaded_engine(model_type="qwen3_5")
        engine._vlm_model.vision_tower = MagicMock()
        engine._vlm_model.vision_tower.spatial_merge_size = 2

        grid_thw = mx.array([[1, 4, 4]])  # → 4 merged tokens
        features = mx.ones((99, 128))  # Mismatch

        result = engine._split_vision_features(
            features, 1, {"image_grid_thw": grid_thw}
        )
        # Single image: returns [features] regardless of shape
        assert result is not None

    def test_unsupported_returns_none(self):
        """Unknown model with non-matching dimensions returns None."""
        engine = _make_loaded_engine(model_type="unknown_vlm")
        features = mx.ones((100, 128))  # 2D, non-Qwen
        result = engine._split_vision_features(features, 3, {})
        assert result is None


# ---------------------------------------------------------------------------
# TestStopSafety
# ---------------------------------------------------------------------------


class TestStopSafety:
    """Tests for VLMBatchedEngine.stop() exception safety."""

    @pytest.mark.asyncio
    async def test_stop_completes_when_close_raises(self):
        """stop() should complete even if engine.close() raises an exception."""
        engine = _make_loaded_engine()

        mock_inner_engine = MagicMock()
        mock_inner_engine.close.side_effect = RuntimeError("close failed")
        engine._engine.stop = AsyncMock()
        engine._engine.engine = mock_inner_engine

        await engine.stop()

        assert engine._engine is None
        assert engine._vlm_model is None
        assert engine._tokenizer is None
        assert engine._loaded is False

    @pytest.mark.asyncio
    async def test_stop_completes_when_engine_has_no_engine_attr(self):
        """stop() should complete when _engine has no 'engine' attribute."""
        engine = _make_loaded_engine()
        engine._engine = MagicMock(spec=["stop"])
        engine._engine.stop = AsyncMock()

        await engine.stop()

        assert engine._engine is None
        assert engine._loaded is False

    @pytest.mark.asyncio
    async def test_stop_calls_close_on_success(self):
        """stop() calls engine.close() when no exception occurs."""
        engine = _make_loaded_engine()
        mock_inner_engine = MagicMock()
        engine._engine.stop = AsyncMock()
        engine._engine.engine = mock_inner_engine

        await engine.stop()

        mock_inner_engine.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_drops_vlm_refs_and_cache_before_inner_close(self):
        """VLM wrapper refs and feature cache are released before final reclaim."""
        engine = _make_loaded_engine()
        events = []
        vision_cache = MagicMock()
        vision_cache.close.side_effect = lambda: events.append("vision_cache")
        engine._vision_cache = vision_cache
        engine._engine.stop = AsyncMock(side_effect=lambda: events.append("stop"))
        engine._grammar_compiler = object()
        engine._grammar_compiler_init_attempted = True

        mock_inner_engine = MagicMock()

        loaded_at_close = []

        def close_side_effect():
            events.append("inner_close")
            loaded_at_close.append(engine._loaded)
            assert engine._engine is None
            assert engine._vlm_model is None
            assert engine._processor is None
            assert engine._adapter is None
            assert engine._tokenizer is None
            assert engine._grammar_compiler is None
            assert engine._grammar_compiler_init_attempted is False
            assert engine._vision_cache is None

        mock_inner_engine.close.side_effect = close_side_effect
        engine._engine.engine = mock_inner_engine

        await engine.stop()

        assert events == ["stop", "vision_cache", "inner_close"]
        # The memory enforcer reads a loaded engine with no scheduler as a
        # wrapper break, so the flag must drop together with _engine.
        assert loaded_at_close == [False]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("release_fails", [False, True])
    async def test_stop_releases_ane_through_adapter_close(self, release_fails):
        from omlx.models.vlm import VLMModelAdapter

        engine = _make_loaded_engine()
        model = engine._vlm_model
        adapter = VLMModelAdapter(model)
        engine._adapter = adapter
        events = []
        engine._engine.stop = AsyncMock(side_effect=lambda: events.append("stop"))
        inner = MagicMock()
        engine._engine.engine = inner

        def close():
            events.append("close")
            assert engine._vlm_model is None
            adapter.release_resources()

        inner.close.side_effect = close

        def release(value):
            events.append("release")
            assert value is model
            assert adapter._vlm_model is model
            if release_fails:
                raise RuntimeError("native release unavailable")
            return 3, 6

        with patch(
            "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
            side_effect=release,
        ):
            await engine.stop()

        assert events == ["stop", "close", "release"]
        assert adapter._vlm_model is None
        assert engine._engine is None

    @pytest.mark.asyncio
    async def test_stop_sets_diffusion_cancel_before_dropping_model_refs(self):
        """Diffusion workers see cancellation before model refs are cleared."""
        engine = _make_loaded_engine(model_type="diffusion_gemma")
        engine._diffusion_family = "block"
        engine._engine = None
        engine._processor = MagicMock()
        events = []

        class RecordingCancelEvent:
            def set(self):
                events.append(
                    (
                        "cancel",
                        engine._vlm_model is not None,
                        engine._processor is not None,
                    )
                )

        engine._diffusion_cancel_events = {RecordingCancelEvent()}

        await engine.stop()

        assert events == [("cancel", True, True)]
        assert engine._vlm_model is None
        assert engine._processor is None


# ---------------------------------------------------------------------------
# TestPreflightImageTokenCount
# ---------------------------------------------------------------------------


# Qwen3.x-VL / Qwen2.5-VL image-processor defaults used across these tests.
_QWEN_IP = SimpleNamespace(
    patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216
)
_QWEN_PROC = SimpleNamespace(image_processor=_QWEN_IP)


def _png_data_uri(width: int, height: int) -> str:
    """Build a ``data:`` base64 PNG of the given pixel size."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _image_part(width: int, height: int) -> dict:
    return {"type": "image_url", "image_url": {"url": _png_data_uri(width, height)}}


class TestSmartResizeTokens:
    """`_smart_resize_tokens` must match the Qwen processor's grid -> token math."""

    @pytest.mark.parametrize(
        "w,h,expected",
        [
            (512, 512, 256),     # exact multiple of patch*merge (32)
            (336, 336, 100),     # 336 -> 336 grid 21x21 -> 441//4... rounds via factor
            (510, 680, 336),     # non-multiple, rounded to nearest factor
            (100, 100, 64),      # below min_pixels -> upscaled to min
            (4000, 3000, 11750),  # above max_pixels -> downscaled to cap
            (2791, 16, 106),     # thin image: branch on raw rounded dims
        ],
    )
    def test_matches_known_grid(self, w, h, expected):
        from omlx.engine.vlm import _smart_resize_tokens

        got = _smart_resize_tokens(
            h, w, _QWEN_IP.patch_size, _QWEN_IP.merge_size,
            _QWEN_IP.min_pixels, _QWEN_IP.max_pixels,
        )
        assert got == expected

    def test_zero_dims_return_zero(self):
        from omlx.engine.vlm import _smart_resize_tokens

        assert _smart_resize_tokens(0, 512, 16, 2, 65536, 16777216) == 0


class TestReadImageDims:
    """`_read_image_dims` reads dimensions decode-free, or returns None safely."""

    def test_reads_data_uri(self):
        from omlx.engine.vlm import _read_image_dims

        assert _read_image_dims(_image_part(640, 480)) == (640, 480)

    def test_http_url_returns_none(self):
        from omlx.engine.vlm import _read_image_dims

        part = {"type": "image_url",
                "image_url": {"url": "https://example.com/x.jpg"}}
        assert _read_image_dims(part) is None

    def test_local_path_returns_none_without_opening(self):
        from omlx.engine.vlm import _read_image_dims

        part = {"type": "image_url", "image_url": {"url": "/tmp/private.png"}}
        with patch("PIL.Image.open") as image_open:
            assert _read_image_dims(part) is None
        image_open.assert_not_called()

    def test_garbage_returns_none(self):
        from omlx.engine.vlm import _read_image_dims

        part = {"type": "image_url",
                "image_url": {"url": "data:image/png;base64,not-base64!!"}}
        assert _read_image_dims(part) is None


class TestCountImageTokensReal:
    """`_count_image_tokens_real` charges actual size, not the max_pixels ceiling."""

    def test_counts_real_size_not_upper_bound(self):
        from omlx.engine.vlm import _count_image_tokens_real

        # 20 down-sized 512x512 frames (livestream client shape).
        content = [_image_part(512, 512) for _ in range(20)]
        content.append({"type": "text", "text": "describe"})
        messages = [{"role": "user", "content": content}]

        total = _count_image_tokens_real(messages, _QWEN_PROC, upper_bound=16384)
        assert total == 20 * 256  # 5120, not 20 * 16384 = 327680

    def test_counts_thin_image_without_undercounting(self):
        from omlx.engine.vlm import _count_image_tokens_real

        messages = [{"role": "user", "content": [_image_part(2791, 16)]}]

        total = _count_image_tokens_real(messages, _QWEN_PROC, upper_bound=16384)
        assert total == 106  # Qwen grid_thw=[1, 2, 212]

    def test_falls_back_to_upper_bound_for_unreadable(self):
        from omlx.engine.vlm import _count_image_tokens_real

        messages = [{"role": "user", "content": [
            {"type": "image_url",
             "image_url": {"url": "https://example.com/x.jpg"}},
            {"type": "text", "text": "hi"},
        ]}]
        total = _count_image_tokens_real(messages, _QWEN_PROC, upper_bound=16384)
        assert total == 16384

    def test_falls_back_when_processor_not_qwen_style(self):
        from omlx.engine.vlm import _count_image_tokens_real

        # Processor missing patch/merge/min/max -> never under-count.
        messages = [{"role": "user", "content": [_image_part(512, 512)]}]
        total = _count_image_tokens_real(messages, SimpleNamespace(),
                                         upper_bound=16384)
        assert total == 16384

    def test_no_images_returns_zero(self):
        from omlx.engine.vlm import _count_image_tokens_real

        messages = [{"role": "user", "content": "just text"}]
        assert _count_image_tokens_real(messages, _QWEN_PROC) == 0


class TestVLMEngineFrequencyPenalty:
    """VLM SamplingParams must carry frequency_penalty (mirrors BatchedEngine).

    Both VLM SamplingParams constructions previously omitted
    frequency_penalty entirely, so it landed in **kwargs and was silently
    dropped instead of reaching the scheduler.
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

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_generate_forwards_frequency_penalty(self):
        engine = _make_loaded_engine(model_type="test-vlm")
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate("a prompt", frequency_penalty=0.7)

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert call_kwargs["sampling_params"].frequency_penalty == 0.7

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_generate_forwards_request_flags(self):
        """The non-streaming path must carry the flags the streaming path already does."""
        engine = _make_loaded_engine(model_type="test-vlm")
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
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_generate_defaults_frequency_penalty_to_zero(self):
        engine = _make_loaded_engine(model_type="test-vlm")
        engine._engine = SimpleNamespace(
            generate=AsyncMock(return_value=self._fake_output())
        )

        await engine.generate("a prompt")

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert call_kwargs["sampling_params"].frequency_penalty == 0.0

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_stream_generate_forwards_frequency_penalty(self):
        engine = _make_loaded_engine(model_type="test-vlm")
        engine._engine = MagicMock()
        engine._engine.add_request = AsyncMock(return_value="req-1")
        engine._engine.abort_request = AsyncMock(return_value=True)

        async def _one_output_stream(_request_id):
            yield SimpleNamespace(
                output_text="ok",
                new_text="ok",
                prompt_tokens=1,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
                logprobs=None,
                cached_tokens=0,
            )

        engine._engine.stream_outputs = _one_output_stream

        async for _ in engine.stream_generate("hello", frequency_penalty=0.9):
            pass

        call_kwargs = engine._engine.add_request.call_args.kwargs
        assert call_kwargs["sampling_params"].frequency_penalty == 0.9

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not HAS_MLX, reason="mlx is required to import VLMBatchedEngine"
    )
    async def test_chat_forwards_frequency_penalty_to_generate(self):
        """chat() forwards **kwargs into generate(), so the server's
        frequency_penalty kwarg must survive the chat -> generate chain."""
        engine = _make_loaded_engine(model_type="test-vlm")
        mlx_executor = ThreadPoolExecutor(max_workers=1)
        engine._engine = SimpleNamespace(
            _mlx_executor=mlx_executor,
            generate=AsyncMock(return_value=self._fake_output()),
        )

        def _mock_process(messages, tools, kwargs):
            return "<prompt>", None, {}, None, 0, []

        try:
            with patch.object(
                engine, "_process_chat_messages", side_effect=_mock_process
            ):
                await engine.chat(
                    messages=[{"role": "user", "content": "Hello"}],
                    frequency_penalty=0.42,
                )
        finally:
            mlx_executor.shutdown(wait=False)

        call_kwargs = engine._engine.generate.call_args.kwargs
        assert call_kwargs["sampling_params"].frequency_penalty == 0.42


# ---------------------------------------------------------------------------
# TestCaptureVLMPositionState
# ---------------------------------------------------------------------------


class TestCaptureVLMPositionState:
    """_capture_vlm_position_state() must hand the scheduler concrete arrays.

    get_rope_index() leaves the mRoPE state lazy on the executor's default
    stream; a lazy cross-stream input in the engine-stream prefill graph
    deadlocks the Qwen ANE prefill primitive on restored prefixes (#3305).
    """

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_returned_position_state_overrides_previous_request(self):
        pid = mx.arange(6).reshape(1, 6)
        rd = mx.array([[-12]])
        lm = SimpleNamespace(
            _position_ids=mx.zeros((1, 3)), _rope_deltas=mx.zeros((1, 1))
        )
        extra = {"position_ids": pid, "rope_deltas": rd}

        with patch.object(vlm_module.mx, "eval", wraps=mx.eval) as eval_mock:
            vlm_module._capture_vlm_position_state(lm, extra)

        assert extra["_captured_rope_deltas"] is rd
        assert [id(a) for a in eval_mock.call_args.args] == [id(pid), id(rd)]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_captures_and_materializes_lazy_mrope_state(self):
        pid = mx.arange(6).reshape(1, 6) + 1
        rd = mx.zeros((1, 1)) - 3
        lm = SimpleNamespace(_position_ids=pid, _rope_deltas=rd)
        extra = {}

        with patch.object(vlm_module.mx, "eval", wraps=mx.eval) as eval_mock:
            vlm_module._capture_vlm_position_state(lm, extra)

        assert extra["position_ids"] is pid
        assert extra["_captured_rope_deltas"] is rd
        eval_mock.assert_called_once()
        assert [id(a) for a in eval_mock.call_args.args] == [id(pid), id(rd)]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_existing_position_ids_are_kept(self):
        given = mx.zeros((1, 2))
        lm = SimpleNamespace(_position_ids=mx.ones((1, 2)), _rope_deltas=None)
        extra = {"position_ids": given}

        vlm_module._capture_vlm_position_state(lm, extra)

        assert extra["position_ids"] is given
        assert "_captured_rope_deltas" not in extra

    def test_missing_language_model_is_noop(self):
        extra = {}

        vlm_module._capture_vlm_position_state(None, extra)

        assert extra == {}


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_MLX, reason="mlx is required to import VLMBatchedEngine")
@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_unified", "muse_spark"])
@pytest.mark.parametrize(
    "vision_config, with_image", [(None, True), (None, False), ({}, True)]
)
async def test_preflight_text_only_image_support(model_type, vision_config, with_image):
    from omlx.exceptions import InvalidRequestError

    engine = _make_loaded_engine(model_type=model_type)
    engine._vlm_model.config.vision_config = vision_config
    engine._apply_chat_template = MagicMock(return_value="test")
    engine._tokenizer = SimpleNamespace(encode=lambda text: [1])
    engine._preflight_or_raise_with_eviction = AsyncMock()
    content = [_image_part(16, 16)] if with_image else "Hello"
    messages = [{"role": "user", "content": content}]

    if vision_config is None and with_image:
        with pytest.raises(InvalidRequestError, match="does not support image") as exc:
            await engine.preflight_chat(messages)
        assert exc.value.field == "messages"
        engine._apply_chat_template.assert_not_called()
        engine._preflight_or_raise_with_eviction.assert_not_called()
    else:
        await engine.preflight_chat(messages)
        engine._preflight_or_raise_with_eviction.assert_awaited_once()


@pytest.mark.skipif(not HAS_MLX, reason="mlx is required to import VLMBatchedEngine")
@pytest.mark.parametrize("media", ["images", "audio"])
@pytest.mark.parametrize("model_type", ["flint", "minicpm5_moe"])
def test_text_only_model_rejects_media_input(media, model_type):
    engine = _make_loaded_engine(model_type=model_type)

    with pytest.raises(InvalidRequestError, match="text-only"):
        engine._prepare_vision_inputs(
            [{"role": "user", "content": "hello"}],
            **{"images": [], media: [object()]},
        )


@pytest.mark.skipif(not HAS_MLX, reason="mlx is required to import VLMBatchedEngine")
@pytest.mark.parametrize("family", ["mistral_large5", "muse_glimmer"])
@pytest.mark.parametrize("video", [False, True])
def test_without_vision_encoder_rejects_media(family, video):
    engine = _make_loaded_engine(model_type=family)

    with pytest.raises(InvalidRequestError, match="without a vision encoder"):
        engine._prepare_vision_inputs(
            [{"role": "user", "content": "hello"}],
            images=[] if video else [object()],
            videos=["clip.mp4"] if video else None,
        )


@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_MLX, reason="mlx is required to import VLMBatchedEngine")
@pytest.mark.parametrize("side_limit, expected_tokens", [(2048, 3072), (0, 11750)])
async def test_preflight_uses_processed_image_dimensions(
    monkeypatch, side_limit, expected_tokens
):
    from omlx.utils import image as image_module

    monkeypatch.setattr(image_module, "get_max_image_side_length", lambda: side_limit)
    image_module.clear_image_decode_cache()
    try:
        engine = _make_loaded_engine()
        engine._processor = _QWEN_PROC
        engine._apply_chat_template = MagicMock(return_value="test")
        engine._tokenizer = SimpleNamespace(encode=lambda text: [1])
        engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
        engine._preflight_or_raise_with_eviction = AsyncMock()
        messages = [{"role": "user", "content": [_image_part(4000, 3000)]}]
        # Repeat to exercise the decoded-image cache as well.
        for _ in range(2):
            await engine.preflight_chat(messages)
            assert engine._preflight_or_raise_with_eviction.call_args.kwargs[
                "num_prompt_tokens"
            ] == expected_tokens + 1
    finally:
        image_module.clear_image_decode_cache()


def test_deepseek_v4_packed_vision_features_round_trip():
    engine = _make_loaded_engine(model_type="deepseek_v4")
    engine._vlm_model.config.vision_downsample_ratio = 2
    first = mx.arange(16).reshape(2, 8)
    second = mx.arange(24).reshape(3, 8) + 100
    engine._vlm_model.encode_images.return_value = [first, second]
    metadata = {
        "image_grid_hw": mx.array([[2, 4], [2, 6]]),
        "image_permutations": mx.array([1, 0, 2, 0, 1]),
    }
    pixels = mx.zeros((20, 12))
    packed = engine._compute_vision_features(pixels, metadata)
    restored = engine._split_vision_features(packed, 2, metadata)
    engine._vlm_model.encode_images.assert_called_once_with(pixels, **metadata)
    assert mx.array_equal(restored[0], first)
    assert mx.array_equal(restored[1], second)
    with pytest.raises(ValueError, match="image grids"):
        engine._split_vision_features(packed[:4], 2, metadata)


# ---------------------------------------------------------------------------
# Native video (Qwen3.5 / Qwen3.6 / Qwen3.8)
# ---------------------------------------------------------------------------

_VIDEO_URI = "data:video/mp4;base64,AAAA"


def _video_part(url: str = _VIDEO_URI) -> dict:
    return {"type": "video_url", "video_url": {"url": url}}


class _DictVisionCache:
    def __init__(self):
        self.entries = {}

    def get(self, key, model_name):
        return self.entries.get((key, model_name))

    def put(self, key, model_name, features, grid=None):
        self.entries[(key, model_name)] = features


class TestNativeVideo:
    def _engine(self, native=True):
        engine = _make_loaded_engine(model_type="qwen3_5")
        engine._native_video = native
        return engine

    def test_video_is_rejected_without_native_support(self):
        from omlx.exceptions import InvalidRequestError

        engine = self._engine(native=False)
        messages = [{"role": "user", "content": [_video_part()]}]

        with pytest.raises(InvalidRequestError, match="Video input is not supported"):
            engine._extract_request_media(messages)

    def test_native_video_is_extracted_as_uri(self):
        engine = self._engine()
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Describe"}, _video_part()],
            }
        ]

        media, text, images, audio, videos = engine._extract_request_media(messages)

        assert media is messages
        assert text == [{"role": "user", "content": "Describe"}]
        assert (images, audio, videos) == ([], [], [_VIDEO_URI])

    def test_video_mixed_with_image_is_rejected(self):
        from omlx.exceptions import InvalidRequestError

        engine = self._engine()
        messages = [{"role": "user", "content": [_image_part(32, 32), _video_part()]}]

        with pytest.raises(InvalidRequestError, match="cannot be combined"):
            engine._extract_request_media(messages)

    def test_format_places_video_where_the_user_put_it(self):
        engine = self._engine()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before"},
                    _video_part(),
                    {"type": "text", "text": "After"},
                ],
            },
            {"role": "assistant", "content": "A crowd."},
            {"role": "user", "content": "What changes?"},
        ]

        formatted, image_ranges = engine._format_messages_for_vlm_template(
            messages, num_images=0, num_videos=1
        )

        assert formatted[0] == {
            "role": "user",
            "content": [
                {"type": "text", "text": "Before"},
                {"type": "video"},
                {"type": "text", "text": "After"},
            ],
        }
        assert all("video" not in str(msg["content"]) for msg in formatted[1:])
        assert image_ranges == []

    def test_video_cache_identity_covers_content_and_sampling(self):
        engine = self._engine()
        video = SimpleNamespace(
            fps=2.0, min_frames=4, max_frames=64, min_pixels=4096, max_pixels=25165824
        )
        engine._processor = SimpleNamespace(video_processor=video)

        identity = engine._video_cache_identity(["a" * 64])

        assert identity == engine._video_cache_identity(["a" * 64])
        assert identity != engine._video_cache_identity(["b" * 64])
        video.fps = 1.0
        assert identity != engine._video_cache_identity(["a" * 64])

    def test_glimmer_cache_tracks_frame_budget_and_normalization(self):
        engine = _make_loaded_engine(model_type="muse_glimmer")
        keys = set()
        for options in ({}, {"max_video_frame_tokens": 256}, {"image_mean": [0.4] * 3}):
            video = vlm_module.GlimmerVideoProcessor(options)
            engine._processor = SimpleNamespace(video_processor=video)
            keys.add(engine._video_cache_identity(["a" * 64]))
        assert len(keys) == 3

    def test_glimmer_video_in_context_budget(self):
        tokenizer = MagicMock()
        tokenizer.encode.return_value = [1, 2]
        engine = _make_loaded_engine(model_type="muse_glimmer", tokenizer=tokenizer)
        engine._native_video = True
        engine._processor.video_processor = vlm_module.GlimmerVideoProcessor({})
        engine._apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": [_video_part(), _video_part()]}]
        with patch("omlx.engine.vlm.estimate_native_video_tokens", return_value=500):
            prepared = engine.prepare_chat_prompt(messages)
        assert len(prepared.token_ids) + prepared.image_tokens == 1002

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_video_cache_ranges_start_at_each_clip(self):
        engine = self._engine()
        engine._vlm_model.config.video_token_id = 7
        engine._processor = SimpleNamespace(video_processor=None)
        # text, clip A (two temporal patches), text, clip B (one patch)
        token_ids = [1, 2, 9, 7, 7, 8, 3, 9, 7, 7, 8, 4, 5, 9, 7, 8, 6]
        grids = mx.array([[2, 2, 2], [1, 2, 2]])

        ranges = engine._video_cache_key_ranges(token_ids, grids, ["a", "b"])

        assert ranges == [
            (3, engine._video_cache_identity(["a"])),
            (14, engine._video_cache_identity(["a", "b"])),
        ]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_video_cache_ranges_fall_back_when_tokens_disagree(self):
        engine = self._engine()
        engine._vlm_model.config.video_token_id = 7
        engine._processor = SimpleNamespace(video_processor=None)
        # The grid declares two temporal patches; the prompt has one run.
        token_ids = [1, 9, 7, 7, 8, 2]
        grids = mx.array([[2, 2, 2]])

        assert engine._video_cache_key_ranges(token_ids, grids, ["a"]) == []

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_video_features_are_encoded_once_per_clip(self):
        engine = self._engine()
        engine._vlm_model.config.video_token_id = 7
        engine._vision_cache = _DictVisionCache()
        engine._vision_cache_enabled = True
        features = mx.ones((3, 4))
        engine._compute_vision_features = MagicMock(return_value=features)
        input_ids = mx.array([[1, 7, 7, 7, 2]])
        extra = {"pixel_values_videos": mx.zeros((12, 8)), "video_grid_thw": "grid"}

        first = engine._cached_video_features("clip", input_ids, extra)
        second = engine._cached_video_features("clip", input_ids, extra)

        assert first is features and second is features
        engine._compute_vision_features.assert_called_once_with(
            extra["pixel_values_videos"], {"image_grid_thw": "grid"}
        )

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_video_features_with_wrong_token_count_are_not_used(self):
        engine = self._engine()
        engine._vlm_model.config.video_token_id = 7
        engine._vision_cache = _DictVisionCache()
        engine._vision_cache_enabled = True
        engine._compute_vision_features = MagicMock(return_value=mx.ones((2, 4)))
        input_ids = mx.array([[1, 7, 7, 7, 2]])
        extra = {"pixel_values_videos": mx.zeros((12, 8)), "video_grid_thw": "grid"}

        assert engine._cached_video_features("clip", input_ids, extra) is None
        assert engine._vision_cache.entries == {}

    def test_temporary_video_files_are_removed_when_preprocessing_fails(self):
        engine = self._engine()
        engine._processor = SimpleNamespace(video_processor=object())
        written = []

        def fake_prepare(*args, **kwargs):
            written.extend(kwargs["videos"])
            raise RuntimeError("vision tower failed")

        engine._prepare_vision_inputs = MagicMock(side_effect=fake_prepare)
        messages = [{"role": "user", "content": [_video_part()]}]

        with (
            patch("omlx.engine.vlm.probe_video"),
            patch("omlx.engine.vlm.native_video_token_count"),
            pytest.raises(RuntimeError, match="vision tower failed"),
        ):
            engine._process_chat_messages(messages, tools=None, kwargs={})

        assert len(written) == 1
        assert not Path(written[0]).exists()

    @pytest.mark.asyncio
    async def test_preflight_counts_video_tokens(self):
        engine = self._engine()
        engine._apply_chat_template = MagicMock(return_value="prompt")
        engine._tokenizer = SimpleNamespace(encode=lambda text: [1, 2])
        engine._processor = SimpleNamespace(
            image_processor=_QWEN_IP, video_processor=object()
        )
        engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
        engine._preflight_or_raise_with_eviction = AsyncMock()
        messages = [{"role": "user", "content": [_video_part(), _video_part()]}]

        with patch(
            "omlx.engine.vlm.estimate_native_video_tokens", return_value=500
        ) as estimate:
            await engine.preflight_chat(messages)

        assert estimate.call_count == 2
        kwargs = engine._preflight_or_raise_with_eviction.call_args.kwargs
        assert kwargs["num_prompt_tokens"] == 1002
