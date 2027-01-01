# SPDX-License-Identifier: Apache-2.0
"""Tests for embedding functionality."""

import asyncio
import base64
import io
import json
import math
import numpy as np
import struct
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi.testclient import TestClient
from mlx.utils import tree_flatten
from mlx_embeddings.models.gemma3_text import Model as Gemma3Embedding
from mlx_embeddings.models.gemma3_text import ModelArgs as Gemma3EmbeddingArgs
from mlx_embeddings.models.siglip import Model as Siglip
from mlx_embeddings.models.siglip import ModelArgs as SiglipArgs
from mlx_embeddings.models.siglip import TextConfig as SiglipTextConfig
from mlx_embeddings.models.siglip import VisionConfig as SiglipVisionConfig
from mlx_vlm.models.embedding_gemma2 import Model as EmbeddingGemma2
from mlx_vlm.models.embedding_gemma2 import ModelConfig as EmbeddingGemma2Config
from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import (
    EmbeddingGemma2VideoProcessor,
)
from PIL import Image
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from omlx.api.embedding_models import (
    EmbeddingData,
    EmbeddingInputItem,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)
from omlx.api.embedding_utils import (
    count_tokens,
    encode_embedding_base64,
    normalize_embedding_items,
    normalize_input,
    resolve_embedding_prompt,
    truncate_embedding,
)
from omlx.engine.embedding import EmbeddingEngine
from omlx.engine.vlm import _patch_video_processor_bug
from omlx.exceptions import InvalidRequestError
from omlx.model_discovery import detect_model_type
from omlx.model_settings import ModelSettings
from omlx.models.base_model import (
    ENCODER_BATCH_TOKEN_BUDGET,
    token_budget_batches,
)
from omlx.models.embedding import EmbeddingOutput, MLXEmbeddingModel
from omlx.models.jina_omni_embedding import JinaOmniModel
from omlx.models.ministral3_embedding import Model as Ministral3Embedding
from omlx.models.ministral3_embedding import ModelArgs as Ministral3EmbeddingArgs
from omlx.server import ServerState, app


def _wav_data_uri(seconds: float = 0.25, sample_rate: int = 16000) -> str:
    """Base64 data URI of a mono 16-bit sine WAV."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


VIDEO_DATA_URI = "data:video/mp4;base64,AAAA"


AUDIO_DATA_URI = _wav_data_uri()

IMAGE_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
    "x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


class TestEmbeddingModels:
    """Tests for embedding API Pydantic models."""

    def test_embedding_request_single_input(self):
        """Test EmbeddingRequest with single text input."""
        request = EmbeddingRequest(
            input="Hello, world!",
            model="all-MiniLM-L6-v2",
        )
        assert request.input == "Hello, world!"
        assert request.model == "all-MiniLM-L6-v2"
        assert request.encoding_format == "float"
        assert request.dimensions is None

    def test_embedding_request_list_input(self):
        """Test EmbeddingRequest with list of texts."""
        request = EmbeddingRequest(
            input=["Hello", "World"],
            model="all-MiniLM-L6-v2",
            encoding_format="base64",
            dimensions=256,
        )
        assert request.input == ["Hello", "World"]
        assert request.encoding_format == "base64"
        assert request.dimensions == 256

    def test_embedding_request_max_length_and_truncation(self):
        """Test optional embedding token length controls."""
        request = EmbeddingRequest(
            input="Hello",
            model="all-MiniLM-L6-v2",
            max_length=4096,
            truncation=False,
        )

        assert request.max_length == 4096
        assert request.truncation is False

    def test_embedding_request_rejects_invalid_max_length(self):
        """Test max_length must be a positive integer."""
        with pytest.raises(ValueError, match="greater than 0"):
            EmbeddingRequest(input="Hello", model="all-MiniLM-L6-v2", max_length=0)

    def test_embedding_request_rejects_non_positive_dimensions(self):
        """dimensions=0 returned the full-length vector and -1 silently
        truncated from the end; both must fail validation like max_length."""
        with pytest.raises(ValueError, match="greater than 0"):
            EmbeddingRequest(input="Hello", model="all-MiniLM-L6-v2", dimensions=0)
        with pytest.raises(ValueError, match="greater than 0"):
            EmbeddingRequest(input="Hello", model="all-MiniLM-L6-v2", dimensions=-1)

    def test_embedding_request_items_input(self):
        """Test EmbeddingRequest with structured items."""
        request = EmbeddingRequest(
            items=[
                EmbeddingInputItem(text="hello"),
                EmbeddingInputItem(image=IMAGE_DATA_URI),
            ],
            model="test-model",
        )
        assert request.input is None
        assert len(request.items) == 2

    def test_embedding_request_rejects_both_input_and_items(self):
        """Test EmbeddingRequest rejects mixed input sources."""
        with pytest.raises(ValueError, match="cannot be provided together"):
            EmbeddingRequest(
                input="hello",
                items=[EmbeddingInputItem(text="world")],
                model="test-model",
            )

    def test_embedding_input_item_requires_text_or_image(self):
        """Test EmbeddingInputItem rejects empty payloads."""
        with pytest.raises(ValueError, match="text, image, audio, or video"):
            EmbeddingInputItem()

    def test_embedding_input_item_accepts_audio_only(self):
        """Test EmbeddingInputItem accepts an audio-only payload."""
        item = EmbeddingInputItem(audio=AUDIO_DATA_URI)
        assert item.audio == AUDIO_DATA_URI
        assert item.text is None and item.image is None

    def test_embedding_input_item_allows_empty_string_text(self):
        """Test EmbeddingInputItem preserves empty-string text items."""
        item = EmbeddingInputItem(text="")
        assert item.text == ""
        assert item.image is None

    def test_embedding_data(self):
        """Test EmbeddingData model."""
        data = EmbeddingData(
            index=0,
            embedding=[0.1, 0.2, 0.3],
        )
        assert data.object == "embedding"
        assert data.index == 0
        assert data.embedding == [0.1, 0.2, 0.3]

    def test_embedding_data_base64(self):
        """Test EmbeddingData with base64 embedding."""
        data = EmbeddingData(
            index=1,
            embedding="AAAAAAAAAIA/AAAAQAAAAEA=",
        )
        assert data.embedding == "AAAAAAAAAIA/AAAAQAAAAEA="

    def test_embedding_usage(self):
        """Test EmbeddingUsage model."""
        usage = EmbeddingUsage(
            prompt_tokens=10,
            total_tokens=10,
        )
        assert usage.prompt_tokens == 10
        assert usage.total_tokens == 10

    def test_embedding_response(self):
        """Test EmbeddingResponse model."""
        response = EmbeddingResponse(
            data=[
                EmbeddingData(index=0, embedding=[0.1, 0.2]),
                EmbeddingData(index=1, embedding=[0.3, 0.4]),
            ],
            model="all-MiniLM-L6-v2",
            usage=EmbeddingUsage(prompt_tokens=5, total_tokens=5),
        )
        assert response.object == "list"
        assert len(response.data) == 2
        assert response.model == "all-MiniLM-L6-v2"


class TestEmbeddingUtils:
    """Tests for embedding utility functions."""

    def test_encode_embedding_base64(self):
        """Test base64 encoding of embeddings."""
        embedding = [0.0, 1.0, 2.0, 3.0]
        encoded = encode_embedding_base64(embedding)

        # Decode and verify
        decoded = base64.b64decode(encoded)
        values = struct.unpack(f"<{len(embedding)}f", decoded)
        assert list(values) == embedding

    def test_encode_embedding_base64_empty(self):
        """Test base64 encoding of empty embedding."""
        encoded = encode_embedding_base64([])
        assert encoded == ""

    def test_truncate_embedding_shorter_than_dimensions(self):
        """Test truncation when embedding is shorter than target."""
        embedding = [0.1, 0.2, 0.3]
        result = truncate_embedding(embedding, 5)
        assert result == embedding

    def test_truncate_embedding_exact_dimensions(self):
        """Test truncation when embedding equals target dimensions."""
        embedding = [0.1, 0.2, 0.3]
        result = truncate_embedding(embedding, 3)
        assert result == embedding

    def test_truncate_embedding_with_renormalization(self):
        """Test truncation with proper renormalization."""
        # Create a unit vector [0.6, 0.8, 0.0] (norm = 1.0)
        embedding = [0.6, 0.8, 0.0]

        # Truncate to 2 dimensions
        result = truncate_embedding(embedding, 2)

        # Should be [0.6, 0.8] renormalized
        # Original truncated: [0.6, 0.8], norm = sqrt(0.36 + 0.64) = 1.0
        # So no change needed
        assert len(result) == 2
        assert abs(result[0] - 0.6) < 1e-6
        assert abs(result[1] - 0.8) < 1e-6

        # Verify it's still unit length
        norm = math.sqrt(sum(x * x for x in result))
        assert abs(norm - 1.0) < 1e-6

    def test_truncate_embedding_renormalization_needed(self):
        """Test truncation when renormalization changes the values."""
        # Create a vector [1, 1, 1] / sqrt(3) = [0.577, 0.577, 0.577]
        original_norm = math.sqrt(3)
        embedding = [1.0 / original_norm] * 3

        # Truncate to 2 dimensions
        result = truncate_embedding(embedding, 2)

        # The truncated vector [0.577, 0.577] has norm = sqrt(2) * 0.577 = 0.816
        # After renormalization, should be [1/sqrt(2), 1/sqrt(2)]
        expected = 1.0 / math.sqrt(2)
        assert len(result) == 2
        assert abs(result[0] - expected) < 1e-6
        assert abs(result[1] - expected) < 1e-6

    def test_truncate_embedding_zero_vector(self):
        """Test truncation of zero vector."""
        embedding = [0.0, 0.0, 0.0]
        result = truncate_embedding(embedding, 2)
        assert result == [0.0, 0.0]

    def test_normalize_input_string(self):
        """Test normalizing string input to list."""
        result = normalize_input("Hello")
        assert result == ["Hello"]

    def test_normalize_input_list(self):
        """Test normalizing list input."""
        result = normalize_input(["Hello", "World"])
        assert result == ["Hello", "World"]

    def test_openrouter_multimodal_batch(self):
        image = {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}}
        video = {
            "type": "input_video",
            "input_video": {"data": VIDEO_DATA_URI, "format": "mp4"},
        }
        request = EmbeddingRequest(
            model="test-model",
            input=[
                {"content": [{"type": "text", "text": "a diagram"}, image]},
                {"content": [video]},
            ],
        )
        assert normalize_input(request.input) == [
            {"text": "a diagram", "image": IMAGE_DATA_URI},
            {"video": VIDEO_DATA_URI},
        ]

    def test_normalize_input_image_content_parts(self):
        """OpenAI image_url content parts fold into one structured item."""
        parts = [
            {"type": "text", "text": "a diagram"},
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        assert normalize_input(parts) == [{"text": "a diagram", "image": IMAGE_DATA_URI}]

    def test_normalize_input_image_only_content_parts(self):
        """Image-only parts produce an item without a text key."""
        parts = [{"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}}]
        assert normalize_input(parts) == [{"image": IMAGE_DATA_URI}]

    def test_normalize_input_multiple_text_parts_join(self):
        """Several text parts join with newlines, like extract_text_from_content."""
        parts = [
            {"type": "text", "text": "one"},
            {"type": "text", "text": "two"},
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        assert normalize_input(parts) == [
            {"text": "one\ntwo", "image": IMAGE_DATA_URI}
        ]

    def test_normalize_input_audio_content_part(self):
        """input_audio parts fold into the data-URI form items take."""
        parts = [
            {"type": "text", "text": "speech"},
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        ]
        assert normalize_input(parts) == [
            {"text": "speech", "audio": "data:audio/wav;base64,AAAA"}
        ]

    def test_normalize_input_video_content_part(self):
        parts = [
            {"type": "text", "text": "a clip"},
            {"type": "video_url", "video_url": {"url": VIDEO_DATA_URI}},
        ]
        assert normalize_input(parts) == [{"text": "a clip", "video": VIDEO_DATA_URI}]

    def test_normalize_input_rejects_two_images(self):
        parts = [
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        with pytest.raises(InvalidRequestError, match="at most one image"):
            normalize_input(parts)

    def test_normalize_input_rejects_unknown_part_type(self):
        parts = [{"type": "file", "file": {"filename": "x.pdf"}}]
        with pytest.raises(InvalidRequestError, match="Unsupported embedding content part"):
            normalize_input(parts)

    def test_normalize_input_rejects_image_part_without_url(self):
        parts = [{"type": "image_url", "image_url": {}}]
        with pytest.raises(InvalidRequestError, match="requires a non-empty url"):
            normalize_input(parts)

    def test_normalize_input_rejects_empty_parts(self):
        with pytest.raises(
            InvalidRequestError, match="no text, image, audio, or video"
        ):
            normalize_input([{"type": "text", "text": ""}])

    def test_normalize_input_rejects_strings_mixed_with_parts(self):
        """A string batch must not silently fuse into one vector."""
        parts = [
            "doc one",
            "doc two",
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        with pytest.raises(InvalidRequestError, match="cannot mix plain strings"):
            normalize_input(parts)

    def test_normalize_input_rejects_null_text_part(self):
        parts = [
            {"type": "text", "text": None},
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        with pytest.raises(InvalidRequestError, match="'text' requires a string"):
            normalize_input(parts)

    def test_embedding_request_accepts_content_parts(self):
        """EmbeddingRequest keeps OpenAI content-part input verbatim."""
        parts = [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": IMAGE_DATA_URI}},
        ]
        request = EmbeddingRequest(input=parts, model="test-model")
        assert request.input == parts

    def test_normalize_embedding_items(self):
        """Test structured embedding items normalization."""
        result = normalize_embedding_items(
            [
                EmbeddingInputItem(text="hello"),
                EmbeddingInputItem(image=IMAGE_DATA_URI),
                EmbeddingInputItem(
                    text="hello",
                    image=IMAGE_DATA_URI,
                ),
                EmbeddingInputItem(text="rain", audio=AUDIO_DATA_URI),
            ]
        )
        assert result[-1] == {"text": "rain", "audio": AUDIO_DATA_URI}
        result = result[:-1]
        assert result == [
            {"text": "hello"},
            {"image": IMAGE_DATA_URI},
            {
                "text": "hello",
                "image": IMAGE_DATA_URI,
            },
        ]

    def test_input_type_selects_setting_then_model_prompt(self):
        prompts = {"query": "Q: ", "passage": "P: ", "web": "W: "}

        assert resolve_embedding_prompt("query", None, prompts) == "Q: "
        assert resolve_embedding_prompt("search_document", None, prompts) == "P: "
        assert resolve_embedding_prompt("query", None, prompts, "S: ") == "S: "
        assert resolve_embedding_prompt("document", None, {}, None, "D: ") == "D: "
        assert resolve_embedding_prompt("query", None, {"web": "W: "}) is None
        assert resolve_embedding_prompt("clustering", None, prompts, "S: ") is None
        assert resolve_embedding_prompt(None, None, prompts, "S: ") is None

    def test_prompt_name_wins_and_must_exist(self):
        prompts = {"web": "W: "}

        assert resolve_embedding_prompt("query", "web", prompts, "S: ") == "W: "
        with pytest.raises(ValueError, match="'sts'.*web"):
            resolve_embedding_prompt(None, "sts", prompts)

    def test_count_tokens_with_encode(self):
        """Test token counting with tokenizer that has encode method."""
        mock_processor = MagicMock()
        mock_processor.encode.return_value = [1, 2, 3, 4, 5]  # 5 tokens

        count = count_tokens(mock_processor, ["Hello", "World"])
        assert count == 10  # 5 tokens * 2 texts

    def test_count_tokens_with_nested_tokenizer(self):
        """Test token counting with processor that has nested tokenizer."""
        mock_processor = MagicMock(spec=[])  # No encode method
        mock_processor.tokenizer = MagicMock()
        mock_processor.tokenizer.encode.return_value = [1, 2, 3]  # 3 tokens

        count = count_tokens(mock_processor, ["Test"])
        assert count == 3

    def test_count_tokens_fallback(self):
        """Test token counting fallback for unknown processor type."""
        mock_processor = MagicMock(spec=[])  # No encode or tokenizer

        count = count_tokens(mock_processor, ["Hello world test"])
        # Fallback: 3 words + 2 special tokens = 5
        assert count == 5


class TestModelDiscoveryEmbedding:
    """Tests for embedding model detection."""

    def test_detect_xlm_roberta_model(self, tmp_path):
        """Test detection of XLM-RoBERTa embedding model."""
        config = {
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_siglip_model(self, tmp_path):
        """Test detection of SigLIP vision-language embedding model."""
        config = {
            "model_type": "siglip",
            "architectures": ["SiglipModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_embedding_by_architecture_only(self, tmp_path):
        """Test detection by architecture when model_type is unknown."""
        config = {
            "model_type": "custom-bert",
            "architectures": ["BertModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

class TestExtractEmbeddingsArray:
    """Tests for _extract_embeddings_array method."""

    def test_extract_text_embeds(self):
        """Test extraction from text_embeds field."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])
        outputs.text_embeds = mx.array([[0.1, 0.2]])
        outputs.pooler_output = None
        outputs.last_hidden_state = None

        result = model._extract_embeddings_array(outputs)
        assert result is outputs.text_embeds

    def test_extract_pooler_output(self):
        """Test extraction from pooler_output when text_embeds is absent."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])
        outputs.pooler_output = mx.array([[0.3, 0.4]])
        outputs.last_hidden_state = None

        result = model._extract_embeddings_array(outputs)
        assert result is outputs.pooler_output

    def test_extract_last_hidden_state_mean_pool(self):
        """Test mean pooling fallback from last_hidden_state."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])
        outputs.last_hidden_state = mx.ones((1, 4, 3))

        result = model._extract_embeddings_array(outputs)
        mx.eval(result)
        assert result.shape == (1, 3)

    def test_extract_raises_when_no_fields(self):
        """Test ValueError when no embedding fields are present."""
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])

        with pytest.raises(ValueError, match="expected embedding fields"):
            model._extract_embeddings_array(outputs)

    def test_extract_text_embeds_3d_mean_pool(self):
        """Per-token text_embeds (e.g. ModernBERT MaskedLM) should be mean pooled."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])
        # Shape (batch=1, seq_len=2, hidden=2). Mean over axis=1 → [[0.2, 0.3]].
        outputs.text_embeds = mx.array([[[0.1, 0.2], [0.3, 0.4]]])
        outputs.pooler_output = None
        outputs.last_hidden_state = None

        result = model._extract_embeddings_array(outputs)
        mx.eval(result)
        assert result.shape == (1, 2)
        assert result.tolist()[0] == pytest.approx([0.2, 0.3])

    def test_extract_pooler_output_3d_mean_pool(self):
        """Per-token pooler_output should also be mean pooled to 2D."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        outputs = MagicMock(spec=[])
        outputs.pooler_output = mx.ones((2, 4, 3))
        outputs.last_hidden_state = None

        result = model._extract_embeddings_array(outputs)
        mx.eval(result)
        assert result.shape == (2, 3)


class TestEmbeddingCompileFallback:
    """Tests for embedding compile path fallback behavior."""

    def test_compiled_path_fallback_on_failure(self):
        """Test that embed() falls back to eager when compiled path raises."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        class StandardTokenizer:
            def encode(self, text, add_special_tokens=True):
                del text, add_special_tokens
                return [1, 2, 3]

        class StandardProcessor:
            def __init__(self):
                self._tokenizer = StandardTokenizer()

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = True
        model._compiled_embed = MagicMock(side_effect=RuntimeError("compile fail"))
        model.model = MagicMock()
        model.processor = StandardProcessor()

        # Mock generate to return outputs with text_embeds
        mock_outputs = MagicMock()
        mock_outputs.text_embeds = mx.array([[0.1, 0.2, 0.3]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs):
            with patch("mlx_embeddings.utils.prepare_inputs"):
                result = model.embed(["test"])

        assert len(result.embeddings) == 1
        assert result.embeddings[0] == pytest.approx([0.1, 0.2, 0.3], abs=1e-5)

    def test_only_one_short_row_runs_compiled(self, monkeypatch):
        forwards = []

        def forward(input_ids, attention_mask):
            forwards.append(input_ids.shape)
            return SimpleNamespace(text_embeds=input_ids.astype(mx.float32))

        def prepare(processor, images, texts, *args):
            shape = (len(texts), len(texts[0]))
            return {
                "input_ids": mx.zeros(shape, dtype=mx.int32),
                "attention_mask": mx.ones(shape, dtype=mx.int32),
            }

        monkeypatch.setattr("omlx.models.base_model.MAX_COMPILED_TOKENS", 2)
        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model.model = forward
        model.processor = SimpleNamespace()
        model._is_compiled = model._try_compile()

        with patch("mlx_embeddings.utils.prepare_inputs", side_effect=prepare):
            for texts in (["aa"], ["aaa"], ["a", "a"]) * 2:
                model.embed(texts)

        assert forwards.count((1, 2)) == 1
        assert forwards.count((1, 3)) == 2
        assert forwards.count((2, 1)) == 2

    def test_is_compiled_false_uses_eager_path(self):
        """Test that embed() uses eager path when _is_compiled is False."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = MagicMock()
        model.processor = MagicMock(spec=[])

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs):
            result = model.embed(["test"])

        assert len(result.embeddings) == 1

    def test_default_max_length_uses_model_config(self):
        """Omitted max_length should use model context metadata, not 512."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=40960)
        )
        model.processor = SimpleNamespace()

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            model.embed(["test"])

        assert generate.call_args.kwargs["max_length"] == 40960

    def test_eager_usage_counts_tokens_left_after_truncation(self):
        """generate() returns no mask, so usage is counted from the text."""
        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = MagicMock()
        model.processor = SimpleNamespace(
            encode=lambda text, add_special_tokens: SimpleNamespace(ids=text.split())
        )

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6], [0.1, 0.2]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        texts = [" ".join(["w"] * 100), "a b c"]
        with patch("mlx_embeddings.generate", return_value=mock_outputs):
            truncated = model.embed(texts, max_length=8)
            full = model.embed(texts, max_length=8, truncation=False)

        assert truncated.total_tokens == 8 + 3
        assert full.total_tokens == 100 + 3

    def test_prompt_prefixes_text_inputs_only(self):
        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = MagicMock()
        model.processor = MagicMock(spec=["encode"])
        model.processor.encode.side_effect = lambda text, add_special_tokens: (
            text.split()
        )

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6], [0.1, 0.2]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            result = model.embed(["a b", "c"], prompt="Instruct: x\nQuery: ")

        assert generate.call_args.args[2] == [
            "Instruct: x\nQuery: a b",
            "Instruct: x\nQuery: c",
        ]
        assert result.total_tokens == 5 + 4

    def test_default_max_length_uses_tokenizer_config_fallback(self):
        """Tokenizer model_max_length is used when model config lacks a limit."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = SimpleNamespace(config=SimpleNamespace())
        model.processor = SimpleNamespace(model_max_length=8192)

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            model.embed(["test"])

        assert generate.call_args.kwargs["max_length"] == 8192

    def test_unknown_default_max_length_falls_back_to_512(self):
        """Keep a conservative final fallback when no metadata exists."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = SimpleNamespace(config=SimpleNamespace())
        model.processor = SimpleNamespace()

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            model.embed(["test"])

        assert generate.call_args.kwargs["max_length"] == 512

    def test_explicit_max_length_is_respected(self):
        """Explicit max_length should override metadata."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=40960)
        )
        model.processor = SimpleNamespace()

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            model.embed(["test"], max_length=1024)

        assert generate.call_args.kwargs["max_length"] == 1024

    def test_max_length_is_capped_at_position_table(self):
        """XLM-R declares 8194 positions but only 8192 inputs fit after the offset."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=8194),
            max_input_length=8192,
        )
        model.processor = SimpleNamespace()

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.5, 0.6]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None

        with patch("mlx_embeddings.generate", return_value=mock_outputs) as generate:
            model.embed(["test"])
            model.embed(["test"], max_length=1024)

        lengths = [call.kwargs["max_length"] for call in generate.call_args_list]
        assert lengths == [8192, 1024]

    def test_custom_processor_compiled_path_uses_prepare_embedding_inputs(self):
        """Custom embedding processors should use their own prepare API."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = True
        model._compiled_embed = MagicMock(return_value=mx.array([[0.1, 0.2]]))
        model.model = MagicMock()

        processor = MagicMock(spec=[])
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[1, 2, 3]]),
                "attention_mask": mx.array([[1, 1, 1]]),
            }
        )
        model.processor = processor

        with patch("mlx_embeddings.generate") as mock_generate:
            result = model.embed(["hello world"])

        processor.prepare_embedding_inputs.assert_called_once_with(
            [{"text": "hello world"}], return_tensors="mlx"
        )
        mock_generate.assert_not_called()
        assert result.embeddings[0] == pytest.approx([0.1, 0.2], abs=1e-5)

    def test_custom_processor_eager_path_bypasses_generate(self):
        """Custom embedding processors should bypass mlx_embeddings.generate()."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.3, 0.4, 0.5]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None
        model.model = MagicMock(return_value=mock_outputs)

        processor = MagicMock(spec=[])
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[4, 5, 6]]),
                "attention_mask": mx.array([[1, 1, 1]]),
            }
        )
        model.processor = processor

        with patch("mlx_embeddings.generate") as mock_generate:
            result = model.embed(["hello world"])

        processor.prepare_embedding_inputs.assert_called_once_with(
            [{"text": "hello world"}], return_tensors="mlx"
        )
        mock_generate.assert_not_called()
        model.model.assert_called_once()
        assert result.embeddings[0] == pytest.approx([0.3, 0.4, 0.5], abs=1e-5)

    def test_custom_processor_eager_path_remaps_input_ids_for_inputs_signature(self):
        """Models that accept `inputs` instead of `input_ids` should still work."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        class InputsOnlyModel:
            def __call__(self, inputs, attention_mask=None):
                assert inputs.tolist() == [[4, 5, 6]]
                assert attention_mask.tolist() == [[1, 1, 1]]

                outputs = MagicMock(spec=[])
                outputs.text_embeds = mx.array([[0.7, 0.8, 0.9]])
                outputs.pooler_output = None
                outputs.last_hidden_state = None
                return outputs

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = InputsOnlyModel()
        model._detect_input_key_remapping()

        processor = MagicMock(spec=[])
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[4, 5, 6]]),
                "attention_mask": mx.array([[1, 1, 1]]),
            }
        )
        model.processor = processor

        with patch("mlx_embeddings.generate") as mock_generate:
            result = model.embed(["hello world"])

        mock_generate.assert_not_called()
        assert result.embeddings[0] == pytest.approx([0.7, 0.8, 0.9], abs=1e-5)

    def test_custom_processor_receives_valid_image_items_unchanged(self):
        """Custom processors should receive validated data URI strings unchanged."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.3, 0.4, 0.5]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None
        model.model = MagicMock(return_value=mock_outputs)

        processor = MagicMock(spec=[])
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[4, 5, 6]]),
                "attention_mask": mx.array([[1, 1, 1]]),
            }
        )
        model.processor = processor

        inputs = [
            {"text": "hello"},
            {"image": IMAGE_DATA_URI},
            {
                "text": "hello",
                "image": IMAGE_DATA_URI,
            },
        ]
        result = model.embed(inputs)

        processor.prepare_embedding_inputs.assert_called_once_with(
            inputs, return_tensors="mlx"
        )
        assert result.embeddings[0] == pytest.approx([0.3, 0.4, 0.5], abs=1e-5)

    def test_prompt_is_the_item_instruction_for_qwen3_vl_processor(self):
        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.3, 0.4, 0.5]] * 2)
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None
        model.model = MagicMock(return_value=mock_outputs)

        processor = MagicMock(spec=[])
        processor.default_embedding_instruction = "Represent the user's input."
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[4, 5, 6]] * 2),
                "attention_mask": mx.array([[1, 1, 1]] * 2),
            }
        )
        model.processor = processor

        model.embed(
            [{"text": "hello"}, {"image": IMAGE_DATA_URI}], prompt="Find the doc."
        )

        processor.prepare_embedding_inputs.assert_called_once_with(
            [
                {"text": "hello", "instruction": "Find the doc."},
                {"image": IMAGE_DATA_URI, "instruction": "Find the doc."},
            ],
            return_tensors="mlx",
        )

    def test_reads_sentence_transformers_prompts(self, tmp_path):
        (tmp_path / "config_sentence_transformers.json").write_text(
            json.dumps({"prompts": {"web_search_query": "Q: "}})
        )

        assert MLXEmbeddingModel(str(tmp_path)).prompts == {"web_search_query": "Q: "}
        assert MLXEmbeddingModel(str(tmp_path / "missing")).prompts == {}

    def test_custom_processor_rejects_remote_image_url(self):
        """Image embedding refs reject remote URLs before processor handling."""
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = MagicMock()
        model.processor = MagicMock(spec=[])

        with pytest.raises(InvalidRequestError):
            model.embed([{"image": "https://example.com/image.jpg"}])

    def test_custom_processor_counts_image_only_tokens_from_prepared_inputs(self):
        """Image-only custom processor inputs should contribute to usage stats."""
        import mlx.core as mx
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None

        mock_outputs = MagicMock(spec=[])
        mock_outputs.text_embeds = mx.array([[0.3, 0.4, 0.5]])
        mock_outputs.pooler_output = None
        mock_outputs.last_hidden_state = None
        model.model = MagicMock(return_value=mock_outputs)

        processor = MagicMock(spec=[])
        processor.prepare_embedding_inputs = MagicMock(
            return_value={
                "input_ids": mx.array([[11, 12, 13, 14]]),
                "attention_mask": mx.array([[1, 1, 1, 1]]),
            }
        )
        model.processor = processor

        result = model.embed([{"image": IMAGE_DATA_URI}])

        assert result.total_tokens == 4

    def test_standard_processor_rejects_image_inputs(self):
        """Standard text embedding processors should reject image items."""
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._is_compiled = False
        model._compiled_embed = None
        model.model = MagicMock()
        model.processor = MagicMock()

        with pytest.raises(ValueError, match="does not support image inputs"):
            model.embed([{"image": IMAGE_DATA_URI}])

    def test_standard_processor_rejects_video_inputs(self):
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model.model = MagicMock()
        model.processor = MagicMock()

        with (
            patch("omlx.models.embedding._decode_video_frames") as decode,
            pytest.raises(ValueError, match="does not support video inputs"),
        ):
            model.embed([{"video": VIDEO_DATA_URI}])

        decode.assert_not_called()

    def test_close_releases_compiled_model_and_processor_resources(self):
        """close() should drop wrapper references before clearing MLX caches."""
        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel("test-model")
        model.model = MagicMock()
        model.processor = MagicMock()
        model._loaded = True
        model._hidden_size = 384
        model._using_native = False
        model._is_compiled = True
        model._compiled_embed = MagicMock()
        model._remap_input_ids_to_inputs = True

        with patch("omlx.models.embedding.gc.collect") as collect, patch(
            "omlx.models.embedding.mx"
        ) as mock_mx:
            model.close()

        assert model.model is None
        assert model.processor is None
        assert model._compiled_embed is None
        assert model._loaded is False
        assert model._hidden_size is None
        assert model._using_native is False
        assert model._is_compiled is False
        assert model._remap_input_ids_to_inputs is False
        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()
        assert collect.call_count == 2


class TestEmbeddingEngine:
    """Tests for EmbeddingEngine."""

    def test_engine_lifecycle(self):
        """Test engine start and stop lifecycle."""
        import asyncio
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        # Mock the MLXEmbeddingModel
        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel:
            mock_model = MagicMock()
            mock_model.hidden_size = 384
            MockModel.return_value = mock_model

            asyncio.run(engine.start())

            MockModel.assert_called_once_with(
                "test-model",
                trust_remote_code=False,
                audio_enabled=False,
                audio_max_seconds=None,
            )
            mock_model.load.assert_called_once()

            asyncio.run(engine.stop())
            mock_model.close.assert_called_once()
            assert engine._model is None

    def test_engine_embed(self):
        """Test embedding generation through engine."""
        import asyncio
        from omlx.engine.embedding import EmbeddingEngine
        from omlx.models.embedding import EmbeddingOutput

        engine = EmbeddingEngine("test-model")

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel:
            mock_model = MagicMock()
            mock_model.embed.return_value = EmbeddingOutput(
                embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                total_tokens=10,
                dimensions=3,
            )
            MockModel.return_value = mock_model

            asyncio.run(engine.start())
            result = asyncio.run(engine.embed(["Hello", "World"]))

            assert len(result.embeddings) == 2
            assert result.total_tokens == 10
            assert result.dimensions == 3

    def test_engine_not_started_raises_error(self):
        """Test that embed raises error if engine not started."""
        import asyncio
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        with pytest.raises(RuntimeError, match="Engine not started"):
            asyncio.run(engine.embed(["Hello"]))

    def test_engine_embed_groups_by_length_and_restores_caller_order(self):
        """A batch pads to its longest member, so inputs are embedded length-sorted.

        The caller's order must survive that: every embedding comes back on the
        input it was produced from, or a document silently receives its
        neighbour's vector.
        """
        import asyncio

        from omlx.engine.embedding import EmbeddingEngine
        from omlx.models.embedding import EmbeddingOutput

        texts = ["cccc", "a", "eeeeeeee", "bb", "dddddd", "a", "", "fffffffffff"]
        seen_batches = []

        def fake_embed(inputs, **kwargs):
            seen_batches.append(list(inputs))
            # the vector identifies the text it was produced from
            return EmbeddingOutput(
                embeddings=[[float(len(t))] for t in inputs],
                total_tokens=sum(len(t) for t in inputs),
                dimensions=1,
            )

        engine = EmbeddingEngine("test-model")
        mock_model = MagicMock()
        mock_model.embed.side_effect = fake_embed
        engine._model = mock_model
        engine._batch_size = 3

        output = asyncio.run(engine.embed(texts))

        assert [v[0] for v in output.embeddings] == [float(len(t)) for t in texts]

        embedded = [t for batch in seen_batches for t in batch]
        assert sorted(embedded, key=len) == embedded
        assert sorted(embedded) == sorted(texts)

    def test_engine_get_stats(self):
        """Test engine statistics."""
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        stats = engine.get_stats()
        assert stats["model_name"] == "test-model"
        assert stats["loaded"] is False

    def test_engine_uses_scheduler_embedding_batch_size(self):
        """Embedding chunk size should follow shared scheduler config."""
        from omlx.engine.embedding import EmbeddingEngine
        from omlx.scheduler import SchedulerConfig

        engine = EmbeddingEngine(
            "test-model",
            scheduler_config=SchedulerConfig(
                completion_batch_size=6,
                embedding_batch_size=4,
            ),
        )

        assert engine.get_stats()["batch_size"] == 4

    def test_engine_ignores_scheduler_completion_batch_size(self):
        """Completion batching should not affect embedding forward chunks."""
        from omlx.engine.embedding import EmbeddingEngine
        from omlx.scheduler import SchedulerConfig

        engine = EmbeddingEngine(
            "test-model",
            scheduler_config=SchedulerConfig(completion_batch_size=6),
        )

        assert engine.get_stats()["batch_size"] == 32

    def test_engine_preserves_positional_batch_size_argument(self):
        """Keep EmbeddingEngine(model, trust_remote_code, batch_size) working."""
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model", False, 3)

        assert engine.get_stats()["batch_size"] == 3

    def test_engine_get_model_info_not_loaded(self):
        """Test get_model_info when model is not loaded."""
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        info = engine.get_model_info()
        assert info["loaded"] is False
        assert info["model_name"] == "test-model"

    def test_engine_repr(self):
        """Test engine string representation."""
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        repr_str = repr(engine)
        assert "test-model" in repr_str
        assert "stopped" in repr_str

    def test_engine_properties(self):
        """Test engine property accessors."""
        import asyncio
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine("test-model")

        # Not loaded
        assert engine.processor is None
        assert engine.hidden_size is None

        # After loading
        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel:
            mock_model = MagicMock()
            mock_model.processor = MagicMock()
            mock_model.hidden_size = 384
            MockModel.return_value = mock_model

            asyncio.run(engine.start())

            assert engine.processor is mock_model.processor
            assert engine.hidden_size == 384

    def test_engine_clears_metal_cache_after_embed(self):
        """Metal cache should be cleared after every embed request (#684)."""
        engine = EmbeddingEngine("test-model")

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel, \
             patch("omlx.engine.embedding.mx") as mock_mx:
            mock_model = MagicMock()
            mock_model.embed.return_value = EmbeddingOutput(
                embeddings=[[0.1, 0.2]],
                total_tokens=5,
                dimensions=2,
            )
            MockModel.return_value = mock_model

            asyncio.run(engine.start())
            asyncio.run(engine.embed(["Hello"]))

            mock_mx.synchronize.assert_called_once()
            mock_mx.clear_cache.assert_called_once()

    def test_engine_clears_metal_cache_per_concurrent_request(self):
        """Cache clear must fire per request even under concurrency (#684 regression).

        The earlier fix gated the clear on `_active_count == 0`, which never
        triggered under steady concurrent RAG indexing loads. This asserts
        every request clears, not just the last one.
        """
        engine = EmbeddingEngine("test-model")
        concurrency = 4

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel, \
             patch("omlx.engine.embedding.mx") as mock_mx:
            mock_model = MagicMock()
            mock_model.embed.return_value = EmbeddingOutput(
                embeddings=[[0.1, 0.2]],
                total_tokens=5,
                dimensions=2,
            )
            MockModel.return_value = mock_model

            async def run_concurrent():
                await engine.start()
                await asyncio.gather(
                    *(engine.embed([f"text-{i}"]) for i in range(concurrency))
                )

            asyncio.run(run_concurrent())

            assert mock_mx.synchronize.call_count == concurrency
            assert mock_mx.clear_cache.call_count == concurrency

    def test_engine_chunks_large_embedding_requests_and_clears_each_chunk(self):
        """Large embedding requests should not hold the whole batch in MLX memory."""
        engine = EmbeddingEngine("test-model", batch_size=2)

        def embed_side_effect(inputs, **kwargs):
            return EmbeddingOutput(
                embeddings=[[float(text.rsplit("-", 1)[-1])] for text in inputs],
                total_tokens=len(inputs),
                dimensions=1,
            )

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel, \
             patch("omlx.engine.embedding.mx") as mock_mx:
            mock_model = MagicMock()
            mock_model.embed.side_effect = embed_side_effect
            MockModel.return_value = mock_model

            asyncio.run(engine.start())
            result = asyncio.run(
                engine.embed([f"text-{i}" for i in range(5)])
            )

            assert result.embeddings == [[0.0], [1.0], [2.0], [3.0], [4.0]]
            assert result.total_tokens == 5
            assert result.dimensions == 1
            assert [
                call.kwargs["inputs"] for call in mock_model.embed.call_args_list
            ] == [
                ["text-0", "text-1"],
                ["text-2", "text-3"],
                ["text-4"],
            ]
            assert mock_mx.synchronize.call_count == 3
            assert mock_mx.clear_cache.call_count == 3

    def test_engine_snapshots_batch_size_per_request(self):
        """Live batch-size updates must not skip or duplicate active request inputs."""
        engine = EmbeddingEngine("test-model", batch_size=2)
        observed_batches = []

        def embed_side_effect(inputs, **kwargs):
            observed_batches.append(list(inputs))
            if len(observed_batches) == 1:
                engine._batch_size = 1
            return EmbeddingOutput(
                embeddings=[[float(text.rsplit("-", 1)[-1])] for text in inputs],
                total_tokens=len(inputs),
                dimensions=1,
            )

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel, \
             patch("omlx.engine.embedding.mx"):
            mock_model = MagicMock()
            mock_model.embed.side_effect = embed_side_effect
            MockModel.return_value = mock_model

            asyncio.run(engine.start())
            result = asyncio.run(
                engine.embed([f"text-{i}" for i in range(5)])
            )

            assert result.embeddings == [[0.0], [1.0], [2.0], [3.0], [4.0]]
            assert observed_batches == [
                ["text-0", "text-1"],
                ["text-2", "text-3"],
                ["text-4"],
            ]

    def test_concurrent_large_embedding_requests_interleave_between_chunks(self):
        """One large embedding request should not monopolize the MLX executor."""
        engine = EmbeddingEngine("test-model", batch_size=2)
        observed_chunks = []
        observed_lock = threading.Lock()

        def embed_side_effect(inputs, **kwargs):
            time.sleep(0.01)
            with observed_lock:
                observed_chunks.append(tuple(inputs))
            return EmbeddingOutput(
                embeddings=[[float(text.rsplit("-", 1)[-1])] for text in inputs],
                total_tokens=len(inputs),
                dimensions=1,
            )

        with patch("omlx.engine.embedding.MLXEmbeddingModel") as MockModel, \
             patch("omlx.engine.embedding.mx"):
            mock_model = MagicMock()
            mock_model.embed.side_effect = embed_side_effect
            MockModel.return_value = mock_model

            async def run_concurrent():
                await engine.start()
                return await asyncio.gather(
                    engine.embed([f"a-{i}" for i in range(4)]),
                    engine.embed([f"b-{i}" for i in range(4)]),
                )

            first, second = asyncio.run(run_concurrent())

            assert [row[0] for row in first.embeddings] == [0.0, 1.0, 2.0, 3.0]
            assert [row[0] for row in second.embeddings] == [0.0, 1.0, 2.0, 3.0]
            assert observed_chunks == [
                ("a-0", "a-1"),
                ("b-0", "b-1"),
                ("a-2", "a-3"),
                ("b-2", "b-3"),
            ]


class TestEmbeddingModelsPydantic:
    """Additional Pydantic model tests."""

    def test_embedding_request_defaults(self):
        """Test EmbeddingRequest default values."""
        request = EmbeddingRequest(input="test", model="model-name")

        assert request.encoding_format == "float"
        assert request.dimensions is None
        assert request.max_length is None
        assert request.truncation is True

    def test_embedding_data_defaults(self):
        """Test EmbeddingData default values."""
        data = EmbeddingData(index=0, embedding=[0.1])

        assert data.object == "embedding"

    def test_embedding_response_defaults(self):
        """Test EmbeddingResponse default values."""
        response = EmbeddingResponse(
            data=[],
            model="test",
            usage=EmbeddingUsage(prompt_tokens=0, total_tokens=0)
        )

        assert response.object == "list"

    def test_embedding_request_validation(self):
        """Test EmbeddingRequest validation."""
        # Valid with string input
        request = EmbeddingRequest(input="test", model="model")
        assert request.input == "test"

        # Valid with list input
        request = EmbeddingRequest(input=["a", "b"], model="model")
        assert request.input == ["a", "b"]

        request = EmbeddingRequest(
            items=[EmbeddingInputItem(text="test")], model="model"
        )
        assert request.items[0].text == "test"

    def test_embedding_data_accepts_string_embedding(self):
        """Test EmbeddingData accepts string (base64) embedding."""
        data = EmbeddingData(index=0, embedding="base64string")
        assert data.embedding == "base64string"


@pytest.mark.slow
class TestEmbeddingIntegration:
    """Integration tests requiring actual model loading.

    These tests are marked as slow and require mlx-embeddings to be installed.
    """

    def test_real_embedding_generation(self):
        """Test embedding generation with a real model.

        This test requires a small embedding model to be available.
        Skip if mlx-embeddings is not installed.
        """
        import asyncio
        pytest.importorskip("mlx_embeddings")

        from omlx.engine.embedding import EmbeddingEngine

        # Use a small model for testing
        # This model should be available or downloaded from HuggingFace
        model_name = "mlx-community/all-MiniLM-L6-v2-4bit"

        try:
            engine = EmbeddingEngine(model_name)
            asyncio.run(engine.start())

            result = asyncio.run(engine.embed(["Hello, world!", "How are you?"]))

            # Verify structure
            assert len(result.embeddings) == 2
            assert result.dimensions == 384  # MiniLM-L6-v2 has 384 dims
            assert result.total_tokens > 0

            # Verify embedding values are reasonable (normalized)
            for emb in result.embeddings:
                norm = math.sqrt(sum(x * x for x in emb))
                assert abs(norm - 1.0) < 0.01  # Should be approximately unit length

            asyncio.run(engine.stop())

        except Exception as e:
            pytest.skip(f"Could not load model: {e}")


class TestNativeEmbeddingLoading:
    """Tests for native embedding model loading (without mlx-embeddings)."""

    class MockNativeTokenizer:
        """Minimal tokenizer used only by native-loading tests."""

        def __init__(self, vocab_size: int = 30522):
            self.vocab_size = max(vocab_size, 16)

        def encode(self, text: str, add_special_tokens: bool = True):
            tokens = [abs(hash(token)) % (self.vocab_size - 3) + 3 for token in text.split()]
            if add_special_tokens:
                return [101, *tokens, 102]
            return tokens

        def __call__(
            self,
            texts,
            *,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        ):
            del truncation, return_tensors
            encoded = [self.encode(text, add_special_tokens=True)[:max_length] for text in texts]
            target_len = max(len(ids) for ids in encoded) if padding and encoded else 0
            input_ids = []
            attention_mask = []
            for ids in encoded:
                pad_len = max(target_len - len(ids), 0)
                input_ids.append(ids + [0] * pad_len)
                attention_mask.append([1] * len(ids) + [0] * pad_len)
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _write_full_native_checkpoint(self, tmp_path, config):
        """Write a complete native checkpoint for a small embedding model."""
        from mlx.utils import tree_flatten
        from omlx.models.xlm_roberta import Model, ModelArgs
        from safetensors.numpy import save_file

        model_config = ModelArgs(**config)
        model = Model(model_config)
        weights = {name: np.array(value) for name, value in tree_flatten(model.parameters())}
        save_file(weights, str(tmp_path / "model.safetensors"))

    def test_load_native_bert_model(self, tmp_path):
        """Test native loading of BERT embedding model."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from safetensors.numpy import save_file

        # Create minimal BERT model structure
        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 384,
            "num_hidden_layers": 6,
            "vocab_size": 30522,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512,
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))

        vocab_size = 30522
        save_file(
            {"embeddings.word_embeddings.weight": np.zeros((1, 1), dtype=np.float32)},
            str(tmp_path / "model.safetensors"),
        )

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=vocab_size)
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ) as mock_from_pretrained, patch(
            "omlx.models.embedding.MLXEmbeddingModel._validate_native_weights",
            return_value=None,
        ) as mock_validate_weights, patch(
            "omlx.models.xlm_roberta.Model.load_weights",
            return_value=None,
        ) as mock_load_weights:
            result = model._load_native()

        assert result is True
        assert model._loaded is True
        assert model._using_native is True
        mock_from_pretrained.assert_called()
        mock_validate_weights.assert_called_once()
        assert mock_load_weights.call_args.kwargs["strict"] is False

    def test_load_native_xlm_roberta_model(self, tmp_path):
        """Test native loading of XLMRoBERTa embedding model."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from safetensors.numpy import save_file

        config = {
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaModel"],
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 66,
            "attention_probs_dropout_prob": 0.1,
            "hidden_dropout_prob": 0.1,
            "pad_token_id": 1,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))

        vocab_size = 64
        save_file(
            {"embeddings.word_embeddings.weight": np.zeros((1, 1), dtype=np.float32)},
            str(tmp_path / "model.safetensors"),
        )

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=vocab_size)
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ) as mock_from_pretrained, patch(
            "omlx.models.embedding.MLXEmbeddingModel._validate_native_weights",
            return_value=None,
        ) as mock_validate_weights, patch(
            "omlx.models.xlm_roberta.Model.load_weights",
            return_value=None,
        ) as mock_load_weights:
            result = model._load_native()

        assert result is True
        assert model._loaded is True
        assert model._using_native is True
        mock_from_pretrained.assert_called()
        mock_validate_weights.assert_called_once()
        assert mock_load_weights.call_args.kwargs["strict"] is False

    def test_load_native_supports_bfloat16_safetensors(self, tmp_path):
        """Native embedding load must not route bf16 safetensors through NumPy."""
        import mlx.core as mx

        config = {
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaModel"],
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "vocab_size": 16,
            "num_attention_heads": 1,
            "intermediate_size": 8,
            "max_position_embeddings": 8,
            "attention_probs_dropout_prob": 0.0,
            "hidden_dropout_prob": 0.0,
            "pad_token_id": 1,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {
                "embeddings.word_embeddings.weight": mx.ones(
                    (16, 4), dtype=mx.bfloat16
                )
            },
        )

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=config["vocab_size"])
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ), patch(
            "omlx.models.embedding.MLXEmbeddingModel._validate_native_weights",
            return_value=None,
        ) as mock_validate_weights, patch(
            "omlx.models.xlm_roberta.Model.load_weights",
            return_value=None,
        ) as mock_load_weights:
            result = model._load_native()

        assert result is True
        mock_validate_weights.assert_called_once()
        loaded_weights = dict(mock_load_weights.call_args.args[0])
        assert loaded_weights["embeddings.word_embeddings.weight"].dtype == mx.bfloat16

    def test_load_native_rejects_missing_required_weights(self, tmp_path):
        """Native loading must fail when core transformer weights are missing."""
        from safetensors.numpy import save_file

        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))

        save_file(
            {"embeddings.word_embeddings.weight": np.random.randn(64, 32).astype(np.float32)},
            str(tmp_path / "model.safetensors"),
        )

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=64)
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ):
            result = model._load_native()

        assert result is False
        assert model._loaded is False

    def test_load_native_rejects_shape_mismatches(self, tmp_path):
        """Native loading must fail when a required weight shape is incompatible."""
        from safetensors.numpy import save_file

        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))

        self._write_full_native_checkpoint(tmp_path, config)

        from safetensors import safe_open

        weights = {}
        with safe_open(tmp_path / "model.safetensors", framework="mlx") as f:
            for key in f.keys():
                weights[key] = np.array(f.get_tensor(key))

        weights["embeddings.word_embeddings.weight"] = np.random.randn(65, 32).astype(
            np.float32
        )
        save_file(weights, str(tmp_path / "model.safetensors"))

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=64)
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ):
            result = model._load_native()

        assert result is False
        assert model._loaded is False

    def test_native_embed_tokenizes_with_tokenizer_call(self, tmp_path):
        """transformers tokenizers expose a Rust _tokenizer that must stay unused."""
        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 128,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "attention_probs_dropout_prob": 0.0,
            "hidden_dropout_prob": 0.0,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        self._write_full_native_checkpoint(tmp_path, config)

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=config["vocab_size"])
        with patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
        ):
            model.load()
            expected = model.embed(["hello world"]).embeddings
            # Its encode() would apply tokenizer.json padding as real tokens.
            tokenizer._tokenizer = object()
            assert model.embed(["hello world"]).embeddings == expected

    def test_position_ids_follow_bert_and_roberta_numbering(self):
        """BERT positions start at 0; XLM-R positions start after padding_idx."""
        import mlx.core as mx
        from omlx.models.xlm_roberta import Model, ModelArgs

        input_ids = mx.array([[5, 6, 7, 8]])
        common = dict(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            vocab_size=16,
        )
        cases = (
            ("bert", 0, 512, [0, 1, 2, 3], 512),
            ("xlm-roberta", 1, 8194, [2, 3, 4, 5], 8192),
        )
        for model_type, pad_token_id, table, positions, max_input in cases:
            model = Model(
                ModelArgs(
                    model_type=model_type,
                    pad_token_id=pad_token_id,
                    max_position_embeddings=table,
                    **common,
                )
            )
            model.train(False)
            expected = model.embeddings(input_ids, position_ids=mx.array([positions]))

            assert mx.array_equal(model.embeddings(input_ids), expected).item()
            assert model.max_input_length == max_input

    def test_load_native_falls_back_for_unknown_arch(self, tmp_path):
        """Test that native loading returns False for unsupported architectures."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))

        # Create config with unknown embedding architecture
        config = {
            "model_type": "custom-embedding",
            "architectures": ["CustomEmbeddingModel"],
            "hidden_size": 512,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        result = model._load_native()
        assert result is False
        assert model._loaded is False

    def test_embed_produces_normalized_vectors(self, tmp_path):
        """Test that embed produces L2-normalized embedding vectors."""
        import sys, math
        sys.path.insert(0, str(Path(__file__).parent.parent))

        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 1000,
            "num_attention_heads": 4,
            "intermediate_size": 512,
            "max_position_embeddings": 512,
            "attention_probs_dropout_prob": 0.0,
            "hidden_dropout_prob": 0.0,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        vocab_size = config["vocab_size"]

        self._write_full_native_checkpoint(tmp_path, config)

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockNativeTokenizer(vocab_size=vocab_size)
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ):
            model.load()
            output = model.embed(["hello world"])

        # Check normalization
        emb = output.embeddings[0]
        norm = math.sqrt(sum(x * x for x in emb))
        assert abs(norm - 1.0) < 0.01, f"Embedding not normalized: norm={norm}"

    def test_xlm_roberta_sdpa_attention_matches_eager(self):
        """The fused attention path must match the eager path on padded rows."""
        import mlx.core as mx
        from omlx.models.xlm_roberta import Model, ModelArgs

        model = Model(
            ModelArgs(
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=64,
                vocab_size=100,
                max_position_embeddings=40,
            )
        )
        model.train(False)
        input_ids = mx.array([[0, 5, 6, 7, 8, 2], [0, 9, 2, 1, 1, 1]])
        attention_mask = mx.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])

        fused = model(input_ids, attention_mask=attention_mask)
        # output_attentions needs the probabilities, so it keeps the eager path.
        eager = model(input_ids, attention_mask=attention_mask, output_attentions=True)

        assert mx.allclose(
            fused.last_hidden_state, eager.last_hidden_state, atol=1e-5
        ).item()

    def test_embed_batches_long_inputs_in_input_order(self, tmp_path):
        """Token-budget batches must match single-input vectors in input order."""
        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "vocab_size": 128,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "attention_probs_dropout_prob": 0.0,
            "hidden_dropout_prob": 0.0,
            "pad_token_id": 0,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        self._write_full_native_checkpoint(tmp_path, config)

        from omlx.models.embedding import MLXEmbeddingModel

        model = MLXEmbeddingModel(str(tmp_path))
        texts = ["w " * 40, "a b", "x " * 20, "c d e"]
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=self.MockNativeTokenizer(vocab_size=config["vocab_size"]),
        ):
            model.load()
            singles = [model.embed([text], max_length=64) for text in texts]

            shapes = []
            forward = model.model

            def recording_forward(**kwargs):
                shapes.append(kwargs["input_ids"].shape)
                return forward(**kwargs)

            model.model = recording_forward
            with patch("omlx.models.embedding.ENCODER_BATCH_TOKEN_BUDGET", 48):
                batched = model.embed(texts, max_length=512)

        assert len(shapes) == 3
        assert all(batch * width <= 48 for batch, width in shapes)
        for got, single in zip(batched.embeddings, singles):
            assert got == pytest.approx(single.embeddings[0], abs=1e-5)
        assert batched.total_tokens == sum(single.total_tokens for single in singles)

    def test_token_budget_batches_splits_outliers_and_keeps_uniform(self):
        budget = ENCODER_BATCH_TOKEN_BUDGET
        assert token_budget_batches([320, 379, 623, 8192], budget) == [
            [0, 1, 2],
            [3],
        ]
        assert token_budget_batches([1500] * 8 + [2900], budget) == [
            list(range(8)),
            [8],
        ]
        assert len(token_budget_batches([400 + i * 23 for i in range(16)], budget)) == 1
        assert token_budget_batches([8, 12, 24], budget) == [[0, 1, 2]]
        assert token_budget_batches([50000], budget) == [[0]]
        assert token_budget_batches([0, 2000], budget) == [[0, 1]]
        assert token_budget_batches([0] * 14 + [500, 2000], budget) == [
            list(range(15)),
            [15],
        ]

        skewed = [8192, 320, 50, 2000, 623, 379, 100, 100]
        batches = token_budget_batches(skewed, budget)
        assert sorted(i for b in batches for i in b) == list(range(len(skewed)))
        assert all(
            len(b) * max(skewed[i] for i in b) <= budget
            for b in batches
            if len(b) > 1
        )

    def test_embed_splits_skewed_batch_within_token_budget(self):
        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._using_native = True
        model._is_compiled = False
        model._pooling_mode = "mean"
        model.processor = self.MockNativeTokenizer(vocab_size=128)

        shapes = []

        def fake_model(input_ids, attention_mask):
            shapes.append(input_ids.shape)
            lengths = attention_mask.sum(axis=1, keepdims=True).astype(mx.float32)
            # Encode each row's unpadded length and a constant so vectors stay
            # distinct after L2 normalization.
            row_vec = mx.concatenate([lengths, mx.ones_like(lengths)], axis=1)
            hidden = mx.broadcast_to(
                row_vec[:, None, :], (input_ids.shape[0], input_ids.shape[1], 2)
            )
            return SimpleNamespace(last_hidden_state=hidden)

        model.model = fake_model
        # MockNativeTokenizer adds BOS and EOS, so lengths are [8192, 320, 623, 379]
        # and 4 * 8192 == 32768 == ENCODER_BATCH_TOKEN_BUDGET.
        texts = ["w " * 8190, "x " * 318, "y " * 621, "z " * 377]
        singles = [model.embed([text], max_length=8192) for text in texts]
        shapes.clear()

        batched = model.embed(texts, max_length=8192)

        assert shapes == [(3, 623), (1, 8192)]
        for got, single in zip(batched.embeddings, singles):
            assert got == pytest.approx(single.embeddings[0], abs=1e-5)
        assert batched.total_tokens == 8192 + 320 + 623 + 379

    @pytest.mark.parametrize(
        ("length", "max_length", "truncation", "expected_shapes"),
        [
            (2000, 8192, True, [(2, 2000)]),
            (16384, 512, False, [(2, 16384)]),
            (16385, 512, False, [(1, 1), (1, 16385)]),
        ],
    )
    def test_embed_empty_string_with_long_text_within_token_budget(
        self, length, max_length, truncation, expected_shapes
    ):
        class NoSpecialTokensTokenizer:
            def __call__(
                self,
                texts,
                *,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            ):
                del return_tensors
                encoded = [[5] * len(text.split()) for text in texts]
                if truncation:
                    encoded = [ids[:max_length] for ids in encoded]
                if not padding:
                    return {"input_ids": encoded}
                width = max_length if padding == "max_length" else max(map(len, encoded))
                return {
                    "input_ids": [ids + [3] * (width - len(ids)) for ids in encoded],
                    "attention_mask": [
                        [1] * len(ids) + [0] * (width - len(ids)) for ids in encoded
                    ],
                }

        model = MLXEmbeddingModel("test-model")
        model._loaded = True
        model._using_native = True
        model._is_compiled = False
        model._pooling_mode = "lasttoken"
        model.processor = NoSpecialTokensTokenizer()
        shapes = []

        def fake_model(input_ids, attention_mask):
            shapes.append(input_ids.shape)
            hidden = mx.stack([input_ids == 3, input_ids == 5], axis=-1).astype(mx.float32)
            return SimpleNamespace(last_hidden_state=hidden)

        model.model = fake_model
        output = model.embed(["w " * length, ""], max_length=max_length, truncation=truncation)

        assert shapes == expected_shapes
        assert output.embeddings == [[0.0, 1.0], [1.0, 0.0]]
        assert output.total_tokens == length


class TestGetEmbeddingMaxLength:
    """The server helper that resolves the per-request embedding token cap."""

    def test_request_override_wins(self):
        from omlx import server

        with patch.object(server, "get_max_context_window", return_value=32768):
            assert server.get_embedding_max_length("m", 4096) == 4096

    def test_uses_configured_context_window(self):
        from omlx import server

        with patch.object(server, "get_max_context_window", return_value=32768):
            assert server.get_embedding_max_length("m", None) == 32768

    def test_returns_none_without_window_so_model_resolves(self):
        # No request override and no configured window: defer to the model's
        # own context-length resolution instead of a hard 512 cap (#1687).
        from omlx import server

        with patch.object(server, "get_max_context_window", return_value=None):
            assert server.get_embedding_max_length("m", None) is None


class TestEmbeddingsEndpointPrompt:
    @staticmethod
    def _post(body: dict, settings: ModelSettings | None = None):
        engine = MagicMock()
        engine.prompts = {"web_search_query": "W: "}
        engine.embed = AsyncMock(
            return_value=EmbeddingOutput(
                embeddings=[[0.1, 0.2]], total_tokens=2, dimensions=2
            )
        )

        @asynccontextmanager
        async def _acquire(_model, _http_request):
            yield engine

        with (
            patch("omlx.server._server_state", ServerState()),
            patch("omlx.server.get_embedding_engine", AsyncMock(return_value=engine)),
            patch("omlx.server.acquire_embedding_engine", _acquire),
            patch("omlx.server.get_embedding_max_length", return_value=512),
            patch("omlx.server.resolve_model_id", return_value="emb"),
            patch("omlx.server.get_server_metrics", return_value=MagicMock()),
            patch("omlx.server.get_model_settings_for_request", return_value=settings),
        ):
            response = TestClient(app).post(
                "/v1/embeddings", json={"model": "emb", "input": "hi", **body}
            )
        return response, engine.embed

    def test_query_input_type_uses_model_setting(self):
        settings = ModelSettings(embedding_query_prompt="Q: ")

        response, embed = self._post({"input_type": "query"}, settings)

        assert response.status_code == 200
        assert embed.call_args.kwargs["prompt"] == "Q: "

    def test_prompt_name_reads_model_prompts(self):
        response, embed = self._post({"prompt_name": "web_search_query"})

        assert response.status_code == 200
        assert embed.call_args.kwargs["prompt"] == "W: "

        response, embed = self._post({"prompt_name": "sts_query"})

        assert response.status_code == 400
        embed.assert_not_awaited()


class TestNativeQwen2Embedding:
    """Native Qwen2-decoder embedding adapter (jina-code / gte-Qwen2; #686)."""

    # Tiny Qwen2 config exercising grouped-query attention (4 heads / 2 kv).
    _CONFIG = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "vocab_size": 128,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }

    class MockQwen2Tokenizer:
        """Right-padding tokenizer mirroring the native-path encode contract."""

        def __init__(self, vocab_size: int):
            self.vocab_size = vocab_size

        def encode(self, text: str, add_special_tokens: bool = True):
            return [abs(hash(token)) % self.vocab_size for token in text.split()] or [1]

        def __call__(
            self,
            texts,
            *,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        ):
            del truncation, return_tensors
            encoded = [self.encode(t)[:max_length] for t in texts]
            target = max((len(ids) for ids in encoded), default=0) if padding else 0
            input_ids, attention_mask = [], []
            for ids in encoded:
                pad = max(target - len(ids), 0)
                input_ids.append(ids + [0] * pad)
                attention_mask.append([1] * len(ids) + [0] * pad)
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _write_full_qwen2_checkpoint(self, tmp_path, config):
        """Write a complete native Qwen2 checkpoint from the adapter's own params."""
        from mlx.utils import tree_flatten
        from omlx.models.qwen2_embedding import Model, ModelArgs
        from safetensors.numpy import save_file

        model = Model(ModelArgs(**config))
        weights = {
            name: np.array(value) for name, value in tree_flatten(model.parameters())
        }
        save_file(weights, str(tmp_path / "model.safetensors"))

    def _load(self, tmp_path):
        from omlx.models.embedding import MLXEmbeddingModel

        (tmp_path / "config.json").write_text(json.dumps(self._CONFIG))
        self._write_full_qwen2_checkpoint(tmp_path, self._CONFIG)

        model = MLXEmbeddingModel(str(tmp_path))
        tokenizer = self.MockQwen2Tokenizer(vocab_size=self._CONFIG["vocab_size"])
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ):
            model.load()
        return model

    def test_load_native_qwen2_takes_native_path(self, tmp_path):
        """Qwen2ForCausalLM routes through the native adapter, not mlx-embeddings."""
        model = self._load(tmp_path)
        assert model._using_native is True
        assert model._hidden_size == self._CONFIG["hidden_size"]
        # The adapter, not the qwen3/mlx-embeddings fallback.
        from omlx.models.qwen2_embedding import Model as Qwen2EmbeddingModel

        assert isinstance(model.model, Qwen2EmbeddingModel)

    def test_qwen2_embed_shape_and_normalized(self, tmp_path):
        """embed() returns one L2-normalized vector per input at the model dim."""
        model = self._load(tmp_path)
        output = model.embed(["def add(a, b): return a + b", "how to sort a list"])

        assert len(output.embeddings) == 2
        for emb in output.embeddings:
            assert len(emb) == self._CONFIG["hidden_size"]
            norm = math.sqrt(sum(x * x for x in emb))
            assert abs(norm - 1.0) < 1e-3, f"not L2-normalized: norm={norm}"

    def test_qwen2_last_token_pool_is_mask_aware(self, tmp_path):
        """Left- vs right-padding the same sequence yields the same vector.

        A causal decoder with RoPE encodes only relative positions, so the
        final real-token state is padding-side invariant *iff* the pool indexes
        the last non-pad token via the attention mask. A hardcoded ``[:, -1]``
        would read a pad position under right padding and diverge.
        """
        import mlx.core as mx
        from omlx.models.qwen2_embedding import Model, ModelArgs

        mx.random.seed(0)
        model = Model(ModelArgs(**self._CONFIG))
        mx.eval(model.parameters())

        right_ids = mx.array([[5, 9, 7, 0, 0]])
        right_mask = mx.array([[1, 1, 1, 0, 0]])
        left_ids = mx.array([[0, 0, 5, 9, 7]])
        left_mask = mx.array([[0, 0, 1, 1, 1]])

        right = np.array(model(right_ids, right_mask).text_embeds[0].tolist())
        left = np.array(model(left_ids, left_mask).text_embeds[0].tolist())

        # Mask-aware pooling agrees to float32 noise (~1e-4); a hardcoded
        # ``[:, -1]`` pool would read the trailing pad token under right padding
        # and diverge by O(0.1+). 1e-3 sits cleanly between the two regimes.
        assert np.max(np.abs(right - left)) < 1e-3, (
            "last-token pool is not mask-aware: left/right padding diverged"
        )

    def test_qwen2_is_causal_flag_controls_attention(self, tmp_path):
        """is_causal=False makes attention bidirectional (gte-Qwen2 family).

        Under causal attention an earlier token cannot attend to a later one, so
        perturbing the last token leaves earlier hidden states unchanged; under
        bidirectional attention it changes them. This pins the config gate that
        distinguishes jina-code (causal) from gte-Qwen2 (``is_causal: false``).
        """
        import mlx.core as mx
        from omlx.models.qwen2_embedding import Model, ModelArgs

        base = mx.array([[5, 9, 7, 3]])
        perturbed = mx.array([[5, 9, 7, 8]])  # differ only in the LAST token
        mask = mx.array([[1, 1, 1, 1]])

        def first_token_drift(is_causal):
            mx.random.seed(0)
            model = Model(ModelArgs(**{**self._CONFIG, "is_causal": is_causal}))
            mx.eval(model.parameters())
            a = np.array(model.model(base, mask).tolist())[0, 0]
            b = np.array(model.model(perturbed, mask).tolist())[0, 0]
            return float(np.max(np.abs(a - b)))

        assert first_token_drift(is_causal=True) < 1e-6, "causal leaked future token"
        assert first_token_drift(is_causal=False) > 1e-3, "bidirectional did not attend forward"


class TestNativeMinistral3Embedding:
    _CONFIG = {
        "architectures": ["Ministral3Model"],
        "model_type": "ministral3",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "max_position_embeddings": 1024,
        "rope_parameters": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 64,
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
        },
    }

    def test_is_causal_and_padded_batch(self):
        mx.random.seed(7)
        bidir = Ministral3Embedding(Ministral3EmbeddingArgs(**self._CONFIG))
        causal = Ministral3Embedding(
            Ministral3EmbeddingArgs(**{**self._CONFIG, "is_causal": True})
        )
        causal.load_weights(tree_flatten(bidir.parameters()))

        def first_token_drift(model):
            a = model(mx.array([[5, 10, 15, 20]])).last_hidden_state[0, 0]
            b = model(mx.array([[5, 10, 15, 99]])).last_hidden_state[0, 0]
            return mx.max(mx.abs(a - b)).item()

        assert first_token_drift(bidir) > 1e-4
        assert first_token_drift(causal) < 1e-5

        single = bidir(mx.array([[5, 10]])).text_embeds
        batched = bidir(
            mx.array([[5, 10, 0, 0], [5, 10, 15, 20]]),
            attention_mask=mx.array([[1, 1, 0, 0], [1, 1, 1, 1]]),
        ).text_embeds
        assert np.allclose(np.array(single[0]), np.array(batched[0]), atol=1e-4)

    def test_quantized_checkpoint_loads_natively(self, tmp_path):
        model_dir = tmp_path / "Nemotron-3-Embed-1B-8bit"
        model_dir.mkdir()
        config = {
            **self._CONFIG,
            "quantization": {"group_size": 32, "bits": 8, "mode": "affine"},
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(model_dir) == "embedding"

        model = Ministral3Embedding(Ministral3EmbeddingArgs(**self._CONFIG))
        nn.quantize(model, group_size=32, bits=8)
        weights = {
            k.removeprefix("model."): v for k, v in tree_flatten(model.parameters())
        }
        mx.save_safetensors(str(model_dir / "model.safetensors"), weights)

        wrapper = MLXEmbeddingModel(str(model_dir))
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=None):
            assert wrapper._load_native() is True
        ids = mx.array([[1, 2, 3]])
        assert mx.allclose(
            wrapper.model(ids).text_embeds, model(ids).text_embeds, atol=1e-5
        )


class TestDeclaredPoolingMode:
    """Pooling mode declared by sentence-transformers checkpoints (#1817, #2350).

    Reviewed on real Hub checkpoints: the MLX conversions of BGE-M3,
    Qwen3-Embedding and Qwen3-VL-Embedding do **not** ship
    ``1_Pooling/config.json``, so detection alone never fires for the very
    models this fix targets. Hence the modules.json lookup, both config
    dialects, and the known-family fallback are each covered here.
    """

    @staticmethod
    def _model(tmp_path, pooling_config=None, pool_dir_name="1_Pooling",
               modules=None, name_or_path=None):
        import json
        from pathlib import Path

        from omlx.models.embedding import MLXEmbeddingModel

        root = Path(tmp_path)
        if pooling_config is not None:
            d = root / pool_dir_name
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text(json.dumps(pooling_config))
        if modules is not None:
            (root / "modules.json").write_text(json.dumps(modules))
        if name_or_path is not None:
            (root / "config.json").write_text(json.dumps({"_name_or_path": name_or_path}))
        return MLXEmbeddingModel(str(root))

    @staticmethod
    def _outputs(hidden):
        from types import SimpleNamespace

        import mlx.core as mx

        return SimpleNamespace(
            last_hidden_state=hidden,
            # Sentinel: if pooling is honoured, this pre-pooled tensor is unused.
            text_embeds=mx.array([[9.0] * hidden.shape[-1]] * hidden.shape[0]),
            pooler_output=None,
        )

    # ── resolution ────────────────────────────────────────────────────────
    def test_modules_json_locates_a_non_standard_pooling_dir(self, tmp_path):
        m = self._model(
            tmp_path,
            pooling_config={"pooling_mode_cls_token": True},
            pool_dir_name="2_Pooling",
            modules=[{"idx": 1, "type": "sentence_transformers.models.Pooling",
                      "path": "2_Pooling"}],
        )
        mode, source = m._resolve_pooling_mode()
        assert mode == "cls"
        assert "2_Pooling" in source

    def test_pooling_mode_string_dialect(self, tmp_path):
        """Qwen3-VL uses {"pooling_mode": "lasttoken"} — a boolean-only parser misses it."""
        m = self._model(tmp_path, {"pooling_mode": "lasttoken"})
        assert m._resolve_pooling_mode()[0] == "lasttoken"

    def test_legacy_boolean_dialect(self, tmp_path):
        m = self._model(tmp_path, {"pooling_mode_mean_tokens": True})
        assert m._resolve_pooling_mode()[0] == "mean"

    def test_missing_pooling_dir_falls_back_to_family(self, tmp_path):
        """MLX BGE-M3 keeps the modules.json entry but drops the directory."""
        d = tmp_path / "bge-m3-mlx-fp16"
        d.mkdir()
        m = self._model(
            d, modules=[{"idx": 1, "type": "sentence_transformers.models.Pooling",
                         "path": "1_Pooling"}])
        mode, source = m._resolve_pooling_mode()
        assert mode == "cls"
        assert "known family" in source

    def test_family_fallback_reads_config_name(self, tmp_path):
        m = self._model(tmp_path, name_or_path="Qwen/Qwen3-Embedding-0.6B")
        assert m._resolve_pooling_mode()[0] == "lasttoken"

    def test_unknown_model_declares_nothing(self, tmp_path):
        mode, source = self._model(tmp_path)._resolve_pooling_mode()
        assert mode is None and source == "not declared"

    def test_malformed_config_does_not_raise(self, tmp_path):
        (tmp_path / "1_Pooling").mkdir()
        (tmp_path / "1_Pooling" / "config.json").write_text("{ not json")
        from omlx.models.embedding import MLXEmbeddingModel

        assert MLXEmbeddingModel(str(tmp_path))._resolve_pooling_mode()[0] is None

    # ── pooling itself ────────────────────────────────────────────────────
    def test_cls_is_normalized(self, tmp_path):
        import mlx.core as mx

        m = self._model(tmp_path, {"pooling_mode_cls_token": True})
        m._pooling_mode, m._pooling_source = m._resolve_pooling_mode()
        hidden = mx.array([[[3.0, 4.0], [0.0, 1.0]]])
        out = np.array(m._extract_embeddings_array(
            self._outputs(hidden), mx.ones((1, 2), dtype=mx.int32)))
        # CLS row is (3, 4); L2-normalized it is (0.6, 0.8) — not the raw row,
        # and not the text_embeds sentinel.
        assert np.allclose(out, [[0.6, 0.8]])

    def test_mixed_length_batch_matches_single_inputs(self, tmp_path):
        """The regression that unmasked pooling hides: single inputs look fine.

        Batched with padding, an unmasked mean averages the pad rows in and a
        bare ``[:, -1]`` reads a pad token. Both must equal the single-input
        result.
        """
        import mlx.core as mx

        for declared, mode in (({"pooling_mode_mean_tokens": True}, "mean"),
                               ({"pooling_mode": "lasttoken"}, "lasttoken")):
            m = self._model(tmp_path / mode, declared)
            m._pooling_mode, m._pooling_source = m._resolve_pooling_mode()
            assert m._pooling_mode == mode

            # Sequence A has 2 real tokens, B has 3. A is right-padded with a
            # deliberately extreme row so any leak is visible.
            a = [[1.0, 0.0], [0.0, 2.0], [99.0, 99.0]]
            b = [[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]]
            batch = mx.array([a, b])
            mask = mx.array([[1, 1, 0], [1, 1, 1]], dtype=mx.int32)
            batched = np.array(m._extract_embeddings_array(self._outputs(batch), mask))

            alone = []
            for rows, keep in ((a, 2), (b, 3)):
                single = mx.array([rows[:keep]])
                alone.append(np.array(m._extract_embeddings_array(
                    self._outputs(single),
                    mx.ones((1, keep), dtype=mx.int32)))[0])
            assert np.allclose(batched, np.stack(alone), atol=1e-5), mode

    def test_dense_modules_run_between_pooling_and_normalize(self, tmp_path):
        gemma = Gemma3Embedding(
            Gemma3EmbeddingArgs(
                model_type="gemma3_text",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                head_dim=16,
                vocab_size=64,
            )
        )
        mx.eval(gemma.parameters())
        kinds = ["Transformer", "Pooling", "Dense", "Dense", "Normalize"]
        modules = [
            {"type": f"sentence_transformers.models.{kind}", "path": f"{i}_{kind}"}
            for i, kind in enumerate(kinds)
        ]
        m = self._model(tmp_path, {"pooling_mode_mean_tokens": True}, modules=modules)
        for i, dense in enumerate(gemma.dense, start=2):
            path = tmp_path / f"{i}_Dense"
            path.mkdir()
            out_features, in_features = dense.weight.shape
            config = {
                "in_features": in_features,
                "out_features": out_features,
                "bias": False,
                "activation_function": "torch.nn.modules.linear.Identity",
            }
            (path / "config.json").write_text(json.dumps(config))
            save_file(
                {"linear.weight": np.array(dense.weight)},
                str(path / "model.safetensors"),
            )
        tokenizer = TestMlxVlmEmbeddingGemma2.MockTokenizer()
        with patch("mlx_embeddings.load", return_value=(gemma, tokenizer)):
            m.load()
        texts = ["one two three", "four"]

        output = m.embed(texts)

        inputs = tokenizer(texts, max_length=8)
        expected = gemma(inputs["input_ids"], inputs["attention_mask"]).text_embeds
        np.testing.assert_allclose(
            np.array(output.embeddings), np.array(expected), atol=1e-5
        )

    # ── end-to-end, compile off ───────────────────────────────────────────
    @staticmethod
    def _eager_model(tmp_path, processor):
        """A loaded model on the eager path, declaring last-token pooling."""
        from omlx.models.embedding import MLXEmbeddingModel

        m = TestDeclaredPoolingMode._model(tmp_path, {"pooling_mode": "lasttoken"})
        m._pooling_mode, m._pooling_source = m._resolve_pooling_mode()
        assert m._pooling_mode == "lasttoken"
        m._loaded = True
        m._is_compiled = False
        m._compiled_embed = None
        m.processor = processor
        assert isinstance(m, MLXEmbeddingModel)
        return m

    # Sequence A holds 2 real tokens then a pad; B holds 3. Right padding is
    # what Qwen3 / Qwen3-VL tokenizers emit.
    _E2E_HIDDEN = [
        [[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]],
        [[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]],
    ]
    _E2E_MASK = [[1, 1, 0], [1, 1, 1]]
    # Last *real* token of each row, L2-normalized. Without the mask the first
    # row pools the pad and returns (0.707, 0.707) instead.
    _E2E_EXPECTED = [[0.0, 1.0], [0.0, 1.0]]

    @classmethod
    def _batch_model_fn(cls):
        import mlx.core as mx

        def _call(**kwargs):
            del kwargs
            hidden = mx.array(cls._E2E_HIDDEN)
            return SimpleNamespace(
                last_hidden_state=hidden,
                # What a correct checkpoint would have pooled itself; the eager
                # path must not silently disagree with it.
                text_embeds=mx.array(cls._E2E_EXPECTED),
                pooler_output=None,
            )

        return _call

    def test_eager_batch_is_masked_standard_processor(self, tmp_path):
        """compile off + right-padded batch: the tokenizer path must pool real tokens.

        ``mlx_embeddings.generate`` drops the mask it builds, so this path
        pooled a pad token for every mixed-length batch whenever a compile
        failure sent it here.
        """
        import mlx.core as mx

        class Tokenizer:
            def __call__(self, texts, **kwargs):
                del kwargs
                assert len(texts) == 2
                return {
                    "input_ids": mx.array([[1, 2, 0], [1, 2, 3]]),
                    "attention_mask": mx.array(
                        TestDeclaredPoolingMode._E2E_MASK, dtype=mx.int32
                    ),
                }

        m = self._eager_model(tmp_path / "std", Tokenizer())
        m.model = self._batch_model_fn()

        out = np.array(m.embed(["ab", "abc"]).embeddings)
        assert np.allclose(out, self._E2E_EXPECTED, atol=1e-5)

    def test_eager_batch_is_masked_custom_processor(self, tmp_path):
        """Same batch through the custom-processor branch (Qwen3-VL style).

        The mask was already in scope here and simply was not passed on.
        """
        import mlx.core as mx

        class CustomProcessor:
            def prepare_embedding_inputs(self, items, return_tensors="mlx"):
                del return_tensors
                assert len(items) == 2
                return {
                    "input_ids": mx.array([[1, 2, 0], [1, 2, 3]]),
                    "attention_mask": mx.array(
                        TestDeclaredPoolingMode._E2E_MASK, dtype=mx.int32
                    ),
                }

        m = self._eager_model(tmp_path / "custom", CustomProcessor())
        m.model = self._batch_model_fn()

        out = np.array(m.embed(["ab", "abc"]).embeddings)
        assert np.allclose(out, self._E2E_EXPECTED, atol=1e-5)



class TestEmbeddingDtype:
    """bf16 -> fp16 promotion for unquantized Qwen3-Embedding 0.6B / 8B."""

    class _Module:
        def __init__(self):
            self._params = {"weight": mx.zeros((2,), dtype=mx.bfloat16)}

        def parameters(self):
            return self._params

        def update(self, tree):
            self._params = tree

    @staticmethod
    def _promoted(model_dir, **config):
        model_dir.mkdir(parents=True)
        cfg = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36}
        cfg.update(config)
        (model_dir / "config.json").write_text(json.dumps(cfg))
        module = TestEmbeddingDtype._Module()
        MLXEmbeddingModel(str(model_dir))._promote_bf16_to_fp16(module)
        return module._params["weight"].dtype == mx.float16

    @pytest.mark.parametrize(
        "name,shape",
        [("Qwen3-Embedding-0.6B", (1024, 28)), ("Qwen3-Embedding-8B", (4096, 36))],
    )
    def test_promotes_validated_sizes(self, tmp_path, name, shape):
        assert self._promoted(
            tmp_path / name, hidden_size=shape[0], num_hidden_layers=shape[1]
        )

    def test_size_comes_from_config_not_path(self, tmp_path):
        # HF cache snapshot hashes can contain "8b".
        snapshot = (
            tmp_path
            / "models--Qwen--Qwen3-Embedding-4B"
            / "snapshots"
            / "5cf2132abc8bd8a4f1c2b0e7d6a9f3e1b2c4d5e6"
        )
        assert not self._promoted(snapshot, hidden_size=2560)

    @pytest.mark.parametrize(
        "name,config",
        [
            ("Qwen3-Embedding-8B-4bit", {"quantization": {"bits": 4}}),
            ("Qwen3-VL-Embedding-8B", {"model_type": "qwen3_vl"}),
            ("Qwen3-8B", {}),
        ],
    )
    def test_leaves_other_models_untouched(self, tmp_path, name, config):
        assert not self._promoted(tmp_path / name, **config)


class TestMlxVlmEmbeddingGemma2:
    """EmbeddingGemma 2 loads through mlx-vlm with an image input adapter."""

    _CONFIG = {
        "model_type": "embedding_gemma2",
        "architectures": ["EmbeddingGemma2Model"],
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hidden_size_per_layer_input": 8,
            "embedding_dim": 24,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "per_layer_config": {"01": {"head_dim": 32, "num_key_value_heads": 1}},
            "max_position_embeddings": 262144,
        },
        "vision_config": None,
        "audio_config": {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "subsampling_conv_channels": [4, 4],
            "output_proj_dims": 16,
            "attention_chunk_size": 4,
            "attention_context_left": 5,
        },
    }

    class MockTokenizer:
        """Right-padding tokenizer that records the requested max_length."""

        def __init__(self):
            self.max_lengths = []

        def __call__(self, texts, *, max_length, **kwargs):
            self.max_lengths.append(max_length)
            encoded = [
                [2, *(3 + len(word) % 60 for word in text.split()), 1][:max_length]
                for text in texts
            ]
            width = max(len(ids) for ids in encoded)
            input_ids = [ids + [0] * (width - len(ids)) for ids in encoded]
            mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded]
            return {"input_ids": mx.array(input_ids), "attention_mask": mx.array(mask)}

    @pytest.fixture
    def model_dir(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(self._CONFIG))
        model = EmbeddingGemma2(EmbeddingGemma2Config.from_dict(self._CONFIG))
        weights = {
            name: np.array(value) for name, value in tree_flatten(model.parameters())
        }
        save_file(weights, str(tmp_path / "model.safetensors"))
        return tmp_path

    def _load(self, model_dir, audio_enabled=False, audio_max_seconds=None):
        tokenizer = self.MockTokenizer()
        processor = MagicMock()
        processor.tokenizer = tokenizer
        processor.feature_extractor.sampling_rate = 16000
        processor.video_processor = EmbeddingGemma2VideoProcessor()
        model = MLXEmbeddingModel(
            str(model_dir),
            audio_enabled=audio_enabled,
            audio_max_seconds=audio_max_seconds,
        )
        with patch(
            "omlx.models.embedding.load_processor", return_value=processor
        ) as load_processor:
            model.load()
        load_processor.assert_called_once_with(model_dir, add_detokenizer=False)
        return model, tokenizer, processor

    def test_text_embeddings_match_model_and_clamp_length(self, model_dir):
        model, tokenizer, processor = self._load(model_dir)
        texts = ["one two three", "four"]

        output = model.embed(texts, max_length=262144)

        assert model.model.audio_tower is None
        assert tokenizer.max_lengths[-1] == 8192
        inputs = tokenizer(texts, return_tensors="mlx", max_length=8192)
        expected = model.model(**inputs).text_embeds
        np.testing.assert_allclose(
            np.array(output.embeddings), np.array(expected), atol=1e-5
        )
        processor.apply_chat_template.assert_not_called()

    def test_image_batch_skips_compiled_path(self, model_dir):
        model, _, processor = self._load(model_dir)
        prepared = {
            "input_ids": mx.array([[2, 5, 6, 1]]),
            "attention_mask": mx.array([[1, 1, 1, 1]]),
        }
        processor.apply_chat_template.return_value = prepared
        model._compiled_embed = MagicMock()

        output = model.embed([{"text": "a cat", "image": IMAGE_DATA_URI}])

        conversations = processor.apply_chat_template.call_args.args[0]
        assert conversations == [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a cat"},
                        {"type": "image", "url": IMAGE_DATA_URI},
                    ],
                }
            ]
        ]
        model._compiled_embed.assert_not_called()
        expected = model.model(**prepared).text_embeds
        np.testing.assert_allclose(
            np.array(output.embeddings), np.array(expected), atol=1e-6
        )

    def test_audio_item_reaches_processor_as_waveform(self, model_dir):
        model, _, processor = self._load(model_dir, audio_enabled=True)
        assert model.model.audio_tower is not None
        prepared = {
            "input_ids": mx.array([[2, 5, 6, 1]]),
            "attention_mask": mx.array([[1, 1, 1, 1]]),
        }
        processor.apply_chat_template.return_value = prepared
        model._compiled_embed = MagicMock()

        output = model.embed([{"text": "a beep", "audio": AUDIO_DATA_URI}])

        (conversation,) = processor.apply_chat_template.call_args.args[0]
        content = conversation[0]["content"]
        assert content[0] == {"type": "text", "text": "a beep"}
        assert content[1]["type"] == "audio"
        waveform = content[1]["audio"]
        assert isinstance(waveform, np.ndarray) and waveform.dtype == np.float32
        assert waveform.shape == (4000,)  # 0.25 s at 16 kHz
        model._compiled_embed.assert_not_called()
        expected = model.model(**prepared).text_embeds
        np.testing.assert_allclose(
            np.array(output.embeddings), np.array(expected), atol=1e-6
        )

    def test_video_item_reaches_processor_as_one_video(self, model_dir):
        model, _, processor = self._load(model_dir)
        processor.apply_chat_template.return_value = {
            "input_ids": mx.array([[2, 5, 6, 1]]),
            "attention_mask": mx.array([[1, 1, 1, 1]]),
        }
        model._compiled_embed = MagicMock()
        frames = [Image.new("RGB", (32, 32), color) for color in ("red", "green")]

        with patch(
            "omlx.models.embedding._decode_video_frames", return_value=frames
        ) as decode:
            model.embed([{"video": VIDEO_DATA_URI}])

        decode.assert_called_once_with(
            VIDEO_DATA_URI, 32, field="items[].video", fps=1
        )
        (conversation,) = processor.apply_chat_template.call_args.args[0]
        assert conversation[0]["content"] == [{"type": "video", "video": frames}]
        assert processor.apply_chat_template.call_args.kwargs["videos_kwargs"] == {
            "do_sample_frames": False
        }
        model._compiled_embed.assert_not_called()
        processed = processor.video_processor(
            frames, do_sample_frames=False, return_tensors="np"
        )
        assert processed["pixel_values_videos"].shape[0] == len(frames)

    def test_audio_rejected_until_setting_enables_tower(self, model_dir):
        model, _, processor = self._load(model_dir)

        with pytest.raises(ValueError, match="enable embedding_audio_enabled"):
            model.embed([{"audio": AUDIO_DATA_URI}])
        processor.apply_chat_template.assert_not_called()

    def test_engine_passes_audio_setting_to_model(self, model_dir):
        from omlx.engine.embedding import EmbeddingEngine

        engine = EmbeddingEngine(
            str(model_dir), audio_enabled=True, audio_max_seconds=90
        )
        with patch(
            "omlx.models.embedding.load_processor", return_value=MagicMock()
        ):
            asyncio.run(engine.start())
        assert engine._model.audio_enabled is True
        assert engine._model.audio_max_seconds == 90
        assert engine._model.model.audio_tower is not None

    def test_malformed_audio_is_request_error(self, model_dir):
        model, _, processor = self._load(model_dir, audio_enabled=True)

        with pytest.raises(InvalidRequestError):
            model.embed([{"audio": "data:audio/wav;base64,not-base64!"}])
        processor.apply_chat_template.assert_not_called()

    def _prepared(self, processor):
        processor.apply_chat_template.return_value = {
            "input_ids": mx.array([[2, 5, 6, 1]]),
            "attention_mask": mx.array([[1, 1, 1, 1]]),
        }

    def test_audio_length_setting_reaches_feature_extractor(self, model_dir):
        model, _, processor = self._load(
            model_dir, audio_enabled=True, audio_max_seconds=120
        )
        self._prepared(processor)

        model.embed([{"audio": AUDIO_DATA_URI}])

        kwargs = processor.apply_chat_template.call_args.kwargs
        assert kwargs["audio_kwargs"] == {"max_length": 120 * 16000}

    def test_audio_length_default_keeps_processor_default(self, model_dir):
        model, _, processor = self._load(model_dir, audio_enabled=True)
        self._prepared(processor)

        model.embed([{"audio": AUDIO_DATA_URI}])

        assert "audio_kwargs" not in processor.apply_chat_template.call_args.kwargs

    def test_audio_length_not_sent_for_image_batches(self, model_dir):
        model, _, processor = self._load(
            model_dir, audio_enabled=True, audio_max_seconds=120
        )
        self._prepared(processor)

        model.embed([{"text": "a cat", "image": IMAGE_DATA_URI}])

        assert "audio_kwargs" not in processor.apply_chat_template.call_args.kwargs

    @pytest.mark.parametrize("vlm_loaded_first", [False, True])
    def test_checkpoint_processor_embeds_audio(self, model_dir, vlm_loaded_first):
        if vlm_loaded_first:
            _patch_video_processor_bug()
        special = {
            "image_token": "<|image|>",
            "boi_token": "<|image>",
            "eoi_token": "<image|>",
            "audio_token": "<|audio|>",
            "boa_token": "<|audio>",
            "eoa_token": "<audio|>",
        }
        backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "beep": 2}, "<unk>"))
        backend.pre_tokenizer = Whitespace()
        backend.add_special_tokens([*special.values(), "<|video|>"])
        backend.save(str(model_dir / "tokenizer.json"))
        files = {
            "config.json": {**self._CONFIG, "audio_token_id": 6},
            "tokenizer_config.json": {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "pad_token": "<pad>",
                "model_specific_special_tokens": special,
            },
            "processor_config.json": {
                "processor_class": "EmbeddingGemma2Processor",
                "feature_extractor": {
                    "feature_extractor_type": "Gemma4AudioFeatureExtractor"
                },
                "image_processor": {"image_processor_type": "Gemma4ImageProcessor"},
                "video_processor": {
                    "video_processor_type": "EmbeddingGemma2VideoProcessor"
                },
            },
        }
        for name, content in files.items():
            (model_dir / name).write_text(json.dumps(content))
        (model_dir / "chat_template.jinja").write_text(
            "{% for c in messages[0]['content'] %}"
            "{{ c['text'] if c['type'] == 'text' else '<|audio|>' }}{% endfor %}"
        )
        model = MLXEmbeddingModel(str(model_dir), audio_enabled=True)
        model.load()

        output = model.embed([{"text": "beep", "audio": AUDIO_DATA_URI}])

        assert output.total_tokens == 9
        assert len(output.embeddings[0]) == 24
        assert isinstance(model._video_processor, EmbeddingGemma2VideoProcessor)



class TestJinaOmniEmbedding:
    _VOCAB = [
        *("[UNK]", "[PAD]", "<image>", "<|image_pad|>", "<|video_pad|>"),
        *("<|vision_start|>", "<|vision_end|>"),
        *("<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", "Query", "red"),
    ]

    def _config(self, size: str) -> dict:
        tokens = {
            "small": {
                "image_token_id": "<|image_pad|>",
                "video_token_id": "<|video_pad|>",
                "vision_start_token_id": "<|vision_start|>",
                "vision_end_token_id": "<|vision_end|>",
            },
            "nano": {"image_token_index": "<image>"},
        }[size]
        tokens |= {
            "audio_start_token_id": "<|audio_start|>",
            "audio_token_id": "<|audio_pad|>",
            "audio_end_token_id": "<|audio_end|>",
        }
        return {
            **{key: self._VOCAB.index(token) for key, token in tokens.items()},
            "text_config": {
                "model_type": "",
                "is_causal": size == "small",
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": len(self._VOCAB),
                "max_position_embeddings": 4096,
                "rope_parameters": {"rope_theta": 10000.0},
                "tie_word_embeddings": True,
            },
            "vision_config": {
                "model_type": "",
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "patch_size": 16,
                "num_position_embeddings": 16,
            },
            "audio_config": {
                "d_model": 32,
                "encoder_layers": 1,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "num_mel_bins": 128,
                "n_window": 100,
            },
        }

    def _write_checkpoints(self, root: Path, size: str) -> tuple[Path, Path]:
        config = self._config(size)
        mlx_weights = {
            name.replace("vision_tower.merger.", "merger.").replace(
                "audio_tower.layer_norm.", "audio_tower.ln_post."
            ): np.array(value)
            for name, value in tree_flatten(JinaOmniModel(config).parameters())
        }
        torch_weights = {"audio_tower.audio_bos_eos_token.weight": np.zeros((2, 4), "f4")}
        for name, value in mlx_weights.items():
            if name.endswith("patch_embed.proj.weight"):
                value = np.ascontiguousarray(value.transpose(0, 4, 1, 2, 3))
            elif ".conv" in name and value.ndim == 3:
                value = np.ascontiguousarray(value.transpose(0, 2, 1))
            if size == "small":
                name = name.replace("vision_tower.", "visual.")
                name = name.replace("merger.", "visual.merger.")
            torch_weights[name] = value

        tokenizer = Tokenizer(
            WordLevel({t: i for i, t in enumerate(self._VOCAB)}, "[UNK]")
        )
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.add_special_tokens(self._VOCAB[1:-2])
        torch_type = {"small": "qwen3_vl_audio", "nano": "llava_eurobert_audio"}[size]
        paths = []
        for model_type, weights in (
            (torch_type, torch_weights),
            (f"jina_omni_{size}_mlx", mlx_weights),
        ):
            path = root / model_type
            path.mkdir()
            (path / "config.json").write_text(
                json.dumps({**config, "model_type": model_type})
            )
            (path / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
            (path / "tokenizer_config.json").write_text(
                json.dumps({"pad_token": "[PAD]", "padding_side": "left"})
            )
            tokenizer.save(str(path / "tokenizer.json"))
            save_file(weights, path / "model.safetensors")
            paths.append(path)
        return tuple(paths)

    @pytest.mark.parametrize("size", ["small", "nano"])
    def test_layouts_and_mixed_media_batches_match(self, tmp_path, size):
        frames = [Image.new("RGB", (64, 64), (40 * i, 20, 90)) for i in range(3)]
        buffer = io.BytesIO()
        Image.new("RGB", (64, 32), "red").save(buffer, "PNG")
        red = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        items = [
            {"text": "Query red"},
            {"text": "Query <image> <|image_pad|> red"},
            {"text": "red <image> <|image_pad|>", "image": red, "video": frames},
            {"text": "Query <|audio_pad|>", "audio": _wav_data_uri(seconds=2.5)},
            {"image": IMAGE_DATA_URI},
        ]
        vectors = []
        for path in self._write_checkpoints(tmp_path, size):
            assert detect_model_type(path) == "embedding"
            model = MLXEmbeddingModel(str(path), audio_enabled=True)
            batch = np.array(model.embed(items, max_length=3).embeddings)
            single = [
                model.embed([item], max_length=3).embeddings[0] for item in items
            ]
            np.testing.assert_allclose(batch, single, atol=2e-3)
            no_audio = MLXEmbeddingModel(str(path))
            text_only = no_audio.embed(items[:2], max_length=3).embeddings
            np.testing.assert_allclose(batch[:2], text_only, atol=2e-3)
            with pytest.raises(ValueError):
                model.embed([{"text": "Query red", "audio": ""}])
            vectors.append(batch)

        np.testing.assert_array_equal(vectors[0], vectors[1])
        assert np.abs(vectors[0][2] - vectors[0][4]).max() > 0.01


class TestSiglipEmbedding:
    """SigLIP embeds text and images with separate towers."""

    class MockTokenizer:
        """Pads to max_length and records the call kwargs."""

        def __init__(self):
            self.calls = []

        def __call__(self, texts, **kwargs):
            self.calls.append(kwargs)
            length = kwargs["max_length"]
            encoded = [[3 + len(word) % 20 for word in t.split()] + [1] for t in texts]
            input_ids = [ids + [0] * (length - len(ids)) for ids in encoded]
            mask = [[1] * len(ids) + [0] * (length - len(ids)) for ids in encoded]
            return {"input_ids": mx.array(input_ids), "attention_mask": mx.array(mask)}

    class MockProcessor:
        """Like SiglipProcessor, __call__ takes images first."""

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __call__(self, images=None, text=None, **kwargs):
            raise AssertionError("text reached the processor's images argument")

        @staticmethod
        def image_processor(images, return_tensors):
            pixels = [np.asarray(img, dtype=np.float32) / 127.5 - 1 for img in images]
            return {"pixel_values": np.stack(pixels).transpose(0, 3, 1, 2)}

    @staticmethod
    def _image(color):
        return Image.new("RGB", (32, 32), color)

    def _uri(self, color):
        buffer = io.BytesIO()
        self._image(color).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def _load(self, tmp_path):
        args = SiglipArgs(
            text_config=SiglipTextConfig(
                vocab_size=32,
                max_position_embeddings=8,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_hidden_layers=1,
            ),
            vision_config=SiglipVisionConfig(
                image_size=32,
                patch_size=16,
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_hidden_layers=1,
            ),
        )
        siglip = Siglip(args)
        mx.eval(siglip.parameters())
        tokenizer = self.MockTokenizer()
        model = MLXEmbeddingModel(str(tmp_path))
        with patch(
            "mlx_embeddings.load", return_value=(siglip, self.MockProcessor(tokenizer))
        ):
            model.load()
        return model, siglip, tokenizer

    def test_text_and_image_items_use_their_own_tower(self, tmp_path):
        model, siglip, tokenizer = self._load(tmp_path)
        texts = ["a red square", "a blue circle"]
        items = [
            {"text": texts[0]},
            {"image": self._uri("red")},
            {"text": texts[1]},
            {"image": self._uri("blue")},
        ]

        output = model.embed(items)

        assert [(c["padding"], c["max_length"]) for c in tokenizer.calls] == [
            ("max_length", 8)
        ]
        tokens = tokenizer(texts, max_length=8)
        text = siglip.get_text_features(input_ids=tokens["input_ids"])
        pixels = self.MockProcessor.image_processor(
            [self._image("red"), self._image("blue")], return_tensors="np"
        )["pixel_values"]
        image = siglip.get_image_features(pixel_values=mx.array(pixels))
        text = np.array(text / mx.linalg.norm(text, axis=-1, keepdims=True))
        image = np.array(image / mx.linalg.norm(image, axis=-1, keepdims=True))
        np.testing.assert_allclose(
            np.array(output.embeddings),
            np.stack([text[0], image[0], text[1], image[1]]),
            atol=1e-5,
        )
        assert output.total_tokens == int(tokens["attention_mask"].sum())

    def test_text_and_image_in_one_item_is_rejected(self, tmp_path):
        model, _, _ = self._load(tmp_path)

        with pytest.raises(ValueError, match="separately"):
            model.embed([{"text": "a red square", "image": self._uri("red")}])
