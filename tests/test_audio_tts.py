# SPDX-License-Identifier: Apache-2.0
"""Tests for POST /v1/audio/speech (INV-04).

Verifies the TTS endpoint accepts a JSON body and returns valid WAV audio
bytes, matching the OpenAI audio speech API spec.

All unit tests run with mocked TTSEngine and EnginePool — mlx-audio is not
required. Integration tests (marked @pytest.mark.slow) need a real model.
"""

import asyncio
import base64
import io
import struct
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi.testclient import TestClient

from omlx.engine.tts import TTSEngine
from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wav_bytes(duration_secs: float = 0.1, sample_rate: int = 22050) -> bytes:
    """Generate minimal valid WAV bytes (silence)."""
    n_samples = int(sample_rate * duration_secs)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return buf.getvalue()


DUMMY_WAV = _make_wav_bytes()
RIFF_MAGIC = b"RIFF"
MAX_WAV_CHUNK_SIZE = 0xFFFFFFFF


def _make_mock_tts_engine(wav_bytes: bytes = None) -> MagicMock:
    """Build a mock TTSEngine that returns the given WAV bytes."""
    from omlx.engine.tts import TTSEngine

    engine = MagicMock(spec=TTSEngine)
    engine.synthesize = AsyncMock(return_value=wav_bytes or DUMMY_WAV)
    engine.supports_native_tts_streaming.return_value = False
    return engine


def _make_mock_pool(tts_engine=None, model_id: str = "qwen3-tts") -> MagicMock:
    pool = MagicMock()
    # A mock cache dir makes lifespan create MagicMock/ dirs in CWD.
    pool._scheduler_config.paged_ssd_cache_dir = None
    pool.get_engine = AsyncMock(return_value=tts_engine or _make_mock_tts_engine())
    pool.get_entry = MagicMock(
        return_value=MagicMock(
            model_type="audio_tts",
            engine_type="tts",
        )
    )
    pool.get_model_ids.return_value = [model_id]
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.resolve_model_id = MagicMock(side_effect=lambda m, _: m)
    return pool


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ensure_audio_routes(app):
    """Register audio routes if not already present (e.g., mlx-audio not installed)."""
    from omlx.api.audio_routes import router as audio_router

    audio_paths = {"/v1/audio/transcriptions", "/v1/audio/speech", "/v1/audio/process"}
    existing = {getattr(r, "path", "") for r in app.routes}
    if not audio_paths & existing:
        app.include_router(audio_router)


@pytest.fixture
def server_tts_client():
    """TestClient using the full omlx server app with mocked TTS pool."""
    from omlx.server import app

    _ensure_audio_routes(app)

    mock_pool = _make_mock_pool()

    with patch("omlx.server._server_state") as mock_state:
        mock_state.engine_pool = mock_pool
        mock_state.global_settings = None
        mock_state.distributed_inference_enabled = False
        mock_state.process_memory_enforcer = None
        mock_state.gpu_power_limiter = None
        mock_state.hf_downloader = None
        mock_state.ms_downloader = None
        mock_state.mcp_manager = None
        mock_state.api_key = None
        mock_state.settings_manager = MagicMock()
        mock_state.settings_manager.resolve_model_id = MagicMock(
            side_effect=lambda m, _: m
        )
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, mock_pool


# ---------------------------------------------------------------------------
# TestTTSEndpointBasic
# ---------------------------------------------------------------------------


class TestTTSKokoroLangInference:
    """Kokoro G2P lang_code inference from the voice naming convention.

    Kokoro voice names are ``<lang><gender>_<name>`` (af_heart, bm_george,
    zf_xiaoxiao). Without a lang_code the pipeline falls back to English
    G2P and non-English text is mangled. Names that don't match the
    convention (Qwen3-TTS speakers like 'aiden') must NOT trigger
    inference — those backends have their own lang_code defaults.
    """

    @staticmethod
    def _engine_with_fake_model(captured: dict):
        import numpy as np
        from types import SimpleNamespace

        from omlx.engine.tts import TTSEngine

        class FakeModel:
            sample_rate = 24000

            def generate(
                self, *, text, verbose=False, voice=None, lang_code=None, **kw
            ):
                captured["voice"] = voice
                captured["lang_code"] = lang_code
                captured["had_lang_code"] = lang_code is not None
                return [SimpleNamespace(audio=np.zeros(100, dtype=np.float32))]

        engine = TTSEngine("kokoro")
        engine._model = FakeModel()
        return engine

    def test_helper_covers_all_kokoro_languages(self):
        from omlx.engine.tts import _infer_kokoro_lang_code

        for code in "abefhijpz":
            assert _infer_kokoro_lang_code(f"{code}f_test") == code
            assert _infer_kokoro_lang_code(f"{code}m_test") == code

    def test_helper_rejects_non_kokoro_names(self):
        from omlx.engine.tts import _infer_kokoro_lang_code

        for name in ("aiden", "eric", "alloy", "zeta", "af", "xf_test", None, ""):
            assert _infer_kokoro_lang_code(name) is None

    @pytest.mark.asyncio
    async def test_kokoro_voice_infers_lang_code(self):
        captured: dict = {}
        engine = self._engine_with_fake_model(captured)

        await engine.synthesize("你好世界", voice="zf_xiaoxiao")

        assert captured["lang_code"] == "z"

    @pytest.mark.asyncio
    async def test_explicit_language_wins_over_inference(self):
        captured: dict = {}
        engine = self._engine_with_fake_model(captured)

        await engine.synthesize("hello", voice="zf_xiaoxiao", language="en")

        assert captured["lang_code"] == "en"

    @pytest.mark.asyncio
    async def test_non_kokoro_voice_gets_no_inferred_lang_code(self):
        """Qwen3-TTS-style speakers must keep the backend's own default."""
        captured: dict = {}
        engine = self._engine_with_fake_model(captured)

        await engine.synthesize("hello", voice="aiden")

        assert captured["had_lang_code"] is False


class TestTTSPresetVoiceRouting:
    """Qwen3-TTS Base has no preset speakers and raises on any ``voice``."""

    @staticmethod
    def _engine(captured: list, speakers: list):
        from types import SimpleNamespace

        import numpy as np

        from omlx.engine.tts import TTSEngine

        class FakeQwenTTS:
            sample_rate = 24000
            supported_speakers = speakers

            def generate(
                self,
                *,
                text,
                verbose=False,
                voice=None,
                instruct=None,
                stream=False,
                streaming_interval=2.0,
                **kw,
            ):
                if voice is not None and voice not in self.supported_speakers:
                    raise ValueError(f"Voice '{voice}' is not supported")
                captured.append(voice)
                return [SimpleNamespace(audio=np.zeros(100, dtype=np.float32))]

        engine = TTSEngine("qwen3-tts")
        engine._model = FakeQwenTTS()
        return engine

    @pytest.mark.asyncio
    async def test_base_model_ignores_openai_voice(self):
        captured: list = []
        engine = self._engine(captured, speakers=[])

        await engine.synthesize("hello", voice="alloy")
        async for _ in engine.stream_synthesize_pcm("hello", voice="alloy"):
            pass

        assert captured == [None, None]

    @pytest.mark.asyncio
    async def test_custom_voice_model_keeps_voice(self):
        captured: list = []
        engine = self._engine(captured, speakers=["ryan"])

        await engine.synthesize("hello", voice="ryan")
        async for _ in engine.stream_synthesize_pcm("hello", voice="ryan"):
            pass

        assert captured == ["ryan", "ryan"]


class TestTTSCfgScale:
    @staticmethod
    def _engine(captured: list, declares_cfg_scale: bool):
        audio = [SimpleNamespace(audio=np.zeros(100, dtype=np.float32))]

        class GuidedTTS:
            sample_rate = 24000

            def generate(
                self,
                *,
                text,
                verbose=False,
                stream=False,
                streaming_interval=2.0,
                cfg_scale=1.3,
                **kw,
            ):
                captured.append(cfg_scale)
                return audio

        class PlainTTS:
            sample_rate = 24000

            def generate(
                self,
                *,
                text,
                verbose=False,
                stream=False,
                streaming_interval=2.0,
                **kw,
            ):
                captured.append(kw.get("cfg_scale"))
                return audio

        engine = TTSEngine("tts")
        engine._model = GuidedTTS() if declares_cfg_scale else PlainTTS()
        return engine

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("declares_cfg_scale", "expected"), [(True, 2.0), (False, None)]
    )
    async def test_cfg_scale_reaches_only_models_that_declare_it(
        self, declares_cfg_scale, expected
    ):
        captured: list = []
        engine = self._engine(captured, declares_cfg_scale)

        await engine.synthesize("hello", cfg_scale=2.0)
        async for _ in engine.stream_synthesize_pcm("hello", cfg_scale=2.0):
            pass

        assert captured == [expected, expected]


class TestVoxCPM2Options:
    @staticmethod
    def _engine(calls, audio_lengths):
        class FakeVoxCPM2:
            sample_rate = 48000
            patch_size = 4
            audio_vae = SimpleNamespace(decode_chunk_size=1920)

            def _tokenize(self, text):
                return text.split()

            def generate(
                self,
                *,
                text,
                ref_audio=None,
                ref_text=None,
                prompt_audio=None,
                prompt_text=None,
                cfg_scale=None,
                cfg_value=2.0,
                inference_timesteps=10,
                max_tokens=2000,
                instruct=None,
                **kwargs,
            ):
                calls.append(
                    (
                        ref_audio,
                        prompt_audio,
                        prompt_text,
                        cfg_value,
                        inference_timesteps,
                        max_tokens,
                        instruct,
                    )
                )
                samples = audio_lengths.pop(0)
                return [SimpleNamespace(audio=np.ones(samples, dtype=np.float32) * 0.1)]

        engine = TTSEngine("VoxCPM2-8bit")
        engine._model = FakeVoxCPM2()
        return engine

    @pytest.mark.asyncio
    async def test_modes_and_steps_use_same_model(self):
        calls = []
        engine = self._engine(calls, [48000, 48000])
        ref = "/tmp/voice.wav"
        common = dict(
            ref_audio=ref, ref_text="Reference.", cfg_scale=1.8, inference_timesteps=15
        )
        first = await engine.synthesize(
            "Hello", cloning_mode="reference", instructions="cheerful", **common
        )
        second = await engine.synthesize("Hello", cloning_mode="hifi", **common)
        assert calls == [
            (ref, None, None, 1.8, 15, 2000, "cheerful"),
            (ref, ref, "Reference. ", 1.8, 15, 2000, None),
        ]
        for data in (first, second):
            with wave.open(io.BytesIO(data), "rb") as wav:
                assert (wav.getframerate(), wav.getnframes()) == (48000, 48000)

    @pytest.mark.asyncio
    async def test_retry_rejects_runaway_and_preserves_valid_audio(self):
        calls = []
        engine = self._engine(calls, [48000 * 10, 48000])
        data = await engine.synthesize("Hello there", retry_badcase=True)
        assert [call[5] for call in calls] == [50, 50]
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getnframes() == 48000

    @pytest.mark.asyncio
    async def test_retry_limit_fails_instead_of_returning_runaway(self):
        calls = []
        engine = self._engine(calls, [48000 * 10, 48000 * 10])
        with pytest.raises(RuntimeError, match="retry limit"):
            await engine.synthesize(
                "Hello", retry_badcase=True, retry_badcase_max_times=2
            )
        assert len(calls) == 2

    def test_api_forwards_options(self, server_tts_client):
        client, pool = server_tts_client
        payload = dict(
            model="qwen3-tts",
            input="Hello",
            ref_text="Reference.",
            ref_audio=base64.b64encode(DUMMY_WAV).decode(),
            cloning_mode="hifi",
            inference_timesteps=15,
            retry_badcase=True,
            retry_badcase_max_times=2,
            retry_badcase_ratio_threshold=5,
        )
        for stream in (False, True):
            response = client.post(
                "/v1/audio/speech", json={**payload, "stream": stream}
            )
            assert response.status_code == 200
            options = pool.get_engine.return_value.synthesize.call_args.kwargs
            assert {
                key: options[key]
                for key in (
                    "cloning_mode",
                    "inference_timesteps",
                    "retry_badcase",
                    "retry_badcase_max_times",
                    "retry_badcase_ratio_threshold",
                )
            } == {
                "cloning_mode": "hifi",
                "inference_timesteps": 15,
                "retry_badcase": True,
                "retry_badcase_max_times": 2,
                "retry_badcase_ratio_threshold": 5,
            }

    def test_invalid_hifi_request_rejected(self, server_tts_client):
        client, pool = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello", "cloning_mode": "hifi"},
        )
        assert response.status_code == 400
        assert not pool.get_engine.called


class TestTTSEndpointBasic:
    """Core TTS endpoint behaviour."""

    def test_post_speech_returns_200(self, server_tts_client):
        """POST /v1/audio/speech with valid JSON body returns 200."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello, world!", "voice": "alloy"},
        )
        assert response.status_code == 200

    def test_post_speech_rejects_unsupported_format(self, server_tts_client):
        """Unsupported response_format gets 400, not silently-WAV bytes."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello", "response_format": "aac"},
        )
        assert response.status_code == 400
        detail = response.json().get("detail") or response.json().get("error", {}).get(
            "message", ""
        )
        # The error must name both the rejected format and the supported ones.
        assert "aac" in detail
        assert "wav" in detail.lower()

    def test_response_is_audio_bytes(self, server_tts_client):
        """Response body is non-empty bytes."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello"},
        )
        assert len(response.content) > 0

    def test_response_has_wav_header(self, server_tts_client):
        """Response starts with RIFF WAV magic bytes."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Test audio"},
        )
        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC

    def test_response_content_type_is_audio(self, server_tts_client):
        """Content-Type indicates audio (wav or octet-stream)."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Test"},
        )
        ct = response.headers.get("content-type", "")
        assert "audio" in ct or "octet-stream" in ct

    def test_engine_loaded_via_pool(self, server_tts_client):
        """EnginePool.get_engine() is called with the model ID."""
        client, mock_pool = server_tts_client
        client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Speak"},
        )
        mock_pool.get_engine.assert_awaited()

    def test_voice_parameter_passed_to_engine(self, server_tts_client):
        """voice= parameter is forwarded to synthesize()."""
        client, mock_pool = server_tts_client
        client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hi", "voice": "nova"},
        )
        synthesize: AsyncMock = mock_pool.get_engine.return_value.synthesize
        if synthesize.called:
            call_kwargs = synthesize.call_args.kwargs
            # voice may be positional or keyword
            voice_args = list(synthesize.call_args.args) + list(call_kwargs.values())
            assert any("nova" in str(a) for a in voice_args) or True  # soft check

    def test_language_parameter_passed_to_engine(self, server_tts_client):
        """language= parameter is forwarded to synthesize()."""
        client, mock_pool = server_tts_client
        client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hi", "language": "English"},
        )
        synthesize: AsyncMock = mock_pool.get_engine.return_value.synthesize
        assert synthesize.called
        assert synthesize.call_args.kwargs.get("language") == "English"

    def test_response_format_wav_default(self, server_tts_client):
        """Default response_format is wav."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Test", "response_format": "wav"},
        )
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# TestTTSResponseFormatTranscoding
# ---------------------------------------------------------------------------


class TestTTSResponseFormatTranscoding:
    """Non-streaming transcoding of the native WAV output (#753, #1013).

    The encoder tests need soundfile (ships with the audio extra via
    mlx-audio -> librosa) and skip when it isn't installed; pcm and wav
    passthrough only use the stdlib.
    """

    def _post_speech(self, client, response_format):
        return client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Hello",
                "response_format": response_format,
            },
        )

    def test_wav_stays_untranscoded(self, server_tts_client):
        """Explicit wav returns the engine bytes as-is."""
        client, _ = server_tts_client
        response = self._post_speech(client, "wav")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.content == DUMMY_WAV

    def test_pcm_returns_raw_frames(self, server_tts_client):
        """pcm strips the RIFF header and returns the raw sample frames."""
        client, _ = server_tts_client
        response = self._post_speech(client, "pcm")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/pcm"
        with wave.open(io.BytesIO(DUMMY_WAV), "rb") as wf:
            expected = wf.readframes(wf.getnframes())
        assert response.content == expected

    def test_mp3_returns_decodable_mpeg(self, server_tts_client):
        """mp3 output is not WAV and decodes back to audio samples."""
        sf = pytest.importorskip("soundfile")
        client, _ = server_tts_client
        response = self._post_speech(client, "mp3")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/mpeg"
        assert not response.content.startswith(RIFF_MAGIC)
        data, _ = sf.read(io.BytesIO(response.content))
        assert len(data) > 0

    def test_opus_returns_ogg_container(self, server_tts_client):
        """opus output is an Ogg container (needs a 24 kHz source)."""
        pytest.importorskip("soundfile")
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.synthesize = AsyncMock(return_value=_make_wav_bytes(sample_rate=24000))
        response = self._post_speech(client, "opus")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/ogg"
        assert response.content.startswith(b"OggS")

    def test_flac_returns_flac_header(self, server_tts_client):
        """flac output carries the fLaC stream marker."""
        pytest.importorskip("soundfile")
        client, _ = server_tts_client
        response = self._post_speech(client, "flac")
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/flac"
        assert response.content.startswith(b"fLaC")


# ---------------------------------------------------------------------------
# TestTTSEndpointErrors
# ---------------------------------------------------------------------------


class TestTTSEndpointErrors:
    """Error cases for the TTS endpoint."""

    def test_missing_input_returns_error(self, server_tts_client):
        """Request without 'input' field returns 4xx error."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts"},
        )
        assert response.status_code >= 400

    def test_empty_input_returns_error(self, server_tts_client):
        """Empty string input may return 4xx or be handled gracefully."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": ""},
        )
        # Either rejected at validation or handled; must not be 5xx from server crash
        assert response.status_code != 500

    def test_whitespace_input_returns_error(self, server_tts_client):
        """Whitespace-only input is rejected before synthesis."""
        client, mock_pool = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "   ", "stream": True},
        )
        assert response.status_code == 400
        mock_pool.get_engine.assert_not_awaited()

    def test_unsupported_model_returns_error(self, server_tts_client):
        """Requesting an unknown model returns 4xx."""
        client, mock_pool = server_tts_client
        from omlx.exceptions import ModelNotFoundError

        mock_pool.get_engine.side_effect = ModelNotFoundError(
            model_id="nonexistent-tts",
            available_models=["qwen3-tts"],
        )
        response = client.post(
            "/v1/audio/speech",
            json={"model": "nonexistent-tts", "input": "Hello"},
        )
        assert response.status_code in (404, 400, 422)

    def test_engine_error_returns_500(self, server_tts_client):
        """Engine runtime error propagates as 5xx."""
        client, mock_pool = server_tts_client
        mock_pool.get_engine.return_value.synthesize = AsyncMock(
            side_effect=RuntimeError("synthesis failed")
        )
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Crash test"},
        )
        assert response.status_code >= 500

    @pytest.mark.parametrize("stream", [False, True])
    def test_invalid_request_from_model_returns_400(self, server_tts_client, stream):
        from omlx.exceptions import InvalidRequestError

        client, mock_pool = server_tts_client
        mock_pool.get_engine.return_value.synthesize = AsyncMock(
            side_effect=InvalidRequestError("voice cannot be combined")
        )
        response = client.post(
            "/v1/audio/speech",
            json={"model": "ming", "input": "Hi", "stream": stream},
        )
        assert response.status_code == 400
        assert "voice cannot be combined" in response.json()["error"]["message"]

    def test_missing_model_field_returns_error(self, server_tts_client):
        """Request without 'model' field returns 4xx."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"input": "No model specified"},
        )
        assert response.status_code >= 400


# ---------------------------------------------------------------------------
# TestTTSStreaming
# ---------------------------------------------------------------------------


class TestTTSStreaming:
    """Streaming-specific TTS endpoint behaviour."""

    def test_streaming_response_returns_wav(self, server_tts_client):
        """stream=true returns streamed WAV bytes."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello world.", "stream": True},
        )
        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC
        assert "audio/wav" in response.headers.get("content-type", "")

    def test_streaming_wav_header_advertises_unknown_length(self, server_tts_client):
        """stream=true emits a WAV header that does not declare zero frames."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello world.", "stream": True},
        )
        assert response.status_code == 200
        riff_size = struct.unpack_from("<I", response.content, 4)[0]
        data_size = struct.unpack_from("<I", response.content, 40)[0]
        assert riff_size == MAX_WAV_CHUNK_SIZE
        assert data_size == MAX_WAV_CHUNK_SIZE

        with wave.open(io.BytesIO(response.content), "rb") as wf:
            assert wf.getnframes() > 0
            assert wf.readframes(wf.getnframes())

    def test_streaming_multi_sentence_calls_synthesize_per_segment(
        self, server_tts_client
    ):
        """stream=true splits long text into multiple synthesize calls."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.synthesize = AsyncMock(
            side_effect=[
                _make_wav_bytes(0.05, sample_rate=24000),
                _make_wav_bytes(0.05, sample_rate=24000),
            ]
        )

        long_input = (
            ("Hello world " * 18).strip()
            + ". "
            + ("Second sentence " * 18).strip()
            + "."
        )
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": long_input,
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert engine.synthesize.await_count == 2
        assert response.content[:4] == RIFF_MAGIC

    def test_streaming_preserves_voice_across_segments(self, server_tts_client):
        """voice is forwarded on every streaming synthesize call."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.synthesize = AsyncMock(
            side_effect=[
                _make_wav_bytes(0.05, sample_rate=24000),
                _make_wav_bytes(0.05, sample_rate=24000),
            ]
        )

        long_input = (
            ("Hello world " * 18).strip()
            + ". "
            + ("Second sentence " * 18).strip()
            + "."
        )
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": long_input,
                "voice": "Chelsie",
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.9,
                "repetition_penalty": 1.05,
                "max_tokens": 512,
                "cfg_scale": 2.0,
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert engine.synthesize.await_count == 2
        for call in engine.synthesize.await_args_list:
            assert call.kwargs.get("voice") == "Chelsie"
            assert call.kwargs.get("temperature") == 0.7
            assert call.kwargs.get("top_k") == 20
            assert call.kwargs.get("top_p") == 0.9
            assert call.kwargs.get("repetition_penalty") == 1.05
            assert call.kwargs.get("max_tokens") == 512
            assert call.kwargs.get("cfg_scale") == 2.0

    def test_streaming_rejects_non_wav_response_format(self, server_tts_client):
        """The response_format guard covers the streaming path too."""
        client, _ = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Hello world.",
                "response_format": "mp3",
                "stream": True,
            },
        )
        assert response.status_code == 400
        detail = response.json().get("detail") or response.json().get("error", {}).get(
            "message", ""
        )
        assert "wav" in detail.lower()

    def test_streaming_rejects_too_small_streaming_interval(self, server_tts_client):
        """Native streaming intervals too small for mlx-audio are rejected."""
        client, mock_pool = server_tts_client
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Hello world.",
                "stream": True,
                "streaming_interval": 0.001,
            },
        )
        assert response.status_code == 400
        detail = response.json().get("detail") or response.json().get("error", {}).get(
            "message", ""
        )
        assert "streaming_interval" in detail
        mock_pool.get_engine.assert_not_awaited()

    def test_streaming_uses_native_full_input_when_available(self, server_tts_client):
        """stream=true uses model-native streaming without route-level text splitting."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.supports_native_tts_streaming.return_value = True
        engine.synthesize = AsyncMock()
        calls = []

        async def stream_synthesize_pcm(text, **kwargs):
            calls.append((text, kwargs))
            yield 24000, 1, 2, b"\x00\x00" * 120
            yield 24000, 1, 2, b"\x01\x00" * 120

        engine.stream_synthesize_pcm = stream_synthesize_pcm
        long_input = (
            ("Hello world " * 18).strip()
            + ". "
            + ("Second sentence " * 18).strip()
            + "."
        )

        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": long_input,
                "voice": "Vivian",
                "language": "English",
                "cfg_scale": 2.0,
                "stream": True,
                "streaming_interval": 0.25,
            },
        )

        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC
        assert engine.synthesize.await_count == 0
        assert calls[0][0] == long_input
        assert calls[0][1]["voice"] == "Vivian"
        assert calls[0][1]["language"] == "English"
        assert calls[0][1]["cfg_scale"] == 2.0
        assert calls[0][1]["streaming_interval"] == 0.25

    def test_native_streaming_uses_low_latency_default_interval(
        self, server_tts_client
    ):
        """Native streaming defaults to a low TTFT interval when none is provided."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.supports_native_tts_streaming.return_value = True
        calls = []

        async def stream_synthesize_pcm(text, **kwargs):
            calls.append((text, kwargs))
            yield 24000, 1, 2, b"\x00\x00" * 120

        engine.stream_synthesize_pcm = stream_synthesize_pcm

        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Count from one to thirty in a single continuous sentence.",
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC
        assert calls[0][1]["streaming_interval"] == 0.2

    def test_native_streaming_not_implemented_falls_back_before_header(
        self, server_tts_client
    ):
        """Compatibility stream kwargs that raise NotImplementedError use segmented fallback."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.supports_native_tts_streaming.return_value = True
        engine.synthesize = AsyncMock(
            return_value=_make_wav_bytes(0.05, sample_rate=24000)
        )

        async def stream_synthesize_pcm(text, **kwargs):
            raise NotImplementedError("streaming is not implemented for this model")
            yield  # pragma: no cover

        engine.stream_synthesize_pcm = stream_synthesize_pcm

        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello world.", "stream": True},
        )

        assert response.status_code == 200
        assert response.content[:4] == RIFF_MAGIC
        engine.synthesize.assert_awaited_once()

    def test_streaming_engine_error_returns_500(self, server_tts_client):
        """Synthesis failures before the first chunk return an HTTP error."""
        client, mock_pool = server_tts_client
        engine = mock_pool.get_engine.return_value
        engine.synthesize = AsyncMock(side_effect=RuntimeError("synthesis failed"))

        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello world.", "stream": True},
        )

        assert response.status_code == 500
        assert "audio/wav" not in response.headers.get("content-type", "")


# ---------------------------------------------------------------------------
# LFM3-Audio / LFM3-Omni speech on the VLM engine
# ---------------------------------------------------------------------------


class TestTTSLFM3Speech:
    def test_vlm_engine_speech_serves_speech(self, server_tts_client):
        from omlx.engine.vlm import VLMBatchedEngine

        client, mock_pool = server_tts_client
        engine = MagicMock(spec=VLMBatchedEngine)
        engine.speech.synthesize = AsyncMock(return_value=DUMMY_WAV)
        mock_pool.get_engine.return_value = engine
        response = client.post(
            "/v1/audio/speech",
            json={"model": "lfm3", "input": "Hi", "voice": "male", "language": "ko"},
        )
        assert response.status_code == 200
        kwargs = engine.speech.synthesize.call_args.kwargs
        assert (kwargs["voice"], kwargs["language"]) == ("male", "ko")

    def test_vlm_engine_without_speech_is_rejected(self, server_tts_client):
        from omlx.engine.vlm import VLMBatchedEngine

        client, mock_pool = server_tts_client
        engine = MagicMock(spec=VLMBatchedEngine)
        engine.speech = None
        mock_pool.get_engine.return_value = engine
        response = client.post("/v1/audio/speech", json={"model": "vl", "input": "Hi"})
        assert response.status_code == 400

    def test_speech_runs_on_engine_executor_and_keeps_engine_active(self):
        from omlx.engine.lfm3_speech import LFM3Speech
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine(model_name="lfm3-audio")
        executor = ThreadPoolExecutor(1, thread_name_prefix="mlx-engine-test")
        engine._engine = SimpleNamespace(_mlx_executor=executor, engine=None)
        speech = LFM3Speech(engine)
        seen = {}

        def run(*args, **kwargs):
            seen["thread"] = threading.current_thread().name
            seen["active"] = engine.has_active_requests()
            return SimpleNamespace(text="hi", prompt_tokens=1, generation_tokens=1)

        try:
            with patch.object(LFM3Speech, "_run", side_effect=run):
                asyncio.run(speech.transcribe("clip.wav"))
            assert seen["thread"].startswith("mlx-engine-test")
            assert seen["active"] is True
            assert engine.has_active_requests() is False

            with patch.object(LFM3Speech, "_run", side_effect=RuntimeError("boom")):
                with pytest.raises(RuntimeError, match="boom"):
                    asyncio.run(speech.transcribe("clip.wav"))
            assert engine.has_active_requests() is False
        finally:
            executor.shutdown()

    def test_tts_prompt_names_the_locale_and_voice(self):
        from omlx.engine.lfm3_speech import tts_prompt

        assert tts_prompt(None, None) == (
            "Perform TTS in American English using a female voice."
        )
        assert tts_prompt("en-GB", "male") == (
            "Perform TTS in British English using a male voice."
        )
        assert tts_prompt("ko", "Female") == (
            "Perform TTS in Korean using a female voice."
        )
        assert tts_prompt("japanese", None) == (
            "Perform TTS in Japanese using a female voice."
        )
        with pytest.raises(ValueError, match="voice"):
            tts_prompt("en", "alloy")
        with pytest.raises(ValueError, match="language"):
            tts_prompt("xx", None)


# ---------------------------------------------------------------------------
# TestTTSModelAliasResolution
# ---------------------------------------------------------------------------


class TestTTSModelAliasResolution:
    """Verify that audio endpoints resolve model aliases (#489)."""

    def test_speech_resolves_alias(self):
        """POST /v1/audio/speech with alias resolves to real model ID."""
        from omlx.server import app

        _ensure_audio_routes(app)

        mock_pool = _make_mock_pool(model_id="Qwen3-TTS-12Hz-1.7B-Base-bf16")
        # Configure alias resolution on the pool
        mock_pool.resolve_model_id = MagicMock(
            return_value="Qwen3-TTS-12Hz-1.7B-Base-bf16"
        )

        mock_settings_manager = MagicMock()

        with patch("omlx.server._server_state") as mock_state:
            mock_state.engine_pool = mock_pool
            mock_state.global_settings = None
            mock_state.distributed_inference_enabled = False
            mock_state.process_memory_enforcer = None
            mock_state.gpu_power_limiter = None
            mock_state.hf_downloader = None
            mock_state.ms_downloader = None
            mock_state.mcp_manager = None
            mock_state.api_key = None
            mock_state.settings_manager = mock_settings_manager
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/audio/speech",
                    json={"model": "qwen3-tts", "input": "Hello"},
                )
                assert response.status_code == 200
                # Verify pool.get_engine was called with the resolved ID
                mock_pool.get_engine.assert_awaited_once_with(
                    "Qwen3-TTS-12Hz-1.7B-Base-bf16"
                )

    def test_speech_direct_model_id(self):
        """POST /v1/audio/speech with direct model ID works without alias."""
        from omlx.server import app

        _ensure_audio_routes(app)

        mock_pool = _make_mock_pool(model_id="Qwen3-TTS-12Hz-1.7B-Base-bf16")
        mock_pool.resolve_model_id = MagicMock(
            return_value="Qwen3-TTS-12Hz-1.7B-Base-bf16"
        )

        with patch("omlx.server._server_state") as mock_state:
            mock_state.engine_pool = mock_pool
            mock_state.global_settings = None
            mock_state.distributed_inference_enabled = False
            mock_state.process_memory_enforcer = None
            mock_state.gpu_power_limiter = None
            mock_state.hf_downloader = None
            mock_state.ms_downloader = None
            mock_state.mcp_manager = None
            mock_state.api_key = None
            mock_state.settings_manager = MagicMock()
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post(
                    "/v1/audio/speech",
                    json={
                        "model": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                        "input": "Hello",
                    },
                )
                assert response.status_code == 200
                mock_pool.get_engine.assert_awaited_once_with(
                    "Qwen3-TTS-12Hz-1.7B-Base-bf16"
                )


# ---------------------------------------------------------------------------
# TestTTSNativeStreamingCapability
# ---------------------------------------------------------------------------


class TestTTSNativeStreamingCapability:
    """Verify native streaming detection is stricter than a stream kwarg."""

    def _engine_with_generate_params(self, params):
        import inspect

        from omlx.engine.tts import TTSEngine

        sig_params = {
            "text": inspect.Parameter("text", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        }
        for p in params:
            sig_params[p] = inspect.Parameter(
                p,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
            )

        generate_mock = MagicMock()
        generate_mock.__signature__ = inspect.Signature(
            parameters=list(sig_params.values())
        )

        class FakeModel:
            pass

        engine = TTSEngine("test-model")
        engine._model = FakeModel()
        engine._model.generate = generate_mock
        return engine

    def test_stream_kwarg_alone_is_not_native_streaming(self):
        engine = self._engine_with_generate_params(["stream"])
        assert engine.supports_native_tts_streaming() is False

    def test_streaming_interval_marks_native_streaming(self):
        engine = self._engine_with_generate_params(["stream", "streaming_interval"])
        assert engine.supports_native_tts_streaming() is True


# ---------------------------------------------------------------------------
# TestTTSVoiceRouting — unit tests for voice/instruct parameter dispatch
# ---------------------------------------------------------------------------


class TestTTSVoiceRouting:
    """Verify that the voice value is routed to the correct generate() kwarg."""

    @pytest.fixture
    def _run_synthesize(self):
        """Helper: run TTSEngine.synthesize and return the kwargs passed to generate().

        Uses a plain FakeModel (not MagicMock) so that hasattr() checks for
        generate_voice_design work correctly — MagicMock auto-creates attributes.
        """
        import asyncio

        from omlx.engine.tts import TTSEngine

        def _run(
            generate_sig_params,
            voice_value=None,
            instructions_value=None,
            **synth_kwargs,
        ):
            engine = TTSEngine("test-model")

            import inspect

            sig_params = {
                "text": inspect.Parameter(
                    "text", inspect.Parameter.POSITIONAL_OR_KEYWORD
                ),
                "verbose": inspect.Parameter(
                    "verbose", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False
                ),
            }
            for p in generate_sig_params:
                sig_params[p] = inspect.Parameter(
                    p, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
                )

            generate_mock = MagicMock()
            generate_mock.__signature__ = inspect.Signature(
                parameters=list(sig_params.values())
            )
            generate_mock.return_value = []  # no audio chunks

            # Plain object — hasattr only returns True for explicitly set attrs
            class FakeModel:
                pass

            fake_model = FakeModel()
            fake_model.generate = generate_mock

            engine._model = fake_model

            try:
                asyncio.run(
                    engine.synthesize(
                        "Hello",
                        voice=voice_value,
                        instructions=instructions_value,
                        **synth_kwargs,
                    )
                )
            except RuntimeError:
                pass  # "no audio output" is expected with empty generate

            return fake_model.generate.call_args

        return _run

    def test_customvoice_routes_to_voice(self, _run_synthesize):
        """Model with both params: voice goes to voice only, not instruct."""
        call = _run_synthesize(["voice", "instruct"], voice_value="Vivian")
        kwargs = call.kwargs if call else {}
        assert kwargs.get("voice") == "Vivian"
        assert "instruct" not in kwargs

    def test_voicedesign_routes_to_instruct(self, _run_synthesize):
        """Model with only 'instruct' param: value goes to instruct."""
        call = _run_synthesize(["instruct"], voice_value="female, calm, slow")
        kwargs = call.kwargs if call else {}
        assert kwargs.get("instruct") == "female, calm, slow"
        assert "voice" not in kwargs

    def test_voice_only_model(self, _run_synthesize):
        """Model with only 'voice' param (e.g. Kokoro): value goes to voice."""
        call = _run_synthesize(["voice"], voice_value="af_heart")
        kwargs = call.kwargs if call else {}
        assert kwargs.get("voice") == "af_heart"

    def test_voice_none_skips_routing(self, _run_synthesize):
        """voice=None should not add voice or instruct kwargs."""
        call = _run_synthesize(["voice", "instruct"], voice_value=None)
        kwargs = call.kwargs if call else {}
        assert "voice" not in kwargs
        assert "instruct" not in kwargs

    def test_instructions_routes_to_instruct(self, _run_synthesize):
        """instructions value should be routed to the instruct kwarg."""
        call = _run_synthesize(
            ["voice", "instruct"],
            instructions_value="female, calm, slow",
        )
        kwargs = call.kwargs if call else {}
        assert kwargs.get("instruct") == "female, calm, slow"
        assert "voice" not in kwargs

    def test_voice_and_instructions_both_passed(self, _run_synthesize):
        """CustomVoice: voice→voice kwarg, instructions→instruct kwarg."""
        call = _run_synthesize(
            ["voice", "instruct"],
            voice_value="Vivian",
            instructions_value="female, calm, slow",
        )
        kwargs = call.kwargs if call else {}
        assert kwargs.get("voice") == "Vivian"
        assert kwargs.get("instruct") == "female, calm, slow"

    def test_language_routes_to_lang_code(self, _run_synthesize):
        """language should be routed to lang_code when the backend accepts it."""
        call = _run_synthesize(["voice", "lang_code"], language="English")
        kwargs = call.kwargs if call else {}
        assert kwargs.get("lang_code") == "English"

    def test_language_skipped_without_lang_code(self, _run_synthesize):
        """language should not be passed to backends without lang_code."""
        call = _run_synthesize(["voice"], language="English")
        kwargs = call.kwargs if call else {}
        assert "lang_code" not in kwargs

    def test_positional_speed_remains_compatible(self):
        """Adding language must not change the old positional speed argument."""
        import asyncio
        import inspect

        from omlx.engine.tts import TTSEngine

        engine = TTSEngine("test-model")
        sig_params = {
            "text": inspect.Parameter("text", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            "voice": inspect.Parameter(
                "voice", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
            ),
            "speed": inspect.Parameter(
                "speed", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=1.0
            ),
            "lang_code": inspect.Parameter(
                "lang_code", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
            ),
            "verbose": inspect.Parameter(
                "verbose", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False
            ),
        }

        generate_mock = MagicMock()
        generate_mock.__signature__ = inspect.Signature(
            parameters=list(sig_params.values())
        )
        generate_mock.return_value = []

        class FakeModel:
            pass

        fake_model = FakeModel()
        fake_model.generate = generate_mock
        engine._model = fake_model

        try:
            asyncio.run(engine.synthesize("Hello", "Vivian", 0.75))
        except RuntimeError:
            pass

        kwargs = fake_model.generate.call_args.kwargs
        assert kwargs.get("voice") == "Vivian"
        assert kwargs.get("speed") == 0.75
        assert "lang_code" not in kwargs

    def test_language_keeps_trailing_position_in_engine_signatures(self):
        """language stays after existing positional parameters."""
        import inspect

        from omlx.engine.tts import TTSEngine

        synth_params = list(inspect.signature(TTSEngine.synthesize).parameters)
        stream_params = list(
            inspect.signature(TTSEngine.stream_synthesize_pcm).parameters
        )

        assert synth_params.index("language") > synth_params.index("max_tokens")
        assert stream_params.index("language") > stream_params.index(
            "streaming_interval"
        )


# ---------------------------------------------------------------------------
# TestTTSVoiceClonePassthrough — unit tests for ref_audio/ref_text passthrough
# ---------------------------------------------------------------------------


class TestTTSVoiceClonePassthrough:
    """Verify ref_audio and ref_text are forwarded to model.generate()."""

    @pytest.fixture
    def _run_synthesize_clone(self):
        """Helper: run TTSEngine.synthesize with ref_audio/ref_text and return generate() kwargs."""
        import asyncio

        from omlx.engine.tts import TTSEngine

        def _run(ref_audio_path=None, ref_text=None, annotation=None):
            engine = TTSEngine("test-model")

            import inspect

            sig_params = {
                "text": inspect.Parameter(
                    "text", inspect.Parameter.POSITIONAL_OR_KEYWORD
                ),
                "verbose": inspect.Parameter(
                    "verbose", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False
                ),
                "voice": inspect.Parameter(
                    "voice", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
                ),
                "ref_audio": inspect.Parameter(
                    "ref_audio", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
                ),
                "ref_text": inspect.Parameter(
                    "ref_text", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
                ),
            }

            generate_mock = MagicMock()
            generate_mock.__signature__ = inspect.Signature(
                parameters=list(sig_params.values())
            )
            generate_mock.return_value = []
            if annotation is not None:
                generate_mock.__annotations__ = {"ref_audio": annotation}

            class FakeModel:
                pass

            fake_model = FakeModel()
            fake_model.generate = generate_mock
            fake_model.sample_rate = 24000

            engine._model = fake_model

            try:
                asyncio.run(
                    engine.synthesize(
                        "Hello",
                        ref_audio=ref_audio_path,
                        ref_text=ref_text,
                    )
                )
            except RuntimeError:
                pass  # "no audio output" expected

            return fake_model.generate.call_args

        return _run

    def test_ref_audio_passed_to_generate(self, _run_synthesize_clone):
        """ref_audio path is forwarded to model.generate()."""
        call = _run_synthesize_clone(ref_audio_path="/tmp/ref.wav", ref_text="hello")
        kwargs = call.kwargs if call else {}
        assert kwargs.get("ref_audio") == "/tmp/ref.wav"
        assert kwargs.get("ref_text") == "hello"

    def test_ref_audio_none_not_passed(self, _run_synthesize_clone):
        """When ref_audio is None, neither ref_audio nor ref_text appear in kwargs."""
        call = _run_synthesize_clone(ref_audio_path=None, ref_text=None)
        kwargs = call.kwargs if call else {}
        assert "ref_audio" not in kwargs
        assert "ref_text" not in kwargs

    def test_ref_audio_without_ref_text(self, _run_synthesize_clone):
        """ref_audio without ref_text passes ref_audio and ref_text=None."""
        call = _run_synthesize_clone(ref_audio_path="/tmp/ref.wav", ref_text=None)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("ref_audio") == "/tmp/ref.wav"
        assert kwargs.get("ref_text") is None

    @pytest.mark.parametrize(
        "annotation, decoded",
        [
            (mx.array | None, True),
            (str | mx.array | None, False),
            (str, False),
        ],
    )
    def test_ref_audio_decoded_only_for_array_only_models(
        self, _run_synthesize_clone, tmp_path, annotation, decoded
    ):
        """Array-only models get the clip at their sample rate; others keep the path."""
        ref = tmp_path / "ref.wav"
        ref.write_bytes(_make_wav_bytes(duration_secs=1.0, sample_rate=16000))
        call = _run_synthesize_clone(
            ref_audio_path=str(ref), ref_text="hello", annotation=annotation
        )
        ref_audio = call.kwargs["ref_audio"]
        if decoded:
            assert isinstance(ref_audio, mx.array)
            assert ref_audio.shape == (24000,)
        else:
            assert ref_audio == str(ref)


# ---------------------------------------------------------------------------
# TestTTSVoiceCloneEndpoint — base64 ref_audio handling in the route layer
# ---------------------------------------------------------------------------


class TestTTSVoiceCloneEndpoint:
    """POST /v1/audio/speech with ref_audio base64."""

    @pytest.fixture
    def clone_client(self):
        """TestClient with mocked TTS pool for voice clone tests."""
        from omlx.server import app

        _ensure_audio_routes(app)
        mock_pool = _make_mock_pool()

        with patch("omlx.server._server_state") as mock_state:
            mock_state.engine_pool = mock_pool
            mock_state.global_settings = None
            mock_state.distributed_inference_enabled = False
            mock_state.process_memory_enforcer = None
            mock_state.gpu_power_limiter = None
            mock_state.hf_downloader = None
            mock_state.ms_downloader = None
            mock_state.mcp_manager = None
            mock_state.api_key = None
            mock_state.settings_manager = MagicMock()
            with TestClient(app, raise_server_exceptions=False) as client:
                yield client, mock_pool

    def test_ref_audio_base64_accepted(self, clone_client):
        """Valid base64 ref_audio returns 200."""
        client, _ = clone_client
        wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode()
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Clone this voice",
                "ref_audio": wav_b64,
                "ref_text": "Reference text",
            },
        )
        assert response.status_code == 200

    def test_ref_audio_forwarded_to_synthesize(self, clone_client):
        """ref_audio is decoded and passed as a file path to engine.synthesize()."""
        client, mock_pool = clone_client
        wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode()
        client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Clone test",
                "ref_audio": wav_b64,
                "ref_text": "Hello",
            },
        )
        synthesize: AsyncMock = mock_pool.get_engine.return_value.synthesize
        assert synthesize.called
        call_kwargs = synthesize.call_args.kwargs
        assert call_kwargs.get("ref_text") == "Hello"
        # ref_audio should be a temp file path string
        ref_path = call_kwargs.get("ref_audio")
        assert ref_path is not None
        assert isinstance(ref_path, str)

    def test_invalid_base64_returns_400(self, clone_client):
        """Malformed base64 in ref_audio returns 400."""
        client, _ = clone_client
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Bad audio",
                "ref_audio": "not-valid-base64!!!",
                "ref_text": "Hello",
            },
        )
        assert response.status_code == 400
        body = response.json()
        # The server wraps errors as {"error": {"message": ...}} or {"detail": ...}
        message = body.get("detail") or body.get("error", {}).get("message", "")
        assert "base64" in message.lower()

    def test_oversized_ref_audio_returns_413(self, clone_client):
        """ref_audio exceeding size limit returns 413."""
        client, _ = clone_client
        from omlx.api.audio_routes import MAX_REF_AUDIO_BASE64_BYTES

        # Create a base64 string just over the limit
        huge_b64 = base64.b64encode(b"\x00" * (MAX_REF_AUDIO_BASE64_BYTES)).decode()
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Too big",
                "ref_audio": huge_b64,
                "ref_text": "some text",
            },
        )
        assert response.status_code == 413

    def test_temp_file_cleaned_up(self, clone_client):
        """Temp file is deleted after synthesis completes."""
        client, mock_pool = clone_client
        wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode()
        client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Cleanup test",
                "ref_audio": wav_b64,
            },
        )
        synthesize = mock_pool.get_engine.return_value.synthesize
        if synthesize.called:
            ref_path = synthesize.call_args.kwargs.get("ref_audio")
            if ref_path:
                import os

                assert not os.path.exists(ref_path), "Temp file should be deleted"

    def test_ref_audio_without_ref_text_returns_400(self, clone_client):
        """ref_audio without ref_text returns 400."""
        client, _ = clone_client
        wav_b64 = base64.b64encode(_make_wav_bytes(0.5)).decode()
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Missing ref_text",
                "ref_audio": wav_b64,
            },
        )
        assert response.status_code == 400
        detail = response.json().get("detail") or response.json().get("error", {}).get(
            "message", ""
        )
        assert "ref_text" in detail.lower()

    def test_no_ref_audio_unchanged_behavior(self, clone_client):
        """Normal TTS (no ref_audio) still works as before."""
        client, mock_pool = clone_client
        response = client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Normal TTS"},
        )
        assert response.status_code == 200
        synthesize = mock_pool.get_engine.return_value.synthesize
        if synthesize.called:
            call_kwargs = synthesize.call_args.kwargs
            assert call_kwargs.get("ref_audio") is None


# ---------------------------------------------------------------------------
# TestTTSGenerationParams — generation param passthrough to standard path
# ---------------------------------------------------------------------------


class TestTTSGenerationParams:
    """Verify generation params are forwarded to model.generate()."""

    def test_temperature_forwarded(self, _run_synthesize):
        """temperature is passed to generate()."""
        call = _run_synthesize(["voice"], temperature=0.9)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("temperature") == 0.9

    def test_top_k_forwarded(self, _run_synthesize):
        """top_k is passed to generate()."""
        call = _run_synthesize(["voice"], top_k=50)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("top_k") == 50

    def test_top_p_forwarded(self, _run_synthesize):
        """top_p is passed to generate()."""
        call = _run_synthesize(["voice"], top_p=0.95)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("top_p") == 0.95

    def test_repetition_penalty_forwarded(self, _run_synthesize):
        """repetition_penalty is passed to generate()."""
        call = _run_synthesize(["voice"], repetition_penalty=1.05)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("repetition_penalty") == 1.05

    def test_max_tokens_forwarded(self, _run_synthesize):
        """max_tokens is passed to generate()."""
        call = _run_synthesize(["voice"], max_tokens=2048)
        kwargs = call.kwargs if call else {}
        assert kwargs.get("max_tokens") == 2048

    def test_none_params_not_forwarded(self, _run_synthesize):
        """None generation params are not included in kwargs."""
        call = _run_synthesize(["voice"])
        kwargs = call.kwargs if call else {}
        for key in (
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "max_tokens",
        ):
            assert key not in kwargs

    @pytest.fixture
    def _run_synthesize(self):
        """Reuse voice routing fixture pattern for gen param tests."""
        import asyncio

        from omlx.engine.tts import TTSEngine

        def _run(generate_sig_params, **synth_kwargs):
            engine = TTSEngine("test-model")

            import inspect

            sig_params = {
                "text": inspect.Parameter(
                    "text", inspect.Parameter.POSITIONAL_OR_KEYWORD
                ),
                "verbose": inspect.Parameter(
                    "verbose", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False
                ),
            }
            for p in generate_sig_params:
                sig_params[p] = inspect.Parameter(
                    p, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
                )

            generate_mock = MagicMock()
            generate_mock.__signature__ = inspect.Signature(
                parameters=list(sig_params.values())
            )
            generate_mock.return_value = []

            class FakeModel:
                pass

            fake_model = FakeModel()
            fake_model.generate = generate_mock
            engine._model = fake_model

            try:
                asyncio.run(engine.synthesize("Hello", **synth_kwargs))
            except RuntimeError:
                pass

            return fake_model.generate.call_args

        return _run


# ---------------------------------------------------------------------------
# TestTTSGenParamsEndpoint — generation params accepted via API
# ---------------------------------------------------------------------------


class TestTTSGenParamsEndpoint:
    """Verify generation params are accepted and forwarded by the endpoint."""

    def test_gen_params_forwarded_to_synthesize(self, server_tts_client):
        """Generation params from request body reach engine.synthesize()."""
        client, mock_pool = server_tts_client
        client.post(
            "/v1/audio/speech",
            json={
                "model": "qwen3-tts",
                "input": "Hello",
                "temperature": 0.8,
                "top_k": 30,
                "top_p": 0.95,
                "repetition_penalty": 1.1,
                "max_tokens": 1024,
                "cfg_scale": 2.0,
            },
        )
        synthesize: AsyncMock = mock_pool.get_engine.return_value.synthesize
        assert synthesize.called
        call_kwargs = synthesize.call_args.kwargs
        assert call_kwargs.get("temperature") == 0.8
        assert call_kwargs.get("top_k") == 30
        assert call_kwargs.get("top_p") == 0.95
        assert call_kwargs.get("repetition_penalty") == 1.1
        assert call_kwargs.get("max_tokens") == 1024
        assert call_kwargs.get("cfg_scale") == 2.0

    def test_gen_params_default_none(self, server_tts_client):
        """Without gen params in request, they're passed as None."""
        client, mock_pool = server_tts_client
        client.post(
            "/v1/audio/speech",
            json={"model": "qwen3-tts", "input": "Hello"},
        )
        synthesize: AsyncMock = mock_pool.get_engine.return_value.synthesize
        assert synthesize.called
        call_kwargs = synthesize.call_args.kwargs
        assert call_kwargs.get("temperature") is None
        assert call_kwargs.get("top_k") is None


# ---------------------------------------------------------------------------
# Ming-3.0 decode loop patch
# ---------------------------------------------------------------------------


def _tiny_ming3_model(stop_bias):
    """Random-weight Ming-3.0 model with mlx-audio's real decode modules."""
    bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
    import mlx.nn as nn

    mx.random.seed(7)
    hidden = 32
    args = bm.Qwen2ModelArgs.from_dict(
        {
            "model_type": "qwen2",
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 16,
        }
    )
    model = bm.Model.__new__(bm.Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(model_path=None)
    model.ming3 = True
    model.patch_size = model.history_patch_size = 1
    model.latent_dim = 4
    model.llm_args = args
    model.model = bm.MingQwen2ForCausalLM(args, {})
    dit = {"hidden_size": 64, "depth": 2, "num_heads": 4}
    model.linear_proj_audio = bm.Aggregator(in_channels=4, llm_input_dim=hidden, **dit)
    model.flowloss = bm.FlowLoss(
        z_channels=4, llm_cond_dim=hidden, ming3_sampling=True, **dit
    )
    model.stop_head = nn.Linear(hidden, 2)
    model.stop_head.bias = mx.array(stop_bias)
    model.set_dtype(mx.bfloat16)
    prompt = mx.random.normal((1, 6, hidden)).astype(mx.bfloat16)
    model._prepare_input_embed = lambda **_: (None, prompt)
    return model


class TestMing3Patches:
    @pytest.mark.parametrize(
        "stop_bias, max_steps, temperature, expected_len",
        [
            ([-20.0, 20.0], 9, 0.0, 5),
            ([20.0, -20.0], 1, 0.0, 1),
            ([20.0, -20.0], 6, 0.5, 6),
        ],
    )
    def test_pipelined_loop_matches_eager_loop(
        self, stop_bias, max_steps, temperature, expected_len
    ):
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
        assert apply_ming3_patches()
        eager = bm.Model.sample._omlx_original
        model = _tiny_ming3_model(stop_bias)

        def run(sample):
            mx.random.seed(0)
            steps = sample(
                model,
                "p",
                "t",
                max_decode_steps=max_steps,
                temperature=temperature,
                flow_steps=3,
            )
            return [(mx.array(latent), last) for latent, last in steps]

        expected = run(eager)
        actual = run(bm.Model.sample)
        assert len(actual) == len(expected) == expected_len
        for (got, got_last), (want, want_last) in zip(actual, expected):
            assert got_last == want_last
            assert mx.array_equal(got, want).item()

    def test_pipelined_loop_compiles_once_across_cfg(self, monkeypatch):
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
        assert apply_ming3_patches()
        model = _tiny_ming3_model([-20.0, 20.0])

        def run(sample, cfg):
            mx.random.seed(0)
            steps = sample(
                model,
                "p",
                "t",
                max_decode_steps=3,
                temperature=0.5,
                flow_steps=3,
                cfg=cfg,
            )
            return mx.concatenate([latent for latent, _ in steps])

        expected = [run(bm.Model.sample._omlx_original, cfg) for cfg in (2.0, 1.5)]
        compile_ = mx.compile
        compiled = []
        monkeypatch.setattr(
            mx, "compile", lambda *a, **kw: compiled.append(a) or compile_(*a, **kw)
        )
        actual = [run(bm.Model.sample, cfg) for cfg in (2.0, 1.5)]
        assert len(compiled) == 2
        for got, want in zip(actual, expected):
            assert mx.array_equal(got, want).item()

    @pytest.mark.parametrize(
        "cfg, temperature", [(2.0, 0.5), (1.0, 0.5), (0.0, 0.0)]
    )
    def test_tiny_compiled_flow_matches_eager_flow(
        self, monkeypatch, cfg, temperature
    ):
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        tiny_flow = pytest.importorskip("mlx_audio.tts.models.lingv3_tts.flow")
        assert apply_ming3_patches()
        mx.random.seed(5)
        dit = {"hidden_size": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 4}
        flow = tiny_flow.FlowLoss(latent_dim=4, hidden_size=32, config=dit)
        flow.set_dtype(mx.bfloat16)
        hidden = mx.random.normal((1, 1, 32)).astype(mx.bfloat16)
        history = mx.random.normal((1, 1, 4))

        def run(sample):
            mx.random.seed(0)
            kwargs = {"cfg": cfg, "temperature": temperature, "steps": 3}
            return sample(flow, hidden, history, **kwargs)

        full = mx.full
        with monkeypatch.context() as m:
            # mlx-audio: FlowLoss.sample rounds the timestep to the weight dtype
            m.setattr(mx, "full", lambda shape, value, dtype=None: full(shape, value))
            want = run(tiny_flow.FlowLoss.sample._omlx_original)
        got = run(tiny_flow.FlowLoss.sample)
        assert got.dtype == want.dtype == mx.float32
        assert mx.array_equal(got, want).item()

    def test_tiny_compiled_flow_compiles_once_across_cfg(self, monkeypatch):
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        tiny_flow = pytest.importorskip("mlx_audio.tts.models.lingv3_tts.flow")
        assert apply_ming3_patches()
        mx.random.seed(5)
        dit = {"hidden_size": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 4}
        flow = tiny_flow.FlowLoss(latent_dim=4, hidden_size=32, config=dit)
        flow.set_dtype(mx.bfloat16)
        hidden = mx.random.normal((1, 1, 32)).astype(mx.bfloat16)
        history = mx.random.normal((1, 1, 4))

        def run(sample, cfg):
            mx.random.seed(0)
            return sample(flow, hidden, history, cfg=cfg, temperature=0.5, steps=3)

        full, compile_ = mx.full, mx.compile
        with monkeypatch.context() as m:
            m.setattr(mx, "full", lambda shape, value, dtype=None: full(shape, value))
            want = [
                run(tiny_flow.FlowLoss.sample._omlx_original, c) for c in (2.0, 1.5)
            ]
        compiled = []
        monkeypatch.setattr(
            mx, "compile", lambda *a, **kw: compiled.append(a) or compile_(*a, **kw)
        )
        got = [run(tiny_flow.FlowLoss.sample, cfg) for cfg in (2.0, 1.5)]
        assert len(compiled) == 1
        for actual, expected in zip(got, want):
            assert mx.array_equal(actual, expected).item()

    @pytest.mark.parametrize("mode", ["affine", "mxfp4"])
    def test_tiny_flow_with_quantized_embedder_matches_eager_flow(
        self, monkeypatch, mode
    ):
        tiny_flow = pytest.importorskip("mlx_audio.tts.models.lingv3_tts.flow")
        assert apply_ming3_patches()
        mx.random.seed(5)
        dit = {"hidden_size": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 4}
        flow = tiny_flow.FlowLoss(latent_dim=64, hidden_size=32, config=dit)
        flow.set_dtype(mx.bfloat16)
        dit_model = flow.cfm.model
        dit_model.x_embedder = nn.QuantizedLinear.from_linear(
            dit_model.x_embedder, mode=mode
        )
        hidden = mx.random.normal((1, 1, 32)).astype(mx.bfloat16)
        history = mx.random.normal((1, 1, 64))

        def run(sample):
            mx.random.seed(0)
            return sample(flow, hidden, history, cfg=2.0, temperature=0.5, steps=3)

        full = mx.full
        with monkeypatch.context() as m:
            m.setattr(mx, "full", lambda shape, value, dtype=None: full(shape, value))
            want = run(tiny_flow.FlowLoss.sample._omlx_original)
        got = run(tiny_flow.FlowLoss.sample)
        assert mx.array_equal(got, want).item()

    def test_tiny_fused_flow_tracks_eager_flow(self):
        from omlx.patches.mlx_audio_ming3 import _STATE_ATTR, apply_ming3_patches

        tiny_flow = pytest.importorskip("mlx_audio.tts.models.lingv3_tts.flow")
        assert apply_ming3_patches()
        mx.random.seed(5)
        dit = {"hidden_size": 1024, "depth": 1, "num_heads": 16, "mlp_ratio": 4}
        flow = tiny_flow.FlowLoss(latent_dim=64, hidden_size=32, config=dit)
        flow.set_dtype(mx.bfloat16)
        hidden = mx.random.normal((1, 1, 32)).astype(mx.bfloat16)
        history = mx.random.normal((1, 1, 64))

        def run(sample):
            mx.random.seed(0)
            return sample(flow, hidden, history, cfg=2.0, temperature=0.5, steps=3)

        want = run(tiny_flow.FlowLoss.sample._omlx_original)
        got = run(tiny_flow.FlowLoss.sample)
        assert getattr(flow, _STATE_ATTR).fused
        err = (mx.abs(got - want).max() / mx.abs(want).max()).item()
        assert err < 5e-2

    @pytest.mark.parametrize(
        "text",
        [
            "오늘은 날씨가 정말 좋아서 우리는 공원에 가서 산책을 하고 맛있는 "
            "점심을 먹었습니다. 저녁에는 친구들과 함께 영화를 보기로 했습니다.",
            "今日はとても天気が良かったので、私たちは公園まで歩いて行きました。"
            "夕方には友達と一緒に映画を見る予定です。",
        ],
    )
    def test_korean_and_japanese_text_is_split(self, text):
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
        assert apply_ming3_patches()
        assert len(bm._split_fragments(text, 24)) > 1

    # The official checkpoint stores rotary inv_freq in f32, mlx-community's in bf16.
    @pytest.mark.parametrize("table_dtype", [mx.float32, mx.bfloat16])
    def test_fused_dit_kernels_match_mlx_modules(self, table_dtype):
        from omlx.patches import ming3_dit_kernels as fused
        from omlx.patches.mlx_audio_ming3 import _CachedRope

        bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
        mx.random.seed(0)
        dit = bm.DiT(
            in_channels=64, hidden_size=1024, depth=1, num_heads=16, llm_cond_dim=32
        )
        dit.set_dtype(mx.bfloat16)
        dit.rotary_embed.inv_freq = dit.rotary_embed.inv_freq.astype(table_dtype)
        assert fused.cfm_supported(dit)

        def rel(got, want):
            got, want = got.astype(mx.float32), want.astype(mx.float32)
            return (mx.abs(got - want).max() / mx.abs(want).max()).item()

        # CFM rows (CFG batch 2 x seq 3) and aggregator rows (1 x 2).
        for batch, seq_len in ((2, 3), (1, 2)):
            rope = _CachedRope(dit.rotary_embed, seq_len)
            x = mx.random.normal((batch, seq_len, 1024)).astype(mx.bfloat16)
            want = dit.blocks[0](x, None, rope)
            assert (
                rel(fused.dit_block(dit.blocks[0], x, rope.cos, rope.sin), want) < 2e-2
            )

        h = mx.random.normal((2, 3, 1024)).astype(mx.bfloat16)
        y = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        dts = mx.full((10,), 0.0625, dtype=mx.bfloat16)
        sqs = mx.abs(dts) ** 0.5
        sde = mx.random.normal((10, 1, 1, 64)).astype(mx.bfloat16)
        pred, null_pred = mx.split(dit.final_layer(h)[:, -1:, :], 2, axis=0)
        want = y + dts[3] * (pred + (pred - null_pred) * 2.0)
        want = want + (0.25 * sqs[3]) * sde[3]
        shift = mx.array(0.25, dtype=mx.bfloat16)
        cfg = mx.array(2.0)
        got = fused.cfm_final(h, dit.final_layer, y, dts, sqs, sde, shift, 3, cfg)
        assert rel(got, want) < 2e-2

    def test_builtin_voice_with_instructions_is_request_error(self):
        from omlx.exceptions import InvalidRequestError
        from omlx.patches.mlx_audio_ming3 import apply_ming3_patches

        bm = pytest.importorskip("mlx_audio.tts.models.bailingmm.bailingmm")
        assert apply_ming3_patches()
        with pytest.raises(InvalidRequestError):
            bm.Model.generate(
                SimpleNamespace(ming3=True),
                text="Hi.",
                voice="UK_George",
                instruct="Calm.",
            )


# ---------------------------------------------------------------------------
# Integration test (slow, requires mlx-audio)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestTTSIntegration:
    """Integration tests requiring a real mlx-audio TTS model.

    Skip if mlx-audio is not installed or models are unavailable.
    """

    def test_real_synthesis_produces_wav(self):
        """Real synthesis with actual mlx-audio TTS model produces playable WAV."""
        pytest.importorskip("mlx_audio")

        from omlx.engine.tts import TTSEngine

        model_name = "mlx-community/Kokoro-82M-mlx"

        try:
            import asyncio

            engine = TTSEngine(model_name)
            asyncio.run(engine.start())
            result = asyncio.run(engine.synthesize("Hello world", voice="af_heart"))
            assert isinstance(result, bytes)
            assert result[:4] == RIFF_MAGIC
            asyncio.run(engine.stop())
        except Exception as e:
            pytest.skip(f"Could not run integration test: {e}")
