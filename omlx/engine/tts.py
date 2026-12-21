# SPDX-License-Identifier: Apache-2.0
"""
TTS (Text-to-Speech) engine for oMLX.

This module provides an engine for speech synthesis using mlx-audio.
Unlike LLM engines, TTS engines don't support streaming or chat completion.
mlx-audio is imported lazily inside start() to avoid module-level import errors
when mlx-audio is not installed.
"""

import asyncio
import gc
import inspect
import logging
import math
import re
from collections.abc import AsyncIterator, Mapping
from typing import Any, Dict, Optional, get_args, get_type_hints

import mlx.core as mx
import numpy as np

from ..engine_core import get_mlx_executor
from ..exceptions import InvalidRequestError
from ..patches.mlx_audio_compat import ensure_ming_post_load_skips_campplus_conversion
from ..patches.mlx_audio_ming3 import (
    apply_ming3_patches,
    prepare_ming3_state,
    release_ming3_state,
)
from .audio_utils import DEFAULT_SAMPLE_RATE as _DEFAULT_SAMPLE_RATE
from .audio_utils import audio_to_wav_bytes as _audio_to_wav_bytes
from .base import BaseNonStreamingEngine

logger = logging.getLogger(__name__)

# Kokoro voice names are ``<lang><gender>_<name>`` — af_heart, bm_george,
# zf_xiaoxiao — where the first letter is the G2P pipeline lang_code
# (a/b = US/GB English, e = es, f = fr, h = hi, i = it, j = ja, p = pt-br,
# z = zh; see mlx_audio.tts.models.kokoro.pipeline.LANG_CODES).
_KOKORO_VOICE_RE = re.compile(r"^([abefhijpz])[fm]_")

# Ming-3.0 built-in voices from upstream tts_tasks.py and cookbooks/instructions.md,
# without the named cartoon-character voices.
MING3_VOICES = (
    "US_Emma",
    "UK_George",
    "UK_Charlotte",
    "灵小安",
    "灵语汐",
    "灵小萌",
    "灵小柔",
    "灵小雅",
    "花小呗",
    "灵韵",
    "妩媚妲己",
    "灵婉",
    "灵小月",
    "灵朵儿",
    "灵小锋",
    "灵小川",
    "灵小甄",
    "灵小知",
    "灵小惠",
    "灵小晴",
    "灵小琪",
    "灵梦",
    "灵恬",
    "灵小汐",
    "灵小棠",
    "灵小梨",
    "灵小芸",
    "灵空",
    "灵宇",
    "灵朗",
    "灵楷",
    "灵旭",
    "灵江",
    "悲伤女声",
    "皮六",
    "悟空",
)


# mlx-audio's bailingmm Model._is_moe_llm_config keys.
_BAILING_MOE_KEYS = (
    "moe_intermediate_size",
    "num_experts",
    "num_shared_experts",
    "norm_topk_prob",
    "num_experts_per_tok",
    "first_k_dense_replace",
)


def is_ming3_config(config: Dict[str, Any]) -> bool:
    """Same test as mlx-audio's ``Model.ming3``, from config.json alone.

    Ming-3.0 has a dense LLM backbone and one-latent DiT patches; Ming Omni
    uses 4-latent patches.
    """
    if "BailingMMNativeForConditionalGeneration" not in (
        config.get("architectures") or []
    ):
        return False
    llm = config.get("llm_config") or config.get("text_config") or {}
    moe = config.get("model_type") != "dense" and all(
        llm.get(key) is not None for key in _BAILING_MOE_KEYS
    )
    ditar = config.get("ditar_config") or {}
    patch_size = ditar.get("patch_size")
    history = ditar.get("history_patch_size", patch_size)
    return not moe and patch_size == 1 and history == 1


def _infer_kokoro_lang_code(voice: Optional[str]) -> Optional[str]:
    """Infer Kokoro's G2P lang_code from its voice naming convention.

    Without a lang_code the Kokoro pipeline falls back to English G2P and
    non-English text is mangled or dropped. Only full ``<lang><gender>_``
    prefixes match; other backends' speaker names (e.g. Qwen3-TTS's
    'aiden', 'eric') must not trigger inference — those models have their
    own lang_code defaults such as 'auto'.
    """
    if not voice:
        return None
    match = _KOKORO_VOICE_RE.match(voice.lower())
    return match.group(1) if match else None


def _accepts_preset_voice(model: Any) -> bool:
    """Return False for models with an empty preset speaker table.

    Qwen3-TTS Base checkpoints have no preset speakers and reject any
    ``voice``. OpenAI clients always send one, so it is not forwarded.
    """
    speakers = getattr(model, "supported_speakers", None)
    return not (isinstance(speakers, list) and not speakers)


def _resolve_ref_audio(model: Any, ref_audio: str) -> Any:
    """Load ref_audio for models whose generate() accepts only an array.

    Path-accepting models preprocess the file themselves (Confucius4 resamples
    it to 16 kHz), so they keep the path.
    """
    try:
        hint = get_type_hints(model.generate).get("ref_audio")
    except Exception:
        return ref_audio
    members = get_args(hint) or (hint,)
    if mx.array not in members or str in members:
        return ref_audio
    from mlx_audio.utils import load_audio

    return load_audio(ref_audio, sample_rate=model.sample_rate)


def _supports_voxcpm2_options(parameters: Mapping[str, inspect.Parameter]) -> bool:
    return {
        "ref_audio",
        "prompt_audio",
        "prompt_text",
        "cfg_value",
        "inference_timesteps",
    }.issubset(parameters)


def _apply_speech_options(
    gen_kwargs: dict,
    parameters: Mapping[str, inspect.Parameter],
    cloning_mode: str | None,
    inference_timesteps: int | None,
    cfg_scale: float | None,
) -> None:
    if cloning_mode is not None and "ref_audio" not in parameters:
        raise InvalidRequestError(
            "This model does not support voice cloning", field="cloning_mode"
        )
    if cloning_mode == "hifi":
        if not _supports_voxcpm2_options(parameters):
            raise InvalidRequestError(
                "This model does not support Hi-Fi cloning", field="cloning_mode"
            )
        gen_kwargs.pop("instruct", None)
        gen_kwargs["prompt_audio"] = gen_kwargs["ref_audio"]
        gen_kwargs["prompt_text"] = gen_kwargs["ref_text"].rstrip() + " "
    if inference_timesteps is not None:
        if "inference_timesteps" not in parameters:
            raise InvalidRequestError(
                "This model does not support diffusion steps",
                field="inference_timesteps",
            )
        gen_kwargs["inference_timesteps"] = inference_timesteps
    if cfg_scale is not None:
        if cloning_mode is not None and _supports_voxcpm2_options(parameters):
            gen_kwargs["cfg_value"] = cfg_scale
        elif "cfg_scale" in parameters:
            gen_kwargs["cfg_scale"] = cfg_scale


class TTSEngine(BaseNonStreamingEngine):
    """
    Engine for speech synthesis (Text-to-Speech).

    This engine wraps mlx-audio TTS models and provides async methods
    for integration with the oMLX server.

    Unlike BaseEngine, this doesn't support streaming or chat
    since synthesis is computed in a single forward pass.
    """

    def __init__(self, model_name: str, **kwargs):
        """
        Initialize the TTS engine.

        Args:
            model_name: HuggingFace model name or local path
            **kwargs: Additional model-specific parameters
        """
        super().__init__()
        self._model_name = model_name
        self._model = None
        self._kwargs = kwargs

    @staticmethod
    def _audio_array_to_pcm_bytes(audio: Any) -> bytes:
        audio_array = np.array(audio).flatten()
        audio_array = np.clip(audio_array, -1.0, 1.0)
        return (audio_array * 32767).astype(np.int16).tobytes()

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    def supports_native_tts_streaming(self) -> bool:
        """Return whether the loaded model exposes model-native audio streaming."""
        if self._model is None:
            return False
        import inspect

        try:
            gen_params = inspect.signature(self._model.generate).parameters
        except (TypeError, ValueError):
            return False
        return "stream" in gen_params and "streaming_interval" in gen_params

    async def start(self) -> None:
        """Start the engine (load model if not loaded).

        Model loading runs on the global MLX executor to avoid Metal
        command buffer races with concurrent BatchGenerator steps.
        mlx-audio is imported here (lazily) to avoid module-level errors
        when the package is not installed.
        """
        if self._model is not None:
            return

        logger.info(f"Starting TTS engine: {self._model_name}")

        try:
            from mlx_audio.tts.utils import load_model as _load_model
        except ImportError as exc:
            raise ImportError(
                "mlx-audio is required for TTS inference. "
                'Install it with: pip install "omlx[audio]"'
            ) from exc

        ensure_ming_post_load_skips_campplus_conversion()
        apply_ming3_patches()

        model_name = self._model_name

        def _load_sync():
            try:
                return _load_model(model_name, strict=True)
            except ValueError as exc:
                if "Expected shape" not in str(exc):
                    raise
                # mlx-audio bug: sanitize() merges quantization scales into
                # weights before apply_quantization() can detect them, causing
                # shape mismatches for quantized models (e.g. VibeVoice 8-bit).
                # Retry with strict=False so mismatched layers are skipped.
                logger.warning(
                    "Strict weight loading failed for %s (likely quantized "
                    "model with mlx-audio compatibility issue), retrying "
                    "with strict=False: %s",
                    model_name,
                    exc,
                )
                return _load_model(model_name, strict=False)

        loop = asyncio.get_running_loop()
        model = await loop.run_in_executor(get_mlx_executor(), _load_sync)
        await loop.run_in_executor(get_mlx_executor(), prepare_ming3_state, model)
        self._model = model
        logger.info(f"TTS engine started: {self._model_name}")

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        if self._model is None:
            return

        logger.info(f"Stopping TTS engine: {self._model_name}")
        model = self._model
        self._model = None

        loop = asyncio.get_running_loop()
        # MLX compile caches are per thread; free them on the thread that ran them.
        await loop.run_in_executor(get_mlx_executor(), release_ming3_state, model)
        del model
        gc.collect()
        await loop.run_in_executor(
            get_mlx_executor(), lambda: (mx.synchronize(), mx.clear_cache())
        )
        logger.info(f"TTS engine stopped: {self._model_name}")

    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
        language: Optional[str] = None,
        cfg_scale: float | None = None,
        cloning_mode: str | None = None,
        inference_timesteps: int | None = None,
        retry_badcase: bool = False,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        **kwargs,
    ) -> bytes:
        """
        Synthesize speech from text.

        Args:
            text: Input text to synthesize
            voice: Optional voice/speaker identifier
            speed: Speech speed multiplier (1.0 = normal)
            instructions: Optional voice description for instruct-capable models
            ref_audio: Optional path to reference audio file (voice cloning)
            ref_text: Optional transcript of the reference audio
            temperature: Sampling temperature for generation
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
            repetition_penalty: Repetition penalty for generation
            max_tokens: Maximum number of tokens to generate
            language: Optional language hint for multilingual TTS models
            cfg_scale: Classifier-free guidance scale, if generate() takes it
            **kwargs: Additional model-specific parameters

        Returns:
            WAV-encoded bytes (RIFF header + 16-bit mono PCM)
        """
        if self._model is None:
            raise RuntimeError("Engine not started. Call start() first.")

        import time

        logger.info(
            "TTS synthesize: model=%s, text_len=%d, voice=%s, language=%s, speed=%.1f, ref_audio=%s",
            self._model_name,
            len(text),
            voice,
            language or "auto",
            speed,
            "yes" if ref_audio else "no",
        )

        model = self._model
        t0 = time.monotonic()

        def _build_generate_kwargs() -> Dict[str, Any]:
            gen_kwargs: Dict[str, Any] = {
                "text": text,
                "verbose": False,
            }
            gen_params = inspect.signature(model.generate).parameters
            if voice is not None:
                # Route voice to the correct generate() kwarg.
                # Models with 'voice' param (CustomVoice, Kokoro) get it as
                # a speaker name. Models with only 'instruct' (non-Qwen TTS)
                # get it as a voice description fallback.
                if "voice" in gen_params:
                    if _accepts_preset_voice(model):
                        gen_kwargs["voice"] = voice
                elif "instruct" in gen_params:
                    gen_kwargs["instruct"] = voice
            if instructions is not None and "instruct" in gen_params:
                gen_kwargs["instruct"] = instructions
            if "lang_code" in gen_params:
                if language:
                    gen_kwargs["lang_code"] = language
                elif "voice" in gen_params:
                    inferred = _infer_kokoro_lang_code(voice)
                    if inferred:
                        gen_kwargs["lang_code"] = inferred
            if speed != 1.0:
                gen_kwargs["speed"] = speed
            if ref_audio is not None and "ref_audio" in gen_params:
                gen_kwargs["ref_audio"] = _resolve_ref_audio(model, ref_audio)
                gen_kwargs["ref_text"] = ref_text
            # Generation params (only add non-None values)
            if temperature is not None:
                gen_kwargs["temperature"] = temperature
            if top_k is not None:
                gen_kwargs["top_k"] = top_k
            if top_p is not None:
                gen_kwargs["top_p"] = top_p
            if repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = repetition_penalty
            if max_tokens is not None:
                gen_kwargs["max_tokens"] = max_tokens
            _apply_speech_options(
                gen_kwargs, gen_params, cloning_mode, inference_timesteps, cfg_scale
            )
            gen_kwargs.update(kwargs)
            return gen_kwargs

        def _synthesize_sync():
            # model.generate() returns an iterable of results,
            # each with .audio (array) and .sample_rate (int).
            gen_kwargs = _build_generate_kwargs()

            sample_rate = getattr(model, "sample_rate", _DEFAULT_SAMPLE_RATE)
            if retry_badcase:
                if not _supports_voxcpm2_options(
                    inspect.signature(model.generate).parameters
                ):
                    raise InvalidRequestError(
                        "This model does not support abnormal-generation retries",
                        field="retry_badcase",
                    )
                # VoxCPM2's text/audio patch ratio bounds runaway speech. Allow short expressive lines extra context.
                limit = min(
                    1990,
                    max(
                        40,
                        int(len(model._tokenize(text)) * retry_badcase_ratio_threshold),
                    ),
                )
                gen_kwargs["max_tokens"] = min(
                    gen_kwargs.get("max_tokens", 2000), limit + 10
                )
                limit = min(limit, gen_kwargs["max_tokens"])
                patch_samples = model.patch_size * model.audio_vae.decode_chunk_size

            for attempt in range(retry_badcase_max_times if retry_badcase else 1):
                audio_chunks = []
                for result in model.generate(**gen_kwargs):
                    audio = result.audio
                    if isinstance(audio, mx.array) and audio.dtype == mx.bfloat16:
                        audio = audio.astype(mx.float32)
                    audio_chunks.append(np.array(audio))

                if not audio_chunks and not retry_badcase:
                    raise RuntimeError("TTS model produced no audio output")
                audio = (
                    np.concatenate(audio_chunks, axis=0)
                    if audio_chunks
                    else np.empty(0)
                )
                if not retry_badcase or (
                    audio.size >= sample_rate // 10
                    and math.ceil(audio.size / patch_samples) < limit
                    and np.isfinite(audio).all()
                    and np.max(np.abs(audio)) > 0.0001
                ):
                    return _audio_to_wav_bytes(audio, int(sample_rate))
                logger.warning(
                    "TTS rejected abnormal output: model=%s, attempt=%d/%d",
                    self._model_name,
                    attempt + 1,
                    retry_badcase_max_times,
                )
            raise RuntimeError(
                "TTS failed to produce plausible audio within the retry limit"
            )

        activity_id = self._begin_activity(
            "synthesizing speech",
            detail="Synthesizing speech",
            metadata={"text_length": len(text)},
        )
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(get_mlx_executor(), _synthesize_sync)

            elapsed = time.monotonic() - t0
            logger.info(
                "TTS synthesize done: model=%s, %.2fs, %d bytes output",
                self._model_name,
                elapsed,
                len(result),
            )
            return result
        finally:
            await self._finish_activity(activity_id)

    async def stream_synthesize_pcm(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        instructions: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        max_tokens: Optional[int] = None,
        streaming_interval: float = 0.4,
        language: Optional[str] = None,
        cfg_scale: float | None = None,
        cloning_mode: str | None = None,
        inference_timesteps: int | None = None,
        **kwargs,
    ) -> AsyncIterator[tuple[int, int, int, bytes]]:
        """Stream synthesized PCM chunks from models that natively support it."""
        if self._model is None:
            raise RuntimeError("Engine not started. Call start() first.")
        if not self.supports_native_tts_streaming():
            raise NotImplementedError(
                "Loaded TTS model does not expose native streaming"
            )

        import time

        logger.info(
            "TTS native stream start: model=%s, text_len=%d, voice=%s, language=%s, interval=%.2fs",
            self._model_name,
            len(text),
            voice,
            language or "auto",
            streaming_interval,
        )

        model = self._model
        t0 = time.monotonic()

        def _build_generate_kwargs() -> Dict[str, Any]:
            gen_kwargs: Dict[str, Any] = {
                "text": text,
                "verbose": False,
                "stream": True,
            }
            gen_params = inspect.signature(model.generate).parameters
            if "streaming_interval" in gen_params:
                gen_kwargs["streaming_interval"] = streaming_interval
            if voice is not None:
                if "voice" in gen_params:
                    if _accepts_preset_voice(model):
                        gen_kwargs["voice"] = voice
                elif "instruct" in gen_params:
                    gen_kwargs["instruct"] = voice
            if instructions is not None and "instruct" in gen_params:
                gen_kwargs["instruct"] = instructions
            if "lang_code" in gen_params:
                if language:
                    gen_kwargs["lang_code"] = language
                elif "voice" in gen_params:
                    inferred = _infer_kokoro_lang_code(voice)
                    if inferred:
                        gen_kwargs["lang_code"] = inferred
            if speed != 1.0:
                gen_kwargs["speed"] = speed
            if ref_audio is not None and "ref_audio" in gen_params:
                gen_kwargs["ref_audio"] = _resolve_ref_audio(model, ref_audio)
                gen_kwargs["ref_text"] = ref_text
            if temperature is not None:
                gen_kwargs["temperature"] = temperature
            if top_k is not None:
                gen_kwargs["top_k"] = top_k
            if top_p is not None:
                gen_kwargs["top_p"] = top_p
            if repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = repetition_penalty
            if max_tokens is not None:
                gen_kwargs["max_tokens"] = max_tokens
            _apply_speech_options(
                gen_kwargs, gen_params, cloning_mode, inference_timesteps, cfg_scale
            )
            gen_kwargs.update(kwargs)
            return gen_kwargs

        iterator: Any = None
        sentinel = object()
        chunk_count = 0
        total_bytes = 0

        def _next_pcm_chunk():
            nonlocal iterator
            if iterator is None:
                iterator = iter(model.generate(**_build_generate_kwargs()))
            try:
                result = next(iterator)
            except StopIteration:
                return sentinel
            audio = getattr(result, "audio", None)
            if audio is None:
                return None
            sample_rate = int(
                getattr(
                    result,
                    "sample_rate",
                    getattr(model, "sample_rate", _DEFAULT_SAMPLE_RATE),
                )
            )
            return sample_rate, 1, 2, self._audio_array_to_pcm_bytes(audio)

        activity_id = self._begin_activity(
            "streaming speech",
            detail="Streaming speech",
            metadata={"text_length": len(text)},
        )
        try:
            loop = asyncio.get_running_loop()
            while True:
                chunk = await loop.run_in_executor(get_mlx_executor(), _next_pcm_chunk)
                if chunk is sentinel:
                    break
                if chunk is None:
                    continue
                sample_rate, channels, sample_width, pcm_bytes = chunk
                if not pcm_bytes:
                    continue
                chunk_count += 1
                total_bytes += len(pcm_bytes)
                self._update_activity(
                    activity_id,
                    chunk_count=chunk_count,
                    output_bytes=total_bytes,
                )
                yield sample_rate, channels, sample_width, pcm_bytes
        finally:
            await self._finish_activity(activity_id)
            logger.info(
                "TTS native stream done: model=%s, %.2fs, chunks=%d, pcm_bytes=%d",
                self._model_name,
                time.monotonic() - t0,
                chunk_count,
                total_bytes,
            )

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        return {
            "model_name": self._model_name,
            "loaded": self._model is not None,
        }

    def __repr__(self) -> str:
        status = "running" if self._model is not None else "stopped"
        return f"<TTSEngine model={self._model_name} status={status}>"
