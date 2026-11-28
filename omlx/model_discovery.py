# SPDX-License-Identifier: Apache-2.0
"""
Model discovery for oMLX multi-model serving.

This module scans a model directory and discovers available models,
estimating memory usage for each.

Supports:
- LLM models: Use BatchedEngine for continuous batching with paged KV cache
- VLM models: Use VLMBatchedEngine for vision-language model inference
- Embedding models: Use EmbeddingEngine for batch embedding generation
- Reranker models: Use RerankerEngine for document reranking
- Audio STT models: Use STTEngine for speech-to-text (Whisper, Qwen3-ASR, ...)
- Audio TTS models: Use TTSEngine for text-to-speech (Qwen3-TTS, Kokoro, ...)
- Decision models: Use DecisionEngine for /v1/systemone (Clef, OpenJev, d3, d1)
- Image models: Use ImageEngine for mlx-vlm-backed image generation/editing
"""

import ast
import contextlib
import importlib
import json
import logging
import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from transformers.utils.chat_template_utils import render_jinja_template

from . import gguf
from .image_registry import (
    IMAGE_DEFAULT_ESTIMATED_SIZES,
    IMAGE_UNKNOWN_FALLBACK_SIZE,
    get_image_model_spec,
    infer_image_model_spec_from_name,
    normalize_image_alias,
)
from .model_classification import (
    EMBEDDING_MODEL_TYPES,
    TEXT_ONLY_CHAT_MODEL_TYPES,
    is_helper_config_model_type,
)
from .utils.safetensors_shards import select_safetensors_weight_files
from .video_registry import detect_video_family, load_video_spec

if TYPE_CHECKING:
    from .lora_adapter import AdapterBinding

logger = logging.getLogger(__name__)

ModelType = Literal[
    "llm",
    "vlm",
    "embedding",
    "reranker",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image",
    "decision",
    "video",
]
EngineType = Literal[
    "batched",
    "vlm",
    "embedding",
    "reranker",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image",
    "decision",
    "video",
]
DecisionKind = Literal["clef", "openjev", "d3", "d1"]

IMAGE_MANIFEST_NAME = "omlx-image-model.json"

QWEN4_EXP_MODEL_TYPE = "qwen4_exp"
QWEN4_EXP_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"


def model_unavailable_reason(config_model_type: str | None) -> str | None:
    """Return a stable serving-policy reason for a known unavailable family."""
    return None


# Known VLM (Vision-Language Model) types from mlx-vlm
VLM_MODEL_TYPES = {
    "nemotron_h_nano_omni",
    "nemotronh_nano_omni_reasoning_v3",
    "nemotron_h_omni",
    "deepseek_v41",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5_moe",
    QWEN4_EXP_MODEL_TYPE,
    "gemma3",
    "gemma4",
    "gemma4_unified",
    "diffusion_gemma",
    "llava",
    "llava_next",
    "llava-qwen2",
    "llava_qwen2",  # underscore form — matches FastVLM checkpoints on disk
    "mllama",
    "idefics3",
    "internvl_chat",
    "phi3_v",
    "paligemma",
    "mistral3",
    "pixtral",
    "molmo",
    "molmo2",
    "bunny_llama",
    "multi_modality",
    "deepseekocr",
    "deepseekocr_2",
    "unlimited_ocr",
    "dots_ocr",
    "glm_ocr",
    "minimax_m3_vl",
    "minicpmv",
    "minicpmv4_7",
    "phi4_siglip",
    "phi4mm",
    "youtu_vl",
    "inkling",
    "inkling_mm_model",  # config model_type of Inkling Small checkpoints
    # mlx-lm's Inkling 2 module served through the VLM engine adapter.
    "inkling2",
    "inkling2_loop",
    "bailing_moe_v3_vl",
    "muse_glimmer",
    "muse_spark",
    "glm5_next",
    "lfm3_audio",
    "qwen3_omni_moe",
}

# Model families that are implemented in mlx-vlm rather than mlx-lm, mostly
# text-only ones. They use the VLM engine because that path loads mlx-vlm
# models and adapts their language model to oMLX's scheduler.
VLM_NATIVE_TEXT_MODEL_TYPES = {
    "cohere2_moe",
    "flint",
    # Same mlx-vlm text tower as LFM3-VL, LFM3-Audio and LFM3-Omni.
    "lfm3",
    # mlx-lm ships its own deepseek_v41 without the oMLX cache and kernels.
    "deepseek_v41",
    "ernie5_5_moe",
    "glm5_next",
    # Hy4 and Hy4-flash: text-only conversions have no mlx-lm module either.
    "hy_v4_vl",
    "hy_v4_flash",
    "minimax_m3",
    # The VLM engine's loader also reads the earlier oMLX layout of text-only
    # Muse Spark conversions.
    "muse_spark",
}

# Multimodal checkpoints whose currently vendored mlx-lm implementation only
# exposes the text backbone. Route them directly to BatchedEngine instead of
# deliberately failing an mlx-vlm load and relying on the engine-pool fallback.
# Remove a family once mlx-vlm provides its multimodal implementation.
MLX_LM_TEXT_ONLY_MODEL_TYPES = {
    "mimo_v2",
    "mimo_v2_flash",
}

_MIMO_VISION_SIDECAR = Path("omnimodal/vision_encoder.safetensors")
_MIMO_OMNIMODAL_CONFIG = Path("omnimodal/config.json")

# Clef ships its decision head next to the backbone shards. It is not part of
# the backbone index, so backbone loaders and quantizers must skip it.
CLEF_HEAD_WEIGHTS = "joint_head.safetensors"
CLEF_HEAD_CONFIG = "joint_head_config.json"
_OPENJEV_HELPER = Path("helper/shim.py")
# Decision 3.0 (vllm-sr d3) scores answer codes with an FP32 readout stored
# next to the backbone shards, described by its decision config.
D3_READOUT_WEIGHTS = "readout.safetensors"
D3_DECISION_CONFIG = "decision_config.json"
D3_FORMAT_ID = "d3-code-readout-v1"
# Files of a decision head, not of the backbone. Quantizers copy them as is.
DECISION_SIDECAR_WEIGHTS = (CLEF_HEAD_WEIGHTS, D3_READOUT_WEIGHTS)
DECISION_SIDECAR_FILES = (
    *DECISION_SIDECAR_WEIGHTS,
    CLEF_HEAD_CONFIG,
    D3_DECISION_CONFIG,
)

_HELPER_ARCH_TOKENS = ("draft", "assistant", "mtp")
_HELPER_CONFIG_KEYS = ("dflash_config",)


def is_helper_model_config(config: dict) -> bool:
    """True when a parsed config.json marks a speculative-decoding drafter.

    Catches three intrinsic signals, any of which is definitive:
    an ``*_assistant`` / ``*_mtp`` model_type, a drafter architecture name
    (e.g. ``DFlashDraftModel``), or a drafter-only config block
    (e.g. ``dflash_config``). These are helper checkpoints backing
    dFlash / MTP / assistant speculative decoding, not chat models.
    """
    if not isinstance(config, dict):
        return False
    if is_helper_config_model_type(config.get("model_type")):
        return True
    if any(key in config for key in _HELPER_CONFIG_KEYS):
        return True
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    elif not isinstance(architectures, list | tuple | set):
        return False
    for arch in architectures:
        arch_lower = str(arch).lower()
        if any(token in arch_lower for token in _HELPER_ARCH_TOKENS):
            return True
    return False


# Known VLM architectures
VLM_ARCHITECTURES = {
    "MiniCPMV4_7ForConditionalGeneration",
    "LlavaForConditionalGeneration",
    "LlavaNextForConditionalGeneration",
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    QWEN4_EXP_ARCHITECTURE,
    "MllamaForConditionalGeneration",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "InternVLChatModel",
    "Idefics3ForConditionalGeneration",
    "PaliGemmaForConditionalGeneration",
    "Phi3VForCausalLM",
    "Pixtral",
    "MolmoForCausalLM",
    "Molmo2ForConditionalGeneration",
    "LlavaQwen2ForCausalLM",  # apple/FastVLM (all sizes)
    "UnlimitedOCRForCausalLM",  # baidu/Unlimited-OCR
    "InklingForConditionalGeneration",  # thinkingmachines/Inkling-Small
    "BailingMoeV3VLForConditionalGeneration",  # Ling 3.0 Flash VL
    "MuseGlimmerForConditionalGeneration",  # meta-models/Muse-Glimmer-30B
    "MuseSparkForConditionalGeneration",  # meta-models/Muse-Spark-Open-816B-A42B
    "Glm5NextForConditionalGeneration",  # zai-org/GLM-5.3-Flash
    "HfMoondream",  # vikhyatk/moondream2 (2025 revisions), moondream/moondream3-preview
    "Moondream",  # vikhyatk/moondream2 (2024 revisions)
}

# Model types that have both embedding and LLM variants.
# These require architecture-based disambiguation via EMBEDDING_ARCHITECTURES.
AMBIGUOUS_EMBEDDING_MODEL_TYPES = {
    "qwen3",
    "gemma3-text",
    "gemma3_text",
    "lfm2",
}

# Known embedding architectures
EMBEDDING_ARCHITECTURES = {
    "BertModel",
    "BertForMaskedLM",
    "XLMRobertaModel",
    "XLMRobertaForMaskedLM",
    "ModernBertModel",
    "ModernBertForMaskedLM",
    "Qwen3ForTextEmbedding",
    "SiglipModel",
    "SiglipTextModel",
    "EmbeddingGemma2Model",  # via mlx-vlm; has vision_config, checked before VLM
}

# Supported reranker architectures
SUPPORTED_RERANKER_ARCHITECTURES = {
    "ModernBertForSequenceClassification",  # via mlx-vlm
    "XLMRobertaForSequenceClassification",  # via mlx-vlm
    "JinaForRanking",  # Jina v3 listwise reranker
}

# CausalLM-based reranker architectures.
# These are standard CausalLM models fine-tuned for reranking via yes/no logit scoring.
# Detected by architecture + heuristic (model name or tokenizer hints).
CAUSAL_LM_RERANKER_ARCHITECTURES = {
    "Qwen3ForCausalLM",
}

# CausalLM-based embedding architectures.
# These use a standard CausalLM architecture but are fine-tuned for embeddings
# (no lm_head weights). Detected by architecture + directory name heuristic.
CAUSAL_LM_EMBEDDING_ARCHITECTURES = {
    "Qwen3ForCausalLM",  # Qwen3-Embedding uses CausalLM arch without lm_head
    "Qwen2ForCausalLM",  # jina-code-embeddings & similar; only treated as an
    # embedding when the dir-name heuristic (_is_causal_lm_embedding) also
    # matches, so Qwen2/Qwen2.5 chat models are unaffected.
}

# Multimodal (VLM-based) reranker architectures.
# These share an architecture with VLM chat models but are fine-tuned for
# reranking. Scored via mlx-vlm's reranking helpers. Distinguished
# from VLM chat by directory name heuristic.
MULTIMODAL_RERANKER_ARCHITECTURES = {
    "Qwen3VLForConditionalGeneration",  # Qwen3-VL-Reranker
}

# Multimodal (VLM-based) embedding architectures.
# Same arch as the reranker variant; distinguished by directory name hint.
MULTIMODAL_EMBEDDING_ARCHITECTURES = {
    "Qwen3VLForConditionalGeneration",  # Qwen3-VL-Embedding
}

# Unsupported reranker architectures (future support)
UNSUPPORTED_RERANKER_ARCHITECTURES = {
    "BertForSequenceClassification",
    "Qwen3ForSequenceClassification",
}

# All known reranker architectures (for model type detection)
RERANKER_ARCHITECTURES = (
    SUPPORTED_RERANKER_ARCHITECTURES | UNSUPPORTED_RERANKER_ARCHITECTURES
)

# Unsupported model types — detected and skipped during discovery.
# Speculative drafters are intentionally not included here: they must be
# discoverable as helpers so status endpoints and drafter selectors can expose
# them, even though a parent model consumes them instead of serving them alone.

# Florence-2 is an encoder-decoder; its decoder cache cannot join a batch.
UNSUPPORTED_ARCHITECTURES: set[str] = {"Florence2ForConditionalGeneration"}
UNSUPPORTED_MODEL_TYPES: set[str] = {"florence2"}

# ---------------------------------------------------------------------------
# Audio model detection — dynamically loaded from mlx-audio when available
# ---------------------------------------------------------------------------
#
# mlx-audio maintains MODEL_REMAPPING dicts (model_type → module directory)
# and model directories under mlx_audio/{stt,tts,sts}/models/. We read these
# at import time so oMLX automatically recognises new audio model families
# when mlx-audio is updated.  Falls back to static sets when mlx-audio is
# not installed.
#
# Some base LLM model_types (qwen3, llama, …) collide with mlx-audio TTS
# model directory names because mlx-audio extends these architectures for
# audio.  We exclude them so a plain Qwen3 LLM is not misdetected as TTS.
# mlx-audio maps "mimo" to its MiMo ASR model; MiMo-7B LLMs use that type too.

_LLM_TYPE_COLLISIONS = {"qwen3", "llama", "dense", "mimo"}


def _build_audio_detection_sets():
    """Build STT/TTS/STS model-type sets from mlx-audio at import time.

    Returns (stt_types, tts_types, sts_types) where each is a set of
    model_type strings that should trigger audio detection.
    """
    try:
        import mlx_audio as _mla

        _base = Path(_mla.__file__).parent

        def _dir_names(subdir: str) -> set:
            d = _base / subdir / "models"
            if d.is_dir():
                return {
                    p.name
                    for p in d.iterdir()
                    if p.is_dir() and not p.name.startswith("__")
                }
            return set()

        # TTS: MODEL_REMAPPING keys + model dir names
        tts_utils = importlib.import_module("mlx_audio.tts.utils")
        tts = set(tts_utils.MODEL_REMAPPING.keys()) | _dir_names("tts")

        # STT: MODEL_REMAPPING keys + model dir names
        stt_utils = importlib.import_module("mlx_audio.stt.utils")
        stt = set(stt_utils.MODEL_REMAPPING.keys()) | _dir_names("stt")

        # STS: model dir names only (no unified utils/remapping)
        sts = _dir_names("sts")

        # Strip base-LLM names that collide with audio model dirs
        tts -= _LLM_TYPE_COLLISIONS
        stt -= _LLM_TYPE_COLLISIONS

        logger.debug(
            "Audio detection sets loaded from mlx-audio: STT=%d, TTS=%d, STS=%d",
            len(stt),
            len(tts),
            len(sts),
        )
        return stt, tts, sts

    except Exception:
        logger.debug("mlx-audio not available — using static audio detection sets")
        # Static fallback so model discovery still works without mlx-audio
        _stt = {"whisper", "qwen3_asr", "parakeet", "qwen2_audio"}
        _tts = {
            "qwen3_tts",
            "kokoro",
            "chatterbox",
            "vibevoice",
            "vibevoice_streaming",
            "kugelaudio",
            "audiodit",
        }
        _sts = {"deepfilternet", "mossformer2_se", "sam_audio", "lfm_audio"}
        return _stt, _tts, _sts


AUDIO_STT_MODEL_TYPES, AUDIO_TTS_MODEL_TYPES, AUDIO_STS_MODEL_TYPES = (
    _build_audio_detection_sets()
)

# Architecture-based detection — these are checked before model_type and
# are always static because architecture strings are stable identifiers.
AUDIO_STT_ARCHITECTURES = {
    "WhisperForConditionalGeneration",
    "Qwen3ASRForConditionalGeneration",
    "ParakeetForCTC",
    "Qwen2AudioForConditionalGeneration",
}

AUDIO_TTS_ARCHITECTURES = {
    "KokoroForConditionalGeneration",
    "Qwen3TTSForConditionalGeneration",
    "ChatterboxForConditionalGeneration",
    "VibeVoiceForConditionalGeneration",
    "VibeVoiceStreamingForConditionalGenerationInference",
    "KugelAudioForConditionalGeneration",
    # Ming-3.0-tts ships model_type "dense", which is an LLM collision name.
    "BailingMMNativeForConditionalGeneration",
}

AUDIO_STS_ARCHITECTURES = {
    "DeepFilterNetModel",
    "MossFormer2SEModel",
    "SAMAudio",
    "LFM2AudioModel",
    "HaruForConditionalGeneration",
}

# Voice models with a /v1/realtime backend, served by the VLM engine.
REALTIME_VOICE_MODEL_TYPES = frozenset({"lfm3_audio", "lfm3_omni", "qwen3_omni_moe"})


def is_haru_model(config_model_type: str, config: dict | None = None) -> bool:
    if config_model_type == "haru":
        return True
    architectures = (config or {}).get("architectures")
    if isinstance(architectures, str):
        return architectures == "HaruForConditionalGeneration"
    return (
        isinstance(architectures, (list, tuple, set))
        and "HaruForConditionalGeneration" in architectures
    )


def is_realtime_voice_model(config_model_type: str, config: dict | None = None) -> bool:
    """True when the model can hold a spoken conversation on /v1/realtime."""
    if is_haru_model(config_model_type, config):
        return True
    if config_model_type not in REALTIME_VOICE_MODEL_TYPES:
        return False
    # Thinker-only Qwen3-Omni checkpoints have no talker to speak with.
    return (config or {}).get("enable_audio_output", True) is not False


def is_realtime_stt_model(model_type: str, config_model_type: str) -> bool:
    """True when an audio_stt model can serve the realtime WebSocket."""
    return model_type == "audio_stt"


@dataclass
class DiscoveredModel:
    """Information about a discovered model."""

    model_id: str  # Directory name (e.g., "llama-3b")
    model_path: str  # Full path to model directory
    # "llm", "vlm", "embedding", "reranker", "audio_*", or "image"
    model_type: ModelType
    # "batched", "vlm", "embedding", "reranker", "audio_*", or "image"
    engine_type: EngineType
    estimated_size: int  # Estimated memory usage in bytes
    text_only_size: int = 0  # Language-only estimate for VLM checkpoints (0 = n/a)
    realtime_voice: bool = False  # Its model type and config allow /v1/realtime
    realtime_duplex: bool = False
    supports_audio_input: bool | None = None
    config_model_type: str = (
        ""  # Raw model_type from config.json (e.g., "deepseekocr_2")
    )
    thinking_default: bool | None = (
        None  # True if model thinks by default, False if not, None if unknown
    )
    preserve_thinking_default: bool | None = (
        None  # True when template supports preserve_thinking (Qwen 3.6+)
    )
    reasoning_efforts: list[str] | None = (
        None  # Template effort levels (None = no effort)
    )
    model_context_length: int | None = (
        None  # Declared context length from config.json (None if unknown)
    )
    reasoning_effort_options: list[str] = field(default_factory=list)
    reasoning_effort_default: str | None = None
    source_type: str = "local"  # "local" or "hf_cache"
    source_repo_id: str | None = None  # HuggingFace repo id for cache-backed models
    capabilities: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    image_metadata: dict[str, object] | None = None
    is_helper: bool = False  # Speculative-decoding drafter (dFlash/Assistant/MTP)
    model_format: str | None = None  # "gguf": served by an external engine only
    source_path: str | None = None  # The GGUF file a generated folder links to
    adapter: "AdapterBinding | None" = None  # LoRA adapter served over model_path


@dataclass(frozen=True)
class HfCacheEntry:
    """Resolved HuggingFace Hub cache entry."""

    snapshot_path: Path
    model_id: str
    source_repo_id: str


@dataclass
class ImageModelManifest:
    """Validated mlx-vlm image model manifest."""

    backend: str
    base_model: str
    tasks: list[str]
    metadata: dict[str, object]
    model_path: str | None = None
    estimated_size: int | None = None


def _normalize_image_tasks(raw_task: object) -> list[str] | None:
    """Normalize manifest task values to supported image capabilities."""
    if raw_task is None:
        return ["generation"]

    raw_tasks: list[object]
    if isinstance(raw_task, str):
        raw_tasks = [raw_task]
    elif isinstance(raw_task, list):
        raw_tasks = raw_task
    else:
        return None

    aliases = {
        "generation": "generation",
        "generate": "generation",
        "text-to-image": "generation",
        "txt2img": "generation",
        "edit": "edit",
        "editing": "edit",
        "image-to-image": "edit",
        "img2img": "edit",
        "inpaint": "edit",
        "inpainting": "edit",
    }
    normalized: set[str] = set()
    for task in raw_tasks:
        if not isinstance(task, str):
            return None
        key = task.strip().lower().replace("_", "-")
        capability = aliases.get(key)
        if capability is None:
            return None
        normalized.add(capability)

    order = {"generation": 0, "edit": 1}
    return sorted(normalized, key=lambda task: order[task])


def _normalize_image_base_model(value: object) -> str:
    return normalize_image_alias(value)


def _validate_positive_int(value: object, field_name: str) -> int | None:
    """Validate a positive integer-ish manifest value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        logger.warning(f"Invalid image manifest {field_name}: {value!r}")
        return None
    return int(value)


def detect_image_tasks(model_path: Path) -> list[str]:
    if _infer_qwen_image_metadata(model_path) is not None:
        from .patches.mlx_vlm_qwen_image_compat import apply_qwen_image_compat_patch

        apply_qwen_image_compat_patch()
    try:
        from mlx_vlm.generate.edit_image import is_image_edit_model
        from mlx_vlm.generate.image import is_image_generation_model
    except ImportError:
        return []
    path = str(model_path)
    try:
        tasks = []
        if is_image_generation_model(path):
            tasks.append("generation")
        if is_image_edit_model(path):
            tasks.append("edit")
        return tasks
    except Exception as exc:
        logger.warning("Could not inspect image model at %s: %s", model_path, exc)
        return []


def _infer_image_manifest(model_path: Path) -> ImageModelManifest | None:
    tasks = detect_image_tasks(model_path)
    if not tasks:
        return None
    qwen_metadata = _infer_qwen_image_metadata(model_path)
    spec = (
        get_image_model_spec(str(qwen_metadata["base_model"]))
        if qwen_metadata is not None
        else infer_image_model_spec_from_name(model_path.name)
    )
    base_model = spec.base_model if spec is not None else model_path.name
    if qwen_metadata is None:
        try:
            with (model_path / "model_index.json").open() as file:
                index = json.load(file)
        except (OSError, json.JSONDecodeError):
            index = {}
        qwen_pipeline = isinstance(index, dict) and (
            str(index.get("_class_name", "")).startswith("QwenImage")
            or index.get("transformer")
            == ["diffusers", "QwenImage21Transformer2DModel"]
        )
        if qwen_pipeline:
            return None
        if spec and spec.base_model.startswith("qwen-image-"):
            base_model = (
                str(index.get("_class_name") or "mlx-vlm")
                if isinstance(index, dict)
                else "mlx-vlm"
            )

    metadata: dict[str, object] = {
        "backend": "mlx-vlm",
        "base_model": base_model,
        "model_path": ".",
        "tasks": tasks,
        "capabilities": tasks,
        "inferred": True,
    }
    if qwen_metadata is not None:
        metadata.update(qwen_metadata)
    return ImageModelManifest(
        backend="mlx-vlm",
        base_model=base_model,
        tasks=tasks,
        metadata=metadata,
        model_path=".",
    )


def _infer_qwen_image_metadata(model_path: Path) -> dict[str, object] | None:
    """Recognize Qwen 2.1 from component identity, including renamed folders."""
    index_path = model_path / "model_index.json"
    if not index_path.is_file():
        return None
    try:
        with index_path.open() as file:
            index = json.load(file)
        if (
            not isinstance(index, dict)
            or index.get("_class_name") != "QwenImage21Pipeline"
        ):
            return None
        with (model_path / "transformer" / "config.json").open() as file:
            transformer = json.load(file)
        if (
            not isinstance(transformer, dict)
            or transformer.get("_class_name") != "QwenImage21Transformer2DModel"
            or index.get("transformer")
            != ["diffusers", "QwenImage21Transformer2DModel"]
            or index.get("vae") != ["diffusers", "AutoencoderKLQwenImage21"]
        ):
            logger.warning(
                "Invalid Qwen Image 2.1 component identity at %s", model_path
            )
            return None
        sigmas = index.get("sample_sigmas")
        if sigmas is not None and (
            not isinstance(sigmas, list)
            or not sigmas
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value <= 1
                for value in sigmas
            )
            or any(left <= right for left, right in zip(sigmas, sigmas[1:]))
        ):
            logger.warning("Invalid Qwen Image 2.1 sample_sigmas at %s", index_path)
            return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Cannot read Qwen Image 2.1 config at %s: %s", model_path, exc)
        return None

    # Distinguish the official Turbo recipe without relying on a folder name.
    turbo_sigmas = [
        1,
        0.978453,
        0.95418,
        0.926626,
        0.89508,
        0.845148,
        0.704534,
        0.414568,
    ]
    metadata: dict[str, object] = {
        "base_model": (
            "qwen-image-2-1-turbo" if sigmas == turbo_sigmas else "qwen-image-2-1"
        ),
        "default_guidance": 1.0,
        "uses_checkpoint_sigmas": sigmas is not None,
    }
    if sigmas is not None:
        metadata["default_steps"] = len(sigmas)
        metadata["checkpoint_steps"] = len(sigmas)
    return metadata


def _load_image_manifest(model_path: Path) -> ImageModelManifest | None:
    """Load and validate an mlx-vlm image manifest, or infer one if absent."""
    manifest_path = model_path / IMAGE_MANIFEST_NAME
    if not manifest_path.exists():
        return _infer_image_manifest(model_path)

    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Invalid image manifest at {manifest_path}: {e}")
        return None

    if not isinstance(manifest, dict):
        logger.warning(f"Invalid image manifest at {manifest_path}: expected object")
        return None

    backend = manifest.get("backend")
    if not isinstance(backend, str) or backend.strip().lower() != "mlx-vlm":
        logger.warning(
            f"Invalid image manifest at {manifest_path}: backend must be 'mlx-vlm'"
        )
        return None

    base_model = manifest.get("base_model")
    if not isinstance(base_model, str) or not base_model.strip():
        logger.warning(
            f"Invalid image manifest at {manifest_path}: base_model must be a string"
        )
        return None

    tasks = _normalize_image_tasks(manifest.get("task"))
    if tasks is None:
        logger.warning(f"Invalid image manifest at {manifest_path}: unsupported task")
        return None

    model_path_value = manifest.get("model_path")
    if model_path_value is not None and (
        not isinstance(model_path_value, str) or not model_path_value.strip()
    ):
        logger.warning(
            f"Invalid image manifest at {manifest_path}: model_path must be a string"
        )
        return None

    estimated_size = None
    if "estimated_size" in manifest:
        estimated_size = _validate_positive_int(
            manifest["estimated_size"], "estimated_size"
        )
        if estimated_size is None:
            return None

    default_steps = manifest.get("default_steps")
    if (
        default_steps is not None
        and _validate_positive_int(default_steps, "default_steps") is None
    ):
        return None

    default_guidance = manifest.get("default_guidance")
    if default_guidance is not None and (
        isinstance(default_guidance, bool)
        or not isinstance(default_guidance, (int, float))
    ):
        logger.warning(f"Invalid image manifest default_guidance: {default_guidance!r}")
        return None

    default_image_strength = manifest.get("default_image_strength")
    if default_image_strength is not None and (
        isinstance(default_image_strength, bool)
        or not isinstance(default_image_strength, (int, float))
    ):
        logger.warning(
            f"Invalid image manifest default_image_strength: {default_image_strength!r}"
        )
        return None

    metadata_keys = (
        "backend",
        "base_model",
        "model_path",
        "quantize",
        "default_steps",
        "default_guidance",
        "default_image_strength",
        "estimated_size",
    )
    metadata = {key: manifest[key] for key in metadata_keys if key in manifest}
    metadata["tasks"] = list(tasks)
    metadata["capabilities"] = list(tasks)
    metadata["manifest_path"] = str(manifest_path)
    spec = get_image_model_spec(base_model)
    if spec is not None and spec.base_model.startswith("qwen-image-2-1"):
        local_path = (
            Path(model_path_value).expanduser() if model_path_value else model_path
        )
        if model_path_value and not local_path.is_absolute():
            local_path = model_path / local_path
        qwen_metadata = _infer_qwen_image_metadata(local_path)
        if qwen_metadata is not None:
            metadata["uses_checkpoint_sigmas"] = qwen_metadata["uses_checkpoint_sigmas"]
            if "checkpoint_steps" in qwen_metadata:
                metadata["checkpoint_steps"] = qwen_metadata["checkpoint_steps"]
                metadata.setdefault("default_steps", qwen_metadata["default_steps"])

    return ImageModelManifest(
        backend="mlx-vlm",
        base_model=base_model.strip(),
        tasks=tasks,
        metadata=metadata,
        model_path=(
            model_path_value.strip() if isinstance(model_path_value, str) else None
        ),
        estimated_size=estimated_size,
    )


def _is_unsupported_model(model_path: Path) -> bool:
    """
    Check if model is an unsupported type that should be skipped during discovery.

    Audio models (STT/TTS) are NOT unsupported — they are detected as
    "audio_stt" or "audio_tts" by detect_model_type() and served via
    their own engine types.

    Only checks top-level config fields. Multimodal models with nested
    audio_config/tts_config (e.g., MiniCPM-o) are not affected.
    """
    config_path = model_path / "config.json"
    if not config_path.exists():
        return False

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False

    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    elif not isinstance(architectures, list | tuple | set):
        architectures = []
    for arch in architectures:
        if arch in UNSUPPORTED_ARCHITECTURES:
            return True

    model_type = config.get("model_type", "")
    normalized = model_type.lower().replace("-", "_")
    return (
        normalized in UNSUPPORTED_MODEL_TYPES or model_type in UNSUPPORTED_MODEL_TYPES
    )


def _model_name_hint(model_path: Path) -> str:
    """
    Return the lowercased name used by the directory-name heuristics.

    HF Hub cache snapshots live at ``models--Org--Name/snapshots/<commit>``,
    so their directory name is a commit hash. Use the repo name there,
    otherwise the model directory name.
    """
    if model_path.parent.name == "snapshots":
        decoded = _decode_hf_cache_model_id(model_path.parent.parent)
        if decoded is not None:
            return decoded[1].rsplit("/", 1)[-1].lower()
    return model_path.name.lower()


def _is_d3_decision_config(path: Path) -> bool:
    try:
        with open(path) as f:
            return bool(json.load(f).get("format_id") == D3_FORMAT_ID)
    except (OSError, ValueError, AttributeError):
        return False


def decision_kind(model_path: Path, config: dict | None = None) -> DecisionKind | None:
    """Return the decision-model family of a checkpoint, or None.

    Clef is identified by its joint head files and Decision 3.0 by its
    readout and decision config. LiquidAI d1 declares ``D1Model`` on an
    LFM3-VL or LFM3-Omni config. OpenJev is a plain Qwen3.5 checkpoint, so it
    is identified by its helper directory or, for MLX conversions without the
    helper, by the directory name.
    """
    if (model_path / CLEF_HEAD_WEIGHTS).is_file() and (
        model_path / CLEF_HEAD_CONFIG
    ).is_file():
        return "clef"
    if (model_path / D3_READOUT_WEIGHTS).is_file() and _is_d3_decision_config(
        model_path / D3_DECISION_CONFIG
    ):
        return "d3"
    if config is None:
        try:
            with open(model_path / "config.json") as f:
                config = json.load(f)
        except (OSError, ValueError):
            return None
    model_type = config.get("model_type")
    if model_type in {"lfm3_vl", "lfm3_omni"} and (
        "D1Model" in (config.get("architectures") or ())
        or str((config.get("auto_map") or {}).get("AutoModel", "")).endswith("D1Model")
    ):
        return "d1"
    if model_type != "qwen3_5":
        return None
    if (model_path / _OPENJEV_HELPER).is_file() or "openjev" in _model_name_hint(
        model_path
    ):
        return "openjev"
    return None


def _is_causal_lm_reranker(model_path: Path) -> bool:
    """
    Heuristic check for CausalLM models fine-tuned as rerankers.

    CausalLM rerankers (e.g., Qwen3-Reranker) use the same architecture as
    their base LLMs but are fine-tuned to output yes/no logits for relevance
    scoring. We detect them by checking the model directory name for "reranker"
    or "rerank" keywords, since config.json is identical to a standard LLM.
    """
    name_lower = _model_name_hint(model_path)
    return "reranker" in name_lower or "rerank" in name_lower


def _is_causal_lm_embedding(model_path: Path) -> bool:
    """
    Heuristic check for CausalLM models fine-tuned as embedding models.

    CausalLM embeddings (e.g., Qwen3-Embedding) use the same architecture as
    their base LLMs but are fine-tuned for embeddings and ship without lm_head
    weights. We detect them by checking the model directory name for "embedding"
    or "embed" keywords, since config.json is identical to a standard LLM.
    """
    name_lower = _model_name_hint(model_path)
    return "embedding" in name_lower or "embed" in name_lower


def _has_sentence_transformers_embedding_pipeline(model_path: Path) -> bool:
    """
    Detect sentence-transformers style embedding exports via modules.json.

    This allows oMLX to recognize embedding exports whose base transformer
    architecture is ambiguous (for example gemma3_text) but which include
    sentence-transformers pooling/normalization modules.
    """
    modules_path = model_path / "modules.json"
    if not modules_path.exists():
        return False

    try:
        with open(modules_path) as f:
            modules = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False

    if not isinstance(modules, list):
        return False

    module_types = {
        module.get("type", "") for module in modules if isinstance(module, dict)
    }
    if "sentence_transformers.models.Transformer" not in module_types:
        return False

    return any(
        module_type.startswith("sentence_transformers.models.")
        and module_type != "sentence_transformers.models.Transformer"
        for module_type in module_types
    )


def _looks_like_kokoro_config(config: dict) -> bool:
    """Return True for Kokoro exports that omit HF ``model_type``.

    mlx-community Kokoro conversions (e.g. Kokoro-82M-bf16) keep the original
    Kokoro config — top-level ``istftnet`` + ``plbert`` sections and a
    ``vocab`` table — with no HF-style ``model_type``/``architectures``.
    mlx-audio loads them fine, but oMLX must classify them as TTS during
    discovery or they fall through to the LLM engine, whose loader only
    matches ``model*.safetensors`` and fails with a misleading
    "No safetensors found" error.
    """
    if not isinstance(config, dict):
        return False
    return (
        isinstance(config.get("istftnet"), dict)
        and isinstance(config.get("plbert"), dict)
        and isinstance(config.get("vocab"), dict)
    )


def _looks_like_nemo_asr_config(config: dict) -> bool:
    """Return True for NeMo ASR exports that omit HF ``model_type``.

    NVIDIA Parakeet TDT/CTC MLX conversions keep the original NeMo ASR
    training config instead of a HuggingFace-style ``model_type`` or
    ``architectures`` field.  mlx-audio can load these models by name, but
    oMLX must still classify them as STT during discovery or they fall through
    to the LLM engine and fail with a misleading ``'model_type'`` error.

    Only top-level NeMo ASR module targets are considered so multimodal models
    with nested ``audio_config`` sections are not misclassified.
    """
    if not isinstance(config, dict):
        return False

    module_targets: list[str] = []
    for key in ("preprocessor", "encoder", "decoder", "joint"):
        value = config.get(key)
        if isinstance(value, dict):
            target = value.get("_target_")
            if isinstance(target, str):
                module_targets.append(target.lower())

    if not any("nemo.collections.asr" in target for target in module_targets):
        return False

    # NeMo ASR configs include an audio preprocessor plus tokenizer/decoder
    # metadata.  Requiring these keeps the heuristic narrow while covering
    # Parakeet TDT exports whose config has no model_type at all.
    preprocessor = config.get("preprocessor")
    has_audio_preprocessor = isinstance(preprocessor, dict) and (
        "audio" in str(preprocessor.get("_target_", "")).lower()
        or "melspectrogram" in str(preprocessor.get("_target_", "")).lower()
    )
    has_asr_head = isinstance(config.get("decoder"), dict) or isinstance(
        config.get("joint"), dict
    )
    has_tokenizer = isinstance(config.get("tokenizer"), dict)
    return has_audio_preprocessor and has_asr_head and has_tokenizer


def _has_vision_subconfig(config: dict) -> bool:
    """
    Return True if ``config`` carries evidence of a vision sub-config.

    Vision configuration conventions:

    - ``vision_n_layers`` - DeepSeek V4 uses a positive layer count.
    - ``vision_config`` — most VLMs (Qwen2-VL, Gemma3, LLaVA-Next, ...).
    - ``vit_config`` — Molmo / Molmo2 family.
    - ``mm_vision_tower`` — older LLaVA family including FastVLM's
      ``llava_qwen2``.

    The nested configurations use non-empty checks: text-only quants of VLM families can
    leave an empty ``vision_config: {}`` stub behind after stripping the
    vision tower (#2385), and key presence alone would misclassify them
    as VLM.

    Used by the VLM classifier in :func:`detect_model_type` and by other
    paths (``oq``, admin model info) that need to ask "is this a VLM?".
    """
    return (
        (
            config.get("model_type") == "deepseek_v4"
            and (config.get("vision_n_layers") or 0) > 0
        )
        or bool(config.get("vision_config"))
        or bool(config.get("vit_config"))
        or bool(config.get("mm_vision_tower"))
    )


def _architecture_indicates_causal_lm(architectures: list[str]) -> bool:
    """True when ``architectures`` describe a text causal LM (not mlx-audio STS).

    Liquid LFM text checkpoints (LFM2, LFM2.5 MoE, etc.) use ``lfm*`` model
    types and ``*ForCausalLM`` classes. mlx-audio LFM STS uses ``LFM2AudioModel``
    and is handled earlier via :data:`AUDIO_STS_ARCHITECTURES`.
    """
    return any("causallm" in arch.lower() for arch in architectures)


def detect_model_type(model_path: Path) -> ModelType:
    """
    Detect model type from config.json.

    Checks:
    1. mlx-vlm image manifest (omlx-image-model.json)
    2. architectures field for reranker-specific classes (SequenceClassification)
    3. CausalLM-based reranker/embedding detection (architecture + directory name)
    4. sentence-transformers pipeline detection via modules.json
    5. architectures field for embedding-specific classes
    6. model_type field against known embedding types (unambiguous only)
    7. VLM detection via architectures, model_type, or vision sub-config
       presence (``vision_config`` / ``vit_config`` / non-empty
       ``mm_vision_tower`` — see :func:`_has_vision_subconfig`)
    8. Audio model detection (STT/TTS/STS)

    Decision models (see :func:`decision_kind`) are checked first because
    their backbones look like ordinary VLM checkpoints.

    Args:
        model_path: Path to model directory

    Returns:
        Model type: "llm", "vlm", "embedding", "reranker", "audio_stt",
        "audio_tts", "audio_sts", "decision", "image", or "video"
    """
    if _load_image_manifest(model_path) is not None:
        return "image"

    if detect_video_family(model_path) is not None:
        return "video"

    config_path = model_path / "config.json"
    if not config_path.exists():
        return "llm"

    try:
        with open(config_path) as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return "llm"

    if decision_kind(model_path, config) is not None:
        return "decision"

    # Check architectures field for reranker first (more specific)
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    elif not isinstance(architectures, list | tuple | set):
        architectures = []
    for arch in architectures:
        if arch in RERANKER_ARCHITECTURES:
            return "reranker"

    # Check for CausalLM-based rerankers (e.g., Qwen3-Reranker).
    # These use a standard CausalLM architecture but are fine-tuned for reranking
    # via yes/no logit scoring. Detected by architecture + model directory name hint.
    for arch in architectures:
        if arch in CAUSAL_LM_RERANKER_ARCHITECTURES and _is_causal_lm_reranker(
            model_path
        ):
            return "reranker"

    # Check for CausalLM-based embeddings (e.g., Qwen3-Embedding).
    # These use a standard CausalLM architecture but are fine-tuned for embeddings
    # and ship without lm_head weights. Detected by architecture + directory name hint.
    for arch in architectures:
        if arch in CAUSAL_LM_EMBEDDING_ARCHITECTURES and _is_causal_lm_embedding(
            model_path
        ):
            return "embedding"

    # Check for multimodal (VLM-based) rerankers and embeddings.
    # Same architecture string as VLM chat models; distinguished by the
    # directory name heuristic. Must come before VLM detection below so
    # the reranker/embedding hint wins over default VLM classification.
    for arch in architectures:
        if arch in MULTIMODAL_RERANKER_ARCHITECTURES and _is_causal_lm_reranker(
            model_path
        ):
            return "reranker"
        if arch in MULTIMODAL_EMBEDDING_ARCHITECTURES and _is_causal_lm_embedding(
            model_path
        ):
            return "embedding"

    if _has_sentence_transformers_embedding_pipeline(model_path):
        return "embedding"

    # Check architectures field for embedding (before model_type to avoid
    # false positives from ambiguous model types like qwen3, gemma3-text)
    for arch in architectures:
        if arch in EMBEDDING_ARCHITECTURES:
            return "embedding"

    # Check model_type field for unambiguous embedding types
    model_type = config.get("model_type", "")
    # Normalize: replace hyphens with underscores and lowercase
    normalized_type = model_type.lower().replace("-", "_")

    if normalized_type in EMBEDDING_MODEL_TYPES or model_type in EMBEDDING_MODEL_TYPES:
        return "embedding"

    # Ambiguous embedding types (have both embedding and LLM variants):
    # only classified as embedding if architecture matched above
    if (
        normalized_type in AMBIGUOUS_EMBEDDING_MODEL_TYPES
        or model_type in AMBIGUOUS_EMBEDDING_MODEL_TYPES
    ):
        logger.info(
            f"Model type '{model_type}' has both embedding and LLM variants, "
            f"but architecture {architectures} is not an embedding architecture "
            "— treating as LLM"
        )

    if normalized_type in MLX_LM_TEXT_ONLY_MODEL_TYPES:
        has_mimo_vision = (
            normalized_type in {"mimo_v2", "mimo_v2_flash"}
            and (model_path / _MIMO_VISION_SIDECAR).is_file()
            and (model_path / _MIMO_OMNIMODAL_CONFIG).is_file()
        )
        if has_mimo_vision:
            logger.info("%s detected with MiMo omnimodal vision sidecar", model_type)
            return "vlm"
        if _has_vision_subconfig(config):
            logger.warning(
                "%s carries multimodal configuration, but no supported vision "
                "sidecar is present; using the LLM engine",
                model_type,
            )
        return "llm"

    if normalized_type in VLM_NATIVE_TEXT_MODEL_TYPES:
        logger.info(f"{model_type} detected as mlx-vlm native text model")
        return "llm" if normalized_type in TEXT_ONLY_CHAT_MODEL_TYPES else "vlm"

    # Check for VLM: architectures field
    # Some text-only quants (e.g., unsloth/gemma-4-31b-it-MLX-8bit) keep the VLM
    # architecture name but strip vision_config and vision weights.
    # For model families known to have text-only variants, require evidence
    # of a vision sub-config — see :func:`_has_vision_subconfig` for the
    # three keys we accept (``vision_config``, ``vit_config``,
    # ``mm_vision_tower``).
    for arch in architectures:
        if arch in VLM_ARCHITECTURES:
            if normalized_type in VLM_MODEL_TYPES and not _has_vision_subconfig(config):
                logger.info(
                    f"Architecture '{arch}' is a VLM architecture but no "
                    "vision_config / vit_config / mm_vision_tower found — "
                    "treating as LLM (text-only quant)"
                )
                break
            return "vlm"

    # Check for VLM: model_type field (only if vision capabilities are present)
    # Some model families (e.g., qwen3_5_moe) have both VLM and text-only variants.
    # Text-only quants won't carry a vision sub-config. gemma4_unified,
    # diffusion_gemma, lfm3_audio and qwen3_omni_moe are exceptions: they are
    # served by mlx-vlm regardless of vision_config presence in config.json.
    if normalized_type in VLM_MODEL_TYPES:
        if normalized_type in {
            "gemma4_unified",
            "diffusion_gemma",
            "lfm3_audio",
            "qwen3_omni_moe",
        }:
            logger.info(f"{model_type} detected as VLM (mlx-vlm native model)")
            return "vlm"
        if _has_vision_subconfig(config):
            return "vlm"
        logger.info(
            f"Model type '{model_type}' is in VLM_MODEL_TYPES but no "
            "vision_config / vit_config / mm_vision_tower found — "
            "treating as LLM (text-only quant)"
        )

    # Check for VLM: presence of a vision sub-config (fallback heuristic).
    # Catch-all for VLMs that aren't yet listed in VLM_MODEL_TYPES.
    if _has_vision_subconfig(config):
        return "vlm"

    # Check for audio models — architectures take priority over model_type.
    # Only top-level architectures/model_type are inspected; nested audio_config
    # inside multimodal models (e.g., MiniCPM-o) does not trigger this path.
    #
    # Architecture check first (unambiguous):
    for arch in architectures:
        if arch in AUDIO_STT_ARCHITECTURES:
            return "audio_stt"

    # NeMo ASR exports such as mlx-community/parakeet-tdt-0.6b-v3 ship a
    # NeMo training config without HF model_type/architectures.  They are
    # still STT models and mlx-audio can load them by directory/repo name.
    if _looks_like_nemo_asr_config(config):
        return "audio_stt"
    # Kokoro exports similarly ship a bare original config (istftnet/plbert).
    if _looks_like_kokoro_config(config):
        return "audio_tts"
    for arch in architectures:
        if arch in AUDIO_TTS_ARCHITECTURES:
            return "audio_tts"
    for arch in architectures:
        if arch in AUDIO_STS_ARCHITECTURES:
            return "audio_sts"
    if model_type == "haru":
        return "audio_sts"

    # model_type check (dynamically loaded from mlx-audio when available).
    # Check TTS before STT because some model_type values (e.g. "vibevoice")
    # appear in both sets — TTS is the more common category for these.
    if normalized_type in AUDIO_TTS_MODEL_TYPES or model_type in AUDIO_TTS_MODEL_TYPES:
        return "audio_tts"
    if normalized_type in AUDIO_STT_MODEL_TYPES or model_type in AUDIO_STT_MODEL_TYPES:
        return "audio_stt"
    if normalized_type in AUDIO_STS_MODEL_TYPES or model_type in AUDIO_STS_MODEL_TYPES:
        return "audio_sts"
    # mlx-audio LFM STS may use an "lfm*" model_type without a known architecture
    # string yet. Liquid LFM *text* checkpoints share that prefix — disambiguate
    # with CausalLM architecture names (LFM2 / LFM2.5 MoE, future lfm* LMs).
    if (
        normalized_type.startswith("lfm")
        and normalized_type not in EMBEDDING_MODEL_TYPES
    ):
        if _architecture_indicates_causal_lm(architectures):
            return "llm"
        return "audio_sts"

    return "llm"


def _read_chat_template_text(model_path: Path) -> str | None:
    """Return the chat template from chat_template.jinja or tokenizer_config.json."""
    jinja_path = model_path / "chat_template.jinja"
    if jinja_path.exists():
        with contextlib.suppress(OSError):
            return jinja_path.read_text(encoding="utf-8")

    tc_path = model_path / "tokenizer_config.json"
    if tc_path.exists():
        try:
            with open(tc_path) as f:
                template = json.load(f).get("chat_template")
        except Exception:
            return None
        if isinstance(template, str):
            return template
    return None


def detect_reasoning_effort_options(model_path: Path) -> tuple[list[str], str | None]:
    """Read explicit effort enums from Qwen-style template validation guards.

    Thinking alone does not imply adjustable effort. Only advertise literals
    from a guard on the variable assigned from ``reasoning_effort|default``;
    templates without this contract retain the conservative thinking control.
    """
    try:
        template = (model_path / "chat_template.jinja").read_text(encoding="utf-8")
    except OSError:
        try:
            config = json.loads(
                (model_path / "tokenizer_config.json").read_text(encoding="utf-8")
            )
            template = config.get("chat_template") if isinstance(config, dict) else None
        except (OSError, ValueError):
            return [], None
    if not isinstance(template, str):
        return [], None
    assignment = re.search(
        r"set\s+(\w+)\s*=\s*reasoning_effort\s*\|\s*default\(\s*(['\"])(\w+)\2\s*\)",
        template,
    )
    if assignment is None:
        return [], None
    variable, _, default = assignment.groups()
    guard = re.search(
        rf"if\s+{re.escape(variable)}\s+not\s+in\s+(\([^()]+\))",
        template,
    )
    if guard is None:
        return [], None
    try:
        options = ast.literal_eval(guard.group(1))
    except (SyntaxError, ValueError):
        return [], None
    if (
        not isinstance(options, tuple)
        or not options
        or not all(isinstance(option, str) for option in options)
        or default not in options
    ):
        return [], None
    return list(dict.fromkeys(options)), default


def detect_thinking_default(
    model_path: Path, template_text: str | None = None
) -> bool | None:
    """Detect a model's effective thinking default from local metadata.

    Renders the chat template without ``enable_thinking`` and compares the
    prompt with explicit True and False renders:

    * **True** - model thinks by default (e.g. Qwen 3.x, GLM-4.6V; Laguna:
      Poolside recommends servers pass ``enable_thinking=true`` by default).
    * **False** - model suppresses thinking by default (e.g. Gemma 4).
    * **None** - template has no thinking toggle, or the probe cannot decide.
    """
    if template_text is None:
        template_text = _read_chat_template_text(model_path)

    if not template_text or "enable_thinking" not in template_text:
        return None

    # Laguna's Jinja initializes the flag to false for direct tokenizer calls,
    # while Poolside's serving recipe explicitly sets the default to true. Keep
    # discovery, the admin "Auto" toggle, and API request policy consistent.
    try:
        with (model_path / "config.json").open(encoding="utf-8") as config_file:
            model_config = json.load(config_file)
    except (OSError, json.JSONDecodeError):
        model_config = {}
    if model_config.get("model_type") == "laguna":
        return True

    try:
        silent = _render_generation_prompt(template_text)
        enabled = _render_generation_prompt(template_text, enable_thinking=True)
        disabled = _render_generation_prompt(template_text, enable_thinking=False)
    except Exception as e:
        logger.debug("Thinking default probe failed for %s: %s", model_path, e)
        return None
    if enabled == disabled:
        return None
    if silent == enabled:
        return True
    if silent == disabled:
        return False
    return None


def _render_generation_prompt(template_text: str, **kwargs) -> str:
    rendered, _ = render_jinja_template(
        conversations=[[{"role": "user", "content": "Hello"}]],
        chat_template=template_text,
        add_generation_prompt=True,
        **kwargs,
    )
    return rendered[0]


# Context-length keys, in priority order. Order mirrors HuggingFace
# Transformers conventions: ``max_position_embeddings`` is the canonical
# field for decoder-only LLMs; ``max_seq_len`` / ``seq_length`` show up on
# Llama / Mistral / Qwen forks; ``n_positions`` is the GPT-2 lineage.
_CONTEXT_LENGTH_KEYS = (
    "max_position_embeddings",
    "max_seq_len",
    "max_seq_length",
    "seq_length",
    "n_positions",
)

# tokenizer_config.json's ``model_max_length`` is Transformers' fallback
# field. Transformers seeds it with ``int(1e30)`` when the tokenizer has
# no real cap, and downstream code distinguishes that sentinel from a
# real long context. Anything above ~1e18 is treated as the sentinel.
_TOKENIZER_MAX_LENGTH_SENTINEL = 10**18


def _read_model_context_length(model_path: Path) -> int | None:
    """Discover the declared context length from a model's config files.

    Resolution order:

    1. Top-level ``config.json`` keys (``max_position_embeddings`` first,
       then the rest of :data:`_CONTEXT_LENGTH_KEYS`).
    2. Nested ``text_config`` / ``language_config`` keys (used by VLM
       wrappers and Qwen-style MoE configs that put the language head in
       a sub-object).
    3. ``tokenizer_config.json``'s ``model_max_length`` — but only when
       it is a finite positive integer, since Transformers seeds it with
       ``int(1e30)`` as a "no cap" sentinel.

    Returns:
        Positive integer context length, or ``None`` when no usable
        value was found in any of the above.
    """
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                model_config = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug(f"Failed to read config.json for {model_path}: {e}")
            model_config = {}

        for key in _CONTEXT_LENGTH_KEYS:
            value = model_config.get(key)
            if isinstance(value, int) and value > 0:
                return value

        for nest_key in ("text_config", "language_config"):
            nested = model_config.get(nest_key)
            if isinstance(nested, dict):
                for key in _CONTEXT_LENGTH_KEYS:
                    value = nested.get(key)
                    if isinstance(value, int) and value > 0:
                        return value

    tc_path = model_path / "tokenizer_config.json"
    if tc_path.exists():
        try:
            with open(tc_path, encoding="utf-8") as f:
                tc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug(f"Failed to read tokenizer_config.json for {model_path}: {e}")
            tc = {}

        value = tc.get("model_max_length")
        if isinstance(value, int) and 0 < value < _TOKENIZER_MAX_LENGTH_SENTINEL:
            return value

    return None


def detect_preserve_thinking(
    model_path: Path, template_text: str | None = None
) -> bool | None:
    """Detect whether a model's chat template supports ``preserve_thinking``.

    Qwen 3.6+ templates strip ``<think>`` blocks from historical assistant
    turns by default and only keep them when ``preserve_thinking`` is true.
    Stripping breaks KV prefix cache reuse, so we default to True when the
    template supports this flag.

    Returns:
        True if the template references ``preserve_thinking`` (should be
        enabled), None otherwise (template has no such flag).
    """
    if template_text is None:
        template_text = _read_chat_template_text(model_path)

    if not template_text or "preserve_thinking" not in template_text:
        return None

    return True


REASONING_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
# `reasoning_effort == 'low'` or `reasoning_effort (not) in ['low', 'high']`.
_EFFORT_CHECK = re.compile(
    r"reasoning_effort\s*(?:==|(?:not\s+)?in)\s*"
    r"([\[(][^\])]*[\])]|'[^']*'|\"[^\"]*\")"
)
_QUOTED = re.compile(r"['\"]([^'\"]+)['\"]")
# `reasoning_effort in levels` where the template sets `levels` to a literal.
_EFFORT_NAME_CHECK = re.compile(r"reasoning_effort\s+(?:not\s+)?in\s+([A-Za-z_]\w*)")
_DICT_KEY = re.compile(r"['\"]([^'\"]+)['\"]\s*:")


def detect_reasoning_effort(
    model_path: Path, template_text: str | None = None
) -> list[str] | None:
    """Return the effort levels the chat template accepts.

    None means the template does not read ``reasoning_effort``. An empty list
    means it reads the value but names none of the standard levels.
    """
    if template_text is None:
        template_text = _read_chat_template_text(model_path)
    if not template_text or "reasoning_effort" not in template_text:
        return None
    named = set()
    for match in _EFFORT_CHECK.finditer(template_text):
        named.update(_QUOTED.findall(match.group(1)))
    for match in _EFFORT_NAME_CHECK.finditer(template_text):
        literal = re.search(
            rf"set\s+{match.group(1)}\s*=\s*(\{{[^}}]*\}}|\[[^\]]*\]|\([^)]*\))",
            template_text,
        )
        if literal is not None:
            text = literal.group(1)
            # A dict literal names the accepted levels as its keys.
            pattern = _DICT_KEY if text.startswith("{") else _QUOTED
            named.update(pattern.findall(text))
    return [level for level in REASONING_EFFORT_LEVELS if level in named]


def estimate_model_size(model_path: Path) -> int:
    """
    Estimate model memory usage from safetensors/bin file sizes.

    MLX keeps quantized weights in compressed form, so file size ≈ memory usage.

    Args:
        model_path: Path to model directory

    Returns:
        Estimated memory usage in bytes
    """
    total_size = 0

    # Primary: safetensors files
    if detect_video_family(model_path) is not None:
        directories = {
            model_path,
            *(path.parent for path in model_path.rglob("*.safetensors")),
        }
        safetensors_files = [
            path
            for directory in directories
            for path in select_safetensors_weight_files(directory)
        ]
    else:
        safetensors_files = select_safetensors_weight_files(model_path)
    for f in safetensors_files:
        total_size += f.stat().st_size

    # Fallback: .bin files (older PyTorch format)
    if total_size == 0:
        for f in model_path.glob("*.bin"):
            # Filter out non-weight files
            name_lower = f.name.lower()
            if "optimizer" in name_lower or "training" in name_lower:
                continue
            total_size += f.stat().st_size

    # Also check in subdirectories (some models store weights in subfolders)
    if total_size == 0:
        for f in model_path.glob("**/*.safetensors"):
            total_size += f.stat().st_size

    if total_size == 0:
        raise ValueError(f"No model weights found in {model_path}")

    # Add overhead for runtime buffers (~5%)
    overhead_factor = 1.05

    return int(total_size * overhead_factor)


def _resolve_image_model_path(
    model_dir: Path, manifest: ImageModelManifest
) -> Path | None:
    """Resolve a manifest model_path relative to the image model directory."""
    if manifest.model_path is None:
        return None

    local_path = Path(manifest.model_path).expanduser()
    if not local_path.is_absolute():
        local_path = model_dir / local_path
    if local_path.exists():
        return local_path
    return None


def _sum_file_tree_size(path: Path) -> int:
    """Best-effort size estimate for a file or directory tree."""
    if path.is_file():
        return path.stat().st_size

    total = 0
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        with contextlib.suppress(OSError):
            total += child.stat().st_size
    return total


def estimate_image_model_size(model_dir: Path, manifest: ImageModelManifest) -> int:
    """Estimate image model size without importing or loading mlx-vlm."""
    if manifest.estimated_size is not None:
        return manifest.estimated_size

    local_path = _resolve_image_model_path(model_dir, manifest)
    if local_path is not None:
        if local_path.is_dir():
            with contextlib.suppress(ValueError, OSError):
                return estimate_model_size(local_path)

        with contextlib.suppress(OSError):
            total_size = _sum_file_tree_size(local_path)
            if total_size > 0:
                return int(total_size * 1.05)

    base_model = _normalize_image_base_model(manifest.base_model)
    fallback_size = IMAGE_DEFAULT_ESTIMATED_SIZES.get(
        base_model, IMAGE_UNKNOWN_FALLBACK_SIZE
    )
    if base_model not in IMAGE_DEFAULT_ESTIMATED_SIZES:
        logger.warning(
            "Using conservative image model size fallback for unknown base_model %r",
            manifest.base_model,
        )
    return fallback_size


# Weight-name prefixes that the text-only (mlx-lm) loaders drop when serving a
# VLM-shaped checkpoint: qwen3_5(_moe) sanitize strips ``vision_tower.*`` and
# ``model.visual.*``; the projector/vision-model spellings cover the other
# families that ship text-only loadable checkpoints.
_VISION_WEIGHT_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "visual.",
    "model.visual.",
    "vision_model.",
    "model.vision_model.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)

_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def _vision_weight_bytes(model_path: Path) -> int:
    """Sum tensor bytes under known vision prefixes from safetensors headers.

    Reads only each shard's JSON header (dtype x shape per tensor), never the
    weight data. Returns 0 when no shard parses or nothing matches.
    """
    import struct

    total = 0
    for shard in model_path.glob("*.safetensors"):
        try:
            with open(shard, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                if header_len > 512 * 1024 * 1024:  # corrupt / not safetensors
                    continue
                header = json.loads(f.read(header_len))
        except (OSError, ValueError, struct.error):
            continue
        for name, meta in header.items():
            if name == "__metadata__" or not name.startswith(_VISION_WEIGHT_PREFIXES):
                continue
            try:
                dtype_size = _SAFETENSORS_DTYPE_BYTES.get(meta["dtype"], 0)
                numel = 1
                for dim in meta["shape"]:
                    numel *= dim
                total += numel * dtype_size
            except (KeyError, TypeError):
                continue
    return total


def estimate_text_only_model_size(model_path: Path) -> int:
    """
    Estimate memory usage when only the language part of a VLM-shaped
    checkpoint is loaded (force_lm / model_type_override): the text loaders
    drop the vision tower, so admission by the full file size over-charges by
    the vision weights (#2385).

    Returns 0 when there are no vision weights to subtract (plain text
    checkpoints, unreadable shards) — callers fall back to
    :func:`estimate_model_size`.
    """
    try:
        vision_bytes = _vision_weight_bytes(model_path)
        if vision_bytes <= 0:
            return 0
        full = estimate_model_size(model_path)
    except (OSError, ValueError):
        return 0
    text_only = full - int(vision_bytes * 1.05)
    if 0 < text_only < full:
        return text_only
    return 0


def _is_adapter_dir(path: Path) -> bool:
    """Check if a directory contains a LoRA/PEFT adapter (has adapter_config.json)."""
    return (path / "adapter_config.json").exists()


def _register_adapter(
    adapters: dict[str, str] | None, path: Path, adapter_id: str
) -> None:
    if adapters is None:
        return
    if adapter_id in adapters:
        logger.warning(
            f"Duplicate LoRA adapter id '{adapter_id}' at {path}, "
            f"keeping {adapters[adapter_id]}"
        )
        return
    adapters[adapter_id] = str(path)
    logger.info(f"Found LoRA adapter: {adapter_id}")


def _is_model_dir(path: Path) -> bool:
    """Check if a directory contains a valid model manifest or config.json."""
    return (
        _load_image_manifest(path) is not None
        or (path / "config.json").exists()
        or detect_video_family(path) is not None
    ) and not _is_adapter_dir(path)


_SHARD_FILE_RE = re.compile(r"-(\d+)-of-(\d+)\.safetensors$")


def _missing_weight_shards(model_dir: Path) -> tuple[int, list[str], str] | None:
    """Detect weight shards missing from an incompletely downloaded checkpoint.

    An interrupted download leaves config.json (fetched first) plus a subset of
    the weight shards, so the directory would otherwise register as a normal,
    load-ready model. Verify the numbered weight shard set against the
    checkpoint's own manifest: model.safetensors.index.json when it is
    readable, else the ``-NNNNN-of-NNNNN`` shard filename numbering (the index
    file itself may not have been downloaded yet).

    Returns (missing count, up to 3 example names, manifest description), or
    None when the directory is complete or makes no shard promises.
    """
    idx_path = model_dir / "model.safetensors.index.json"
    index_missing: tuple[int, list[str]] | None = None
    if idx_path.is_file():
        try:
            index = json.loads(idx_path.read_text())
        except (OSError, ValueError):
            # Unreadable/corrupt index (a non-UTF-8 file raises
            # UnicodeDecodeError, a ValueError): fall back to the filename
            # numbering below — loaders surface the index defect itself.
            index = None
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if isinstance(weight_map, dict) and weight_map:
            # The index may also list auxiliary safetensors that are not part
            # of the numbered model shard set. In particular, mlx-lm downloads
            # ``model*.safetensors`` into the shared HF cache, while OptiQ
            # indexes can also list ``optiq/optiq_vision.safetensors``. Treat
            # only numbered shard references as completeness promises so an
            # intentionally filtered, text-loadable cache remains discoverable
            # (#2742).
            referenced_shards = {
                value
                for value in weight_map.values()
                if isinstance(value, str) and _SHARD_FILE_RE.search(value)
            }
            if referenced_shards:
                # Resolve shard values against the model dir (the HF index
                # convention), so ./-prefixed or subpath entries are handled.
                missing = sorted(
                    {
                        value
                        for value in referenced_shards
                        if not (model_dir / value).is_file()
                    }
                )
                if not missing:
                    return None
                referenced_count = len(referenced_shards)
                if len(missing) < referenced_count:
                    return len(missing), missing[:3], "model.safetensors.index.json"
                # Every shard the index references is absent. An interrupted
                # download keeps the shards it already fetched, so
                # zero-of-referenced is not that shape — it is a stale index
                # describing a different sharding of the same checkpoint (seen
                # in the wild: a 4-shard weight_map shipped over 2 actual
                # shards). Loaders glob model*.safetensors and never consult
                # the index, so fall through and judge by the shard files
                # actually present.
                index_missing = (len(missing), missing[:3])

    try:
        shard_names = [
            f.name
            for f in model_dir.iterdir()
            if f.is_file() and f.suffix == ".safetensors"
        ]
    except OSError:
        return None
    groups: dict[tuple[str, str], set[int]] = {}
    for name in shard_names:
        m = _SHARD_FILE_RE.search(name)
        if m:
            key = (name[: m.start()], m.group(2))
            groups.setdefault(key, set()).add(int(m.group(1)))
    missing_count = 0
    examples: list[str] = []
    for (prefix, total), present in sorted(groups.items()):
        expected_total = int(total)
        # Count distinct in-range indices so stray or duplicate-padding names
        # can't mask a gap; tolerate 0-based numbering alongside the 1-based
        # HF convention.
        base = 1
        present_n = len({i for i in present if 1 <= i <= expected_total})
        zero_based_n = len({i for i in present if 0 <= i < expected_total})
        if zero_based_n > present_n:
            base, present_n = 0, zero_based_n
        if present_n >= expected_total:
            continue
        missing_count += expected_total - present_n
        width = len(total)
        for i in range(base, base + expected_total):
            if len(examples) >= 3:
                break
            if i not in present:
                examples.append(
                    f"{prefix}-{str(i).zfill(width)}-of-{total}.safetensors"
                )
    if missing_count:
        return (
            missing_count,
            examples,
            (
                "shard filename numbering (no shard referenced by the stale "
                "index exists; judging by the shards present)"
                if index_missing is not None
                else "shard filename numbering (no index file)"
            ),
        )
    if index_missing is not None:
        if groups or (model_dir / "model.safetensors").is_file():
            # A self-consistent complete shard set (or a consolidated
            # single-file checkpoint) is present: the index is stale, the
            # weights are whole. Register the model; loaders read the shard
            # files directly and never consult the index.
            n_missing, examples = index_missing
            logger.warning(
                f"Model at {model_dir} ships a stale "
                f"model.safetensors.index.json: none of the {n_missing} "
                f"shard(s) it references exist (e.g. {', '.join(examples)}), "
                f"but the weight files present form a complete set — "
                f"registering the model anyway."
            )
            return None
        # No weight files at all: config + index landed first, shards did not
        # (interrupted download before the first shard finished) — skip, and
        # report against the only manifest available.
        n_missing, examples = index_missing
        return n_missing, examples, "model.safetensors.index.json"
    return None


def model_directory_access_error(path: Path) -> str | None:
    """Return a user-facing error if a model directory cannot be scanned."""
    try:
        if not path.exists():
            return f"Model directory does not exist: {path}"
        if not path.is_dir():
            return f"Model directory is not a directory: {path}"
        next(path.iterdir(), None)
    except OSError as e:
        return f"Model directory is not readable: {path} ({type(e).__name__}: {e})"
    return None


def model_directory_write_error(path: Path, *, create: bool = False) -> str | None:
    """Return a user-facing error if a model directory cannot be written."""
    try:
        if not path.exists():
            if create:
                path.mkdir(parents=True, exist_ok=True)
            else:
                return f"Model directory does not exist: {path}"
        if not path.is_dir():
            return f"Model directory is not a directory: {path}"
    except OSError as e:
        return f"Model directory is not writable: {path} ({type(e).__name__}: {e})"

    access_error = model_directory_access_error(path)
    if access_error is not None:
        return access_error

    try:
        with tempfile.NamedTemporaryFile(
            prefix=".omlx-write-test-",
            dir=path,
            delete=True,
        ) as f:
            f.write(b"")
            f.flush()
    except OSError as e:
        return f"Model directory is not writable: {path} ({type(e).__name__}: {e})"

    return None


def _iter_readable_entries(path: Path, context: str) -> list[Path]:
    """Return sorted directory entries, or an empty list when scanning fails."""
    try:
        return sorted(path.iterdir())
    except OSError as e:
        logger.warning(
            "Skipping unreadable %s %s: %s: %s",
            context,
            path,
            type(e).__name__,
            e,
        )
        return []


def _is_readable_dir(path: Path, context: str) -> bool:
    try:
        return path.is_dir()
    except OSError as e:
        logger.warning(
            "Skipping inaccessible %s %s: %s: %s",
            context,
            path,
            type(e).__name__,
            e,
        )
        return False


def _decode_hf_cache_model_id(path: Path) -> tuple[str, str] | None:
    """Decode models--org--repo into (route_safe_id, repo_id)."""
    name = path.name
    if not name.startswith("models--"):
        return None

    encoded = name[len("models--") :]
    if not encoded:
        return None

    parts = encoded.split("--")
    if len(parts) == 1:
        return parts[0], parts[0]

    repo_name = "--".join(parts[1:])
    return f"{parts[0]}--{repo_name}", f"{parts[0]}/{repo_name}"


def _resolve_hf_cache_entry(path: Path) -> HfCacheEntry | None:
    """Resolve an HF Hub cache entry (models--Org--Name/) to its active snapshot.

    Returns an HfCacheEntry or None if not a valid HF model cache entry.
    """
    decoded = _decode_hf_cache_model_id(path)
    if decoded is None:
        return None
    model_id, source_repo_id = decoded

    snapshots_dir = path / "snapshots"
    if not snapshots_dir.is_dir():
        return None

    ref_files = []
    for ref_name in ("main", "master"):
        ref_file = path / "refs" / ref_name
        if not ref_file.exists():
            continue
        ref_files.append(ref_file)
        try:
            commit_hash = ref_file.read_text().strip()
        except (OSError, ValueError):
            # ValueError covers UnicodeDecodeError: a stray byte in the ref file
            continue
        snapshot = snapshots_dir / commit_hash
        if snapshot.is_dir():
            return HfCacheEntry(snapshot, model_id, source_repo_id)

    if ref_files:
        logger.warning(
            "Could not resolve pinned revision from %s — falling back to newest snapshot",
            ", ".join(str(f) for f in ref_files),
        )

    snapshots = [
        p
        for p in _iter_readable_entries(snapshots_dir, "HF cache snapshots")
        if _is_readable_dir(p, "HF cache snapshot")
    ]
    if not snapshots:
        return None
    if len(snapshots) == 1:
        return HfCacheEntry(snapshots[0], model_id, source_repo_id)

    snapshot = max(snapshots, key=lambda p: p.stat().st_mtime)
    return HfCacheEntry(snapshot, model_id, source_repo_id)


def _safetensors_has_mlx_metadata(path: Path) -> bool:
    """Return True if any model safetensors shard declares MLX format."""
    try:
        from safetensors import safe_open
    except Exception as e:
        logger.debug(f"safetensors import failed while checking {path}: {e}")
        return False

    for shard in select_safetensors_weight_files(path):
        if not shard.name.startswith("model"):
            continue
        try:
            with safe_open(str(shard), framework="numpy") as f:
                metadata = f.metadata() or {}
        except Exception as e:
            logger.debug(f"Could not read safetensors metadata from {shard}: {e}")
            continue
        if str(metadata.get("format", "")).lower() == "mlx":
            return True
    return False


_MLX_NAME_RE = re.compile(r"(^|[-_/])mlx($|[-_/])", re.IGNORECASE)


# Speculative-decoding helper checkpoints (e.g. z-lab/Qwen3.6-27B-DFlash) are
# MLX-loadable drafts even though their safetensors are saved in PyTorch ("pt")
# format and the repo name carries no "mlx" token, so the HF-cache MLX
# heuristic must recognise them explicitly or they vanish from the draft-model
# picker (#1643). Detection delegates to is_helper_model_config so the drafter
# markers stay in sync with helper flagging and engine_pool's drafter
# resolution.
def _is_helper_checkpoint(model_path: Path) -> bool:
    """True if ``model_path`` is a speculative-decoding helper checkpoint.

    Must never raise on an unreadable entry: unlike the config reads inside
    _register_model, this runs outside discover_models' per-model guard, so
    an escaped exception would abort the whole scan. UnicodeDecodeError from
    a non-UTF-8 config.json is a ValueError, not a JSONDecodeError.
    """
    config_path = model_path / "config.json"
    if not config_path.exists():
        return False
    try:
        with open(config_path) as f:
            config = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False
    return is_helper_model_config(config)


def _is_deepseek_v41_loadable_config(config) -> bool:
    """Recognize official, oMLX-converted, and declared affine V4.1 checkpoints.

    This also admits checkpoints without MLX shard metadata or repo names.
    False leaves generic discovery heuristics in control; it does not reject loading.
    """
    if not isinstance(config, dict) or config.get("model_type") != "deepseek_v41":
        return False
    spec = config.get("omlx_deepseek_v41")
    if isinstance(spec, dict):
        return spec.get("version") == 1
    if spec is not None:
        return False
    quantization = config.get("quantization")
    if quantization is None:
        return True
    if not isinstance(quantization, dict):
        return False
    bits = quantization.get("bits")
    group_size = quantization.get("group_size")
    if quantization.get("mode", "affine") != "affine":
        return False
    if not _declared_int(bits) or not _declared_int(group_size):
        return False
    # `source_quantization_spec` rejects a non-affine per-module override too.
    return not any(
        isinstance(entry, dict) and entry.get("mode", "affine") != "affine"
        for entry in quantization.values()
    )


def _declared_int(value) -> bool:
    """JSON booleans are ints in Python; a declared width/group is not one."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hf_cache_mlx_compatible(model_dir: Path, source_repo_id: str) -> bool:
    """Heuristic for HF cache entries that can be loaded without conversion."""
    if not _is_model_dir(model_dir):
        return False
    if _load_image_manifest(model_dir) is not None:
        return True
    if detect_video_family(model_dir) is not None:
        try:
            load_video_spec(model_dir)
        except (OSError, ValueError) as error:
            logger.debug("Invalid video cache checkpoint %s: %s", source_repo_id, error)
            return False
        return True
    try:
        config = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        config = {}
    if (
        isinstance(config, dict)
        and config.get("model_type") == "k2_horizon"
        and not config.get("model_file")
    ):
        try:
            from .patches.k2_horizon.checkpoint import checkpoint_files

            checkpoint_files(model_dir)
            return True
        except (OSError, ValueError, TypeError, KeyError) as error:
            logger.debug("Invalid K2 cache checkpoint %s: %s", source_repo_id, error)
            return False
    if not [
        path
        for path in select_safetensors_weight_files(model_dir)
        if path.name.startswith("model")
    ]:
        logger.debug(
            f"Skipping HF cache model without model*.safetensors: {source_repo_id}"
        )
        return False
    if _is_deepseek_v41_loadable_config(config):
        logger.info(
            "Treating HF cache model as MLX-compatible DeepSeek V4.1 checkpoint: "
            f"{source_repo_id}"
        )
        return True
    if _safetensors_has_mlx_metadata(model_dir):
        return True

    repo_lower = source_repo_id.lower()
    if repo_lower.startswith("mlx-community/") or _MLX_NAME_RE.search(source_repo_id):
        logger.info(
            f"Treating HF cache model as MLX-compatible by repo name: {source_repo_id}"
        )
        return True

    if _is_helper_checkpoint(model_dir):
        logger.info(
            f"Treating HF cache model as MLX-compatible speculative-decoding "
            f"helper: {source_repo_id}"
        )
        return True

    logger.debug(f"Skipping non-MLX HF cache model: {source_repo_id}")
    return False


def _gemma4_text_only_wants_vlm_engine(config: dict) -> bool:
    """True for a text-only gemma4 whose merged MTP head only mlx-vlm drives."""
    model_type = str(config.get("model_type") or "").lower().replace("-", "_")
    if model_type != "gemma4":
        return False
    if _has_vision_subconfig(config):
        return False
    return _has_merged_mtp_head(config)


def _has_merged_mtp_head(config: dict) -> bool:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        return False
    return isinstance(text_config.get("mtp_assistant_config"), dict)


def _gemma4_text_only_prefers_llm_engine(config: dict) -> bool:
    """True for a text-only Gemma 4 with no MTP head; mlx-lm serves it cheaper."""
    model_type = str(config.get("model_type") or "").lower().replace("-", "_")
    if model_type not in ("gemma4", "gemma4_unified"):
        return False
    if _has_vision_subconfig(config) or config.get("audio_config") is not None:
        return False
    return not _has_merged_mtp_head(config)


def _detect_audio_input(
    model_dir: Path, config: dict, model_type: ModelType
) -> bool | None:
    """Inspect known audio-input weight layouts without loading tensors."""
    if model_type != "vlm":
        return False if model_type == "llm" else None

    import safetensors

    family = config.get("model_type")
    if family == "gemma4" and config.get("audio_config") is None:
        return False
    if family == "gemma4_unified" and config.get("audio_config", {}) is None:
        return False
    prefixes: tuple[str, ...] = (
        "audio_tower.",
        "embed_audio.",
        "audio_encoder.",
        "thinker.audio_tower.",
    )
    if family in ("inkling", "inkling_mm_model"):
        prefixes += ("audio.",)
    elif family == "lfm3_audio":
        prefixes += ("encoder.",)
    elif family == "minicpmo":
        if config.get("init_audio") is False:
            return False
        prefixes += ("apm.",)

    files = select_safetensors_weight_files(model_dir)
    sidecar = model_dir / "omnimodal" / "audio_encoder.safetensors"
    if sidecar.is_file():
        files.append(sidecar)
    optiq = config.get("optiq_vision")
    if (
        isinstance(optiq, dict)
        and isinstance(optiq.get("sidecar"), str)
        and optiq["sidecar"]
    ):
        try:
            sidecar = (model_dir / optiq["sidecar"]).resolve()
            valid = (
                sidecar.is_relative_to(model_dir.resolve())
                and sidecar.suffix == ".safetensors"
            )
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "Cannot resolve audio input sidecar in %s: %s", model_dir, exc
            )
            return None
        if not valid:
            logger.warning(
                "Cannot inspect audio input: invalid OptiQ sidecar in %s", model_dir
            )
            return None
        if sidecar not in files:
            files.append(sidecar)
    if not files:
        return None

    incomplete = False
    for path in files:
        try:
            with safetensors.safe_open(str(path), framework="np") as weights:
                if any(
                    key.removeprefix("model.").startswith(prefixes)
                    for key in weights.keys()
                ):
                    return True
        except (OSError, safetensors.SafetensorError) as exc:
            logger.warning("Cannot inspect audio input weights in %s: %s", path, exc)
            incomplete = True
    # These Gemma loaders strip orphaned audio config when its weights are absent.
    if not incomplete and family in ("gemma4", "gemma4_unified"):
        return False
    return None


def _register_model(
    models: dict[str, DiscoveredModel],
    model_dir: Path,
    model_id: str,
    *,
    source_type: str = "local",
    source_repo_id: str | None = None,
) -> None:
    """Try to register a single model directory into the models dict."""
    if model_id in models:
        logger.warning(
            f"Duplicate model_id '{model_id}' found in {model_dir}, "
            f"keeping version from {models[model_id].model_path}"
        )
        return
    try:
        payload_dir = model_dir
        engine_type: EngineType
        if _is_unsupported_model(payload_dir):
            logger.info(f"Skipping unsupported model: {model_id}")
            return

        incomplete = _missing_weight_shards(model_dir)
        if incomplete:
            n_missing, examples, manifest = incomplete
            logger.warning(
                f"Skipping incomplete model '{model_id}': {n_missing} weight "
                f"shard(s) referenced by {manifest} are missing from "
                f"{model_dir} (e.g. {', '.join(examples)}) — likely an "
                f"interrupted or still-running download; re-run the download "
                f"to resume it (finished shards are kept and reused)."
            )
            return

        _config: dict = {}
        image_manifest = _load_image_manifest(model_dir)
        if image_manifest is not None:
            model_type: ModelType = "image"
            engine_type = "image"
            estimated_size = estimate_image_model_size(model_dir, image_manifest)
            config_model_type = image_manifest.backend
            reasoning_effort_options, reasoning_effort_default = [], None
            reasoning_efforts = None
            thinking_default = None
            preserve_thinking_default = None
            capabilities = list(image_manifest.tasks)
            tasks = list(image_manifest.tasks)
            image_metadata = dict(image_manifest.metadata)
            model_context_length = None
            is_helper = False
        else:
            model_type = detect_model_type(model_dir)
            estimated_size = estimate_model_size(model_dir)

            # Read raw config model_type for sub-type detection (e.g., OCR models)
            # and flag speculative-decoding drafters (dFlash/Assistant/MTP).
            config_model_type = ""
            is_helper = False
            try:
                with open(payload_dir / "config.json") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    _config = loaded
                config_model_type = _config.get("model_type", "")
                is_helper = is_helper_model_config(_config)
            except (OSError, ValueError):
                pass

            reasoning_effort_options, reasoning_effort_default = (
                detect_reasoning_effort_options(payload_dir)
            )
            template_text = _read_chat_template_text(payload_dir)
            thinking_default = detect_thinking_default(payload_dir, template_text)
            preserve_thinking_default = detect_preserve_thinking(
                payload_dir, template_text
            )
            reasoning_efforts = detect_reasoning_effort(payload_dir, template_text)
            model_context_length = _read_model_context_length(payload_dir)
            capabilities = []
            tasks = []
            image_metadata = None
            if model_type == "video":
                capabilities = list(load_video_spec(model_dir).tasks)
                tasks = list(capabilities)

        if model_type == "embedding":
            engine_type = "embedding"
        elif model_type == "reranker":
            engine_type = "reranker"
        elif model_type == "vlm":
            engine_type = "vlm"
        elif model_type == "audio_stt":
            engine_type = "audio_stt"
        elif model_type == "audio_tts":
            engine_type = "audio_tts"
        elif model_type == "audio_sts":
            engine_type = "audio_sts"
        elif model_type == "decision":
            engine_type = "decision"
        elif model_type == "image":
            engine_type = "image"
        elif model_type == "video":
            engine_type = "video"
        else:
            engine_type = "batched"
        text_only_size = (
            estimate_text_only_model_size(model_dir) if model_type == "vlm" else 0
        )

        if (
            model_type == "llm"
            and config_model_type.lower().replace("-", "_")
            in VLM_NATIVE_TEXT_MODEL_TYPES
        ):
            engine_type = "vlm"
        # Keep text-only capability metadata when selecting the VLM MTP engine.
        elif model_type == "llm" and _gemma4_text_only_wants_vlm_engine(_config):
            engine_type = "vlm"
            logger.info(
                "%s is text-only Gemma 4 with a merged MTP head; serving it "
                "on the VLM engine, which can drive that head",
                model_id,
            )
        elif engine_type == "vlm" and _gemma4_text_only_prefers_llm_engine(_config):
            # Integrations use model_type to advertise image support.
            engine_type = "batched"
            model_type = "llm"
            text_only_size = 0
            logger.info(
                "%s is text-only Gemma 4 with no merged MTP head; serving it "
                "on the LLM engine, which carries less overhead",
                model_id,
            )

        models[model_id] = DiscoveredModel(
            model_id=model_id,
            model_path=str(model_dir),
            model_type=model_type,
            engine_type=engine_type,
            estimated_size=estimated_size,
            text_only_size=text_only_size,
            config_model_type=config_model_type,
            realtime_voice=is_realtime_voice_model(config_model_type, _config),
            realtime_duplex=is_haru_model(config_model_type, _config),
            supports_audio_input=_detect_audio_input(model_dir, _config, model_type),
            reasoning_effort_options=reasoning_effort_options,
            reasoning_effort_default=reasoning_effort_default,
            thinking_default=thinking_default,
            preserve_thinking_default=preserve_thinking_default,
            reasoning_efforts=reasoning_efforts,
            model_context_length=model_context_length,
            source_type=source_type,
            source_repo_id=source_repo_id,
            capabilities=capabilities,
            tasks=tasks,
            image_metadata=image_metadata,
            is_helper=is_helper,
        )

        size_gb = estimated_size / (1024**3)
        text_only_note = (
            f", text-only: {text_only_size / (1024**3):.2f}GB" if text_only_size else ""
        )
        logger.info(
            f"Discovered model: {model_id} "
            f"(type: {model_type}, engine: {engine_type}, "
            f"size: {size_gb:.2f}GB{text_only_note})"
        )
    except Exception as e:
        logger.error(f"Failed to discover model {model_id}: {e}")


# Prebuilt Splash packages, by their manifest's format, and the MLX model
# that holds the same weights. Splash stopped loading packages in 1.3.1.
_SPLASH_PACKAGE_REPLACEMENTS = {
    "splash-packed-q4": "mlx-community/Qwen3.8-27B-4bit",
    "splash-packed-q4-moe": "mlx-community/Qwen3.6-35B-A3B-4bit",
}


def _skip_splash_package(folder: Path) -> bool:
    """Log and skip a Splash package, which nothing loads any more."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    package_format = manifest.get("format") if isinstance(manifest, dict) else None
    name = package_format.get("name") if isinstance(package_format, dict) else None
    replacement = _SPLASH_PACKAGE_REPLACEMENTS.get(name)
    if replacement is None:
        return False
    logger.warning(
        f"Skipping {folder}: a Splash package, a prebuilt format Splash stopped "
        f"loading in 1.3.1; {replacement} holds the same weights"
    )
    return True


def _register_gguf_model(
    models: dict[str, DiscoveredModel],
    model: gguf.GgufModel,
    gguf_root: Path,
    *,
    source_type: str,
    source_repo_id: str | None,
) -> None:
    if model.model_id in models:
        logger.warning(
            f"Duplicate model_id '{model.model_id}' found at {model.path}, "
            f"keeping version from {models[model.model_id].model_path}"
        )
        return
    try:
        folder = gguf.prepare_model_folder(model, gguf_root)
        config = json.loads((folder / gguf.CONFIG_FILE).read_text())
        model_type: ModelType = "vlm" if "vision_config" in config else "llm"
        template_text = _read_chat_template_text(folder)
        models[model.model_id] = DiscoveredModel(
            model_id=model.model_id,
            model_path=str(folder),
            model_type=model_type,
            engine_type="vlm" if model_type == "vlm" else "batched",
            estimated_size=gguf.model_size(model),
            config_model_type=config.get("model_type", ""),
            thinking_default=detect_thinking_default(folder, template_text),
            preserve_thinking_default=detect_preserve_thinking(folder, template_text),
            reasoning_efforts=detect_reasoning_effort(folder, template_text),
            model_context_length=_read_model_context_length(folder),
            source_type=source_type,
            source_repo_id=source_repo_id,
            model_format="gguf",
            source_path=str(model.path),
        )
        logger.info(
            f"Discovered GGUF model: {model.model_id} "
            f"({config.get('model_type')}, {model.path})"
        )
    except Exception as e:
        logger.warning(f"Skipping GGUF model {model.model_id} at {model.path}: {e}")


def _register_gguf_folder(
    models: dict[str, DiscoveredModel],
    folder: Path,
    gguf_root: Path | None,
    *,
    source_type: str = "local",
    source_repo_id: str | None = None,
) -> bool:
    """Register each GGUF model in ``folder``; False if it is no GGUF folder.

    Without ``gguf_root`` the folder is claimed but nothing is registered, so
    the config.json a GGUF repo ships never registers it as a checkpoint.
    """
    if not gguf.is_gguf_folder(folder):
        return False
    if gguf_root is not None:
        for model in gguf.find_models(folder):
            _register_gguf_model(
                models,
                model,
                gguf_root,
                source_type=source_type,
                source_repo_id=source_repo_id,
            )
    return True


def model_display_name(
    model_id: str,
    model_path: str | Path | None,
    model_dirs: list[Path],
    *,
    source_repo_id: str | None = None,
    source_path: str | Path | None = None,
) -> str:
    """Return the org-qualified display name for a discovered model.

    Prefers the HF repo id when one is known, then falls back to the
    org/leaf relative path under a configured model dir (the organized
    two-level layout), then to the bare model id. This is what the models
    UI shows and what benchmark uploads publish, so two releases with the
    same leaf directory name stay distinguishable.
    """
    repo_id = (source_repo_id or "").strip()
    if source_path:
        # A GGUF is <owner>/<file>: a repo holds several of them.
        owner = repo_id.split("/", 1)[0] if "/" in repo_id else None
        owner = owner or _owner_folder(Path(source_path), model_dirs)
        return f"{owner}/{model_id}" if owner else model_id
    if "/" in repo_id:
        return repo_id

    if not model_path:
        return model_id

    path_text = str(model_path)
    if "://" in path_text:
        return model_id

    try:
        path = Path(path_text).expanduser().resolve()
    except (OSError, RuntimeError):
        path = Path(path_text).expanduser()

    for model_dir in model_dirs:
        try:
            rel = path.relative_to(model_dir.expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            continue

        parts = rel.parts
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        return model_id

    return model_id


def _owner_folder(path: Path, model_dirs: list[Path]) -> str | None:
    """The owner folder of ``<model dir>/<owner>/<repo>/<file>``, or None."""
    try:
        # The file itself may link elsewhere; its folder places it.
        folder = path.expanduser().parent.resolve()
    except (OSError, RuntimeError):
        return None
    for model_dir in model_dirs:
        try:
            parts = folder.relative_to(Path(model_dir).expanduser().resolve()).parts
        except (OSError, RuntimeError, ValueError):
            continue
        return parts[0] if len(parts) >= 2 else None
    return None


def discover_models(
    model_dir: Path,
    gguf_root: Path | None = None,
    adapters: dict[str, str] | None = None,
    *,
    adapter_dirs: list[Path] | None = None,
) -> dict[str, DiscoveredModel]:
    """
    Scan model directory with two-level discovery.

    Supports both flat and organized directory layouts:

    Flat (one level):
        model_dir/
        ├── llama-3b/          → model_id: "llama-3b"
        │   ├── config.json
        │   └── *.safetensors
        └── qwen-7b/           → model_id: "qwen-7b"

    Organized (two levels):
        model_dir/
        ├── mlx-community/
        │   ├── llama-3b/      → model_id: "llama-3b"
        │   └── qwen-7b/       → model_id: "qwen-7b"
        └── Qwen/
            └── Qwen3-8B/      → model_id: "Qwen3-8B"

    If a first-level subdirectory has config.json, it's treated as a model.
    Otherwise, its children are scanned for models (organization folder).
    A folder of GGUF files registers one model per GGUF, each backed by a
    folder generated under ``gguf_root`` (see omlx/gguf.py).

    Args:
        model_dir: Path to directory containing model subdirectories
        gguf_root: Where GGUF model folders are generated; None skips GGUFs
        adapters: Maps adapter IDs to paths for per-model settings
        adapter_dirs: Collects local adapter directories for standalone entries

    Returns:
        Dictionary mapping model_id to DiscoveredModel
    """
    if adapters is None:
        adapters = {}
    access_error = model_directory_access_error(model_dir)
    if access_error is not None:
        if "not readable" in access_error:
            logger.warning("Skipping directory %s: %s", model_dir, access_error)
            return {}
        raise ValueError(access_error)

    models: dict[str, DiscoveredModel] = {}

    for subdir in _iter_readable_entries(model_dir, "model directory"):
        if not _is_readable_dir(subdir, "model entry") or subdir.name.startswith("."):
            continue
        if gguf_root is not None and subdir.resolve() == gguf_root.resolve():
            continue

        if _is_adapter_dir(subdir):
            _register_adapter(adapters, subdir, subdir.name)
            if adapter_dirs is not None:
                adapter_dirs.append(subdir)
        elif _register_gguf_folder(models, subdir, gguf_root):
            pass
        elif _is_model_dir(subdir):
            # Level 1: direct model folder
            _register_model(models, subdir, subdir.name)
        else:
            # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
            hf_resolved = _resolve_hf_cache_entry(subdir)
            if hf_resolved is not None:
                if _is_adapter_dir(hf_resolved.snapshot_path):
                    _register_adapter(
                        adapters, hf_resolved.snapshot_path, hf_resolved.model_id
                    )
                elif _register_gguf_folder(
                    models,
                    hf_resolved.snapshot_path,
                    gguf_root,
                    source_type="hf_cache",
                    source_repo_id=hf_resolved.source_repo_id,
                ) or _skip_splash_package(hf_resolved.snapshot_path):
                    pass
                elif _is_hf_cache_mlx_compatible(
                    hf_resolved.snapshot_path,
                    hf_resolved.source_repo_id,
                ):
                    _register_model(
                        models,
                        hf_resolved.snapshot_path,
                        hf_resolved.model_id,
                        source_type="hf_cache",
                        source_repo_id=hf_resolved.source_repo_id,
                    )
                continue

            if _skip_splash_package(subdir):
                continue

            # Level 2: organization folder — scan children
            has_children = False
            for child in _iter_readable_entries(subdir, "model group"):
                if not _is_readable_dir(
                    child, "model group entry"
                ) or child.name.startswith("."):
                    continue
                if _is_adapter_dir(child):
                    has_children = True
                    _register_adapter(adapters, child, child.name)
                    if adapter_dirs is not None:
                        adapter_dirs.append(child)
                elif _register_gguf_folder(
                    models, child, gguf_root
                ) or _skip_splash_package(child):
                    has_children = True
                elif _is_model_dir(child):
                    has_children = True
                    _register_model(models, child, child.name)

            if not has_children:
                logger.debug(
                    f"Skipping {subdir.name}: no config.json found "
                    f"(not a model or organization folder)"
                )

    # Fallback: if no models found and the directory itself is a model, register it.
    # This supports pointing directly at a single model folder, e.g.:
    #   /Models/Qwen3.5-9B-MLX-4bit/  (contains config.json and weight files)
    if _register_gguf_folder(models, model_dir, gguf_root):
        pass
    elif not models and _is_model_dir(model_dir):
        _register_model(models, model_dir, model_dir.name)

    return models


def discover_models_from_dirs(
    model_dirs: list[Path],
    gguf_root: Path | None = None,
    adapters: dict[str, str] | None = None,
    *,
    adapter_dirs: list[Path] | None = None,
) -> dict[str, DiscoveredModel]:
    """
    Scan multiple model directories and merge results.

    Each directory is scanned using discover_models(). On model_id conflicts,
    the first directory's model takes priority (earlier directory wins).

    Args:
        model_dirs: List of paths to directories containing model subdirectories
        gguf_root: Where GGUF model folders are generated; None skips GGUFs
        adapters: Maps adapter IDs to paths for per-model settings
        adapter_dirs: Collects local adapter directories for standalone entries

    Returns:
        Dictionary mapping model_id to DiscoveredModel
    """
    merged: dict[str, DiscoveredModel] = {}

    for model_dir in model_dirs:
        access_error = model_directory_access_error(model_dir)
        if access_error is not None:
            logger.warning(f"Skipping directory {model_dir}: {access_error}")
            continue

        try:
            discovered = discover_models(
                model_dir, gguf_root, adapters, adapter_dirs=adapter_dirs
            )
        except ValueError as e:
            logger.warning(f"Skipping directory {model_dir}: {e}")
            continue

        for model_id, info in discovered.items():
            if model_id in merged:
                logger.warning(
                    f"Duplicate model_id '{model_id}' found in {model_dir}, "
                    f"keeping version from {merged[model_id].model_path}"
                )
                continue
            merged[model_id] = info

    return merged


def format_size(size_bytes: int) -> str:
    """Format byte size as human-readable string."""
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size) < 1024.0:
            return f"{size:.2f}{unit}"
        size /= 1024.0
    return f"{size:.2f}PB"
