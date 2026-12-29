# SPDX-License-Identifier: Apache-2.0
"""
MLX Embedding Model wrapper.

This module provides a wrapper around mlx-embeddings for generating
text embeddings using Apple's MLX framework, with native fallback
for XLMRoBERTa, BERT, and Qwen2-decoder embedding models, and mlx-vlm
for embedding models that only mlx-vlm implements.
"""

import gc
import inspect
import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
from mlx_vlm.embedding_loader import load_embedding_model
from mlx_vlm.utils import load_audio, load_config, load_processor

from ..model_discovery import JINA_OMNI_MODEL_TYPES
from ..patches.mlx_vlm_embedding_gemma2_compat import (
    apply_mlx_vlm_embedding_gemma2_compat_patch,
)
from ..patches.modernbert_attention import patch_modernbert_attention
from ..utils.image import _decode_input_audio_data, load_image, validate_image_data_uri
from ..utils.video import _decode_video_frames
from .base_model import (
    ENCODER_BATCH_TOKEN_BUDGET,
    check_media_input_length,
    last_token_pool,
    mean_pooling,
    normalize_embeddings,
    token_budget_batches,
    uses_compiled_forward,
)
from .jina_omni_embedding import JinaOmniInputs, JinaOmniModel
from .mlx_embeddings_compat import (
    patch_qwen3_vl_position_ids_recompute,
    patch_qwen3_vl_processor_for_torch_free_image_loading,
    patch_siglip_single_tower_forward,
)

logger = logging.getLogger(__name__)

_DEFAULT_EMBEDDING_MAX_LENGTH = 512
_TOKENIZER_MAX_LENGTH_SENTINEL = 10**18
_CONTEXT_LENGTH_ATTRS = (
    "max_position_embeddings",
    "max_seq_len",
    "max_seq_length",
    "seq_length",
    "n_positions",
)

# Pooling modes whose result depends on the attention mask. CLS reads a fixed
# position, so it is mask-independent.
_MASK_AWARE_POOLING_MODES = ("mean", "lasttoken")

# Context windows from the model cards. EmbeddingGemma 2's config.json only
# declares the RoPE limit (262144).
_MLX_VLM_EMBEDDING_CONTEXT = {"embedding_gemma2": 8192}


@dataclass
class EmbeddingOutput:
    """Output from embedding generation."""

    embeddings: List[List[float]]
    """List of embedding vectors, one per input text."""

    total_tokens: int
    """Total number of tokens in the input."""

    dimensions: int = 0
    """Dimension of each embedding vector."""


@dataclass
class TokenEmbeddingOutput:
    """Per-token (late-interaction / MaxSim) output for explicit token ids.

    One entry per input sequence: the final hidden state of every token, with
    padding positions already dropped, so ``len(token_embeddings[i])`` equals
    ``len(ids_batch[i])`` exactly.

    ``non_finite_items`` holds the request-level indices (in ``ids_batch``
    order) of sequences with a NaN/Inf token vector. When it is not empty no
    vectors are returned (``token_embeddings == []``) and the caller must
    reject the whole request rather than serialize corrupt data.
    """

    token_embeddings: List[List[List[float]]]
    """Per input sequence, one vector per token id."""

    total_tokens: int
    """Total number of tokens returned (sum of the sequence lengths)."""

    dimensions: int = 0
    """Dimension of each token vector."""

    non_finite_items: List[int] = field(default_factory=list)
    """Request-level indices of sequences holding a NaN/Inf token vector."""


class _ChatTemplateEmbeddingInputs:
    """Build text, image, and audio embedding inputs with an mlx-vlm processor."""

    def __init__(
        self, processor, max_length: int, audio_max_seconds: Optional[float] = None
    ):
        self._processor = processor
        self.tokenizer = processor.tokenizer
        self.video_processor = processor.video_processor
        self._max_length = max_length
        feature_extractor = getattr(processor, "feature_extractor", None)
        self._sampling_rate = getattr(feature_extractor, "sampling_rate", 16000)
        # The feature extractor cuts audio at its call-time max_length default
        # (Gemma 4: 30 s); only the call can raise it.
        self._audio_kwargs = (
            {"max_length": int(audio_max_seconds * self._sampling_rate)}
            if audio_max_seconds and audio_max_seconds > 0
            else {}
        )

    def prepare_embedding_inputs(self, inputs, return_tensors: str = "mlx"):
        conversations = []
        for item in inputs:
            content = []
            if item.get("text"):
                content.append({"type": "text", "text": item["text"]})
            if item.get("image"):
                content.append({"type": "image", "url": item["image"]})
            if item.get("audio"):
                # Decoded bytes from embed(); the processor takes the waveform
                # as-is and only loads str/Path values itself.
                waveform = load_audio(io.BytesIO(item["audio"]), sr=self._sampling_rate)
                content.append({"type": "audio", "audio": waveform})
            if item.get("video"):
                content.append({"type": "video", "video": item["video"]})
            conversations.append([{"role": "user", "content": content}])
        has_audio = any(item.get("audio") for item in inputs)
        has_video = any(item.get("video") for item in inputs)
        batch = self._processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            return_tensors=return_tensors,
            **(
                {"audio_kwargs": self._audio_kwargs}
                if has_audio and self._audio_kwargs
                else {}
            ),
            **({"videos_kwargs": {"do_sample_frames": False}} if has_video else {}),
        )
        check_media_input_length(batch["input_ids"], self._max_length)
        return batch


class _SiglipEmbeddingInputs:
    """Build SigLIP text or image inputs. Each item goes to one tower."""

    def __init__(self, processor, text_length: int):
        self.tokenizer = processor.tokenizer
        self._image_processor = processor.image_processor
        self._text_length = text_length

    def split_by_modality(self, items: list[dict[str, Any]]) -> list[list[int]]:
        if any(item.get("text") and "image" in item for item in items):
            raise ValueError(
                "SigLIP embeds text and images separately; send each as its own item"
            )
        image_rows = [i for i, item in enumerate(items) if "image" in item]
        text_rows = [i for i, item in enumerate(items) if "image" not in item]
        return [rows for rows in (text_rows, image_rows) if rows]

    def prepare_embedding_inputs(self, inputs, return_tensors: str = "mlx"):
        if "image" in inputs[0]:
            images = [
                load_image(item["image"], field="items[].image") for item in inputs
            ]
            pixel_values = self._image_processor(images=images, return_tensors="np")[
                "pixel_values"
            ]
            return {"pixel_values": mx.array(pixel_values)}
        # The text tower pools the last position, so pad to the full length.
        return self.tokenizer(
            [item.get("text", "") for item in inputs],
            padding="max_length",
            truncation=True,
            max_length=self._text_length,
            return_attention_mask=True,
            return_tensors=return_tensors,
        )


def sentence_transformers_dense_modules(
    model_path: Path,
) -> list[tuple[Path, dict[str, Any], str]]:
    """List the sentence-transformers Dense modules of a checkpoint.

    Returns ``(directory, config, activation)`` for each Dense module in
    ``modules.json`` order, ``activation`` being a ``torch.nn`` class name.
    Raises ValueError for a module other than Transformer, Pooling, Dense and
    Normalize, and for an activation outside ``torch.nn``.
    """
    modules_path = model_path / "modules.json"
    if not modules_path.is_file():
        return []
    dense = []
    for module in json.loads(modules_path.read_text()):
        kind = module["type"].rpartition(".")[2]
        if kind in ("Transformer", "Pooling", "Normalize"):
            continue
        if kind != "Dense":
            raise ValueError(f"oMLX does not run sentence-transformers {kind} modules")
        path = model_path / module["path"]
        config = json.loads((path / "config.json").read_text())
        activation = config.get("activation_function", "torch.nn.Tanh")
        package, _, name = activation.rpartition(".")
        if not package.startswith("torch.nn"):
            raise ValueError(f"oMLX does not run the Dense activation {activation}")
        dense.append((path, config, name))
    return dense


class MLXEmbeddingModel:
    """
    Wrapper around mlx-embeddings for generating text embeddings.

    This class provides a unified interface for loading and running
    embedding models using Apple's MLX framework.

    Supports:
    - Native XLMRoBERTa embedding (no mlx-embeddings dependency)
    - Native BERT embedding (no mlx-embeddings dependency)
    - Native Qwen2-decoder embedding (last-token + L2; jina-code, gte-Qwen2)
      — mlx-embeddings has no qwen2 module
    - mlx-vlm for EmbeddingGemma 2 and Jina Embeddings v5 omni (text, image,
      audio, and video inputs)
    - mlx-embeddings fallback for other architectures

    Example:
        >>> model = MLXEmbeddingModel("mlx-community/all-MiniLM-L6-v2-4bit")
        >>> output = model.embed(["Hello, world!", "How are you?"])
        >>> print(len(output.embeddings))  # 2
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        audio_enabled: bool = False,
        audio_max_seconds: Optional[float] = None,
    ):
        """
        Initialize the MLX embedding model.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Allow execution of custom Python shipped inside
                the model repository. Off by default for security (issue #926).
            audio_enabled: Load the audio tower of models that have one, so
                audio items are accepted. Off by default to save memory.
            audio_max_seconds: Longest audio item read before the waveform is
                cut. None keeps the processor default (Gemma 4 audio: 30 s).
        """
        self.model_name = model_name
        self.trust_remote_code = trust_remote_code
        self.audio_enabled = audio_enabled
        self.audio_max_seconds = audio_max_seconds

        self.model = None
        self.processor = None
        self._loaded = False
        self._hidden_size: Optional[int] = None
        self._using_native = False
        self._is_compiled = False
        self._compiled_embed = None
        self._remap_input_ids_to_inputs = False
        self._pooling_mode: Optional[str] = None
        self._pooling_source: str = "not resolved"
        self._dense = nn.Sequential()
        self._media_processor = None
        self._supports_audio = False
        self._video_processor = None

    # (hidden_size, num_hidden_layers) of Qwen3-Embedding-0.6B and -8B.
    _FP16_PROMOTE_SHAPES = {(1024, 28), (4096, 36)}

    def _should_promote_to_fp16(self) -> bool:
        """Match an unquantized Qwen3-Embedding 0.6B or 8B checkpoint.

        bf16 matmuls miss the 1e-3 fp32 conformance gate on these models
        (max |delta| 0.0037 vs 0.0006 in fp16). Other sizes are not validated.
        """
        try:
            with open(Path(self.model_name) / "config.json") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            return False
        if not isinstance(cfg, dict) or cfg.get("model_type") != "qwen3":
            return False
        if cfg.get("quantization") or cfg.get("quantization_config"):
            return False
        name = f"{self.model_name} {cfg.get('_name_or_path') or ''}".lower()
        if "qwen3-embedding" not in name:
            return False
        shape = (cfg.get("hidden_size"), cfg.get("num_hidden_layers"))
        return shape in self._FP16_PROMOTE_SHAPES

    def _promote_bf16_to_fp16(self, module: Any) -> None:
        if not self._should_promote_to_fp16():
            return
        params = module.parameters()
        if not any(v.dtype == mx.bfloat16 for _, v in tree_flatten(params)):
            return
        module.update(
            tree_map(
                lambda a: a.astype(mx.float16) if a.dtype == mx.bfloat16 else a,
                params,
            )
        )
        mx.eval(module.parameters())
        logger.info("Promoted bfloat16 parameters to float16 for %s", self.model_name)

    # Fallbacks for MLX conversions that dropped the sentence-transformers
    # metadata. Reviewed against the concrete checkpoints on the Hub: none of
    # the MLX BGE-M3 / Qwen3-Embedding / Qwen3-VL-Embedding repos ship
    # ``1_Pooling/config.json``, so detection alone never fires for exactly the
    # models this fix is meant to serve.
    _FAMILY_POOLING = (
        ("qwen3-vl-embedding", "lasttoken"),
        ("qwen3-embedding", "lasttoken"),
        ("bge-m3", "cls"),
    )

    def _pooling_config_path(self, model_path: Path) -> Optional[Path]:
        """Locate the Pooling module through ``modules.json``.

        sentence-transformers describes its pipeline there; the Pooling module
        carries its own directory in ``path`` (usually ``1_Pooling``, but not
        always). Hardcoding ``1_Pooling`` misses non-standard exports, and some
        MLX repos keep the ``modules.json`` entry while dropping the directory
        itself -- so the path is also checked for existence.
        """
        modules_path = model_path / "modules.json"
        if modules_path.is_file():
            try:
                with open(modules_path) as fh:
                    modules = json.load(fh)
                for module in modules if isinstance(modules, list) else []:
                    if "Pooling" in str(module.get("type", "")):
                        candidate = model_path / str(module.get("path", ""))
                        cfg = candidate / "config.json"
                        if cfg.is_file():
                            return cfg
            except (OSError, ValueError) as e:
                logger.debug(f"Could not read modules.json for {self.model_name}: {e}")
        # Fall back to the conventional location for exports without modules.json.
        conventional = model_path / "1_Pooling" / "config.json"
        return conventional if conventional.is_file() else None

    @staticmethod
    def _pooling_mode_from_config(cfg: Dict[str, Any]) -> Optional[str]:
        """Read either config dialect.

        Recent sentence-transformers releases write a single
        ``{"pooling_mode": "lasttoken"}`` string; older ones set one boolean per
        mode. Qwen3-VL-Embedding uses the newer form, so a boolean-only parser
        silently ignores a pooling config that is actually present.
        """
        declared = cfg.get("pooling_mode")
        if isinstance(declared, str):
            alias = {
                "cls": "cls",
                "mean": "mean",
                "lasttoken": "lasttoken",
                "last_token": "lasttoken",
            }
            mode = alias.get(declared.strip().lower())
            if mode:
                return mode
        for key, mode in (
            ("pooling_mode_cls_token", "cls"),
            ("pooling_mode_lasttoken", "lasttoken"),
            ("pooling_mode_mean_tokens", "mean"),
        ):
            if cfg.get(key):
                return mode
        return None

    def _resolve_pooling_mode(self) -> Tuple[Optional[str], str]:
        """Resolve the pooling mode and report where it came from.

        Returns ``(mode, source)``. ``source`` is logged at load time so an
        operator can tell a declared mode from an inferred one without reading
        the code -- silent pooling changes are exactly what makes retrieval
        quality drift unnoticed.
        """
        model_path = Path(self.model_name)
        cfg_path = self._pooling_config_path(model_path)
        if cfg_path is not None:
            try:
                with open(cfg_path) as fh:
                    cfg = json.load(fh)
                mode = self._pooling_mode_from_config(cfg)
                if mode:
                    return mode, str(cfg_path.relative_to(model_path))
            except (OSError, ValueError) as e:
                logger.debug(f"Could not read pooling config for {self.model_name}: {e}")

        haystack = str(self.model_name).lower()
        config_path = model_path / "config.json"
        if config_path.is_file():
            try:
                with open(config_path) as fh:
                    haystack += " " + str(json.load(fh).get("_name_or_path", "")).lower()
            except (OSError, ValueError):
                pass
        for needle, mode in self._FAMILY_POOLING:
            if needle in haystack:
                return mode, f"known family ({needle})"
        return None, "not declared"

    def _load_dense(self) -> nn.Sequential:
        layers = []
        for path, config, activation in sentence_transformers_dense_modules(
            Path(self.model_name)
        ):
            if not hasattr(nn, activation):
                raise ValueError(
                    f"The MLX engine does not run the Dense activation {activation}"
                )
            linear = nn.Linear(
                config["in_features"],
                config["out_features"],
                bias=config.get("bias", True),
            )
            weights = mx.load(str(path / "model.safetensors"))
            linear.load_weights(
                [(key.removeprefix("linear."), value) for key, value in weights.items()]
            )
            layers += [linear, getattr(nn, activation)()]
        return nn.Sequential(*layers)

    def _load_native(self) -> bool:
        """
        Try to load using native omlx implementations (xlm_roberta, bert).

        Returns True if native loading succeeded, False otherwise.
        """
        from transformers import AutoTokenizer

        model_path = Path(self.model_name)
        config_path = model_path / "config.json"
        if not config_path.exists():
            logger.debug(f"No config.json at {model_path}, native loading skipped")
            return False

        try:
            with open(config_path) as f:
                config_dict = json.load(f)
        except (json.JSONDecodeError, IOError):
            logger.debug("Failed to read config.json, native loading skipped")
            return False

        architectures = config_dict.get("architectures", [])
        arch = architectures[0] if architectures else ""

        native_arch_modules = {
            "XLMRobertaModel": "xlm_roberta",
            "BertModel": "xlm_roberta",
            "BertForMaskedLM": "xlm_roberta",
            "Qwen2ForCausalLM": "qwen2_embedding",
            "Ministral3Model": "ministral3_embedding",
            "Ministral3BidirectionalModel": "ministral3_embedding",
        }
        module_name = native_arch_modules.get(arch)
        if module_name is None:
            logger.debug(
                f"Architecture '{arch}' not natively supported for embedding, "
                "trying mlx-embeddings"
            )
            return False

        try:
            from importlib import import_module

            native_module = import_module(f"{__package__}.{module_name}")
            Model = native_module.Model
            ModelArgs = native_module.ModelArgs

            known_fields = {f.name for f in ModelArgs.__dataclass_fields__.values()}
            model_config = {
                k: v for k, v in config_dict.items() if k in known_fields
            }
            model_config["architectures"] = architectures

            config = ModelArgs(**model_config)
            model_instance = Model(config)

            weights = {}
            weight_files = list(model_path.glob("*.safetensors"))
            if not weight_files:
                logger.debug(f"No safetensors files found in {model_path}")
                return False

            for wf in weight_files:
                weights.update(mx.load(str(wf)))

            weights = model_instance.sanitize(weights)
            quantization = config_dict.get("quantization")
            if isinstance(quantization, dict):
                nn.quantize(
                    model_instance,
                    group_size=int(quantization.get("group_size", 64)),
                    bits=int(quantization.get("bits", 4)),
                    mode=str(quantization.get("mode", "affine")),
                    class_predicate=lambda p, m: hasattr(m, "to_quantized")
                    and f"{p}.scales" in weights,
                )
            self._validate_native_weights(model_instance, weights)
            model_instance.load_weights(list(weights.items()), strict=False)
            mx.eval(model_instance.parameters())
            # Embedding inference must be deterministic: put the model in eval
            # mode so dropout (p>0 in XLM-RoBERTa/BERT) is disabled. Without this
            # every /v1/embeddings call applies random dropout, producing
            # non-deterministic, corrupted vectors.
            model_instance.train(False)

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_path),
                    use_fast=False,
                    trust_remote_code=self.trust_remote_code,
                )
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_path),
                    trust_remote_code=self.trust_remote_code,
                )

            self.model = model_instance
            self.processor = tokenizer
            self._hidden_size = config.hidden_size
            self._loaded = True
            self._using_native = True
            self._is_compiled = False
            self._compiled_embed = None
            logger.info(
                f"Embedding model loaded natively: {self.model_name} "
                f"(arch={arch}, hidden_size={config.hidden_size})"
            )
            return True

        except Exception as e:
            logger.debug(f"Native loading failed for {self.model_name}: {e}")
            return False

    def _load_mlx_vlm(self) -> bool:
        """Load mlx-vlm-only model types. Errors propagate: no other loader fits."""
        model_path = Path(self.model_name)
        try:
            with open(model_path / "config.json") as fh:
                model_type = json.load(fh).get("model_type")
        except (OSError, ValueError):
            return False
        is_jina_omni = model_type in JINA_OMNI_MODEL_TYPES
        if not is_jina_omni and model_type not in _MLX_VLM_EMBEDDING_CONTEXT:
            return False

        logger.info(f"Loading embedding model via mlx-vlm: {self.model_name}")
        config = load_config(model_path)
        # The audio tower is resident even for text-only requests, so it loads
        # only when the model's embedding_audio_enabled setting asks for it.
        if not self.audio_enabled:
            config["audio_config"] = None
        if is_jina_omni:
            model = JinaOmniModel.from_pretrained(model_path, config)
            model.max_input_length = model.config.max_position_embeddings
            media = JinaOmniInputs(
                model_path, config, model.max_input_length, self.audio_max_seconds
            )
            self._hidden_size = model.config.hidden_size
        else:
            model = load_embedding_model(model_path, config=config)
            apply_mlx_vlm_embedding_gemma2_compat_patch()
            processor = load_processor(model_path, add_detokenizer=False)
            model.max_input_length = _MLX_VLM_EMBEDDING_CONTEXT[model_type]
            media = _ChatTemplateEmbeddingInputs(
                processor, model.max_input_length, self.audio_max_seconds
            )
            self._hidden_size = model.config.text_config.embedding_dim

        self.model = model
        # Text requests use the tokenizer path. The processor's own __call__
        # takes images as its first positional argument.
        self.processor = media.tokenizer
        self._media_processor = media
        self._video_processor = media.video_processor
        self._supports_audio = getattr(model, "audio_tower", None) is not None
        self._using_native = False
        self._detect_input_key_remapping()
        self._is_compiled = self._try_compile()
        self._loaded = True
        logger.info(
            f"Embedding model loaded via mlx-vlm: {self.model_name} "
            f"(model_type={model_type}, dimensions={self._hidden_size}, "
            f"compiled={self._is_compiled})"
        )
        return True

    def load(self) -> None:
        """Load the model and processor/tokenizer."""
        if self._loaded:
            return

        # mlx-vlm embedding models pool inside their forward and return
        # float32 text_embeds, so the declared pooling mode is not applied.
        if self._load_mlx_vlm():
            return

        self._pooling_mode, self._pooling_source = self._resolve_pooling_mode()
        if self._pooling_mode:
            logger.info(
                f"Embedding pooling for {self.model_name}: "
                f"{self._pooling_mode} (source: {self._pooling_source})"
            )
            self._dense = self._load_dense()

        # 1. Try native loading first (xlm_roberta, bert)
        if self._load_native():
            return

        # 2. Fallback to mlx-embeddings
        try:
            patch_qwen3_vl_processor_for_torch_free_image_loading()
            patch_qwen3_vl_position_ids_recompute()
            patch_siglip_single_tower_forward()
            from mlx_embeddings import load

            logger.info(f"Loading embedding model via mlx-embeddings: {self.model_name}")

            self.model, self.processor = load(
                self.model_name,
                tokenizer_config={"trust_remote_code": self.trust_remote_code},
            )
            patch_modernbert_attention(self.model)
            self._promote_bf16_to_fp16(self.model)

            if hasattr(self.model, "config"):
                config = self.model.config
                self._hidden_size = getattr(config, "hidden_size", None)
                if self._hidden_size is None and hasattr(config, "text_config"):
                    self._hidden_size = getattr(config.text_config, "hidden_size", None)
                # SiglipProcessor.__call__ takes images as its first positional
                # argument, so text and images get their own input builder.
                if getattr(config, "model_type", None) == "siglip":
                    self.processor = _SiglipEmbeddingInputs(
                        self.processor, config.text_config.max_position_embeddings
                    )

            self._using_native = False
            self._detect_input_key_remapping()
            self._is_compiled = self._try_compile()
            self._loaded = True
            logger.info(
                f"Embedding model loaded successfully: {self.model_name} "
                f"(hidden_size={self._hidden_size}, compiled={self._is_compiled})"
            )

        except ImportError:
            raise ImportError(
                "mlx-embeddings is required for embedding generation. "
                "Install with: pip install mlx-embeddings"
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"No safetensors weight files found for '{self.model_name}'. "
                f"Embedding models require weights in safetensors format. "
                f"If this is a PyTorch model, use an MLX-converted version "
                f"(e.g., from mlx-community on HuggingFace)."
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def _extract_embeddings_array(self, outputs, attention_mask=None):
        """Extract embedding tensor from model outputs as a 2D (batch, hidden) array."""
        # Honour the checkpoint's own declaration first. Some MLX conversions of
        # sentence-transformers models expose a mean-pooled ``text_embeds`` while
        # the checkpoint was trained for CLS pooling (e.g. BGE-M3), which silently
        # degrades retrieval instead of failing. Mode is resolved once at load().
        #
        # Pooling goes through the existing mask-aware helpers: a bare
        # ``[:, -1]`` is only correct under left padding and an unmasked
        # ``mean(axis=1)`` averages pad tokens in, both of which corrupt vectors
        # in mixed-length batches while single inputs still look fine. The
        # result is L2-normalized like every other path out of this method.
        last_hidden = getattr(outputs, "last_hidden_state", None)
        if self._pooling_mode and last_hidden is not None and last_hidden.ndim == 3:
            if self._pooling_mode == "cls":
                return normalize_embeddings(self._dense(last_hidden[:, 0, :]))
            if self._pooling_mode == "lasttoken":
                return normalize_embeddings(
                    self._dense(last_token_pool(last_hidden, attention_mask))
                )
            if self._pooling_mode == "mean" and attention_mask is not None:
                return normalize_embeddings(
                    self._dense(mean_pooling(last_hidden, attention_mask))
                )

        if hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
            embeddings = outputs.text_embeds
        elif getattr(outputs, "image_embeds", None) is not None:
            embeddings = outputs.image_embeds
        elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        elif (
            hasattr(outputs, "last_hidden_state")
            and outputs.last_hidden_state is not None
        ):
            embeddings = outputs.last_hidden_state
        else:
            raise ValueError(
                "Model output does not contain expected embedding fields "
                "(text_embeds, pooler_output, or last_hidden_state)"
            )

        # Some models (e.g. ModernBERT loaded as MaskedLM) skip pooling and return
        # per-token features with shape (batch, seq_len, hidden). Mean pool so
        # /v1/embeddings always emits one vector per input.
        if embeddings.ndim == 3:
            embeddings = mx.mean(embeddings, axis=1)
        return embeddings

    def _validate_native_weights(
        self, model_instance, weights: Dict[str, Any]
    ) -> None:
        """Reject native checkpoints with missing or shape-incompatible core weights."""
        expected_weights = dict(tree_flatten(model_instance.parameters()))
        expected_weight_names = set(expected_weights.keys())
        provided_weight_names = set(weights.keys())
        missing_weight_names = expected_weight_names - provided_weight_names

        optional_missing_prefixes = ("pooler.",)
        required_missing = sorted(
            name
            for name in missing_weight_names
            if not name.startswith(optional_missing_prefixes)
        )
        if required_missing:
            preview = ", ".join(required_missing[:10])
            suffix = "..." if len(required_missing) > 10 else ""
            raise ValueError(
                "Native embedding checkpoint is missing required weights: "
                f"{preview}{suffix}"
            )

        shape_mismatches = []
        for name in expected_weight_names & provided_weight_names:
            expected_shape = tuple(expected_weights[name].shape)
            provided_shape = tuple(weights[name].shape)
            if expected_shape != provided_shape:
                shape_mismatches.append((name, expected_shape, provided_shape))

        if shape_mismatches:
            preview = ", ".join(
                f"{name}: expected {expected_shape}, got {provided_shape}"
                for name, expected_shape, provided_shape in shape_mismatches[:5]
            )
            suffix = "..." if len(shape_mismatches) > 5 else ""
            raise ValueError(
                "Native embedding checkpoint has incompatible weight shapes: "
                f"{preview}{suffix}"
            )

    def _uses_custom_embedding_inputs(self, processor) -> bool:
        """Return True when processor exposes a custom embedding input API."""
        for attr_name in ("prepare_embedding_inputs", "prepare_model_inputs"):
            try:
                inspect.getattr_static(processor, attr_name)
                return True
            except AttributeError:
                continue
        return False

    def _normalize_embedding_inputs(
        self,
        inputs: Union[str, Dict[str, str], List[str], List[Dict[str, str]]],
    ) -> List[Dict[str, str]]:
        """Normalize embedding inputs into item dicts."""
        if not inputs:
            return []
        if isinstance(inputs, str):
            return [{"text": inputs}]
        if isinstance(inputs, dict):
            return [dict(inputs)]
        first = inputs[0]
        if isinstance(first, str):
            return [{"text": text} for text in inputs]
        return [dict(item) for item in inputs]

    @staticmethod
    def _positive_context_length(value: Any) -> Optional[int]:
        """Return a usable positive context length from config/tokenizer metadata."""
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        if 0 < value < _TOKENIZER_MAX_LENGTH_SENTINEL:
            return value
        return None

    @classmethod
    def _get_config_value(cls, config: Any, key: str) -> Optional[int]:
        if config is None:
            return None
        if isinstance(config, dict):
            return cls._positive_context_length(config.get(key))
        return cls._positive_context_length(getattr(config, key, None))

    @classmethod
    def _context_length_from_config(cls, config: Any) -> Optional[int]:
        """Read context length from model config objects or dictionaries."""
        for key in _CONTEXT_LENGTH_ATTRS:
            value = cls._get_config_value(config, key)
            if value is not None:
                return value

        for nested_key in ("text_config", "language_config"):
            nested = None
            if isinstance(config, dict):
                nested = config.get(nested_key)
            elif config is not None:
                nested = getattr(config, nested_key, None)
            for key in _CONTEXT_LENGTH_ATTRS:
                value = cls._get_config_value(nested, key)
                if value is not None:
                    return value

        return None

    def _resolve_max_length(self, max_length: int | None) -> int:
        """Resolve embedding token length when callers omit an explicit limit."""
        if max_length is not None:
            value = self._positive_context_length(max_length)
            if value is None:
                raise ValueError("max_length must be a positive integer")
            return value

        for config in (
            getattr(self.model, "config", None),
            getattr(self.processor, "config", None),
        ):
            value = self._context_length_from_config(config)
            if value is not None:
                return value

        processor = self.processor
        tokenizers = [
            processor,
            getattr(processor, "tokenizer", None),
            getattr(processor, "_tokenizer", None),
        ]
        for tokenizer in tokenizers:
            for attr_name in ("model_max_length", "max_length"):
                value = self._positive_context_length(
                    getattr(tokenizer, attr_name, None)
                )
                if value is not None:
                    return value

        return _DEFAULT_EMBEDDING_MAX_LENGTH

    def effective_max_length(self, max_length: int | None = None) -> int:
        """Per-input token limit that ``embed(max_length=...)`` truncates at."""
        max_length = self._resolve_max_length(max_length)
        # Absolute position tables read out of range without an error.
        position_limit = getattr(self.model, "max_input_length", None)
        if isinstance(position_limit, int):
            max_length = min(max_length, position_limit)
        return max_length

    def _resolve_vocab_size(self) -> Optional[int]:
        """Resolve model vocabulary size from model config or its tokenizer."""
        from ..utils.tokenizer import resolve_vocab_size

        vs = resolve_vocab_size(self.model)
        if vs is not None:
            return vs

        # Composite/VLM wrappers keep the text tokenizer behind the processor;
        # fall back to its declared size or its length.
        for obj in (
            getattr(self, "processor", None),
            getattr(getattr(self, "processor", None), "tokenizer", None),
            getattr(getattr(self, "processor", None), "_tokenizer", None),
        ):
            if obj is None:
                continue
            vocab_size = getattr(obj, "vocab_size", None)
            if (
                isinstance(vocab_size, int)
                and not isinstance(vocab_size, bool)
                and vocab_size > 0
            ):
                return vocab_size
            try:
                length = len(obj)
            except Exception:
                continue
            if isinstance(length, int) and length > 0:
                return length

        return None

    def _prepare_embedding_inputs(
        self,
        processor,
        inputs: Union[List[str], List[Dict[str, str]]],
        max_length: int,
        padding: bool,
        truncation: bool,
    ):
        """
        Prepare inputs for embedding inference.

        Some embedding processors, such as qwen3_vl in mlx-embeddings, expose
        a higher-level embedding API instead of the tokenizer-style
        ``processor(texts, ...)`` path. Reuse that official extension point
        when available to avoid positional-argument mismatches.
        """
        normalized_inputs = self._normalize_embedding_inputs(inputs)

        if self._uses_custom_embedding_inputs(processor):
            if hasattr(processor, "prepare_embedding_inputs"):
                return processor.prepare_embedding_inputs(
                    normalized_inputs, return_tensors="mlx"
                )
            return processor.prepare_model_inputs(
                normalized_inputs, return_tensors="mlx"
            )

        if any("image" in item for item in normalized_inputs):
            raise ValueError(
                f"Embedding model '{self.model_name}' does not support image inputs"
            )

        from mlx_embeddings.utils import prepare_inputs

        return prepare_inputs(
            processor,
            None,
            [item.get("text", "") for item in normalized_inputs],
            max_length,
            padding,
            truncation,
            None,
        )

    def _eager_forward_with_mask(
        self,
        processor,
        normalized_inputs,
        input_texts,
        max_length: int,
        padding: bool,
        truncation: bool,
    ):
        """Eager forward for tokenizer-style processors, keeping the mask.

        ``mlx_embeddings.generate`` is ``prepare_inputs`` + ``model(**inputs)``
        and returns only the outputs, dropping the mask it just built. When the
        checkpoint declares a mask-aware pooling mode, run those same two steps
        here so the mask survives into pooling; the compiled path already has
        it. Without this, a right-padded batch pools a pad token whenever
        compile is off or has fallen back. Any preparation failure returns to
        ``generate()`` unchanged, so this can only add a mask, never remove a
        working path.
        """
        if self._pooling_mode in _MASK_AWARE_POOLING_MODES:
            inputs = None
            try:
                prepared = self._prepare_embedding_inputs(
                    processor, normalized_inputs, max_length, padding, truncation
                )
                inputs = dict(prepared)
            except Exception as e:
                # Only input preparation is guarded: a forward error must
                # surface as it does on every other path, not silently rerun.
                logger.warning(
                    "masked eager forward unavailable for %s (%s); falling back "
                    "to generate() without a mask",
                    self.model_name,
                    e,
                )
            if inputs is not None:
                outputs = self.model(**self._adapt_model_inputs_for_call(inputs))
                return outputs, inputs.get("attention_mask")

        from mlx_embeddings import generate

        outputs = generate(
            self.model,
            processor,
            input_texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
        )
        return outputs, None

    def _detect_input_key_remapping(self) -> None:
        """Check if the model accepts `inputs` instead of `input_ids` and cache the result."""
        try:
            params = inspect.signature(self.model.__call__).parameters
            self._remap_input_ids_to_inputs = (
                "input_ids" not in params and "inputs" in params
            )
        except (TypeError, ValueError):
            self._remap_input_ids_to_inputs = False

    def _adapt_model_inputs_for_call(
        self, model_inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Rename prepared inputs to match the embedding model call signature."""
        adapted_inputs = dict(model_inputs)
        if self._remap_input_ids_to_inputs and "input_ids" in adapted_inputs:
            adapted_inputs["inputs"] = adapted_inputs.pop("input_ids")
        return adapted_inputs

    def _embed_forward(self, inputs: dict[str, Any]) -> mx.array:
        outputs = self.model(**self._adapt_model_inputs_for_call(inputs))
        return self._extract_embeddings_array(outputs, inputs.get("attention_mask"))

    def _try_compile(self) -> bool:
        """
        Compile a primitive-output embedding forward function.

        Root-cause fix:
        - Compiling model.__call__ directly can return arrays without primitives
          for some embedding/reranker models, causing eval() runtime errors.
        - We compile a narrower function that returns only the final embedding array.
        """
        try:
            self._compiled_embed = mx.compile(self._embed_forward)

            # Real requests arrive with a traced attention_mask (the tokenizer
            # path always emits one). A mask-less probe lets a model whose
            # forward branches on the mask pass here — its internally-built
            # default mask is a tracing constant — and then the first real
            # request trips the traced-mask branch and silently disables
            # compile for the rest of the process (issue #2447). The reranker
            # probe already includes the mask.
            test_inputs = {
                "input_ids": mx.zeros((1, 4), dtype=mx.int32),
                "attention_mask": mx.ones((1, 4), dtype=mx.int32),
            }
            _ = self._compiled_embed(test_inputs)

            logger.info(
                f"mx.compile enabled for {self.model_name} "
                f"(primitive embedding path)"
            )
            return True
        except Exception as e:
            logger.info(f"mx.compile unavailable for {self.model_name}: {e}")
            self._compiled_embed = None
            return False

    def close(self) -> None:
        """Release model, processor, and compiled embedding resources."""
        if not self._loaded and self.model is None and self.processor is None:
            self._compiled_embed = None
            self._is_compiled = False
            return

        logger.info(
            "Releasing embedding model resources: %s "
            "(compiled=%s, native=%s)",
            self.model_name,
            self._is_compiled,
            self._using_native,
        )

        self._compiled_embed = None
        self._is_compiled = False

        self.model = None
        self.processor = None
        self._media_processor = None
        self._supports_audio = False
        self._hidden_size = None
        self._dense = nn.Sequential()
        self._loaded = False
        self._using_native = False
        self._remap_input_ids_to_inputs = False

        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        gc.collect()

    def embed(
        self,
        inputs: Union[str, List[str], List[Dict[str, str]]],
        max_length: int | None = None,
        padding: bool = True,
        truncation: bool = True,
    ) -> EmbeddingOutput:
        """
        Generate embeddings for input texts.

        Args:
            texts: List of input texts
            max_length: Maximum token length for each text. If omitted, use
                model/tokenizer metadata when available.
            padding: Whether to pad shorter sequences
            truncation: Whether to truncate longer sequences

        Returns:
            EmbeddingOutput with embeddings and token count
        """
        if not self._loaded:
            self.load()

        max_length = self.effective_max_length(max_length)
        normalized_inputs = self._normalize_embedding_inputs(inputs)
        media_rows = [
            row for row, item in enumerate(normalized_inputs) if item.keys() - {"text"}
        ]
        if (
            isinstance(self._media_processor, JinaOmniInputs)
            and media_rows
            and len(normalized_inputs) > 1
        ):
            return self._embed_media_separately(
                normalized_inputs, media_rows, max_length, padding, truncation
            )
        for item in normalized_inputs:
            image_ref = item.get("image")
            if isinstance(image_ref, str):
                item["image"] = validate_image_data_uri(
                    image_ref,
                    field="items[].image",
                )
            audio_ref = item.get("audio")
            if isinstance(audio_ref, str):
                item["audio"] = _decode_input_audio_data(
                    audio_ref,
                    field="items[].audio",
                )
            video_ref = item.get("video")
            if isinstance(video_ref, str):
                if self._video_processor is None:
                    raise ValueError(
                        f"Embedding model '{self.model_name}' does not support "
                        "video inputs"
                    )
                item["video"] = _decode_video_frames(
                    video_ref,
                    self._video_processor.max_frames,
                    field="items[].video",
                    fps=self._video_processor.fps,
                )
        input_texts = [item["text"] for item in normalized_inputs if "text" in item]
        has_image_inputs = any("image" in item for item in normalized_inputs)
        has_audio_inputs = any("audio" in item for item in normalized_inputs)
        has_video_inputs = any("video" in item for item in normalized_inputs)
        if has_audio_inputs and not self._supports_audio:
            hint = (
                " (enable embedding_audio_enabled in its model settings)"
                if self._media_processor is not None and not self.audio_enabled
                else ""
            )
            raise ValueError(
                f"Embedding model '{self.model_name}' does not support audio "
                f"inputs{hint}"
            )

        processor = self.processor
        has_media = has_image_inputs or has_audio_inputs or has_video_inputs
        if has_media and self._media_processor is not None:
            processor = self._media_processor
        uses_custom_embedding_inputs = self._uses_custom_embedding_inputs(processor)
        # Unwrap only mlx-embeddings' TokenizerWrapper. transformers tokenizers
        # also have a Rust _tokenizer whose encode() applies tokenizer.json
        # padding and truncation instead of this request's settings.
        if (
            type(processor).__name__ == "TokenizerWrapper"
            and hasattr(processor, "_tokenizer")
            and not uses_custom_embedding_inputs
        ):
            processor = processor._tokenizer

        if has_image_inputs and (self._using_native or not uses_custom_embedding_inputs):
            raise ValueError(
                f"Embedding model '{self.model_name}' does not support image inputs"
            )

        batches = [list(range(len(normalized_inputs)))]
        if isinstance(processor, _SiglipEmbeddingInputs):
            batches = processor.split_by_modality(normalized_inputs)
        elif (
            not uses_custom_embedding_inputs
            and 1 < len(input_texts) == len(normalized_inputs)
            and len(input_texts) * max_length > ENCODER_BATCH_TOKEN_BUDGET
        ):
            lengths = self._text_token_lengths(
                processor, input_texts, max_length, truncation
            )
            batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        positions: list[int] = []
        rows: list[list[float]] = []
        total_tokens: int | None = 0
        for batch in batches:
            batch_rows, batch_tokens = self._embed_batch(
                processor,
                [normalized_inputs[i] for i in batch],
                max_length,
                padding,
                truncation,
                uses_custom_embedding_inputs,
            )
            positions.extend(batch)
            rows.extend(batch_rows)
            if total_tokens is not None and batch_tokens is not None:
                total_tokens += batch_tokens
            else:
                total_tokens = None
        embeddings = [
            row for _, row in sorted(zip(positions, rows), key=lambda pair: pair[0])
        ]
        if total_tokens is None:
            total_tokens = self._count_tokens(normalized_inputs, max_length, truncation)
        dimensions = len(embeddings[0]) if embeddings else 0

        return EmbeddingOutput(
            embeddings=embeddings,
            total_tokens=total_tokens,
            dimensions=dimensions,
        )

    def _embed_media_separately(
        self,
        items: list[dict[str, Any]],
        media_rows: list[int],
        max_length: int,
        padding: bool,
        truncation: bool,
    ) -> EmbeddingOutput:
        groups = [[row] for row in media_rows]
        text_rows = [row for row in range(len(items)) if row not in media_rows]
        if text_rows:
            groups.append(text_rows)
        outputs = [
            self.embed([items[row] for row in rows], max_length, padding, truncation)
            for rows in groups
        ]
        vectors = {
            row: vector
            for rows, output in zip(groups, outputs)
            for row, vector in zip(rows, output.embeddings)
        }
        return EmbeddingOutput(
            embeddings=[vectors[row] for row in range(len(items))],
            total_tokens=sum(output.total_tokens for output in outputs),
            dimensions=outputs[0].dimensions,
        )

    def _text_token_lengths(
        self, processor, texts: list[str], max_length: int, truncation: bool
    ) -> list[int]:
        """Return the token count of each text as the batch tokenizer sees it."""
        if callable(processor):
            encoded = processor(
                texts, padding=False, truncation=truncation, max_length=max_length
            )
            return [len(ids) for ids in encoded["input_ids"]]
        lengths = [
            len(processor.encode(text, add_special_tokens=True).ids) for text in texts
        ]
        return [min(n, max_length) for n in lengths] if truncation else lengths

    def _embed_batch(
        self,
        processor,
        normalized_inputs: list[dict[str, str]],
        max_length: int,
        padding: bool,
        truncation: bool,
        uses_custom_embedding_inputs: bool,
    ) -> tuple[list[list[float]], int | None]:
        """Run one padded batch and return its embeddings and token count."""
        embeddings_array = None
        total_tokens: int | None = None
        input_texts = [item["text"] for item in normalized_inputs if "text" in item]

        if self._using_native:
            if hasattr(processor, "__call__"):
                encoded = processor(
                    input_texts,
                    padding=padding,
                    truncation=truncation,
                    max_length=max_length,
                    return_tensors="np",
                )
                input_ids = mx.array(encoded["input_ids"])
                attention_mask = mx.array(encoded["attention_mask"])
            else:
                encoded_ids = []
                masks = []
                for text in input_texts:
                    enc = processor.encode(text, add_special_tokens=True)
                    ids = list(enc.ids)
                    if truncation:
                        ids = ids[:max_length]
                    encoded_ids.append(ids)
                max_len = max(len(ids) for ids in encoded_ids)
                padded = []
                for ids in encoded_ids:
                    pad_len = max_len - len(ids)
                    padded.append(ids + [0] * pad_len)
                    masks.append([1] * len(ids) + [0] * pad_len)
                input_ids = mx.array(padded)
                attention_mask = mx.array(masks)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings_array = self._extract_embeddings_array(
                outputs, attention_mask
            )
            total_tokens = self._count_prepared_tokens(
                {"attention_mask": attention_mask, "input_ids": input_ids}
            )
        else:
            # Media batches stay eager: the media merge calls .item(), and a
            # compile failure here would disable compile for text requests too.
            if (
                self._is_compiled
                and self._compiled_embed is not None
                and processor is not self._media_processor
            ):
                try:
                    inputs = self._prepare_embedding_inputs(
                        processor,
                        normalized_inputs,
                        max_length,
                        padding,
                        truncation,
                    )
                    if not isinstance(inputs, dict):
                        inputs = dict(inputs)
                    total_tokens = self._count_prepared_tokens(inputs)
                    forward = (
                        self._compiled_embed
                        if uses_compiled_forward(inputs["input_ids"])
                        else self._embed_forward
                    )
                    embeddings_array = forward(inputs)
                except Exception as e:
                    logger.warning(
                        f"compiled embedding path failed for {self.model_name}: {e}; "
                        "disabling compile and falling back to eager generate()"
                    )
                    self._is_compiled = False
                    self._compiled_embed = None
                    total_tokens = None

            if embeddings_array is None:
                # Both eager paths must carry the prepared mask the compiled
                # path passes: pooling is only correct with it.
                eager_mask = None
                if uses_custom_embedding_inputs:
                    inputs = self._prepare_embedding_inputs(
                        processor,
                        normalized_inputs,
                        max_length,
                        padding,
                        truncation,
                    )
                    if not isinstance(inputs, dict):
                        inputs = dict(inputs)
                    outputs = self.model(**self._adapt_model_inputs_for_call(inputs))
                    total_tokens = self._count_prepared_tokens(inputs)
                    eager_mask = inputs.get("attention_mask")
                else:
                    outputs, eager_mask = self._eager_forward_with_mask(
                        processor,
                        normalized_inputs,
                        input_texts,
                        max_length,
                        padding,
                        truncation,
                    )
                embeddings_array = self._extract_embeddings_array(outputs, eager_mask)

        mx.eval(embeddings_array)
        return embeddings_array.tolist(), total_tokens

    def embed_token_ids(
        self,
        ids_batch: List[List[int]],
        max_length: int | None = None,
    ) -> TokenEmbeddingOutput:
        """Per-token vectors for EXACT token ids (late interaction / MaxSim).

        Unlike :meth:`embed`, the caller owns the token window: the ids are used
        verbatim, so the returned rows line up one-to-one with the text window
        the pooled ``sentence_embedding`` was computed over (head truncation and
        any appended special token are the caller's). This is the tensor the
        pinned ONNX export exposes as ``token_embeddings`` — the final hidden
        state, before pooling and before L2 normalization — so a caller that
        needs the ColBERT/MaxSim convention normalizes the rows itself.

        The batch is split on ``ENCODER_BATCH_TOKEN_BUDGET`` like the pooled
        path, right-padded to the longest sequence in each sub-batch, and each
        row is sliced back to its own length with the attention mask, so
        padding never reaches a returned vector (a causal model's real tokens
        all precede the pads). Non-finite rows are reported through
        ``non_finite_items`` instead of being returned as vectors.
        ``mx.compile`` is deliberately not used here: a compiled primitive
        returns the pooled array only.

        Args:
            ids_batch: one list of token ids per input sequence.
            max_length: Maximum token length for each sequence. A longer
                sequence is rejected, never truncated. The effective limit is
                the smaller of this value and the model's own context bound.

        Returns:
            TokenEmbeddingOutput with ragged per-token vectors.
        """
        if not self._loaded:
            self.load()

        sequences = [list(ids) for ids in ids_batch]
        if not sequences or any(not ids for ids in sequences):
            raise ValueError(
                "token-id embeddings require at least one non-empty sequence"
            )

        resolved_max_length = self._resolve_max_length(max_length)
        # An explicit max_length must never lift the model's own position
        # bound: absolute position tables read out of range without an error
        # and silently return zero rows, so clamp to the declared context.
        model_bound = self._resolve_max_length(None)
        position_limit = getattr(self.model, "max_input_length", None)
        if isinstance(position_limit, int) and not isinstance(position_limit, bool):
            model_bound = min(model_bound, position_limit)
        resolved_max_length = min(resolved_max_length, model_bound)
        vocab_size = self._resolve_vocab_size()

        lengths: List[int] = []
        for ids in sequences:
            if len(ids) > resolved_max_length:
                raise ValueError(
                    f"Input sequence of length {len(ids)} exceeds maximum "
                    f"context length of {resolved_max_length}"
                )
            lengths.append(len(ids))
            for token_id in ids:
                if token_id < 0:
                    raise ValueError(
                        f"token ids must be non-negative integers; got {token_id}"
                    )
                if token_id >= 2**31:
                    raise ValueError(
                        f"token id {token_id} exceeds 32-bit integer range"
                    )
                if vocab_size is not None and token_id >= vocab_size:
                    raise ValueError(
                        f"token id {token_id} exceeds model vocabulary size of {vocab_size}"
                    )

        # A forward's memory grows with padded tokens (batch x longest), so split
        # on the encoder token budget like the pooled path instead of padding
        # everything into one batch. Groups are by length; results are placed
        # back by original index so caller order is preserved.
        batches = [list(range(len(sequences)))]
        if len(sequences) * max(lengths) > ENCODER_BATCH_TOKEN_BUDGET:
            batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        token_embeddings: List[Optional[List[List[float]]]] = [None] * len(sequences)
        non_finite_items: List[int] = []
        total_tokens = 0
        dimensions = 0
        for batch in batches:
            batch_ids = [sequences[i] for i in batch]
            width = max(len(ids) for ids in batch_ids)
            # The pad id is irrelevant: real tokens precede the pads, so a causal
            # forward pass never lets a pad influence their hidden state, and pad
            # positions are dropped before returning.
            padded = [ids + [0] * (width - len(ids)) for ids in batch_ids]
            masks = [[1] * len(ids) + [0] * (width - len(ids)) for ids in batch_ids]
            attention_mask = mx.array(masks, dtype=mx.int32)
            inputs = self._adapt_model_inputs_for_call(
                {
                    "input_ids": mx.array(padded, dtype=mx.int32),
                    "attention_mask": attention_mask,
                }
            )

            outputs = self.model(**inputs)
            last_hidden = getattr(outputs, "last_hidden_state", None)
            if last_hidden is None or last_hidden.ndim != 3:
                raise ValueError(
                    "Model output does not expose per-token features "
                    "(last_hidden_state with shape (batch, seq_len, hidden)); "
                    f"got {type(last_hidden).__name__}"
                )

            last_hidden = last_hidden.astype(mx.float32)
            mx.eval(last_hidden)
            dimensions = int(last_hidden.shape[-1])

            # Row-level finiteness on the device, over the real token prefix
            # only: padding is dropped before returning and a fully-masked row
            # may legitimately be non-finite.
            finite = mx.all(mx.isfinite(last_hidden), axis=-1)
            real_tokens = mx.logical_or(finite, mx.equal(attention_mask, 0))
            bad_rows = mx.any(mx.logical_not(real_tokens), axis=-1).tolist()
            non_finite_items.extend(
                batch[row] for row, is_bad in enumerate(bad_rows) if is_bad
            )

            for row, original in enumerate(batch):
                token_embeddings[original] = last_hidden[
                    row, : lengths[original], :
                ].tolist()
            total_tokens += sum(lengths[i] for i in batch)

        if non_finite_items:
            # Failure path: return no vectors and let the caller reject the
            # request with the offending request-level indices.
            return TokenEmbeddingOutput(
                token_embeddings=[],
                total_tokens=total_tokens,
                dimensions=dimensions,
                non_finite_items=sorted(non_finite_items),
            )

        return TokenEmbeddingOutput(
            token_embeddings=[
                vectors for vectors in token_embeddings if vectors is not None
            ],
            total_tokens=total_tokens,
            dimensions=dimensions,
        )

    def _count_tokens(
        self,
        inputs: Union[List[str], List[Dict[str, str]]],
        max_length: int,
        truncation: bool,
    ) -> int:
        """Count the input text tokens the model ran on."""
        total = 0
        processor = self.processor

        for item in self._normalize_embedding_inputs(inputs):
            text = item.get("text")
            if not text:
                continue
            if hasattr(processor, "encode"):
                tokens = processor.encode(text, add_special_tokens=True)
                if isinstance(tokens, list):
                    count = len(tokens)
                elif hasattr(tokens, "shape"):
                    count = tokens.shape[-1] if tokens.ndim > 0 else 1
                elif hasattr(tokens, "ids"):
                    count = len(tokens.ids)
                else:
                    count = len(tokens)
            elif hasattr(processor, "tokenizer"):
                tokens = processor.tokenizer.encode(text, add_special_tokens=True)
                count = len(tokens) if isinstance(tokens, list) else len(list(tokens))
            elif hasattr(processor, "_tokenizer"):
                tokens = processor._tokenizer.encode(text, add_special_tokens=True)
                count = len(tokens) if isinstance(tokens, list) else len(list(tokens))
            else:
                count = len(text.split()) + 2
            total += min(count, max_length) if truncation else count

        return total

    def _count_prepared_tokens(self, prepared_inputs: Dict[str, Any]) -> int:
        """Count tokens from prepared model inputs, including multimodal tokens."""
        attention_mask = prepared_inputs.get("attention_mask")
        if attention_mask is not None:
            try:
                return int(mx.sum(attention_mask).item())
            except (TypeError, ValueError):
                pass
            if isinstance(attention_mask, list):
                return int(sum(sum(row) if isinstance(row, list) else row for row in attention_mask))
            if hasattr(attention_mask, "tolist"):
                values = attention_mask.tolist()
                if values and isinstance(values[0], list):
                    return int(sum(sum(row) for row in values))
                return int(sum(values))

        input_ids = prepared_inputs.get("input_ids")
        if input_ids is None:
            return 0
        if hasattr(input_ids, "shape"):
            if len(input_ids.shape) == 0:
                return 1
            if len(input_ids.shape) == 1:
                return int(input_ids.shape[0])
            return int(input_ids.shape[0] * input_ids.shape[1])
        if isinstance(input_ids, list):
            if input_ids and isinstance(input_ids[0], list):
                return int(sum(len(row) for row in input_ids))
            return int(len(input_ids))
        return 0

    @property
    def hidden_size(self) -> Optional[int]:
        """Get the embedding dimension."""
        return self._hidden_size

    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        if not self._loaded:
            return {"loaded": False, "model_name": self.model_name}

        info = {
            "loaded": True,
            "model_name": self.model_name,
            "hidden_size": self._hidden_size,
            "native_implementation": self._using_native,
            "compiled": self._is_compiled,
        }

        if hasattr(self.model, "config"):
            config = self.model.config
            info.update(
                {
                    "model_type": getattr(config, "model_type", None),
                    "vocab_size": getattr(config, "vocab_size", None),
                    "max_position_embeddings": getattr(
                        config, "max_position_embeddings", None
                    ),
                }
            )

        return info

    def __repr__(self) -> str:
        status = "loaded" if self._loaded else "not loaded"
        impl = "native" if self._using_native else "mlx-embeddings"
        return (
            f"<MLXEmbeddingModel model={self.model_name} "
            f"status={status} impl={impl}>"
        )
