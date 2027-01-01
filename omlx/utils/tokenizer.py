# SPDX-License-Identifier: Apache-2.0
"""
Tokenizer utilities for oMLX.

This module provides shared tokenizer configuration and fixes that are used
across multiple modules in the codebase.
"""

import copy
import json
import logging
import weakref
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Prototype streaming detokenizers per tokenizer object, keyed by how they
# were built. mlx-lm's SPM/BPE detokenizers convert the entire vocabulary in
# __init__ (~90 ms for a 250k-token vocab), which is a per-request cost when
# the tokenizer has no reusable detokenizer of its own (mlx-vlm and raw HF
# tokenizers). Requests copy the prototype instead, the way mlx-lm's
# TokenizerWrapper.detokenizer does: the copy shares only the vocabulary
# tables, which are never mutated, and reset() gives it fresh streaming state.
_DETOKENIZER_PROTOTYPES: "weakref.WeakKeyDictionary[Any, dict[str, Any]]" = (
    weakref.WeakKeyDictionary()
)


def _fresh_detokenizer(tokenizer: Any, key: str, build: Callable[[], Any]) -> Any:
    """Return a fresh streaming detokenizer, building its prototype once."""
    try:
        prototypes = _DETOKENIZER_PROTOTYPES.setdefault(tokenizer, {})
    except TypeError:
        # Not weak-referenceable or not hashable: build per request as before.
        prototypes = None
    prototype = prototypes.get(key) if prototypes is not None else None
    if prototype is None:
        prototype = build()
        if prototypes is not None:
            prototypes[key] = prototype
    detokenizer = copy.copy(prototype)
    detokenizer.reset()
    return detokenizer


def unwrap_tokenizer(tokenizer):
    """Unwrap mlx-lm TokenizerWrapper to a HuggingFace PreTrainedTokenizer.

    xgrammar accepts HuggingFace ``PreTrainedTokenizer`` /
    ``PreTrainedTokenizerFast`` but NOT the raw ``tokenizers.Tokenizer``
    nor the mlx-lm ``TokenizerWrapper``.  This helper peels exactly one
    layer of mlx-lm wrapping while keeping the HuggingFace object intact.
    """
    try:
        from transformers import PreTrainedTokenizerBase

        if isinstance(tokenizer, PreTrainedTokenizerBase):
            return tokenizer
    except ImportError:
        pass
    if hasattr(tokenizer, "_tokenizer"):
        inner = tokenizer._tokenizer
        try:
            from transformers import PreTrainedTokenizerBase

            if isinstance(inner, PreTrainedTokenizerBase):
                return inner
        except ImportError:
            pass
        return inner
    return tokenizer


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def resolve_vocab_size(model: Any) -> int | None:
    """Extract vocab_size from a model's config/args, handling nested configs.

    For a composite (VLM) config the nested ``text_config.vocab_size`` wins
    over the top-level ``vocab_size``: the language model's embedding and
    ``lm_head`` are sized from the text config, while the top-level field
    is often a dataclass placeholder that the checkpoint's ``config.json``
    never sets (mlx-vlm's Qwen3-VL ``ModelConfig`` defaults it to 32000
    against a 151936-token text vocabulary). Sizing the grammar bitmask
    from that placeholder misaligns the mask with the logits, and every
    sampled token is rejected until ``max_tokens`` (#3550). Falls back to
    ``model.config.vocab_size`` / ``model.args.vocab_size`` for plain LLMs.

    Args:
        model: An MLX model object (LLM, VLM, or any object with config/args).

    Returns:
        The vocabulary size, or None if it cannot be determined.
    """
    if model is None:
        return None
    for attr in ("config", "args"):
        config = getattr(model, attr, None)
        if config is None:
            continue
        text_cfg = getattr(config, "text_config", None)
        if isinstance(text_cfg, dict):
            nested = _positive_int(text_cfg.get("vocab_size"))
        elif text_cfg is not None:
            nested = _positive_int(getattr(text_cfg, "vocab_size", None))
        else:
            nested = None
        if nested is not None:
            return nested
        vs = _positive_int(getattr(config, "vocab_size", None))
        if vs is not None:
            return vs
    return None


def is_harmony_model(model_name: str, config: dict[str, Any] | None = None) -> bool:
    """
    Check if the model uses Harmony format.

    Harmony format is used by gpt-oss models with special tokens like
    <|start|>, <|channel|>, <|message|>, <|end|>, <|return|>, <|call|>.

    Detection priority:
    1. model_type == "gpt_oss" in config.json
    2. Fallback: model_name contains "gpt-oss" or "gptoss" (case-insensitive)

    Args:
        model_name: The model name or path.
        config: Optional model config dict (from config.json).

    Returns:
        True if the model uses Harmony format.
    """
    # Primary detection: config.model_type
    if config is not None:
        model_type = config.get("model_type", "")
        if model_type == "gpt_oss":
            logger.debug(f"Harmony model detected via config.model_type: {model_name}")
            return True

    # Fallback detection: model name pattern
    if model_name:
        name_lower = model_name.lower()
        if "gpt-oss" in name_lower or "gptoss" in name_lower:
            logger.debug(f"Harmony model detected via model name pattern: {model_name}")
            return True

    return False


def is_mimo_tool_template(template: Any) -> bool:
    """Whether the template writes qwen3_coder calls with no newline (MiMo, #4933)."""
    return isinstance(template, str) and "<tool_call><function=" in template


def is_gemma4_model(model_name: str, config: dict[str, Any] | None = None) -> bool:
    """
    Check if the model is a Gemma 4 model.

    Detection priority:
    1. Gemma 4 model_type in config.json
    2. Fallback: model_name contains "gemma-4" or "gemma4" (case-insensitive)
    """
    if config is not None:
        model_type = config.get("model_type", "")
        # diffusion_gemma shares Gemma 4's wire protocol (channel markers,
        # call:name{...} tool calls), so it uses the same parser/extractor.
        if model_type in {"gemma4", "gemma4_unified", "diffusion_gemma"}:
            logger.debug(f"Gemma 4 model detected via config.model_type: {model_name}")
            return True

    if model_name:
        name_lower = model_name.lower()
        if "gemma-4" in name_lower or "gemma4" in name_lower:
            logger.debug(f"Gemma 4 model detected via model name pattern: {model_name}")
            return True

    return False


def is_translate_gemma_model(model_name: str) -> bool:
    """
    Check if the model is a translate-gemma model.

    translate-gemma models require a special content format:
    - content must be an array with exactly one item
    - that item must be a mapping with type, source_lang_code, target_lang_code, text

    Args:
        model_name: The model name or path.

    Returns:
        True if the model is a translate-gemma model.
    """
    import re
    model_lower = model_name.lower()
    # Match translate-gemma, translate_gemma, translategemma, etc.
    return bool(re.search(r'translate[-_]?gemma', model_lower))


def is_qwen3_model(model_name: str) -> bool:
    """
    Check if the model is a Qwen3 model.

    Args:
        model_name: The model name or path.

    Returns:
        True if the model is a Qwen3 model.
    """
    model_lower = model_name.lower()
    return "qwen3" in model_lower or "Qwen3" in model_lower


def is_mistral_model(model_name: str) -> bool:
    """
    Check if the model is a Mistral model that needs fix_mistral_regex.

    Mistral-Small and some other Mistral models have a known tokenizer
    regex issue that requires the fix_mistral_regex=True flag.

    Also includes Qwen3.5-Claude models which use Mistral-based tokenizers.

    Args:
        model_name: The model name or path.

    Returns:
        True if the model needs the mistral regex fix.
    """
    model_lower = model_name.lower()
    # Check for Mistral-Small variants and other affected Mistral models
    # Also includes Qwen3.5-Claude models which use Mistral tokenizers
    return (
        "mistral-small" in model_lower or
        "mistral" in model_lower or
        "qwen3.5" in model_lower and "claude" in model_lower
    )


def _read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("Failed to read %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _find_tokenizer_json(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> Path | None:
    candidates: list[str | Path] = []
    if model_path:
        candidates.append(model_path)

    tokenizer_path = getattr(tokenizer, "name_or_path", None)
    if tokenizer_path:
        candidates.append(tokenizer_path)

    for candidate in candidates:
        candidate_path = Path(candidate).expanduser()
        tokenizer_file = candidate_path / "tokenizer.json"
        if tokenizer_file.exists():
            return tokenizer_file

        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(str(candidate), "tokenizer.json")
        except Exception:
            cached = None

        if cached and isinstance(cached, str):
            cached_path = Path(cached)
            if cached_path.exists():
                return cached_path

    return None


@lru_cache(maxsize=128)
def _is_misconverted_unlimited_ocr_tokenizer(tokenizer_file: str) -> bool:
    """Detect Unlimited-OCR exports re-saved through LlamaTokenizer.

    Some converted checkpoints retain Unlimited-OCR's byte-level BPE
    vocabulary but replace its pre-tokenizer and decoder with Llama's
    Metaspace/SentencePiece pipeline.  The resulting tokenizer emits literal
    GPT-2 byte glyphs (``Ġ``, ``Ċ``) and mojibake for UTF-8 text.
    """
    tokenizer_path = Path(tokenizer_file)
    config = _read_json_file(tokenizer_path.parent / "config.json")
    if config is None:
        return False
    model_type = str(config.get("model_type") or "").lower().replace("_", "-")
    if model_type != "unlimited-ocr":
        return False

    tokenizer_content = _read_json_file(tokenizer_path)
    if tokenizer_content is None:
        return False

    pre_tokenizer = tokenizer_content.get("pre_tokenizer")
    decoder = tokenizer_content.get("decoder")
    model = tokenizer_content.get("model")
    vocab = model.get("vocab") if isinstance(model, dict) else None
    decoder_steps = decoder.get("decoders") if isinstance(decoder, dict) else None
    replace_step = decoder_steps[0] if isinstance(decoder_steps, list) else None
    return (
        isinstance(pre_tokenizer, dict)
        and pre_tokenizer.get("type") == "Metaspace"
        and pre_tokenizer.get("replacement") == "▁"
        and pre_tokenizer.get("split") is False
        and isinstance(decoder, dict)
        and decoder.get("type") == "Sequence"
        and isinstance(decoder_steps, list)
        and len(decoder_steps) >= 3
        and isinstance(replace_step, dict)
        and isinstance(decoder_steps[1], dict)
        and isinstance(decoder_steps[2], dict)
        and replace_step.get("type") == "Replace"
        and replace_step.get("pattern") == {"String": "▁"}
        and replace_step.get("content") == " "
        and decoder_steps[1].get("type") == "ByteFallback"
        and decoder_steps[2].get("type") == "Fuse"
        and isinstance(model, dict)
        and model.get("type") == "BPE"
        and model.get("fuse_unk") is True
        and model.get("byte_fallback") is True
        and isinstance(vocab, dict)
        and "Ġ" in vocab
        and "Ċ" in vocab
    )


def _tokenizer_backend(tokenizer: Any) -> Any | None:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return backend

    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is None:
        return None
    return getattr(inner, "backend_tokenizer", inner)


def repair_misconverted_unlimited_ocr_tokenizer(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> bool:
    """Restore Unlimited-OCR's byte-level tokenizer pipeline in memory.

    Returns ``True`` only when the known misconverted checkpoint signature was
    detected and repaired.  Canonical Unlimited-OCR checkpoints and unrelated
    tokenizer families are left untouched.
    """
    tokenizer_file = _find_tokenizer_json(tokenizer, model_path)
    if tokenizer_file is None or not _is_misconverted_unlimited_ocr_tokenizer(
        str(tokenizer_file)
    ):
        return False

    backend = _tokenizer_backend(tokenizer)
    if backend is None:
        raise RuntimeError(
            "Cannot repair the misconverted Unlimited-OCR tokenizer: "
            "no tokenizers backend is available."
        )

    from tokenizers import Regex, decoders, normalizers, pre_tokenizers

    # Match baidu/Unlimited-OCR's canonical tokenizer.json exactly.  The
    # converted model keeps the original vocab and merges; only these runtime
    # pipeline components and BPE flags were rewritten by LlamaTokenizer.
    backend.model.fuse_unk = False
    backend.model.byte_fallback = False
    backend.normalizer = normalizers.Sequence([])
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(r"\p{N}{1,3}"), behavior="isolated", invert=False
            ),
            pre_tokenizers.Split(
                Regex(r"[一-龥぀-ゟ゠-ヿ]+"),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.Split(
                Regex(
                    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"
                    r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
                    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+"
                    r"|\s+(?!\S)|\s+"
                ),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    return True


@lru_cache(maxsize=128)
def _detokenizer_factory_from_tokenizer_json(
    tokenizer_file: str,
) -> Callable[[Any], Any] | None:
    tokenizer_content = _read_json_file(Path(tokenizer_file))
    if not tokenizer_content or "decoder" not in tokenizer_content:
        return None

    try:
        from mlx_lm.tokenizer_utils import (
            BPEStreamingDetokenizer,
            SPMStreamingDetokenizer,
            _is_bpe_decoder,
            _is_spm_decoder,
            _is_spm_decoder_no_space,
        )
    except ImportError:
        return None

    decoder = tokenizer_content["decoder"]
    if _is_spm_decoder(decoder):
        return SPMStreamingDetokenizer
    if _is_spm_decoder_no_space(decoder):
        return partial(SPMStreamingDetokenizer, trim_space=False)
    if _is_bpe_decoder(decoder):
        return BPEStreamingDetokenizer
    return None


def _is_unsafe_mlx_vlm_bpe_detokenizer(detokenizer: Any) -> bool:
    detokenizer_type = type(detokenizer)
    return (
        detokenizer_type.__module__ == "mlx_vlm.tokenizer_utils"
        and detokenizer_type.__name__ == "BPEStreamingDetokenizer"
    )


def _create_decoder_aware_detokenizer(
    tokenizer: Any,
    tokenizer_file: Path | None,
) -> Any | None:
    if tokenizer_file is None:
        return None

    factory = _detokenizer_factory_from_tokenizer_json(str(tokenizer_file))
    if factory is None:
        return None

    try:
        return _fresh_detokenizer(
            tokenizer, f"decoder:{tokenizer_file}", lambda: factory(tokenizer)
        )
    except Exception as exc:
        logger.debug(
            "Failed to create decoder-aware detokenizer from %s: %s",
            tokenizer_file,
            exc,
        )
        return None


class _CompatNaiveStreamingDetokenizer:
    """Naive fallback for raw tokenizers that lack mlx-lm's probe APIs."""

    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer
        self._tokenizer.decode([0])
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self.tokens = []
        self._text = ""
        self._current_tokens = []
        self._current_text = ""

    def add_token(self, token: int) -> None:
        self._current_tokens.append(token)
        self.tokens.append(token)

    def finalize(self) -> None:
        self._text += self._tokenizer.decode(self._current_tokens)
        self._current_tokens = []
        self._current_text = ""

    @property
    def text(self) -> str:
        if self._current_tokens:
            self._current_text = self._tokenizer.decode(self._current_tokens)
            if self._current_text.endswith("\ufffd") or (
                bool(getattr(self._tokenizer, "clean_up_tokenization_spaces", False))
                and len(self._current_text) > 0
                and self._current_text[-1] == " "
            ):
                self._current_text = self._current_text[:-1]
        if self._current_text and self._current_text[-1] == "\n":
            self._text += self._current_text
            self._current_tokens.clear()
            self._current_text = ""
        return self._text + self._current_text

    @property
    def last_segment(self) -> str:
        text = self.text
        segment = text[self.offset :]
        self.offset = len(text)
        return segment


def create_streaming_detokenizer(
    tokenizer: Any,
    model_path: str | Path | None = None,
) -> Any | None:
    """Create a fresh streaming detokenizer for one request.

    mlx-lm's TokenizerWrapper exposes the correct per-model detokenizer, but
    raw VLM/DFlash tokenizers may not.  In that case, mirror mlx-lm's
    tokenizer.json decoder detection before falling back to the naive decoder.
    """
    tokenizer_file = _find_tokenizer_json(tokenizer, model_path)
    if tokenizer_file is not None and _is_misconverted_unlimited_ocr_tokenizer(
        str(tokenizer_file)
    ):
        # The file incorrectly declares an SPM decoder even though its vocab
        # contains byte-level BPE tokens.  Always create a fresh request-local
        # BPE detokenizer so concurrent streams cannot share mutable state.
        try:
            from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer

            return _fresh_detokenizer(
                tokenizer, "ocr-bpe", lambda: BPEStreamingDetokenizer(tokenizer)
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to create a byte-level Unlimited-OCR detokenizer."
            ) from exc

    has_existing_attr = True
    try:
        detokenizer = tokenizer.detokenizer
    except AttributeError:
        has_existing_attr = False
        detokenizer = None
    except Exception as exc:
        has_existing_attr = False
        detokenizer = None
        logger.debug("Failed to read tokenizer.detokenizer: %s", exc)

    if detokenizer is not None:
        if _is_unsafe_mlx_vlm_bpe_detokenizer(detokenizer):
            decoder_aware_detokenizer = _create_decoder_aware_detokenizer(
                tokenizer,
                tokenizer_file,
            )
            if decoder_aware_detokenizer is not None:
                return decoder_aware_detokenizer
            logger.debug(
                "Using existing mlx-vlm BPE detokenizer because no "
                "decoder-aware replacement is available"
            )
        return detokenizer

    decoder_aware_detokenizer = _create_decoder_aware_detokenizer(
        tokenizer,
        tokenizer_file,
    )
    if decoder_aware_detokenizer is not None:
        return decoder_aware_detokenizer

    if has_existing_attr:
        return None

    try:
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
    except ImportError:
        return None

    try:
        return NaiveStreamingDetokenizer(tokenizer)
    except Exception as exc:
        logger.debug("Failed to create naive streaming detokenizer: %s", exc)

    try:
        return _CompatNaiveStreamingDetokenizer(tokenizer)
    except Exception as compat_exc:
        logger.debug(
            "Failed to create compatibility naive streaming detokenizer: %s",
            compat_exc,
        )
        return None


def _is_laguna_model(model_name: str) -> bool:
    """Return True only for a local checkpoint declaring ``model_type: laguna``."""
    config = _read_json_file(Path(model_name) / "config.json")
    return config is not None and config.get("model_type") == "laguna"


def _is_k2_horizon_model(model_name: str) -> bool:
    """Return True only for a local checkpoint declaring ``model_type: k2_horizon``."""
    config = _read_json_file(Path(model_name) / "config.json")
    return config is not None and config.get("model_type") == "k2_horizon"


def _is_mistral_common_model(model_name: str) -> bool:
    """True for local model dirs transformers would route to MistralCommonBackend.

    transformers keys that routing on ``tekken.json`` (its
    ``_has_tekken_tokenizer_file`` check), so mirror the same trigger here.
    The ``tokenizer.json`` requirement guards the fallback target: audio-only
    mistral exports (Voxtral) ship ``tekken.json`` without an HF-native
    ``tokenizer.json``, and for those there is no TokenizersBackend to select.
    """
    try:
        model_path = Path(model_name)
        return (model_path / "tekken.json").is_file() and (
            model_path / "tokenizer.json"
        ).is_file()
    except OSError:
        return False


def get_tokenizer_config(
    model_name: str,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """
    Get tokenizer configuration with model-specific fixes.

    This function centralizes tokenizer configuration to ensure consistent
    behavior across different modules.

    Args:
        model_name: The model name or path.
        trust_remote_code: Whether to trust remote code.

    Returns:
        Dictionary of tokenizer configuration options.
    """
    config: dict[str, Any] = {"trust_remote_code": trust_remote_code}

    # Apply Qwen3 fix if needed
    if is_qwen3_model(model_name):
        config["eos_token"] = "<|im_end|>"
        logger.debug("Qwen3 detected: setting eos_token to <|im_end|>")

    if _is_laguna_model(model_name):
        # Laguna's Mistral-derived tokenizer ships the legacy regex that
        # Transformers identifies as tokenization-incorrect without this flag.
        config["fix_mistral_regex"] = True
        # mlx-lm's template sniffing sees Laguna's <arg_key> markers and picks
        # the glm47 parser; pin the vendored Laguna parser instead.
        config.setdefault("tool_parser_type", "laguna")
        logger.debug(
            "Laguna detected: enabling the Mistral tokenizer regex fix and "
            "the laguna tool parser"
        )

    if _is_k2_horizon_model(model_name):
        # Register IFM markers that mlx-lm's parser detection does not recognize.
        config.setdefault("tool_parser_type", "k2_horizon")
        logger.debug("K2 Horizon detected: setting tool_parser_type to k2_horizon")

    if _is_mistral_common_model(model_name):
        # MistralCommonBackend renders chat templates whose output cannot be
        # re-encoded faithfully: encoding the rendered string turns control
        # tokens ([INST], [AVAILABLE_TOOLS], [TOOL_CALLS], ...) into literal
        # text tokens, corrupting every prompt built through the
        # render-then-encode pipeline (empty replies / prompt echo / dead tool
        # calling on Devstral 2 and Mistral Small). Passing fix_mistral_regex
        # makes AutoTokenizer select the HF-native TokenizersBackend instead —
        # honoring the backend the repo itself declares — and enables the
        # Tekken pre-tokenizer regex fix where transformers' own config
        # detection applies. AutoTokenizer's routing
        # gate for this kwarg shipped in transformers 5.12.1 (the pyproject
        # floor); older 5.x swallows it and keeps the broken backend.
        config.setdefault("fix_mistral_regex", True)
        logger.debug(
            "mistral-common model detected: forcing HF-native tokenizer "
            "backend via fix_mistral_regex"
        )

    return config


def apply_qwen3_fix(
    tokenizer_config: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """
    Apply Qwen3 tokenizer fix to an existing config.

    Qwen3 has a known issue where eos_token changed from <|im_end|> to
    <|endoftext|>, but the chat template still uses <|im_end|>. This
    function applies the fix if needed.

    Args:
        tokenizer_config: Existing tokenizer configuration dict.
        model_name: The model name or path.

    Returns:
        Updated tokenizer configuration with Qwen3 fix applied if needed.
    """
    if is_qwen3_model(model_name):
        tokenizer_config["eos_token"] = "<|im_end|>"
        logger.debug("Qwen3 detected: setting eos_token to <|im_end|>")

    return tokenizer_config
