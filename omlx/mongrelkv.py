# SPDX-License-Identifier: Apache-2.0
"""Fail-closed MongrelKV integration for oMLX.

Consumes the canonical ``mongrelkv`` wire/security/RoPE package directly
(zero duplicated wire codec code) and hydrates verified ``.mkkv`` v1/v2,
``MHSP`` v1/v2 (Qwen4), and ``CHSP`` v1/v2 (Cascade 3 / Nemotron-H) pages
into oMLX's MLX prompt caches while strictly isolating paged RAM/SSD prefix
caches and leaving discarded sliding-window layers unpolluted.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)

from .api.shared_models import MongrelKVRequestOptions
from .exceptions import InvalidRequestError

try:
    from mongrelkv import (
        CHSP_MAGIC,
        HYBRID_ENVELOPE_BYTES,
        HYBRID_FLAG_RECURRENT_QUANT_BF16,
        HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
        HYBRID_STATE_PAGE_VERSION_V1,
        HYBRID_STATE_PAGE_VERSION_V2,
        MHSP_INDEXER_RING_ENTRIES,
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_MAGIC,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        SCOPE_LAYERS,
        CascadeAttnLayer,
        CascadeHeader,
        CascadeKvType,
        CascadeMambaLayer,
        CascadeStatePage,
        HybridEnvelope,
        HybridRecurrentQuant,
        KvQuantKind,
        LoadedMongrelKVPage,
        MongrelKVCompatibilityError,
        MongrelKVError,
        MongrelKVPage,
        MongrelKVValidationError,
        Qwen4GdnState,
        Qwen4Header,
        Qwen4IndexerState,
        Qwen4KvType,
        Qwen4LayerRow,
        Qwen4LayerState,
        Qwen4StatePage,
        compute_mongrelkv_cache_key,
        decode_hybrid_kv_tensor,
        encode_chsp,
        encode_hybrid_kv_tensor,
        encode_mhsp,
        encode_mkkv_v1,
        encode_mkkv_v2,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        rebase_partial_rope_keys,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
    )

    HAS_MONGRELKV = True
except ImportError:
    HAS_MONGRELKV = False
    CHSP_MAGIC = b"CHSP"
    HYBRID_ENVELOPE_BYTES = 152
    HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
    HYBRID_STATE_PAGE_VERSION_V1 = 1
    HYBRID_STATE_PAGE_VERSION_V2 = 2
    MHSP_INDEXER_RING_ENTRIES = 64
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_QSA = 2
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_MAGIC = b"MHSP"
    MHSP_PRESENCE_KV = 0x01
    MHSP_PRESENCE_INDEXER = 0x02
    MHSP_PRESENCE_GDN = 0x04
    MHSP_PRESENCE_CONV = 0x08
    SCOPE_LAYERS = {}
    CascadeAttnLayer = None
    CascadeHeader = None
    CascadeKvType = None
    CascadeMambaLayer = None
    CascadeStatePage = None
    HybridEnvelope = None
    HybridRecurrentQuant = None
    KvQuantKind = None
    LoadedMongrelKVPage = None
    MongrelKVCompatibilityError = ValueError
    MongrelKVError = ValueError
    MongrelKVPage = None
    MongrelKVValidationError = ValueError
    Qwen4GdnState = None
    Qwen4Header = None
    Qwen4IndexerState = None
    Qwen4KvType = None
    Qwen4LayerRow = None
    Qwen4LayerState = None
    Qwen4StatePage = None
    compute_mongrelkv_cache_key = None
    decode_hybrid_kv_tensor = None
    encode_chsp = None
    encode_hybrid_kv_tensor = None
    encode_mhsp = None
    encode_mkkv_v1 = None
    encode_mkkv_v2 = None
    extract_chat_system_prompt = None
    load_mongrelkv_page = None
    rebase_partial_rope_keys = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None

logger = logging.getLogger(__name__)

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_BYTES = 4096
_DISABLED_EFFORTS = frozenset({"none", "off"})
_DISABLED_THINKING_MODES = frozenset({"disabled", "off", "none"})
_BUDGET_KEYS = (
    "reasoning_max_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "budget_tokens",
)


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC key from a regular owner-only (0600) file <= 4096 bytes (fail closed)."""
    p = Path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked HMAC key file: {p}") from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise ValueError(f"HMAC key file is not a regular file: {p}") from exc
        raise ValueError(f"Cannot open HMAC key file {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"HMAC key file is not a regular file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError(f"HMAC key file must be owned by the current user: {p}")
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"HMAC key file must have owner-only permissions (0600): {p}"
            )
        if st.st_size > MAX_HMAC_KEY_BYTES:
            raise ValueError(
                f"HMAC key file size {st.st_size} exceeds {MAX_HMAC_KEY_BYTES}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_HMAC_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_HMAC_KEY_BYTES:
        raise ValueError(
            f"HMAC key file exceeded {MAX_HMAC_KEY_BYTES}-byte limit during read"
        )
    key = data.strip(b" \t\r\n")
    if not key:
        raise ValueError(f"HMAC key file is empty: {p}")
    return key


def resolve_mongrel_kv_hmac_key(
    *, key_str: str | None = None, key_file: str | Path | None = None
) -> bytes | None:
    """Resolve optional CLI HMAC key from `--mongrel-kv-hmac-key-file` (preferred) or `--mongrel-kv-hmac-key`."""
    has_str = isinstance(key_str, str) and bool(key_str)
    has_file = key_file is not None and bool(str(key_file).strip())
    if has_str and has_file:
        raise ValueError(
            "Specify at most one of --mongrel-kv-hmac-key-file or --mongrel-kv-hmac-key"
        )
    if has_file:
        assert key_file is not None
        return load_hmac_key_file(key_file)
    if has_str:
        assert key_str is not None
        return key_str.encode("utf-8")
    return None


@dataclass(frozen=True)
class MongrelKVCapabilities:
    """Dynamic MongrelKV + Hybrid capability summary for a loaded MLX model."""

    arch_family: str
    model_type: str
    supports_mkkv: bool
    supports_mhsp: bool
    supports_chsp: bool
    supports_inject: bool
    supports_extract: bool
    is_looped: bool
    concrete_layers: int
    global_layers: tuple[int, ...] = ()
    swa_layers: tuple[int, ...] = ()
    gdn_layers: tuple[int, ...] = ()
    mamba2_layers: tuple[int, ...] = ()
    ple_layer_index: int | None = None
    supported_mkkv_scopes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "supports_mkkv": self.supports_mkkv,
            "supports_mhsp": self.supports_mhsp,
            "supports_chsp": self.supports_chsp,
            "supports_inject": self.supports_inject,
            "supports_extract": self.supports_extract,
            "is_looped": self.is_looped,
            "concrete_layers": self.concrete_layers,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "gdn_layers": list(self.gdn_layers),
            "mamba2_layers": list(self.mamba2_layers),
            "ple_layer_index": self.ple_layer_index,
            "supported_mkkv_scopes": list(self.supported_mkkv_scopes),
        }


@dataclass(frozen=True)
class MongrelKVHydrationSummary:
    """Summary returned after hydrating a MongrelKV page into MLX caches."""

    format: str
    n_tokens: int
    pos_offset: int
    populated_layers: tuple[int, ...]
    untouched_swa_layers: tuple[int, ...] = ()
    recurrent_layers: tuple[int, ...] = ()
    mtp_kv_present: bool = False
    last_hidden: mx.array | None = None
    last_h_nextn: mx.array | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedMongrelKVInjection:
    """Verified, immutable MongrelKV injection payload attached to an oMLX Request."""

    loaded: Any
    pos_offset: int
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None

    @property
    def page(self) -> Any:
        return self.loaded.page

    @property
    def page_sha256(self) -> str:
        return str(self.loaded.sha256)


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def normalize_mongrel_kv_request(
    mongrel_kv: MongrelKVRequestOptions | Mapping[str, Any] | None,
    mongrel_kv_page: str | None = None,
    mongrel_kv_pos_offset: int | None = None,
) -> MongrelKVRequestOptions | None:
    """Normalize structured and flat request fields, rejecting contradictions fail-closed."""
    if mongrel_kv is None and mongrel_kv_page is None and mongrel_kv_pos_offset is None:
        return None

    if mongrel_kv is not None:
        opts = (
            mongrel_kv
            if isinstance(mongrel_kv, MongrelKVRequestOptions)
            else MongrelKVRequestOptions.model_validate(mongrel_kv)
        )
        if mongrel_kv_page is not None and mongrel_kv_page != opts.page:
            raise InvalidRequestError(
                "mongrel_kv_page conflicts with mongrel_kv.page",
                field="mongrel_kv",
            )
        if (
            mongrel_kv_pos_offset is not None
            and mongrel_kv_pos_offset != opts.pos_offset
        ):
            raise InvalidRequestError(
                "mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset",
                field="mongrel_kv",
            )
        return opts

    if mongrel_kv_page is None:
        raise InvalidRequestError(
            "mongrel_kv_pos_offset requires mongrel_kv or mongrel_kv_page",
            field="mongrel_kv",
        )
    return MongrelKVRequestOptions(
        page=mongrel_kv_page,
        pos_offset=0 if mongrel_kv_pos_offset is None else mongrel_kv_pos_offset,
    )


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Extract canonical plain-text system prompt from Anthropic Messages API ``system``.

    Fails closed on any non-text or malformed block so non-text content cannot
    smuggle past ``system_prompt_sha256`` verification.
    """
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                block_type = item.get("type")
                text = item.get("text")
                if block_type != "text" or not isinstance(text, str):
                    raise InvalidRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification",
                        field="system",
                    )
                parts.append(text)
            else:
                block_type = getattr(item, "type", None)
                text = getattr(item, "text", None)
                if block_type != "text" or not isinstance(text, str):
                    raise InvalidRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification",
                        field="system",
                    )
                parts.append(text)
        return "\n".join(parts)
    raise InvalidRequestError(
        "Unsupported Anthropic system prompt shape for MongrelKV verification",
        field="system",
    )


_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        block_type = content.get("type")
        if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for media_key in (
            "image_url",
            "video_url",
            "input_audio",
            "image",
            "video",
            "audio",
        ):
            if content.get(media_key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    block_type = getattr(content, "type", None)
    if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
        return True
    for media_attr in (
        "image_url",
        "video_url",
        "input_audio",
        "image",
        "video",
        "audio",
    ):
        if getattr(content, media_attr, None) is not None:
            return True
    nested = getattr(content, "content", None)
    return _content_contains_media(nested) if nested is not None else False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if isinstance(msg, Mapping):
            for key in ("images", "videos", "audios"):
                if msg.get(key):
                    return True
            if _content_contains_media(msg.get("content")):
                return True
        else:
            for attr in ("images", "videos", "audios"):
                if getattr(msg, attr, None):
                    return True
            if _content_contains_media(getattr(msg, "content", None)):
                return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
        else:
            raise InvalidRequestError(
                "Unsupported system message content shape for MongrelKV verification",
                field="messages",
            )


def extract_effective_chat_system_prompt(messages: Sequence[Any] | None) -> str:
    """Extract canonical chat system+developer prompt text (fail closed on non-text blocks)."""
    if not messages:
        return ""
    parts: list[str] = []
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: list[str] = []
            for part in content:
                if isinstance(part, str):
                    frags.append(part)
                elif isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                    frags.append(part["text"])
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                    frags.append(part.text)
            parts.append("".join(frags))
        else:
            raise InvalidRequestError(
                "Unsupported system message content shape for MongrelKV verification",
                field="messages",
            )
    return "\n".join(parts)


def reject_unsupported_mongrel_kv_fields(
    request: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    extra = getattr(request, "model_extra", None)
    for key in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
    ):
        val = getattr(request, key, None)
        if val is None and isinstance(extra, Mapping):
            val = extra.get(key)
        if val is not None:
            raise InvalidRequestError(
                f"MongrelKV injection is not supported on {endpoint}; "
                "use /v1/chat/completions, /v1/completions, or /v1/messages",
                field="mongrel_kv",
            )


def enforce_mongrel_kv_thinking_disabled(
    request: Any,
    *,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Any = None,
    thinking_type: str | None = None,
    engine_enable_thinking: bool | None = None,
) -> None:
    """Fail closed on ANY client or server thinking/reasoning/effort/budget control."""

    def _get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj.get(key)
        val = getattr(obj, key, None)
        if val is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, Mapping):
                val = extra.get(key)
        return val

    for et_val in (_get(request, "enable_thinking"), enable_thinking):
        if et_val is not None and et_val is not False:
            raise InvalidRequestError(
                "MongrelKV pages require enable_thinking=false",
                field="enable_thinking",
            )
    if _get(request, "preserve_thinking") not in (None, False):
        raise InvalidRequestError(
            "MongrelKV pages require preserve_thinking=false",
            field="preserve_thinking",
        )

    for eff_key in ("reasoning_effort", "effort", "effort_name"):
        eff_val = _get(request, eff_key)
        if eff_val is not None:
            if not isinstance(eff_val, str) or eff_val.strip().lower() not in _DISABLED_EFFORTS:
                raise InvalidRequestError(
                    f"MongrelKV pages require reasoning/thinking disabled (got {eff_key}={eff_val!r})",
                    field=eff_key,
                )

    tm_val = _get(request, "thinking_mode")
    if tm_val is not None and tm_val is not False:
        if (
            not isinstance(tm_val, str)
            or tm_val.strip().lower() not in _DISABLED_THINKING_MODES
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require thinking_mode disabled (got {tm_val!r})",
                field="thinking_mode",
            )

    for bkey in _BUDGET_KEYS:
        if _get(request, bkey) is not None:
            raise InvalidRequestError(
                f"MongrelKV pages cannot be combined with {bkey}",
                field=bkey,
            )

    ct_explicit_false = False
    for ctk_src in (_get(request, "chat_template_kwargs"), chat_template_kwargs):
        if ctk_src is None:
            continue
        if not isinstance(ctk_src, Mapping):
            raise InvalidRequestError(
                "chat_template_kwargs must be a JSON object when using MongrelKV",
                field="chat_template_kwargs",
            )
        if "enable_thinking" in ctk_src:
            ct_val = ctk_src.get("enable_thinking")
            if ct_val is False:
                ct_explicit_false = True
            elif ct_val is not None:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.enable_thinking=false",
                    field="chat_template_kwargs",
                )
        if ctk_src.get("preserve_thinking") not in (None, False):
            raise InvalidRequestError(
                "MongrelKV pages require chat_template_kwargs.preserve_thinking=false",
                field="chat_template_kwargs",
            )
        ct_tm = ctk_src.get("thinking_mode")
        if ct_tm is not None and ct_tm is not False:
            if (
                not isinstance(ct_tm, str)
                or ct_tm.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.thinking_mode disabled",
                    field="chat_template_kwargs",
                )
        for eff_key in ("reasoning_effort", "effort", "effort_name"):
            ct_eff = ctk_src.get(eff_key)
            if ct_eff is not None and (
                not isinstance(ct_eff, str)
                or ct_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    f"MongrelKV pages require chat_template_kwargs.{eff_key} disabled",
                    field="chat_template_kwargs",
                )
        for bkey in _BUDGET_KEYS:
            if ctk_src.get(bkey) is not None:
                raise InvalidRequestError(
                    f"MongrelKV pages cannot be combined with chat_template_kwargs.{bkey}",
                    field="chat_template_kwargs",
                )
        ct_thinking = ctk_src.get("thinking")
        if ct_thinking is not None and ct_thinking is not False:
            if isinstance(ct_thinking, Mapping):
                tt = ct_thinking.get("type")
                if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.thinking disabled",
                        field="chat_template_kwargs",
                    )
                if ct_thinking.get("budget_tokens") is not None:
                    raise InvalidRequestError(
                        "MongrelKV pages cannot be combined with chat_template_kwargs.thinking.budget_tokens",
                        field="chat_template_kwargs",
                    )
            else:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.thinking disabled",
                    field="chat_template_kwargs",
                )
        ct_reasoning = ctk_src.get("reasoning")
        if ct_reasoning is not None and ct_reasoning is not False:
            if isinstance(ct_reasoning, Mapping):
                if (
                    not ct_reasoning
                    or ct_reasoning.get("enabled") not in (None, False)
                    or ct_reasoning.get("max_tokens") is not None
                    or ct_reasoning.get("budget_tokens") is not None
                    or (
                        ct_reasoning.get("effort") is not None
                        and (
                            not isinstance(ct_reasoning.get("effort"), str)
                            or ct_reasoning.get("effort").strip().lower()
                            not in _DISABLED_EFFORTS
                        )
                    )
                ):
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.reasoning disabled",
                        field="chat_template_kwargs",
                    )
            else:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.reasoning disabled",
                    field="chat_template_kwargs",
                )
        ct_oc = ctk_src.get("output_config")
        if isinstance(ct_oc, Mapping):
            oc_eff = ct_oc.get("effort")
            if oc_eff is not None and (
                not isinstance(oc_eff, str)
                or oc_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.output_config.effort disabled",
                    field="chat_template_kwargs",
                )
            if ct_oc.get("budget_tokens") is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with chat_template_kwargs.output_config.budget_tokens",
                    field="chat_template_kwargs",
                )
            oc_th = ct_oc.get("thinking")
            if oc_th is not None and oc_th is not False:
                if not isinstance(oc_th, Mapping) or str(oc_th.get("type", "")).strip().lower() != "disabled" or oc_th.get("budget_tokens") is not None:
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.output_config.thinking disabled",
                        field="chat_template_kwargs",
                    )

    if engine_enable_thinking is True and not ct_explicit_false:
        raise InvalidRequestError(
            "MongrelKV pages require enable_thinking=false",
            field="enable_thinking",
        )

    req_thinking = _get(request, "thinking")
    if req_thinking is not None and req_thinking is not False:
        if isinstance(req_thinking, Mapping):
            tt = req_thinking.get("type")
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise InvalidRequestError(
                    f"MongrelKV pages require thinking disabled (got thinking={req_thinking!r})",
                    field="thinking",
                )
            if req_thinking.get("budget_tokens") is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with thinking.budget_tokens",
                    field="thinking",
                )
        else:
            tt = getattr(req_thinking, "type", None)
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise InvalidRequestError(
                    f"MongrelKV pages require thinking disabled (got thinking.type={tt!r})",
                    field="thinking",
                )
            if getattr(req_thinking, "budget_tokens", None) is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with thinking.budget_tokens",
                    field="thinking",
                )
    if thinking_type is not None and str(thinking_type).strip().lower() != "disabled":
        raise InvalidRequestError(
            f"MongrelKV pages require thinking disabled (got thinking.type={thinking_type!r})",
            field="thinking",
        )

    req_reasoning = _get(request, "reasoning")
    if req_reasoning is not None and req_reasoning is not False:
        if isinstance(req_reasoning, Mapping):
            if not req_reasoning:
                raise InvalidRequestError(
                    "Empty reasoning object is forbidden with MongrelKV pages",
                    field="reasoning",
                )
            if req_reasoning.get("enabled") not in (None, False):
                raise InvalidRequestError(
                    "MongrelKV pages require reasoning.enabled=false",
                    field="reasoning",
                )
            r_eff = req_reasoning.get("effort")
            if r_eff is not None and (
                not isinstance(r_eff, str)
                or r_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    f"MongrelKV pages require reasoning disabled (got reasoning.effort={r_eff!r})",
                    field="reasoning",
                )
            if (
                req_reasoning.get("max_tokens") is not None
                or req_reasoning.get("budget_tokens") is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with reasoning token budgets",
                    field="reasoning",
                )
        else:
            raise InvalidRequestError(
                "MongrelKV pages require reasoning disabled",
                field="reasoning",
            )

    output_cfg = _get(request, "output_config")
    if isinstance(output_cfg, Mapping):
        oc_eff = output_cfg.get("effort")
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
                field="output_config",
            )
        if output_cfg.get("budget_tokens") is not None:
            raise InvalidRequestError(
                "MongrelKV pages cannot be combined with output_config.budget_tokens",
                field="output_config",
            )
        oc_th = output_cfg.get("thinking")
        if oc_th is not None and oc_th is not False:
            if (
                not isinstance(oc_th, Mapping)
                or str(oc_th.get("type", "")).strip().lower() != "disabled"
                or oc_th.get("budget_tokens") is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require output_config.thinking disabled",
                    field="output_config",
                )
    elif output_cfg is not None:
        oc_eff = getattr(output_cfg, "effort", None)
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
                field="output_config",
            )
        if getattr(output_cfg, "budget_tokens", None) is not None:
            raise InvalidRequestError(
                "MongrelKV pages cannot be combined with output_config.budget_tokens",
                field="output_config",
            )
        oc_th = getattr(output_cfg, "thinking", None)
        if oc_th is not None and oc_th is not False:
            oc_th_type = (
                oc_th.get("type")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "type", None)
            )
            oc_th_budget = (
                oc_th.get("budget_tokens")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "budget_tokens", None)
            )
            if (
                not isinstance(oc_th_type, str)
                or oc_th_type.strip().lower() != "disabled"
                or oc_th_budget is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require output_config.thinking disabled",
                    field="output_config",
                )


def _is_looped_model(model: Any) -> bool:
    """Return True if the model or its config declares looped/recurrent-depth execution."""
    candidates = [model]
    args = getattr(model, "args", None)
    if args is not None:
        candidates.append(args)
        for sub in ("text", "text_config"):
            nested = getattr(args, sub, None)
            if nested is not None:
                candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            if getattr(obj, attr, False) is True:
                return True
        for attr in ("loop_count", "num_loops", "recurrent_depth", "num_recurrent_steps"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    args = getattr(model, "args", None)
    text_args = getattr(args, "text", None) or getattr(args, "text_config", None) or args
    shared = getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0
    if isinstance(shared, int) and 0 < shared < total:
        return total - shared
    return total


def _classify_model_layer(ml: Any) -> str:
    bt = getattr(ml, "block_type", None)
    if bt == "m":
        return "mamba2"
    if bt in ("*", "a"):
        return "full_attention"
    if bt in ("e", "-"):
        return "other"
    ltype = getattr(ml, "layer_type", None)
    if ltype == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
        return "gdn"
    if getattr(ml, "mamba", None) is not None:
        return "mamba2"
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
    if attn is None:
        return "other"
    if not hasattr(attn, "n_kv_heads") and not hasattr(attn, "num_key_value_heads"):
        return "mamba2"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def _infer_model_dtype_name_pure(model: Any) -> str:
    """Inspect model dtype without running any MLX/Metal evaluation."""
    if model is None:
        return "float32"
    candidates = []
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            candidates.append(sub)
            lm = getattr(sub, "language_model", None)
            if lm is not None:
                candidates.append(lm)
    candidates.append(model)
    for obj in candidates:
        for attr_name in ("embed_tokens", "embeddings", "norm", "norm_f"):
            mod = getattr(obj, attr_name, None)
            w = getattr(mod, "weight", None)
            dt = getattr(w, "dtype", None)
            if dt is not None:
                s = str(dt)
                if "float16" in s and "bfloat16" not in s:
                    return "float16"
                if "bfloat16" in s:
                    return "bfloat16"
                if "float32" in s:
                    return "float32"
    return "float32"


def _check_finite_numpy(arr: np.ndarray, *, target_dtype: str = "float32") -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKVCompatibilityError("MongrelKV tensor contains non-finite value")
    if arr.size == 0:
        return
    if target_dtype == "float16" and float(np.max(np.abs(arr))) > 65504.0:
        raise MongrelKVCompatibilityError(
            "Casting MongrelKV tensor to float16 would overflow to inf"
        )
    if target_dtype == "bfloat16" and float(np.max(np.abs(arr))) > 3.38953139e38:
        raise MongrelKVCompatibilityError(
            "Casting MongrelKV tensor to bfloat16 would overflow to inf"
        )


def describe_omlx_mongrelkv_capabilities(model: Any) -> MongrelKVCapabilities:
    """Dynamically inspect a loaded MLX model's MongrelKV + Hybrid capabilities (zero MLX ops)."""
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or ""
    )
    if model is None:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )
    try:
        layers = _get_model_layers(model)
    except MongrelKVCompatibilityError:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )

    looped = _is_looped_model(model)
    concrete = _concrete_layer_count(model, layers)
    global_ids: list[int] = []
    swa_ids: list[int] = []
    gdn_ids: list[int] = []
    mamba_ids: list[int] = []
    ple_idx: int | None = None
    for i in range(concrete):
        ml = layers[i]
        kind = _classify_model_layer(ml)
        if kind == "full_attention":
            global_ids.append(i)
        elif kind == "sliding_attention":
            swa_ids.append(i)
        elif kind == "gdn":
            gdn_ids.append(i)
        elif kind == "mamba2":
            mamba_ids.append(i)
        if getattr(ml, "ple", None) is not None and ple_idx is None:
            ple_idx = i

    g_tuple = tuple(global_ids)
    s_tuple = tuple(swa_ids)
    all_attn = tuple(sorted(global_ids + swa_ids))
    matched_scopes: list[str] = []
    if not looped and not gdn_ids and not mamba_ids and global_ids:
        # Prefer global-only sparse scopes (e.g. fa_5_11_17_23) before dense all-layer scopes.
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            if tuple(scope_layers) == g_tuple:
                matched_scopes.append(scope_name)
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            st = tuple(scope_layers)
            if all_attn and st == all_attn and scope_name not in matched_scopes:
                matched_scopes.append(scope_name)

    if looped:
        arch = "looped_unsupported"
    elif gdn_ids and not mamba_ids and not swa_ids:
        arch = "qwen4_hybrid"
    elif mamba_ids and not gdn_ids and not swa_ids:
        arch = "nemotron_h_cascade"
    elif swa_ids and global_ids and not gdn_ids and not mamba_ids:
        arch = "gemma4"
    elif global_ids and not swa_ids and not gdn_ids and not mamba_ids:
        arch = "standard_transformer"
    else:
        arch = "unsupported"

    supports_mkkv = bool(not looped and matched_scopes)
    supports_mhsp = bool(not looped and arch == "qwen4_hybrid")
    supports_chsp = bool(not looped and arch == "nemotron_h_cascade")
    any_sup = supports_mkkv or supports_mhsp or supports_chsp

    return MongrelKVCapabilities(
        arch_family=arch,
        model_type=model_type,
        supports_mkkv=supports_mkkv,
        supports_mhsp=supports_mhsp,
        supports_chsp=supports_chsp,
        supports_inject=any_sup,
        supports_extract=any_sup,
        is_looped=looped,
        concrete_layers=concrete,
        global_layers=g_tuple,
        swa_layers=s_tuple,
        gdn_layers=tuple(gdn_ids),
        mamba2_layers=tuple(mamba_ids),
        ple_layer_index=ple_idx,
        supported_mkkv_scopes=tuple(matched_scopes),
    )


def _infer_model_dtype(model: Any) -> mx.Dtype:
    if model is None:
        return mx.float32
    candidates = []
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            candidates.append(sub)
            lm = getattr(sub, "language_model", None)
            if lm is not None:
                candidates.append(lm)
    candidates.append(model)
    for obj in candidates:
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            weight = getattr(emb, "weight", None)
            if isinstance(weight, mx.array) and weight.dtype in (
                mx.float32,
                mx.float16,
                mx.bfloat16,
            ):
                return weight.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        weight = getattr(norm, "weight", None)
        if isinstance(weight, mx.array) and weight.dtype in (
            mx.float32,
            mx.float16,
            mx.bfloat16,
        ):
            return weight.dtype
    return mx.float32


def _get_model_layers(model: Any) -> Sequence[Any]:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    inner = getattr(model, "model", None) or getattr(model, "backbone", None)
    if inner is not None and getattr(inner, "layers", None) is not None:
        return inner.layers
    raise MongrelKVCompatibilityError("Target model does not expose decoder layers")


def _extract_captured_token_origin(page_or_loaded: Any) -> int:
    if not isinstance(page_or_loaded, LoadedMongrelKVPage):
        return 0
    manifest = page_or_loaded.manifest
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("captured_token_origin") is None
    ):
        return 0
    origin = manifest["captured_token_origin"]
    if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
        raise MongrelKVCompatibilityError(
            f"manifest.captured_token_origin must be a non-negative integer, got {origin!r}"
        )
    return origin


def _infer_layer_rope_params(
    model: Any, layer_idx: int, head_dim: int
) -> tuple[int, float, str, float]:
    layers = _get_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    cfg = getattr(attn, "config", None) or getattr(model, "args", None)
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(cfg, "model_type", "")
        or ""
    ).lower()
    if model_type in ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni"):
        return 0, 10000.0, "none", 1.0
    rope = getattr(attn, "rope", None)
    if rope is None:
        return 0, 10000.0, "none", 1.0
    if (
        getattr(attn, "k_norm_after_rope", False)
        or getattr(attn, "has_k_norm_after_rope", False)
        or (cfg is not None and getattr(cfg, "has_k_norm_after_rope", False))
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero RoPE delta is unsupported"
        )
    is_sliding = getattr(attn, "is_sliding", False)
    if cfg is not None:
        key = "sliding_attention" if is_sliding else "full_attention"
        for attr_name in ("rope_parameters", "rope_scaling"):
            raw_rp = getattr(cfg, attr_name, None)
            if not isinstance(raw_rp, dict):
                continue
            rp = raw_rp.get(key) if isinstance(raw_rp.get(key), dict) else None
            if rp is None and (
                "type" in raw_rp
                or "rope_type" in raw_rp
                or "rope_theta" in raw_rp
                or "partial_rotary_factor" in raw_rp
                or "factor" in raw_rp
            ):
                rp = raw_rp
            if isinstance(rp, dict):
                rtype = str(rp.get("type") or rp.get("rope_type", "default")).lower()
                if (
                    float(rp.get("ext_factor", 0.0)) != 0.0
                    or float(rp.get("mscale", 1.0)) != 1.0
                    or float(rp.get("mscale_all_dim", 1.0)) != 1.0
                    or rp.get("beta_fast") is not None
                    or rp.get("beta_slow") is not None
                ):
                    raise MongrelKVCompatibilityError(
                        f"Non-zero pos_offset is unsupported for YaRN/mscale RoPE on layer {layer_idx}"
                    )
                base = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
                prf = float(
                    rp.get(
                        "partial_rotary_factor",
                        getattr(cfg, "partial_rotary_factor", 1.0),
                    )
                )
                factor = float(rp.get("factor", 1.0))
                if not np.isfinite(factor) or factor <= 0.0:
                    raise MongrelKVCompatibilityError(
                        f"Invalid non-positive RoPE factor {factor!r} on layer {layer_idx}"
                    )
                if rtype == "proportional":
                    return int(round(head_dim * prf)), base, "proportional", factor
                if rtype in ("default", "linear"):
                    if rtype == "default" and factor != 1.0:
                        raise MongrelKVCompatibilityError(
                            f"Unsupported RoPE factor {factor!r} for rope_type='default' on layer {layer_idx}"
                        )
                    traditional = bool(getattr(cfg, "rope_traditional", False))
                    return (
                        int(round(head_dim * prf)),
                        base,
                        "traditional" if traditional else "neox",
                        factor if rtype == "linear" else 1.0,
                    )
                raise MongrelKVCompatibilityError(
                    f"Non-zero pos_offset is unsupported for RoPE type {rtype!r}"
                )

    rope_cls = type(rope).__name__
    if rope_cls == "ProportionalRoPE":
        freqs = np.asarray(rope._freqs)
        finite_count = int(np.sum(np.isfinite(freqs)))
        if finite_count == 0:
            return 0, 10000.0, "proportional", 1.0
        factor = float(freqs[0])
        if finite_count > 1:
            ratio = float(freqs[1]) / factor
            base = ratio ** (float(rope.dims) / 2.0)
        else:
            base = 1_000_000.0
        return finite_count * 2, base, "proportional", factor
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            1.0 / scale if scale > 0 else 1.0,
        )
    raise MongrelKVCompatibilityError(
        f"Non-zero pos_offset is unsupported for RoPE class {rope_cls!r}"
    )


def _cast_checked_mx(arr_f32: np.ndarray, dtype: mx.Dtype) -> mx.array:
    out = mx.array(np.ascontiguousarray(arr_f32, dtype=np.float32)).astype(dtype)
    if not bool(mx.all(mx.isfinite(out.astype(mx.float32))).item()):
        raise MongrelKVCompatibilityError(
            f"Overflow or non-finite value produced when casting tensor to {dtype}"
        )
    return out


def _check_layer_kv_geometry(
    model: Any, layer_idx: int, page_n_kv_heads: int, page_head_dim: int
) -> None:
    layers = _get_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Page layer index {layer_idx} out of range for model with {len(layers)} layers"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        return
    m_kv = getattr(attn, "n_kv_heads", None)
    if m_kv is None:
        m_kv = getattr(attn, "num_key_value_heads", None)
    m_hd = getattr(attn, "head_dim", None)
    if m_kv is not None and int(m_kv) != int(page_n_kv_heads):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} n_kv_heads mismatch: model={m_kv}, page={page_n_kv_heads}"
        )
    if m_hd is not None and int(m_hd) != int(page_head_dim):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} head_dim mismatch: model={m_hd}, page={page_head_dim}"
        )


def _parse_chsp_pattern_slots(layer_pattern: bytes, expected_entries: int) -> list[str]:
    if not layer_pattern:
        return []
    try:
        pat_str = layer_pattern.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MongrelKVValidationError(
            "CHSP layer_pattern must be valid ASCII"
        ) from exc
    slots: list[str] = []
    for ch in pat_str:
        if ch == "M":
            slots.append("M")
        elif ch in ("*", "A"):
            slots.append("*")
        elif ch in ("E", "-"):
            continue
        else:
            raise MongrelKVValidationError(
                f"CHSP layer_pattern contains unsupported char {ch!r}"
            )
    if len(slots) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP layer_pattern has {len(slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
        )
    return slots


def _resolve_ple_eos_token_id(model: Any) -> int:
    for obj in (
        getattr(model, "args", None),
        getattr(getattr(model, "args", None), "text_config", None),
    ):
        if obj is None:
            continue
        val = (
            obj.get("eos_token_id")
            if isinstance(obj, Mapping)
            else getattr(obj, "eos_token_id", None)
        )
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
    return 0


def validate_mongrelkv_model_compatibility(
    model: Any,
    page_or_loaded: Any,
    *,
    pos_offset: int = 0,
    num_prompt_tokens: int | None = None,
) -> None:
    """Validate page-to-model architecture, layer types, geometry, and pos_offset fail-closed.

    Uses pure-Python/NumPy model inspection (zero MLX/Metal ops) so it is safe to run on
    FastAPI's asyncio event loop before dispatching onto the scheduler's MLX stream.
    """
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError(
            "mongrelkv package is not installed; install mongrelkv to enable MongrelKV"
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV page hydration is unsupported for looped/recurrent-depth models"
        )
    page = (
        page_or_loaded.page
        if isinstance(page_or_loaded, LoadedMongrelKVPage)
        else page_or_loaded
    )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVCompatibilityError(
            f"pos_offset must be a non-negative integer, got {pos_offset!r}"
        )
    if num_prompt_tokens is not None:
        if num_prompt_tokens <= 0:
            raise MongrelKVCompatibilityError("Prompt must contain at least one token")
        if pos_offset >= num_prompt_tokens:
            raise MongrelKVCompatibilityError(
                f"pos_offset ({pos_offset}) must be strictly less than prompt length ({num_prompt_tokens})"
            )

    model_layers = _get_model_layers(model)
    if not model_layers:
        raise MongrelKVCompatibilityError("Target model exposes zero decoder layers")
    concrete_n = _concrete_layer_count(model, model_layers)
    target_dtype = _infer_model_dtype_name_pure(model)
    captured_origin = _extract_captured_token_origin(page_or_loaded)

    if isinstance(page, MongrelKVPage):
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        delta_pos = pos_offset - captured_origin
        seen_lids: set[int] = set()
        page_globals: set[int] = set()
        page_swas: set[int] = set()
        for layer in page.layers:
            lid = layer.layer_id
            if lid < 0 or lid >= concrete_n:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for concrete layer count {concrete_n}"
                )
            if lid in seen_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
            seen_lids.add(lid)
            _check_finite_numpy(layer.k, target_dtype=target_dtype)
            _check_finite_numpy(layer.v, target_dtype=target_dtype)
            kind = _classify_model_layer(model_layers[lid])
            if kind in ("gdn", "mamba2", "other"):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} cannot hydrate into {kind} layer"
                )
            model_is_global = kind == "full_attention"
            if model_is_global != layer.is_global:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} is_global={layer.is_global} mismatches model layer kind {kind!r}"
                )
            if layer.is_global:
                page_globals.add(lid)
            else:
                page_swas.add(lid)
                if delta_pos != 0:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is marked non-global; non-zero RoPE delta "
                        f"({delta_pos}) is unsupported"
                    )
            _check_layer_kv_geometry(model, lid, page.n_kv_heads, layer.head_dim)
            if delta_pos != 0:
                _infer_layer_rope_params(model, lid, layer.head_dim)

        model_globals = {
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) == "full_attention"
        }
        model_swas = {
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) == "sliding_attention"
        }
        if page_globals != model_globals:
            raise MongrelKVCompatibilityError(
                f"MKKV global layer set {sorted(page_globals)} does not cover all model global layers {sorted(model_globals)}"
            )
        if page_swas and page_swas != model_swas:
            raise MongrelKVCompatibilityError(
                f"MKKV partial SWA layer set {sorted(page_swas)} leaves sliding-window layers inconsistent (model SWA={sorted(model_swas)})"
            )
        return

    if isinstance(page, Qwen4StatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        if len(model_layers) != hdr.n_layers:
            raise MongrelKVCompatibilityError(
                f"Unsupported architecture for MHSP: model has {len(model_layers)} layers "
                f"!= MHSP n_layers ({hdr.n_layers})"
            )
        if page.tok_hist is not None and len(page.tok_hist) > 0:
            if int(np.min(page.tok_hist)) < 0 or (
                hdr.vocab > 0 and int(np.max(page.tok_hist)) >= hdr.vocab
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP tok_hist contains out-of-range token IDs for vocab={hdr.vocab}"
                )
        _check_finite_numpy(page.ple_conv, target_dtype=target_dtype)
        _check_finite_numpy(page.last_h_nextn, target_dtype="float32")
        seen_lids: set[int] = set()
        seen_mtp = False
        ple_hydrated = False
        model_ple_indices = [
            i for i, ml in enumerate(model_layers) if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices and model_ple_indices != [hdr.ple_index]:
            raise MongrelKVCompatibilityError(
                f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
            )
        for layer in page.layers:
            lid = layer.row.layer_id
            ltype = layer.row.layer_type
            if ltype == MHSP_LAYER_TYPE_MTP:
                if seen_mtp:
                    raise MongrelKVCompatibilityError("Duplicate MHSP MTP layer row")
                seen_mtp = True
                continue
            if lid < 0 or lid >= hdr.n_layers:
                raise MongrelKVCompatibilityError(
                    f"MHSP layer_id {lid} out of range for n_layers={hdr.n_layers}"
                )
            if lid in seen_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MHSP layer_id {lid}")
            seen_lids.add(lid)
            ml = model_layers[lid]
            if ltype == MHSP_LAYER_TYPE_QSA:
                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} is missing required K/V payload"
                    )
                attn = getattr(ml, "self_attn", None)
                if attn is None or _classify_model_layer(ml) != "full_attention":
                    raise MongrelKVCompatibilityError(
                        f"Unsupported architecture for MHSP QSA layer {lid}"
                    )
                if getattr(attn, "indexer", None) is not None:
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by model"
                        )
                    _check_finite_numpy(layer.indexer.ring, target_dtype=target_dtype)
                    _check_finite_numpy(
                        layer.indexer.pooled_keys, target_dtype=target_dtype
                    )
                _check_layer_kv_geometry(model, lid, hdr.n_kv_heads, hdr.head_dim)
                k_f32 = decode_hybrid_kv_tensor(
                    layer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
                )
                v_f32 = decode_hybrid_kv_tensor(
                    layer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
                )
                _check_finite_numpy(k_f32, target_dtype=target_dtype)
                _check_finite_numpy(v_f32, target_dtype=target_dtype)
            elif ltype == MHSP_LAYER_TYPE_GDN:
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or layer.gdn.state is None
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
                lin = getattr(ml, "linear_attn", None)
                if lin is None:
                    raise MongrelKVCompatibilityError(
                        f"Unsupported architecture for MHSP: layer {lid} has no linear_attn GDN module"
                    )
                if (
                    int(lin.n_k) != hdr.gdn_nk
                    or int(lin.n_v) != hdr.gdn_nv
                    or int(lin.dk) != hdr.gdn_dk
                    or int(lin.dv) != hdr.gdn_dv
                    or int(lin.conv_kernel_size) != hdr.gdn_dconv
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} geometry mismatches target model"
                    )
                _check_finite_numpy(layer.gdn.conv_state, target_dtype=target_dtype)
                _check_finite_numpy(layer.gdn.state, target_dtype="float32")
                if lid == hdr.ple_index:
                    ple_hydrated = True
            else:
                raise MongrelKVCompatibilityError(
                    f"Unsupported MHSP layer_type {ltype}"
                )
        if model_ple_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        return

    if isinstance(page, CascadeStatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for CHSP hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "CHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        expected_entries = hdr.n_mamba + hdr.n_attn
        pattern_slots = _parse_chsp_pattern_slots(hdr.layer_pattern, expected_entries)
        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )
        model_slots: list[str] = []
        for ml in model_layers:
            kind = _classify_model_layer(ml)
            if kind == "mamba2":
                model_slots.append("M")
            elif kind == "full_attention":
                model_slots.append("*")
            elif kind == "sliding_attention":
                raise MongrelKVCompatibilityError(
                    "CHSP does not support sliding-window attention layers"
                )
            elif kind == "gdn":
                raise MongrelKVCompatibilityError(
                    "CHSP does not support GDN linear-attention layers"
                )
        if len(model_slots) != expected_entries:
            raise MongrelKVCompatibilityError(
                f"Unsupported architecture for CHSP: stateful layers {len(model_slots)} "
                f"!= n_mamba+n_attn ({expected_entries})"
            )
        if (
            model_slots.count("M") != hdr.n_mamba
            or model_slots.count("*") != hdr.n_attn
        ):
            raise MongrelKVCompatibilityError(
                f"CHSP slot count mismatch: model has ({model_slots.count('M')} Mamba, "
                f"{model_slots.count('*')} Attn), page has ({hdr.n_mamba}, {hdr.n_attn})"
            )
        if pattern_slots and model_slots != pattern_slots:
            raise MongrelKVCompatibilityError(
                "CHSP layer_pattern mismatches loaded model layer sequence"
            )
        if len(page.mamba_layers) != hdr.n_mamba or len(page.attn_layers) != hdr.n_attn:
            raise MongrelKVCompatibilityError(
                "CHSP payload layer count does not match header n_mamba/n_attn"
            )
        for idx, mlayer in enumerate(page.mamba_layers):
            if mlayer.conv_state is None or mlayer.ssm_state is None:
                raise MongrelKVCompatibilityError(
                    f"CHSP Mamba layer {idx} is missing conv_state or ssm_state"
                )
            _check_finite_numpy(mlayer.conv_state, target_dtype=target_dtype)
            _check_finite_numpy(mlayer.ssm_state, target_dtype="float32")
        for idx, alayer in enumerate(page.attn_layers):
            if alayer.k_bytes is None or alayer.v_bytes is None:
                raise MongrelKVCompatibilityError(
                    f"CHSP attention layer {idx} is missing K/V payload"
                )
            k_f32 = decode_hybrid_kv_tensor(
                alayer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            v_f32 = decode_hybrid_kv_tensor(
                alayer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            _check_finite_numpy(k_f32, target_dtype=target_dtype)
            _check_finite_numpy(v_f32, target_dtype=target_dtype)
        _check_finite_numpy(page.last_hidden, target_dtype="float32")
        return

    raise MongrelKVCompatibilityError(
        f"Unsupported MongrelKV page type: {type(page).__name__}"
    )


def prepare_mongrelkv_injection(
    options: MongrelKVRequestOptions,
    *,
    allowed_dir: str | Path | None,
    model: Any,
    model_key: Any,
    model_path: str | Path | None = None,
    effective_system_prompt: str | None = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool = False,
    is_completions: bool = False,
    hmac_key: bytes | str | None = None,
) -> PreparedMongrelKVInjection:
    """Load, cryptographically verify, and model-validate a MongrelKV request (fail-closed)."""
    if not HAS_MONGRELKV:
        raise InvalidRequestError(
            "MongrelKV support requires the 'mongrelkv' package to be installed",
            field="mongrel_kv",
        )
    if allowed_dir is None or not str(allowed_dir).strip():
        raise InvalidRequestError(
            "MongrelKV disk page loading is disabled; start oMLX with --enable-mongrel-kv-dir",
            field="mongrel_kv",
        )
    if enable_thinking:
        raise InvalidRequestError(
            "MongrelKV pages require enable_thinking=false",
            field="enable_thinking",
        )

    try:
        loaded = load_mongrelkv_page(
            options.page,
            allowed_dir=allowed_dir,
            expected_crc32=options.expected_crc32,
            expected_sha256=options.expected_sha256,
            expected_system_prompt_sha256=options.expected_system_prompt_sha256,
            expected_base_fingerprint=options.expected_base_fingerprint,
            expected_tokenizer_fingerprint=options.expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=options.expected_adapter_fingerprint,
            hmac_key=hmac_key,
            strict_bolt_geometry=options.strict_bolt_geometry,
        )
        if is_completions and (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            raise InvalidRequestError(
                "MongrelKV pages binding system_prompt_sha256 cannot be used on "
                "/v1/completions; use /v1/chat/completions or /v1/messages",
                field="mongrel_kv",
            )
        if (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            verify_effective_system_prompt(loaded, effective_system_prompt)
        verify_local_model_base_fingerprint(
            loaded,
            model_path,
            expected_base_fingerprint=options.expected_base_fingerprint,
        )
        validate_mongrelkv_model_compatibility(
            model,
            loaded,
            pos_offset=options.pos_offset,
            num_prompt_tokens=num_prompt_tokens,
        )
        _, cache_salt = compute_mongrelkv_cache_key(
            model_key=model_key,
            page_sha256=loaded.sha256,
            pos_offset=options.pos_offset,
            system_prompt_sha256=loaded.system_prompt_sha256,
            base_fingerprint=loaded.base_fingerprint,
            tenant_id=options.tenant_id,
        )
    except MongrelKVError as exc:
        raise InvalidRequestError(str(exc), field="mongrel_kv") from exc

    return PreparedMongrelKVInjection(
        loaded=loaded,
        pos_offset=options.pos_offset,
        cache_salt=cache_salt,
        page_ref=options.page,
        tenant_id=options.tenant_id,
    )


def _hydrate_mkkv(
    model: Any,
    prompt_cache: list[Any],
    page: Any,
    *,
    pos_offset: int,
    captured_token_origin: int,
    kv_dtype: mx.Dtype,
) -> MongrelKVHydrationSummary:
    # Phase 1: validate and stage all layers before mutating any cache entry.
    delta_pos = pos_offset - captured_token_origin
    staged: list[tuple[int, mx.array, mx.array]] = []
    populated_set: set[int] = set()
    for layer in page.layers:
        lid = layer.layer_id
        entry = prompt_cache[lid]
        k_f32 = np.transpose(layer.k, (1, 0, 2))[None, ...]
        v_f32 = np.transpose(layer.v, (1, 0, 2))[None, ...]
        if pos_offset > 0:
            if entry.offset != pos_offset or entry.keys is None or entry.values is None:
                raise MongrelKVCompatibilityError(
                    f"Layer {lid} requires prefilled system prefix at offset {pos_offset}, "
                    f"got offset={entry.offset}"
                )
            target_k_dtype = entry.keys.dtype
            target_v_dtype = entry.values.dtype
        else:
            if entry.offset != 0 or entry.keys is not None or entry.values is not None:
                raise MongrelKVCompatibilityError(
                    f"Layer {lid} must be empty before pos_offset=0 hydration, "
                    f"got offset={entry.offset}"
                )
            target_k_dtype = kv_dtype
            target_v_dtype = kv_dtype
        if delta_pos != 0:
            if not layer.is_global:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} is marked non-global; non-zero RoPE delta "
                    f"({delta_pos}) is unsupported"
                )
            rope_dim, rope_base, rope_type, factor = _infer_layer_rope_params(
                model, lid, k_f32.shape[-1]
            )
            k_f32 = rebase_partial_rope_keys(
                k_f32,
                delta_pos=delta_pos,
                rope_dim=rope_dim,
                rope_base=rope_base,
                rope_type=rope_type,
                factor=factor,
            )
        k_mx = _cast_checked_mx(k_f32, target_k_dtype)
        v_mx = _cast_checked_mx(v_f32, target_v_dtype)
        staged.append((lid, k_mx, v_mx))
        populated_set.add(lid)

    untouched_swa: list[int] = []
    expired_swa: list[int] = []
    for idx, entry in enumerate(prompt_cache):
        if idx in populated_set:
            continue
        if isinstance(entry, RotatingKVCache):
            if pos_offset == 0 and (
                entry.offset != 0 or entry.keys is not None or entry.values is not None
            ):
                raise MongrelKVCompatibilityError(
                    f"SWA RotatingKVCache layer {idx} must remain clean/empty on pos_offset=0"
                )
            max_size = getattr(entry, "max_size", None)
            if pos_offset > 0 and max_size is not None and page.n_tokens >= int(max_size):
                expired_swa.append(idx)
            untouched_swa.append(idx)

    # Phase 2: transactional commit into KVCache entries + clear expired pre-window SWA entries.
    saved_kv = [
        (
            lid,
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_swa = [
        (
            lid,
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid in expired_swa
    ]
    try:
        for lid, k_mx, v_mx in staged:
            prompt_cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa:
            prompt_cache[lid].keys = None
            prompt_cache[lid].values = None
            prompt_cache[lid].offset = 0
            if hasattr(prompt_cache[lid], "_idx"):
                prompt_cache[lid]._idx = 0
    except Exception:
        for lid, old_k, old_v, old_off, old_idx in saved_kv + saved_swa:
            prompt_cache[lid].keys = old_k
            prompt_cache[lid].values = old_v
            prompt_cache[lid].offset = old_off
            if old_idx is not None and hasattr(prompt_cache[lid], "_idx"):
                prompt_cache[lid]._idx = old_idx
        raise

    return MongrelKVHydrationSummary(
        format=f"mkkv_v{page.version}",
        n_tokens=page.n_tokens,
        pos_offset=pos_offset,
        populated_layers=tuple(lid for lid, _, _ in staged),
        untouched_swa_layers=tuple(untouched_swa),
        extra_metadata={"scope": page.scope, "is_mixed_v2": page.is_mixed_v2},
    )


def _hydrate_mhsp(
    model: Any,
    prompt_cache: list[Any],
    page: Any,
    *,
    kv_dtype: mx.Dtype,
) -> MongrelKVHydrationSummary:
    hdr = page.header
    n_pos = page.envelope.n_pos
    ple_eos = _resolve_ple_eos_token_id(model)
    ple_cache_indices = [
        i
        for i, entry in enumerate(prompt_cache)
        if isinstance(entry, ArraysCache) and len(entry.cache) >= 4
    ]
    ple_hydrated = False
    mtp_present = False

    staged_qsa: list[
        tuple[int, mx.array, mx.array, tuple[mx.array, mx.array] | None]
    ] = []
    staged_gdn: list[
        tuple[int, mx.array, mx.array, mx.array | None, mx.array | None]
    ] = []

    for layer in page.layers:
        lid = layer.row.layer_id
        ltype = layer.row.layer_type
        if ltype == MHSP_LAYER_TYPE_MTP:
            mtp_present = True
            continue
        target = prompt_cache[lid]
        if ltype == MHSP_LAYER_TYPE_QSA:
            if layer.k_bytes is None or layer.v_bytes is None:
                raise MongrelKVCompatibilityError(f"MHSP QSA layer {lid} missing K/V")
            k_f32 = decode_hybrid_kv_tensor(
                layer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            v_f32 = decode_hybrid_kv_tensor(
                layer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            k_mx = _cast_checked_mx(np.transpose(k_f32, (1, 0, 2))[None, ...], kv_dtype)
            v_mx = _cast_checked_mx(np.transpose(v_f32, (1, 0, 2))[None, ...], kv_dtype)

            idx_pair: tuple[mx.array, mx.array] | None = None
            if isinstance(target, CacheList):
                if layer.indexer is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing indexer state"
                    )
                if layer.row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} pool_stride={layer.row.pool_stride} "
                        f"exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
                    )
                raw_k_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                for p in range(ring_start, n_pos):
                    raw_k_buf[0, 0, p, :] = layer.indexer.ring[
                        p & (MHSP_INDEXER_RING_ENTRIES - 1)
                    ]
                blk_v_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                stride = layer.row.pool_stride
                for blk in range(layer.row.n_pool):
                    end_row = (blk + 1) * stride - 1
                    blk_v_buf[0, 0, end_row, :] = layer.indexer.pooled_keys[blk]
                idx_pair = (
                    _cast_checked_mx(raw_k_buf, kv_dtype),
                    _cast_checked_mx(blk_v_buf, kv_dtype),
                )
            staged_qsa.append((lid, k_mx, v_mx, idx_pair))

        elif ltype == MHSP_LAYER_TYPE_GDN:
            if (
                layer.gdn is None
                or layer.gdn.conv_state is None
                or layer.gdn.state is None
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                )
            conv_mx = _cast_checked_mx(layer.gdn.conv_state[None, ...], kv_dtype)
            state_mx = mx.array(layer.gdn.state[None, ...], dtype=mx.float32)

            ple_conv_mx = None
            ple_tok_mx = None
            if lid == hdr.ple_index and len(target.cache) >= 4:
                ple_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                ple_dim = hdr.hc * hdr.hidden
                ple_conv_mx = _cast_checked_mx(
                    page.ple_conv.reshape(1, ple_len, ple_dim), kv_dtype
                )
                hist_need = max(0, hdr.ple_ngram - 1)
                if hist_need > 0:
                    tail = page.tok_hist[-hist_need:].tolist()
                    if len(tail) < hist_need:
                        tail = [ple_eos] * (hist_need - len(tail)) + tail
                    xored = [int(t) ^ int(ple_eos) for t in tail]
                    ple_tok_mx = mx.array([xored], dtype=mx.int32)
                ple_hydrated = True
            staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))

    if ple_cache_indices and not ple_hydrated:
        raise MongrelKVCompatibilityError(
            f"MHSP did not populate model PLE layer {hdr.ple_index}"
        )

    # Phase 2 transactional commit with rollback across QSA/indexer/GDN/PLE slots.
    saved_qsa = []
    for lid, _, _, idx_pair in staged_qsa:
        target = prompt_cache[lid]
        if isinstance(target, CacheList):
            if not target[0].empty() or (idx_pair is not None and not target[1].empty()):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} target cache must be empty before hydration"
                )
            saved_qsa.append(
                (target[0], target[0].keys, target[0].values, target[0].offset, getattr(target[0], "_idx", None))
            )
            if idx_pair is not None:
                saved_qsa.append(
                    (target[1], target[1].keys, target[1].values, target[1].offset, getattr(target[1], "_idx", None))
                )
        else:
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                )
            saved_qsa.append(
                (target, target.keys, target.values, target.offset, getattr(target, "_idx", None))
            )
    saved_gdn = []
    for lid, _, _, _, _ in staged_gdn:
        target = prompt_cache[lid]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
            )
        saved_gdn.append((target, list(target.cache)))
    try:
        for lid, k_mx, v_mx, idx_pair in staged_qsa:
            target = prompt_cache[lid]
            if isinstance(target, CacheList):
                target[0].update_and_fetch(k_mx, v_mx)
                if idx_pair is not None:
                    target[1].update_and_fetch(idx_pair[0], idx_pair[1])
            else:
                target.update_and_fetch(k_mx, v_mx)
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            target = prompt_cache[lid]
            target[0] = conv_mx
            target[1] = state_mx
            if ple_conv_mx is not None:
                target[2] = ple_conv_mx
            if ple_tok_mx is not None:
                target[3] = ple_tok_mx
    except Exception:
        for c_obj, old_k, old_v, old_off, old_idx in saved_qsa:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        for target, old_slots in saved_gdn:
            for slot_i, slot_v in enumerate(old_slots):
                target[slot_i] = slot_v
        raise

    return MongrelKVHydrationSummary(
        format=f"mhsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(lid for lid, _, _, _ in staged_qsa),
        recurrent_layers=tuple(lid for lid, _, _, _, _ in staged_gdn),
        mtp_kv_present=mtp_present,
        last_h_nextn=mx.array(page.last_h_nextn, dtype=mx.float32),
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
            "ple_index": hdr.ple_index,
        },
    )


def _hydrate_chsp(
    prompt_cache: list[Any],
    page: Any,
    *,
    kv_dtype: mx.Dtype,
) -> MongrelKVHydrationSummary:
    hdr = page.header
    n_pos = page.envelope.n_pos
    mamba_idx = 0
    attn_idx = 0
    staged_mamba: list[tuple[int, mx.array, mx.array]] = []
    staged_attn: list[tuple[int, mx.array, mx.array]] = []

    for c_idx, target in enumerate(prompt_cache):
        if isinstance(target, ArraysCache):
            mlayer = page.mamba_layers[mamba_idx]
            mamba_idx += 1
            conv_mx = _cast_checked_mx(mlayer.conv_state[None, ...], kv_dtype)
            ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
            staged_mamba.append((c_idx, conv_mx, ssm_mx))
        elif isinstance(target, KVCache) and not isinstance(target, RotatingKVCache):
            alayer = page.attn_layers[attn_idx]
            attn_idx += 1
            k_f32 = decode_hybrid_kv_tensor(
                alayer.k_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            v_f32 = decode_hybrid_kv_tensor(
                alayer.v_bytes, hdr.kv_type, (n_pos, hdr.n_kv_heads, hdr.head_dim)
            )
            k_mx = _cast_checked_mx(np.transpose(k_f32, (1, 0, 2))[None, ...], kv_dtype)
            v_mx = _cast_checked_mx(np.transpose(v_f32, (1, 0, 2))[None, ...], kv_dtype)
            staged_attn.append((c_idx, k_mx, v_mx))

    # Phase 2 transactional commit with rollback across Mamba and Attn slots.
    saved_mamba = []
    for c_idx, _, _ in staged_mamba:
        target = prompt_cache[c_idx]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
            )
        saved_mamba.append((target, list(target.cache)))
    saved_attn = []
    for c_idx, _, _ in staged_attn:
        target = prompt_cache[c_idx]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
            )
        saved_attn.append(
            (target, target.keys, target.values, target.offset, getattr(target, "_idx", None))
        )
    try:
        for c_idx, conv_mx, ssm_mx in staged_mamba:
            prompt_cache[c_idx][0] = conv_mx
            prompt_cache[c_idx][1] = ssm_mx
        for c_idx, k_mx, v_mx in staged_attn:
            prompt_cache[c_idx].update_and_fetch(k_mx, v_mx)
    except Exception:
        for target, old_slots in saved_mamba:
            for slot_i, slot_v in enumerate(old_slots):
                target[slot_i] = slot_v
        for c_obj, old_k, old_v, old_off, old_idx in saved_attn:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        raise

    return MongrelKVHydrationSummary(
        format=f"chsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(c_idx for c_idx, _, _ in staged_attn),
        recurrent_layers=tuple(c_idx for c_idx, _, _ in staged_mamba),
        last_hidden=mx.array(page.last_hidden, dtype=mx.float32),
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
            "position_contract": hdr.position_contract.decode(
                "utf-8", errors="replace"
            ),
        },
    )


def _eval_cache_arrays(prompt_cache: list[Any]) -> None:
    arrays: list[mx.array] = []
    for entry in prompt_cache:
        if isinstance(entry, CacheList):
            _eval_cache_arrays(list(entry.caches))
            continue
        state = getattr(entry, "state", None)
        if isinstance(state, (list, tuple)):
            for item in state:
                if isinstance(item, mx.array):
                    arrays.append(item)
    if arrays:
        mx.eval(*arrays)


def hydrate_omlx_prompt_cache(
    model: Any,
    prompt_token_ids: Sequence[int],
    prepared: PreparedMongrelKVInjection,
) -> tuple[list[Any], list[int], int, MongrelKVHydrationSummary]:
    """Hydrate a verified MongrelKV injection into a fresh MLX prompt cache list.

    Returns ``(prompt_cache, remaining_tokens, cached_tokens, summary)``.
    Must be called on the scheduler's MLX stream so hydrated buffers do not
    introduce cross-stream fences.
    """
    tokens = list(prompt_token_ids)
    page = prepared.page
    pos_offset = prepared.pos_offset
    validate_mongrelkv_model_compatibility(
        model, prepared.loaded, pos_offset=pos_offset, num_prompt_tokens=len(tokens)
    )
    captured_origin = _extract_captured_token_origin(prepared.loaded)

    prompt_cache = make_prompt_cache(model)
    kv_dtype = _infer_model_dtype(model)

    if pos_offset > 0:
        prefix = mx.array([tokens[:pos_offset]], dtype=mx.int32)
        _ = model(prefix, cache=prompt_cache)
        _eval_cache_arrays(prompt_cache)
        remaining_tokens = tokens[pos_offset:]
    else:
        remaining_tokens = tokens

    if isinstance(page, MongrelKVPage):
        summary = _hydrate_mkkv(
            model,
            prompt_cache,
            page,
            pos_offset=pos_offset,
            captured_token_origin=captured_origin,
            kv_dtype=kv_dtype,
        )
        cached_tokens = pos_offset + page.n_tokens
    elif isinstance(page, Qwen4StatePage):
        summary = _hydrate_mhsp(model, prompt_cache, page, kv_dtype=kv_dtype)
        cached_tokens = page.envelope.n_pos
    elif isinstance(page, CascadeStatePage):
        summary = _hydrate_chsp(prompt_cache, page, kv_dtype=kv_dtype)
        cached_tokens = page.envelope.n_pos
    else:
        raise MongrelKVCompatibilityError(
            f"Unsupported MongrelKV page type: {type(page).__name__}"
        )

    _eval_cache_arrays(prompt_cache)
    return prompt_cache, remaining_tokens, cached_tokens, summary


def _extract_kv_entry_thd_f32(entry: Any, layer_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(k_thd, v_thd)` FP32 NumPy arrays of shape `[T, H, D]` from a live KVCache/RotatingKVCache."""
    if not isinstance(entry, (KVCache, RotatingKVCache)):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} expected KVCache for extraction, got {type(entry).__name__}"
        )
    if entry.keys is None or entry.values is None or entry.offset <= 0:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} KVCache is empty (offset={entry.offset})"
        )
    n_tok = int(entry.offset)
    if isinstance(entry, RotatingKVCache):
        if n_tok > int(entry.max_size):
            raise MongrelKVCompatibilityError(
                f"Layer {layer_id} RotatingKVCache has wrapped (offset={n_tok} > max_size={entry.max_size})"
            )
        k_raw = entry.keys[:, :, :n_tok, :]
        v_raw = entry.values[:, :, :n_tok, :]
    else:
        k_raw = entry.keys[:, :, :n_tok, :]
        v_raw = entry.values[:, :, :n_tok, :]
    k_slice = k_raw.astype(mx.float32)
    v_slice = v_raw.astype(mx.float32)
    mx.eval(k_slice, v_slice)
    k_np = np.asarray(k_slice, dtype=np.float32)
    v_np = np.asarray(v_slice, dtype=np.float32)
    if k_np.ndim != 4 or k_np.shape[0] != 1 or k_np.shape != v_np.shape:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} K/V cache shape {k_np.shape} invalid for batch-1 extraction"
        )
    k_thd = np.ascontiguousarray(np.transpose(k_np[0], (1, 0, 2)), dtype=np.float32)
    v_thd = np.ascontiguousarray(np.transpose(v_np[0], (1, 0, 2)), dtype=np.float32)
    _check_finite_numpy(k_thd)
    _check_finite_numpy(v_thd)
    return k_thd, v_thd


def extract_omlx_mkkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    version: int = 2,
    scope: str | None = None,
    quant: Any = None,
    last_layer_q8: bool = True,
    strict_bolt_geometry: bool = False,
) -> bytes:
    """Extract a populated MLX prompt cache into canonical `.mkkv` v1/v2 wire bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MKKV extraction"
        )
    eff_scope = scope or caps.supported_mkkv_scopes[0]
    if eff_scope not in SCOPE_LAYERS:
        raise MongrelKVCompatibilityError(f"Unknown MKKV scope {eff_scope!r}")
    target_lids = SCOPE_LAYERS[eff_scope]
    eff_quant = KvQuantKind.INT4_G32 if quant is None else (
        quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
    )

    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_tokens: int | None = None
    n_kv_heads: int | None = None
    for lid in target_lids:
        if lid >= len(prompt_cache):
            raise MongrelKVCompatibilityError(
                f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
            )
        k_thd, v_thd = _extract_kv_entry_thd_f32(prompt_cache[lid], lid)
        t_cur, h_cur, _ = k_thd.shape
        if n_tokens is None:
            n_tokens, n_kv_heads = int(t_cur), int(h_cur)
        elif t_cur != n_tokens or h_cur != n_kv_heads:
            raise MongrelKVCompatibilityError(
                f"Layer {lid} shape {(t_cur, h_cur)} disagrees with {(n_tokens, n_kv_heads)}"
            )
        layers_kv[lid] = (k_thd, v_thd)

    assert n_tokens is not None and n_kv_heads is not None
    if version == 1:
        return encode_mkkv_v1(
            scope=eff_scope,
            quant=eff_quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    if version == 2:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        return encode_mkkv_v2(
            scope=eff_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def extract_omlx_mhsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    tok_hist: Sequence[int],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes | None = None,
    tmax: int | None = None,
    last_h_nextn: np.ndarray | None = None,
) -> bytes:
    """Extract a populated Qwen4 MLX cache into canonical `MHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_mhsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MHSP extraction"
        )
    model_layers = _get_model_layers(model)
    n_layers = len(model_layers)
    if len(prompt_cache) != n_layers:
        raise MongrelKVCompatibilityError(
            f"Cache length {len(prompt_cache)} != model layers {n_layers}"
        )
    tok_arr = np.asarray(list(tok_hist), dtype=np.int32)
    if tok_arr.ndim != 1 or tok_arr.size == 0:
        raise MongrelKVCompatibilityError("MHSP extraction requires non-empty 1D tok_hist")
    n_pos = int(tok_arr.size)
    computed_prefix_sha = hashlib.sha256(tok_arr.astype("<i4").tobytes()).digest()
    if prefix_token_sha256 is None:
        eff_prefix_sha = computed_prefix_sha
    else:
        if bytes(prefix_token_sha256) != computed_prefix_sha:
            raise MongrelKVValidationError(
                "Explicit prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        eff_prefix_sha = bytes(prefix_token_sha256)

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_args = getattr(model, "args", None)
    text_args = _cfg_get(raw_args, "text") or _cfg_get(raw_args, "text_config") or raw_args
    emb = (
        getattr(model, "embed_tokens", None)
        or getattr(getattr(model, "model", None), "embed_tokens", None)
    )
    emb_shape = getattr(getattr(emb, "weight", None), "shape", None)
    hidden = int(
        _cfg_get(text_args, "hidden_size")
        or (emb_shape[1] if emb_shape is not None and len(emb_shape) >= 2 else 0)
    )
    vocab = int(
        _cfg_get(text_args, "vocab_size")
        or (emb_shape[0] if emb_shape is not None and len(emb_shape) >= 2 else 0)
    )
    if hidden <= 0 or vocab <= 0:
        raise MongrelKVCompatibilityError("Cannot resolve Qwen4 hidden_size / vocab_size")
    if int(np.min(tok_arr)) < 0 or int(np.max(tok_arr)) >= vocab:
        raise MongrelKVCompatibilityError("tok_hist contains out-of-range token IDs")
    ple_index = caps.ple_layer_index
    if ple_index is None:
        for c_i, c_entry in enumerate(prompt_cache):
            if isinstance(c_entry, ArraysCache) and len(c_entry.cache) >= 4:
                ple_index = c_i
                break
    if ple_index is None:
        ple_index = 0
    ple_conv_k = int(_cfg_get(text_args, "ple_conv_kernel_size", 3))
    ple_ngram = int(_cfg_get(text_args, "ngram_size", 3))
    hc = int(_cfg_get(text_args, "hc_count", 0))
    if hc <= 0:
        ple_entry = prompt_cache[ple_index]
        if isinstance(ple_entry, ArraysCache) and len(ple_entry.cache) >= 4 and ple_entry[2] is not None:
            hc = max(1, int(ple_entry[2].shape[-1]) // hidden)
        else:
            hc = 1

    first_qsa = model_layers[caps.global_layers[0]].self_attn
    n_kv_heads = int(first_qsa.n_kv_heads)
    head_dim = int(first_qsa.head_dim)
    idx_mod = getattr(first_qsa, "indexer", None)
    if idx_mod is not None:
        idx_hd = int(idx_mod.head_dim)
        idx_kpool = int(idx_mod.compress_ratio)
    else:
        first_qsa_cache = prompt_cache[caps.global_layers[0]]
        if isinstance(first_qsa_cache, CacheList) and len(first_qsa_cache.caches) >= 2 and first_qsa_cache[1].keys is not None:
            idx_hd = int(first_qsa_cache[1].keys.shape[-1])
            idx_kpool = int(_cfg_get(text_args, "indexer_compress_ratio", 4))
        else:
            idx_hd = 0
            idx_kpool = 1

    first_gdn = model_layers[caps.gdn_layers[0]].linear_attn
    gdn_nk = int(first_gdn.n_k)
    gdn_nv = int(first_gdn.n_v)
    gdn_dk = int(first_gdn.dk)
    gdn_dv = int(first_gdn.dv)
    gdn_dconv = int(first_gdn.conv_kernel_size)

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = Qwen4KvType.F16 if kv_type is None else kv_type
    ple_eos = _resolve_ple_eos_token_id(model)

    layer_states: list[Any] = []
    ple_conv_arr: np.ndarray | None = None
    for lid in range(n_layers):
        entry = prompt_cache[lid]
        if lid in caps.global_layers:
            if isinstance(entry, CacheList):
                kv_c, idx_c = entry[0], entry[1]
            else:
                kv_c, idx_c = entry, None
            k_thd, v_thd = _extract_kv_entry_thd_f32(kv_c, lid)
            if k_thd.shape != (n_pos, n_kv_heads, head_dim):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} KV shape {k_thd.shape} != {(n_pos, n_kv_heads, head_dim)}"
                )
            k_bytes = encode_hybrid_kv_tensor(k_thd, eff_kv_type)
            v_bytes = encode_hybrid_kv_tensor(v_thd, eff_kv_type)
            presence = MHSP_PRESENCE_KV
            indexer_state = None
            pool_stride = max(1, idx_kpool)
            n_pool = n_pos // pool_stride
            if idx_c is not None and idx_hd > 0:
                if idx_c.keys is None or idx_c.values is None or int(idx_c.offset) != n_pos:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} indexer cache offset {getattr(idx_c, 'offset', None)} != n_pos ({n_pos})"
                    )
                raw_k_mx = idx_c.keys[0, 0, :n_pos, :].astype(mx.float32)
                blk_v_mx = idx_c.values[0, 0, :n_pos, :].astype(mx.float32)
                mx.eval(raw_k_mx, blk_v_mx)
                raw_k = np.asarray(raw_k_mx, dtype=np.float32)
                blk_v = np.asarray(blk_v_mx, dtype=np.float32)
                _check_finite_numpy(raw_k)
                _check_finite_numpy(blk_v)
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                for p in range(ring_start, n_pos):
                    ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)] = raw_k[p]
                pooled = np.zeros((n_pool, idx_hd), dtype=np.float32)
                for blk in range(n_pool):
                    pooled[blk] = blk_v[(blk + 1) * pool_stride - 1]
                indexer_state = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
                presence |= MHSP_PRESENCE_INDEXER
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=presence,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=k_bytes,
                    v_bytes=v_bytes,
                    indexer=indexer_state,
                )
            )
        else:
            if not isinstance(entry, ArraysCache) or len(entry.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires populated ArraysCache(size>=2)"
                )
            if entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"MHSP GDN layer {lid} cache is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            state_mx = entry[1][0].astype(mx.float32)
            mx.eval(conv_mx, state_mx)
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            state_np = np.ascontiguousarray(np.asarray(state_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(state_np)
            if lid == ple_index and len(entry.cache) >= 4:
                if entry[2] is None:
                    raise MongrelKVCompatibilityError(f"MHSP PLE layer {lid} conv state missing")
                ple_mx = entry[2][0].astype(mx.float32)
                mx.eval(ple_mx)
                ple_conv_arr = np.ascontiguousarray(
                    np.asarray(ple_mx, dtype=np.float32).reshape(
                        ple_conv_k - 1, ple_ngram, hc, hidden
                    )
                )
                _check_finite_numpy(ple_conv_arr)
                if entry[3] is not None and ple_ngram > 1:
                    mx.eval(entry[3])
                    cached_prev = [int(x) ^ int(ple_eos) for x in np.asarray(entry[3][0]).tolist()]
                    need = ple_ngram - 1
                    exp_tail = tok_arr[-need:].tolist()
                    if len(exp_tail) < need:
                        exp_tail = [ple_eos] * (need - len(exp_tail)) + exp_tail
                    if cached_prev != exp_tail:
                        raise MongrelKVCompatibilityError(
                            f"MHSP PLE cached token tail {cached_prev} disagrees with tok_hist tail {exp_tail}"
                        )
            pool_stride = max(1, idx_kpool)
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=pool_stride,
                        n_pool=n_pos // pool_stride,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                )
            )

    if ple_conv_arr is None:
        ple_conv_arr = np.zeros((ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32)
    nextn_arr = (
        np.zeros((hc, hidden), dtype=np.float32)
        if last_h_nextn is None
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(hc, hidden)
    )
    _check_finite_numpy(nextn_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76 + len(layer_states) * 16,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=eff_prefix_sha,
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(caps.global_layers),
        n_gdn=len(caps.gdn_layers),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=eff_kv_type,
        has_mtp=0,
        enable_thinking=0,
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layer_states),
        ple_conv=ple_conv_arr,
        tok_hist=tok_arr,
        last_h_nextn=nextn_arr,
    )
    return encode_mhsp(page, quant=eff_rquant)


def extract_omlx_chsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes = b"\x00" * 32,
    tmax: int | None = None,
    last_hidden: np.ndarray | None = None,
    position_contract: bytes = b"cascade_nope_v1",
) -> bytes:
    """Extract a populated Cascade 3 / Nemotron-H MLX cache into canonical `CHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_chsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support CHSP extraction"
        )
    expected_entries = len(caps.mamba2_layers) + len(caps.global_layers)
    if len(prompt_cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP extraction expects {expected_entries} cache entries, got {len(prompt_cache)}"
        )

    args = getattr(model, "args", None)
    hidden = int(getattr(args, "hidden_size"))
    n_heads = int(getattr(args, "num_attention_heads"))
    n_kv_heads = int(getattr(args, "num_key_value_heads"))
    head_dim = int(getattr(args, "head_dim", None) or (hidden // n_heads))
    ssm_conv_kernel = int(getattr(args, "conv_kernel"))
    ssm_n_heads = int(getattr(args, "mamba_num_heads"))
    ssm_head_dim = int(getattr(args, "mamba_head_dim"))
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    ssm_n_groups = int(getattr(args, "n_groups"))
    ssm_state_size = int(getattr(args, "ssm_state_size"))

    pattern_str = getattr(args, "hybrid_override_pattern", None)
    if isinstance(pattern_str, str) and pattern_str:
        layer_pattern = pattern_str.encode("ascii")
    elif isinstance(pattern_str, (list, tuple)) and pattern_str:
        layer_pattern = "".join(str(c) for c in pattern_str).encode("ascii")
    else:
        model_layers = _get_model_layers(model)
        chars = []
        for ml in model_layers:
            k = _classify_model_layer(ml)
            chars.append("M" if k == "mamba2" else ("*" if k == "full_attention" else "E"))
        layer_pattern = "".join(chars).encode("ascii")

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = CascadeKvType.F16 if kv_type is None else kv_type

    mamba_layers: list[Any] = []
    attn_layers: list[Any] = []
    n_pos: int | None = None
    for c_idx, entry in enumerate(prompt_cache):
        if isinstance(entry, ArraysCache):
            if len(entry.cache) < 2 or entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"CHSP Mamba cache[{c_idx}] is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            ssm_mx = entry[1][0].astype(mx.float32)
            mx.eval(conv_mx, ssm_mx)
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            ssm_np = np.ascontiguousarray(np.asarray(ssm_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(ssm_np)
            mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))
        elif isinstance(entry, KVCache) and not isinstance(entry, RotatingKVCache):
            k_thd, v_thd = _extract_kv_entry_thd_f32(entry, c_idx)
            if n_pos is None:
                n_pos = int(k_thd.shape[0])
            elif int(k_thd.shape[0]) != n_pos:
                raise MongrelKVCompatibilityError(
                    f"CHSP attention cache[{c_idx}] n_pos={k_thd.shape[0]} != {n_pos}"
                )
            attn_layers.append(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_thd, eff_kv_type),
                    v_bytes=encode_hybrid_kv_tensor(v_thd, eff_kv_type),
                )
            )
        else:
            raise MongrelKVCompatibilityError(
                f"Unsupported CHSP cache[{c_idx}] type {type(entry).__name__}"
            )

    if n_pos is None or n_pos <= 0:
        raise MongrelKVCompatibilityError("CHSP extraction requires non-empty attention KV cache")

    lh_valid = 1
    lh_arr = (
        np.zeros((hidden,), dtype=np.float32)
        if last_hidden is None
        else np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(hidden)
    )
    _check_finite_numpy(lh_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 58 + len(position_contract) + len(layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=prefix_token_sha256,
    )
    hdr = CascadeHeader(
        hidden=hidden,
        n_mamba=len(mamba_layers),
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=eff_kv_type,
        last_hidden_valid=lh_valid,
        position_contract=position_contract,
        layer_pattern=layer_pattern,
    )
    page = CascadeStatePage(
        envelope=env,
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
    )
    return encode_chsp(page, quant=eff_rquant)


def extract_omlx_mongrelkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    tok_hist: Sequence[int] | None = None,
    **kwargs: Any,
) -> bytes:
    """Unified auto-dispatch extractor routing Bolt MKKV, Qwen4 MHSP, and Cascade 3 CHSP."""
    caps = describe_omlx_mongrelkv_capabilities(model)
    if caps.supports_mkkv:
        return extract_omlx_mkkv_page(model, prompt_cache, **kwargs)
    if caps.supports_mhsp:
        if tok_hist is None:
            raise MongrelKVCompatibilityError("MHSP extraction requires tok_hist")
        return extract_omlx_mhsp_page(model, prompt_cache, tok_hist, **kwargs)
    if caps.supports_chsp:
        return extract_omlx_chsp_page(model, prompt_cache, **kwargs)
    raise MongrelKVCompatibilityError(
        f"Loaded model arch {caps.arch_family!r} does not support MongrelKV extraction"
    )
