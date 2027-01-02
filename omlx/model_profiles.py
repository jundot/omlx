# SPDX-License-Identifier: Apache-2.0
"""Profile and template primitives for per-model settings.

Defines the field allowlists used to split ModelSettings values into:
- Universal fields (shared via global templates)
- Model-specific fields (profiles only)
- Excluded fields (identity/management, never in profiles or templates)

Also defines the serializable ``ModelProfile`` and ``GlobalTemplate``
dataclasses and helpers to filter incoming setting dicts to the
allowed keys.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# Universal fields — eligible for global templates AND per-model profiles.
UNIVERSAL_PROFILE_FIELDS = (
    "max_context_window",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "force_sampling",
    "enable_thinking",
    "preserve_thinking",
    "cache_reasoning_output",
    "thinking_budget_enabled",
    "thinking_budget_tokens",
    "gpu_power_limit_w",
    "reasoning_parser",
    "guided_grammar_enabled",
    "guided_grammar",
    "max_tool_result_tokens",
    "chat_template_kwargs",
    "forced_ct_kwargs",
)

# Model-specific fields — eligible for per-model profiles only (never templates).
MODEL_SPECIFIC_PROFILE_FIELDS = (
    "turboquant_kv_enabled",
    "turboquant_kv_scheme",
    "turboquant_kv_bits",
    "turboquant_skip_last",
    "qwen35_ane_prefill_enabled",
    "qwen35_ane_prefill_sequence_length",
    "qwen35_ane_prefill_tail_padding_min_tokens",
    "qwen35_ane_prefill_fraction",
    "qwen35_ane_prefill_shared_fraction",
    "qwen35_ane_prefill_fused_down",
    "qwen35_ane_prefill_max_layers",
    "qwen35_ane_prefill_dual_ane",
    "qwen35_ane_prefill_gdn",
    "qwen35_ane_prefill_gdn_fraction",
    "qwen35_ane_prefill_gdn_max_layers",
    "qwen35_ane_prefill_cpu_enabled",
    "qwen35_ane_prefill_cpu_fraction",
    "qwen35_ane_prefill_cpu_down_fraction",
    "qwen35_ane_prefill_cpu_gdn_fraction",
    "qwen35_ane_prefill_cpu_threads",
    "qwen35_ane_prefill_cpu_shared_resource",
    "qwen35_ane_prefill_causal_pipeline",
    "qwen35_ane_prefill_attn_mlp_fraction",
    "qwen35_ane_prefill_attn_q_gate",
    "a8_prefill_enabled",
    "a8_prefill_min_tokens",
    "moe_expert_offload_enabled",
    "moe_expert_offload_resident_fraction",
    "dflash_enabled",
    "dflash_draft_model",
    "dflash_draft_quant_enabled",
    "dflash_draft_quant_weight_bits",
    "dflash_draft_quant_group_size",
    "dflash_draft_window_size",
    "dflash_block_size",
    "dflash_verify_mode",
    "mtp_enabled",
    "mtp_adaptive_max_depth",
    "mtp_fixed_depth",
    "vlm_mtp_enabled",
    "vlm_mtp_draft_model",
    "vlm_mtp_draft_block_size",
    "specprefill_enabled",
    "specprefill_draft_model",
    "specprefill_keep_pct",
    "specprefill_threshold",
    "index_cache_freq",
    "lora_adapter",
    "loopcd_enabled",
    "loopcd_skip_thinking",
    "steering_pack",
)

# Model-specific fields read per request: a profile carrying one needs no engine reload.
MODEL_SPECIFIC_REQUEST_FIELDS = frozenset({"steering_pack"})

# Saved as None when cleared, so a profile can turn off what the base model uses.
CLEARABLE_PROFILE_FIELDS = frozenset({"lora_adapter", "steering_pack"})

# Excluded — never stored in a profile or template.
EXCLUDED_FROM_PROFILES = frozenset(
    {
        "is_pinned",
        "is_default",
        "is_hidden",
        "is_favorite",
        "display_name",
        "description",
        "model_alias",
        "additional_aliases",
        "model_type_override",
        "active_profile_name",
        "ttl_seconds",
        "max_concurrent_requests",
        "embedding_query_prompt",
        "embedding_document_prompt",
        # Hardware-specific residency choice; never propagate across models.
        "qwen4_ple_ssd_offload",
        "deepseek_v41_engram_ssd_offload",
        "hy4_engram_ssd_offload",
        "skip_vision_encoder",
        # Architecture-level prefill strategy; explicit per model.
        "deepseek_v41_ced_prefill_enabled",
        # Which other Mac helps depends on this setup, not on the model.
        "prefill_helper_node_id",
        "prefill_helper_layers",
        # Only meaningful for checkpoints that carry bfloat16 leaves; the
        # dashboard gates it per model, so a profile must not carry it over.
        "activation_fp16_enabled",
        # Which engine serves the model depends on what this Mac has installed.
        "external_engine",
        # Security flag must be explicit per model — never propagated via profiles.
        "trust_remote_code",
        # Memory residency of an embedding model's audio tower; explicit per model.
        "embedding_audio_enabled",
        "embedding_audio_max_seconds",
    }
)


UNIVERSAL_FIELDS_SET = frozenset(UNIVERSAL_PROFILE_FIELDS)
PROFILE_FIELDS_SET = UNIVERSAL_FIELDS_SET | frozenset(MODEL_SPECIFIC_PROFILE_FIELDS)


# Fields renamed after a release; stored records and uploaded recipes may
# still carry the old names.
RENAMED_FIELDS = {
    "qwen35_oq_a8_enabled": "a8_prefill_enabled",
    "qwen35_oq_a8_min_tokens": "a8_prefill_min_tokens",
}


def rename_legacy_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Return ``data`` with old field names replaced; a current name wins."""
    if not data.keys() & RENAMED_FIELDS.keys():
        return data
    renamed = {}
    for key, value in data.items():
        current = RENAMED_FIELDS.get(key, key)
        if current == key or current not in data:
            renamed[current] = value
    return renamed


def _filter_and_sanitize(
    data: dict[str, Any], allowed: frozenset[str]
) -> dict[str, Any]:
    """Keep allowlisted keys that carry a real value.

    None and "" are "unset" markers (older clients stored them for cleared
    inputs); under snapshot apply an unset field must be absent, so both are
    dropped on save and when overlaying stored (possibly legacy) records. Only
    CLEARABLE_PROFILE_FIELDS keep them, as None.
    """
    data = rename_legacy_fields(data)
    return {
        k: None if v == "" else v
        for k, v in data.items()
        if k in allowed and (k in CLEARABLE_PROFILE_FIELDS or v not in (None, ""))
    }


def filter_universal_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict of UNIVERSAL_PROFILE_FIELDS keys with real values."""
    return _filter_and_sanitize(data, UNIVERSAL_FIELDS_SET)


def filter_request_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict of the fields a profile applies per request, with real values."""
    return _filter_and_sanitize(data, UNIVERSAL_FIELDS_SET | MODEL_SPECIFIC_REQUEST_FIELDS)


def normalize_turboquant_kv_bits(value: Any) -> Any:
    """Return float bits; keep invalid legacy values so other settings still load."""
    if isinstance(value, bool):
        return value
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return value


def filter_profile_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict of UNIVERSAL + MODEL_SPECIFIC keys with real values."""
    filtered = _filter_and_sanitize(data, PROFILE_FIELDS_SET)
    if "turboquant_kv_bits" in filtered:
        filtered["turboquant_kv_bits"] = normalize_turboquant_kv_bits(
            filtered["turboquant_kv_bits"]
        )
    return filtered


@dataclass
class ModelProfile:
    """A per-model saved bundle of ModelSettings values."""

    name: str
    display_name: str
    created_at: datetime
    updated_at: datetime
    api_name: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    source_template: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "api_name": self.api_name,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "settings": dict(self.settings),
            "source_template": self.source_template,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelProfile":
        return cls(
            name=data["name"],
            display_name=data["display_name"],
            api_name=data.get("api_name"),
            description=data.get("description"),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            settings=dict(data.get("settings") or {}),
            source_template=data.get("source_template"),
        )


@dataclass
class GlobalTemplate:
    """A globally-shared bundle of universal ModelSettings values."""

    name: str
    display_name: str
    created_at: datetime
    updated_at: datetime
    settings: dict[str, Any] = field(default_factory=dict)
    description: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "settings": dict(self.settings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GlobalTemplate":
        return cls(
            name=data["name"],
            display_name=data["display_name"],
            description=data.get("description"),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            settings=dict(data.get("settings") or {}),
        )


def utcnow() -> datetime:
    """Return current UTC time (single-source helper for testability)."""
    return datetime.now(timezone.utc)


class InvalidProfileNameError(ValueError):
    """Raised when a profile or template name fails validation."""


_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def validate_profile_name(name: str) -> None:
    """Raise InvalidProfileNameError if ``name`` is not a valid slug.

    Valid: lowercase letters/digits, underscores, dashes. Must start with
    a letter or digit. 1-32 characters.
    """
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise InvalidProfileNameError(
            f"Invalid profile/template name: {name!r}. "
            f"Must match ^[a-z0-9][a-z0-9_-]{{0,31}}$"
        )


def slugify_profile_api_name(value: str | None, fallback: str = "profile") -> str:
    """Derive a stable API-safe profile suffix from user-facing text."""
    text = unicodedata.normalize("NFKD", value or "")
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9_-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-_")
    if not text or not re.match(r"^[a-z0-9]", text):
        text = fallback
    text = text[:32].rstrip("-_")
    if not text or not _NAME_RE.match(text):
        text = fallback[:32].rstrip("-_") or "profile"
    return text
