# SPDX-License-Identifier: Apache-2.0
"""Admin panel routes for oMLX server configuration.

This module provides HTTP routes for the admin panel including:
- Login/logout with API key authentication
- Dashboard for server monitoring
- Model settings management (per-model sampling parameters, pinning, default)
- Global settings management
"""

import asyncio
import copy
import functools
import inspect
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Optional

import requests
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from packaging.version import InvalidVersion, Version
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .. import gguf
from .._version import __version__ as _omlx_version
from ..api.markitdown import MARKITDOWN_MODEL_ID, markitdown_model_visible
from ..api.openai_models import _coerce_tool_call_arguments
from ..api.utils import _try_parse_json
from ..custom_kernels.quant_matmul.fast import mlx_lacks_nax_kernels
from ..engine.splash import (
    EXTERNAL_ENGINES,
    SPLASH_INSTALL_HINT,
    SplashEngine,
    find_splash_binary,
    inspect_splash_binary,
)
from ..engine.splash import (
    scan_ssd_cache as scan_splash_ssd_cache,
)
from ..engine.transformers_engine import (
    TRANSFORMERS_ENGINE,
    TRANSFORMERS_ENGINE_TYPES,
    pytorch_version,
    transformers_engine_note,
    transformers_engine_problem,
)
from ..exceptions import (
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
)
from ..logging_config import console_log_level, is_console_handler
from ..lora_adapters import adapter_info, compatibility_problem, is_adapter_dir
from ..model_discovery import (
    JINA_OMNI_MODEL_TYPES,
    REASONING_EFFORT_LEVELS,
    SKIP_VISION_ENCODER_MODEL_TYPES,
    _is_hf_cache_mlx_compatible,
    _resolve_hf_cache_entry,
    is_dflash_draft_config,
    model_directory_access_error,
    model_directory_write_error,
)
from ..model_discovery import model_display_name as _model_display_name
from ..model_profiles import (
    EXCLUDED_FROM_PROFILES,
    filter_profile_fields,
    filter_universal_fields,
)
from ..model_settings import (
    MAX_LIGHTNING_MTP_DRAFT_TOKENS,
    QWEN4_MOE_MODEL_TYPES,
    InitialSettingsResult,
    ModelSettings,
    ModelSettingsManager,
    ane_prefill_backend,
    ane_prefill_fraction,
    lora_adapter_conflict,
    resolve_lora_conflicts,
    resolve_qwen35_prefill_conflicts,
    resolve_vlm_mtp_conflicts,
    specprefill_draft,
    validate_ane_prefill,
    validate_moe_expert_offload,
    MOE_OFFLOAD_MTP_MODEL_TYPES,
    is_qwen4_exp_model_type,
    merge_chat_template_kwargs,
    oq_a8_model_supported,
    validate_kv_compression_settings,
)
from ..oqh import remote_search
from ..oqh.format import is_oqh_checkpoint, reads_a8
from ..patches.bailing_moe_v3_vl import is_ling_dspark_target, ling_dspark_weights
from ..patches.deepseek_v4.chat_template_v4 import REASONING_EFFORT_PROMPTS
from ..patches.deepseek_v41.encoding import REASONING_EFFORT_MAPPINGS
from ..patches.inkling2 import INKLING2_MODEL_TYPES
from ..settings import HotCacheMode
from ..patches.k2_horizon import REASONING_EFFORTS
from ..patches.moe_offload_compat import moe_offload_compatibility
from ..prefill_helper.adapters import adapter_for_model as stage_adapter_for
from ..prefill_helper.routes import helper_status as prefill_helper_status
from ..prefill_helper.manager import release_helper as release_prefill_helper
from ..prefill_helper.routes import prepare_unloaded as prepare_prefill_helper
from ..request import live_decode_rate
from ..torch_runtime import latest_transformers, torch_runtime
from ..settings import (
    BURST_DECODE_MODES,
    SPLASH_ACTIVATIONS,
    SPLASH_KV_FORMATS,
    SPLASH_MAX_CONCURRENT_REQUESTS,
    ConcurrentPriority,
    SubKeyEntry,
    burst_decode_env,
    resolve_model_dir,
)
from ..utils import gpu_power
from ..utils.fatal import is_command_buffer_error
from ..utils.hardware import (
    compute_owner_hash,
    get_apple_gpu_generation,
    get_chip_name,
    get_gpu_core_count,
    get_io_platform_uuid,
    get_total_memory_gb,
    parse_chip_info,
)
from ..utils.install import get_install_method
from ..utils.model_loading import checkpoint_has_bf16_leaves, dflash_compatibility
from ..utils.network import is_loopback_bind, is_loopback_bind_host
from ..utils.release_check import (
    effective_update_channel,
    normalize_update_channel,
    select_latest_release,
)
from ..utils.tls import normalize_tls_path
from ..websearch import (
    DDGS_TEXT_BACKENDS,
    DEFAULT_MAX_RESULTS,
    run_web_search_test,
)
from ..websearch import SUPPORTED_PROVIDERS as SUPPORTED_WEB_SEARCH_PROVIDERS
from . import model_recommender
from .auth import (
    REMEMBER_ME_MAX_AGE,
    SESSION_MAX_AGE,
    KeyLockout,
    check_api_key,
    compare_keys,
    create_session_token,
    is_local_origin,
    require_admin,
    validate_api_key,
    verify_any_api_key,
    verify_api_key,
    verify_session,
    web_ui_enabled,
)
from .benchmark import (
    _UPLOADED_SETTING_FIELDS,
    OMLX_AI_API_URL,
    OMLX_AI_BEST_URL,
    OMLX_AI_HEADERS,
    _sanitize_upload_error,
    _upload_model_name,
)
from .benchmark import get_active_run as get_active_throughput_run
from .benchmark import get_queue as get_throughput_queue
from .hf_downloader import MODEL_FORMATS, _free_disk_bytes, _is_repo_id
from .recipe import (
    ALL_FIELDS,
    DEFAULTS,
    FEATURE_GROUPS,
    FeatureGroup,
    RecipeError,
    build_candidate,
    clean_snapshot,
    decode_recipe,
    drop_group,
    group_enabled,
    recipe_scope,
    resolve_draft_reference,
    search_url,
    settings_diff,
)

logger = logging.getLogger(__name__)

PRESET_REMOTE_URL = "https://omlx.ai/assets/omlx_preset.json"


def _clear_cold_remote_cluster_cache_roots(
    roots: tuple[Path, ...],
    *,
    runner: Any = subprocess.run,
) -> tuple[int, int]:
    """Remove unloaded cluster snapshots from every configured peer Mac.

    Loaded ranks clear through their live cache managers. With no resident
    engine, the normal SSD-clear action still has to reach peer-local snapshot
    trees; deleting only the coordinator root makes the next load silently
    restore data the user explicitly cleared.
    """

    from ..cluster.launch import _run_cluster_ssh
    from ..cluster.registry import get_cluster_registry

    try:
        deployments = get_cluster_registry().list()
    except RuntimeError:
        return 0, 0
    if not deployments:
        return 0, 0

    allowed = {"cluster-prompt-snapshots", "prompt-cache-ssd"}
    if any(path.expanduser().name not in allowed for path in roots):
        raise RuntimeError("refusing to clear an unexpected cluster cache root")

    node_ids: set[str] = set()
    remote_targets: set[str] = set()
    for deployment in deployments:
        for rank, host in enumerate(deployment.hosts):
            node_ids.add(host.node_id)
            if rank > 0:
                remote_targets.add(host.ssh)

    # Resolve settings on the peer. Sending the coordinator's expanded
    # /Users/<name>/... roots breaks as soon as the Macs use different login
    # names, data roots, or SSD-cache locations.
    script = r"""
import shutil
from pathlib import Path
from omlx.settings import GlobalSettings
settings = GlobalSettings.load()
roots = [
    settings.cache.get_ssd_cache_dir(settings.base_path) / 'cluster-prompt-snapshots',
    Path(settings.base_path) / 'cluster/runtime/prompt-cache-ssd',
]
allowed = {'cluster-prompt-snapshots', 'prompt-cache-ssd'}
if any(root.name not in allowed for root in roots):
    raise SystemExit(3)
deleted = 0
for root in roots:
    if not root.exists():
        continue
    deleted += sum(1 for item in root.rglob('*') if item.is_file())
    shutil.rmtree(root)
print(deleted)
""".strip()
    command = shlex.join(["python3", "-c", script])
    deleted = 0
    for target in sorted(remote_targets):
        completed = _run_cluster_ssh(
            target,
            command,
            timeout=45.0,
            runner=runner,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"cold cluster SSD clear failed on {target}: {detail[:300]}"
            )
        try:
            deleted += max(0, int(completed.stdout.strip() or "0"))
        except ValueError as exc:
            raise RuntimeError(
                f"cold cluster SSD clear returned invalid output on {target}"
            ) from exc
    return deleted, len(node_ids)


_oq_a8_model_supported = oq_a8_model_supported


def _oq_a8_kernels_available() -> bool:
    """True when the A8 prefill kernels can actually run on this host.

    Enabling the setting on a machine without tensor units would leave every
    projection falling back, so the save is refused rather than accepted into
    a no-op.
    """
    try:
        from omlx.custom_kernels.quant_matmul import fast

        return bool(fast.oq_a8_available())
    except Exception:
        return False


def _ane_prefill_budget_error(settings: dict, model_type: str | None) -> str | None:
    """Reject Qwen ANE MLP/CPU splits the loader would refuse at enable time.

    Without this check the save succeeds and the next load silently disables
    ANE prefill. Shared by the settings PUT handler and snapshot application.
    """
    if ane_prefill_backend(model_type) != "qwen":
        return None
    fraction = ane_prefill_fraction(
        settings.get("qwen35_ane_prefill_fraction"), model_type
    )
    causal_pipeline = bool(settings.get("qwen35_ane_prefill_causal_pipeline"))
    dual_ane = settings.get("qwen35_ane_prefill_dual_ane", True)
    fused_down = dual_ane and bool(settings.get("qwen35_ane_prefill_fused_down"))
    cpu_enabled = bool(settings.get("qwen35_ane_prefill_cpu_enabled"))
    cpu_fraction = settings.get("qwen35_ane_prefill_cpu_fraction", 0.135) or 0.0
    gdn = settings.get("qwen35_ane_prefill_gdn", True)
    if causal_pipeline:
        if fused_down:
            return "Causal 2-chunk ANE pipeline cannot be combined with fused MLP/down offload."
        if cpu_enabled:
            return "Causal 2-chunk ANE pipeline cannot be combined with CPU prefill sharing."
        if not dual_ane:
            return "Causal 2-chunk ANE pipeline requires dual ANE."
        if not gdn:
            return "Causal 2-chunk ANE pipeline requires ANE GDN offload."
    if fused_down and fraction > 0.50:
        # The fused loader reuses the MLP fraction for the down projection and
        # rejects anything above 0.50.
        return "Fused MLP/down offload needs an MLP ANE fraction of 0.50 or less."
    if cpu_enabled and fraction * (2 if fused_down else 1) + cpu_fraction >= 1.0:
        return (
            "Two per-ANE MLP shares and the CPU share must total less than 1.0."
            if fused_down
            else "MLP ANE and CPU fractions must total less than 1.0."
        )
    gdn_fraction = settings.get("qwen35_ane_prefill_gdn_fraction", 0.5) or 0.0
    cpu_gdn_fraction = settings.get("qwen35_ane_prefill_cpu_gdn_fraction", 0.0) or 0.0
    if cpu_enabled and gdn and gdn_fraction + cpu_gdn_fraction >= 1.0:
        return "GDN ANE and CPU fractions must total less than 1.0."
    return None


# =============================================================================
# Pydantic Models
# =============================================================================


class LoginRequest(BaseModel):
    """Request model for admin login."""

    api_key: str
    remember: bool = False


class SetupApiKeyRequest(BaseModel):
    """Request model for initial API key setup."""

    api_key: str
    api_key_confirm: str


class CreateSubKeyRequest(BaseModel):
    """Request model for creating a sub API key."""

    key: str
    name: str = ""


class DeleteSubKeyRequest(BaseModel):
    """Request model for deleting a sub API key."""

    key: str


class CacheProbeRequest(BaseModel):
    """Request model for probing per-prompt cache state.

    Tokenizes a chat message list with the target model's tokenizer, then
    classifies each block's location in the cache hierarchy:
    - Hot SSD (in-RAM copy of SSD cache, ready to mount without disk read)
    - Disk SSD (persisted only, needs disk read to reuse)
    - Cold (fully uncached — would require full prefill)
    """

    model_id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    thinking_budget: int | None = None


def _draft_path_is_unusable(value: str) -> bool:
    path = Path(value).expanduser()
    # Match local references without resolving or downloading HF repo IDs.
    return (
        path.is_absolute() or value.startswith(("./", "../")) or path.exists()
    ) and not (path / "config.json").is_file()


# Features whose draft model is stored next to an on/off toggle.
_DRAFT_FEATURES = ("dflash", "specprefill", "vlm_mtp")


def _model_config(entry) -> dict:
    try:
        config = json.loads((Path(entry.model_path) / "config.json").read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return config if isinstance(config, dict) else {}


def _draft_usability_problem(
    settings: dict[str, Any], touched: set[str], entry=None
) -> str | None:
    """Return why a draft in ``settings`` cannot be used, or None to proceed.

    A draft may stay parked while its feature is off (#4217): every settings
    save re-sends the whole payload, so a draft directory deleted from disk
    must not reject changes that never enable the feature. The check fires
    only when the resulting state has the feature on *and* the change touches
    that feature or its draft. ``touched`` is the set of fields the caller's
    request (or the profile being saved) names.
    """
    for feature in _DRAFT_FEATURES:
        enabled_key = f"{feature}_enabled"
        draft_key = f"{feature}_draft_model"
        if enabled_key not in touched and draft_key not in touched:
            continue
        draft = settings.get(draft_key)
        if settings.get(enabled_key) and draft and _draft_path_is_unusable(draft):
            return f"Draft model has no config.json: {draft}"
    # The adapter path is its own toggle, so the same rule checks it when named.
    adapter = settings.get("lora_adapter")
    if adapter and "lora_adapter" in touched:
        info = adapter_info(adapter)
        if info is None:
            return f"No LoRA adapter (adapter_config.json) at {adapter}"
        problem = info.problem
        if problem is None and entry is not None:
            problem = compatibility_problem(info, _model_config(entry))
        if problem:
            return f"LoRA adapter {adapter}: {problem}"
    return None


def _profile_draft_problem(mgr, model_id: str, settings: dict, exposed) -> str | None:
    """Check a profile's drafts in the state it will run with.

    An exposed profile is merged over the base model's settings at request
    time, so a draft it parks still loads when the base has the feature on.
    """
    merged = dict(settings)
    if exposed:
        base = mgr.get_settings(model_id).to_dict()
        merged = {**base, **filter_profile_fields(settings)}
    pool = _get_engine_pool()
    entry = pool.get_entry(model_id) if pool is not None else None
    return _draft_usability_problem(merged, set(settings), entry)


class ModelSettingsRequest(BaseModel):
    """Request model for updating per-model settings."""

    model_config = ConfigDict(extra="forbid")

    model_alias: str | None = None
    additional_aliases: list[str] | None = None
    model_type_override: str | None = None
    max_context_window: int | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0, le=1)
    presence_penalty: float | None = None
    force_sampling: bool | None = None
    max_tool_result_tokens: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    forced_ct_kwargs: list[str] | None = None
    ttl_seconds: int | None = None
    max_concurrent_requests: int | None = Field(default=None, ge=1)
    index_cache_freq: int | None = None
    enable_thinking: bool | None = None
    # Keep  thinking blocks in historical turns (None = auto, True when the
    # template supports it). Mirrors ModelSettings.preserve_thinking.
    preserve_thinking: bool | None = None
    cache_reasoning_output: bool | None = None
    qwen4_ple_ssd_offload: bool | None = None
    deepseek_v41_engram_ssd_offload: bool | None = None
    hy4_engram_ssd_offload: bool | None = None
    deepseek_v41_ced_prefill_enabled: bool | None = None
    prefill_helper_node_id: str | None = None
    prefill_helper_layers: int | None = None
    thinking_budget_enabled: bool | None = None
    thinking_budget_tokens: int | None = None
    gpu_power_limit_w: int | None = None
    mtp_adaptive_max_depth: int | None = None
    # Fixed Lightning MTP draft depth (None = adaptive).
    mtp_fixed_depth: int | None = None
    # Recast the checkpoint's bfloat16 leaves to float16 after load
    activation_fp16_enabled: bool | None = None
    # KV cache compression
    turboquant_kv_enabled: bool | None = None
    turboquant_kv_scheme: str | None = None
    turboquant_kv_bits: float | None = None
    turboquant_skip_last: bool | None = None
    # Private Qwen3.5/3.6/3.8 ANE/GPU fixed-shape prefill
    qwen35_ane_prefill_enabled: bool | None = None
    qwen35_ane_prefill_sequence_length: int | None = None
    qwen35_ane_prefill_tail_padding_min_tokens: int | None = None
    qwen35_ane_prefill_fraction: float | None = None
    qwen35_ane_prefill_shared_fraction: float | None = None
    qwen35_ane_prefill_fused_down: bool | None = None
    qwen35_ane_prefill_max_layers: int | None = None
    qwen35_ane_prefill_dual_ane: bool | None = None
    qwen35_ane_prefill_gdn: bool | None = None
    qwen35_ane_prefill_gdn_fraction: float | None = None
    qwen35_ane_prefill_gdn_max_layers: int | None = None
    qwen35_ane_prefill_cpu_enabled: bool | None = None
    qwen35_ane_prefill_cpu_fraction: float | None = None
    qwen35_ane_prefill_cpu_down_fraction: float | None = None
    qwen35_ane_prefill_cpu_gdn_fraction: float | None = None
    qwen35_ane_prefill_cpu_threads: int | None = None
    qwen35_ane_prefill_cpu_shared_resource: bool | None = None
    qwen35_ane_prefill_causal_pipeline: bool | None = None
    qwen35_ane_prefill_attn_mlp_fraction: float | None = None
    qwen35_ane_prefill_attn_q_gate: bool | None = None
    # A8 prefill (Qwen3.5/3.6/3.8, Qwen3.8 Flash-Next, DeepSeek V4.1, MiniMax M3)
    a8_prefill_enabled: bool | None = None
    a8_prefill_min_tokens: int | None = None
    # MoE expert offload (stream non-resident experts from the checkpoint)
    moe_expert_offload_enabled: bool | None = None
    moe_expert_offload_resident_fraction: float | None = None
    # SpecPrefill (experimental)
    specprefill_enabled: bool | None = None
    specprefill_draft_model: str | None = None
    specprefill_keep_pct: float | None = None
    specprefill_threshold: int | None = None
    # External engine (omlx/engine/splash.py); null runs the model in-process
    external_engine: str | None = None
    # DFlash (block diffusion speculative decoding)
    dflash_enabled: bool | None = None
    dflash_draft_model: str | None = None
    dflash_draft_quant_enabled: bool | None = None
    dflash_draft_quant_weight_bits: int | None = None
    dflash_draft_quant_group_size: int | None = None
    dflash_draft_window_size: int | None = None
    dflash_block_size: int | None = None
    dflash_verify_mode: str | None = None
    # Native MTP (mlx-lm PR 990 / PR 15 monkey-patch)
    mtp_enabled: bool | None = None
    # VLM MTP speculative decoding via external assistant drafter (mlx-vlm 191d7c8+)
    vlm_mtp_enabled: bool | None = None
    vlm_mtp_draft_model: str | None = None
    vlm_mtp_draft_block_size: int | None = None
    lora_adapter: str | None = None
    loopcd_enabled: bool | None = None
    loopcd_skip_thinking: bool | None = None
    reasoning_parser: str | None = None
    guided_grammar_enabled: bool | None = None
    guided_grammar: str | None = None
    is_pinned: bool | None = None
    is_default: bool | None = None
    is_hidden: bool | None = None
    is_favorite: bool | None = None
    # Security: per-model opt-in for trust_remote_code (issue #926)
    trust_remote_code: bool | None = None
    skip_vision_encoder: bool | None = None
    embedding_audio_enabled: bool | None = None
    embedding_audio_max_seconds: float | None = Field(default=None, gt=0)
    embedding_query_prompt: str | None = None
    embedding_document_prompt: str | None = None
    hot_cache_max_size: str | None = None  # None = global limit, "0" = off, "4GB"
    keep_hot_cache_on_unload: bool | None = None

    @field_validator("hot_cache_max_size")
    @classmethod
    def validate_hot_cache_max_size(cls, value: str | None) -> str | None:
        if value is not None:
            _parse_hot_cache_max_size(value)
        return value

    @field_validator("turboquant_kv_bits")
    @classmethod
    def validate_turboquant_bits(cls, value: float | None) -> float | None:
        if value is None or value == 0:
            return 4 if value == 0 else None
        if value not in (2, 2.5, 3, 3.5, 4, 6, 8):
            raise ValueError("turboquant_kv_bits must be 2, 2.5, 3, 3.5, 4, 6, or 8")
        return value

    @field_validator("gpu_power_limit_w")
    @classmethod
    def validate_gpu_power_limit(cls, value: int | None) -> int | None:
        # Profiles and templates reuse this model, so the range applies to them too.
        if value is None or value <= 0:
            return None
        if not gpu_power.MIN_WATTS <= value <= gpu_power.MAX_WATTS:
            raise ValueError(
                f"gpu_power_limit_w must be between {gpu_power.MIN_WATTS} and "
                f"{gpu_power.MAX_WATTS} W, or 0 to turn it off"
            )
        return value

    @field_validator("dflash_verify_mode")
    @classmethod
    def validate_dflash_verify_mode(cls, value: str | None) -> str | None:
        # Older clients may still send the removed "ddtree" mode.
        if value == "ddtree":
            return "adaptive"
        if value not in (None, "", "dflash", "adaptive", "off"):
            raise ValueError("dflash_verify_mode must be adaptive, dflash, or off")
        return value or None

    @field_validator("reasoning_parser")
    @classmethod
    def validate_reasoning_parser(cls, value: str | None) -> str | None:
        if not value:
            return None
        parsers = _grammar_parser_options()
        if parsers is None:
            logger.warning(
                "Cannot validate reasoning_parser %r: xgrammar unavailable", value
            )
        elif value not in {parser["value"] for parser in parsers}:
            raise ValueError(f"Unknown reasoning_parser: {value}")
        return value

    @field_validator(
        "specprefill_draft_model",
        "dflash_draft_model",
        "vlm_mtp_draft_model",
        "lora_adapter",
    )
    @classmethod
    def validate_draft_path(cls, value: str | None) -> str | None:
        # "" means "no draft"; usability depends on the feature toggle and on
        # the state a save leaves behind, so the routes check it through
        # _draft_usability_problem. Raising here would reject every
        # whole-payload save, including saves that never touch the draft
        # (#4217).
        return value or None


def _normalize_profile_settings(
    value: dict[str, Any] | None, *, universal: bool = False
) -> dict[str, Any] | None:
    if value is None:
        return None
    filter_fields = filter_universal_fields if universal else filter_profile_fields
    # Reuse the settings API's types and validators, preserving absent fields.
    request = ModelSettingsRequest.model_validate(filter_fields(value))
    return filter_fields(request.model_dump(exclude_unset=True))


class ApplyRecipeRequest(BaseModel):
    """Request model for applying a pasted settings recipe."""

    model_config = ConfigDict(extra="forbid")

    recipe: str = Field(..., max_length=9000)


class ApplyOptimalRequest(BaseModel):
    """Request model for applying one omlx.ai benchmark candidate."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str = Field(..., pattern=r"^[a-z0-9]{1,16}$")


class CreateProfileRequest(BaseModel):
    """Request body for creating a per-model profile."""

    name: str
    display_name: str
    api_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    also_save_as_template: bool = False
    source_template: str | None = None
    expose_as_model: bool = False

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value)


class UpdateProfileRequest(BaseModel):
    """Request body for updating/renaming a per-model profile."""

    new_name: str | None = None
    display_name: str | None = None
    api_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] | None = None
    source_template: str | None = None
    expose_as_model: bool | None = None
    also_save_as_template: bool = False

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value)


class CreateTemplateRequest(BaseModel):
    """Request body for creating a global template."""

    name: str
    display_name: str
    description: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value, universal=True)


class UpdateTemplateRequest(BaseModel):
    """Request body for updating/renaming a global template."""

    new_name: str | None = None
    display_name: str | None = None
    description: str | None = None
    settings: dict[str, Any] | None = None

    @field_validator("settings")
    @classmethod
    def normalize_settings(cls, value):
        return _normalize_profile_settings(value, universal=True)


_THEME_TOKEN = re.compile(r"[a-z][a-z0-9-]{0,47}")
_THEME_HEX = re.compile(r"#[0-9a-f]{6}")


class CustomThemeRequest(BaseModel):
    """Saved color token overrides for the light and dark web UI themes."""

    # omlx_web owns the token list and the contrast floor; check only the shape.
    light: dict[str, str] = Field(default_factory=dict, max_length=64)
    dark: dict[str, str] = Field(default_factory=dict, max_length=64)

    @field_validator("light", "dark")
    @classmethod
    def _opaque_hex(cls, colors: dict[str, str]) -> dict[str, str]:
        clean = {}
        for token, value in colors.items():
            color = value.strip().lower()
            if not _THEME_TOKEN.fullmatch(token) or not _THEME_HEX.fullmatch(color):
                raise ValueError(f"{token!r}: expected a token name and #rrggbb")
            clean[token] = color
        return clean


# Dashboard layout grid contract. Keep in sync with static/js/dashboard_layout.js.
DASHBOARD_COLUMNS = 24
DASHBOARD_BLOCK_MIN_W = 6
DASHBOARD_BLOCK_IDS = (
    "serving_stats",
    "usage_history",
    "active_models",
    "cache_observability",
    "api_endpoints",
    "applications",
    "engine_versions",
)
DASHBOARD_SERVING_TILE_IDS = (
    "requests",
    "prefill_tokens",
    "cached_tokens",
    "cache_efficiency",
    "generated_tokens",
)
DASHBOARD_SERVING_TILE_MAX = 4


def _default_serving_tiles() -> list[str]:
    return list(DASHBOARD_SERVING_TILE_IDS[:DASHBOARD_SERVING_TILE_MAX])


class DashboardLayoutBlock(BaseModel):
    """One placed dashboard block in grid units."""

    id: str
    x: int = Field(ge=0, lt=DASHBOARD_COLUMNS)
    y: int = Field(ge=0)
    w: int = Field(ge=DASHBOARD_BLOCK_MIN_W, le=DASHBOARD_COLUMNS)

    @model_validator(mode="after")
    def _fits_grid(self):
        if self.x + self.w > DASHBOARD_COLUMNS:
            raise ValueError(f"block {self.id!r} exceeds {DASHBOARD_COLUMNS} columns")
        return self


class DashboardLayoutRequest(BaseModel):
    """Saved dashboard block layout."""

    version: Literal[1] = 1
    width: Literal["default", "wide", "wider", "full"] = "default"
    blocks: list[DashboardLayoutBlock] = Field(default_factory=list)
    # Serving Stats tiles in left-to-right order.
    serving_stats_tiles: list[str] = Field(default_factory=_default_serving_tiles)

    @field_validator("blocks")
    @classmethod
    def _known_unique_blocks(cls, blocks):
        # Unknown ids are dropped for forward compatibility; duplicates keep
        # the first occurrence.
        seen: set[str] = set()
        kept = []
        for block in blocks:
            if block.id not in DASHBOARD_BLOCK_IDS or block.id in seen:
                continue
            seen.add(block.id)
            kept.append(block)
        return kept

    @field_validator("serving_stats_tiles")
    @classmethod
    def _known_unique_tiles(cls, tiles):
        kept = list(dict.fromkeys(t for t in tiles if t in DASHBOARD_SERVING_TILE_IDS))
        if len(kept) > DASHBOARD_SERVING_TILE_MAX:
            raise ValueError(
                f"at most {DASHBOARD_SERVING_TILE_MAX} serving stats tiles allowed"
            )
        return kept or _default_serving_tiles()


class GlobalSettingsRequest(BaseModel):
    """Request model for updating global server settings."""

    # Server settings
    host: str | None = None
    port: int | None = None
    log_level: str | None = None
    server_aliases: list[str] | None = None
    sse_keepalive_mode: str | None = None
    auto_start_on_launch: bool | None = None
    burst_decode_mode: str | None = None  # "off" / "light" / "balanced" / "aggressive"
    preserve_mid_system_cache: bool | None = None
    gpu_keep_warm_interval: float | None = None
    gpu_keep_warm_idle_window: float | None = None
    distributed_inference_enabled: bool | None = None
    max_audio_upload_size: str | None = None

    tls_enabled: bool | None = None
    tls_port: int | None = None
    tls_cert_file: str | None = None
    tls_key_file: str | None = None

    # Model settings
    model_dirs: list[str] | None = None
    model_dir: str | None = None  # Deprecated: kept for backward compatibility
    model_fallback: bool | None = None
    hide_helper_models: bool | None = None
    single_model_mode: bool | None = None

    # Memory enforcement
    memory_prefill_memory_guard: bool | None = None
    memory_guard_tier: str | None = (
        None  # "safe" / "balanced" / "aggressive" / "custom"
    )
    memory_guard_custom_ceiling_gb: float | None = (
        None  # only used when tier == "custom"
    )

    # Scheduler settings
    max_concurrent_requests: int | None = None
    embedding_batch_size: int | None = None
    chunked_prefill: bool | None = None
    prefill_priority: str | None = None  # "context" | "speed"
    concurrent_priority: ConcurrentPriority | None = None
    # Older on/off form of concurrent_priority.
    decode_fairness: bool | None = None

    # Cache settings
    cache_enabled: bool | None = None
    ssd_cache_dir: str | None = None
    ssd_cache_max_size: str | None = None
    hot_cache_only: bool | None = None
    cache_compression: bool | None = None
    hot_cache_write_through: bool | None = None
    ane_compile_cache: bool | None = None
    gdn_snapshot_storage: str | None = None
    gdn_ssd_split_enabled: bool | None = None
    gdn_ssd_pending_max_size: str | None = None
    gdn_sidecar_precision: str | None = None
    hot_cache_max_size: str | None = None  # "0" = disabled, "8GB", etc.
    hot_cache_mode: HotCacheMode | None = None
    initial_cache_blocks: int | None = None  # Starting blocks (requires restart)

    # MCP settings
    mcp_config: str | None = None
    mcp_expose_tools: bool | None = None

    # Usage history settings
    usage_history: bool | None = None

    save_logs_to_disk: bool | None = None

    # HuggingFace settings
    hf_endpoint: str | None = None
    hf_token: str | None = None
    hf_cache_enabled: bool | None = None

    # ModelScope settings
    ms_endpoint: str | None = None

    # Network settings
    network_http_proxy: str | None = None
    network_https_proxy: str | None = None
    network_no_proxy: str | None = None
    network_ca_bundle: str | None = None

    # Sampling defaults
    sampling_max_context_window: int | None = None
    sampling_max_context_window_policy: int | None = Field(default=None, ge=1)
    sampling_max_tokens: int | None = Field(default=None, ge=1)
    sampling_temperature: float | None = None
    sampling_top_p: float | None = None
    sampling_top_k: int | None = None
    sampling_repetition_penalty: float | None = Field(default=None, ge=0.0)

    # Claude Code settings
    claude_code_mode: str | None = None
    claude_code_opus_model: str | None = None
    claude_code_sonnet_model: str | None = None
    claude_code_haiku_model: str | None = None
    claude_code_desktop_enabled: bool | None = None
    # Side-effect flag for the Claude Desktop toggle: writing the user's
    # Claude Desktop JSON configs is a visible side effect, so the restart
    # of the Claude app is opt-in and never automatic.
    restart_desktop: bool = False

    # Other integrations settings
    integrations_copilot_model: str | None = None
    integrations_codex_model: str | None = None
    integrations_opencode_model: str | None = None
    integrations_openclaw_model: str | None = None
    integrations_hermes_model: str | None = None
    integrations_pi_model: str | None = None
    integrations_omp_model: str | None = None
    integrations_vibe_model: str | None = None
    integrations_dsh_model: str | None = None
    integrations_openclaw_tools_profile: (
        Literal["minimal", "coding", "messaging", "full"] | None
    ) = None
    markitdown_enabled: bool | None = None
    markitdown_expose_model: bool | None = None
    markitdown_max_file_size_mb: int | None = None
    markitdown_max_files_per_request: int | None = None
    markitdown_pdf_processing_engine: str | None = None
    macos_say_enabled: bool | None = None
    web_search_provider: str | None = None
    web_search_brave_api_key: str | None = None
    web_search_searxng_url: str | None = None
    web_search_ddgs_backends: str | None = None
    web_search_max_results: int | None = None
    web_search_content_mode: str | None = None
    web_search_content_truncate: bool | None = None
    web_search_content_max_chars: int | None = None
    # External engines: Splash. An empty path means automatic detection.
    splash_path: str | None = None
    splash_kv_format: str | None = None
    splash_activations: str | None = None
    splash_max_memory_gb: float | None = None
    splash_ssd_cache_gb: float | None = None
    splash_sparse_kv_memory_gb: float | None = None
    splash_ane_prefill: bool | None = None
    splash_max_concurrent_requests: int | None = None
    splash_strict_thinking: bool | None = None
    splash_exact_cached_states: bool | None = None
    transformers_engine_enabled: bool | None = None
    latest_transformers_enabled: bool | None = None

    # UI settings
    ui_language: str | None = None
    # Explicit null restores the default dashboard layout.
    ui_dashboard_layout: DashboardLayoutRequest | None = None
    # Explicit null restores the stock colors.
    ui_custom_theme: CustomThemeRequest | None = None

    # Idle timeout settings. null/0/"" disables the global fallback.
    idle_timeout_seconds: int | None = Field(default=None, ge=60)

    # Auth settings
    api_key: str | None = None
    skip_api_key_verification: bool | None = None
    allow_unauthenticated_inference: bool | None = None

    @field_validator("idle_timeout_seconds", mode="before")
    @classmethod
    def _normalize_idle_timeout(cls, v):
        if v == "":
            return None
        if isinstance(v, int) and not isinstance(v, bool) and v == 0:
            return None
        return v


class HFDownloadRequest(BaseModel):
    """Request model for starting a HuggingFace model download."""

    repo_id: str
    hf_token: str = ""
    files: list[str] | None = None


class HFUpdateCheckRequest(BaseModel):
    """Request model for checking downloaded models for Hub updates."""

    repo_ids: list[str]
    hf_token: str = ""


class HFRetryRequest(BaseModel):
    """Request model for retrying a HuggingFace model download."""

    hf_token: str = ""


class MSDownloadRequest(BaseModel):
    """Request model for starting a ModelScope model download."""

    model_id: str
    ms_token: str = ""


class MSRetryRequest(BaseModel):
    """Request model for retrying a ModelScope model download."""

    ms_token: str = ""


class OQStartRequest(BaseModel):
    """Request model for starting an oQ quantization task."""

    model_path: str
    oq_level: float
    group_size: int = 64
    sensitivity_model_path: str = ""
    text_only: bool = False
    dtype: str = "bfloat16"
    preserve_mtp: bool = False
    auto_proxy_sensitivity: bool = True
    enhanced: bool = False
    imatrix_cache_path: str = ""
    imatrix_reuse_cache: bool = True
    imatrix_strict: bool = False
    imatrix_num_samples: int = 128
    imatrix_seq_length: int = 512
    mtp_assistant_model_path: str = ""
    preserve_ngram_table: bool = False
    hadamard: bool = False
    search_helpers: list[str] = []


class HFUploadRequest(BaseModel):
    """Request model for starting a HuggingFace upload task."""

    model_path: str
    repo_id: str
    hf_token: str = ""
    readme_source_path: str = ""
    auto_readme: bool = True
    redownload_notice: bool = False
    private: bool = False


class HFValidateTokenRequest(BaseModel):
    """Request model for validating a HuggingFace token."""

    hf_token: str = ""


# =============================================================================
# Runtime Settings Application Functions
# =============================================================================


def _format_cache_size(size_bytes: int) -> str:
    """Format cache size in bytes to human-readable string (e.g., '100GB')."""
    gb = size_bytes / (1024**3)
    if gb >= 1:
        return f"{gb:.0f}GB"
    mb = size_bytes / (1024**2)
    return f"{mb:.0f}MB"


def _parse_hot_cache_max_size(value: str) -> int:
    """Parse hot cache max size. Hot cache does not support an auto sentinel."""
    from ..config import parse_size

    normalized = value.strip()
    if normalized.lower() == "auto":
        raise ValueError(
            "Invalid hot_cache_max_size: 'auto' is not supported; "
            "use '0' to disable or a size like '8GB'"
        )

    try:
        size = parse_size(normalized)
    except ValueError as exc:
        raise ValueError(f"Invalid hot_cache_max_size: {exc}") from exc

    if size < 0:
        raise ValueError(
            "Invalid hot_cache_max_size: must be '0' to disable "
            "or a non-negative size"
        )
    return size


_PAROQUANT_REASON = "Not supported on paroquant models yet (compatibility not verified)"


_OQH_PREFILL_REASON = (
    "ANE prefill does not read oQh weights, and A8 prefill reads only dense "
    "oQh version 2 builds."
)


def _paroquant_compat_for_model(model_info: dict) -> tuple[bool, str]:
    """Detect whether a model is paroquant-quantized.

    Returns ``(is_paroquant, reason)``. ``is_paroquant`` is True iff
    ``config.json`` declares ``quantization_config.quant_method == "paroquant"``.
    Reason is the user-facing string surfaced as a tooltip/banner on the
    admin model settings modal when paroquant gates an experimental toggle.
    """
    import json
    from pathlib import Path

    model_path = model_info.get("model_path") or ""
    if not model_path:
        return False, ""
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return False, ""
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return False, ""
    qcfg = cfg.get("quantization_config") or {}
    method = (qcfg.get("quant_method") or "").lower()
    if method == "paroquant":
        return True, _PAROQUANT_REASON
    return False, ""


# ParoQuant targets whose rotated layers are checked on the DFlash verify path.
_PAROQUANT_DFLASH_MODEL_TYPES = {"qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"}


def _dflash_compat_for_model(model_info: dict) -> tuple[bool, str]:
    """Resolve dflash compatibility for an engine_pool model dict."""
    model_type = model_info.get("config_model_type")
    is_paro, paro_reason = _paroquant_compat_for_model(model_info)
    if is_paro and model_type not in _PAROQUANT_DFLASH_MODEL_TYPES:
        return False, paro_reason
    return dflash_compatibility(model_type, model_info.get("engine_type"))


def _is_dflash_draft_model(model_info: dict) -> bool:
    if not model_info.get("is_helper"):
        return False
    try:
        config = json.loads(
            (Path(model_info.get("model_path") or "") / "config.json").read_text()
        )
    except (OSError, ValueError):
        return False
    return is_dflash_draft_config(config)


def _vision_weight_size(model_info: dict) -> int:
    text_only_size = model_info.get("text_only_size")
    return model_info["estimated_size"] - text_only_size if text_only_size else 0


def _external_engines_for_model(engine_pool, model_info: dict, settings) -> list[dict]:
    """Each external engine and whether it can serve this model."""
    engine_type = model_info.get("engine_type")
    if engine_type not in TRANSFORMERS_ENGINE_TYPES or model_info.get("is_helper"):
        return []
    global_settings = _get_global_settings()
    reason = transformers_engine_problem(
        engine_type,
        bool(
            global_settings
            and global_settings.integrations.transformers_engine_enabled
        ),
        model_info["model_path"],
    )
    engines = [
        {
            "id": TRANSFORMERS_ENGINE,
            "label": "Transformers",
            "compatible": not reason,
            "reason": reason,
            "note": (
                "" if reason else transformers_engine_note(model_info["model_path"])
            ),
            "draft_repo": None,
        }
    ]
    if engine_type not in ("batched", "vlm"):
        return engines
    target, reason = engine_pool.splash_target(model_info["id"], settings)
    draft_repo = (
        engine_pool.splash_draft_to_download(model_info["id"], settings)
        if target is None
        else None
    )
    return [
        {
            "id": engine_id,
            "label": label,
            "compatible": target is not None,
            "reason": reason,
            # The draft the engine needs that a download provides.
            "draft_repo": draft_repo,
            "vision_encoder_bytes": _vision_weight_size(model_info),
        }
        for engine_id, label in EXTERNAL_ENGINES.items()
    ] + engines


def _entry_is_diffusion_model(entry) -> bool:
    model_type = (getattr(entry, "config_model_type", None) or "").lower()
    return model_type.replace("-", "_") == "diffusion_gemma"


def _sanitize_diffusion_settings_dict(settings: dict) -> None:
    """Clear unsupported diffusion-lane settings before ModelSettings parsing.

    Tool-calling settings (``max_tool_result_tokens``) are intentionally NOT
    cleared: tool calling is prompt-driven plus output parsing and works on
    the diffusion lane when a tool parser matches the chat template.
    """
    unsupported_none_fields = (
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "presence_penalty",
        "enable_thinking",
        "preserve_thinking",
        "thinking_budget_tokens",
        "reasoning_parser",
        "guided_grammar",
        "index_cache_freq",
        "specprefill_draft_model",
        "specprefill_keep_pct",
        "specprefill_threshold",
        "dflash_draft_model",
        "dflash_draft_quant_enabled",
        "dflash_draft_quant_weight_bits",
        "dflash_draft_quant_group_size",
        "dflash_draft_window_size",
        "dflash_block_size",
        "dflash_verify_mode",
        "vlm_mtp_draft_model",
        "vlm_mtp_draft_block_size",
        "lora_adapter",
    )
    for key in unsupported_none_fields:
        settings[key] = None

    settings["force_sampling"] = False
    settings["thinking_budget_enabled"] = False
    settings["guided_grammar_enabled"] = False
    settings["turboquant_kv_enabled"] = False
    settings["turboquant_kv_scheme"] = "turboquant"
    settings["turboquant_kv_bits"] = 4
    settings["turboquant_skip_last"] = True
    settings["moe_expert_offload_enabled"] = False
    settings["moe_expert_offload_resident_fraction"] = 0.25
    settings["specprefill_enabled"] = False
    settings["external_engine"] = None
    settings["dflash_enabled"] = False
    settings["mtp_enabled"] = False
    settings["vlm_mtp_enabled"] = False

    unsupported_ct_kwargs = {
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
    }
    kwargs = settings.get("chat_template_kwargs")
    if kwargs:
        filtered_kwargs = {
            k: v for k, v in kwargs.items() if k not in unsupported_ct_kwargs
        }
        settings["chat_template_kwargs"] = filtered_kwargs or None
    forced = settings.get("forced_ct_kwargs")
    if forced:
        allowed = set(settings.get("chat_template_kwargs") or {})
        filtered_forced = [
            k for k in forced if k not in unsupported_ct_kwargs and k in allowed
        ]
        settings["forced_ct_kwargs"] = filtered_forced or None


def _sanitize_diffusion_model_settings(settings) -> None:
    """Clear settings that the serial diffusion lane does not implement.

    ``max_tool_result_tokens`` is intentionally preserved — tool calling
    works on the diffusion lane (prompt-driven + output parsing).
    """
    settings.top_p = None
    settings.top_k = None
    settings.min_p = None
    settings.repetition_penalty = None
    settings.presence_penalty = None
    settings.force_sampling = False
    settings.enable_thinking = None
    settings.preserve_thinking = None
    settings.thinking_budget_enabled = False
    settings.thinking_budget_tokens = None
    settings.reasoning_parser = None
    settings.guided_grammar_enabled = False
    settings.guided_grammar = None

    unsupported_ct_kwargs = {
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
    }
    if settings.chat_template_kwargs:
        filtered_kwargs = {
            k: v
            for k, v in settings.chat_template_kwargs.items()
            if k not in unsupported_ct_kwargs
        }
        settings.chat_template_kwargs = filtered_kwargs or None
    if settings.forced_ct_kwargs:
        allowed = set(settings.chat_template_kwargs or {})
        filtered_forced = [
            k
            for k in settings.forced_ct_kwargs
            if k not in unsupported_ct_kwargs and k in allowed
        ]
        settings.forced_ct_kwargs = filtered_forced or None

    settings.index_cache_freq = None
    settings.turboquant_kv_enabled = False
    settings.turboquant_kv_scheme = "turboquant"
    settings.turboquant_kv_bits = 4
    settings.turboquant_skip_last = True
    settings.moe_expert_offload_enabled = False
    settings.moe_expert_offload_resident_fraction = 0.25
    settings.specprefill_enabled = False
    settings.specprefill_draft_model = None
    settings.specprefill_keep_pct = None
    settings.specprefill_threshold = None
    settings.dflash_enabled = False
    settings.dflash_draft_model = None
    settings.dflash_draft_quant_enabled = None
    settings.dflash_draft_quant_weight_bits = None
    settings.dflash_draft_quant_group_size = None
    settings.dflash_draft_window_size = None
    settings.dflash_block_size = None
    settings.dflash_verify_mode = None
    settings.mtp_enabled = False
    settings.vlm_mtp_enabled = False
    settings.vlm_mtp_draft_model = None
    settings.vlm_mtp_draft_block_size = None


_MTP_EXTERNAL_ENGINE_REASON = (
    "MTP is not used when an external engine serves this model"
)


def _mtp_compat_for_model(
    model_info: dict, external_engine: str | None = None
) -> tuple[bool, str]:
    """Mirror of ``_dflash_compat_for_model`` for the native MTP toggle.

    Returns ``(compatible, reason)``. Reason is empty on success and
    suitable for surfacing to users (admin UI shows it under the toggle).

    ``external_engine`` is the engine that serves the model, if its settings
    pick one. Lightning MTP runs in this process, so the external engine's own
    speculation is used instead and the head is never read (issue #5146).

    The check is conservative: even when the config declares MTP layers
    we also peek at the safetensors weight index to verify that the
    converter actually preserved the MTP tensors, using the loader's
    ``_checkpoint_has_mtp_weights`` so native nextn layouts
    (``model.layers.<num_hidden_layers + i>.*``, e.g. GLM-5.2) count as
    present (issue #2326). Qwen4-Exp uses its narrower runtime detector,
    which accepts only embedded ``mtp.*`` tensors. Default mlx-lm converters
    strip ``mtp.*``; PR 990 ships a separate path that keeps them.
    """
    import json
    from pathlib import Path

    from ..utils.model_loading import (
        _checkpoint_has_mtp_weights,
        _has_mtp_heads,
        _is_mtp_compatible,
    )

    if external_engine:
        return False, _MTP_EXTERNAL_ENGINE_REASON

    is_paro, paro_reason = _paroquant_compat_for_model(model_info)
    if is_paro:
        return False, paro_reason

    model_path = model_info.get("model_path") or ""
    if not model_path:
        return False, "model_path missing"
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.exists():
        return False, "config.json not found"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as e:
        return False, f"failed to read config: {e}"
    model_type = cfg.get("model_type")
    if is_ling_dspark_target(cfg):
        if ling_dspark_weights(model_path, cfg) is not None:
            return True, ""
        return False, "Ling 3.3 Flash requires a compatible BF16 draft in dspark/"
    if model_type in ("minimax_m3", "minimax_m3_vl"):
        # MiniMax M3.1 ships its DSpark draft in a dspark/ folder instead of
        # declaring MTP heads in the target config.
        from ..patches.minimax_m3_dspark import bundled_dspark_path

        if bundled_dspark_path(model_path) is not None:
            return True, ""
        return False, "MiniMax checkpoint has no bundled dspark/ draft"
    if model_type in INKLING2_MODEL_TYPES:
        from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

        if bundled_inkling2_dspark_path(model_path) is not None:
            return True, ""
        return False, "Inkling 2 checkpoint has no bundled mtp.safetensors draft"
    if not _has_mtp_heads(cfg):
        return False, "model has no MTP heads in config"
    # qwen4_exp (Qwen3.8 Flash Next) attaches its Lightning MTP head through
    # the dedicated VLM path in omlx.utils.model_loading (vendored mlx-vlm
    # qwen4_exp model + mlx_lm_mtp dispatch patch) and never goes through the
    # mlx-lm ``_is_mtp_compatible`` whitelist, which gates the generic
    # text-model patch. Mirroring the runtime, the admin gate accepts
    # qwen4_exp and relies on the embedded ``mtp.*`` weight check below —
    # the same condition the runtime path uses.
    if not is_qwen4_exp_model_type(model_type) and not _is_mtp_compatible(
        cfg, model_type
    ):
        return False, (
            f"model_type={model_type!r} is not on the MTP whitelist "
            "(supported: qwen3_5*, qwen3_6*, deepseek_v4*, glm_moe_dsa, "
            "gemma4, gemma4_unified)"
        )
    if not _checkpoint_has_mtp_weights(model_path):
        from ..oq import _resolve_mtplx_sidecar

        if _resolve_mtplx_sidecar(Path(model_path), cfg) is not None:
            # The dashboard keys the one-click import button off this
            # "MTPLX side-car" marker (models.js).
            return False, (
                "MTPLX side-car detected but not imported. Import it to "
                "merge the MTP head into the checkpoint index."
            )
        if is_qwen4_exp_model_type(model_type):
            return False, (
                "Qwen4-Exp Lightning MTP requires embedded mtp.* tensors; "
                "native nextn layers are not supported by its dedicated runtime."
            )
        return False, (
            "Config declares MTP layers but the weight files contain neither "
            "mtp.* tensors nor native nextn layers. Re-convert from HF with a "
            "converter that preserves MTP weights."
        )
    return True, ""


def _apply_log_level_runtime(level: str) -> None:
    """Apply log level change at runtime to all oMLX loggers and handlers."""
    level_name = level.upper()
    log_level = (
        5 if level_name == "TRACE" else getattr(logging, level_name, logging.INFO)
    )

    # Update root logger level and all its handlers
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    for handler in root_logger.handlers:
        if is_console_handler(handler):
            handler.setLevel(console_log_level(log_level))
        else:
            handler.setLevel(log_level)

    # Update omlx-related loggers
    omlx_loggers = [
        "omlx",
        "omlx.scheduler",
        "omlx.paged_ssd_cache",
        "omlx.memory_monitor",
        "omlx.paged_cache",
        "omlx.prefix_cache",
        "omlx.engine_pool",
        "omlx.model_discovery",
        "omlx.engine_core",
        "omlx.engine",
        "omlx.server",
        "omlx.admin",
    ]

    for logger_name in omlx_loggers:
        logging.getLogger(logger_name).setLevel(log_level)

    # Also update uvicorn logger
    logging.getLogger("uvicorn").setLevel(log_level)
    logging.getLogger("uvicorn.access").setLevel(log_level)


async def _apply_model_dirs_runtime(
    model_dirs: list[str], *, writable: bool = True
) -> tuple[bool, str, InitialSettingsResult]:
    """
    Apply model directories change at runtime by re-scanning models.

    This will:
    1. Validate all directories
    2. Unload all currently loaded models
    3. Clear the entries dictionary
    4. Re-discover models from the new directories
    """
    from ..server import _select_default_model, _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized", InitialSettingsResult([], [])

    if not model_dirs:
        return (
            False,
            "At least one model directory is required",
            InitialSettingsResult([], []),
        )

    primary_path = resolve_model_dir(model_dirs[0])
    dir_error = (
        model_directory_write_error(primary_path, create=True)
        if writable or not os.path.exists(primary_path)
        else model_directory_access_error(primary_path)
    )
    if dir_error is not None:
        return False, dir_error, InitialSettingsResult([], [])

    active_model_dirs = [str(primary_path)]
    for model_dir in model_dirs[1:]:
        model_path = resolve_model_dir(model_dir)
        access_error = model_directory_access_error(model_path)
        if access_error is not None:
            logger.warning(
                "Skipping inaccessible model directory during runtime reload: %s",
                access_error,
            )
            continue
        active_model_dirs.append(str(model_path))

    pool = _server_state.engine_pool

    # Get pinned models from settings_manager
    pinned_models = []
    if _server_state.settings_manager is not None:
        pinned_models = _server_state.settings_manager.get_pinned_model_ids()

    # Unload all loaded models
    loaded_models = pool.get_loaded_model_ids()
    for model_id in loaded_models:
        try:
            await pool._unload_engine(model_id)
        except Exception as e:
            logger.warning(f"Error unloading {model_id}: {e}")

    # Clear entries
    had_models = bool(pool.get_model_ids())
    pool._entries.clear()
    pool._current_model_memory = 0

    # Update downloader model directories
    global _hf_downloader, _ms_downloader, _oq_manager, _hf_uploader
    primary_dir = str(primary_path)
    if _hf_downloader is not None:
        _hf_downloader.update_model_dir(primary_dir)
    if _ms_downloader is not None:
        _ms_downloader.update_model_dir(primary_dir)

    # Update components that scan all model directories
    if _oq_manager is not None:
        _oq_manager.update_model_dirs(active_model_dirs)
    if _hf_uploader is not None:
        _hf_uploader.update_model_dirs(active_model_dirs)

    # Re-discover models from new directories
    settings_result = InitialSettingsResult([], [])
    try:
        pool.discover_models(active_model_dirs, pinned_models)
        if _server_state.settings_manager is not None:
            settings_result = pool.apply_settings_overrides(
                _server_state.settings_manager
            )
    except Exception as e:
        return False, f"Failed to discover models: {e}", settings_result

    _select_default_model(pool, had_models=had_models)

    dir_count = len(active_model_dirs)
    return (
        True,
        f"Re-discovered {pool.model_count} models "
        f"from {dir_count} director{'ies' if dir_count > 1 else 'y'}",
        settings_result,
    )


async def _reload_models() -> tuple[bool, str, InitialSettingsResult]:
    """
    Reload models: re-read model_settings.json, re-scan dirs, re-apply overrides,
    and preload pinned models.

    This does NOT re-read settings.json (global settings). It only refreshes
    the model inventory and per-model settings.
    """
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized", InitialSettingsResult([], [])

    global_settings = _get_global_settings()
    if global_settings is None:
        return False, "Global settings not initialized", InitialSettingsResult([], [])

    # Re-read model_settings.json from disk
    settings_manager = _get_settings_manager()
    if settings_manager is not None:
        settings_manager._load()

    # Get current effective model dirs from global settings
    model_dirs = [str(d) for d in global_settings.get_effective_model_dirs()]

    # Unload all, re-discover, re-apply overrides
    success, msg, settings_result = await _apply_model_dirs_runtime(
        model_dirs, writable=False
    )
    if not success:
        return False, msg, settings_result

    # Preload pinned models
    pool = _server_state.engine_pool
    if pool is not None:
        await pool.preload_pinned_models()

    return True, msg, settings_result


async def _apply_memory_guard_tier_runtime(
    tier: str | None = None,
    custom_ceiling_gb: float | None = None,
) -> tuple[bool, str]:
    """
    Apply memory_guard_tier (and optionally custom ceiling) at runtime.

    Pushes both values into the running ProcessMemoryEnforcer, which
    recomputes static + dynamic ceilings on its next propagation tick.
    `tier` and `custom_ceiling_gb` can be passed together (Custom tier
    save) or independently.

    Returns:
        Tuple of (success, message)
    """
    from ..server import _server_state
    from ..settings import VALID_MEMORY_GUARD_TIERS

    enforcer = _server_state.process_memory_enforcer
    if enforcer is None:
        return False, "Process memory enforcer not initialized"

    changes = []
    if tier is not None:
        value = tier.strip().lower()
        if value not in VALID_MEMORY_GUARD_TIERS:
            return False, (
                f"Invalid memory_guard_tier: '{tier}' "
                f"(must be one of {sorted(VALID_MEMORY_GUARD_TIERS)})"
            )
        old_tier = enforcer.memory_guard_tier
        enforcer.memory_guard_tier = value
        changes.append(f"tier: {old_tier} -> {value}")
    if custom_ceiling_gb is not None:
        new_bytes = max(0, int(float(custom_ceiling_gb) * 1024**3))
        enforcer.memory_guard_custom_ceiling_bytes = new_bytes
        changes.append(f"custom_ceiling: {custom_ceiling_gb} GB")
    if not changes:
        return True, "(no change)"
    return True, "Memory guard updated — " + ", ".join(changes)


async def _apply_cache_settings_runtime(
    enabled: bool | None,
    global_settings,
    hot_cache_max_size: str | None = None,
) -> tuple[bool, str]:
    """
    Apply cache settings at runtime.

    Updates the scheduler_config and unloads all models so they
    will use the new cache settings when reloaded.

    Returns:
        Tuple of (success, message)
    """
    from ..config import parse_size
    from ..server import _server_state

    if _server_state.engine_pool is None:
        return False, "Engine pool not initialized"

    pool = _server_state.engine_pool

    # These settings all affect objects constructed with each scheduler. Keep
    # the pool template synchronized before unloading existing engines.
    pool._scheduler_config.hot_cache_only = global_settings.cache.hot_cache_only
    pool._scheduler_config.cache_compression = (
        global_settings.cache.cache_compression
    )
    pool._scheduler_config.hot_cache_write_through = (
        global_settings.cache.hot_cache_write_through
    )
    pool._scheduler_config.gdn_ssd_split_enabled = (
        global_settings.cache.get_gdn_ssd_split_enabled()
    )
    pool._scheduler_config.gdn_ssd_pending_max_bytes = parse_size(
        global_settings.cache.gdn_ssd_pending_max_size
    )
    pool._scheduler_config.gdn_sidecar_state_dtype = (
        global_settings.cache.gdn_sidecar_state_dtype
    )
    pool._scheduler_config.initial_cache_blocks = (
        global_settings.cache.initial_cache_blocks
    )

    # Update scheduler config based on cache settings
    if (
        enabled is False
        or (enabled is None and not global_settings.cache.enabled)
        or global_settings.cache.is_ssd_cache_dir_unavailable()
    ):
        pool._scheduler_config.paged_ssd_cache_dir = None
        pool._scheduler_config.paged_ssd_cache_max_size = 0
    else:
        # global_settings already holds the requested dir and size.
        cache_cfg = global_settings.cache
        pool._scheduler_config.paged_ssd_cache_dir = str(
            cache_cfg.get_ssd_cache_dir(global_settings.base_path)
        )
        pool._scheduler_config.paged_ssd_cache_max_size = (
            cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        )
        pool._scheduler_config.paged_ssd_cache_auto_size = (
            cache_cfg.ssd_cache_max_size.lower() == "auto"
        )

    # Apply hot cache max size
    if hot_cache_max_size is not None:
        hot_bytes = _parse_hot_cache_max_size(hot_cache_max_size)
        old_hot = pool._scheduler_config.hot_cache_max_size
        pool._scheduler_config.hot_cache_max_size = hot_bytes
        if hot_bytes != old_hot:
            from ..utils.formatting import format_bytes

            old_str = "Off" if old_hot == 0 else format_bytes(old_hot)
            new_str = "Off" if hot_bytes == 0 else format_bytes(hot_bytes)
            logger.info(f"Hot cache max size changed: {old_str} -> {new_str}")
    elif global_settings.cache.hot_cache_max_size:
        pool._scheduler_config.hot_cache_max_size = (
            global_settings.cache.get_hot_cache_max_size_bytes()
        )
    pool._scheduler_config.hot_cache_mode = global_settings.cache.hot_cache_mode

    # Unload all loaded models so they use new config when reloaded. Their hot
    # caches stay counted in the old budget until they are gone, and the lock
    # keeps a new load from starting on it.
    async with pool._lock:
        loaded_models = pool.get_loaded_model_ids()
        for model_id in loaded_models:
            try:
                await pool._unload_engine(model_id)
            except Exception as e:
                logger.warning(f"Error unloading {model_id}: {e}")
        await asyncio.to_thread(pool.close_kept_caches)
        pool.configure_hot_cache_budget()

    return True, f"Cache settings updated. Unloaded {len(loaded_models)} models."


def _apply_sampling_settings_runtime(
    max_context_window: int | None,
    max_context_window_policy: int | None,
    max_context_window_policy_set: bool,
    max_tokens: int | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    repetition_penalty: float | None = None,
) -> tuple[bool, str]:
    """
    Apply sampling default settings at runtime.

    Updates _server_state.sampling which is used for all new API requests.

    Returns:
        Tuple of (success, message)
    """
    from ..server import _server_state

    changes = []

    if max_context_window is not None:
        _server_state.sampling.max_context_window = max_context_window
        changes.append(f"max_context_window={max_context_window}")

    if max_context_window_policy_set:
        _server_state.sampling.max_context_window_policy = max_context_window_policy
        changes.append(f"max_context_window_policy={max_context_window_policy}")

    if max_tokens is not None:
        _server_state.sampling.max_tokens = max_tokens
        changes.append(f"max_tokens={max_tokens}")

    if temperature is not None:
        _server_state.sampling.temperature = temperature
        changes.append(f"temperature={temperature}")

    if top_p is not None:
        _server_state.sampling.top_p = top_p
        changes.append(f"top_p={top_p}")

    if top_k is not None:
        _server_state.sampling.top_k = top_k
        changes.append(f"top_k={top_k}")

    if repetition_penalty is not None:
        _server_state.sampling.repetition_penalty = repetition_penalty
        changes.append(f"repetition_penalty={repetition_penalty}")

    if changes:
        return True, f"Sampling defaults updated: {', '.join(changes)}"
    return True, "No sampling changes"


# =============================================================================
# Router
# =============================================================================

router = APIRouter(prefix="/admin", tags=["admin"])


# =============================================================================
# State Getters (set by server.py)
# =============================================================================

_get_server_state = None
_get_engine_pool = None
_get_settings_manager = None
_get_global_settings = None
_hf_downloader = None
_ms_downloader = None
_oq_manager = None
_hf_uploader = None

# One save at a time: _save_data writes through a pid-named temp file.
_settings_save_lock = asyncio.Lock()


async def _save_global_settings_async(global_settings) -> None:
    """Persist global settings off the event loop, serialized."""
    async with _settings_save_lock:
        await asyncio.to_thread(global_settings.save)


def set_admin_getters(
    state_getter,
    pool_getter,
    settings_manager_getter,
    global_settings_getter,
):
    """
    Set the getter functions for accessing server state.

    This function must be called during server initialization to provide
    access to the server state objects.

    Args:
        state_getter: Function that returns the ServerState instance.
        pool_getter: Function that returns the EnginePool instance.
        settings_manager_getter: Function that returns the ModelSettingsManager.
        global_settings_getter: Function that returns the GlobalSettings.
    """
    global _get_server_state, _get_engine_pool, _get_settings_manager, _get_global_settings
    _get_server_state = state_getter
    _get_engine_pool = pool_getter
    _get_settings_manager = settings_manager_getter
    _get_global_settings = global_settings_getter


def set_hf_downloader(downloader):
    """Set the HFDownloader instance for admin routes.

    Args:
        downloader: HFDownloader instance created during server initialization.
    """
    global _hf_downloader
    _hf_downloader = downloader


def set_ms_downloader(downloader):
    """Set the MSDownloader instance for admin routes.

    Args:
        downloader: MSDownloader instance created during server initialization.
    """
    global _ms_downloader
    _ms_downloader = downloader


def set_oq_manager(manager):
    """Set the OQManager instance for admin routes.

    Args:
        manager: OQManager instance created during server initialization.
    """
    global _oq_manager
    _oq_manager = manager


def set_hf_uploader(uploader):
    """Set the HFUploader instance for admin routes.

    Args:
        uploader: HFUploader instance created during server initialization.
    """
    global _hf_uploader
    _hf_uploader = uploader


# =============================================================================
# Helper Functions
# =============================================================================


def _active_bind_host(global_settings) -> str:
    """Return the bind address in use until the next server restart."""

    server_state = _get_server_state() if _get_server_state is not None else None
    active_host = (
        getattr(server_state, "bind_host", None)
        if getattr(server_state, "global_settings", None) is global_settings
        else None
    )
    return active_host or global_settings.server.host


def is_admin_request(request: Request) -> bool:
    """Return whether a browser request can open admin pages without login."""
    if verify_session(request):
        return True
    global_settings = _get_global_settings()
    return bool(
        global_settings is not None
        and global_settings.auth.skip_api_key_verification
        and is_loopback_bind(_active_bind_host(global_settings))
        and is_local_origin(request)
    )


def configured_api_key() -> str | None:
    """Return the main API key, or None when none is configured."""
    global_settings = _get_global_settings()
    return global_settings.auth.api_key if global_settings else None


def configured_ui_language() -> str:
    """Return the dashboard language, or English when settings are unavailable."""
    try:
        settings = _get_global_settings() if _get_global_settings else None
        if settings:
            return settings.ui.language
    except Exception:
        pass
    return "en"


def configured_custom_theme() -> dict[str, dict[str, str]] | None:
    """Return the saved web UI color overrides, or None for the stock colors."""
    try:
        settings = _get_global_settings() if _get_global_settings else None
        if settings:
            return settings.ui.custom_theme
    except Exception:
        pass
    return None


def format_size(size_bytes: int) -> str:
    """
    Format a byte size as a human-readable string.

    Args:
        size_bytes: Size in bytes.

    Returns:
        Human-readable string (e.g., "1.5 GB").
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    elif size_bytes < 1024**4:
        return f"{size_bytes / 1024**3:.2f} GB"
    else:
        return f"{size_bytes / 1024**4:.2f} TB"


def get_ssd_disk_info(cache_dir: str) -> dict:
    """
    Get disk information for the SSD cache directory.

    Returns:
        Dictionary with total_bytes, total_formatted.
    """
    try:
        check_path = Path(cache_dir).expanduser().resolve()
        while not check_path.exists() and check_path.parent != check_path:
            check_path = check_path.parent
        stat = shutil.disk_usage(check_path)
        return {
            "total_bytes": stat.total,
            "total_formatted": format_size(stat.total),
        }
    except Exception as e:
        logger.warning(f"Failed to get disk info for {cache_dir}: {e}")
        return {
            "total_bytes": 0,
            "total_formatted": "Unknown",
        }


def get_system_memory_info() -> dict:
    """
    Get system memory information.

    Returns:
        Dictionary with total_bytes, total_formatted, auto_limit_bytes,
        and auto_limit_formatted (80% of total).
    """
    try:
        from ..utils import psutil_compat

        total_bytes = int(psutil_compat.get_total_memory())
    except Exception:
        total_bytes = 0

    auto_limit_bytes = int(total_bytes * 0.8)

    # Live values so the admin UI can preview the actual hard ceiling for any
    # tier (static_ceiling + dynamic_ceiling depend on these). Read on each
    # call — never cached.
    try:
        from ..utils import psutil_compat

        available_bytes = int(psutil_compat.virtual_memory().available)
    except Exception:
        available_bytes = 0
    try:
        from ..utils.proc_memory import get_phys_footprint

        omlx_phys_footprint_bytes = int(get_phys_footprint())
    except Exception:
        omlx_phys_footprint_bytes = 0

    # Effective Metal cap = sysctl iogpu.wired_limit_mb when set, else
    # Apple's max_recommended_working_set_size (~75% of RAM). The admin UI
    # compares this against the value oMLX wanted at start (static
    # ceiling) and warns when the cap is below the request.
    try:
        from ..process_memory_enforcer import get_effective_metal_cap_bytes

        iogpu_wired_limit_bytes = int(get_effective_metal_cap_bytes())
    except Exception:
        iogpu_wired_limit_bytes = 0
    omlx_wired_limit_request_bytes = 0
    try:
        from ..server import _server_state

        enforcer = getattr(_server_state, "process_memory_enforcer", None)
        if enforcer is not None:
            omlx_wired_limit_request_bytes = int(
                getattr(enforcer, "_metal_wired_limit_request", 0) or 0
            )
    except Exception:
        pass

    # Live macOS vm_stat layers so the admin dashboard can preview the
    # tier-aware ceiling (free + inactive + active * ratio). Zero on
    # non-macOS / call failure — JS falls back to available_bytes.
    free_memory_bytes = 0
    inactive_memory_bytes = 0
    active_memory_bytes = 0
    try:
        from ..utils import psutil_compat

        vm = psutil_compat.get_macos_vm_stats()
        if vm is not None:
            free_memory_bytes = int(vm.get("free", 0))
            inactive_memory_bytes = int(vm.get("inactive", 0))
            active_memory_bytes = int(vm.get("active", 0))
    except Exception:
        pass

    try:
        from ..process_memory_enforcer import preview_tier_ceilings

        memory_guard_preview = preview_tier_ceilings()
    except Exception:
        memory_guard_preview = {}

    return {
        "total_bytes": total_bytes,
        "total_formatted": format_size(total_bytes),
        "auto_limit_bytes": auto_limit_bytes,
        "auto_limit_formatted": format_size(auto_limit_bytes),
        "available_bytes": available_bytes,
        "omlx_phys_footprint_bytes": omlx_phys_footprint_bytes,
        "iogpu_wired_limit_bytes": iogpu_wired_limit_bytes,
        "omlx_wired_limit_request_bytes": omlx_wired_limit_request_bytes,
        "free_memory_bytes": free_memory_bytes,
        "inactive_memory_bytes": inactive_memory_bytes,
        "active_memory_bytes": active_memory_bytes,
        "memory_guard_preview": memory_guard_preview,
    }


# =============================================================================
# Authentication API Routes
# =============================================================================


@router.post("/api/login")
async def login(request: LoginRequest, response: Response, http_request: Request):
    """
    Authenticate with API key and create session.

    Requires an API key to be configured on the server. If no API key
    is configured, returns 400 directing the user to set one up first.

    Args:
        request: LoginRequest containing the API key.
        response: FastAPI response object for setting cookies.
        http_request: Incoming request, used for the client's key budget.

    Returns:
        JSON response with success status.

    Raises:
        HTTPException: 400 if no API key configured, 401 if invalid,
            429 while the client is locked out.
    """
    global_settings = _get_global_settings()
    server_api_key = global_settings.auth.api_key if global_settings else None

    # Reject login if no API key is configured (must use setup first)
    if not server_api_key:
        raise HTTPException(
            status_code=400,
            detail="No API key configured. Please set up an API key first.",
        )

    # Main key only — sub keys must not grant admin login
    if not check_api_key(
        http_request, lambda: verify_api_key(request.api_key, server_api_key)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
        )

    # Create session token and set cookie
    token = create_session_token(remember=request.remember)
    cookie_max_age = REMEMBER_ME_MAX_AGE if request.remember else SESSION_MAX_AGE
    response.set_cookie(
        key="omlx_admin_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=cookie_max_age,
    )

    return {"success": True}


@router.post("/api/setup-api-key")
async def setup_api_key(
    request: SetupApiKeyRequest,
    response: Response,
    http_request: Request,
):
    """
    Set up the initial API key when none is configured.

    This endpoint is only available when no API key is currently set.
    After successful setup, a session is created so the user is
    immediately logged in.

    Args:
        request: SetupApiKeyRequest with api_key and api_key_confirm.
        response: FastAPI response object for setting cookies.
        http_request: Incoming request used to verify the peer address.

    Returns:
        JSON response with success status.

    Raises:
        HTTPException: 400 if key already configured, validation fails,
                      or keys don't match.
    """
    from ..server import _server_state

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    peer_host = getattr(getattr(http_request, "client", None), "host", None)
    if (
        not is_loopback_bind(_active_bind_host(global_settings))
        or not is_loopback_bind_host(peer_host)
        or not is_local_origin(http_request)
    ):
        raise HTTPException(
            status_code=403,
            detail="Initial API key setup is only available over loopback.",
        )

    if global_settings and global_settings.auth.api_key:
        raise HTTPException(
            status_code=400,
            detail="API key is already configured. Use settings to change it.",
        )

    if request.api_key != request.api_key_confirm:
        raise HTTPException(status_code=400, detail="API keys do not match")

    is_valid, error_msg = validate_api_key(request.api_key)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    global_settings.auth.api_key = request.api_key
    _server_state.api_key = request.api_key

    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save settings: {e}")

    logger.info("API key configured via initial setup")

    token = create_session_token()
    response.set_cookie(
        key="omlx_admin_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,
    )

    return {"success": True, "message": "API key configured successfully"}


@router.post("/api/auth/api-key")
async def reveal_api_key(is_admin: bool = Depends(require_admin)):
    """Return the main API key for an explicit copy or reveal action."""
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return {"api_key": global_settings.auth.api_key or ""}


@router.post("/api/logout")
async def logout(response: Response):
    """
    Clear session cookie and logout.

    Args:
        response: FastAPI response object for clearing cookies.

    Returns:
        JSON response with success status.
    """
    response.delete_cookie(key="omlx_admin_session")
    return {"success": True}


@router.get("/auto-login")
async def auto_login(
    http_request: Request, key: str = "", redirect: str = "/admin/dashboard"
):
    """
    Auto-login using API key and redirect to the target admin page.

    Used by the macOS menubar app to open admin pages with automatic
    authentication, bypassing the manual login form.

    Args:
        http_request: Incoming request, used for the client's key budget.
        key: The API key for authentication.
        redirect: The path to redirect to after login. Must start with /admin.

    Returns:
        HTTP 302 redirect with session cookie set.
    """
    if not web_ui_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if not redirect.startswith("/admin"):
        raise HTTPException(status_code=400, detail="Invalid redirect path")

    global_settings = _get_global_settings()
    server_api_key = global_settings.auth.api_key if global_settings else None

    # Main key only — sub keys must not grant admin login
    try:
        key_ok = (
            bool(key)
            and bool(server_api_key)
            and check_api_key(http_request, lambda: verify_api_key(key, server_api_key))
        )
    except KeyLockout:
        key_ok = False
    if not key_ok:
        return RedirectResponse(url="/admin", status_code=302)

    token = create_session_token()
    response = RedirectResponse(url=redirect, status_code=302)
    response.set_cookie(
        key="omlx_admin_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=86400,
    )
    return response


# =============================================================================
# Sub Key Management Routes
# =============================================================================


@router.post("/api/sub-keys")
async def create_sub_key(
    request: CreateSubKeyRequest, is_admin: bool = Depends(require_admin)
):
    """Create a new sub API key.

    Sub keys can only be used for API authentication, not admin login.

    Args:
        request: CreateSubKeyRequest with key and optional name.

    Returns:
        JSON with the created sub key entry.

    Raises:
        HTTPException: 400 if validation fails or key already exists.
    """
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Validate key format
    is_valid, error_msg = validate_api_key(request.key)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    # Check for duplicate (against main key and existing sub keys)
    if global_settings.auth.api_key and compare_keys(
        request.key, global_settings.auth.api_key
    ):
        raise HTTPException(
            status_code=400, detail="Sub key cannot be the same as the main key"
        )

    for sk in global_settings.auth.sub_keys:
        if sk.key and compare_keys(request.key, sk.key):
            raise HTTPException(status_code=400, detail="This key already exists")

    entry = SubKeyEntry(
        key=request.key,
        name=request.name or "",
        created_at=datetime.now(UTC).isoformat(),
    )
    global_settings.auth.sub_keys.append(entry)

    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        # Rollback
        global_settings.auth.sub_keys.pop()
        raise HTTPException(status_code=500, detail=f"Failed to save settings: {e}")

    logger.info(f"Sub key created: {request.name or '(unnamed)'}")
    return {"success": True, "sub_key": entry.to_dict()}


@router.delete("/api/sub-keys")
async def delete_sub_key(
    request: DeleteSubKeyRequest, is_admin: bool = Depends(require_admin)
):
    """Delete a sub API key.

    Args:
        request: DeleteSubKeyRequest with the key to delete.

    Returns:
        JSON with success status.

    Raises:
        HTTPException: 404 if key not found.
    """
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Find and remove the key
    for i, sk in enumerate(global_settings.auth.sub_keys):
        if sk.key and compare_keys(request.key, sk.key):
            removed = global_settings.auth.sub_keys.pop(i)
            try:
                await _save_global_settings_async(global_settings)
            except Exception as e:
                global_settings.auth.sub_keys.insert(i, removed)
                raise HTTPException(
                    status_code=500, detail=f"Failed to save settings: {e}"
                )
            logger.info(f"Sub key deleted: {sk.name or '(unnamed)'}")
            return {"success": True}

    raise HTTPException(status_code=404, detail="Sub key not found")


# =============================================================================
# Grammar API Routes
# =============================================================================


_SUPPORTED_MODELS_DOC_RE = re.compile(
    r"Supported models:\s*\n((?:\s*-\s*\S.*\n?)+)",
)


def _models_from_docstring(fn) -> list[str]:
    """Extract the ``Supported models:`` bullet list from an xgrammar 0.1.34+
    structural-tag function's docstring. Returns ``[]`` if the section is
    absent or unparseable."""
    doc = inspect.getdoc(fn) or ""
    match = _SUPPORTED_MODELS_DOC_RE.search(doc)
    if not match:
        return []
    return [
        line.strip().lstrip("-").strip()
        for line in match.group(1).splitlines()
        if line.strip().startswith("-")
    ]


def _grammar_parser_options() -> list[dict] | None:
    """Return available reasoning parser names from xgrammar.

    Supports both API generations:

    - **xgrammar 0.1.34+** exposes a per-model registry at
      ``xgrammar.builtin_structural_tag._structural_tag_registry``; supported
      model names are pulled from each function's docstring.
    - **xgrammar 0.1.32–0.1.33** exposes the now-removed helper
      ``get_builtin_structural_tag_supported_models()``.

    Returns ``None`` if xgrammar is missing, fails to load (e.g. broken native
    binding on macOS arm64), or has neither API available.
    """
    # Install the torch stub BEFORE any xgrammar import. If this lives
    # inside the first try-block, a failure on the 0.1.34+ path can leave
    # the fallback try-block importing xgrammar without the stub, which
    # is guaranteed ImportError on stub-only (DMG) deployments.
    try:
        from omlx._torch_stub import install as _install_torch_stub

        _install_torch_stub()
    except Exception as e:  # pragma: no cover — defensive
        logger.debug("torch stub install failed: %s", e)

    # Prefer the 0.1.34+ registry so newer parsers (qwen3_6, gemma4,
    # deepseek_v4, ...) are exposed.
    try:
        from xgrammar.builtin_structural_tag import _structural_tag_registry

        return [
            {"value": style, "label": style, "models": _models_from_docstring(fn)}
            for style, fn in _structural_tag_registry.items()
        ]
    except Exception as e:
        logger.debug("xgrammar 0.1.34+ registry unavailable: %s", e)

    # Fall back to the pre-0.1.34 helper.
    try:
        from xgrammar import get_builtin_structural_tag_supported_models

        supported = get_builtin_structural_tag_supported_models()
        return [
            {"value": style, "label": style, "models": models}
            for style, models in supported.items()
        ]
    except Exception as e:
        logger.warning("xgrammar parser discovery unavailable: %s", e)
        return None


@router.get("/api/grammar/parsers")
async def list_grammar_parsers(is_admin: bool = Depends(require_admin)):
    return _grammar_parser_options() or []


# =============================================================================
# Models API Routes
# =============================================================================


# Families whose thinking switch is rendered by oMLX code instead of the
# checkpoint chat template (prefix match on model_type).
_OMLX_THINKING_TOGGLE_TYPES = ("deepseek_v4", "minimax_m3")


def reasoning_levels(model_info: dict) -> list[str]:
    """Return the chat reasoning slider stops, or [] when the model has none."""
    model_type = (model_info.get("config_model_type") or "").lower().replace("-", "_")
    if model_type in QWEN4_MOE_MODEL_TYPES:
        return ["off", "low", "high", "xhigh"]
    if model_type in ("mistral_large5", "nemochonk"):
        return ["low", "high", "max"]
    # K2 Horizon always thinks, so it has no "off" stop.
    forced = model_type == "k2_horizon"
    toggle = model_info.get("thinking_default") is not None or model_type.startswith(
        _OMLX_THINKING_TOGGLE_TYPES
    )
    if model_type == "k2_horizon":
        efforts = list(REASONING_EFFORTS)
    elif model_type.startswith("deepseek_v41"):
        efforts = list(REASONING_EFFORT_MAPPINGS)
    elif model_type.startswith("deepseek_v4"):
        efforts = list(REASONING_EFFORT_PROMPTS)
    elif model_type == "gpt_oss":
        # Harmony folds every level above "high" into "high".
        efforts = ["low", "medium", "high"]
    else:
        efforts = model_info.get("reasoning_efforts")
        if efforts is not None and not efforts:
            efforts = list(REASONING_EFFORT_LEVELS)
    levels = ["off"] if toggle and not forced else []
    if efforts:
        levels += efforts
    elif toggle:
        levels.append("on")
    return levels


def _prefill_helper_status(model_id: str) -> dict | None:
    engine_pool = _get_engine_pool()
    entry = engine_pool.get_entry(model_id) if engine_pool is not None else None
    return prefill_helper_status(entry) if entry is not None else None


def _model_options(model_info: dict, settings) -> dict:
    """Describe model controls once for the web and native settings clients."""
    model_type = (model_info.get("config_model_type") or "").lower().replace("-", "_")
    is_k2 = model_type == "k2_horizon"
    thinking_modes = ["auto", "on_limit"] if is_k2 else [
        "auto", "on_unlimit", "on_limit", "off"
    ]
    oqh = is_oqh_checkpoint(model_info.get("model_path") or "")
    ane_backend = (
        None if model_info.get("is_helper") or oqh else ane_prefill_backend(model_type)
    )
    return {
        "thinking_forced": is_k2,
        "thinking_modes": thinking_modes,
        "reasoning_effort_options": list(
            REASONING_EFFORTS if is_k2 else REASONING_EFFORT_LEVELS
        ),
        "reasoning_effort_default": "high" if is_k2 else "low",
        "reasoning_effort_custom": not is_k2,
        "reasoning_levels": reasoning_levels(model_info),
        "ane_prefill_backend": ane_backend,
        "ane_prefill_default_fraction": ane_prefill_fraction(None, model_type),
        "ane_prefill_mlp_fractions": [1 / 3, 0.5] if ane_backend == "k2" else [],
        "ane_prefill_shared_fractions": [0, 1 / 3, 1] if ane_backend == "k2" else [],
        "embedding_audio_supported": model_type == "embedding_gemma2"
        or model_type in JINA_OMNI_MODEL_TYPES,
        # Lets the settings UIs hide the toggle the save would reject.
        "a8_prefill_supported": (
            reads_a8(model_info.get("model_path") or "", model_type)
            and _oq_a8_model_supported(model_type)
            and _oq_a8_kernels_available()
        ),
        "gpu_power_limit_supported": gpu_power.gpu_power_cap_supported(),
    }


def _model_dirs_for_display(global_settings: Any | None) -> list[Path]:
    if global_settings is None:
        return []
    try:
        return global_settings.model.get_model_dirs(global_settings.base_path)
    except Exception as e:  # pragma: no cover - defensive for partial test doubles
        logger.debug("Could not resolve model dirs for display names: %s", e)
        return []


@router.get("/api/models")
async def list_models(is_admin: bool = Depends(require_admin)):
    """
    List all models with their settings.

    Returns model information from the engine pool combined with
    per-model settings from the settings manager.

    Returns:
        JSON list of models with their status and settings.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    engine_pool = _get_engine_pool()
    settings_manager = _get_settings_manager()
    server_state = _get_server_state()
    global_settings = _get_global_settings() if _get_global_settings else None
    model_dirs = _model_dirs_for_display(global_settings)

    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    if global_settings is not None:
        # The first look at a launcher runs it once; keep that off the loop.
        await asyncio.to_thread(
            find_splash_binary, global_settings.integrations.splash_path
        )

    # Get engine pool status
    status = engine_pool.get_status()
    models_status = status.get("models", [])
    residency_ceiling = int(status.get("final_ceiling", 0) or 0)
    fallback_ceiling = getattr(engine_pool, "_fallback_admission_ceiling", None)
    if callable(fallback_ceiling):
        try:
            candidate = fallback_ceiling()
            if isinstance(candidate, (int, float)) and candidate > 0:
                residency_ceiling = int(candidate)
        except Exception:  # noqa: BLE001
            pass

    # Get all model settings
    all_settings = settings_manager.get_all_settings() if settings_manager else {}

    # Draft-model references pointed at by other models' speculative settings —
    # used to badge "helper" drafters that only differ by being referenced.
    referenced_drafts: set[str] = set()
    for _ms in all_settings.values():
        for ref in (
            _ms.specprefill_draft_model,
            _ms.dflash_draft_model,
            _ms.vlm_mtp_draft_model,
        ):
            if ref:
                referenced_drafts.add(ref)

    # Combine model info with settings
    models = []
    # M1/M2 GPUs (families 13/14) have no native bf16 ALU path.
    fp16_recast_gpu = get_apple_gpu_generation() in (13, 14)
    for model_info in models_status:
        model_id = model_info["id"]
        settings = all_settings.get(model_id)

        is_paroquant, paroquant_reason = _paroquant_compat_for_model(model_info)
        compat_ok, compat_reason = _dflash_compat_for_model(model_info)
        mtp_compat_ok, mtp_compat_reason = _mtp_compat_for_model(
            model_info, external_engine=getattr(settings, "external_engine", None)
        )
        external_engines = _external_engines_for_model(
            engine_pool, model_info, settings
        )
        from ..patches.moe_offload_compat import moe_offload_compatibility

        moe_offload_supported, _ = moe_offload_compatibility(
            model_info.get("model_path") or ""
        )
        activation_fp16_supported = fp16_recast_gpu and checkpoint_has_bf16_leaves(
            model_info.get("model_path") or ""
        )
        qwen4_ple_ssd_offload_supported = False
        qwen4_ple_ssd_offload_forced = False
        qwen4_resident_bytes = 0
        qwen4_mmap_bytes = 0
        if is_qwen4_exp_model_type(model_info.get("config_model_type")):
            try:
                from ..patches.mlx_vlm_qwen4_exp_compat.residency import (
                    qwen4_exp_residency_estimate,
                )

                estimate = qwen4_exp_residency_estimate(
                    model_info.get("model_path", "")
                )
                if getattr(settings, "moe_expert_offload_enabled", False):
                    entry = engine_pool.get_entry(model_id)
                    if entry is not None:
                        _, _, adjusted = engine_pool._qwen4_ple_offload_status(
                            entry, settings, ceiling=residency_ceiling
                        )
                        if adjusted is not None:
                            estimate = adjusted
                qwen4_ple_ssd_offload_supported = estimate.supported
                qwen4_ple_ssd_offload_forced = estimate.force_ssd_offload(
                    residency_ceiling
                )
                qwen4_resident_bytes = estimate.resident_bytes
                qwen4_mmap_bytes = estimate.mmap_bytes
            except (OSError, TypeError, ValueError):
                logger.debug(
                    "Could not inspect Qwen4-Exp PLE residency for %s",
                    model_id,
                    exc_info=True,
                )

        deepseek_v41_engram_ssd_offload_supported = False
        hy4_engram_ssd_offload_supported = False
        if model_info.get("config_model_type") == "hy_v4_flash":
            from ..patches.hy_v4.engram_ssd import plan_engram_ssd

            try:
                plan_engram_ssd(model_info["model_path"])
                hy4_engram_ssd_offload_supported = True
            except (KeyError, OSError, TypeError, ValueError):
                logger.debug("Could not inspect Hy4 Engram tables for %s", model_id)
        deepseek_v41_engram_ssd_offload_forced = False
        v41_resident_bytes = 0
        v41_mmap_bytes = 0
        if (model_info.get("config_model_type") or "").replace(
            "-", "_"
        ).lower() == "deepseek_v41":
            try:
                from ..patches.deepseek_v41.residency import (
                    deepseek_v41_residency_estimate,
                )

                estimate = deepseek_v41_residency_estimate(
                    model_info.get("model_path", "")
                )
                if getattr(settings, "moe_expert_offload_enabled", False):
                    entry = engine_pool.get_entry(model_id)
                    if entry is not None:
                        _, _, adjusted = engine_pool._deepseek_v41_engram_offload_status(
                            entry, settings, ceiling=residency_ceiling
                        )
                        if adjusted is not None:
                            estimate = adjusted
                deepseek_v41_engram_ssd_offload_supported = estimate.supported
                deepseek_v41_engram_ssd_offload_forced = estimate.force_ssd_offload(
                    residency_ceiling
                )
                v41_resident_bytes = estimate.resident_bytes
                v41_mmap_bytes = estimate.mmap_bytes
            except (KeyError, OSError, TypeError, ValueError):
                logger.debug(
                    "Could not inspect DeepSeek V4.1 Engram residency for %s",
                    model_id,
                    exc_info=True,
                )
        vision_encoder_bytes = 0
        if model_info.get("config_model_type") in SKIP_VISION_ENCODER_MODEL_TYPES:
            vision_encoder_bytes = _vision_weight_size(model_info)

        model_data = {
            "id": model_id,
            "model_path": model_info.get("model_path", ""),
            "display_name": _model_display_name(
                model_id,
                model_info.get("model_path", ""),
                model_dirs,
                source_repo_id=model_info.get("source_repo_id"),
                source_path=model_info.get("source_path"),
            ),
            "loaded": model_info.get("loaded", False),
            "is_loading": model_info.get("is_loading", False),
            "estimated_size": model_info.get("estimated_size", 0),
            "estimated_size_formatted": format_size(
                model_info.get("estimated_size", 0)
            ),
            "actual_size": model_info.get("actual_size") or 0,
            "actual_size_formatted": (
                format_size(model_info.get("actual_size", 0))
                if model_info.get("actual_size")
                else None
            ),
            "pinned": model_info.get("pinned", False),
            "is_default": (
                server_state.default_model == model_id if server_state else False
            ),
            "is_hidden": bool(settings and settings.is_hidden),
            "is_favorite": bool(settings and settings.is_favorite),
            "is_helper": (
                bool(model_info.get("is_helper"))
                or model_id in referenced_drafts
                or model_info.get("model_path") in referenced_drafts
                or model_info.get("source_repo_id") in referenced_drafts
            ),
            "is_dflash_draft": _is_dflash_draft_model(model_info),
            "engine_type": model_info.get("engine_type", "batched"),
            "model_type": model_info.get("model_type", "llm"),
            "config_model_type": model_info.get("config_model_type", ""),
            "realtime_voice": bool(model_info.get("realtime_voice")),
            # Native context window from the model's config.json — used by
            # the context bench UI to hide targets the model cannot reach.
            "model_context_length": model_info.get("model_context_length"),
            "thinking_default": model_info.get("thinking_default"),
            "preserve_thinking_default": model_info.get("preserve_thinking_default"),
            "reasoning_efforts": model_info.get("reasoning_efforts"),
            "source_type": model_info.get("source_type", "local"),
            "source_repo_id": model_info.get("source_repo_id"),
            "model_format": model_info.get("model_format"),
            "source_path": model_info.get("source_path"),
            "distributed": model_info.get("distributed", False),
            "cluster": model_info.get("cluster"),
            "last_access": model_info.get("last_access"),
            "external_engines": external_engines,
            "dflash_compatible": compat_ok,
            "dflash_compatibility_reason": compat_reason,
            "mtp_compatible": mtp_compat_ok,
            "mtp_compatibility_reason": mtp_compat_reason,
            "drafter_error": model_info.get("drafter_error"),
            "kept_hot_cache_bytes": model_info.get("kept_hot_cache_bytes", 0),
            "moe_expert_offload_supported": moe_offload_supported,
            "moe_offload_allows_mtp": (
                (model_info.get("config_model_type") or "").replace("-", "_").lower()
                in MOE_OFFLOAD_MTP_MODEL_TYPES
            ),
            "qwen4_ple_ssd_offload_supported": qwen4_ple_ssd_offload_supported,
            "qwen4_ple_ssd_offload_forced": qwen4_ple_ssd_offload_forced,
            "qwen4_ple_resident_bytes": qwen4_resident_bytes,
            "qwen4_ple_mmap_bytes": qwen4_mmap_bytes,
            "deepseek_v41_engram_ssd_offload_supported": deepseek_v41_engram_ssd_offload_supported,
            "deepseek_v41_engram_ssd_offload_forced": deepseek_v41_engram_ssd_offload_forced,
            "deepseek_v41_engram_resident_bytes": v41_resident_bytes,
            "deepseek_v41_engram_mmap_bytes": v41_mmap_bytes,
            "hy4_engram_ssd_offload_supported": hy4_engram_ssd_offload_supported,
            "skip_vision_encoder_supported": vision_encoder_bytes > 0,
            "vision_encoder_bytes": vision_encoder_bytes,
            "is_paroquant": is_paroquant,
            "paroquant_reason": paroquant_reason,
            "activation_fp16_supported": activation_fp16_supported,
            "prefill_helper_supported": stage_adapter_for(
                model_info.get("config_model_type"),
                model_info.get("engine_type"),
                model_info.get("model_path"),
            )
            is not None,
            "prefill_helper": _prefill_helper_status(model_id),
        }

        model_data.update(_model_options(model_data, settings))

        # Add settings if available
        if settings:
            model_data["settings"] = asdict(settings)
        if settings_manager:
            model_data["exposed_profiles"] = [
                profile
                for profile in settings_manager.list_profiles(model_id)
                if profile.get("expose_as_model")
            ]

        models.append(model_data)

    if markitdown_model_visible(global_settings) and not any(
        m.get("id") == MARKITDOWN_MODEL_ID for m in models
    ):
        models.append(
            {
                "id": MARKITDOWN_MODEL_ID,
                "model_path": "builtin://markitdown",
                "display_name": MARKITDOWN_MODEL_ID,
                "loaded": True,
                "is_loading": False,
                "estimated_size": 0,
                "estimated_size_formatted": format_size(0),
                "actual_size": 0,
                "actual_size_formatted": None,
                "pinned": False,
                "is_default": False,
                "engine_type": "markitdown",
                "model_type": "markitdown",
                "config_model_type": "markitdown",
                "thinking_default": None,
                "preserve_thinking_default": None,
                "source_type": "builtin",
                "source_repo_id": None,
                "last_access": None,
                "external_engines": [],
                "dflash_compatible": False,
                "dflash_compatibility_reason": "",
                "mtp_compatible": False,
                "mtp_compatibility_reason": "",
                "is_paroquant": False,
                "paroquant_reason": "",
                "virtual": True,
            }
        )

    return {"models": models}


@router.get("/api/models/{model_id}/lora-adapters")
async def list_lora_adapters(model_id: str, is_admin: bool = Depends(require_admin)):
    """LoRA adapters in the model folders, each with why it does not fit this model."""
    entry = _require_model(model_id)
    config = _model_config(entry)
    engine_problem = (
        None
        if entry.engine_type in ("batched", "vlm")
        else "LoRA adapters apply only to language and VLM models"
    )

    manager = _get_settings_manager()
    selected = manager.get_settings(model_id).lora_adapter if manager else None

    def _row(adapter_id: str, path: str) -> dict[str, Any] | None:
        info = adapter_info(path)
        if info is None:
            return None
        row = info.to_dict()
        row["id"] = adapter_id
        row["size_formatted"] = format_size(info.size)
        row["problem"] = engine_problem or compatibility_problem(info, config)
        return row

    def _rows() -> list[dict[str, Any]]:
        rows = [
            row
            for adapter_id, path in sorted(_get_engine_pool().lora_adapters().items())
            if (row := _row(adapter_id, path)) is not None
        ]
        # The saved adapter may live elsewhere or be gone; the picker shows why.
        if selected and not any(row["path"] == selected for row in rows):
            row = _row(Path(selected).name, selected) or {
                "id": Path(selected).name,
                "path": selected,
                "rank": 0,
                "targets": [],
                "problem": "the adapter folder was not found",
            }
            rows.append(row)
        return rows

    return {"adapters": await asyncio.to_thread(_rows)}


@router.post("/api/models/{model_id}/unload")
async def unload_model(
    model_id: str,
    keep_cache: bool | None = None,
    is_admin: bool = Depends(require_admin),
):
    """Manually unload a model from memory.

    ``keep_cache=true`` keeps the model's prefix cache for its next load, and
    ``false`` drops it. The default is the model's own setting.
    """
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.is_loading:
        raise HTTPException(status_code=409, detail=f"Model still loading: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {model_id}")

    unloaded = await engine_pool.request_unload(
        model_id, reason="manual admin unload", keep_cache=keep_cache
    )
    if not unloaded:
        logger.info("Queued manual unload for active model: %s", model_id)
        return JSONResponse(
            status_code=202,
            content={
                "status": "unloading",
                "model_id": model_id,
                "message": f"Aborting active requests before unloading {model_id}",
            },
        )

    logger.info("Manually unloaded model: %s", model_id)
    return {"status": "ok", "model_id": model_id, "message": f"Unloaded {model_id}"}


@router.post("/api/models/{model_id}/requests/{request_id}/abort")
async def abort_model_request(
    model_id: str,
    request_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Stop one waiting, prefilling or generating request; the model stays loaded."""
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {model_id}")
    abort = getattr(entry.engine, "abort_request", None)
    if not callable(abort):
        raise HTTPException(
            status_code=400,
            detail=f"Model cannot stop a single request: {model_id}",
        )

    found = await abort(
        request_id,
        reason="Request stopped by the server admin",
        error_code="admin_abort",
    )
    if not found:
        raise HTTPException(status_code=404, detail=f"Request not found: {request_id}")
    logger.info("Admin stopped request %s on %s", request_id, model_id)
    return {"status": "ok", "model_id": model_id, "request_id": request_id}


async def _require_admin_or_bearer(request: Request) -> bool:
    """Allow admin session OR a valid Bearer API key (for CLI use)."""
    gs = _get_global_settings() if _get_global_settings else None

    if gs is not None and gs.auth.skip_api_key_verification:
        if is_loopback_bind(_active_bind_host(gs)) and is_local_origin(request):
            return True

    if verify_session(request):
        return True

    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer ") and gs is not None:
        token = auth_header[7:]
        if check_api_key(
            request,
            lambda: verify_any_api_key(
                token, gs.auth.api_key or "", gs.auth.sub_keys or []
            ),
        ):
            return True

    raise HTTPException(
        status_code=401,
        detail="Admin authentication required",
        headers={"WWW-Authenticate": "Bearer"},
    )


@router.post("/api/models/{model_id}/load")
async def load_model(
    model_id: str,
    is_admin: bool = Depends(_require_admin_or_bearer),
):
    """Manually load a model into memory."""
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is not None and not entry.pending_unload_reason:
        return {
            "status": "ok",
            "model_id": model_id,
            "message": f"Already loaded: {model_id}",
        }
    if entry.is_loading:
        raise HTTPException(
            status_code=409, detail=f"Model is already loading: {model_id}"
        )

    try:
        await engine_pool.get_engine(model_id)
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (ModelTooLargeError, InsufficientMemoryError) as e:
        # Both mean "cannot fit": too large for the ceiling, or no room even
        # after eviction. Same mapping as the inference path in server.py.
        raise HTTPException(status_code=507, detail=str(e))
    except (ModelUnavailableError, ModelLoadingError, ModelBusyError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        # Some load failures are not EnginePoolError; keep their reason.
        raise HTTPException(status_code=500, detail=str(e))

    logger.info(f"Manually loaded model: {model_id}")
    return {"status": "ok", "model_id": model_id, "message": f"Loaded {model_id}"}


@router.get("/api/models/{model_id}/moe-offload-fit")
async def get_moe_offload_fit(
    model_id: str,
    mtp_enabled: bool | None = None,
    qwen4_ple_ssd_offload: bool | None = None,
    deepseek_v41_engram_ssd_offload: bool | None = None,
    is_admin: bool = Depends(require_admin),
):
    """Largest expert-offload residency that leaves prompt room on this machine.

    The query flags override saved settings that change the size estimate, so
    unsaved edits in the dashboard are sized too.
    """
    entry = _require_model(model_id)
    if not moe_offload_compatibility(entry.model_path)[0]:
        raise HTTPException(
            status_code=400,
            detail=f"Model does not support MoE expert offload: {model_id}",
        )
    settings_manager = _get_settings_manager()
    saved = settings_manager.get_settings(model_id) if settings_manager else None
    settings = copy.copy(saved) if saved is not None else ModelSettings()
    for key, value in (
        ("mtp_enabled", mtp_enabled),
        ("qwen4_ple_ssd_offload", qwen4_ple_ssd_offload),
        ("deepseek_v41_engram_ssd_offload", deepseek_v41_engram_ssd_offload),
    ):
        if value is not None:
            setattr(settings, key, value)
    pool = _get_engine_pool()
    # Read the live ceiling here; the per-probe header scans run off the loop.
    return await asyncio.to_thread(
        pool.moe_offload_fit, entry, settings, pool._current_ceiling()
    )


@router.post("/api/models/{model_id}/import-mtplx")
async def import_mtplx(
    model_id: str,
    is_admin: bool = Depends(_require_admin_or_bearer),
):
    """Import an MTPLX side-car MTP head into the model's checkpoint index."""
    from ..oq import import_mtplx_sidecar

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    try:
        result = await asyncio.to_thread(import_mtplx_sidecar, entry.model_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    logger.info(f"Imported MTPLX side-car for model: {model_id}")
    if entry.engine is not None:
        result["message"] = "Imported. Reload the model to activate the MTP head."
    return {"status": "ok", "model_id": model_id, **result}


@router.post("/api/reload")
async def reload_models(is_admin: bool = Depends(require_admin)):
    """Reload models: re-read model settings, re-discover models, preload pinned."""
    success, message, settings_result = await _reload_models()
    if success:
        return {
            "status": "ok",
            "message": message,
            "settings_pending": settings_result.pending,
            "settings_error": settings_result.error,
        }
    raise HTTPException(status_code=500, detail=message)


def _release_unused_helper(
    settings_manager: ModelSettingsManager, node_id: str | None
) -> None:
    if node_id is None or any(
        s.prefill_helper_node_id == node_id
        for s in settings_manager.get_all_settings().values()
    ):
        return
    asyncio.get_running_loop().run_in_executor(None, release_prefill_helper, node_id)


@router.put("/api/models/{model_id}/settings")
async def update_model_settings(
    model_id: str,
    request: ModelSettingsRequest,
    is_admin: bool = Depends(require_admin),
):
    """
    Update settings for a specific model.

    Updates are persisted to the settings file and applied immediately
    to the engine pool where applicable (e.g., pinned status).

    Args:
        model_id: The model identifier.
        request: ModelSettingsRequest with the new settings.

    Returns:
        JSON response with success status and updated settings.

    Raises:
        HTTPException: 401 if not authenticated, 404 if model not found.
    """
    engine_pool = _get_engine_pool()
    settings_manager = _get_settings_manager()
    server_state = _get_server_state()

    if engine_pool is None or settings_manager is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Check if model exists
    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    # Get current settings
    current_settings = settings_manager.get_settings(model_id)

    # Apply updates — use model_fields_set to distinguish "sent as null"
    # (clear to default) from "not sent" (don't touch).
    sent = request.model_fields_set
    kv_scheme = current_settings.turboquant_kv_scheme
    kv_bits = current_settings.turboquant_kv_bits
    if "turboquant_kv_scheme" in sent:
        kv_scheme = (
            "turboquant" if request.turboquant_kv_scheme is None
            else request.turboquant_kv_scheme
        )
    if "turboquant_kv_bits" in sent:
        kv_bits = 4 if request.turboquant_kv_bits is None else request.turboquant_kv_bits
    try:
        if sent & {"turboquant_kv_scheme", "turboquant_kv_bits"}:
            validate_kv_compression_settings(kv_scheme, kv_bits)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    kv_enabled = (
        bool(request.turboquant_kv_enabled) if "turboquant_kv_enabled" in sent
        else current_settings.turboquant_kv_enabled
    )
    vlm_mtp_enabled = (
        bool(request.vlm_mtp_enabled) if "vlm_mtp_enabled" in sent
        else current_settings.vlm_mtp_enabled
    )
    if not _entry_is_diffusion_model(entry) and kv_enabled and vlm_mtp_enabled:
        raise HTTPException(
            status_code=400,
            detail="vlm_mtp_enabled and KV cache compression cannot both be enabled.",
        )
    staged = copy.copy(entry)
    prev_engine_type = entry.engine_type  # Track for requires_reload check
    prev_load_signature = engine_pool._engine_runtime_signature(
        model_id, current_settings
    )
    prev_specprefill_draft = specprefill_draft(current_settings)
    is_diffusion_model = _entry_is_diffusion_model(entry)
    if "model_alias" in sent:
        alias_value = request.model_alias.strip() if request.model_alias else None
        if alias_value == "":
            alias_value = None
        if alias_value is not None:
            _raise_if_alias_taken(
                alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
            _raise_if_alias_conflicts_exposed_profiles(
                alias_value=alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
        current_settings.model_alias = alias_value
        if alias_value and alias_value in (current_settings.additional_aliases or []):
            remaining = [
                a for a in current_settings.additional_aliases if a != alias_value
            ]
            current_settings.additional_aliases = remaining or None
    if "additional_aliases" in sent:
        additional: list[str] = []
        for raw in request.additional_aliases or []:
            alias_value = raw.strip()
            if (
                not alias_value
                or alias_value in additional
                or alias_value == current_settings.model_alias
            ):
                continue
            _raise_if_alias_taken(
                alias_value,
                model_id=model_id,
                settings_manager=settings_manager,
                engine_pool=engine_pool,
            )
            if alias_value in settings_manager.get_exposed_profile_model_ids():
                raise HTTPException(
                    status_code=400,
                    detail=f"Alias '{alias_value}' conflicts with an exposed profile model ID",
                )
            additional.append(alias_value)
        current_settings.additional_aliases = additional or None
    if "model_type_override" in sent:
        valid_types = {
            "llm",
            "vlm",
            "embedding",
            "reranker",
            "audio_stt",
            "audio_tts",
            "audio_sts",
            "decision",
        }
        # Treat empty string as None (auto-detect)
        override_value = request.model_type_override or None
        if override_value is not None and entry.model_format == "gguf":
            raise HTTPException(
                status_code=400,
                detail="A GGUF model's type comes from its file",
            )
        if override_value is not None and override_value not in valid_types:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_type_override: {request.model_type_override}",
            )
        current_settings.model_type_override = override_value
        type_to_engine = {
            "llm": "batched",
            "vlm": "vlm",
            "embedding": "embedding",
            "reranker": "reranker",
            "audio_stt": "audio_stt",
            "audio_tts": "audio_tts",
            "audio_sts": "audio_sts",
            "decision": "decision",
        }
        if override_value:
            staged.model_type = override_value
            staged.engine_type = type_to_engine.get(override_value, "batched")
        else:
            # Reset to auto-detected type
            from pathlib import Path

            from ..model_discovery import (
                TEXT_ONLY_VLM_ENGINE_MODEL_TYPES,
                detect_model_type,
            )

            detected_type = detect_model_type(Path(entry.model_path))
            staged.model_type = detected_type
            staged.engine_type = type_to_engine.get(detected_type, "batched")
            if detected_type == "llm" and (
                not engine_pool._has_mlx_lm_path(entry)
                or entry.config_model_type in TEXT_ONLY_VLM_ENGINE_MODEL_TYPES
            ):
                staged.engine_type = "vlm"
    if "max_context_window" in sent:
        current_settings.max_context_window = request.max_context_window
    if "max_tokens" in sent:
        current_settings.max_tokens = request.max_tokens
    if "temperature" in sent:
        current_settings.temperature = request.temperature
    if "top_p" in sent:
        current_settings.top_p = request.top_p
    if "top_k" in sent:
        current_settings.top_k = request.top_k
    if "repetition_penalty" in sent:
        current_settings.repetition_penalty = request.repetition_penalty
    if "min_p" in sent:
        current_settings.min_p = request.min_p
    if "presence_penalty" in sent:
        current_settings.presence_penalty = request.presence_penalty
    if "force_sampling" in sent:
        current_settings.force_sampling = request.force_sampling
    if "max_tool_result_tokens" in sent:
        # 0 means disable (reset to None)
        current_settings.max_tool_result_tokens = (
            request.max_tool_result_tokens
            if request.max_tool_result_tokens and request.max_tool_result_tokens > 0
            else None
        )
    if "enable_thinking" in sent:
        current_settings.enable_thinking = request.enable_thinking
    if "deepseek_v41_ced_prefill_enabled" in sent:
        is_v41 = (entry.config_model_type or "").replace("-", "_").lower() == "deepseek_v41"
        # Left unset elsewhere; unset means on for DeepSeek V4.1.
        current_settings.deepseek_v41_ced_prefill_enabled = (
            request.deepseek_v41_ced_prefill_enabled if is_v41 else None
        )
    dropped_helper = None
    if "prefill_helper_node_id" in sent:
        supported = stage_adapter_for(
            entry.config_model_type, staged.engine_type, entry.model_path
        )
        dropped_helper = current_settings.prefill_helper_node_id
        current_settings.prefill_helper_node_id = (
            (request.prefill_helper_node_id or None) if supported else None
        )
    if "prefill_helper_layers" in sent:
        layers = request.prefill_helper_layers
        if layers is not None and layers < 1:
            raise HTTPException(
                status_code=400, detail="prefill_helper_layers must be at least 1"
            )
        current_settings.prefill_helper_layers = layers
    if "qwen4_ple_ssd_offload" in sent:
        current_settings.qwen4_ple_ssd_offload = bool(
            request.qwen4_ple_ssd_offload
            and is_qwen4_exp_model_type(entry.config_model_type)
        )
    if "deepseek_v41_engram_ssd_offload" in sent:
        is_deepseek_v41 = (entry.config_model_type or "").replace(
            "-", "_"
        ).lower() == "deepseek_v41"
        current_settings.deepseek_v41_engram_ssd_offload = bool(
            request.deepseek_v41_engram_ssd_offload and is_deepseek_v41
        )
    if "hy4_engram_ssd_offload" in sent:
        current_settings.hy4_engram_ssd_offload = bool(
            request.hy4_engram_ssd_offload
            and entry.config_model_type == "hy_v4_flash"
        )
    if "thinking_budget_enabled" in sent:
        current_settings.thinking_budget_enabled = (
            request.thinking_budget_enabled or False
        )
    if "thinking_budget_tokens" in sent:
        current_settings.thinking_budget_tokens = (
            request.thinking_budget_tokens
            if request.thinking_budget_tokens and request.thinking_budget_tokens > 0
            else None
        )
    if "gpu_power_limit_w" in sent:
        current_settings.gpu_power_limit_w = request.gpu_power_limit_w
    for name in ("mtp_adaptive_max_depth", "mtp_fixed_depth"):
        if name not in sent:
            continue
        value = getattr(request, name)
        if value is not None and not 1 <= value <= MAX_LIGHTNING_MTP_DRAFT_TOKENS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{name} must be between 1 and "
                    f"{MAX_LIGHTNING_MTP_DRAFT_TOKENS} (or null)."
                ),
            )
        setattr(current_settings, name, value)
    if "preserve_thinking" in sent:
        current_settings.preserve_thinking = request.preserve_thinking
    if "cache_reasoning_output" in sent:
        current_settings.cache_reasoning_output = request.cache_reasoning_output
    if "chat_template_kwargs" in sent:
        current_settings.chat_template_kwargs = request.chat_template_kwargs
    if "forced_ct_kwargs" in sent:
        current_settings.forced_ct_kwargs = request.forced_ct_kwargs
    if "ttl_seconds" in sent:
        current_settings.ttl_seconds = request.ttl_seconds
    if "max_concurrent_requests" in sent:
        current_settings.max_concurrent_requests = request.max_concurrent_requests
    if "index_cache_freq" in sent:
        # 0 means disable (reset to None)
        current_settings.index_cache_freq = (
            request.index_cache_freq
            if request.index_cache_freq and request.index_cache_freq >= 2
            else None
        )
    # Load-time activation dtype recast
    if "activation_fp16_enabled" in sent:
        current_settings.activation_fp16_enabled = (
            request.activation_fp16_enabled or False
        )
    # KV cache compression settings
    if "turboquant_kv_enabled" in sent:
        current_settings.turboquant_kv_enabled = request.turboquant_kv_enabled or False
    current_settings.turboquant_kv_scheme = kv_scheme
    current_settings.turboquant_kv_bits = kv_bits
    if "turboquant_skip_last" in sent:
        # null = clear to the model default (True); bool(None) would flip it
        # to False and silently disable the skip-last corruption guard.
        current_settings.turboquant_skip_last = (
            True if request.turboquant_skip_last is None
            else bool(request.turboquant_skip_last)
        )
    # Shared load-time ANE controls. Model metadata selects limits and backend.
    if "qwen35_ane_prefill_enabled" in sent:
        current_settings.qwen35_ane_prefill_enabled = bool(
            request.qwen35_ane_prefill_enabled
        )
    if "qwen35_ane_prefill_sequence_length" in sent:
        value = request.qwen35_ane_prefill_sequence_length
        if value is None:
            raise HTTPException(
                status_code=400, detail="ANE prompt block cannot be null."
            )
        current_settings.qwen35_ane_prefill_sequence_length = value
        if (
            current_settings.qwen35_ane_prefill_tail_padding_min_tokens
            >= int(value)
        ):
            # A crossover is calibrated for one fixed program width. Changing
            # that width invalidates it; disable padding until the next tune.
            current_settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
    if "qwen35_ane_prefill_tail_padding_min_tokens" in sent:
        value = request.qwen35_ane_prefill_tail_padding_min_tokens
        sequence_length = int(current_settings.qwen35_ane_prefill_sequence_length)
        if value is None or not 0 <= value < sequence_length:
            raise HTTPException(
                status_code=400,
                detail=(
                    "ANE tail padding threshold must be zero or less than the "
                    "ANE prompt block."
                ),
            )
        current_settings.qwen35_ane_prefill_tail_padding_min_tokens = int(value)
    if "qwen35_ane_prefill_fraction" in sent:
        current_settings.qwen35_ane_prefill_fraction = (
            request.qwen35_ane_prefill_fraction
        )
    if "qwen35_ane_prefill_shared_fraction" in sent:
        value = request.qwen35_ane_prefill_shared_fraction
        current_settings.qwen35_ane_prefill_shared_fraction = (
            1.0 if value is None else value
        )
    if "qwen35_ane_prefill_max_layers" in sent:
        value = request.qwen35_ane_prefill_max_layers
        if value is None or value < 1:
            raise HTTPException(
                status_code=400, detail="ANE MLP layer limit must be positive."
            )
        current_settings.qwen35_ane_prefill_max_layers = int(value)
    if "qwen35_ane_prefill_dual_ane" in sent:
        current_settings.qwen35_ane_prefill_dual_ane = bool(
            request.qwen35_ane_prefill_dual_ane
        )
    if "qwen35_ane_prefill_gdn" in sent:
        current_settings.qwen35_ane_prefill_gdn = bool(request.qwen35_ane_prefill_gdn)
    if "qwen35_ane_prefill_gdn_fraction" in sent:
        value = request.qwen35_ane_prefill_gdn_fraction
        if value is None or not 0.05 <= value <= 0.90:
            raise HTTPException(
                status_code=400,
                detail="GDN ANE fraction must be between 0.05 and 0.90.",
            )
        current_settings.qwen35_ane_prefill_gdn_fraction = float(value)
    if "qwen35_ane_prefill_gdn_max_layers" in sent:
        value = request.qwen35_ane_prefill_gdn_max_layers
        if value is None or value < 0:
            raise HTTPException(
                status_code=400,
                detail="ANE GDN layer limit must be zero or greater.",
            )
        current_settings.qwen35_ane_prefill_gdn_max_layers = int(value)
    if "qwen35_ane_prefill_cpu_enabled" in sent:
        current_settings.qwen35_ane_prefill_cpu_enabled = bool(
            request.qwen35_ane_prefill_cpu_enabled
        )
    if "qwen35_ane_prefill_fused_down" in sent:
        current_settings.qwen35_ane_prefill_fused_down = bool(
            request.qwen35_ane_prefill_fused_down
        )
    if "qwen35_ane_prefill_cpu_fraction" in sent:
        value = request.qwen35_ane_prefill_cpu_fraction
        if value is None or not 0.0 <= value <= 0.25:
            raise HTTPException(
                status_code=400,
                detail="CPU MLP fraction must be between 0.0 and 0.25.",
            )
        current_settings.qwen35_ane_prefill_cpu_fraction = float(value)
    if "qwen35_ane_prefill_cpu_down_fraction" in sent:
        value = request.qwen35_ane_prefill_cpu_down_fraction
        if value is None or not 0.0 <= value <= 0.50:
            raise HTTPException(
                status_code=400,
                detail="CPU MLP down fraction must be between 0.0 and 0.50.",
            )
        current_settings.qwen35_ane_prefill_cpu_down_fraction = float(value)
    if "qwen35_ane_prefill_cpu_gdn_fraction" in sent:
        value = request.qwen35_ane_prefill_cpu_gdn_fraction
        if value is None or not 0.0 <= value <= 0.50:
            raise HTTPException(
                status_code=400,
                detail="CPU GDN fraction must be between 0.0 and 0.50",
            )
        current_settings.qwen35_ane_prefill_cpu_gdn_fraction = float(value)
    if "qwen35_ane_prefill_cpu_threads" in sent:
        value = request.qwen35_ane_prefill_cpu_threads
        if value is None or not 0 <= value <= 64:
            raise HTTPException(
                status_code=400,
                detail="CPU worker count must be between 0 and 64.",
            )
        current_settings.qwen35_ane_prefill_cpu_threads = int(value)
    if "qwen35_ane_prefill_cpu_shared_resource" in sent:
        current_settings.qwen35_ane_prefill_cpu_shared_resource = bool(
            request.qwen35_ane_prefill_cpu_shared_resource
        )
    if "qwen35_ane_prefill_causal_pipeline" in sent:
        current_settings.qwen35_ane_prefill_causal_pipeline = bool(
            request.qwen35_ane_prefill_causal_pipeline
        )
    if "qwen35_ane_prefill_attn_mlp_fraction" in sent:
        value = request.qwen35_ane_prefill_attn_mlp_fraction
        if value is not None and not 0.05 <= float(value) <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="Full-Attention MLP ANE fraction must be between 0.05 and 1.0.",
            )
        current_settings.qwen35_ane_prefill_attn_mlp_fraction = (
            None if value is None else float(value)
        )
    if "qwen35_ane_prefill_attn_q_gate" in sent:
        current_settings.qwen35_ane_prefill_attn_q_gate = bool(
            request.qwen35_ane_prefill_attn_q_gate
        )
    # INT8-activation (A8) prefill. Load-time like the ANE controls above: the
    # runtime signature re-creates a loaded model when this changes.
    if "a8_prefill_enabled" in sent:
        current_settings.a8_prefill_enabled = request.a8_prefill_enabled
    if "a8_prefill_min_tokens" in sent:
        value = request.a8_prefill_min_tokens
        if value is None or value < 1:
            raise HTTPException(
                status_code=400,
                detail="A8 prefill min tokens must be at least 1.",
            )
        current_settings.a8_prefill_min_tokens = int(value)
    budget_error = _ane_prefill_budget_error(
        current_settings.to_dict(), entry.config_model_type
    )
    if budget_error:
        raise HTTPException(status_code=400, detail=budget_error)
    # MoE expert offload settings
    if "moe_expert_offload_enabled" in sent:
        current_settings.moe_expert_offload_enabled = (
            request.moe_expert_offload_enabled or False
        )
    if "moe_expert_offload_resident_fraction" in sent:
        current_settings.moe_expert_offload_resident_fraction = (
            0.25
            if request.moe_expert_offload_resident_fraction is None
            else request.moe_expert_offload_resident_fraction
        )
    # SpecPrefill settings
    if "specprefill_enabled" in sent:
        current_settings.specprefill_enabled = request.specprefill_enabled or False
    if "specprefill_draft_model" in sent:
        current_settings.specprefill_draft_model = (
            request.specprefill_draft_model or None
        )
    if "specprefill_keep_pct" in sent:
        current_settings.specprefill_keep_pct = request.specprefill_keep_pct or None
    if "specprefill_threshold" in sent:
        current_settings.specprefill_threshold = request.specprefill_threshold or None
    if "external_engine" in sent:
        engine_id = None if is_diffusion_model else request.external_engine or None
        # Check only a change: a client may resend the stored value, and a
        # launcher or draft removed later must not block other fields.
        if engine_id is not None and engine_id != current_settings.external_engine:
            if engine_id == TRANSFORMERS_ENGINE:
                reason = transformers_engine_problem(
                    staged.engine_type,
                    _get_global_settings().integrations.transformers_engine_enabled,
                    entry.model_path,
                )
                if reason:
                    raise HTTPException(status_code=400, detail=reason)
            elif engine_id not in EXTERNAL_ENGINES:
                raise HTTPException(
                    status_code=400, detail=f"Unknown external engine: {engine_id}"
                )
            else:
                target, reason = await asyncio.to_thread(
                    engine_pool.splash_target,
                    model_id,
                    current_settings,
                    staged.engine_type,
                )
                if target is None:
                    raise HTTPException(status_code=400, detail=reason)
        current_settings.external_engine = engine_id
    # DFlash settings
    if "dflash_enabled" in sent:
        new_dflash_enabled = (
            False if is_diffusion_model else bool(request.dflash_enabled)
        )
        if new_dflash_enabled:
            compat_ok, compat_reason = _dflash_compat_for_model(
                {
                    "model_path": entry.model_path,
                    "config_model_type": entry.config_model_type,
                    "engine_type": staged.engine_type,
                }
            )
            if not compat_ok:
                raise HTTPException(status_code=400, detail=compat_reason)
        current_settings.dflash_enabled = new_dflash_enabled
    if "dflash_draft_model" in sent:
        current_settings.dflash_draft_model = request.dflash_draft_model or None
    if "dflash_draft_quant_enabled" in sent:
        current_settings.dflash_draft_quant_enabled = (
            bool(request.dflash_draft_quant_enabled)
            if request.dflash_draft_quant_enabled is not None
            else None
        )
    if "dflash_draft_quant_weight_bits" in sent:
        current_settings.dflash_draft_quant_weight_bits = (
            int(request.dflash_draft_quant_weight_bits)
            if request.dflash_draft_quant_weight_bits is not None
            else None
        )
    if "dflash_draft_quant_group_size" in sent:
        current_settings.dflash_draft_quant_group_size = (
            int(request.dflash_draft_quant_group_size)
            if request.dflash_draft_quant_group_size is not None
            else None
        )
    if "dflash_draft_window_size" in sent:
        # 0 / None / negative -> use the checkpoint's window.
        value = request.dflash_draft_window_size
        current_settings.dflash_draft_window_size = (
            int(value) if value and value > 0 else None
        )
    if "dflash_block_size" in sent:
        value = request.dflash_block_size
        current_settings.dflash_block_size = (
            int(value) if value is not None and value > 0 else None
        )
    if "dflash_verify_mode" in sent:
        current_settings.dflash_verify_mode = request.dflash_verify_mode

    # Native MTP (mlx-lm PR 990 / PR 15 monkey-patch)
    if "mtp_enabled" in sent:
        new_mtp_enabled = False if is_diffusion_model else bool(request.mtp_enabled)
        if new_mtp_enabled:
            # Same gate as the toggle status in the model list, which also
            # accepts MiniMax M3.1 through its bundled dspark/ draft.
            compat_ok, compat_reason = _mtp_compat_for_model(
                {
                    "model_path": entry.model_path,
                    "config_model_type": entry.config_model_type,
                    "engine_type": staged.engine_type,
                }
            )
            if not compat_ok:
                raise HTTPException(status_code=400, detail=compat_reason)
            # Mutual exclusion with DFlash — ModelSettings.__post_init__
            # also enforces this, but we surface a clearer error here.
            dflash_after = (
                bool(request.dflash_enabled)
                if "dflash_enabled" in sent
                else current_settings.dflash_enabled
            )
            if dflash_after:
                raise HTTPException(
                    status_code=400,
                    detail="MTP and DFlash cannot both be enabled; choose one speculative-decoding path.",
                )
        current_settings.mtp_enabled = new_mtp_enabled

    # VLM MTP (mlx-vlm f96138e+, gemma4_assistant drafter)
    if "vlm_mtp_enabled" in sent:
        new_vlm_mtp = False if is_diffusion_model else bool(request.vlm_mtp_enabled)
        if new_vlm_mtp:
            drafter_after = (
                request.vlm_mtp_draft_model
                if "vlm_mtp_draft_model" in sent
                else current_settings.vlm_mtp_draft_model
            )
            if not drafter_after:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "vlm_mtp_enabled requires vlm_mtp_draft_model "
                        "(path to a gemma4_assistant drafter, "
                        "e.g. 'gemma-4-26B-A4B-it-assistant')."
                    ),
                )
            # Mutex enforced again at ModelSettings.__post_init__ for
            # last-mile safety, but surface a clearer error here.
            for other_field, other_label in (
                ("dflash_enabled", "DFlash"),
                ("specprefill_enabled", "SpecPrefill"),
                ("mtp_enabled", "MTP"),
                ("turboquant_kv_enabled", "KV cache compression"),
            ):
                other_after = (
                    bool(getattr(request, other_field))
                    if other_field in sent
                    else getattr(current_settings, other_field)
                )
                if other_after:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"vlm_mtp_enabled and {other_label} cannot both be "
                            "enabled; choose one speculative-decoding path."
                        ),
                    )
        current_settings.vlm_mtp_enabled = new_vlm_mtp
    if "vlm_mtp_draft_model" in sent:
        current_settings.vlm_mtp_draft_model = request.vlm_mtp_draft_model or None
    if "vlm_mtp_draft_block_size" in sent:
        current_settings.vlm_mtp_draft_block_size = request.vlm_mtp_draft_block_size
    if "loopcd_enabled" in sent:
        current_settings.loopcd_enabled = bool(
            request.loopcd_enabled and entry.config_model_type == "inkling2_loop"
        )
    if "loopcd_skip_thinking" in sent:
        current_settings.loopcd_skip_thinking = bool(request.loopcd_skip_thinking)
    touched = set(sent)
    if "lora_adapter" in sent:
        new_adapter = None if is_diffusion_model else request.lora_adapter or None
        if new_adapter == current_settings.lora_adapter:
            # Whole-payload saves resend it; only a change is checked (#4217).
            touched.discard("lora_adapter")
        current_settings.lora_adapter = new_adapter

    # Draft usability is only enforced for a feature that is on: the admin UI
    # re-sends the whole payload, so a draft directory deleted from disk (or a
    # path imported from another machine) must not reject saves that never
    # enable the feature. The parked value is kept verbatim, exactly as #4217
    # settled for DFlash. The profile routes apply the same rule through
    # _draft_usability_problem.
    draft_problem = _draft_usability_problem(
        current_settings.to_dict(), touched, entry
    )
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)

    if "reasoning_parser" in sent:
        current_settings.reasoning_parser = request.reasoning_parser or None
    if "guided_grammar_enabled" in sent:
        current_settings.guided_grammar_enabled = (
            request.guided_grammar_enabled or False
        )
    if "guided_grammar" in sent:
        grammar = request.guided_grammar.strip() if request.guided_grammar else None
        current_settings.guided_grammar = grammar or None
    _validate_model_settings(staged, current_settings.to_dict())
    if request.is_pinned is not None:
        current_settings.is_pinned = request.is_pinned
    if request.is_default is not None:
        current_settings.is_default = request.is_default
    if request.is_hidden is not None:
        current_settings.is_hidden = request.is_hidden
    if request.is_favorite is not None:
        current_settings.is_favorite = request.is_favorite
    if "trust_remote_code" in sent:
        current_settings.trust_remote_code = bool(request.trust_remote_code)
    if "skip_vision_encoder" in sent:
        current_settings.skip_vision_encoder = bool(request.skip_vision_encoder)
    if "embedding_audio_enabled" in sent:
        current_settings.embedding_audio_enabled = bool(
            request.embedding_audio_enabled
        )
    if "embedding_audio_max_seconds" in sent:
        current_settings.embedding_audio_max_seconds = (
            request.embedding_audio_max_seconds
        )
    if "embedding_query_prompt" in sent:
        current_settings.embedding_query_prompt = request.embedding_query_prompt or None
    if "embedding_document_prompt" in sent:
        current_settings.embedding_document_prompt = (
            request.embedding_document_prompt or None
        )
    if "hot_cache_max_size" in sent:
        current_settings.hot_cache_max_size = request.hot_cache_max_size
    stops_keeping_cache = False
    if "keep_hot_cache_on_unload" in sent:
        keep = bool(request.keep_hot_cache_on_unload)
        stops_keeping_cache = current_settings.keep_hot_cache_on_unload and not keep
        current_settings.keep_hot_cache_on_unload = keep

    if is_diffusion_model:
        _sanitize_diffusion_model_settings(current_settings)

    # If an active profile was set, clear it when the user's save diverges
    # from the profile's stored values.  Only compare fields present in
    # both the profile and the current settings — new fields in the model
    # settings that the profile doesn't have are silently merged in, and
    # removed fields (no longer in the profile) are skipped.
    if current_settings.active_profile_name:
        profile = settings_manager.get_profile(
            model_id, current_settings.active_profile_name
        )
        if profile is None:
            current_settings.active_profile_name = None
        else:
            profile_settings = profile.get("settings", {}) or {}
            candidate = current_settings.to_dict()
            diverged = False
            for key, expected in filter_profile_fields(profile_settings).items():
                if candidate.get(key) != expected:
                    diverged = True
                    break
            if diverged:
                current_settings.active_profile_name = None
            else:
                new_fields = {
                    k: v
                    for k, v in candidate.items()
                    if k not in profile_settings and k not in EXCLUDED_FROM_PROFILES
                }
                if new_fields:
                    profile_settings.update(new_fields)
                    profile["settings"] = profile_settings
                    settings_manager.update_profile(
                        model_id,
                        current_settings.active_profile_name,
                        settings=profile_settings,
                    )

    settings_manager.set_settings(model_id, current_settings)

    if "hot_cache_max_size" in sent:
        # Lowering the limit evicts blocks, which may wait for the SSD writer.
        await asyncio.to_thread(
            engine_pool.apply_model_hot_cache_limit, model_id, current_settings
        )
    if stops_keeping_cache:
        await asyncio.to_thread(engine_pool.close_kept_caches, {model_id})
    if "max_concurrent_requests" in sent:
        await engine_pool.apply_model_concurrency_limit(model_id)
    if request.is_pinned is not None:
        entry.is_pinned = request.is_pinned
    if request.is_default is not None and server_state:
        if request.is_default:
            server_state.default_model = model_id
        elif server_state.default_model == model_id:
            server_state.default_model = None
    if "model_type_override" in sent:
        entry.model_type = staged.model_type
        entry.engine_type = staged.engine_type
    _release_unused_helper(settings_manager, dropped_helper)
    helper_fields = {"prefill_helper_node_id", "prefill_helper_layers"}
    if not _oq_a8_kernels_available():
        # A8 here reaches only the helper's layers.
        helper_fields |= {"a8_prefill_enabled", "a8_prefill_min_tokens"}
    if helper_fields & set(sent):
        if hasattr(entry.engine, "configure_prefill_helper"):
            # Applied to the loaded model in place; no reload.
            entry.engine.configure_prefill_helper(current_settings)
        else:
            prepare_prefill_helper(entry, current_settings)

    # A failed load is cached to prevent clients from retrying the same broken
    # configuration on every request. Clear that cache only when the effective
    # load-time configuration changed so the next request can try the new
    # configuration without requiring a full model rescan.
    current_load_signature = engine_pool._engine_runtime_signature(
        model_id, current_settings
    )
    if entry.load_failed and (
        prev_engine_type != entry.engine_type
        or prev_load_signature != current_load_signature
    ):
        engine_pool._clear_load_failure(entry)
        logger.info(
            "Cleared cached load failure for %s after load-time settings changed.",
            model_id,
        )

    # Auto-unload (and re-load if pinned) when a setting that only takes
    # effect at engine construction time is changed on a loaded model.
    requires_reload = entry.engine is not None and (
        ("model_type_override" in sent and entry.engine_type != prev_engine_type)
        # Runtime-signature fields are engine-construction settings. This
        # catches Qwen ANE controls (and future signature additions) without
        # requiring a second hand-maintained field list here.
        or prev_load_signature != current_load_signature
        # Only an unload releases a SpecPrefill draft that is no longer used.
        or (
            prev_specprefill_draft
            and prev_specprefill_draft != specprefill_draft(current_settings)
            and prev_specprefill_draft
            == getattr(entry.engine, "specprefill_draft_path", None)
        )
        or "index_cache_freq" in sent
        or "dflash_enabled" in sent
        or "dflash_draft_model" in sent
        or "dflash_draft_quant_enabled" in sent
        or "dflash_draft_quant_weight_bits" in sent
        or "dflash_draft_quant_group_size" in sent
        or "dflash_draft_window_size" in sent
        or "dflash_block_size" in sent
        or "dflash_verify_mode" in sent
        # trust_remote_code is plumbed at model load time; toggling it on
        # an already-loaded engine has no effect until reload.
        or "trust_remote_code" in sent
    )
    auto_unloaded = False
    auto_reloaded = False
    reload_deferred = False
    if requires_reload:
        was_pinned = entry.is_pinned
        try:
            logger.info(
                f"Settings changed for loaded model {model_id}, auto-unloading."
            )
            # Busy engines (requests, benchmark runs) unload after they drain.
            auto_unloaded = await engine_pool.request_unload(
                model_id, reason="settings changed", abort_active=False
            )
            reload_deferred = not auto_unloaded
        except Exception as e:
            logger.warning(f"Auto-unload failed for {model_id}: {e}")
        if auto_unloaded and was_pinned:
            try:
                await engine_pool.get_engine(model_id)
                auto_reloaded = True
                logger.info(f"Auto-reloaded pinned model {model_id} with new settings.")
            except Exception as e:
                logger.warning(f"Auto-reload failed for pinned model {model_id}: {e}")

    return {
        "success": True,
        "model_id": model_id,
        "settings": current_settings.to_dict(),
        "model_type": entry.model_type,
        "engine_type": entry.engine_type,
        "requires_reload": requires_reload,
        "auto_unloaded": auto_unloaded,
        "auto_reloaded": auto_reloaded,
        "reload_deferred": reload_deferred,
    }


# =============================================================================
# Profile & Template endpoints
# =============================================================================


def _require_settings_manager():
    mgr = _get_settings_manager()
    if mgr is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return mgr


def _require_model(model_id: str):
    pool = _get_engine_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    entry = pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return entry


def _model_aliases(
    settings_manager, *, exclude_model_id: str | None = None
) -> dict[str, str]:
    aliases = {
        alias: mid
        for mid, ms in settings_manager.get_all_settings().items()
        if mid != exclude_model_id
        for alias in ms.all_aliases()
    }
    for alias, mid in settings_manager.get_unloaded_alias_owners().items():
        if mid != exclude_model_id:
            aliases.setdefault(alias, mid)
    return aliases


def _raise_if_alias_taken(
    alias_value: str,
    *,
    model_id: str,
    settings_manager,
    engine_pool,
):
    owner = _model_aliases(settings_manager, exclude_model_id=model_id).get(
        alias_value
    )
    if owner is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Alias '{alias_value}' is already used by model '{owner}'",
        )
    for mid in engine_pool._entries:
        if mid != model_id and mid.lower() == alias_value.lower():
            raise HTTPException(
                status_code=400,
                detail=f"Alias '{alias_value}' conflicts with model directory name '{mid}'",
            )


def _raise_if_profile_id_conflicts_model_id(
    candidate_id: str,
    *,
    model_id: str,
    engine_pool,
):
    for existing_id in engine_pool.get_model_ids():
        if existing_id != model_id and existing_id == candidate_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Exposed profile model ID '{candidate_id}' conflicts with "
                    f"model directory name '{existing_id}'"
                ),
            )


def _raise_if_alias_conflicts_exposed_profiles(
    *,
    alias_value: str,
    model_id: str,
    settings_manager,
    engine_pool,
):
    exposed_ids = settings_manager.get_exposed_profile_model_ids()
    if alias_value in exposed_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Alias '{alias_value}' conflicts with an exposed profile model ID",
        )

    aliases = _model_aliases(settings_manager, exclude_model_id=model_id)
    for profile in settings_manager.list_profiles(model_id):
        if not profile.get("expose_as_model"):
            continue
        api_name = profile.get("api_name") or profile["name"]
        candidate_id = f"{alias_value}:{api_name}"
        _raise_if_profile_id_conflicts_model_id(
            candidate_id,
            model_id=model_id,
            engine_pool=engine_pool,
        )
        if candidate_id in aliases:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Alias '{alias_value}' would expose profile model ID "
                    f"'{candidate_id}', which conflicts with model alias "
                    f"for '{aliases[candidate_id]}'"
                ),
            )
        other_exposed_ids = settings_manager.get_exposed_profile_model_ids(
            exclude_model_id=model_id,
            exclude_profile_name=profile["name"],
        )
        if candidate_id in other_exposed_ids:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Alias '{alias_value}' would expose duplicate profile "
                    f"model ID '{candidate_id}'"
                ),
            )


def _validate_model_settings(entry, settings):
    from ..model_settings import validate_moe_expert_offload

    if settings.get("lora_adapter"):
        if getattr(entry, "engine_type", None) not in ("batched", "vlm"):
            raise HTTPException(
                status_code=400,
                detail="A LoRA adapter applies only to language and VLM models.",
            )
        conflict = lora_adapter_conflict(settings)
        if conflict:
            raise HTTPException(
                status_code=400,
                detail=f"A LoRA adapter cannot be combined with {conflict}.",
            )
    try:
        validate_moe_expert_offload(
            settings, model_type=getattr(entry, "config_model_type", None)
        )
        if settings.get("moe_expert_offload_enabled"):
            from ..patches.moe_offload_compat import moe_offload_compatibility

            supported, reason = moe_offload_compatibility(entry.model_path)
            if not supported:
                raise ValueError(reason)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if "a8_prefill_min_tokens" in settings:
        value = settings["a8_prefill_min_tokens"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise HTTPException(
                status_code=400, detail="A8 prefill min tokens must be at least 1."
            )
    model_path = getattr(entry, "model_path", "") or ""
    if (
        settings.get("a8_prefill_enabled")
        and not reads_a8(model_path, entry.config_model_type)
    ) or (
        settings.get("qwen35_ane_prefill_enabled") and is_oqh_checkpoint(model_path)
    ):
        raise HTTPException(status_code=400, detail=_OQH_PREFILL_REASON)
    if settings.get("a8_prefill_enabled"):
        if not _oq_a8_model_supported(getattr(entry, "config_model_type", "")):
            raise HTTPException(
                status_code=400,
                detail=(
                    "A8 prefill is available only for Qwen3.5/3.6/3.8, "
                    "Qwen3.8-Flash-Next, DeepSeek V4.1, MiniMax M3, "
                    "Muse Glimmer and Mistral Large 5 models."
                ),
            )
        if settings.get("qwen35_ane_prefill_enabled"):
            raise HTTPException(
                status_code=400,
                detail="ANE prefill and A8 prefill cannot both be enabled.",
            )
    if any(key.startswith("qwen35_ane_prefill_") for key in settings):
        try:
            validate_ane_prefill(settings, entry.config_model_type)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    if entry.config_model_type == "k2_horizon":
        from ..patches.k2_horizon import validate_chat_template_kwargs

        kwargs = dict(settings.get("chat_template_kwargs") or {})
        if settings.get("enable_thinking") is not None:
            kwargs["enable_thinking"] = settings["enable_thinking"]
        validate_chat_template_kwargs(kwargs)

    if not _entry_is_diffusion_model(entry):
        # Use the same conflict rules and output-setting precedence as profile apply.
        resolved, _ = resolve_vlm_mtp_conflicts(settings)
        try:
            ModelSettings.from_dict(resolved)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/api/models/{model_id}/profiles")
async def list_model_profiles(
    model_id: str,
    is_admin: bool = Depends(require_admin),
):
    mgr = _require_settings_manager()
    _require_model(model_id)
    return {"profiles": mgr.list_profiles(model_id)}


@router.post("/api/models/{model_id}/profiles")
async def create_model_profile(
    model_id: str,
    request: CreateProfileRequest,
    is_admin: bool = Depends(require_admin),
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    # Profiles never carry the helper Mac; A8 checks need the model's own.
    helper = mgr.get_settings(model_id).prefill_helper_node_id
    settings = {"prefill_helper_node_id": helper, **(request.settings or {})}
    _validate_model_settings(entry, settings)
    # A profile that turns a feature on owns its draft: an exposed profile is
    # applied at request time, so its content must be loadable too. A profile
    # that only parks a draft stays editable unless it is exposed over a base
    # model that has the feature on.
    draft_problem = _profile_draft_problem(
        mgr, model_id, settings, request.expose_as_model
    )
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)
    engine_pool = _get_engine_pool()
    try:
        profile = mgr.save_profile(
            model_id=model_id,
            name=request.name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings or {},
            source_template=request.source_template,
            expose_as_model=request.expose_as_model,
            api_name=request.api_name,
            reserved_model_ids=(
                set(engine_pool.get_model_ids()) if engine_pool is not None else None
            ),
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    if request.also_save_as_template:
        try:
            mgr.upsert_template(
                name=request.name,
                display_name=request.display_name,
                description=request.description,
                settings=filter_universal_fields(request.settings or {}),
            )
        except InvalidProfileNameError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {"profile": profile}


@router.put("/api/models/{model_id}/profiles/{name}")
async def update_model_profile(
    model_id: str,
    name: str,
    request: UpdateProfileRequest,
    is_admin: bool = Depends(require_admin),
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    # Profiles never carry the helper Mac; A8 checks need the model's own.
    helper = mgr.get_settings(model_id).prefill_helper_node_id
    _validate_model_settings(
        entry, {"prefill_helper_node_id": helper, **(request.settings or {})}
    )
    stored = mgr.get_profile(model_id, name) or {}
    draft_problem = _profile_draft_problem(
        mgr,
        model_id,
        (stored.get("settings") or {}) if request.settings is None else request.settings,
        stored.get("expose_as_model") if request.expose_as_model is None
        else request.expose_as_model,
    )
    if draft_problem:
        raise HTTPException(status_code=422, detail=draft_problem)
    engine_pool = _get_engine_pool()
    try:
        updated = mgr.update_profile(
            model_id=model_id,
            name=name,
            new_name=request.new_name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings,
            source_template=request.source_template,
            expose_as_model=request.expose_as_model,
            api_name=request.api_name,
            reserved_model_ids=(
                set(engine_pool.get_model_ids()) if engine_pool is not None else None
            ),
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")

    if request.also_save_as_template and request.settings is not None:
        try:
            mgr.upsert_template(
                name=updated["name"],
                display_name=updated["display_name"],
                description=updated.get("description"),
                settings=filter_universal_fields(request.settings),
            )
        except InvalidProfileNameError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {"profile": updated}


@router.delete("/api/models/{model_id}/profiles/{name}")
async def delete_model_profile(
    model_id: str,
    name: str,
    is_admin: bool = Depends(require_admin),
):
    mgr = _require_settings_manager()
    _require_model(model_id)
    if not mgr.delete_profile(model_id, name):
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    return {"deleted": True, "name": name}


@router.post("/api/models/{model_id}/profiles/{name}/apply")
async def apply_model_profile(
    model_id: str,
    name: str,
    is_admin: bool = Depends(require_admin),
):
    mgr = _require_settings_manager()
    entry = _require_model(model_id)
    stored = mgr.get_profile(model_id, name)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    # The sanitizer sees the merged result, where every key is present, so the
    # profile's own fields are what decide whether this apply turns a feature
    # on. Without that gate an apply that never enables a feature would be
    # rejected by a draft directory the profile does not even name.
    touched = set(stored.get("settings") or {})
    is_diffusion_model = _entry_is_diffusion_model(entry)

    def sanitizer(settings):
        if is_diffusion_model:
            _sanitize_diffusion_settings_dict(settings)
        _validate_model_settings(entry, settings)
        draft_problem = _draft_usability_problem(settings, touched, entry)
        if draft_problem:
            raise HTTPException(status_code=422, detail=draft_problem)

    try:
        applied = mgr.apply_profile(model_id, name, settings_sanitizer=sanitizer)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if applied is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
    if is_diffusion_model:
        _sanitize_diffusion_model_settings(applied)
        mgr.set_settings(model_id, applied)
    return {"model_id": model_id, "settings": applied.to_dict()}


@router.post("/api/models/{model_id}/profile-templates/{name}/apply")
async def apply_model_template(
    model_id: str,
    name: str,
    is_admin: bool = Depends(require_admin),
):
    mgr = _require_settings_manager()
    entry = _require_model(model_id)

    def sanitizer(settings):
        if _entry_is_diffusion_model(entry):
            _sanitize_diffusion_settings_dict(settings)
        _validate_model_settings(entry, settings)

    try:
        applied = mgr.apply_template(model_id, name, settings_sanitizer=sanitizer)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if applied is None:
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"model_id": model_id, "settings": applied.to_dict()}


# =============================================================================
# Settings snapshots: reset / recipe / optimal
# =============================================================================

# Benchmark rows are compared at one fixed prompt length so PP numbers are
# comparable; 4096 has the most uploads carrying a settings snapshot.
OPTIMAL_CONTEXT_LENGTH = 4096
# Candidates shown per ranking (best PP, best TG); the user picks one.
OPTIMAL_CANDIDATES_PER_RANK = 3
_NOT_FOR_DIFFUSION = ("dflash", "specprefill", "vlm_mtp", "mtp")


def _installed_model_refs() -> list[tuple[str, str | None]]:
    pool = _get_engine_pool()
    if pool is None:
        return []
    return [
        (model_id, getattr(pool.get_entry(model_id), "model_path", None))
        for model_id in pool.get_model_ids()
    ]


def _resolve_draft(snapshot: dict, key: str, refs, *, use_path: bool) -> str | None:
    """Replace a draft reference with the installed id/path; return a problem."""
    value = snapshot.get(key)
    if not value:
        return f"{key} is required"
    model_id, model_path = resolve_draft_reference(value, refs)
    if model_id is None:
        return f"draft model '{value}' is not installed"
    snapshot[key] = (model_path or model_id) if use_path else model_id
    return None


def _vlm_mtp_recipe_problem(entry, draft_id: str) -> str | None:
    if entry.engine_type != "vlm":
        return "VLM MTP requires a VLM engine"
    draft_entry = _get_engine_pool().get_entry(draft_id)
    try:
        target = json.loads((Path(entry.model_path) / "config.json").read_text())
        draft = json.loads((Path(draft_entry.model_path) / "config.json").read_text())
    except (OSError, ValueError) as error:
        return f"cannot read VLM MTP model configuration: {error}"
    if not isinstance(target, dict) or not isinstance(draft, dict):
        return "VLM MTP model configurations must be JSON objects"
    target_type = str(target.get("model_type", "")).replace("-", "_").lower()
    draft_type = draft.get("model_type")
    if target_type in ("gemma4", "gemma4_unified", "gemma4_text"):
        compatible = draft_type in ("gemma4_assistant", "gemma4_unified_assistant")
    elif target_type.startswith(("qwen3_5", "qwen3_6", "qwen3_8")):
        compatible = draft_type == "qwen3_5_mtp"
    else:
        compatible = False
    if not compatible:
        return f"VLM MTP drafter '{draft_type}' is not compatible with '{target_type}'"
    target_text = target.get("text_config") or target
    draft_text = draft.get("text_config") or draft
    if not isinstance(target_text, dict) or not isinstance(draft_text, dict):
        return "VLM MTP text configurations must be JSON objects"
    for key in ("hidden_size", "vocab_size"):
        target_value = target_text.get(key)
        draft_value = (
            draft.get("backbone_hidden_size")
            if key == "hidden_size" and draft_type.startswith("gemma4")
            else draft_text.get(key)
        )
        if (
            target_value is not None
            and draft_value is not None
            and target_value != draft_value
        ):
            return f"VLM MTP target and drafter have different {key} values"
    return None


def _feature_problem(
    entry, group: FeatureGroup, snapshot: dict, refs, skipped: list
) -> str | None:
    """Return why ``group`` cannot run on ``entry``, patching ``snapshot`` in place.

    Draft references are rewritten to installed paths; that adjustment does
    not reject the group.
    """
    info = {
        "model_path": entry.model_path,
        "config_model_type": entry.config_model_type,
        "engine_type": entry.engine_type,
    }
    name = group.name
    if name in _NOT_FOR_DIFFUSION and _entry_is_diffusion_model(entry):
        return "not supported for diffusion models"
    if name == "dflash":
        if group_enabled(snapshot, group):
            ok, reason = _dflash_compat_for_model(info)
            if not ok:
                return reason or "DFlash is not available for this model"
            problem = _resolve_draft(
                snapshot, "dflash_draft_model", refs, use_path=True
            )
            if problem:
                return problem
        return None
    if name == "specprefill":
        return _resolve_draft(snapshot, "specprefill_draft_model", refs, use_path=True)
    if name == "vlm_mtp":
        problem = _resolve_draft(snapshot, "vlm_mtp_draft_model", refs, use_path=False)
        if problem:
            return problem
        return _vlm_mtp_recipe_problem(entry, snapshot["vlm_mtp_draft_model"])
    if name == "mtp":
        ok, reason = _mtp_compat_for_model(info)
        if not ok:
            return reason or "Lightning MTP is not available for this model"
        for key in ("mtp_adaptive_max_depth", "mtp_fixed_depth"):
            depth = snapshot.get(key)
            if depth is not None and (
                isinstance(depth, bool)
                or not isinstance(depth, int)
                or not 1 <= depth <= MAX_LIGHTNING_MTP_DRAFT_TOKENS
            ):
                snapshot.pop(key, None)
        return None
    if name in ("turboquant", "index_cache"):
        is_paro, reason = _paroquant_compat_for_model(info)
        return reason if is_paro else None
    if (name == "ane_prefill" and is_oqh_checkpoint(entry.model_path)) or (
        name == "a8_prefill"
        and not reads_a8(entry.model_path, entry.config_model_type)
    ):
        return _OQH_PREFILL_REASON
    if name == "ane_prefill":
        try:
            validate_ane_prefill(snapshot, entry.config_model_type)
        except ValueError as error:
            return str(error)
        return _ane_prefill_budget_error(snapshot, entry.config_model_type)
    if name == "a8_prefill":
        if not _oq_a8_model_supported(entry.config_model_type):
            return (
                "A8 prefill is available only for Qwen3.5/3.6/3.8, "
                "Qwen3.8-Flash-Next, DeepSeek V4.1, MiniMax M3, "
                "Muse Glimmer and Mistral Large 5 models."
            )
        if not _oq_a8_kernels_available() and not snapshot.get(
            "prefill_helper_node_id"
        ):
            return (
                "A8 prefill needs the native prefill kernels and a Metal "
                "device with native INT8 tensor operations."
            )
        return None
    if name == "moe_expert_offload":
        try:
            validate_moe_expert_offload(snapshot, model_type=entry.config_model_type)
        except ValueError as error:
            return str(error)
        supported, reason = moe_offload_compatibility(entry.model_path)
        return None if supported else (reason or "not supported for this model")
    return None


def _note_conflict(feature: str, conflicts: list, skipped: list) -> None:
    if conflicts:
        skipped.append(
            {"feature": feature, "reason": f"cannot be combined with {', '.join(conflicts)}"}
        )


async def _apply_settings_snapshot(
    entry, model_id: str, snapshot: dict, *, reset: bool = False
) -> dict:
    """Replace a model's settings with a snapshot and persist through the PUT path.

    Scoped fields the snapshot does not name fall back to their defaults, so
    the result matches the environment the snapshot came from. Features this
    install cannot run are dropped and reported in ``skipped``. ``reset``
    applies the model's recommended sampling settings over every settings
    field, so the model returns to the values it started with.
    """
    mgr = _require_settings_manager()
    skipped: list[dict] = []
    if reset:
        cleaned = _get_engine_pool().recommended_sampling_settings(entry)
        scope = set(ALL_FIELDS) & set(ModelSettingsRequest.model_fields)
    else:
        cleaned = clean_snapshot(snapshot)
        if not cleaned:
            raise HTTPException(
                status_code=400, detail="Recipe contains no applicable settings"
            )
        refs = _installed_model_refs()
        for group in FEATURE_GROUPS:
            # Inactive controls can still require local validation.
            if not group_enabled(cleaned, group) and group.name != "ane_prefill":
                continue
            try:
                reason = _feature_problem(entry, group, cleaned, refs, skipped)
            except (TypeError, ValueError) as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            if reason is None:
                continue
            cleaned = drop_group(cleaned, group)
            skipped.append({"feature": group.name, "reason": reason})
        scope = recipe_scope(cleaned, _UPLOADED_SETTING_FIELDS)

    current = mgr.get_settings(model_id).to_dict()
    candidate = build_candidate(current, cleaned, scope)
    if _entry_is_diffusion_model(entry):
        _sanitize_diffusion_settings_dict(candidate)
    candidate, conflicts = resolve_vlm_mtp_conflicts(candidate)
    _note_conflict("vlm_mtp", conflicts, skipped)
    candidate, conflicts = resolve_qwen35_prefill_conflicts(candidate)
    _note_conflict("a8_prefill", conflicts, skipped)
    candidate, conflicts = resolve_lora_conflicts(candidate)
    for name in conflicts:
        feature = name.removesuffix("_enabled").removesuffix("_node_id")
        _note_conflict(feature, ["lora_adapter"], skipped)
    try:
        ModelSettings.from_dict(candidate)
        _validate_model_settings(entry, candidate)
        diff = settings_diff(candidate, current, scope)
        request = ModelSettingsRequest(**diff)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    if diff:
        result = await update_model_settings(model_id, request, is_admin=True)
    else:
        result = {
            "success": True,
            "model_id": model_id,
            "settings": current,
            "model_type": entry.model_type,
            "engine_type": entry.engine_type,
            "requires_reload": False,
            "auto_unloaded": False,
            "auto_reloaded": False,
            "reload_deferred": False,
        }
    if reset:
        # Metadata the PUT contract does not carry.
        settings = mgr.get_settings(model_id)
        settings.display_name = None
        settings.description = None
        settings.active_profile_name = None
        mgr.set_settings(model_id, settings)
        result["settings"] = settings.to_dict()
    saved = result["settings"]
    applied = {
        key: saved.get(key, DEFAULTS[key])
        for key in sorted(ALL_FIELDS if reset else scope)
    }
    return {
        **result,
        "applied": applied,
        "skipped": skipped,
        "changed": saved != current,
    }


async def _fetch_omlx_ai(url: str, params: dict | None = None) -> dict:
    """GET JSON from omlx.ai through the server; failures surface as 502."""
    try:
        resp = await asyncio.to_thread(
            requests.get, url, params=params, headers=OMLX_AI_HEADERS, timeout=10
        )
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"omlx.ai lookup failed: {error}"
        ) from error
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=_sanitize_upload_error(resp))
    try:
        data = resp.json()
    except Exception as error:
        raise HTTPException(
            status_code=502, detail=f"Invalid JSON from omlx.ai: {error}"
        ) from error
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="Unexpected response from omlx.ai")
    return data


def _candidate_summary(row: dict) -> dict:
    return {
        "benchmark_id": row.get("id"),
        "benchmark_url": row.get("url"),
        "pp_tps": row.get("pp_tps"),
        "tg_tps": row.get("tg_tps"),
        "quantization": row.get("quantization"),
        "omlx_version": row.get("omlx_version"),
        "created_at": row.get("created_at"),
        "context_profile": row.get("context_profile"),
        "memory_gb": row.get("memory_gb"),
    }


@router.post("/api/models/{model_id}/settings/reset")
async def reset_model_settings(
    model_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Return every setting of a model to the value it starts with."""
    entry = _require_model(model_id)
    return await _apply_settings_snapshot(entry, model_id, {}, reset=True)


@router.post("/api/models/{model_id}/settings/recipe")
async def apply_settings_recipe(
    model_id: str,
    request: ApplyRecipeRequest,
    is_admin: bool = Depends(require_admin),
):
    """Decode a pasted recipe and apply it, dropping features this install lacks."""
    entry = _require_model(model_id)
    try:
        snapshot = decode_recipe(request.recipe)
    except RecipeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return await _apply_settings_snapshot(entry, model_id, snapshot)


@router.get("/api/models/{model_id}/settings/optimal")
async def list_optimal_candidates(
    model_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Best omlx.ai benchmarks for this chip and model, by PP and by TG.

    Rows from the same chip with the same or less memory qualify, since they
    reproduce on this machine. The lookup is proxied through the server like
    the preset refresh so the browser does not depend on omlx.ai CORS
    headers. Only rows carrying a settings snapshot are returned; the user
    picks one to apply.
    """
    _require_model(model_id)
    device = await asyncio.to_thread(_local_device_info)
    chip_name = device["chip_name"]
    chip_variant = device["chip_variant"] or ""
    model_name = _upload_model_name(model_id)
    groups: dict[str, list[dict]] = {}
    for sort in ("pp", "tg"):
        params = {
            "chip": chip_name,
            "variant": chip_variant,
            "memory_gb": device["memory_gb"],
            "model": model_name,
            "context": OPTIMAL_CONTEXT_LENGTH,
            "limit": OPTIMAL_CANDIDATES_PER_RANK,
            "sort": sort,
        }
        data = await _fetch_omlx_ai(OMLX_AI_BEST_URL, params)
        rows = data.get("results") or []
        groups[sort] = [
            _candidate_summary(row)
            for row in rows
            if isinstance(row, dict) and row.get("id")
        ]
    found = bool(groups["pp"] or groups["tg"])
    return {
        "found": found,
        "model_name": model_name,
        "device": {
            "chip_name": chip_name,
            "chip_variant": chip_variant,
            "memory_gb": device["memory_gb"],
        },
        "context_length": OPTIMAL_CONTEXT_LENGTH,
        "by_pp": groups["pp"],
        "by_tg": groups["tg"],
        "search_url": search_url(
            chip_name,
            chip_variant,
            model_name,
            OPTIMAL_CONTEXT_LENGTH,
            device["memory_gb"],
        ),
    }


@router.post("/api/models/{model_id}/settings/optimal")
async def apply_optimal_settings(
    model_id: str,
    request: ApplyOptimalRequest,
    is_admin: bool = Depends(require_admin),
):
    """Apply the settings snapshot of one omlx.ai benchmark result."""
    entry = _require_model(model_id)
    row = await _fetch_omlx_ai(f"{OMLX_AI_API_URL}/{request.benchmark_id}")
    snapshot = row.get("model_settings")
    if not isinstance(snapshot, dict) or not snapshot:
        raise HTTPException(
            status_code=400, detail="This benchmark result has no settings snapshot"
        )
    applied = await _apply_settings_snapshot(entry, model_id, snapshot)
    summary = _candidate_summary(row)
    summary["benchmark_url"] = (
        f"https://omlx.ai/benchmarks/performance/{request.benchmark_id}"
    )
    return {**summary, **applied}


@router.get("/api/profile-fields")
async def get_profile_fields(is_admin: bool = Depends(require_admin)):
    from ..model_profiles import (
        MODEL_SPECIFIC_PROFILE_FIELDS,
        UNIVERSAL_PROFILE_FIELDS,
    )

    return {
        "universal": list(UNIVERSAL_PROFILE_FIELDS),
        "model_specific": list(MODEL_SPECIFIC_PROFILE_FIELDS),
    }


@router.get("/api/profile-templates")
async def list_templates(is_admin: bool = Depends(require_admin)):
    mgr = _require_settings_manager()
    return {"templates": mgr.list_templates()}


@router.post("/api/profile-templates")
async def create_template(
    request: CreateTemplateRequest,
    is_admin: bool = Depends(require_admin),
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    try:
        tmpl = mgr.save_template(
            name=request.name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings or {},
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"template": tmpl}


@router.put("/api/profile-templates/{name}")
async def update_template(
    name: str,
    request: UpdateTemplateRequest,
    is_admin: bool = Depends(require_admin),
):
    from ..model_profiles import InvalidProfileNameError

    mgr = _require_settings_manager()
    try:
        updated = mgr.update_template(
            name=name,
            new_name=request.new_name,
            display_name=request.display_name,
            description=request.description,
            settings=request.settings,
        )
    except InvalidProfileNameError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"template": updated}


@router.delete("/api/profile-templates/{name}")
async def delete_template(
    name: str,
    is_admin: bool = Depends(require_admin),
):
    mgr = _require_settings_manager()
    if not mgr.delete_template(name):
        raise HTTPException(status_code=404, detail=f"Template not found: {name}")
    return {"deleted": True, "name": name}


# =============================================================================
# Preset refresh (proxy to omlx.ai to avoid CORS)
# =============================================================================


@router.post("/api/presets/refresh")
async def refresh_presets(is_admin: bool = Depends(require_admin)):
    """Fetch the latest preset bundle from omlx.ai and return it.

    The client uses this instead of fetching omlx.ai directly so we do not
    depend on CORS headers on the remote host. Any failure is surfaced as 502
    so the client can silently fall back to the bundled presets.
    """
    try:
        resp = await asyncio.to_thread(
            requests.get,
            PRESET_REMOTE_URL,
            headers=OMLX_AI_HEADERS,
            timeout=10,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Fetch failed: {e}")
    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Remote returned {resp.status_code}",
        )
    try:
        return resp.json()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Invalid JSON: {e}")


@router.get("/api/models/{model_id}/generation_config")
async def get_generation_config(
    model_id: str,
    is_admin: bool = Depends(require_admin),
):
    """
    Read model config files and return recommended defaults.

    Returns the sampling settings a new model starts with (see
    EnginePool.recommended_sampling_settings) and reads config.json for
    max_context_window (max_position_embeddings).

    Args:
        model_id: The model identifier.

    Returns:
        JSON with recommended parameters from the model's config files.

    Raises:
        HTTPException: 404 if model not found or no config files exist.
    """
    import json as json_module

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    model_path = Path(entry.model_path)
    result = engine_pool.recommended_sampling_settings(entry)

    # Read config.json for max_position_embeddings → max_context_window
    config_path = model_path / "config.json"
    if config_path.exists():
        try:
            with open(config_path, encoding="utf-8") as f:
                model_config = json_module.load(f)

            max_pos = (
                model_config.get("max_position_embeddings")
                or model_config.get("max_seq_len")
                or model_config.get("seq_length")
                or model_config.get("n_positions")
            )

            # Nested config fallback (VLM, MoE models like Qwen3.5, GLM-4V)
            if not max_pos:
                text_config = model_config.get("text_config", {})
                if isinstance(text_config, dict):
                    max_pos = (
                        text_config.get("max_position_embeddings")
                        or text_config.get("max_seq_len")
                        or text_config.get("seq_length")
                        or text_config.get("n_positions")
                    )

            if max_pos and isinstance(max_pos, int):
                result["max_context_window"] = max_pos

        except (json_module.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to parse config.json for {model_id}: {e}")

    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"No config files with defaults found for {model_id}",
        )

    return result


# =============================================================================
# Global Settings API Routes
# =============================================================================


@router.get("/api/server-info")
async def get_server_info(is_admin: bool = Depends(require_admin)):
    """Return server connectivity metadata for the dashboard.

    Provides the configured host, port, and the list of user-facing
    aliases (hostnames/IPs) that the dashboard can use to render
    selectable API URL hints. Also reports how oMLX was installed and
    whether its MLX lacks the NAX kernels this Mac's GPU can use.

    Returns:
        JSON object with ``host``, ``port``, ``aliases``, ``install_method``
        and ``nax_kernels_missing``.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    from ..utils.network import detect_server_aliases

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    configured = list(global_settings.server.server_aliases)
    if configured:
        aliases = configured
    else:
        # Fall back to live detection if persisted list is empty.
        aliases = detect_server_aliases(host=global_settings.server.host)

    return {
        "host": global_settings.server.host,
        "port": global_settings.server.port,
        "aliases": aliases,
        "install_method": get_install_method(),
        "nax_kernels_missing": mlx_lacks_nax_kernels(),
    }


def _schedule_self_terminate(delay: float = 0.5) -> None:
    """Schedule ``os.kill(getpid(), SIGTERM)`` on the running loop.

    Extracted from the restart handler so tests can patch this seam
    instead of mocking ``asyncio.get_running_loop`` globally (which
    interferes with FastAPI's TestClient portal).
    """
    pid = os.getpid()

    def _kill() -> None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            # Already exited (e.g. concurrent SIGTERM) — nothing to do.
            pass
        except Exception:  # pragma: no cover — best-effort signal.
            logger.exception("Failed to self-terminate for restart")

    asyncio.get_running_loop().call_later(delay, _kill)


@router.post("/api/server/restart")
async def restart_server(is_admin: bool = Depends(require_admin)):
    """Trigger a server restart via the menubar supervisor.

    The handler does not perform the restart itself — it returns 202 and
    schedules ``os.kill(os.getpid(), SIGTERM)`` 500ms after the response
    is queued. The menubar app's ``ServerManager._health_check_loop``
    detects the process exit and respawns the server with a short
    backoff (~5s).

    Gated by the ``OMLX_SUPERVISED`` environment variable so plain
    ``omlx serve`` (no supervisor) returns 503 rather than killing the
    server with no respawn path.
    """
    supervisor = os.environ.get("OMLX_SUPERVISED")
    if not supervisor:
        raise HTTPException(
            status_code=503,
            detail=(
                "Server is not running under a supervisor that can "
                "respawn it. Restart unavailable — use the menu bar "
                "app's Restart, or restart from your shell."
            ),
        )

    _schedule_self_terminate(0.5)
    logger.warning("Server restart requested (supervisor=%s)", supervisor)

    # 5s backoff in ServerManager + ~1-2s startup = ~7s downtime budget.
    return JSONResponse(
        status_code=202,
        content={
            "status": "restarting",
            "supervisor": supervisor,
            "expected_downtime_seconds": 7,
        },
    )


@router.get("/api/global-settings")
async def get_global_settings(is_admin: bool = Depends(require_admin)):
    """
    Get current global server settings.

    Returns the full global settings including server, model, scheduler,
    cache, and MCP configurations.

    Returns:
        JSON object with global settings.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized.
    """
    global_settings = _get_global_settings()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # The first look at a launcher runs it once; keep that off the loop.
    await asyncio.to_thread(
        find_splash_binary, global_settings.integrations.splash_path
    )
    return _global_settings_response(global_settings)


@router.get("/api/global-settings/defaults")
async def get_global_settings_defaults(is_admin: bool = Depends(require_admin)):
    """Return factory defaults without reading overrides or changing saved settings."""
    from ..settings import GlobalSettings

    current = _get_global_settings()
    if current is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    defaults = GlobalSettings(base_path=current.base_path)
    response = _global_settings_response(defaults)
    response["cache"]["ssd_cache_max_size"] = defaults.cache.ssd_cache_max_size
    return response


def _splash_status(global_settings) -> dict:
    """The Splash launcher oMLX would run, and the models it serves now."""
    binary, reason = find_splash_binary(global_settings.integrations.splash_path)
    models = []
    try:
        engine_pool = _get_engine_pool() if _get_engine_pool is not None else None
    except HTTPException:  # the server has not created the pool yet
        engine_pool = None
    entries = getattr(engine_pool, "_entries", None) or {}
    for model_id, entry in list(entries.items()):
        engine = getattr(entry, "engine", None)
        if not isinstance(engine, SplashEngine):
            continue
        stats = engine.get_stats()
        models.append(
            {
                "id": model_id,
                "memory_bytes": stats["process_memory_bytes"],
                "memory_budget_bytes": stats["memory_budget_bytes"],
                "log_path": stats["log_path"],
            }
        )
    return {
        "available": binary is not None,
        "path": str(binary.path) if binary else None,
        "auto_detected": binary.auto_detected if binary else None,
        "version": binary.version if binary else None,
        "label": binary.label if binary else None,
        "reason": reason,
        "install_hint": SPLASH_INSTALL_HINT,
        "models": models,
    }


def _transformers_status(global_settings) -> dict:
    runtime = torch_runtime(global_settings.base_path)
    enabled = global_settings.integrations.transformers_engine_enabled
    loaded = pytorch_version()
    latest = latest_transformers(global_settings.base_path)
    latest_status = latest.status()
    wanted = (
        latest_status["version"]
        if global_settings.integrations.latest_transformers_enabled
        else None
    )
    return {
        "torch_version": loaded,
        "restart_required": (enabled and loaded is None and runtime.installed())
        or (not enabled and runtime.active),
        "runtime": runtime.status(),
        "latest": {
            **latest_status,
            "restart_required": wanted != latest.active_version,
        },
    }


def _require_global_settings():
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return global_settings


@router.get("/api/transformers-runtime")
async def get_transformers_runtime(is_admin: bool = Depends(require_admin)):
    """Status of the PyTorch runtime the Transformers engine runs on."""
    return _transformers_status(_require_global_settings())


@router.post("/api/transformers-runtime/download")
async def download_transformers_runtime(is_admin: bool = Depends(require_admin)):
    """Start downloading the PyTorch runtime; poll the status for progress."""
    global_settings = _require_global_settings()
    torch_runtime(global_settings.base_path).start_install()
    return _transformers_status(global_settings)


@router.delete("/api/transformers-runtime")
async def remove_transformers_runtime(is_admin: bool = Depends(require_admin)):
    """Delete the PyTorch runtime, and turn the engine off when no PyTorch is
    left to run it."""
    global_settings = _require_global_settings()
    runtime = torch_runtime(global_settings.base_path)
    if runtime.installing():
        raise HTTPException(
            status_code=409, detail="The PyTorch runtime is still downloading"
        )
    if runtime.active:
        raise HTTPException(
            status_code=409,
            detail="The server is using the PyTorch runtime. Turn off the "
            "Transformers engine and restart the server before removing it",
        )
    await asyncio.to_thread(runtime.remove)
    if (
        global_settings.integrations.transformers_engine_enabled
        and pytorch_version() is None
    ):
        global_settings.integrations.transformers_engine_enabled = False
        await _save_global_settings_async(global_settings)
    return _transformers_status(global_settings)


class LatestTransformersRequest(BaseModel):
    version: str | None = None


@router.get("/api/transformers-runtime/latest/pypi")
async def get_latest_transformers_on_pypi(is_admin: bool = Depends(require_admin)):
    """The latest stable transformers on PyPI."""
    latest = latest_transformers(_require_global_settings().base_path)
    try:
        return await asyncio.to_thread(latest.latest_on_pypi)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=502, detail=f"PyPI: {exc}") from exc


@router.post("/api/transformers-runtime/latest/download")
async def download_latest_transformers(
    request: LatestTransformersRequest | None = None,
    is_admin: bool = Depends(require_admin),
):
    """Start downloading the latest transformers, or ``version``, with the
    dependencies the bundle does not satisfy; poll the status for progress."""
    global_settings = _require_global_settings()
    version = request.version if request else None
    if version is not None:
        try:
            version = str(Version(version))
        except InvalidVersion as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    latest_transformers(global_settings.base_path).start_install(version)
    return _transformers_status(global_settings)


@router.delete("/api/transformers-runtime/latest")
async def remove_latest_transformers(is_admin: bool = Depends(require_admin)):
    """Delete the downloaded transformers the server is not using, and turn
    the option off when none is left."""
    global_settings = _require_global_settings()
    latest = latest_transformers(global_settings.base_path)
    if latest.installing():
        raise HTTPException(status_code=409, detail="transformers is still downloading")
    installed = latest.installed()
    if installed and installed["version"] == latest.active_version:
        raise HTTPException(
            status_code=409,
            detail="The server is using this transformers. Turn off latest "
            "transformers and restart the server before removing it",
        )
    await asyncio.to_thread(latest.remove)
    if (
        global_settings.integrations.latest_transformers_enabled
        and latest.installed() is None
    ):
        global_settings.integrations.latest_transformers_enabled = False
        await _save_global_settings_async(global_settings)
    return _transformers_status(global_settings)


def _global_settings_response(global_settings):
    from ..settings import get_auto_ssd_cache_size

    # Get system memory info for auto calculation
    memory_info = get_system_memory_info()

    # Get SSD disk info for cache directory
    cache_dir = global_settings.cache.ssd_cache_dir or str(
        global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
    )
    disk_info = get_ssd_disk_info(cache_dir)
    server_state = _get_server_state() if _get_server_state is not None else None

    return {
        "base_path": str(global_settings.base_path),
        "server": {
            "host": global_settings.server.host,
            "port": global_settings.server.port,
            "log_level": global_settings.server.log_level,
            "server_aliases": list(global_settings.server.server_aliases),
            "sse_keepalive_mode": global_settings.server.sse_keepalive_mode,
            "auto_start_on_launch": global_settings.server.auto_start_on_launch,
            "burst_decode_mode": global_settings.server.burst_decode_mode,
            "preserve_mid_system_cache": getattr(
                global_settings.server,
                "preserve_mid_system_cache",
                True,
            ),
            "gpu_keep_warm_interval": getattr(
                global_settings.server,
                "gpu_keep_warm_interval",
                0.5,
            ),
            "gpu_keep_warm_idle_window": getattr(
                global_settings.server,
                "gpu_keep_warm_idle_window",
                300.0,
            ),
            "distributed_inference_enabled": getattr(
                global_settings.server,
                "distributed_inference_enabled",
                False,
            ),
            "distributed_inference_active": bool(
                server_state is not None
                and getattr(
                    server_state,
                    "distributed_inference_enabled",
                    False,
                )
            ),
            "max_audio_upload_size": global_settings.server.max_audio_upload_size,
        },
        "model": {
            "model_dirs": [
                str(d)
                for d in global_settings.model.get_model_dirs(global_settings.base_path)
            ],
            "model_dir": str(
                global_settings.model.get_model_dir(global_settings.base_path)
            ),
            "effective_model_dirs": [
                str(d) for d in global_settings.get_effective_model_dirs()
            ],
            "model_fallback": global_settings.model.model_fallback,
            "hide_helper_models": global_settings.model.hide_helper_models,
            "single_model_mode": global_settings.model.single_model_mode,
        },
        "memory": {
            "prefill_memory_guard": global_settings.memory.prefill_memory_guard,
            "memory_guard_tier": global_settings.memory.memory_guard_tier,
            "memory_guard_custom_ceiling_gb": global_settings.memory.memory_guard_custom_ceiling_gb,
        },
        "scheduler": {
            "max_concurrent_requests": global_settings.scheduler.max_concurrent_requests,
            "embedding_batch_size": global_settings.scheduler.embedding_batch_size,
            "chunked_prefill": global_settings.scheduler.chunked_prefill,
            "prefill_priority": global_settings.scheduler.prefill_priority,
            "concurrent_priority": global_settings.scheduler.concurrent_priority,
            "decode_fairness": global_settings.scheduler.decode_fairness,
        },
        "cache": {
            "enabled": global_settings.cache.enabled,
            "ssd_cache_dir": cache_dir,
            "ssd_cache_unavailable": (
                global_settings.cache.is_ssd_cache_dir_unavailable()
            ),
            "ssd_cache_max_size": global_settings.cache.ssd_cache_max_size,
            "ssd_cache_auto_size_bytes": get_auto_ssd_cache_size(Path(cache_dir)),
            "hot_cache_only": global_settings.cache.hot_cache_only,
            "cache_compression": global_settings.cache.cache_compression,
            "hot_cache_write_through": global_settings.cache.hot_cache_write_through,
            "ane_compile_cache": global_settings.cache.ane_compile_cache,
            "gdn_snapshot_storage": global_settings.cache.get_gdn_snapshot_storage(),
            "gdn_ssd_split_enabled": global_settings.cache.get_gdn_ssd_split_enabled(),
            "gdn_ssd_pending_max_size": global_settings.cache.gdn_ssd_pending_max_size,
            "gdn_sidecar_precision": global_settings.cache.gdn_sidecar_state_dtype,
            "hot_cache_max_size": global_settings.cache.hot_cache_max_size,
            "hot_cache_mode": global_settings.cache.hot_cache_mode,
            "initial_cache_blocks": global_settings.cache.initial_cache_blocks,
        },
        "mcp": {
            "config_path": global_settings.mcp.config_path,
            "expose_tools": global_settings.mcp.expose_tools,
        },
        "usage": {
            "usage_history": global_settings.usage.usage_history,
        },
        "logging": {
            "save_to_disk": global_settings.logging.save_to_disk,
        },
        "huggingface": {
            "endpoint": global_settings.huggingface.endpoint,
            "hf_cache_enabled": global_settings.huggingface.hf_cache_enabled,
            "token_set": bool(global_settings.huggingface.token),
            "hf_cache_path": str(global_settings.get_hf_cache_dir()),
        },
        "modelscope": {
            "endpoint": global_settings.modelscope.endpoint,
        },
        "network": {
            "http_proxy": global_settings.network.http_proxy,
            "https_proxy": global_settings.network.https_proxy,
            "no_proxy": global_settings.network.no_proxy,
            "ca_bundle": global_settings.network.ca_bundle,
        },
        "tls": {
            "enabled": global_settings.tls.enabled,
            "port": global_settings.tls.port,
            "cert_file": global_settings.tls.cert_file,
            "key_file": global_settings.tls.key_file,
        },
        "sampling": {
            "max_context_window": global_settings.sampling.max_context_window,
            "max_context_window_policy": (
                global_settings.sampling.max_context_window_policy
            ),
            "max_tokens": global_settings.sampling.max_tokens,
            "temperature": global_settings.sampling.temperature,
            "top_p": global_settings.sampling.top_p,
            "top_k": global_settings.sampling.top_k,
            "repetition_penalty": global_settings.sampling.repetition_penalty,
        },
        "auth": {
            "api_key_set": bool(global_settings.auth.api_key),
            "skip_api_key_verification": global_settings.auth.skip_api_key_verification,
            "allow_unauthenticated_inference": (
                global_settings.auth.allow_unauthenticated_inference
            ),
            "sub_keys": [sk.to_dict() for sk in global_settings.auth.sub_keys],
        },
        "claude_code": {
            "mode": global_settings.claude_code.mode,
            "opus_model": global_settings.claude_code.opus_model,
            "sonnet_model": global_settings.claude_code.sonnet_model,
            "haiku_model": global_settings.claude_code.haiku_model,
            "desktop_enabled": global_settings.claude_code.desktop_enabled,
        },
        "integrations": {
            "codex_model": global_settings.integrations.codex_model,
            "opencode_model": global_settings.integrations.opencode_model,
            "openclaw_model": global_settings.integrations.openclaw_model,
            "hermes_model": global_settings.integrations.hermes_model,
            "pi_model": global_settings.integrations.pi_model,
            "omp_model": global_settings.integrations.omp_model,
            "vibe_model": global_settings.integrations.vibe_model,
            "copilot_model": global_settings.integrations.copilot_model,
            "dsh_model": global_settings.integrations.dsh_model,
            "openclaw_tools_profile": global_settings.integrations.openclaw_tools_profile,
            "markitdown_enabled": global_settings.integrations.markitdown_enabled,
            "markitdown_expose_model": global_settings.integrations.markitdown_expose_model,
            "markitdown_max_file_size_mb": global_settings.integrations.markitdown_max_file_size_mb,
            "markitdown_max_files_per_request": global_settings.integrations.markitdown_max_files_per_request,
            "markitdown_pdf_processing_engine": global_settings.integrations.markitdown_pdf_processing_engine,
            "macos_say_enabled": global_settings.integrations.macos_say_enabled,
            "web_search_provider": global_settings.integrations.web_search_provider,
            "web_search_brave_api_key": global_settings.integrations.web_search_brave_api_key,
            "web_search_searxng_url": global_settings.integrations.web_search_searxng_url,
            "web_search_ddgs_backends": global_settings.integrations.web_search_ddgs_backends,
            "web_search_max_results": global_settings.integrations.web_search_max_results,
            "web_search_content_mode": global_settings.integrations.web_search_content_mode,
            "web_search_content_truncate": global_settings.integrations.web_search_content_truncate,
            "web_search_content_max_chars": global_settings.integrations.web_search_content_max_chars,
            "splash_path": global_settings.integrations.splash_path,
            "splash_kv_format": global_settings.integrations.splash_kv_format,
            "splash_activations": global_settings.integrations.splash_activations,
            "splash_max_memory_gb": global_settings.integrations.splash_max_memory_gb,
            "splash_ssd_cache_gb": global_settings.integrations.splash_ssd_cache_gb,
            "splash_sparse_kv_memory_gb": global_settings.integrations.splash_sparse_kv_memory_gb,
            "splash_ane_prefill": global_settings.integrations.splash_ane_prefill,
            "splash_max_concurrent_requests": global_settings.integrations.splash_max_concurrent_requests,
            "splash_strict_thinking": global_settings.integrations.splash_strict_thinking,
            "splash_exact_cached_states": global_settings.integrations.splash_exact_cached_states,
            "transformers_engine_enabled": global_settings.integrations.transformers_engine_enabled,
            "latest_transformers_enabled": global_settings.integrations.latest_transformers_enabled,
        },
        "external_engines": {
            "splash": _splash_status(global_settings),
            "transformers": _transformers_status(global_settings),
        },
        "system": {
            "total_memory_bytes": memory_info["total_bytes"],
            "total_memory": memory_info["total_formatted"],
            "auto_model_memory": memory_info["auto_limit_formatted"],
            "available_memory_bytes": memory_info["available_bytes"],
            "omlx_phys_footprint_bytes": memory_info["omlx_phys_footprint_bytes"],
            "free_memory_bytes": memory_info["free_memory_bytes"],
            "inactive_memory_bytes": memory_info["inactive_memory_bytes"],
            "active_memory_bytes": memory_info["active_memory_bytes"],
            "iogpu_wired_limit_bytes": memory_info["iogpu_wired_limit_bytes"],
            "omlx_wired_limit_request_bytes": memory_info[
                "omlx_wired_limit_request_bytes"
            ],
            "memory_guard_preview": memory_info["memory_guard_preview"],
            "ssd_total_bytes": disk_info["total_bytes"],
            "ssd_total": disk_info["total_formatted"],
        },
        "ui": {
            "language": global_settings.ui.language,
            "dashboard_layout": global_settings.ui.dashboard_layout,
            "custom_theme": global_settings.ui.custom_theme,
        },
        "idle_timeout": {
            "idle_timeout_seconds": global_settings.idle_timeout.idle_timeout_seconds,
        },
    }


@router.post("/api/global-settings")
async def update_global_settings(
    request: GlobalSettingsRequest,
    is_admin: bool = Depends(require_admin),
):
    """
    Update global server settings.

    Updates are persisted to the global settings file. Some settings,
    including the MCP exposure toggle, are applied immediately, while network
    binding and MCP config path changes require a server restart.

    Args:
        request: GlobalSettingsRequest with the new settings.

    Returns:
        JSON response with success status, message, and list of runtime-applied settings.

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized,
                      400 if validation fails.
    """
    global_settings = _get_global_settings()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Infinity would persist and break JSON encoding of the settings response.
    for name in ("gpu_keep_warm_interval", "gpu_keep_warm_idle_window"):
        value = getattr(request, name)
        if value is not None and not math.isfinite(value):
            raise HTTPException(status_code=400, detail=f"{name} must be finite")

    from ..utils.network import (
        is_loopback_bind,
        is_valid_bind_host,
        network_auth_error,
    )

    candidate_host = (
        request.host
        if request.host is not None
        else getattr(global_settings.server, "host", "127.0.0.1")
    )
    host_parts = [host.strip() for host in candidate_host.split(",") if host.strip()]
    if not host_parts:
        raise HTTPException(status_code=400, detail="Host cannot be empty")
    for host in host_parts:
        if not is_valid_bind_host(host):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid host: {host!r} (must be a hostname or IP address)",
            )

    if request.api_key is not None:
        is_valid, error_msg = validate_api_key(request.api_key)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
    candidate_api_key = (
        request.api_key
        if request.api_key is not None
        else global_settings.auth.api_key
    )
    candidate_skip_verification = (
        request.skip_api_key_verification
        if request.skip_api_key_verification is not None
        else global_settings.auth.skip_api_key_verification
    )
    if auth_error := network_auth_error(
        candidate_host,
        candidate_api_key,
        candidate_skip_verification,
    ):
        raise HTTPException(status_code=400, detail=auth_error)
    if (
        request.skip_api_key_verification is True
        and not is_loopback_bind(_active_bind_host(global_settings))
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "API key verification cannot be skipped while the running server "
                "is bound to a non-loopback host. Save a loopback host and restart "
                "the server first."
            ),
        )

    # Track which settings were applied at runtime
    runtime_applied: list[str] = []
    settings_result = InitialSettingsResult([], [])
    pending_embedding_batch_size: int | None = None
    previous_embedding_batch_size: int | None = None
    pending_max_concurrent_requests: int | None = None
    previous_max_concurrent_requests: int | None = None

    # Apply server settings
    if request.host is not None:
        global_settings.server.host = request.host
    if request.port is not None:
        global_settings.server.port = request.port
    if request.log_level is not None:
        global_settings.server.log_level = request.log_level
        # Apply log level at runtime
        _apply_log_level_runtime(request.log_level)
        runtime_applied.append("log_level")
    if request.sse_keepalive_mode is not None:
        valid_modes = {"chunk", "comment", "off"}
        if request.sse_keepalive_mode not in valid_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid sse_keepalive_mode: {request.sse_keepalive_mode} "
                f"(must be one of {sorted(valid_modes)})",
            )
        global_settings.server.sse_keepalive_mode = request.sse_keepalive_mode
        runtime_applied.append("sse_keepalive_mode")
    if request.burst_decode_mode is not None:
        if request.burst_decode_mode not in BURST_DECODE_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid burst_decode_mode: {request.burst_decode_mode} "
                f"(must be one of {sorted(BURST_DECODE_MODES)})",
            )
        mode = request.burst_decode_mode
        global_settings.server.burst_decode_mode = mode
        # Seed env so models loaded later pick up the mode without a restart.
        for _key, _value in burst_decode_env(mode).items():
            os.environ[_key] = _value
        # Hot-apply to every loaded engine. EngineConfig is a mutable dataclass
        # and its burst fields are read fresh each decode burst
        # (EngineCore._step_burst), so this takes effect on the next token.
        max_steps, single_s = BURST_DECODE_MODES[mode]
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            for _mid, entry in pool._entries.items():
                if entry is None or entry.engine is None:
                    continue
                async_core = getattr(entry.engine, "_engine", None)
                core = (
                    getattr(async_core, "engine", None)
                    if async_core is not None
                    else None
                )
                cfg = getattr(core, "config", None) if core is not None else None
                if cfg is not None and hasattr(cfg, "decode_burst_budget_single_s"):
                    cfg.decode_burst_max_steps = max_steps
                    cfg.decode_burst_budget_single_s = single_s
        runtime_applied.append("burst_decode_mode")
        logger.info(f"Burst Decode mode set to '{mode}'")
    if request.auto_start_on_launch is not None:
        global_settings.server.auto_start_on_launch = request.auto_start_on_launch
        runtime_applied.append("auto_start_on_launch")
    if request.preserve_mid_system_cache is not None:
        global_settings.server.preserve_mid_system_cache = (
            request.preserve_mid_system_cache
        )
        runtime_applied.append("preserve_mid_system_cache")
    if request.gpu_keep_warm_interval is not None:
        from ..server import _server_state

        interval = max(0.0, float(request.gpu_keep_warm_interval))
        global_settings.server.gpu_keep_warm_interval = interval
        keep_warm_pool = _server_state.engine_pool
        if keep_warm_pool is not None:
            keep_warm_pool.configure_gpu_keep_warm(interval)
            keep_warm_pool._ensure_gpu_keep_warm_task()
        runtime_applied.append("gpu_keep_warm_interval")
    if request.gpu_keep_warm_idle_window is not None:
        from ..server import _server_state

        window = max(0.0, float(request.gpu_keep_warm_idle_window))
        global_settings.server.gpu_keep_warm_idle_window = window
        window_pool = _server_state.engine_pool
        if window_pool is not None:
            window_pool.configure_gpu_keep_warm(
                global_settings.server.gpu_keep_warm_interval, window
            )
        runtime_applied.append("gpu_keep_warm_idle_window")
    if request.distributed_inference_enabled is not None:
        # Route exposure and Bonjour publication are fixed at process startup,
        # so this intentionally takes effect after the normal settings restart.
        global_settings.server.distributed_inference_enabled = (
            request.distributed_inference_enabled
        )
    if request.max_audio_upload_size is not None:
        from ..config import parse_size

        try:
            audio_upload_size = parse_size(request.max_audio_upload_size)
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid max_audio_upload_size: {exc}",
            ) from exc
        if audio_upload_size <= 0:
            raise HTTPException(
                status_code=400,
                detail="max_audio_upload_size must be positive",
            )
        global_settings.server.max_audio_upload_size = request.max_audio_upload_size
        runtime_applied.append("max_audio_upload_size")

    if request.server_aliases is not None:
        from ..utils.network import is_valid_alias

        cleaned: list[str] = []
        seen: set[str] = set()
        for alias in request.server_aliases:
            if not isinstance(alias, str):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid server alias: each alias must be a string",
                )
            value = alias.strip()
            if not value or value in seen:
                continue
            if not is_valid_alias(value):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid server alias: {value!r} (must be a hostname or IP address)",
                )
            seen.add(value)
            cleaned.append(value)
        global_settings.server.server_aliases = cleaned
        runtime_applied.append("server_aliases")

    # Apply model settings
    new_dirs = None
    requested_dirs = request.model_dirs
    if requested_dirs is None and request.model_dir is not None:
        requested_dirs = [request.model_dir]
    if requested_dirs is not None:
        new_dirs = [d.strip() for d in requested_dirs if d.strip()]

    if new_dirs is not None:
        old_dirs = global_settings.model.model_dirs
        if new_dirs != old_dirs:
            effective_dirs = [
                str(d) for d in global_settings.get_effective_model_dirs(new_dirs)
            ]
            success, msg, settings_result = await _apply_model_dirs_runtime(
                effective_dirs
            )
            if success:
                global_settings.model.model_dirs = new_dirs
                global_settings.model.model_dir = new_dirs[0] if new_dirs else None
                runtime_applied.append("model_dirs")
                logger.info(msg)
            else:
                raise HTTPException(
                    status_code=400, detail=f"Failed to change model directories: {msg}"
                )

    if request.model_fallback is not None:
        global_settings.model.model_fallback = request.model_fallback
        runtime_applied.append("model_fallback")
    if request.hide_helper_models is not None:
        global_settings.model.hide_helper_models = request.hide_helper_models
        runtime_applied.append("hide_helper_models")
    if request.single_model_mode is not None:
        global_settings.model.single_model_mode = request.single_model_mode
        _get_engine_pool().single_model_mode = request.single_model_mode
        runtime_applied.append("single_model_mode")

    # Apply memory guard tier + custom ceiling change (Live)
    if (
        request.memory_guard_tier is not None
        or request.memory_guard_custom_ceiling_gb is not None
    ):
        # Reject before touching live state: a custom tier without a ceiling
        # would otherwise reach the enforcer before validate() runs below.
        next_tier = (
            str(request.memory_guard_tier or global_settings.memory.memory_guard_tier)
            .strip()
            .lower()
        )
        next_custom_gb = (
            request.memory_guard_custom_ceiling_gb
            if request.memory_guard_custom_ceiling_gb is not None
            else global_settings.memory.memory_guard_custom_ceiling_gb
        )
        if next_tier == "custom" and float(next_custom_gb or 0) <= 0:
            raise HTTPException(
                status_code=400,
                detail=[
                    "memory_guard_custom_ceiling_gb must be > 0 when "
                    "memory_guard_tier is 'custom'"
                ],
            )
        if request.memory_guard_tier is not None:
            global_settings.memory.memory_guard_tier = request.memory_guard_tier
        if request.memory_guard_custom_ceiling_gb is not None:
            global_settings.memory.memory_guard_custom_ceiling_gb = float(
                request.memory_guard_custom_ceiling_gb
            )
        try:
            success, msg = await _apply_memory_guard_tier_runtime(
                tier=request.memory_guard_tier,
                custom_ceiling_gb=request.memory_guard_custom_ceiling_gb,
            )
            if success:
                runtime_applied.append("memory_guard_tier")
                logger.info(msg)
            else:
                logger.warning(f"Failed to apply memory_guard_tier: {msg}")
        except Exception as e:
            logger.warning(f"Error applying memory_guard_tier: {e}")

    # Apply prefill memory guard setting (Live)
    if request.memory_prefill_memory_guard is not None:
        global_settings.memory.prefill_memory_guard = (
            request.memory_prefill_memory_guard
        )
        from ..server import _server_state

        if _server_state.process_memory_enforcer is not None:
            _server_state.process_memory_enforcer.prefill_memory_guard = (
                request.memory_prefill_memory_guard
            )
        runtime_applied.append("prefill_memory_guard")
        logger.info(
            f"Prefill memory guard "
            f"{'enabled' if request.memory_prefill_memory_guard else 'disabled'}"
        )

    # Apply scheduler settings
    if request.max_concurrent_requests is not None:
        if (
            request.max_concurrent_requests
            != global_settings.scheduler.max_concurrent_requests
        ):
            # Applied to engines only after validate() and save() succeed.
            previous_max_concurrent_requests = (
                global_settings.scheduler.max_concurrent_requests
            )
            global_settings.scheduler.max_concurrent_requests = (
                request.max_concurrent_requests
            )
            pending_max_concurrent_requests = request.max_concurrent_requests

    # Apply embedding batch size setting (Live for loaded embedding engines)
    if request.embedding_batch_size is not None:
        if request.embedding_batch_size <= 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid embedding_batch_size: must be > 0",
            )
        pending_embedding_batch_size = request.embedding_batch_size

    # Apply chunked prefill setting (Live)
    if request.chunked_prefill is not None:
        global_settings.scheduler.chunked_prefill = request.chunked_prefill
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            # Engines loaded from now on build their Scheduler from the
            # pool's stored config (same gap as prefill_priority had).
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.chunked_prefill = request.chunked_prefill
            for mid, entry in pool._entries.items():
                if entry is None or entry.engine is None:
                    continue
                async_core = getattr(entry.engine, "_engine", None)
                core = (
                    getattr(async_core, "engine", None)
                    if async_core is not None
                    else None
                )
                scheduler = (
                    getattr(core, "scheduler", None) if core is not None else None
                )
                if scheduler is not None and hasattr(scheduler, "config"):
                    scheduler.config.chunked_prefill = request.chunked_prefill
        runtime_applied.append("chunked_prefill")
        logger.info(
            f"Chunked prefill {'enabled' if request.chunked_prefill else 'disabled'}"
        )

    # Apply prefill priority setting (Live)
    if request.prefill_priority is not None:
        value = request.prefill_priority.strip().lower()
        if value not in ("context", "speed"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid prefill_priority: '{request.prefill_priority}' "
                    f"(must be 'context' or 'speed')"
                ),
            )
        global_settings.scheduler.prefill_priority = value
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            # Engines loaded from now on build their Scheduler from the
            # pool's stored config — without this, a bench/reload after the
            # toggle would silently revert to the boot-time mode.
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.prefill_speed_priority = value == "speed"
            for mid, entry in pool._entries.items():
                if entry is None or entry.engine is None:
                    continue
                async_core = getattr(entry.engine, "_engine", None)
                core = (
                    getattr(async_core, "engine", None)
                    if async_core is not None
                    else None
                )
                scheduler = (
                    getattr(core, "scheduler", None) if core is not None else None
                )
                if scheduler is not None:
                    scheduler._prefill_speed_priority = value == "speed"
                    if hasattr(scheduler, "config"):
                        scheduler.config.prefill_speed_priority = value == "speed"
        runtime_applied.append("prefill_priority")
        logger.info(f"Prefill priority set to '{value}'")

    # Apply concurrent request priority setting (Live)
    concurrent_priority = request.concurrent_priority
    if concurrent_priority is None and request.decode_fairness is not None:
        current = global_settings.scheduler.concurrent_priority
        if not request.decode_fairness:
            concurrent_priority = "prefill"
        elif current == "prefill":
            concurrent_priority = "balanced"
        else:
            concurrent_priority = current
    if concurrent_priority is not None:
        global_settings.scheduler.concurrent_priority = concurrent_priority
        enabled = concurrent_priority != "prefill"
        adaptive = concurrent_priority == "balanced"
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            pool_config = getattr(pool, "_scheduler_config", None)
            if pool_config is not None:
                pool_config.decode_fairness = enabled
                pool_config.adaptive_decode_share = adaptive
            for mid, entry in pool._entries.items():
                if entry is None or entry.engine is None:
                    continue
                async_core = getattr(entry.engine, "_engine", None)
                core = (
                    getattr(async_core, "engine", None)
                    if async_core is not None
                    else None
                )
                scheduler = (
                    getattr(core, "scheduler", None) if core is not None else None
                )
                if scheduler is not None:
                    scheduler._decode_fairness = enabled
                    scheduler._adaptive_decode_share = adaptive
                    scheduler._decode_time_owed_s = 0.0
                    if hasattr(scheduler, "config"):
                        scheduler.config.decode_fairness = enabled
                        scheduler.config.adaptive_decode_share = adaptive
        runtime_applied.append("concurrent_priority")
        logger.info(f"Concurrent request priority set to '{concurrent_priority}'")

    if request.hot_cache_max_size is not None:
        try:
            _parse_hot_cache_max_size(request.hot_cache_max_size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.initial_cache_blocks is not None and request.initial_cache_blocks <= 0:
        raise HTTPException(
            status_code=400,
            detail="initial_cache_blocks must be positive",
        )

    # GDN sidecar persistence requires the SSD tier. Validate the effective
    # values before mutating the live settings object so an invalid admin
    # update cannot leave an unsaved split/hot-only combination in memory.
    requested_storage = request.gdn_snapshot_storage
    if requested_storage is not None:
        requested_storage = requested_storage.strip().lower()
        requested_storage = {"ssd": "ssd_sidecar", "hot": "embedded"}.get(
            requested_storage, requested_storage
        )
        if requested_storage not in {"auto", "ssd", "ssd_sidecar", "hot", "embedded"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    "gdn_snapshot_storage must be one of: "
                    "auto, ssd_sidecar, embedded"
                ),
            )
    if requested_storage is not None and request.gdn_ssd_split_enabled is not None:
        raise HTTPException(
            status_code=400,
            detail=(
                "gdn_snapshot_storage cannot be combined with the legacy "
                "gdn_ssd_split_enabled field"
            ),
        )

    current_gdn_raw = getattr(
        global_settings.cache, "gdn_ssd_split_enabled", False
    )
    current_hot_only = getattr(global_settings.cache, "hot_cache_only", False)
    effective_hot_only = (
        request.hot_cache_only
        if request.hot_cache_only is not None
        else current_hot_only is True
    )
    current_cache_enabled = getattr(global_settings.cache, "enabled", True)
    effective_cache_enabled = (
        request.cache_enabled
        if request.cache_enabled is not None
        else current_cache_enabled is not False
    )
    if requested_storage == "auto":
        effective_gdn_split = effective_cache_enabled and not effective_hot_only
    elif requested_storage in {"ssd", "ssd_sidecar"}:
        effective_gdn_split = True
    elif requested_storage in {"hot", "embedded"}:
        effective_gdn_split = False
    elif request.gdn_ssd_split_enabled is not None:
        effective_gdn_split = request.gdn_ssd_split_enabled
    elif current_gdn_raw is None:
        effective_gdn_split = effective_cache_enabled and not effective_hot_only
    else:
        effective_gdn_split = current_gdn_raw is True
    if effective_gdn_split and effective_hot_only:
        raise HTTPException(
            status_code=400,
            detail="gdn_ssd_split_enabled cannot be used with hot_cache_only",
        )
    if request.gdn_ssd_pending_max_size is not None:
        from ..config import parse_size

        try:
            pending_size = parse_size(request.gdn_ssd_pending_max_size)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid gdn_ssd_pending_max_size: {exc}",
            ) from exc
        if pending_size <= 0:
            raise HTTPException(
                status_code=400,
                detail="gdn_ssd_pending_max_size must be positive",
            )
    if (
        request.gdn_sidecar_precision is not None
        and request.gdn_sidecar_precision.lower()
        not in {"fp32", "bf16", "int8", "rht_int8", "rht_int16"}
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "gdn_sidecar_precision must be one of: "
                "fp32, bf16, int8, rht_int8, rht_int16"
            ),
        )
    # Apply cache settings
    # The dashboard sends all cache fields. Unchanged values must not unload engines.
    cache_changed = False
    if request.cache_enabled is not None:
        if request.cache_enabled != global_settings.cache.enabled:
            global_settings.cache.enabled = request.cache_enabled
            cache_changed = True
    if request.ssd_cache_dir is not None:
        requested_cache_dir = (
            Path(request.ssd_cache_dir).expanduser().resolve()
            if request.ssd_cache_dir
            else (global_settings.base_path / "cache").resolve()
        )
        if requested_cache_dir != global_settings.cache.get_ssd_cache_dir(
            global_settings.base_path
        ).resolve():
            global_settings.cache.ssd_cache_dir = request.ssd_cache_dir
            cache_changed = True
    if request.ssd_cache_max_size is not None:
        if request.ssd_cache_max_size != global_settings.cache.ssd_cache_max_size:
            global_settings.cache.ssd_cache_max_size = request.ssd_cache_max_size
            cache_changed = True
    if request.hot_cache_only is not None:
        if request.hot_cache_only != global_settings.cache.hot_cache_only:
            global_settings.cache.hot_cache_only = request.hot_cache_only
            cache_changed = True
    if request.cache_compression is not None:
        if request.cache_compression != global_settings.cache.cache_compression:
            global_settings.cache.cache_compression = request.cache_compression
            cache_changed = True
    if request.hot_cache_write_through is not None:
        if (
            request.hot_cache_write_through
            != global_settings.cache.hot_cache_write_through
        ):
            global_settings.cache.hot_cache_write_through = (
                request.hot_cache_write_through
            )
            cache_changed = True
    if requested_storage is not None:
        if requested_storage != global_settings.cache.get_gdn_snapshot_storage():
            global_settings.cache.set_gdn_snapshot_storage(requested_storage)
            cache_changed = True
    elif request.gdn_ssd_split_enabled is not None:
        if (
            request.gdn_ssd_split_enabled
            != global_settings.cache.gdn_ssd_split_enabled
        ):
            global_settings.cache.gdn_ssd_split_enabled = (
                request.gdn_ssd_split_enabled
            )
            cache_changed = True
    if request.gdn_ssd_pending_max_size is not None:
        if (
            request.gdn_ssd_pending_max_size
            != global_settings.cache.gdn_ssd_pending_max_size
        ):
            global_settings.cache.gdn_ssd_pending_max_size = (
                request.gdn_ssd_pending_max_size
            )
            cache_changed = True
    if request.gdn_sidecar_precision is not None:
        new_sidecar_dtype = request.gdn_sidecar_precision.lower()
        if new_sidecar_dtype != global_settings.cache.gdn_sidecar_state_dtype:
            global_settings.cache.gdn_sidecar_state_dtype = new_sidecar_dtype
            cache_changed = True
    if request.hot_cache_max_size is not None:
        if request.hot_cache_max_size != global_settings.cache.hot_cache_max_size:
            global_settings.cache.hot_cache_max_size = request.hot_cache_max_size
            cache_changed = True
    if request.hot_cache_mode not in (None, global_settings.cache.hot_cache_mode):
        global_settings.cache.hot_cache_mode = request.hot_cache_mode
        cache_changed = True
    if request.initial_cache_blocks is not None:
        if (
            request.initial_cache_blocks
            != global_settings.cache.initial_cache_blocks
        ):
            global_settings.cache.initial_cache_blocks = (
                request.initial_cache_blocks
            )
            cache_changed = True
    # No cache_changed: reloading models cannot re-arm the native gate, which
    # reads the env var once at the first ANE compile of the process. The env
    # update covers a process that has not compiled yet; otherwise restart.
    if request.ane_compile_cache is not None:
        global_settings.cache.ane_compile_cache = request.ane_compile_cache
        if request.ane_compile_cache:
            os.environ["OMLX_QWEN35_ANE_COMPILE_CACHE"] = "1"
        else:
            os.environ.pop("OMLX_QWEN35_ANE_COMPILE_CACHE", None)

    if cache_changed:
        success, msg = await _apply_cache_settings_runtime(
            request.cache_enabled,
            global_settings,
            hot_cache_max_size=request.hot_cache_max_size,
        )
        if success:
            runtime_applied.append("cache")
            logger.info(msg)
        else:
            logger.warning(f"Failed to apply cache settings runtime: {msg}")

    # MCP config path changes require restart; exposure changes are live.
    if request.mcp_config is not None:
        global_settings.mcp.config_path = (
            request.mcp_config if request.mcp_config else None
        )
    # MCP expose toggle is applied at runtime (no restart needed)
    if request.mcp_expose_tools is not None:
        global_settings.mcp.expose_tools = request.mcp_expose_tools
        runtime_applied.append("mcp_expose_tools")

    # Usage history recording is applied at runtime (no restart needed).
    # Disabling flushes pending aggregates and leaves usage.sqlite3 in place.
    if request.usage_history is not None:
        global_settings.usage.usage_history = request.usage_history
        from ..server_metrics import get_server_metrics

        history = get_server_metrics().usage_history
        if history is not None:
            # Disabling flushes to SQLite; keep that off the event loop.
            await asyncio.to_thread(history.set_enabled, request.usage_history)
        runtime_applied.append("usage_history")

    if request.save_logs_to_disk is not None:
        global_settings.logging.save_to_disk = request.save_logs_to_disk

    # Apply HuggingFace settings (Live - immediately applied via env var)
    if request.hf_endpoint is not None:
        global_settings.huggingface.endpoint = request.hf_endpoint
        if request.hf_endpoint:
            os.environ["HF_ENDPOINT"] = request.hf_endpoint
        elif "HF_ENDPOINT" in os.environ:
            del os.environ["HF_ENDPOINT"]
        runtime_applied.append("hf_endpoint")
        logger.info(
            f"HuggingFace endpoint updated to: " f"{request.hf_endpoint or '(default)'}"
        )
    if request.hf_token is not None:
        global_settings.huggingface.token = request.hf_token
        if request.hf_token:
            os.environ["HF_TOKEN"] = request.hf_token
        elif "HF_TOKEN" in os.environ:
            del os.environ["HF_TOKEN"]
        runtime_applied.append("hf_token")
        logger.info(
            "HuggingFace token %s", "set" if request.hf_token else "cleared"
        )
    if request.hf_cache_enabled is not None:
        if global_settings.huggingface.hf_cache_enabled != request.hf_cache_enabled:
            global_settings.huggingface.hf_cache_enabled = request.hf_cache_enabled
            effective_dirs = [
                str(d) for d in global_settings.get_effective_model_dirs()
            ]
            success, msg, settings_result = await _apply_model_dirs_runtime(
                effective_dirs, writable=False
            )
            if not success:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to change HuggingFace cache discovery: {msg}",
                )
            runtime_applied.append("hf_cache_enabled")
            logger.info(msg)

    # Apply ModelScope settings (Live - immediately applied via env var)
    if request.ms_endpoint is not None:
        global_settings.modelscope.endpoint = request.ms_endpoint
        if request.ms_endpoint:
            os.environ["MODELSCOPE_DOMAIN"] = request.ms_endpoint
        elif "MODELSCOPE_DOMAIN" in os.environ:
            del os.environ["MODELSCOPE_DOMAIN"]
        runtime_applied.append("ms_endpoint")
        logger.info(
            f"ModelScope endpoint updated to: " f"{request.ms_endpoint or '(default)'}"
        )

    # Apply network settings (Live - immediately applied via env vars)
    network_changed = False
    if request.network_http_proxy is not None:
        global_settings.network.http_proxy = request.network_http_proxy
        if request.network_http_proxy:
            os.environ["HTTP_PROXY"] = request.network_http_proxy
            os.environ["http_proxy"] = request.network_http_proxy
        else:
            os.environ.pop("HTTP_PROXY", None)
            os.environ.pop("http_proxy", None)
        network_changed = True

    if request.network_https_proxy is not None:
        global_settings.network.https_proxy = request.network_https_proxy
        if request.network_https_proxy:
            os.environ["HTTPS_PROXY"] = request.network_https_proxy
            os.environ["https_proxy"] = request.network_https_proxy
        else:
            os.environ.pop("HTTPS_PROXY", None)
            os.environ.pop("https_proxy", None)
        network_changed = True

    if request.network_no_proxy is not None:
        global_settings.network.no_proxy = request.network_no_proxy
        if request.network_no_proxy:
            os.environ["NO_PROXY"] = request.network_no_proxy
            os.environ["no_proxy"] = request.network_no_proxy
        else:
            os.environ.pop("NO_PROXY", None)
            os.environ.pop("no_proxy", None)
        network_changed = True

    if request.network_ca_bundle is not None:
        global_settings.network.ca_bundle = request.network_ca_bundle
        if request.network_ca_bundle:
            os.environ["REQUESTS_CA_BUNDLE"] = request.network_ca_bundle
            os.environ["SSL_CERT_FILE"] = request.network_ca_bundle
        else:
            os.environ.pop("REQUESTS_CA_BUNDLE", None)
            os.environ.pop("SSL_CERT_FILE", None)
        network_changed = True

    if network_changed:
        runtime_applied.append("network")
        logger.info("Network settings updated")

    # Apply sampling settings (Live - immediately applied)
    sampling_changed = False
    if request.sampling_max_context_window is not None:
        global_settings.sampling.max_context_window = (
            request.sampling_max_context_window
        )
        sampling_changed = True
    if "sampling_max_context_window_policy" in request.model_fields_set:
        global_settings.sampling.max_context_window_policy = (
            request.sampling_max_context_window_policy
        )
        sampling_changed = True
    if request.sampling_max_tokens is not None:
        global_settings.sampling.max_tokens = request.sampling_max_tokens
        sampling_changed = True
    if request.sampling_temperature is not None:
        global_settings.sampling.temperature = request.sampling_temperature
        sampling_changed = True
    if request.sampling_top_p is not None:
        global_settings.sampling.top_p = request.sampling_top_p
        sampling_changed = True
    if request.sampling_top_k is not None:
        global_settings.sampling.top_k = request.sampling_top_k
        sampling_changed = True
    if request.sampling_repetition_penalty is not None:
        global_settings.sampling.repetition_penalty = (
            request.sampling_repetition_penalty
        )
        sampling_changed = True

    if sampling_changed:
        success, msg = _apply_sampling_settings_runtime(
            request.sampling_max_context_window,
            request.sampling_max_context_window_policy,
            "sampling_max_context_window_policy" in request.model_fields_set,
            request.sampling_max_tokens,
            request.sampling_temperature,
            request.sampling_top_p,
            request.sampling_top_k,
            request.sampling_repetition_penalty,
        )
        if success:
            runtime_applied.append("sampling")
            logger.info(msg)

    # Apply Claude Code settings (Live - immediately applied)
    claude_code_changed = False
    # mode: standard is-not-None check is correct — mode must never be null
    if request.claude_code_mode is not None:
        global_settings.claude_code.mode = request.claude_code_mode
        claude_code_changed = True
    # model fields: use model_fields_set to distinguish "field absent from POST body"
    # from "field explicitly sent as null" — null must clear the field to None.
    # DO NOT use `is not None` here: that would prevent clearing a model field to null.
    if "claude_code_opus_model" in request.model_fields_set:
        global_settings.claude_code.opus_model = request.claude_code_opus_model
        claude_code_changed = True
    if "claude_code_sonnet_model" in request.model_fields_set:
        global_settings.claude_code.sonnet_model = request.claude_code_sonnet_model
        claude_code_changed = True
    if "claude_code_haiku_model" in request.model_fields_set:
        global_settings.claude_code.haiku_model = request.claude_code_haiku_model
        claude_code_changed = True
    if "claude_code_desktop_enabled" in request.model_fields_set:
        desktop_previously_enabled = bool(
            getattr(global_settings.claude_code, "desktop_enabled", False)
        )
        global_settings.claude_code.desktop_enabled = bool(
            request.claude_code_desktop_enabled
        )
        claude_code_changed = True
    else:
        desktop_previously_enabled = None

    if claude_code_changed:
        runtime_applied.append("claude_code")
        logger.info(
            f"Claude Code settings updated: "
            f"mode={global_settings.claude_code.mode}, "
            f"opus={global_settings.claude_code.opus_model}, "
            f"sonnet={global_settings.claude_code.sonnet_model}, "
            f"haiku={global_settings.claude_code.haiku_model}, "
            f"desktop_enabled={global_settings.claude_code.desktop_enabled}"
        )

    # Apply integrations settings (Live - immediately applied)
    integrations_changed = False
    if "integrations_copilot_model" in request.model_fields_set:
        global_settings.integrations.copilot_model = request.integrations_copilot_model
        integrations_changed = True
    if "integrations_codex_model" in request.model_fields_set:
        global_settings.integrations.codex_model = request.integrations_codex_model
        integrations_changed = True
    if "integrations_opencode_model" in request.model_fields_set:
        global_settings.integrations.opencode_model = (
            request.integrations_opencode_model
        )
        integrations_changed = True
    if "integrations_openclaw_model" in request.model_fields_set:
        global_settings.integrations.openclaw_model = (
            request.integrations_openclaw_model
        )
        integrations_changed = True
    if "integrations_hermes_model" in request.model_fields_set:
        global_settings.integrations.hermes_model = request.integrations_hermes_model
        integrations_changed = True
    if "integrations_pi_model" in request.model_fields_set:
        global_settings.integrations.pi_model = request.integrations_pi_model
        integrations_changed = True
    if "integrations_omp_model" in request.model_fields_set:
        global_settings.integrations.omp_model = request.integrations_omp_model
        integrations_changed = True
    if "integrations_vibe_model" in request.model_fields_set:
        global_settings.integrations.vibe_model = request.integrations_vibe_model
        integrations_changed = True
    if "integrations_dsh_model" in request.model_fields_set:
        global_settings.integrations.dsh_model = request.integrations_dsh_model
        integrations_changed = True
    if "integrations_openclaw_tools_profile" in request.model_fields_set:
        global_settings.integrations.openclaw_tools_profile = (
            request.integrations_openclaw_tools_profile
        )
        integrations_changed = True
    if "splash_path" in request.model_fields_set:
        splash_path = (request.splash_path or "").strip() or None
        # Check only a new path: the web UI resends every integration field,
        # and a launcher removed later must not block unrelated saves.
        if splash_path and splash_path != global_settings.integrations.splash_path:
            binary, reason = await asyncio.to_thread(
                inspect_splash_binary,
                Path(splash_path).expanduser(),
                auto_detected=False,
            )
            if binary is None:
                raise HTTPException(status_code=400, detail=reason)
        global_settings.integrations.splash_path = splash_path
        integrations_changed = True
    if "splash_kv_format" in request.model_fields_set:
        if request.splash_kv_format not in SPLASH_KV_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"splash_kv_format must be one of {sorted(SPLASH_KV_FORMATS)}",
            )
        global_settings.integrations.splash_kv_format = request.splash_kv_format
        integrations_changed = True
    if "splash_activations" in request.model_fields_set:
        if request.splash_activations not in SPLASH_ACTIVATIONS:
            raise HTTPException(
                status_code=400,
                detail=f"splash_activations must be one of {sorted(SPLASH_ACTIVATIONS)}",
            )
        global_settings.integrations.splash_activations = request.splash_activations
        integrations_changed = True
    if "splash_max_memory_gb" in request.model_fields_set:
        memory = request.splash_max_memory_gb
        if memory is not None and memory <= 0:
            raise HTTPException(
                status_code=400, detail="splash_max_memory_gb must be > 0"
            )
        global_settings.integrations.splash_max_memory_gb = memory
        integrations_changed = True
    if "splash_ssd_cache_gb" in request.model_fields_set:
        ssd = request.splash_ssd_cache_gb
        if ssd is not None and ssd < 0:
            raise HTTPException(
                status_code=400, detail="splash_ssd_cache_gb must be >= 0"
            )
        global_settings.integrations.splash_ssd_cache_gb = ssd
        integrations_changed = True
    if "splash_sparse_kv_memory_gb" in request.model_fields_set:
        sparse_kv = request.splash_sparse_kv_memory_gb
        if sparse_kv is not None and sparse_kv <= 0:
            raise HTTPException(
                status_code=400, detail="splash_sparse_kv_memory_gb must be > 0"
            )
        global_settings.integrations.splash_sparse_kv_memory_gb = sparse_kv
        integrations_changed = True
    if "splash_ane_prefill" in request.model_fields_set:
        global_settings.integrations.splash_ane_prefill = bool(
            request.splash_ane_prefill
        )
        integrations_changed = True
    if "splash_max_concurrent_requests" in request.model_fields_set:
        concurrent = request.splash_max_concurrent_requests
        if concurrent is not None and not (
            1 <= concurrent <= SPLASH_MAX_CONCURRENT_REQUESTS
        ):
            raise HTTPException(
                status_code=400,
                detail="splash_max_concurrent_requests must be between 1 and "
                f"{SPLASH_MAX_CONCURRENT_REQUESTS}",
            )
        global_settings.integrations.splash_max_concurrent_requests = concurrent
        integrations_changed = True
    if "splash_strict_thinking" in request.model_fields_set:
        global_settings.integrations.splash_strict_thinking = bool(
            request.splash_strict_thinking
        )
        integrations_changed = True
    if "splash_exact_cached_states" in request.model_fields_set:
        global_settings.integrations.splash_exact_cached_states = bool(
            request.splash_exact_cached_states
        )
        integrations_changed = True
    if "transformers_engine_enabled" in request.model_fields_set:
        enabled = bool(request.transformers_engine_enabled)
        if (
            enabled
            and not global_settings.integrations.transformers_engine_enabled
            and pytorch_version() is None
            and not torch_runtime(global_settings.base_path).installed()
        ):
            raise HTTPException(
                status_code=400,
                detail="Download the PyTorch runtime before turning on the "
                "Transformers engine",
            )
        global_settings.integrations.transformers_engine_enabled = enabled
        integrations_changed = True
    if "latest_transformers_enabled" in request.model_fields_set:
        enabled = bool(request.latest_transformers_enabled)
        if (
            enabled
            and latest_transformers(global_settings.base_path).installed() is None
        ):
            raise HTTPException(
                status_code=400,
                detail="Download a transformers release that passes the import "
                "check before turning on latest transformers",
            )
        global_settings.integrations.latest_transformers_enabled = enabled
        integrations_changed = True
    if "markitdown_enabled" in request.model_fields_set:
        global_settings.integrations.markitdown_enabled = bool(
            request.markitdown_enabled
        )
        integrations_changed = True
    if "macos_say_enabled" in request.model_fields_set:
        global_settings.integrations.macos_say_enabled = bool(
            request.macos_say_enabled
        )
        integrations_changed = True
    if "markitdown_expose_model" in request.model_fields_set:
        global_settings.integrations.markitdown_expose_model = bool(
            request.markitdown_expose_model
        )
        integrations_changed = True
    if "markitdown_max_file_size_mb" in request.model_fields_set:
        if (
            request.markitdown_max_file_size_mb is None
            or request.markitdown_max_file_size_mb <= 0
        ):
            raise HTTPException(
                status_code=400,
                detail="markitdown_max_file_size_mb must be > 0",
            )
        global_settings.integrations.markitdown_max_file_size_mb = (
            request.markitdown_max_file_size_mb
        )
        integrations_changed = True
    if "markitdown_max_files_per_request" in request.model_fields_set:
        if (
            request.markitdown_max_files_per_request is None
            or request.markitdown_max_files_per_request <= 0
        ):
            raise HTTPException(
                status_code=400,
                detail="markitdown_max_files_per_request must be > 0",
            )
        global_settings.integrations.markitdown_max_files_per_request = (
            request.markitdown_max_files_per_request
        )
        integrations_changed = True
    if "markitdown_pdf_processing_engine" in request.model_fields_set:
        engine = (request.markitdown_pdf_processing_engine or "").strip()
        if not engine:
            raise HTTPException(
                status_code=400,
                detail="markitdown_pdf_processing_engine must not be empty",
            )
        global_settings.integrations.markitdown_pdf_processing_engine = engine
        integrations_changed = True
    if "web_search_provider" in request.model_fields_set:
        provider = (request.web_search_provider or "").strip().lower()
        if provider not in SUPPORTED_WEB_SEARCH_PROVIDERS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "web_search_provider must be one of: "
                    + ", ".join(SUPPORTED_WEB_SEARCH_PROVIDERS)
                ),
            )
        global_settings.integrations.web_search_provider = provider
        integrations_changed = True
    if "web_search_brave_api_key" in request.model_fields_set:
        global_settings.integrations.web_search_brave_api_key = (
            request.web_search_brave_api_key or ""
        ).strip()
        integrations_changed = True
    if "web_search_searxng_url" in request.model_fields_set:
        searxng_url = (request.web_search_searxng_url or "").strip().rstrip("/")
        if searxng_url and not searxng_url.startswith(("http://", "https://")):
            raise HTTPException(
                status_code=400,
                detail="web_search_searxng_url must start with http:// or https://",
            )
        global_settings.integrations.web_search_searxng_url = searxng_url
        integrations_changed = True
    if "web_search_ddgs_backends" in request.model_fields_set:
        raw_backends = request.web_search_ddgs_backends or ""
        requested = [
            b.strip().lower() for b in raw_backends.split(",") if b.strip()
        ]
        unknown = [b for b in requested if b not in DDGS_TEXT_BACKENDS]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=(
                    "web_search_ddgs_backends contains unknown engines: "
                    + ", ".join(unknown)
                ),
            )
        global_settings.integrations.web_search_ddgs_backends = ",".join(
            dict.fromkeys(requested)
        )
        integrations_changed = True
    if "web_search_max_results" in request.model_fields_set:
        if (
            request.web_search_max_results is None
            or not 1 <= request.web_search_max_results <= 10
        ):
            raise HTTPException(
                status_code=400,
                detail="web_search_max_results must be between 1 and 10",
            )
        global_settings.integrations.web_search_max_results = (
            request.web_search_max_results
        )
        integrations_changed = True
    if "web_search_content_mode" in request.model_fields_set:
        content_mode = (request.web_search_content_mode or "").strip().lower()
        if content_mode not in ("snippet", "full"):
            raise HTTPException(
                status_code=400,
                detail="web_search_content_mode must be snippet or full",
            )
        global_settings.integrations.web_search_content_mode = content_mode
        integrations_changed = True
    if "web_search_content_truncate" in request.model_fields_set:
        global_settings.integrations.web_search_content_truncate = bool(
            request.web_search_content_truncate
        )
        integrations_changed = True
    if "web_search_content_max_chars" in request.model_fields_set:
        if (
            request.web_search_content_max_chars is None
            or request.web_search_content_max_chars <= 0
        ):
            raise HTTPException(
                status_code=400,
                detail="web_search_content_max_chars must be > 0",
            )
        global_settings.integrations.web_search_content_max_chars = (
            request.web_search_content_max_chars
        )
        integrations_changed = True

    if integrations_changed:
        runtime_applied.append("integrations")
        logger.info(
            f"Integration settings updated: "
            f"copilot={global_settings.integrations.copilot_model}, "
            f"codex={global_settings.integrations.codex_model}, "
            f"opencode={global_settings.integrations.opencode_model}, "
            f"openclaw={global_settings.integrations.openclaw_model}, "
            f"hermes={global_settings.integrations.hermes_model}, "
            f"pi={global_settings.integrations.pi_model}, "
            f"omp={global_settings.integrations.omp_model}, "
            f"markitdown_enabled={global_settings.integrations.markitdown_enabled}, "
            f"markitdown_expose_model={global_settings.integrations.markitdown_expose_model}, "
            f"markitdown_pdf_processing_engine={global_settings.integrations.markitdown_pdf_processing_engine}, "
            f"web_search_provider={global_settings.integrations.web_search_provider}"
        )

    # Apply UI settings
    if request.ui_language is not None:
        global_settings.ui.language = request.ui_language
        runtime_applied.append("ui_language")
        logger.info(f"UI language changed to: {request.ui_language}")

    if "ui_dashboard_layout" in request.model_fields_set:
        layout = request.ui_dashboard_layout
        global_settings.ui.dashboard_layout = (
            layout.model_dump() if layout is not None else None
        )
        runtime_applied.append("ui_dashboard_layout")

    if "ui_custom_theme" in request.model_fields_set:
        theme = request.ui_custom_theme
        global_settings.ui.custom_theme = (
            theme.model_dump() if theme is not None and (theme.light or theme.dark)
            else None
        )
        runtime_applied.append("ui_custom_theme")

    # Apply idle timeout settings (Live)
    # Use model_fields_set to distinguish "explicitly sent as null" (disable)
    # from "not sent" (don't touch).
    if "idle_timeout_seconds" in request.model_fields_set:
        global_settings.idle_timeout.idle_timeout_seconds = request.idle_timeout_seconds
        runtime_applied.append("idle_timeout_seconds")
        if request.idle_timeout_seconds:
            logger.info(f"Idle timeout set to: {request.idle_timeout_seconds}s")
        else:
            logger.info("Idle timeout disabled")

    # Apply auth settings (API key change)
    if request.api_key is not None:
        from ..server import _server_state

        global_settings.auth.api_key = request.api_key
        _server_state.api_key = request.api_key
        runtime_applied.append("api_key")
        logger.info("API key updated via admin settings")

    if request.skip_api_key_verification is not None:
        global_settings.auth.skip_api_key_verification = (
            request.skip_api_key_verification
        )
        runtime_applied.append("skip_api_key_verification")

    if request.allow_unauthenticated_inference is not None:
        if (
            request.allow_unauthenticated_inference
            and not global_settings.auth.allow_unauthenticated_inference
        ):
            logger.warning("Unauthenticated inference enabled via admin settings")
        global_settings.auth.allow_unauthenticated_inference = (
            request.allow_unauthenticated_inference
        )
        runtime_applied.append("allow_unauthenticated_inference")

    if pending_embedding_batch_size is not None:
        previous_embedding_batch_size = global_settings.scheduler.embedding_batch_size
        global_settings.scheduler.embedding_batch_size = pending_embedding_batch_size

    if request.tls_enabled is not None:
        global_settings.tls.enabled = request.tls_enabled
    if request.tls_port is not None:
        global_settings.tls.port = request.tls_port
    if request.tls_cert_file is not None:
        global_settings.tls.cert_file = normalize_tls_path(request.tls_cert_file)
    if request.tls_key_file is not None:
        global_settings.tls.key_file = normalize_tls_path(request.tls_key_file)

    # Validate settings
    errors = global_settings.validate()
    if errors:
        if previous_embedding_batch_size is not None:
            global_settings.scheduler.embedding_batch_size = (
                previous_embedding_batch_size
            )
        if previous_max_concurrent_requests is not None:
            global_settings.scheduler.max_concurrent_requests = (
                previous_max_concurrent_requests
            )
        raise HTTPException(status_code=400, detail=errors)

    # Persist to file
    try:
        await _save_global_settings_async(global_settings)
    except Exception as e:
        if previous_embedding_batch_size is not None:
            global_settings.scheduler.embedding_batch_size = (
                previous_embedding_batch_size
            )
        if previous_max_concurrent_requests is not None:
            global_settings.scheduler.max_concurrent_requests = (
                previous_max_concurrent_requests
            )
        raise HTTPException(status_code=500, detail=f"Failed to save settings: {e}")

    if pending_max_concurrent_requests is not None:
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            await pool.apply_max_concurrent_requests(pending_max_concurrent_requests)
        runtime_applied.append("max_concurrent_requests")
        logger.info(
            f"Max concurrent requests set to {pending_max_concurrent_requests} (live)"
        )

    if pending_embedding_batch_size is not None:
        from ..server import _server_state

        pool = _server_state.engine_pool
        if pool is not None:
            await pool.apply_embedding_batch_size(pending_embedding_batch_size)
        runtime_applied.append("embedding_batch_size")
        logger.info(f"Embedding batch size set to {pending_embedding_batch_size}")

    # Claude Desktop auto-config side effect: enabling the toggle
    # writes the user's Claude Desktop JSON configs to point at oMLX;
    # disabling restores them. Best-effort — never fails the settings save.
    # The route can also be invoked when only a restore is needed (toggle
    # already off) via the dedicated /api/claude-desktop/* endpoints below.
    claude_desktop_result: dict[str, Any] = {"applied": False}
    if desktop_previously_enabled is not None:
        desktop_now_enabled = bool(
            getattr(global_settings.claude_code, "desktop_enabled", False)
        )
        try:
            if desktop_now_enabled and not desktop_previously_enabled:
                port, api_key = _resolve_claude_desktop_target(global_settings)
                from ..integrations.claude_desktop import configure_omlx_gateway

                applied = configure_omlx_gateway(port, api_key)
                claude_desktop_result = {"applied": applied, "action": "configure"}
                if applied:
                    runtime_applied.append("claude_desktop")
                    if request.restart_desktop:
                        from ..integrations.claude_desktop import (
                            restart_claude_desktop,
                        )

                        restart_claude_desktop()
            elif not desktop_now_enabled and desktop_previously_enabled:
                from ..integrations.claude_desktop import restore

                applied = restore()
                claude_desktop_result = {"applied": applied, "action": "restore"}
                if applied:
                    runtime_applied.append("claude_desktop")
                    if request.restart_desktop:
                        from ..integrations.claude_desktop import (
                            restart_claude_desktop,
                        )

                        restart_claude_desktop()
        except Exception as exc:
            logger.warning("Claude Desktop auto-config failed: %s", exc)
            claude_desktop_result = {"applied": False, "error": str(exc)}

    # Build response message
    message = "Settings saved successfully."

    return {
        "success": True,
        "message": message,
        "runtime_applied": runtime_applied,
        "claude_desktop": claude_desktop_result,
        "settings_pending": settings_result.pending,
        "settings_error": settings_result.error,
    }


def _resolve_claude_desktop_target(
    global_settings, port: int | None = None, api_key: str | None = None
) -> tuple[int, str]:
    """Resolve the oMLX (port, api_key) pair for the Claude Desktop gateway profile.

    Explicit overrides win; otherwise the configured server port and the live
    server API key are used. An empty key falls back to ``"omlx"`` (open server).
    """
    resolved_port = port or getattr(global_settings.server, "port", 8000) or 8000
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        try:
            from ..server import _server_state

            resolved_key = (_server_state.api_key or "").strip()
        except Exception:
            resolved_key = ""
    if not resolved_key:
        resolved_key = (getattr(global_settings.auth, "api_key", "") or "").strip()
    return int(resolved_port), resolved_key or "omlx"


class ClaudeDesktopConfigureRequest(BaseModel):
    """Request model for (re-)applying the Claude Desktop gateway profile."""

    restart_desktop: bool = False
    port: int | None = None
    api_key: str | None = None


class ClaudeDesktopRestoreRequest(BaseModel):
    """Request model for restoring the pre-oMLX Claude Desktop configuration."""

    restart_desktop: bool = False


@router.get("/api/claude-desktop/status")
async def claude_desktop_status(
    is_admin: bool = Depends(require_admin),
):
    """Return whether the oMLX Claude Desktop gateway profile is applied."""
    from ..integrations.claude_desktop import PROFILE_ID, is_configured

    return {
        "configured": bool(is_configured()),
        "profile_id": PROFILE_ID,
    }


@router.post("/api/claude-desktop/configure")
async def claude_desktop_configure(
    request: ClaudeDesktopConfigureRequest,
    is_admin: bool = Depends(require_admin),
):
    """(Re-)apply the oMLX Claude Desktop gateway profile (macOS only).

    Writes the user's Claude Desktop JSON configs — this side effect is
    shown explicitly in the admin panel. Restarting the Claude app is
    opt-in via ``restart_desktop`` and never automatic.
    """
    from ..integrations import claude_desktop as desktop

    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    port, api_key = _resolve_claude_desktop_target(
        global_settings, request.port, request.api_key
    )
    try:
        applied = desktop.configure_omlx_gateway(port, api_key)
    except Exception as exc:
        logger.warning("Claude Desktop configure failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Configure failed: {exc}")
    if applied and request.restart_desktop:
        desktop.restart_claude_desktop()
    return {
        "success": True,
        "configured": bool(desktop.is_configured()),
        "applied": applied,
        "profile_id": desktop.PROFILE_ID,
    }


@router.post("/api/claude-desktop/restore")
async def claude_desktop_restore(
    request: ClaudeDesktopRestoreRequest,
    is_admin: bool = Depends(require_admin),
):
    """Restore the pre-oMLX Claude Desktop configuration (macOS only)."""
    from ..integrations import claude_desktop as desktop

    if _get_global_settings() is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    try:
        applied = desktop.restore()
    except Exception as exc:
        logger.warning("Claude Desktop restore failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Restore failed: {exc}")
    if applied and request.restart_desktop:
        desktop.restart_claude_desktop()
    # Keep the persisted flag in sync so the dashboard toggle reflects
    # reality after a direct restore call (not just via the settings PATCH).
    global_settings = _get_global_settings()
    if global_settings is not None and global_settings.claude_code.desktop_enabled:
        global_settings.claude_code.desktop_enabled = False
        try:
            global_settings.save()
        except Exception as e:
            logger.warning("Failed to persist desktop_enabled after restore: %s", e)
    return {
        "success": True,
        "configured": bool(desktop.is_configured()),
        "applied": applied,
        "profile_id": desktop.PROFILE_ID,
    }


class WebSearchTestRequest(BaseModel):
    """Pending settings-form values to validate with one real search."""

    provider: str = "ddgs"
    brave_api_key: str = ""
    searxng_url: str = ""
    ddgs_backends: str = ""
    max_results: int = Field(default=DEFAULT_MAX_RESULTS, ge=1, le=10)


@router.post("/api/web-search/test")
async def test_web_search(
    request: WebSearchTestRequest,
    is_admin: bool = Depends(require_admin),
):
    """
    Run one real search with the pending (unsaved) web search settings.

    Nothing is persisted here; saving stays with POST /api/global-settings.
    Always answers HTTP 200 with an {"ok": bool, ...} payload so the UI
    can show the provider's error message verbatim.
    """
    return await run_web_search_test(
        request.provider,
        brave_api_key=request.brave_api_key,
        searxng_url=request.searxng_url,
        ddgs_backends=request.ddgs_backends,
        max_results=request.max_results,
    )


# =============================================================================
# Logs API Routes
# =============================================================================


def _tail_file(file_path: Path, num_lines: int) -> tuple[str, int]:
    """
    Read the last N lines of a file efficiently.

    Uses a deque to efficiently keep only the last N lines in memory.

    Args:
        file_path: Path to the log file.
        num_lines: Number of lines to return.

    Returns:
        Tuple of (content_string, total_line_count)
    """
    if not file_path.exists():
        return "", 0

    # Use deque for efficient tail operation
    lines = deque(maxlen=num_lines)
    total_lines = 0

    with open(file_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines.append(line)
            total_lines += 1

    return "".join(lines), total_lines


def _get_available_log_files(log_dir: Path) -> list[str]:
    """
    Get list of available log files sorted by modification time.

    Args:
        log_dir: Directory containing log files.

    Returns:
        List of log file names, newest first.
    """
    if not log_dir.exists():
        return []

    files = []
    for f in log_dir.iterdir():
        # Match server.log and server.log.YYYY-MM-DD patterns
        if f.name.startswith("server") and (f.suffix == ".log" or ".log." in f.name):
            files.append(f.name)

    # Sort by modification time (newest first)
    files.sort(key=lambda x: (log_dir / x).stat().st_mtime, reverse=True)
    return files


@router.get("/api/logs")
async def get_logs(
    lines: int = 100,
    file: str | None = None,
    is_admin: bool = Depends(require_admin),
):
    """
    Get server logs.

    Returns the last N lines of the specified log file (or current log).
    Supports viewing historical rotated log files.

    Args:
        lines: Number of lines to return (default: 100, max: 10000).
        file: Optional specific log file name. If not specified, uses current log.

    Returns:
        JSON response with log content and metadata:
        - logs: The log content string
        - total_lines: Total number of lines in the file
        - log_file: Name of the log file being read
        - available_files: List of available log files

    Raises:
        HTTPException: 401 if not authenticated, 503 if server not initialized,
                      400 if invalid file name, 404 if log file not found.
    """
    global_settings = _get_global_settings()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    # Limit lines to prevent memory issues
    lines = min(max(1, lines), 10000)

    log_dir = global_settings.logging.get_log_dir(global_settings.base_path)

    # Get available log files
    available_files = await asyncio.to_thread(_get_available_log_files, log_dir)

    # Determine which file to read
    if file:
        # Validate file name (prevent path traversal)
        if "/" in file or "\\" in file or ".." in file:
            raise HTTPException(status_code=400, detail="Invalid file name")
        log_file = log_dir / file
        if not log_file.exists():
            raise HTTPException(status_code=404, detail=f"Log file not found: {file}")
    else:
        # Default to current log file
        log_file = log_dir / "server.log"

    # Read log content
    if log_file.exists():
        content, total_lines = await asyncio.to_thread(_tail_file, log_file, lines)
    else:
        content = ""
        total_lines = 0

    return {
        "logs": content,
        "total_lines": total_lines,
        "log_file": log_file.name,
        "available_files": available_files,
    }


# =============================================================================
# Stats API Routes
# =============================================================================


@functools.cache
def _get_engine_info() -> dict:
    """Get commit SHA and GitHub URL for engine packages.

    Fallback chain:
    1. PEP 610 direct_url.json (pip install git+https://...)
    2. _engine_commits.json (generated by build.py for app bundle)
    3. Parse pyproject.toml at runtime (dev environment)
    """
    import importlib.metadata

    engines = {}
    packages = {
        "mlx": "https://github.com/ml-explore/mlx",
        "mlx-lm": "https://github.com/ml-explore/mlx-lm",
        "mlx-vlm": "https://github.com/Neywa-Labs/mlx-vlm",
        "mlx-embeddings": "https://github.com/Blaizzy/mlx-embeddings",
        "mlx-audio": "https://github.com/Neywa-Labs/mlx-audio",
    }

    fallback_commits = _load_fallback_commits(packages)

    for pkg_name, default_url in packages.items():
        info = {"name": pkg_name, "version": None, "commit": None, "url": None}
        try:
            dist = importlib.metadata.distribution(pkg_name)
            info["version"] = dist.version

            # Method 1: PEP 610 direct_url.json
            commit_info = _get_commit_from_direct_url(dist, default_url)
            if not commit_info:
                # Methods 2+3: _engine_commits.json or pyproject.toml
                commit_info = fallback_commits.get(pkg_name)

            if commit_info:
                info["commit"] = commit_info["commit"]
                info["url"] = commit_info["url"]
        except Exception:
            pass
        engines[pkg_name] = info

    return engines


def _get_commit_from_direct_url(dist, default_url: str) -> dict | None:
    """Extract commit SHA from PEP 610 direct_url.json."""
    import json

    try:
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            direct_url = json.loads(direct_url_text)
            vcs_info = direct_url.get("vcs_info", {})
            commit = vcs_info.get("commit_id")
            if commit:
                repo_url = direct_url.get("url", default_url).rstrip("/")
                if repo_url.endswith(".git"):
                    repo_url = repo_url[:-4]
                return {"commit": commit, "url": f"{repo_url}/commit/{commit}"}
    except Exception:
        pass
    return None


def _load_fallback_commits(packages: dict[str, str]) -> dict:
    """Load commit SHAs from fallback sources.

    Tries in order:
    1. _engine_commits.json (generated by build.py, lives in omlx package dir)
    2. pyproject.toml (dev environment, lives one level above package dir)
    """
    import json
    from pathlib import Path

    # This file is at omlx/admin/routes.py → package dir is omlx/
    pkg_dir = Path(__file__).resolve().parent.parent

    # Method 2: _engine_commits.json (written by build.py for app bundle)
    commits_file = pkg_dir / "_engine_commits.json"
    if commits_file.is_file():
        try:
            data = json.loads(commits_file.read_text())
            result = {}
            for pkg_name, entry in data.items():
                if isinstance(entry, dict) and "commit" in entry:
                    commit = entry["commit"]
                    repo_url = entry.get("url", packages.get(pkg_name, ""))
                    if "/commit/" not in repo_url:
                        repo_url = f"{repo_url}/commit/{commit}"
                    result[pkg_name] = {"commit": commit, "url": repo_url}
            if result:
                return result
        except Exception:
            pass

    # Method 3: Parse pyproject.toml (dev environment)
    pyproject = pkg_dir.parent / "pyproject.toml"
    if pyproject.is_file():
        try:
            return _parse_commits_from_pyproject(pyproject, packages)
        except Exception:
            pass

    return {}


def _parse_commits_from_pyproject(pyproject_path, packages: dict[str, str]) -> dict:
    """Extract commit SHAs from git+https:// URLs in pyproject.toml."""
    import re
    from pathlib import Path

    content = Path(pyproject_path).read_text()
    commits = {}
    # Match: "mlx-lm @ git+https://github.com/.../mlx-lm@<sha>"
    pattern = r'"(\S+)\s*@\s*git\+https://[^@"]+@([0-9a-f]{7,40})"'
    for match in re.finditer(pattern, content):
        pkg_name = match.group(1).strip().lower().split("[", 1)[0]
        sha = match.group(2)
        if pkg_name in packages:
            repo_url = packages[pkg_name]
            commits[pkg_name] = {
                "commit": sha,
                "url": f"{repo_url}/commit/{sha}",
            }
    return commits


def _distributed_runtime_cache_stats(engine) -> dict | None:
    """Rank zero's telemetry cache counters as a runtime-cache row source.

    Distributed engines own no local scheduler, so the paged hot/SSD stats do
    not exist for them. What rank zero reports is its per-rank prompt cache
    (in-memory LRU) and prompt-snapshot store — returned here under a
    separate ``rank_prompt_cache`` key so callers never confuse it with the
    tiered hot/SSD cache columns or aggregates.
    """

    get_live = getattr(engine, "get_live_metrics", None)
    if not callable(get_live):
        return None
    try:
        live = get_live()
    except Exception:  # noqa: BLE001
        logger.debug("cluster live metrics failed", exc_info=True)
        return None
    if live is None or live.get("stale"):
        return None
    metrics = live.get("metrics")
    cache = metrics.get("cache") if isinstance(metrics, dict) else None
    if not isinstance(cache, dict):
        return None
    return {
        "rank_prompt_cache": {
            "entries": int(cache.get("entries", 0) or 0),
            "bytes": int(cache.get("bytes", 0) or 0),
            "lookups": int(cache.get("lookups", 0) or 0),
            "hits": int(cache.get("hits", 0) or 0),
            "misses": int(cache.get("misses", 0) or 0),
            "hit_rate": float(cache.get("hit_rate", 0.0) or 0.0),
            "tokens_reused": int(cache.get("tokens_reused", 0) or 0),
            "affinity": str(cache.get("affinity", "none")),
        },
    }


def _scan_offline_gdn_sidecars(
    cache_dir: Path, *, clear: bool = False
) -> tuple[int, int]:
    count = total_bytes = 0
    try:
        root_fd = os.open(
            cache_dir / "_gdn_sidecars", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except FileNotFoundError:
        return count, total_bytes
    except OSError as exc:
        logger.warning("Could not open GDN sidecar directory: %s", exc)
        return count, total_bytes

    try:
        # Keep deletion relative to open directories, even if a parent is replaced.
        for _, _, files, directory_fd in os.fwalk(".", dir_fd=root_fd):
            for name in files:
                if not name.endswith(".safetensors"):
                    continue
                try:
                    info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    if clear:
                        os.unlink(name, dir_fd=directory_fd)
                    count += 1
                    total_bytes += info.st_size
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    logger.warning("Could not process GDN sidecar %s: %s", name, exc)
    finally:
        os.close(root_fd)
    return count, total_bytes


def _build_runtime_cache_observability(
    global_settings,
    model_filter: str = "",
) -> dict:
    """Build runtime cache observability payload for dashboard.

    Includes the effective runtime paths and per-model SSD cache runtime stats
    from loaded schedulers, so users can verify real cache state without manual
    process inspection.
    """
    if global_settings is None:
        return {
            "base_path": "",
            "ssd_cache_dir": "",
            "response_state_dir": "",
            "mode": "shared",
            "models": [],
            "total_num_files": 0,
            "total_size_bytes": 0,
            "effective_block_sizes": [],
        }

    cache_dir = global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
    cache_cfg = global_settings.cache
    engine_pool = _get_engine_pool()
    auto_size = cache_cfg.ssd_cache_max_size.lower() == "auto"
    ssd_cache_unavailable = cache_cfg.is_ssd_cache_dir_unavailable()
    try:
        cfg_disk_max = (
            0
            if ssd_cache_unavailable or (auto_size and engine_pool is not None)
            else cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        )
    except (ValueError, OSError, TypeError) as exc:
        logger.warning("Could not read SSD cache max size from config: %s", exc)
        cfg_disk_max = 0

    payload = {
        "base_path": str(global_settings.base_path),
        "ssd_cache_dir": str(cache_dir),
        "ssd_cache_unavailable": ssd_cache_unavailable,
        "response_state_dir": (
            "" if ssd_cache_unavailable else str(cache_dir / "response-state")
        ),
        "mode": cache_cfg.hot_cache_mode,
        "models": [],
        "total_num_files": 0,
        "total_size_bytes": 0,
        "effective_block_sizes": [],
        "disk_max_bytes": cfg_disk_max,
        "hot_cache_max_bytes": 0,
        "hot_cache_size_bytes": 0,
        "hot_cache_entries": 0,
    }

    if engine_pool is None:
        return payload

    block_sizes = set()
    live_splash_dirs = set()
    ssd_files: dict[Path, int] = {}

    for model_info in engine_pool.get_status().get("models", []):
        model_id = model_info.get("id")
        if not model_id:
            continue
        if model_filter and model_id != model_filter:
            continue
        if not model_info.get("loaded"):
            continue

        entry = engine_pool._entries.get(model_id)
        if entry is None or entry.engine is None:
            continue

        async_core = getattr(entry.engine, "_engine", None)
        core = getattr(async_core, "engine", None) if async_core is not None else None
        scheduler = getattr(core, "scheduler", None) if core is not None else None
        if scheduler is None:
            scheduler = getattr(entry.engine, "scheduler", None)

        runtime_stats = None
        if scheduler is not None and hasattr(scheduler, "get_ssd_cache_stats"):
            try:
                runtime_stats = scheduler.get_ssd_cache_stats()
            except Exception as exc:
                logger.warning(
                    "Failed to collect runtime cache stats for model '%s': %s",
                    model_id,
                    exc,
                )
                continue
        elif hasattr(entry.engine, "get_runtime_cache_stats"):
            # External engines (Splash) adapt their own cache stats to the
            # same shape.
            try:
                runtime_stats = entry.engine.get_runtime_cache_stats()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to collect runtime cache stats for model '%s': %s",
                    model_id,
                    exc,
                )
                continue

        if not runtime_stats and model_info.get("cluster"):
            # Distributed engines own no local scheduler; fall back to rank
            # zero's telemetry cache counters (kept out of the tiered hot/SSD
            # columns and aggregates — see _distributed_runtime_cache_stats).
            runtime_stats = _distributed_runtime_cache_stats(entry.engine)

        if not runtime_stats:
            continue

        block_size = runtime_stats.get("block_size")
        indexed_blocks = runtime_stats.get("indexed_blocks")

        ssd_stats = runtime_stats.get("ssd_cache")
        if is_dataclass(ssd_stats):
            ssd_stats = asdict(ssd_stats)
        elif hasattr(ssd_stats, "to_dict"):
            ssd_stats = ssd_stats.to_dict()
        elif not isinstance(ssd_stats, dict):
            ssd_stats = {}

        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        scheduler_model_name = getattr(
            getattr(scheduler, "config", None), "model_name", ""
        )
        if ssd_manager is not None and hasattr(ssd_manager, "get_stats_for_model"):
            try:
                scoped_ssd_stats = ssd_manager.get_stats_for_model(
                    scheduler_model_name or model_id
                )
                if is_dataclass(scoped_ssd_stats):
                    ssd_stats = asdict(scoped_ssd_stats)
                elif isinstance(scoped_ssd_stats, dict):
                    ssd_stats = scoped_ssd_stats
            except Exception as exc:
                logger.warning(
                    "Failed to collect model-scoped SSD cache stats for model '%s': %s",
                    model_id,
                    exc,
                )

        prefix_stats = runtime_stats.get("prefix_cache")
        if is_dataclass(prefix_stats):
            prefix_stats = asdict(prefix_stats)
        elif hasattr(prefix_stats, "to_dict"):
            prefix_stats = prefix_stats.to_dict()
        elif not isinstance(prefix_stats, dict):
            prefix_stats = {}

        indexed_blocks_value = indexed_blocks if isinstance(indexed_blocks, int) else 0
        if not isinstance(block_size, int) or block_size <= 0:
            block_size = int(prefix_stats.get("block_size", 0) or 0)

        partial_block_skips = int(prefix_stats.get("partial_block_skips", 0) or 0)
        partial_tokens_skipped = int(prefix_stats.get("partial_tokens_skipped", 0) or 0)
        last_partial_tokens_skipped = int(
            prefix_stats.get("last_partial_tokens_skipped", 0) or 0
        )
        last_tokens_to_next_block = int(
            prefix_stats.get("last_tokens_to_next_block", 0) or 0
        )

        has_sub_block_cache = (
            indexed_blocks_value == 0
            and isinstance(block_size, int)
            and block_size > 0
            and partial_block_skips > 0
        )

        gdn_staging = runtime_stats.get("gdn_staging")
        if not isinstance(gdn_staging, dict):
            gdn_staging = {}
        gdn_last_restore = prefix_stats.get("gdn_last_restore")
        if not isinstance(gdn_last_restore, dict):
            gdn_last_restore = None
        boundary_snapshots = runtime_stats.get("boundary_snapshots")
        if not isinstance(boundary_snapshots, dict):
            boundary_snapshots = None
        last_prefix_lookup = runtime_stats.get("last_prefix_lookup")
        if not isinstance(last_prefix_lookup, dict):
            last_prefix_lookup = None

        # Keep the cache fields at the model-row level so the dashboard and
        # external admin clients can inspect them without knowing scheduler's
        # internal nested stats shape.  These are all existing counters; this
        # route only maps them and does not alter their accounting.
        gdn_staging_payload = {
            "pending_bytes": int(gdn_staging.get("pending_bytes", 0) or 0),
            "pending_peak_bytes": int(
                gdn_staging.get("pending_peak_bytes", 0) or 0
            ),
            "backpressure_ms": float(gdn_staging.get("backpressure_ms", 0) or 0),
            "state_dtype": str(
                gdn_staging.get("state_dtype", "fp32") or "fp32"
            ),
            "state_dequantizations": int(
                gdn_staging.get("state_dequantizations", 0) or 0
            ),
            "encode_failures": int(gdn_staging.get("encode_failures", 0) or 0),
            "decode_failures": int(gdn_staging.get("decode_failures", 0) or 0),
            "capability_fallbacks": int(
                gdn_staging.get("capability_fallbacks", 0) or 0
            ),
            "legacy_fp32_fallbacks": int(
                gdn_staging.get("legacy_fp32_fallbacks", 0) or 0
            ),
            "sidecar_count": int(gdn_staging.get("sidecar_count", 0) or 0),
            "sidecar_size_bytes": int(
                gdn_staging.get("sidecar_size_bytes", 0) or 0
            ),
        }
        ssd_counter_fields = (
            "hits",
            "misses",
            "evictions",
            "saves",
            "saves_persisted",
            "loads",
            "errors",
            "ssd_write_drops",
            "ssd_inline_write_fallbacks",
            "evict_unlink_failures",
            "hot_cache_hits",
            "hot_cache_evictions",
            "hot_cache_promotions",
            "hot_cache_promotion_failures",
        )

        model_payload = {
            "id": model_id,
            "state": "loaded",
            "block_size": block_size,
            "indexed_blocks": indexed_blocks_value,
            "indexed_blocks_display": (
                f"<{block_size}" if has_sub_block_cache else str(indexed_blocks_value)
            ),
            "has_sub_block_cache": has_sub_block_cache,
            "partial_block_skips": partial_block_skips,
            "partial_tokens_skipped": partial_tokens_skipped,
            "last_partial_tokens_skipped": last_partial_tokens_skipped,
            "last_tokens_to_next_block": last_tokens_to_next_block,
            "num_files": int(ssd_stats.get("num_files", 0) or 0),
            "total_size_bytes": int(ssd_stats.get("total_size_bytes", 0) or 0),
            "max_size_bytes": int(ssd_stats.get("max_size_bytes", 0) or 0),
            "hot_cache_max_bytes": int(ssd_stats.get("hot_cache_max_bytes", 0) or 0),
            "hot_cache_size_bytes": int(ssd_stats.get("hot_cache_size_bytes", 0) or 0),
            "hot_cache_entries": int(ssd_stats.get("hot_cache_entries", 0) or 0),
            "gdn_checkpoint_loads": int(
                prefix_stats.get("gdn_checkpoint_loads", 0) or 0
            ),
            "gdn_checkpoint_walkbacks": int(
                prefix_stats.get("gdn_checkpoint_walkbacks", 0) or 0
            ),
            "gdn_last_restore": gdn_last_restore,
            "gdn_staging": gdn_staging_payload,
        }

        if boundary_snapshots is not None:
            model_payload["boundary_snapshots"] = boundary_snapshots
        if last_prefix_lookup is not None:
            model_payload["last_prefix_lookup"] = last_prefix_lookup

        for field in ssd_counter_fields:
            if field in ssd_stats:
                model_payload[field] = int(ssd_stats.get(field, 0) or 0)

        cache_rates = runtime_stats.get("cache_rates")
        if cache_rates:
            model_payload["cache_rates"] = cache_rates

        rank_prompt_cache = runtime_stats.get("rank_prompt_cache")
        if isinstance(rank_prompt_cache, dict):
            # Label the row so the UI presents these as rank-local prompt
            # cache/snapshot stats, never as the tiered hot/SSD cache. Every
            # tiered numeric field above stays 0, so the hot-cache and SSD
            # aggregates are unaffected.
            model_payload["cache_tier"] = "rank-prompt-snapshot"
            model_payload["rank_prompt_cache"] = rank_prompt_cache

        splash_cache = runtime_stats.get("splash_cache")
        if isinstance(splash_cache, dict):
            model_payload["cache_tier"] = "splash"
            model_payload["splash_cache"] = splash_cache
            if isinstance(entry.engine, SplashEngine) and entry.engine.ssd_cache_dir:
                live_splash_dirs.add(entry.engine.ssd_cache_dir)

        payload["models"].append(model_payload)
        if ssd_manager is not None and not model_filter:
            # Managers share one SSD directory and budget, and each also tracks
            # blocks of unloaded models. Count every tracked file once.
            ssd_files.update(ssd_manager.get_tracked_files())
        else:
            payload["total_num_files"] += model_payload["num_files"]
            payload["total_size_bytes"] += model_payload["total_size_bytes"]

        if isinstance(block_size, int) and block_size > 0:
            block_sizes.add(block_size)

    for model_id, manager in engine_pool.kept_cache_managers().items():
        if model_filter and model_id != model_filter:
            continue
        kept_stats = manager.get_stats()
        if kept_stats.hot_cache_size_bytes == 0:
            continue
        # The SSD columns count loaded models only, as they did before the unload.
        payload["models"].append(
            {
                "id": model_id,
                "state": "kept",
                "max_size_bytes": kept_stats.max_size_bytes,
                "hot_cache_max_bytes": kept_stats.hot_cache_max_bytes,
                "hot_cache_size_bytes": kept_stats.hot_cache_size_bytes,
                "hot_cache_entries": kept_stats.hot_cache_entries,
                "hot_cache_evictions": kept_stats.hot_cache_evictions,
            }
        )

    payload["total_num_files"] += len(ssd_files)
    payload["total_size_bytes"] += sum(ssd_files.values())
    payload["effective_block_sizes"] = sorted(block_sizes)

    # Aggregate hot-cache and disk-max across models. In shared mode hot cache
    # max is a single process-wide budget, so keep the largest reported cap. In
    # per_model mode every row has its own budget, so sum them. Disk max also
    # keeps the config fallback via max() because a single SSD cache directory
    # is shared — the effective cap is the largest configured limit, not a
    # per-model sum.
    hot_cache_max = 0
    disk_max = payload["disk_max_bytes"]
    hot_cache_size_total = 0
    hot_cache_entries_total = 0
    for m in payload["models"]:
        hot_cache_size_total += m.get("hot_cache_size_bytes", 0)
        hot_cache_entries_total += m.get("hot_cache_entries", 0)
        if payload["mode"] == "per_model":
            hot_cache_max += m["hot_cache_max_bytes"]
        else:
            hot_cache_max = max(hot_cache_max, m.get("hot_cache_max_bytes", 0))
        disk_max = max(disk_max, m.get("max_size_bytes", 0))
    payload["hot_cache_max_bytes"] = hot_cache_max
    payload["hot_cache_size_bytes"] = hot_cache_size_total
    payload["hot_cache_entries"] = hot_cache_entries_total
    if (
        auto_size
        and not payload["models"]
        and engine_pool is not None
        and not ssd_cache_unavailable
    ):
        try:
            disk_max = cache_cfg.get_ssd_cache_max_size_bytes(global_settings.base_path)
        except (ValueError, OSError, TypeError) as exc:
            logger.warning("Could not read automatic SSD cache limit: %s", exc)
    payload["disk_max_bytes"] = disk_max

    # Fallback: if no loaded models contributed stats, scan the cache
    # directory directly so the dashboard still shows real disk usage.
    if payload["total_num_files"] == 0 and cache_dir.exists():
        try:
            num_files = 0
            total_bytes = 0
            for subdir in "0123456789abcdef":
                subdir_path = cache_dir / subdir
                if not subdir_path.exists():
                    continue
                for f in subdir_path.glob("*.safetensors"):
                    num_files += 1
                    total_bytes += f.stat().st_size
            sidecar_count, sidecar_bytes = _scan_offline_gdn_sidecars(cache_dir)
            payload["total_num_files"] = num_files + sidecar_count
            payload["total_size_bytes"] = total_bytes + sidecar_bytes
        except Exception as exc:
            logger.warning("Failed to scan SSD cache directory: %s", exc)

    try:
        files, size = scan_splash_ssd_cache(
            cache_dir / "splash", exclude=live_splash_dirs
        )
        payload["total_num_files"] += files
        payload["total_size_bytes"] += size
    except OSError as exc:
        logger.warning("Failed to scan Splash SSD cache: %s", exc)
    return payload


@router.get("/api/usage")
def get_usage_history(
    range: Literal["today", "yesterday", "7d", "30d", "90d", "month"] = "today",
    model: str = "",
    include_details: bool = False,
    is_admin: bool = Depends(require_admin),
):
    """Local hourly serving history. Sync route keeps SQLite off the event loop."""
    from ..server_metrics import get_server_metrics

    history = get_server_metrics().usage_history
    if history is None:
        raise HTTPException(status_code=503, detail="Usage history unavailable")
    try:
        # Exact canonical IDs allow filtering historical models no longer loaded.
        return history.query(range, model, include_details=include_details)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Usage history unavailable") from exc


@router.get("/api/stats")
async def get_server_stats(
    model: str = "",
    scope: str = "session",
    is_admin: bool = Depends(require_admin),
):
    """Get server serving stats for the Status dashboard.

    Args:
        model: Filter by model ID. Empty string returns global aggregate.
        scope: "session" for current session, "alltime" for persisted totals.
    """
    from ..server import resolve_model_id
    from ..server_metrics import get_server_metrics

    metrics = get_server_metrics()
    resolved_model = resolve_model_id(model) or model if model else ""
    snapshot = metrics.get_snapshot(model_id=resolved_model, scope=scope)

    global_settings = _get_global_settings()
    host = global_settings.server.host if global_settings else "127.0.0.1"
    port = global_settings.server.port if global_settings else 8000
    scheme = "http"
    if global_settings and global_settings.tls.enabled:
        scheme = "https"
        port = global_settings.tls.port
    api_key_set = bool(global_settings and global_settings.auth.api_key)

    from ..utils.install import get_cli_prefix

    # Build active_models data for the dashboard card.
    active_models_data = _build_active_models_data()
    runtime_cache_data = _build_runtime_cache_observability(
        global_settings,
        model_filter=model,
    )

    return {
        **snapshot,
        "scheme": scheme,
        "host": host,
        "port": port,
        "api_key_set": api_key_set,
        "cli_prefix": get_cli_prefix(),
        "engines": _get_engine_info(),
        "active_models": active_models_data,
        "runtime_cache": runtime_cache_data,
    }


@router.get("/api/activity")
async def get_server_activity(is_admin: bool = Depends(require_admin)):
    """Return lightweight current model and request activity for live displays."""
    return {"active_models": _build_active_models_data()}


def _build_active_models_data() -> dict:
    """Build active models status for the dashboard Active Models card."""
    from ..model_discovery import format_size
    from ..prefill_progress import get_prefill_tracker

    engine_pool = _get_engine_pool()
    server_state = _get_server_state()
    if engine_pool is None:
        return {
            "models": [],
            "model_memory_used": 0,
            "model_memory_max": 0,
            "memory_pressure": {
                "enabled": False,
                "current_bytes": 0,
                "soft_bytes": 0,
                "hard_bytes": 0,
                "current_formatted": "0.0GB",
                "soft_formatted": "0.0GB",
                "hard_formatted": "0.0GB",
                "pressure_level": "ok",
            },
            "total_active_requests": 0,
            "total_waiting_requests": 0,
        }

    now = time.monotonic()
    tracker = get_prefill_tracker()
    status = engine_pool.get_status()
    enforcer = (
        getattr(server_state, "process_memory_enforcer", None)
        if server_state is not None
        else None
    )
    enforcer_status = None
    if enforcer is not None:
        try:
            enforcer_status = enforcer.get_status()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Memory enforcer status unavailable: %s", exc)
    models = []
    total_active = 0
    total_waiting = 0

    for model_info in status.get("models", []):
        if not model_info.get("loaded") and not model_info.get("is_loading"):
            continue

        model_id = model_info["id"]
        active_requests = 0
        waiting_requests = 0
        running_by_id = {}
        has_scheduler_snapshot = False
        waiting_ids = set()
        waiting = []
        activities = []

        # Get per-model active/waiting request counts.
        # Follow the same pattern as server.py /api/status endpoint.
        collector_request_ids: set = set()
        active_request_ids: set = set()
        activity_requests = 0
        entry = engine_pool._entries.get(model_id)
        if entry and entry.engine is not None:
            sched = None
            async_core = getattr(entry.engine, "_engine", None)
            if async_core is not None:
                core = getattr(async_core, "engine", None)
                if core is not None:
                    collectors = getattr(core, "_output_collectors", {})
                    try:
                        collector_request_ids = set(collectors.keys())
                    except RuntimeError:
                        # Scheduler state is mutated from the engine executor;
                        # keep the dashboard endpoint best-effort rather than
                        # failing on a concurrent dict resize.
                        collector_request_ids = set()

                    sched = getattr(core, "scheduler", None)
            else:
                # Engines without an AsyncEngineCore may still expose a
                # scheduler.
                sched = getattr(entry.engine, "scheduler", None)
            if sched is not None and hasattr(sched, "snapshot_for_admin"):
                snap = sched.snapshot_for_admin()
                has_scheduler_snapshot = True
                running_by_id = snap["running_by_id"]
                waiting_queue = snap["waiting"]
                waiting_requests = len(waiting_queue)
                waiting_ids = {req.request_id for req in waiting_queue}
                waiting = [
                    {
                        "request_id": req.request_id,
                        "queue_position": idx,
                        "elapsed_seconds": max(0.0, now - req.arrival_time),
                        "prompt_tokens": getattr(req, "num_prompt_tokens", 0),
                    }
                    for idx, req in enumerate(waiting_queue, start=1)
                ]
            if hasattr(entry.engine, "get_activity_snapshot"):
                # Requests the engine tracks itself (non-streaming and
                # external engines). Counted on top of any scheduler
                # snapshot; the two sources never overlap.
                snapshot = entry.engine.get_activity_snapshot()
                activity_requests = snapshot.get("active_requests", 0)
                activities = snapshot.get("activities", [])

        # Cluster (distributed) engines own no local scheduler or collectors;
        # their live stats come from rank zero's telemetry marker instead.
        cluster_live = None
        if (
            model_info.get("cluster")
            and entry is not None
            and entry.engine is not None
        ):
            get_live = getattr(entry.engine, "get_live_metrics", None)
            if callable(get_live):
                try:
                    cluster_live = get_live()
                except Exception:  # noqa: BLE001
                    logger.debug("cluster live metrics failed", exc_info=True)
        # A stale marker proves nothing about the ranks' current state; show
        # the model as idle rather than repeating outdated rates.
        cluster_metrics = (
            cluster_live["metrics"]
            if cluster_live is not None and not cluster_live.get("stale")
            else None
        )

        prefilling = tracker.get_model_progress(model_id)
        prefilling_ids = {p["request_id"] for p in prefilling}
        if has_scheduler_snapshot:
            active_request_ids = set(running_by_id) | prefilling_ids
        elif collector_request_ids:
            active_request_ids = collector_request_ids - waiting_ids
        if has_scheduler_snapshot or collector_request_ids:
            active_requests = len(active_request_ids)
        active_requests += activity_requests
        if cluster_metrics is not None:
            # Rank zero's count is the only live source for distributed rows.
            rank_active = cluster_metrics.get("active_requests", 0)
            active_requests = int(rank_active) if isinstance(rank_active, int) else 0

        # Generating = active requests that finished prefill.
        generating = []
        for rid in sorted(active_request_ids - prefilling_ids - waiting_ids):
            req = running_by_id.get(rid)
            generated_tokens = getattr(req, "num_output_tokens", 0) if req else 0
            started_at = getattr(req, "generation_started_at", None) if req else None
            last_activity_at = getattr(req, "last_activity_at", None) if req else None
            elapsed = max(0.0, now - started_at) if started_at else None
            last_activity_age = (
                max(0.0, now - last_activity_at) if last_activity_at else None
            )
            # Recent speed, so a row shows a speed change within seconds.
            tokens_per_second = live_decode_rate(
                getattr(req, "decode_marks", ()),
                generated_tokens,
                last_activity_at,
                started_at,
                now,
            )
            generating.append(
                {
                    "request_id": rid,
                    "elapsed_seconds": elapsed,
                    "generated_tokens": generated_tokens,
                    "tokens_per_second": tokens_per_second,
                    "last_activity_age_seconds": last_activity_age,
                    "prompt_tokens": getattr(req, "num_prompt_tokens", 0) if req else 0,
                    "max_tokens": getattr(req, "max_tokens", None) if req else None,
                }
            )

        # Engines that run requests outside an oMLX scheduler (Splash) report
        # the same prefill/generate rows themselves.
        get_live_requests = (
            getattr(entry.engine, "get_live_requests", None) if entry else None
        )
        if callable(get_live_requests):
            try:
                live = get_live_requests()
                prefilling = live["prefilling"]
                generating.extend(live["generating"])
                active_requests += len(live["prefilling"]) + len(live["generating"])
            except Exception:  # noqa: BLE001
                logger.debug("live request rows failed", exc_info=True)

        if cluster_metrics is not None:
            # Synthesize scheduler-shaped prefill/generate rows from rank
            # zero's most recent request sample so the existing sub-row
            # rendering applies unchanged.
            last = cluster_metrics.get("last_request")
            if isinstance(last, dict) and last.get("status") == "running":
                progress = last.get("prefill_progress")
                if isinstance(progress, dict) and progress.get("active"):
                    prefilling.append(
                        {
                            "request_id": "rank0",
                            "processed": progress.get("processed", 0),
                            "total": progress.get("total", 0),
                            "speed": progress.get("speed", 0.0),
                            "eta": progress.get("eta"),
                            "elapsed": progress.get("elapsed"),
                            "detail": "cluster prefill",
                        }
                    )
                elif last.get("decode_tps"):
                    generating.append(
                        {
                            "request_id": "rank0",
                            "elapsed_seconds": last.get("elapsed_seconds"),
                            "generated_tokens": last.get("completion_tokens", 0),
                            "tokens_per_second": last.get("decode_tps", 0.0),
                            "last_activity_age_seconds": cluster_live.get(
                                "age_seconds"
                            ),
                            "prompt_tokens": last.get("prompt_tokens", 0),
                            "max_tokens": None,
                        }
                    )

        loading_started_at = model_info.get("loading_started_at")
        loading_elapsed_seconds = (
            max(0.0, now - loading_started_at) if loading_started_at else None
        )
        loading_estimated_seconds = None
        loading_remaining_seconds_estimate = None
        if loading_elapsed_seconds is not None:
            estimated_size_gb = model_info.get("estimated_size", 0) / (1024**3)
            # Model loaders do not expose byte-level progress, so use a
            # deliberately conservative elapsed-time estimate and cap below
            # complete until the model is actually loaded.
            observed_seconds_per_gb = status.get("load_seconds_per_gb_estimate")
            observations = status.get("load_time_observations", 0)
            if observed_seconds_per_gb and observations >= 2:
                # Adapt to this machine/session once we have more than a
                # single potentially-misleading sample.
                loading_estimated_seconds = max(
                    3.0,
                    1.0 + estimated_size_gb * float(observed_seconds_per_gb),
                )
                if loading_elapsed_seconds < loading_estimated_seconds:
                    loading_remaining_seconds_estimate = max(
                        0.0, loading_estimated_seconds - loading_elapsed_seconds
                    )

        # Compute idle time and TTL remaining for loaded models.
        is_loaded = (
            model_info.get("loaded") and entry is not None and entry.engine is not None
        )
        last_access = model_info.get("last_access")
        idle_seconds: float | None = None
        ttl_remaining_seconds: float | None = None

        if is_loaded:
            if active_requests or waiting_requests or getattr(entry, "in_use", 0) > 0:
                idle_seconds = 0.0
            elif last_access is not None and last_access > 0:
                idle_seconds = max(0.0, time.time() - last_access)

        # Determine effective TTL: per-model ttl_seconds first, then global idle_timeout.
        effective_ttl: int | None = None
        settings_manager = _get_settings_manager()
        if is_loaded and settings_manager is not None:
            model_settings = settings_manager.get_settings(model_id)
            if (
                model_settings is not None
                and getattr(model_settings, "ttl_seconds", None) is not None
            ):
                effective_ttl = model_settings.ttl_seconds
        if effective_ttl is None:
            global_settings = _get_global_settings()
            if global_settings is not None:
                gt = getattr(global_settings, "idle_timeout", None)
                if gt is not None:
                    effective_ttl = getattr(gt, "idle_timeout_seconds", None)

        if is_loaded and effective_ttl is not None and idle_seconds is not None:
            ttl_remaining_seconds = max(0.0, effective_ttl - idle_seconds)

        # Cluster rows come from rank zero's sample and carry no engine id.
        request_abort = (
            entry is not None
            and callable(getattr(entry.engine, "abort_request", None))
            and not model_info.get("cluster")
        )

        models.append(
            {
                "id": model_id,
                "estimated_size": model_info.get("estimated_size", 0),
                "estimated_size_formatted": format_size(
                    model_info.get("estimated_size", 0)
                ),
                "actual_size": model_info.get("actual_size") or 0,
                "actual_size_formatted": (
                    format_size(model_info.get("actual_size", 0))
                    if model_info.get("actual_size")
                    else None
                ),
                "pinned": model_info.get("pinned", False),
                "is_loading": model_info.get("is_loading", False),
                "loading_elapsed_seconds": loading_elapsed_seconds,
                "loading_estimated_seconds": loading_estimated_seconds,
                "loading_remaining_seconds_estimate": loading_remaining_seconds_estimate,
                "active_requests": active_requests,
                "waiting_requests": waiting_requests,
                "waiting": waiting,
                "activities": activities,
                "prefilling": prefilling,
                "generating": generating,
                "request_abort": request_abort,
                "idle_seconds": idle_seconds,
                "ttl_remaining_seconds": ttl_remaining_seconds,
                "cluster": (
                    {**model_info["cluster"], "live": cluster_live}
                    if model_info.get("cluster")
                    else None
                ),
            }
        )

        total_active += active_requests
        total_waiting += waiting_requests

    # model_memory_used reports phys_footprint (whole process) when the
    # enforcer is running so the UI's usage bar matches the value used to
    # drive eviction. model_memory_max is the final_ceiling from
    # enforcer.get_final_ceiling().
    if enforcer_status is not None and enforcer_status.get("enabled"):
        memory_used = enforcer_status.get("current_bytes", 0)
        memory_max = enforcer_status.get("ceiling_bytes", 0)
    else:
        memory_used = status.get("current_model_memory", 0)
        memory_max = status.get("final_ceiling", 0)
    return {
        "models": models,
        "model_memory_used": memory_used,
        "model_memory_max": memory_max,
        "memory_pressure": {
            "enabled": bool(enforcer_status and enforcer_status.get("enabled")),
            "current_bytes": (
                enforcer_status.get("current_bytes", 0)
                if enforcer_status is not None
                else 0
            ),
            "soft_bytes": (
                enforcer_status.get("soft_bytes", 0)
                if enforcer_status is not None
                else 0
            ),
            "hard_bytes": (
                enforcer_status.get("hard_bytes", 0)
                if enforcer_status is not None
                else 0
            ),
            "current_formatted": (
                enforcer_status.get("current_formatted", "0.0GB")
                if enforcer_status is not None
                else "0.0GB"
            ),
            "soft_formatted": (
                enforcer_status.get("soft_formatted", "0.0GB")
                if enforcer_status is not None
                else "0.0GB"
            ),
            "hard_formatted": (
                enforcer_status.get("hard_formatted", "0.0GB")
                if enforcer_status is not None
                else "0.0GB"
            ),
            "pressure_level": (
                enforcer_status.get("pressure_level", "ok")
                if enforcer_status is not None
                else "ok"
            ),
        },
        "total_active_requests": total_active,
        "total_waiting_requests": total_waiting,
    }


@router.post("/api/stats/clear")
async def clear_server_stats(is_admin: bool = Depends(require_admin)):
    """Clear session server metrics."""
    from ..server_metrics import get_server_metrics

    get_server_metrics().clear_metrics()
    return {"status": "ok"}


@router.post("/api/stats/clear-alltime")
async def clear_alltime_stats(is_admin: bool = Depends(require_admin)):
    """Clear all-time server metrics and delete persisted stats file."""
    from ..server_metrics import get_server_metrics

    get_server_metrics().clear_alltime_metrics()
    return {"status": "ok"}


def _iter_loaded_engine_records():
    """Yield (model_id, scheduler-or-None, core) for each loaded model.

    Traverses the internal engine hierarchy: pool entry → async engine →
    core engine → scheduler.
    """
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        return
    for model_info in engine_pool.get_status().get("models", []):
        model_id = model_info.get("id")
        if not model_id or not model_info.get("loaded"):
            continue
        entry = engine_pool._entries.get(model_id)
        if entry is None or entry.engine is None:
            continue
        # DistributedBatchedEngine is stored directly in the pool; local
        # batched engines retain the historical async-wrapper chain.
        direct = entry.engine
        async_core = getattr(direct, "_engine", None)
        core = (
            direct
            if callable(getattr(direct, "clear_prompt_caches", None))
            else getattr(async_core, "engine", None)
            if async_core is not None
            else None
        )
        scheduler = getattr(core, "scheduler", None) if core is not None else None
        if scheduler is None:
            scheduler = getattr(direct, "scheduler", None)
        if core is not None:
            yield model_id, scheduler, core


def _iter_loaded_scheduler_records():
    """Yield local scheduler records, excluding distributed proxy engines."""

    for model_id, scheduler, core in _iter_loaded_engine_records():
        if scheduler is not None:
            yield model_id, scheduler, core


def _iter_loaded_schedulers():
    """Yield (model_id, scheduler) for each loaded model.

    Both ``clear_ssd_cache`` and ``clear_hot_cache`` share this traversal.
    """
    for model_id, scheduler, _core in _iter_loaded_scheduler_records():
        yield model_id, scheduler


@router.post("/api/ssd-cache/clear")
async def clear_ssd_cache(is_admin: bool = Depends(require_admin)):
    """Clear all SSD cache files for all loaded models.

    Uses loaded models' SSD cache managers when available.  Falls back to
    direct filesystem deletion so caches can be wiped even when no model
    is loaded.
    """
    total_deleted = 0
    distributed_ranks = 0
    distributed_failures = []

    global_settings = _get_global_settings()
    if global_settings is not None:
        cache_root = (
            global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
            / "splash"
        )
        pool = _get_engine_pool()
        clear_splash = getattr(pool, "clear_splash_ssd_cache", None)
        try:
            if callable(clear_splash):
                total_deleted += await clear_splash(cache_root)
            else:
                total_deleted += scan_splash_ssd_cache(cache_root, clear=True)[0]
        except ModelBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                status_code=503, detail=f"Could not delete Splash SSD cache: {exc}"
            ) from exc

    for model_id, scheduler, core in _iter_loaded_engine_records():
        distributed_clear = getattr(core, "clear_prompt_caches", None)
        if callable(distributed_clear):
            try:
                report = await distributed_clear(ssd=True)
                total_deleted += int(report.get("ssd_deleted", 0))
                distributed_ranks += len(report.get("ranks", ()))
            except Exception as exc:
                logger.warning(
                    "Failed to clear distributed SSD cache for model '%s': %s",
                    model_id,
                    exc,
                )
                distributed_failures.append(f"{model_id}: {exc}")
            continue
        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        if ssd_manager is not None:
            try:
                total_deleted += ssd_manager.clear()
            except Exception as exc:
                logger.warning(
                    "Failed to clear SSD cache for model '%s': %s",
                    model_id,
                    exc,
                )

    pool = _get_engine_pool()
    if pool is not None:
        for manager in pool.kept_cache_managers().values():
            total_deleted += manager.clear()

    # Phase 2: remove any remaining files on disk (covers unloaded models)
    global_settings = _get_global_settings()
    if global_settings is not None:
        cache_dir = global_settings.cache.get_ssd_cache_dir(
            global_settings.base_path,
        )
        if cache_dir.exists():
            try:
                for subdir in "0123456789abcdef":
                    subdir_path = cache_dir / subdir
                    if not subdir_path.exists():
                        continue
                    for f in subdir_path.glob("*.safetensors"):
                        try:
                            f.unlink()
                            total_deleted += 1
                        except OSError:
                            pass
                sidecar_count, _ = _scan_offline_gdn_sidecars(cache_dir, clear=True)
                total_deleted += sidecar_count
            except Exception as exc:
                logger.warning("Failed to clean SSD cache directory: %s", exc)

        # When no distributed engine is resident, no rank-local maintenance
        # endpoint exists. Clear the coordinator's cold cluster trees directly
        # and ask every configured peer to resolve and clear its own paths.
        if distributed_ranks == 0:
            cluster_roots = (
                cache_dir / "cluster-prompt-snapshots",
                Path(global_settings.base_path)
                / "cluster/runtime/prompt-cache-ssd",
            )
            for cluster_root in cluster_roots:
                if not cluster_root.exists():
                    continue
                try:
                    total_deleted += sum(
                        1 for item in cluster_root.rglob("*") if item.is_file()
                    )
                    shutil.rmtree(cluster_root)
                except Exception as exc:
                    logger.warning(
                        "Failed to clean distributed SSD cache directory %s: %s",
                        cluster_root,
                        exc,
                    )
            try:
                remote_deleted, configured_ranks = await asyncio.to_thread(
                    _clear_cold_remote_cluster_cache_roots,
                    cluster_roots,
                )
                total_deleted += remote_deleted
                distributed_ranks = configured_ranks
            except Exception as exc:
                logger.warning("Failed to clean cold peer SSD cache: %s", exc)
                distributed_failures.append(f"cold cluster peers: {exc}")

    if distributed_failures:
        raise HTTPException(
            status_code=503,
            detail="; ".join(distributed_failures)[:1000],
        )
    return {
        "status": "ok",
        "total_deleted": total_deleted,
        "distributed_ranks": distributed_ranks,
    }


@router.post("/api/hot-cache/clear")
async def clear_hot_cache(
    model_id: str | None = None,
    is_admin: bool = Depends(require_admin),
):
    """Clear the in-memory hot cache and release the buffers it held.

    With ``model_id``, only that loaded model's hot cache is cleared, so a
    client can give back one model's room without dropping the prefixes other
    models reuse. Orphaned managers are then left to the global clear. For an
    unloaded model whose cache was kept, the kept cache is cleared and closed.

    Dropping hot cache entries releases Python references, but MLX may keep
    now-unused buffers in its allocator pool. Reclaim through the scheduler's
    synchronized clear path so active engine streams and async store-cache
    workers keep the same Metal safety barriers used by generation.
    """
    import gc

    from ..engine_core import get_mlx_executor
    from ..scheduler import _sync_and_clear_cache
    from ..utils.proc_memory import get_phys_footprint

    footprint_before = get_phys_footprint()
    engine_records = list(_iter_loaded_engine_records())
    kept_cleared = 0
    if model_id is not None:
        engine_records = [r for r in engine_records if r[0] == model_id]
        if not engine_records:
            pool = _get_engine_pool()
            dropped = (
                await asyncio.to_thread(pool.drop_kept_cache, model_id)
                if pool is not None
                else None
            )
            if dropped is None:
                raise HTTPException(
                    status_code=404, detail=f"Model '{model_id}' is not loaded"
                )
            kept_cleared = dropped
    total_cleared = kept_cleared
    distributed_ranks = 0
    distributed_failures = []
    reclaim_targets = []
    for record_id, scheduler, core in engine_records:
        distributed_clear = getattr(core, "clear_prompt_caches", None)
        if not callable(distributed_clear):
            continue
        try:
            report = await distributed_clear(hot=True)
            total_cleared += int(report.get("hot_cleared", 0))
            distributed_ranks += len(report.get("ranks", ()))
        except Exception as exc:
            logger.warning(
                "Failed to clear distributed hot cache for model '%s': %s",
                record_id,
                exc,
            )
            distributed_failures.append(f"{record_id}: {exc}")
    for record_id, scheduler, core in engine_records:
        if scheduler is None:
            continue
        ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
        if ssd_manager is not None and hasattr(ssd_manager, "clear_hot_cache"):
            try:
                total_cleared += ssd_manager.clear_hot_cache()
            except Exception as exc:
                logger.warning(
                    "Failed to clear hot cache for model '%s': %s",
                    record_id,
                    exc,
                )
        rate_tracker = getattr(scheduler, "_cache_rate_tracker", None)
        if rate_tracker is not None:
            rate_tracker.clear()
        executor = getattr(core, "_mlx_executor", None)
        if executor is not None:
            reclaim_targets.append(
                (record_id, executor, getattr(scheduler, "_stream", None))
            )

    # Also clear managers orphaned by an abnormal teardown: they hold live
    # hot cache but are no longer attached to a loaded scheduler, so the loop
    # above cannot reach them. The shared budget still references them.
    pool = _get_engine_pool()
    budget = getattr(getattr(pool, "_scheduler_config", None), "hot_cache_budget", None)
    if model_id is None and budget is not None and hasattr(budget, "clear_all_owners"):
        try:
            total_cleared += budget.clear_all_owners()
        except Exception as exc:
            logger.warning("Failed to clear orphaned hot caches: %s", exc)

    # Return pooled buffers to the OS using scheduler._sync_and_clear_cache(),
    # the same lock/synchronize/clear helper used by generation. Run on each
    # loaded engine's executor so its thread-local stream is present. If every
    # model has been unloaded, still run one reclaim on the fallback executor so
    # orphaned/no-loaded hot cache cleanup can release MLX's allocator pool.
    gc.collect()
    loop = asyncio.get_running_loop()
    if reclaim_targets:
        for record_id, executor, stream in reclaim_targets:
            try:
                await loop.run_in_executor(executor, _sync_and_clear_cache, stream)
            except RuntimeError as exc:
                if is_command_buffer_error(exc):
                    # Keep reclaiming the other engines.
                    logger.warning(
                        "Metal command buffer error while reclaiming MLX "
                        "buffers for model '%s': %s",
                        record_id,
                        exc,
                    )
                    continue
                if "cannot schedule new futures after shutdown" not in str(exc):
                    raise
                logger.warning(
                    "Engine executor unavailable while reclaiming MLX buffers "
                    "for model '%s': %s",
                    record_id,
                    exc,
                )
                await loop.run_in_executor(get_mlx_executor(), _sync_and_clear_cache)
    else:
        await loop.run_in_executor(get_mlx_executor(), _sync_and_clear_cache)
    bytes_reclaimed = max(0, footprint_before - get_phys_footprint())

    if distributed_failures:
        raise HTTPException(
            status_code=503,
            detail="; ".join(distributed_failures)[:1000],
        )
    return {
        "status": "ok",
        "total_cleared": total_cleared,
        "bytes_reclaimed": bytes_reclaimed,
        "distributed_ranks": distributed_ranks,
    }


def _normalize_probe_tool_calls(messages: list[dict]) -> list[dict]:
    """Parse echoed tool_call arguments (JSON string -> object) for templating.

    Native tool-calling chat templates (GLM, Qwen3.x, MiniMax) iterate
    ``tool_call.function.arguments.items()``, but the OpenAI wire form sends
    ``arguments`` as a JSON string. Rendering the string form raises
    ``'str object' has no attribute 'items'`` and the probe 400s, so any
    conversation that used tools reports an error (hollow cache dot) instead
    of a real hit/miss. The chat path parses these before rendering; mirror
    that here so (a) tool conversations tokenize and (b) the probe's block
    hashes line up with what a real prefill produced. Returns shallow copies
    so the caller's message dicts are left untouched.
    """
    normalized: list[dict] = []
    for msg in messages:
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not tool_calls:
            normalized.append(msg)
            continue
        new_calls = []
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and "arguments" in fn:
                arguments = _coerce_tool_call_arguments(fn["arguments"])
                tc = {
                    **tc,
                    "function": {**fn, "arguments": _try_parse_json(arguments)},
                }
            new_calls.append(tc)
        normalized.append({**msg, "tool_calls": new_calls})
    return normalized


def _probe_chat_template_kwargs(
    request: "CacheProbeRequest",
    *,
    preserve_thinking_default: bool | None = None,
) -> dict | None:
    """Chat-template kwargs the scheduler would actually prefill this with.

    The probe answers "is this prompt cached", so it has to render byte-for
    byte what a real turn renders. Rendering with the caller's kwargs alone
    ignores the model's own settings — a model with enable_thinking set (or
    any forced/persisted chat_template_kwargs) then hashes a prompt that is
    never prefilled, and since the block walk stops at the first miss, every
    block reports cold.
    """
    settings = None
    if _get_settings_manager is not None:
        try:
            manager = _get_settings_manager()
            if manager is not None:
                settings = manager.get_settings_for_request(
                    request.model_id,
                    resolved_model_id=request.model_id,
                )
        except Exception:
            # A settings lookup failure must not break probing outright —
            # fall back to the caller's kwargs (pre-fix behaviour).
            logger.warning(
                "cache probe: model settings lookup failed for %s; "
                "rendering with request kwargs only",
                request.model_id,
                exc_info=True,
            )
            settings = None
    return (
        merge_chat_template_kwargs(
            settings,
            request.chat_template_kwargs,
            thinking_budget=request.thinking_budget,
            preserve_thinking_default=preserve_thinking_default,
        )
        or None
    )


@router.post("/api/cache/probe")
async def probe_cache(
    request: CacheProbeRequest,
    is_admin: bool = Depends(require_admin),
):
    """Probe cache state for a chat message list.

    Classifies each block of the rendered prompt into one of three buckets:
    - ``blocks_ssd_hot``: in the SSD manager's hot cache (RAM copy of cold
      blocks, ready to mount without disk read)
    - ``blocks_ssd_disk``: only in the SSD index on disk
    - ``blocks_cold``: not cached anywhere (requires full prefill)

    The split is computed via a walk of the chain-hashed block sequence — the
    same hashing the scheduler uses at prefill time. The model must be loaded
    for the probe to run; unloaded models return ``model_loaded: false``.
    """
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool._entries.get(request.model_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model not found: {request.model_id}"
        )
    if entry.engine is None:
        return {
            "model_id": request.model_id,
            "model_loaded": False,
            "reason": "Model is not loaded — load it to enable cache probing.",
        }

    engine = entry.engine
    tokenizer = getattr(engine, "_tokenizer", None)
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        raise HTTPException(
            status_code=400,
            detail="Model tokenizer does not support chat templating.",
        )

    # Reach into the scheduler to access the prefix index and SSD manager.
    async_core = getattr(engine, "_engine", None)
    core = getattr(async_core, "engine", None) if async_core is not None else None
    scheduler = getattr(core, "scheduler", None) if core is not None else None
    if scheduler is None:
        raise HTTPException(
            status_code=500, detail="Scheduler unavailable for loaded model."
        )

    prefix_cache = getattr(scheduler, "block_aware_cache", None)
    ssd_manager = getattr(scheduler, "paged_ssd_cache_manager", None)
    paged_cache = getattr(scheduler, "paged_cache_manager", None)
    block_size = getattr(
        getattr(scheduler, "config", None), "paged_cache_block_size", 0
    )
    if not block_size and prefix_cache is not None:
        block_size = getattr(prefix_cache, "block_size", 0)
    if not block_size:
        raise HTTPException(
            status_code=500,
            detail="Cache block size unavailable — cache may not be enabled.",
        )

    # Render + tokenize the prompt using the same path as generation so the
    # hashes line up with what the scheduler would produce at prefill.
    try:
        messages = _normalize_probe_tool_calls(request.messages)
        if hasattr(engine, "_preprocess_messages"):
            messages = engine._preprocess_messages(messages)
        try:
            from ..api.tool_calling import convert_tools_for_template  # type: ignore

            template_tools = (
                convert_tools_for_template(request.tools) if request.tools else None
            )
        except Exception:
            template_tools = request.tools or None
        if hasattr(engine, "_apply_chat_template"):
            prompt = engine._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=_probe_chat_template_kwargs(
                    request,
                    preserve_thinking_default=getattr(
                        entry, "preserve_thinking_default", None
                    ),
                ),
            )
        else:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        token_ids = list(tokenizer.encode(prompt))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to tokenize messages: {exc}"
        )

    total_tokens = len(token_ids)
    if total_tokens == 0:
        return {
            "model_id": request.model_id,
            "model_loaded": True,
            "total_tokens": 0,
            "block_size": block_size,
            "total_blocks": 0,
            "blocks_ssd_hot": 0,
            "blocks_ssd_disk": 0,
            "blocks_cold": 0,
            "ssd_hit_tokens": 0,
            "cold_tokens": 0,
        }

    # Compute chain-hashed block sequence.
    from ..cache.paged_cache import compute_block_hash

    model_name = getattr(paged_cache, "model_name", None) if paged_cache else None
    ssd_index = getattr(ssd_manager, "_index", None) if ssd_manager else None
    ssd_hot = getattr(ssd_manager, "_hot_cache", None) if ssd_manager else None

    # The cache is a contiguous prefix (each block chain-hashed from the
    # previous), so we walk block-by-block until the first retrievability
    # miss — after that, every subsequent block is necessarily cold.
    #
    # Ground truth for "cached" in paged-SSD mode is retrievability:
    # hot_cache (RAM copy) OR ssd_index (on disk). BlockAwarePrefixCache's
    # internal prefix index is deliberately NOT consulted — it tracks every
    # hash the scheduler has seen and isn't cleared by clear_ssd_cache(),
    # so relying on it would report false positives after a manual wipe.
    blocks_ssd_hot = 0
    blocks_ssd_disk = 0
    ssd_hit_tokens = 0

    parent_hash = b""
    total_blocks = (total_tokens + block_size - 1) // block_size

    for start in range(0, total_tokens, block_size):
        end = min(start + block_size, total_tokens)
        block_tokens = token_ids[start:end]
        if not block_tokens:
            break

        block_hash = compute_block_hash(
            parent_hash,
            block_tokens,
            extra_keys=None,
            model_name=model_name,
            cache_revision=getattr(paged_cache, "cache_revision", None),
        )
        parent_hash = block_hash

        in_ssd_hot = ssd_hot is not None and block_hash in ssd_hot
        in_ssd_disk = False
        if ssd_index is not None:
            try:
                in_ssd_disk = ssd_index.contains(block_hash)
            except Exception:
                in_ssd_disk = False

        if not (in_ssd_hot or in_ssd_disk):
            break

        if in_ssd_hot:
            blocks_ssd_hot += 1
        else:
            blocks_ssd_disk += 1
        ssd_hit_tokens += len(block_tokens)

    cached_blocks = blocks_ssd_hot + blocks_ssd_disk
    blocks_cold = max(total_blocks - cached_blocks, 0)

    return {
        "model_id": request.model_id,
        "model_loaded": True,
        "total_tokens": total_tokens,
        "block_size": block_size,
        "total_blocks": total_blocks,
        "blocks_ssd_hot": blocks_ssd_hot,
        "blocks_ssd_disk": blocks_ssd_disk,
        "blocks_cold": blocks_cold,
        "ssd_hit_tokens": ssd_hit_tokens,
        "cold_tokens": max(total_tokens - ssd_hit_tokens, 0),
    }


# =============================================================================
# HuggingFace Downloader API Routes
# =============================================================================


@router.post("/api/hf/download")
async def start_hf_download(
    request: HFDownloadRequest,
    is_admin: bool = Depends(require_admin),
):
    """Start downloading a model from HuggingFace."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    try:
        task = await _hf_downloader.start_download(
            request.repo_id, request.hf_token, files=request.files
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/hf/tasks")
async def list_hf_tasks(is_admin: bool = Depends(require_admin)):
    """List all download tasks."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    return {"tasks": _hf_downloader.get_tasks()}


@router.post("/api/hf/cancel/{task_id}")
async def cancel_hf_download(
    task_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Cancel an active download."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    success = await _hf_downloader.cancel_download(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.post("/api/hf/retry/{task_id}")
async def retry_hf_download(
    task_id: str,
    request: HFRetryRequest = HFRetryRequest(),
    is_admin: bool = Depends(require_admin),
):
    """Retry a failed or cancelled download, resuming from existing files."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    try:
        task = await _hf_downloader.retry_download(task_id, request.hf_token)
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/api/hf/task/{task_id}")
async def remove_hf_task(
    task_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Remove a completed, failed, or cancelled task."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    success = _hf_downloader.remove_task(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


def _hf_model_format(model_format: str | None, mlx_only: bool) -> str:
    """The downloader's format filter; ``mlx_only`` is the older spelling."""
    if model_format is None:
        return "mlx" if mlx_only else "all"
    if model_format not in MODEL_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"model_format must be one of {', '.join(MODEL_FORMATS)}",
        )
    return model_format


@router.get("/api/hf/recommended")
async def get_recommended_models(
    mlx_only: bool = True,
    model_format: str | None = None,
    is_admin: bool = Depends(require_admin),
):
    """Get recommended models filtered by system memory."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")
    resolved_format = _hf_model_format(model_format, mlx_only)

    memory_info = get_system_memory_info()
    max_memory = memory_info["total_bytes"] or 16 * 1024**3

    from .hf_downloader import HFDownloader

    try:
        result = await HFDownloader.get_recommended_models(
            max_memory_bytes=max_memory,
            result_limit=50,
            model_format=resolved_format,
        )
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="HuggingFace API request timed out. The service may be temporarily unavailable.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.get("/api/hf/recommendations")
async def get_model_recommendations(
    is_admin: bool = Depends(require_admin),
):
    """oQ models that fit this Mac, grouped for the downloader's Recommended tab."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    global_settings = _get_global_settings() if _get_global_settings else None
    try:
        result = await model_recommender.recommendations(
            getattr(global_settings, "memory", None)
        )
    except TimeoutError as e:
        raise HTTPException(
            status_code=504,
            detail="HuggingFace API request timed out. The service may be temporarily unavailable.",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    model_dir = _hf_downloader.model_dir
    result["disk"] = {
        "model_dir": str(model_dir),
        "free_bytes": await asyncio.to_thread(_free_disk_bytes, model_dir),
    }
    return result


@router.get("/api/hf/search")
async def search_hf_models(
    q: str = "",
    sort: str = "trending",
    limit: int = 100,
    mlx_only: bool = True,
    model_format: str | None = None,
    # Filtering
    min_params: Optional[int] = None,
    max_params: Optional[int] = None,
    min_size: Optional[int] = None,  # bytes
    max_size: Optional[int] = None,  # bytes
    # Sorting
    sort_by_size: bool = False,
    sort_ascending: bool = False,
    is_admin: bool = Depends(require_admin),
):
    """Search HuggingFace models by query with filtering and sorting.

    Query Parameters:
        q: Search query string (required)
        sort: Sort order - trending/downloads/created/updated/most_params/least_params/largest/smallest
        limit: Maximum results (max 100)
        mlx_only: Restrict to MLX library models (older spelling of model_format)
        model_format: mlx, gguf or all
        min_params: Minimum parameter count
        max_params: Maximum parameter count
        min_size: Minimum model size in bytes
        max_size: Maximum model size in bytes
        sort_by_size: Sort results by size instead of default sort
        sort_ascending: Sort in ascending order
    """
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    resolved_format = _hf_model_format(model_format, mlx_only)

    from .hf_downloader import HFDownloader

    try:
        result = await HFDownloader.search_models(
            query=q.strip(),
            sort=sort,
            limit=min(limit, 100),
            model_format=resolved_format,
            min_params=min_params,
            max_params=max_params,
            min_size=min_size,
            max_size=max_size,
            sort_by_size=sort_by_size,
            sort_ascending=sort_ascending,
        )
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="HuggingFace API request timed out. The service may be temporarily unavailable.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.get("/api/hf/model-info")
async def get_hf_model_info(
    request: Request,
    repo_id: str = "",
    is_admin: bool = Depends(require_admin),
):
    """Get detailed model information from HuggingFace.

    An ``X-HF-Token`` header carries a token for a gated or private repo.
    """
    if not repo_id.strip():
        raise HTTPException(
            status_code=400, detail="Query parameter 'repo_id' is required"
        )

    from huggingface_hub.utils import RepositoryNotFoundError

    from .hf_downloader import HFDownloader

    repo_id = repo_id.strip()
    local_dir = None
    if _hf_downloader is not None and _is_repo_id(repo_id):
        local_dir = _hf_downloader.model_dir / repo_id
    try:
        result = await HFDownloader.get_model_info(
            repo_id=repo_id,
            local_dir=local_dir,
            token=request.headers.get("x-hf-token") or None,
        )
        if _hf_downloader is not None:
            result["disk_free"] = await asyncio.to_thread(
                _free_disk_bytes, _hf_downloader.model_dir
            )
            # An unfinished download resumes with Retry, not as an update.
            if _hf_downloader.has_unfinished_download(repo_id):
                result["update_files"] = []
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="HuggingFace API request timed out. The service may be temporarily unavailable.",
        )
    except RepositoryNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model '{repo_id}' not found")
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/api/hf/updates")
async def check_hf_updates(
    request: HFUpdateCheckRequest,
    is_admin: bool = Depends(require_admin),
):
    """Report downloaded models whose files changed on HuggingFace."""
    if _hf_downloader is None:
        raise HTTPException(status_code=503, detail="Downloader not initialized")

    return await _hf_downloader.check_updates(request.repo_ids, request.hf_token)


@router.get("/api/hf/models")
async def list_hf_models(is_admin: bool = Depends(require_admin)):
    """List models in the discovery directories with disk size info."""
    global_settings = _get_global_settings()
    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_dirs = global_settings.get_effective_model_dirs()

    def _add_model(
        model_path: Path,
        model_name: str,
        *,
        source_repo_id: str | None = None,
        repo_id: str | None = None,
        source_type: str = "local",
    ) -> None:
        if model_name in seen_names:
            return
        seen_names.add(model_name)
        total_size = sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file())
        models.append(
            {
                "name": model_name,
                "path": str(model_path),
                "display_name": _model_display_name(
                    model_name,
                    model_path,
                    model_dirs,
                    source_repo_id=source_repo_id,
                ),
                "size": total_size,
                "size_formatted": format_size(total_size),
                # Hub repo the folder came from, when its location reveals it.
                "repo_id": repo_id or source_repo_id,
                "source_type": source_type,
            }
        )

    def _add_adapter(model_path: Path, model_name: str, **kwargs) -> None:
        # Listed so it can be deleted; it is applied from a model's settings.
        count = len(models)
        _add_model(model_path, model_name, **kwargs)
        if len(models) > count:
            models[-1]["model_format"] = "lora"

    models = []
    seen_names: set[str] = set()
    # (folder, row name, source type) of folders of GGUF models.
    gguf_folders: list[tuple[Path, str, str]] = []
    for model_dir in model_dirs:
        if model_directory_access_error(model_dir) is not None:
            continue
        for subdir in sorted(model_dir.iterdir()):
            if not subdir.is_dir() or subdir.name.startswith("."):
                continue

            if gguf.is_gguf_folder(subdir):
                gguf_folders.append((subdir, subdir.name, "local"))
            elif is_adapter_dir(subdir):
                _add_adapter(subdir, subdir.name)
            elif (subdir / "config.json").exists():
                # Level 1: direct model folder
                _add_model(subdir, subdir.name)
            else:
                # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
                hf_resolved = _resolve_hf_cache_entry(subdir)
                if hf_resolved is not None:
                    if gguf.is_gguf_folder(hf_resolved.snapshot_path):
                        folder, name = hf_resolved.snapshot_path, hf_resolved.model_id
                        gguf_folders.append((folder, name, "hf_cache"))
                    elif is_adapter_dir(hf_resolved.snapshot_path):
                        _add_adapter(
                            hf_resolved.snapshot_path,
                            hf_resolved.model_id,
                            source_repo_id=hf_resolved.source_repo_id,
                            source_type="hf_cache",
                        )
                    elif _is_hf_cache_mlx_compatible(
                        hf_resolved.snapshot_path, hf_resolved.source_repo_id
                    ):
                        _add_model(
                            hf_resolved.snapshot_path,
                            hf_resolved.model_id,
                            source_repo_id=hf_resolved.source_repo_id,
                            source_type="hf_cache",
                        )
                    continue

                # Level 2: organization folder — scan children
                for child in sorted(subdir.iterdir()):
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    if gguf.is_gguf_folder(child):
                        gguf_folders.append((child, child.name, "local"))
                    elif is_adapter_dir(child):
                        _add_adapter(
                            child, child.name, repo_id=f"{subdir.name}/{child.name}"
                        )
                    elif (child / "config.json").exists():
                        _add_model(
                            child, child.name, repo_id=f"{subdir.name}/{child.name}"
                        )

    # One row per GGUF model, as discovery found them. No repo_id: a repo
    # holds several GGUFs, so one of them does not make the repo downloaded.
    try:
        engine_pool = _get_engine_pool() if _get_engine_pool else None
    except HTTPException:  # the server has not created the pool yet
        engine_pool = None
    registered: set[Path] = set()
    for info in engine_pool.get_status()["models"] if engine_pool else []:
        if info.get("model_format") != "gguf" or info["id"] in seen_names:
            continue
        seen_names.add(info["id"])
        source = Path(info.get("source_path") or "")
        gguf_info = gguf.source_info(info["model_path"]) or {}
        folder = Path(gguf_info.get("directory") or source.parent)
        parts = gguf_info.get("source_parts") or []
        registered.update((folder / name).resolve() for name in parts)
        models.append(
            {
                "name": info["id"],
                "path": info.get("source_path"),
                "display_name": _model_display_name(
                    info["id"],
                    None,
                    model_dirs,
                    source_repo_id=info.get("source_repo_id"),
                    source_path=info.get("source_path"),
                ),
                "size": info.get("estimated_size", 0),
                "size_formatted": format_size(info.get("estimated_size", 0)),
                "repo_id": None,
                "source_type": info.get("source_type", "local"),
                "model_format": "gguf",
            }
        )

    # A folder with GGUFs no model stands for (an unfinished split, an
    # unreadable file, subfolder copies) is listed whole so it can be deleted.
    for folder, name, source_type in gguf_folders:
        stranded = [
            path
            for path in folder.rglob("*.gguf")
            if path.resolve() not in registered
            and not (path.parent == folder and gguf.file_kind(path.name) != "gguf")
        ]
        if stranded and name not in seen_names:
            _add_model(folder, name, source_type=source_type)
            models[-1]["model_format"] = "gguf"

    # Sort by the UI display name so organization prefixes group together.
    models.sort(key=lambda m: m["display_name"].lower())
    return {"models": models}


def _is_listed_model_folder(path: Path) -> bool:
    """A folder /api/hf/models lists whole: a checkpoint, GGUF or LoRA adapter."""
    return (
        (path / "config.json").exists()
        or gguf.is_gguf_folder(path)
        or is_adapter_dir(path)
    )


@router.delete("/api/hf/models/{model_name}")
async def delete_hf_model(
    model_name: str,
    is_admin: bool = Depends(require_admin),
):
    """Delete a model or HF cache entry from disk and refresh the model pool."""
    global_settings = _get_global_settings()
    engine_pool = _get_engine_pool()

    if global_settings is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_dirs = global_settings.get_effective_model_dirs()

    entry = engine_pool.get_entry(model_name) if engine_pool is not None else None
    if entry is not None and entry.model_format == "gguf":
        await _delete_gguf_model(entry, model_dirs, engine_pool)
        _refresh_pool_after_delete(model_name, engine_pool, global_settings)
        return {"success": True, "message": f"Model '{model_name}' deleted"}

    # Search the discovery directories in flat, HF cache and org-folder layouts
    model_path = None
    parent_model_dir = None
    for model_dir in model_dirs:
        if model_directory_access_error(model_dir) is not None:
            continue
        candidate = model_dir / model_name
        if candidate.is_dir() and _is_listed_model_folder(candidate):
            model_path = candidate
            parent_model_dir = model_dir
            break
        for subdir in model_dir.iterdir():
            if not subdir.is_dir() or subdir.name.startswith("."):
                continue
            hf_resolved = _resolve_hf_cache_entry(subdir)
            if hf_resolved is not None:
                # The repo dir owns the snapshot symlinks and their blobs, so
                # it is removed as one unit.
                if hf_resolved.model_id == model_name and (
                    _is_hf_cache_mlx_compatible(
                        hf_resolved.snapshot_path, hf_resolved.source_repo_id
                    )
                    or gguf.is_gguf_folder(hf_resolved.snapshot_path)
                    or is_adapter_dir(hf_resolved.snapshot_path)
                ):
                    model_path = subdir
                    parent_model_dir = model_dir
                    break
                continue
            candidate = subdir / model_name
            if candidate.is_dir() and _is_listed_model_folder(candidate):
                model_path = candidate
                parent_model_dir = model_dir
                break
        if model_path is not None:
            break

    if model_path is None:
        raise HTTPException(status_code=404, detail="Model not found")

    # Validate path traversal against parent model directory
    try:
        if not model_path.resolve().is_relative_to(parent_model_dir.resolve()):
            raise HTTPException(status_code=400, detail="Invalid model name")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid model name")

    # rmtree refuses a symlinked root, and the link target is not ours to delete.
    if model_path.is_symlink() or not model_path.is_dir():
        raise HTTPException(status_code=400, detail="Not a model directory")

    # A download still writing here would recreate the tree.
    if _hf_downloader is not None:
        await _hf_downloader.cancel_download_for_dir(model_path)

    # Unload model if loaded
    if engine_pool is not None:
        loaded_ids = engine_pool.get_loaded_model_ids()
        if model_name in loaded_ids:
            try:
                await engine_pool._unload_engine(model_name)
                logger.info(f"Unloaded model '{model_name}' before deletion")
            except Exception as e:
                logger.warning(f"Failed to unload model '{model_name}': {e}")

    # Delete from disk
    # Handle macOS resource fork files (._*) that may disappear on non-native
    # filesystems (exFAT, NTFS). Use onexc (Python 3.12+) to avoid
    # DeprecationWarning, with onerror fallback for older versions.
    def _handle_onexc(func, path, exc):
        if isinstance(exc, FileNotFoundError) and Path(path).name.startswith("._"):
            logger.debug(f"Ignoring missing resource fork file: {path}")
            return
        raise exc

    def _handle_onerror(func, path, exc_info):
        if exc_info[0] == FileNotFoundError and Path(path).name.startswith("._"):
            logger.debug(f"Ignoring missing resource fork file: {path}")
            return
        raise exc_info[1].with_traceback(exc_info[2])

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(model_path, onexc=_handle_onexc)
        else:
            shutil.rmtree(model_path, onerror=_handle_onerror)
        logger.info(f"Deleted model directory: {model_path}")
    except Exception as e:
        logger.error(f"Failed to delete model directory {model_path}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete model: {e}")

    # If the model was inside an org folder (organized layout) and that
    # folder is now empty, drop it so the listing stays tidy.
    parent = model_path.parent
    if parent != parent_model_dir and parent.exists() and not any(parent.iterdir()):
        try:
            parent.rmdir()
            logger.info(f"Removed empty org folder: {parent}")
        except OSError as e:
            logger.debug(f"Could not remove empty org folder {parent}: {e}")

    _refresh_pool_after_delete(model_name, engine_pool, global_settings)
    return {"success": True, "message": f"Model '{model_name}' deleted"}


def _refresh_pool_after_delete(model_name: str, engine_pool, global_settings) -> None:
    """Forget a deleted model's entry and settings, then re-discover."""
    from ..server import _select_default_model

    if engine_pool is None:
        return
    settings_manager = _get_settings_manager()
    pinned_models = []
    if settings_manager:
        pinned_models = settings_manager.get_pinned_model_ids()

    engine_pool._entries.pop(model_name, None)
    # Release the deleted model's persisted settings (including its alias)
    # so they can be reused by another model.
    if settings_manager:
        helper = settings_manager.get_settings(model_name).prefill_helper_node_id
        settings_manager.delete_settings(model_name)
        _release_unused_helper(settings_manager, helper)
    engine_pool.discover_models(
        [str(d) for d in global_settings.get_effective_model_dirs()],
        pinned_models,
    )
    if settings_manager:
        engine_pool.apply_settings_overrides(settings_manager)
    _select_default_model(engine_pool, had_models=True)
    logger.info("Model pool refreshed after deletion")


def _unlink_hf_cache_file(link: Path, repo_dir: Path) -> None:
    """Remove a snapshot link and its blob once no other link uses it."""
    blob = link.resolve()
    link.unlink(missing_ok=True)
    if not blob.is_relative_to(repo_dir / "blobs"):
        return
    for other in (repo_dir / "snapshots").rglob("*"):
        if other.is_symlink() and other.resolve() == blob:
            return
    blob.unlink(missing_ok=True)


async def _delete_gguf_model(entry, model_dirs: list[Path], engine_pool) -> None:
    """Delete one GGUF model's files; its folder goes with its last GGUF.

    Vision projectors stay while another GGUF in the folder pairs with them.
    """
    info = gguf.source_info(entry.model_path) or {}
    folder = Path(info.get("directory") or Path(entry.source_path).parent)
    if not any(
        folder.resolve().is_relative_to(model_dir.resolve())
        for model_dir in model_dirs
    ):
        raise HTTPException(status_code=400, detail="Invalid model name")
    names = info.get("source_parts") or [Path(entry.source_path).name]
    parts = [folder / name for name in names]

    hf_cache = entry.source_type == "hf_cache"
    # snapshots/<revision>/ inside models--Org--Name/
    repo_dir = folder.parent.parent if hf_cache else folder
    remaining = [
        model
        for model in gguf.find_models(folder)
        if model.path not in parts and model.model_id != entry.model_id
    ]
    if _hf_downloader is not None and not hf_cache:
        # The folder goes with its last GGUF, and with it every download
        # into it; otherwise only a download of these files stops.
        await _hf_downloader.cancel_download_for_dir(
            folder,
            (
                [part.relative_to(folder).as_posix() for part in parts]
                if remaining
                else None
            ),
        )
    if entry.model_id in engine_pool.get_loaded_model_ids():
        try:
            await engine_pool._unload_engine(entry.model_id)
            logger.info(f"Unloaded model '{entry.model_id}' before deletion")
        except Exception as e:
            logger.warning(f"Failed to unload model '{entry.model_id}': {e}")

    try:
        if hf_cache and not remaining:
            shutil.rmtree(repo_dir)
        elif hf_cache:
            for part in parts:
                _unlink_hf_cache_file(part, repo_dir)
        else:
            for part in parts:
                part.unlink(missing_ok=True)
            if not remaining:
                for projector in folder.glob("*.gguf"):
                    if gguf.file_kind(projector.name) == "mmproj":
                        projector.unlink(missing_ok=True)
                is_model_dir = any(
                    folder.resolve() == model_dir.resolve() for model_dir in model_dirs
                )
                if (
                    not is_model_dir
                    and not gguf.holds_checkpoint(folder)
                    and not any(folder.rglob("*.gguf"))
                ):
                    shutil.rmtree(folder)
                    parent = folder.parent
                    if (
                        all(parent.resolve() != d.resolve() for d in model_dirs)
                        and parent.exists()
                        and not any(parent.iterdir())
                    ):
                        parent.rmdir()
        deleted = ", ".join(map(str, parts))
        logger.info(f"Deleted GGUF model {entry.model_id}: {deleted}")
    except OSError as e:
        logger.error(f"Failed to delete GGUF model {entry.model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete model: {e}")
    shutil.rmtree(entry.model_path, ignore_errors=True)


# =============================================================================
# ModelScope Downloader API Routes
# =============================================================================


@router.get("/api/ms/status")
async def ms_status(is_admin: bool = Depends(require_admin)):
    """Check if ModelScope downloader is available."""
    return {"available": _ms_downloader is not None}


@router.post("/api/ms/download")
async def start_ms_download(
    request: MSDownloadRequest,
    is_admin: bool = Depends(require_admin),
):
    """Start downloading a model from ModelScope."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    try:
        task = await _ms_downloader.start_download(request.model_id, request.ms_token)
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/api/ms/tasks")
async def list_ms_tasks(is_admin: bool = Depends(require_admin)):
    """List all ModelScope download tasks."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    return {"tasks": _ms_downloader.get_tasks()}


@router.post("/api/ms/cancel/{task_id}")
async def cancel_ms_download(
    task_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Cancel an active ModelScope download."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    success = await _ms_downloader.cancel_download(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.post("/api/ms/retry/{task_id}")
async def retry_ms_download(
    task_id: str,
    request: MSRetryRequest = MSRetryRequest(),
    is_admin: bool = Depends(require_admin),
):
    """Retry a failed or cancelled ModelScope download."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    try:
        task = await _ms_downloader.retry_download(task_id, request.ms_token)
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/api/ms/task/{task_id}")
async def remove_ms_task(
    task_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Remove a completed, failed, or cancelled ModelScope task."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    success = _ms_downloader.remove_task(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


@router.get("/api/ms/recommended")
async def get_ms_recommended_models(
    mlx_only: bool = True,
    is_admin: bool = Depends(require_admin),
):
    """Get recommended models from ModelScope filtered by system memory."""
    if _ms_downloader is None:
        raise HTTPException(
            status_code=503, detail="ModelScope downloader not initialized"
        )

    memory_info = get_system_memory_info()
    max_memory = memory_info["total_bytes"] or 16 * 1024**3

    from .ms_downloader import MSDownloader

    try:
        result = await MSDownloader.get_recommended_models(
            max_memory_bytes=max_memory, result_limit=50, mlx_only=mlx_only
        )
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="ModelScope API request timed out. The service may be temporarily unavailable.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.get("/api/ms/search")
async def search_ms_models(
    q: str = "",
    sort: str = "trending",
    limit: int = 100,
    mlx_only: bool = True,
    is_admin: bool = Depends(require_admin),
):
    """Search ModelScope models by query."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")

    from .ms_downloader import MSDownloader

    try:
        result = await MSDownloader.search_models(
            query=q.strip(),
            sort=sort,
            limit=min(limit, 100),
            mlx_only=mlx_only,
        )
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="ModelScope API request timed out. The service may be temporarily unavailable.",
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.get("/api/ms/model-info")
async def get_ms_model_info(
    model_id: str = "",
    is_admin: bool = Depends(require_admin),
):
    """Get detailed model information from ModelScope."""
    if not model_id.strip():
        raise HTTPException(
            status_code=400, detail="Query parameter 'model_id' is required"
        )

    from .ms_downloader import MSDownloader

    try:
        result = await MSDownloader.get_model_info(model_id=model_id.strip())
        return result
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="ModelScope API request timed out. The service may be temporarily unavailable.",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        if "NotExistError" in type(e).__name__ or "404" in str(e):
            raise HTTPException(
                status_code=404, detail=f"Model '{model_id.strip()}' not found"
            )
        raise HTTPException(status_code=502, detail=str(e))


# =============================================================================
# Accuracy Benchmark API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


def _drop_idle_gpu_power_cap() -> None:
    # Benchmarks never take a GPU power cap. One still held for the release
    # delay after a capped request would throttle the start of the run.
    state = _get_server_state() if _get_server_state is not None else None
    limiter = getattr(state, "gpu_power_limiter", None)
    if limiter is not None:
        limiter.drop_idle_cap()


@router.post("/api/bench/accuracy/queue/add")
async def add_to_accuracy_queue(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    """Add a model to the accuracy benchmark queue and start if idle."""
    from .accuracy_benchmark import (
        AccuracyBenchmarkRequest,
        add_to_queue,
        get_queue_status,
        start_next_from_queue,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    from .ane_tuning import get_active_run as get_active_ane_tuning

    tuning_active = get_active_ane_tuning()
    if tuning_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"ANE tuning is already running "
                f"(tuning_id={tuning_active.tuning_id}, "
                f"model_id={tuning_active.request.model_id})."
            ),
        )

    from .context_benchmark import get_active_run as get_active_context_run

    context_active = get_active_context_run()
    if context_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A context benchmark is already running "
                f"(bench_id={context_active.bench_id}, "
                f"model_id={context_active.request.model_id})."
            ),
        )

    body = await request.json()
    try:
        bench_request = AccuracyBenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # External runs target a remote model — nothing to validate locally.
    if bench_request.external is None:
        entry = engine_pool.get_entry(bench_request.model_id)
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {bench_request.model_id}"
            )
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {bench_request.model_id} is not a supported model (type: {entry.model_type})",
            )
        throughput = get_active_throughput_run()
        if throughput is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"A throughput benchmark is already running "
                    f"(bench_id={throughput.bench_id}, "
                    f"model_id={throughput.request.model_id})."
                ),
            )
        if get_throughput_queue():
            raise HTTPException(
                status_code=409,
                detail="Throughput benchmarks are waiting in the queue.",
            )

    add_to_queue(bench_request)

    logger.info(
        f"Accuracy queue: added {bench_request.model_id} "
        f"benchmarks={list(bench_request.benchmarks.keys())}"
    )

    # Start processing if not already running (synchronous — sets bench_id immediately)
    _drop_idle_gpu_power_cap()
    start_next_from_queue(engine_pool)

    return get_queue_status()


@router.get("/api/bench/accuracy/queue/status")
async def get_accuracy_queue_status(
    is_admin: bool = Depends(require_admin),
):
    """Get accuracy benchmark queue status."""
    from .accuracy_benchmark import get_queue_status

    return get_queue_status()


@router.delete("/api/bench/accuracy/queue/{idx}")
async def remove_from_accuracy_queue(
    idx: int,
    is_admin: bool = Depends(require_admin),
):
    """Remove an item from the accuracy benchmark queue."""
    from .accuracy_benchmark import get_queue_status, remove_from_queue

    if not remove_from_queue(idx):
        raise HTTPException(status_code=404, detail=f"Queue index {idx} not found")

    return get_queue_status()


@router.get("/api/bench/accuracy/results")
async def get_accumulated_accuracy_results(
    is_admin: bool = Depends(require_admin),
):
    """Get all accumulated accuracy benchmark results."""
    from .accuracy_benchmark import get_accumulated_results, get_queue_status

    status = get_queue_status()
    return {
        "results": get_accumulated_results(),
        "running": status["running"],
        "current_model": status["current_model"],
        "current_bench_id": status["current_bench_id"],
    }


@router.post("/api/bench/accuracy/results/reset")
async def reset_accuracy_results(
    is_admin: bool = Depends(require_admin),
):
    """Clear all accumulated accuracy benchmark results."""
    from .accuracy_benchmark import reset_accumulated_results

    reset_accumulated_results()
    return {"status": "reset"}


@router.post("/api/bench/accuracy/cancel")
async def cancel_accuracy_queue(
    is_admin: bool = Depends(require_admin),
):
    """Cancel the current run and clear the queue."""
    from .accuracy_benchmark import cancel_queue

    await cancel_queue()
    return {"status": "cancelled"}


@router.get("/api/bench/accuracy/{bench_id}/stream")
async def stream_accuracy_benchmark(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Stream accuracy benchmark progress via Server-Sent Events."""
    import json

    from fastapi.responses import StreamingResponse

    from .accuracy_benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail=f"Accuracy benchmark not found: {bench_id}"
        )

    async def event_generator():
        # Replay-then-attach: every subscriber starts at offset 0 of the
        # run's event log and follows along live. Lets the HTML dashboard
        # recover its view on page refresh and lets multiple consumers
        # (e.g. browser + Swift app) share the same run.
        seen = 0
        try:
            while True:
                async with run.cond:
                    while seen >= len(run.events) and not run.terminal:
                        # Not wait_for: on 3.11 its child task can outlive a
                        # client disconnect and leave run.cond unbalanced.
                        try:
                            async with asyncio.timeout(60.0):
                                await run.cond.wait()
                        except TimeoutError:
                            break
                    new = list(run.events[seen:])
                    seen = len(run.events)
                    done = run.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# ANE Split Tuning API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


@router.post("/api/bench/ane-tune/start")
async def start_ane_tuning(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    """Tune the model’s ANE/GPU split without changing persisted settings."""
    from .accuracy_benchmark import get_queue_status
    from .ane_tuning import (
        ANETuningRequest,
        cleanup_old_runs,
        create_run,
        get_active_run,
        run_tuning,
    )
    from .benchmark import get_active_run as get_active_throughput_run
    from .context_benchmark import get_active_run as get_active_context_run

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    active = get_active_run()
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"ANE tuning is already running (tuning_id={active.tuning_id}, "
                f"model_id={active.request.model_id})."
            ),
        )
    throughput = get_active_throughput_run()
    if throughput is not None:
        raise HTTPException(
            status_code=409,
            detail=f"A throughput benchmark is already running ({throughput.bench_id}).",
        )
    if get_throughput_queue():
        raise HTTPException(
            status_code=409,
            detail="Throughput benchmarks are waiting in the queue.",
        )
    context = get_active_context_run()
    if context is not None:
        raise HTTPException(
            status_code=409,
            detail=f"A context benchmark is already running ({context.bench_id}).",
        )
    accuracy = get_queue_status()
    if accuracy.get("running"):
        raise HTTPException(
            status_code=409, detail="An accuracy benchmark is already running."
        )

    body = await request.json()
    try:
        tuning_request = ANETuningRequest(**body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entry = engine_pool.get_entry(tuning_request.model_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model not found: {tuning_request.model_id}"
        )
    if entry.model_type not in ("llm", "vlm", None):
        raise HTTPException(
            status_code=400,
            detail=f"Model {tuning_request.model_id} is not a supported language model",
        )
    manager = _get_settings_manager()
    if manager is not None and manager.get_settings(tuning_request.model_id).lora_adapter:
        raise HTTPException(
            status_code=400,
            detail="ANE prefill cannot run with a LoRA adapter; remove the adapter to tune.",
        )

    tuning_request.backend = "k2" if entry.config_model_type == "k2_horizon" else "qwen"
    cleanup_old_runs()
    run = create_run(tuning_request)
    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(run_tuning(run, engine_pool))
    return {"tuning_id": run.tuning_id, "status": "started", "total": run.total}


@router.get("/api/bench/ane-tune/{tuning_id}/results")
async def get_ane_tuning_results(
    tuning_id: str,
    is_admin: bool = Depends(require_admin),
):
    from .ane_tuning import get_run, run_snapshot

    run = get_run(tuning_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"ANE tuning not found: {tuning_id}")
    return run_snapshot(run)


@router.post("/api/bench/ane-tune/{tuning_id}/cancel")
async def cancel_ane_tuning(
    tuning_id: str,
    is_admin: bool = Depends(require_admin),
):
    from .ane_tuning import get_run

    run = get_run(tuning_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"ANE tuning not found: {tuning_id}")
    if run.status != "running":
        raise HTTPException(
            status_code=400, detail=f"ANE tuning is not running ({run.status})"
        )
    if run.phase == "cleaning_up":
        return {"status": "cleaning_up", "tuning_id": tuning_id}
    if run.task is not None and not run.task.done():
        run.task.cancel()
    return {"status": "cancelled", "tuning_id": tuning_id}


# =============================================================================
# Context Benchmark API Routes (MUST be before throughput {bench_id} routes)
# =============================================================================


@router.get("/api/bench/context/active")
async def get_active_context_benchmark(is_admin: bool = Depends(require_admin)):
    """Return the currently-running context benchmark, if any."""
    from .context_benchmark import get_active_run

    run = get_active_run()
    if run is None:
        return {"running": False, "bench_id": None, "model_id": None}
    return {
        "running": True,
        "bench_id": run.bench_id,
        "model_id": run.request.model_id,
        "target_tokens": run.request.target_tokens,
    }


@router.post("/api/bench/context/start")
async def start_context_benchmark(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    """Start a context window benchmark run.

    Rejects with 409 while any benchmark (context, throughput, accuracy)
    is running — they all unload/load models and would corrupt each
    other. Rejects with 400 when the memory guard is off: there is no
    admission boundary to measure and an unguarded probe prefill can
    genuinely exhaust the machine.
    """
    from .accuracy_benchmark import get_queue_status
    from .benchmark import get_active_run as get_active_throughput_run
    from .context_benchmark import (
        ContextBenchmarkRequest,
        cleanup_old_runs,
        create_run,
        get_active_run,
        run_context_benchmark,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    active = get_active_run()
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A context benchmark is already running "
                f"(bench_id={active.bench_id}, "
                f"model_id={active.request.model_id})."
            ),
        )
    throughput_active = get_active_throughput_run()
    if throughput_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A throughput benchmark is already running "
                f"(bench_id={throughput_active.bench_id}, "
                f"model_id={throughput_active.request.model_id})."
            ),
        )
    if get_throughput_queue():
        raise HTTPException(
            status_code=409,
            detail="Throughput benchmarks are waiting in the queue.",
        )
    from .ane_tuning import get_active_run as get_active_ane_tuning

    tuning_active = get_active_ane_tuning()
    if tuning_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"ANE tuning is already running (tuning_id={tuning_active.tuning_id}, "
                f"model_id={tuning_active.request.model_id})."
            ),
        )
    accuracy_status = get_queue_status()
    if accuracy_status.get("running"):
        raise HTTPException(
            status_code=409,
            detail=(
                f"An accuracy benchmark is already running "
                f"(model_id={accuracy_status.get('current_model')})."
            ),
        )

    from ..server import _server_state

    enforcer = getattr(_server_state, "process_memory_enforcer", None)
    final_ceiling = 0
    if enforcer is not None:
        try:
            final_ceiling = int(enforcer.get_final_ceiling())
        except Exception:
            final_ceiling = 0
    if final_ceiling <= 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Memory Guard is disabled. The context benchmark measures "
                "the guard's admission boundary, and probing without it can "
                "exhaust system memory. Enable Memory Guard and retry."
            ),
        )

    body = await request.json()
    try:
        bench_request = ContextBenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    entry = engine_pool.get_entry(bench_request.model_id)
    if entry is None:
        raise HTTPException(
            status_code=404, detail=f"Model not found: {bench_request.model_id}"
        )
    if entry.model_type not in ("llm", "vlm", None):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {bench_request.model_id} is not a supported model "
                f"(type: {entry.model_type})"
            ),
        )

    cleanup_old_runs()
    run = create_run(bench_request)
    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(run_context_benchmark(run, engine_pool))

    logger.info(
        f"Context benchmark started: {run.bench_id} "
        f"model={bench_request.model_id} target={bench_request.target_tokens}"
    )

    return {
        "bench_id": run.bench_id,
        "status": "started",
        "target_tokens": bench_request.target_tokens,
    }


@router.get("/api/bench/context/{bench_id}/stream")
async def stream_context_benchmark(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Stream context benchmark progress via Server-Sent Events."""
    import json

    from fastapi.responses import StreamingResponse

    from .context_benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail=f"Benchmark not found: {bench_id}"
        )

    async def event_generator():
        # Replay-then-attach, same shape as the throughput bench stream.
        # Terminal events here are `done` and `error`.
        seen = 0
        try:
            while True:
                async with run.cond:
                    while seen >= len(run.events) and not run.terminal:
                        # Not wait_for: on 3.11 its child task can outlive a
                        # client disconnect and leave run.cond unbalanced.
                        try:
                            async with asyncio.timeout(60.0):
                                await run.cond.wait()
                        except TimeoutError:
                            break
                    new = list(run.events[seen:])
                    seen = len(run.events)
                    done = run.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/bench/context/{bench_id}/cancel")
async def cancel_context_benchmark(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Cancel a running context benchmark."""
    from .context_benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail=f"Benchmark not found: {bench_id}"
        )

    if run.status != "running":
        raise HTTPException(
            status_code=400,
            detail=f"Benchmark is not running (status: {run.status})",
        )

    if run.task and not run.task.done():
        run.task.cancel()

    return {"status": "cancelled", "bench_id": bench_id}


@router.get("/api/bench/context/{bench_id}/results")
async def get_context_benchmark_results(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Get status and result of a context benchmark (REST poll surface)."""
    from .context_benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(
            status_code=404, detail=f"Benchmark not found: {bench_id}"
        )

    return {
        "bench_id": run.bench_id,
        "status": run.status,
        "phase": run.phase,
        "progress": run.progress,
        "message": run.message,
        "result": run.result,
        "error": run.error_message if run.error_message else None,
    }


# =============================================================================
# Benchmark API Routes (Throughput)
# =============================================================================


@router.get("/api/bench/active")
async def get_active_benchmark(is_admin: bool = Depends(require_admin)):
    """Return the currently-running throughput benchmark and the queue.

    Symmetric to `/api/bench/accuracy/queue/status` — lets a fresh page
    load or a second tab discover an in-flight run so it can attach to
    the SSE stream. Combined with the replay-on-subscribe stream this
    is what makes the multi-tab + page-refresh story actually work.
    """
    from .benchmark import get_active_run, get_queue

    run = get_active_run()
    if run is None:
        return {
            "running": False,
            "bench_id": None,
            "model_id": None,
            "context_profile": None,
            "queue": get_queue(),
        }
    return {
        "running": True,
        "queue": get_queue(),
        "queue_id": run.queue_id,
        "bench_id": run.bench_id,
        "model_id": run.request.model_id,
        "context_profile": run.request.context_profile.value,
        "force_lm_engine": run.request.force_lm_engine,
        "hold_other_requests": run.request.hold_other_requests,
        # Reconnecting tabs need this to restore the disabled-dropdown UI
        # state. Never expose base_url/api_key here — model_id already
        # carries the external model name.
        "external": run.request.external is not None,
    }


@router.post("/api/bench/start")
async def start_benchmark(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    """Start a benchmark run, or queue it behind the running one.

    Validates the model, creates a benchmark run, and starts it
    as an asyncio background task. Two concurrent runs on the same
    engine produce mutually-corrupted measurements, so a request that
    arrives while a throughput bench is running waits in the queue.
    """
    from .benchmark import (
        BenchmarkRequest,
        add_to_queue,
        cleanup_old_runs,
        create_run,
        get_active_run,
        get_queue,
        queue_busy,
        run_queue,
    )

    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    from .context_benchmark import get_active_run as get_active_context_run

    context_active = get_active_context_run()
    if context_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A context benchmark is already running "
                f"(bench_id={context_active.bench_id}, "
                f"model_id={context_active.request.model_id})."
            ),
        )

    from .ane_tuning import get_active_run as get_active_ane_tuning

    tuning_active = get_active_ane_tuning()
    if tuning_active is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"ANE tuning is already running (tuning_id={tuning_active.tuning_id}, "
                f"model_id={tuning_active.request.model_id})."
            ),
        )

    body = await request.json()
    try:
        bench_request = BenchmarkRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Validate model exists and is an LLM. External runs target a remote
    # model — nothing to validate locally.
    if bench_request.external is None:
        entry = engine_pool.get_entry(bench_request.model_id)
        if entry is None:
            raise HTTPException(
                status_code=404, detail=f"Model not found: {bench_request.model_id}"
            )
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {bench_request.model_id} is not a supported model (type: {entry.model_type})",
            )
        from .accuracy_benchmark import get_queue_status

        accuracy_status = get_queue_status()
        if accuracy_status["running"]:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"An accuracy benchmark is already running "
                    f"(model_id={accuracy_status['current_model']})."
                ),
            )

    if queue_busy() or get_active_run() is not None:
        queue_id = add_to_queue(bench_request)
        return {
            "status": "queued",
            "queue_id": queue_id,
            "queue": get_queue(),
        }

    # Cleanup old runs
    cleanup_old_runs()

    # Create and start the benchmark
    run = create_run(bench_request)
    total_tests = len(bench_request.prompt_lengths) + len(bench_request.batch_sizes) * 2

    _drop_idle_gpu_power_cap()
    run.task = asyncio.create_task(
        run_queue(run, engine_pool, on_start=_drop_idle_gpu_power_cap)
    )

    logger.info(
        f"Benchmark started: {run.bench_id} model={bench_request.model_id} "
        f"tests={total_tests}"
    )

    return {
        "bench_id": run.bench_id,
        "status": "started",
        "total_tests": total_tests,
    }


@router.delete("/api/bench/queue/{queue_id}")
async def remove_from_benchmark_queue(
    queue_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Remove a request from the throughput benchmark queue by its id."""
    from .benchmark import get_queue, remove_from_queue

    if not remove_from_queue(queue_id):
        raise HTTPException(
            status_code=404, detail=f"Queue entry {queue_id} not found"
        )
    return {"queue": get_queue()}


@router.get("/api/bench/{bench_id}/stream")
async def stream_benchmark(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Stream benchmark progress via Server-Sent Events."""
    import json

    from fastapi.responses import StreamingResponse

    from .benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Benchmark not found: {bench_id}")

    async def event_generator():
        # Replay-then-attach: see /api/bench/accuracy/{id}/stream for the
        # full rationale. The bench stream's terminal events are
        # `upload_done` and `error` — `done` only marks the boundary
        # between tests and upload.
        seen = 0
        try:
            while True:
                async with run.cond:
                    while seen >= len(run.events) and not run.terminal:
                        # Not wait_for: on 3.11 its child task can outlive a
                        # client disconnect and leave run.cond unbalanced.
                        try:
                            async with asyncio.timeout(60.0):
                                await run.cond.wait()
                        except TimeoutError:
                            break
                    new = list(run.events[seen:])
                    seen = len(run.events)
                    done = run.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/bench/{bench_id}/cancel")
async def cancel_benchmark(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Cancel a running benchmark and clear the queue behind it."""
    from .benchmark import clear_queue, get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Benchmark not found: {bench_id}")

    uploading = run.task is not None and not run.task.done()
    if run.status == "completed" and uploading and get_active_throughput_run() is None:
        clear_queue()
        return {"status": "cancelled", "bench_id": bench_id}

    if run.status != "running":
        raise HTTPException(
            status_code=400,
            detail=f"Benchmark is not running (status: {run.status})",
        )

    clear_queue()
    if run.task and not run.task.done():
        run.task.cancel()

    return {"status": "cancelled", "bench_id": bench_id}


@router.get("/api/bench/{bench_id}/results")
async def get_benchmark_results(
    bench_id: str,
    is_admin: bool = Depends(require_admin),
):
    """Get results from a completed benchmark."""
    from .benchmark import get_run

    run = get_run(bench_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Benchmark not found: {bench_id}")

    return {
        "bench_id": run.bench_id,
        "status": run.status,
        "context_profile": run.request.context_profile.value,
        "results": run.results,
        "error": run.error_message if run.error_message else None,
        "upload_state": run.upload_state,
    }


def _local_device_info() -> dict:
    """Chip, variant, memory and GPU cores in the shape omlx.ai matches on."""
    chip_name, chip_variant = parse_chip_info(get_chip_name())
    return {
        "chip_name": chip_name,
        "chip_variant": chip_variant,
        "memory_gb": round(get_total_memory_gb()),
        "gpu_cores": get_gpu_core_count(),
    }


@router.get("/api/device-info")
async def get_device_info(
    is_admin: bool = Depends(require_admin),
):
    """Get device hardware info and owner_hash for omlx.ai integration."""
    device = await asyncio.to_thread(_local_device_info)
    owner_hash = None
    io_uuid = get_io_platform_uuid()
    if io_uuid:
        full_hash = compute_owner_hash(
            io_uuid, device["chip_name"], device["gpu_cores"], device["memory_gb"]
        )
        owner_hash = full_hash[:-1]  # Strip verify character for URL
    return {**device, "owner_hash": owner_hash}


# =============================================================================
# Update Check
# =============================================================================

_update_cache: dict[str, dict[str, Any]] = {}
_update_cache_time: dict[str, float] = {}
_UPDATE_CACHE_TTL = 3600  # 1 hour
_UPDATE_PREFS_PATH = (
    Path.home() / "Library" / "Application Support" / "oMLX" / "update-prefs.json"
)


def _read_update_channel() -> str:
    try:
        data = json.loads(_UPDATE_PREFS_PATH.read_text())
    except Exception:
        return "stable"
    return normalize_update_channel(data.get("channel"))


@router.get("/api/update-check")
async def check_update(
    is_admin: bool = Depends(require_admin),
):
    """Check GitHub Releases for newer oMLX version (cached 24h)."""
    global _update_cache, _update_cache_time

    now = time.time()
    channel = effective_update_channel(_read_update_channel(), _omlx_version)

    if not isinstance(_update_cache, dict) or _update_cache is None:
        _update_cache = {}
    if not isinstance(_update_cache_time, dict) or _update_cache_time is None:
        _update_cache_time = {}

    cached = _update_cache.get(channel)
    cached_time = _update_cache_time.get(channel, 0.0)
    if cached is not None and now - cached_time < _UPDATE_CACHE_TTL:
        return cached

    no_update = {
        "update_available": False,
        "latest_version": None,
        "release_url": None,
        "update_channel": channel,
    }

    try:
        # Use the releases list (not /releases/latest) and filter by the
        # user's update channel. GitHub's prerelease flag has historically
        # been unreliable for rc/dev tags, so release_check validates tags too.
        page_size = 20
        page = 1
        while True:
            resp = await asyncio.to_thread(
                requests.get,
                "https://api.github.com/repos/jundot/omlx/releases",
                params={"per_page": page_size, "page": page},
                timeout=5,
            )
            if resp.status_code != 200:
                _update_cache[channel] = no_update
                _update_cache_time[channel] = now
                return _update_cache[channel]

            releases = resp.json()
            data = select_latest_release(releases, channel=channel)
            if data is not None:
                break
            if len(releases) < page_size:
                _update_cache[channel] = no_update
                _update_cache_time[channel] = now
                return _update_cache[channel]
            page += 1

        latest = data["tag_name"].lstrip("v")

        try:
            from packaging.version import Version

            update_available = Version(latest) > Version(_omlx_version)
        except Exception:
            update_available = False

        if update_available:
            _update_cache[channel] = {
                "update_available": True,
                "latest_version": latest,
                "release_url": data.get("html_url"),
                "update_channel": channel,
            }
        else:
            _update_cache[channel] = no_update

        _update_cache_time[channel] = now
    except Exception:
        _update_cache[channel] = no_update
        _update_cache_time[channel] = now

    return _update_cache[channel]


# =============================================================================
# oQ Quantization API Routes
# =============================================================================


@router.get("/api/oq/models")
async def list_oq_models(is_admin: bool = Depends(require_admin)):
    """List non-quantized models available for oQ quantization."""
    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    source_models, all_models = await _oq_manager.list_quantizable_models()
    return {"models": source_models, "all_models": all_models}


@router.get("/api/oq/estimate")
async def estimate_oq(
    model_path: str,
    oq_level: float,
    preserve_mtp: bool = False,
    preserve_ngram_table: bool = False,
    text_only: bool = False,
    dtype: str = "bfloat16",
    mtp_assistant_model_path: str = "",
    is_admin: bool = Depends(require_admin),
):
    """Estimate effective bpw and output size for a model at given oQ level."""
    from ..oq import estimate_bpw_and_size

    try:
        result = await asyncio.to_thread(
            estimate_bpw_and_size,
            model_path,
            oq_level,
            preserve_mtp=preserve_mtp,
            preserve_ngram_table=preserve_ngram_table,
            text_only=text_only,
            dtype=dtype,
            mtp_assistant_model_path=mtp_assistant_model_path,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/api/oq/start")
async def start_oq_quantization(
    request: OQStartRequest,
    is_admin: bool = Depends(require_admin),
):
    """Start an oQ quantization task."""
    from ..oq import OQ_LEVELS

    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    if request.oq_level not in OQ_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid oQ level. Must be one of {sorted(OQ_LEVELS)}",
        )
    if request.dtype not in ("bfloat16", "float16"):
        raise HTTPException(
            status_code=400,
            detail="Invalid dtype. Must be 'bfloat16' or 'float16'",
        )
    if request.enhanced:
        if not 1 <= request.imatrix_num_samples <= 4096:
            raise HTTPException(
                status_code=400,
                detail="Invalid imatrix_num_samples. Must be between 1 and 4096.",
            )
        if not 64 <= request.imatrix_seq_length <= 8192:
            raise HTTPException(
                status_code=400,
                detail="Invalid imatrix_seq_length. Must be between 64 and 8192.",
            )
    is_paro, _ = _paroquant_compat_for_model({"model_path": request.model_path})
    if is_paro:
        raise HTTPException(
            status_code=400,
            detail=(
                "Model is already quantized with paroquant; "
                "oQ re-quantization is not supported"
            ),
        )
    settings_manager = _get_settings_manager()
    source = Path(request.model_path).resolve()
    trust_remote_code = any(
        settings_manager.get_settings(model_id).trust_remote_code
        for model_id, entry in _get_engine_pool()._entries.items()
        if Path(entry.model_path).resolve() == source
    )
    try:
        task = await _oq_manager.start_quantization(
            model_path=request.model_path,
            oq_level=request.oq_level,
            group_size=request.group_size,
            sensitivity_model_path=request.sensitivity_model_path,
            text_only=request.text_only,
            dtype=request.dtype,
            preserve_mtp=request.preserve_mtp,
            auto_proxy_sensitivity=request.auto_proxy_sensitivity,
            enhanced=request.enhanced,
            imatrix_cache_path=request.imatrix_cache_path,
            imatrix_reuse_cache=request.imatrix_reuse_cache,
            imatrix_strict=request.imatrix_strict,
            imatrix_num_samples=request.imatrix_num_samples,
            imatrix_seq_length=request.imatrix_seq_length,
            mtp_assistant_model_path=request.mtp_assistant_model_path,
            preserve_ngram_table=request.preserve_ngram_table,
            hadamard=request.hadamard,
            search_helpers=tuple(request.search_helpers),
            trust_remote_code=trust_remote_code,
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/oq/search-helpers")
async def list_oq_search_helpers(is_admin: bool = Depends(require_admin)):
    """Paired CUDA helpers and whether each can share the oQh trellis search now."""
    return {"helpers": await asyncio.to_thread(remote_search.helpers)}


@router.get("/api/oq/tasks")
async def list_oq_tasks(is_admin: bool = Depends(require_admin)):
    """List all quantization tasks."""
    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    return {"tasks": _oq_manager.get_tasks()}


@router.post("/api/oq/cancel/{task_id}")
async def cancel_oq_task(task_id: str, is_admin: bool = Depends(require_admin)):
    """Cancel an active quantization task."""
    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    success = await _oq_manager.cancel_quantization(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.delete("/api/oq/task/{task_id}")
async def remove_oq_task(task_id: str, is_admin: bool = Depends(require_admin)):
    """Remove a completed/failed/cancelled task."""
    if _oq_manager is None:
        raise HTTPException(status_code=503, detail="oQ quantizer not initialized")
    success = _oq_manager.remove_task(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}


# =============================================================================
# HuggingFace Upload Endpoints
# =============================================================================


@router.post("/api/upload/validate-token")
async def validate_upload_token(
    request: HFValidateTokenRequest,
    is_admin: bool = Depends(require_admin),
):
    """Validate a HuggingFace token and return user info."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    try:
        result = await _hf_uploader.validate_token(request.hf_token or None)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/upload/oq-models")
async def list_upload_oq_models(is_admin: bool = Depends(require_admin)):
    """List local oQ models available for upload."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    oq_models = await _hf_uploader.list_oq_models()
    all_models = await _hf_uploader.list_all_models()
    return {"oq_models": oq_models, "all_models": all_models}


@router.post("/api/upload/start")
async def start_upload(
    request: HFUploadRequest,
    is_admin: bool = Depends(require_admin),
):
    """Start an upload task to HuggingFace Hub."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    try:
        task = await _hf_uploader.start_upload(
            model_path=request.model_path,
            repo_id=request.repo_id,
            token=request.hf_token or None,
            readme_source_path=request.readme_source_path,
            auto_readme=request.auto_readme,
            redownload_notice=request.redownload_notice,
            private=request.private,
        )
        return {"success": True, "task": task.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/upload/tasks")
async def list_upload_tasks(is_admin: bool = Depends(require_admin)):
    """List all upload tasks."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    return {"tasks": _hf_uploader.get_tasks()}


@router.post("/api/upload/cancel/{task_id}")
async def cancel_upload_task(task_id: str, is_admin: bool = Depends(require_admin)):
    """Cancel an active or pending upload task."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    success = await _hf_uploader.cancel_upload(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or not cancellable")
    return {"success": True}


@router.delete("/api/upload/task/{task_id}")
async def remove_upload_task(task_id: str, is_admin: bool = Depends(require_admin)):
    """Remove a completed/failed/cancelled upload task."""
    if _hf_uploader is None:
        raise HTTPException(status_code=503, detail="HF Uploader not initialized")
    success = _hf_uploader.remove_task(task_id)
    if not success:
        raise HTTPException(status_code=404, detail="Task not found or still active")
    return {"success": True}
