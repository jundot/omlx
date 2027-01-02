# SPDX-License-Identifier: Apache-2.0
"""
OpenAI-compatible API server for oMLX.

This module provides a FastAPI server that exposes an OpenAI-compatible
API for LLM inference using MLX on Apple Silicon.

Features:
- Multi-model serving with LRU-based memory management
- Continuous batching for high throughput
- Paged KV cache with prefix sharing
- OpenAI-compatible chat/completions API
- Anthropic Messages API compatibility
- Streaming responses
- MCP (Model Context Protocol) tool integration
- Tool calling (Qwen/Llama formats)
- Structured output (JSON schema validation)

Usage:
    # Multi-model serving
    omlx serve --model-dir /path/to/models --max-model-memory 32GB

    # With pinned models
    omlx serve --model-dir /path/to/models --max-model-memory 48GB --pin llama-3b,qwen-7b

    # With MCP tools
    omlx serve --model-dir /path/to/models --max-model-memory 32GB --mcp-config mcp.json

The server provides:
    - POST /v1/completions - Text completions
    - POST /v1/chat/completions - Chat completions
    - POST /v1/messages - Anthropic Messages API
    - POST /v1/responses - OpenAI Responses API (Codex compatibility)
    - GET /v1/models - List available models (with load status)
    - GET /health - Health check
    - GET /v1/mcp/tools - List MCP tools
    - GET /v1/mcp/servers - MCP server status
    - POST /v1/mcp/execute - Execute MCP tool
"""

import argparse
import asyncio
import copy
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Optional, Union
from urllib.parse import quote

import anyio
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi import Request as FastAPIRequest
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from omlx._version import __version__

from .adapter.gemma4 import blank_tool_call_whitespace, extract_gemma4_messages
from .api.anthropic_models import (
    MessagesRequest as AnthropicMessagesRequest,
)
from .api.anthropic_models import (
    TokenCountRequest,
    TokenCountResponse,
)
from .api.anthropic_utils import (
    convert_anthropic_to_internal,
    convert_anthropic_to_internal_harmony,
    convert_anthropic_tools_to_internal,
    convert_internal_to_anthropic_response,
    create_content_block_start_event,
    create_content_block_stop_event,
    create_error_event,
    create_input_json_delta_event,
    create_message_delta_event,
    create_message_start_event,
    create_message_stop_event,
    create_text_delta_event,
    create_thinking_delta_event,
    is_auto_mode_classifier_request,
    map_finish_reason_to_stop_reason,
    request_has_cache_control,
)
from .api.anthropic_web_search import maybe_handle_anthropic_web_search
from .api.body_limit import RequestBodySizeLimitMiddleware
from .api.embedding_models import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)
from .api.embedding_utils import (
    encode_embedding_base64,
    find_non_finite_embeddings,
    normalize_embedding_items,
    normalize_input,
    resolve_embedding_prompt,
    truncate_embedding,
)
from .api.grammar import (
    JSON_CONTAINER_SCHEMA,
    compile_mistral5_grammar,
    compile_prefilled_think_grammar,
    with_search_patterns,
    with_tool_call_alternative,
)
from .api.markitdown import (
    MARKITDOWN_MODEL_ID,
    MarkItDownRequestError,
    convert_messages_to_markdown_async,
    is_markitdown_model,
    markitdown_model_visible,
    preprocess_markitdown_file_parts_async,
    request_has_file_parts,
    stream_messages_to_markdown_async,
)

# Import from new modular API
from .api.openai_models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    ClaudeTierModelInfo,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionTokensDetails,
    DetokenizeRequest,
    DetokenizeResponse,
    ModelInfo,
    ModelsResponse,
    PromptTokensDetails,
    TokenizeChatRequest,
    TokenizeRequest,
    TokenizeResponse,
    TopLogprob,
    Usage,
)
from .api.parser_tool_calls import (
    convert_parser_tool_calls as _convert_parser_tool_calls,
)
from .api.rerank_models import (
    RerankRequest,
    RerankResponse,
    RerankResult,
    RerankUsage,
)
from .api.responses_models import (
    OutputItem,
    ResponseObject,
    ResponsesRequest,
)
from .api.responses_utils import (
    ResponseStateCorruptError,
    ResponseStateNotFoundError,
    ResponseStore,
    apply_namespace_tool_aliases,
    build_function_call_output_item,
    build_message_output_item,
    build_reasoning_output_item,
    build_response_store_record,
    build_response_usage,
    convert_responses_input_to_messages,
    convert_responses_tools,
    format_sse_event,
    normalize_response_output_to_messages,
    resolve_additional_tools,
    split_namespace_tool_name,
)
from .api.decisions import (
    READOUT_TEMPLATE_KWARGS,
    DecisionsRequestError,
    decide,
    decisions_request,
    from_systemone,
    systemone_answers,
    to_systemone,
)
from .api.decisions_models import DecisionRequest
from .api.systemone_models import SystemOneRequest
from .api.thinking import (
    ThinkingParser,
    extract_thinking,
    leading_thinking_only,
    prompt_opens_thinking,
)
from .api.tool_calling import (
    ToolCallExtraction,
    ToolCallStreamSegment,
    ToolCallStreamFilter,
    build_json_system_prompt,
    convert_tools_for_template,
    enrich_tool_params_for_gemma4,
    extract_thinking_outside_calls,
    extract_tool_calls_with_thinking,
    mask_call_think_tags,
    parse_json_output,
    parse_qwen_tool_calls,
    restore_gemma4_param_names,
    sanitize_tool_call_markup,
)
from .api.utils import (
    clean_special_tokens,
    detect_and_strip_partial,
    extract_multimodal_content,
    extract_text_content,
    find_lone_surrogate,
    has_nonleading_system_message,
    merge_reasoning_effort_chat_template_kwargs,
    prepare_system_messages_for_template,
    cache_reasoning_output,
    uses_native_reasoning_content,
)
from .custom_kernels.quant_matmul.fast import mlx_lacks_nax_kernels
from .engine import BaseEngine, BatchedEngine, GenerationOutput, VLMBatchedEngine
from .engine.distributed import DistributedInferenceError
from .engine.vlm import MINIMAX_M3_MODEL_TYPES, _apply_qwen4_moe_reasoning_mode
from .engine.embedding import EmbeddingEngine
from .engine.reranker import RerankerEngine
from .engine.splash import SplashEngine
from .engine.decision import DecisionEngine
from .engine_pool import (
    CLAUDE_DESKTOP_TIER_FAMILY,
    EnginePool,
    build_claude_tier_aliases,
)
from .exceptions import (
    DecodeMemoryExceededError,
    EnginePoolError,
    InsufficientMemoryError,
    InvalidRequestError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
    PrefillMemoryAbortedError,
    PrefillMemoryExceededError,
    RequestAbortedError,
    SchedulerQueueFullError,
)
from .model_settings import (
    ModelSettings,
    forced_ct_keys,
    merge_chat_template_kwargs,
    merge_chat_template_request_kwargs,
    specprefill_draft,
)
from .models.decision import DecisionContextLengthError, DecisionRequestError
from .adapter.muse_glimmer import (
    MUSE_GLIMMER_MODEL_TYPES,
    compile_muse_glimmer_grammar,
)
from .patches.inkling2 import INKLING2_MODEL_TYPES
from .patches.inkling2.grammar import compile_answer_grammar
from .patches.specprefill import DEFAULT_KEEP_RATE, DEFAULT_THRESHOLD
from .prefill_helper.routes import router as prefill_helper_router
from .prefill_helper.routes import set_engine_pool_getter as set_prefill_helper_pool
from .prefill_progress import get_prefill_tracker
from .server_metrics import get_server_metrics, reset_server_metrics
from .settings import create_model_dir
from .utils import gpu_power, macos_say
from .utils.model_loading import dflash_batched_supported, dflash_draft_for
from .utils.network import is_loopback_bind
from .utils.tokenizer import resolve_vocab_size

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Security bearer for API key authentication
security = HTTPBearer(auto_error=False)


# =============================================================================
# Server State
# =============================================================================


class EngineType(Enum):
    """Type of engine to retrieve."""

    LLM = "llm"
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    DECISION = "decision"


@dataclass
class SamplingDefaults:
    """Default sampling parameters."""

    # Fallback context length used by ``get_max_context_window`` only
    # when neither a per-model override nor a model-config-discovered
    # native context length is available. Setting this does NOT cap
    # models that declare their own context — use
    # ``max_context_window_policy`` for the operator-policy cap.
    max_context_window: int = 32768
    # Optional operator policy cap. When set, models whose native
    # context length is discovered get ``min(native, policy)``. Per-model
    # overrides and the fallback default above are not affected — those
    # represent explicit choices that the policy cannot override
    # without surprising migration semantics for existing
    # ``settings.json`` files.
    max_context_window_policy: int | None = None
    max_tokens: int = 32768
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0
    force_sampling: bool = False


@dataclass
class ServerState:
    """
    Encapsulated server state.

    This class holds all global state for the server, making it easier
    to manage and test.
    """

    engine_pool: Optional[EnginePool] = None
    default_model: Optional[str] = None
    mcp_manager: Optional[object] = None
    sampling: SamplingDefaults = field(default_factory=SamplingDefaults)
    api_key: Optional[str] = None
    # Bind address snapshot for security checks. Unlike GlobalSettings.server.host,
    # this remains unchanged until the process restarts on the new address.
    bind_host: str | None = None
    settings_manager: Optional[object] = None  # ModelSettingsManager
    global_settings: Optional[object] = None  # GlobalSettings
    hf_downloader: Optional[object] = None  # HFDownloader
    ms_downloader: Optional[object] = None  # MSDownloader
    process_memory_enforcer: Optional[object] = None  # ProcessMemoryEnforcer
    gpu_power_limiter: Optional[gpu_power.GpuPowerLimiter] = None
    responses_store: ResponseStore = field(default_factory=ResponseStore)
    oq_manager: Optional[object] = None  # OQManager
    hf_uploader: Optional[object] = None  # HFUploader
    # False while the startup pinned-model preload is still running.
    # /health returns 503 with status "loading" until it flips to True so
    # port watchdogs see liveness instead of a closed port (#2184).
    pinned_preload_complete: bool = True
    # Snapshot at init_server(). Settings may be edited while this process is
    # running, but routes, navigation, and Bonjour switch together on restart.
    distributed_inference_enabled: bool = False


# Global server state instance
_server_state: ServerState = ServerState()


def get_server_state() -> ServerState:
    """Get the global server state."""
    return _server_state


def get_engine_pool() -> EnginePool:
    """Get the engine pool, raising error if not initialized."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return _server_state.engine_pool


def get_mcp_manager():
    """Get the MCP manager instance (may be None)."""
    return _server_state.mcp_manager


def mcp_tools_exposed() -> bool:
    """Whether backend MCP tools are exposed to clients.

    Controlled by the dashboard toggle (Settings > Global Settings > MCP).
    Defaults to True (backward compatible) when global settings are
    unavailable, e.g. when MCP was started via env var/CLI without a
    settings file.
    """
    gs = _server_state.global_settings
    if gs is None:
        return True
    return bool(getattr(gs.mcp, "expose_tools", True))


def _accepts_requests_without_key() -> bool:
    global_settings = _server_state.global_settings
    configured_host = getattr(
        getattr(global_settings, "server", None), "host", None
    )
    if not isinstance(configured_host, str):
        configured_host = None
    bind_host = getattr(_server_state, "bind_host", None)
    active_host = bind_host if isinstance(bind_host, str) else configured_host
    if not (active_host is None or is_loopback_bind(active_host)):
        return False
    return _server_state.api_key is None or (
        global_settings is not None and global_settings.auth.skip_api_key_verification
    )


async def verify_api_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """Verify API key unless an explicitly loopback-only server allows no auth.

    Checks the provided Bearer token against the main API key and all sub keys.
    Also accepts the x-api-key header as a fallback (Anthropic SDK compatibility).
    """
    if _accepts_requests_without_key():
        return True
    return _verify_presented_key(request, credentials)


def _verify_presented_key(
    request: FastAPIRequest, credentials: HTTPAuthorizationCredentials | None
) -> bool:
    if _server_state.api_key is None:
        raise HTTPException(status_code=401, detail="API key required")

    global_settings = _server_state.global_settings
    if credentials is not None:
        api_key_value = credentials.credentials
    else:
        api_key_value = request.headers.get("x-api-key")
        if api_key_value is None:
            raise HTTPException(status_code=401, detail="API key required")

    sub_keys = (
        global_settings.auth.sub_keys
        if global_settings is not None
        else []
    )
    if not check_api_key(
        request,
        lambda: verify_any_api_key(api_key_value, _server_state.api_key, sub_keys),
    ):
        logger.warning("Rejected API key (fp=%s)", fingerprint_key(api_key_value))
        raise HTTPException(status_code=401, detail="Invalid API key")

    return True


def allows_unauthenticated_inference() -> bool:
    settings = _server_state.global_settings
    return (
        settings is not None
        and settings.auth.allow_unauthenticated_inference is True
    )


async def verify_inference_api_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    """Allow the manual inference opt-in without changing management auth."""
    if allows_unauthenticated_inference():
        return True
    return await verify_api_key(request, credentials)


async def verify_tool_api_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    if is_other_site_page(request):
        return _verify_presented_key(request, credentials)
    return await verify_inference_api_key(request, credentials)


async def verify_mcp_api_key(
    request: FastAPIRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> bool:
    if _accepts_requests_without_key() and not is_local_origin(request):
        return _verify_presented_key(request, credentials)
    return await verify_tool_api_key(request, credentials)


def distributed_inference_enabled() -> bool:
    """Whether the experimental distributed surface is exposed this run."""

    return _server_state.distributed_inference_enabled


async def require_distributed_inference_enabled() -> bool:
    """Hide the experimental cluster surface until explicitly enabled."""

    if not distributed_inference_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    return True


def _reset_boundary_snapshots_for_server() -> None:
    """Reset ephemeral boundary snapshots at server lifecycle boundaries."""
    engine_pool = _server_state.engine_pool
    if engine_pool is None:
        return

    scheduler_config = getattr(engine_pool, "_scheduler_config", None)
    cache_dir = getattr(scheduler_config, "paged_ssd_cache_dir", None)
    if not cache_dir:
        return

    try:
        from .cache.boundary_snapshot_store import reset_boundary_snapshot_root

        reset_boundary_snapshot_root(Path(cache_dir))
    except Exception as exc:  # pragma: no cover - best-effort cleanup
        logger.warning("Failed to reset boundary snapshot directory: %s", exc)


def _remove_legacy_ced_ssd_cache_for_server() -> None:
    """Remove the retired DeepSeek V4.1 CED SSD cache directory."""
    engine_pool = _server_state.engine_pool
    if engine_pool is None:
        return

    scheduler_config = getattr(engine_pool, "_scheduler_config", None)
    cache_dir = getattr(scheduler_config, "paged_ssd_cache_dir", None)
    if not cache_dir:
        return

    # Older versions kept CED prefill blocks here under a separate size budget.
    legacy_dir = Path(cache_dir) / "deepseek_v41_ced_v1"
    if legacy_dir.is_symlink() or not legacy_dir.is_dir():
        return
    try:
        shutil.rmtree(legacy_dir)
    except OSError as exc:
        logger.warning("Failed to remove legacy CED SSD cache %s: %s", legacy_dir, exc)
        return
    logger.info("Removed legacy CED SSD cache directory: %s", legacy_dir)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan for startup/shutdown events."""
    from .cluster.discovery import BonjourPublisher

    bonjour_publisher = None
    bonjour_task = None
    # Startup: Auto-populate server aliases for the admin dashboard
    # so users get sensible hostname/IP options for API URL hints
    # without manual configuration. Only runs when the persisted list
    # is empty so user-curated aliases are never overwritten.
    if (
        _server_state.global_settings is not None
        and not _server_state.global_settings.server.server_aliases
    ):
        try:
            from .utils.network import detect_server_aliases

            detected = detect_server_aliases(
                host=_server_state.global_settings.server.host
            )
            if detected:
                _server_state.global_settings.server.server_aliases = detected
                try:
                    _server_state.global_settings.save()
                except Exception as save_exc:  # pragma: no cover - filesystem race
                    logger.warning(
                        "Auto-detected server aliases but could not persist: %s",
                        save_exc,
                    )
                logger.info("Auto-detected server aliases: %s", detected)
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("Server alias auto-detection failed: %s", exc)

    _reset_boundary_snapshots_for_server()
    _remove_legacy_ced_ssd_cache_for_server()

    # Reap distributed ranks orphaned by a crashed previous coordinator
    # (G8): all teardown used to live in-process, so a SIGKILL/panic of
    # omlx-server stranded loaded ranks with no owner. The launch manifest
    # written at spawn lets this new coordinator finish the teardown.
    # Best effort: a reaping failure must never block server startup.
    try:
        from .cluster.launch import reap_orphaned_launches

        orphan_report = await asyncio.to_thread(reap_orphaned_launches)
        if orphan_report["reaped"] or orphan_report["failures"]:
            logger.warning(
                "Reaped orphaned distributed launches from a previous "
                "coordinator: %s",
                orphan_report,
            )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Orphaned-launch reaper failed at startup: %s", exc)

    # Publish the interpreter another Mac's coordinator discovers over SSH.
    # Without it a packaged-app peer fails every discovery candidate and gets
    # reported as "worker runtime is not installed" (#2680). Best effort: a
    # read-only home must never keep this node from serving inference.
    try:
        from .cluster.worker_shim import ensure_cluster_python_shim

        ensure_cluster_python_shim()
    except (ImportError, OSError, RuntimeError) as exc:
        # RuntimeError: Path.home() cannot resolve a home directory.
        # Anything outside this set is a real bug and should surface loudly
        # rather than be swallowed by a start-up convenience path.
        logger.warning(
            "Could not publish the cluster interpreter shim; a peer "
            "coordinator may not discover this node over SSH: %r",
            exc,
        )

    # Advertise this oMLX instance so another Mac can identify it by hostname
    # and API port without asking the user to type an SSH target. Publication
    # is best-effort: inference remains available if Bonjour is disabled.
    if _server_state.global_settings is not None and distributed_inference_enabled():
        bonjour_publisher = BonjourPublisher(
            port=_server_state.global_settings.server.port,
            version=__version__,
        )
        bonjour_publisher.start()

        async def _bonjour_supervisor() -> None:
            while True:
                try:
                    bonjour_publisher.ensure_running()
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    break

        bonjour_task = asyncio.create_task(_bonjour_supervisor())

    # Cluster: always-on peer discovery (mDNS + IPv6 multicast fallback +
    # manual + Tailscale). Best-effort: discovery failures must never block
    # serving.
    discovery_service = None
    if distributed_inference_enabled():
        try:
            from .cluster.discovery import (
                DiscoveryConfig,
                DiscoveryService,
                configure_discovery_service,
                load_cluster_name,
            )
            from .cluster.identity import get_node_identity
            from .cluster.registry import get_device_registry

            cluster_base = (
                Path(_server_state.global_settings.base_path)
                if _server_state.global_settings is not None
                else Path.home() / ".omlx"
            )
            discovery_service = DiscoveryService(
                get_node_identity(),
                get_device_registry(),
                DiscoveryConfig(
                    cluster_name=load_cluster_name(cluster_base),
                    http_port=(
                        _server_state.global_settings.server.port
                        if _server_state.global_settings is not None
                        else 8000
                    )
                ),
            )
            bind_host = _server_state.bind_host
            discovery_service.config.caps.loopback_only = isinstance(
                bind_host, str
            ) and is_loopback_bind(bind_host)
            configure_discovery_service(discovery_service)
            await asyncio.to_thread(discovery_service.start)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Cluster discovery service failed to start: %s", exc)
            discovery_service = None

    # Start process memory enforcer if configured
    if (
        _server_state.global_settings is not None
        and _server_state.engine_pool is not None
    ):
        from .process_memory_enforcer import ProcessMemoryEnforcer

        memory_settings = _server_state.global_settings.memory
        enforcer = ProcessMemoryEnforcer(
            engine_pool=_server_state.engine_pool,
            memory_guard_tier=memory_settings.memory_guard_tier,
            memory_guard_custom_ceiling_gb=memory_settings.memory_guard_custom_ceiling_gb,
            settings_manager=_server_state.settings_manager,
            prefill_memory_guard=memory_settings.prefill_memory_guard,
            global_settings=_server_state.global_settings,
            soft_threshold=memory_settings.soft_threshold,
            hard_threshold=memory_settings.hard_threshold,
            prefill_safe_zone_ratio=memory_settings.prefill_safe_zone_ratio,
            prefill_min_chunk_tokens=memory_settings.prefill_min_chunk_tokens,
        )
        _server_state.process_memory_enforcer = enforcer
        _server_state.engine_pool._process_memory_enforcer = enforcer
        # Engine pool consults the enforcer for the pre-load ceiling.
        _server_state.engine_pool._get_final_ceiling = enforcer.get_final_ceiling
        # Best-effort fallback so model-swap eviction keeps working when
        # the memory guard is disabled (#2290).
        _server_state.engine_pool._get_admission_ceiling = (
            enforcer.get_admission_ceiling
        )
        # Pre-load eviction targets the soft watermark so idle models are
        # unloaded before the new weights allocate (#2319).
        _server_state.engine_pool._get_admission_soft_target = (
            enforcer.get_admission_soft_target
        )
        # Resident-vs-mmap is a throughput call and must not read the
        # instantaneous ceiling, which dips right after a model swap.
        _server_state.engine_pool._get_residency_ceiling = (
            enforcer.get_residency_ceiling
        )
        enforcer.start()

    # Startup: Preload pinned models in the background so uvicorn binds the
    # HTTP port immediately after this lifespan yields. A large pinned
    # preload (hundreds of GB) otherwise keeps the port closed for minutes,
    # and anything watchdogging the port hard-kills the process mid-load —
    # the worst moment for the kernel wired-memory stranding in #2184.
    # /health answers 503 with status "loading" until the preload finishes.
    # Runs after the enforcer wiring above so the preload sees the final
    # memory ceiling.
    preload_task = None
    if _server_state.engine_pool is not None:
        _server_state.pinned_preload_complete = False

        async def _preload_pinned() -> None:
            try:
                await _server_state.engine_pool.preload_pinned_models()
            finally:
                _server_state.pinned_preload_complete = True

        preload_task = asyncio.create_task(_preload_pinned())

    # Start TTL-only checker if process memory enforcer is not running
    # (enforcer already includes TTL checks in its polling loop)
    ttl_task = None
    if (
        _server_state.process_memory_enforcer is None
        and _server_state.engine_pool is not None
    ):

        async def _ttl_check_loop():
            while True:
                try:
                    if _server_state.settings_manager is not None:
                        await _server_state.engine_pool.check_ttl_expirations(
                            _server_state.settings_manager,
                            global_idle_timeout_seconds=(
                                _server_state.global_settings.idle_timeout.idle_timeout_seconds
                                if _server_state.global_settings
                                else None
                            ),
                        )
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"TTL check error: {e}")
                await asyncio.sleep(1.0)

        ttl_task = asyncio.create_task(_ttl_check_loop())

    # Initialize MCP if config provided
    # Priority: env var > settings.json
    mcp_config = os.environ.get("OMLX_MCP_CONFIG")
    if not mcp_config and _server_state.global_settings:
        mcp_config = _server_state.global_settings.mcp.config_path
    if mcp_config:
        await init_mcp(mcp_config)

    # Resume persisted download queues after settings and model dirs are set.
    if _server_state.hf_downloader is not None:
        try:
            await _server_state.hf_downloader.restore_tasks()
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("HF download queue restore failed: %s", exc)
    if _server_state.ms_downloader is not None:
        try:
            await _server_state.ms_downloader.restore_tasks()
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("MS download queue restore failed: %s", exc)

    yield

    # Shutdown: Save all-time stats, stop TTL task, process memory enforcer, etc.
    # The GPU power cap affects the whole Mac, so remove it before slow steps.
    if _server_state.gpu_power_limiter is not None:
        await _server_state.gpu_power_limiter.close()
    if bonjour_task is not None:
        bonjour_task.cancel()
        with suppress(asyncio.CancelledError):
            await bonjour_task
    if bonjour_publisher is not None:
        bonjour_publisher.stop()
    if discovery_service is not None:
        try:
            from .cluster.discovery import configure_discovery_service

            await asyncio.to_thread(discovery_service.stop)
            configure_discovery_service(None)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Cluster discovery service failed to stop: %s", exc)
    if preload_task is not None and not preload_task.done():
        # SIGTERM arrived while pinned models were still loading. Cancel the
        # await; engine_pool.shutdown() below unloads whatever finished.
        preload_task.cancel()
        with suppress(asyncio.CancelledError):
            await preload_task
    get_server_metrics().close()
    if ttl_task is not None:
        ttl_task.cancel()
        try:
            await ttl_task
        except asyncio.CancelledError:
            pass
    if _server_state.process_memory_enforcer is not None:
        await _server_state.process_memory_enforcer.stop()
        if _server_state.engine_pool is not None:
            _server_state.engine_pool._process_memory_enforcer = None
        logger.info("Process memory enforcer stopped")
    if _server_state.hf_downloader is not None:
        await _server_state.hf_downloader.shutdown()
        logger.info("HF Downloader stopped")
    if _server_state.ms_downloader is not None:
        await _server_state.ms_downloader.shutdown()
        logger.info("MS Downloader stopped")
    if _server_state.mcp_manager is not None:
        await _server_state.mcp_manager.stop()
        logger.info("MCP manager stopped")
    if _server_state.engine_pool is not None:
        await _server_state.engine_pool.shutdown()
        _reset_boundary_snapshots_for_server()
        logger.info("Engine pool shutdown")


app = FastAPI(
    title="oMLX API",
    description="LLM inference, optimized for your Mac",
    version=__version__,
    lifespan=lifespan,
)

# Include MCP routes
from .api.mcp_routes import router as mcp_router
from .api.mcp_routes import set_mcp_manager_getter

set_mcp_manager_getter(get_mcp_manager)
app.include_router(mcp_router, dependencies=[Depends(verify_mcp_api_key)])

# Include web search routes (chat UI built-in web_search / fetch_url tools)
from .api.websearch_routes import router as websearch_router
from .api.websearch_routes import set_global_settings_getter as _set_websearch_settings

_set_websearch_settings(lambda: _server_state.global_settings)
app.include_router(websearch_router, dependencies=[Depends(verify_tool_api_key)])

# Include audio routes only when mlx-audio is installed.
# audio_routes.py itself only imports fastapi/stdlib at module level, so it
# would always import successfully — we need an explicit mlx-audio check.
try:
    import mlx_audio as _  # noqa: F401

    from .api.audio_routes import realtime_router as audio_realtime_router
    from .api.audio_routes import router as audio_router

    app.include_router(audio_router, dependencies=[Depends(verify_inference_api_key)])
    # The realtime WebSocket router authenticates in-band (first message):
    # HTTP auth dependencies cannot resolve WebSocket scopes, and browsers cannot set an
    # Authorization header on WebSocket connections.
    app.include_router(audio_realtime_router)
    del _
except ImportError:
    pass

# Include admin routes
from .admin.auth import (
    _RedirectToLogin,
    check_api_key,
    fingerprint_key,
    is_local_origin,
    is_other_site_page,
    require_admin,
    set_web_ui_enabled,
    verify_any_api_key,
)
from .admin.routes import (
    configured_api_key,
    configured_custom_theme,
    configured_ui_language,
    is_admin_request,
    reasoning_levels,
    set_admin_getters,
)
from .admin.routes import router as admin_router

set_admin_getters(
    get_server_state,
    get_engine_pool,
    lambda: _server_state.settings_manager,
    lambda: _server_state.global_settings,
)


def _load_web_ui():
    """Return the omlx_web package, or None to serve the API only."""
    if os.environ.get("OMLX_HEADLESS", "0") == "1":
        logger.info("Headless mode: serving the API without the web UI")
        return None
    if importlib.util.find_spec("omlx_web") is None:
        logger.warning("Web UI package omlx_web is not installed; serving the API only")
        return None
    return importlib.import_module("omlx_web")


_web_ui = _load_web_ui()
if _web_ui is None:
    set_web_ui_enabled(False)
else:
    _web_ui.set_host(
        _web_ui.WebUIHost(
            version=__version__,
            require_admin=require_admin,
            is_admin=is_admin_request,
            ui_language=configured_ui_language,
            main_api_key=configured_api_key,
            custom_theme=configured_custom_theme,
        )
    )
    # Before admin_router so the page routes keep their original order.
    app.include_router(_web_ui.router)
app.include_router(admin_router)

_cluster_routes_registered = False


def _register_cluster_routes() -> None:
    """Register experimental routes only for an opted-in server process."""

    global _cluster_routes_registered
    if _cluster_routes_registered:
        return
    from .cluster.routes import router as cluster_router
    from .cluster.routes import set_cluster_getters

    set_cluster_getters(get_engine_pool, lambda: _server_state.settings_manager)
    app.include_router(
        cluster_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    # Cluster: /api/cluster/node_id is a deliberately unauthenticated,
    # rate-limited probe peers use to verify announced addresses before any
    # pairing trust exists; /api/cluster/devices requires admin per-route.
    from .cluster.discovery_routes import discovery_router

    app.include_router(
        discovery_router,
        dependencies=[Depends(require_distributed_inference_enabled)],
    )
    # Cluster pairing (Module B): pair/request carries only a salted PBKDF2
    # verifier bound to the node and SSH identities; pair/status returns a
    # code-encrypted cluster key only after admin approval. Approve and deny
    # are admin-only like every other cluster mutation.
    from .cluster.pairing_routes import pair_admin_router, pair_router

    app.include_router(
        pair_router,
        dependencies=[Depends(require_distributed_inference_enabled)],
    )
    app.include_router(
        pair_admin_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    # Prefill Accelerator: helpers are paired Macs, so it shares the gate.
    set_prefill_helper_pool(get_engine_pool)
    app.include_router(
        prefill_helper_router,
        dependencies=[
            Depends(require_admin),
            Depends(require_distributed_inference_enabled),
        ],
    )
    _cluster_routes_registered = True


@app.exception_handler(_RedirectToLogin)
async def redirect_to_login_handler(request, exc):
    """Redirect unauthenticated browser requests to the admin login page."""
    return RedirectResponse(url="/admin", status_code=302)


def _status_to_error_type(status_code: int) -> str:
    """Map HTTP status code to OpenAI error type string."""
    if status_code == 401:
        return "authentication_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 413:
        # Body-size rejections are still request-shape errors.
        return "invalid_request_error"
    if status_code == 429:
        return "rate_limit_error"
    if status_code >= 500:
        return "server_error"
    return "invalid_request_error"


# vLLM serves its tokenizer API at the root, outside /v1.
_ROOT_API_ROUTES = frozenset({"/tokenize", "/detokenize"})


def _is_api_route(request: FastAPIRequest) -> bool:
    """Check if request targets an OpenAI-compatible API route.

    Path-prefix only. This assumes the FastAPI app is mounted at root
    (the oMLX deployment shape) and that route paths are case-sensitive
    — both true today. If a future deployment mounts this app under a
    prefix (``app.mount("/api", ...)``), ``request.url.path`` returns
    the full mounted path and every ``/v1/...`` route would be
    classified as non-API. Switch to ``request.scope.get("route")``
    matching at that point.
    """

    path = request.url.path
    return path.startswith("/v1/") or path in _ROOT_API_ROUTES


def _openai_error_body(message, status_code: int, param=None, code=None) -> dict:
    """Build an OpenAI-compatible error response body."""
    return {
        "error": {
            "message": message,
            "type": _status_to_error_type(status_code),
            "param": param,
            "code": code,
        }
    }


def _is_anthropic_route(request: FastAPIRequest) -> bool:
    return request.url.path.startswith("/v1/messages")


def _error_body_for(
    request: FastAPIRequest, message, status_code: int, *, param=None, code=None
) -> dict:
    if not _is_api_route(request):
        return {"detail": message}
    content = _openai_error_body(message, status_code, param=param, code=code)
    if _is_anthropic_route(request):
        content["type"] = "error"
        if status_code >= 500:
            content["error"]["type"] = "api_error"
    return content


@app.exception_handler(HTTPException)
async def http_exception_handler(request: FastAPIRequest, exc: HTTPException):
    """Log all HTTP errors (4xx/5xx) before returning the response."""
    # Admin session expiry from dashboard polling — not worth logging.
    # But keep /admin/api/login 401s visible (possible brute force attempts).
    _is_admin_session_expiry = (
        request.url.path.startswith("/admin/")
        and request.url.path != "/admin/api/login"
        and exc.status_code == 401
    )
    if not _is_admin_session_expiry:
        logger.warning(
            "%s %s → %d: %s",
            request.method,
            request.url.path,
            exc.status_code,
            exc.detail,
        )
    content = _error_body_for(
        request, exc.detail, exc.status_code, code=getattr(exc, "code", None)
    )
    return JSONResponse(
        status_code=exc.status_code, content=content, headers=exc.headers
    )


@app.exception_handler(StarletteHTTPException)
async def starlette_http_exception_handler(
    request: FastAPIRequest, exc: StarletteHTTPException
):
    content = _error_body_for(request, exc.detail, exc.status_code)
    return JSONResponse(
        status_code=exc.status_code, content=content, headers=exc.headers
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: FastAPIRequest, exc: RequestValidationError
):
    """Log request validation errors (422, or 400 on Anthropic routes)."""
    status_code = 400 if _is_anthropic_route(request) else 422
    logger.warning(
        "%s %s → %d: %s",
        request.method,
        request.url.path,
        status_code,
        exc.errors(),
    )
    if _is_api_route(request):
        errors = exc.errors()
        parts = []
        for err in errors:
            loc = " -> ".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail_str = "; ".join(parts)
        param = errors[0].get("loc", [None])[-1] if errors else None
        content = _error_body_for(request, detail_str, status_code, param=param)
    else:
        content = {"detail": jsonable_encoder(exc.errors())}
    return JSONResponse(status_code=status_code, content=content)


@app.exception_handler(InvalidRequestError)
async def invalid_request_error_handler(
    request: FastAPIRequest, exc: InvalidRequestError
):
    """Map internal request validation failures to the route's 400 envelope."""
    logger.warning(
        "%s %s -> 400: %s",
        request.method,
        request.url.path,
        exc,
    )
    content = _error_body_for(request, str(exc), 400, param=exc.field)
    return JSONResponse(status_code=400, content=content)


@app.exception_handler(RequestAbortedError)
async def request_aborted_handler(request: FastAPIRequest, exc: RequestAbortedError):
    """Map a request aborted by a model unload to HTTP 409."""
    return await http_exception_handler(
        request, HTTPException(status_code=409, detail=str(exc))
    )


@app.exception_handler(SchedulerQueueFullError)
async def scheduler_queue_full_handler(
    request: FastAPIRequest, exc: SchedulerQueueFullError
):
    """Map scheduler queue cap exhaustion to HTTP 503 + Retry-After."""
    logger.warning(
        "%s %s → 503: %s",
        request.method,
        request.url.path,
        exc,
    )
    detail = (
        f"Scheduler waiting queue full ({exc.current_depth}/{exc.max_depth}). "
        f"Try again shortly."
    )
    content = _error_body_for(request, detail, 503)
    return JSONResponse(
        status_code=503,
        content=content,
        headers={"Retry-After": "1"},
    )


@app.exception_handler(DistributedInferenceError)
async def distributed_unavailable_handler(
    request: FastAPIRequest, exc: DistributedInferenceError
):
    """Map a failed distributed cluster check to a clean HTTP 503.

    The distributed engine's preflight health gate raises this before the
    StreamingResponse is built, which is what turns a dead or half-dead
    cluster into an honest error instead of an empty 200 whose failure only
    surfaces mid-stream (#2708). Errors raised after streaming has started
    still land in-band; this handler covers every pre-commit path.
    """
    logger.warning(
        "%s %s -> 503: %s",
        request.method,
        request.url.path,
        exc,
    )
    content = _error_body_for(request, str(exc), 503)
    return JSONResponse(status_code=503, content=content)


def _prefill_memory_error_detail(exc: PrefillMemoryExceededError) -> str:
    if isinstance(exc, PrefillMemoryAbortedError):
        return f"oMLX memory guard: {str(exc)}"
    return (
        "oMLX prefill memory guard rejected this prompt: "
        f"{str(exc)} "
        "To continue, set Memory Guard to aggressive, raise the custom "
        "memory guard ceiling, free system memory, or compact/reduce context."
    )


def _streaming_error_payload(e: Exception, context: str) -> dict:
    """Error body for a failure inside an OpenAI SSE generator.

    A prefill-guard rejection raised during streaming must keep its
    structured body (root ``type``, ``omlx_code``, byte fields) — the
    blanket ``except`` in the generators would otherwise flatten it to a
    generic ``server_error`` that clients cannot classify, and the correct
    handler in ``_with_sse_keepalive`` never sees the exception because the
    generator's own handler is the innermost one (#3036).
    """
    if isinstance(e, PrefillMemoryExceededError):
        logger.warning(f"{context} prefill rejected: {e}")
        return _prefill_memory_openai_error_body(e)
    if isinstance(e, DecodeMemoryExceededError):
        logger.warning(f"{context} decode memory exceeded: {e}")
        return _decode_memory_openai_error_body(e)
    logger.error(f"Error during {context}: {e}")
    return {"error": {"message": str(e), "type": "server_error"}}


def _prefill_memory_openai_error_body(
    exc: PrefillMemoryExceededError,
    *,
    status_code: int = 400,
) -> dict:
    code = (
        "prefill_memory_aborted"
        if isinstance(exc, PrefillMemoryAbortedError)
        else "prefill_memory_exceeded"
    )
    content = _openai_error_body(
        _prefill_memory_error_detail(exc),
        status_code,
        code=code,
    )
    content["type"] = "error"
    content["error"]["omlx_code"] = code
    if exc.estimated_bytes is not None:
        content["error"]["estimated_bytes"] = exc.estimated_bytes
    if exc.limit_bytes is not None:
        content["error"]["limit_bytes"] = exc.limit_bytes
    return content


@app.exception_handler(PrefillMemoryExceededError)
async def prefill_memory_exceeded_handler(
    request: FastAPIRequest, exc: PrefillMemoryExceededError
):
    """Map prefill peak overshoot to HTTP 400 with a clear JSON body.

    The synchronous prefill memory guard in ``Scheduler.add_request`` raises
    this when the estimated KV+SDPA peak for a request would push memory
    past the user-configured memory guard ceiling. The caller's prompt
    fits in the model's context window but is too large for the host's
    headroom.

    This is an actionable request rejection, not an HTTP body-size
    rejection. HTTP 400 also prevents Anthropic clients from collapsing
    this oMLX memory-guard failure into Anthropic's generic
    "Request too large (max 32MB)" body-size error.
    """
    detail = _prefill_memory_error_detail(exc)
    status_code = 400
    logger.warning(
        "%s %s → %d: %s",
        request.method,
        request.url.path,
        status_code,
        detail,
    )
    if _is_api_route(request):
        # code="prefill_memory_exceeded" lets OpenAI-SDK clients branch
        # on the failure mode. Without it, "context window too small"
        # and "host has no memory headroom" both surface as
        # invalid_request_error with code=None and clients can only
        # tell the user "shorten your prompt" — which is wrong when
        # the actual fix is to loosen the memory guard.
        # Surface the structured fields so clients can branch on
        # numeric values instead of regex-matching the human message.
        # OpenAI clients ignore unknown error fields so this is a
        # forward-compatible extension.
        content = _prefill_memory_openai_error_body(exc, status_code=status_code)
    else:
        content = {
            "detail": detail,
            "omlx_code": "prefill_memory_exceeded",
        }
        if exc.estimated_bytes is not None:
            content["estimated_bytes"] = exc.estimated_bytes
        if exc.limit_bytes is not None:
            content["limit_bytes"] = exc.limit_bytes
    return JSONResponse(status_code=status_code, content=content)


def _decode_memory_error_detail(exc: DecodeMemoryExceededError) -> str:
    return (
        "oMLX failed this request because Metal refused an allocation "
        f"during decode: {exc} "
        "Retry shortly; if it recurs, free system memory or reduce "
        "concurrent requests / context length."
    )


def _decode_memory_openai_error_body(
    exc: DecodeMemoryExceededError, *, anthropic: bool = False
) -> dict:
    content = _openai_error_body(
        _decode_memory_error_detail(exc), 503, code="decode_memory_exceeded"
    )
    content["type"] = "error"
    content["error"]["omlx_code"] = "decode_memory_exceeded"
    if anthropic:
        content["error"]["type"] = "api_error"
    return content


@app.exception_handler(DecodeMemoryExceededError)
async def decode_memory_exceeded_handler(
    request: FastAPIRequest, exc: DecodeMemoryExceededError
):
    """Map a Metal allocation refusal during decode to HTTP 503."""
    logger.warning("%s %s -> 503: %s", request.method, request.url.path, exc)
    content = _decode_memory_openai_error_body(
        exc, anthropic=_is_anthropic_route(request)
    )
    return JSONResponse(status_code=503, content=content)


def _metal_compiler_daemon_down(exc: BaseException | None) -> bool:
    while exc is not None:
        if "MTLCompilerService" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: FastAPIRequest, exc: Exception):
    """Log unhandled exceptions as 500 errors."""
    status_code, message = 500, "Internal server error"
    if _metal_compiler_daemon_down(exc):
        status_code = 503
        message = (
            "Apple's Metal shader compiler service is unreachable; "
            "restart the oMLX server, and restart the Mac if it recurs."
        )
    logger.error(
        "%s %s → %d (unhandled): %s",
        request.method,
        request.url.path,
        status_code,
        exc,
        exc_info=exc,
    )
    content = _error_body_for(request, message, status_code)
    return JSONResponse(status_code=status_code, content=content)


_TEXTUAL_BODY_CONTENT_TYPES = (
    "application/json",
    "application/x-www-form-urlencoded",
    "text/",
)


def _is_textual_body(content_type: str) -> bool:
    """True when a request body is safe to dump into the log as text."""
    ct = content_type.split(";", 1)[0].strip().lower()
    return ct.startswith(_TEXTUAL_BODY_CONTENT_TYPES) or ct.endswith("+json")


class DebugRequestLoggingMiddleware:
    """Pure ASGI middleware for trace-level request body logging.

    Uses raw ASGI protocol instead of BaseHTTPMiddleware to avoid
    wrapping StreamingResponse in an intermediate pipe layer, which
    causes connection corruption on HTTP keep-alive connections.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or not logger.isEnabledFor(5)
            or scope.get("method") != "POST"
            or scope["path"].startswith(
                ("/admin/", scope.get("root_path", "") + "/admin/")
            )
        ):
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        content_type = headers.get("content-type", "")
        if not _is_textual_body(content_type):
            logger.log(
                5,
                "Incoming %s %s — body: <%s, %s bytes omitted>",
                scope["method"],
                scope["path"],
                content_type or "unknown content-type",
                headers.get("content-length", "?"),
            )
            await self.app(scope, receive, send)
            return

        body_parts = []
        while True:
            message = await receive()
            body_parts.append(message)
            if not message.get("more_body", False):
                break

        body = b"".join(part.get("body", b"") for part in body_parts)
        logger.log(
            5,
            "Incoming %s %s — body: %s",
            scope["method"],
            scope["path"],
            body.decode("utf-8", errors="replace"),
        )

        body_sent = False

        async def cached_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, cached_receive, send)


_DISCONNECT_SIGNAL_SCOPE_KEY = "omlx.client_disconnect_signal"
_CLIENT_WRITE_STALL_S = 60.0
_disconnect_callback_tasks: set[asyncio.Task] = set()


class _ClientDisconnectSignal:
    """Fan one ASGI disconnect message out to request-owned cleanup hooks.

    Starlette's ``StreamingResponse`` and ``Request.is_disconnected()`` both
    consume the same one-shot ``http.disconnect`` receive message.  Whichever
    one wins used to hide it from the other.  In particular, a real Uvicorn
    socket could close while a long distributed prefill kept running because
    the response generator never reached its nested ``aclose()`` chain.

    The outer ASGI middleware records the message before either consumer sees
    it, then schedules request-scoped callbacks outside Starlette's response
    cancellation scope.  A callback is keyed by the inference request id, so
    cancelling one client can never fall back to aborting every active request.
    """

    def __init__(self) -> None:
        self._disconnected = False
        self._next_token = 0
        self._callbacks: dict[int, Callable[[], Awaitable[None]]] = {}

    def register(self, callback: Callable[[], Awaitable[None]]) -> int:
        self._next_token += 1
        token = self._next_token
        if self._disconnected:
            self._spawn(callback)
        else:
            self._callbacks[token] = callback
        return token

    def unregister(self, token: int) -> None:
        self._callbacks.pop(token, None)

    def disconnect(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        callbacks = tuple(self._callbacks.values())
        self._callbacks.clear()
        for callback in callbacks:
            self._spawn(callback)

    @staticmethod
    def _spawn(callback: Callable[[], Awaitable[None]]) -> None:
        async def run_callback() -> None:
            try:
                await callback()
            except Exception:
                logger.exception("Request-scoped disconnect callback failed")

        task = asyncio.create_task(run_callback())
        # asyncio only holds weak task references.  Retain the detached abort
        # until it completes; Starlette may already be cancelling the response
        # task that observed the disconnect.
        _disconnect_callback_tasks.add(task)
        task.add_done_callback(_disconnect_callback_tasks.discard)


class ClientDisconnectTrackingMiddleware:
    """Record ``http.disconnect`` before competing ASGI consumers receive it.

    A client that stops reading counts as disconnected once one response write
    stays blocked for ``_CLIENT_WRITE_STALL_S``.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        signal = _ClientDisconnectSignal()
        scope[_DISCONNECT_SIGNAL_SCOPE_KEY] = signal
        stalled = False

        async def tracked_receive():
            if stalled:
                return {"type": "http.disconnect"}
            message = await receive()
            if message.get("type") == "http.disconnect":
                signal.disconnect()
            return message

        async def tracked_send(message):
            nonlocal stalled
            if stalled:
                return
            try:
                async with asyncio.timeout(_CLIENT_WRITE_STALL_S):
                    await send(message)
            except TimeoutError:
                stalled = True
                logger.warning(
                    "Client stopped reading for %.0fs, treating it as disconnected",
                    _CLIENT_WRITE_STALL_S,
                )
                signal.disconnect()

        await self.app(scope, tracked_receive, tracked_send)


# Keep this outside response middleware so every consumer of ASGI ``receive``
# passes through the same one-shot disconnect fan-out.
app.add_middleware(ClientDisconnectTrackingMiddleware)
app.add_middleware(DebugRequestLoggingMiddleware)
# Outermost so oversized bodies are rejected before any buffering below
# (the debug middleware caches the whole textual body at trace level).
app.add_middleware(RequestBodySizeLimitMiddleware)


# =============================================================================
# Engine Getters
# =============================================================================


def _wake_process_memory_enforcer(*, active: bool = False) -> None:
    enforcer = _server_state.process_memory_enforcer
    wake = getattr(enforcer, "wake", None) if enforcer is not None else None
    if callable(wake):
        wake(active=active)


async def _load_or_wait(
    pool: EnginePool, model_id: str, http_request: FastAPIRequest | None, **kwargs
) -> BaseEngine:
    while True:
        try:
            return await pool.get_engine(model_id, **kwargs)
        except InsufficientMemoryError:
            if http_request is None or not pool.single_model_swap_pending(model_id):
                raise
        logger.info("'%s' waits for the busy model to finish", model_id)
        while pool.single_model_swap_pending(model_id):
            await asyncio.sleep(0.1)
            if await http_request.is_disconnected():
                raise HTTPException(status_code=499, detail="Client disconnected")


async def get_engine(
    model_id: str | None = None,
    engine_type: EngineType = EngineType.LLM,
    _lease: bool = False,
    _leased_out: list | None = None,
    _allow_embedding: bool = False,
    http_request: FastAPIRequest | None = None,
) -> Union[BaseEngine, EmbeddingEngine, RerankerEngine, DecisionEngine]:
    """
    Get engine for the specified model and type.

    This is the unified engine getter that handles LLM, embedding, reranker,
    and decision models.

    Args:
        model_id: Model ID to get engine for, or None for default (LLM only)
        engine_type: Type of engine to retrieve (LLM, EMBEDDING, RERANKER, or
            DECISION)
        _lease: When True, take an atomic in-use lease on the engine that the
            pool actually loaded (eviction-proof until released). The caller
            MUST release exactly one lease per successful leased call.
        _leased_out: When _lease is True, the EXACT pool model_id that was
            leased is appended to this list. Release using that id (not the
            request model) so the lease/release ids always match even when the
            pool falls back to the default model.
        _allow_embedding: With EngineType.LLM, also accept an EmbeddingEngine
            (for /tokenize and /detokenize). Model resolution stays LLM.

    Returns:
        The loaded engine of the appropriate type

    Raises:
        HTTPException: If model not found, wrong type, or memory error
    """
    pool = get_engine_pool()

    # Default model only applies to LLM
    if model_id is None:
        if engine_type != EngineType.LLM:
            raise HTTPException(
                status_code=400,
                detail=f"Model ID is required for {engine_type.value} engines",
            )
        model_id = _server_state.default_model

    if model_id is None:
        raise HTTPException(
            status_code=400, detail="No model specified and no default model set"
        )

    # Resolve alias/profile request to the physical model. Exposed profiles
    # may carry engine-construction settings (MTP/DFlash/etc.); pass those
    # transient settings to the pool so the loaded variant can switch without
    # mutating the base model's persisted settings.
    requested_model_id = model_id
    runtime_settings = None
    sm = _server_state.settings_manager
    if (
        engine_type == EngineType.LLM
        and sm is not None
        and hasattr(sm, "get_exposed_profile_runtime_settings_for_request")
    ):
        runtime = sm.get_exposed_profile_runtime_settings_for_request(
            requested_model_id
        )
        if runtime is not None:
            model_id, runtime_settings = runtime
        else:
            model_id = _pool_resolve_model_id(
                pool, model_id, sm, get_claude_tier_aliases()
            )
    else:
        model_id = _pool_resolve_model_id(pool, model_id, sm, get_claude_tier_aliases())
    _wake_process_memory_enforcer(active=True)

    # Only thread optional kwargs through when they are needed, so the common
    # path keeps the original pool.get_engine(model_id) call shape.
    _lease_kwargs = {"_lease": True} if _lease else {}
    if runtime_settings is not None:
        _lease_kwargs["runtime_settings"] = runtime_settings
    try:
        engine = await _load_or_wait(pool, model_id, http_request, **_lease_kwargs)
        if _lease and _leased_out is not None:
            _leased_out.append(model_id)
    except ModelNotFoundError as e:
        # Fallback to default model if enabled (LLM only)
        if (
            engine_type == EngineType.LLM
            and _server_state.global_settings
            and _server_state.global_settings.model.model_fallback
            and _server_state.default_model
        ):
            logger.info(
                f"Model '{model_id}' not found, falling back to "
                f"default model '{_server_state.default_model}'"
            )
            try:
                _wake_process_memory_enforcer(active=True)
                _fallback_kwargs = {"_lease": True} if _lease else {}
                fb_engine = await _load_or_wait(
                    pool, _server_state.default_model, http_request, **_fallback_kwargs
                )
                if _lease and _leased_out is not None:
                    _leased_out.append(_server_state.default_model)
                return fb_engine
            except Exception:
                pass  # Fall through to original 404

        # Show aliases instead of directory names for user-friendly display
        available = e.available_models
        sm = _server_state.settings_manager
        if sm:
            display = []
            for mid in available:
                ms = sm.get_settings(mid)
                display.append(ms.model_alias if ms.model_alias else mid)
            available = display
        detail = (
            f"Model '{model_id}' not found. "
            f"Available models: {', '.join(available) if available else '(none)'}"
        )
        raise HTTPException(status_code=404, detail=detail)
    except ModelTooLargeError as e:
        raise HTTPException(status_code=507, detail=str(e))
    except InsufficientMemoryError as e:
        raise HTTPException(status_code=507, detail=str(e))
    except ModelUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except ModelLoadingError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ModelBusyError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except EnginePoolError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Validate engine type. If a lease was taken above but validation fails,
    # release it before raising so a rejected request never leaks an in_use
    # count (which would pin the engine non-evictable forever).
    try:
        if engine_type == EngineType.EMBEDDING:
            if not isinstance(engine, EmbeddingEngine):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not an embedding model. "
                    f"Use /v1/chat/completions for LLM models.",
                )
        elif engine_type == EngineType.RERANKER:
            if not isinstance(engine, RerankerEngine):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not a reranker model. "
                    f"Use a SequenceClassification model for reranking.",
                )
        elif engine_type == EngineType.DECISION:
            if not isinstance(engine, DecisionEngine):
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{model_id}' is not a decision model. "
                    f"Use a decision model such as Clef, OpenJev or Decision 3.0.",
                )
        elif engine_type == EngineType.LLM:
            # #507: non-LLM engines (STT/TTS/STS/Embedding/Reranker) previously
            # fell through and crashed on `engine.model_type` with an unhandled
            # 500. Reject with a clear 400 pointing the caller at the right
            # endpoint.
            if not isinstance(engine, BaseEngine) and not (
                _allow_embedding and isinstance(engine, EmbeddingEngine)
            ):
                _endpoint_hint = _suggest_endpoint_for_engine(engine)
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Model '{model_id}' is not an LLM / chat model. "
                        f"{_endpoint_hint}"
                    ),
                )
    except BaseException:
        if _lease and _leased_out:
            await pool.release_engine(_leased_out.pop())
        raise

    return engine


def _suggest_endpoint_for_engine(engine: object) -> str:
    """Return a one-line hint pointing at the correct endpoint for a non-LLM engine."""
    # Import audio engine classes lazily so that oMLX without the [audio]
    # extra still imports this module.
    try:
        from omlx.engine.stt import STTEngine as stt_engine_cls
    except Exception:  # pragma: no cover - defensive
        stt_engine_cls = None
    try:
        from omlx.engine.tts import TTSEngine as tts_engine_cls
    except Exception:  # pragma: no cover - defensive
        tts_engine_cls = None
    try:
        from omlx.engine.sts import STSEngine as sts_engine_cls
    except Exception:  # pragma: no cover - defensive
        sts_engine_cls = None

    if stt_engine_cls is not None and isinstance(engine, stt_engine_cls):
        return "Use /v1/audio/transcriptions for speech-to-text models."
    if tts_engine_cls is not None and isinstance(engine, tts_engine_cls):
        return "Use /v1/audio/speech for text-to-speech models."
    if sts_engine_cls is not None and isinstance(engine, sts_engine_cls):
        return "Use /v1/audio/process for speech-to-speech / audio processing models."
    if isinstance(engine, EmbeddingEngine):
        return "Use /v1/embeddings for embedding models."
    if isinstance(engine, RerankerEngine):
        return "Use /v1/rerank for reranker models."
    if isinstance(engine, DecisionEngine):
        return "Use /v1/systemone for decision models."
    return "Use the model's dedicated endpoint (see /v1/models)."


def _reject_lone_surrogates(request: BaseModel) -> None:
    # JSON allows lone surrogate escapes, but the tokenizer cannot encode them.
    field = find_lone_surrogate(request.model_dump(exclude_none=True))
    if field:
        raise InvalidRequestError(
            f"Invalid string in '{field}': unpaired UTF-16 surrogate "
            "(text was likely truncated through an emoji)",
            field=field,
        )


@dataclass
class _LLMEngineLease:
    """Release handle for an LLM engine lease taken from EnginePool."""

    model_id: str | None = None
    released: bool = False
    gpu_power_w: int | None = None
    http_request: FastAPIRequest | None = None

    def limit_gpu_power(self, watts: int | None) -> None:
        limiter = _server_state.gpu_power_limiter
        if watts is None or limiter is None or self.gpu_power_w is not None:
            return
        self.gpu_power_w = watts
        limiter.acquire(watts)

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        limiter = _server_state.gpu_power_limiter
        try:
            if self.gpu_power_w is not None and limiter is not None:
                limiter.release(self.gpu_power_w)
        finally:
            if self.model_id is not None:
                await get_engine_pool().release_engine(self.model_id)

    def abort_requested(self) -> bool:
        return self.abort_reason() is not None

    def abort_reason(self) -> str | None:
        if self.model_id is None or self.released:
            return None
        pool = _server_state.engine_pool
        if pool is None:
            return None
        get_reason = getattr(pool, "get_abort_requested_reason", None)
        if callable(get_reason):
            return get_reason(self.model_id)
        is_abort_requested = getattr(pool, "is_abort_requested", None)
        if not callable(is_abort_requested):
            return None
        return "hard memory pressure" if is_abort_requested(self.model_id) else None


async def _raise_if_llm_lease_abort_requested(lease: _LLMEngineLease) -> None:
    reason = lease.abort_reason()
    if reason in ("manual admin unload", "manual unload"):
        raise HTTPException(
            status_code=409,
            detail="Request aborted because this model is being unloaded.",
        )
    if reason is not None:
        raise HTTPException(
            status_code=507,
            detail=(
                "Request aborted before scheduling because process memory "
                "pressure requested this model to unload. Retry with a shorter "
                "context or after memory pressure drops."
            ),
        )


class _CleanupStreamingResponse(StreamingResponse):
    def __init__(self, content, cleanup, **kwargs):
        super().__init__(content, **kwargs)
        self._cleanup = cleanup

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()
                await self._cleanup()


async def _release_after_stream(
    generator: AsyncIterator[str],
    lease: _LLMEngineLease,
) -> AsyncIterator[str]:
    try:
        await _raise_if_llm_lease_abort_requested(lease)
        async for chunk in generator:
            yield chunk
    finally:
        await _aclose_async_iterator(generator)
        await lease.release()


async def get_engine_for_model(
    model: str | None = None,
    *,
    lease: _LLMEngineLease | None = None,
    allow_embedding: bool = False,
) -> BaseEngine:
    """
    Get LLM engine for the specified model (or default).

    This is a convenience wrapper around get_engine() for LLM models.

    Args:
        model: Model ID to get engine for, or None for default
        allow_embedding: Also accept an EmbeddingEngine (tokenizer routes).

    Returns:
        The loaded engine

    Raises:
        HTTPException: If model not found or memory error
    """
    if lease is None:
        return await get_engine(model, EngineType.LLM, _allow_embedding=allow_embedding)

    leased: list[str] = []
    engine = await get_engine(
        model,
        EngineType.LLM,
        _lease=True,
        _leased_out=leased,
        _allow_embedding=allow_embedding,
        http_request=lease.http_request,
    )
    if leased:
        lease.model_id = leased[0]
    return engine


def _serving_model_id(
    lease: _LLMEngineLease,
    requested_model: str | None,
) -> str | None:
    """Return the exact pool model selected for an LLM request."""
    return lease.model_id or resolve_model_id(requested_model) or requested_model


def _serving_attribution(
    resolved_model: str | None,
    requested_model: str | None,
) -> str | None:
    if resolved_model == resolve_model_id(requested_model):
        return None
    return resolved_model


async def get_embedding_engine(
    model: str, http_request: FastAPIRequest
) -> EmbeddingEngine:
    """
    Get embedding engine for the specified model.

    This is a convenience wrapper around get_engine() for embedding models.

    Args:
        model: Model ID to get engine for

    Returns:
        The loaded embedding engine

    Raises:
        HTTPException: If model not found, is not an embedding model, or memory error
    """
    return await get_engine(model, EngineType.EMBEDDING, http_request=http_request)


async def get_reranker_engine(
    model: str, http_request: FastAPIRequest
) -> RerankerEngine:
    """
    Get reranker engine for the specified model.

    This is a convenience wrapper around get_engine() for reranker models.

    Args:
        model: Model ID to get engine for

    Returns:
        The loaded reranker engine

    Raises:
        HTTPException: If model not found, is not a reranker model, or memory error
    """
    return await get_engine(model, EngineType.RERANKER, http_request=http_request)


@asynccontextmanager
async def acquire_embedding_engine(model: str, http_request: FastAPIRequest):
    """Acquire an embedding engine with an atomic, eviction-proof in-use lease.

    Resolves + loads + validates exactly like get_embedding_engine, but holds
    the engine non-evictable for the duration of the request and releases the
    lease on the EXACT pool model_id the pool loaded (handles default-model
    fallback) in finally.
    """
    leased: list = []
    engine = await get_engine(
        model,
        EngineType.EMBEDDING,
        _lease=True,
        _leased_out=leased,
        http_request=http_request,
    )
    try:
        yield engine
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


@asynccontextmanager
async def acquire_reranker_engine(model: str, http_request: FastAPIRequest):
    """Acquire a reranker engine with an atomic, eviction-proof in-use lease.

    See acquire_embedding_engine for the lease/release contract.
    """
    leased: list = []
    engine = await get_engine(
        model,
        EngineType.RERANKER,
        _lease=True,
        _leased_out=leased,
        http_request=http_request,
    )
    try:
        yield engine
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


async def get_decision_engine(model: str, lease: _LLMEngineLease) -> DecisionEngine:
    """Get the decision engine for ``model`` and hold it under ``lease``.

    See get_engine for errors.
    """
    leased: list[str] = []
    engine = await get_engine(
        model,
        EngineType.DECISION,
        _lease=True,
        _leased_out=leased,
        http_request=lease.http_request,
    )
    if leased:
        lease.model_id = leased[0]
    lease.limit_gpu_power(_resolve_gpu_power_limit(None, model))
    return engine


def _resolve_baseline_sampling(
    model_settings: ModelSettings | None,
    global_sampling: SamplingDefaults,
    ocr_defaults: dict | None,
) -> tuple[dict[str, float | int | bool], dict[str, str]]:
    effective: dict[str, float | int | bool] = {}
    sources: dict[str, str] = {}

    def _set(key: str, value: float | int | bool, source: str) -> None:
        effective[key] = value
        sources[key] = source

    model_force = bool(getattr(model_settings, "force_sampling", False))
    global_force = bool(global_sampling.force_sampling)
    force = global_force or model_force
    _set(
        "force_sampling",
        force,
        "model" if model_force else ("global" if global_force else "default"),
    )

    temp = getattr(model_settings, "temperature", None)
    if temp is not None:
        _set("temperature", temp, "model")
    elif ocr_defaults and "temperature" in ocr_defaults:
        _set("temperature", ocr_defaults["temperature"], "ocr_default")
    else:
        _set("temperature", global_sampling.temperature, "global")

    top_p = getattr(model_settings, "top_p", None)
    if top_p is not None:
        _set("top_p", top_p, "model")
    else:
        _set("top_p", global_sampling.top_p, "global")

    top_k = getattr(model_settings, "top_k", None)
    if top_k is not None:
        _set("top_k", top_k, "model")
    elif not force and ocr_defaults and "top_k" in ocr_defaults:
        _set("top_k", ocr_defaults["top_k"], "ocr_default")
    else:
        _set("top_k", global_sampling.top_k, "global")

    min_p = getattr(model_settings, "min_p", None)
    if min_p is not None:
        _set("min_p", min_p, "model")
    else:
        _set("min_p", 0.0, "default")

    rep_penalty = getattr(model_settings, "repetition_penalty", None)
    if rep_penalty is not None:
        _set("repetition_penalty", rep_penalty, "model")
    elif ocr_defaults and "repetition_penalty" in ocr_defaults:
        _set("repetition_penalty", ocr_defaults["repetition_penalty"], "ocr_default")
    else:
        _set("repetition_penalty", global_sampling.repetition_penalty, "global")

    presence_penalty = getattr(model_settings, "presence_penalty", None)
    if presence_penalty is not None:
        _set("presence_penalty", presence_penalty, "model")
    else:
        _set("presence_penalty", 0.0, "default")

    return effective, sources


def _resolve_max_tokens(
    req_max_tokens: int | None,
    model_settings: ModelSettings | None,
    ocr_defaults: dict | None,
) -> int:
    if req_max_tokens is not None:
        return req_max_tokens
    if model_settings is not None and model_settings.max_tokens is not None:
        return model_settings.max_tokens
    if ocr_defaults and "max_tokens" in ocr_defaults:
        return ocr_defaults["max_tokens"]
    return _server_state.sampling.max_tokens


def get_sampling_params(
    req_temperature: float | None,
    req_top_p: float | None,
    model_id: str | None = None,
    req_top_k: int | None = None,
    req_repetition_penalty: float | None = None,
    req_min_p: float | None = None,
    req_presence_penalty: float | None = None,
    req_frequency_penalty: float | None = None,
    req_max_tokens: int | None = None,
    ocr_defaults: dict | None = None,
    req_xtc_probability: float | None = None,
    req_xtc_threshold: float | None = None,
) -> tuple[float, float, int, float, float, float, float, int, float, float]:
    """
    Get effective sampling parameters with per-model settings support.

    Priority:
    - If force_sampling is True (global or model level): force sampling knobs
      that affect token selection.
    - max_tokens is an output length cap, so it always uses
      request > model settings > ocr_defaults > global defaults.
    - Otherwise: request > model settings > ocr_defaults > global defaults.

    Returns:
        tuple of (temperature, top_p, top_k, repetition_penalty, min_p, presence_penalty, frequency_penalty, max_tokens, xtc_probability, xtc_threshold)
    """
    global_sampling = _server_state.sampling

    # Get per-model (or exposed-profile) settings if available
    model_settings = get_model_settings_for_request(model_id)

    # Resolve alias so physical-model defaults can still be found by real model ID
    model_id = resolve_model_id(model_id)

    # Resolve OCR defaults if not provided by caller
    if ocr_defaults is None and model_id:
        ocr_defaults = _get_ocr_defaults(model_id)

    baseline, _ = _resolve_baseline_sampling(
        model_settings, global_sampling, ocr_defaults
    )
    force = bool(baseline["force_sampling"])

    temperature = (
        req_temperature
        if not force and req_temperature is not None
        else float(baseline["temperature"])
    )
    top_p = (
        req_top_p
        if not force and req_top_p is not None
        else float(baseline["top_p"])
    )
    top_k = (
        req_top_k
        if not force and req_top_k is not None
        else int(baseline["top_k"])
    )
    repetition_penalty = (
        req_repetition_penalty
        if req_repetition_penalty is not None
        else float(baseline["repetition_penalty"])
    )
    min_p = req_min_p if req_min_p is not None else float(baseline["min_p"])
    presence_penalty = (
        req_presence_penalty
        if req_presence_penalty is not None
        else float(baseline["presence_penalty"])
    )

    # Frequency penalty: request > model settings > default (0.0)
    if req_frequency_penalty is not None:
        frequency_penalty = req_frequency_penalty
    elif (
        model_settings
        and getattr(model_settings, "frequency_penalty", None) is not None
    ):
        frequency_penalty = model_settings.frequency_penalty
    else:
        frequency_penalty = 0.0

    max_tokens = _resolve_max_tokens(req_max_tokens, model_settings, ocr_defaults)

    # XTC probability: request > default (0.0 = disabled)
    xtc_probability = req_xtc_probability if req_xtc_probability is not None else 0.0

    # XTC threshold: request > default (0.1 = safe default when probability is set)
    xtc_threshold = req_xtc_threshold if req_xtc_threshold is not None else 0.1

    logger.debug(
        f"Sampling params: temperature={temperature}, top_p={top_p}, top_k={top_k}, "
        f"repetition_penalty={repetition_penalty}, min_p={min_p}, presence_penalty={presence_penalty}, "
        f"frequency_penalty={frequency_penalty}, max_tokens={max_tokens}, "
        f"xtc_probability={xtc_probability}, xtc_threshold={xtc_threshold}"
        f"{' (forced)' if force else ''}"
        f"{f' (model: {model_id})' if model_id else ''}"
    )
    return (
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
        presence_penalty,
        frequency_penalty,
        max_tokens,
        xtc_probability,
        xtc_threshold,
    )


def _strip_synthetic_think_prefix(chunk_text: str, think_tag: str) -> str:
    return (
        chunk_text[len(think_tag) :] if chunk_text.startswith(think_tag) else chunk_text
    )


def _resolve_thinking_budget(request, model_id: str | None) -> int | None:
    """Resolve thinking budget: request param > model settings > None."""
    # Check request-level override (OpenAI format)
    req_budget = getattr(request, "thinking_budget", None)
    # For Anthropic: check thinking.budget_tokens
    if req_budget is None and hasattr(request, "thinking") and request.thinking:
        req_budget = getattr(request.thinking, "budget_tokens", None)
    if req_budget is not None:
        return req_budget
    ms = get_model_settings_for_request(model_id)
    if ms and ms.thinking_budget_enabled and ms.thinking_budget_tokens:
        return ms.thinking_budget_tokens
    return None


def _resolve_gpu_power_limit(request, model_id: str | None) -> int | None:
    """Return the lower of the request and model-settings GPU power caps."""
    limits = [getattr(request, "gpu_power_limit_w", None)]
    ms = get_model_settings_for_request(model_id)
    if ms:
        limits.append(ms.gpu_power_limit_w)
    # Responses requests keep extra fields unvalidated.
    limits = [
        watts
        for watts in limits
        if type(watts) is int
        and gpu_power.MIN_WATTS <= watts <= gpu_power.MAX_WATTS
    ]
    return min(limits) if limits else None


def _no_repeat_ngram_kwargs(request) -> dict[str, int]:
    size = getattr(request, "no_repeat_ngram_size", None)
    if not size:
        return {}
    window = getattr(request, "ngram_window", None) or 0
    return {"no_repeat_ngram_size": size, "ngram_window": window}


def _reject_unsupported_fields(request, engine: BaseEngine) -> None:
    for name in engine.unsupported_request_fields:
        if getattr(request, name, None):
            raise InvalidRequestError(
                f"{name} is not supported for this model.", field=name
            )


_MAX_LOGIT_BIAS_ENTRIES = 300


def _parse_logit_bias(request, engine: BaseEngine) -> dict[str, dict[int, float]]:
    raw = getattr(request, "logit_bias", None)
    if not raw:
        return {}
    if len(raw) > _MAX_LOGIT_BIAS_ENTRIES:
        raise InvalidRequestError(
            f"logit_bias names {len(raw)} tokens; at most {_MAX_LOGIT_BIAS_ENTRIES} are allowed.",
            field="logit_bias",
        )
    vocab_size = resolve_vocab_size(
        getattr(engine, "_vlm_model", None) or getattr(engine, "_model", None)
    )
    bias: dict[int, float] = {}
    for key, value in raw.items():
        if not (key.isascii() and key.isdigit()):
            raise InvalidRequestError(
                f"logit_bias key {key!r} is not a non-negative integer token id.",
                field="logit_bias",
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not -100.0 <= float(value) <= 100.0
        ):
            raise InvalidRequestError(
                f"logit_bias value for token {key!r} must be between -100 and 100.",
                field="logit_bias",
            )
        token_id = int(key)
        if vocab_size is not None and token_id >= vocab_size:
            raise InvalidRequestError(
                f"logit_bias token id {token_id} is out of range for vocabulary size {vocab_size}.",
                field="logit_bias",
            )
        bias[token_id] = float(value)
    return {"logit_bias": bias}


_SAMPLING_NUMBER_RANGES = (
    ("min_p", 0.0, 1.0),
    ("xtc_probability", 0.0, 1.0),
    ("xtc_threshold", 0.0, 0.5),
    ("repetition_penalty", 0.0, None),
    ("temperature", 0.0, None),
    ("top_p", None, None),
    ("presence_penalty", None, None),
    ("frequency_penalty", None, None),
)


def _validate_sampling_params(request) -> None:
    for name, low, high in _SAMPLING_NUMBER_RANGES:
        if name == "xtc_threshold" and not getattr(request, "xtc_probability", None):
            continue
        value = getattr(request, name, None)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (low is not None and value < low)
            or (high is not None and value > high)
        ):
            expected = "a finite number"
            if low is not None and high is not None:
                expected = f"a number between {low} and {high}"
            elif low is not None:
                expected = f"a number of at least {low}"
            raise InvalidRequestError(
                f"{name} must be {expected}, but is {value!r}.",
                field=name,
            )


def _ignore_eos_kwargs(request) -> dict[str, bool]:
    return {"ignore_eos": True} if getattr(request, "ignore_eos", False) else {}


def _profile_kwargs(
    engine: BaseEngine, model_id: str, resolved_model: str
) -> dict[str, bool | float | str | None]:
    sm = _server_state.settings_manager
    adapters = getattr(engine, "lora_adapters", None)
    draft = getattr(engine, "specprefill_draft_path", None)
    if sm is None or not (adapters or draft):
        return {}
    runtime = sm.get_exposed_profile_runtime_settings_for_request(model_id)
    kwargs = {}
    if runtime and adapters:
        kwargs["adapter"] = runtime[1].lora_adapter or None
    if not draft:
        return kwargs
    settings = runtime[1] if runtime else sm.get_settings(resolved_model)
    return kwargs | {
        "specprefill": specprefill_draft(settings) == engine.specprefill_draft_path,
        "specprefill_keep_pct": settings.specprefill_keep_pct or DEFAULT_KEEP_RATE,
        "specprefill_threshold": settings.specprefill_threshold or DEFAULT_THRESHOLD,
    }


def _cache_kwargs(http_request: FastAPIRequest | None) -> dict[str, bool]:
    if http_request is None:
        return {}
    headers = http_request.headers
    if headers.get("X-oMLX-Cache", "").strip().lower() == "off":
        return {"bypass_prefix_cache": True}
    if headers.get("X-oMLX-Cache-Store", "").strip().lower() == "off":
        return {"skip_cache_store": True}
    return {}


def get_model_settings_for_request(model_id: str | None):
    """Return settings for the requested API model name via ModelSettingsManager."""
    sm = _server_state.settings_manager
    if not model_id or sm is None:
        return None

    resolved_model_id = resolve_model_id(model_id)
    if not hasattr(sm, "get_settings_for_request"):
        return sm.get_settings(resolved_model_id or model_id)

    return sm.get_settings_for_request(
        model_id,
        resolved_model_id=resolved_model_id,
    )


def get_claude_tier_aliases() -> dict[str, str]:
    """Return derived Claude Desktop tier aliases from global settings.

    Each entry maps a public slot ID (``claude-opus`` /
    ``claude-sonnet`` / ``claude-haiku``) to the model
    configured in the matching Claude Code tier. Returns an empty dict
    when Claude Desktop exposure is disabled (the default) or no tier is
    configured.
    """
    gs = _server_state.global_settings
    if gs is None:
        return {}
    return build_claude_tier_aliases(getattr(gs, "claude_code", None))


def _pool_resolve_model_id(
    pool, model_id: str, settings_manager, tier_aliases=None
) -> str:
    """Resolve via the pool, threading Claude tier aliases when present."""
    if not tier_aliases:
        return pool.resolve_model_id(model_id, settings_manager)
    return pool.resolve_model_id(
        model_id, settings_manager, claude_tier_aliases=tier_aliases
    )


def resolve_model_id(model_id: str | None) -> str | None:
    """Resolve a model alias to its real model ID.

    Returns the resolved ID, or the original value if no alias match.
    """
    if model_id is None:
        return None
    pool = _server_state.engine_pool
    if pool is None:
        return model_id
    return _pool_resolve_model_id(
        pool, model_id, _server_state.settings_manager, get_claude_tier_aliases()
    )


async def _ensure_tokenizer_for_system_probe(
    engine: BaseEngine, messages: list
) -> None:
    """Load lazy engines before probing mid-conversation system placement."""
    if not has_nonleading_system_message(messages):
        return
    if getattr(engine, "tokenizer", None) is not None:
        return
    await engine.start()


def _unsupported_mid_system_policy() -> str:
    settings = _server_state.global_settings
    preserve_cache = True
    if settings is not None:
        preserve_cache = bool(
            getattr(settings.server, "preserve_mid_system_cache", True)
        )
    return "user_note_safe" if preserve_cache else "strict"


def _format_generation_speed_for_log(
    output,
    tokens_per_sec: float,
    *,
    is_diffusion: bool,
) -> str:
    if not is_diffusion:
        return f"{tokens_per_sec:.1f} tok/s"

    parts = [f"{tokens_per_sec:.1f} tok/s e2e"]
    output_tps = float(getattr(output, "generation_tps", 0.0) or 0.0)
    if output_tps > 0:
        parts.append(f"output={output_tps:.1f} tok/s")
    canvas_tps = float(getattr(output, "diffusion_canvas_tps", 0.0) or 0.0)
    if canvas_tps > 0:
        parts.append(f"canvas={canvas_tps:.1f} tok/s")
    prompt_tps = float(getattr(output, "prompt_tps", 0.0) or 0.0)
    if prompt_tps > 0:
        parts.append(f"prompt={prompt_tps:.1f} tok/s")
    work_tps = float(getattr(output, "diffusion_work_tps", 0.0) or 0.0)
    if work_tps > 0:
        parts.append(f"work={work_tps:.1f} tok/s")
    steps = int(getattr(output, "diffusion_denoising_steps", 0) or 0)
    if steps > 0:
        parts.append(f"steps={steps}")
    return ", ".join(parts)


def _resolve_metric_durations(
    output,
    *,
    is_diffusion: bool,
    prefill_duration: float = 0.0,
    generation_duration: float = 0.0,
) -> tuple[float, float]:
    if not is_diffusion:
        return prefill_duration, generation_duration

    prompt_tps = float(getattr(output, "prompt_tps", 0.0) or 0.0)
    if prompt_tps > 0:
        prefill_duration = output.prompt_tokens / prompt_tps

    generation_tps = float(getattr(output, "generation_tps", 0.0) or 0.0)
    if generation_tps > 0:
        generation_duration = output.completion_tokens / generation_tps

    return prefill_duration, generation_duration


def _usage_timing_fields(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    ttft: float | None,
    prefill_duration: float,
    generation_duration: float,
    cached_tokens: int = 0,
) -> dict:
    """Timing fields for a non-streaming Usage, computed like the final streaming chunk.

    The prompt rate counts only the tokens prefilled in this request: cached
    prefix tokens were restored, not computed, during prefill_duration.
    """
    computed = max(prompt_tokens - (cached_tokens or 0), 0)
    return {
        "time_to_first_token": round(ttft, 2) if ttft is not None else None,
        "prompt_eval_duration": (
            round(prefill_duration, 2) if prefill_duration > 0 else None
        ),
        "generation_duration": round(generation_duration, 2),
        "prompt_tokens_per_second": (
            round(computed / prefill_duration, 2) if prefill_duration > 0 else None
        ),
        "generation_tokens_per_second": (
            round(completion_tokens / generation_duration, 2)
            if generation_duration > 0
            else None
        ),
    }


def _get_ocr_defaults(model_id: str | None) -> dict | None:
    """Get OCR generation defaults for a model, or None if not an OCR model."""
    if model_id is None:
        return None
    pool = _server_state.engine_pool
    if pool is None:
        return None
    entry = pool.get_entry(model_id)
    if entry is None:
        return None
    from .engine.vlm import OCR_MODEL_GENERATION_DEFAULTS, OCR_MODEL_TYPES

    cmt = getattr(entry, "config_model_type", "")
    if cmt in OCR_MODEL_TYPES:
        return OCR_MODEL_GENERATION_DEFAULTS.get(cmt)
    return None


def _configured_max_context_window(model_id: str | None = None) -> int | None:
    """
    Get the configured max context window limit.

    Resolution:
        1. **Per-model override** (admin UI / settings.json) — always
           wins. An operator who has set a per-model number knows what
           they want; ``max_context_window_policy`` does not clamp it.
        2. **Model-config-discovered native context length** (#1308),
           optionally clamped by the operator policy: if
           ``sampling.max_context_window_policy`` is set, return
           ``min(native, policy)``; otherwise return ``native`` as-is.
        3. **Fallback default** from ``SamplingSettings.max_context_window``
           — only used when neither tier 1 nor tier 2 yields a value.
           Treated as a default, NOT capped by the policy; existing
           ``settings.json`` files carrying the historical ``32768``
           default keep working unchanged after upgrade.

    The policy field is intentionally nullable and unset by default so
    no existing install behavior shifts. Setting it engages
    ``min(native, policy)`` across every model whose native context is
    discoverable; per-model overrides remain the operator's escape
    hatch for individual models that should exceed the policy.

    Returns:
        Max context window token count, or ``None`` if no tier resolves
        (only possible when neither the model nor the global default
        provides a value, which shouldn't happen in practice).
    """
    # Resolve alias for physical model metadata, but keep requested alias settings.
    requested_model_id = model_id
    model_settings = get_model_settings_for_request(requested_model_id)
    model_id = resolve_model_id(model_id)

    # Priority 1: explicit per-model override (not capped by policy)
    if model_settings and model_settings.max_context_window is not None:
        return model_settings.max_context_window

    # Priority 2: model-native context, optionally clamped by policy
    pool = _server_state.engine_pool
    if model_id and pool is not None:
        entry = pool.get_entry(model_id)
        if entry is not None and entry.model_context_length is not None:
            native = entry.model_context_length
            policy = getattr(_server_state.sampling, "max_context_window_policy", None)
            if policy is not None and policy > 0:
                return min(native, policy)
            return native

    # Priority 3: fallback default (not capped — preserves legacy
    # settings.json behavior).
    return _server_state.sampling.max_context_window


def get_max_context_window(model_id: str | None = None) -> int | None:
    """
    Get effective max context window limit.

    The configured limit (see ``_configured_max_context_window``), lowered to
    the context a loaded engine planned for itself: Splash fits its window to
    its memory budget, and a longer prompt should get the standard context
    overflow error here rather than a failure inside Splash.
    """
    pool = _server_state.engine_pool
    settings = _server_state.global_settings
    if (
        model_id
        and pool is not None
        and settings is not None
        and settings.model.model_fallback
        and pool.get_entry(resolve_model_id(model_id)) is None
    ):
        model_id = _server_state.default_model or model_id
    limit = _configured_max_context_window(model_id)
    if not model_id or pool is None:
        return limit
    entry = pool.get_entry(resolve_model_id(model_id))
    planned = getattr(getattr(entry, "engine", None), "max_context_tokens", None)
    if isinstance(planned, int) and planned > 0 and (limit is None or planned < limit):
        return planned
    return limit


def get_embedding_max_length(
    model_id: str | None = None,
    request_max_length: int | None = None,
) -> int | None:
    """Get max token length for embedding requests.

    Returns ``None`` when neither the request nor the server's
    ``max_context_window`` pins a limit, so the embedding model resolves its
    own configured context length (``max_position_embeddings`` / tokenizer
    ``model_max_length`` in ``MLXEmbeddingModel._resolve_max_length``) instead
    of re-truncating long-context models at the legacy 512-token cap (#1687).
    """
    if request_max_length is not None:
        return request_max_length

    return get_max_context_window(model_id)


def get_rerank_max_length(
    model_id: str | None = None,
    request_max_length: int | None = None,
) -> int | None:
    """Get max token length for a rerank query-document pair.

    Mirrors ``get_embedding_max_length`` (#1687). An explicit request value
    wins; otherwise a per-model ``max_context_window`` override (set in the
    admin model settings, the same field LLM/VLM and embedding models use)
    applies. When neither is set it returns ``None`` so the reranker resolves
    its own declared ``model_max_length`` instead of being capped at the
    legacy 8192 default. The global sampling default is deliberately not
    consulted here: it is tuned for chat models and would under- or over-cap a
    reranker whose ceiling is a property of the weights, not the session.
    """
    if request_max_length is not None:
        return request_max_length

    settings = get_model_settings_for_request(model_id)
    if settings is not None and settings.max_context_window is not None:
        return settings.max_context_window
    return None


def _prepare_chat_prompt_for_request(
    engine: BaseEngine,
    messages: list,
    tools: list | None = None,
    chat_template_kwargs: dict | None = None,
    is_partial: bool | None = None,
) -> tuple[int, tuple[str, list[int]] | None]:
    # Subclasses (e.g. distributed) have their own prompt handling.
    if type(engine) in (BatchedEngine, VLMBatchedEngine):
        prepared = engine.prepare_chat_prompt(
            messages, tools, chat_template_kwargs, is_partial
        )
        return len(prepared[1]) + getattr(prepared, "image_tokens", 0), prepared
    if type(engine) is SplashEngine and not is_partial:
        prepared = engine.prepare_chat_prompt(messages, tools, chat_template_kwargs)
        if prepared is not None:
            return len(prepared[1]), prepared
    return (
        engine.count_chat_tokens(
            messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
        ),
        None,
    )


async def _prepare_prompt_off_loop(engine: BaseEngine, prepare, *args, **kwargs):
    if type(engine) in (BatchedEngine, VLMBatchedEngine, SplashEngine):
        return await asyncio.to_thread(prepare, engine, *args, **kwargs)
    return prepare(engine, *args, **kwargs)


class _ContextLengthExceededError(HTTPException):
    # Clients compact only on overflow errors they recognize: this OpenAI code,
    # "prompt is too long: N tokens > M", or "maximum context length".
    code = "context_length_exceeded"


def validate_context_window(
    num_prompt_tokens: int, model_id: str | None = None
) -> None:
    """
    Validate that prompt token count does not exceed max context window.

    Raises HTTPException 400 if the prompt is too long.
    """
    max_ctx = get_max_context_window(model_id)
    if max_ctx and num_prompt_tokens > max_ctx:
        raise _ContextLengthExceededError(
            status_code=400,
            detail=(
                f"Prompt is too long: {num_prompt_tokens} tokens > "
                f"{max_ctx} maximum context length"
            ),
        )


def _select_default_model(pool: EnginePool, *, had_models: bool) -> None:
    available = pool.get_model_ids()
    current = _server_state.default_model
    settings_manager = _server_state.settings_manager
    settings_default = (
        settings_manager.get_default_model_id()
        if settings_manager is not None
        else None
    )
    if settings_default in available:
        _server_state.default_model = settings_default
        return
    cleared = current is None and had_models
    if cleared or current in available:
        return
    if settings_default and available:
        logger.warning(
            f"Default model '{settings_default}' not found, using first model"
        )
    _server_state.default_model = available[0] if available else None


async def _refresh_models_after_download() -> None:
    if _server_state.engine_pool and _server_state.settings_manager:
        pool = _server_state.engine_pool
        had_models = bool(pool.get_model_ids())
        pinned = _server_state.settings_manager.get_pinned_model_ids()
        pool.discover_models(pinned_models=pinned)
        pool.apply_settings_overrides(_server_state.settings_manager)
        _select_default_model(pool, had_models=had_models)
        logger.info("Model pool refreshed after download completion")


def init_server(
    model_dirs: str | list[str],
    scheduler_config=None,
    api_key: str | None = None,
    global_settings: object | None = None,
):
    """
    Initialize server with model directories for multi-model serving.

    Args:
        model_dirs: Path or list of paths to directories containing model subdirectories
        scheduler_config: Scheduler config for BatchedEngine
        api_key: API key for authentication (optional)
        global_settings: GlobalSettings instance (optional)

    Note:
        - Pinned models and default model are managed via admin page (model_settings.json)
        - Sampling parameters (max_tokens, temperature, etc.) are per-model settings

    Raises:
        ValueError: If network authentication is unsafe, the model directory
            doesn't exist, or no models are found.
    """
    from pathlib import Path

    from .model_settings import ModelSettingsManager
    from .utils.network import network_auth_error

    if global_settings is not None:
        auth_error = network_auth_error(
            global_settings.server.host,
            api_key,
            global_settings.auth.skip_api_key_verification,
        )
        if auth_error:
            raise ValueError(auth_error)

    if global_settings is not None:
        global_settings.ensure_inference_auth_setting()

    # Store API key
    _server_state.api_key = api_key
    _server_state.global_settings = global_settings
    _server_state.bind_host = (
        global_settings.server.host if global_settings is not None else None
    )
    if allows_unauthenticated_inference():
        logger.warning(
            "Unauthenticated inference is enabled on %s. Anyone who can connect "
            "can use inference, stored Responses, audio, MCP tools, and web "
            "search/fetch. Management endpoints still require authentication "
            "on non-loopback binds.",
            _server_state.bind_host,
        )
    if mlx_lacks_nax_kernels():
        logger.warning(
            "This Mac supports NAX, but the installed mlx.metallib has no NAX "
            "kernels, so models run slower. Install the macos26-27 DMG or an "
            "mlx-metal wheel for macOS 26 or newer."
        )
    from .cluster.exposure import distributed_inference_enabled as is_enabled

    _server_state.distributed_inference_enabled = is_enabled(global_settings)
    if _server_state.distributed_inference_enabled:
        _register_cluster_routes()
    response_state_dir = None
    # Keep Responses state in memory while the SSD cache dir is unavailable.
    if global_settings and not global_settings.cache.is_ssd_cache_dir_unavailable():
        response_state_dir = (
            global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
            / "response-state"
        )
    _server_state.responses_store = ResponseStore(state_dir=response_state_dir)

    # Initialize auth with persistent secret key
    if global_settings:
        if not global_settings.auth.secret_key:
            import secrets as _secrets

            global_settings.auth.secret_key = _secrets.token_hex(32)
            global_settings.save()
            logger.info("Generated and saved new auth secret key")
        from .admin.auth import init_auth

        init_auth(
            global_settings.auth.secret_key, lambda: _server_state.global_settings
        )

    # Configure CORS middleware from settings
    cors_origins = global_settings.server.cors_origins if global_settings else ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"CORS origins: {cors_origins}")

    # Initialize model settings manager
    base_path = (
        Path(global_settings.base_path) if global_settings else Path.home() / ".omlx"
    )
    _server_state.settings_manager = ModelSettingsManager(base_path)
    _server_state.gpu_power_limiter = gpu_power.GpuPowerLimiter(base_path)
    _server_state.gpu_power_limiter.recover()

    # Get pinned models from settings file only (managed via admin page)
    pinned_models = _server_state.settings_manager.get_pinned_model_ids()

    # Load default sampling values from global settings
    # Per-model settings will override these via get_sampling_params()
    if global_settings and global_settings.sampling:
        _server_state.sampling = SamplingDefaults(
            max_context_window=global_settings.sampling.max_context_window,
            max_context_window_policy=getattr(
                global_settings.sampling, "max_context_window_policy", None
            ),
            max_tokens=global_settings.sampling.max_tokens,
            temperature=global_settings.sampling.temperature,
            top_p=global_settings.sampling.top_p,
            top_k=global_settings.sampling.top_k,
            repetition_penalty=getattr(
                global_settings.sampling, "repetition_penalty", 1.0
            ),
        )
    else:
        _server_state.sampling = SamplingDefaults()

    # Normalize model_dirs to list
    if isinstance(model_dirs, str):
        dir_list = [model_dirs]
    else:
        dir_list = list(model_dirs)
    if global_settings and hasattr(global_settings, "get_effective_model_dirs"):
        dir_list = [str(d) for d in global_settings.get_effective_model_dirs()]

    # Create directories if needed
    for md in dir_list:
        try:
            if create_model_dir(Path(md)):
                logger.warning(f"Model directory created (empty): {md}")
        except OSError as e:
            logger.warning(f"Model directory unavailable, skipping: {md} ({e})")

    # Create engine pool. The pool consults enforcer.get_final_ceiling()
    # for pre-load admission — wired up later in startup once the enforcer
    # is constructed.
    _server_state.engine_pool = EnginePool(
        scheduler_config=scheduler_config,
    )
    _server_state.engine_pool.configure_gpu_keep_warm(
        global_settings.server.gpu_keep_warm_interval if global_settings else 0.5,
        (
            global_settings.server.gpu_keep_warm_idle_window
            if global_settings
            else 300.0
        ),
    )
    from .cluster.pairing import configure_pairing_manager
    from .cluster.registry import (
        configure_cluster_registry,
        configure_device_registry,
        get_device_registry,
    )
    from .cluster.strategy_benchmarks import configure_strategy_benchmark_store

    _server_state.engine_pool._cluster_registry = configure_cluster_registry(base_path)
    configure_strategy_benchmark_store(base_path)
    # Cluster: stable node identity + trusted device inventory. Best
    # effort — a failure here must never block local inference. Configured
    # before the pairing manager so pairing approvals persist into the real
    # device registry instead of the schema-compatible fallback store.
    try:
        from .cluster.identity import configure_node_identity

        configure_node_identity(base_path)
        configure_device_registry(base_path / "cluster" / "devices.json")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Cluster identity/device stores unavailable: %s", exc)
    try:
        device_registry = get_device_registry()
    except RuntimeError:
        device_registry = None
    # Cluster pairing manager, bridged onto Module A's DeviceRegistry when
    # available (DeviceRegistryBridge adapts the API and fails loudly on
    # drift); otherwise the schema-compatible fallback store is used. Resolve
    # capabilities lazily because the discovery service starts later.
    from .cluster.discovery import announced_addrs, announced_caps

    configure_pairing_manager(
        base_path,
        registry=device_registry,
        caps_provider=announced_caps,
        address_provider=announced_addrs,
        http_port=global_settings.server.port if global_settings else 8000,
    )

    # Discover models (use pinned models from settings file)
    _server_state.engine_pool._settings_manager = _server_state.settings_manager
    if global_settings:
        _server_state.engine_pool.single_model_mode = (
            global_settings.model.single_model_mode
        )
    _server_state.engine_pool.discover_models(dir_list, pinned_models)
    _server_state.engine_pool.apply_settings_overrides(_server_state.settings_manager)

    if _server_state.engine_pool.model_count == 0:
        logger.warning(
            f"No models found in {', '.join(dir_list)}. Add models to serve them."
        )

    # Set default model (from settings file, fallback to first model)
    _select_default_model(_server_state.engine_pool, had_models=False)

    # Reset server metrics for fresh start (with all-time persistence)
    stats_path = base_path / "stats.json"
    reset_server_metrics(
        stats_path=stats_path,
        usage_history_enabled=getattr(
            getattr(global_settings, "usage", None), "usage_history", True
        ),
    )

    logger.info(
        f"Server initialized with {_server_state.engine_pool.model_count} models"
    )
    if _server_state.default_model:
        logger.info(f"Default model: {_server_state.default_model}")
    else:
        logger.info("No default model (no models available)")
    if global_settings and getattr(global_settings, "memory", None):
        logger.info(
            f"Memory guard tier: {global_settings.memory.memory_guard_tier} "
            f"(guard {'on' if global_settings.memory.prefill_memory_guard else 'off'})"
        )
    logger.info(f"Default max tokens: {_server_state.sampling.max_tokens}")
    if api_key:
        logger.info("API key authentication: enabled")

    # Initialize HuggingFace downloader
    from .admin.hf_downloader import HFDownloader
    from .admin.routes import set_hf_downloader
    from .settings import resolve_default_base_path

    tasks_base = (
        Path(global_settings.base_path)
        if global_settings is not None
        else resolve_default_base_path()
    )

    _server_state.hf_downloader = HFDownloader(
        model_dir=dir_list[0],  # Downloads go to primary directory
        on_complete=_refresh_models_after_download,
        tasks_file=tasks_base / "hf_download_tasks.json",
    )
    set_hf_downloader(_server_state.hf_downloader)
    logger.info("HF Downloader initialized")

    # Initialize ModelScope downloader (optional - requires modelscope SDK)
    try:
        from .admin.ms_downloader import MS_SDK_AVAILABLE, MSDownloader

        if MS_SDK_AVAILABLE:
            from .admin.routes import set_ms_downloader

            _server_state.ms_downloader = MSDownloader(
                model_dir=dir_list[0],
                on_complete=_refresh_models_after_download,
                tasks_file=tasks_base / "ms_download_tasks.json",
            )
            set_ms_downloader(_server_state.ms_downloader)
            logger.info("ModelScope Downloader initialized")
        else:
            logger.info("ModelScope SDK not installed, MS downloader disabled")
    except ImportError:
        logger.info("ModelScope support not available")

    # Initialize oQ Quantizer
    from .admin.oq_manager import OQManager
    from .admin.routes import set_oq_manager

    _server_state.oq_manager = OQManager(
        model_dirs=[str(d) for d in dir_list],
        on_complete=_refresh_models_after_download,
    )
    set_oq_manager(_server_state.oq_manager)
    logger.info("oQ Quantizer initialized")

    # Initialize HuggingFace uploader
    from .admin.hf_uploader import HFUploader
    from .admin.routes import set_hf_uploader

    _server_state.hf_uploader = HFUploader(
        model_dirs=[str(d) for d in dir_list],
    )
    set_hf_uploader(_server_state.hf_uploader)
    logger.info("HF Uploader initialized")


_KEEPALIVE_SENTINEL = object()

_KEEPALIVE_COMMENT = ": keep-alive\n\n"
# The delta carries "role":"assistant" because this frame is the FIRST event
# of every stream and some accumulators type the whole stream from the first
# chunk's role: LangChain.js builds a generic ChatMessageChunk when it is
# absent, and merging the real chunks into it silently discards all
# tool_call_chunks (#2074, hits n8n AI Agent workflows). Cloud APIs open every
# stream with a role chunk, so clients rely on it; the OpenAI SDKs, openai-go,
# and LangChain all tolerate the duplicate role in later chunks.
_KEEPALIVE_CHAT_CHUNK = (
    'data: {"id":"chatcmpl-keepalive","object":"chat.completion.chunk",'
    '"created":0,"model":"keepalive",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":""},'
    '"finish_reason":null}]}\n\n'
)
_KEEPALIVE_COMPLETION_CHUNK = (
    'data: {"id":"cmpl-keepalive","object":"text_completion","created":0,'
    '"model":"keepalive",'
    '"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":null}]}\n\n'
)


def _completion_keepalive_chunk(response_id: str, model: str) -> str:
    """Keepalive with the stream's id/model and a current creation timestamp.

    See ``_chat_keepalive_chunk`` for why each identity field must match.
    """
    return (
        'data: {"id":"' + response_id + '","object":"text_completion",'
        '"created":' + str(int(time.time())) + ","
        '"model":' + json.dumps(model) + ","
        '"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":null}]}\n\n'
    )


_KEEPALIVE_ANTHROPIC_PING = 'event: ping\ndata: {"type":"ping"}\n\n'


@dataclass
class _ResponsesStreamState:
    """Share response identity and event ordering with prefill keepalives."""

    sequence_number: int = 0
    response: dict | None = None
    prefilling: bool = True

    def next_sequence(self) -> int:
        self.sequence_number += 1
        return self.sequence_number

    def keepalive(self) -> str | None:
        # response.created must come first. Once model output starts, do not
        # send the initial empty-output snapshot over an active response.
        if self.response is None or not self.prefilling:
            return None
        return format_sse_event(
            "response.in_progress",
            {
                "type": "response.in_progress",
                "response": self.response,
                "sequence_number": self.next_sequence(),
            },
        )


def _resolve_keepalive(
    protocol: str, *, responses_state: _ResponsesStreamState | None = None
) -> str | Callable[[], str | None] | None:
    """Pick a wire-level keepalive frame for the given API protocol.

    Returns None when the configured mode disables keepalive for this protocol.
    Modes: "chunk" (default, protocol-aware), "comment" (legacy SSE comment),
    "off" (no keepalive). Some clients (e.g. OpenClaw / WorkBuddy) cannot parse
    SSE comment lines, so the chunk mode emits valid no-op events instead.
    """
    global_settings = _server_state.global_settings
    mode = "chunk"
    if global_settings is not None:
        mode = getattr(global_settings.server, "sse_keepalive_mode", "chunk")
    if mode == "off":
        return None
    if mode == "comment":
        return _KEEPALIVE_COMMENT
    if protocol == "openai_chat":
        return _KEEPALIVE_CHAT_CHUNK
    if protocol == "openai_completion":
        return _KEEPALIVE_COMPLETION_CHUNK
    if protocol == "anthropic":
        return _KEEPALIVE_ANTHROPIC_PING
    if protocol == "openai_responses":
        # Responses events need the real response id and a fresh sequence
        # number, so a static frame cannot be reused here.
        return responses_state.keepalive if responses_state is not None else None
    return None


def _chat_keepalive_chunk(response_id: str, model: str) -> str:
    """Keepalive with the stream's id/model and a current creation timestamp.

    The static ``_KEEPALIVE_CHAT_CHUNK`` carries a sentinel id
    (``chatcmpl-keepalive``) that differs from the real completion chunks.
    Strict OpenAI stream accumulators (e.g. the official ``openai-go`` SDK)
    assume every chunk in one streamed completion shares a single ``id``: they
    latch the first chunk's id and silently drop later chunks whose id differs,
    discarding the real ``tool_calls``/``finish_reason``/``usage``. Emitting the
    keepalive with the stream's own ``response_id`` makes it a true no-op for
    those clients while remaining a parseable data event for clients that can't
    handle SSE comment lines.

    Callers pass ``request.model`` because every real chunk carries it: clients
    that latch the stream's model and ``created`` from the first chunk would
    otherwise report the sentinel ``"keepalive"`` model and epoch 0. The frame
    is built when the stream is set up, so ``created`` is stamped then, just as
    each real chunk stamps its own creation time.

    The delta must also carry ``"role":"assistant"`` — see the comment on
    ``_KEEPALIVE_CHAT_CHUNK`` (accumulators that type the stream from the
    first chunk's role drop tool_call_chunks without it, #2074).
    """
    return (
        'data: {"id":"' + response_id + '","object":"chat.completion.chunk",'
        '"created":' + str(int(time.time())) + ","
        '"model":' + json.dumps(model) + ","
        '"choices":[{"index":0,"delta":{"role":"assistant","content":""},'
        '"finish_reason":null}]}\n\n'
    )


async def _safe_anext(ait):
    """Wrapper for __anext__ that converts StopAsyncIteration to a sentinel.

    StopAsyncIteration cannot propagate through asyncio.Task (raises RuntimeError),
    so we catch it here and return a sentinel value instead.
    """
    try:
        return await ait.__anext__()
    except StopAsyncIteration:
        return _KEEPALIVE_SENTINEL


async def _aclose_async_iterator(iterator: object) -> None:
    """Close an async generator when the response transport ends."""

    close = getattr(iterator, "aclose", None)
    if callable(close):
        await close()


_PROMPT_PROGRESS_POLL_S = 0.5


@dataclass(frozen=True)
class _PromptProgress:
    """llama.cpp ``prompt_progress`` payload. Token counts include the cache."""

    total: int
    cache: int
    processed: int
    time_ms: int


async def _with_prompt_progress(
    outputs: AsyncIterator[GenerationOutput],
    request_id: str,
) -> AsyncIterator[GenerationOutput | _PromptProgress]:
    """Interleave ``_PromptProgress`` events before the first engine output.

    Event order matches llama.cpp: 0% (``processed == cache``), strictly
    increasing updates, then 100% right before the first output.
    """
    tracker = get_prefill_tracker()
    ait = outputs.__aiter__()
    start = time.monotonic()
    task: asyncio.Future | None = asyncio.ensure_future(_safe_anext(ait))
    totals: tuple[int, int] | None = None
    sent = -1
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=_PROMPT_PROGRESS_POLL_S)
            if done:
                break
            entry = tracker.get(request_id)
            # SpecPrefill phases count draft-scored and sparse tokens, not the prompt.
            if (
                not entry
                or entry.get("phase") != "prefill"
                or not entry.get("prompt_tokens")
                or entry["total"] <= 0
            ):
                continue
            if totals is None:
                totals = (entry["prompt_tokens"], entry["cached_tokens"])
                # Like llama.cpp, count time from prefill start, not queue entry.
                start = entry.get("prefill_started_at") or start
                yield _PromptProgress(totals[0], totals[1], totals[1], 0)
                sent = totals[1]
            total, cache = totals
            # Tracker counts cover only the uncached suffix.
            processed = cache + (total - cache) * entry["processed"] // entry["total"]
            if sent < processed < total:
                # Stamp with the scheduler's update time, not the poll time.
                time_ms = int((entry["last_time"] - start) * 1000)
                yield _PromptProgress(total, cache, processed, time_ms)
                sent = processed
        first = task.result()
        task = None
        if first is _KEEPALIVE_SENTINEL:
            return
        if totals is None and first.prompt_tokens > 0:
            cache = min(first.cached_tokens, first.prompt_tokens)
            totals = (first.prompt_tokens, cache)
            yield _PromptProgress(totals[0], totals[1], totals[1], 0)
            sent = totals[1]
        if totals is not None and sent < totals[0]:
            time_ms = int((time.monotonic() - start) * 1000)
            yield _PromptProgress(totals[0], totals[1], totals[0], time_ms)
        yield first
        async for output in ait:
            yield output
    finally:
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await _aclose_async_iterator(outputs)


# Carries the engine request id, the id /admin/api/stats lists.
_REQUEST_ID_HEADER = "X-oMLX-Request-ID"


async def _with_request_disconnect_abort(
    generator: AsyncIterator[str],
    http_request: FastAPIRequest,
    engine: BaseEngine,
    request_id: str,
) -> AsyncIterator[str]:
    """Bind one public response transport to one inference request."""

    signal = http_request.scope.get(_DISCONNECT_SIGNAL_SCOPE_KEY)
    abort = getattr(engine, "abort_request", None)
    token: int | None = None
    if (
        getattr(engine, "supports_request_scoped_abort", False)
        and callable(abort)
        and isinstance(signal, _ClientDisconnectSignal)
    ):

        async def abort_disconnected_request() -> None:
            await abort(
                request_id,
                reason="public client transport disconnected",
                error_code="client_disconnected",
            )

        token = signal.register(abort_disconnected_request)

    try:
        async for chunk in generator:
            yield chunk
    finally:
        if token is not None:
            signal.unregister(token)
        await _aclose_async_iterator(generator)


async def _with_sse_keepalive(
    generator: AsyncIterator[str],
    http_request: Optional["FastAPIRequest"] = None,
    interval: float = 10.0,
    disconnect_poll: float = 2.0,
    keepalive_chunk: str | Callable[[], str | None] | None = _KEEPALIVE_COMMENT,
) -> AsyncIterator[str]:
    """Wrap an SSE generator to send periodic keepalive frames.

    During long prefill (e.g. 90k tokens), no SSE events are emitted,
    causing clients with read timeouts (like Claude Code) to disconnect.
    This wrapper periodically yields a keepalive frame to hold the
    connection open. The frame format depends on caller-supplied
    keepalive_chunk: a legacy SSE comment, a protocol-aware no-op event,
    or None to disable emission entirely. A callable can build a fresh event
    with per-stream state, returning None when no keepalive should be emitted.

    When http_request is provided, also polls for client disconnect
    between prefill steps. This detects cancellation during long prefills
    where uvicorn's ASGI disconnect message is not delivered until after
    the generator yields.
    """
    ait = generator.__aiter__()
    task = None
    keepalive_elapsed = 0.0
    next_disconnect_check = (
        time.monotonic() + disconnect_poll if http_request is not None else None
    )

    async def client_disconnected() -> bool:
        try:
            disconnected = await http_request.is_disconnected()
        except Exception as e:
            logger.debug(f"is_disconnected() check failed: {e}")
            return False  # is_disconnected() can fail if scope is already closed
        if disconnected:
            logger.info(
                "Client disconnected during streaming (is_disconnected), cancelling"
            )
        return disconnected

    # Send initial keepalive immediately so clients with short read
    # timeouts (e.g. openclaw ~15s) don't disconnect during prefill.
    if keepalive_chunk is not None:
        chunk = keepalive_chunk() if callable(keepalive_chunk) else keepalive_chunk
        if chunk is not None:
            yield chunk

    try:
        while True:
            # A continuously-ready token stream never enters the timeout branch
            # below. Probe on elapsed wall time as well so aborting a fast client
            # still closes the upstream generator and its inference request.
            if (
                next_disconnect_check is not None
                and time.monotonic() >= next_disconnect_check
            ):
                next_disconnect_check = time.monotonic() + disconnect_poll
                if await client_disconnected():
                    return
            task = asyncio.ensure_future(_safe_anext(ait))
            keepalive_elapsed = 0.0
            while not task.done():
                # Use shorter poll interval for disconnect detection,
                # accumulate time for keepalive emission
                wait_time = disconnect_poll if http_request else interval
                done, _ = await asyncio.wait({task}, timeout=wait_time)
                if done:
                    break
                # Check for client disconnect
                if http_request is not None:
                    next_disconnect_check = time.monotonic() + disconnect_poll
                    if await client_disconnected():
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, StopAsyncIteration):
                            pass
                        return
                # Send keepalive at the configured interval
                keepalive_elapsed += wait_time
                if keepalive_elapsed >= interval:
                    keepalive_elapsed = 0.0
                    if keepalive_chunk is not None:
                        chunk = (
                            keepalive_chunk()
                            if callable(keepalive_chunk)
                            else keepalive_chunk
                        )
                        if chunk is not None:
                            yield chunk
            if task.done():
                try:
                    result = task.result()
                except Exception as e:
                    error_data = _streaming_error_payload(e, "SSE generator")
                    yield f"data: {json.dumps(error_data)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                if result is _KEEPALIVE_SENTINEL:
                    return
                yield result
    finally:
        # Starlette's cancelled response scope would cancel this cleanup again
        # and cut it short, e.g. closing an upstream connection.
        with anyio.CancelScope(shield=True):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass
            if hasattr(ait, "aclose"):
                await ait.aclose()


async def _run_with_disconnect_guard(
    http_request: FastAPIRequest,
    coro,
    poll_interval: float = 1.0,
):
    """Run a coroutine with client disconnect detection.

    For non-streaming requests, FastAPI/uvicorn does NOT automatically cancel
    the handler coroutine when a client disconnects. This helper polls
    is_disconnected() periodically and cancels the task on disconnect,
    which triggers CancelledError -> abort_request() in EngineCore.generate()
    to free scheduler/GPU resources.
    """
    task = asyncio.create_task(coro)
    while not task.done():
        done, _ = await asyncio.wait({task}, timeout=poll_interval)
        if done:
            break
        if await http_request.is_disconnected():
            logger.info("Client disconnected, cancelling generation task")
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return None
    return task.result()


# Below this, prefer racing the coroutine to a real HTTP status code over
# committing early to the keepalive-streaming fallback (see
# _json_response_or_keepalive). Matches the keepalive loop's own
# disconnect_poll cadence -- short enough that ordinary requests never
# notice it, long enough that it isn't just a formality.
_JSON_KEEPALIVE_GRACE_S = 2.0


async def _with_json_keepalive(
    http_request: FastAPIRequest,
    coro_or_task,
    interval: float = 10.0,
    disconnect_poll: float = 2.0,
) -> AsyncIterator[str]:
    """Send keepalive spaces while waiting for a coroutine or task.

    For non-streaming requests, the HTTP response body is buffered until
    generation finishes, causing client read timeouts on long prefills.
    This wrapper uses StreamingResponse to send space characters as
    keepalive. JSON parsers ignore leading whitespace, so the final
    response parses normally.

    Callers reaching this generator via ``_json_response_or_keepalive``
    have already confirmed the task is still running past the grace period
    -- from this point on, HTTP has committed the response status to 200
    (the status line ships with the first byte), so a failure discovered
    here can only be reported through the JSON body, never the status code.
    ``asyncio.ensure_future`` is a no-op when given an already-scheduled
    task, so passing either shape is safe.
    """
    task = asyncio.ensure_future(coro_or_task)
    keepalive_elapsed = 0.0

    try:
        yield " "
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=disconnect_poll)
            if done:
                break
            if http_request is not None:
                try:
                    disconnected = await http_request.is_disconnected()
                    if disconnected:
                        logger.info(
                            "Client disconnected during non-streaming response, cancelling"
                        )
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, StopAsyncIteration):
                            pass
                        return
                except Exception:
                    pass
            keepalive_elapsed += disconnect_poll
            if keepalive_elapsed >= interval:
                keepalive_elapsed = 0.0
                yield " "
        try:
            result = task.result()
        except PrefillMemoryExceededError as e:
            logger.warning(f"JSON keepalive prefill rejected: {e}")
            yield json.dumps(_prefill_memory_openai_error_body(e))
            return
        except RequestAbortedError as e:
            logger.warning("JSON keepalive request aborted: %s", e)
            yield json.dumps(_openai_error_body(str(e), 409))
            return
        except HTTPException as e:
            # Headers are already sent; preserve the API error in the body.
            logger.warning(
                "JSON keepalive request failed (%d): %s", e.status_code, e.detail
            )
            yield json.dumps(
                _openai_error_body(
                    e.detail, e.status_code, code=getattr(e, "code", None)
                )
            )
            return
        except Exception as e:
            handler = next(
                app.exception_handlers[cls]
                for cls in type(e).__mro__
                if cls in app.exception_handlers
            )
            response = await handler(http_request, e)
            yield response.body.decode()
            return
        if result is not None:
            yield result
    finally:
        if not task.done():
            task.cancel()
            # Same shielded drain as _with_sse_keepalive.
            with anyio.CancelScope(shield=True):
                try:
                    await task
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass


async def _json_response_or_keepalive(
    http_request: FastAPIRequest,
    coro,
    *,
    media_type: str = "application/json",
    headers: dict | None = None,
    lease: "_LLMEngineLease | None" = None,
) -> Response:
    """Resolve a non-streaming JSON-body coroutine, preferring a real HTTP
    status code over the keepalive-streaming fallback.

    Most rejections (validation, guard checks) resolve in well under a
    second. Racing the coroutine against ``_JSON_KEEPALIVE_GRACE_S`` lets
    those return a plain ``Response``/``JSONResponse`` with the correct
    status code (e.g. 400 for a memory-guard rejection) instead of the
    keepalive wrapper's forced 200 -- a request that fails fast must not
    look like a success to the client. Only requests still running past
    the grace period fall back to keepalive streaming, where any later
    failure can only be signaled via the JSON body: the status line ships
    with the first keepalive byte and cannot be revised afterward, an
    HTTP/ASGI constraint, not a choice.
    """
    task = asyncio.ensure_future(coro)

    async def drain_and_release() -> None:
        task.cancel()
        with suppress(BaseException):
            await task
        if lease is not None:
            await lease.release()

    try:
        done, _pending = await asyncio.wait(
            {task}, timeout=_JSON_KEEPALIVE_GRACE_S
        )
    except BaseException:
        # The handler can unwind during the grace period (server shutdown,
        # middleware cancellation, or another request-level abort). The task
        # was scheduled independently by ensure_future(), so cancellation does
        # not propagate into it automatically. Drain it before releasing the
        # lease; otherwise inference can continue after ModelRegistry considers
        # the engine idle and eligible for unload.
        await drain_and_release()
        raise
    if done:
        if lease is not None:
            await lease.release()
        try:
            result = task.result()
        except PrefillMemoryExceededError as e:
            logger.warning(f"JSON keepalive prefill rejected (fast path): {e}")
            return JSONResponse(
                status_code=400,
                content=_prefill_memory_openai_error_body(e),
                headers=headers,
            )
        except DecodeMemoryExceededError as e:
            logger.warning(f"JSON keepalive decode memory exceeded (fast path): {e}")
            return JSONResponse(
                status_code=503,
                content=_decode_memory_openai_error_body(
                    e, anthropic=_is_anthropic_route(http_request)
                ),
                headers=headers,
            )
        return Response(content=result, media_type=media_type, headers=headers)

    generator = _with_json_keepalive(http_request, task)
    if lease is not None:
        generator = _release_after_stream(generator, lease)
    return _CleanupStreamingResponse(
        generator, drain_and_release, media_type=media_type, headers=headers
    )


@app.get("/health")
async def health(response: Response):
    """Health check endpoint.

    Answers 503 with status "loading" while the startup pinned-model
    preload is still running: the port is already bound (liveness for
    watchdogs, #2184) but the server is not ready to serve those models.
    """
    mcp_info = None
    if _server_state.mcp_manager is not None:
        connected = sum(
            1
            for s in _server_state.mcp_manager.get_server_status()
            if s.state.value == "connected"
        )
        total = len(_server_state.mcp_manager.get_server_status())
        mcp_info = {
            "enabled": True,
            "servers_connected": connected,
            "servers_total": total,
            "tools_available": len(_server_state.mcp_manager.get_all_tools()),
        }

    pool_status = None
    if _server_state.engine_pool is not None:
        enforcer = _server_state.process_memory_enforcer
        ceiling = 0
        if enforcer is not None:
            try:
                ceiling = enforcer.get_final_ceiling()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Health memory ceiling unavailable: %s", exc)
        pool_status = {
            "model_count": _server_state.engine_pool.model_count,
            "loaded_count": _server_state.engine_pool.loaded_model_count,
            "final_ceiling": ceiling,
            "current_model_memory": _server_state.engine_pool.current_model_memory,
        }

    loading = not _server_state.pinned_preload_complete
    if loading:
        response.status_code = 503
    return {
        "status": "loading" if loading else "healthy",
        "default_model": _server_state.default_model,
        "engine_pool": pool_status,
        "mcp": mcp_info,
        "pid": os.getpid(),
    }


@app.get("/api/status")
async def server_status(_: bool = Depends(verify_api_key)):
    """Lightweight status endpoint for external tool polling (statuslines, scripts)."""
    from .custom_kernels import native_kernel_status
    from .model_discovery import format_size
    from .server_metrics import get_server_metrics

    metrics = get_server_metrics()
    snapshot = metrics.get_snapshot()

    pool = _server_state.engine_pool

    models_discovered = 0
    models_loaded = 0
    models_loading = 0
    loaded_models = []
    model_memory_used = 0
    model_memory_max = None

    if pool is not None:
        models_discovered = pool.model_count
        models_loaded = pool.loaded_model_count
        loaded_models = pool.get_loaded_model_ids()
        model_memory_used = pool.current_model_memory
        enforcer = _server_state.process_memory_enforcer
        if enforcer is not None:
            try:
                model_memory_max = enforcer.get_final_ceiling()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Status memory ceiling unavailable: %s", exc)
        for entry in pool._entries.values():
            if entry.is_loading:
                models_loading += 1

    # Aggregate active/waiting requests across all loaded engines
    active_requests = 0
    waiting_requests = 0
    if pool is not None:
        for model_id, entry in pool._entries.items():
            try:
                engine = entry.engine
                if engine is None:
                    continue
                active_requests += engine.active_request_count()
                scheduler = _entry_scheduler(engine)
                if scheduler is not None:
                    waiting_requests += len(getattr(scheduler, "waiting", []))
            except Exception as exc:
                logger.debug("Status probe failed for model '%s': %s", model_id, exc)

    return {
        "status": "ok",
        "version": __version__,
        "uptime_seconds": snapshot["uptime_seconds"],
        "models_discovered": models_discovered,
        "models_loaded": models_loaded,
        "models_loading": models_loading,
        "default_model": _server_state.default_model,
        "loaded_models": loaded_models,
        "total_requests": snapshot["total_requests"],
        "active_requests": active_requests,
        "waiting_requests": waiting_requests,
        "total_prompt_tokens": snapshot["total_prompt_tokens"],
        "total_completion_tokens": snapshot["total_completion_tokens"],
        "total_cached_tokens": snapshot["total_cached_tokens"],
        "cache_efficiency": snapshot["cache_efficiency"],
        "avg_prefill_tps": snapshot["avg_prefill_tps"],
        "avg_generation_tps": snapshot["avg_generation_tps"],
        "model_memory_used": model_memory_used,
        "model_memory_max": model_memory_max,
        "model_memory_used_formatted": (
            format_size(model_memory_used) if model_memory_used else "0B"
        ),
        "model_memory_max_formatted": (
            format_size(model_memory_max) if model_memory_max else "unlimited"
        ),
        "custom_kernels": native_kernel_status(),
        "ane_prefill": _ane_prefill_status(pool),
        "turboquant": _turboquant_status(pool),
        "cache_memory": _cache_memory_status(pool),
        "kv_memory": _kv_memory_status(pool),
    }


def _ane_prefill_status(pool) -> dict:
    """Aggregate the Qwen ANE prefill state across loaded models.

    Best-effort and defensive: any model that never attempted ANE prefill is
    omitted, so an empty ``models`` list means no loaded model uses it. Lets a
    statusline distinguish "ANE active on N layers" from a silent no-op.
    """
    result = {"patch_available": False, "configured_models": 0, "models": []}
    if pool is None:
        return result
    try:
        from .patches.qwen35_ane_prefill import qwen35_ane_prefill_status
    except Exception:  # noqa: BLE001 - patch optional at runtime
        return result
    # "patch importable", not "ANE hardware present": eligibility is decided
    # per model at enable time and reported through the per-model entries.
    result["patch_available"] = True
    try:
        for model_id, entry in pool._entries.items():
            engine = getattr(entry, "engine", None)
            mdl = (
                getattr(engine, "_model", None) or getattr(engine, "_vlm_model", None)
                if engine is not None
                else None
            )
            if mdl is None:
                continue
            st = qwen35_ane_prefill_status(mdl)
            if not st["attempted"]:
                continue
            st["model_id"] = model_id
            result["models"].append(st)
            if st["configured"]:
                result["configured_models"] += 1
    except Exception as exc:  # noqa: BLE001 - status must never fail the endpoint
        logger.warning("ANE prefill status unavailable: %s", exc)
    return result


def _entry_scheduler(engine):
    try:
        core = getattr(engine, "_engine", None)
        scheduler = getattr(getattr(core, "engine", None), "scheduler", None)
        if scheduler is not None:
            return scheduler
        return getattr(engine, "scheduler", None)
    except Exception as exc:
        logger.debug("Engine scheduler probe failed: %s", exc)
        return None


def _turboquant_ineligible_reason(scheduler):
    if scheduler._model_uses_mla():
        return "model uses Multi-head Latent Attention (MLA)"
    scheme = getattr(scheduler, "_turboquant_kv_scheme", "turboquant")
    if (
        getattr(getattr(scheduler, "model", None), "affine8_kv_attention", False) is True
        and scheme != "affine8"
    ):
        return "model requires the affine8 KV cache scheme"
    if scheme not in ("affine4", "affine8") and scheduler._model_uses_attention_sinks():
        return "model uses attention sinks"
    return None


def _turboquant_status(pool) -> dict:
    result = {"requested_models": 0, "active_models": 0, "models": []}
    if pool is None:
        return result
    for model_id, entry in pool._entries.items():
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        try:
            scheduler = _entry_scheduler(engine)
            settings = getattr(engine, "_model_settings", None)
            requested = bool(getattr(settings, "turboquant_kv_enabled", False))
            bits = getattr(settings, "turboquant_kv_bits", None)
            armed_bits = getattr(scheduler, "_turboquant_kv_bits", None)
            if armed_bits is not None:
                requested = True
                bits = armed_bits
            if not requested:
                continue
            reason = None
            if (
                scheduler is not None
                and hasattr(scheduler, "_model_uses_mla")
                and hasattr(scheduler, "_model_uses_attention_sinks")
            ):
                reason = _turboquant_ineligible_reason(scheduler)
            if reason is None and armed_bits is None:
                reason = "engine did not arm TurboQuant KV for this model"
            bits_value = float(bits) if bits is not None else None
            converted_layers = int(
                getattr(scheduler, "_turboquant_kv_converted_layers", 0) or 0
            )
        except Exception as exc:
            logger.warning(
                "TurboQuant status unavailable for model '%s': %s", model_id, exc
            )
            continue
        report = {
            "model_id": model_id,
            "requested": True,
            "bits": bits_value,
            "active": reason is None,
        }
        if reason is not None:
            report["reason"] = reason
        if converted_layers:
            report["converted_layers"] = converted_layers
        result["models"].append(report)
        result["requested_models"] += 1
        if reason is None:
            result["active_models"] += 1
    return result


def _cache_memory_status(pool) -> dict:
    result = {"models": []}
    if pool is None:
        return result
    for model_id, entry in pool._entries.items():
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        try:
            scheduler = _entry_scheduler(engine)
            manager = getattr(scheduler, "paged_ssd_cache_manager", None)
            if manager is None:
                continue
            model_name = (
                getattr(getattr(scheduler, "config", None), "model_name", "")
                or model_id
            )
            stats = manager.get_stats_for_model(model_name)
            result["models"].append(
                {
                    "model_id": model_id,
                    "ssd_cache_bytes": int(getattr(stats, "total_size_bytes", 0) or 0),
                    "hot_cache_bytes": int(
                        getattr(stats, "hot_cache_size_bytes", 0) or 0
                    ),
                    "hot_cache_entries": int(
                        getattr(stats, "hot_cache_entries", 0) or 0
                    ),
                    "num_files": int(getattr(stats, "num_files", 0) or 0),
                }
            )
        except Exception as exc:
            logger.warning(
                "Cache memory stats unavailable for model '%s': %s", model_id, exc
            )
    return result


def _in_flight_cache_lists(scheduler):
    for state in (getattr(scheduler, "_prefill_states", None) or {}).values():
        yield getattr(state, "cache", None)
    for state in (getattr(scheduler, "_vlm_mtp_active", None) or {}).values():
        yield getattr(state, "prompt_cache", None)
    requests = list(getattr(scheduler, "waiting", None) or ())
    requests += list(getattr(scheduler, "prefilling", None) or ())
    requests += list((getattr(scheduler, "running", None) or {}).values())
    for request in requests:
        yield getattr(request, "prompt_cache", None)


def _in_flight_kv_bytes(scheduler) -> int:
    from .scheduler import _iter_leaf_caches

    total = 0
    seen: set[int] = set()
    try:
        for caches in _in_flight_cache_lists(scheduler):
            for leaf in _iter_leaf_caches(caches):
                if id(leaf) in seen:
                    continue
                seen.add(id(leaf))
                total += int(getattr(leaf, "nbytes", 0) or 0)
        batch_generator = getattr(scheduler, "batch_generator", None)
        if batch_generator is not None:
            total += int(batch_generator.prompt_cache_nbytes)
    except Exception as exc:
        logger.debug("KV gauge: dropping unreadable in-flight caches: %s", exc)
    return total


def _kv_memory_status(pool) -> dict:
    result = {"models": []}
    if pool is None:
        return result
    for model_id, entry in pool._entries.items():
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        try:
            scheduler = _entry_scheduler(engine)
            # The Transformers engine's scheduler view has no KV holders.
            if scheduler is None or not hasattr(scheduler, "batch_generator"):
                continue
            result["models"].append(
                {
                    "model_id": model_id,
                    "resident_bytes": _in_flight_kv_bytes(scheduler),
                }
            )
        except Exception as exc:
            logger.warning(
                "KV memory status unavailable for model '%s': %s", model_id, exc
            )
    return result


def _markitdown_virtual_model_status() -> dict:
    return {
        "id": MARKITDOWN_MODEL_ID,
        "model_path": "builtin://markitdown",
        "loaded": True,
        "is_loading": False,
        "loading_started_at": None,
        "estimated_size": 0,
        "actual_size": 0,
        "pinned": False,
        "engine_type": "markitdown",
        "model_type": "markitdown",
        "config_model_type": "markitdown",
        "thinking_default": None,
        "preserve_thinking_default": None,
        "source_type": "builtin",
        "source_repo_id": None,
        "last_access": None,
    }


def _markitdown_is_visible() -> bool:
    return markitdown_model_visible(_server_state.global_settings)


def _with_markitdown_status(status: dict) -> dict:
    if not _markitdown_is_visible():
        return status

    augmented = dict(status)
    models = list(augmented.get("models", []))
    if not any(m.get("id") == MARKITDOWN_MODEL_ID for m in models):
        models.append(_markitdown_virtual_model_status())
    augmented["models"] = models
    augmented["model_count"] = len(models)
    augmented["loaded_count"] = sum(1 for m in models if m.get("loaded"))
    return augmented


def _with_exposed_profile_status(status: dict) -> dict:
    settings_manager = _server_state.settings_manager
    if settings_manager is None:
        return status

    list_profiles = getattr(settings_manager, "list_exposed_profile_models", None)
    if not callable(list_profiles):
        return status

    augmented = dict(status)
    models = [dict(m) for m in augmented.get("models", [])]
    by_id = {m.get("id"): m for m in models}
    existing_ids = set(by_id)
    for profile in list_profiles():
        source_model_id = profile.get("source_model_id")
        profile_model_id = profile.get("model_id")
        if (
            not source_model_id
            or not profile_model_id
            or source_model_id not in by_id
            or profile_model_id in existing_ids
        ):
            continue
        profile_status = dict(by_id[source_model_id])
        profile_status.update(
            {
                "id": profile_model_id,
                "source_model_id": source_model_id,
                "profile_name": profile.get("name"),
                "profile_api_name": profile.get("api_name"),
                "profile_display_name": profile.get("display_name"),
            }
        )
        models.append(profile_status)
        existing_ids.add(profile_model_id)

    augmented["models"] = models
    augmented["model_count"] = len(models)
    augmented["loaded_count"] = sum(1 for m in models if m.get("loaded"))
    return augmented


async def _preprocess_markitdown_files_for_llm(
    request: ChatCompletionRequest,
) -> ChatCompletionRequest:
    if not request_has_file_parts(request.messages):
        return request

    try:
        messages = await preprocess_markitdown_file_parts_async(
            request.messages,
            global_settings=_server_state.global_settings,
            engine_pool=_server_state.engine_pool,
            settings_manager=_server_state.settings_manager,
            get_sampling_params=get_sampling_params,
            fail_when_disabled=True,
            allow_missing_historical_files=True,
        )
    except MarkItDownRequestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return request.model_copy(update={"messages": messages})


def _build_markitdown_chat_response(
    request: ChatCompletionRequest,
    markdown: str,
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                message=AssistantMessage(content=markdown),
                finish_reason="stop",
            )
        ],
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )


async def _stream_markitdown_chat_response(
    request: ChatCompletionRequest,
    markdown_chunks: AsyncIterator[str],
    response_id: str | None = None,
) -> AsyncIterator[str]:
    response_id = response_id or f"chatcmpl-{uuid.uuid4().hex[:8]}"
    role_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(role="assistant"),
            )
        ],
    )
    yield f"data: {role_chunk.model_dump_json(exclude_none=True)}\n\n"

    emitted = False
    async for markdown in markdown_chunks:
        if not markdown:
            continue
        emitted = True
        content_chunk = ChatCompletionChunk(
            id=response_id,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(content=markdown),
                )
            ],
        )
        yield f"data: {content_chunk.model_dump_json(exclude_none=True)}\n\n"

    if not emitted:
        raise MarkItDownRequestError(
            "No text or supported file content found for MarkItDown.",
            status_code=400,
        )

    final_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(),
                finish_reason="stop",
            )
        ],
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"

    if request.stream_options and request.stream_options.include_usage:
        usage_chunk = ChatCompletionChunk(
            id=response_id,
            model=request.model,
            choices=[],
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )
        yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

    yield "data: [DONE]\n\n"


async def _create_markitdown_chat_completion(
    request: ChatCompletionRequest,
    http_request: FastAPIRequest,
):
    if not _markitdown_is_visible():
        raise HTTPException(
            status_code=404,
            detail=f"Model not found: {MARKITDOWN_MODEL_ID}",
        )

    if request.stream:
        response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        keepalive = _resolve_keepalive("openai_chat")
        if keepalive == _KEEPALIVE_CHAT_CHUNK:
            keepalive = _chat_keepalive_chunk(response_id, request.model)
        markdown_chunks = stream_messages_to_markdown_async(
            request.messages,
            global_settings=_server_state.global_settings,
            engine_pool=_server_state.engine_pool,
            settings_manager=_server_state.settings_manager,
            get_sampling_params=get_sampling_params,
            latest_user_only=True,
        )
        return StreamingResponse(
            _with_sse_keepalive(
                _stream_markitdown_chat_response(
                    request,
                    markdown_chunks,
                    response_id=response_id,
                ),
                http_request=http_request,
                keepalive_chunk=keepalive,
            ),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )

    async def _build_markitdown_completion():
        try:
            markdown = await convert_messages_to_markdown_async(
                request.messages,
                global_settings=_server_state.global_settings,
                engine_pool=_server_state.engine_pool,
                settings_manager=_server_state.settings_manager,
                get_sampling_params=get_sampling_params,
                latest_user_only=True,
            )
        except MarkItDownRequestError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not markdown:
            raise HTTPException(
                status_code=400,
                detail="No text or supported file content found for MarkItDown.",
            )

        logger.info("MarkItDown completion converted request to markdown")
        return _build_markitdown_chat_response(
            request,
            markdown,
        ).model_dump_json(exclude_none=True)

    return await _json_response_or_keepalive(
        http_request, _build_markitdown_completion()
    )


async def _list_visible_models() -> list[ModelInfo]:
    models = []
    favorite_ids: set[str] = set()

    if _server_state.engine_pool is not None:
        status = _server_state.engine_pool.get_status()
        model_types = {m["id"]: m.get("model_type") for m in status["models"]}
        settings_manager = _server_state.settings_manager

        hide_helpers = bool(
            _server_state.global_settings is not None
            and _server_state.global_settings.model.hide_helper_models
        )
        # Set of draft-model references (paths / repo ids) pointed at by other
        # models' speculative settings — used to flag "helper" drafters that
        # only differ from a chat model by being referenced elsewhere.
        referenced_drafts: set[str] = set()
        if hide_helpers and settings_manager:
            for _ms in settings_manager.get_all_settings().values():
                for ref in (
                    _ms.specprefill_draft_model,
                    _ms.dflash_draft_model,
                    _ms.vlm_mtp_draft_model,
                ):
                    if ref:
                        referenced_drafts.add(ref)

        excluded_model_ids: set[str] = set()
        for m in status["models"]:
            model_id = m["id"]
            display_id = model_id
            ms = None
            if settings_manager:
                ms = settings_manager.get_settings(model_id)
                if ms.model_alias:
                    display_id = ms.model_alias
            # Per-model hide: user-selected, always applied.
            is_hidden = ms is not None and ms.is_hidden
            # Global helper hide: skip drafters when the toggle is on. A model
            # is a drafter if intrinsically flagged at discovery (config marker)
            # or referenced as another model's draft.
            is_hidden_helper = hide_helpers and (
                m.get("is_helper")
                or model_id in referenced_drafts
                or m.get("model_path") in referenced_drafts
                or (m.get("source_repo_id") in referenced_drafts)
            )
            # A GGUF no external engine can serve is listed in the admin only.
            unservable = m.get("model_format") == "gguf" and bool(
                await _server_state.engine_pool.external_engine_problem(model_id, ms)
            )
            if is_hidden or is_hidden_helper or unservable:
                excluded_model_ids.add(model_id)
                continue
            if ms is not None and ms.is_favorite:
                favorite_ids.add(display_id)
            models.append(
                ModelInfo(
                    id=display_id,
                    owned_by="omlx",
                    model_type=m.get("model_type"),
                    max_model_len=get_max_context_window(model_id),
                )
            )
            extra_ids = (
                [a for a in ms.all_aliases() if a != display_id] if ms else []
            )
            for extra_id in extra_ids:
                if ms.is_favorite:
                    favorite_ids.add(extra_id)
                models.append(
                    ModelInfo(
                        id=extra_id,
                        owned_by="omlx",
                        model_type=m.get("model_type"),
                        max_model_len=get_max_context_window(model_id),
                    )
                )
        # Both sets are needed by the exposed-profile and Claude tier-alias
        # blocks below, and the latter runs with or without a settings manager,
        # so they are built here rather than inside the settings guard.
        physical_ids = set(model_types)
        existing_ids = {m.id for m in models}
        if settings_manager:
            for profile in settings_manager.list_exposed_profile_models():
                source_model_id = profile["source_model_id"]
                profile_model_id = profile["model_id"]
                if (
                    source_model_id not in physical_ids
                    or source_model_id in excluded_model_ids
                    or profile_model_id in existing_ids
                ):
                    continue
                models.append(
                    ModelInfo(
                        id=profile_model_id,
                        owned_by="omlx",
                        model_type=model_types.get(source_model_id),
                        max_model_len=get_max_context_window(profile_model_id),
                    )
                )
                existing_ids.add(profile_model_id)

        # Claude Desktop tier aliases: derived, non-persisted slot IDs
        # that resolve at runtime to the configured Claude Code tier models.
        # Skipped (with a warning, never a crash) when the slot collides with
        # an existing model ID or an exposed custom alias, and when the tier
        # names a model that is not discovered: resolution hands the raw tier
        # value to pool.get_engine, which only accepts physical model IDs, so
        # a stale or aliased tier would list a slot no request can serve.
        tier_aliases = get_claude_tier_aliases()
        if tier_aliases:
            custom_aliases = set()
            if settings_manager:
                for _ms in settings_manager.get_all_settings().values():
                    custom_aliases.update(_ms.all_aliases())
            created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            for slot_id, tier_model in tier_aliases.items():
                if (
                    slot_id in existing_ids
                    or slot_id in physical_ids
                    or slot_id in custom_aliases
                ):
                    logger.warning(
                        "Skipping Claude Desktop tier alias %r: collides with "
                        "an existing model ID or custom alias",
                        slot_id,
                    )
                    continue
                if tier_model not in physical_ids:
                    logger.warning(
                        "Skipping Claude Desktop tier alias %r: tier model %r "
                        "is not an available model",
                        slot_id,
                        tier_model,
                    )
                    continue
                max_tokens = _server_state.sampling.max_tokens
                tier_ms = get_model_settings_for_request(tier_model)
                if tier_ms is not None and tier_ms.max_tokens is not None:
                    max_tokens = tier_ms.max_tokens
                models.append(
                    ClaudeTierModelInfo(
                        id=slot_id,
                        owned_by="omlx",
                        model_type=model_types.get(tier_model),
                        max_model_len=get_max_context_window(tier_model),
                        display_name=tier_model,
                        created_at=created_at,
                        anthropic_family_tier=CLAUDE_DESKTOP_TIER_FAMILY.get(slot_id),
                        is_family_default=True,
                        max_tokens=max_tokens,
                    )
                )
                existing_ids.add(slot_id)

    if _markitdown_is_visible() and not any(
        m.id == MARKITDOWN_MODEL_ID for m in models
    ):
        models.append(
            ModelInfo(id=MARKITDOWN_MODEL_ID, owned_by="omlx", model_type="markitdown")
        )

    if macos_say.enabled(_server_state.global_settings):
        models.append(
            ModelInfo(id=macos_say.MODEL_ID, owned_by="omlx", model_type="audio_tts")
        )

    # Favorites first; stable sort keeps alphabetical order within groups.
    if favorite_ids:
        models.sort(key=lambda m: m.id not in favorite_ids)

    return models


@app.get("/v1/models", response_model=None)
async def list_models(_: bool = Depends(verify_inference_api_key)) -> JSONResponse:
    """List all available models with load status."""
    models = await _list_visible_models()

    # Serialize explicitly: FastAPI's jsonable_encoder and the
    # ``ModelsResponse`` container both serialize items as the base
    # ``ModelInfo`` (dropping the tier metadata), while a route-level
    # exclude would drop upstream fields like ``max_model_len: null``.
    # Per-item ``model_dump()`` honors each instance's own field config:
    # standard entries omit tier fields; aliases carry them.
    return JSONResponse(
        content={
            "object": "list",
            "data": [m.model_dump() for m in models],
        }
    )


def _resolve_model_status_settings(
    ms: ModelSettings | None,
    model: dict,
    global_sampling: SamplingDefaults,
    ocr_defaults: dict | None,
) -> tuple[dict[str, object], dict[str, str]]:
    baseline, sources = _resolve_baseline_sampling(ms, global_sampling, ocr_defaults)
    effective: dict[str, object] = dict(baseline)

    def _set(key: str, value: object, source: str) -> None:
        effective[key] = value
        sources[key] = source

    max_tool_tokens = getattr(ms, "max_tool_result_tokens", None)
    if max_tool_tokens is not None and max_tool_tokens > 0:
        _set("max_tool_result_tokens", max_tool_tokens, "model")
    else:
        _set("max_tool_result_tokens", None, "default")

    specprefill_enabled = specprefill_draft(ms) is not None
    _set(
        "specprefill_enabled",
        specprefill_enabled,
        "model" if specprefill_enabled else "default",
    )
    if specprefill_enabled:
        keep_pct = getattr(ms, "specprefill_keep_pct", None)
        if keep_pct:
            _set("specprefill_keep_pct", keep_pct, "model")
        else:
            _set("specprefill_keep_pct", DEFAULT_KEEP_RATE, "default")
    else:
        _set("specprefill_keep_pct", None, "default")

    merged_ct = merge_chat_template_kwargs(ms) if isinstance(ms, ModelSettings) else {}
    raw_ct_kwargs = getattr(ms, "chat_template_kwargs", None)
    if raw_ct_kwargs:
        ct_kwargs = copy.deepcopy(raw_ct_kwargs)
        for key in ("enable_thinking", "preserve_thinking"):
            if key in ct_kwargs and key in merged_ct:
                ct_kwargs[key] = merged_ct[key]
        _set("chat_template_kwargs", ct_kwargs, "model")
    else:
        _set("chat_template_kwargs", None, "default")

    forced_ct = getattr(ms, "forced_ct_kwargs", None)
    if forced_ct:
        _set("forced_ct_kwargs", list(forced_ct), "model")
    else:
        _set("forced_ct_kwargs", None, "default")

    effective_thinking = merged_ct.get("enable_thinking")
    if effective_thinking is not None:
        _set("enable_thinking", bool(effective_thinking), "model")
    else:
        _set("enable_thinking", None, "default")

    tq_enabled = bool(getattr(ms, "turboquant_kv_enabled", False))
    _set(
        "turboquant_kv_enabled",
        tq_enabled,
        "model" if tq_enabled else "default",
    )
    if tq_enabled:
        tq_bits = getattr(ms, "turboquant_kv_bits", None)
        if tq_bits is not None:
            _set("turboquant_kv_bits", tq_bits, "model")
        else:
            _set("turboquant_kv_bits", 4.0, "default")
    else:
        _set("turboquant_kv_bits", None, "default")

    mtp_enabled = bool(getattr(ms, "mtp_enabled", False))
    _set("mtp_enabled", mtp_enabled, "model" if mtp_enabled else "default")

    dflash_enabled = (
        dflash_batched_supported(
            model.get("config_model_type"), model.get("engine_type")
        )
        and dflash_draft_for(ms, model.get("model_path")) is not None
    )
    _set("dflash_enabled", dflash_enabled, "model" if dflash_enabled else "default")

    return effective, sources


@app.get("/v1/models/status")
async def list_models_status(_: bool = Depends(verify_api_key)):
    """
    List all available models with detailed status.

    Extended endpoint that provides more information than /v1/models.
    """
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    status = _with_exposed_profile_status(
        _with_markitdown_status(_server_state.engine_pool.get_status())
    )
    for m in status["models"]:
        model_id = m["id"]
        if is_markitdown_model(model_id):
            m["max_context_window"] = None
            m["max_tokens"] = None
            m["is_favorite"] = False
            m["is_hidden"] = False
            m["settings"] = None
            m["settings_sources"] = None
            continue

        m["max_context_window"] = get_max_context_window(model_id)
        # The chat UI's stops, for clients that offer effort per model.
        m["reasoning_levels"] = reasoning_levels(m)
        source_model_id = m.get("source_model_id") or model_id

        ms = None
        if _server_state.settings_manager:
            sm = _server_state.settings_manager
            if hasattr(sm, "get_settings_for_request"):
                ms = sm.get_settings_for_request(
                    model_id,
                    resolved_model_id=source_model_id,
                )
            else:
                ms = sm.get_settings(source_model_id)
            base_ms = sm.get_settings(source_model_id)
            if base_ms and base_ms.model_alias and source_model_id == model_id:
                m["model_alias"] = base_ms.model_alias
            if (
                base_ms
                and base_ms.additional_aliases
                and source_model_id == model_id
            ):
                m["additional_aliases"] = list(base_ms.additional_aliases)
            m["is_favorite"] = base_ms is not None and base_ms.is_favorite
            m["is_hidden"] = base_ms is not None and base_ms.is_hidden
        else:
            m["is_favorite"] = False
            m["is_hidden"] = False
        ocr_defaults = _get_ocr_defaults(source_model_id)
        m["max_tokens"] = _resolve_max_tokens(None, ms, ocr_defaults)
        if source_model_id != model_id:
            try:
                _, ms = sm.get_exposed_profile_runtime_settings_for_request(model_id)
            except ValueError:
                m["settings"] = None
                m["settings_sources"] = None
                continue
        m["settings"], m["settings_sources"] = _resolve_model_status_settings(
            ms, m, _server_state.sampling, ocr_defaults
        )
    return status


@app.get("/v1/models/{model_id:path}", response_model=None)
async def retrieve_model(
    model_id: str, _: bool = Depends(verify_inference_api_key)
) -> JSONResponse:
    """Return one visible model, matching an OpenAI retrieve call."""
    for model in await _list_visible_models():
        if model.id == model_id:
            return JSONResponse(content=model.model_dump())
    raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")


def _resolve_configured_alias(model_id: str) -> str:
    if _server_state.engine_pool.get_entry(model_id) is not None:
        return model_id
    return _server_state.settings_manager.get_model_id_for_alias(model_id) or model_id


@app.post("/v1/models/{model_id:path}/unload")
async def unload_model(model_id: str, _: bool = Depends(verify_api_key)):
    """Manually unload a model from memory."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_id = _resolve_configured_alias(model_id)
    entry = _server_state.engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.is_loading:
        raise HTTPException(status_code=409, detail=f"Model still loading: {model_id}")
    if entry.engine is None:
        raise HTTPException(status_code=400, detail=f"Model not loaded: {model_id}")

    # _unload_engine alone leaves active streams open; abort them first.
    unloaded = await _server_state.engine_pool.request_unload(
        model_id, reason="manual unload"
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
    return {"status": "ok", "model_id": model_id}


@app.post("/v1/models/{model_id:path}/load")
async def load_model_public(model_id: str, _: bool = Depends(verify_api_key)):
    """Load a discovered model into memory. Blocks until loading completes."""
    if _server_state.engine_pool is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    model_id = _resolve_configured_alias(model_id)
    entry = _server_state.engine_pool.get_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    if entry.engine is not None and not entry.pending_unload_reason:
        return {
            "status": "ok",
            "model_id": model_id,
            "message": f"Already loaded: {model_id}",
        }

    try:
        await _server_state.engine_pool.get_engine(model_id)
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ModelTooLargeError as e:
        raise HTTPException(status_code=507, detail=str(e)) from e
    except InsufficientMemoryError as e:
        raise HTTPException(status_code=507, detail=str(e)) from e
    except ModelUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except ModelLoadingError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except ModelBusyError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except EnginePoolError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return {"status": "ok", "model_id": model_id, "message": f"Loaded {model_id}"}


# =============================================================================
# Embeddings Endpoint
# =============================================================================


@app.post("/v1/embeddings")
async def create_embeddings(
    request: EmbeddingRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Create embeddings for input text(s).

    OpenAI-compatible endpoint for generating text embeddings.

    Example request:
    ```json
    {
        "model": "all-MiniLM-L6-v2",
        "input": ["Hello, world!", "How are you?"],
        "encoding_format": "float"
    }
    ```

    Supports:
    - Single text or list of texts
    - float or base64 encoding format
    - Optional dimension reduction (with renormalization)
    """
    oq_manager = getattr(_server_state, "oq_manager", None)
    if oq_manager and oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    # Validate the model up front (resolves + loads + type-checks) so a bad
    # model still 400/404s before we start the streaming response. The actual
    # eviction-proof lease is taken inside _build_embeddings, which is where
    # the engine is used (the StreamingResponse runs that coroutine later).
    await get_embedding_engine(request.model, http_request)

    if request.items is not None:
        embedding_inputs = normalize_embedding_items(request.items)
    elif request.input is not None:
        embedding_inputs = normalize_input(request.input)
    else:
        embedding_inputs = []

    if not embedding_inputs:
        raise HTTPException(status_code=400, detail="Input cannot be empty")

    max_length = get_embedding_max_length(request.model, request.max_length)

    async def _build_embeddings():
        start_time = time.perf_counter()
        try:
            async with acquire_embedding_engine(request.model, http_request) as engine:
                settings = (
                    get_model_settings_for_request(request.model) or ModelSettings()
                )
                prompt = resolve_embedding_prompt(
                    request.input_type,
                    request.prompt_name,
                    engine.prompts,
                    query_prompt=settings.embedding_query_prompt,
                    document_prompt=settings.embedding_document_prompt,
                )
                output = await engine.embed(
                    embedding_inputs,
                    max_length=max_length,
                    truncation=request.truncation,
                    prompt=prompt,
                )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except TypeError as e:
            raise HTTPException(status_code=400, detail=str(e))

        elapsed = time.perf_counter() - start_time
        resolved_model = resolve_model_id(request.model) or request.model

        # A NaN/Inf vector has no JSON representation: FastAPI would ship it
        # as null-filled arrays inside a 200, and a RAG pipeline stores the
        # corrupt vectors without noticing. Fail the request instead.
        non_finite = find_non_finite_embeddings(output.embeddings)
        if non_finite:
            logger.error(
                f"Embedding: model={resolved_model} returned non-finite values "
                f"for input item(s) {non_finite} of {len(embedding_inputs)}"
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "Embedding model returned non-finite (NaN/Inf) values for "
                    f"input item(s) {non_finite}. The response was rejected "
                    "instead of returning null vectors; try sending the affected "
                    "inputs one per request or batching inputs of equal length."
                ),
            )

        logger.info(
            f"Embedding: model={resolved_model}, "
            f"{len(embedding_inputs)} inputs, {output.dimensions} dims, "
            f"{output.total_tokens} tokens, max_length={max_length}, "
            f"truncation={request.truncation} in {elapsed:.3f}s"
        )
        get_server_metrics().record_request_complete(
            prompt_tokens=output.total_tokens,
            completion_tokens=0,
            cached_tokens=0,
            prefill_duration=elapsed,
            model_id=resolved_model,
            request_duration=elapsed,
        )

        data = []
        for i, embedding in enumerate(output.embeddings):
            if request.dimensions and request.dimensions < len(embedding):
                embedding = truncate_embedding(embedding, request.dimensions)

            if request.encoding_format == "base64":
                formatted_embedding = encode_embedding_base64(embedding)
            else:
                formatted_embedding = embedding

            data.append(
                EmbeddingData(
                    index=i,
                    embedding=formatted_embedding,
                )
            )

        return EmbeddingResponse(
            data=data,
            model=request.model,
            usage=EmbeddingUsage(
                prompt_tokens=output.total_tokens,
                total_tokens=output.total_tokens,
            ),
        ).model_dump_json()

    return await _json_response_or_keepalive(http_request, _build_embeddings())


# =============================================================================
# Rerank Endpoint
# =============================================================================


def normalize_documents(documents: list[str] | list[dict]) -> list[str]:
    """Normalize document input to list of strings."""
    result = []
    for doc in documents:
        if isinstance(doc, str):
            result.append(doc)
        elif isinstance(doc, dict):
            result.append(doc.get("text", ""))
        else:
            result.append(str(doc))
    return result


@app.post("/v1/rerank")
async def create_rerank(
    request: RerankRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
) -> RerankResponse:
    """
    Rerank documents by relevance to a query.

    Cohere/Jina-compatible endpoint for document reranking.

    Example request:
    ```json
    {
        "model": "bge-reranker-v2-m3",
        "query": "What is machine learning?",
        "documents": [
            "Machine learning is a subset of AI...",
            "The weather today is sunny...",
            "Deep learning uses neural networks..."
        ],
        "top_n": 2
    }
    ```

    Supports:
    - String documents or dict documents with 'text' field
    - Optional top_n to limit results
    - Optional max_length to limit tokens per query-document pair
    - Optional return_documents to include document text in response
    """
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    # Validate the model up front (resolves + loads + type-checks). The
    # eviction-proof lease is held only around the actual rerank() call below.
    await get_reranker_engine(request.model, http_request)

    # Preserve original structure for the engine (multimodal rerankers need
    # dicts with 'image'), but keep a normalized text view for logging and
    # emptiness checks.
    documents_raw = request.documents
    documents_text = normalize_documents(documents_raw)

    if not documents_text:
        raise HTTPException(status_code=400, detail="Documents cannot be empty")

    if not request.query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Perform reranking
    start_time = time.perf_counter()

    max_length = get_rerank_max_length(request.model, request.max_length)

    async with acquire_reranker_engine(request.model, http_request) as engine:
        output = await engine.rerank(
            query=request.query,
            documents=documents_raw,
            top_n=request.top_n,
            max_length=max_length,
            instruction=request.instruction,
        )

    elapsed = time.perf_counter() - start_time
    resolved_model = resolve_model_id(request.model) or request.model
    logger.info(
        f"Rerank: model={resolved_model}, {len(documents_raw)} docs, "
        f"{output.total_tokens} tokens in {elapsed:.3f}s"
    )
    get_server_metrics().record_request_complete(
        prompt_tokens=output.total_tokens,
        completion_tokens=0,
        cached_tokens=0,
        prefill_duration=elapsed,
        model_id=resolved_model,
        request_duration=elapsed,
    )

    # Format response - results sorted by score (descending). Strings wrap
    # into {"text": "..."}; dict inputs pass through as-is so multimodal
    # callers get their original 'image' back.
    results = []
    for idx in output.indices:
        if request.return_documents:
            orig = documents_raw[idx]
            display_doc = orig if isinstance(orig, dict) else {"text": orig}
        else:
            display_doc = None
        result = RerankResult(
            index=idx,
            relevance_score=output.scores[idx],
            document=display_doc,
        )
        results.append(result)

    return RerankResponse(
        results=results,
        model=request.model,
        usage=RerankUsage(total_tokens=output.total_tokens),
    )


@app.post("/v1/systemone")
async def create_systemone(
    request: SystemOneRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Answer typed questions about a state with a decision or chat model.

    TypeSafe System One compatible endpoint. Every answer carries a
    probability for each option of a ``noul`` (yes/no), ``choice`` or
    ``score`` question. With d1, a ``text`` question returns an extracted
    span and a probability that the value was found.

    Example request:
    ```json
    {
        "model": "clef-flash-4bit",
        "state": "Checkout fails for every customer since the last deploy.",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Is this urgent?"}
        }
    }
    ```
    """
    oq_manager = getattr(_server_state, "oq_manager", None)
    if oq_manager and oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )
    _reject_lone_surrogates(request)

    # Tokenize and preprocess images before the keepalive response starts, so
    # request errors keep their real status codes.
    # The lease keeps the model loaded from encode() to the response.
    lease = _LLMEngineLease(http_request=http_request)
    reads_text = any(question.type == "text" for question in request.questions.values())
    headers = None
    try:
        if _is_decision_model(request.model):
            engine = await get_decision_engine(request.model, lease)
            if engine.kind == "hindsight":
                serving_model = _serving_model_id(lease, request.model)
                headers = {"x-hindsight-decision-model": quote(serving_model)}
            if reads_text and engine.kind != "d1":
                raise HTTPException(400, detail="Text questions require a d1 model.")
            try:
                plan = await engine.encode(
                    request.model_dump(), truncate=request.truncate
                )
            except DecisionContextLengthError as e:
                raise HTTPException(status_code=413, detail=str(e)) from e
            except DecisionRequestError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            async def _decide():
                start_time = time.perf_counter()
                result = await engine.systemone(plan)
                return (
                    result["answers"],
                    result["input_tokens"],
                    result.get("cached_tokens", 0),
                    time.perf_counter() - start_time,
                )

        else:
            if reads_text:
                raise HTTPException(400, detail="Text questions require a d1 model.")
            try:
                decision_request = decisions_request(request)
            except DecisionsRequestError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            # System One has no refusal answer.
            readouts = await _chat_model_decisions(
                decision_request, lease, require_answer=False
            )

            async def _decide():
                answers, *usage = await readouts()
                try:
                    return systemone_answers(request, answers), *usage
                except DecisionsRequestError as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e

        return await _json_response_or_keepalive(
            http_request,
            _systemone_body(request, _decide(), lease),
            headers=headers,
            lease=lease,
        )
    except BaseException:
        await lease.release()
        raise


async def _systemone_body(
    request: SystemOneRequest, run, lease: _LLMEngineLease
) -> str:
    answers, input_tokens, cached_tokens, elapsed = await run
    resolved_model = _serving_model_id(lease, request.model)
    logger.info(
        f"SystemOne: model={resolved_model}, {len(request.questions)} "
        f"questions, {input_tokens} tokens in {elapsed:.3f}s"
    )
    get_server_metrics().record_request_complete(
        prompt_tokens=input_tokens,
        completion_tokens=0,
        cached_tokens=cached_tokens,
        prefill_duration=elapsed,
        model_id=resolved_model,
        request_duration=elapsed,
    )
    return json.dumps(
        {
            "model": request.model,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
        ensure_ascii=False,
    )


def _is_decision_model(model: str) -> bool:
    pool = get_engine_pool()
    entry = pool.get_entry(pool.resolve_model_id(model, _server_state.settings_manager))
    return entry is not None and entry.engine_type == "decision"


@app.post("/v1/decisions")
async def create_decisions(
    request: DecisionRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Answer typed questions about an input with option probabilities.

    OpenAI Decisions API compatible endpoint. Chat models answer each
    ``predicate``, ``choice`` or ``score`` question from the next-token
    probabilities of the option letters; decision models use their own heads.

    Example request:
    ```json
    {
        "model": "qwen3-8b",
        "input": "Checkout fails for every customer since the last deploy.",
        "questions": [
            {"type": "predicate", "name": "urgent", "instructions": "Is this urgent?"}
        ]
    }
    ```
    """
    oq_manager = getattr(_server_state, "oq_manager", None)
    if oq_manager and oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )
    _reject_lone_surrogates(request)

    # The lease keeps the model loaded until the response is sent.
    lease = _LLMEngineLease(http_request=http_request)
    try:
        if _is_decision_model(request.model):
            engine = await get_decision_engine(request.model, lease)
            try:
                plan = await engine.encode(to_systemone(request))
            except DecisionContextLengthError as e:
                raise HTTPException(status_code=413, detail=str(e)) from e
            except DecisionRequestError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            async def _decide():
                start_time = time.perf_counter()
                result = await engine.systemone(plan)
                return (
                    from_systemone(request, result["answers"]),
                    result["input_tokens"],
                    result.get("cached_tokens", 0),
                    time.perf_counter() - start_time,
                )

        else:
            _decide = await _chat_model_decisions(request, lease)

        return await _json_response_or_keepalive(
            http_request, _decisions_body(request, _decide(), lease), lease=lease
        )
    except BaseException:
        await lease.release()
        raise


async def _chat_model_decisions(
    request: DecisionRequest, lease: _LLMEngineLease, require_answer: bool = True
):
    """Lease the chat model and return the readout runner for ``request``."""
    engine = await get_engine_for_model(request.model, lease=lease)
    lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))
    multimodal = isinstance(engine, VLMBatchedEngine) or getattr(
        engine, "supports_multimodal_fallback", False
    )
    chat_kwargs = _profile_kwargs(
        engine, request.model, _serving_model_id(lease, request.model)
    )

    def _prepare_readout(messages):
        try:
            num_prompt_tokens, prepared = _prepare_chat_prompt_for_request(
                engine,
                messages,
                chat_template_kwargs=READOUT_TEMPLATE_KWARGS,
                is_partial=True,
            )
        except Exception as e:
            if _is_chat_template_error(e):
                raise HTTPException(
                    status_code=400, detail=f"Chat template error: {e}"
                ) from e
            raise
        validate_context_window(num_prompt_tokens, request.model)
        if prepared is None:
            return chat_kwargs
        return {**chat_kwargs, "_prepared_prompt": prepared}

    async def _decide():
        await _raise_if_llm_lease_abort_requested(lease)
        start_time = time.perf_counter()
        try:
            result = await decide(
                engine,
                request,
                multimodal,
                prepare=_prepare_readout,
                require_answer=require_answer,
            )
        except DecisionsRequestError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return (
            result["answers"],
            result["input_tokens"],
            result["cached_tokens"],
            time.perf_counter() - start_time,
        )

    return _decide


async def _decisions_body(
    request: DecisionRequest, run, lease: _LLMEngineLease
) -> str:
    answers, input_tokens, cached_tokens, elapsed = await run
    resolved_model = _serving_model_id(lease, request.model)
    logger.info(
        f"Decisions: model={resolved_model}, {len(request.questions)} "
        f"questions, {input_tokens} tokens in {elapsed:.3f}s"
    )
    get_server_metrics().record_request_complete(
        prompt_tokens=input_tokens,
        completion_tokens=0,
        cached_tokens=cached_tokens,
        prefill_duration=elapsed,
        model_id=resolved_model,
        request_duration=elapsed,
    )
    return json.dumps(
        {
            "object": "decision",
            "model": request.model,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
        ensure_ascii=False,
    )


# =============================================================================
# Completion Endpoints
# =============================================================================


@app.post("/v1/completions")
async def create_completion(
    request: CompletionRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """Create a text completion."""
    _reject_lone_surrogates(request)
    unsupported = [
        name
        for name, value in (("logprobs", request.logprobs), ("echo", request.echo))
        if value
    ]
    if unsupported:
        names = " and ".join(unsupported)
        raise InvalidRequestError(
            f"{names} not supported on /v1/completions; use /v1/chat/completions "
            "for logprobs or drop the flag."
        )
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )
    lease = _LLMEngineLease(http_request=http_request)
    try:
        load_start = time.perf_counter()
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        _reject_unsupported_fields(request, engine)
        logit_bias_kwargs = _parse_logit_bias(request, engine)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))
        resolved_model = _serving_model_id(lease, request.model)

        # Handle single prompt or list of prompts
        prompts = (
            request.prompt if isinstance(request.prompt, list) else [request.prompt]
        )

        # Validate context window for each prompt
        prompt_token_ids_by_prompt = []
        for prompt in prompts:
            prompt_token_ids = list(engine.tokenizer.encode(prompt))
            prompt_token_ids_by_prompt.append(prompt_token_ids)
            validate_context_window(len(prompt_token_ids), request.model)

        # Pre-flight prefill memory guard — see create_chat_completion for
        # the reason this must precede any StreamingResponse return.
        # Thread the client-provided X-Request-ID when present so the 400
        # log line and the FastAPI handler trace correlate with whatever
        # the client is using on its side.
        upstream_request_id = http_request.headers.get("x-request-id")
        await _raise_if_llm_lease_abort_requested(lease)
        for prompt in prompts:
            await engine.preflight_completion(prompt, request_id=upstream_request_id)
        await _raise_if_llm_lease_abort_requested(lease)
        inference_request_id = str(uuid.uuid4())
        _reject_diffusion_structured_outputs(engine, guided_grammar=request.grammar)
        compiled_grammar = _compile_grammar_for_request(
            engine,
            structured_outputs=_normalize_structured_outputs(None, request.grammar),
        )

        _validate_sampling_params(request)

        if request.stream:
            response_id = f"cmpl-{uuid.uuid4().hex[:8]}"
            keepalive = _resolve_keepalive("openai_completion")
            if keepalive == _KEEPALIVE_COMPLETION_CHUNK:
                keepalive = _completion_keepalive_chunk(response_id, request.model)
            return _CleanupStreamingResponse(
                _release_after_stream(
                    _with_request_disconnect_abort(
                        _with_sse_keepalive(
                            stream_completion(
                                engine,
                                prompts[0],
                                request,
                                model_load_duration=model_load_duration,
                                prompt_token_ids=prompt_token_ids_by_prompt[0],
                                resolved_model=resolved_model,
                                response_id=response_id,
                                inference_request_id=inference_request_id,
                                cache_kwargs=_cache_kwargs(http_request),
                                compiled_grammar=compiled_grammar,
                                logit_bias=logit_bias_kwargs.get("logit_bias"),
                            ),
                            http_request=http_request,
                            keepalive_chunk=keepalive,
                        ),
                        http_request,
                        engine,
                        inference_request_id,
                    ),
                    lease,
                ),
                lease.release,
                media_type="text/event-stream",
                headers={
                    "X-Accel-Buffering": "no",
                    "Cache-Control": "no-cache",
                    _REQUEST_ID_HEADER: inference_request_id,
                },
            )

        # Non-streaming response with keepalive during prefill
        async def _build_completion():
            await _raise_if_llm_lease_abort_requested(lease)
            start_time = time.perf_counter()
            choices = []
            total_completion_tokens = 0
            total_prompt_tokens = 0
            total_cached_tokens = 0

            (
                temperature,
                top_p,
                top_k,
                repetition_penalty,
                min_p,
                presence_penalty,
                frequency_penalty,
                max_tokens,
                xtc_probability,
                xtc_threshold,
            ) = get_sampling_params(
                request.temperature,
                request.top_p,
                request.model,
                req_top_k=getattr(request, "top_k", None),
                req_repetition_penalty=getattr(request, "repetition_penalty", None),
                req_min_p=getattr(request, "min_p", None),
                req_presence_penalty=getattr(request, "presence_penalty", None),
                req_frequency_penalty=getattr(request, "frequency_penalty", None),
                req_max_tokens=request.max_tokens,
                req_xtc_probability=getattr(request, "xtc_probability", None),
                req_xtc_threshold=getattr(request, "xtc_threshold", None),
            )

            gen_kwargs = {}
            thinking_budget = _resolve_thinking_budget(request, request.model)
            if thinking_budget is not None:
                gen_kwargs["thinking_budget"] = thinking_budget
            # A list prompt runs one engine request per prompt, so no single id.
            if len(prompts) == 1:
                gen_kwargs["_request_id"] = inference_request_id
            # Widen the repetition-penalty look-back window when the client
            # asks for it (mlx-lm default window is 20 tokens).
            repetition_context_size = getattr(
                request, "repetition_context_size", None
            )
            if repetition_context_size is not None:
                gen_kwargs["repetition_context_size"] = repetition_context_size
            gen_kwargs.update(_no_repeat_ngram_kwargs(request))
            gen_kwargs.update(_ignore_eos_kwargs(request))
            if compiled_grammar is not None:
                gen_kwargs["compiled_grammar"] = compiled_grammar
            gen_kwargs.update(logit_bias_kwargs)
            gen_kwargs.update(_cache_kwargs(http_request))
            gen_kwargs.update(_profile_kwargs(engine, request.model, resolved_model))

            # First prompt's first-token timestamp only: later prompts start
            # after earlier generations, so their first_token_at would count
            # prior generation time as prefill.
            first_token_at = None
            for i, prompt in enumerate(prompts):
                output = await engine.generate(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    xtc_probability=xtc_probability,
                    xtc_threshold=xtc_threshold,
                    stop=request.stop,
                    seed=request.seed,
                    **gen_kwargs,
                )
                if i == 0:
                    first_token_at = getattr(output, "first_token_at", None)

                choices.append(
                    CompletionChoice(
                        index=i,
                        text=output.text,
                        finish_reason=output.finish_reason,
                    )
                )
                total_completion_tokens += output.completion_tokens
                total_prompt_tokens += output.prompt_tokens
                total_cached_tokens += output.cached_tokens

            elapsed = time.perf_counter() - start_time
            ttft = (
                (first_token_at - start_time)
                if first_token_at is not None
                else None
            )
            prefill_duration = ttft if ttft is not None else 0.0
            gen_duration = elapsed - prefill_duration if prefill_duration > 0 else elapsed
            tokens_per_sec = (
                total_completion_tokens / gen_duration if gen_duration > 0 else 0
            )
            logger.info(
                f"Completion: model={resolved_model}, "
                f"{total_completion_tokens} tokens in {elapsed:.2f}s "
                f"({tokens_per_sec:.1f} tok/s), prompt: {total_prompt_tokens}"
            )
            get_server_metrics().record_request_complete(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cached_tokens=total_cached_tokens,
                prefill_duration=prefill_duration,
                generation_duration=gen_duration,
                model_id=resolved_model,
                request_duration=elapsed,
            )

            return CompletionResponse(
                model=request.model,
                choices=choices,
                usage=Usage(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=total_cached_tokens,
                    ),
                    model_load_duration=(
                        round(model_load_duration, 2)
                        if model_load_duration > 1.0
                        else None
                    ),
                    total_time=round(elapsed, 2),
                    **(
                        _usage_timing_fields(
                            total_prompt_tokens,
                            total_completion_tokens,
                            ttft=ttft,
                            prefill_duration=prefill_duration,
                            generation_duration=gen_duration,
                            cached_tokens=total_cached_tokens,
                        )
                        if len(prompts) == 1
                        else {}
                    ),
                ),
            ).model_dump_json(exclude_none=True)

        completion_headers = None
        if len(prompts) == 1:
            completion_headers = {_REQUEST_ID_HEADER: inference_request_id}
            serving_attribution = _serving_attribution(resolved_model, request.model)
            if serving_attribution:
                completion_headers["x-omlx-serving-model"] = serving_attribution
        return await _json_response_or_keepalive(
            http_request,
            _build_completion(),
            lease=lease,
            headers=completion_headers,
        )
    except BaseException:
        await lease.release()
        raise


def _merge_chat_template_kwargs(
    request: ChatCompletionRequest, ms
) -> tuple[dict, int | None]:
    """Return the merged chat template kwargs and the thinking budget."""
    merged_ct_kwargs = merge_chat_template_request_kwargs(
        ms,
        merge_reasoning_effort_chat_template_kwargs(
            request.chat_template_kwargs,
            request.reasoning_effort,
        ),
    )

    # Auto-set enable_thinking in chat template kwargs when a positive thinking
    # budget is active (from request or model settings).  Some chat
    # templates (e.g. Gemma 4) explicitly suppress thinking unless this
    # kwarg is True.  Set it before grammar compilation, which reads the
    # thinking state to build the reasoning phase.
    thinking_budget = _resolve_thinking_budget(request, request.model)
    if (
        thinking_budget is not None
        and thinking_budget > 0
        and "enable_thinking" not in merged_ct_kwargs
    ):
        merged_ct_kwargs["enable_thinking"] = True
    return merged_ct_kwargs, thinking_budget


@dataclass
class _ChatTemplateMessages:
    messages: list[dict]
    is_partial: bool
    native_reasoning: bool


def _extract_chat_messages(
    request: ChatCompletionRequest,
    engine: BaseEngine,
    resolved_model: str | None,
    max_tool_result_tokens: int | None,
) -> _ChatTemplateMessages:
    """Convert request messages into the dicts the engine chat template takes."""
    # Extract messages - different engines need different content handling.
    # Templates that expose message.reasoning_content natively (Qwen 3.6+)
    # get reasoning as a separate field; others fall back to <think> inlined
    # in content.
    _entry = get_engine_pool().get_entry(resolved_model)
    native_reasoning = uses_native_reasoning_content(
        resolved_model,
        config_model_type=(
            getattr(_entry, "config_model_type", None) if _entry is not None else None
        ),
        engine_model_type=getattr(engine, "model_type", None),
        preserve_thinking_default=(
            getattr(_entry, "preserve_thinking_default", None)
            if _entry is not None
            else None
        ),
    )
    is_vlm = _engine_accepts_images(engine)
    extractor = getattr(engine, "message_extractor", None)
    if extractor is not None:
        extractor_kwargs = {}
        try:
            if "consolidate_system_messages" in inspect.signature(extractor).parameters:
                extractor_kwargs["consolidate_system_messages"] = False
        except (TypeError, ValueError):
            pass
        messages = extractor(
            request.messages,
            max_tool_result_tokens,
            engine.tokenizer,
            **extractor_kwargs,
        )
    elif is_vlm:
        # VLM: preserve image_url content parts
        messages = extract_multimodal_content(
            request.messages,
            max_tool_result_tokens,
            engine.tokenizer,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )
    else:
        messages = extract_text_content(
            request.messages,
            max_tool_result_tokens,
            engine.tokenizer,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )

    # Detect and strip partial mode at the API boundary — exactly once,
    # before any chat template application.  The boolean result is forwarded
    # as an explicit parameter so the engine never has to re-derive it.
    is_partial = detect_and_strip_partial(messages)
    return _ChatTemplateMessages(
        messages=messages,
        is_partial=is_partial,
        native_reasoning=native_reasoning,
    )


def _engine_accepts_images(engine: BaseEngine) -> bool:
    """Whether image content parts should reach ``engine``.

    In-process VLMs read them, and an external engine can declare it (Splash
    serving a checkpoint with a vision tower). Other engines get text only.
    """
    return isinstance(engine, VLMBatchedEngine) or bool(
        getattr(engine, "accepts_image_input", False)
    )


def _keeps_uncallable_tools(engine: BaseEngine, tools: list | None) -> bool:
    return bool(tools) and getattr(engine, "handles_tool_choice", False)


def _resolve_template_tools(
    request: ChatCompletionRequest,
    engine: BaseEngine,
    resolved_model: str | None,
) -> list[dict] | None:
    """Return the request tools, plus exposed MCP tools, in template form."""
    # Merge MCP tools with user-provided tools unless the request explicitly
    # disables tool use.
    tools_disabled = request.tool_choice == "none" and not _keeps_uncallable_tools(
        engine, request.tools
    )
    if getattr(engine, "is_diffusion_model", False) and not getattr(
        engine, "supports_tool_calling", False
    ):
        if request.tools and not tools_disabled:
            raise InvalidRequestError(
                "Tool calling is not supported for this diffusion model "
                "(no tool parser matched its chat template).",
                field="tools",
            )
        tools_disabled = True
    effective_tools = None if tools_disabled else request.tools
    if _server_state.mcp_manager and not tools_disabled and mcp_tools_exposed():
        # Convert Pydantic ToolDefinition models to dicts for merge_tools
        user_tools_dicts = (
            [t.model_dump() for t in request.tools] if request.tools else None
        )
        effective_tools = _server_state.mcp_manager.get_merged_tools(user_tools_dicts)

    return _tools_for_template(
        effective_tools,
        resolved_model,
        keep_strict=getattr(engine, "enforces_strict_tools", False),
    )


def _tools_for_template(
    tools: list | None, resolved_model: str | None, *, keep_strict: bool = False
) -> list[dict] | None:
    tools_for_template = convert_tools_for_template(tools, keep_strict=keep_strict)
    # Gemma 4 drops required params that lack descriptions — enrich them
    if tools_for_template and "gemma" in (resolved_model or "").lower():
        tools_for_template = enrich_tool_params_for_gemma4(tools_for_template)
    return tools_for_template


def _is_chat_template_error(e: Exception) -> bool:
    # Jinja2 TemplateError, AssertionError from strict role validation,
    # ValueError, etc.
    err_name = type(e).__name__.lower()
    err_msg = str(e).lower()
    return (
        "template" in err_name
        or "template" in err_msg
        or isinstance(e, (AssertionError, ValueError))
    )


def _apply_preserve_thinking_default(
    resolved_model: str | None, merged_ct_kwargs: dict
) -> None:
    # Auto-set preserve_thinking only when the template advertises support
    # for it (Qwen 3.6+). Other templates silently ignore unknown kwargs
    # today but strict templates could raise, so gate on the detected flag.
    _entry = get_engine_pool().get_entry(resolved_model)
    if (
        _entry is not None
        and _entry.preserve_thinking_default is True
        and merged_ct_kwargs.get("enable_thinking") is not False
        and "preserve_thinking" not in merged_ct_kwargs
    ):
        merged_ct_kwargs["preserve_thinking"] = True


@app.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Create a chat completion.

    Structured output (JSON mode):
    ```json
    response_format={"type": "json_object"}
    ```

    Structured output (JSON Schema):
    ```json
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "my_schema",
            "schema": {"type": "object", "properties": {...}}
        }
    }
    ```
    """
    _reject_lone_surrogates(request)
    # Log incoming request summary at debug, message content at trace
    logger.debug(
        f"Chat completion request received: model={request.model}, "
        f"messages={len(request.messages)}, stream={request.stream}, "
        f"max_tokens={request.max_tokens}, temp={request.temperature}"
    )
    if logger.isEnabledFor(5):
        for i, msg in enumerate(request.messages):
            content_preview = str(msg.content)[:200] if msg.content else "(empty)"
            logger.log(
                5, "  Message[%d]: role=%s, content=%s...", i, msg.role, content_preview
            )

    if is_markitdown_model(request.model):
        return await _create_markitdown_chat_completion(request, http_request)

    request = await _preprocess_markitdown_files_for_llm(request)

    # Block inference during quantization to prevent GPU Metal errors
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    lease = _LLMEngineLease(http_request=http_request)
    try:
        load_start = time.perf_counter()
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        # Use the exact model selected by the pool, including fallback.
        resolved_model = _serving_model_id(lease, request.model)
        serving_attribution = _serving_attribution(resolved_model, request.model)

        # Get per-model settings
        max_tool_result_tokens = None
        reasoning_parser = None
        settings_guided_grammar = None
        ms = get_model_settings_for_request(request.model)
        if ms:
            max_tool_result_tokens = ms.max_tool_result_tokens
            reasoning_parser = ms.reasoning_parser
            settings_guided_grammar = _settings_guided_grammar(ms)
        merged_ct_kwargs, thinking_budget = _merge_chat_template_kwargs(request, ms)

        chat_messages = _extract_chat_messages(
            request, engine, resolved_model, max_tool_result_tokens
        )
        messages = chat_messages.messages
        is_partial = chat_messages.is_partial
        native_reasoning = chat_messages.native_reasoning

        # Compile grammar for structured output (logit-level enforcement).
        # Grammar compilation needs the tokenizer, so ensure the engine is loaded.
        response_format = request.response_format
        guided_grammar = _effective_guided_grammar(
            structured_outputs=request.structured_outputs,
            response_format=response_format,
            request_guided_grammar=request.guided_grammar,
            settings_guided_grammar=settings_guided_grammar,
        )
        structured_outputs = _normalize_structured_outputs(
            request.structured_outputs,
            guided_grammar,
        )
        _reject_diffusion_structured_outputs(
            engine,
            response_format=response_format,
            structured_outputs=structured_outputs,
            guided_grammar=guided_grammar,
        )
        if request.logprobs and not engine.supports_logprobs:
            raise InvalidRequestError(
                "logprobs is not supported for this model.", field="logprobs"
            )
        _reject_unsupported_fields(request, engine)
        logit_bias_kwargs = _parse_logit_bias(request, engine)
        native_response_format = _native_response_format(
            engine, response_format, structured_outputs
        )
        tools_for_template = _resolve_template_tools(request, engine, resolved_model)
        if native_response_format is None and (
            structured_outputs is not None or response_format
        ):
            await engine.start()
            reasoning_parser = _grammar_reasoning_parser(engine, reasoning_parser)
        compile_grammar = partial(
            _compile_grammar_for_request,
            engine,
            structured_outputs=structured_outputs,
            response_format=response_format,
            chat_template_kwargs=(
                {"enable_thinking": False} if is_partial else merged_ct_kwargs
            ),
            tools=tools_for_template,
        )
        compiled_grammar = (
            None
            if native_response_format is not None
            else compile_grammar(reasoning_parser=reasoning_parser)
        )
        # Fall back to prompt injection when grammar is not compiled. The degrade
        # is also surfaced to the caller as a Warning response header (#1241).
        # Only response formats that actually request grammar-constrained JSON
        # (json_object / json_schema) can be "unenforced"; a plain text format
        # never asked for enforcement, so it must not warn (#1241 review).
        response_format_warning = None
        if (
            native_response_format is None
            and compiled_grammar is None
            and _response_format_requests_grammar(response_format)
        ):
            response_format_warning = _response_format_warning_header(response_format)
        if native_response_format is None:
            json_instruction = _json_instruction_for_request(
                engine,
                compiled_grammar,
                structured_outputs=structured_outputs,
                response_format=response_format,
                tools=tools_for_template,
                reasoning_parser=reasoning_parser,
            )
            if json_instruction:
                messages = _inject_json_instruction(messages, json_instruction)
            elif "response_format" not in merged_ct_kwargs:
                template_rf = _template_response_format(
                    engine,
                    structured_outputs=structured_outputs,
                    response_format=response_format,
                )
                if template_rf is not None:
                    merged_ct_kwargs["response_format"] = template_rf

        # Resolve template defaults before preparing the prompt for reuse.
        _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)
        await _ensure_tokenizer_for_system_probe(engine, messages)
        messages = prepare_system_messages_for_template(
            messages,
            engine.tokenizer,
            tools=tools_for_template,
            chat_template_kwargs=merged_ct_kwargs or None,
            is_partial=is_partial,
            unsupported_mid_system_policy=_unsupported_mid_system_policy(),
        )
        # Validate context window before sending to model
        try:
            num_prompt_tokens, prepared_prompt = await _prepare_prompt_off_loop(
                engine,
                _prepare_chat_prompt_for_request,
                messages,
                tools_for_template,
                chat_template_kwargs=merged_ct_kwargs or None,
                is_partial=is_partial,
            )
        except Exception as e:
            if _is_chat_template_error(e):
                raise HTTPException(status_code=400, detail=f"Chat template error: {e}")
            raise
        validate_context_window(num_prompt_tokens, request.model)

        _validate_sampling_params(request)
        # Prepare kwargs
        (
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            min_p,
            presence_penalty,
            frequency_penalty,
            max_tokens,
            xtc_probability,
            xtc_threshold,
        ) = get_sampling_params(
            request.temperature,
            request.top_p,
            request.model,
            req_top_k=getattr(request, "top_k", None),
            req_repetition_penalty=getattr(request, "repetition_penalty", None),
            req_min_p=getattr(request, "min_p", None),
            req_presence_penalty=getattr(request, "presence_penalty", None),
            req_frequency_penalty=getattr(request, "frequency_penalty", None),
            req_max_tokens=request.max_tokens,
            req_xtc_probability=getattr(request, "xtc_probability", None),
            req_xtc_threshold=getattr(request, "xtc_threshold", None),
        )
        chat_kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "xtc_probability": xtc_probability,
            "xtc_threshold": xtc_threshold,
        }

        # Widen the repetition-penalty look-back window when the client
        # asks for it (mlx-lm default window is 20 tokens).
        repetition_context_size = getattr(
            request, "repetition_context_size", None
        )
        if repetition_context_size is not None:
            chat_kwargs["repetition_context_size"] = repetition_context_size
        chat_kwargs.update(_no_repeat_ngram_kwargs(request))
        chat_kwargs.update(_ignore_eos_kwargs(request))
        chat_kwargs.update(logit_bias_kwargs)
        chat_kwargs.update(_cache_kwargs(http_request))
        chat_kwargs.update(_profile_kwargs(engine, request.model, resolved_model))

        # Add seed for reproducible generation (best-effort)
        if request.seed is not None:
            chat_kwargs["seed"] = request.seed

        if request.logprobs:
            chat_kwargs["logprobs"] = True
            chat_kwargs["top_logprobs"] = request.top_logprobs or 0

        # Add thinking budget if applicable
        if thinking_budget is not None:
            chat_kwargs["thinking_budget"] = thinking_budget

        if prepared_prompt is not None:
            chat_kwargs["_prepared_prompt"] = prepared_prompt

        # Add compiled grammar for logit-level structured output.
        # When a reasoning_parser is configured, the structural tag includes
        # a thinking phase — auto-set a thinking_budget so the model exits
        # the reasoning phase and the grammar can activate.
        if compiled_grammar is not None:
            if reasoning_parser is None and not is_partial:
                reasoning_parser, reasoning_mode = _template_grammar_reasoning(
                    engine, prepared_prompt
                )
                if reasoning_parser is not None:
                    compiled_grammar = compile_grammar(
                        reasoning_parser=reasoning_parser,
                        reasoning_mode=reasoning_mode,
                    )
            chat_kwargs["compiled_grammar"] = compiled_grammar
            if reasoning_parser and "thinking_budget" not in chat_kwargs:
                default_budget = min(max_tokens // 2, 4096)
                chat_kwargs["thinking_budget"] = default_budget
                logger.debug(
                    "Auto-set thinking_budget=%d for grammar-constrained request",
                    default_budget,
                )
        if native_response_format is not None:
            chat_kwargs["response_format"] = native_response_format

        # Add tools if provided (includes MCP tools)
        if tools_for_template and request.tool_choice == "none":
            chat_kwargs["uncallable_tools"] = tools_for_template
            tools_for_template = None
        elif tools_for_template:
            chat_kwargs["tools"] = tools_for_template

        # Add chat template kwargs
        if merged_ct_kwargs:
            chat_kwargs["chat_template_kwargs"] = merged_ct_kwargs

        # Forward partial-mode decision to the engine explicitly
        chat_kwargs["is_partial"] = is_partial
        chat_kwargs["preserve_reasoning"] = cache_reasoning_output(
            ms, native_reasoning=native_reasoning, chat_template_kwargs=merged_ct_kwargs
        )

        # SpecPrefill: per-request overrides
        if request.specprefill is not None:
            chat_kwargs["specprefill"] = request.specprefill
        if request.specprefill_keep_pct is not None:
            chat_kwargs["specprefill_keep_pct"] = request.specprefill_keep_pct
        if getattr(request, "specprefill_threshold", None) is not None:
            chat_kwargs["specprefill_threshold"] = request.specprefill_threshold

        if request.stop:
            chat_kwargs["stop"] = request.stop
            # Reasoning comes back separately, so stop strings skip it (#3943).
            chat_kwargs["stop_skips_reasoning"] = True

        # Pre-flight prefill memory guard. Must run BEFORE either branch wraps
        # the response in a StreamingResponse — starlette emits
        # http.response.start (status 200) before iterating the body generator,
        # so a typed exception thrown later by add_request lands as "Caught
        # handled exception, but response already started" and the client sees
        # an incomplete chunked read. Running the check here lets
        # prefill_memory_exceeded_handler return a clean HTTP 400.
        await _raise_if_llm_lease_abort_requested(lease)
        await engine.preflight_chat(
            messages,
            request_id=http_request.headers.get("x-request-id"),
            **chat_kwargs,
        )

        await _raise_if_llm_lease_abort_requested(lease)
        inference_request_id = str(uuid.uuid4())
        chat_kwargs["_request_id"] = inference_request_id

        if request.stream:
            # Pre-mint the completion id so the keepalive frame (emitted before the
            # generator starts) can share it. See _chat_keepalive_chunk.
            response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            keepalive = _resolve_keepalive("openai_chat")
            if keepalive == _KEEPALIVE_CHAT_CHUNK:
                keepalive = _chat_keepalive_chunk(response_id, request.model)
            sse_headers = {
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-cache",
                _REQUEST_ID_HEADER: inference_request_id,
            }
            if serving_attribution:
                sse_headers["x-omlx-serving-model"] = serving_attribution
            if response_format_warning:
                sse_headers["Warning"] = response_format_warning
            return _CleanupStreamingResponse(
                _release_after_stream(
                    _with_request_disconnect_abort(
                        _with_sse_keepalive(
                            stream_chat_completion(
                                engine,
                                messages,
                                request,
                                model_load_duration=model_load_duration,
                                resolved_model=resolved_model,
                                response_id=response_id,
                                **chat_kwargs,
                            ),
                            http_request=http_request,
                            keepalive_chunk=keepalive,
                        ),
                        http_request,
                        engine,
                        inference_request_id,
                    ),
                    lease,
                ),
                lease.release,
                media_type="text/event-stream",
                headers=sse_headers,
            )

        # Non-streaming response with keepalive during prefill
        async def _build_chat_completion():
            await _raise_if_llm_lease_abort_requested(lease)
            start_time = time.perf_counter()

            output = await engine.chat(messages=messages, **chat_kwargs)

            elapsed = time.perf_counter() - start_time
            is_diffusion = getattr(engine, "is_diffusion_model", False)
            first_token_at = getattr(output, "first_token_at", None)
            ttft = (
                (first_token_at - start_time)
                if first_token_at is not None
                else None
            )
            metric_prefill = ttft if ttft is not None else 0.0
            gen_duration = (
                elapsed - metric_prefill if metric_prefill > 0 else elapsed
            )
            speed_duration = elapsed if is_diffusion else gen_duration
            tokens_per_sec = (
                output.completion_tokens / speed_duration if speed_duration > 0 else 0
            )
            speed_text = _format_generation_speed_for_log(
                output,
                tokens_per_sec,
                is_diffusion=is_diffusion,
            )
            logger.info(
                f"Chat completion: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {elapsed:.2f}s "
                f"({speed_text}), prompt: {output.prompt_tokens}, "
                f"finish_reason={output.finish_reason}, max_tokens={max_tokens}, "
                f"request_max_tokens={request.max_tokens}"
            )
            metric_prefill_duration, metric_gen_duration = _resolve_metric_durations(
                output,
                is_diffusion=is_diffusion,
                prefill_duration=metric_prefill,
                generation_duration=gen_duration,
            )

            get_server_metrics().record_request_complete(
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                cached_tokens=output.cached_tokens,
                prefill_duration=metric_prefill_duration,
                generation_duration=metric_gen_duration,
                model_id=resolved_model,
                request_duration=elapsed,
            )

            # Separate thinking from content
            raw_text = clean_special_tokens(output.text, engine.tokenizer) if output.text else ""
            thinking_content, regular_content = extract_thinking_outside_calls(
                raw_text,
                engine.tokenizer,
                tools_for_template,
                leading_only=_leading_thinking_only(engine),
                truncated=output.finish_reason == "length",
                start_in_thinking=_chat_prompt_opens_thinking(
                    engine, messages, chat_kwargs
                ),
            )
            cleaned_thinking = sanitize_tool_call_markup(
                thinking_content, engine.tokenizer
            )

            # Protocol parsers can return structured tool_calls directly.
            if output.tool_calls:
                tool_calls = _convert_parser_tool_calls(output.tool_calls)
                cleaned_text = regular_content
            else:
                extraction = extract_tool_calls_with_thinking(
                    thinking_content,
                    regular_content,
                    tokenizer=engine.tokenizer,
                    tools=tools_for_template,
                    finish_reason=output.finish_reason,
                )
                cleaned_text = extraction.cleaned_text
                tool_calls = extraction.tool_calls
                recovered, withheld_payload = _nonstream_recovery_text(
                    extraction,
                    regular_content,
                    output,
                    engine.tokenizer,
                    tools_for_template,
                    start_in_thinking=_chat_prompt_opens_thinking(
                        engine, messages, chat_kwargs
                    ),
                )
                if recovered is not None:
                    cleaned_text = recovered
                elif failure := _tool_call_failure(
                    extraction,
                    withheld_payload=withheld_payload,
                    finish_reason=output.finish_reason,
                ):
                    raise _ToolCallGenerationError(failure["error"])
                cleaned_thinking = extraction.cleaned_thinking

            # Process response_format if specified
            if response_format and not tool_calls:
                cleaned_text, _, is_valid, error = parse_json_output(
                    cleaned_text, response_format
                )
                if not is_valid:
                    logger.warning(f"JSON validation failed: {error}")

            # Reverse Gemma 4 parameter renaming (param_description -> description)
            if tool_calls and "gemma" in (resolved_model or "").lower():
                for tc in tool_calls:
                    if tc.function and tc.function.arguments:
                        try:
                            args = json.loads(tc.function.arguments)
                            args = restore_gemma4_param_names(args)
                            tc.function.arguments = json.dumps(args, ensure_ascii=False)
                        except (json.JSONDecodeError, AttributeError):
                            pass

            # A length stop can cut a later call, so it wins over tool_calls.
            finish_reason = (
                "tool_calls"
                if tool_calls and output.finish_reason != "length"
                else output.finish_reason
            )
            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, cleaned_thinking, output.completion_tokens
            )

            return ChatCompletionResponse(
                model=request.model,
                serving_model_id=serving_attribution,
                choices=[
                    ChatCompletionChoice(
                        message=AssistantMessage(
                            content=cleaned_text.strip() if cleaned_text else None,
                            reasoning_content=(
                                cleaned_thinking if cleaned_thinking else None
                            ),
                            tool_calls=tool_calls,
                        ),
                        logprobs=(
                            _choice_logprobs(output.logprobs)
                            if request.logprobs
                            else None
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=Usage(
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    total_tokens=output.prompt_tokens + output.completion_tokens,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=output.cached_tokens,
                    ),
                    completion_tokens_details=CompletionTokensDetails(
                        reasoning_tokens=reasoning_token_count,
                    ),
                    model_load_duration=(
                        round(model_load_duration, 2)
                        if model_load_duration > 1.0
                        else None
                    ),
                    total_time=round(elapsed, 2),
                    **_usage_timing_fields(
                        output.prompt_tokens,
                        output.completion_tokens,
                        ttft=ttft,
                        prefill_duration=metric_prefill_duration,
                        generation_duration=metric_gen_duration,
                        cached_tokens=output.cached_tokens,
                    ),
                ),
            ).model_dump_json(exclude_none=True)

        json_headers = {_REQUEST_ID_HEADER: inference_request_id}
        if serving_attribution:
            json_headers["x-omlx-serving-model"] = serving_attribution
        if response_format_warning:
            json_headers["Warning"] = response_format_warning
        return await _json_response_or_keepalive(
            http_request, _build_chat_completion(), lease=lease, headers=json_headers
        )

    except BaseException:
        await lease.release()
        raise


def _inject_json_instruction(messages: list, instruction: str) -> list:
    """
    Inject JSON instruction into messages.

    If a system message exists, append to it. Otherwise, prepend a new system message.
    """
    messages = list(messages)  # Make a copy

    # Only attach to a leading system message. A mid-conversation system
    # message may be intentionally placed there to preserve prefix cache hits.
    system_idx = None
    if messages:
        first = messages[0]
        role = (
            first.get("role")
            if isinstance(first, dict)
            else getattr(first, "role", None)
        )
        if role == "system":
            system_idx = 0

    if system_idx is not None:
        # Append to existing system message
        msg = messages[system_idx]
        if isinstance(msg, dict):
            existing = msg.get("content", "")
            msg["content"] = f"{existing}\n\n{instruction}"
        else:
            existing = getattr(msg, "content", "") or ""
            msg.content = f"{existing}\n\n{instruction}"
    else:
        # Prepend new system message
        messages.insert(0, {"role": "system", "content": instruction})

    return messages


def _normalize_structured_outputs(
    structured_outputs=None, guided_grammar: str | None = None
):
    """Fold guided_grammar into the existing structured_outputs grammar shape."""
    if structured_outputs is not None:
        return structured_outputs
    if guided_grammar:
        return {"grammar": guided_grammar}
    return None


def _estimate_reasoning_tokens(
    tokenizer, reasoning_text: str, completion_tokens: int
) -> int:
    if not reasoning_text:
        return 0
    token_ids = tokenizer.encode(reasoning_text.strip(), add_special_tokens=False)
    return min(len(token_ids), completion_tokens)


def _choice_logprobs(entries) -> ChoiceLogprobs:
    return ChoiceLogprobs(
        content=[
            ChatCompletionTokenLogprob(
                token=entry.text,
                logprob=entry.logprob,
                bytes=entry.token_bytes,
                top_logprobs=[
                    TopLogprob(
                        token=alt.text, logprob=alt.logprob, bytes=alt.token_bytes
                    )
                    for alt in entry.top
                ],
            )
            for entry in entries or []
        ]
    )


def _reject_diffusion_structured_outputs(
    engine: BaseEngine,
    *,
    response_format=None,
    structured_outputs=None,
    guided_grammar: str | None = None,
) -> None:
    if not getattr(engine, "is_diffusion_model", False):
        return
    # ``response_format`` (json_object / json_schema) is NOT rejected here:
    # it degrades to prompt-injected JSON with a Warning header, the same
    # fallback used when xgrammar is unavailable (#1241).  Only explicit
    # grammar requests — ``structured_outputs`` and ``guided_grammar`` —
    # are rejected, because logit-mask enforcement has no equivalent in
    # the parallel denoising loop.
    if structured_outputs is None and not guided_grammar:
        return
    raise InvalidRequestError(
        "structured_outputs and guided grammar are not supported "
        "with diffusion models (response_format degrades to "
        "prompt-injected JSON).",
        field="response_format",
    )


def _settings_guided_grammar(settings) -> str | None:
    """Return a non-empty enabled model-level guided grammar."""
    if not settings:
        return None
    if not getattr(settings, "guided_grammar_enabled", False):
        return None
    grammar = getattr(settings, "guided_grammar", None)
    if not grammar:
        return None
    grammar = grammar.strip()
    return grammar or None


def _effective_guided_grammar(
    structured_outputs=None,
    response_format=None,
    request_guided_grammar: str | None = None,
    settings_guided_grammar: str | None = None,
) -> str | None:
    """Choose the request grammar alias or eligible model default."""
    if request_guided_grammar:
        return request_guided_grammar
    if structured_outputs is None and response_format is None:
        return settings_guided_grammar
    return None


def _build_format_element(structured_outputs=None, response_format=None):
    """Build an xgrammar structural-tag format element from the request.

    Returns a format dict (e.g. ``{"type": "json_schema", ...}``) suitable
    for embedding in a structural tag, or ``None`` if no grammar is needed.
    Also returns ``"bare"`` compilation hint when the grammar should be
    compiled directly (EBNF / regex / choice) rather than via structural tag.
    """
    import json as _json

    from .api.openai_models import StructuredOutputOptions

    if structured_outputs is not None:
        if isinstance(structured_outputs, dict):
            structured_outputs = StructuredOutputOptions(**structured_outputs)

        if structured_outputs.json_schema is not None:
            schema = structured_outputs.json_schema
            if isinstance(schema, str):
                schema = _json.loads(schema)
            return {"type": "json_schema", "json_schema": schema}
        if structured_outputs.grammar is not None:
            return {"type": "grammar", "grammar": structured_outputs.grammar}
        if structured_outputs.regex is not None:
            return {"type": "regex", "pattern": structured_outputs.regex}
        if structured_outputs.choice is not None:
            ebnf = "root ::= " + " | ".join(
                _json.dumps(c) for c in structured_outputs.choice
            )
            return {"type": "grammar", "grammar": ebnf}

    if response_format is not None:
        rf = response_format
        rf_type = rf.get("type") if isinstance(rf, dict) else getattr(rf, "type", None)
        if rf_type == "json_schema":
            js = (
                rf.get("json_schema")
                if isinstance(rf, dict)
                else getattr(rf, "json_schema", None)
            )
            if js is not None:
                schema = (
                    js.get("schema")
                    if isinstance(js, dict)
                    else getattr(js, "schema_", None)
                )
                if schema is not None:
                    return {"type": "json_schema", "json_schema": schema}
        elif rf_type == "json_object":
            return {"type": "json_schema", "json_schema": {}}

    return None


def _json_instruction_for_request(
    engine,
    compiled_grammar,
    structured_outputs=None,
    response_format=None,
    *,
    tools=None,
    reasoning_parser=None,
) -> str | None:
    if compiled_grammar is None:
        if not _response_format_requests_grammar(response_format):
            return None
    elif not _grammar_tool_markers(engine, tools, reasoning_parser):
        return None
    if structured_outputs is not None:
        fmt = _build_format_element(structured_outputs=structured_outputs)
        if fmt is not None:
            if fmt["type"] != "json_schema":
                return None
            response_format = {
                "type": "json_schema",
                "json_schema": {"schema": fmt["json_schema"]},
            }
    return build_json_system_prompt(response_format, tools_available=bool(tools))


def _template_response_format(
    engine: BaseEngine,
    *,
    structured_outputs=None,
    response_format=None,
) -> dict | None:
    if getattr(engine, "model_type", None) not in MUSE_GLIMMER_MODEL_TYPES:
        return None
    fmt = _build_format_element(structured_outputs, response_format)
    if fmt is None or fmt.get("type") != "json_schema":
        return None
    schema = fmt.get("json_schema")
    if not isinstance(schema, dict) or not schema:
        return None
    return {"type": "json_schema", "json_schema": {"schema": schema}}


def _patch_output_format(tag_dict: dict, user_grammar: dict) -> bool:
    """Replace the output ``any_text`` slot in a builtin structural tag.

    Walks the structural tag dict produced by
    ``xgrammar.get_builtin_structural_tag`` and swaps the ``any_text``
    element that represents the model's output with ``user_grammar``.

    Returns ``True`` if a replacement was made.
    """
    fmt = tag_dict.get("format", tag_dict)

    if fmt.get("type") == "any_text":
        tag_dict["format"] = user_grammar
        return True

    if fmt.get("type") == "sequence":
        for i in range(len(fmt["elements"]) - 1, -1, -1):
            if fmt["elements"][i].get("type") == "any_text":
                fmt["elements"][i] = user_grammar
                return True

    if fmt.get("type") == "tags_with_separator":
        for tag in reversed(fmt["tags"]):
            if tag.get("type") == "tag" and "final" in tag.get("begin", ""):
                tag["content"] = user_grammar
                return True
        if fmt["tags"]:
            fmt["tags"][-1]["content"] = user_grammar
            return True

    return False


def _minimax_m3_reasoning_mode(chat_template_kwargs: dict) -> str:
    """Return the xgrammar reasoning mode that matches the M3 generation prompt.

    Uses the same precedence as the M3 ``thinking_mode`` translator. The
    template renders a missing or unknown mode as adaptive, which leaves no
    ``<mm:think>`` opener in the prompt; xgrammar calls that mode "auto".
    """
    if "thinking_mode" in chat_template_kwargs:
        mode = chat_template_kwargs["thinking_mode"]
    elif chat_template_kwargs.get("enable_thinking") is True:
        mode = "enabled"
    elif chat_template_kwargs.get("enable_thinking") is False:
        mode = "disabled"
    else:
        mode = None
    return mode if mode in ("enabled", "disabled") else "auto"


def _allow_reasoning_opener(tag_dict: dict) -> None:
    """Let an already-open reasoning block start with its own opener.

    The grammar is compiled before the prompt is rendered, so the opener may be
    in the prompt (Qwen3.5) or left to the model (Qwen3). xgrammar 0.2.8
    excludes it from the reasoning body, which masks the model's first token in
    the second case.
    """
    fmt = tag_dict.get("format", tag_dict)
    if fmt.get("type") != "sequence" or not fmt.get("elements"):
        return
    prefix = fmt["elements"][0]
    if prefix.get("type") == "sequence" and prefix.get("elements"):
        prefix = prefix["elements"][0]
    end = prefix.get("end", "")
    if (
        prefix.get("type") != "tag"
        or prefix.get("begin") != ""
        or not end.startswith("</")
    ):
        return
    opener = "<" + end[2:]
    content = prefix.get("content") or {}
    if opener in (content.get("excludes") or []):
        content["excludes"] = [x for x in content["excludes"] if x != opener]


def _end_harmony_final_on_stop(tag_dict: dict) -> None:
    """Let the Harmony final message end with the model's stop token.

    ``<|return|>`` is the gpt-oss EOS, so xgrammar accepts it only as a stop
    token and never as tag end text. The builtin end list then leaves only
    ``<|end|>``, after which the model opens another message.
    """
    for tag in tag_dict["format"]["tags"]:
        if tag.get("begin") == "<|channel|>final<|message|>":
            tag["end"] = ""


def _grammar_reasoning_parser(engine, reasoning_parser: str | None) -> str | None:
    """Return the structural tag parser for a grammar-constrained request."""
    # gpt-oss output always goes through the Harmony parser, which needs the
    # channel headers that a bare grammar would mask.
    if reasoning_parser is None and engine.model_type == "gpt_oss":
        return "harmony"
    if reasoning_parser is None and engine.model_type in INKLING2_MODEL_TYPES:
        return "inkling2"
    if reasoning_parser is None and engine.model_type == "qwen4_moe":
        return "qwen4"
    if reasoning_parser is None and engine.model_type in ("qwen4_exp", "agnes_pro"):
        return "qwen_3_5"
    if reasoning_parser is None and engine.model_type == "mistral_large5":
        return "mistral_large5"
    if reasoning_parser is None and engine.model_type in MUSE_GLIMMER_MODEL_TYPES:
        return "muse_glimmer"
    return reasoning_parser


_TEMPLATE_GRAMMAR_PARSERS = {
    model_type: parser
    for parser, model_types in (
        ("qwen_3", "qwen3 qwen3_moe qwen3_next qwen3_vl qwen3_vl_moe"),
        ("qwen_3_5", "qwen3_5 qwen3_5_text qwen3_5_moe qwen3_5_moe_text"),
        ("glm_4_7", "glm4_moe glm4_moe_lite glm_moe_dsa glm5_next glm5_next_text"),
        ("deepseek_r1", "deepseek_v3"),
        ("deepseek_v3_2", "deepseek_v32"),
        ("deepseek_v4", "deepseek_v4"),
        ("deepseek_v4_1", "deepseek_v41"),
        ("minimax", "minimax_m2"),
        ("minimax_m3", "minimax_m3 minimax_m3_vl"),
        ("kimi", "kimi_k25"),
        ("gemma_4", "gemma4 gemma4_text gemma4_unified"),
        ("hy_v4", "hy_v4_vl hy_v4_flash"),
    )
    for model_type in model_types.split()
}


def _template_grammar_reasoning(
    engine, prepared_prompt: tuple[str, list[int]]
) -> tuple[str | None, str | None]:
    parser = _TEMPLATE_GRAMMAR_PARSERS.get(engine.model_type)
    if parser is None:
        return None, None
    prompt, token_ids = prepared_prompt[:2]
    if parser == "minimax_m3":
        if prompt.endswith("</mm:think>"):
            return None, None
        return parser, "enabled" if prompt.endswith("<mm:think>") else "auto"
    if prompt_opens_thinking(engine.tokenizer, prompt, token_ids)[0]:
        return parser, "enabled"
    if parser == "gemma_4" and "<|think|>" in prompt:
        return parser, "auto"
    return None, None


_SEPARATE_TOOL_MESSAGE_PARSERS = frozenset({"harmony", "inkling2", "muse_glimmer"})


def _grammar_tool_markers(engine, tools, reasoning_parser) -> tuple[str, str] | None:
    if not tools or reasoning_parser in _SEPARATE_TOOL_MESSAGE_PARSERS:
        return None
    begin = getattr(engine.tokenizer, "tool_call_start", None)
    end = getattr(engine.tokenizer, "tool_call_end", None)
    if not isinstance(begin, str) or not begin or not isinstance(end, str):
        return None
    return begin, end


def _compile_with_structural_tag(
    compiler,
    fmt: dict,
    reasoning_parser: str,
    chat_template_kwargs: dict | None,
    reasoning_mode: str | None = None,
    *,
    tools=None,
):
    """Compile a grammar wrapped in an xgrammar builtin structural tag.

    Uses ``xgrammar.get_builtin_structural_tag`` to obtain the model's
    protocol structure (thinking tags, channel markers, etc.) and patches
    the user's grammar into the output slot.
    """
    from omlx._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    ct_kwargs = chat_template_kwargs or {}
    if reasoning_parser == "qwen4":
        template_kwargs = dict(ct_kwargs)
        _apply_qwen4_moe_reasoning_mode("qwen4_moe", template_kwargs)
        return compile_prefilled_think_grammar(
            compiler,
            fmt,
            thinking=(
                template_kwargs.get("enable_thinking") is not False
                and template_kwargs.get("reasoning_effort") != "off"
            ),
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
        )
    if reasoning_parser == "hy_v4":
        return compile_prefilled_think_grammar(
            compiler,
            fmt,
            thinking=True,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
            open_tag="<think:opensource>",
            close_tag="</think:opensource>",
        )
    if reasoning_parser == "inkling2":
        return compile_answer_grammar(
            compiler,
            fmt,
            ct_kwargs,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
            tools=tools,
        )
    if reasoning_parser == "mistral_large5":
        return compile_mistral5_grammar(
            compiler, fmt, max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT
        )
    if reasoning_parser == "muse_glimmer":
        return compile_muse_glimmer_grammar(
            compiler,
            fmt,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
            tools=tools,
        )
    if reasoning_mode is not None:
        reasoning = reasoning_mode
    elif reasoning_parser == "minimax_m3":
        reasoning = _minimax_m3_reasoning_mode(ct_kwargs)
    else:
        reasoning = ct_kwargs.get("enable_thinking") is not False
    tag = xgr.get_builtin_structural_tag(reasoning_parser, reasoning=reasoning)
    tag_dict = tag.model_dump()
    _allow_reasoning_opener(tag_dict)
    if fmt["type"] == "json_schema":
        fmt = {
            **fmt,
            "json_schema": fmt["json_schema"] or JSON_CONTAINER_SCHEMA,
            "max_whitespace_cnt": _JSON_SCHEMA_MAX_WHITESPACE_CNT,
        }
    if reasoning_parser == "harmony":
        _end_harmony_final_on_stop(tag_dict)
    # Compiling the tag without the user grammar would leave the answer
    # unconstrained, so fail and let the caller report it.
    if not _patch_output_format(tag_dict, fmt):
        raise ValueError(
            f"reasoning_parser={reasoning_parser!r} has no output slot for "
            "the requested format"
        )
    from .api.grammar import mark_grammar_thinking_phase

    return mark_grammar_thinking_phase(
        compiler.compile_structural_tag(tag_dict),
        enabled=reasoning not in (False, "disabled"),
        optional=reasoning == "auto",
    )


_JSON_SCHEMA_MAX_WHITESPACE_CNT = 32


def _compile_bare_grammar(compiler, fmt: dict):
    if fmt["type"] == "or":
        return compiler.compile_structural_tag(
            {"type": "structural_tag", "format": fmt}
        )
    if fmt["type"] == "json_schema":
        import json as _json

        schema = fmt["json_schema"]
        if not schema:
            return compiler.compile_builtin_json_grammar()
        schema_str = _json.dumps(schema) if isinstance(schema, dict) else schema
        # An unlimited whitespace run can trap a grammar-constrained decoder
        # after an early string termination: whitespace remains valid while
        # every useful token is masked.  Keep the bound local to the compiler
        # call so ordinary JSON and user-supplied EBNF/regex grammars retain
        # their existing behavior.
        return compiler.compile_json_schema(
            schema_str,
            max_whitespace_cnt=_JSON_SCHEMA_MAX_WHITESPACE_CNT,
        )
    elif fmt["type"] == "grammar":
        return compiler.compile_grammar(fmt["grammar"])
    elif fmt["type"] == "regex":
        return compiler.compile_regex(fmt["pattern"])
    return None


def _response_format_requests_strict(response_format) -> bool:
    """True when an OpenAI ``response_format`` demands strict json_schema output.

    A ``json_schema`` response_format with ``strict: true`` signals that the
    caller expects schema-conformant output, not best-effort.  When
    grammar-constrained decoding is unavailable the request still falls back to
    prompt injection, but the downgrade is logged at a level that names the
    unhonored ``strict`` intent so it is not silent (issue #1241).
    """
    if response_format is None:
        return False
    rf = response_format
    rf_type = rf.get("type") if isinstance(rf, dict) else getattr(rf, "type", None)
    if rf_type != "json_schema":
        return False
    js = (
        rf.get("json_schema")
        if isinstance(rf, dict)
        else getattr(rf, "json_schema", None)
    )
    if js is None:
        return False
    strict = js.get("strict") if isinstance(js, dict) else getattr(js, "strict", None)
    return bool(strict)


def _response_format_requests_grammar(response_format) -> bool:
    """True when an OpenAI ``response_format`` maps to grammar-constrained JSON.

    Delegates to :func:`_build_format_element` so the unenforced-degrade signal
    stays in sync with what actually gets compiled: a format earns the
    Warning header / prompt-injection fallback only when a grammar element would
    have been built for it.  That is non-``None`` exactly for ``json_object``
    and a ``json_schema`` carrying a schema; a plain ``{"type": "text"}`` (or a
    json_schema with no schema) maps to nothing and must not warn.  Sharing the
    one source of truth keeps the header consistent with the server-side warn
    log and avoids claiming "grammar-constrained decoding unavailable" for a
    request that never described an enforceable grammar (#1241 review).
    """
    if response_format is None:
        return False
    return _build_format_element(response_format=response_format) is not None


def _native_response_format(
    engine, response_format, structured_outputs=None
) -> dict | None:
    """Return ``response_format`` as an OpenAI wire dict for engines that enforce it.

    Engines with ``supports_native_response_format`` (Splash) validate
    structured output in their own process, so oMLX forwards the format
    instead of compiling a grammar or injecting a JSON instruction.
    Returns None for every other engine, when there is no format, or when
    ``structured_outputs`` asks for oMLX's own grammar path.
    """
    if response_format is None or structured_outputs is not None:
        return None
    if not getattr(engine, "supports_native_response_format", False):
        return None
    if hasattr(response_format, "model_dump"):
        return response_format.model_dump(by_alias=True, exclude_none=True)
    if isinstance(response_format, dict):
        return dict(response_format)
    return None


def _compile_grammar_for_request(
    engine: BaseEngine,
    structured_outputs=None,
    response_format=None,
    chat_template_kwargs=None,
    reasoning_parser=None,
    tools=None,
    reasoning_mode: str | None = None,
):
    """Compile a grammar from structured_outputs or response_format.

    When ``reasoning_parser`` is set (e.g. ``"qwen"``, ``"harmony"``),
    the user's grammar is wrapped in an xgrammar builtin structural tag
    so that protocol tokens (thinking tags, channel markers) are handled
    automatically.  When not set, the grammar is compiled bare.

    Returns a compiled grammar object or ``None``.  ``structured_outputs``
    raises :class:`HTTPException` when grammar is unavailable or fails to
    compile.  A ``response_format`` degrades to ``None`` so the caller can fall
    back to prompt injection; the downgrade is logged (and named as an
    unhonored strict request when ``strict: true`` was set) rather than being
    silent (#1241).
    """
    fmt = _build_format_element(structured_outputs, response_format)
    if fmt is None:
        # ``grammar_compiler`` builds an xgrammar TokenizerInfo over the
        # full vocab on first access, so plain text must not touch it.
        return None

    compiler = getattr(engine, "grammar_compiler", None)

    if compiler is None:
        if structured_outputs is not None:
            from omlx.utils.install import get_install_method

            method = get_install_method()
            if method == "homebrew":
                detail = (
                    "Structured output requires xgrammar. "
                    "Reinstall with: brew reinstall jundot/omlx/omlx --with-grammar"
                )
            elif method == "dmg":
                # DMG bundles xgrammar with a torch stub; reaching this
                # branch means the bundled load failed (e.g. native binding
                # incompatibility). Surface it instead of pointing users to
                # a different install method.
                detail = (
                    "Structured output is unavailable: xgrammar failed to "
                    "load in this build. Please report this issue."
                )
            else:
                detail = (
                    "Structured output requires xgrammar. "
                    "Install with: pip install 'omlx[grammar]'"
                )
            raise HTTPException(status_code=400, detail=detail)
        if response_format is not None:
            _warn_response_format_not_enforced(response_format)
        return None

    try:
        if fmt["type"] == "json_schema":
            fmt = {**fmt, "json_schema": with_search_patterns(fmt["json_schema"])}
        markers = _grammar_tool_markers(engine, tools, reasoning_parser)
        if markers:
            fmt = with_tool_call_alternative(fmt, *markers)
        if reasoning_parser:
            return _compile_with_structural_tag(
                compiler,
                fmt,
                reasoning_parser,
                chat_template_kwargs,
                reasoning_mode,
                tools=tools,
            )
        return _compile_bare_grammar(compiler, fmt)
    except Exception as e:
        if structured_outputs is not None:
            raise HTTPException(
                status_code=400,
                detail=f"Grammar compilation error: {e}",
            )
        _warn_response_format_not_enforced(response_format, error=e)
    return None


def _warn_response_format_not_enforced(response_format, error=None):
    """Log that a ``response_format`` request fell back to prompt injection.

    Previously a ``response_format`` that could not be grammar-constrained
    (no compiler available, or a compilation error) degraded to best-effort
    prompt injection silently, giving the client no signal that the schema was
    not enforced (#1241).  A ``strict: true`` request gets a message that names
    the unhonored strict intent.
    """
    reason = f" ({error})" if error is not None else ""
    if _response_format_requests_strict(response_format):
        logger.warning(
            "response_format requested strict json_schema output but "
            "grammar-constrained decoding is unavailable; strict enforcement "
            "cannot be honored, falling back to best-effort prompt injection "
            "(output is NOT schema-enforced)%s.",
            reason,
        )
    else:
        logger.warning(
            "response_format requested but grammar-constrained decoding is "
            "unavailable; output will not be schema-enforced (falling back to "
            "prompt injection)%s.",
            reason,
        )


def _response_format_warning_header(response_format) -> str:
    """Build an RFC 7234 ``Warning`` header for an unenforced response_format.

    The server already logs the downgrade (see
    :func:`_warn_response_format_not_enforced`), but that signal is only
    visible to the operator.  This header surfaces the same fact to the API
    caller so a client can tell that ``response_format`` fell back to
    best-effort prompt injection rather than schema-enforced output (#1241).
    Header values must be single-line ASCII, so the text is terse.
    """
    if _response_format_requests_strict(response_format):
        text = (
            "response_format strict json_schema not enforced; "
            "grammar-constrained decoding unavailable, output is "
            "best-effort and NOT schema-enforced"
        )
    else:
        text = (
            "response_format not enforced; grammar-constrained decoding "
            "unavailable, output is best-effort"
        )
    return f'199 omlx "{text}"'


# =============================================================================
# Streaming Helpers
# =============================================================================


async def stream_completion(
    engine: BaseEngine,
    prompt: str,
    request: CompletionRequest,
    model_load_duration: float = 0.0,
    prompt_token_ids: list[int] | None = None,
    resolved_model: str | None = None,
    response_id: str | None = None,
    inference_request_id: str | None = None,
    cache_kwargs: dict[str, bool] | None = None,
    compiled_grammar=None,
    logit_bias: dict[int, float] | None = None,
) -> AsyncIterator[str]:
    """Stream completion response."""
    response_id = response_id or f"cmpl-{uuid.uuid4().hex[:8]}"
    start_time = time.perf_counter()
    first_token_time = None
    last_output = None
    # Parity with the non-streaming path: when the prompt opens a thinking
    # block, the first chunk carries the scheduler's synthetic think opener;
    # strip it once so the stream is a pure continuation of the prompt.
    pending_think_prefix_strip, think_tag = prompt_opens_thinking(
        getattr(engine, "tokenizer", None), prompt, prompt_token_ids=prompt_token_ids
    )

    (
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
        presence_penalty,
        frequency_penalty,
        max_tokens,
        xtc_probability,
        xtc_threshold,
    ) = get_sampling_params(
        request.temperature,
        request.top_p,
        request.model,
        req_top_k=getattr(request, "top_k", None),
        req_repetition_penalty=getattr(request, "repetition_penalty", None),
        req_min_p=getattr(request, "min_p", None),
        req_presence_penalty=getattr(request, "presence_penalty", None),
        req_frequency_penalty=getattr(request, "frequency_penalty", None),
        req_max_tokens=request.max_tokens,
        req_xtc_probability=getattr(request, "xtc_probability", None),
        req_xtc_threshold=getattr(request, "xtc_threshold", None),
    )
    gen_kwargs = {}
    thinking_budget = _resolve_thinking_budget(request, request.model)
    if thinking_budget is not None:
        gen_kwargs["thinking_budget"] = thinking_budget
    if inference_request_id is not None:
        gen_kwargs["_request_id"] = inference_request_id
    progress_request_id = None
    if request.return_progress:
        # The engine keys the prefill tracker by this id.
        progress_request_id = gen_kwargs.setdefault("_request_id", str(uuid.uuid4()))
    # Widen the repetition-penalty look-back window when the client
    # asks for it (mlx-lm default window is 20 tokens).
    repetition_context_size = getattr(
        request, "repetition_context_size", None
    )
    if repetition_context_size is not None:
        gen_kwargs["repetition_context_size"] = repetition_context_size
    gen_kwargs.update(_no_repeat_ngram_kwargs(request))
    gen_kwargs.update(_ignore_eos_kwargs(request))
    if compiled_grammar is not None:
        gen_kwargs["compiled_grammar"] = compiled_grammar
    if logit_bias:
        gen_kwargs["logit_bias"] = logit_bias
    gen_kwargs.update(cache_kwargs or {})
    gen_kwargs.update(
        _profile_kwargs(engine, request.model, resolved_model or request.model)
    )
    outputs = engine.stream_generate(
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        xtc_probability=xtc_probability,
        xtc_threshold=xtc_threshold,
        stop=request.stop,
        seed=request.seed,
        **gen_kwargs,
    )
    if progress_request_id is not None:
        outputs = _with_prompt_progress(outputs, progress_request_id)
    try:
        async for output in outputs:
            if isinstance(output, _PromptProgress):
                data = {
                    "id": response_id,
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [{"index": 0, "text": "", "finish_reason": None}],
                    "prompt_progress": asdict(output),
                }
                yield f"data: {json.dumps(data)}\n\n"
                continue
            if first_token_time is None and output.new_text:
                first_token_time = time.perf_counter()
            last_output = output

            chunk_text = output.new_text
            if pending_think_prefix_strip and chunk_text:
                chunk_text = _strip_synthetic_think_prefix(chunk_text, think_tag)
                pending_think_prefix_strip = False

            data = {
                "id": response_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "text": chunk_text,
                        "finish_reason": (
                            output.finish_reason if output.finished else None
                        ),
                    }
                ],
            }
            yield f"data: {json.dumps(data)}\n\n"
    except Exception as e:
        error_data = _streaming_error_payload(e, "completion streaming")
        yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # Record metrics
    if last_output and last_output.finished:
        end_time = time.perf_counter()
        total_duration = end_time - start_time
        ttft = (first_token_time - start_time) if first_token_time else total_duration
        is_diffusion = getattr(engine, "is_diffusion_model", False)
        if is_diffusion:
            gen_duration = total_duration
        else:
            gen_duration = end_time - (first_token_time or start_time)
        metric_prefill_duration, metric_gen_duration = _resolve_metric_durations(
            last_output,
            is_diffusion=is_diffusion,
            prefill_duration=ttft,
            generation_duration=gen_duration,
        )
        serving_model = (
            resolved_model or resolve_model_id(request.model) or request.model
        )
        get_server_metrics().record_request_complete(
            prompt_tokens=last_output.prompt_tokens,
            completion_tokens=last_output.completion_tokens,
            cached_tokens=last_output.cached_tokens,
            prefill_duration=metric_prefill_duration,
            generation_duration=metric_gen_duration,
            model_id=serving_model,
            request_duration=total_duration,
        )
        speed_duration = total_duration if is_diffusion else gen_duration
        tokens_per_sec = (
            last_output.completion_tokens / speed_duration if speed_duration > 0 else 0
        )
        speed_text = _format_generation_speed_for_log(
            last_output,
            tokens_per_sec,
            is_diffusion=is_diffusion,
        )
        logger.info(
            f"Completion: model={serving_model}, "
            f"{last_output.completion_tokens} tokens in "
            f"{total_duration:.2f}s ({speed_text}), "
            f"prompt: {last_output.prompt_tokens}"
        )

        # Emit usage chunk if requested
        if request.stream_options and request.stream_options.include_usage:
            total_time = end_time - start_time
            pt = last_output.prompt_tokens
            ct = last_output.completion_tokens
            usage_data = {
                "id": response_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [],
                "usage": Usage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=pt + ct,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=last_output.cached_tokens,
                    ),
                    model_load_duration=(
                        round(model_load_duration, 2)
                        if model_load_duration > 1.0
                        else None
                    ),
                    total_time=round(total_time, 2),
                    **_usage_timing_fields(
                        pt,
                        ct,
                        ttft=ttft,
                        prefill_duration=metric_prefill_duration,
                        generation_duration=metric_gen_duration,
                        cached_tokens=last_output.cached_tokens,
                    ),
                ).model_dump(exclude_none=True),
            }
            yield f"data: {json.dumps(usage_data)}\n\n"

    yield "data: [DONE]\n\n"


def _copy_chat_template_messages(messages: list) -> list:
    return [
        dict(message) if isinstance(message, dict) else message for message in messages
    ]


def _render_chat_prompt_for_thinking_detection(
    engine: BaseEngine,
    messages: list,
    kwargs: dict,
) -> tuple[str, list[int] | None]:
    prepared = kwargs.get("_prepared_prompt")
    if prepared is not None:
        return prepared[0], prepared[1]
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return "", None

    template_messages = _copy_chat_template_messages(messages)
    tools = kwargs.get("tools")
    chat_template_kwargs = kwargs.get("chat_template_kwargs")
    is_partial = kwargs.get("is_partial")
    engine_renderer = getattr(engine, "_apply_chat_template", None)

    if is_partial is not None:
        for message in template_messages:
            if isinstance(message, dict):
                message.pop("partial", None)

    if callable(engine_renderer):
        prompt = engine_renderer(
            template_messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
        )
    else:
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": not bool(is_partial),
        }
        if is_partial:
            template_kwargs["continue_final_message"] = True
        if tools:
            template_kwargs["tools"] = tools
        if chat_template_kwargs:
            template_kwargs.update(chat_template_kwargs)

        try:
            prompt = tokenizer.apply_chat_template(template_messages, **template_kwargs)
        except TypeError:
            if chat_template_kwargs:
                for key in chat_template_kwargs:
                    template_kwargs.pop(key, None)
            template_kwargs.pop("tools", None)
            template_kwargs.pop("enable_thinking", None)
            prompt = tokenizer.apply_chat_template(template_messages, **template_kwargs)

    if isinstance(prompt, str):
        return prompt, None
    if isinstance(prompt, list):
        try:
            return "", [int(token_id) for token_id in prompt]
        except (TypeError, ValueError):
            return str(prompt), None
    return str(prompt), None


def _leading_thinking_only(engine: BaseEngine) -> bool:
    return leading_thinking_only(getattr(engine, "tokenizer", None))


def _chat_prompt_opens_thinking(
    engine: BaseEngine,
    messages: list,
    kwargs: dict,
) -> bool:
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return False
    try:
        prompt, prompt_token_ids = _render_chat_prompt_for_thinking_detection(
            engine, messages, kwargs
        )
        opened, _ = prompt_opens_thinking(
            tokenizer, prompt, prompt_token_ids=prompt_token_ids
        )
    except Exception as exc:
        logger.debug("Could not detect chat prompt thinking state: %s", exc)
        return False
    return opened


class _ToolCallGenerationError(HTTPException):
    """Keep generation failure codes through JSON keepalive responses."""

    def __init__(self, error: dict):
        super().__init__(status_code=500, detail=error["message"])
        self.code = error["code"]


def _tool_call_failure(
    extraction: ToolCallExtraction | None = None,
    *,
    withheld_payload: bool = False,
    finish_reason: str | None = None,
) -> dict | None:
    failed = () if extraction is None else extraction.parse_errors
    if finish_reason == "length":
        # The length finish reports a call cut by the token limit.
        failed = tuple(error for error in failed if error != "incomplete")
    has_calls = bool(extraction and extraction.tool_calls)
    if "incomplete" in failed or (withheld_payload and not has_calls):
        code = "incomplete_tool_call"
    elif failed:
        code = "invalid_tool_call"
    else:
        return None
    message = (
        "Model output contains an unrecoverable tool call. "
        "Previously delivered tool calls must not be executed again on retry."
    )
    logger.warning(
        "Tool call generation failed: code=%s, failed_calls=%d",
        code,
        len(failed) or 1,
    )
    return _openai_error_body(message, 500, code=code)


def _take_recoverable_withheld_text(
    tool_filter: ToolCallStreamFilter | None,
    thinking_filter: ToolCallStreamFilter | None,
    tool_calls: object,
    parse_errors: tuple,
    streamed_tool_calls: list | None = None,
    finish_reason: str | None = None,
) -> tuple[str, str, bool]:
    """Drain withheld envelope text and return (thinking, content, payload).

    A marker quoted in prose fails parsing as "incomplete" like a truncated
    call. Recover the text only when no call was produced, every error is
    "incomplete", and no withheld opener in either channel starts a payload.
    A content payload is never recovered, even when parse_errors is empty
    (parsers other than qwen3_coder do not populate parse_errors).
    ``payload`` reports only the content channel: reasoning may quote an
    opener without making a call. A length cut keeps its own finish reason.
    """
    content_payload = bool(tool_filter and tool_filter.recovery_candidate_is_payload())
    is_payload = content_payload or bool(
        thinking_filter and thinking_filter.recovery_candidate_is_payload()
    )
    stopped_in_call = content_payload and finish_reason != "length"
    thinking = thinking_filter.take_recovery_candidate() if thinking_filter else ""
    content = tool_filter.take_recovery_candidate() if tool_filter else ""
    if (
        tool_calls
        or streamed_tool_calls
        or stopped_in_call
        or any(error != "incomplete" for error in parse_errors)
        or (parse_errors and is_payload)
    ):
        return "", "", stopped_in_call
    return thinking, content, False


def _finalize_withheld_recovery(
    tool_filter: ToolCallStreamFilter | None,
    thinking_filter: ToolCallStreamFilter | None,
    tool_calls: object,
    parse_errors: tuple,
    tool_failure: dict | None,
    streamed_tool_calls: list | None = None,
    *,
    finish_reason: str | None,
) -> tuple[str, str, dict | None]:
    """Recover quoted-marker prose, or fail a withheld truncated payload.

    Do not clear an existing tool_failure when recovery is skipped because
    the withheld tail is a payload. Surface incomplete_tool_call when content
    withheld a payload and no structured tool_calls were produced, even if
    parse_errors is empty.
    """
    recovered_thinking, recovered_content, withheld_payload = (
        _take_recoverable_withheld_text(
            tool_filter,
            thinking_filter,
            tool_calls,
            parse_errors,
            streamed_tool_calls,
            finish_reason,
        )
    )
    if recovered_thinking or recovered_content:
        # The marker was quoted in prose, so this is not a failed tool call.
        return recovered_thinking, recovered_content, None
    if not tool_failure and withheld_payload and not tool_calls:
        tool_failure = _tool_call_failure(withheld_payload=True)
    return recovered_thinking, recovered_content, tool_failure


def _nonstream_recovery_text(
    extraction: ToolCallExtraction,
    raw_text: str,
    output: GenerationOutput,
    tokenizer: object,
    tools: object,
    *,
    start_in_thinking: bool,
) -> tuple[str | None, bool]:
    """Return (recovered answer, withheld_payload).

    Recover the raw answer only when the withheld tail is a marker quoted
    in prose. A truncated call payload is never recovered as content, even
    when parse_errors is empty (non-qwen3_coder).
    """
    # Streams filter tool markup only when tools are declared.
    if extraction.tool_calls or not tools:
        return None, False
    failed = extraction.parse_errors
    if any(error != "incomplete" for error in failed):
        return None, False
    # Judge the text the stream filter would see, before special tokens are
    # cleaned out of it.
    _, generated = extract_thinking(
        output.text or "",
        truncated=output.finish_reason == "length",
        start_in_thinking=start_in_thinking,
        leading_only=leading_thinking_only(tokenizer),
    )
    probe = ToolCallStreamFilter(tokenizer, tools=tools)
    probe.feed(generated)
    probe.finish()
    withheld_payload = probe.recovery_candidate_is_payload()
    recovered = probe.take_recovery_candidate()
    if withheld_payload:
        # A length cut keeps its own finish reason.
        return None, output.finish_reason != "length"
    if recovered:
        return raw_text, False
    return None, False


def _registered_tool_names(tools: object) -> set[str]:
    """Return nonempty function names explicitly registered by the request."""

    names: set[str] = set()
    for tool in tools or []:
        function = (
            tool.get("function")
            if isinstance(tool, dict)
            else getattr(tool, "function", None)
        )
        name = (
            function.get("name")
            if isinstance(function, dict)
            else getattr(function, "name", None)
        )
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _tool_call_semantic_key(tool_call: object) -> tuple[str, str] | None:
    """Canonical name/JSON-object identity, or ``None`` when malformed.

    Unknown names remain callable output for client-side error feedback.
    This is syntactic validation, not full JSON Schema argument validation.
    """

    function = getattr(tool_call, "function", None)
    name = getattr(function, "name", None)
    arguments = getattr(function, "arguments", None)
    if not isinstance(name, str) or not name or not isinstance(arguments, str):
        return None
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    canonical = json.dumps(
        parsed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return name, canonical


def _chat_can_stream_qwen_tool_envelopes(engine: BaseEngine) -> bool:
    """Narrow Chat-only early-tool gate.

    The engine capability is authoritative and defaults false. The tokenizer
    must independently expose mlx-lm's qwen3_coder parser; all other APIs and
    parser families remain terminal-buffered.
    """

    if getattr(engine, "supports_early_tool_call_streaming", False) is not True:
        return False
    tokenizer = getattr(engine, "tokenizer", None)
    parser = getattr(tokenizer, "tool_parser", None)
    try:
        from mlx_lm.tool_parsers.qwen3_coder import (
            parse_tool_call as expected_parser,
        )
    except ImportError:
        return False
    return bool(
        parser is expected_parser
        and getattr(parser, "__name__", None) == "parse_tool_call"
        and getattr(parser, "__module__", None)
        == "mlx_lm.tool_parsers.qwen3_coder"
    )


def _merge_streamed_tool_call_prefix(streamed: list, terminal: list | None) -> list:
    """Keep validated early calls as an occurrence-aware semantic prefix."""

    remaining = list(terminal or [])
    merged = list(streamed)
    for early in streamed:
        key = _tool_call_semantic_key(early)
        if key is None:
            continue
        for index, candidate in enumerate(remaining):
            if _tool_call_semantic_key(candidate) == key:
                remaining.pop(index)
                break
    merged.extend(remaining)
    return merged


async def stream_chat_completion(
    engine: BaseEngine,
    messages: list,
    request: ChatCompletionRequest,
    model_load_duration: float = 0.0,
    resolved_model: Optional[str] = None,
    response_id: Optional[str] = None,
    **kwargs,
) -> AsyncIterator[str]:
    """Stream chat completion response.

    Streams content tokens with reasoning/thinking separation, then at
    completion parses tool calls from accumulated text and emits them
    as structured tool_calls chunks (OpenAI streaming format).
    """
    start_time = time.perf_counter()
    first_token_time = None
    first_visible_time = None
    last_output = None
    accumulated_text = ""
    accumulated_reasoning = ""
    has_tools = bool(kwargs.get("tools"))
    start_in_thinking = False
    try:
        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is not None:
            prompt, prompt_token_ids = _render_chat_prompt_for_thinking_detection(
                engine, messages, kwargs
            )
            start_in_thinking, _ = prompt_opens_thinking(
                tokenizer, prompt, prompt_token_ids=prompt_token_ids
            )
    except Exception as exc:
        logger.debug("Could not detect chat stream thinking state: %s", exc)
    leading_only = _leading_thinking_only(engine)
    thinking_parser = ThinkingParser(
        start_in_thinking=start_in_thinking, leading_only=leading_only
    )

    def mark_visible_delta() -> None:
        nonlocal first_visible_time
        if first_visible_time is None:
            first_visible_time = time.perf_counter()

    # Token logprobs ride on the next emitted delta; the finish chunk takes
    # whatever is left.
    pending_logprobs: list = []

    def take_logprobs() -> Optional[ChoiceLogprobs]:
        if not pending_logprobs:
            return None
        choice_logprobs = _choice_logprobs(pending_logprobs)
        pending_logprobs.clear()
        return choice_logprobs

    # Reuse the id pre-minted by the caller (so the keepalive frame can share
    # it); otherwise mint one for direct/non-streaming callers.
    response_id = response_id or f"chatcmpl-{uuid.uuid4().hex[:8]}"

    # First chunk with role
    first_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(role="assistant"),
            )
        ],
    )
    yield f"data: {first_chunk.model_dump_json(exclude_none=True)}\n\n"

    # Stream content token-by-token. When tools are present, a
    # ToolCallStreamFilter suppresses known tool-call control markup so
    # clients do not see raw envelopes/tags in assistant content deltas.
    tool_filter = None
    thinking_filter = None
    streamed_tool_calls = []
    stream_tool_sequence_safe = True
    stream_completed_qwen_tools = False
    qwen_tool_envelope_streaming_capable = False
    registered_tool_names: set[str] = set()
    stream_content = True
    if has_tools:
        registered_tool_names = _registered_tool_names(kwargs.get("tools"))
        qwen_tool_envelope_streaming_capable = bool(
            registered_tool_names and _chat_can_stream_qwen_tool_envelopes(engine)
        )
        stream_completed_qwen_tools = qwen_tool_envelope_streaming_capable
        _content_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=kwargs.get("tools"),
            capture_ordered_segments=stream_completed_qwen_tools,
        )
        # The thinking channel never contains a separator-prefixed DSML
        # block; holding trailing newlines would flush them as a late
        # reasoning delta after the channel closed.
        _thinking_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=kwargs.get("tools"),
            consume_dsml_separator=False,
        )
        if _content_filter.active:
            tool_filter = _content_filter
            thinking_filter = _thinking_filter
        else:
            stream_content = False
    progress_request_id = None
    if request.return_progress:
        # The engine keys the prefill tracker by this id.
        progress_request_id = kwargs.setdefault("_request_id", str(uuid.uuid4()))
    engine_stream = engine.stream_chat(messages=messages, **kwargs)
    if progress_request_id is not None:
        engine_stream = _with_prompt_progress(engine_stream, progress_request_id)
    try:
        async for output in engine_stream:
            if isinstance(output, _PromptProgress):
                progress_chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                role="assistant", content=""
                            ),
                        )
                    ],
                ).model_dump(exclude_none=True)
                progress_chunk["prompt_progress"] = asdict(output)
                yield f"data: {json.dumps(progress_chunk)}\n\n"
                continue
            if first_token_time is None:
                produced_at = getattr(output, "first_token_at", None)
                if produced_at is None:
                    produced_at = getattr(output, "generated_at", None)
                if produced_at is not None:
                    first_token_time = float(produced_at)
                elif getattr(output, "completion_tokens", 0) > 0 or output.new_text:
                    # Engines without producer timestamps can only expose the
                    # exact API-observation time. Never substitute end-of-turn.
                    first_token_time = time.perf_counter()
            last_output = output
            if request.logprobs and output.logprobs:
                pending_logprobs.extend(output.logprobs)
            if output.tool_calls:
                # A structured producer is authoritative. Correct engines keep
                # the explicit capability false; this guard also prevents a
                # same-output raw envelope from racing its structured result.
                stream_completed_qwen_tools = False
                stream_tool_sequence_safe = False
            if output.new_text:
                accumulated_text += output.new_text

            if stream_content and output.new_text:
                thinking_delta, content_delta = thinking_parser.feed(output.new_text)

                # Emit reasoning_content delta
                if thinking_delta:
                    if thinking_filter:
                        thinking_delta = thinking_filter.feed(thinking_delta)
                        # Thinking-channel calls are terminal fallback only:
                        # content-channel calls take precedence, so they cannot
                        # be streamed safely before the turn finishes.
                        thinking_filter.take_completed_envelopes()
                    chunk = ChatCompletionChunk(
                        id=response_id,
                        model=request.model,
                        choices=[
                            ChatCompletionChunkChoice(
                                delta=ChatCompletionChunkDelta(
                                    reasoning_content=thinking_delta
                                ),
                                finish_reason=None,
                            )
                        ],
                    )
                    if thinking_delta:
                        accumulated_reasoning += thinking_delta
                        chunk.choices[0].logprobs = take_logprobs()
                        event = (
                            f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                        )
                        mark_visible_delta()
                        yield event

                # Emit content delta — filter out tool-call markup when
                # tools are present so clients see clean streamed text.
                if content_delta:
                    ordered_segments: list[ToolCallStreamSegment] = []
                    if tool_filter:
                        content_delta = tool_filter.feed(content_delta)
                        if stream_completed_qwen_tools:
                            ordered_segments = tool_filter.take_ordered_segments()
                            # The legacy completed queue shares the same string
                            # objects; drain it so ordered capture adds no
                            # retained duplicate state.
                            tool_filter.take_completed_envelopes()
                            if tool_filter.completed_envelope_overflowed:
                                logger.warning(
                                    "Early qwen tool streaming disabled for this "
                                    "Chat turn: completed-envelope queue exceeded "
                                    "its count or byte bound"
                                )
                                stream_completed_qwen_tools = False
                                stream_tool_sequence_safe = False
                                ordered_segments = [
                                    segment
                                    for segment in ordered_segments
                                    if segment.kind == "content"
                                ]
                        else:
                            tool_filter.take_ordered_segments()
                            tool_filter.take_completed_envelopes()
                    if not ordered_segments and content_delta:
                        ordered_segments = [
                            ToolCallStreamSegment("content", content_delta)
                        ]

                    for segment in ordered_segments:
                        if segment.kind == "content":
                            chunk = ChatCompletionChunk(
                                id=response_id,
                                model=request.model,
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=ChatCompletionChunkDelta(
                                            content=segment.text
                                        ),
                                        logprobs=take_logprobs(),
                                        finish_reason=None,
                                    )
                                ],
                            )
                            event = (
                                f"data: {chunk.model_dump_json(exclude_none=True)}"
                                "\n\n"
                            )
                            mark_visible_delta()
                            yield event
                            continue

                        if segment.kind != "envelope":
                            stream_tool_sequence_safe = False
                            continue
                        _, completed_calls, _ = parse_qwen_tool_calls(
                            segment.text,
                            engine.tokenizer,
                            kwargs.get("tools"),
                            finish_reason="stop",
                        )
                        completed_calls = completed_calls or []
                        completed_keys = [
                            _tool_call_semantic_key(tc) for tc in completed_calls
                        ]
                        if (
                            not completed_calls
                            or any(key is None for key in completed_keys)
                        ):
                            stream_tool_sequence_safe = False
                            continue
                        if not stream_tool_sequence_safe:
                            continue
                        end = segment.start + len(segment.text)
                        raw_start = thinking_parser.input_offset(segment.start)
                        raw_end = thinking_parser.input_offset(end - 1) + 1
                        raw = accumulated_text[raw_start:raw_end]
                        if raw != segment.text and raw != mask_call_think_tags(
                            raw,
                            engine.tokenizer,
                            kwargs.get("tools"),
                            thinking_removed=(
                                accumulated_text.find("<think>", 0, raw_start) >= 0
                            ),
                        ):
                            stream_tool_sequence_safe = False
                            continue
                        for tc in completed_calls:
                            index = len(streamed_tool_calls)
                            streamed_tool_calls.append(tc)
                            tc_chunk = ChatCompletionChunk(
                                id=response_id,
                                model=request.model,
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=ChatCompletionChunkDelta(
                                            tool_calls=[
                                                {
                                                    "index": index,
                                                    "id": tc.id,
                                                    "type": "function",
                                                    "function": {
                                                        "name": tc.function.name,
                                                        "arguments": (
                                                            tc.function.arguments
                                                        ),
                                                    },
                                                }
                                            ]
                                        ),
                                        finish_reason=None,
                                    )
                                ],
                            )
                            event = (
                                f"data: {tc_chunk.model_dump_json(exclude_none=True)}"
                                "\n\n"
                            )
                            mark_visible_delta()
                            yield event
    except Exception as e:
        error_data = _streaming_error_payload(e, "chat streaming")
        yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"
        return

    finally:
        await _aclose_async_iterator(engine_stream)

    # Flush remaining buffered content from thinking/tool-call parsers
    if stream_content:
        thinking_delta, content_delta = thinking_parser.finish(
            truncated=last_output is not None and last_output.finish_reason == "length",
            has_tool_calls=bool(last_output and last_output.tool_calls)
            or (thinking_filter is not None and thinking_filter.call_markup_seen),
        )
        if thinking_delta:
            if thinking_filter:
                thinking_delta = thinking_filter.feed(thinking_delta)
            if thinking_delta:
                accumulated_reasoning += thinking_delta
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                reasoning_content=thinking_delta
                            ),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event
        if thinking_filter:
            remaining_thinking = thinking_filter.finish()
            if remaining_thinking:
                accumulated_reasoning += remaining_thinking
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                reasoning_content=remaining_thinking
                            ),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event
        if content_delta:
            if tool_filter:
                content_delta = tool_filter.feed(content_delta)
            if content_delta:
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(content=content_delta),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event

        if tool_filter:
            remaining = tool_filter.finish()
            if remaining:
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(content=remaining),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event

    # Parse tool calls from accumulated text
    tool_calls = None
    tool_failure = None
    parse_errors: tuple = ()
    cleaned_text = accumulated_text
    terminal_tool_calls_authoritative = bool(last_output and last_output.tool_calls)
    if last_output and last_output.tool_calls:
        # Protocol parser already extracted structured tool calls.
        tool_calls = _convert_parser_tool_calls(last_output.tool_calls)
        cleaned_text = ""
    elif has_tools:
        # Separate thinking from content, then parse tool calls from content
        # (falls back to thinking content for small models)
        thinking_content, regular_content = extract_thinking_outside_calls(
            accumulated_text,
            engine.tokenizer,
            kwargs.get("tools"),
            leading_only=leading_only,
            truncated=last_output is not None and last_output.finish_reason == "length",
        )
        extraction = extract_tool_calls_with_thinking(
            thinking_content,
            regular_content,
            tokenizer=engine.tokenizer,
            tools=kwargs.get("tools"),
            finish_reason=last_output.finish_reason if last_output else "stop",
        )
        cleaned_text = extraction.cleaned_text
        tool_calls = extraction.tool_calls
        parse_errors = extraction.parse_errors
        tool_failure = _tool_call_failure(
            extraction,
            finish_reason=last_output.finish_reason if last_output else "stop",
        )
        cleaned_thinking = extraction.cleaned_thinking
        # Process response_format if specified
        if request.response_format and not tool_calls:
            cleaned_text, _, is_valid, error = parse_json_output(
                cleaned_text, request.response_format
            )
            if not is_valid:
                logger.warning(f"JSON validation failed: {error}")

        # Buffered mode: emit thinking and cleaned content now
        if not stream_content:
            if cleaned_thinking:
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(
                                reasoning_content=cleaned_thinking
                            ),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event
            if cleaned_text:
                chunk = ChatCompletionChunk(
                    id=response_id,
                    model=request.model,
                    choices=[
                        ChatCompletionChunkChoice(
                            delta=ChatCompletionChunkDelta(content=cleaned_text),
                            finish_reason=None,
                        )
                    ],
                )
                event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                mark_visible_delta()
                yield event

    # Surface an unterminated paired envelope only when final parsing could not
    # recover a structured tool call. The candidate begins at the opening marker,
    # so prose already streamed before it is never duplicated.
    recovered_thinking, recovered_content, tool_failure = _finalize_withheld_recovery(
        tool_filter,
        thinking_filter,
        tool_calls,
        parse_errors,
        tool_failure,
        streamed_tool_calls,
        finish_reason=last_output.finish_reason if last_output else "stop",
    )
    if not tool_calls and not tool_failure:
        if recovered_thinking:
            accumulated_reasoning += recovered_thinking
            chunk = ChatCompletionChunk(
                id=response_id,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(
                            reasoning_content=recovered_thinking
                        ),
                        finish_reason=None,
                    )
                ],
            )
            event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
            mark_visible_delta()
            yield event
        if recovered_content:
            chunk = ChatCompletionChunk(
                id=response_id,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(content=recovered_content),
                        finish_reason=None,
                    )
                ],
            )
            event = f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
            mark_visible_delta()
            yield event

    # A qwen3_coder raw-envelope stream has no engine-side structured parser,
    # so preserve each already-emitted validated occurrence even if malformed
    # later markup makes terminal extraction partial. Structured engine output
    # is authoritative and, by capability contract, can never race this path.
    if streamed_tool_calls and not terminal_tool_calls_authoritative:
        tool_calls = _merge_streamed_tool_call_prefix(
            streamed_tool_calls,
            tool_calls,
        )

    # Reconcile by canonical JSON semantics plus occurrence—not raw argument
    # formatting or list position. Repeated identical calls remain distinct.
    streamed_by_fingerprint: dict[tuple[str, str], list] = {}
    reconcilable_streamed = (
        [] if terminal_tool_calls_authoritative else streamed_tool_calls
    )
    for streamed in reconcilable_streamed:
        fingerprint = _tool_call_semantic_key(streamed)
        if fingerprint is not None:
            streamed_by_fingerprint.setdefault(fingerprint, []).append(streamed)
    streamed_tool_call_ids: set[str] = set()
    for final in tool_calls or []:
        fingerprint = _tool_call_semantic_key(final)
        if fingerprint is None:
            continue
        candidates = streamed_by_fingerprint.get(fingerprint) or []
        if candidates:
            streamed = candidates.pop(0)
            final.id = streamed.id
            streamed_tool_call_ids.add(streamed.id)

    # Reverse Gemma 4 parameter renaming for streaming path
    if tool_calls and "gemma" in (resolved_model or request.model or "").lower():
        for tc in tool_calls:
            if tc.function and tc.function.arguments:
                try:
                    args = json.loads(tc.function.arguments)
                    args = restore_gemma4_param_names(args)
                    tc.function.arguments = json.dumps(args, ensure_ascii=False)
                except (json.JSONDecodeError, AttributeError):
                    pass

    # Emit tool call chunks if found
    if tool_calls:
        for i, tc in enumerate(tool_calls):
            if tc.id in streamed_tool_call_ids:
                continue
            tc_chunk = ChatCompletionChunk(
                id=response_id,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        delta=ChatCompletionChunkDelta(
                            tool_calls=[
                                {
                                    "index": i,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                            ],
                        ),
                    )
                ],
            )
            event = f"data: {tc_chunk.model_dump_json(exclude_none=True)}\n\n"
            mark_visible_delta()
            yield event

    if tool_failure:
        yield f"data: {json.dumps(tool_failure)}\n\n"
        yield "data: [DONE]\n\n"
        return

    # Final chunk with finish_reason
    output_finish = last_output.finish_reason if last_output else "stop"
    # A length stop can cut a later call, so it wins over tool_calls.
    finish_reason = (
        "tool_calls" if tool_calls and output_finish != "length" else output_finish
    )
    final_chunk = ChatCompletionChunk(
        id=response_id,
        model=request.model,
        choices=[
            ChatCompletionChunkChoice(
                delta=ChatCompletionChunkDelta(),
                logprobs=take_logprobs(),
                finish_reason=finish_reason,
            )
        ],
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"

    # Record metrics and emit usage chunk
    if last_output and last_output.finished:
        end_time = time.perf_counter()
        total_duration = end_time - start_time
        model_ttft = (
            max(0.0, first_token_time - start_time)
            if first_token_time is not None
            else None
        )
        visible_ttft = (
            max(0.0, first_visible_time - start_time)
            if first_visible_time is not None
            else None
        )
        is_diffusion = getattr(engine, "is_diffusion_model", False)
        if is_diffusion:
            gen_duration = total_duration
        else:
            gen_duration = max(
                0.0,
                end_time
                - (
                    first_token_time
                    if first_token_time is not None
                    else start_time
                ),
            )
        metric_prefill_duration, metric_gen_duration = _resolve_metric_durations(
            last_output,
            is_diffusion=is_diffusion,
            prefill_duration=(
                model_ttft if model_ttft is not None else total_duration
            ),
            generation_duration=gen_duration,
        )
        get_server_metrics().record_request_complete(
            prompt_tokens=last_output.prompt_tokens,
            completion_tokens=last_output.completion_tokens,
            cached_tokens=last_output.cached_tokens,
            prefill_duration=metric_prefill_duration,
            generation_duration=metric_gen_duration,
            model_id=resolved_model or request.model,
            request_duration=total_duration,
        )
        speed_duration = total_duration if is_diffusion else gen_duration
        tokens_per_sec = (
            last_output.completion_tokens / speed_duration if speed_duration > 0 else 0
        )
        speed_text = _format_generation_speed_for_log(
            last_output,
            tokens_per_sec,
            is_diffusion=is_diffusion,
        )
        model_ttft_text = (
            f"{model_ttft:.2f}s" if model_ttft is not None else "unavailable"
        )
        visible_ttft_text = (
            f"{visible_ttft:.2f}s" if visible_ttft is not None else "unavailable"
        )
        logger.info(
            f"Chat completion: model={resolved_model or request.model}, "
            f"{last_output.completion_tokens} tokens in "
            f"{total_duration:.2f}s ({speed_text}), "
            f"prompt: {last_output.prompt_tokens}, finish_reason={finish_reason}, "
            f"max_tokens={kwargs.get('max_tokens')}, "
            f"request_max_tokens={request.max_tokens}, "
            f"stream_model_ttft={model_ttft_text}, "
            f"stream_visible_ttft={visible_ttft_text}"
        )

        # Emit usage chunk if requested
        if request.stream_options and request.stream_options.include_usage:
            total_time = end_time - start_time
            pt = last_output.prompt_tokens
            ct = last_output.completion_tokens
            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, accumulated_reasoning, ct
            )
            usage_chunk = ChatCompletionChunk(
                id=response_id,
                model=request.model,
                choices=[],
                usage=Usage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=pt + ct,
                    prompt_tokens_details=PromptTokensDetails(
                        cached_tokens=last_output.cached_tokens,
                    ),
                    completion_tokens_details=CompletionTokensDetails(
                        reasoning_tokens=reasoning_token_count,
                    ),
                    model_load_duration=(
                        round(model_load_duration, 2)
                        if model_load_duration > 1.0
                        else None
                    ),
                    time_to_first_visible_token=(
                        round(visible_ttft, 2)
                        if visible_ttft is not None
                        else None
                    ),
                    total_time=round(total_time, 2),
                    **_usage_timing_fields(
                        pt,
                        ct,
                        ttft=model_ttft,
                        prefill_duration=metric_prefill_duration,
                        generation_duration=metric_gen_duration,
                        cached_tokens=last_output.cached_tokens,
                    ),
                ),
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"

    yield "data: [DONE]\n\n"


# =============================================================================
# Anthropic Messages API
# =============================================================================


async def stream_anthropic_messages(
    engine: BaseEngine,
    messages: list,
    request: AnthropicMessagesRequest,
    resolved_model: Optional[str] = None,
    **kwargs,
) -> AsyncIterator[str]:
    """
    Stream Anthropic Messages API response.

    For Harmony models (gpt-oss), separates analysis and final channels:
    - index=0: analysis channel (<think>...</think>) - displayed as thinking
    - index=1: final channel (response text) - displayed as message

    For other models:
    - index=0: all text

    Emits events in Anthropic SSE format:
    1. message_start - Initial message
    2. content_block_start - Start block(s)
    3. content_block_delta - Text chunks
    4. content_block_stop - End block(s)
    5. (tool blocks if present)
    6. message_delta - Final stop_reason and usage
    7. message_stop - End marker
    """
    start_time = time.perf_counter()
    first_token_time = None

    message_id = f"msg_{uuid.uuid4().hex[:24]}"
    accumulated_text = ""

    # Track content blocks with thinking separation. Some templates open the
    # thinking block in the prompt itself, so the generated text starts with
    # reasoning body and only later emits </think>.
    start_in_thinking = False
    try:
        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is not None:
            prompt, prompt_token_ids = _render_chat_prompt_for_thinking_detection(
                engine, messages, kwargs
            )
            start_in_thinking, _ = prompt_opens_thinking(
                tokenizer, prompt, prompt_token_ids=prompt_token_ids
            )
    except Exception as exc:
        logger.debug("Could not detect Anthropic stream thinking state: %s", exc)
    leading_only = _leading_thinking_only(engine)
    thinking_parser = ThinkingParser(
        start_in_thinking=start_in_thinking, leading_only=leading_only
    )
    thinking_block_started = False
    text_block_started = False
    block_index = 0
    last_output = None  # Track last output for tool_calls and token counts

    # Filter tool-call markup from streamed content when tools are present.
    has_tools = bool(kwargs.get("tools"))
    tool_filter = None
    thinking_filter = None
    if has_tools:
        _content_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=kwargs.get("tools"),
        )
        # The thinking channel never contains a separator-prefixed DSML
        # block; holding trailing newlines would flush them as a late
        # reasoning delta after the channel closed.
        _thinking_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=kwargs.get("tools"),
            consume_dsml_separator=False,
        )
        if _content_filter.active:
            tool_filter = _content_filter
            thinking_filter = _thinking_filter

    # Does the client opt into Anthropic's cache_control accounting?
    # When yes, message_start.input_tokens reports the post-partition value
    # (0 here, since we approximate the whole prompt as belonging to the
    # cache_control region — the final message_delta refines with the real
    # cache hit count). When no, input_tokens carries the full prompt count.
    uses_cache_control = request_has_cache_control(request)

    # Calculate input tokens before streaming starts
    # This is needed for message_start event
    estimated_input_tokens = 0
    try:
        prepared = kwargs.get("_prepared_prompt")
        if prepared is not None:
            estimated_input_tokens = len(prepared[1])
        elif hasattr(engine, "tokenizer") and engine.tokenizer is not None:
            # Build the prompt using chat template
            template_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if tools := kwargs.get("tools") or kwargs.get("uncallable_tools"):
                template_kwargs["tools"] = tools
            if kwargs.get("chat_template_kwargs"):
                template_kwargs.update(kwargs["chat_template_kwargs"])
            prompt = engine.tokenizer.apply_chat_template(messages, **template_kwargs)
            # Tokenize to count
            tokens = engine.tokenizer.encode(prompt)
            estimated_input_tokens = len(tokens)
    except Exception as e:
        logger.debug(f"Could not estimate input tokens: {e}")

    # 1. Send message_start with estimated input tokens
    yield create_message_start_event(
        message_id=message_id,
        model=request.model,
        input_tokens=(0 if uses_cache_control else estimated_input_tokens),
    )

    # 3. Stream content with thinking/content separation
    engine_stream = engine.stream_chat(messages=messages, **kwargs)
    try:
        async for output in engine_stream:
            last_output = output  # Keep reference for tool_calls and token counts

            if first_token_time is None and output.new_text:
                first_token_time = time.perf_counter()

            if output.new_text:
                accumulated_text += output.new_text
                thinking_delta, content_delta = thinking_parser.feed(output.new_text)

                # Emit thinking content as thinking block
                if thinking_delta:
                    if thinking_filter:
                        thinking_delta = thinking_filter.feed(thinking_delta)
                    if thinking_delta:
                        # Close any open text block before starting a new
                        # thinking block at a fresh index. Anthropic SDKs
                        # reject mixed-type content_block events at the same
                        # index — this transition handles a model that emits
                        # a second thinking section after some text.
                        if text_block_started:
                            yield create_content_block_stop_event(index=block_index)
                            block_index += 1
                            text_block_started = False
                        if not thinking_block_started:
                            yield create_content_block_start_event(
                                index=block_index, block_type="thinking"
                            )
                            thinking_block_started = True
                        yield create_thinking_delta_event(
                            index=block_index, thinking=thinking_delta
                        )

                # Emit regular content as text block — filter tool-call
                # markup when a known start marker is available.
                if content_delta:
                    if tool_filter:
                        content_delta = tool_filter.feed(content_delta)
                    if content_delta:
                        # When tools are requested AND we haven't yet opened
                        # a text block, drop pure-whitespace deltas. Most
                        # models emit a leading newline around <tool_call>
                        # envelopes that tool_filter passes through (their
                        # whitespace isn't part of the envelope markers;
                        # DeepSeek V4's separator is, and the filter
                        # consumes it itself). Without this guard, the `\n`
                        # opens a text block that then holds only
                        # whitespace — surfacing as a phantom empty-ish
                        # text block before the tool_use blocks.
                        if (
                            not text_block_started
                            and kwargs.get("tools")
                            and not content_delta.strip()
                        ):
                            pass  # drop leading whitespace adjacent to tool envelopes
                        else:
                            # Close thinking block if transitioning to text
                            if thinking_block_started and not text_block_started:
                                yield create_content_block_stop_event(index=block_index)
                                block_index += 1
                                thinking_block_started = False
                            if not text_block_started:
                                yield create_content_block_start_event(
                                    index=block_index, block_type="text"
                                )
                                text_block_started = True
                            yield create_text_delta_event(
                                index=block_index, text=content_delta
                            )

            if output.finished and output.finish_reason != "error":
                break
    except Exception as e:
        if isinstance(e, PrefillMemoryExceededError):
            # Same shadowing as the OpenAI generators (#3036): keep the
            # rejection classifiable. invalid_request_error is the Anthropic
            # terminal request-error type — a retry without shrinking the
            # prompt cannot succeed.
            logger.warning(f"Anthropic streaming prefill rejected: {e}")
            yield create_error_event(
                "invalid_request_error", _prefill_memory_error_detail(e)
            )
        elif isinstance(e, DecodeMemoryExceededError):
            logger.warning(f"Anthropic streaming decode memory exceeded: {e}")
            yield create_error_event("api_error", _decode_memory_error_detail(e))
        else:
            logger.error(f"Error during Anthropic streaming: {e}")
            yield create_error_event("api_error", str(e))
        yield create_message_stop_event()
        return

    finally:
        await _aclose_async_iterator(engine_stream)

    # Flush remaining buffered content from thinking parser
    thinking_delta, content_delta = thinking_parser.finish(
        truncated=last_output is not None and last_output.finish_reason == "length",
        has_tool_calls=bool(last_output and last_output.tool_calls)
        or (thinking_filter is not None and thinking_filter.call_markup_seen),
    )
    if thinking_delta:
        if thinking_filter:
            thinking_delta = thinking_filter.feed(thinking_delta)
        if thinking_delta:
            if text_block_started:
                yield create_content_block_stop_event(index=block_index)
                block_index += 1
                text_block_started = False
            if not thinking_block_started:
                yield create_content_block_start_event(
                    index=block_index, block_type="thinking"
                )
                thinking_block_started = True
            yield create_thinking_delta_event(
                index=block_index, thinking=thinking_delta
            )
    if thinking_filter:
        remaining_thinking = thinking_filter.finish()
        if remaining_thinking:
            if text_block_started:
                yield create_content_block_stop_event(index=block_index)
                block_index += 1
                text_block_started = False
            if not thinking_block_started:
                yield create_content_block_start_event(
                    index=block_index, block_type="thinking"
                )
                thinking_block_started = True
            yield create_thinking_delta_event(
                index=block_index, thinking=remaining_thinking
            )
    if content_delta:
        if tool_filter:
            content_delta = tool_filter.feed(content_delta)
        if content_delta:
            if thinking_block_started and not text_block_started:
                yield create_content_block_stop_event(index=block_index)
                block_index += 1
                thinking_block_started = False
            if not text_block_started:
                yield create_content_block_start_event(
                    index=block_index, block_type="text"
                )
                text_block_started = True
            yield create_text_delta_event(index=block_index, text=content_delta)

    # Flush any remaining buffered content from the tool-call filter
    if tool_filter:
        remaining = tool_filter.finish()
        # Same guard as the delta path above: the filter can now flush
        # held newlines here, and pure whitespace must not open a
        # phantom text block.
        if remaining and not (
            not text_block_started
            and kwargs.get("tools")
            and not remaining.strip()
        ):
            if not text_block_started:
                if thinking_block_started:
                    yield create_content_block_stop_event(index=block_index)
                    block_index += 1
                    thinking_block_started = False
                yield create_content_block_start_event(
                    index=block_index, block_type="text"
                )
                text_block_started = True
            yield create_text_delta_event(index=block_index, text=remaining)

    # 5. Handle tool calls (moved before block-closing so empty-text-block
    # emission can skip when tool_use blocks will follow).
    # For Harmony models, use tool_calls from output (parsed by HarmonyStreamingParser)
    # For other models, parse from accumulated text
    tool_calls = None
    tool_failure = None
    parse_errors: tuple = ()
    if last_output and last_output.tool_calls:
        # Protocol parser already extracted structured tool calls.
        tool_calls = _convert_parser_tool_calls(last_output.tool_calls)
    elif kwargs.get("tools"):
        # Non-Harmony: separate thinking, then parse tool calls from content
        # (falls back to thinking content for small models)
        thinking_content, regular_content = extract_thinking_outside_calls(
            accumulated_text,
            engine.tokenizer,
            kwargs.get("tools"),
            leading_only=leading_only,
            truncated=last_output is not None and last_output.finish_reason == "length",
        )
        extraction = extract_tool_calls_with_thinking(
            thinking_content,
            regular_content,
            tokenizer=engine.tokenizer,
            tools=kwargs.get("tools"),
            finish_reason=last_output.finish_reason if last_output else "stop",
        )
        tool_calls = extraction.tool_calls
        parse_errors = extraction.parse_errors
        tool_failure = _tool_call_failure(
            extraction,
            finish_reason=last_output.finish_reason if last_output else "stop",
        )

    recovered_thinking, recovered_content, tool_failure = _finalize_withheld_recovery(
        tool_filter,
        thinking_filter,
        tool_calls,
        parse_errors,
        tool_failure,
        finish_reason=last_output.finish_reason if last_output else "stop",
    )
    if not tool_calls and not tool_failure:
        if recovered_thinking:
            if text_block_started:
                yield create_content_block_stop_event(index=block_index)
                block_index += 1
                text_block_started = False
            if not thinking_block_started:
                yield create_content_block_start_event(
                    index=block_index, block_type="thinking"
                )
                thinking_block_started = True
            yield create_thinking_delta_event(
                index=block_index, thinking=recovered_thinking
            )
        if recovered_content:
            if thinking_block_started and not text_block_started:
                yield create_content_block_stop_event(index=block_index)
                block_index += 1
                thinking_block_started = False
            if not text_block_started:
                yield create_content_block_start_event(
                    index=block_index, block_type="text"
                )
                text_block_started = True
            yield create_text_delta_event(index=block_index, text=recovered_content)

    # 4. Close open blocks
    if thinking_block_started and not text_block_started:
        # Only thinking was emitted. Keep block_index on the just-closed
        # block so following tool_use blocks start at the next contiguous index.
        yield create_content_block_stop_event(index=block_index)
    if text_block_started:
        yield create_content_block_stop_event(index=block_index)
    elif not thinking_block_started and not tool_calls:
        # No content AND no tool_calls — emit an empty text block so the
        # message is well-formed. When tool_calls will follow, skip this —
        # the tool_use blocks carry the semantic content, and an empty
        # preceding text block confuses SDK clients that treat content[0]
        # as authoritative.
        yield create_content_block_start_event(index=block_index, block_type="text")
        yield create_content_block_stop_event(index=block_index)

    # Reverse Gemma 4 parameter renaming
    if tool_calls and "gemma" in (resolved_model or request.model or "").lower():
        for tc in tool_calls:
            if tc.function and tc.function.arguments:
                try:
                    args = json.loads(tc.function.arguments)
                    args = restore_gemma4_param_names(args)
                    tc.function.arguments = json.dumps(args, ensure_ascii=False)
                except (json.JSONDecodeError, AttributeError):
                    pass

    # Emit tool_use blocks if present
    # When neither text nor thinking was streamed AND the empty-text-block
    # emission was skipped (because tool_calls are about to follow), the
    # tool_use block takes index 0. Otherwise it follows the last emitted
    # text/thinking block at block_index+1.
    if not text_block_started and not thinking_block_started:
        tool_block_start = 0
    else:
        tool_block_start = block_index + 1
    if tool_calls:
        for i, tc in enumerate(tool_calls, start=tool_block_start):
            # Start tool_use block
            yield create_content_block_start_event(
                index=i,
                block_type="tool_use",
                id=tc.id,
                name=tc.function.name,
            )
            # Send input as delta
            yield create_input_json_delta_event(
                index=i, partial_json=tc.function.arguments
            )
            # Close tool block
            yield create_content_block_stop_event(index=i)

    if tool_failure:
        error = tool_failure["error"]
        yield format_sse_event(
            "error",
            {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": error["message"],
                    "code": error["code"],
                },
            },
        )
        yield create_message_stop_event()
        return

    # 6. Send message_delta with stop_reason and actual token counts
    stop_reason = map_finish_reason_to_stop_reason(
        last_output.finish_reason if last_output else "stop", bool(tool_calls)
    )
    # Use actual token counts from the last output
    actual_input_tokens = last_output.prompt_tokens if last_output else 0
    actual_output_tokens = last_output.completion_tokens if last_output else 0
    actual_cached_tokens = last_output.cached_tokens if last_output else 0
    yield create_message_delta_event(
        stop_reason=stop_reason,
        output_tokens=actual_output_tokens,
        input_tokens=actual_input_tokens,
        cached_tokens=actual_cached_tokens,
        request_uses_cache_control=uses_cache_control,
    )

    # Record metrics
    if last_output:
        end_time = time.perf_counter()
        total_duration = end_time - start_time
        ttft = (first_token_time - start_time) if first_token_time else total_duration
        if getattr(engine, "is_diffusion_model", False):
            gen_duration = total_duration
        else:
            gen_duration = end_time - (first_token_time or start_time)
        serving_model = resolved_model or request.model
        get_server_metrics().record_request_complete(
            prompt_tokens=last_output.prompt_tokens,
            completion_tokens=last_output.completion_tokens,
            cached_tokens=last_output.cached_tokens,
            prefill_duration=ttft,
            generation_duration=gen_duration,
            model_id=serving_model,
            request_duration=total_duration,
        )
        tokens_per_sec = (
            last_output.completion_tokens / gen_duration if gen_duration > 0 else 0
        )
        logger.info(
            f"Anthropic message: model={serving_model}, "
            f"{last_output.completion_tokens} tokens in {total_duration:.2f}s "
            f"({tokens_per_sec:.1f} tok/s)"
        )

    # 7. Send message_stop
    yield create_message_stop_event()


# Fits the first classifier stage in Claude Code's 60 s deadline at about
# 10 tok/s. Reasoning models that skip thinking often break the verdict format.
_AUTO_MODE_CLASSIFIER_THINKING_BUDGET = 256


@dataclass
class _AnthropicPrompt:
    messages: list[dict]
    tools: list[dict] | None
    chat_template_kwargs: dict
    is_partial: bool
    native_reasoning: bool
    thinking_budget: int | None
    model_settings: object | None


async def _prepare_anthropic_prompt(
    request: AnthropicMessagesRequest,
    engine: BaseEngine,
    resolved_model: str | None,
) -> _AnthropicPrompt:
    """Build the messages, tools and template kwargs /v1/messages renders.

    /v1/messages/count_tokens calls this too, so the count is taken on the
    prompt generation would see.
    """
    max_tool_result_tokens = None
    ms = get_model_settings_for_request(request.model)
    if ms:
        max_tool_result_tokens = ms.max_tool_result_tokens
    effort = request.output_config.effort if request.output_config else None
    if getattr(request.thinking, "type", None) == "disabled":
        effort = None
    merged_ct_kwargs = merge_chat_template_request_kwargs(
        ms,
        merge_reasoning_effort_chat_template_kwargs(
            request.chat_template_kwargs, effort
        ),
    )
    forced_keys = forced_ct_keys(ms)
    _entry = get_engine_pool().get_entry(resolved_model)

    if hasattr(request, "thinking") and request.thinking:
        if "enable_thinking" not in forced_keys:
            thinking_type = getattr(request.thinking, "type", None)
            if thinking_type in ("enabled", "adaptive"):
                merged_ct_kwargs["enable_thinking"] = True
            elif thinking_type == "disabled":
                merged_ct_kwargs["enable_thinking"] = False
            if (
                thinking_type == "adaptive"
                and "thinking_mode" not in forced_keys
                and getattr(_entry, "config_model_type", None)
                in MINIMAX_M3_MODEL_TYPES
            ):
                merged_ct_kwargs.setdefault("thinking_mode", "adaptive")

    logger.debug(
        f"Tool result truncation config: max_tokens={max_tool_result_tokens}, "
        f"has_tokenizer={engine.tokenizer is not None}"
    )

    # Convert Anthropic format to internal format
    # Harmony models need special handling to preserve tool format
    is_vlm = _engine_accepts_images(engine)
    native_reasoning = uses_native_reasoning_content(
        resolved_model,
        config_model_type=(
            getattr(_entry, "config_model_type", None) if _entry is not None else None
        ),
        engine_model_type=getattr(engine, "model_type", None),
        preserve_thinking_default=(
            getattr(_entry, "preserve_thinking_default", None)
            if _entry is not None
            else None
        ),
    )
    if engine.model_type == "gpt_oss":
        messages = convert_anthropic_to_internal_harmony(
            request,
            max_tool_result_tokens,
            engine.tokenizer,
            consolidate_system_messages=False,
        )
    else:
        messages = convert_anthropic_to_internal(
            request,
            max_tool_result_tokens,
            engine.tokenizer,
            preserve_images=is_vlm,
            native_reasoning_content=native_reasoning,
            consolidate_system_messages=False,
        )

    # Apply model-specific message extraction (e.g. Gemma 4 converts
    # role=tool messages into tool_responses on assistant turns).
    extractor = getattr(engine, "message_extractor", None)
    if extractor is not None:
        extractor_kwargs = {}
        try:
            if "consolidate_system_messages" in inspect.signature(extractor).parameters:
                extractor_kwargs["consolidate_system_messages"] = False
        except (TypeError, ValueError):
            pass
        messages = extractor(
            messages,
            max_tool_result_tokens,
            engine.tokenizer,
            **extractor_kwargs,
        )

    # Detect and strip partial mode at the API boundary — exactly once.
    is_partial = detect_and_strip_partial(messages)

    # Auto-set enable_thinking in chat template kwargs when a positive thinking
    # budget is active but enable_thinking was not already set (e.g. via
    # the Anthropic thinking.type field above or model settings).
    thinking_budget = _resolve_thinking_budget(request, request.model)
    if (
        thinking_budget is not None
        and thinking_budget > 0
        and "enable_thinking" not in merged_ct_kwargs
    ):
        merged_ct_kwargs["enable_thinking"] = True

    _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)

    # Merge MCP tools with user-provided Anthropic tools unless
    # tool_choice is {"type": "none"}, same as /v1/chat/completions.
    tools_disabled = getattr(
        request.tool_choice, "type", None
    ) == "none" and not _keeps_uncallable_tools(engine, request.tools)
    user_internal = (
        None if tools_disabled else convert_anthropic_tools_to_internal(request.tools)
    )
    if getattr(engine, "is_diffusion_model", False) and not getattr(
        engine, "supports_tool_calling", False
    ):
        if user_internal:
            raise InvalidRequestError(
                "Tool calling is not supported for this diffusion model "
                "(no tool parser matched its chat template).",
                field="tools",
            )
        internal_tools = None
    elif not tools_disabled and _server_state.mcp_manager and mcp_tools_exposed():
        mcp_openai_tools = _server_state.mcp_manager.get_all_tools_openai()
        combined = (mcp_openai_tools or []) + (user_internal or [])
        # Deduplicate by function name (user tools take precedence)
        if combined:
            seen = {}
            for tool in combined:
                name = tool.get("function", {}).get("name", "")
                seen[name] = tool
            internal_tools = list(seen.values())
        else:
            internal_tools = None
    else:
        internal_tools = user_internal
    # Gemma 4 drops required params that lack descriptions — enrich them
    if internal_tools and "gemma" in (resolved_model or "").lower():
        internal_tools = enrich_tool_params_for_gemma4(internal_tools)

    await _ensure_tokenizer_for_system_probe(engine, messages)
    messages = prepare_system_messages_for_template(
        messages,
        engine.tokenizer,
        tools=internal_tools,
        chat_template_kwargs=merged_ct_kwargs or None,
        is_partial=is_partial,
        unsupported_mid_system_policy=_unsupported_mid_system_policy(),
    )
    return _AnthropicPrompt(
        messages=messages,
        tools=internal_tools,
        chat_template_kwargs=merged_ct_kwargs,
        is_partial=is_partial,
        native_reasoning=native_reasoning,
        thinking_budget=thinking_budget,
        model_settings=ms,
    )


def _count_anthropic_prompt(
    engine: BaseEngine, prompt: _AnthropicPrompt
) -> tuple[int, tuple[str, list[int]] | None]:
    try:
        return _prepare_chat_prompt_for_request(
            engine,
            prompt.messages,
            prompt.tools,
            chat_template_kwargs=prompt.chat_template_kwargs or None,
            is_partial=prompt.is_partial,
        )
    except Exception as e:
        if _is_chat_template_error(e):
            raise HTTPException(status_code=400, detail=f"Chat template error: {e}")
        raise


@app.post("/v1/messages")
async def create_anthropic_message(
    request: AnthropicMessagesRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Create a message using Anthropic Messages API format.

    This endpoint provides compatibility with Anthropic's Messages API,
    allowing clients that use Anthropic SDK to work with oMLX.

    Example request:
    ```json
    {
        "model": "claude-3-sonnet",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ]
    }
    ```

    Streaming is supported with `stream: true`.
    """
    _reject_lone_surrogates(request)
    logger.debug(
        f"Anthropic Messages request: model={request.model}, "
        f"messages={len(request.messages)}, stream={request.stream}, "
        f"max_tokens={request.max_tokens}"
    )

    web_search_response = await maybe_handle_anthropic_web_search(
        request, _server_state.global_settings
    )
    if web_search_response is not None:
        return web_search_response

    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    lease = _LLMEngineLease(http_request=http_request)
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        # Use the exact model selected by the pool, including fallback.
        resolved_model = _serving_model_id(lease, request.model)

        prompt = await _prepare_anthropic_prompt(request, engine, resolved_model)
        messages = prompt.messages
        internal_tools = prompt.tools
        merged_ct_kwargs = prompt.chat_template_kwargs
        ms = prompt.model_settings

        _validate_sampling_params(request)
        # Prepare kwargs
        (
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            min_p,
            presence_penalty,
            frequency_penalty,
            max_tokens,
            xtc_probability,
            xtc_threshold,
        ) = get_sampling_params(
            request.temperature,
            request.top_p,
            request.model,
            req_top_k=getattr(request, "top_k", None),
            req_repetition_penalty=getattr(request, "repetition_penalty", None),
            req_max_tokens=request.max_tokens,
        )

        chat_kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "xtc_probability": xtc_probability,
            "xtc_threshold": xtc_threshold,
        }

        # Widen the repetition-penalty look-back window when the client
        # asks for it (mlx-lm default window is 20 tokens).
        repetition_context_size = getattr(
            request, "repetition_context_size", None
        )
        if repetition_context_size is not None:
            chat_kwargs["repetition_context_size"] = repetition_context_size

        # Add thinking budget if applicable
        if prompt.thinking_budget is not None:
            chat_kwargs["thinking_budget"] = prompt.thinking_budget

        if is_auto_mode_classifier_request(request):
            # Claude Code sends no thinking field here for non-Claude model
            # names. Bound reasoning to its deadline, but do not turn it on.
            chat_kwargs["thinking_budget"] = _AUTO_MODE_CLASSIFIER_THINKING_BUDGET
            chat_kwargs["max_tokens"] += _AUTO_MODE_CLASSIFIER_THINKING_BUDGET

        if internal_tools and getattr(request.tool_choice, "type", None) == "none":
            chat_kwargs["uncallable_tools"] = internal_tools
            internal_tools = None
        elif internal_tools:
            chat_kwargs["tools"] = internal_tools

        # Add chat template kwargs
        if merged_ct_kwargs:
            chat_kwargs["chat_template_kwargs"] = merged_ct_kwargs

        # Forward partial-mode decision to the engine explicitly
        chat_kwargs["is_partial"] = prompt.is_partial
        chat_kwargs["preserve_reasoning"] = cache_reasoning_output(
            ms,
            native_reasoning=prompt.native_reasoning,
            chat_template_kwargs=merged_ct_kwargs,
        )
        chat_kwargs.update(_cache_kwargs(http_request))
        chat_kwargs.update(_profile_kwargs(engine, request.model, resolved_model))

        # Validate context window before sending to model
        num_prompt_tokens, prepared_prompt = await _prepare_prompt_off_loop(
            engine, _count_anthropic_prompt, prompt
        )
        validate_context_window(num_prompt_tokens, request.model)

        if prepared_prompt is not None:
            chat_kwargs["_prepared_prompt"] = prepared_prompt

        # Add stop sequences. Thinking comes back as its own block, so they
        # skip it (#3943).
        if request.stop_sequences:
            chat_kwargs["stop"] = request.stop_sequences
            chat_kwargs["stop_skips_reasoning"] = True

        # Pre-flight prefill memory guard — must precede any StreamingResponse
        # return so PrefillMemoryExceededError can be mapped to HTTP 400.
        await _raise_if_llm_lease_abort_requested(lease)
        await engine.preflight_chat(
            messages,
            request_id=http_request.headers.get("x-request-id"),
            **chat_kwargs,
        )
        await _raise_if_llm_lease_abort_requested(lease)
        inference_request_id = str(uuid.uuid4())
        chat_kwargs["_request_id"] = inference_request_id

        if request.stream:
            return _CleanupStreamingResponse(
                _release_after_stream(
                    _with_request_disconnect_abort(
                        _with_sse_keepalive(
                            stream_anthropic_messages(
                                engine,
                                messages,
                                request,
                                resolved_model=resolved_model,
                                **chat_kwargs,
                            ),
                            http_request=http_request,
                            keepalive_chunk=_resolve_keepalive("anthropic"),
                        ),
                        http_request,
                        engine,
                        inference_request_id,
                    ),
                    lease,
                ),
                lease.release,
                media_type="text/event-stream",
                headers={
                    "X-Accel-Buffering": "no",
                    "Cache-Control": "no-cache",
                    _REQUEST_ID_HEADER: inference_request_id,
                },
            )

        # Non-streaming response with keepalive during prefill
        async def _build_anthropic_message():
            await _raise_if_llm_lease_abort_requested(lease)
            start_time = time.perf_counter()

            output = await engine.chat(messages=messages, **chat_kwargs)

            elapsed = time.perf_counter() - start_time
            first_token_at = getattr(output, "first_token_at", None)
            prefill_duration = (
                (first_token_at - start_time)
                if first_token_at is not None
                else 0.0
            )
            gen_duration = elapsed - prefill_duration if prefill_duration > 0 else elapsed
            tokens_per_sec = (
                output.completion_tokens / gen_duration if gen_duration > 0 else 0
            )
            logger.info(
                f"Anthropic message: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {elapsed:.2f}s "
                f"({tokens_per_sec:.1f} tok/s)"
            )
            get_server_metrics().record_request_complete(
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                cached_tokens=output.cached_tokens,
                prefill_duration=prefill_duration,
                generation_duration=gen_duration,
                model_id=resolved_model,
                request_duration=elapsed,
            )

            # Separate thinking from content
            raw_text = clean_special_tokens(output.text, engine.tokenizer) if output.text else ""
            thinking_content, regular_content = extract_thinking_outside_calls(
                raw_text,
                engine.tokenizer,
                internal_tools,
                leading_only=_leading_thinking_only(engine),
                truncated=output.finish_reason == "length",
                start_in_thinking=_chat_prompt_opens_thinking(
                    engine, messages, chat_kwargs
                ),
            )
            cleaned_thinking = sanitize_tool_call_markup(
                thinking_content, engine.tokenizer
            )

            # Protocol parsers can return structured tool_calls directly.
            if output.tool_calls:
                tool_calls = _convert_parser_tool_calls(output.tool_calls)
                cleaned_text = regular_content
            else:
                extraction = extract_tool_calls_with_thinking(
                    thinking_content,
                    regular_content,
                    tokenizer=engine.tokenizer,
                    tools=internal_tools,
                    finish_reason=output.finish_reason,
                )
                cleaned_text = extraction.cleaned_text
                tool_calls = extraction.tool_calls
                recovered, withheld_payload = _nonstream_recovery_text(
                    extraction,
                    regular_content,
                    output,
                    engine.tokenizer,
                    internal_tools,
                    start_in_thinking=_chat_prompt_opens_thinking(
                        engine, messages, chat_kwargs
                    ),
                )
                if recovered is not None:
                    cleaned_text = recovered
                elif failure := _tool_call_failure(
                    extraction,
                    withheld_payload=withheld_payload,
                    finish_reason=output.finish_reason,
                ):
                    raise _ToolCallGenerationError(failure["error"])
                cleaned_thinking = extraction.cleaned_thinking

            # Reverse Gemma 4 parameter renaming
            if tool_calls and "gemma" in (resolved_model or "").lower():
                for tc in tool_calls:
                    if tc.function and tc.function.arguments:
                        try:
                            args = json.loads(tc.function.arguments)
                            args = restore_gemma4_param_names(args)
                            tc.function.arguments = json.dumps(args, ensure_ascii=False)
                        except (json.JSONDecodeError, AttributeError):
                            pass

            response = convert_internal_to_anthropic_response(
                text=cleaned_text.strip() if cleaned_text else "",
                model=request.model,
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                finish_reason=output.finish_reason,
                tool_calls=tool_calls,
                thinking=cleaned_thinking if cleaned_thinking else None,
                cached_tokens=output.cached_tokens,
                request_uses_cache_control=request_has_cache_control(request),
            )

            return response.model_dump_json()

        return await _json_response_or_keepalive(
            http_request,
            _build_anthropic_message(),
            lease=lease,
            headers={_REQUEST_ID_HEADER: inference_request_id},
        )

    except BaseException:
        await lease.release()
        raise


@app.post("/v1/messages/count_tokens")
async def count_anthropic_tokens(
    request: TokenCountRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """
    Count tokens in a message request.

    Uses the loaded model's tokenizer to accurately count tokens
    including system prompt, messages, and tools.

    This is compatible with Anthropic's token counting API.
    """
    _reject_lone_surrogates(request)
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        await _raise_if_llm_lease_abort_requested(lease)

        resolved_model = _serving_model_id(lease, request.model)

        # Count through the /v1/messages prompt path so tools, thinking and
        # model-settings template kwargs render the way generation sees them.
        temp_request = AnthropicMessagesRequest(
            model=request.model,
            max_tokens=1,  # Dummy value, not used for token counting
            messages=request.messages,
            system=request.system,
            tools=request.tools,
            tool_choice=request.tool_choice,
            thinking=request.thinking,
            output_config=request.output_config,
        )
        prompt = await _prepare_anthropic_prompt(temp_request, engine, resolved_model)
        input_tokens, _ = await _prepare_prompt_off_loop(
            engine, _count_anthropic_prompt, prompt
        )
        logger.debug(
            f"Token count: {input_tokens} tokens for {len(prompt.messages)} messages"
        )

        return TokenCountResponse(input_tokens=input_tokens)

    finally:
        await lease.release()


# =============================================================================
# Tokenizer API (/tokenize, /detokenize) - vLLM-compatible extension
# =============================================================================

# Content parts that need media or file preprocessing before templating.
_TOKENIZE_UNSUPPORTED_PART_TYPES = frozenset(
    {
        "image_url",
        "input_image",
        "image",
        "video_url",
        "input_video",
        "video",
        "input_audio",
        "audio",
        "file",
        "input_file",
    }
)


def _reject_tokenize_media_parts(messages: list) -> None:
    for i, msg in enumerate(messages):
        if not isinstance(msg.content, list):
            continue
        for part in msg.content:
            part_type = (
                part.get("type")
                if isinstance(part, dict)
                else getattr(part, "type", None)
            )
            if part_type in _TOKENIZE_UNSUPPORTED_PART_TYPES:
                raise InvalidRequestError(
                    f"Content part type '{part_type}' is not supported by "
                    "/tokenize; only text content can be tokenized.",
                    field=f"messages[{i}].content",
                )


def _token_strings(tokenizer, token_ids: list[int]) -> list[str]:
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(convert):
        return [str(token) for token in convert(token_ids)]
    return [tokenizer.decode([token_id]) for token_id in token_ids]


def _embedding_tokenizer(engine: EmbeddingEngine, model: str | None):
    # mlx-embeddings returns either a tokenizer or a processor that holds one.
    # count_tokens() falls back to a whitespace estimate; /tokenize must not.
    processor = engine.processor
    # TokenizerWrapper forwards attributes but not len().
    if type(processor).__name__ == "TokenizerWrapper":
        processor = processor._tokenizer
    for candidate in (processor, getattr(processor, "tokenizer", None)):
        if callable(getattr(candidate, "encode", None)) and callable(
            getattr(candidate, "decode", None)
        ):
            return candidate
    raise InvalidRequestError(
        f"Model '{model}' does not expose a tokenizer with encode/decode, "
        "so it cannot be tokenized.",
        field="model",
    )


def _encode_prompt(tokenizer, request) -> tuple[list[int], list[str] | None]:
    token_ids = list(
        tokenizer.encode(request.prompt, add_special_tokens=request.add_special_tokens)
    )
    if not request.return_token_strs:
        return token_ids, None
    return token_ids, _token_strings(tokenizer, token_ids)


def _decode_token_ids(tokenizer, token_ids: list[int], vocab_size: int) -> str:
    for i, token_id in enumerate(token_ids):
        if token_id >= vocab_size:
            raise InvalidRequestError(
                f"Token id {token_id} is out of vocabulary (size {vocab_size}).",
                field=f"tokens[{i}]",
            )
    return tokenizer.decode(token_ids)


async def _tokenize_chat_messages(
    request: TokenizeChatRequest,
    engine: BaseEngine,
    resolved_model: str | None,
) -> list[int]:
    chat_request = ChatCompletionRequest(
        model=request.model or resolved_model,
        messages=request.messages,
        tools=request.tools,
        chat_template_kwargs=request.chat_template_kwargs,
    )
    ms = get_model_settings_for_request(chat_request.model)
    max_tool_result_tokens = ms.max_tool_result_tokens if ms else None
    merged_ct_kwargs, _ = _merge_chat_template_kwargs(chat_request, ms)
    chat_messages = _extract_chat_messages(
        chat_request, engine, resolved_model, max_tool_result_tokens
    )
    is_partial = chat_messages.is_partial or request.continue_final_message
    tools_for_template = _resolve_template_tools(chat_request, engine, resolved_model)
    _apply_preserve_thinking_default(resolved_model, merged_ct_kwargs)
    await _ensure_tokenizer_for_system_probe(engine, chat_messages.messages)
    messages = prepare_system_messages_for_template(
        chat_messages.messages,
        engine.tokenizer,
        tools=tools_for_template,
        chat_template_kwargs=merged_ct_kwargs or None,
        is_partial=is_partial,
        unsupported_mid_system_policy=_unsupported_mid_system_policy(),
    )
    add_generation_prompt = (
        None if is_partial or request.add_generation_prompt else False
    )
    try:
        return await engine.tokenize_chat(
            messages,
            tools_for_template,
            chat_template_kwargs=merged_ct_kwargs or None,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
            add_special_tokens=request.add_special_tokens,
        )
    except NotImplementedError as e:
        raise InvalidRequestError(
            "Tokenization is not supported for this model.", field="model"
        ) from e
    except Exception as e:
        if _is_chat_template_error(e):
            raise HTTPException(
                status_code=400, detail=f"Chat template error: {e}"
            ) from e
        raise


@app.post("/tokenize", response_model=TokenizeResponse)
@app.post("/v1/tokenize", response_model=TokenizeResponse)
async def tokenize(
    request: TokenizeRequest,
    _: bool = Depends(verify_inference_api_key),
) -> TokenizeResponse:
    """Tokenize a prompt or chat messages (vLLM-compatible).

    A ``prompt`` is encoded like /v1/completions. ``messages`` go through the
    /v1/chat/completions preparation and the engine's own prompt rendering, so
    the IDs are the ones generation would see. The context window is not
    enforced; ``max_model_len`` reports it instead.

    Embedding models accept only ``prompt``, encoded with their tokenizer;
    ``max_model_len`` is the per-input limit /v1/embeddings truncates at.
    """
    _reject_lone_surrogates(request)
    if isinstance(request, TokenizeChatRequest):
        if request.chat_template is not None:
            raise InvalidRequestError(
                "Per-request chat_template is not supported; the model's chat "
                "template is always used.",
                field="chat_template",
            )
        _reject_tokenize_media_parts(request.messages)
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(
            request.model, lease=lease, allow_embedding=True
        )
        await _raise_if_llm_lease_abort_requested(lease)
        resolved_model = _serving_model_id(lease, request.model)
        if isinstance(engine, EmbeddingEngine):
            if isinstance(request, TokenizeChatRequest):
                raise InvalidRequestError(
                    "Embedding models have no chat template; tokenize a "
                    "'prompt' instead of 'messages'.",
                    field="messages",
                )
            tokenizer = _embedding_tokenizer(engine, request.model or resolved_model)
            token_ids, token_strs = await engine.run_tokenizer(
                lambda: _encode_prompt(tokenizer, request)
            )
            max_model_len = engine.max_input_tokens(
                get_embedding_max_length(request.model or resolved_model)
            )
        else:
            tokenizer = engine.tokenizer
            if isinstance(request, TokenizeChatRequest):
                token_ids = await _tokenize_chat_messages(
                    request, engine, resolved_model
                )
                token_strs = (
                    _token_strings(tokenizer, token_ids)
                    if request.return_token_strs
                    else None
                )
            else:
                token_ids, token_strs = _encode_prompt(tokenizer, request)
            max_model_len = get_max_context_window(request.model or resolved_model)
        return TokenizeResponse(
            count=len(token_ids),
            max_model_len=max_model_len,
            tokens=token_ids,
            token_strs=token_strs,
        )
    finally:
        await lease.release()


@app.post("/detokenize", response_model=DetokenizeResponse)
@app.post("/v1/detokenize", response_model=DetokenizeResponse)
async def detokenize(
    request: DetokenizeRequest,
    _: bool = Depends(verify_inference_api_key),
) -> DetokenizeResponse:
    """Decode token IDs to text, keeping special tokens (vLLM-compatible)."""
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    lease = _LLMEngineLease()
    try:
        engine = await get_engine_for_model(
            request.model, lease=lease, allow_embedding=True
        )
        await _raise_if_llm_lease_abort_requested(lease)
        if isinstance(engine, EmbeddingEngine):
            tokenizer = _embedding_tokenizer(
                engine, request.model or _serving_model_id(lease, request.model)
            )
            prompt = await engine.run_tokenizer(
                lambda: _decode_token_ids(tokenizer, request.tokens, len(tokenizer))
            )
        else:
            tokenizer = engine.tokenizer
            prompt = _decode_token_ids(tokenizer, request.tokens, len(tokenizer))
        return DetokenizeResponse(prompt=prompt)
    finally:
        await lease.release()


# =============================================================================
# Responses API (/v1/responses) — OpenAI Codex compatibility
# =============================================================================


def _should_store_response(store_flag: Optional[bool]) -> bool:
    """OpenAI Responses defaults to storing responses unless explicitly disabled."""
    return store_flag is not False


def _resolve_previous_response_messages(previous_response_id: str) -> list[dict]:
    """Resolve a previous_response_id chain into chat messages."""
    try:
        return _server_state.responses_store.resolve_chain_messages(
            previous_response_id
        )
    except ResponseStateNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                "Response state not found for previous_response_id. "
                "It may have been deleted, evicted, or lost after restart."
            ),
        ) from exc
    except ResponseStateCorruptError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                "Stored response state is incomplete or corrupted for "
                "previous_response_id."
            ),
        ) from exc


def _store_response_state(
    public_response: dict,
    input_messages: list[dict],
) -> None:
    """Persist the response object and the normalized conversation state."""
    output_messages = normalize_response_output_to_messages(
        public_response.get("output", [])
    )
    record = build_response_store_record(
        public_response,
        input_messages=input_messages,
        output_messages=output_messages,
    )
    _server_state.responses_store.put(public_response["id"], record)


@app.post("/v1/responses")
async def create_response(
    request: ResponsesRequest,
    http_request: FastAPIRequest,
    _: bool = Depends(verify_inference_api_key),
):
    """Create a response (OpenAI Responses API)."""
    _reject_lone_surrogates(request)
    if _server_state.oq_manager and _server_state.oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )

    logger.debug(
        f"Responses API request: model={request.model}, stream={request.stream}"
    )

    load_start = time.perf_counter()
    lease = _LLMEngineLease(http_request=http_request)
    try:
        engine = await get_engine_for_model(request.model, lease=lease)
        model_load_duration = time.perf_counter() - load_start
        _reject_unsupported_fields(request, engine)
        lease.limit_gpu_power(_resolve_gpu_power_limit(request, request.model))

        resolved_model = _serving_model_id(lease, request.model)

        # Images in function_call_output lists survive only for engines that
        # can extract them; text engines get a placeholder instead so base64
        # payloads never reach the prompt (#2989).
        preserve_tool_images = _engine_accepts_images(engine)

        current_input_messages = convert_responses_input_to_messages(
            request.input,
            consolidate_system_messages=False,
            preserve_images=preserve_tool_images,
        )

        # Build previous context from previous_response_id
        previous_messages = None
        if request.previous_response_id:
            previous_messages = _resolve_previous_response_messages(
                request.previous_response_id
            )

        # Convert Responses API input → internal messages
        messages = convert_responses_input_to_messages(
            request.input,
            request.instructions,
            previous_messages,
            consolidate_system_messages=False,
            preserve_images=preserve_tool_images,
        )
        if engine.model_type == "gpt_oss":
            # Same history shape as extract_harmony_messages. The Harmony template
            # can reject reasoning_content, which transformers renders as thinking.
            for msg in messages:
                msg.pop("reasoning_content", None)
        elif getattr(engine, "message_extractor", None) is extract_gemma4_messages:
            for msg in messages:
                blank_tool_call_whitespace(msg)

        # Convert tools: flat → nested. namespace_aliases maps each expanded
        # namespace member's wire name back for the return path.
        namespace_aliases: dict = {}
        openai_tools = convert_responses_tools(request.tools, namespace_aliases)
        is_diffusion = getattr(engine, "is_diffusion_model", False)
        tools_disabled = (
            request.tool_choice == "none"
            and not _keeps_uncallable_tools(
                engine,
                openai_tools
                or [m for m in messages if m["role"] == "additional_tools"],
            )
        ) or (is_diffusion and not getattr(engine, "supports_tool_calling", False))
        adds_tools_in_place = (
            type(engine) in (BatchedEngine, VLMBatchedEngine)
            and not is_diffusion
            and not tools_disabled
        )
        if _server_state.mcp_manager and not tools_disabled and mcp_tools_exposed():
            openai_tools = _server_state.mcp_manager.get_merged_tools(openai_tools)
        messages, openai_tools, callable_tools = resolve_additional_tools(
            messages,
            openai_tools,
            namespace_aliases,
            to_template=(
                partial(_tools_for_template, resolved_model=resolved_model)
                if adds_tools_in_place
                else None
            ),
        )
        apply_namespace_tool_aliases(messages, namespace_aliases)
        if (
            getattr(engine, "is_diffusion_model", False)
            and not getattr(engine, "supports_tool_calling", False)
            and openai_tools
        ):
            raise InvalidRequestError(
                "Tool calling is not supported for this diffusion model "
                "(no tool parser matched its chat template).",
                field="tools",
            )

        # Get per-model settings
        reasoning_parser = None
        ms = get_model_settings_for_request(request.model)
        if ms:
            reasoning_parser = ms.reasoning_parser
        merged_ct_kwargs = merge_chat_template_request_kwargs(
            ms,
            merge_reasoning_effort_chat_template_kwargs(
                request.chat_template_kwargs,
                (
                    request.reasoning.get("effort")
                    if isinstance(request.reasoning, dict)
                    else None
                ),
            ),
        )

        # Auto-set enable_thinking when a positive thinking budget is active.
        # Set it before grammar compilation, which reads the thinking state.
        thinking_budget = _resolve_thinking_budget(request, request.model)
        if (
            thinking_budget is not None
            and thinking_budget > 0
            and "enable_thinking" not in merged_ct_kwargs
        ):
            merged_ct_kwargs["enable_thinking"] = True

        _entry = get_engine_pool().get_entry(resolved_model)

        # Note: extract_text_content/extract_harmony_messages/extract_multimodal_content
        # are NOT called here because convert_responses_input_to_messages() already
        # returns plain dicts in {"role": str, "content": str} format.
        # Those extract functions expect Pydantic Message objects from OpenAI/Anthropic requests.

        effective_tools = None if tools_disabled else openai_tools
        tools_for_template = (
            convert_tools_for_template(
                effective_tools,
                keep_strict=getattr(engine, "enforces_strict_tools", False),
            )
            if effective_tools
            else None
        )

        # Handle text.format (structured output)
        response_format = None
        compiled_grammar = None
        response_format_warning = None
        native_response_format = None
        if request.text and request.text.format:
            fmt = request.text.format
            if fmt.type == "json_object":
                response_format = {"type": "json_object"}
            elif fmt.type == "json_schema":
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": fmt.name or "response",
                        "schema": fmt.schema_ or {},
                        "strict": fmt.strict or False,
                    },
                }
                if tools_for_template and fmt.description is not None:
                    response_format["json_schema"]["description"] = fmt.description
            if response_format:
                from .api.openai_models import ResponseFormat

                _reject_diffusion_structured_outputs(
                    engine,
                    response_format=response_format,
                )
                native_response_format = _native_response_format(
                    engine, response_format
                )
                if native_response_format is None:
                    await engine.start()
                    reasoning_parser = _grammar_reasoning_parser(
                        engine, reasoning_parser
                    )
                    rf = ResponseFormat(**response_format)
                    compile_grammar = partial(
                        _compile_grammar_for_request,
                        engine,
                        response_format=rf,
                        chat_template_kwargs=merged_ct_kwargs or None,
                        tools=callable_tools or tools_for_template,
                    )
                    compiled_grammar = compile_grammar(
                        reasoning_parser=reasoning_parser
                    )
                    if compiled_grammar is None:
                        response_format_warning = _response_format_warning_header(rf)
                    json_instruction = _json_instruction_for_request(
                        engine,
                        compiled_grammar,
                        response_format=rf,
                        tools=tools_for_template,
                        reasoning_parser=reasoning_parser,
                    )
                    if json_instruction:
                        messages = _inject_json_instruction(messages, json_instruction)
                    elif "response_format" not in merged_ct_kwargs:
                        template_rf = _template_response_format(
                            engine,
                            response_format=rf,
                        )
                        if template_rf is not None:
                            merged_ct_kwargs["response_format"] = template_rf
            else:
                compiled_grammar = None

        # Resolve template defaults before preparing the prompt for reuse.
        native_reasoning = bool(_entry and _entry.preserve_thinking_default is True)
        if (
            native_reasoning
            and merged_ct_kwargs.get("enable_thinking") is not False
            and "preserve_thinking" not in merged_ct_kwargs
        ):
            merged_ct_kwargs["preserve_thinking"] = True

        # Gemma 4 drops required params that lack descriptions — enrich them
        if tools_for_template and "gemma" in (resolved_model or "").lower():
            tools_for_template = enrich_tool_params_for_gemma4(tools_for_template)
        await _ensure_tokenizer_for_system_probe(engine, messages)
        messages = prepare_system_messages_for_template(
            messages,
            engine.tokenizer,
            tools=tools_for_template,
            chat_template_kwargs=merged_ct_kwargs or None,
            is_partial=False,
            unsupported_mid_system_policy=_unsupported_mid_system_policy(),
        )

        # Validate context window
        try:
            num_prompt_tokens, prepared_prompt = await _prepare_prompt_off_loop(
                engine,
                _prepare_chat_prompt_for_request,
                messages,
                tools_for_template,
                chat_template_kwargs=merged_ct_kwargs or None,
            )
        except Exception as e:
            err_name = type(e).__name__.lower()
            err_msg = str(e).lower()
            if (
                "template" in err_name
                or "template" in err_msg
                or isinstance(e, (AssertionError, ValueError))
            ):
                raise HTTPException(status_code=400, detail=f"Chat template error: {e}")
            raise
        validate_context_window(num_prompt_tokens, request.model)

        _validate_sampling_params(request)
        # Build sampling kwargs
        (
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            min_p,
            presence_penalty,
            frequency_penalty,
            max_tokens,
            xtc_probability,
            xtc_threshold,
        ) = get_sampling_params(
            request.temperature,
            request.top_p,
            request.model,
            req_top_k=getattr(request, "top_k", None),
            req_repetition_penalty=getattr(request, "repetition_penalty", None),
            req_min_p=getattr(request, "min_p", None),
            req_presence_penalty=getattr(request, "presence_penalty", None),
            req_frequency_penalty=getattr(request, "frequency_penalty", None),
            req_max_tokens=request.max_output_tokens,
            req_xtc_probability=getattr(request, "xtc_probability", None),
            req_xtc_threshold=getattr(request, "xtc_threshold", None),
        )
        chat_kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
            "xtc_probability": xtc_probability,
            "xtc_threshold": xtc_threshold,
        }

        # Widen the repetition-penalty look-back window when the client
        # asks for it (mlx-lm default window is 20 tokens).
        repetition_context_size = getattr(
            request, "repetition_context_size", None
        )
        if repetition_context_size is not None:
            chat_kwargs["repetition_context_size"] = repetition_context_size

        # Add seed for reproducible generation (best-effort)
        if request.seed is not None:
            chat_kwargs["seed"] = request.seed

        # Add thinking budget if applicable
        if thinking_budget is not None:
            chat_kwargs["thinking_budget"] = thinking_budget

        if prepared_prompt is not None:
            chat_kwargs["_prepared_prompt"] = prepared_prompt

        # Add compiled grammar for logit-level structured output.
        if compiled_grammar is not None:
            if reasoning_parser is None:
                reasoning_parser, reasoning_mode = _template_grammar_reasoning(
                    engine, prepared_prompt
                )
                if reasoning_parser is not None:
                    compiled_grammar = compile_grammar(
                        reasoning_parser=reasoning_parser,
                        reasoning_mode=reasoning_mode,
                    )
            chat_kwargs["compiled_grammar"] = compiled_grammar
            if reasoning_parser and "thinking_budget" not in chat_kwargs:
                default_budget = min(max_tokens // 2, 4096)
                chat_kwargs["thinking_budget"] = default_budget
                logger.debug(
                    "Auto-set thinking_budget=%d for grammar-constrained request",
                    default_budget,
                )

        if tools_for_template and request.tool_choice == "none":
            chat_kwargs["uncallable_tools"] = tools_for_template
            tools_for_template = None
        elif tools_for_template:
            chat_kwargs["tools"] = tools_for_template
        parser_tools = tools_for_template
        if callable_tools:
            parser_tools = _tools_for_template(callable_tools, resolved_model)
            chat_kwargs["parser_tools"] = parser_tools
        if merged_ct_kwargs:
            chat_kwargs["chat_template_kwargs"] = merged_ct_kwargs

        chat_kwargs["preserve_reasoning"] = cache_reasoning_output(
            ms,
            native_reasoning=uses_native_reasoning_content(
                resolved_model,
                config_model_type=getattr(_entry, "config_model_type", None),
                engine_model_type=getattr(engine, "model_type", None),
                preserve_thinking_default=getattr(
                    _entry, "preserve_thinking_default", None
                ),
            ),
            chat_template_kwargs=merged_ct_kwargs,
        )
        chat_kwargs.update(_cache_kwargs(http_request))
        chat_kwargs.update(_profile_kwargs(engine, request.model, resolved_model))

        # Pre-flight prefill memory guard — must precede any StreamingResponse
        # return so PrefillMemoryExceededError can be mapped to HTTP 400.
        await _raise_if_llm_lease_abort_requested(lease)
        await engine.preflight_chat(
            messages,
            request_id=http_request.headers.get("x-request-id"),
            **chat_kwargs,
        )
        await _raise_if_llm_lease_abort_requested(lease)
        inference_request_id = str(uuid.uuid4())
        chat_kwargs["_request_id"] = inference_request_id

        if request.stream:
            sse_headers = {
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-cache",
                _REQUEST_ID_HEADER: inference_request_id,
            }
            if response_format_warning:
                sse_headers["Warning"] = response_format_warning
            stream_state = _ResponsesStreamState()
            return _CleanupStreamingResponse(
                _release_after_stream(
                    _with_request_disconnect_abort(
                        _with_sse_keepalive(
                            stream_responses_api(
                                engine,
                                messages,
                                request,
                                input_messages=current_input_messages,
                                store_response=_should_store_response(request.store),
                                model_load_duration=model_load_duration,
                                resolved_model=resolved_model,
                                response_format=response_format,
                                namespace_aliases=namespace_aliases,
                                stream_state=stream_state,
                                **chat_kwargs,
                            ),
                            http_request=http_request,
                            keepalive_chunk=_resolve_keepalive(
                                "openai_responses", responses_state=stream_state
                            ),
                        ),
                        http_request,
                        engine,
                        inference_request_id,
                    ),
                    lease,
                ),
                lease.release,
                media_type="text/event-stream",
                headers=sse_headers,
            )

        # Engines that enforce response_format themselves get it with the
        # request; the stream path adds it in stream_responses_api.
        if native_response_format is not None:
            chat_kwargs["response_format"] = native_response_format

        # Non-streaming with keepalive during prefill
        async def _build_responses_api():
            await _raise_if_llm_lease_abort_requested(lease)
            start_time = time.perf_counter()
            output = await engine.chat(messages=messages, **chat_kwargs)

            elapsed = time.perf_counter() - start_time
            first_token_at = getattr(output, "first_token_at", None)
            prefill_duration = (
                (first_token_at - start_time)
                if first_token_at is not None
                else 0.0
            )
            gen_duration = elapsed - prefill_duration if prefill_duration > 0 else elapsed
            tokens_per_sec = (
                output.completion_tokens / gen_duration if gen_duration > 0 else 0
            )
            logger.info(
                f"Responses API: model={resolved_model}, "
                f"{output.completion_tokens} tokens in {elapsed:.2f}s "
                f"({tokens_per_sec:.1f} tok/s)"
            )
            get_server_metrics().record_request_complete(
                prompt_tokens=output.prompt_tokens,
                completion_tokens=output.completion_tokens,
                cached_tokens=output.cached_tokens,
                prefill_duration=prefill_duration,
                generation_duration=gen_duration,
                model_id=resolved_model,
                request_duration=elapsed,
            )

            # Process output text
            raw_text = clean_special_tokens(output.text, engine.tokenizer) if output.text else ""
            thinking_content, regular_content = extract_thinking_outside_calls(
                raw_text,
                engine.tokenizer,
                parser_tools,
                leading_only=_leading_thinking_only(engine),
                truncated=output.finish_reason == "length",
                start_in_thinking=_chat_prompt_opens_thinking(
                    engine, messages, chat_kwargs
                ),
            )

            # Parse tool calls
            if output.tool_calls:
                tool_calls = _convert_parser_tool_calls(output.tool_calls)
                cleaned_text = regular_content
                cleaned_thinking = sanitize_tool_call_markup(
                    thinking_content, engine.tokenizer
                )
            else:
                extraction = extract_tool_calls_with_thinking(
                    thinking_content,
                    regular_content,
                    tokenizer=engine.tokenizer,
                    tools=parser_tools,
                    finish_reason=output.finish_reason,
                )
                cleaned_text = extraction.cleaned_text
                tool_calls = extraction.tool_calls
                recovered, withheld_payload = _nonstream_recovery_text(
                    extraction,
                    regular_content,
                    output,
                    engine.tokenizer,
                    parser_tools,
                    start_in_thinking=_chat_prompt_opens_thinking(
                        engine, messages, chat_kwargs
                    ),
                )
                if recovered is not None:
                    cleaned_text = recovered
                elif failure := _tool_call_failure(
                    extraction,
                    withheld_payload=withheld_payload,
                    finish_reason=output.finish_reason,
                ):
                    raise _ToolCallGenerationError(failure["error"])
                cleaned_thinking = extraction.cleaned_thinking

            # Reverse Gemma 4 parameter renaming
            if tool_calls and "gemma" in (resolved_model or "").lower():
                for tc in tool_calls:
                    fn = getattr(tc, "function", None)
                    if fn and fn.arguments:
                        try:
                            args = json.loads(fn.arguments)
                            args = restore_gemma4_param_names(args)
                            fn.arguments = json.dumps(args, ensure_ascii=False)
                        except (json.JSONDecodeError, AttributeError):
                            pass

            # Process response_format if specified
            if response_format and not tool_calls:
                cleaned_text, _, is_valid, error = parse_json_output(
                    cleaned_text, response_format
                )
                if not is_valid:
                    logger.warning(f"JSON validation failed: {error}")

            # Build output items
            output_items: list[OutputItem] = []
            reasoning_text = (cleaned_thinking or "").strip()
            if reasoning_text:
                output_items.append(build_reasoning_output_item(reasoning_text))
            message_text = cleaned_text.strip() if cleaned_text else ""
            if message_text or not tool_calls:
                output_items.append(build_message_output_item(message_text))

            if tool_calls:
                for tc in tool_calls:
                    if hasattr(tc, "function"):
                        call_id = tc.id
                        name = tc.function.name
                        arguments = tc.function.arguments
                    elif isinstance(tc, dict):
                        call_id = tc.get(
                            "call_id", tc.get("id", f"call_{uuid.uuid4().hex[:8]}")
                        )
                        name = tc.get("name", "")
                        arguments = tc.get("arguments", "{}")
                    else:
                        continue
                    namespace, name = split_namespace_tool_name(name, namespace_aliases)
                    output_items.append(
                        build_function_call_output_item(
                            name=name,
                            arguments=arguments,
                            call_id=call_id,
                            namespace=namespace,
                        )
                    )

            reasoning_token_count = _estimate_reasoning_tokens(
                engine.tokenizer, reasoning_text, output.completion_tokens
            )
            usage = build_response_usage(
                input_tokens=output.prompt_tokens,
                output_tokens=output.completion_tokens,
                reasoning_tokens=reasoning_token_count,
                cached_tokens=output.cached_tokens,
            )

            # Surface max_output_tokens truncation so clients can tell an
            # incomplete turn from a natural stop. The Responses API has no
            # finish_reason field; status + incomplete_details is the signal.
            truncated = getattr(output, "finish_reason", None) == "length"
            response_obj = ResponseObject(
                model=request.model,
                status="incomplete" if truncated else "completed",
                output=output_items,
                usage=usage,
                tools=request.tools or [],
                tool_choice=request.tool_choice or "auto",
                temperature=temperature,
                top_p=top_p,
                max_output_tokens=request.max_output_tokens,
                previous_response_id=request.previous_response_id,
                incomplete_details={"reason": "max_output_tokens"} if truncated else None,
            )

            # Store response
            if _should_store_response(request.store):
                _store_response_state(
                    response_obj.model_dump(exclude_none=True),
                    input_messages=current_input_messages,
                )

            return response_obj.model_dump_json()

        json_headers = {_REQUEST_ID_HEADER: inference_request_id}
        if response_format_warning:
            json_headers["Warning"] = response_format_warning
        return await _json_response_or_keepalive(
            http_request, _build_responses_api(), lease=lease, headers=json_headers
        )

    except BaseException:
        await lease.release()
        raise


async def stream_responses_api(
    engine: BaseEngine,
    messages: list,
    request: ResponsesRequest,
    input_messages: Optional[list[dict]] = None,
    store_response: bool = True,
    model_load_duration: float = 0.0,
    resolved_model: Optional[str] = None,
    response_format=None,
    namespace_aliases: Optional[dict] = None,
    stream_state: _ResponsesStreamState | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """Stream Responses API events (SSE with named event types)."""
    from .api.shared_models import IDPrefix, generate_id

    start_time = time.perf_counter()
    first_token_time = None
    last_output = None
    accumulated_text = ""
    accumulated_reasoning = ""
    message_deltas = []
    parser_tools = kwargs.get("parser_tools") or kwargs.get("tools")
    has_tools = bool(parser_tools)
    # Some templates open the thinking block in the prompt itself, so the
    # generated text starts with reasoning body and only later emits </think>.
    # Template-level preserve_thinking does not imply this prompt leaves it open.
    start_in_thinking = False
    try:
        tokenizer = getattr(engine, "tokenizer", None)
        if tokenizer is not None:
            prompt, prompt_token_ids = _render_chat_prompt_for_thinking_detection(
                engine, messages, kwargs
            )
            start_in_thinking, _ = prompt_opens_thinking(
                tokenizer, prompt, prompt_token_ids=prompt_token_ids
            )
    except Exception as exc:
        logger.debug("Could not detect Responses stream thinking state: %s", exc)
    leading_only = _leading_thinking_only(engine)
    thinking_parser = ThinkingParser(
        start_in_thinking=start_in_thinking, leading_only=leading_only
    )
    stream_state = stream_state or _ResponsesStreamState()
    seq = 0

    response_id = generate_id(IDPrefix.RESPONSE)
    msg_id = generate_id(IDPrefix.MESSAGE)
    reasoning_id = generate_id(IDPrefix.REASONING)

    # Lazy item emission state — items are opened on first token
    reasoning_opened = False
    reasoning_closed = False
    message_opened = False
    held_whitespace = ""
    next_output_index = 0
    reasoning_output_index: Optional[int] = None  # captured when reasoning opens
    msg_output_index: Optional[int] = None  # captured when message opens

    # Build initial response object (in_progress, empty output)
    initial_response = ResponseObject(
        id=response_id,
        model=request.model,
        status="in_progress",
        output=[],
        tools=request.tools or [],
        tool_choice=request.tool_choice or "auto",
        temperature=kwargs.get("temperature"),
        top_p=kwargs.get("top_p"),
        max_output_tokens=request.max_output_tokens,
        previous_response_id=request.previous_response_id,
    )
    initial_data = initial_response.model_dump(exclude_none=True)
    stream_state.response = initial_data

    # 1. response.created
    seq = stream_state.next_sequence()
    yield format_sse_event(
        "response.created",
        {
            "type": "response.created",
            "response": initial_data,
            "sequence_number": seq,
        },
    )

    # 2. response.in_progress
    seq = stream_state.next_sequence()
    yield format_sse_event(
        "response.in_progress",
        {
            "type": "response.in_progress",
            "response": initial_data,
            "sequence_number": seq,
        },
    )

    # --- helper closures for lazy item emission ----------------------
    def _open_reasoning():
        nonlocal seq, reasoning_opened, reasoning_output_index, next_output_index
        if reasoning_opened:
            return []
        reasoning_opened = True
        reasoning_output_index = next_output_index
        next_output_index += 1
        events = []
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": reasoning_output_index,
                    "item": {
                        "type": "reasoning",
                        "id": reasoning_id,
                        "status": "in_progress",
                        "summary": [],
                    },
                    "sequence_number": seq,
                },
            )
        )
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.reasoning_summary_part.added",
                {
                    "type": "response.reasoning_summary_part.added",
                    "item_id": reasoning_id,
                    "output_index": reasoning_output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                    "sequence_number": seq,
                },
            )
        )
        return events

    def _close_reasoning():
        nonlocal seq, reasoning_closed
        if reasoning_closed or not reasoning_opened:
            return []
        reasoning_closed = True
        reasoning_text = accumulated_reasoning
        events = []
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.reasoning_summary_text.done",
                {
                    "type": "response.reasoning_summary_text.done",
                    "item_id": reasoning_id,
                    "output_index": reasoning_output_index,
                    "summary_index": 0,
                    "text": reasoning_text,
                    "sequence_number": seq,
                },
            )
        )
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.reasoning_summary_part.done",
                {
                    "type": "response.reasoning_summary_part.done",
                    "item_id": reasoning_id,
                    "output_index": reasoning_output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": reasoning_text},
                    "sequence_number": seq,
                },
            )
        )
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": reasoning_output_index,
                    "item": {
                        "type": "reasoning",
                        "id": reasoning_id,
                        "status": "completed",
                        "summary": [{"type": "summary_text", "text": reasoning_text}],
                    },
                    "sequence_number": seq,
                },
            )
        )
        return events

    def _open_message():
        nonlocal seq, message_opened, next_output_index, msg_output_index
        if message_opened:
            return []
        message_opened = True
        msg_output_index = next_output_index
        next_output_index += 1
        events = []
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": msg_output_index,
                    "item": {
                        "type": "message",
                        "id": msg_id,
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                    "sequence_number": seq,
                },
            )
        )
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                    "sequence_number": seq,
                },
            )
        )
        return events

    def _emit_reasoning_delta(delta: str):
        nonlocal seq, accumulated_reasoning
        if not delta:
            return []
        accumulated_reasoning += delta
        events = []
        events.extend(_open_reasoning())
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": reasoning_id,
                    "output_index": reasoning_output_index,
                    "summary_index": 0,
                    "delta": delta,
                    "sequence_number": seq,
                },
            )
        )
        return events

    def _emit_content_delta(delta: str):
        nonlocal seq, held_whitespace
        if not message_opened and not delta.strip():
            held_whitespace += delta
            return []
        delta = held_whitespace + delta
        held_whitespace = ""
        events = [*_close_reasoning(), *_open_message()]
        message_deltas.append(delta)
        seq = stream_state.next_sequence()
        events.append(
            format_sse_event(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "item_id": msg_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "delta": delta,
                    "sequence_number": seq,
                },
            )
        )
        return events

    # -----------------------------------------------------------------

    # Open message/reasoning items lazily so non-native <think> blocks can still
    # become a leading Responses reasoning item.

    # Stream tokens
    tool_filter = None
    thinking_filter = None
    stream_content = True
    if has_tools:
        _content_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=parser_tools,
        )
        # The thinking channel never contains a separator-prefixed DSML
        # block; holding trailing newlines would flush them as a late
        # reasoning delta after the channel closed.
        _thinking_filter = ToolCallStreamFilter(
            engine.tokenizer,
            tools=parser_tools,
            consume_dsml_separator=False,
        )
        if _content_filter.active:
            tool_filter = _content_filter
            thinking_filter = _thinking_filter
        else:
            stream_content = False

    native_response_format = _native_response_format(engine, response_format)
    if native_response_format is not None:
        kwargs = {**kwargs, "response_format": native_response_format}
    engine_stream = engine.stream_chat(messages=messages, **kwargs)
    try:
        async for output in engine_stream:
            stream_state.prefilling = False
            if first_token_time is None:
                produced_at = getattr(output, "first_token_at", None)
                if produced_at is None:
                    produced_at = getattr(output, "generated_at", None)
                if produced_at is not None:
                    first_token_time = float(produced_at)
                elif (
                    output.new_text or output.tool_calls or output.completion_tokens > 0
                ):
                    first_token_time = time.perf_counter()
            last_output = output
            if output.new_text:
                accumulated_text += output.new_text

            if stream_content and output.new_text:
                thinking_delta, content_delta = thinking_parser.feed(output.new_text)

                if thinking_delta:
                    if thinking_filter:
                        thinking_delta = thinking_filter.feed(thinking_delta)
                    for ev in _emit_reasoning_delta(thinking_delta):
                        yield ev

                if content_delta:
                    if tool_filter:
                        content_delta = tool_filter.feed(content_delta)
                    if content_delta:
                        for ev in _emit_content_delta(content_delta):
                            yield ev
    except Exception as e:
        if isinstance(e, PrefillMemoryExceededError):
            # Same shadowing as the chat generator (#3036): surface the
            # guard's code and message in the response.failed error object
            # instead of failing with no error at all.
            logger.warning(f"Responses API streaming prefill rejected: {e}")
            guard_body = _prefill_memory_openai_error_body(e)["error"]
            failure_error = {
                "code": guard_body.get("omlx_code", "prefill_memory_exceeded"),
                "message": guard_body["message"],
            }
        elif isinstance(e, DecodeMemoryExceededError):
            logger.warning(f"Responses API streaming decode memory exceeded: {e}")
            failure_error = {
                "code": "decode_memory_exceeded",
                "message": _decode_memory_error_detail(e),
            }
        else:
            logger.error(f"Error during Responses API streaming: {e}")
            failure_error = {"code": "server_error", "message": str(e)}
        stream_state.prefilling = False
        seq = stream_state.next_sequence()
        yield format_sse_event(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    **initial_data,
                    "status": "failed",
                    "error": failure_error,
                },
                "sequence_number": seq,
            },
        )
        return

    finally:
        stream_state.prefilling = False
        await _aclose_async_iterator(engine_stream)

    # Flush remaining content from parsers
    if stream_content:
        thinking_delta, content_delta = thinking_parser.finish(
            truncated=last_output is not None and last_output.finish_reason == "length",
            has_tool_calls=bool(last_output and last_output.tool_calls)
            or (thinking_filter is not None and thinking_filter.call_markup_seen),
        )
        if thinking_delta:
            if thinking_filter:
                thinking_delta = thinking_filter.feed(thinking_delta)
            for ev in _emit_reasoning_delta(thinking_delta):
                yield ev
        if thinking_filter:
            remaining_thinking = thinking_filter.finish()
            for ev in _emit_reasoning_delta(remaining_thinking):
                yield ev
        if content_delta:
            if tool_filter:
                content_delta = tool_filter.feed(content_delta)
            if content_delta:
                for ev in _emit_content_delta(content_delta):
                    yield ev
        if tool_filter:
            remaining = tool_filter.finish()
            if remaining:
                for ev in _emit_content_delta(remaining):
                    yield ev

    # Parse tool calls from accumulated text
    tool_calls = None
    tool_failure = None
    parse_errors: tuple = ()
    cleaned_text = accumulated_text
    if last_output and last_output.tool_calls:
        tool_calls = _convert_parser_tool_calls(last_output.tool_calls)
        cleaned_text = ""
    elif has_tools:
        thinking_content, regular_content = extract_thinking_outside_calls(
            accumulated_text,
            engine.tokenizer,
            parser_tools,
            leading_only=leading_only,
            truncated=last_output is not None and last_output.finish_reason == "length",
        )
        extraction = extract_tool_calls_with_thinking(
            thinking_content,
            regular_content,
            tokenizer=engine.tokenizer,
            tools=parser_tools,
            finish_reason=last_output.finish_reason if last_output else "stop",
        )
        cleaned_text = extraction.cleaned_text
        tool_calls = extraction.tool_calls
        parse_errors = extraction.parse_errors
        tool_failure = _tool_call_failure(
            extraction,
            finish_reason=last_output.finish_reason if last_output else "stop",
        )
        if not stream_content:
            cleaned_thinking = (extraction.cleaned_thinking or "").strip()
            for ev in _emit_reasoning_delta(cleaned_thinking):
                yield ev
            if reasoning_opened and not reasoning_closed:
                for ev in _close_reasoning():
                    yield ev
        if not stream_content and cleaned_text:
            for ev in _emit_content_delta(cleaned_text):
                yield ev
    else:
        # No tools — use raw accumulated text minus thinking.
        thinking_content, regular_content = extract_thinking(
            accumulated_text,
            leading_only=leading_only,
            truncated=last_output is not None and last_output.finish_reason == "length",
        )
        cleaned_text = clean_special_tokens(regular_content, engine.tokenizer) if regular_content else ""

    recovered_thinking, recovered_content, tool_failure = _finalize_withheld_recovery(
        tool_filter,
        thinking_filter,
        tool_calls,
        parse_errors,
        tool_failure,
        finish_reason=last_output.finish_reason if last_output else "stop",
    )
    if not tool_calls and not tool_failure:
        for ev in _emit_reasoning_delta(recovered_thinking):
            yield ev
        if recovered_content:
            for ev in _emit_content_delta(recovered_content):
                yield ev

    # Reverse Gemma 4 parameter renaming
    if tool_calls and "gemma" in (resolved_model or request.model or "").lower():
        for tc in tool_calls:
            fn = getattr(tc, "function", None)
            if fn and fn.arguments:
                try:
                    args = json.loads(fn.arguments)
                    args = restore_gemma4_param_names(args)
                    fn.arguments = json.dumps(args, ensure_ascii=False)
                except (json.JSONDecodeError, AttributeError):
                    pass

    # Final message content must preserve the bytes already emitted to clients.
    final_text = "".join(message_deltas)

    # Process response_format if specified
    if response_format and not tool_calls:
        json_text, _, is_valid, error = parse_json_output(final_text, response_format)
        # Unconstrained output can wrap the JSON in prose or a code fence.
        # Strip those so clients can parse the final text as JSON.
        if json_text != final_text.strip():
            final_text = json_text
        if not is_valid:
            logger.warning(f"JSON validation failed: {error}")

    if reasoning_opened and not reasoning_closed:
        for ev in _close_reasoning():
            yield ev

    has_message = message_opened or not tool_calls
    if has_message:
        for ev in _open_message():
            yield ev

        seq = stream_state.next_sequence()
        yield format_sse_event(
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "item_id": msg_id,
                "output_index": msg_output_index,
                "content_index": 0,
                "text": final_text,
                "sequence_number": seq,
            },
        )

        seq = stream_state.next_sequence()
        yield format_sse_event(
            "response.content_part.done",
            {
                "type": "response.content_part.done",
                "item_id": msg_id,
                "output_index": msg_output_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": final_text, "annotations": []},
                "sequence_number": seq,
            },
        )

        seq = stream_state.next_sequence()
        yield format_sse_event(
            "response.output_item.done",
            {
                "type": "response.output_item.done",
                "output_index": msg_output_index,
                "item": {
                    "type": "message",
                    "id": msg_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": final_text, "annotations": []}
                    ],
                },
                "sequence_number": seq,
            },
        )

    # Build output items for final response
    output_items = []
    reasoning_text = accumulated_reasoning
    if reasoning_text:
        output_items.append(
            {
                "type": "reasoning",
                "id": reasoning_id,
                "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning_text}],
            }
        )
    if has_message:
        output_items.append(
            {
                "type": "message",
                "id": msg_id,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": final_text, "annotations": []}
                ],
            }
        )

    # Emit function call items if present
    if tool_calls:
        output_index = next_output_index
        for tc in tool_calls:
            if hasattr(tc, "function"):
                call_id = tc.id
                name = tc.function.name
                arguments = tc.function.arguments
            elif isinstance(tc, dict):
                call_id = tc.get(
                    "call_id", tc.get("id", f"call_{uuid.uuid4().hex[:8]}")
                )
                name = tc.get("name", "")
                arguments = tc.get("arguments", "{}")
            else:
                continue

            namespace, name = split_namespace_tool_name(name, namespace_aliases)
            fc_id = generate_id(IDPrefix.FUNCTION_CALL)
            fc_item = {
                "type": "function_call",
                "id": fc_id,
                "call_id": call_id,
                "name": name,
                "arguments": "",
                "status": "in_progress",
            }
            if namespace:
                fc_item["namespace"] = namespace

            # output_item.added
            seq = stream_state.next_sequence()
            yield format_sse_event(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": output_index,
                    "item": fc_item,
                    "sequence_number": seq,
                },
            )

            # function_call_arguments.delta
            seq = stream_state.next_sequence()
            yield format_sse_event(
                "response.function_call_arguments.delta",
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": fc_id,
                    "output_index": output_index,
                    "delta": arguments,
                    "sequence_number": seq,
                },
            )

            # function_call_arguments.done
            seq = stream_state.next_sequence()
            yield format_sse_event(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": fc_id,
                    "output_index": output_index,
                    "arguments": arguments,
                    "sequence_number": seq,
                },
            )

            # output_item.done
            completed_fc = {
                "type": "function_call",
                "id": fc_id,
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": "completed",
            }
            if namespace:
                completed_fc["namespace"] = namespace
            seq = stream_state.next_sequence()
            yield format_sse_event(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": output_index,
                    "item": completed_fc,
                    "sequence_number": seq,
                },
            )

            output_items.append(completed_fc)
            output_index += 1
            next_output_index = output_index

    if tool_failure:
        seq = stream_state.next_sequence()
        yield format_sse_event(
            "response.failed",
            {
                "type": "response.failed",
                "response": {
                    **initial_data,
                    "status": "failed",
                    "output": output_items,
                    "error": tool_failure["error"],
                },
                "sequence_number": seq,
            },
        )
        return

    # Record metrics
    usage_data = None
    if last_output and last_output.finished:
        end_time = time.perf_counter()
        total_duration = end_time - start_time
        ttft = (first_token_time - start_time) if first_token_time else total_duration
        if getattr(engine, "is_diffusion_model", False):
            gen_duration = total_duration
        else:
            gen_duration = end_time - (first_token_time or start_time)
        serving_model = resolved_model or request.model
        get_server_metrics().record_request_complete(
            prompt_tokens=last_output.prompt_tokens,
            completion_tokens=last_output.completion_tokens,
            cached_tokens=last_output.cached_tokens,
            prefill_duration=ttft,
            generation_duration=gen_duration,
            model_id=serving_model,
            request_duration=total_duration,
        )
        tokens_per_sec = (
            last_output.completion_tokens / gen_duration if gen_duration > 0 else 0
        )
        logger.info(
            f"Responses API: model={serving_model}, "
            f"{last_output.completion_tokens} tokens in {total_duration:.2f}s "
            f"({tokens_per_sec:.1f} tok/s)"
        )
        reasoning_token_count = _estimate_reasoning_tokens(
            engine.tokenizer, reasoning_text, last_output.completion_tokens
        )
        usage_data = {
            "input_tokens": last_output.prompt_tokens,
            "output_tokens": last_output.completion_tokens,
            "total_tokens": last_output.prompt_tokens + last_output.completion_tokens,
            "input_tokens_details": {"cached_tokens": last_output.cached_tokens},
            "output_tokens_details": {"reasoning_tokens": reasoning_token_count},
        }

    # 13. Emit the terminal event matching the final response status.
    truncated = getattr(last_output, "finish_reason", None) == "length"
    terminal_event = "response.incomplete" if truncated else "response.completed"
    final_response = {
        "id": response_id,
        "object": "response",
        "created_at": initial_response.created_at,
        "model": request.model,
        "status": "incomplete" if truncated else "completed",
        "output": output_items,
        "usage": usage_data,
        "tool_choice": request.tool_choice or "auto",
        "tools": (
            [t.model_dump(exclude_none=True) for t in request.tools]
            if request.tools
            else []
        ),
        "temperature": kwargs.get("temperature"),
        "top_p": kwargs.get("top_p"),
        "max_output_tokens": request.max_output_tokens,
    }
    if truncated:
        final_response["incomplete_details"] = {"reason": "max_output_tokens"}
    if request.previous_response_id:
        final_response["previous_response_id"] = request.previous_response_id

    seq = stream_state.next_sequence()
    yield format_sse_event(
        terminal_event,
        {
            "type": terminal_event,
            "response": final_response,
            "sequence_number": seq,
        },
    )

    # Store for future previous_response_id usage
    if store_response:
        _store_response_state(final_response, input_messages=input_messages or [])


@app.get("/v1/responses/{response_id}")
async def get_response(
    response_id: str,
    _: bool = Depends(verify_inference_api_key),
):
    """Retrieve a stored response."""
    data = _server_state.responses_store.get(response_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Response not found")
    return data


@app.delete("/v1/responses/{response_id}")
async def delete_response(
    response_id: str,
    _: bool = Depends(verify_inference_api_key),
):
    """Delete a stored response."""
    if not _server_state.responses_store.delete(response_id):
        raise HTTPException(status_code=404, detail="Response not found")
    return {"id": response_id, "object": "response.deleted", "deleted": True}


# =============================================================================
# MCP Initialization
# =============================================================================


async def init_mcp(config_path: str):
    """Initialize MCP manager from config file."""
    try:
        from omlx.mcp import MCPClientManager, load_mcp_config

        config = load_mcp_config(config_path)
        _server_state.mcp_manager = MCPClientManager(config)
        await _server_state.mcp_manager.start()

        logger.info(
            f"MCP initialized with {len(_server_state.mcp_manager.get_all_tools())} tools"
        )

    except ImportError:
        logger.warning(
            "MCP SDK not installed. MCP features disabled. "
            "Install with: pip install mcp"
        )
        return
    except Exception as e:
        logger.error(
            f"Failed to initialize MCP: {e}. "
            "MCP features disabled. Fix your MCP config and restart."
        )
        return


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    """Run the server (use omlx CLI instead)."""
    parser = argparse.ArgumentParser(
        description="oMLX multi-model serving for Apple Silicon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Multi-model serving
    python -m omlx.server --model-dir /path/to/models

    # With MCP tools
    python -m omlx.server --model-dir /path/to/models --mcp-config mcp.json

Note: Use the omlx CLI for full feature support. Pinned models, default
model and sampling defaults are managed via the admin page.
        """,
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory containing model subdirectories",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind to (default: settings or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to",
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=None,
        help="Path to MCP configuration file (JSON/YAML)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for authentication (required for non-loopback binds)",
    )

    args = parser.parse_args()

    # Set MCP config for lifespan
    if args.mcp_config:
        os.environ["OMLX_MCP_CONFIG"] = args.mcp_config

    # Load settings and hand them to init_server the way the omlx CLI
    # does. The admin page resolves settings through
    # _server_state.global_settings, so booting without them leaves
    # _get_global_settings() returning None and the initial API-key
    # setup form crashing with a 500 (#2282). Passing api_key keeps the
    # two entry points enforcing the same auth. Scheduler/cache wiring
    # stays CLI-only on purpose; this entry point remains minimal.
    from .settings import GRACEFUL_SHUTDOWN_TIMEOUT_S, init_settings

    settings = init_settings()
    settings.model.model_dirs = [args.model_dir]
    if args.host is not None:
        settings.server.host = args.host
    if args.api_key is not None:
        settings.auth.api_key = args.api_key
    errors = settings.validate()
    if errors:
        for error in errors:
            print(f"Configuration error: {error}")
        raise SystemExit(1)
    settings.ensure_directories()

    # Match the cli.py launcher: keep freed GPU buffers in the pool so
    # allocator::free() never releases a buffer the GPU may still be
    # using (kernel panics on M4 otherwise; see cli.py and issue #300).
    # EnginePool eviction also assumes this cache limit is in place.
    import mlx.core as mx

    total_mem = mx.device_info().get("memory_size", 0)
    if total_mem > 0:
        mx.set_cache_limit(total_mem)

    # Initialize server
    init_server(
        model_dirs=args.model_dir,
        api_key=settings.auth.api_key,
        global_settings=settings,
    )

    # Start server
    import uvicorn

    uvicorn.run(
        app,
        host=settings.server.host,
        port=args.port,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT_S,
    )


if __name__ == "__main__":
    # ``python -m omlx.server`` executes this file as the ``__main__``
    # module, but the admin routes import it back as ``omlx.server`` at
    # request time. Without this alias that import executes the module a
    # SECOND time, and the fresh copy's module-level set_admin_getters()
    # call repoints the admin state getters at a server state that
    # init_server() never touched, so the settings main() wires in are
    # invisible to /admin (#2282). Alias the canonical name to this
    # instance so every later import resolves to the running server.
    import sys

    sys.modules.setdefault("omlx.server", sys.modules[__name__])
    main()
