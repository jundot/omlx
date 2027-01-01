# SPDX-License-Identifier: Apache-2.0
"""
Global settings management for oMLX.

This module provides a centralized settings system with:
- Hierarchical configuration (CLI > env > file > defaults)
- Automatic directory creation
- System resource detection (RAM, SSD capacity)
- Settings persistence to JSON file

Usage:
    from omlx.settings import init_settings, get_settings

    # At startup
    init_settings(cli_args=args)

    # Anywhere else
    settings = get_settings()
    print(settings.server.port)
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from .config import parse_size
from .utils.tls import normalize_tls_path, tls_config_error

if TYPE_CHECKING:
    from .scheduler import SchedulerConfig

logger = logging.getLogger(__name__)

# Settings file version for future migrations
SETTINGS_VERSION = "1.0"

# Seconds in-flight requests get to finish on SIGINT/SIGTERM. The Mac app kills
# the server after 10 s, and the engine teardown needs the rest.
GRACEFUL_SHUTDOWN_TIMEOUT_S = 5

# Default base path
DEFAULT_BASE_PATH = Path.home() / ".omlx"

# One-line bootstrap file the macOS app writes when the user moves their data root
BASE_PATH_BOOTSTRAP_FILE = (
    Path.home() / "Library" / "Application Support" / "oMLX" / "base-path"
)


def resolve_default_base_path() -> Path:
    """
    Resolve the base path to use when none was passed explicitly.

    Priority: ``OMLX_BASE_PATH`` env var > the macOS app's bootstrap file >
    ``~/.omlx``. This matches AppConfig.currentBasePath() in the Swift app
    so the CLI and GUI agree on where settings.json lives.
    """
    env_value = os.environ.get("OMLX_BASE_PATH")
    if env_value:
        return Path(env_value).expanduser().resolve()

    try:
        raw = BASE_PATH_BOOTSTRAP_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        raw = ""
    if raw:
        return Path(raw).expanduser().resolve()

    return DEFAULT_BASE_PATH


def _broken_symlink(path: Path) -> Path | None:
    return next(
        (
            p
            for p in (path, *path.parents)
            if os.path.islink(p) and not os.path.exists(p)
        ),
        None,
    )


def resolve_model_dir(path: str | Path) -> Path:
    """Resolve a model directory, or keep its path if a symlink on it is broken."""
    path = Path(path).expanduser().absolute()
    return path if _broken_symlink(path) else path.resolve()


def create_model_dir(path: Path) -> bool:
    """Create a missing model directory and return whether it was created."""
    if path.exists():
        return False
    if link := _broken_symlink(path):
        raise FileNotFoundError(errno.ENOENT, "Broken symlink", str(link))
    path.mkdir(parents=True, exist_ok=True)
    return True


def get_system_memory() -> int:
    """
    Return total system RAM in bytes.

    Uses os.sysconf first, then psutil_compat so macOS does not depend on
    psutil's VM stats adapter, which can lag new HOST_VM_INFO64 layouts.

    Returns:
        Total RAM in bytes.
    """
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        memory = int(pages) * int(page_size)
        if memory > 0:
            return memory
    except (AttributeError, ValueError, OSError):
        pass

    try:
        from .utils import psutil_compat

        memory = int(psutil_compat.get_total_memory())
        if memory > 0:
            return memory
    except Exception as exc:  # noqa: BLE001
        logger.warning("psutil_compat failed to detect system memory: %s", exc)

    # Default to 16GB if detection fails
    logger.warning("Could not detect system memory, defaulting to 16GB")
    return 16 * 1024**3


def get_ssd_capacity(path: str | Path) -> int:
    """
    Return disk capacity in bytes for the given path.

    Args:
        path: Path to check disk capacity for.

    Returns:
        Total disk capacity in bytes.
    """
    path = Path(path).expanduser().resolve()

    # Ensure parent directory exists for capacity check
    check_path = path
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent

    try:
        usage = shutil.disk_usage(check_path)
        return usage.total
    except OSError as e:
        logger.warning(f"Could not get disk capacity for {path}: {e}")
        # Default to 500GB if detection fails
        return 500 * 1024**3


def get_auto_ssd_cache_size(cache_dir: Path) -> int:
    """Estimate the automatic budget before the runtime cache index is loaded."""
    check_path = cache_dir
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    free_bytes = shutil.disk_usage(check_path).free
    cache_bytes = 0
    roots = [cache_dir / prefix for prefix in "0123456789abcdef"]
    roots.append(cache_dir / "_gdn_sidecars")
    for root in roots:
        if root.is_symlink():
            continue
        for directory, _, names in os.walk(root, followlinks=False):
            for name in names:
                path = Path(directory) / name
                if path.suffix != ".safetensors" or path.is_symlink():
                    continue
                try:
                    cache_bytes += path.stat().st_size
                except FileNotFoundError:
                    pass  # A runtime writer can evict files during the scan.
    return (free_bytes + cache_bytes) // 2


# Burst Decode UI modes -> (decode_burst_max_steps, decode_burst_budget_single_s).
# These mirror the OMLX_DECODE_BURST_* env vars read by EngineConfig
# (engine_core.py). "off" fully disables bursting via max_steps=1; the on-levels
# keep the default step cap and set the single-request time budget that controls
# how many decode steps coalesce per event-loop hand-off (higher = faster, but
# tokens stream in larger chunks).
BURST_DECODE_MODES: dict[str, tuple[int, float]] = {
    "off": (1, 0.0),
    "light": (64, 0.05),
    "balanced": (64, 0.1),
    "aggressive": (64, 0.2),
}
DEFAULT_BURST_DECODE_MODE = "balanced"


def burst_decode_env(mode: str) -> dict[str, str]:
    """Map a Burst Decode mode to the OMLX_DECODE_BURST_* env vars.

    EngineConfig reads these at construction, so seeding them lets engines
    loaded later pick up the mode without a server restart. An unknown mode
    falls back to the default so a stale settings.json never disables bursting
    unexpectedly.
    """
    max_steps, single_s = BURST_DECODE_MODES.get(
        mode, BURST_DECODE_MODES[DEFAULT_BURST_DECODE_MODE]
    )
    return {
        "OMLX_DECODE_BURST_MAX_STEPS": str(max_steps),
        "OMLX_DECODE_BURST_BUDGET_SINGLE_S": str(single_s),
    }


@dataclass
class ServerSettings:
    """Server configuration settings."""

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    server_aliases: list[str] = field(default_factory=list)
    sse_keepalive_mode: str = "chunk"
    auto_start_on_launch: bool = True
    burst_decode_mode: str = DEFAULT_BURST_DECODE_MODE
    preserve_mid_system_cache: bool = True
    distributed_inference_enabled: bool = False
    # Human-readable size, same grammar as cache limits ("100MB", "1GB").
    max_audio_upload_size: str = "100MB"
    # Maximum raw image payload size accepted ("50MB", "100MB").
    max_image_upload_size: str = "50MB"
    # Cap on any request body. It never drops below the upload limits.
    max_request_body_size: str = "512MB"
    # Maximum side length in pixels for VLM input images (0 to disable downscaling).
    max_image_side_length: int = 2048
    # Seconds between trivial GPU kernels submitted while a model is loaded
    # but idle, so the GPU stays out of its idle power state (the first
    # command buffer after ~1s+ of GPU idle stalls for up to seconds on
    # large resident models). Ticks stop after gpu_keep_warm_idle_window
    # seconds without requests. 0 disables.
    gpu_keep_warm_interval: float = 0.5
    # Seconds without requests after which the keep-warm ticks stop (default
    # 5 minutes). A client that talks to the server less often than this pays
    # the first-command stall on every request; raise it to cover that gap.
    gpu_keep_warm_idle_window: float = 300.0

    def max_audio_upload_bytes(self) -> int:
        """Configured audio upload limit in bytes. Non-positive sizes raise ValueError."""
        size = parse_size(self.max_audio_upload_size)
        if size <= 0:
            raise ValueError("max_audio_upload_size must be positive")
        return size

    def max_image_upload_bytes(self) -> int:
        """Configured image upload limit in bytes. Non-positive sizes raise ValueError."""
        size = parse_size(self.max_image_upload_size)
        if size <= 0:
            raise ValueError("max_image_upload_size must be positive")
        return size

    def max_request_body_bytes(self) -> int:
        """Configured transport-level request body cap in bytes."""
        size = parse_size(self.max_request_body_size)
        if size <= 0:
            raise ValueError("max_request_body_size must be positive")
        return size

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServerSettings:
        """Create from dictionary."""
        _host = data.get("host", data.get("bind_address", "127.0.0.1"))
        return cls(
            host=", ".join(_host) if isinstance(_host, list) else str(_host),
            port=data.get("port", 8000),
            log_level=data.get("log_level", "info"),
            cors_origins=data.get("cors_origins", ["*"]),
            server_aliases=data.get("server_aliases", []),
            sse_keepalive_mode=data.get("sse_keepalive_mode", "chunk"),
            auto_start_on_launch=data.get("auto_start_on_launch", True),
            burst_decode_mode=data.get("burst_decode_mode", DEFAULT_BURST_DECODE_MODE),
            preserve_mid_system_cache=data.get("preserve_mid_system_cache", True),
            distributed_inference_enabled=data.get(
                "distributed_inference_enabled",
                False,
            ),
            max_audio_upload_size=data.get("max_audio_upload_size", "100MB"),
            max_image_upload_size=data.get("max_image_upload_size", "50MB"),
            max_request_body_size=data.get("max_request_body_size", "512MB"),
            max_image_side_length=data.get("max_image_side_length", 2048),
            gpu_keep_warm_interval=float(data.get("gpu_keep_warm_interval", 0.5)),
            gpu_keep_warm_idle_window=float(
                data.get("gpu_keep_warm_idle_window", 300.0)
            ),
        )


@dataclass
class ModelSettings:
    """Model configuration settings."""

    model_dirs: list[str] = field(default_factory=list)  # [] means ~/.omlx/models
    model_dir: str | None = None  # Deprecated: kept for backward compatibility
    model_fallback: bool = False  # Use default model when requested model not found
    hide_helper_models: bool = (
        False  # Hide dFlash/Assistant/Draft helper models from /v1/models
    )
    single_model_mode: bool = False

    def get_model_dirs(self, base_path: Path) -> list[Path]:
        """
        Get the resolved model directory paths.

        Args:
            base_path: Base oMLX directory.

        Returns:
            List of resolved model directory paths.
        """
        if self.model_dirs:
            return [resolve_model_dir(d) for d in self.model_dirs]
        if self.model_dir:
            return [resolve_model_dir(self.model_dir)]
        return [base_path / "models"]

    def get_model_dir(self, base_path: Path) -> Path:
        """
        Get the primary (first) resolved model directory path.

        Args:
            base_path: Base oMLX directory.

        Returns:
            Resolved primary model directory path.
        """
        return self.get_model_dirs(base_path)[0]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_dirs": self.model_dirs,
            "model_dir": self.model_dirs[0] if self.model_dirs else self.model_dir,
            "model_fallback": self.model_fallback,
            "hide_helper_models": self.hide_helper_models,
            "single_model_mode": self.single_model_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSettings:
        """Create from dictionary."""
        model_dirs = data.get("model_dirs", [])
        # Backward compatibility: migrate old model_dir to model_dirs
        if not model_dirs and data.get("model_dir"):
            model_dirs = [data["model_dir"]]
        return cls(
            model_dirs=model_dirs,
            model_dir=data.get("model_dir"),
            model_fallback=data.get("model_fallback", False),
            hide_helper_models=data.get("hide_helper_models", False),
            single_model_mode=data.get("single_model_mode", False),
        )


ConcurrentPriority = Literal["prefill", "balanced", "decode"]
CONCURRENT_PRIORITIES: tuple[str, ...] = get_args(ConcurrentPriority)


@dataclass
class SchedulerSettings:
    """Scheduler configuration settings."""

    max_concurrent_requests: int = 8
    embedding_batch_size: int = 32
    # When True, long prefills are interleaved with decode steps.
    # Reduces TTFT for concurrent requests at the cost of per-step overhead.
    chunked_prefill: bool = False
    # What the prefill memory guard optimizes under pressure:
    #   "context" (default) — shrink prefill steps down to the floor so the
    #     largest possible prompt still completes (slower near the ceiling).
    #   "speed" — never shrink; keep full-size steps and only admit prompts
    #     that fit at full speed (smaller effective context limit).
    prefill_priority: str = "context"
    # How prefill shares the GPU with running decodes:
    #   "prefill" - no decode fairness; prefill runs to completion.
    #   "balanced" (default) - fairness with the adaptive debt ratio.
    #   "decode" - fairness with the fixed debt ratio.
    concurrent_priority: str = "balanced"

    @property
    def decode_fairness(self) -> bool:
        return self.concurrent_priority != "prefill"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        # Older builds read only this switch after a downgrade.
        data["decode_fairness"] = self.decode_fairness
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchedulerSettings:
        """Create from dictionary."""
        # Backwards compatibility: migrate old keys
        value = data.get("max_concurrent_requests")
        if value is None:
            value = data.get("max_num_seqs")
        if value is None:
            value = data.get("completion_batch_size")
        if value is None:
            value = 8
        embedding_batch_size = data.get("embedding_batch_size", 32)
        prefill_priority = data.get("prefill_priority", "context")
        if prefill_priority not in ("context", "speed"):
            prefill_priority = "context"
        concurrent_priority = data.get("concurrent_priority")
        if concurrent_priority not in CONCURRENT_PRIORITIES:
            # Older settings stored only the decode_fairness switch.
            concurrent_priority = (
                "balanced" if data.get("decode_fairness", True) else "prefill"
            )
        return cls(
            max_concurrent_requests=value,
            embedding_batch_size=embedding_batch_size,
            chunked_prefill=bool(data.get("chunked_prefill", False)),
            prefill_priority=prefill_priority,
            concurrent_priority=concurrent_priority,
        )


@dataclass
class CacheSettings:
    """Cache configuration settings."""

    enabled: bool = True
    hot_cache_only: bool = False
    cache_compression: bool = False
    ssd_cache_dir: str | None = None  # None means ~/.omlx/cache
    ssd_cache_max_size: str = "auto"  # "auto" reserves half of available cache space
    hot_cache_max_size: str = "0"  # "0" = disabled, e.g. "8GB"
    # When True (and the hot cache is enabled), every saved block is kept in
    # RAM AND persisted to SSD immediately — RAM-speed resume for recent
    # sessions without losing SSD durability for old ones.
    hot_cache_write_through: bool = False
    # Reuse Apple's AOT-compiled ANE programs across server restarts
    # (OMLX_QWEN35_ANE_COMPILE_CACHE=1). The native gate reads the env var
    # once, at the first ANE compile, so a change applies on restart.
    ane_compile_cache: bool = False
    initial_cache_blocks: int = 256  # Starting blocks (grows dynamically)
    # None selects the policy automatically: use an SSD sidecar when the SSD
    # cache is enabled, otherwise keep GDN state embedded with the main cache.
    # True/False preserve the legacy explicit split/embedded choices.
    gdn_ssd_split_enabled: bool | None = None
    gdn_ssd_pending_max_size: str = "512MB"
    gdn_sidecar_state_dtype: str = "fp32"
    # Runtime-only: the configured dir that GlobalSettings.ensure_directories()
    # could not create, e.g. on a disconnected external drive.
    unavailable_ssd_cache_dir: Path | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def get_gdn_snapshot_storage(self) -> str:
        """Return the user-facing GDN storage policy."""
        if self.gdn_ssd_split_enabled is None:
            return "auto"
        if self.gdn_ssd_split_enabled is True:
            return "ssd_sidecar"
        if self.gdn_ssd_split_enabled is False:
            return "embedded"
        return str(self.gdn_ssd_split_enabled)

    def set_gdn_snapshot_storage(self, mode: str) -> None:
        """Set auto/ssd_sidecar/embedded while retaining legacy plumbing."""
        normalized = str(mode).strip().lower()
        if normalized == "auto":
            self.gdn_ssd_split_enabled = None
        elif normalized in {"ssd", "ssd_sidecar"}:
            self.gdn_ssd_split_enabled = True
        elif normalized in {"hot", "embedded"}:
            self.gdn_ssd_split_enabled = False
        else:
            raise ValueError(
                "gdn_snapshot_storage must be one of: "
                "auto, ssd_sidecar, embedded"
            )

    def get_gdn_ssd_split_enabled(self) -> bool:
        """Resolve the effective low-level SSD-sidecar switch."""
        if self.gdn_ssd_split_enabled is True:
            return True
        if self.gdn_ssd_split_enabled is False:
            return False
        if self.gdn_ssd_split_enabled is not None:
            return False
        return self.enabled and not self.hot_cache_only

    def get_ssd_cache_dir(self, base_path: Path) -> Path:
        """
        Get the resolved SSD cache directory path.

        Args:
            base_path: Base oMLX directory.

        Returns:
            Resolved SSD cache directory path.
        """
        if self.ssd_cache_dir:
            return Path(self.ssd_cache_dir).expanduser().resolve()
        return base_path / "cache"

    def is_ssd_cache_dir_unavailable(self) -> bool:
        """Return whether the configured SSD cache dir was unavailable at startup."""
        return bool(self.ssd_cache_dir) and (
            Path(self.ssd_cache_dir).expanduser().resolve()
            == self.unavailable_ssd_cache_dir
        )

    def get_ssd_cache_max_size_bytes(self, base_path: Path) -> int:
        """
        Get max SSD cache size in bytes.

        Args:
            base_path: Base oMLX directory.

        Returns:
            Max SSD cache size in bytes (half of free space plus existing cache for "auto").
        """
        if self.ssd_cache_max_size.lower() == "auto":
            cache_dir = self.get_ssd_cache_dir(base_path)
            return get_auto_ssd_cache_size(cache_dir)
        return parse_size(self.ssd_cache_max_size)

    def get_hot_cache_max_size_bytes(self) -> int:
        """Get hot cache max size in bytes. 0 means disabled."""
        return parse_size(self.hot_cache_max_size)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "hot_cache_only": self.hot_cache_only,
            "cache_compression": self.cache_compression,
            # Keep the legacy effective bool for older readers while the mode
            # key lets current readers retain the auto policy across reloads.
            "gdn_ssd_split_enabled": self.get_gdn_ssd_split_enabled(),
            "gdn_snapshot_storage": self.get_gdn_snapshot_storage(),
            "gdn_ssd_pending_max_size": self.gdn_ssd_pending_max_size,
            # This public key deliberately differs from the v0.6.0 key.
            # v0.6.0 persisted its lossy rht_int16 default without recording
            # whether the user selected it. Ignoring that legacy key resets
            # every existing install to the exact fp32 default; reduced
            # precision is retained only after an explicit new-key selection.
            "gdn_sidecar_precision": self.gdn_sidecar_state_dtype,
            "ssd_cache_dir": self.ssd_cache_dir,
            "ssd_cache_max_size": self.ssd_cache_max_size,
            "hot_cache_max_size": self.hot_cache_max_size,
            "hot_cache_write_through": self.hot_cache_write_through,
            "ane_compile_cache": self.ane_compile_cache,
            "initial_cache_blocks": self.initial_cache_blocks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheSettings:
        """Create from dictionary."""
        hot_cache_max_size = data.get("hot_cache_max_size", "0")
        if isinstance(hot_cache_max_size, str) and hot_cache_max_size.lower() == "auto":
            hot_cache_max_size = "0"

        storage_mode = data.get("gdn_snapshot_storage")
        if storage_mode is None:
            legacy_split = data.get("gdn_ssd_split_enabled")
        else:
            normalized_mode = str(storage_mode).strip().lower()
            if normalized_mode == "auto":
                legacy_split = None
            elif normalized_mode in {"ssd", "ssd_sidecar"}:
                legacy_split = True
            elif normalized_mode in {"hot", "embedded"}:
                legacy_split = False
            else:
                # Preserve the invalid value for validate() instead of making
                # settings-file loading raise before a useful error is shown.
                legacy_split = normalized_mode
            legacy_value = data.get("gdn_ssd_split_enabled")
            if (
                normalized_mode != "auto"
                and "gdn_ssd_split_enabled" in data
                and legacy_value is not legacy_split
            ):
                legacy_split = "conflict"

        return cls(
            enabled=data.get("enabled", True),
            hot_cache_only=data.get("hot_cache_only", False),
            cache_compression=data.get("cache_compression", False),
            gdn_ssd_split_enabled=legacy_split,
            gdn_ssd_pending_max_size=data.get(
                "gdn_ssd_pending_max_size", "512MB"
            ),
            gdn_sidecar_state_dtype=str(
                data.get("gdn_sidecar_precision", "fp32")
            ).lower(),
            ssd_cache_dir=data.get("ssd_cache_dir"),
            ssd_cache_max_size=data.get("ssd_cache_max_size", "auto"),
            hot_cache_max_size=hot_cache_max_size,
            hot_cache_write_through=bool(
                data.get("hot_cache_write_through", False)
            ),
            ane_compile_cache=bool(data.get("ane_compile_cache", False)),
            initial_cache_blocks=data.get("initial_cache_blocks", 256),
        )


MemoryGuardTier = Literal["safe", "balanced", "aggressive", "custom"]
VALID_MEMORY_GUARD_TIERS: set[str] = {"safe", "balanced", "aggressive", "custom"}

# KV cache storage formats `splash serve --kv-format` accepts.
SPLASH_KV_FORMATS = frozenset({"int8", "bf16", "nvfp4"})
# Activation precisions `splash serve --activations` accepts (Splash 1.6.1+).
SPLASH_ACTIVATIONS = frozenset({"auto", "bf16"})
SPLASH_MAX_CONCURRENT_REQUESTS = 64


@dataclass
class MemorySettings:
    """Process-level memory enforcement settings."""

    prefill_memory_guard: bool = (
        True  # Memory guard: prefill estimation + generation scheduling defer
    )
    # Tier selects how much memory stays free for other apps (safe / balanced
    # / aggressive) or, for "custom", pins the ceiling to a fixed GB number.
    # See process_memory_enforcer.tier_reserve_bytes for the reserves.
    memory_guard_tier: MemoryGuardTier = "balanced"
    # Only consulted when memory_guard_tier == "custom". GB. 0 = unset.
    memory_guard_custom_ceiling_gb: float = 0.0
    # Two-stage watermark on the ceiling. soft triggers admission pause + LRU eviction,
    # hard triggers in-flight abort. The saved 0.85 / 0.95 defaults select the
    # tier's own watermarks; any other value overrides them for every tier.
    soft_threshold: float = 0.85
    hard_threshold: float = 0.95
    # Adaptive prefill throttle. When current memory >= hard_cap * safe_zone_ratio
    # the next chunk is sized so its predicted transient stays under the cap.
    # If even prefill_min_chunk_tokens would exceed the cap, the request is
    # aborted via the same cleanup path the hard-limit RuntimeError uses.
    prefill_safe_zone_ratio: float = 0.80
    prefill_min_chunk_tokens: int = 32

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "prefill_memory_guard": self.prefill_memory_guard,
            "memory_guard_tier": self.memory_guard_tier,
            "memory_guard_custom_ceiling_gb": self.memory_guard_custom_ceiling_gb,
            "soft_threshold": self.soft_threshold,
            "hard_threshold": self.hard_threshold,
            "prefill_safe_zone_ratio": self.prefill_safe_zone_ratio,
            "prefill_min_chunk_tokens": self.prefill_min_chunk_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemorySettings:
        """Create from dictionary."""
        tier = str(data.get("memory_guard_tier", "balanced")).lower()
        if tier not in VALID_MEMORY_GUARD_TIERS:
            tier = "balanced"
        return cls(
            prefill_memory_guard=data.get("prefill_memory_guard", True),
            memory_guard_tier=tier,  # type: ignore[arg-type]
            memory_guard_custom_ceiling_gb=float(
                data.get("memory_guard_custom_ceiling_gb", 0.0)
            ),
            soft_threshold=float(data.get("soft_threshold", 0.85)),
            hard_threshold=float(data.get("hard_threshold", 0.95)),
            prefill_safe_zone_ratio=float(data.get("prefill_safe_zone_ratio", 0.80)),
            prefill_min_chunk_tokens=int(data.get("prefill_min_chunk_tokens", 32)),
        )


@dataclass
class ModelIdleTimeoutSettings:
    """Idle timeout settings for automatic model unloading."""

    idle_timeout_seconds: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"idle_timeout_seconds": self.idle_timeout_seconds}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelIdleTimeoutSettings:
        """Create from dictionary."""
        return cls(
            idle_timeout_seconds=data.get("idle_timeout_seconds"),
        )


@dataclass
class SubKeyEntry:
    """A sub API key entry for API-only authentication."""

    key: str
    name: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "key": self.key,
            "name": self.name,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubKeyEntry:
        """Create from dictionary."""
        return cls(
            key=data.get("key", ""),
            name=data.get("name", ""),
            created_at=data.get("created_at", ""),
        )


@dataclass
class AuthSettings:
    """Authentication configuration settings."""

    api_key: str | None = None
    secret_key: str | None = None
    skip_api_key_verification: bool = False
    allow_unauthenticated_inference: bool = False
    sub_keys: list[SubKeyEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "api_key": self.api_key,
            "secret_key": self.secret_key,
            "skip_api_key_verification": self.skip_api_key_verification,
            "allow_unauthenticated_inference": self.allow_unauthenticated_inference,
            "sub_keys": [sk.to_dict() for sk in self.sub_keys],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuthSettings:
        """Create from dictionary."""
        return cls(
            api_key=data.get("api_key"),
            secret_key=data.get("secret_key"),
            skip_api_key_verification=data.get("skip_api_key_verification", False),
            allow_unauthenticated_inference=data.get(
                "allow_unauthenticated_inference", False
            ),
            sub_keys=[SubKeyEntry.from_dict(sk) for sk in data.get("sub_keys", [])],
        )


@dataclass
class MCPSettings:
    """MCP (Model Context Protocol) configuration settings."""

    config_path: str | None = None
    expose_tools: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"config_path": self.config_path, "expose_tools": self.expose_tools}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MCPSettings:
        """Create from dictionary."""
        return cls(
            config_path=data.get("config_path"),
            expose_tools=data.get("expose_tools", True),
        )


@dataclass
class HuggingFaceSettings:
    """HuggingFace Hub configuration settings."""

    endpoint: str = ""  # Empty string = use HF default (https://huggingface.co)
    hf_cache_enabled: bool = True
    token: str = ""
    unavailable_hf_cache_dir: Path | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "endpoint": self.endpoint,
            "hf_cache_enabled": self.hf_cache_enabled,
            "token": self.token,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HuggingFaceSettings:
        """Create from dictionary."""
        return cls(
            endpoint=data.get("endpoint", ""),
            hf_cache_enabled=data.get("hf_cache_enabled", True),
            token=data.get("token", ""),
        )


@dataclass
class ModelScopeSettings:
    """ModelScope Hub configuration settings."""

    endpoint: str = ""  # Empty string = use default (https://modelscope.cn)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"endpoint": self.endpoint}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelScopeSettings:
        """Create from dictionary."""
        return cls(endpoint=data.get("endpoint", ""))


@dataclass
class NetworkSettings:
    """Network proxy and TLS trust settings."""

    http_proxy: str = ""
    https_proxy: str = ""
    no_proxy: str = ""
    ca_bundle: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "http_proxy": self.http_proxy,
            "https_proxy": self.https_proxy,
            "no_proxy": self.no_proxy,
            "ca_bundle": self.ca_bundle,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NetworkSettings:
        """Create from dictionary."""
        return cls(
            http_proxy=data.get("http_proxy", ""),
            https_proxy=data.get("https_proxy", ""),
            no_proxy=data.get("no_proxy", ""),
            ca_bundle=data.get("ca_bundle", ""),
        )


@dataclass
class TLSSettings:
    """HTTPS listener configuration. Paths point at PEM files."""

    enabled: bool = False
    port: int = 8443
    cert_file: str = ""
    key_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "port": self.port,
            "cert_file": self.cert_file,
            "key_file": self.key_file,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TLSSettings:
        """Create from dictionary."""
        return cls(
            enabled=data.get("enabled", False),
            port=data.get("port", 8443),
            cert_file=data.get("cert_file") or "",
            key_file=data.get("key_file") or "",
        )


@dataclass
class SamplingSettings:
    """Default sampling parameters for generation."""

    # Fallback context length used by ``server.get_max_context_window``
    # only when neither a per-model override nor a model-config
    # discovered native context length is available. Default kept at
    # 32768 so existing ``settings.json`` files carrying the historical
    # default keep working unchanged after upgrade.
    max_context_window: int = 32768
    # Optional operator policy cap. When set, the server returns
    # ``min(native_context, max_context_window_policy)`` for models
    # whose native context length is discovered. Unset (None) by
    # default so no install behavior changes implicitly. Per-model
    # overrides and the fallback default above are not affected.
    max_context_window_policy: int | None = None
    max_tokens: int = 32768
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_context_window": self.max_context_window,
            "max_context_window_policy": self.max_context_window_policy,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SamplingSettings:
        """Create from dictionary."""
        return cls(
            max_context_window=data.get("max_context_window", 32768),
            max_context_window_policy=data.get("max_context_window_policy"),
            max_tokens=data.get("max_tokens", 32768),
            temperature=data.get("temperature", 1.0),
            top_p=data.get("top_p", 0.95),
            top_k=data.get("top_k", 0),
            repetition_penalty=data.get("repetition_penalty", 1.0),
        )


@dataclass
class LoggingSettings:
    """Logging configuration settings."""

    log_dir: str | None = None  # None means {base_path}/logs
    retention_days: int = 7  # Number of days to keep rotated log files
    save_to_disk: bool = True

    def get_log_dir(self, base_path: Path) -> Path:
        """
        Get the resolved log directory path.

        Args:
            base_path: Base oMLX directory.

        Returns:
            Resolved log directory path.
        """
        if self.log_dir:
            return Path(self.log_dir).expanduser().resolve()
        return base_path / "logs"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "log_dir": self.log_dir,
            "retention_days": self.retention_days,
            "save_to_disk": self.save_to_disk,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoggingSettings:
        """Create from dictionary."""
        return cls(
            log_dir=data.get("log_dir"),
            retention_days=data.get("retention_days", 7),
            save_to_disk=data.get("save_to_disk", True),
        )


@dataclass
class UISettings:
    """Admin UI settings."""

    language: str = "en"
    # Admin dashboard block layout. None means the built-in default layout.
    dashboard_layout: dict[str, Any] | None = None
    # Web UI color token overrides, {"light": {token: hex}, "dark": {...}}.
    # None means the stock colors.
    custom_theme: dict[str, dict[str, str]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "language": self.language,
            "dashboard_layout": self.dashboard_layout,
            "custom_theme": self.custom_theme,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UISettings:
        """Create from dictionary."""
        layout = data.get("dashboard_layout")
        theme = data.get("custom_theme")
        return cls(
            language=data.get("language", "en"),
            dashboard_layout=layout if isinstance(layout, dict) else None,
            custom_theme=theme if isinstance(theme, dict) else None,
        )


@dataclass
class UsageSettings:
    """Local usage history settings."""

    # Record hourly per-model serving aggregates to <base_path>/usage.sqlite3.
    # Turning this off stops recording; existing history is kept on disk.
    usage_history: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"usage_history": self.usage_history}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UsageSettings:
        """Create from dictionary."""
        return cls(usage_history=data.get("usage_history", True))


@dataclass
class ClaudeCodeSettings:
    """Claude Code integration settings."""

    # Mode: "cloud" = native claude.ai subscription, "local" = route through omlx.
    # Default is "cloud" so upgrades don't silently route traffic to omlx.
    mode: str = "cloud"
    opus_model: str | None = None
    sonnet_model: str | None = None
    haiku_model: str | None = None
    # When True, oMLX exposes derived Claude Desktop tier aliases
    # (claude-opus / claude-sonnet / claude-haiku)
    # that resolve at runtime to the configured tier models.
    desktop_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "mode": self.mode,
            "opus_model": self.opus_model,
            "sonnet_model": self.sonnet_model,
            "haiku_model": self.haiku_model,
            "desktop_enabled": self.desktop_enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClaudeCodeSettings:
        """Create from dictionary."""
        return cls(
            mode=data.get("mode", "cloud"),
            opus_model=data.get("opus_model"),
            sonnet_model=data.get("sonnet_model"),
            haiku_model=data.get("haiku_model"),
            desktop_enabled=data.get("desktop_enabled", False),
        )


@dataclass
class IntegrationSettings:
    """Other integrations settings."""

    codex_model: str | None = None
    opencode_model: str | None = None
    openclaw_model: str | None = None
    hermes_model: str | None = None
    pi_model: str | None = None
    omp_model: str | None = None
    vibe_model: str | None = None
    copilot_model: str | None = None
    dsh_model: str | None = None
    openclaw_tools_profile: str = "coding"
    markitdown_enabled: bool = True
    markitdown_expose_model: bool = False
    markitdown_max_file_size_mb: int = 25
    markitdown_max_files_per_request: int = 5
    markitdown_pdf_processing_engine: str = "markitdown"
    macos_say_enabled: bool = False
    # "ddgs" (all engines) | "ddgs_custom" | "duckduckgo" | "brave" | "searxng"
    web_search_provider: str = "ddgs"
    web_search_brave_api_key: str = ""
    web_search_searxng_url: str = ""
    web_search_ddgs_backends: str = ""  # comma-separated, used by ddgs_custom
    web_search_max_results: int = 3  # 1..10
    web_search_content_mode: str = "snippet"  # "snippet" | "full"
    web_search_content_truncate: bool = True
    web_search_content_max_chars: int = 20000
    # External engines: Splash (omlx/engine/splash.py). An empty path means
    # oMLX looks for an installed launcher itself.
    splash_path: str | None = None
    splash_kv_format: str = "int8"  # "int8" | "bf16" | "nvfp4"
    splash_activations: str = "bf16"  # "auto" | "bf16" (Splash 1.6.1+)
    splash_max_memory_gb: float | None = None  # None = what the ceiling leaves
    splash_ssd_cache_gb: float | None = None  # None = oMLX's SSD cache size
    splash_sparse_kv_memory_gb: float | None = None  # None = Splash's floor
    splash_ane_prefill: bool = True
    splash_max_concurrent_requests: int | None = None  # None = Splash's default
    splash_strict_thinking: bool = False
    splash_exact_cached_states: bool = False
    transformers_engine_enabled: bool = False
    latest_transformers_enabled: bool = False
    # Sushi (omlx/engine/sushi.py). Defaults are the recommended
    # Sushi-4bpw launch for a 96 GB+ Mac. None/"" leaves Sushi's own default.
    sushi_path: str | None = None
    sushi_ctx_size: int | None = 500000
    sushi_kv_quant: str = "8"  # "8" | "4" | "16" | "off"
    sushi_mtp: bool = True
    sushi_mtp_head_kv_quant: bool = True
    sushi_prefill_chunk: int | None = 2048
    sushi_max_tokens: int | None = 64000
    sushi_temperature: float | None = 1.0
    sushi_prefix_cache_disk: str | None = "20GB"
    sushi_prefix_cache_entries: int | None = 1
    sushi_prefix_cache_mem: str | None = None
    sushi_extra_args: str = ""  # appended to `sushi serve`, shell-quoted
    # --ssd-budget-gb for streamed packs; None = Sushi's own default
    sushi_ssd_budget_gb: float | None = None
    sushi_auto_install: bool = True  # download Sushi on first use
    sushi_auto_wired_limit: bool = True  # raise iogpu.wired_limit_mb (admin dialog)
    sushi_scan_models_dir: bool = True  # list ~/.sushi/models alongside oMLX's

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "codex_model": self.codex_model,
            "opencode_model": self.opencode_model,
            "openclaw_model": self.openclaw_model,
            "hermes_model": self.hermes_model,
            "pi_model": self.pi_model,
            "omp_model": self.omp_model,
            "vibe_model": self.vibe_model,
            "copilot_model": self.copilot_model,
            "dsh_model": self.dsh_model,
            "openclaw_tools_profile": self.openclaw_tools_profile,
            "markitdown_enabled": self.markitdown_enabled,
            "markitdown_expose_model": self.markitdown_expose_model,
            "markitdown_max_file_size_mb": self.markitdown_max_file_size_mb,
            "markitdown_max_files_per_request": self.markitdown_max_files_per_request,
            "markitdown_pdf_processing_engine": self.markitdown_pdf_processing_engine,
            "macos_say_enabled": self.macos_say_enabled,
            "web_search_provider": self.web_search_provider,
            "web_search_brave_api_key": self.web_search_brave_api_key,
            "web_search_searxng_url": self.web_search_searxng_url,
            "web_search_ddgs_backends": self.web_search_ddgs_backends,
            "web_search_max_results": self.web_search_max_results,
            "web_search_content_mode": self.web_search_content_mode,
            "web_search_content_truncate": self.web_search_content_truncate,
            "web_search_content_max_chars": self.web_search_content_max_chars,
            "splash_path": self.splash_path,
            "splash_kv_format": self.splash_kv_format,
            "splash_activations": self.splash_activations,
            "splash_max_memory_gb": self.splash_max_memory_gb,
            "splash_ssd_cache_gb": self.splash_ssd_cache_gb,
            "splash_sparse_kv_memory_gb": self.splash_sparse_kv_memory_gb,
            "splash_ane_prefill": self.splash_ane_prefill,
            "splash_max_concurrent_requests": self.splash_max_concurrent_requests,
            "splash_strict_thinking": self.splash_strict_thinking,
            "splash_exact_cached_states": self.splash_exact_cached_states,
            "transformers_engine_enabled": self.transformers_engine_enabled,
            "latest_transformers_enabled": self.latest_transformers_enabled,
            "sushi_path": self.sushi_path,
            "sushi_ctx_size": self.sushi_ctx_size,
            "sushi_kv_quant": self.sushi_kv_quant,
            "sushi_mtp": self.sushi_mtp,
            "sushi_mtp_head_kv_quant": self.sushi_mtp_head_kv_quant,
            "sushi_prefill_chunk": self.sushi_prefill_chunk,
            "sushi_max_tokens": self.sushi_max_tokens,
            "sushi_temperature": self.sushi_temperature,
            "sushi_prefix_cache_disk": self.sushi_prefix_cache_disk,
            "sushi_prefix_cache_entries": self.sushi_prefix_cache_entries,
            "sushi_prefix_cache_mem": self.sushi_prefix_cache_mem,
            "sushi_extra_args": self.sushi_extra_args,
            "sushi_ssd_budget_gb": self.sushi_ssd_budget_gb,
            "sushi_auto_install": self.sushi_auto_install,
            "sushi_auto_wired_limit": self.sushi_auto_wired_limit,
            "sushi_scan_models_dir": self.sushi_scan_models_dir,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntegrationSettings:
        """Create from dictionary."""
        return cls(
            codex_model=data.get("codex_model"),
            opencode_model=data.get("opencode_model"),
            openclaw_model=data.get("openclaw_model"),
            hermes_model=data.get("hermes_model"),
            pi_model=data.get("pi_model"),
            omp_model=data.get("omp_model"),
            vibe_model=data.get("vibe_model"),
            copilot_model=data.get("copilot_model"),
            dsh_model=data.get("dsh_model"),
            openclaw_tools_profile=data.get("openclaw_tools_profile", "coding"),
            markitdown_enabled=data.get("markitdown_enabled", True),
            markitdown_expose_model=data.get("markitdown_expose_model", False),
            markitdown_max_file_size_mb=data.get("markitdown_max_file_size_mb", 25),
            markitdown_max_files_per_request=data.get(
                "markitdown_max_files_per_request", 5
            ),
            markitdown_pdf_processing_engine=data.get(
                "markitdown_pdf_processing_engine", "markitdown"
            ),
            macos_say_enabled=bool(data.get("macos_say_enabled", False)),
            web_search_provider=data.get("web_search_provider", "ddgs"),
            web_search_brave_api_key=data.get("web_search_brave_api_key", ""),
            web_search_searxng_url=data.get("web_search_searxng_url", ""),
            web_search_ddgs_backends=data.get("web_search_ddgs_backends", ""),
            web_search_max_results=data.get("web_search_max_results", 3),
            web_search_content_mode=data.get("web_search_content_mode", "snippet"),
            web_search_content_truncate=data.get(
                "web_search_content_truncate", True
            ),
            web_search_content_max_chars=data.get(
                "web_search_content_max_chars", 20000
            ),
            splash_path=data.get("splash_path") or None,
            splash_kv_format=data.get("splash_kv_format", "int8"),
            splash_activations=data.get("splash_activations", "bf16"),
            splash_max_memory_gb=data.get("splash_max_memory_gb"),
            splash_ssd_cache_gb=data.get("splash_ssd_cache_gb"),
            splash_sparse_kv_memory_gb=data.get("splash_sparse_kv_memory_gb"),
            splash_ane_prefill=data.get("splash_ane_prefill", True),
            splash_max_concurrent_requests=data.get("splash_max_concurrent_requests"),
            splash_strict_thinking=data.get("splash_strict_thinking", False),
            splash_exact_cached_states=data.get("splash_exact_cached_states", False),
            transformers_engine_enabled=data.get("transformers_engine_enabled", False),
            latest_transformers_enabled=data.get("latest_transformers_enabled", False),
            sushi_path=data.get("sushi_path") or None,
            sushi_ctx_size=data.get("sushi_ctx_size", 500000),
            sushi_kv_quant=str(data.get("sushi_kv_quant", "8")),
            sushi_mtp=data.get("sushi_mtp", True),
            sushi_mtp_head_kv_quant=data.get("sushi_mtp_head_kv_quant", True),
            sushi_prefill_chunk=data.get("sushi_prefill_chunk", 2048),
            sushi_max_tokens=data.get("sushi_max_tokens", 64000),
            sushi_temperature=data.get("sushi_temperature", 1.0),
            sushi_prefix_cache_disk=data.get("sushi_prefix_cache_disk", "20GB"),
            sushi_prefix_cache_entries=data.get("sushi_prefix_cache_entries", 1),
            sushi_prefix_cache_mem=data.get("sushi_prefix_cache_mem") or None,
            sushi_extra_args=data.get("sushi_extra_args", "") or "",
            sushi_ssd_budget_gb=data.get("sushi_ssd_budget_gb"),
            sushi_auto_install=data.get("sushi_auto_install", True),
            sushi_auto_wired_limit=data.get("sushi_auto_wired_limit", True),
            sushi_scan_models_dir=data.get("sushi_scan_models_dir", True),
        )


_CREDENTIAL_SECTIONS = frozenset({"auth", "network", "huggingface", "modelscope"})


def _describe_setting_changes(
    before: dict[str, Any], after: dict[str, Any]
) -> list[str]:
    changes: list[str] = []
    for section, values in after.items():
        if not isinstance(values, dict):
            continue
        previous = before[section]
        for key, value in values.items():
            old = previous.get(key)
            if old == value:
                continue
            if section in _CREDENTIAL_SECTIONS:
                changes.append(f"{section}.{key}: (value hidden)")
            else:
                changes.append(f"{section}.{key}: {old!r} -> {value!r}")
    return changes


@dataclass
class GlobalSettings:
    """
    Global settings for oMLX.

    Combines all settings sections and provides methods for:
    - Loading from file with CLI/env overrides
    - Saving to file
    - Directory management
    - Validation
    """

    base_path: Path = field(default_factory=lambda: DEFAULT_BASE_PATH)
    server: ServerSettings = field(default_factory=ServerSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    scheduler: SchedulerSettings = field(default_factory=SchedulerSettings)
    cache: CacheSettings = field(default_factory=CacheSettings)
    auth: AuthSettings = field(default_factory=AuthSettings)
    mcp: MCPSettings = field(default_factory=MCPSettings)
    huggingface: HuggingFaceSettings = field(default_factory=HuggingFaceSettings)
    modelscope: ModelScopeSettings = field(default_factory=ModelScopeSettings)
    network: NetworkSettings = field(default_factory=NetworkSettings)
    tls: TLSSettings = field(default_factory=TLSSettings)
    sampling: SamplingSettings = field(default_factory=SamplingSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    claude_code: ClaudeCodeSettings = field(default_factory=ClaudeCodeSettings)
    integrations: IntegrationSettings = field(default_factory=IntegrationSettings)
    ui: UISettings = field(default_factory=UISettings)
    usage: UsageSettings = field(default_factory=UsageSettings)
    idle_timeout: ModelIdleTimeoutSettings = field(
        default_factory=ModelIdleTimeoutSettings
    )

    @classmethod
    def load(
        cls,
        base_path: str | Path | None = None,
        cli_args: Any | None = None,
    ) -> GlobalSettings:
        """
        Load settings with priority hierarchy: CLI > env > file > defaults.

        Args:
            base_path: Base directory for oMLX (default: resolved via
                OMLX_BASE_PATH env var, the macOS app's bootstrap file,
                then ~/.omlx).
            cli_args: Argparse namespace with CLI arguments.

        Returns:
            Loaded GlobalSettings instance.
        """
        # Resolve base path
        if base_path:
            resolved_base = Path(base_path).expanduser().resolve()
        else:
            resolved_base = resolve_default_base_path()

        # Start with defaults
        settings = cls(base_path=resolved_base)

        # Load from file if exists
        settings_file = resolved_base / "settings.json"
        if settings_file.exists():
            settings._load_from_file(settings_file)
            logger.debug(f"Loaded settings from {settings_file}")

        # Apply environment variable overrides
        settings._apply_env_overrides()

        # Apply CLI argument overrides
        if cli_args:
            settings._apply_cli_overrides(cli_args)

        return settings

    def _load_from_file(self, path: Path) -> None:
        """
        Load settings from a JSON file.

        Args:
            path: Path to the settings JSON file.
        """
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            # Check version for future migrations
            version = data.get("version", "1.0")
            if version != SETTINGS_VERSION:
                logger.info(
                    f"Settings file version {version} differs from "
                    f"current {SETTINGS_VERSION}, migrating..."
                )

            # Load each section
            if "server" in data:
                self.server = ServerSettings.from_dict(data["server"])
            if "model" in data:
                self.model = ModelSettings.from_dict(data["model"])
            if "memory" in data:
                self.memory = MemorySettings.from_dict(data["memory"])
            if "scheduler" in data:
                self.scheduler = SchedulerSettings.from_dict(data["scheduler"])
            if "cache" in data:
                self.cache = CacheSettings.from_dict(data["cache"])
            if "auth" in data:
                self.auth = AuthSettings.from_dict(data["auth"])
            if "mcp" in data:
                self.mcp = MCPSettings.from_dict(data["mcp"])
            if "huggingface" in data:
                self.huggingface = HuggingFaceSettings.from_dict(data["huggingface"])
            if "modelscope" in data:
                self.modelscope = ModelScopeSettings.from_dict(data["modelscope"])
            if "network" in data:
                self.network = NetworkSettings.from_dict(data["network"])
            if "tls" in data:
                self.tls = TLSSettings.from_dict(data["tls"])
            if "sampling" in data:
                self.sampling = SamplingSettings.from_dict(data["sampling"])
            if "logging" in data:
                self.logging = LoggingSettings.from_dict(data["logging"])
            if "claude_code" in data:
                self.claude_code = ClaudeCodeSettings.from_dict(data["claude_code"])
            if "integrations" in data:
                self.integrations = IntegrationSettings.from_dict(data["integrations"])
            if "ui" in data:
                self.ui = UISettings.from_dict(data["ui"])
            if "usage" in data:
                self.usage = UsageSettings.from_dict(data["usage"])
            if "idle_timeout" in data:
                self.idle_timeout = ModelIdleTimeoutSettings.from_dict(
                    data["idle_timeout"]
                )

        except json.JSONDecodeError as e:
            # A corrupt settings file silently reverting the server to
            # defaults is security-relevant (auth.api_key lives here), so
            # preserve the evidence and be loud instead of a debug-level shrug.
            backup = path.with_name(
                f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
            try:
                os.replace(path, backup)
                logger.error(
                    f"Settings file {path} is corrupt ({e}); moved it to "
                    f"{backup} and continuing with defaults. Restore it or "
                    "reconfigure, otherwise API-key auth may be disabled."
                )
            except OSError:
                logger.error(
                    f"Settings file {path} is corrupt ({e}) and could not be "
                    "moved aside; continuing with defaults."
                )
        except OSError as e:
            logger.warning(f"Failed to read settings file {path}: {e}")

    def _apply_env_overrides(self) -> None:
        """Apply OMLX_* environment variable overrides."""
        # Server settings
        if host := os.getenv("OMLX_HOST"):
            self.server.host = host
        if port := os.getenv("OMLX_PORT"):
            try:
                self.server.port = int(port)
            except ValueError:
                logger.warning(f"Invalid OMLX_PORT value: {port}")
        if log_level := os.getenv("OMLX_LOG_LEVEL"):
            self.server.log_level = log_level
        if preserve_mid_system_cache := os.getenv("OMLX_PRESERVE_MID_SYSTEM_CACHE"):
            self.server.preserve_mid_system_cache = (
                preserve_mid_system_cache.strip().lower() in {"1", "true", "yes", "on"}
            )
        if gpu_keep_warm := os.getenv("OMLX_GPU_KEEP_WARM_INTERVAL"):
            try:
                self.server.gpu_keep_warm_interval = float(gpu_keep_warm)
            except ValueError:
                logger.warning(
                    f"Invalid OMLX_GPU_KEEP_WARM_INTERVAL value: {gpu_keep_warm}"
                )
        if max_audio_upload_size := os.getenv("OMLX_MAX_AUDIO_UPLOAD_SIZE"):
            self.server.max_audio_upload_size = max_audio_upload_size
        if max_image_upload_size := (
            os.getenv("OMLX_MAX_IMAGE_UPLOAD_SIZE") or os.getenv("OMLX_MAX_IMAGE_BYTES")
        ):
            self.server.max_image_upload_size = max_image_upload_size
        if max_image_side_length := os.getenv("OMLX_MAX_IMAGE_SIDE_LENGTH"):
            try:
                self.server.max_image_side_length = int(max_image_side_length)
            except ValueError:
                logger.warning(
                    f"Invalid OMLX_MAX_IMAGE_SIDE_LENGTH value: {max_image_side_length}"
                )

        # Model settings
        if model_dir := os.getenv("OMLX_MODEL_DIR"):
            dirs = [d.strip() for d in model_dir.split(",") if d.strip()]
            self.model.model_dirs = dirs
            self.model.model_dir = dirs[0] if dirs else None
        # Scheduler settings
        max_concurrent = os.getenv("OMLX_MAX_CONCURRENT_REQUESTS") or os.getenv(
            "OMLX_MAX_NUM_SEQS"
        )
        if max_concurrent:
            try:
                self.scheduler.max_concurrent_requests = int(max_concurrent)
            except ValueError:
                logger.warning(
                    f"Invalid OMLX_MAX_CONCURRENT_REQUESTS value: {max_concurrent}"
                )
        if embedding_batch_size := os.getenv("OMLX_EMBEDDING_BATCH_SIZE"):
            try:
                self.scheduler.embedding_batch_size = int(embedding_batch_size)
            except ValueError:
                logger.warning(
                    f"Invalid OMLX_EMBEDDING_BATCH_SIZE value: {embedding_batch_size}"
                )

        # Cache settings
        if cache_enabled := os.getenv("OMLX_CACHE_ENABLED"):
            self.cache.enabled = cache_enabled.lower() in ("true", "1", "yes")
        if ssd_cache_dir := os.getenv("OMLX_SSD_CACHE_DIR"):
            self.cache.ssd_cache_dir = ssd_cache_dir
        if ssd_cache_max := os.getenv("OMLX_SSD_CACHE_MAX_SIZE"):
            self.cache.ssd_cache_max_size = ssd_cache_max
        if hot_cache_only := os.getenv("OMLX_HOT_CACHE_ONLY"):
            self.cache.hot_cache_only = hot_cache_only.lower() in ("true", "1", "yes")
        if hot_cache_wt := os.getenv("OMLX_HOT_CACHE_WRITE_THROUGH"):
            self.cache.hot_cache_write_through = hot_cache_wt.lower() in (
                "true",
                "1",
                "yes",
            )
        if gdn_storage := os.getenv("OMLX_GDN_SNAPSHOT_STORAGE"):
            try:
                self.cache.set_gdn_snapshot_storage(gdn_storage)
            except ValueError as exc:
                logger.warning(str(exc))
        elif gdn_ssd_split := os.getenv("OMLX_GDN_SSD_SPLIT_ENABLED"):
            self.cache.gdn_ssd_split_enabled = gdn_ssd_split.lower() in (
                "true",
                "1",
                "yes",
            )
        if gdn_ssd_pending_max := os.getenv("OMLX_GDN_SSD_PENDING_MAX_SIZE"):
            self.cache.gdn_ssd_pending_max_size = gdn_ssd_pending_max
        if gdn_sidecar_dtype := os.getenv("OMLX_GDN_SIDECAR_STATE_DTYPE"):
            self.cache.gdn_sidecar_state_dtype = gdn_sidecar_dtype.lower()
        if initial_blocks := os.getenv("OMLX_INITIAL_CACHE_BLOCKS"):
            try:
                self.cache.initial_cache_blocks = int(initial_blocks)
            except ValueError:
                logger.warning(
                    f"Invalid OMLX_INITIAL_CACHE_BLOCKS value: {initial_blocks}"
                )

        # Auth settings
        if api_key := os.getenv("OMLX_API_KEY"):
            self.auth.api_key = api_key

        # MCP settings
        if mcp_config := os.getenv("OMLX_MCP_CONFIG"):
            self.mcp.config_path = mcp_config

        # HuggingFace settings
        if hf_endpoint := os.getenv("OMLX_HF_ENDPOINT"):
            self.huggingface.endpoint = hf_endpoint
        if hf_cache_enabled := os.getenv("OMLX_HF_CACHE_ENABLED"):
            self.huggingface.hf_cache_enabled = hf_cache_enabled.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }

        # ModelScope settings
        if ms_endpoint := os.getenv("OMLX_MS_ENDPOINT"):
            self.modelscope.endpoint = ms_endpoint

        # Network settings
        if http_proxy := os.getenv("OMLX_HTTP_PROXY"):
            self.network.http_proxy = http_proxy
        if https_proxy := os.getenv("OMLX_HTTPS_PROXY"):
            self.network.https_proxy = https_proxy
        if no_proxy := os.getenv("OMLX_NO_PROXY"):
            self.network.no_proxy = no_proxy
        if ca_bundle := os.getenv("OMLX_CA_BUNDLE"):
            self.network.ca_bundle = ca_bundle

        # Logging settings
        if log_dir := os.getenv("OMLX_LOG_DIR"):
            self.logging.log_dir = log_dir
        if retention_days := os.getenv("OMLX_LOG_RETENTION_DAYS"):
            try:
                self.logging.retention_days = int(retention_days)
            except ValueError:
                logger.warning(f"Invalid OMLX_LOG_RETENTION_DAYS: {retention_days}")

        # Usage history settings
        if usage_history := os.getenv("OMLX_USAGE_HISTORY"):
            self.usage.usage_history = usage_history.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }

        # Integration settings
        if markitdown_enabled := os.getenv("OMLX_MARKITDOWN_ENABLED"):
            self.integrations.markitdown_enabled = (
                markitdown_enabled.strip().lower() in {"1", "true", "yes", "on"}
            )
        if markitdown_expose_model := os.getenv("OMLX_MARKITDOWN_EXPOSE_MODEL"):
            self.integrations.markitdown_expose_model = (
                markitdown_expose_model.strip().lower() in {"1", "true", "yes", "on"}
            )
        if markitdown_pdf_processing_engine := os.getenv(
            "OMLX_MARKITDOWN_PDF_PROCESSING_ENGINE"
        ):
            self.integrations.markitdown_pdf_processing_engine = (
                markitdown_pdf_processing_engine.strip() or "markitdown"
            )

    def _apply_cli_overrides(self, args: Any, *, include_api_key: bool = True) -> None:
        """
        Apply CLI argument overrides.

        Args:
            args: Argparse namespace with CLI arguments.
        """
        # Server settings
        if hasattr(args, "host") and args.host is not None:
            self.server.host = args.host
        if hasattr(args, "port") and args.port is not None:
            self.server.port = args.port
        if hasattr(args, "log_level") and args.log_level is not None:
            self.server.log_level = args.log_level
        if hasattr(args, "sse_keepalive_mode") and args.sse_keepalive_mode is not None:
            self.server.sse_keepalive_mode = args.sse_keepalive_mode
        if (
            hasattr(args, "max_audio_upload_size")
            and args.max_audio_upload_size is not None
        ):
            self.server.max_audio_upload_size = args.max_audio_upload_size
        if (
            hasattr(args, "max_image_upload_size")
            and args.max_image_upload_size is not None
        ):
            self.server.max_image_upload_size = args.max_image_upload_size
        if (
            hasattr(args, "max_image_side_length")
            and args.max_image_side_length is not None
        ):
            self.server.max_image_side_length = args.max_image_side_length

        # Model settings
        if hasattr(args, "model_dir") and args.model_dir is not None:
            dirs = [d.strip() for d in args.model_dir.split(",") if d.strip()]
            self.model.model_dirs = dirs
            self.model.model_dir = dirs[0] if dirs else None
        # Scheduler settings
        if (
            hasattr(args, "max_concurrent_requests")
            and args.max_concurrent_requests is not None
        ):
            self.scheduler.max_concurrent_requests = args.max_concurrent_requests
        if (
            hasattr(args, "embedding_batch_size")
            and args.embedding_batch_size is not None
        ):
            self.scheduler.embedding_batch_size = args.embedding_batch_size

        # Memory guard settings. Naming a tier or a ceiling on the command
        # line also turns the guard on. With a saved
        # ``prefill_memory_guard: false`` these flags used to be a silent
        # no-op — the enforcer reports a ceiling of 0 with the guard off, so
        # the tier the user asked for governed nothing.
        if hasattr(args, "memory_guard") and args.memory_guard is not None:
            if args.memory_guard == "off":
                self.memory.prefill_memory_guard = False
            else:
                self.memory.memory_guard_tier = args.memory_guard
                self.memory.prefill_memory_guard = True
        if hasattr(args, "memory_guard_gb") and args.memory_guard_gb is not None:
            self.memory.memory_guard_tier = "custom"
            self.memory.memory_guard_custom_ceiling_gb = float(args.memory_guard_gb)
            self.memory.prefill_memory_guard = True

        # Cache settings
        if hasattr(args, "cache_enabled") and args.cache_enabled is not None:
            self.cache.enabled = args.cache_enabled

        # ``paged_ssd_cache_*`` are the public CLI names. Keep the older
        # internal names as fallbacks for callers that still build a namespace
        # directly.
        paged_cache_dir = getattr(args, "paged_ssd_cache_dir", None)
        if paged_cache_dir is not None:
            self.cache.ssd_cache_dir = paged_cache_dir
            self.cache.enabled = True
        elif (cache_dir := getattr(args, "ssd_cache_dir", None)) is not None:
            self.cache.ssd_cache_dir = cache_dir

        cache_max_size = getattr(args, "paged_ssd_cache_max_size", None)
        if cache_max_size is None:
            cache_max_size = getattr(args, "ssd_cache_max_size", None)
        if cache_max_size is not None:
            self.cache.ssd_cache_max_size = cache_max_size

        if hasattr(args, "hot_cache_max_size") and args.hot_cache_max_size is not None:
            self.cache.hot_cache_max_size = args.hot_cache_max_size
        if getattr(args, "hot_cache_write_through", None) is not None:
            self.cache.hot_cache_write_through = bool(args.hot_cache_write_through)
        if (
            hasattr(args, "initial_cache_blocks")
            and args.initial_cache_blocks is not None
        ):
            self.cache.initial_cache_blocks = args.initial_cache_blocks
        if getattr(args, "no_cache", False):
            self.cache.enabled = False

        # Auth settings
        if include_api_key and hasattr(args, "api_key") and args.api_key is not None:
            self.auth.api_key = args.api_key

        # MCP settings
        if hasattr(args, "mcp_config") and args.mcp_config is not None:
            self.mcp.config_path = args.mcp_config

        # HuggingFace settings
        if hasattr(args, "hf_endpoint") and args.hf_endpoint is not None:
            self.huggingface.endpoint = args.hf_endpoint
        if hasattr(args, "hf_cache_enabled") and args.hf_cache_enabled is not None:
            self.huggingface.hf_cache_enabled = args.hf_cache_enabled

        # ModelScope settings
        if hasattr(args, "ms_endpoint") and args.ms_endpoint is not None:
            self.modelscope.endpoint = args.ms_endpoint

        # Network settings
        if hasattr(args, "http_proxy") and args.http_proxy is not None:
            self.network.http_proxy = args.http_proxy
        if hasattr(args, "https_proxy") and args.https_proxy is not None:
            self.network.https_proxy = args.https_proxy
        if hasattr(args, "no_proxy") and args.no_proxy is not None:
            self.network.no_proxy = args.no_proxy
        if hasattr(args, "ca_bundle") and args.ca_bundle is not None:
            self.network.ca_bundle = args.ca_bundle

        if hasattr(args, "tls_port") and args.tls_port is not None:
            self.tls.port = args.tls_port

        if hasattr(args, "tls_cert") and args.tls_cert is not None:
            self.tls.cert_file = normalize_tls_path(args.tls_cert)
            self.tls.enabled = True
        if hasattr(args, "tls_key") and args.tls_key is not None:
            self.tls.key_file = normalize_tls_path(args.tls_key)
            self.tls.enabled = True

    def get_hf_cache_dir(self) -> Path:
        """Return the standard HuggingFace Hub cache directory."""
        if hf_hub_cache := os.getenv("HF_HUB_CACHE"):
            return resolve_model_dir(hf_hub_cache)
        if hf_home := os.getenv("HF_HOME"):
            return resolve_model_dir(Path(hf_home) / "hub")
        return resolve_model_dir(Path.home() / ".cache" / "huggingface" / "hub")

    def get_effective_model_dirs(
        self, model_dirs: list[str] | None = None
    ) -> list[Path]:
        """Return model directories in discovery order, including HF cache."""
        if model_dirs is None:
            configured = self.model.get_model_dirs(self.base_path)
        elif model_dirs:
            configured = [resolve_model_dir(d) for d in model_dirs]
        else:
            configured = [self.base_path / "models"]
        effective: list[Path] = []
        seen: set[Path] = set()

        def add(path: Path, *, require_exists: bool = False) -> None:
            resolved = resolve_model_dir(path)
            try:
                if require_exists:
                    resolved.stat()
            except (FileNotFoundError, NotADirectoryError):
                return
            except OSError as e:
                if self.huggingface.unavailable_hf_cache_dir != resolved:
                    logger.warning(f"Hugging Face cache unavailable, skipping: {e}")
                self.huggingface.unavailable_hf_cache_dir = resolved
                return
            if resolved in seen:
                return
            seen.add(resolved)
            effective.append(resolved)

        if configured:
            add(configured[0])
        if self.huggingface.hf_cache_enabled:
            add(self.get_hf_cache_dir(), require_exists=True)
        for directory in configured[1:]:
            add(directory)
        if self.integrations.sushi_scan_models_dir:
            # Sushi packs downloaded the way Sushi's README says
            # (~/.sushi/models/<org>/<pack>) show up without extra setup.
            add(Path.home() / ".sushi" / "models", require_exists=True)

        return effective

    def save(self) -> None:
        """Save current settings to the settings file."""
        self.ensure_directories()

        data = {
            "version": SETTINGS_VERSION,
            "server": self.server.to_dict(),
            "model": self.model.to_dict(),
            "memory": self.memory.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "cache": self.cache.to_dict(),
            "auth": self.auth.to_dict(),
            "mcp": self.mcp.to_dict(),
            "huggingface": self.huggingface.to_dict(),
            "modelscope": self.modelscope.to_dict(),
            "network": self.network.to_dict(),
            "tls": self.tls.to_dict(),
            "sampling": self.sampling.to_dict(),
            "logging": self.logging.to_dict(),
            "claude_code": self.claude_code.to_dict(),
            "integrations": self.integrations.to_dict(),
            "ui": self.ui.to_dict(),
            "usage": self.usage.to_dict(),
            "idle_timeout": self.idle_timeout.to_dict(),
        }

        self._save_data(data)

    def ensure_inference_auth_setting(self) -> None:
        """Add the opt-in default without persisting runtime overrides."""
        path = self.base_path / "settings.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        auth = data.setdefault("auth", {})
        if "allow_unauthenticated_inference" in auth:
            return
        auth["allow_unauthenticated_inference"] = False
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._save_data(data)

    def save_setting(
        self, section: str, key: str, value: bool | int | float | str | None
    ) -> None:
        """Set and persist one saved value without persisting runtime overrides."""
        setattr(getattr(self, section), key, value)
        path = self.base_path / "settings.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data.setdefault(section, {})[key] = value
        self._save_data(data)

    def _save_data(self, data: dict[str, Any]) -> None:
        settings_file = self.base_path / "settings.json"
        # Write to a temp file and rename so a crash or a concurrent
        # writer can never leave a torn settings.json (same pattern as
        # ModelSettingsManager._save). The rename also carries the temp
        # file's 0o600 mode onto the destination. The temp name embeds the
        # pid: with a shared name, two processes saving at once interleave
        # inside the same temp file and the rename publishes the mix.
        temp_file = settings_file.with_name(
            f"{settings_file.name}.{os.getpid()}.tmp"
        )
        try:
            with os.fdopen(
                os.open(temp_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_file, settings_file)
            logger.info(f"Saved settings to {settings_file}")
        except OSError as e:
            logger.error(f"Failed to save settings to {settings_file}: {e}")
            temp_file.unlink(missing_ok=True)
            raise

    def save_cli_overrides(self, args: Any) -> list[str]:
        """Persist explicit non-secret CLI configuration without freezing env state."""
        persisted = type(self)(base_path=self.base_path)
        settings_file = self.base_path / "settings.json"
        if settings_file.exists():
            persisted._load_from_file(settings_file)
        before = persisted.to_dict()
        persisted._apply_cli_overrides(args, include_api_key=False)
        changes = _describe_setting_changes(before, persisted.to_dict())
        persisted.save()
        return changes

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        from .model_discovery import model_directory_access_error

        # Required directories - fatal if creation fails
        required = [
            self.base_path,
            self.logging.get_log_dir(self.base_path),
        ]

        for directory in required:
            if not directory.exists():
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    logger.debug(f"Created directory: {directory}")
                except OSError as e:
                    logger.error(f"Failed to create directory {directory}: {e}")
                    raise

        # SSD cache - turn the SSD cache off until restart when the configured
        # dir is unavailable. Writing to another disk could fill it unnoticed.
        cache_dir = self.cache.get_ssd_cache_dir(self.base_path)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            if cache_dir == self.base_path / "cache":
                logger.error(f"Failed to create directory {cache_dir}: {e}")
                raise
            if self.cache.unavailable_ssd_cache_dir != cache_dir:
                logger.warning(
                    f"SSD cache directory unavailable, SSD cache is off until "
                    f"restart: {cache_dir} ({e})"
                )
            self.cache.unavailable_ssd_cache_dir = cache_dir

        # Keep unavailable model dirs (e.g. disconnected external drive) in the
        # settings so discovery finds them again after reconnection.
        model_dirs = self.model.get_model_dirs(self.base_path)
        for directory in model_dirs:
            try:
                if create_model_dir(directory):
                    logger.debug(f"Created directory: {directory}")
            except OSError as e:
                logger.warning(
                    f"Model directory unavailable, skipping: {directory} ({e})"
                )
                continue

            access_error = model_directory_access_error(directory)
            if access_error is not None:
                logger.warning(f"Model directory unavailable, skipping: {access_error}")

        # Store resolved paths so they match what the admin API reports.
        self.model.model_dirs = [str(d) for d in model_dirs]
        self.model.model_dir = None

    def validate(self) -> list[str]:
        """
        Validate all settings.

        Returns:
            List of validation error messages (empty if valid).
        """
        errors = []

        if type(self.auth.allow_unauthenticated_inference) is not bool:
            errors.append("auth.allow_unauthenticated_inference must be a boolean")

        # Server validation
        if not 1 <= self.server.port <= 65535:
            errors.append(f"Invalid port: {self.server.port} (must be 1-65535)")
        if not 1 <= self.tls.port <= 65535:
            errors.append(f"Invalid TLS port: {self.tls.port} (must be 1-65535)")
        elif self.tls.enabled and self.tls.port == self.server.port:
            errors.append("TLS port must differ from the local HTTP port")

        from .utils.network import is_valid_bind_host, network_auth_error

        host_parts = (
            [
                host.strip()
                for host in self.server.host.split(",")
                if host.strip()
            ]
            if isinstance(self.server.host, str)
            else []
        )
        hosts_valid = bool(host_parts)
        if not host_parts:
            errors.append("Server host cannot be empty")
        else:
            for host in host_parts:
                if not is_valid_bind_host(host):
                    hosts_valid = False
                    errors.append(
                        f"Invalid host: {host!r} (must be a hostname or IP address)"
                    )

        if hosts_valid and (
            auth_error := network_auth_error(
                self.server.host,
                self.auth.api_key,
                self.auth.skip_api_key_verification,
            )
        ):
            errors.append(auth_error)

        valid_log_levels = {"trace", "debug", "info", "warning", "error", "critical"}
        if self.server.log_level.lower() not in valid_log_levels:
            errors.append(
                f"Invalid log_level: {self.server.log_level} "
                f"(must be one of {valid_log_levels})"
            )

        valid_keepalive_modes = {"chunk", "comment", "off"}
        if self.server.sse_keepalive_mode not in valid_keepalive_modes:
            errors.append(
                f"Invalid sse_keepalive_mode: {self.server.sse_keepalive_mode} "
                f"(must be one of {valid_keepalive_modes})"
            )

        try:
            audio_upload_size = parse_size(self.server.max_audio_upload_size)
            if audio_upload_size <= 0:
                errors.append("max_audio_upload_size must be positive")
        except (AttributeError, TypeError, ValueError) as e:
            errors.append(f"Invalid max_audio_upload_size: {e}")

        try:
            image_upload_size = parse_size(self.server.max_image_upload_size)
            if image_upload_size <= 0:
                errors.append("max_image_upload_size must be positive")
        except (AttributeError, TypeError, ValueError) as e:
            errors.append(f"Invalid max_image_upload_size: {e}")

        try:
            if parse_size(self.server.max_request_body_size) <= 0:
                errors.append("max_request_body_size must be positive")
        except (AttributeError, TypeError, ValueError) as e:
            errors.append(f"Invalid max_request_body_size: {e}")

        if self.server.max_image_side_length < 0:
            errors.append("max_image_side_length must be non-negative")
        if tls_error := tls_config_error(
            self.tls.enabled, self.tls.cert_file, self.tls.key_file
        ):
            errors.append(tls_error)
        if self.tls.enabled and self.server.distributed_inference_enabled:
            errors.append("TLS cannot be enabled together with distributed inference")
        if not math.isfinite(self.server.gpu_keep_warm_interval):
            errors.append("gpu_keep_warm_interval must be finite")
        if not math.isfinite(self.server.gpu_keep_warm_idle_window):
            errors.append("gpu_keep_warm_idle_window must be finite")

        # Memory guard tier validation
        if self.memory.memory_guard_tier not in VALID_MEMORY_GUARD_TIERS:
            errors.append(
                f"Invalid memory_guard_tier: {self.memory.memory_guard_tier} "
                f"(must be one of {sorted(VALID_MEMORY_GUARD_TIERS)})"
            )

        # Custom ceiling must be > 0 when tier == "custom"
        if (
            self.memory.memory_guard_tier == "custom"
            and self.memory.memory_guard_custom_ceiling_gb <= 0
        ):
            errors.append(
                "memory_guard_custom_ceiling_gb must be > 0 when "
                "memory_guard_tier is 'custom'"
            )

        if not 0.5 <= self.memory.prefill_safe_zone_ratio <= 0.99:
            errors.append(
                f"prefill_safe_zone_ratio must be in [0.5, 0.99], "
                f"got {self.memory.prefill_safe_zone_ratio}"
            )
        if not 1 <= self.memory.prefill_min_chunk_tokens <= 1024:
            errors.append(
                f"prefill_min_chunk_tokens must be in [1, 1024], "
                f"got {self.memory.prefill_min_chunk_tokens}"
            )

        # Scheduler validation
        if self.scheduler.max_concurrent_requests <= 0:
            errors.append(
                f"Invalid max_concurrent_requests: "
                f"{self.scheduler.max_concurrent_requests} (must be > 0)"
            )
        if self.scheduler.embedding_batch_size <= 0:
            errors.append(
                f"Invalid embedding_batch_size: "
                f"{self.scheduler.embedding_batch_size} (must be > 0)"
            )

        # Cache validation
        if self.cache.gdn_ssd_split_enabled is True and self.cache.hot_cache_only:
            errors.append(
                "gdn_ssd_split_enabled cannot be used with hot_cache_only"
            )

        try:
            gdn_pending_size = parse_size(self.cache.gdn_ssd_pending_max_size)
            if gdn_pending_size <= 0:
                errors.append("gdn_ssd_pending_max_size must be positive")
        except (AttributeError, TypeError, ValueError) as e:
            errors.append(f"Invalid gdn_ssd_pending_max_size: {e}")

        if self.cache.gdn_sidecar_state_dtype not in {
            "fp32",
            "bf16",
            "int8",
            "rht_int8",
            "rht_int16",
        }:
            errors.append(
                "gdn_sidecar_state_dtype must be one of: "
                "fp32, bf16, int8, rht_int8, rht_int16"
            )
        if not (
            self.cache.gdn_ssd_split_enabled is None
            or self.cache.gdn_ssd_split_enabled is True
            or self.cache.gdn_ssd_split_enabled is False
        ):
            errors.append(
                "gdn_snapshot_storage must be one of: "
                "auto, ssd_sidecar, embedded"
            )

        if self.cache.ssd_cache_max_size.lower() != "auto":
            try:
                size = parse_size(self.cache.ssd_cache_max_size)
                if size <= 0:
                    errors.append("ssd_cache_max_size must be positive")
            except ValueError as e:
                errors.append(f"Invalid ssd_cache_max_size: {e}")

        try:
            hot_cache_size = parse_size(self.cache.hot_cache_max_size)
            if hot_cache_size < 0:
                errors.append("hot_cache_max_size must be non-negative")
        except ValueError as e:
            if self.cache.hot_cache_max_size.strip().lower() == "auto":
                errors.append(
                    "Invalid hot_cache_max_size: 'auto' is not supported; "
                    "use '0' to disable or a size like '8GB'"
                )
            else:
                errors.append(f"Invalid hot_cache_max_size: {e}")

        if self.cache.initial_cache_blocks <= 0:
            errors.append(
                f"Invalid initial_cache_blocks: "
                f"{self.cache.initial_cache_blocks} (must be > 0)"
            )

        # Sampling validation
        if (
            self.sampling.max_context_window_policy is not None
            and self.sampling.max_context_window_policy <= 0
        ):
            errors.append(
                "Invalid sampling max_context_window_policy: "
                f"{self.sampling.max_context_window_policy} (must be > 0)"
            )
        if self.sampling.max_tokens <= 0:
            errors.append(
                f"Invalid sampling max_tokens: {self.sampling.max_tokens} (must be > 0)"
            )
        if not 0.0 <= self.sampling.temperature <= 2.0:
            errors.append(
                f"Invalid sampling temperature: {self.sampling.temperature} "
                "(must be 0.0-2.0)"
            )
        if not 0.0 <= self.sampling.top_p <= 1.0:
            errors.append(
                f"Invalid sampling top_p: {self.sampling.top_p} (must be 0.0-1.0)"
            )
        if self.sampling.top_k < 0:
            errors.append(
                f"Invalid sampling top_k: {self.sampling.top_k} (must be >= 0)"
            )

        # Claude Code validation
        valid_modes = {"local", "cloud"}
        if self.claude_code.mode not in valid_modes:
            errors.append(
                f"Invalid claude_code mode: '{self.claude_code.mode}' "
                f"(must be one of {sorted(valid_modes)})"
            )

        # Integration validation
        if self.integrations.markitdown_max_file_size_mb <= 0:
            errors.append("markitdown_max_file_size_mb must be > 0")
        if self.integrations.markitdown_max_files_per_request <= 0:
            errors.append("markitdown_max_files_per_request must be > 0")
        if not str(self.integrations.markitdown_pdf_processing_engine or "").strip():
            errors.append("markitdown_pdf_processing_engine must not be empty")
        if self.integrations.splash_kv_format not in SPLASH_KV_FORMATS:
            errors.append(
                f"splash_kv_format must be one of {sorted(SPLASH_KV_FORMATS)}"
            )
        if self.integrations.splash_activations not in SPLASH_ACTIVATIONS:
            errors.append(
                f"splash_activations must be one of {sorted(SPLASH_ACTIVATIONS)}"
            )
        memory = self.integrations.splash_max_memory_gb
        if memory is not None and memory <= 0:
            errors.append("splash_max_memory_gb must be > 0")
        ssd = self.integrations.splash_ssd_cache_gb
        if ssd is not None and ssd < 0:
            errors.append("splash_ssd_cache_gb must be >= 0")
        sparse_kv = self.integrations.splash_sparse_kv_memory_gb
        if sparse_kv is not None and sparse_kv <= 0:
            errors.append("splash_sparse_kv_memory_gb must be > 0")
        concurrent = self.integrations.splash_max_concurrent_requests
        if concurrent is not None and not (
            1 <= concurrent <= SPLASH_MAX_CONCURRENT_REQUESTS
        ):
            errors.append(
                "splash_max_concurrent_requests must be between 1 and "
                f"{SPLASH_MAX_CONCURRENT_REQUESTS}"
            )
        if self.integrations.sushi_kv_quant not in ("8", "4", "16", "off"):
            errors.append("sushi_kv_quant must be one of 8, 4, 16, off")
        budget = self.integrations.sushi_ssd_budget_gb
        if budget is not None and budget <= 0:
            errors.append("sushi_ssd_budget_gb must be > 0")
        if self.integrations.sushi_ctx_size is not None and (
            self.integrations.sushi_ctx_size <= 0
        ):
            errors.append("sushi_ctx_size must be > 0")

        # HuggingFace validation
        if self.huggingface.endpoint:
            endpoint = self.huggingface.endpoint.strip()
            if endpoint and not endpoint.startswith(("http://", "https://")):
                errors.append(
                    f"Invalid huggingface endpoint: '{endpoint}' "
                    "(must start with http:// or https://)"
                )

        # ModelScope validation
        if self.modelscope.endpoint:
            endpoint = self.modelscope.endpoint.strip()
            if endpoint and not endpoint.startswith(("http://", "https://")):
                errors.append(
                    f"Invalid modelscope endpoint: '{endpoint}' "
                    "(must start with http:// or https://)"
                )

        # Network proxy validation
        if self.network.http_proxy:
            proxy = self.network.http_proxy.strip()
            if proxy and not proxy.startswith(("http://", "https://")):
                errors.append(
                    f"Invalid http_proxy: '{proxy}' "
                    "(must start with http:// or https://)"
                )
        if self.network.https_proxy:
            proxy = self.network.https_proxy.strip()
            if proxy and not proxy.startswith(("http://", "https://")):
                errors.append(
                    f"Invalid https_proxy: '{proxy}' "
                    "(must start with http:// or https://)"
                )

        return errors

    def to_scheduler_config(self) -> SchedulerConfig:
        """
        Convert settings to SchedulerConfig for engine initialization.

        Returns:
            SchedulerConfig instance with values from settings.
        """
        from .scheduler import SchedulerConfig

        # Always resolve ssd_dir so the scheduler can initialize PagedSSDCacheManager.
        # When hot_cache_only=True, PagedSSDCacheManager skips directory init and
        # the writer thread internally — the dir is not used for disk I/O.
        ssd_dir = (
            self.cache.get_ssd_cache_dir(self.base_path)
            if self.cache.enabled and not self.cache.is_ssd_cache_dir_unavailable()
            else None
        )

        return SchedulerConfig(
            max_num_seqs=self.scheduler.max_concurrent_requests,
            completion_batch_size=self.scheduler.max_concurrent_requests,
            embedding_batch_size=self.scheduler.embedding_batch_size,
            chunked_prefill=self.scheduler.chunked_prefill,
            prefill_speed_priority=(self.scheduler.prefill_priority == "speed"),
            decode_fairness=self.scheduler.decode_fairness,
            adaptive_decode_share=self.scheduler.concurrent_priority == "balanced",
            initial_cache_blocks=self.cache.initial_cache_blocks,
            paged_ssd_cache_dir=str(ssd_dir) if ssd_dir else None,
            hot_cache_only=self.cache.hot_cache_only,
            cache_compression=self.cache.cache_compression,
            paged_ssd_cache_max_size=self.cache.get_ssd_cache_max_size_bytes(
                self.base_path
            ),
            paged_ssd_cache_auto_size=self.cache.ssd_cache_max_size.lower() == "auto",
            hot_cache_max_size=self.cache.get_hot_cache_max_size_bytes(),
            hot_cache_write_through=self.cache.hot_cache_write_through,
            gdn_ssd_split_enabled=self.cache.get_gdn_ssd_split_enabled(),
            gdn_ssd_pending_max_bytes=parse_size(
                self.cache.gdn_ssd_pending_max_size
            ),
            gdn_sidecar_state_dtype=self.cache.gdn_sidecar_state_dtype,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert all settings to a dictionary."""
        return {
            "version": SETTINGS_VERSION,
            "base_path": str(self.base_path),
            "server": self.server.to_dict(),
            "model": self.model.to_dict(),
            "memory": self.memory.to_dict(),
            "scheduler": self.scheduler.to_dict(),
            "cache": self.cache.to_dict(),
            "auth": self.auth.to_dict(),
            "mcp": self.mcp.to_dict(),
            "huggingface": self.huggingface.to_dict(),
            "modelscope": self.modelscope.to_dict(),
            "network": self.network.to_dict(),
            "tls": self.tls.to_dict(),
            "sampling": self.sampling.to_dict(),
            "logging": self.logging.to_dict(),
            "claude_code": self.claude_code.to_dict(),
            "integrations": self.integrations.to_dict(),
            "ui": self.ui.to_dict(),
            "usage": self.usage.to_dict(),
            "idle_timeout": self.idle_timeout.to_dict(),
        }


# Global singleton instance
_global_settings: GlobalSettings | None = None


def get_settings() -> GlobalSettings:
    """
    Get the global settings instance.

    Returns:
        The global GlobalSettings instance.

    Raises:
        RuntimeError: If settings have not been initialized.
    """
    global _global_settings
    if _global_settings is None:
        raise RuntimeError("Settings not initialized. Call init_settings() first.")
    return _global_settings


def init_settings(
    base_path: str | Path | None = None,
    cli_args: Any | None = None,
) -> GlobalSettings:
    """
    Initialize global settings (call once at startup).

    Args:
        base_path: Base directory for oMLX (default: resolved via
                OMLX_BASE_PATH env var, the macOS app's bootstrap file,
                then ~/.omlx).
        cli_args: Argparse namespace with CLI arguments.

    Returns:
        The initialized GlobalSettings instance.
    """
    global _global_settings
    _global_settings = GlobalSettings.load(base_path=base_path, cli_args=cli_args)
    logger.info(f"Initialized settings with base_path: {_global_settings.base_path}")
    return _global_settings


def reset_settings() -> None:
    """
    Reset global settings (primarily for testing).

    This clears the global singleton, allowing init_settings to be called again.
    """
    global _global_settings
    _global_settings = None
