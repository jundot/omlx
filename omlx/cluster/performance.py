# SPDX-License-Identifier: Apache-2.0
"""Typed performance inputs and execution profiles for distributed inference."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from typing import Any, Literal

from ..model_settings import MAX_LIGHTNING_MTP_DRAFT_TOKENS

ExecutionProfileName = Literal["interactive", "balanced", "throughput"]
NANO_OPTIONS = ("nano_streaming", "nano_priority", "nano_prediction")
NANO_PREDICTION_OPTIONS = ("nano_input_residency", "nano_cache_only", "nano_reuse_first")
NANO_MAX_CONTEXT = 65_664

_MAX_RATE = 1e18
_MAX_LATENCY_SECONDS = 60.0
_MAX_CONNECTIONS_PER_IP = 32
_GIB = 1024**3


def _finite_rate(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite positive number") from exc
    if not math.isfinite(result) or not 0 < result <= _MAX_RATE:
        raise ValueError(f"{label} must be a finite positive number")
    return result


def _finite_latency(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite non-negative number") from exc
    if not math.isfinite(result) or result < 0 or result > _MAX_LATENCY_SECONDS:
        raise ValueError(f"{label} must be a finite non-negative number")
    return result


@dataclass(frozen=True)
class NodePerformanceProfile:
    """Bounded synthetic compute and collective measurements for one rank.

    The compute rates are deliberately expressed as effective model-weight
    bytes per second. They are calibration signals for relative partitioning,
    not promises about end-to-end model throughput.
    """

    node_id: str
    rank: int
    decode_weight_bytes_per_second: float
    prefill_weight_bytes_per_second: float
    collective_latency_seconds: float
    collective_bandwidth_bytes_per_second: float
    backend: str
    measured_at: str
    samples: int
    source: str = "synthetic_mlx_probe"

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("performance profile node_id is required")
        if self.rank < 0:
            raise ValueError("performance profile rank must be non-negative")
        if self.backend not in {"ring", "jaccl", "jaccl-ring"}:
            raise ValueError("performance profile backend is invalid")
        if not self.measured_at:
            raise ValueError("performance profile measured_at is required")
        if not 1 <= self.samples <= 10_000:
            raise ValueError("performance profile samples are out of range")
        if self.source != "synthetic_mlx_probe":
            raise ValueError("performance profile source is unsupported")
        object.__setattr__(
            self,
            "decode_weight_bytes_per_second",
            _finite_rate(
                self.decode_weight_bytes_per_second,
                "decode weight rate",
            ),
        )
        object.__setattr__(
            self,
            "prefill_weight_bytes_per_second",
            _finite_rate(
                self.prefill_weight_bytes_per_second,
                "prefill weight rate",
            ),
        )
        object.__setattr__(
            self,
            "collective_latency_seconds",
            _finite_latency(
                self.collective_latency_seconds,
                "collective latency",
            ),
        )
        object.__setattr__(
            self,
            "collective_bandwidth_bytes_per_second",
            _finite_rate(
                self.collective_bandwidth_bytes_per_second,
                "collective bandwidth",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "rank": self.rank,
            "decode_weight_bytes_per_second": self.decode_weight_bytes_per_second,
            "prefill_weight_bytes_per_second": self.prefill_weight_bytes_per_second,
            "collective_latency_seconds": self.collective_latency_seconds,
            "collective_bandwidth_bytes_per_second": (
                self.collective_bandwidth_bytes_per_second
            ),
            "backend": self.backend,
            "measured_at": self.measured_at,
            "samples": self.samples,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NodePerformanceProfile:
        if not isinstance(payload, dict):
            raise ValueError("performance profile must be an object")
        try:
            return cls(
                node_id=str(payload["node_id"]),
                rank=int(payload["rank"]),
                decode_weight_bytes_per_second=payload[
                    "decode_weight_bytes_per_second"
                ],
                prefill_weight_bytes_per_second=payload[
                    "prefill_weight_bytes_per_second"
                ],
                collective_latency_seconds=payload["collective_latency_seconds"],
                collective_bandwidth_bytes_per_second=payload[
                    "collective_bandwidth_bytes_per_second"
                ],
                backend=str(payload["backend"]),
                measured_at=str(payload["measured_at"]),
                samples=int(payload["samples"]),
                source=str(payload.get("source", "synthetic_mlx_probe")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and not isinstance(exc, KeyError):
                raise
            raise ValueError("performance profile is missing required fields") from exc


@dataclass(frozen=True)
class ExecutionSettings:
    """Resolved worker controls stored with a cluster deployment."""

    profile: ExecutionProfileName = "balanced"
    auto_tune: bool = True
    decode_concurrency: int = 8
    prompt_concurrency: int = 4
    prefill_step_size: int = 2048
    prompt_cache_size: int = 8
    prompt_cache_bytes: int | None = None
    max_kv_size: int | None = None
    pipeline_microbatch_size: int = 4
    cache_affinity: bool = True
    # Snapshot the prompt cache to SSD at prefill boundaries so a model whose
    # per-layer state cannot be sliced (rotating window, gated-delta-net) still
    # reuses a long prefix across requests instead of recomputing it.
    prompt_cache_ssd: bool = True
    prompt_cache_ssd_max_bytes: int = 20 * 1024**3
    sampling_rank_only: bool = True
    async_overlap: bool = True
    ring_connections_per_ip: int = 2
    tuning_reason: str = "balanced profile defaults"
    # Lightning MTP. Rank zero drafts and decides; the plan reserves the head
    # there. A depth of 0 keeps the model family's default.
    mtp: bool = False
    mtp_depth: int = 0
    mtp_fixed_depth: bool = False
    # The model's DeepSeek V4.1 prefill paths. Tensor-parallel ranks load with
    # them; pipeline stages keep the plain prefill.
    ced_prefill: bool = False
    a8_prefill: bool = False
    a8_prefill_min_tokens: int = 128
    nano_streaming: bool = False
    nano_priority: bool = False
    nano_prediction: bool = False
    nano_draft_4bit: bool = False
    nano_prefix_tokens: int = 0
    nano_prefix_sha256: str = ""
    nano_cache_mib: int = 384
    nano_cache_ttl_s: int = 300
    nano_reserve_mib: int = 2048
    nano_input_residency: bool = False
    nano_cache_only: bool = False
    nano_reuse_first: bool = False

    @property
    def nano_session(self) -> bool:
        return bool(self.nano_prefix_tokens) or any(
            getattr(self, key) for key in NANO_OPTIONS
        )

    @property
    def nano_options(self) -> tuple[str, ...]:
        """Bind the enabled settings to the placement the operator approves."""
        options = [key for key in NANO_OPTIONS if getattr(self, key)]
        if self.nano_draft_4bit:
            options.append("nano_draft_4bit")
        options.extend(key for key in NANO_PREDICTION_OPTIONS if getattr(self, key))
        if self.nano_prefix_tokens:
            options.extend(
                f"{key}={getattr(self, key)}"
                for key, default in NANO_DEFAULTS.items()
                if not isinstance(default, bool)
            )
        return tuple(options)

    def __post_init__(self) -> None:
        for key in (*NANO_OPTIONS, "nano_draft_4bit", *NANO_PREDICTION_OPTIONS):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.nano_draft_4bit and not self.nano_prediction:
            raise ValueError("The 4-bit draft table requires Nano prediction")
        for key in NANO_PREDICTION_OPTIONS:
            if getattr(self, key) and not self.nano_prediction:
                raise ValueError(f"{key} requires Nano prediction")
        for key, minimum, maximum in (
            ("nano_prefix_tokens", 0, 65_408),
            ("nano_cache_mib", 1, 768),
            ("nano_cache_ttl_s", 1, 3600),
            ("nano_reserve_mib", 2048, 8192),
        ):
            value = getattr(self, key)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer from {minimum} to {maximum}")
        if self.nano_prefix_tokens % 128:
            raise ValueError("nano_prefix_tokens must be a multiple of 128")
        if self.nano_prefix_tokens:
            if not isinstance(self.nano_prefix_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", self.nano_prefix_sha256
            ):
                raise ValueError("nano_prefix_sha256 must be a lowercase SHA-256 digest")
        elif self.nano_prefix_sha256 != "":
            raise ValueError("nano_prefix_sha256 requires a nonzero prefix length")
        if self.nano_session and self.mtp:
            raise ValueError("Nano sessions cannot use Lightning MTP")
        if self.profile not in {"interactive", "balanced", "throughput"}:
            raise ValueError("execution profile is invalid")
        for name in (
            "decode_concurrency",
            "prompt_concurrency",
            "prefill_step_size",
            "prompt_cache_size",
            "pipeline_microbatch_size",
            "ring_connections_per_ip",
            "prompt_cache_ssd_max_bytes",
            "a8_prefill_min_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.prompt_concurrency > self.decode_concurrency:
            raise ValueError("prompt concurrency cannot exceed decode concurrency")
        if self.pipeline_microbatch_size > self.decode_concurrency:
            raise ValueError(
                "pipeline microbatch size cannot exceed decode concurrency"
            )
        if self.ring_connections_per_ip > _MAX_CONNECTIONS_PER_IP:
            raise ValueError(
                f"ring connections per IP cannot exceed {_MAX_CONNECTIONS_PER_IP}"
            )
        for name in ("prompt_cache_bytes", "max_kv_size"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer when set")
        if not isinstance(self.tuning_reason, str) or not self.tuning_reason:
            raise ValueError("tuning_reason is required")
        if (
            not isinstance(self.mtp_depth, int)
            or isinstance(self.mtp_depth, bool)
            or not 0 <= self.mtp_depth <= MAX_LIGHTNING_MTP_DRAFT_TOKENS
        ):
            raise ValueError(
                "mtp_depth must be an integer from 0 to "
                f"{MAX_LIGHTNING_MTP_DRAFT_TOKENS}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "auto_tune": self.auto_tune,
            "decode_concurrency": self.decode_concurrency,
            "prompt_concurrency": self.prompt_concurrency,
            "prefill_step_size": self.prefill_step_size,
            "prompt_cache_size": self.prompt_cache_size,
            "prompt_cache_bytes": self.prompt_cache_bytes,
            "max_kv_size": self.max_kv_size,
            "pipeline_microbatch_size": self.pipeline_microbatch_size,
            "cache_affinity": self.cache_affinity,
            "prompt_cache_ssd": self.prompt_cache_ssd,
            "prompt_cache_ssd_max_bytes": self.prompt_cache_ssd_max_bytes,
            "sampling_rank_only": self.sampling_rank_only,
            "async_overlap": self.async_overlap,
            "ring_connections_per_ip": self.ring_connections_per_ip,
            "tuning_reason": self.tuning_reason,
            "mtp": self.mtp,
            "mtp_depth": self.mtp_depth,
            "mtp_fixed_depth": self.mtp_fixed_depth,
            "ced_prefill": self.ced_prefill,
            "a8_prefill": self.a8_prefill,
            "a8_prefill_min_tokens": self.a8_prefill_min_tokens,
            **nano_values(self),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> ExecutionSettings:
        if payload is None:
            return execution_profile("balanced")
        if not isinstance(payload, dict):
            raise ValueError("execution settings must be an object")
        profile = payload.get("profile", "balanced")
        if profile not in {"interactive", "balanced", "throughput"}:
            raise ValueError("execution profile is invalid")
        defaults = execution_profile(profile)
        values = defaults.to_dict()
        for key in values.keys() | NANO_DEFAULTS.keys():
            if key in payload:
                values[key] = payload[key]
        try:
            return cls(**values)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError("execution settings contain an invalid field") from exc


NANO_DEFAULTS = {
    field.name: field.default
    for field in fields(ExecutionSettings)
    if field.name.startswith("nano_")
}


def nano_values(source: object) -> dict[str, bool | int | str]:
    """Send an active cache's exact limits, preserving legacy payloads otherwise."""
    caching = bool(getattr(source, "nano_prefix_tokens", 0))
    return {
        key: getattr(source, key, default)
        for key, default in NANO_DEFAULTS.items()
        if key in NANO_OPTIONS
        or (caching and not isinstance(default, bool))
        or getattr(source, key, default) != default
    }


def execution_profile(
    profile: ExecutionProfileName,
    *,
    auto_tune: bool = True,
    sampling_rank_only: bool = True,
) -> ExecutionSettings:
    """Return conservative presets which the headroom tuner may reduce."""

    presets: dict[ExecutionProfileName, dict[str, Any]] = {
        "interactive": {
            "decode_concurrency": 4,
            "prompt_concurrency": 2,
            "prefill_step_size": 1024,
            "prompt_cache_size": 4,
            "pipeline_microbatch_size": 2,
            "ring_connections_per_ip": 1,
        },
        "balanced": {
            "decode_concurrency": 8,
            "prompt_concurrency": 4,
            "prefill_step_size": 2048,
            "prompt_cache_size": 8,
            "pipeline_microbatch_size": 4,
            "ring_connections_per_ip": 2,
        },
        "throughput": {
            "decode_concurrency": 16,
            "prompt_concurrency": 8,
            "prefill_step_size": 4096,
            "prompt_cache_size": 16,
            "pipeline_microbatch_size": 8,
            "ring_connections_per_ip": 4,
        },
    }
    if profile not in presets:
        raise ValueError("execution profile is invalid")
    return ExecutionSettings(
        profile=profile,
        auto_tune=auto_tune,
        sampling_rank_only=sampling_rank_only,
        tuning_reason=f"{profile} profile defaults",
        **presets[profile],
    )


def tune_execution_settings(
    settings: ExecutionSettings,
    assignments: Sequence[Any],
    *,
    backend: str,
) -> ExecutionSettings:
    """Bound concurrency while keeping distributed prompt caches coherent.

    MLX-LM's prompt cache evicts independently on every rank. A byte limit
    crosses its threshold at different requests on unequal pipeline stages, so
    the ranks keep different prefixes and every lookup that disagrees falls
    back to a full prefill on all ranks. Byte-based eviction therefore stays
    disabled, even when the user turns off the other automatic tuning.

    Count-based eviction follows request order, which is the same on every
    rank. Agent traffic needs several entries, or a title or sub-agent request
    evicts the conversation prefix, so headroom caps the count.
    """

    if not settings.auto_tune or not assignments:
        return replace(
            settings,
            prompt_cache_bytes=None,
            tuning_reason=(
                f"{settings.tuning_reason}; prompt cache byte budget disabled"
            ),
        )
    minimum_headroom = min(
        max(0, int(getattr(item, "headroom_bytes", 0))) for item in assignments
    )
    if minimum_headroom < 4 * _GIB:
        caps = (2, 1, 512, 2, 1)
        tier = "critical headroom"
    elif minimum_headroom < 8 * _GIB:
        caps = (4, 2, 1024, 4, 2)
        tier = "low headroom"
    elif minimum_headroom < 16 * _GIB:
        caps = (8, 4, 2048, 8, 4)
        tier = "moderate headroom"
    else:
        caps = (
            settings.decode_concurrency,
            settings.prompt_concurrency,
            settings.prefill_step_size,
            settings.prompt_cache_size,
            settings.pipeline_microbatch_size,
        )
        tier = "ample headroom"

    decode = min(settings.decode_concurrency, caps[0])
    prompt = min(settings.prompt_concurrency, caps[1], decode)
    prefill = min(settings.prefill_step_size, caps[2])
    microbatch = min(settings.pipeline_microbatch_size, caps[4], decode)
    connections = settings.ring_connections_per_ip if backend == "ring" else 1
    return replace(
        settings,
        decode_concurrency=decode,
        prompt_concurrency=prompt,
        prefill_step_size=prefill,
        prompt_cache_size=min(settings.prompt_cache_size, caps[3]),
        prompt_cache_bytes=None,
        pipeline_microbatch_size=microbatch,
        ring_connections_per_ip=connections,
        tuning_reason=(
            f"{settings.profile} profile auto-tuned for {tier}; "
            f"minimum stage headroom {minimum_headroom / _GIB:.2f} GB; "
            "prompt cache byte budget disabled"
        ),
    )


def performance_profiles_from_records(
    records: Sequence[dict[str, Any]],
    *,
    node_ids: Sequence[str],
    backend: str,
) -> tuple[NodePerformanceProfile, ...]:
    """Validate one benchmark record per rank and bind it to trusted node IDs."""

    by_rank: dict[int, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or record.get("type") != "performance_result":
            continue
        rank = record.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank in by_rank:
            raise ValueError("performance probe returned duplicate or invalid ranks")
        by_rank[rank] = record
    if set(by_rank) != set(range(len(node_ids))):
        raise ValueError("performance probe did not return every cluster rank")
    profiles = []
    for rank, node_id in enumerate(node_ids):
        record = by_rank[rank]
        profiles.append(
            NodePerformanceProfile(
                node_id=node_id,
                rank=rank,
                decode_weight_bytes_per_second=record.get(
                    "decode_weight_bytes_per_second"
                ),
                prefill_weight_bytes_per_second=record.get(
                    "prefill_weight_bytes_per_second"
                ),
                collective_latency_seconds=record.get("collective_latency_seconds"),
                collective_bandwidth_bytes_per_second=record.get(
                    "collective_bandwidth_bytes_per_second"
                ),
                backend=backend,
                measured_at=str(
                    record.get("measured_at") or datetime.now(UTC).isoformat()
                ),
                samples=int(record.get("samples", 1)),
            )
        )
    return tuple(profiles)
