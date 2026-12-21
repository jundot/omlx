# SPDX-License-Identifier: Apache-2.0
"""Evaluate Qwen and K2 hardware allocations without changing saved settings.

For Qwen, exploratory points run against one representative real MLP and GDN layer.
Their heterogeneous ANE widths are packed into a small temporary procedure
bank, so only the predicted winner is eagerly compiled across the full model.
Persisted model settings are never changed by a tuning run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import statistics
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, field_validator

from ..utils import hardware
from .benchmark import (
    BenchmarkContextProfile,
    _generate_prompt,
    _pin_speed_priority,
    _restore_speed_priority,
    _run_single_test,
)

logger = logging.getLogger(__name__)

_runs: dict[str, ANETuningRun] = {}
_GPU_SLOT = 0
_GATE_SLOT = 1
_DOWN_SLOT = 2
_GDN_SLOT = 3
_VERIFY_SLOT = 4
_REFINE_SLOT = 5


class ANETuningRequest(BaseModel):
    model_id: str
    backend: Literal["qwen", "k2", "mistral5", "qwen4", "glimmer"] = "qwen"
    sequence_length: int = 2048
    repeats: int = 2
    allow_cpu: bool = True
    allow_cpu_gate: bool = True
    allow_cpu_down: bool = True
    allow_ane_gdn: bool = True
    allow_cpu_gdn: bool = True
    allow_cpu_shared_resource: bool = True
    allow_causal_pipeline: bool = True

    @field_validator("sequence_length")
    @classmethod
    def validate_sequence_length(cls, value: int) -> int:
        if value < 1024 or value % 64:
            raise ValueError("sequence_length must be a multiple of 64 >= 1024")
        return value

    @field_validator("repeats")
    @classmethod
    def validate_repeats(cls, value: int) -> int:
        if value < 1 or value > 5:
            raise ValueError("repeats must be between 1 and 5")
        return value


@dataclass(frozen=True)
class _Candidate:
    label: str
    enabled: bool
    mlp_fraction: float | None = None
    gdn_enabled: bool = False
    gdn_fraction: float | None = None
    cpu_enabled: bool = False
    cpu_fraction: float | None = None
    cpu_down_fraction: float | None = None
    cpu_gdn_fraction: float | None = None
    fused_down: bool = False
    cpu_threads: int | None = None
    stage: str = "verification"
    backend: str = "qwen"
    shared_fraction: float = 1.0
    causal_pipeline: bool = False
    attn_mlp_fraction: float | None = None
    attn_q_gate: bool = False


@dataclass(frozen=True)
class _CalibrationChoice:
    mlp_fraction: float
    cpu_fraction: float
    cpu_down_fraction: float
    gdn_enabled: bool
    gdn_fraction: float | None
    cpu_enabled: bool
    cpu_threads: int
    cpu_shared_resource: bool
    cpu_gdn_fraction: float = 0.0
    fused_down: bool = False
    causal_pipeline: bool = False
    attn_mlp_fraction: float | None = None
    attn_q_gate: bool = False
    alternate_mlp_fraction: float | None = None
    alternate_cpu_fraction: float | None = None
    alternate_cpu_down_fraction: float = 0.0
    alternate_cpu_threads: int | None = None
    alternate_gdn_fraction: float | None = None
    alternate_cpu_gdn_fraction: float | None = None
    alternate_fused_down: bool | None = None
    alternate_causal_pipeline: bool | None = None
    alternate_attn_mlp_fraction: float | None = None
    alternate_attn_q_gate: bool | None = None
    alternate_reason: str | None = None


@dataclass
class ANETuningRun:
    tuning_id: str
    request: ANETuningRequest
    status: str = "running"
    phase: str = "preparing"
    message: str = "Preparing tuner…"
    current: int = 0
    total: int = 0
    results: list[dict[str, Any]] = field(default_factory=list)
    fractions: list[float] = field(default_factory=list)
    recommendation: dict[str, Any] | None = None
    evaluation_prompts: dict[str, list[list[int]]] = field(default_factory=dict, repr=False)
    error_message: str = ""
    termination_reason: str = ""
    # Smallest gdn_fraction whose aligned ANE slice covers the z projection
    # on the calibrated checkpoint; None when GDN is absent (issue #2899).
    gdn_floor: float | None = None
    task: asyncio.Task | None = None
    created_at: float = field(default_factory=time.time)
    deadline: float | None = None
    _cancel_calibration: threading.Event = field(default_factory=threading.Event, repr=False)


class _CalibrationCancelled(Exception):
    pass


def _check_calibration_cancelled(run: ANETuningRun) -> None:
    if run._cancel_calibration.is_set():
        raise _CalibrationCancelled


class _K2BudgetExpired(Exception):
    pass


def _check_k2_budget(run):
    if run.deadline is not None and time.monotonic() >= run.deadline:
        raise _K2BudgetExpired


def _fraction_grid() -> list[float]:
    """ANE widths worth compiling into the representative calibration bank."""
    try:
        from ..custom_kernels.nax import is_nax_available

        if is_nax_available():
            return [0.15, 0.25, 0.35, 0.45, 0.53]
    except Exception:
        pass
    return [0.40, 0.45, 0.50, 0.53, 0.60]


def _cpu_fraction_grid() -> list[float]:
    return [0.0, 0.05, 0.10, 0.125, 0.135, 0.15, 0.20, 0.25]


def _cpu_down_fraction_grid() -> list[float]:
    return [0.0, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]


def _cpu_gdn_fraction_grid() -> list[float]:
    return [0.0, 0.05, 0.08, 0.10, 0.125, 0.15, 0.20, 0.25, 0.35]


def _fused_fraction_grid() -> list[float]:
    """Per-ANE hidden-channel shares for fused SwiGLU/down."""
    return [0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31]


def _fused_cpu_fraction_grid() -> list[float]:
    return [0.0, 0.08, 0.11, 0.14, 0.17, 0.20]


_CALIBRATION_CPU_THREADS = 8
_COARSE_SAMPLES = 7
_FINALIST_SAMPLES = 9


def _cpu_thread_grid() -> list[int]:
    # Deliberately independent of saved model settings: identical hardware and
    # tuner overrides must produce the same search space on every run.
    return [6, 8, 10, 12, 14, 16]


def _gdn_fraction_grid() -> list[float]:
    return [0.35, 0.40, 0.45, 0.50, 0.53, 0.56, 0.60]


def _causal_mlp_fraction_grid() -> list[float]:
    """MLP ANE shares evaluated in causal 2-chunk symmetric pipeline mode."""
    return [0.88, 0.92, 0.96, 1.0]


def _planned_rows() -> list[_Candidate]:
    return [
        _Candidate("GPU only", False),
        _Candidate("MLP topology calibration", True, stage="calibration"),
        _Candidate("CPU worker calibration", True, stage="calibration"),
        _Candidate("GDN calibration", True, stage="calibration"),
        _Candidate("Predicted optimum", True),
        _Candidate("Full-model uncertainty runner-up", True),
    ]


def _planned_mistral5_rows() -> list[_Candidate]:
    return [
        _Candidate("GPU only", False, backend="mistral5"),
        _Candidate(
            "Shortcut-MoE & GDP calibration",
            True,
            stage="calibration",
            backend="mistral5",
        ),
        _Candidate(
            "Dense FFN & shared calibration",
            True,
            stage="calibration",
            backend="mistral5",
        ),
        _Candidate("Predicted optimum", True, backend="mistral5"),
        _Candidate("Full-model runner-up", True, backend="mistral5"),
    ]


def _planned_qwen4_rows() -> list[_Candidate]:
    return [
        _Candidate("GPU only", False, backend="qwen4"),
        _Candidate(
            "Single-chunk ANE",
            True,
            mlp_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=1.0,
            shared_fraction=0.0,
            causal_pipeline=False,
            backend="qwen4",
        ),
        _Candidate(
            "Causal 2-chunk pipeline",
            True,
            mlp_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=1.0,
            shared_fraction=0.0,
            causal_pipeline=True,
            backend="qwen4",
        ),
        _Candidate(
            "Causal 2-chunk + FP16 shared",
            True,
            mlp_fraction=0.0,
            gdn_enabled=True,
            gdn_fraction=1.0,
            shared_fraction=1.0,
            causal_pipeline=True,
            backend="qwen4",
        ),
    ]


def _planned_glimmer_rows() -> list[_Candidate]:
    return [
        _Candidate("GPU only", False, backend="glimmer"),
        _Candidate(
            "4-layer split calibration",
            True,
            stage="calibration",
            backend="glimmer",
        ),
        _Candidate("Predicted optimum", True, backend="glimmer"),
        _Candidate("Full-model runner-up", True, backend="glimmer"),
    ]


def create_run(request: ANETuningRequest) -> ANETuningRun:
    fractions = _fraction_grid() if request.backend == "qwen" else []
    if request.backend == "qwen":
        planned = _planned_rows()
    elif request.backend == "mistral5":
        planned = _planned_mistral5_rows()
    elif request.backend == "qwen4":
        planned = _planned_qwen4_rows()
    elif request.backend == "glimmer":
        planned = _planned_glimmer_rows()
    else:
        planned = []
    run = ANETuningRun(
        tuning_id=str(uuid.uuid4()),
        request=request,
        fractions=fractions,
        results=[_empty_result(candidate) for candidate in planned],
    )
    if request.backend == "k2":
        _runs[run.tuning_id] = run
        return run
    if request.backend == "mistral5":
        # GPU baseline + GDP sweep (4) + Dense/Shared sweep (6) + 2 full-model checks
        run.total = 13
        _runs[run.tuning_id] = run
        return run
    if request.backend == "qwen4":
        run.total = len(planned)
        _runs[run.tuning_id] = run
        return run
    if request.backend == "glimmer":
        # GPU baseline + 3 calibration points + 2 full-model checks
        run.total = 6
        _runs[run.tuning_id] = run
        return run
    # This is an upper bound until the loaded checkpoint tells us whether CPU
    # sharing and GDN are eligible. The live snapshot is reduced afterwards.
    cpu_gate_points = (
        len(_cpu_fraction_grid())
        if request.allow_cpu and request.allow_cpu_gate
        else 1
    )
    cpu_down_points = (
        len(_cpu_down_fraction_grid())
        if request.allow_cpu and request.allow_cpu_down
        else 1
    )
    gdn_points = 0
    if request.allow_ane_gdn:
        cpu_gdn_points = (
            len(_cpu_gdn_fraction_grid())
            if request.allow_cpu and request.allow_cpu_gdn
            else 1
        )
        gdn_points = len(fractions) * cpu_gdn_points
    run.total = 3 + len(fractions) * cpu_gate_points + cpu_down_points + gdn_points
    _runs[run.tuning_id] = run
    return run


def get_run(tuning_id: str) -> ANETuningRun | None:
    return _runs.get(tuning_id)


def get_active_run() -> ANETuningRun | None:
    return next((run for run in _runs.values() if run.status == "running"), None)


def cleanup_old_runs(max_age_seconds: float = 3600.0) -> None:
    cutoff = time.time() - max_age_seconds
    for tuning_id, run in list(_runs.items()):
        if run.status != "running" and run.created_at < cutoff:
            _runs.pop(tuning_id, None)


def run_snapshot(run: ANETuningRun) -> dict[str, Any]:
    return {
        "tuning_id": run.tuning_id,
        "model_id": run.request.model_id,
        "status": run.status,
        "phase": run.phase,
        "message": run.message,
        "current": run.current,
        "total": run.total,
        "results": [
            {
                key: value
                for key, value in result.items()
                if not key.startswith("_")
            }
            for result in run.results
        ],
        "recommendation": run.recommendation,
        "error": run.error_message or None,
        "termination_reason": run.termination_reason or None,
    }


def _empty_result(candidate: _Candidate) -> dict[str, Any]:
    return {
        **asdict(candidate),
        "detail": None,
        "state": "pending",
        "processing_tps": None,
        "latency_ms": None,
        "samples": [],
        "speedup_percent": None,
        "error": None,
    }


def _exception_reason(exc: BaseException) -> str:
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


def _refresh_speedups(run: ANETuningRun) -> None:
    baseline = run.results[_GPU_SLOT].get("processing_tps") if run.results else None
    if baseline is None or baseline <= 0:
        return
    for result in run.results:
        processing_tps = result.get("processing_tps")
        if processing_tps is None:
            continue
        result["speedup_percent"] = round(
            (processing_tps / baseline - 1.0) * 100.0, 2
        )


def _tail_padding_min_tokens(
    sequence_length: int,
    gpu_tps: float | None,
    tuned_tps: float | None,
) -> int:
    """Return the first tail length whose GPU time exceeds one hybrid tile.

    For positive throughput values, a GPU tail costs ``rows / gpu_tps`` and a
    padded fixed-shape hybrid call costs ``sequence_length / tuned_tps``. The
    strict integer crossover is therefore floor(S * G / H) + 1. Zero disables
    padding when tuning found no gain or no partial tile can be profitable.
    """
    if (
        sequence_length <= 1
        or gpu_tps is None
        or tuned_tps is None
        or gpu_tps <= 0
        or tuned_tps <= gpu_tps
    ):
        return 0
    threshold = int(sequence_length * gpu_tps / tuned_tps) + 1
    return threshold if 0 < threshold < sequence_length else 0


def _set_phase_running(run: ANETuningRun, slot: int, message: str) -> None:
    _check_calibration_cancelled(run)
    run.phase = "calibrating"
    run.message = message
    run.results[slot]["state"] = "running"


def _preview_phase(
    run: ANETuningRun,
    slot: int,
    *,
    detail: str,
    latency_ms: float,
    **values: Any,
) -> None:
    """Publish a provisional calibration leader without completing its row."""
    _check_calibration_cancelled(run)
    run.results[slot].update(
        {
            "detail": detail,
            "latency_ms": round(latency_ms, 3),
            "state": "running",
            **values,
        }
    )


def _complete_phase(
    run: ANETuningRun,
    slot: int,
    *,
    detail: str,
    latency_ms: float | None,
    mlp_fraction: float | None = None,
    gdn_enabled: bool = False,
    gdn_fraction: float | None = None,
    cpu_enabled: bool = False,
    cpu_fraction: float | None = None,
    cpu_down_fraction: float | None = None,
    cpu_gdn_fraction: float | None = None,
    fused_down: bool = False,
    cpu_threads: int | None = None,
    causal_pipeline: bool = False,
    attn_mlp_fraction: float | None = None,
    attn_q_gate: bool = False,
) -> None:
    _check_calibration_cancelled(run)
    result = run.results[slot]
    result.update(
        {
            "detail": detail,
            "state": "completed",
            "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
            "mlp_fraction": mlp_fraction,
            "gdn_enabled": gdn_enabled,
            "gdn_fraction": gdn_fraction,
            "cpu_enabled": cpu_enabled,
            "cpu_fraction": cpu_fraction,
            "cpu_down_fraction": cpu_down_fraction,
            "cpu_gdn_fraction": cpu_gdn_fraction,
            "fused_down": fused_down,
            "cpu_threads": cpu_threads,
            "causal_pipeline": causal_pipeline,
            "attn_mlp_fraction": attn_mlp_fraction,
            "attn_q_gate": attn_q_gate,
        }
    )


async def _measure_result_slot(
    run: ANETuningRun,
    result_index: int,
    engine_pool: Any,
    base_settings: Any,
    candidate: _Candidate,
) -> None:
    slot = _empty_result(candidate)
    slot["state"] = "running"
    run.results[result_index] = slot
    run.phase = "measuring"
    run.message = f"Testing {candidate.label}…"
    try:
        result = await _measure_candidate(run, engine_pool, base_settings, candidate)
    except _K2BudgetExpired:
        slot["state"] = "skipped"
        slot["detail"] = "Time budget reached"
        raise
    except asyncio.CancelledError:
        slot["state"] = "cancelled"
        slot["error"] = "Cancelled by user"
        raise
    except Exception as exc:
        slot["state"] = "failed"
        slot["error"] = _exception_reason(exc)
        raise
    else:
        result["state"] = "completed"
        result["stage"] = candidate.stage
        result["detail"] = None
        result["latency_ms"] = None
        result["speedup_percent"] = None
        result["error"] = None
        run.results[result_index] = result
        run.current += 1
        _refresh_speedups(run)


def _settings_for_candidate(base: Any, request: ANETuningRequest, candidate: _Candidate):
    settings = replace(base)
    settings.a8_prefill_enabled = False
    settings.qwen35_ane_prefill_enabled = candidate.enabled
    settings.qwen35_ane_prefill_sequence_length = request.sequence_length
    if candidate.backend == "k2":
        settings.qwen35_ane_prefill_fraction = candidate.mlp_fraction or 1 / 3
        settings.qwen35_ane_prefill_shared_fraction = candidate.shared_fraction
        for field in (
            "dflash_enabled",
            "specprefill_enabled",
            "mtp_enabled",
            "vlm_mtp_enabled",
        ):
            setattr(settings, field, False)
        settings.__post_init__()
        return settings
    if candidate.backend == "mistral5":
        settings.qwen35_ane_prefill_fraction = (
            float(candidate.mlp_fraction)
            if candidate.mlp_fraction is not None
            else 0.0
        )
        settings.qwen35_ane_prefill_shared_fraction = float(candidate.shared_fraction)
        settings.qwen35_ane_prefill_gdn = bool(
            candidate.gdn_enabled and request.allow_ane_gdn
        )
        settings.qwen35_ane_prefill_gdn_fraction = (
            float(candidate.gdn_fraction)
            if candidate.gdn_fraction is not None and request.allow_ane_gdn
            else 0.0
        )
        settings.qwen35_ane_prefill_dual_ane = bool(
            getattr(base, "qwen35_ane_prefill_dual_ane", True)
        )
        settings.qwen35_ane_prefill_cpu_enabled = False
        settings.qwen35_ane_prefill_fused_down = False
        causal_active = bool(
            candidate.enabled
            and candidate.causal_pipeline
            and request.allow_causal_pipeline
            and settings.qwen35_ane_prefill_dual_ane
            and settings.qwen35_ane_prefill_gdn
        )
        settings.qwen35_ane_prefill_causal_pipeline = causal_active
        if causal_active:
            settings.qwen35_ane_prefill_shared_fraction = 0.0
        settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
        if hasattr(settings, "dflash_enabled"):
            settings.dflash_enabled = False
        if hasattr(settings, "specprefill_enabled"):
            settings.specprefill_enabled = False
        settings.__post_init__()
        return settings
    if candidate.backend == "qwen4":
        settings.qwen35_ane_prefill_fraction = 0.0
        settings.qwen35_ane_prefill_gdn = bool(
            candidate.enabled and candidate.gdn_enabled and request.allow_ane_gdn
        )
        settings.qwen35_ane_prefill_gdn_fraction = (
            float(candidate.gdn_fraction)
            if candidate.enabled
            and candidate.gdn_fraction is not None
            and request.allow_ane_gdn
            else 0.0
        )
        settings.qwen35_ane_prefill_shared_fraction = (
            float(candidate.shared_fraction) if candidate.enabled else 0.0
        )
        settings.qwen35_ane_prefill_dual_ane = bool(
            getattr(base, "qwen35_ane_prefill_dual_ane", True)
        )
        settings.qwen35_ane_prefill_cpu_enabled = False
        settings.qwen35_ane_prefill_fused_down = False
        settings.qwen35_ane_prefill_causal_pipeline = bool(
            candidate.enabled
            and candidate.causal_pipeline
            and request.allow_causal_pipeline
            and settings.qwen35_ane_prefill_gdn
        )
        settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
        if hasattr(settings, "dflash_enabled"):
            settings.dflash_enabled = False
        if hasattr(settings, "specprefill_enabled"):
            settings.specprefill_enabled = False
        settings.__post_init__()
        return settings
    if candidate.backend == "glimmer":
        settings.qwen35_ane_prefill_fraction = (
            float(candidate.mlp_fraction)
            if candidate.enabled and candidate.mlp_fraction is not None
            else 0.0
        )
        settings.qwen35_ane_prefill_gdn = bool(
            candidate.enabled and candidate.gdn_enabled and request.allow_ane_gdn
        )
        settings.qwen35_ane_prefill_gdn_fraction = (
            float(candidate.gdn_fraction)
            if candidate.enabled
            and candidate.gdn_fraction is not None
            and request.allow_ane_gdn
            else 0.0
        )
        settings.qwen35_ane_prefill_shared_fraction = 0.0
        settings.qwen35_ane_prefill_dual_ane = bool(
            getattr(base, "qwen35_ane_prefill_dual_ane", True)
        )
        settings.qwen35_ane_prefill_cpu_enabled = False
        settings.qwen35_ane_prefill_fused_down = False
        settings.qwen35_ane_prefill_causal_pipeline = bool(
            candidate.enabled
            and candidate.causal_pipeline
            and request.allow_causal_pipeline
        )
        settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
        if hasattr(settings, "dflash_enabled"):
            settings.dflash_enabled = False
        if hasattr(settings, "specprefill_enabled"):
            settings.specprefill_enabled = False
        settings.__post_init__()
        return settings
    settings.qwen35_ane_prefill_fused_down = bool(
        candidate.enabled and candidate.fused_down
    )
    # Saved calibration must not alter the search. The winning run computes a
    # fresh crossover from this run's GPU and hybrid throughput measurements.
    settings.qwen35_ane_prefill_tail_padding_min_tokens = 0
    if candidate.mlp_fraction is not None:
        settings.qwen35_ane_prefill_fraction = candidate.mlp_fraction
    settings.qwen35_ane_prefill_gdn = bool(
        candidate.gdn_enabled and request.allow_ane_gdn
    )
    if candidate.gdn_fraction is not None and request.allow_ane_gdn:
        settings.qwen35_ane_prefill_gdn_fraction = candidate.gdn_fraction
    settings.qwen35_ane_prefill_cpu_enabled = bool(
        candidate.cpu_enabled and request.allow_cpu
    )
    if (
        candidate.cpu_fraction is not None
        and request.allow_cpu
        and request.allow_cpu_gate
    ):
        settings.qwen35_ane_prefill_cpu_fraction = candidate.cpu_fraction
    else:
        settings.qwen35_ane_prefill_cpu_fraction = 0.0
    if (
        candidate.cpu_down_fraction is not None
        and request.allow_cpu
        and request.allow_cpu_down
    ):
        settings.qwen35_ane_prefill_cpu_down_fraction = candidate.cpu_down_fraction
    else:
        settings.qwen35_ane_prefill_cpu_down_fraction = 0.0
    if candidate.fused_down:
        settings.qwen35_ane_prefill_cpu_down_fraction = 0.0
    if (
        candidate.cpu_gdn_fraction is not None
        and request.allow_cpu
        and request.allow_ane_gdn
        and request.allow_cpu_gdn
    ):
        settings.qwen35_ane_prefill_cpu_gdn_fraction = candidate.cpu_gdn_fraction
    else:
        settings.qwen35_ane_prefill_cpu_gdn_fraction = 0.0
    settings.qwen35_ane_prefill_cpu_shared_resource = bool(
        request.allow_cpu
        and request.allow_cpu_shared_resource
        and getattr(base, "qwen35_ane_prefill_cpu_shared_resource", True)
    )
    if candidate.cpu_threads is not None:
        settings.qwen35_ane_prefill_cpu_threads = candidate.cpu_threads
    settings.qwen35_ane_prefill_dual_ane = bool(
        getattr(base, "qwen35_ane_prefill_dual_ane", True)
    )
    causal_active = bool(
        candidate.enabled
        and candidate.causal_pipeline
        and request.allow_causal_pipeline
        and not candidate.fused_down
    )
    settings.qwen35_ane_prefill_causal_pipeline = causal_active
    settings.qwen35_ane_prefill_attn_mlp_fraction = (
        candidate.attn_mlp_fraction if causal_active else None
    )
    settings.qwen35_ane_prefill_attn_q_gate = bool(
        causal_active and candidate.attn_q_gate
    )
    if causal_active:
        settings.qwen35_ane_prefill_cpu_enabled = False
        settings.qwen35_ane_prefill_cpu_fraction = 0.0
        settings.qwen35_ane_prefill_cpu_down_fraction = 0.0
        settings.qwen35_ane_prefill_cpu_gdn_fraction = 0.0
    # The tuner reaches into the engine for the raw model and compares prompt
    # throughput across slots, so it must stage the plain LM engine: a DFlash
    # drafter would skew every measurement (issue #2914).
    if hasattr(settings, "dflash_enabled"):
        settings.dflash_enabled = False
    # SpecPrefill compresses the measurement prompt to a sparse subset before
    # prefill, so delivered chunks run narrower than the compiled ANE tile
    # width: the ANE never executes and the idle guard aborts the run. Tune
    # against the full dense prefill the ANE path is compiled for.
    if hasattr(settings, "specprefill_enabled"):
        settings.specprefill_enabled = False
    return settings


def _prefill_step_size(engine: Any) -> int | None:
    """The configured prefill step size, if determinable.

    The scheduler keeps its normal chunk width and the ANE tiles wider
    chunks internally, so sequence_length must not exceed the delivered
    width. The delivered chunk can be cut below this value by the cache
    block boundary or the memory guard, which is why callers point at
    chunk_tokens in the serve log as the authority.
    """
    config = getattr(engine, "_scheduler_config", None)
    try:
        size = int(getattr(config, "prefill_step_size", 0) or 0)
    except (TypeError, ValueError):
        size = 0
    return size or None


def _ane_execution_observed(
    trace: dict[str, Any] | None,
    *,
    require_mlp: bool = False,
    require_gdn: bool = False,
) -> bool | None:
    """Whether the ANE ran ops, or None when that cannot be determined.

    The operation counters come from the ANE profiler. When the profiler is
    unavailable they are all zero no matter what the hardware did, so that
    case must be reported as unknown rather than as an idle ANE.
    """
    if not trace or not trace.get("profiling_available"):
        return None
    categories = trace.get("categories") or {}
    if require_mlp and int((categories.get("mlp") or {}).get("operations", 0) or 0) <= 0:
        return False
    if require_gdn and int((categories.get("gdn") or {}).get("operations", 0) or 0) <= 0:
        return False
    return any(
        int(values.get("operations", 0) or 0) > 0
        for values in categories.values()
    )


def _observed_operations(traces: list[dict[str, Any] | None]) -> dict[str, int]:
    totals = {"mlp": 0, "gdn": 0}
    for trace in traces:
        categories = (trace or {}).get("categories") or {}
        for category in totals:
            values = categories.get(category) or {}
            totals[category] += int(values.get("operations", 0) or 0)
    return totals


def _ane_is_active(engine: Any) -> bool:
    model = getattr(engine, "_model", None)
    if model is None:
        model = getattr(engine, "_vlm_model", None)
    return bool(
        getattr(model, "_omlx_ane_mlp_prefill_count", 0)
        or getattr(model, "_omlx_ane_gdn_prefill_count", 0)
        or getattr(model, "_omlx_k2_ane_prefill_count", 0)
    )


async def _measure_candidate(
    run: ANETuningRun,
    engine_pool: Any,
    base_settings: Any,
    candidate: _Candidate,
) -> dict[str, Any]:
    settings = _settings_for_candidate(base_settings, run.request, candidate)
    _check_k2_budget(run)
    run.message = f"Loading {candidate.label}…"
    engine = await engine_pool.get_engine(
        run.request.model_id,
        force_lm=True,
        runtime_settings=settings,
    )
    _check_k2_budget(run)
    if candidate.backend == "k2" and not candidate.enabled:
        _validate_k2_tuning_model(engine._model)
    if candidate.enabled and not _ane_is_active(engine):
        raise RuntimeError(
            "The ANE candidate loaded, but no eligible ANE layers were compiled"
        )

    pipeline = None
    if candidate.causal_pipeline:
        model = _loaded_model(engine)
        pipeline = getattr(model, "_omlx_ane_causal_pipeline_config", None)
        if (
            pipeline is None
            or not pipeline.active
            or not getattr(pipeline, "causal_pipeline", True)
        ):
            raise RuntimeError("ANE did not process two chunks together")
        candidate = replace(candidate, attn_q_gate=pipeline.attn_q_gate)

    tokenizer = engine.tokenizer
    warmup_length = (
        run.request.sequence_length * 2 + 1
        if candidate.causal_pipeline
        else run.request.sequence_length + 1
    )
    # stream_generate reserves the final token. Measure complete prefill tiles.
    measure_length = run.request.sequence_length * 4 + 1
    warmup = _generate_prompt(
        tokenizer, warmup_length, BenchmarkContextProfile.CODE_PYTHON
    )
    prompt = _generate_prompt(
        tokenizer, measure_length, BenchmarkContextProfile.CODE_PYTHON
    )
    if candidate.backend == "k2":
        warmup = run.evaluation_prompts.setdefault("warmup", [warmup])[0]
        prompt = run.evaluation_prompts.setdefault("long", [prompt])[0]

    run.message = f"Warming {candidate.label}…"
    _check_k2_budget(run)
    async for _ in engine.stream_generate(
        prompt=warmup,
        max_tokens=2,
        temperature=0.0,
        top_p=1.0,
        skip_cache_store=True,
    ):
        pass
    if candidate.backend == "k2":
        run.current += 1

    profile_enabled = False
    fast = None
    if candidate.enabled:
        try:
            from ..custom_kernels.quant_matmul import ane as profile_fast

            fast = profile_fast
            profile_enabled = fast.ane_profile_set_enabled(True)
            if profile_enabled:
                fast.ane_profile_reset()
        except Exception:
            logger.debug("ANE tuner profiling is unavailable", exc_info=True)

    samples: list[float] = []
    traces: list[dict[str, Any] | None] = []
    profile: dict[str, dict[str, float]] = {}
    try:
        # Accelerated finalists are expensive to reload but relatively cheap
        # to sample once loaded. Three observations provide a real median and
        # avoid the average-of-two instability seen in repeated tuner runs.
        measurement_repeats = (
            max(3, run.request.repeats)
            if candidate.enabled or candidate.backend == "k2"
            else run.request.repeats
        )
        for sample_index in range(measurement_repeats):
            _check_k2_budget(run)
            pairs = pipeline.pairs if pipeline else 0
            metrics = await _run_single_test(
                engine=engine,
                prompt=prompt,
                max_tokens=2,
                pp_len=measure_length,
                ane_trace_config=(
                    {
                        "sequence_length": run.request.sequence_length,
                        "mlp_layers": int(settings.qwen35_ane_prefill_max_layers),
                        "gdn_layers": (
                            int(settings.qwen35_ane_prefill_gdn_max_layers)
                            if candidate.gdn_enabled
                            else 0
                        ),
                    }
                    if candidate.enabled
                    and candidate.backend in ("qwen", "mistral5", "qwen4", "glimmer")
                    else None
                ),
            )
            if pipeline and (not pipeline.active or pipeline.pairs == pairs):
                raise RuntimeError("ANE did not process two chunks together")
            samples.append(float(metrics["processing_tps"]))
            if candidate.backend == "k2" and (
                not math.isfinite(samples[-1]) or samples[-1] <= 0
            ):
                raise RuntimeError("K2 tuning received invalid prompt throughput")
            if candidate.backend == "k2":
                run.current += 1
            run.message = (
                f"Testing {candidate.label}: sample {sample_index + 1}/"
                f"{measurement_repeats} complete · {samples[-1]:.1f} tok/s"
            )
            if candidate.enabled:
                traces.append(metrics.get("ane_trace"))
        if profile_enabled and fast is not None:
            profile = fast.ane_profile_snapshot()
    finally:
        if profile_enabled and fast is not None:
            fast.ane_profile_set_enabled(False)

    if candidate.backend == "k2" and candidate.enabled:
        if (
            not profile_enabled
            or sum(group.get("operations", 0) for group in profile.values()) <= 0
        ):
            raise RuntimeError("K2 ANE candidate did not record native execution")

    if candidate.backend == "mistral5":
        require_mlp = bool(
            (candidate.mlp_fraction or 0.0) > 0.0
            or (candidate.shared_fraction or 0.0) > 0.0
            or candidate.causal_pipeline
        )
        require_gdn = bool(candidate.gdn_enabled and (candidate.gdn_fraction or 0.0) > 0.0)
    elif candidate.backend == "qwen4":
        require_mlp = bool((candidate.shared_fraction or 0.0) >= 0.5)
        require_gdn = bool(candidate.gdn_enabled and (candidate.gdn_fraction or 0.0) > 0.0)
    elif candidate.backend == "glimmer":
        require_mlp = bool((candidate.mlp_fraction or 0.0) > 0.0)
        require_gdn = bool(candidate.gdn_enabled and (candidate.gdn_fraction or 0.0) > 0.0)
    else:
        require_mlp = candidate.enabled
        require_gdn = candidate.gdn_enabled
    observations = [
        _ane_execution_observed(
            trace,
            require_mlp=require_mlp,
            require_gdn=require_gdn,
        )
        for trace in traces
    ]
    # Reject only a positive observation that compiled programs remained idle.
    # If profiling was unavailable, the result is unknown and stays eligible.
    if candidate.enabled and any(o is False for o in observations) and not any(observations):
        operations = _observed_operations(traces)
        step = _prefill_step_size(engine)
        if any(operations.values()):
            # Another branch ran on the same chunks, so the width matched.
            cause = (
                "The other ANE branch ran on the same chunks, so the idle "
                "branch was dropped at load or dispatch; check the serve log "
                "for ANE compile, program budget, warmup, or runtime failure "
                "warnings."
            )
        elif step is None:
            cause = (
                "sequence_length must not exceed the scheduler's prefill "
                "chunk width."
            )
        elif run.request.sequence_length > step:
            cause = (
                f"The scheduler is configured for {step}-token prefill chunks, "
                f"so set sequence_length={step} or smaller (wider chunks tile "
                "onto the compiled shape, narrower ones cannot)."
            )
        else:
            cause = (
                f"The configured {step}-token prefill step fits this shape; "
                "check chunk_tokens in the serve log, since delivered chunks "
                "can shrink below the step, and check for ANE warmup or "
                "runtime failure warnings."
            )
        raise RuntimeError(
            "A required ANE branch never executed for "
            f"sequence_length={run.request.sequence_length} (observed ANE "
            f"operations: mlp={operations['mlp']}, gdn={operations['gdn']}), "
            "so this candidate would report GPU-only throughput as an ANE "
            f"result. {cause}"
        )

    result = {
        **asdict(candidate),
        "processing_tps": round(statistics.median(samples), 2),
        "samples": [round(value, 2) for value in samples],
        "_profile": profile,
    }

    return result


def _nearest(value: float, choices: list[float]) -> float:
    return min(choices, key=lambda choice: abs(choice - value))


def _median_absolute_deviation(samples: list[float]) -> float:
    median = statistics.median(samples)
    return statistics.median(abs(sample - median) for sample in samples)


def _balanced_fractions(
    widths: list[float], times: list[float], choices: list[list[float]]
) -> list[float] | None:
    if any(width <= 0 or duration <= 0 for width, duration in zip(widths, times)):
        return None
    rates = [width / duration for width, duration in zip(widths, times)]
    total_rate = sum(rates)
    if total_rate <= 0:
        return None
    return [
        _nearest(rate / total_rate, allowed)
        for rate, allowed in zip(rates, choices)
    ]


def _min_viable_gdn_fraction(patch: Any, gdn: Any, alignment: int) -> float | None:
    """Smallest gdn_fraction that engages the ANE on ``gdn``.

    Delegates to the patch module, which owns the bank rule this mirrors, so
    the tuner's floor and the one the enable path warns about cannot drift.
    """
    return patch._min_viable_gdn_fraction(gdn, alignment)


def _profile_refinement(
    candidate: _Candidate,
    result: dict[str, Any],
    gdn_floor: float | None = None,
) -> _Candidate:
    """Use full-model branch completion rates for one bounded correction."""
    if candidate.causal_pipeline:
        return candidate
    profile = result.get("_profile") or {}
    mlp = profile.get("mlp") or {}
    gdn = profile.get("gdn") or {}
    ane_fraction = float(candidate.mlp_fraction or 0.0)
    cpu_fraction = float(candidate.cpu_fraction or 0.0)
    gpu_fraction = 1.0 - ane_fraction * (2 if candidate.fused_down else 1) - cpu_fraction
    mlp_ops = float(mlp.get("operations", 0.0))
    if mlp_ops > 0 and ane_fraction > 0 and gpu_fraction > 0:
        ane_time = max(
            float(mlp.get("ane0_eval_ns", 0.0)),
            float(mlp.get("ane1_eval_ns", 0.0)),
        ) / mlp_ops
        gpu_time = float(mlp.get("gpu_completion_ns", 0.0)) / mlp_ops
        ane_width = ane_fraction * (2 if candidate.fused_down else 1)
        widths = [ane_width]
        times = [ane_time]
        choices = [
            (
                [2 * value for value in _fused_fraction_grid()]
                if candidate.fused_down
                else sorted(
                    set([*_fraction_grid(), 0.35, 0.40, 0.465, 0.50, 0.55])
                )
            )
        ]
        if cpu_fraction > 0:
            widths.append(cpu_fraction)
            times.append(float(mlp.get("cpu_completion_ns", 0.0)) / mlp_ops)
            choices.append(
                _fused_cpu_fraction_grid()
                if candidate.fused_down
                else _cpu_fraction_grid()
            )
        widths.append(gpu_fraction)
        times.append(gpu_time)
        choices.append([gpu_fraction])
        balanced = _balanced_fractions(widths, times, choices)
        if balanced is not None:
            ane_fraction = balanced[0] / (2 if candidate.fused_down else 1)
            if cpu_fraction > 0:
                cpu_fraction = balanced[1]

    gdn_fraction = candidate.gdn_fraction
    cpu_gdn_fraction = float(candidate.cpu_gdn_fraction or 0.0)
    gdn_ops = float(gdn.get("operations", 0.0))
    if candidate.gdn_enabled and gdn_fraction is not None and gdn_ops > 0:
        ane_time = max(
            float(gdn.get("ane0_eval_ns", 0.0)),
            float(gdn.get("ane1_eval_ns", 0.0)),
        ) / gdn_ops
        gpu_time = float(gdn.get("gpu_completion_ns", 0.0)) / gdn_ops
        # The production GDN path precision-caps ANE at the token-local z
        # projection. Its structural floor is therefore also its only real
        # ANE width; larger requested fractions compile the same z-only slice.
        effective_gdn_fraction = (
            float(gdn_floor) if gdn_floor is not None else float(gdn_fraction)
        )
        widths = [effective_gdn_fraction]
        times = [ane_time]
        gdn_grid = (
            [float(gdn_floor)]
            if gdn_floor is not None
            else sorted(
                set([*_gdn_fraction_grid(), 0.35, 0.40, 0.465, 0.50, 0.53, 0.55])
            )
        )
        choices = [gdn_grid or [float(gdn_fraction)]]
        if cpu_gdn_fraction > 0:
            widths.append(cpu_gdn_fraction)
            times.append(float(gdn.get("cpu_completion_ns", 0.0)) / gdn_ops)
            choices.append(_cpu_gdn_fraction_grid())
        widths.append(1.0 - effective_gdn_fraction - cpu_gdn_fraction)
        times.append(gpu_time)
        choices.append([widths[-1]])
        balanced = _balanced_fractions(widths, times, choices)
        if balanced is not None:
            gdn_fraction = balanced[0]
            if cpu_gdn_fraction > 0:
                cpu_gdn_fraction = balanced[1]

    return replace(
        candidate,
        label="Profile-refined optimum",
        mlp_fraction=ane_fraction,
        cpu_fraction=cpu_fraction,
        gdn_fraction=gdn_fraction,
        cpu_gdn_fraction=cpu_gdn_fraction,
    )


def _loaded_model(engine: Any) -> Any:
    model = getattr(engine, "_model", None)
    if model is None:
        model = getattr(engine, "_vlm_model", None)
    if model is None:
        raise RuntimeError("Loaded engine does not expose its model")
    return model


def _time_native(factory: Callable[[], Any], repeats: int) -> float:
    import mlx.core as mx

    output = factory()
    if output is None:
        raise RuntimeError("Representative Qwen calibration dispatch was ineligible")
    values = output if isinstance(output, (tuple, list)) else (output,)
    mx.eval(*values)
    mx.synchronize()
    samples: list[float] = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        output = factory()
        if output is None:
            raise RuntimeError("Representative Qwen calibration dispatch failed")
        values = output if isinstance(output, (tuple, list)) else (output,)
        mx.eval(*values)
        mx.synchronize()
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples)


def _restore_attr(target: Any, name: str, previous: Any, missing: object) -> None:
    if previous is missing:
        with suppress(AttributeError):
            delattr(target, name)
    else:
        setattr(target, name, previous)


def _time_mlp_state(
    patch: Any,
    mlp: Any,
    x: Any,
    config: Any,
    state: Any,
    repeats: int,
) -> float:
    missing = object()
    names = (
        "_omlx_ane_prefill_config",
        "_omlx_ane_prefill_state",
        "_omlx_ane_prefill_failed",
    )
    previous = {name: getattr(mlp, name, missing) for name in names}
    mlp._omlx_ane_prefill_config = config
    mlp._omlx_ane_prefill_state = state
    mlp._omlx_ane_prefill_failed = False
    try:
        return _time_native(lambda: patch._backend(mlp, x), repeats)
    finally:
        for name in names:
            _restore_attr(mlp, name, previous[name], missing)


def _time_fused_mlp_state(
    patch: Any,
    mlp: Any,
    x: Any,
    config: Any,
    state: Any,
    repeats: int,
) -> float:
    missing = object()
    names = (
        "_omlx_ane_prefill_config",
        "_omlx_ane_fused_down_state",
        "_omlx_ane_prefill_failed",
    )
    previous = {name: getattr(mlp, name, missing) for name in names}
    mlp._omlx_ane_prefill_config = config
    mlp._omlx_ane_fused_down_state = state
    mlp._omlx_ane_prefill_failed = False
    try:
        return _time_native(lambda: patch._backend(mlp, x), repeats)
    finally:
        for name in names:
            _restore_attr(mlp, name, previous[name], missing)


def _time_fused_mlp_state_once(
    patch: Any,
    mlp: Any,
    x: Any,
    config: Any,
    state: Any,
) -> float:
    """Time one already-warmed native fused dispatch."""
    import mlx.core as mx

    missing = object()
    names = (
        "_omlx_ane_prefill_config",
        "_omlx_ane_fused_down_state",
        "_omlx_ane_prefill_failed",
    )
    previous = {name: getattr(mlp, name, missing) for name in names}
    mlp._omlx_ane_prefill_config = config
    mlp._omlx_ane_fused_down_state = state
    mlp._omlx_ane_prefill_failed = False
    try:
        started = time.perf_counter()
        output = patch._backend(mlp, x)
        if output is None:
            raise RuntimeError("Representative fused Qwen dispatch failed")
        values = output if isinstance(output, (tuple, list)) else (output,)
        mx.eval(*values)
        mx.synchronize()
        return (time.perf_counter() - started) * 1000.0
    finally:
        for name in names:
            _restore_attr(mlp, name, previous[name], missing)


def _time_gdn_state(
    patch: Any,
    gdn: Any,
    x: Any,
    config: Any,
    state: Any,
    repeats: int,
) -> float:
    missing = object()
    names = (
        "_omlx_ane_gdn_config",
        "_omlx_ane_gdn_state",
        "_omlx_ane_gdn_failed",
    )
    previous = {name: getattr(gdn, name, missing) for name in names}
    gdn._omlx_ane_gdn_config = config
    gdn._omlx_ane_gdn_state = state
    gdn._omlx_ane_gdn_failed = False
    try:
        return _time_native(lambda: patch._gdn_backend(gdn, x), repeats)
    finally:
        for name in names:
            _restore_attr(gdn, name, previous[name], missing)


def _time_gdn_state_once(
    patch: Any,
    gdn: Any,
    x: Any,
    config: Any,
    state: Any,
) -> float:
    """Time one already-warmed representative GDN dispatch."""
    import mlx.core as mx

    missing = object()
    names = (
        "_omlx_ane_gdn_config",
        "_omlx_ane_gdn_state",
        "_omlx_ane_gdn_failed",
    )
    previous = {name: getattr(gdn, name, missing) for name in names}
    gdn._omlx_ane_gdn_config = config
    gdn._omlx_ane_gdn_state = state
    gdn._omlx_ane_gdn_failed = False
    try:
        started = time.perf_counter()
        output = patch._gdn_backend(gdn, x)
        if output is None:
            raise RuntimeError("Representative Qwen GDN dispatch failed")
        values = output if isinstance(output, (tuple, list)) else (output,)
        mx.eval(*values)
        mx.synchronize()
        return (time.perf_counter() - started) * 1000.0
    finally:
        for name in names:
            _restore_attr(gdn, name, previous[name], missing)


def _calibrate_fused_components_sync(
    run: ANETuningRun,
    base_settings: Any,
    mlp: Any,
    gdn: Any | None,
    fast: Any,
    patch: Any,
) -> _CalibrationChoice:
    """Tune the fused hidden-channel topology against its real native call."""
    import mlx.core as mx

    cpu_supported = bool(
        run.request.allow_cpu
        and run.request.allow_cpu_gate
        and mlp.gate_proj.scales.dtype == mx.float16
        and fast.has_symbol("ane_dual_cpu_fp16_q4_swiglu_down_t")
    )
    gdn_cpu_supported = bool(
        run.request.allow_cpu
        and run.request.allow_cpu_gdn
        and run.request.allow_ane_gdn
        and gdn is not None
        and gdn.in_proj_qkv.scales.dtype == mx.float16
        and fast.has_symbol(patch._cpu_gdn_kernel_symbol(dual=True))
    )
    cpu_shared = bool(
        (cpu_supported or gdn_cpu_supported)
        and run.request.allow_cpu_shared_resource
        and getattr(base_settings, "qwen35_ane_prefill_cpu_shared_resource", True)
        and fast.cpu_shared_resource_available()
    )
    calibration_threads = _CALIBRATION_CPU_THREADS
    fractions = _fused_fraction_grid()
    cpu_fractions = _fused_cpu_fraction_grid() if cpu_supported else [0.0]
    gdn_fractions = (
        [float(run.gdn_floor)]
        if gdn is not None and run.gdn_floor is not None
        else []
    )
    gdn_cpu_fractions = _cpu_gdn_fraction_grid() if gdn_cpu_supported else [0.0]

    run.phase = "compiling_calibration"
    run.message = "Compiling fused SwiGLU/down calibration procedures…"
    prepared: list[tuple[float, tuple[Any, ...]]] = []
    for fraction in fractions:
        config = patch._AnePrefillConfig(
            run.request.sequence_length,
            fraction,
            8,
            True,
            ane_down_fraction=fraction,
            fused_down=True,
            cpu_threads=calibration_threads,
            cpu_shared_resource=cpu_shared,
        )
        value = patch._prepare_fused_down_for_bank(mlp, config)
        if value is not None:
            _state, weights = value
            prepared.append((fraction, weights))
    if not prepared:
        raise RuntimeError("No valid fused MLP calibration widths could be prepared")
    mx.eval(*(value for _, weights in prepared for value in weights))
    models0 = fast.ane_compile_swiglu_down_bank(
        [weights[0] for _, weights in prepared],
        [weights[1] for _, weights in prepared],
        [weights[2] for _, weights in prepared],
        run.request.sequence_length,
        1,
    )
    models1 = fast.ane_compile_swiglu_down_bank(
        [weights[3] for _, weights in prepared],
        [weights[4] for _, weights in prepared],
        [weights[5] for _, weights in prepared],
        run.request.sequence_length,
        2,
    )
    fused_models = {
        fraction: (models0[index], models1[index])
        for index, (fraction, _) in enumerate(prepared)
    }
    prepared.clear()
    mx.clear_cache()

    # GDN remains an independent branch, but its grid must cover the higher
    # ANE share made viable by the shorter fused MLP critical path.
    gdn_models: dict[float, tuple[Any, Any]] = {}
    if gdn is not None:
        gdn_prepared = []
        for fraction in gdn_fractions:
            config = patch._AneGDNConfig(
                run.request.sequence_length, fraction, 8, True
            )
            value = patch._prepare_gdn_for_bank(gdn, config)
            if value is not None and value[2] is not None:
                state, dense0, dense1 = value
                gdn_prepared.append((fraction, state, dense0, dense1))
        if gdn_prepared:
            mx.eval(
                *(entry[2] for entry in gdn_prepared),
                *(entry[3] for entry in gdn_prepared),
            )
            banked = patch._compile_dual_banks(
                [entry[2] for entry in gdn_prepared],
                [entry[3] for entry in gdn_prepared],
                run.request.sequence_length,
            )
            if banked is not None:
                gdn0, gdn1, _ = banked
                gdn_models = {
                    entry[0]: (gdn0[index], gdn1[index])
                    for index, entry in enumerate(gdn_prepared)
                }
        gdn_prepared.clear()
        mx.clear_cache()

    valid_combinations = [
        (fraction, cpu_fraction)
        for fraction in fused_models
        for cpu_fraction in cpu_fractions
        if 2 * fraction + cpu_fraction < 1.0
    ]
    thread_points = (
        3 * len(_cpu_thread_grid()) if cpu_supported else 1
    )
    run.total = (
        3
        + len(valid_combinations)
        + thread_points
        + len(gdn_models) * len(gdn_cpu_fractions)
    )
    gate = mlp.gate_proj
    input_dim = int(gate.weight.shape[1]) * 8
    x = mx.zeros(
        (1, run.request.sequence_length, input_dim), dtype=gate.scales.dtype
    )
    mx.eval(x)
    coarse_repeats = _COARSE_SAMPLES

    _set_phase_running(
        run,
        _GATE_SLOT,
        "Balancing fused MLP hidden channels across two ANEs, CPU and GPU…",
    )
    mlp_results: list[tuple[float, float, float]] = []
    for fraction, cpu_fraction in valid_combinations:
        config = patch._AnePrefillConfig(
            run.request.sequence_length,
            fraction,
            8,
            True,
            cpu_fraction=cpu_fraction,
            cpu_threads=calibration_threads,
            cpu_shared_resource=cpu_shared,
            ane_down_fraction=fraction,
            fused_down=True,
        )
        value = patch._prepare_fused_down_for_bank(mlp, config)
        if value is None:
            continue
        state, _weights = value
        model0, model1 = fused_models[fraction]
        state = replace(state, model=model0, model1=model1)
        latency = _time_fused_mlp_state(
            patch, mlp, x, config, state, coarse_repeats
        )
        mlp_results.append((latency, fraction, cpu_fraction))
        preview_ms, preview_ane, preview_cpu = min(mlp_results)
        _preview_phase(
            run,
            _GATE_SLOT,
            detail=(
                f"Current best · ANE {preview_ane:.1%} each · "
                f"CPU {preview_cpu:.1%} · "
                f"GPU {1.0 - 2 * preview_ane - preview_cpu:.1%}"
            ),
            latency_ms=preview_ms,
            mlp_fraction=preview_ane,
            cpu_enabled=preview_cpu > 0,
            cpu_fraction=preview_cpu,
            cpu_down_fraction=0.0,
            fused_down=True,
        )
        run.current += 1
        run.message = (
            f"Fused MLP: ANE {fraction:.1%} each, CPU {cpu_fraction:.1%}…"
        )
        del state, _weights
        mx.clear_cache()
    if not mlp_results:
        raise RuntimeError("Every representative fused MLP candidate failed")
    mlp_ms, best_mlp, best_cpu = min(mlp_results)
    if best_cpu <= 0:
        run.total -= thread_points - 1
    _complete_phase(
        run,
        _GATE_SLOT,
        detail=(
            f"Fused · ANE {best_mlp:.1%} each · CPU {best_cpu:.1%} · "
            f"GPU {1.0 - 2 * best_mlp - best_cpu:.1%}"
        ),
        latency_ms=mlp_ms,
        mlp_fraction=best_mlp,
        cpu_enabled=best_cpu > 0,
        cpu_fraction=best_cpu,
        cpu_down_fraction=0.0,
        fused_down=True,
    )

    best_threads = calibration_threads
    worker_alternate_mlp: float | None = None
    worker_alternate_cpu: float | None = None
    worker_alternate_threads: int | None = None
    worker_uncertainty = float("inf")
    _set_phase_running(run, _DOWN_SLOT, "Tuning fused CPU branch worker count…")
    if best_cpu > 0:
        thread_results: list[tuple[float, float, float, int, list[float]]] = []
        # Worker count can move the optimum partition, so retest the three
        # fastest coarse splits rather than freezing the split before tuning
        # threads. Interleave worker counts within each split so heat/load drift
        # cannot make the last count tested look artificially best.
        finalists = sorted(mlp_results)[:3]
        for _coarse_ms, fraction, cpu_fraction in finalists:
            model0, model1 = fused_models[fraction]
            contender_states: list[tuple[int, Any, Any]] = []
            for threads in _cpu_thread_grid():
                config = patch._AnePrefillConfig(
                    run.request.sequence_length,
                    fraction,
                    8,
                    True,
                    cpu_fraction=cpu_fraction,
                    cpu_threads=threads,
                    cpu_shared_resource=cpu_shared,
                    ane_down_fraction=fraction,
                    fused_down=True,
                )
                value = patch._prepare_fused_down_for_bank(mlp, config)
                if value is None:
                    continue
                state, _weights = value
                state = replace(state, model=model0, model1=model1)
                contender_states.append((threads, config, state))
                del _weights
            if not contender_states:
                continue
            samples_by_thread = {
                threads: [] for threads, _config, _state in contender_states
            }
            # One untimed dispatch per configuration establishes the same
            # cache/kernel state before the interleaved samples.
            for _threads, config, state in contender_states:
                _time_fused_mlp_state_once(patch, mlp, x, config, state)
            for sample_index in range(_FINALIST_SAMPLES):
                offset = sample_index % len(contender_states)
                ordered = contender_states[offset:] + contender_states[:offset]
                for threads, config, state in ordered:
                    samples_by_thread[threads].append(
                        _time_fused_mlp_state_once(patch, mlp, x, config, state)
                    )
            for threads, _config, _state in contender_states:
                samples_ms = samples_by_thread[threads]
                latency = statistics.median(samples_ms)
                thread_results.append(
                    (latency, fraction, cpu_fraction, threads, samples_ms)
                )
                preview = min(thread_results)
                _preview_phase(
                    run,
                    _DOWN_SLOT,
                    detail=(
                        f"Current best · {preview[3]} workers · "
                        f"ANE {preview[1]:.1%} each · CPU {preview[2]:.1%}"
                    ),
                    latency_ms=preview[0],
                    mlp_fraction=preview[1],
                    cpu_enabled=preview[2] > 0,
                    cpu_fraction=preview[2],
                    cpu_down_fraction=0.0,
                    fused_down=True,
                    cpu_threads=preview[3],
                )
                logger.info(
                    "[ane-tuner-fused-worker] ane_each=%.3f cpu=%.3f "
                    "threads=%d latency_ms=%.3f samples_ms=%s",
                    fraction,
                    cpu_fraction,
                    threads,
                    latency,
                    ",".join(f"{sample:.3f}" for sample in samples_ms),
                )
                run.current += 1
                run.message = (
                    f"Fused CPU branch: ANE {fraction:.1%} each, "
                    f"CPU {cpu_fraction:.1%}, {threads} workers…"
                )
            del contender_states
            if samples_by_thread:
                mx.clear_cache()
        if thread_results:
            ranked_threads = sorted(thread_results)
            fastest_ms = ranked_threads[0][0]
            tied_threads = [
                result
                for result in ranked_threads
                if result[0] <= fastest_ms * 1.005
            ]
            # Resolve a sub-0.5% tie without consulting saved settings: prefer
            # the least dispersed result, then the lower resource count.
            selected = min(
                tied_threads,
                key=lambda result: (
                    _median_absolute_deviation(result[4]),
                    result[3],
                    result[2],
                    result[0],
                ),
            )
            worker_ms, best_mlp, best_cpu, best_threads, _samples = selected
            alternate = next(
                (result for result in ranked_threads if result[3] != best_threads),
                None,
            )
            if alternate is not None:
                (
                    alternate_ms,
                    worker_alternate_mlp,
                    worker_alternate_cpu,
                    worker_alternate_threads,
                    _,
                ) = alternate
                worker_uncertainty = (
                    abs(alternate_ms - worker_ms) / min(alternate_ms, worker_ms)
                )
            logger.info(
                "[ane-tuner-fused-worker-choice] threads=%d latency_ms=%.3f "
                "alternate_threads=%s uncertainty=%.4f",
                best_threads,
                worker_ms,
                worker_alternate_threads,
                worker_uncertainty,
            )
        else:
            worker_ms = None
    else:
        worker_ms = None
        run.current += 1
    _complete_phase(
        run,
        _DOWN_SLOT,
        detail=(
            f"{best_threads} workers; down projection is fused per hidden branch"
            if best_cpu > 0
            else "CPU branch disabled; down projection is fused per ANE/GPU branch"
        ),
        latency_ms=worker_ms,
        mlp_fraction=best_mlp,
        cpu_enabled=best_cpu > 0,
        cpu_fraction=best_cpu,
        cpu_down_fraction=0.0,
        fused_down=True,
    )

    best_gdn: float | None = None
    best_gdn_cpu = 0.0
    gdn_alternate: float | None = None
    gdn_cpu_alternate: float | None = None
    gdn_uncertainty = float("inf")
    if gdn_models:
        _set_phase_running(run, _GDN_SLOT, "Balancing GDN across ANE, CPU and GPU…")
        qkv = patch._gdn_linears(gdn)[0]
        qkv_bits = int(qkv.bits)
        gdn_input_dim = int(qkv.weight.shape[1]) * 32 // qkv_bits
        gdn_x = mx.zeros(
            (1, run.request.sequence_length, gdn_input_dim), dtype=qkv.scales.dtype
        )
        mx.eval(gdn_x)
        gdn_results: list[tuple[float, float, float]] = []
        for fraction, (model0, model1) in gdn_models.items():
            for cpu_fraction in gdn_cpu_fractions:
                if fraction + cpu_fraction >= 1.0:
                    continue
                config = patch._AneGDNConfig(
                    run.request.sequence_length,
                    fraction,
                    8,
                    True,
                    cpu_fraction=cpu_fraction,
                    cpu_threads=best_threads,
                    cpu_shared_resource=cpu_shared,
                )
                state = patch._prepare_gdn_runtime_state(gdn, config, model0, model1)
                if state is None:
                    continue
                latency = _time_gdn_state(
                    patch, gdn, gdn_x, config, state, coarse_repeats
                )
                gdn_results.append((latency, fraction, cpu_fraction))
                preview_ms, preview_ane, preview_cpu = min(gdn_results)
                _preview_phase(
                    run,
                    _GDN_SLOT,
                    detail=(
                        f"Coarse best · ANE {preview_ane:.1%} · "
                        f"CPU {preview_cpu:.1%} · "
                        f"GPU {1.0 - preview_ane - preview_cpu:.1%}"
                    ),
                    latency_ms=preview_ms,
                    gdn_enabled=True,
                    gdn_fraction=preview_ane,
                    cpu_enabled=preview_cpu > 0,
                    cpu_gdn_fraction=preview_cpu,
                    fused_down=True,
                )
                run.current += 1
                run.message = f"GDN: ANE {fraction:.1%}, CPU {cpu_fraction:.1%}…"
        if not gdn_results:
            raise RuntimeError("Every representative GDN candidate failed")

        # Coarse timings identify a shortlist cheaply. Retest that shortlist
        # interleaved so a warm ANE, host load, or traversal order cannot flip
        # the chosen GDN topology between otherwise identical tuner runs.
        gdn_contenders: list[tuple[float, float, Any, Any]] = []
        for _coarse_ms, fraction, cpu_fraction in sorted(gdn_results)[:3]:
            model0, model1 = gdn_models[fraction]
            config = patch._AneGDNConfig(
                run.request.sequence_length,
                fraction,
                8,
                True,
                cpu_fraction=cpu_fraction,
                cpu_threads=best_threads,
                cpu_shared_resource=cpu_shared,
            )
            state = patch._prepare_gdn_runtime_state(
                gdn, config, model0, model1
            )
            if state is not None:
                gdn_contenders.append((fraction, cpu_fraction, config, state))
        if not gdn_contenders:
            raise RuntimeError("No shortlisted GDN candidate could be prepared")

        gdn_samples = {
            (fraction, cpu_fraction): []
            for fraction, cpu_fraction, _config, _state in gdn_contenders
        }
        for _fraction, _cpu_fraction, config, state in gdn_contenders:
            _time_gdn_state_once(patch, gdn, gdn_x, config, state)
        for sample_index in range(_FINALIST_SAMPLES):
            offset = sample_index % len(gdn_contenders)
            ordered = gdn_contenders[offset:] + gdn_contenders[:offset]
            for fraction, cpu_fraction, config, state in ordered:
                gdn_samples[(fraction, cpu_fraction)].append(
                    _time_gdn_state_once(patch, gdn, gdn_x, config, state)
                )

        ranked_gdn: list[tuple[float, float, float, list[float]]] = []
        for fraction, cpu_fraction, _config, _state in gdn_contenders:
            samples_ms = gdn_samples[(fraction, cpu_fraction)]
            latency = statistics.median(samples_ms)
            ranked_gdn.append((latency, fraction, cpu_fraction, samples_ms))
            preview = min(ranked_gdn)
            _preview_phase(
                run,
                _GDN_SLOT,
                detail=(
                    f"Finalist best · ANE {preview[1]:.1%} · "
                    f"CPU {preview[2]:.1%} · "
                    f"GPU {1.0 - preview[1] - preview[2]:.1%}"
                ),
                latency_ms=preview[0],
                gdn_enabled=True,
                gdn_fraction=preview[1],
                cpu_enabled=preview[2] > 0,
                cpu_gdn_fraction=preview[2],
                fused_down=True,
            )
            logger.info(
                "[ane-tuner-gdn-finalist] ane=%.3f cpu=%.3f "
                "latency_ms=%.3f samples_ms=%s",
                fraction,
                cpu_fraction,
                latency,
                ",".join(f"{sample:.3f}" for sample in samples_ms),
            )
        ranked_gdn.sort()
        fastest_gdn_ms = ranked_gdn[0][0]
        tied_gdn = [
            result
            for result in ranked_gdn
            if result[0] <= fastest_gdn_ms * 1.005
        ]
        selected_gdn = min(
            tied_gdn,
            key=lambda result: (
                _median_absolute_deviation(result[3]),
                result[2],
                result[1],
                result[0],
            ),
        )
        gdn_ms, best_gdn, best_gdn_cpu, _samples = selected_gdn
        alternate = next(
            (
                result
                for result in ranked_gdn
                if (result[1], result[2]) != (best_gdn, best_gdn_cpu)
            ),
            None,
        )
        if alternate is not None:
            alternate_ms, gdn_alternate, gdn_cpu_alternate, _ = alternate
            gdn_uncertainty = (
                abs(alternate_ms - gdn_ms) / min(alternate_ms, gdn_ms)
            )
        logger.info(
            "[ane-tuner-gdn-choice] ane=%.3f cpu=%.3f latency_ms=%.3f "
            "alternate_ane=%s alternate_cpu=%s uncertainty=%.4f",
            best_gdn,
            best_gdn_cpu,
            gdn_ms,
            gdn_alternate,
            gdn_cpu_alternate,
            gdn_uncertainty,
        )
        del gdn_contenders
        mx.clear_cache()
        _complete_phase(
            run,
            _GDN_SLOT,
            detail=(
                f"ANE {best_gdn:.1%} · CPU {best_gdn_cpu:.1%} · "
                f"GPU {1.0 - best_gdn - best_gdn_cpu:.1%}"
            ),
            latency_ms=gdn_ms,
            gdn_enabled=True,
            gdn_fraction=best_gdn,
            cpu_enabled=best_gdn_cpu > 0,
            cpu_gdn_fraction=best_gdn_cpu,
            fused_down=True,
        )
    else:
        _complete_phase(
            run,
            _GDN_SLOT,
            detail=(
                "Disabled by tuner override"
                if not run.request.allow_ane_gdn
                else "Not eligible in this checkpoint"
            ),
            latency_ms=None,
            fused_down=True,
        )

    # Spend the one existing runner-up model load on the least certain
    # calibration decision. This improves stability without adding another
    # expensive full-model compile/reload cycle.
    alternate_mlp: float | None = None
    alternate_cpu: float | None = None
    alternate_threads: int | None = None
    alternate_gdn: float | None = None
    alternate_gdn_cpu: float | None = None
    alternate_reason: str | None = None
    if gdn_alternate is not None and gdn_uncertainty <= worker_uncertainty:
        alternate_mlp = best_mlp
        alternate_cpu = best_cpu
        alternate_threads = best_threads
        alternate_gdn = gdn_alternate
        alternate_gdn_cpu = gdn_cpu_alternate
        alternate_reason = "GDN topology"
    elif worker_alternate_threads is not None:
        alternate_mlp = worker_alternate_mlp
        alternate_cpu = worker_alternate_cpu
        alternate_threads = worker_alternate_threads
        alternate_gdn = best_gdn
        alternate_gdn_cpu = best_gdn_cpu
        alternate_reason = "CPU worker count"
    logger.info(
        "[ane-tuner-runner-up-choice] reason=%s worker_uncertainty=%.4f "
        "gdn_uncertainty=%.4f",
        alternate_reason,
        worker_uncertainty,
        gdn_uncertainty,
    )

    return _CalibrationChoice(
        mlp_fraction=best_mlp,
        cpu_fraction=best_cpu,
        cpu_down_fraction=0.0,
        cpu_gdn_fraction=best_gdn_cpu,
        gdn_enabled=best_gdn is not None,
        gdn_fraction=best_gdn,
        cpu_enabled=best_cpu > 0 or best_gdn_cpu > 0,
        cpu_threads=best_threads,
        cpu_shared_resource=cpu_shared,
        fused_down=True,
        alternate_mlp_fraction=alternate_mlp,
        alternate_cpu_fraction=alternate_cpu,
        alternate_cpu_threads=alternate_threads,
        alternate_gdn_fraction=alternate_gdn,
        alternate_cpu_gdn_fraction=alternate_gdn_cpu,
        alternate_reason=alternate_reason,
    )


async def _calibrate_components(
    run: ANETuningRun,
    engine: Any,
    base_settings: Any,
) -> _CalibrationChoice:
    # Bank compilation and the per-width timings hold the GIL-side thread for
    # the whole calibration, so run them on the MLX executor like every other
    # model-touching path; the event loop keeps serving results polling,
    # cancel, and health checks in the meantime.
    from omlx.engine_core import get_mlx_executor

    loop = asyncio.get_running_loop()
    future = loop.run_in_executor(
        get_mlx_executor(),
        _calibrate_components_sync,
        run,
        engine,
        base_settings,
    )
    cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
            run._cancel_calibration.set()
            run.phase = "cleaning_up"
            run.message = "Waiting for ANE calibration to stop..."
        except Exception:
            if not cancelled:
                raise
            break
    if cancelled:
        # Await the worker before unload can clear its temporary module state.
        try:
            future.result()
        except _CalibrationCancelled:
            pass
        except Exception:
            logger.debug("ANE calibration failed while cancelling", exc_info=True)
        raise asyncio.CancelledError
    return future.result()


def _make_calibration_block_caches(block: list[Any]) -> list[Any]:
    is_vlm = any(
        getattr(layer, "__class__", type).__module__.startswith("mlx_vlm")
        for layer in block
    )
    if is_vlm:
        from mlx_vlm.models.cache import ArraysCache, KVCache
    else:
        from mlx_lm.models.cache import ArraysCache, KVCache
    return [
        ArraysCache(size=2) if getattr(layer, "is_linear", False) else KVCache()
        for layer in block
    ]


def _causal_chunk_width_supported(engine: Any, sequence_length: int) -> bool:
    """True unless block-aware prefix caching caps delivered chunks below 2 * sequence_length."""
    scheduler = getattr(engine, "scheduler", None)
    if scheduler is None:
        inner_engine = getattr(getattr(engine, "_engine", None), "engine", None)
        scheduler = getattr(inner_engine, "scheduler", None)
    if scheduler is None or getattr(scheduler, "block_aware_cache", None) is None:
        return True
    config = getattr(scheduler, "config", None) or getattr(
        engine, "_scheduler_config", None
    )
    try:
        block_size = int(getattr(config, "paged_cache_block_size", 0) or 0)
    except (TypeError, ValueError):
        block_size = 0
    target_width = 2 * sequence_length
    if not (0 < block_size < target_width):
        return True
    # The baseline GPU-only engine starts with causal_pipeline=False, so
    # ArraysCache models (like dense Qwen3.5/3.6/3.8) default to block_size=2048.
    # Check whether reloading with causal_pipeline=True raises paged_cache_block_size
    # to >= 2 * sequence_length via Scheduler._align_paged_cache_block_size().
    model = (
        getattr(scheduler, "model", None)
        or getattr(engine, "_model", None)
        or getattr(engine, "_vlm_model", None)
    )
    if model is not None and hasattr(model, "make_cache"):
        try:
            from ..scheduler import paged_cache_block_size

            caches = model.make_cache()
            if caches is not None:
                step = int(getattr(config, "prefill_step_size", 0) or 0)
                aligned = paged_cache_block_size(
                    caches,
                    block_size,
                    step,
                    arrays_floor=target_width,
                )
                return aligned >= target_width
        except Exception:
            logger.debug(
                "Could not probe aligned paged_cache_block_size for causal ANE tuning",
                exc_info=True,
            )
    return False


def _calibrate_causal_pipeline_sync(
    run: ANETuningRun,
    model: Any,
    base_choice: _CalibrationChoice,
    dual_ane: bool,
    fast: Any,
    patch: Any,
    *,
    engine: Any = None,
) -> _CalibrationChoice:
    """Calibrate causal 2-chunk staggered pipelining on one 4-layer block.

    Evaluates high MLP ANE shares ([0.88, 0.92, 0.96, 1.0]) and optional
    Full-Attention q_proj gate offload on a real 3-GDN + 1-Full-Attention block
    at 2 * sequence_length tokens. Promotes the causal optimum when it
    outperforms GPU-only on the representative block, keeping a calibrated
    runner-up for full-model verification.
    """
    import mlx.core as mx

    if not _causal_chunk_width_supported(engine, run.request.sequence_length):
        logger.info(
            "Skipping causal 2-chunk ANE pipeline calibration: block-aware "
            "paged cache caps delivered chunks below 2 * sequence_length (%d)",
            2 * run.request.sequence_length,
        )
        return base_choice

    if not (
        run.request.allow_causal_pipeline
        and dual_ane
        and run.request.allow_ane_gdn
        and run.gdn_floor is not None
        and hasattr(fast, "ane_fw_events_available")
        and fast.ane_fw_events_available()
        and fast.has_symbol("ane_dual_launch")
        and fast.has_symbol("ane_dual_consume")
        and fast.has_symbol("ane_dual_only_t")
    ):
        return base_choice

    text_models = patch._find_qwen35_text_models(model)
    block: list[Any] | None = None
    for text_model in text_models:
        layers = list(getattr(text_model, "layers", ()))
        if len(layers) < 4:
            continue
        candidate_block = layers[:4]
        if (
            all(getattr(layer, "is_linear", False) for layer in candidate_block[:3])
            and not getattr(candidate_block[3], "is_linear", True)
            and all(patch._eligible_pair(layer.mlp) for layer in candidate_block)
            and all(patch._eligible_gdn(layer.linear_attn) for layer in candidate_block[:3])
        ):
            block = candidate_block
            break
    if block is None:
        return base_choice

    _check_calibration_cancelled(run)
    seq_len = run.request.sequence_length
    gdn_floor = float(run.gdn_floor)
    gdn_layers = block[:3]
    fa_layer = block[3]
    causal_fractions = _causal_mlp_fraction_grid()
    qgate_eligible = patch._eligible_attn_q_gate(fa_layer.self_attn)

    run.phase = "compiling_calibration"
    run.message = "Compiling 4-layer causal pipeline calibration bank…"
    prepared: list[tuple[str, Any, Any, Any, Any]] = []

    gdn_cfg = patch._AneGDNConfig(seq_len, gdn_floor, 8, True)
    for idx, layer in enumerate(gdn_layers):
        val = patch._prepare_gdn_for_bank(layer.linear_attn, gdn_cfg)
        if val is None or val[2] is None:
            return base_choice
        state, d0, d1 = val
        prepared.append(("gdn", idx, state, d0, d1))

    if qgate_eligible:
        qg_cfg = patch._AnePrefillConfig(seq_len, 1.0, 8, True, attn_q_gate=True)
        qg_val = patch._prepare_attn_q_gate_for_bank(fa_layer.self_attn, qg_cfg)
        if qg_val is not None:
            prepared.append(("qgate", 3, qg_val[0], qg_val[1], qg_val[2]))
        else:
            qgate_eligible = False

    valid_fractions: list[float] = []
    for frac in causal_fractions:
        frac_entries = []
        cfg = patch._AnePrefillConfig(seq_len, frac, 8, True)
        ok = True
        for idx, layer in enumerate(block):
            val = patch._prepare_pair_for_bank(layer.mlp, cfg)
            if val is None or val[2] is None:
                ok = False
                break
            frac_entries.append(("mlp", (idx, frac), val[0], val[1], val[2]))
        if ok:
            prepared.extend(frac_entries)
            valid_fractions.append(frac)

    if not valid_fractions:
        return base_choice

    dense0 = [entry[3] for entry in prepared]
    dense1 = [entry[4] for entry in prepared]
    mx.eval(*dense0, *dense1)
    banked = patch._compile_dual_banks(dense0, dense1, seq_len)
    if banked is None:
        logger.warning(
            "4-layer causal pipeline calibration bank failed to load; keeping "
            "sequential/fused calibration result"
        )
        return base_choice
    models0, models1, _ = banked
    for m0, m1 in zip(models0, models1, strict=True):
        patch._pair_dual_models(m0, m1)
    patch._warm_ane_models([*models0, *models1])

    gdn_states: dict[int, Any] = {}
    mlp_states: dict[tuple[int, float], Any] = {}
    qgate_state = None
    for idx, (kind, key, state, _, _) in enumerate(prepared):
        bound = replace(state, model=models0[idx], model1=models1[idx])
        if kind == "gdn":
            gdn_states[key] = bound
        elif kind == "qgate":
            qgate_state = bound
        elif kind == "mlp":
            mlp_states[key] = bound
    prepared.clear()
    mx.clear_cache()

    gate = block[0].mlp.gate_proj
    hidden_size = int(gate.weight.shape[1]) * 32 // int(gate.bits)
    x_4k = mx.zeros((1, 2 * seq_len, hidden_size), dtype=gate.scales.dtype)
    mx.eval(x_4k)

    def _time_gpu_block() -> float:
        is_vlm = fa_layer.__class__.__module__.startswith("mlx_vlm")
        if is_vlm:
            import importlib

            vlm_mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
            make_fa_mask = vlm_mod._create_qwen3_5_attention_mask
        else:
            from mlx_lm.models.base import create_attention_mask as make_fa_mask

        def _once() -> float:
            caches = _make_calibration_block_caches(block)
            fa_mask = make_fa_mask(x_4k, caches[3])
            h = x_4k
            started = time.perf_counter()
            for layer, c in zip(block, caches):
                h = layer(h, mask=None if layer.is_linear else fa_mask, cache=c)
            mx.eval(h)
            mx.synchronize()
            return (time.perf_counter() - started) * 1000.0

        _once()
        return statistics.median(_once() for _ in range(2))

    gpu_block_ms = _time_gpu_block()

    missing = object()
    saved: list[tuple[Any, str, Any]] = []
    for layer in block:
        for attr in ("_omlx_ane_prefill_state", "_omlx_ane_prefill_failed"):
            saved.append((layer.mlp, attr, getattr(layer.mlp, attr, missing)))
        if layer.is_linear:
            for attr in ("_omlx_ane_gdn_state", "_omlx_ane_gdn_failed"):
                saved.append(
                    (layer.linear_attn, attr, getattr(layer.linear_attn, attr, missing))
                )
        else:
            for attr in ("_omlx_ane_qgate_state", "_omlx_ane_qgate_failed"):
                saved.append(
                    (layer.self_attn, attr, getattr(layer.self_attn, attr, missing))
                )

    qgate_options = [False, True] if (qgate_eligible and qgate_state is not None) else [False]
    ranked: list[tuple[float, float, bool]] = []
    try:
        for idx, layer in enumerate(gdn_layers):
            layer.linear_attn._omlx_ane_gdn_state = gdn_states[idx]
            layer.linear_attn._omlx_ane_gdn_failed = False

        for frac in valid_fractions:
            for idx, layer in enumerate(block):
                layer.mlp._omlx_ane_prefill_state = mlp_states[(idx, frac)]
                layer.mlp._omlx_ane_prefill_failed = False
            for use_qgate in qgate_options:
                _check_calibration_cancelled(run)
                fa_layer.self_attn._omlx_ane_qgate_state = (
                    qgate_state if use_qgate else None
                )
                fa_layer.self_attn._omlx_ane_qgate_failed = False
                run.phase = "calibrating"
                run.message = (
                    f"Causal pipeline 4L: MLP {frac:.0%}, "
                    f"q_gate={'on' if use_qgate else 'off'}…"
                )

                def _run_causal_once() -> float:
                    caches = _make_calibration_block_caches(block)
                    started = time.perf_counter()
                    out = patch.run_qwen35_causal_pipeline_layers(
                        block,
                        x_4k,
                        caches,
                        sequence_length=seq_len,
                        variant=8,
                    )
                    mx.eval(out)
                    mx.synchronize()
                    return (time.perf_counter() - started) * 1000.0

                _run_causal_once()
                samples_ms = [_run_causal_once() for _ in range(3)]
                med_ms = statistics.median(samples_ms)
                ranked.append((med_ms, frac, use_qgate))
                logger.info(
                    "[ane-tuner-causal-4l] mlp=%.2f attn_mlp=%.2f q_gate=%s "
                    "latency_ms=%.2f gpu_ms=%.2f speedup=%.3fx",
                    frac,
                    frac,
                    use_qgate,
                    med_ms,
                    gpu_block_ms,
                    gpu_block_ms / max(med_ms, 1e-6),
                )
    finally:
        for target, attr, prev in saved:
            _restore_attr(target, attr, prev, missing)
        mx.clear_cache()

    if not ranked:
        return base_choice
    ranked.sort()
    best_ms, best_frac, best_qgate = ranked[0]
    if best_ms >= gpu_block_ms * 0.95:
        logger.info(
            "[ane-tuner-causal-4l] causal pipeline (%.2f ms) did not beat GPU "
            "(%.2f ms); keeping sequential/fused choice",
            best_ms,
            gpu_block_ms,
        )
        return base_choice

    second = ranked[1] if len(ranked) > 1 else None
    if second is not None and best_ms < gpu_block_ms * 0.72:
        _sec_ms, sec_frac, sec_qgate = second
        alt_causal = True
        alt_mlp = sec_frac
        alt_attn_mlp = sec_frac
        alt_qgate = sec_qgate
        alt_fused = False
        alt_cpu = 0.0
        alt_threads = base_choice.cpu_threads
        alt_gdn = gdn_floor
        alt_gdn_cpu = 0.0
        alt_reason = "causal pipeline split"
    else:
        alt_causal = False
        alt_mlp = base_choice.mlp_fraction
        alt_attn_mlp = None
        alt_qgate = False
        alt_fused = base_choice.fused_down
        alt_cpu = base_choice.cpu_fraction
        alt_threads = base_choice.cpu_threads
        alt_gdn = base_choice.gdn_fraction
        alt_gdn_cpu = base_choice.cpu_gdn_fraction
        alt_reason = "sequential/fused baseline"

    _complete_phase(
        run,
        _GATE_SLOT,
        detail=(
            f"Causal 2-chunk · MLP {best_frac:.0%} · "
            f"q_gate {'on' if best_qgate else 'off'} ({gpu_block_ms / best_ms:.2f}x 4L)"
        ),
        latency_ms=best_ms,
        mlp_fraction=best_frac,
        gdn_enabled=True,
        gdn_fraction=gdn_floor,
        causal_pipeline=True,
        attn_mlp_fraction=best_frac,
        attn_q_gate=best_qgate,
    )
    return _CalibrationChoice(
        mlp_fraction=best_frac,
        cpu_fraction=0.0,
        cpu_down_fraction=0.0,
        cpu_gdn_fraction=0.0,
        gdn_enabled=True,
        gdn_fraction=gdn_floor,
        cpu_enabled=False,
        cpu_threads=base_choice.cpu_threads,
        cpu_shared_resource=base_choice.cpu_shared_resource,
        fused_down=False,
        causal_pipeline=True,
        attn_mlp_fraction=best_frac,
        attn_q_gate=best_qgate,
        alternate_mlp_fraction=alt_mlp,
        alternate_cpu_fraction=alt_cpu,
        alternate_cpu_down_fraction=0.0 if alt_causal else base_choice.cpu_down_fraction,
        alternate_cpu_threads=alt_threads,
        alternate_gdn_fraction=alt_gdn,
        alternate_cpu_gdn_fraction=alt_gdn_cpu,
        alternate_fused_down=alt_fused,
        alternate_causal_pipeline=alt_causal,
        alternate_attn_mlp_fraction=alt_attn_mlp,
        alternate_attn_q_gate=alt_qgate,
        alternate_reason=alt_reason,
    )


def _calibrate_components_sync(
    run: ANETuningRun,
    engine: Any,
    base_settings: Any,
) -> _CalibrationChoice:
    import mlx.core as mx

    from ..custom_kernels.quant_matmul import ane as fast
    from ..patches import qwen35_ane_prefill as patch

    dual_ane = bool(getattr(base_settings, "qwen35_ane_prefill_dual_ane", True))

    model = _loaded_model(engine)
    modules = list(model.modules()) if hasattr(model, "modules") else []
    mlp = next((module for module in modules if patch._eligible_pair(module)), None)
    if mlp is None:
        raise RuntimeError("No eligible Qwen MLP layer is available for calibration")
    gdn = (
        next((module for module in modules if patch._eligible_gdn(module)), None)
        if run.request.allow_ane_gdn
        else None
    )
    if gdn is not None:
        run.gdn_floor = _min_viable_gdn_fraction(
            patch, gdn, 128 if dual_ane else 64
        )

    gate = mlp.gate_proj
    down = mlp.down_proj
    fused_supported = bool(
        dual_ane
        and fast.ane_swiglu_down_available()
        and all(
            int(getattr(linear, "bits", 0)) == 4
            and int(getattr(linear, "group_size", 0)) == 128
            for linear in (gate, mlp.up_proj, down)
        )
    )
    if fused_supported:
        fused_choice = _calibrate_fused_components_sync(
            run,
            base_settings,
            mlp,
            gdn,
            fast,
            patch,
        )
        return _calibrate_causal_pipeline_sync(
            run, model, fused_choice, dual_ane, fast, patch, engine=engine
        )

    bits = int(gate.bits)
    cpu_gate_supported = bool(
        run.request.allow_cpu
        and bits in (4, 5, 6, 8)
        and gate.scales.dtype == mx.float16
        and mlp.up_proj.scales.dtype == mx.float16
        and fast.has_symbol(
            patch._cpu_gate_kernel_symbol(bits, dual=dual_ane)
        )
    )
    cpu_down_supported = bool(
        run.request.allow_cpu
        and gate.scales.dtype == mx.float16
        and down.scales.dtype == mx.float16
        and fast.has_symbol("cpu_fp16_affine_qmm_t")
    )
    gdn_cpu_supported = bool(
        run.request.allow_cpu
        and run.request.allow_cpu_gdn
        and run.request.allow_ane_gdn
        and gdn is not None
        and gate.scales.dtype == mx.float16
        and gdn.in_proj_qkv.scales.dtype == mx.float16
        and fast.has_symbol(patch._cpu_gdn_kernel_symbol(dual=dual_ane))
    )
    cpu_shared = bool(
        (cpu_gate_supported or cpu_down_supported or gdn_cpu_supported)
        and run.request.allow_cpu_shared_resource
        and getattr(base_settings, "qwen35_ane_prefill_cpu_shared_resource", True)
        and fast.cpu_shared_resource_available()
    )
    cpu_threads = _CALIBRATION_CPU_THREADS
    fractions = run.fractions
    cpu_fractions = (
        _cpu_fraction_grid()
        if cpu_gate_supported and run.request.allow_cpu_gate
        else [0.0]
    )
    down_fractions = (
        _cpu_down_fraction_grid()
        if cpu_down_supported and run.request.allow_cpu_down
        else [0.0]
    )
    gdn_cpu_fractions = (
        _cpu_gdn_fraction_grid() if gdn_cpu_supported else [0.0]
    )

    run.phase = "compiling_calibration"
    run.message = "Compiling representative ANE calibration bank…"
    prepared: list[tuple[str, float, Any, Any, Any]] = []
    for fraction in fractions:
        config = patch._AnePrefillConfig(
            run.request.sequence_length,
            fraction,
            8,
            dual_ane,
            cpu_threads=cpu_threads,
            cpu_shared_resource=cpu_shared,
        )
        value = patch._prepare_pair_for_bank(mlp, config)
        if value is not None:
            state, dense0, dense1 = value
            prepared.append(("mlp", fraction, state, dense0, dense1))
    if gdn is not None and run.gdn_floor is not None:
        for fraction in [float(run.gdn_floor)]:
            config = patch._AneGDNConfig(
                run.request.sequence_length, fraction, 8, dual_ane
            )
            value = patch._prepare_gdn_for_bank(gdn, config)
            if value is not None:
                state, dense0, dense1 = value
                prepared.append(("gdn", fraction, state, dense0, dense1))
    if not any(kind == "mlp" for kind, *_ in prepared):
        raise RuntimeError("No valid MLP calibration widths could be prepared")

    dense0 = [entry[3] for entry in prepared]
    if dual_ane:
        dense1 = [entry[4] for entry in prepared]
        if any(weight is None for weight in dense1):
            raise RuntimeError("A dual-ANE calibration width was prepared incompletely")
        mx.eval(*dense0, *dense1)
        banked = patch._compile_dual_banks(
            dense0,
            dense1,
            run.request.sequence_length,
        )
        if banked is None:
            raise RuntimeError("Representative ANE calibration bank could not be loaded")
        models0, models1, _ = banked
    else:
        mx.eval(*dense0)
        single_banked = patch._compile_single_banks(
            dense0, run.request.sequence_length
        )
        if single_banked is None:
            raise RuntimeError("Representative ANE calibration bank could not be loaded")
        models0, _ = single_banked
        models1 = [None] * len(models0)
    ane_models: dict[tuple[str, float], tuple[Any, Any, Any]] = {}
    for index, (kind, fraction, state, _, _) in enumerate(prepared):
        ane_models[(kind, fraction)] = (models0[index], models1[index], state)

    valid_mlp_fractions = [
        fraction for fraction in fractions if ("mlp", fraction) in ane_models
    ]
    valid_gdn_fractions = [
        fraction
        for fraction in ([float(run.gdn_floor)] if run.gdn_floor is not None else [])
        if ("gdn", fraction) in ane_models
    ]
    # The loaded private programs own their compiled weight blobs. Release the
    # much larger temporary FP32 source slices before allocating CPU variants.
    prepared.clear()
    mx.clear_cache()
    run.total = (
        3
        + len(valid_mlp_fractions) * len(cpu_fractions)
        + len(down_fractions)
        + len(valid_gdn_fractions) * len(gdn_cpu_fractions)
    )

    input_dim = int(gate.weight.shape[1]) * 32 // bits
    x = mx.zeros(
        (1, run.request.sequence_length, input_dim), dtype=gate.scales.dtype
    )
    mx.eval(x)
    calibration_repeats = _COARSE_SAMPLES

    _set_phase_running(run, _GATE_SLOT, "Balancing MLP gate/up across ANE, CPU and GPU…")
    gate_results: list[tuple[float, float, float]] = []
    for fraction in valid_mlp_fractions:
        model0, model1, _ = ane_models[("mlp", fraction)]
        for cpu_fraction in cpu_fractions:
            config = patch._AnePrefillConfig(
                run.request.sequence_length,
                fraction,
                8,
                dual_ane,
                cpu_fraction=cpu_fraction,
                cpu_threads=cpu_threads,
                cpu_shared_resource=cpu_shared,
            )
            state = patch._prepare_pair_runtime_state(
                mlp, config, model0, model1
            )
            if state is None:
                continue
            latency = _time_mlp_state(
                patch, mlp, x, config, state, calibration_repeats
            )
            gate_results.append((latency, fraction, cpu_fraction))
            preview = min(gate_results)
            _preview_phase(
                run,
                _GATE_SLOT,
                detail=(
                    f"Current best · ANE {preview[1]:.1%} · "
                    f"CPU {preview[2]:.1%}"
                ),
                latency_ms=preview[0],
                mlp_fraction=preview[1],
                cpu_enabled=preview[2] > 0,
                cpu_fraction=preview[2],
            )
            run.current += 1
            run.message = (
                f"MLP gate/up: ANE {fraction:.1%}, CPU {cpu_fraction:.1%}…"
            )
    if not gate_results:
        raise RuntimeError("Every representative MLP gate/up candidate failed")
    gate_ms, best_mlp, best_cpu = min(gate_results)
    _complete_phase(
        run,
        _GATE_SLOT,
        detail=f"ANE {best_mlp:.1%} · CPU {best_cpu:.1%}",
        latency_ms=gate_ms,
        mlp_fraction=best_mlp,
        cpu_enabled=best_cpu > 0,
        cpu_fraction=best_cpu,
    )

    _set_phase_running(run, _DOWN_SLOT, "Balancing MLP down projection across CPU and GPU…")
    down_results: list[tuple[float, float]] = []
    model0, model1, _ = ane_models[("mlp", best_mlp)]
    for down_fraction in down_fractions:
        config = patch._AnePrefillConfig(
            run.request.sequence_length,
            best_mlp,
            8,
            dual_ane,
            cpu_fraction=best_cpu,
            cpu_down_fraction=down_fraction,
            cpu_threads=cpu_threads,
            cpu_shared_resource=cpu_shared,
        )
        state = patch._prepare_pair_runtime_state(mlp, config, model0, model1)
        if state is None:
            continue
        latency = _time_mlp_state(
            patch, mlp, x, config, state, calibration_repeats
        )
        down_results.append((latency, down_fraction))
        preview = min(down_results)
        _preview_phase(
            run,
            _DOWN_SLOT,
            detail=(
                f"Current best · CPU {preview[1]:.1%} · "
                f"GPU {1.0 - preview[1]:.1%}"
            ),
            latency_ms=preview[0],
            mlp_fraction=best_mlp,
            cpu_enabled=best_cpu > 0 or preview[1] > 0,
            cpu_fraction=best_cpu,
            cpu_down_fraction=preview[1],
        )
        run.current += 1
        run.message = f"MLP down projection: CPU {down_fraction:.1%}…"
    if not down_results:
        raise RuntimeError("Every representative down-projection candidate failed")
    down_ms, best_down = min(down_results)
    _complete_phase(
        run,
        _DOWN_SLOT,
        detail=f"CPU {best_down:.1%} · GPU {1.0 - best_down:.1%}",
        latency_ms=down_ms,
        mlp_fraction=best_mlp,
        cpu_enabled=best_cpu > 0 or best_down > 0,
        cpu_fraction=best_cpu,
        cpu_down_fraction=best_down,
    )

    best_gdn: float | None = None
    best_gdn_cpu = 0.0
    if gdn is not None and valid_gdn_fractions:
        _set_phase_running(run, _GDN_SLOT, "Balancing GDN across ANE and GPU…")
        qkv = patch._gdn_linears(gdn)[0]
        qkv_bits = int(qkv.bits)
        gdn_input_dim = int(qkv.weight.shape[1]) * 32 // qkv_bits
        gdn_x = mx.zeros(
            (1, run.request.sequence_length, gdn_input_dim), dtype=qkv.scales.dtype
        )
        mx.eval(gdn_x)
        gdn_results: list[tuple[float, float, float]] = []
        for fraction in valid_gdn_fractions:
            model0, model1, _ = ane_models[("gdn", fraction)]
            for cpu_fraction in gdn_cpu_fractions:
                config = patch._AneGDNConfig(
                    run.request.sequence_length,
                    fraction,
                    8,
                    dual_ane,
                    cpu_fraction=cpu_fraction,
                    cpu_threads=cpu_threads,
                    cpu_shared_resource=cpu_shared,
                )
                state = patch._prepare_gdn_runtime_state(
                    gdn, config, model0, model1
                )
                if state is None:
                    continue
                latency = _time_gdn_state(
                    patch, gdn, gdn_x, config, state, calibration_repeats
                )
                gdn_results.append((latency, fraction, cpu_fraction))
                preview = min(gdn_results)
                _preview_phase(
                    run,
                    _GDN_SLOT,
                    detail=(
                        f"Current best · ANE {preview[1]:.1%} · "
                        f"CPU {preview[2]:.1%} · "
                        f"GPU {1.0 - preview[1] - preview[2]:.1%}"
                    ),
                    latency_ms=preview[0],
                    gdn_enabled=True,
                    gdn_fraction=preview[1],
                    cpu_enabled=preview[2] > 0,
                    cpu_gdn_fraction=preview[2],
                )
                run.current += 1
                run.message = (
                    f"GDN: ANE {fraction:.1%}, CPU {cpu_fraction:.1%}…"
                )
        if not gdn_results:
            raise RuntimeError("Every representative GDN candidate failed")
        gdn_ms, best_gdn, best_gdn_cpu = min(gdn_results)
        _complete_phase(
            run,
            _GDN_SLOT,
            detail=(
                f"ANE {best_gdn:.1%} · CPU {best_gdn_cpu:.1%} · "
                f"GPU {1.0 - best_gdn - best_gdn_cpu:.1%}"
            ),
            latency_ms=gdn_ms,
            gdn_enabled=True,
            gdn_fraction=best_gdn,
            cpu_enabled=best_gdn_cpu > 0,
            cpu_gdn_fraction=best_gdn_cpu,
        )
    else:
        _complete_phase(
            run,
            _GDN_SLOT,
            detail=(
                "Disabled by tuner override"
                if not run.request.allow_ane_gdn
                else "Not eligible in this checkpoint"
            ),
            latency_ms=None,
            gdn_enabled=False,
        )

    seq_choice = _CalibrationChoice(
        mlp_fraction=best_mlp,
        cpu_fraction=best_cpu,
        cpu_down_fraction=best_down,
        cpu_gdn_fraction=best_gdn_cpu,
        gdn_enabled=best_gdn is not None,
        gdn_fraction=best_gdn,
        cpu_enabled=best_cpu > 0 or best_down > 0 or best_gdn_cpu > 0,
        cpu_threads=cpu_threads,
        cpu_shared_resource=cpu_shared,
    )
    return _calibrate_causal_pipeline_sync(
        run, model, seq_choice, dual_ane, fast, patch, engine=engine
    )


async def run_tuning(run: ANETuningRun, engine_pool: Any) -> None:
    if run.request.backend == "k2":
        await _run_k2_tuning(run, engine_pool)
        return
    if run.request.backend == "mistral5":
        await _run_mistral5_tuning(run, engine_pool)
        return
    if run.request.backend == "qwen4":
        await _run_qwen4_tuning(run, engine_pool)
        return
    if run.request.backend == "glimmer":
        await _run_glimmer_tuning(run, engine_pool)
        return
    # The serve path skips ANE gracefully when the private runtime is
    # missing, but the tuner used to find out only deep inside the
    # bank-split ladder — failing the run and leaving the model unloaded
    # (#3044, M2 Ultra). Probe up front, before anything is pinned or
    # unloaded, and return a completed GPU-only verdict: on such a machine
    # that IS the tuning answer, not an error.
    try:
        from ..custom_kernels.quant_matmul import ane as fast

        runtime_available = fast.ane_available()
        bank_available = fast.ane_bank_compiler_available()
    except Exception:
        # Never let the guard itself break tuning; fail open and let the
        # ladder report whatever is actually wrong.
        runtime_available = True
        bank_available = True
    if not bank_available:
        reason = (
            "the private ANE runtime is unavailable on this machine"
            if not runtime_available
            else "the private ANE procedure-bank compiler is missing from "
            "this build"
        )
        logger.warning(
            "ANE tuning for %s skipped: %s; recommending GPU-only",
            run.request.model_id,
            reason,
        )
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = f"ANE unavailable: {reason}"
        run.recommendation = {
            "enabled": False,
            "mlp_fraction": None,
            "gdn_enabled": False,
            "gdn_fraction": None,
            "fused_down": False,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = (
            f"ANE prefill is not usable here ({reason}); GPU-only recommended"
        )
        return

    previous_speed_priority = _pin_speed_priority(engine_pool)
    active_slot = _GPU_SLOT
    try:
        settings_manager = getattr(engine_pool, "_settings_manager", None)
        if settings_manager is None:
            raise RuntimeError("Model settings are unavailable")
        base_settings = settings_manager.get_settings(run.request.model_id)
        if hardware.parse_chip_info(hardware.get_chip_name())[1] != "Ultra":
            base_settings = replace(base_settings, qwen35_ane_prefill_dual_ane=False)

        run.phase = "unloading"
        run.message = "Unloading models before tuning…"
        for model_id in list(engine_pool.get_loaded_model_ids()):
            await engine_pool._unload_engine(model_id)

        baseline = _Candidate("GPU only", False)
        await _measure_result_slot(
            run, _GPU_SLOT, engine_pool, base_settings, baseline
        )

        gpu_settings = _settings_for_candidate(base_settings, run.request, baseline)
        engine = await engine_pool.get_engine(
            run.request.model_id,
            force_lm=True,
            runtime_settings=gpu_settings,
        )
        active_slot = _GATE_SLOT
        choice = await _calibrate_components(run, engine, base_settings)
        # Release the calibration engine before staging the verify engine:
        # this local reference kept the full model alive across the reload,
        # doubling residency and OOMing 48 GB machines at the verify slot
        # (issue #2908).
        engine = None

        candidate = _Candidate(
            label="Predicted optimum",
            enabled=True,
            mlp_fraction=choice.mlp_fraction,
            gdn_enabled=choice.gdn_enabled,
            gdn_fraction=choice.gdn_fraction,
            cpu_enabled=choice.cpu_enabled,
            cpu_fraction=choice.cpu_fraction,
            cpu_down_fraction=choice.cpu_down_fraction,
            cpu_gdn_fraction=choice.cpu_gdn_fraction,
            fused_down=choice.fused_down,
            cpu_threads=choice.cpu_threads,
            causal_pipeline=choice.causal_pipeline,
            attn_mlp_fraction=choice.attn_mlp_fraction,
            attn_q_gate=choice.attn_q_gate,
        )
        active_slot = _VERIFY_SLOT
        await _measure_result_slot(
            run, _VERIFY_SLOT, engine_pool, base_settings, candidate
        )

        profiled = _profile_refinement(
            candidate,
            run.results[_VERIFY_SLOT],
            gdn_floor=run.gdn_floor,
        )
        gdn_profile_changed = any(
            getattr(profiled, name) != getattr(candidate, name)
            for name in ("gdn_fraction", "cpu_gdn_fraction")
        )
        if choice.causal_pipeline and choice.alternate_mlp_fraction is not None:
            alt_is_causal = bool(choice.alternate_causal_pipeline)
            alt_is_fused = bool(choice.alternate_fused_down)
            alt_cpu = float(choice.alternate_cpu_fraction or 0.0)
            alt_gdn_cpu = float(choice.alternate_cpu_gdn_fraction or 0.0)
            refined = _Candidate(
                label=(
                    f"Full-model {choice.alternate_reason} runner-up"
                    if choice.alternate_reason
                    else "Full-model causal runner-up"
                ),
                enabled=True,
                mlp_fraction=choice.alternate_mlp_fraction,
                gdn_enabled=(
                    choice.alternate_gdn_fraction is not None
                    if not alt_is_causal
                    else True
                ),
                gdn_fraction=(
                    choice.alternate_gdn_fraction
                    if choice.alternate_gdn_fraction is not None
                    else candidate.gdn_fraction
                ),
                cpu_enabled=bool(
                    not alt_is_causal
                    and (alt_cpu or alt_gdn_cpu or choice.alternate_cpu_down_fraction)
                ),
                cpu_fraction=0.0 if alt_is_causal else alt_cpu,
                cpu_down_fraction=choice.alternate_cpu_down_fraction,
                cpu_gdn_fraction=0.0 if alt_is_causal else alt_gdn_cpu,
                fused_down=alt_is_fused,
                cpu_threads=choice.alternate_cpu_threads or choice.cpu_threads,
                causal_pipeline=alt_is_causal,
                attn_mlp_fraction=choice.alternate_attn_mlp_fraction,
                attn_q_gate=bool(choice.alternate_attn_q_gate),
            )
            refinement_changed = True
        elif choice.fused_down and gdn_profile_changed:
            # The representative GDN call cannot reproduce contention with all
            # surrounding layers. Let the aggregate three-sample native profile
            # propose a stateless correction and spend the existing runner-up
            # load validating it end to end.
            refined = replace(
                candidate,
                label="Full-model profile-refined GDN",
                gdn_fraction=profiled.gdn_fraction,
                cpu_gdn_fraction=profiled.cpu_gdn_fraction,
            )
            refinement_changed = True
            logger.info(
                "[ane-tuner-full-model-correction] gdn=%.3f->%.3f "
                "cpu_gdn=%.3f->%.3f",
                float(candidate.gdn_fraction or 0.0),
                float(refined.gdn_fraction or 0.0),
                float(candidate.cpu_gdn_fraction or 0.0),
                float(refined.cpu_gdn_fraction or 0.0),
            )
        elif choice.fused_down and choice.alternate_cpu_threads is not None:
            refined = replace(
                candidate,
                label=(
                    f"Full-model {choice.alternate_reason} runner-up"
                    if choice.alternate_reason
                    else "Full-model calibration runner-up"
                ),
                mlp_fraction=choice.alternate_mlp_fraction,
                cpu_fraction=choice.alternate_cpu_fraction,
                cpu_threads=choice.alternate_cpu_threads,
                gdn_fraction=(
                    choice.alternate_gdn_fraction
                    if choice.alternate_gdn_fraction is not None
                    else candidate.gdn_fraction
                ),
                cpu_gdn_fraction=(
                    choice.alternate_cpu_gdn_fraction
                    if choice.alternate_cpu_gdn_fraction is not None
                    else candidate.cpu_gdn_fraction
                ),
            )
            refinement_changed = True
        else:
            refined = profiled
            refinement_changed = any(
                getattr(refined, name) != getattr(candidate, name)
                for name in (
                    "mlp_fraction",
                    "cpu_fraction",
                    "gdn_fraction",
                    "cpu_gdn_fraction",
                    "cpu_threads",
                )
            )
        if refinement_changed:
            active_slot = _REFINE_SLOT
            try:
                await _measure_result_slot(
                    run, _REFINE_SLOT, engine_pool, base_settings, refined
                )
            except Exception as exc:
                # The verified prediction stays a valid answer; only this
                # follow-up candidate is dropped.
                logger.warning(
                    "ANE tuning skipped %s for %s",
                    refined.label,
                    run.request.model_id,
                    exc_info=True,
                )
                run.termination_reason = (
                    f"Skipped {refined.label} after it failed: "
                    f"{_exception_reason(exc)}"
                )
        else:
            _complete_phase(
                run,
                _REFINE_SLOT,
                detail="Initial prediction was already balanced",
                latency_ms=None,
                mlp_fraction=refined.mlp_fraction,
                gdn_enabled=refined.gdn_enabled,
                gdn_fraction=refined.gdn_fraction,
                cpu_enabled=refined.cpu_enabled,
                cpu_fraction=refined.cpu_fraction,
                cpu_down_fraction=refined.cpu_down_fraction,
                cpu_gdn_fraction=refined.cpu_gdn_fraction,
                fused_down=refined.fused_down,
                cpu_threads=refined.cpu_threads,
            )
            run.current += 1

        baseline_result = run.results[_GPU_SLOT]
        completed = [
            run.results[index]
            for index in (_VERIFY_SLOT, _REFINE_SLOT)
            if run.results[index]["processing_tps"] is not None
        ]
        best = max(completed, key=lambda result: result["processing_tps"])
        if (
            best["processing_tps"] is None
            or best["speedup_percent"] is None
            or best["speedup_percent"] < 1.0
        ):
            best = baseline_result
        # The persisted recommendation must match what actually ran: when the
        # winning slot's profile proves GDN executed 0 operations (while MLP
        # profiling worked), gdn_enabled would only mislead (issue #2899).
        gdn_enabled = bool(best["gdn_enabled"])
        gdn_fraction = best["gdn_fraction"]
        profile = best.get("_profile") or {}
        mlp_ops = float((profile.get("mlp") or {}).get("operations", 0) or 0)
        gdn_ops = float((profile.get("gdn") or {}).get("operations", 0) or 0)
        if gdn_enabled and mlp_ops > 0 and gdn_ops <= 0:
            logger.warning(
                "ANE tuner: recommended slot ran 0 GDN operations "
                "(gdn_fraction=%s is below this model's floor %s); "
                "persisting the recommendation with GDN disabled",
                gdn_fraction,
                run.gdn_floor,
            )
            gdn_enabled = False
            gdn_fraction = None
        tail_padding_min_tokens = _tail_padding_min_tokens(
            run.request.sequence_length,
            baseline_result.get("processing_tps"),
            best.get("processing_tps") if best.get("enabled") else None,
        )
        run.recommendation = {
            "enabled": bool(best["enabled"]),
            "dual_ane": base_settings.qwen35_ane_prefill_dual_ane,
            "mlp_fraction": best["mlp_fraction"],
            "gdn_enabled": gdn_enabled,
            "gdn_fraction": gdn_fraction,
            "cpu_enabled": bool(best.get("cpu_enabled", False)),
            "cpu_fraction": best.get("cpu_fraction"),
            "cpu_down_fraction": best.get("cpu_down_fraction"),
            "cpu_gdn_fraction": best.get("cpu_gdn_fraction"),
            "fused_down": bool(best.get("fused_down", False)),
            "causal_pipeline": bool(best.get("causal_pipeline", False)),
            "attn_mlp_fraction": best.get("attn_mlp_fraction"),
            "attn_q_gate": bool(best.get("attn_q_gate", False)),
            "cpu_threads": best.get("cpu_threads") or choice.cpu_threads,
            "cpu_shared_resource": choice.cpu_shared_resource,
            "processing_tps": best["processing_tps"],
            "speedup_percent": best["speedup_percent"],
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": tail_padding_min_tokens,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = "Tuning complete"
    except asyncio.CancelledError:
        run.status = "cancelled"
        run.phase = "cancelled"
        run.message = "Tuning cancelled"
        interrupted = next(
            (
                result
                for result in run.results
                if result["state"] == "running"
            ),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "cancelled"
            interrupted["error"] = "Cancelled by user"
        run.termination_reason = (
            f"Cancelled by user after {run.current} of {run.total} tests completed."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("ANE tuning failed for %s", run.request.model_id)
        run.status = "error"
        run.phase = "error"
        run.error_message = _exception_reason(exc)
        interrupted = next(
            (
                result
                for result in run.results
                if result["state"] == "running"
            ),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "failed"
            interrupted["error"] = run.error_message
        run.termination_reason = (
            f"Stopped after {run.current} of {run.total} tests: "
            f"{run.error_message}"
        )
        run.message = "Tuning stopped early"
        baseline_result = run.results[_GPU_SLOT]
        if (
            run.recommendation is None
            and baseline_result.get("processing_tps") is not None
        ):
            # A completed GPU-only baseline is still a valid answer: keep ANE
            # off. Discarding it because a later measurement failed would
            # throw away the one number the run did establish.
            run.recommendation = {
                "enabled": False,
                "mlp_fraction": None,
                "gdn_enabled": False,
                "gdn_fraction": None,
                "fused_down": False,
                "processing_tps": baseline_result["processing_tps"],
                "speedup_percent": baseline_result.get("speedup_percent"),
                "sequence_length": run.request.sequence_length,
                "tail_padding_min_tokens": 0,
            }
    finally:
        _restore_speed_priority(engine_pool, previous_speed_priority)
        terminal = run.status, run.phase, run.message
        run.status = "running"
        run.phase = "cleaning_up"
        run.message = "Unloading the test model..."
        try:
            if run.request.model_id in engine_pool.get_loaded_model_ids():
                await engine_pool._unload_engine(run.request.model_id)
        except Exception:
            logger.warning("Failed to unload model after ANE tuning", exc_info=True)
        finally:
            run.status, run.phase, run.message = terminal


def _validate_k2_tuning_model(model: Any) -> None:
    """Check loaded MLP weights, not the checkpoint's activation dtype."""
    import mlx.nn as nn

    for layer in model.layers[:-1]:
        mlp = getattr(layer.mlp, "shared_experts", layer.mlp)
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(mlp, name)
            if (
                not isinstance(projection, nn.QuantizedLinear)
                or projection.mode != "affine"
                or projection.bits > 8
            ):
                raise ValueError(
                    "Automatic K2 tuning requires affine MLP weights at eight bits "
                    "or below. You can still enable ANE directly."
                )


def _k2_candidates(config: dict[str, Any]) -> list[_Candidate]:
    dense_layers = set(config.get("mlp_only_layers", []))
    sparse = [
        bool(
            config.get("num_experts", 0)
            and i not in dense_layers
            and (i + 1) % config.get("decoder_sparse_step", 1) == 0
        )
        for i in range(config["num_hidden_layers"] - 1)
    ]
    candidates = [_Candidate("GPU only", False, backend="k2")]
    shares = (
        [(1 / 3, 0), (1 / 3, 1 / 3), (1 / 3, 1), (0.5, 1)]
        if any(sparse)
        else [(1 / 3, 1), (0.5, 1)]
    )
    seen = set()
    for dense, shared in shares:
        if all(sparse) and shared == 0:
            continue
        key = (dense if not all(sparse) else 0, shared if any(sparse) else 0)
        if key in seen:
            continue
        seen.add(key)
        label = (
            f"Dense {dense:.0%}, shared {shared:.0%}"
            if any(sparse)
            else f"Dense {dense:.0%}"
        )
        candidates.append(
            _Candidate(label, True, dense, backend="k2", shared_fraction=shared)
        )
    return candidates


async def _run_k2_tuning(run: ANETuningRun, engine_pool: Any) -> None:
    run.results = []
    run.total = run.current = 0
    run.deadline = time.monotonic() + 180
    previous = _pin_speed_priority(engine_pool)
    try:
        from ..custom_kernels.quant_matmul import ane as fast

        if not fast.ane_available() or not hasattr(
            fast._ext, "ane_compile_program"
        ):
            raise RuntimeError("K2 tuning requires the native ANE extension")
        manager = getattr(engine_pool, "_settings_manager", None)
        if manager is None:
            raise RuntimeError("Model settings are unavailable")
        base = manager.get_settings(run.request.model_id)
        entry = engine_pool.get_entry(run.request.model_id)
        config = json.loads((Path(entry.model_path) / "config.json").read_text())
        candidates = _k2_candidates(config)
        run.results = [_empty_result(candidate) for candidate in candidates]
        steps = 2 + max(3, run.request.repeats)
        run.total = len(candidates) * steps
        for model_id in list(engine_pool.get_loaded_model_ids()):
            await engine_pool._unload_engine(model_id)
        for slot, candidate in enumerate(candidates):
            await _measure_result_slot(run, slot, engine_pool, base, candidate)
        _check_k2_budget(run)
        best = max(run.results, key=lambda result: result["processing_tps"])
        if best["speedup_percent"] < 1.0:
            best = run.results[_GPU_SLOT]
        run.recommendation = {
            **{
                key: best[key]
                for key in (
                    "backend",
                    "enabled",
                    "mlp_fraction",
                    "shared_fraction",
                    "processing_tps",
                    "speedup_percent",
                    "gdn_enabled",
                )
            },
            "sequence_length": run.request.sequence_length,
        }
        run.status = run.phase = "completed"
        run.current = run.total
        run.message = "Tuning complete"
    except _K2BudgetExpired:
        run.status = run.phase = "completed"
        run.recommendation = None
        run.message = run.termination_reason = "Run interrupted at 3 minutes"
    except asyncio.CancelledError:
        run.status = run.phase = "cancelled"
        run.message = run.termination_reason = "Tuning cancelled"
    except Exception as exc:
        run.status = run.phase = "error"
        run.error_message = run.termination_reason = _exception_reason(exc)
        run.message = "K2 tuning stopped"
    finally:
        _restore_speed_priority(engine_pool, previous)
        terminal = run.status, run.phase, run.message
        run.status = "running"
        run.phase = "cleaning_up"
        run.message = "Unloading the test model…"
        try:
            if run.request.model_id in engine_pool.get_loaded_model_ids():
                await engine_pool._unload_engine(run.request.model_id)
        except Exception as exc:
            logger.warning("Failed to unload model after K2 tuning", exc_info=True)
            terminal = "error", "error", "Test model cleanup failed"
            run.recommendation = None
            run.error_message = run.termination_reason = _exception_reason(exc)
        finally:
            run.status, run.phase, run.message = terminal


_M5_GDP_SLOT = 1
_M5_FFN_SLOT = 2
_M5_VERIFY_SLOT = 3
_M5_RUNNER_UP_SLOT = 4


@dataclass(frozen=True)
class _Mistral5CalibrationChoice:
    dual_ane: bool
    gdn_enabled: bool
    gdn_fraction: float
    mlp_fraction: float
    shared_fraction: float
    runner_up_gdn_fraction: float | None = None
    runner_up_mlp_fraction: float | None = None
    runner_up_shared_fraction: float | None = None
    runner_up_reason: str | None = None


def _time_mistral5_layer(layer: Any, streams: Any, repeats: int = 5) -> float:
    import mlx.core as mx

    # Warmup (compiles/jits ANE & Metal pipelines)
    out, _ = layer(streams, mask=None, cache=None)
    mx.eval(out)
    mx.synchronize()

    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out, _ = layer(streams, mask=None, cache=None)
        mx.eval(out)
        mx.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def _calibrate_mistral5_sync(
    run: ANETuningRun,
    engine: Any,
    base_settings: Any,
) -> _Mistral5CalibrationChoice:
    import mlx.core as mx

    from ..patches.mistral_large5.ane_prefill import (
        disable_mistral5_ane_prefill,
        enable_layers_for_calibration,
        find_representative_layers,
    )

    model = _loaded_model(engine)
    moe_layer, dense_layer = find_representative_layers(model)
    if moe_layer is None and dense_layer is None:
        raise RuntimeError(
            "No eligible Mistral Large 5 affine GDP/FFN layers found for ANE tuning."
        )

    seq_len = int(run.request.sequence_length)
    dual_ane = bool(getattr(base_settings, "qwen35_ane_prefill_dual_ane", True))
    lang = getattr(model, "language_model", model)
    inner = getattr(lang, "model", None)
    ref_layer = moe_layer or dense_layer
    num_streams = int(
        getattr(inner, "num_residual_streams", 0)
        or ref_layer.attention_wide_residual.read_logit.shape[0]
    )
    hidden_size = int(ref_layer.input_layernorm.weight.shape[0])
    embed_dtype = mx.bfloat16
    with suppress(Exception):
        embed_dtype = ref_layer.self_attn.wqkv_gate.scales.dtype

    streams = (
        mx.random.normal((1, seq_len, num_streams, hidden_size)).astype(embed_dtype)
        * 0.5
    )
    mx.eval(streams)

    effective_dual = dual_ane
    best_gdn = 0.0
    best_mlp = 0.0
    best_shared = 0.0
    runner_up_gdn: float | None = None
    runner_up_mlp: float | None = None
    runner_up_shared: float | None = None
    runner_up_reason: str | None = None

    try:
        # Stage 1: Shortcut-MoE + GDP wqkv_gate overlap calibration
        _set_phase_running(
            run, _M5_GDP_SLOT, "Calibrating Shortcut-MoE + GDP wqkv_gate ANE split…"
        )
        if moe_layer is not None and run.request.allow_ane_gdn:
            disable_mistral5_ane_prefill(model)
            gpu_moe_ms = _time_mistral5_layer(moe_layer, streams, repeats=4)
            run.current += 1
            best_moe_ms = gpu_moe_ms
            gdn_grid = (0.50, 0.75, 1.0)
            gdn_timings: list[tuple[float, float]] = [(0.0, gpu_moe_ms)]
            for frac in gdn_grid:
                _check_calibration_cancelled(run)
                run.message = (
                    f"Calibrating Shortcut-MoE GDP wqkv_gate (fraction={frac:.2f})…"
                )
                eff_dual, attached = enable_layers_for_calibration(
                    [moe_layer],
                    sequence_length=seq_len,
                    gdn=True,
                    gdn_fraction=frac,
                    shared_fraction=0.0,
                    mlp_fraction=0.0,
                    dual_ane=effective_dual,
                )
                effective_dual = eff_dual
                if attached > 0:
                    ms = _time_mistral5_layer(moe_layer, streams, repeats=5)
                    gdn_timings.append((frac, ms))
                    if ms < best_moe_ms * 0.99:
                        best_moe_ms = ms
                        best_gdn = frac
                run.current += 1
                _preview_phase(
                    run,
                    _M5_GDP_SLOT,
                    detail=(
                        f"Best GDP={best_gdn:.2f} ({best_moe_ms:.1f} ms vs "
                        f"GPU {gpu_moe_ms:.1f} ms)"
                    ),
                    latency_ms=best_moe_ms,
                    gdn_enabled=best_gdn > 0.0,
                    gdn_fraction=best_gdn if best_gdn > 0.0 else None,
                )
            _complete_phase(
                run,
                _M5_GDP_SLOT,
                detail=(
                    f"Shortcut-MoE GDP={best_gdn:.2f} ({best_moe_ms:.1f} ms vs "
                    f"GPU {gpu_moe_ms:.1f} ms, dual_ane={effective_dual})"
                ),
                latency_ms=best_moe_ms,
                gdn_enabled=best_gdn > 0.0,
                gdn_fraction=best_gdn if best_gdn > 0.0 else None,
            )
            # Track closest non-zero runner-up for full-model check if needed
            non_best = [
                (f, t) for f, t in gdn_timings if f > 0.0 and f != best_gdn
            ]
            if non_best:
                non_best.sort(key=lambda item: item[1])
                if best_gdn > 0.0 and non_best[0][1] <= best_moe_ms * 1.05:
                    runner_up_gdn = non_best[0][0]
        else:
            _complete_phase(
                run,
                _M5_GDP_SLOT,
                detail="GDP calibration skipped",
                latency_ms=None,
                gdn_enabled=False,
                gdn_fraction=None,
            )
            run.current += 4

        # Stage 2: Dense FFN and Shared-expert calibration
        _set_phase_running(
            run, _M5_FFN_SLOT, "Calibrating Dense FFN and shared-expert ANE splits…"
        )
        dense_gpu_ms = 0.0
        best_dense_ms = 0.0
        if dense_layer is not None:
            disable_mistral5_ane_prefill(model)
            dense_gpu_ms = _time_mistral5_layer(dense_layer, streams, repeats=4)
            best_dense_ms = dense_gpu_ms
            run.current += 1
            mlp_grid = (0.45, 0.55, 0.65)
            for frac in mlp_grid:
                _check_calibration_cancelled(run)
                run.message = f"Calibrating Dense FFN (fraction={frac:.2f})…"
                eff_dual, attached = enable_layers_for_calibration(
                    [dense_layer],
                    sequence_length=seq_len,
                    gdn=best_gdn > 0.0,
                    gdn_fraction=best_gdn,
                    shared_fraction=0.0,
                    mlp_fraction=frac,
                    dual_ane=effective_dual,
                )
                effective_dual = eff_dual
                if attached > 0:
                    ms = _time_mistral5_layer(dense_layer, streams, repeats=5)
                    # Require a clear margin (>2%) so single-ANE host-sync
                    # overhead does not win on noise.
                    if ms < best_dense_ms * 0.98:
                        best_dense_ms = ms
                        best_mlp = frac
                run.current += 1
        else:
            run.current += 4

        # Shared experts on MoE layer: full-model SRAM contention across 28
        # small shared-expert blocks can erase small single-layer wins, so keep
        # shared_fraction=0.0 as primary unless single-layer gain exceeds 8%
        # (and test shared_fraction > 0 as a full-model runner-up when it wins
        # locally by >3%).
        local_shared_winner: tuple[float, float] | None = None
        if moe_layer is not None:
            disable_mistral5_ane_prefill(model)
            enable_layers_for_calibration(
                [moe_layer],
                sequence_length=seq_len,
                gdn=best_gdn > 0.0,
                gdn_fraction=best_gdn,
                shared_fraction=0.0,
                mlp_fraction=0.0,
                dual_ane=effective_dual,
            )
            base_sh_ms = _time_mistral5_layer(moe_layer, streams, repeats=4)
            best_sh_ms = base_sh_ms
            for sfrac in (0.45, 0.55):
                _check_calibration_cancelled(run)
                run.message = f"Calibrating MoE shared experts (fraction={sfrac:.2f})…"
                eff_dual, attached = enable_layers_for_calibration(
                    [moe_layer],
                    sequence_length=seq_len,
                    gdn=best_gdn > 0.0,
                    gdn_fraction=best_gdn,
                    shared_fraction=sfrac,
                    mlp_fraction=0.0,
                    dual_ane=effective_dual,
                )
                effective_dual = eff_dual
                if attached > 0:
                    ms = _time_mistral5_layer(moe_layer, streams, repeats=5)
                    if ms < best_sh_ms * 0.97:
                        best_sh_ms = ms
                        local_shared_winner = (sfrac, ms)
                run.current += 1
            if local_shared_winner is not None:
                sfrac, ms = local_shared_winner
                if ms < base_sh_ms * 0.92:
                    best_shared = sfrac
                    runner_up_shared = 0.0
                    runner_up_reason = "no-shared-expert"
                else:
                    # Keep shared=0.0 primary to avoid full-model SRAM thrash,
                    # and verify shared=sfrac on the full model as runner-up.
                    runner_up_shared = sfrac
                    runner_up_reason = "shared-expert"
        else:
            run.current += 2

        if runner_up_reason is None and best_mlp > 0.0:
            runner_up_mlp = 0.0
            runner_up_reason = "dense-ffn-off"
        elif runner_up_reason is None and dense_layer is not None and effective_dual:
            runner_up_mlp = 0.55
            runner_up_reason = "dense-ffn-on"
        elif runner_up_reason is None and runner_up_gdn is not None:
            runner_up_reason = "gdp-fraction"

        _complete_phase(
            run,
            _M5_FFN_SLOT,
            detail=(
                f"Dense FFN={best_mlp:.2f}, shared={best_shared:.2f}"
                + (
                    f" (dense {best_dense_ms:.1f} vs GPU {dense_gpu_ms:.1f} ms)"
                    if dense_layer is not None
                    else ""
                )
            ),
            latency_ms=best_dense_ms if dense_layer is not None else None,
            mlp_fraction=best_mlp,
            gdn_enabled=best_gdn > 0.0,
            gdn_fraction=best_gdn if best_gdn > 0.0 else None,
        )
    finally:
        disable_mistral5_ane_prefill(model)

    return _Mistral5CalibrationChoice(
        dual_ane=effective_dual,
        gdn_enabled=best_gdn > 0.0,
        gdn_fraction=best_gdn,
        mlp_fraction=best_mlp,
        shared_fraction=best_shared,
        runner_up_gdn_fraction=runner_up_gdn,
        runner_up_mlp_fraction=runner_up_mlp,
        runner_up_shared_fraction=runner_up_shared,
        runner_up_reason=runner_up_reason,
    )


async def _run_mistral5_tuning(run: ANETuningRun, engine_pool: Any) -> None:
    try:
        from ..custom_kernels.nax import is_nax_available

        nax = is_nax_available()
    except Exception:
        nax = False

    if nax:
        reason = "Mistral Large 5 ANE prefill is disabled on NAX GPUs"
        logger.info("ANE tuning for %s skipped: %s", run.request.model_id, reason)
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = reason
        run.recommendation = {
            "backend": "mistral5",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = f"{reason}; GPU-only recommended"
        return

    try:
        from ..custom_kernels.quant_matmul import ane as fast

        runtime_available = fast.ane_available()
        bank_available = fast.ane_bank_compiler_available()
    except Exception:
        runtime_available = True
        bank_available = True

    if not bank_available:
        reason = (
            "the private ANE runtime is unavailable on this machine"
            if not runtime_available
            else "the private ANE procedure-bank compiler is missing from this build"
        )
        logger.warning(
            "Mistral5 ANE tuning for %s skipped: %s; recommending GPU-only",
            run.request.model_id,
            reason,
        )
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = f"ANE unavailable: {reason}"
        run.recommendation = {
            "backend": "mistral5",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = (
            f"ANE prefill is not usable here ({reason}); GPU-only recommended"
        )
        return

    previous_speed_priority = _pin_speed_priority(engine_pool)
    active_slot = _GPU_SLOT
    try:
        settings_manager = getattr(engine_pool, "_settings_manager", None)
        if settings_manager is None:
            raise RuntimeError("Model settings are unavailable")
        base_settings = settings_manager.get_settings(run.request.model_id)
        if hardware.parse_chip_info(hardware.get_chip_name())[1] != "Ultra":
            base_settings = replace(base_settings, qwen35_ane_prefill_dual_ane=False)

        run.phase = "unloading"
        run.message = "Unloading models before tuning…"
        for model_id in list(engine_pool.get_loaded_model_ids()):
            await engine_pool._unload_engine(model_id)

        baseline = _Candidate("GPU only", False, backend="mistral5")
        await _measure_result_slot(
            run, _GPU_SLOT, engine_pool, base_settings, baseline
        )

        gpu_settings = _settings_for_candidate(base_settings, run.request, baseline)
        engine = await engine_pool.get_engine(
            run.request.model_id,
            force_lm=True,
            runtime_settings=gpu_settings,
        )
        active_slot = _M5_GDP_SLOT
        from ..engine_core import get_mlx_executor

        loop = asyncio.get_running_loop()
        choice = await loop.run_in_executor(
            get_mlx_executor(),
            _calibrate_mistral5_sync,
            run,
            engine,
            base_settings,
        )
        # Drop calibration engine reference before staging full-model verify (#2908)
        engine = None
        base_settings = replace(
            base_settings, qwen35_ane_prefill_dual_ane=choice.dual_ane
        )

        if not choice.gdn_enabled and choice.mlp_fraction <= 0.0 and choice.shared_fraction <= 0.0:
            for slot in (_M5_VERIFY_SLOT, _M5_RUNNER_UP_SLOT):
                _complete_phase(
                    run,
                    slot,
                    detail="Calibration did not beat GPU baseline",
                    latency_ms=None,
                )
                run.current += 1
        else:
            primary = _Candidate(
                label="Predicted optimum",
                enabled=True,
                mlp_fraction=choice.mlp_fraction,
                gdn_enabled=choice.gdn_enabled,
                gdn_fraction=choice.gdn_fraction,
                shared_fraction=choice.shared_fraction,
                backend="mistral5",
            )
            active_slot = _M5_VERIFY_SLOT
            await _measure_result_slot(
                run, _M5_VERIFY_SLOT, engine_pool, base_settings, primary
            )

            causal_eligible = bool(
                run.request.allow_causal_pipeline
                and choice.dual_ane
                and choice.gdn_enabled
                and fast.ane_fw_events_available()
                and fast.has_symbol("ane_dual_launch")
                and fast.has_symbol("AneClampedReLU2BankBuilder")
            )
            ru_gdn = (
                choice.runner_up_gdn_fraction
                if choice.runner_up_gdn_fraction is not None
                else choice.gdn_fraction
            )
            ru_mlp = (
                choice.runner_up_mlp_fraction
                if choice.runner_up_mlp_fraction is not None
                else choice.mlp_fraction
            )
            ru_shared = (
                choice.runner_up_shared_fraction
                if choice.runner_up_shared_fraction is not None
                else choice.shared_fraction
            )
            has_runner_up = (
                (ru_gdn != choice.gdn_fraction
                 or ru_mlp != choice.mlp_fraction
                 or ru_shared != choice.shared_fraction)
                and (ru_gdn > 0.0 or ru_mlp > 0.0 or ru_shared > 0.0)
            )
            if causal_eligible:
                runner_up = _Candidate(
                    label="Causal 2-chunk pipeline",
                    enabled=True,
                    mlp_fraction=choice.mlp_fraction,
                    gdn_enabled=True,
                    gdn_fraction=1.0,
                    shared_fraction=0.0,
                    causal_pipeline=True,
                    backend="mistral5",
                )
            elif has_runner_up:
                runner_up = _Candidate(
                    label=(
                        f"Full-model {choice.runner_up_reason} runner-up"
                        if choice.runner_up_reason
                        else "Full-model runner-up"
                    ),
                    enabled=True,
                    mlp_fraction=ru_mlp,
                    gdn_enabled=ru_gdn > 0.0,
                    gdn_fraction=ru_gdn,
                    shared_fraction=ru_shared,
                    backend="mistral5",
                )
            else:
                runner_up = None

            if runner_up is not None:
                active_slot = _M5_RUNNER_UP_SLOT
                try:
                    await _measure_result_slot(
                        run, _M5_RUNNER_UP_SLOT, engine_pool, base_settings, runner_up
                    )
                except Exception as exc:
                    logger.warning(
                        "Mistral5 ANE tuning skipped %s for %s",
                        runner_up.label,
                        run.request.model_id,
                        exc_info=True,
                    )
                    run.termination_reason = (
                        f"Skipped {runner_up.label} after it failed: "
                        f"{_exception_reason(exc)}"
                    )
            else:
                _complete_phase(
                    run,
                    _M5_RUNNER_UP_SLOT,
                    detail="Initial prediction was already optimal",
                    latency_ms=None,
                    mlp_fraction=choice.mlp_fraction,
                    gdn_enabled=choice.gdn_enabled,
                    gdn_fraction=choice.gdn_fraction,
                )
                run.current += 1

        baseline_result = run.results[_GPU_SLOT]
        completed = [
            run.results[idx]
            for idx in (_M5_VERIFY_SLOT, _M5_RUNNER_UP_SLOT)
            if run.results[idx]["processing_tps"] is not None
        ]
        best = (
            max(completed, key=lambda r: r["processing_tps"])
            if completed
            else baseline_result
        )
        if (
            best["processing_tps"] is None
            or best["speedup_percent"] is None
            or best["speedup_percent"] < 1.0
        ):
            best = baseline_result

        best_causal = bool(best.get("causal_pipeline", False))
        tail_padding_min_tokens = (
            _tail_padding_min_tokens(
                run.request.sequence_length,
                baseline_result.get("processing_tps"),
                best.get("processing_tps"),
            )
            if best["enabled"]
            else 0
        )
        run.recommendation = {
            "backend": "mistral5",
            "enabled": bool(best["enabled"]),
            "dual_ane": choice.dual_ane,
            "causal_pipeline": best_causal,
            "mlp_fraction": best.get("mlp_fraction") or 0.0,
            "shared_fraction": 0.0 if best_causal else (best.get("shared_fraction") or 0.0),
            "gdn_enabled": bool(best.get("gdn_enabled", False)),
            "gdn_fraction": best.get("gdn_fraction") or 0.0,
            "processing_tps": best["processing_tps"],
            "speedup_percent": best["speedup_percent"],
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": tail_padding_min_tokens,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = "Tuning complete"
    except (_CalibrationCancelled, asyncio.CancelledError):
        run.status = "cancelled"
        run.phase = "cancelled"
        run.message = "Tuning cancelled"
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "cancelled"
            interrupted["error"] = "Cancelled by user"
        run.termination_reason = (
            f"Cancelled by user after {run.current} of {run.total} tests completed."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Mistral5 ANE tuning failed for %s", run.request.model_id)
        run.status = "error"
        run.phase = "error"
        run.error_message = _exception_reason(exc)
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "failed"
            interrupted["error"] = run.error_message
        run.termination_reason = (
            f"Stopped after {run.current} of {run.total} tests: {run.error_message}"
        )
        run.message = "Tuning stopped early"
        baseline_result = run.results[_GPU_SLOT]
        if (
            run.recommendation is None
            and baseline_result.get("processing_tps") is not None
        ):
            run.recommendation = {
                "backend": "mistral5",
                "enabled": False,
                "dual_ane": False,
                "causal_pipeline": False,
                "mlp_fraction": 0.0,
                "shared_fraction": 0.0,
                "gdn_enabled": False,
                "gdn_fraction": 0.0,
                "processing_tps": baseline_result["processing_tps"],
                "speedup_percent": baseline_result.get("speedup_percent"),
                "sequence_length": run.request.sequence_length,
                "tail_padding_min_tokens": 0,
            }
    finally:
        _restore_speed_priority(engine_pool, previous_speed_priority)
        terminal = run.status, run.phase, run.message
        run.status = "running"
        run.phase = "cleaning_up"
        run.message = "Unloading the test model…"
        try:
            if run.request.model_id in engine_pool.get_loaded_model_ids():
                await engine_pool._unload_engine(run.request.model_id)
        except Exception:
            logger.warning(
                "Failed to unload model after Mistral5 ANE tuning", exc_info=True
            )
        finally:
            run.status, run.phase, run.message = terminal


_Q4_SINGLE_SLOT = 1
_Q4_CAUSAL_SLOT = 2
_Q4_CAUSAL_SHARED_SLOT = 3


async def _run_qwen4_tuning(run: ANETuningRun, engine_pool: Any) -> None:
    try:
        from ..custom_kernels.nax import is_nax_available

        nax = is_nax_available()
    except Exception:
        nax = False

    if nax:
        reason = "Qwen4 ANE prefill is disabled on NAX GPUs"
        logger.info("ANE tuning for %s skipped: %s", run.request.model_id, reason)
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = reason
        run.recommendation = {
            "backend": "qwen4",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = f"{reason}; GPU-only recommended"
        return

    try:
        from ..custom_kernels.quant_matmul import ane as fast

        runtime_available = fast.ane_available()
        bank_available = fast.ane_bank_compiler_available()
        fw_events = fast.ane_fw_events_available()
        has_dual_launch = fast.has_symbol("ane_dual_launch")
        has_fused_shared = fast.has_symbol("AneFusedBankBuilder")
    except Exception:
        runtime_available = True
        bank_available = True
        fw_events = True
        has_dual_launch = True
        has_fused_shared = True

    if not bank_available or not fw_events or not has_dual_launch:
        if not runtime_available:
            reason = "the private ANE runtime is unavailable on this machine"
        elif not bank_available:
            reason = "the private ANE procedure-bank compiler is missing from this build"
        else:
            reason = "ANE firmware shared events are unavailable on this machine"
        logger.warning(
            "Qwen4 ANE tuning for %s skipped: %s; recommending GPU-only",
            run.request.model_id,
            reason,
        )
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = f"ANE unavailable: {reason}"
        run.recommendation = {
            "backend": "qwen4",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = (
            f"ANE prefill is not usable here ({reason}); GPU-only recommended"
        )
        return

    previous_speed_priority = _pin_speed_priority(engine_pool)
    active_slot = _GPU_SLOT
    try:
        settings_manager = getattr(engine_pool, "_settings_manager", None)
        if settings_manager is None:
            raise RuntimeError("Model settings are unavailable")
        base_settings = settings_manager.get_settings(run.request.model_id)
        is_ultra = hardware.parse_chip_info(hardware.get_chip_name())[1] == "Ultra"
        if not is_ultra:
            base_settings = replace(base_settings, qwen35_ane_prefill_dual_ane=False)
        effective_dual = bool(getattr(base_settings, "qwen35_ane_prefill_dual_ane", True))

        run.phase = "unloading"
        run.message = "Unloading models before tuning…"
        for model_id in list(engine_pool.get_loaded_model_ids()):
            await engine_pool._unload_engine(model_id)

        baseline = _Candidate("GPU only", False, backend="qwen4")
        await _measure_result_slot(
            run, _GPU_SLOT, engine_pool, base_settings, baseline
        )

        candidates: list[tuple[int, _Candidate, str | None]] = [
            (
                _Q4_SINGLE_SLOT,
                _Candidate(
                    label="Single-chunk ANE",
                    enabled=True,
                    mlp_fraction=0.0,
                    gdn_enabled=True,
                    gdn_fraction=1.0,
                    shared_fraction=0.0,
                    causal_pipeline=False,
                    backend="qwen4",
                ),
                None if run.request.allow_ane_gdn else "ANE attention offload disabled",
            ),
            (
                _Q4_CAUSAL_SLOT,
                _Candidate(
                    label="Causal 2-chunk pipeline",
                    enabled=True,
                    mlp_fraction=0.0,
                    gdn_enabled=True,
                    gdn_fraction=1.0,
                    shared_fraction=0.0,
                    causal_pipeline=True,
                    backend="qwen4",
                ),
                (
                    None
                    if run.request.allow_ane_gdn and run.request.allow_causal_pipeline
                    else "Causal 2-chunk pipeline disabled"
                ),
            ),
            (
                _Q4_CAUSAL_SHARED_SLOT,
                _Candidate(
                    label="Causal 2-chunk + FP16 shared",
                    enabled=True,
                    mlp_fraction=0.0,
                    gdn_enabled=True,
                    gdn_fraction=1.0,
                    shared_fraction=1.0,
                    causal_pipeline=True,
                    backend="qwen4",
                ),
                (
                    None
                    if (
                        run.request.allow_ane_gdn
                        and run.request.allow_causal_pipeline
                        and has_fused_shared
                    )
                    else "Causal 2-chunk FP16 shared expert unavailable"
                ),
            ),
        ]

        for slot_idx, candidate, skip_reason in candidates:
            active_slot = slot_idx
            if skip_reason is not None:
                run.results[slot_idx]["state"] = "skipped"
                run.results[slot_idx]["detail"] = skip_reason
                run.current += 1
                continue
            try:
                await _measure_result_slot(
                    run, slot_idx, engine_pool, base_settings, candidate
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Qwen4 ANE tuning skipped %s for %s",
                    candidate.label,
                    run.request.model_id,
                    exc_info=True,
                )
                run.termination_reason = (
                    f"Skipped {candidate.label} after it failed: "
                    f"{_exception_reason(exc)}"
                )
                run.current += 1

        baseline_result = run.results[_GPU_SLOT]
        completed = [
            run.results[idx]
            for idx in (_Q4_SINGLE_SLOT, _Q4_CAUSAL_SLOT, _Q4_CAUSAL_SHARED_SLOT)
            if run.results[idx]["processing_tps"] is not None
        ]
        best = (
            max(completed, key=lambda r: r["processing_tps"])
            if completed
            else baseline_result
        )
        if (
            best["processing_tps"] is None
            or best["speedup_percent"] is None
            or best["speedup_percent"] < 1.0
        ):
            best = baseline_result

        best_enabled = bool(best["enabled"])
        tail_padding_min_tokens = (
            _tail_padding_min_tokens(
                run.request.sequence_length,
                baseline_result.get("processing_tps"),
                best.get("processing_tps"),
            )
            if best_enabled
            else 0
        )
        run.recommendation = {
            "backend": "qwen4",
            "enabled": best_enabled,
            "dual_ane": effective_dual if best_enabled else False,
            "causal_pipeline": bool(best.get("causal_pipeline", False)) if best_enabled else False,
            "mlp_fraction": 0.0,
            "shared_fraction": (best.get("shared_fraction") or 0.0) if best_enabled else 0.0,
            "gdn_enabled": bool(best.get("gdn_enabled", False)) if best_enabled else False,
            "gdn_fraction": (best.get("gdn_fraction") or 0.0) if best_enabled else 0.0,
            "processing_tps": best["processing_tps"],
            "speedup_percent": best["speedup_percent"],
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": tail_padding_min_tokens,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = "Tuning complete"
    except (_CalibrationCancelled, asyncio.CancelledError):
        run.status = "cancelled"
        run.phase = "cancelled"
        run.message = "Tuning cancelled"
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "cancelled"
            interrupted["error"] = "Cancelled by user"
        run.termination_reason = (
            f"Cancelled by user after {run.current} of {run.total} tests completed."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Qwen4 ANE tuning failed for %s", run.request.model_id)
        run.status = "error"
        run.phase = "error"
        run.error_message = _exception_reason(exc)
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "failed"
            interrupted["error"] = run.error_message
        run.termination_reason = (
            f"Stopped after {run.current} of {run.total} tests: {run.error_message}"
        )
        run.message = "Tuning stopped early"
        baseline_result = run.results[_GPU_SLOT]
        if (
            run.recommendation is None
            and baseline_result.get("processing_tps") is not None
        ):
            run.recommendation = {
                "backend": "qwen4",
                "enabled": False,
                "dual_ane": False,
                "causal_pipeline": False,
                "mlp_fraction": 0.0,
                "shared_fraction": 0.0,
                "gdn_enabled": False,
                "gdn_fraction": 0.0,
                "processing_tps": baseline_result["processing_tps"],
                "speedup_percent": baseline_result.get("speedup_percent"),
                "sequence_length": run.request.sequence_length,
                "tail_padding_min_tokens": 0,
            }
    finally:
        _restore_speed_priority(engine_pool, previous_speed_priority)
        terminal = run.status, run.phase, run.message
        run.status = "running"
        run.phase = "cleaning_up"
        run.message = "Unloading the test model…"
        try:
            if run.request.model_id in engine_pool.get_loaded_model_ids():
                await engine_pool._unload_engine(run.request.model_id)
        except Exception:
            logger.warning(
                "Failed to unload model after Qwen4 ANE tuning", exc_info=True
            )
        finally:
            run.status, run.phase, run.message = terminal


_GL_CAL_SLOT = 1
_GL_VERIFY_SLOT = 2
_GL_RUNNER_UP_SLOT = 3


@dataclass(frozen=True)
class _GlimmerCalibrationChoice:
    dual_ane: bool
    mlp_fraction: float
    gdn_enabled: bool
    gdn_fraction: float
    runner_up_mlp_fraction: float | None = None


def _calibrate_glimmer_sync(
    run: ANETuningRun,
    engine: Any,
    base_settings: Any,
) -> _GlimmerCalibrationChoice:
    """Fast 4-layer (3 sliding + 1 full) calibration for Muse Glimmer MLP split."""
    import gc

    import mlx.core as mx

    from ..patches.muse_glimmer_ane_prefill import (
        _iter_glimmer_layers,
        _unwrap_language_model,
        compile_glimmer_calibration_block,
        run_glimmer_causal_pair,
    )

    model = _loaded_model(engine)
    lang = _unwrap_language_model(model)
    inner = getattr(lang, "model", None)
    all_layers = _iter_glimmer_layers(model)
    if inner is None or not all_layers:
        raise RuntimeError("Muse Glimmer calibration could not find decoder layers")

    cal_layers = all_layers[: min(4, len(all_layers))]
    seq_len = int(run.request.sequence_length)
    dim = int(getattr(lang.args, "hidden_size", 6656))
    dtype = cal_layers[0].mlp.gate_proj.scales.dtype
    effective_dual = bool(getattr(base_settings, "qwen35_ane_prefill_dual_ane", True))
    gdn_enabled = bool(run.request.allow_ane_gdn)
    gdn_fraction = 1.0 if gdn_enabled else 0.0

    from types import SimpleNamespace

    mini_inner = SimpleNamespace(
        layers=cal_layers,
        norm=inner.norm,
        sliding_window=getattr(inner, "sliding_window", 2048),
    )

    def _make_caches():
        from mlx_vlm.models.cache import KVCache, RotatingKVCache

        sw = getattr(inner, "sliding_window", 2048)
        return [
            RotatingKVCache(max_size=sw)
            if getattr(layer, "is_sliding", False)
            else KVCache()
            for layer in cal_layers
        ]

    mx.random.seed(42)
    x_pair = (mx.random.normal((1, 2 * seq_len, dim)) * 0.5).astype(dtype)
    mx.eval(x_pair)

    _set_phase_running(run, _GL_CAL_SLOT, "Calibrating Muse Glimmer 4-layer ANE/GPU split…")
    grid = (0.55, 0.65, 0.72) if effective_dual else (0.50, 0.60, 0.65)
    timings: list[tuple[float, float]] = []

    for frac in grid:
        _check_calibration_cancelled(run)
        run.message = f"Calibrating Muse Glimmer MLP split ({frac:.2f})…"
        cfg, effective_dual = compile_glimmer_calibration_block(
            cal_layers,
            sequence_length=seq_len,
            fraction=frac,
            gdn_fraction=gdn_fraction,
            dual_ane=effective_dual,
        )
        if cfg is not None:
            # 1 warmup + 3 timed runs
            for _ in range(1):
                out = run_glimmer_causal_pair(mini_inner, x_pair, _make_caches(), cfg)
                mx.eval(out)
                mx.synchronize()
            samples_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = run_glimmer_causal_pair(mini_inner, x_pair, _make_caches(), cfg)
                mx.eval(out)
                mx.synchronize()
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
            med_ms = statistics.median(samples_ms)
            timings.append((med_ms, frac))
            best_so_far = min(timings)
            _preview_phase(
                run,
                _GL_CAL_SLOT,
                detail=f"Current best · MLP {best_so_far[1]:.0%} ANE ({best_so_far[0]:.1f} ms / 4L pair)",
                latency_ms=best_so_far[0],
                mlp_fraction=best_so_far[1],
                gdn_enabled=gdn_enabled,
                gdn_fraction=gdn_fraction,
                causal_pipeline=run.request.allow_causal_pipeline,
            )
        del cfg
        gc.collect()
        mx.clear_cache()
        run.current += 1

    if not timings:
        raise RuntimeError("No valid Muse Glimmer calibration splits could be compiled")

    timings.sort()
    best_ms, best_mlp = timings[0]
    runner_up_mlp = timings[1][1] if len(timings) > 1 else None
    _complete_phase(
        run,
        _GL_CAL_SLOT,
        detail=(
            f"MLP {best_mlp:.0%} ANE · "
            f"{'Attn q+gate ANE' if gdn_enabled else 'Attn GPU'} "
            f"({best_ms:.1f} ms / 4L pair)"
        ),
        latency_ms=best_ms,
        mlp_fraction=best_mlp,
        gdn_enabled=gdn_enabled,
        gdn_fraction=gdn_fraction,
        causal_pipeline=run.request.allow_causal_pipeline,
    )
    return _GlimmerCalibrationChoice(
        dual_ane=effective_dual,
        mlp_fraction=best_mlp,
        gdn_enabled=gdn_enabled,
        gdn_fraction=gdn_fraction,
        runner_up_mlp_fraction=runner_up_mlp,
    )


async def _run_glimmer_tuning(run: ANETuningRun, engine_pool: Any) -> None:
    try:
        from ..custom_kernels.nax import is_nax_available

        nax = is_nax_available()
    except Exception:
        nax = False

    if nax:
        reason = "Muse Glimmer ANE prefill is disabled on NAX GPUs"
        logger.info("ANE tuning for %s skipped: %s", run.request.model_id, reason)
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = reason
        run.recommendation = {
            "backend": "glimmer",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = f"{reason}; GPU-only recommended"
        return

    try:
        from ..custom_kernels.quant_matmul import ane as fast

        runtime_available = fast.ane_available()
        bank_available = fast.ane_bank_compiler_available()
        fw_events = fast.ane_fw_events_available()
        has_dual_launch = fast.has_symbol("ane_dual_launch")
    except Exception:
        runtime_available = True
        bank_available = True
        fw_events = True
        has_dual_launch = True

    if not bank_available or not fw_events or not has_dual_launch:
        if not runtime_available:
            reason = "the private ANE runtime is unavailable on this machine"
        elif not bank_available:
            reason = "the private ANE procedure-bank compiler is missing from this build"
        else:
            reason = "ANE firmware shared events are unavailable on this machine"
        logger.warning(
            "Muse Glimmer ANE tuning for %s skipped: %s; recommending GPU-only",
            run.request.model_id,
            reason,
        )
        for result in run.results:
            result["state"] = "skipped"
            result["error"] = f"ANE unavailable: {reason}"
        run.recommendation = {
            "backend": "glimmer",
            "enabled": False,
            "dual_ane": False,
            "causal_pipeline": False,
            "mlp_fraction": 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": False,
            "gdn_fraction": 0.0,
            "processing_tps": None,
            "speedup_percent": None,
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": 0,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = (
            f"ANE prefill is not usable here ({reason}); GPU-only recommended"
        )
        return

    previous_speed_priority = _pin_speed_priority(engine_pool)
    active_slot = _GPU_SLOT
    try:
        settings_manager = getattr(engine_pool, "_settings_manager", None)
        if settings_manager is None:
            raise RuntimeError("Model settings are unavailable")
        base_settings = settings_manager.get_settings(run.request.model_id)
        if hardware.parse_chip_info(hardware.get_chip_name())[1] != "Ultra":
            base_settings = replace(base_settings, qwen35_ane_prefill_dual_ane=False)

        run.phase = "unloading"
        run.message = "Unloading models before tuning…"
        for model_id in list(engine_pool.get_loaded_model_ids()):
            await engine_pool._unload_engine(model_id)

        baseline = _Candidate("GPU only", False, backend="glimmer")
        await _measure_result_slot(
            run, _GPU_SLOT, engine_pool, base_settings, baseline
        )

        gpu_settings = _settings_for_candidate(base_settings, run.request, baseline)
        engine = await engine_pool.get_engine(
            run.request.model_id,
            force_lm=True,
            runtime_settings=gpu_settings,
        )
        active_slot = _GL_CAL_SLOT
        from ..engine_core import get_mlx_executor

        loop = asyncio.get_running_loop()
        choice = await loop.run_in_executor(
            get_mlx_executor(),
            _calibrate_glimmer_sync,
            run,
            engine,
            base_settings,
        )
        engine = None
        base_settings = replace(
            base_settings, qwen35_ane_prefill_dual_ane=choice.dual_ane
        )

        use_causal = bool(run.request.allow_causal_pipeline)
        primary = _Candidate(
            label=(
                "Causal 2-chunk optimum"
                if use_causal
                else "Single-chunk ANE optimum"
            ),
            enabled=True,
            mlp_fraction=choice.mlp_fraction,
            gdn_enabled=choice.gdn_enabled,
            gdn_fraction=choice.gdn_fraction,
            shared_fraction=0.0,
            causal_pipeline=use_causal,
            backend="glimmer",
        )
        active_slot = _GL_VERIFY_SLOT
        await _measure_result_slot(
            run, _GL_VERIFY_SLOT, engine_pool, base_settings, primary
        )

        if choice.runner_up_mlp_fraction is not None:
            runner_up = _Candidate(
                label=f"Full-model runner-up (MLP {choice.runner_up_mlp_fraction:.0%})",
                enabled=True,
                mlp_fraction=choice.runner_up_mlp_fraction,
                gdn_enabled=choice.gdn_enabled,
                gdn_fraction=choice.gdn_fraction,
                shared_fraction=0.0,
                causal_pipeline=use_causal,
                backend="glimmer",
            )
            active_slot = _GL_RUNNER_UP_SLOT
            try:
                await _measure_result_slot(
                    run, _GL_RUNNER_UP_SLOT, engine_pool, base_settings, runner_up
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Muse Glimmer ANE tuning skipped %s for %s",
                    runner_up.label,
                    run.request.model_id,
                    exc_info=True,
                )
                run.termination_reason = (
                    f"Skipped {runner_up.label} after it failed: "
                    f"{_exception_reason(exc)}"
                )
                run.current += 1
        else:
            run.results[_GL_RUNNER_UP_SLOT]["state"] = "skipped"
            run.results[_GL_RUNNER_UP_SLOT]["detail"] = "No runner-up needed"
            run.current += 1

        baseline_result = run.results[_GPU_SLOT]
        completed = [
            run.results[idx]
            for idx in (_GL_VERIFY_SLOT, _GL_RUNNER_UP_SLOT)
            if run.results[idx]["processing_tps"] is not None
        ]
        best = (
            max(completed, key=lambda r: r["processing_tps"])
            if completed
            else baseline_result
        )
        if (
            best["processing_tps"] is None
            or best["speedup_percent"] is None
            or best["speedup_percent"] < 1.0
        ):
            best = baseline_result

        best_enabled = bool(best["enabled"])
        tail_padding_min_tokens = (
            _tail_padding_min_tokens(
                run.request.sequence_length,
                baseline_result.get("processing_tps"),
                best.get("processing_tps"),
            )
            if best_enabled
            else 0
        )
        run.recommendation = {
            "backend": "glimmer",
            "enabled": best_enabled,
            "dual_ane": choice.dual_ane if best_enabled else False,
            "causal_pipeline": bool(best.get("causal_pipeline", False)) if best_enabled else False,
            "mlp_fraction": (best.get("mlp_fraction") or 0.0) if best_enabled else 0.0,
            "shared_fraction": 0.0,
            "gdn_enabled": bool(best.get("gdn_enabled", False)) if best_enabled else False,
            "gdn_fraction": (best.get("gdn_fraction") or 0.0) if best_enabled else 0.0,
            "processing_tps": best["processing_tps"],
            "speedup_percent": best["speedup_percent"],
            "sequence_length": run.request.sequence_length,
            "tail_padding_min_tokens": tail_padding_min_tokens,
        }
        run.status = "completed"
        run.phase = "completed"
        run.current = run.total
        run.message = "Tuning complete"
    except (_CalibrationCancelled, asyncio.CancelledError):
        run.status = "cancelled"
        run.phase = "cancelled"
        run.message = "Tuning cancelled"
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "cancelled"
            interrupted["error"] = "Cancelled by user"
        run.termination_reason = (
            f"Cancelled by user after {run.current} of {run.total} tests completed."
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Muse Glimmer ANE tuning failed for %s", run.request.model_id)
        run.status = "error"
        run.phase = "error"
        run.error_message = _exception_reason(exc)
        interrupted = next(
            (r for r in run.results if r["state"] == "running"),
            run.results[active_slot],
        )
        if interrupted["state"] in ("pending", "running"):
            interrupted["state"] = "failed"
            interrupted["error"] = run.error_message
        run.termination_reason = (
            f"Stopped after {run.current} of {run.total} tests: {run.error_message}"
        )
        run.message = "Tuning stopped early"
        baseline_result = run.results[_GPU_SLOT]
        if (
            run.recommendation is None
            and baseline_result.get("processing_tps") is not None
        ):
            run.recommendation = {
                "backend": "glimmer",
                "enabled": False,
                "dual_ane": False,
                "causal_pipeline": False,
                "mlp_fraction": 0.0,
                "shared_fraction": 0.0,
                "gdn_enabled": False,
                "gdn_fraction": 0.0,
                "processing_tps": baseline_result["processing_tps"],
                "speedup_percent": baseline_result.get("speedup_percent"),
                "sequence_length": run.request.sequence_length,
                "tail_padding_min_tokens": 0,
            }
    finally:
        _restore_speed_priority(engine_pool, previous_speed_priority)
        terminal = run.status, run.phase, run.message
        run.status = "running"
        run.phase = "cleaning_up"
        run.message = "Unloading the test model…"
        try:
            if run.request.model_id in engine_pool.get_loaded_model_ids():
                await engine_pool._unload_engine(run.request.model_id)
        except Exception:
            logger.warning(
                "Failed to unload model after Muse Glimmer ANE tuning", exc_info=True
            )
        finally:
            run.status, run.phase, run.message = terminal
