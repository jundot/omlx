# SPDX-License-Identifier: MIT
"""Collect oQe statistics through V4.1's complete cache and Engram forward."""

import copy
import json
import logging
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ...oq import _ImatrixCaptureWrapper
from ...process_memory_enforcer import ProcessMemoryEnforcer
from ...settings import MemorySettings, resolve_default_base_path
from ...utils.proc_memory import get_phys_footprint, release_free_malloc_memory

logger = logging.getLogger(__name__)


def calibration_moe_offload_fraction(model_path=None) -> float | None:
    """Return the model's enabled MoE expert offload fraction, or None if disabled."""
    settings_file = resolve_default_base_path() / "model_settings.json"
    try:
        data = json.loads(settings_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "V4.1 calibration: could not read %s (%s); disabling MoE expert offload",
            settings_file,
            exc,
        )
        return None
    models = data.get("models", {}) if isinstance(data, dict) else {}
    if not isinstance(models, dict):
        return None
    key = None
    name = Path(model_path).name if model_path else ""
    if name:
        for candidate in models:
            if isinstance(candidate, str) and candidate.lower() == name.lower():
                key = candidate
                break
    if key is None and model_path:
        path_text = str(Path(model_path).resolve()).lower()
        matches = [
            candidate
            for candidate in models
            if isinstance(candidate, str)
            and candidate
            and candidate.lower() in path_text
        ]
        if matches:
            key = max(matches, key=len)
    entry = models.get(key) if key is not None else None
    if not isinstance(entry, dict) or not entry.get(
        "moe_expert_offload_enabled", False
    ):
        logger.info(
            "V4.1 calibration: MoE expert offload disabled for %r in model settings",
            model_path,
        )
        return None
    fraction = entry.get("moe_expert_offload_resident_fraction")
    if (
        isinstance(fraction, (int, float))
        and not isinstance(fraction, bool)
        and 0 < fraction <= 1
    ):
        logger.info(
            "V4.1 calibration: MoE expert offload resident fraction=%g from model settings %r",
            float(fraction),
            key,
        )
        return float(fraction)
    logger.warning(
        "V4.1 calibration: enabled MoE expert offload has invalid fraction %r for %r; disabling offload",
        fraction,
        model_path,
    )
    return None


def _memory_guard_headroom() -> tuple[int, int, int]:
    memory_settings = MemorySettings()
    settings_file = resolve_default_base_path() / "settings.json"
    try:
        data = json.loads(settings_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("memory"), dict):
            memory_settings = MemorySettings.from_dict(data["memory"])
    except (OSError, ValueError) as exc:
        logger.warning(
            "V4.1 calibration: could not read %s (%s); using default Memory Guard settings",
            settings_file,
            exc,
        )
    mx.synchronize()
    mx.clear_cache()
    release_free_malloc_memory()
    # The Metal driver releases freed buffers asynchronously; let footprint settle.
    time.sleep(1.0)
    enforcer = ProcessMemoryEnforcer(
        engine_pool=None,
        memory_guard_tier=memory_settings.memory_guard_tier,
        memory_guard_custom_ceiling_gb=memory_settings.memory_guard_custom_ceiling_gb,
        prefill_memory_guard=memory_settings.prefill_memory_guard,
        soft_threshold=memory_settings.soft_threshold,
        hard_threshold=memory_settings.hard_threshold,
    )
    ceiling = int(enforcer.get_admission_ceiling())
    soft = int(enforcer.get_admission_soft_target())
    used = int(get_phys_footprint())
    if ceiling > 0 and ceiling <= used:
        stable = int(enforcer.get_residency_ceiling())
        if stable > 0:
            ceiling = soft = stable
    elif soft > 0 and soft <= used:
        stable = int(enforcer.get_residency_ceiling())
        if stable > 0:
            soft = stable
    return ceiling, soft, used


def _map_slot_indices(slots, indices):
    slot_of = slots.slot_of
    if not slot_of:
        return None
    inverse = {int(slot): int(expert) for expert, slot in slot_of.items()}
    idx_np = np.asarray(indices).astype(np.int64)
    mapped = np.array(
        [inverse.get(int(value), -1) for value in idx_np.reshape(-1)], dtype=np.int64
    )
    return mapped.reshape(idx_np.shape)


def _capture_offloaded_switch(collector, name, slots, module, x, indices):
    if indices is None or x is None:
        return
    n_experts = int(slots.plan.count)
    in_dim = int(module.input_dims)
    if int(x.shape[-1]) != in_dim:
        return
    mx.eval(x, indices)
    x_np = np.asarray(x.astype(mx.float32)).reshape(-1, in_dim)
    mapped = _map_slot_indices(slots, indices)
    if mapped is None or mapped.size == 0 or x_np.shape[0] == 0:
        return
    if not np.any(mapped >= 0):
        return
    idx_np = np.asarray(indices).astype(np.int64)
    if idx_np.ndim > 1:
        idx_2d = mapped.reshape(-1, idx_np.shape[-1])
    else:
        idx_2d = mapped.reshape(-1, 1)
    if idx_np.ndim > 1 and x_np.shape[0] == idx_2d.shape[0]:
        row_ids = np.repeat(np.arange(idx_2d.shape[0], dtype=np.int64), idx_2d.shape[1])
        x_source = x_np
    elif x_np.shape[0] == idx_2d.size:
        row_ids = None
        x_source = x_np
    else:
        return
    idx_flat = idx_2d.reshape(-1)
    valid = (idx_flat >= 0) & (idx_flat < n_experts)
    if not np.any(valid):
        return
    idx_flat = idx_flat[valid]
    if row_ids is None:
        x_source = x_source[valid]
    else:
        row_ids = np.asarray(row_ids)[valid]
    entry = collector._ensure_entry(name, (n_experts, in_dim), (n_experts,))
    collector._accumulate_switch(
        entry, idx_flat, x_source, n_experts, token_ids=row_ids
    )


class _OffloadedProjectionCapture(_ImatrixCaptureWrapper):
    def __init__(self, module, collector, name, slots):
        super().__init__(module, name, collector)
        object.__setattr__(self, "_slots", slots)

    def __call__(self, *args, **kwargs):
        if args:
            indices = args[1] if len(args) > 1 else kwargs.get("indices")
            if indices is not None:
                _capture_offloaded_switch(
                    self._collector,
                    self._name,
                    self._slots,
                    self._module,
                    args[0],
                    indices,
                )
        return self._module(*args, **kwargs)


def _install_offloaded_expert_capture(model, collector):
    handles = []
    language = getattr(model, "language_model", None)
    for lid, layer in enumerate(getattr(language, "layers", ()) or ()):
        oe = getattr(getattr(layer, "ffn", None), "experts", None)
        slots = getattr(oe, "slots", None)
        if slots is None:
            continue
        expert = slots.expert
        for proj in ("w1", "w3", "w2"):
            module = getattr(expert, proj, None)
            if module is None:
                continue
            name = f"language_model.layers.{lid}.ffn.experts.{proj}"
            setattr(
                expert,
                proj,
                _OffloadedProjectionCapture(module, collector, name, slots),
            )
            handles.append((expert, proj, module))
    if handles:
        logger.info(
            "V4.1 calibration: capturing imatrix inputs for %d offloaded expert projections",
            len(handles),
        )
    return handles


def _restore_offloaded_expert_capture(handles):
    for expert, proj, module in handles or ():
        setattr(expert, proj, module)


def collect_imatrix(
    model,
    tokenizer,
    *,
    num_samples=32,
    seq_length=512,
    progress=None,
    initial=None,
    calib_dataset="oqe_code_multilingual",
    adaptive=False,
):
    from ...oq import (
        _OQE_MAX_ADAPTIVE_SAMPLES,
        _OQE_MAX_SAMPLE_MULTIPLIER,
        OQImatrixCollector,
        _imatrix_coverage_stalled,
        _imatrix_expert_coverage_stats,
        _imatrix_expert_coverage_sufficient,
        _load_calibration_data,
    )

    maximum = num_samples
    if adaptive:
        maximum = max(
            num_samples,
            min(num_samples * _OQE_MAX_SAMPLE_MULTIPLIER, _OQE_MAX_ADAPTIVE_SAMPLES),
        )
    samples = _load_calibration_data(tokenizer, calib_dataset, maximum, seq_length)
    if samples is None or samples.shape[0] == 0:
        raise ValueError("V4.1 oQe requires nonempty calibration data")
    collector = OQImatrixCollector()
    start = 0
    if initial is not None:
        expected = {
            "model_type": "deepseek_v41",
            "dataset": calib_dataset,
            "seq_length": seq_length,
        }
        if any(initial.metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("V4.1 calibration resume metadata does not match")
        start = int(initial.metadata.get("processed_samples", -1))
        if not 0 <= start < len(samples):
            raise ValueError("V4.1 calibration resume has no remaining samples")
        collector.entries = copy.deepcopy(initial.entries)
    core = model.language_model
    installed = collector.install(model)
    offload_handles = _install_offloaded_expert_capture(model, collector)
    processed = start
    rounds = []
    try:
        for index, tokens in enumerate(samples[start:], start=start):
            cache = core.make_cache()
            logits = core(tokens[None], cache=cache)
            mx.eval(logits[:, -1], [entry.state for entry in cache])
            if progress is not None:
                progress(index + 1, len(samples), collector.entries)
            del logits, cache
            processed = index + 1
            if adaptive and processed >= num_samples and processed % num_samples == 0:
                coverage = _imatrix_expert_coverage_stats(collector.entries)
                sufficient = _imatrix_expert_coverage_sufficient(
                    coverage, require_expert_counts=collector.switch_capture_modules > 0
                )
                rounds.append(dict(processed_samples=processed, coverage=coverage))
                if sufficient or _imatrix_coverage_stalled(rounds):
                    break
        if not collector.entries:
            raise ValueError("V4.1 oQe captured no projection inputs")
        metadata = {
            "model_type": "deepseek_v41",
            "dataset": calib_dataset,
            "processed_samples": processed,
            "requested_samples": num_samples,
            "adaptive_max_samples": len(samples),
            "rounds": rounds,
            "seq_length": seq_length,
            "capture_modules": installed,
            "offloaded_expert_capture_modules": len(offload_handles) // 3,
            "captured_modules": len(collector.entries),
            "expert_coverage": _imatrix_expert_coverage_stats(collector.entries),
            "forward": "full_model_with_request_local_cache_and_engram",
        }
        return collector.entries, metadata
    finally:
        _restore_offloaded_expert_capture(offload_handles)
        collector.restore(model)


def collect_checkpoint_imatrix(
    model_path,
    *,
    calib_dataset,
    num_samples,
    seq_length,
    progress_callback=None,
    progress_start=13.0,
    progress_end=18.0,
):
    """Adapter for the official oQ collector, including cancellation cleanup."""
    from ...oq import _emit_progress, _imatrix_expert_coverage_sufficient
    from .loading import load

    fraction = calibration_moe_offload_fraction(model_path)
    model, processor = load(
        model_path,
        engram_ssd_offload=True,
        moe_expert_offload_resident_fraction=fraction,
    )
    try:

        def progress(done, total, entries):
            _emit_progress(
                progress_callback,
                "imatrix",
                progress_start + (progress_end - progress_start) * done / total,
                f"V4.1 calibration {done}/{total}",
                {"entry_count": len(entries), "processed_samples": done},
            )

        entries, metadata = collect_imatrix(
            model,
            processor.tokenizer,
            calib_dataset=calib_dataset,
            num_samples=num_samples,
            seq_length=seq_length,
            progress=progress,
            adaptive=True,
        )
        coverage = metadata["expert_coverage"]
        sufficient = _imatrix_expert_coverage_sufficient(
            coverage, require_expert_counts=True
        )
        metadata.update(
            coverage=coverage,
            requires_expert_counts=True,
            coverage_sufficient=sufficient,
            collection_sufficient=sufficient,
            uncalibrated_policy="preserve_source_precision",
            calibration_moe_offload_resident_fraction=fraction,
        )
        return entries, metadata
    finally:
        model.close()
        del model, processor
        mx.synchronize()
        mx.clear_cache()
