"""Opt-in ANE/GPU hybrid prefill for dense Qwen3.5/3.6/3.8 MLPs.

The private ANE runtime only accepts fixed shapes, so this backend is attached
to a specific loaded model and sequence length. Unsupported layers, flattened
token counts, dtypes, and decode/verify calls fall through unchanged.
"""

from __future__ import annotations

import gc
import importlib
import logging
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import cache as lm_cache
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from omlx.patches import qwen35_packed_linear
from omlx.utils import hardware, proc_memory

logger = logging.getLogger(__name__)

_COMPILE_LOCK = threading.RLock()
_PATCHED_CLASSES: set[type] = set()
_VLM_HOOK_INSTALLED = False
_VLM_GDN_HOOK_INSTALLED = False
_GDN_MODULES: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
# Legacy extensions compile one program per slice, and the private runtime on
# the reference M3 Ultra accepts 120 resident programs. Current extensions pack
# all slices into one multi-procedure program per ANE instance and bypass this
# fallback-only budget.
_ANE_RESIDENT_PROGRAM_LIMIT = 120
# Shared shape limits for compilation validation and scheduler guidance.
_ANE_MIN_SEQUENCE_LENGTH = 1024
_ANE_SEQUENCE_LENGTH_ALIGNMENT = 64
# First retry cap for split procedure banks after a monolithic bank fails to
# load. Program-create maps a bank's whole weight blob into the owning ANE's
# ~4 GiB device address window, so single-die chips reject two monolithic
# dual banks; 1 GiB spans keep every create well under the window.
_ANE_BANK_RETRY_MAX_BYTES = 1 << 30
# Proactive initial split cap for per-instance fp32 source weights (~4x the
# compiled INT8 bank size). Keeping each initial bank at <= 12 GiB fp32 (~3.0 GiB
# INT8) stays safely inside each ANE die's ~4 GiB device address window (2 balanced
# banks per die on a 64-layer 85%/100% 27B model); smooth retry halving falls back
# to 4 banks if temp space or device address space is tighter.
_ANE_BANK_INITIAL_MAX_SOURCE_BYTES = 12 << 30
_PATCHED_TEXT_MODEL_CLASSES: set[type] = set()
# A failed compile attempt's already-loaded partial banks are dropped
# (models cleared to []), but the ANE driver's own device-mapping release
# is asynchronous and sometimes lags the retry (observed directly: kernel
# log lines "ReleaseProgramResource: WARN: waitForPendingUpdate failed").
# Retrying immediately races that cleanup, so a machine with tight headroom
# can climb across attempts even though each individual attempt drops its
# references correctly. Gate every attempt (including the first) on real
# phys_footprint headroom against total system memory -- the same ledger
# the kernel's jetsam killer uses -- and give the driver a moment to catch
# up between attempts, instead of shrinking-and-retrying blind. Confirmed
# necessary live: a 4-attempt retry ladder (each individually bounded)
# still grew process RSS to 48.3GB on a 48GB machine and was jetsam-killed
# mid-retry.
_ANE_BANK_RETRY_MAX_MEMORY_FRACTION = 0.70
_ANE_BANK_RETRY_SETTLE_SECONDS = 0.5


def _ane_bank_memory_footprint_snapshot() -> tuple[int, int]:
    """``(current phys_footprint, total system memory)`` in bytes for the
    headroom gate and its skip-warning log, so "why did ANE bank compile
    stop retrying on this box" is answerable from one log line instead of
    just the fixed 70% threshold. Best-effort: returns ``(0, 0)`` if either
    measurement is unavailable."""
    try:
        return proc_memory.get_phys_footprint(), hardware.get_total_memory_bytes()
    except Exception:
        return 0, 0


def _ane_bank_memory_headroom_ok() -> bool:
    """True if phys_footprint has enough room left for another ANE procedure
    bank compile attempt. Defaults to allowing the attempt (returns True) if
    the measurement is unavailable, so a query failure never blocks the fast
    path -- this is a circuit breaker for a known failure mode, not a new
    hard dependency."""
    current, total = _ane_bank_memory_footprint_snapshot()
    if total <= 0:
        return True
    return current < total * _ANE_BANK_RETRY_MAX_MEMORY_FRACTION


@dataclass(frozen=True)
class _AnePrefillConfig:
    sequence_length: int
    fraction: float
    variant: int
    dual_ane: bool = False
    cpu_fraction: float = 0.0
    cpu_down_fraction: float = 0.0
    cpu_threads: int = 8
    cpu_shared_resource: bool = True
    ane_down_fraction: float = 0.0
    fused_down: bool = False
    tail_padding_min_tokens: int = 0
    gpu_suffix_views: bool = False
    pipeline: _AneCausalPipelineConfig | None = None
    attn_mlp_fraction: float | None = None
    attn_q_gate: bool = False


@dataclass
class _AneCausalPipelineConfig:
    sequence_length: int
    variant: int
    attn_q_gate: bool = False
    active: bool = True
    pairs: int = 0


@dataclass(frozen=True)
class _Qwen4AneProjState:
    model: Any
    model1: Any
    split_points: tuple[int, ...]
    dtype: mx.Dtype


@dataclass(frozen=True)
class _CombinedAttnQGateState:
    model: Any
    model1: Any
    q_weight: mx.array
    q_scales: mx.array
    q_biases: mx.array
    bits: int
    group_size: int
    gate_outputs: int
    dtype: mx.Dtype


@dataclass(frozen=True)
class _AneGDNConfig:
    sequence_length: int
    fraction: float
    variant: int
    dual_ane: bool = False
    cpu_fraction: float = 0.0
    cpu_threads: int = 8
    cpu_shared_resource: bool = True
    tail_padding_min_tokens: int = 0
    pipeline: _AneCausalPipelineConfig | None = None


@dataclass(frozen=True)
class _CpuLinearState:
    weight: mx.array
    gpu_weight: mx.array
    gpu_scales: mx.array
    gpu_biases: mx.array
    bits: int
    group_size: int


@dataclass(frozen=True)
class _AneDownState:
    model: Any
    model1: Any
    weight: mx.array
    scales: mx.array
    biases: mx.array
    ane_outputs: int
    gpu_outputs: int
    bits: int
    group_size: int
    cpu_weight: mx.array | None = None
    cpu_outputs: int = 0
    compile_weight0: mx.array | None = None
    compile_weight1: mx.array | None = None


@dataclass(frozen=True)
class _CombinedMLPState:
    model: Any
    weight: mx.array | None
    scales: mx.array | None
    biases: mx.array | None
    ane_outputs: int
    gpu_outputs: int
    model1: Any | None = None
    group_size: int = 128
    bits: int = 4
    cpu_weight: mx.array | None = None
    cpu_outputs: int = 0
    down_cpu: _CpuLinearState | None = None
    down_ane: _AneDownState | None = None
    # Up rows of a view-backed suffix; weight/scales/biases then hold gate rows.
    up_suffix: tuple[mx.array, mx.array, mx.array] | None = None
    dtype: mx.Dtype | None = None


@dataclass(frozen=True)
class _FusedDownMLPState:
    model: Any
    model1: Any
    gate_up_weight: mx.array
    gate_up_scales: mx.array
    gate_up_biases: mx.array
    down_weight: mx.array
    down_scales: mx.array
    down_biases: mx.array
    cpu_gate_up_weight: mx.array | None = None
    cpu_down_weight: mx.array | None = None


@dataclass(frozen=True)
class _CombinedGDNState:
    model: Any
    weight: mx.array
    scales: mx.array
    biases: mx.array
    qkv_outputs: int
    z_outputs: int
    bits: int
    group_size: int
    model1: Any | None = None
    b_outputs: int = 0
    a_outputs: int = 0
    cpu_weight: mx.array | None = None
    cpu_outputs: int = 0


def _target_verify(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if bool(kwargs.get("target_verify", False)):
        return True
    return bool(args and isinstance(args[0], bool) and args[0])


def _eligible_affine_linear(
    linear: Any, dtype: mx.Dtype | None, *, bits: int, group_size: int
) -> bool:
    # dtype is None when the sibling it came from has no stock scales.
    if dtype is None or not isinstance(linear, nn.QuantizedLinear):
        return False
    weight = getattr(linear, "weight", None)
    scales = getattr(linear, "scales", None)
    biases = getattr(linear, "biases", None)
    if weight is None or scales is None or biases is None or weight.ndim != 2:
        return False
    input_dim = int(weight.shape[1]) * 32 // bits
    return bool(
        dtype in (mx.float16, mx.bfloat16)
        and getattr(linear, "bits", None) == bits
        and getattr(linear, "group_size", None) == group_size
        and getattr(linear, "mode", None) == "affine"
        and "bias" not in linear
        and weight.dtype == mx.uint32
        and scales.dtype == dtype
        and biases.dtype == dtype
        and scales.shape == biases.shape
        and int(weight.shape[1]) * 32 == input_dim * bits
        and input_dim % group_size == 0
        and scales.shape == (weight.shape[0], input_dim // group_size)
    )


def _affine_spec(
    linear: Any,
    dtype: mx.Dtype | None,
    *,
    allowed_bits: tuple[int, ...] = (4, 5, 6, 8),
) -> tuple[int, int] | None:
    """Return a supported affine ``(bits, group_size)`` pair for ``linear``."""
    bits = getattr(linear, "bits", None)
    group_size = getattr(linear, "group_size", None)
    if bits not in allowed_bits or group_size not in (64, 128):
        return None
    if not _eligible_affine_linear(
        linear,
        dtype,
        bits=int(bits),
        group_size=int(group_size),
    ):
        return None
    return int(bits), int(group_size)


def _fused_swiglu_symbol(bits: int, *, dual: bool) -> str:
    if bits == 4:
        return "ane_dual_q4_swiglu_t" if dual else "ane_q4_swiglu_t"
    if bits in (5, 6, 8):
        return (
            "ane_dual_affine_swiglu_t"
            if dual
            else "ane_affine_swiglu_t"
        )
    raise ValueError(f"Unsupported ANE SwiGLU bit width: {bits}")


def _eligible_input(x: mx.array, config: _AnePrefillConfig) -> bool:
    if x.dtype not in (mx.float16, mx.bfloat16) or x.ndim < 3:
        return False
    input_dim = int(x.shape[-1])
    return int(x.size // input_dim) == config.sequence_length


def _tiled_input_plan(
    x: mx.array,
    sequence_length: int,
) -> tuple[int, int] | None:
    """Return ``(full_blocks, tail_rows)`` for a tileable wide prefill.

    Only a single prompt is tiled.  Flattening a real batch would lose the
    sequence boundaries required by the GDN recurrence.  Exact fixed shapes
    continue through the original fast path and do not use this planner.
    """
    if (
        x.dtype not in (mx.float16, mx.bfloat16)
        or x.ndim != 3
        or int(x.shape[0]) != 1
        or sequence_length <= 0
    ):
        return None
    rows = int(x.shape[-2])
    full_blocks, tail_rows = divmod(rows, sequence_length)
    if full_blocks < 1:
        return None
    return full_blocks, tail_rows


def _pad_fixed_shape_tail(x: mx.array, sequence_length: int) -> mx.array:
    """Zero-pad one tokenwise projection input to an ANE program's shape."""
    rows = int(x.shape[-2])
    if rows <= 0 or rows >= sequence_length:
        raise ValueError("ANE tail padding requires 1..sequence_length-1 rows")
    return mx.pad(x, [(0, 0), (0, sequence_length - rows), (0, 0)])


def _tail_padding_profitable(rows: int, config: Any) -> bool:
    threshold = int(getattr(config, "tail_padding_min_tokens", 0) or 0)
    return 0 < threshold <= rows < int(config.sequence_length)


def _tail_qmm_or_linear(linear: Any, x: mx.array, variant: int) -> mx.array:
    # Wide-tile tails follow the same routing thresholds as the non-ANE
    # prefill fallback: the native qmm only pays off from the patch's
    # min-tokens boundary (2048 default, 16384 for q8); shorter tails use
    # stock MLX.
    from omlx.patches.qwen35_q4_mlp import (
        _MIN_TOKENS,
        _Q8_MIN_TOKENS,
        _linear_qmm,
        _route_min_tokens_for_bits,
    )

    bits = getattr(linear, "bits", None)
    if x.shape[-2] < _route_min_tokens_for_bits(bits, _MIN_TOKENS, _Q8_MIN_TOKENS):
        return linear(x)
    return _linear_qmm(linear, x, variant)


def _pair_dual_models(model0: Any, model1: Any) -> bool:
    """Share one input IOSurface across a dual-ANE procedure pair when supported."""
    if model0 is None or model1 is None:
        return False
    try:
        from omlx.custom_kernels.quant_matmul import ane as fast

        if hasattr(fast, "ane_pair_shared_inputs"):
            return bool(fast.ane_pair_shared_inputs(model0, model1))
    except Exception:
        logger.debug("Dual-ANE shared input pairing skipped", exc_info=True)
    return False


def configure_qwen35_ane_prefill_scheduler(
    scheduler: Any,
    sequence_length: int,
    *,
    causal_pipeline: bool = False,
) -> bool:
    """Keep normal wide prompt chunks; projection backends tile internally."""
    if (
        sequence_length < _ANE_MIN_SEQUENCE_LENGTH
        or sequence_length % _ANE_SEQUENCE_LENGTH_ALIGNMENT
    ):
        raise ValueError(
            "ANE prefill sequence_length must be a multiple of "
            f"{_ANE_SEQUENCE_LENGTH_ALIGNMENT} >= {_ANE_MIN_SEQUENCE_LENGTH}"
        )
    config = getattr(scheduler, "config", None)
    if config is None:
        return False
    model = getattr(scheduler, "model", None)
    if model is not None:
        getattr(model, "_language_model", model).prefills_last_token = False
    step = int(getattr(config, "prefill_step_size", 0) or 0)
    floor = int(getattr(scheduler, "_qwen35_prefill_floor", 0) or 0)
    target_width = 2 * sequence_length if causal_pipeline else sequence_length
    if causal_pipeline and floor < target_width:
        try:
            scheduler._qwen35_prefill_floor = target_width
            floor = target_width
            align_block = getattr(scheduler, "_align_paged_cache_block_size", None)
            if callable(align_block):
                align_block()
        except Exception:
            pass
    delivered_cap = max(step, floor)
    block_size = int(getattr(config, "paged_cache_block_size", 0) or 0)
    if getattr(scheduler, "block_aware_cache", None) is not None and block_size:
        # Boundary snapshots cut every prefill chunk at the next cache block
        # edge, so the block size caps the delivered width regardless of the
        # configured step or the qwen35 floor.
        delivered_cap = min(delivered_cap, block_size) if delivered_cap else block_size
    if delivered_cap and target_width > delivered_cap:
        # Round down so the recommended shape passes alignment validation.
        usable = (
            delivered_cap // _ANE_SEQUENCE_LENGTH_ALIGNMENT
        ) * _ANE_SEQUENCE_LENGTH_ALIGNMENT
        if usable < _ANE_MIN_SEQUENCE_LENGTH:
            usable = 0
        if usable:
            if causal_pipeline:
                logger.warning(
                    "Qwen ANE prefill target chunk width=%d (sequence_length=%d, "
                    "causal_pipeline=True) exceeds the delivered prefill chunk width "
                    "(~%d tokens). Chunks narrower than 2 * sequence_length fall back "
                    "to sequential tiles. Set sequence_length=%d or raise "
                    "paged_cache_block_size / prefill_step_size to use causal pairs.",
                    target_width,
                    sequence_length,
                    delivered_cap,
                    usable // 2 if usable >= 2 * _ANE_MIN_SEQUENCE_LENGTH else usable,
                )
            else:
                logger.warning(
                    "Qwen ANE prefill sequence_length=%d exceeds the delivered "
                    "prefill chunk width (~%d tokens). Chunks narrower than the "
                    "compiled shape require eligible tail padding to execute on "
                    "ANE. Set sequence_length=%d or a smaller valid shape to "
                    "use unpadded tiles.",
                    sequence_length,
                    delivered_cap,
                    usable,
                )
        else:
            logger.warning(
                "Qwen ANE prefill chunk width (~%d tokens) is below the "
                "minimum ANE sequence length (%d). These chunks require "
                "eligible tail padding to execute on ANE; changing "
                "sequence_length alone cannot provide an unpadded tile. "
                "For unpadded tiles, raise the effective prefill chunk width "
                "to at least %d (capped by the paged cache block size with "
                "block-aware caching).",
                delivered_cap,
                _ANE_MIN_SEQUENCE_LENGTH,
                _ANE_MIN_SEQUENCE_LENGTH,
            )
    logger.info(
        "Qwen ANE prefill preserving scheduler chunks; projection tile=%d "
        "(causal_pipeline=%s, step=%d, floor=%d)",
        sequence_length,
        causal_pipeline,
        step,
        floor,
    )
    return True


def _eligible_pair(mlp: Any) -> bool:
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    gate_dtype = getattr(getattr(gate, "scales", None), "dtype", None)
    gate_spec = _affine_spec(gate, gate_dtype, allowed_bits=(4, 5, 6, 8))
    up_spec = _affine_spec(up, gate_dtype, allowed_bits=(4, 5, 6, 8))
    down_spec = _affine_spec(
        down,
        getattr(getattr(down, "scales", None), "dtype", None),
        allowed_bits=(2, 4, 5, 6, 8),
    )
    return bool(
        gate_spec is not None
        and gate_spec == up_spec
        and down_spec is not None
        and gate.weight.shape == up.weight.shape
        and gate.scales.shape == up.scales.shape
        and int(down.weight.shape[1]) * 32
        == int(gate.weight.shape[0]) * int(getattr(down, "bits", 0))
        and int(down.weight.shape[0])
        == int(gate.weight.shape[1]) * 32 // int(getattr(gate, "bits", 0))
    )


def _cpu_gate_kernel_symbol(bits: int, *, dual: bool = True) -> str | None:
    if bits == 4:
        return (
            "ane_dual_cpu_fp16_q4_swiglu_t"
            if dual
            else "ane_cpu_fp16_q4_swiglu_t"
        )
    if bits in (5, 6, 8):
        return (
            "ane_dual_cpu_fp16_swiglu_t"
            if dual
            else "ane_cpu_fp16_swiglu_t"
        )
    return None


def _cpu_gdn_kernel_symbol(*, dual: bool) -> str:
    return (
        "ane_dual_cpu_fp16_affine_qmm_t"
        if dual
        else "ane_cpu_fp16_affine_qmm_t"
    )


def _prepare_cpu_linear(
    linear: Any, fraction: float
) -> _CpuLinearState | None:
    """Eagerly split one affine projection into FP16 CPU and quantized GPU rows."""
    from omlx.custom_kernels.quant_matmul import ane as fast

    if fraction <= 0 or getattr(linear, "scales", None) is None:
        return None
    # Without the native symbol the dispatch wrapper would raise at first use
    # and latch the whole layer off; stay a clean no-op like the other sites.
    if not fast.has_symbol("cpu_fp16_affine_qmm_t"):
        return None
    spec = _affine_spec(linear, mx.float16)
    if spec is None:
        return None
    bits, group_size = spec
    output_dim = int(linear.weight.shape[0])
    cpu_outputs = (int(output_dim * fraction) // 64) * 64
    gpu_outputs = output_dim - cpu_outputs
    if cpu_outputs <= 0 or gpu_outputs <= 0 or gpu_outputs % 64:
        return None
    weight = mx.contiguous(
        mx.dequantize(
            linear.weight[:cpu_outputs],
            linear.scales[:cpu_outputs],
            linear.biases[:cpu_outputs],
            group_size=group_size,
            bits=bits,
        ).astype(mx.float16)
    )
    gpu_weight = mx.contiguous(linear.weight[cpu_outputs:])
    gpu_scales = mx.contiguous(linear.scales[cpu_outputs:])
    gpu_biases = mx.contiguous(linear.biases[cpu_outputs:])
    mx.eval(weight, gpu_weight, gpu_scales, gpu_biases)
    return _CpuLinearState(
        weight=weight,
        gpu_weight=gpu_weight,
        gpu_scales=gpu_scales,
        gpu_biases=gpu_biases,
        bits=bits,
        group_size=group_size,
    )


def _prepare_down_for_bank(
    linear: Any,
    config: _AnePrefillConfig,
) -> _AneDownState | None:
    """Split down-projection output rows across dual ANE, CPU, and GPU.

    Unlike the abandoned hidden-channel split, every backend owns complete
    output rows. The results can therefore be concatenated without summing
    independently approximated partial dot products.
    """
    if config.ane_down_fraction <= 0 or not config.dual_ane:
        return None
    dtype = getattr(getattr(linear, "scales", None), "dtype", None)
    spec = _affine_spec(linear, dtype, allowed_bits=(4, 5, 6, 8))
    if spec is None:
        return None
    bits, group_size = spec
    output_dim = int(linear.weight.shape[0])
    ane_outputs = (
        int(output_dim * config.ane_down_fraction) // 128
    ) * 128
    split = ane_outputs // 2
    cpu_enabled = bool(
        config.cpu_down_fraction > 0
        and dtype == mx.float16
    )
    cpu_outputs = (
        (int(output_dim * config.cpu_down_fraction) // 64) * 64
        if cpu_enabled
        else 0
    )
    gpu_start = ane_outputs + cpu_outputs
    gpu_outputs = output_dim - gpu_start
    if (
        ane_outputs <= 0
        or split % 64
        or gpu_outputs <= 0
        or gpu_outputs % 64
    ):
        return None

    def dense_rows(start: int, stop: int) -> mx.array:
        return mx.contiguous(
            mx.dequantize(
                linear.weight[start:stop],
                linear.scales[start:stop],
                linear.biases[start:stop],
                group_size=group_size,
                bits=bits,
            ).astype(mx.float32)
        )

    dense0 = dense_rows(0, split)
    dense1 = dense_rows(split, ane_outputs)
    cpu_weight = None
    if cpu_outputs:
        cpu_weight = mx.contiguous(
            mx.dequantize(
                linear.weight[ane_outputs:gpu_start],
                linear.scales[ane_outputs:gpu_start],
                linear.biases[ane_outputs:gpu_start],
                group_size=group_size,
                bits=bits,
            ).astype(mx.float16)
        )
    weight = mx.contiguous(linear.weight[gpu_start:])
    scales = mx.contiguous(linear.scales[gpu_start:])
    biases = mx.contiguous(linear.biases[gpu_start:])
    values = [dense0, dense1, weight, scales, biases]
    if cpu_weight is not None:
        values.append(cpu_weight)
    mx.eval(*values)
    return _AneDownState(
        model=None,
        model1=None,
        weight=weight,
        scales=scales,
        biases=biases,
        ane_outputs=ane_outputs,
        gpu_outputs=gpu_outputs,
        bits=bits,
        group_size=group_size,
        cpu_weight=cpu_weight,
        cpu_outputs=cpu_outputs,
        compile_weight0=dense0,
        compile_weight1=dense1,
    )


def _gate_up_gpu_suffix(
    gate: Any, up: Any, gpu_start: int, config: _AnePrefillConfig
) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, mx.array, mx.array] | None]:
    """Return the GPU gate/up suffix rows and, for views, the separate up rows."""
    if config.gpu_suffix_views:
        return (
            gate.weight[gpu_start:],
            gate.scales[gpu_start:],
            gate.biases[gpu_start:],
            (up.weight[gpu_start:], up.scales[gpu_start:], up.biases[gpu_start:]),
        )
    weight = mx.contiguous(
        mx.concatenate((gate.weight[gpu_start:], up.weight[gpu_start:]), axis=0)
    )
    scales = mx.contiguous(
        mx.concatenate((gate.scales[gpu_start:], up.scales[gpu_start:]), axis=0)
    )
    biases = mx.contiguous(
        mx.concatenate((gate.biases[gpu_start:], up.biases[gpu_start:]), axis=0)
    )
    return weight, scales, biases, None


def _split_suffix_kwargs(state: _CombinedMLPState) -> dict[str, Any]:
    return {} if state.up_suffix is None else {"up_suffix": state.up_suffix}


def _compile_pair(mlp: Any, config: _AnePrefillConfig) -> _CombinedMLPState | None:
    from omlx.custom_kernels.quant_matmul import ane as fast

    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    if not _eligible_pair(mlp):
        return None

    cache = getattr(mlp, "_omlx_ane_prefill_cache", None)
    if cache is None:
        cache = {}
        mlp._omlx_ane_prefill_cache = cache

    output_dim = int(gate.weight.shape[0])
    bits = int(gate.bits)
    group_size = int(gate.group_size)
    dual_ane = bool(
        config.dual_ane
        and fast.has_symbol("ane_dual_affine_qmm_t")
        and fast.has_symbol(_fused_swiglu_symbol(bits, dual=True))
    )
    if bits != 4 and not fast.has_symbol(_fused_swiglu_symbol(bits, dual=dual_ane)):
        return None
    alignment = 128 if dual_ane else 64
    allow_ane_only = bool(
        dual_ane and config.cpu_fraction <= 0 and fast.has_symbol("ane_dual_only_t")
    )
    if config.fraction >= 0.999 and allow_ane_only:
        ane_outputs = (output_dim // alignment) * alignment
    else:
        ane_outputs = (int(output_dim * config.fraction) // alignment) * alignment
    cpu_enabled = bool(
        config.cpu_fraction > 0
        and gate.scales.dtype == mx.float16
        and up.scales.dtype == mx.float16
        and fast.has_symbol(_cpu_gate_kernel_symbol(bits, dual=dual_ane))
    )
    cpu_outputs = (
        (int(output_dim * config.cpu_fraction) // 64) * 64 if cpu_enabled else 0
    )
    gpu_start = ane_outputs + cpu_outputs
    gpu_outputs = output_dim - gpu_start
    if ane_outputs <= 0 or gpu_outputs < 0 or gpu_outputs % 64:
        return None
    if gpu_outputs == 0 and not allow_ane_only:
        return None

    key = (
        config.sequence_length,
        ane_outputs,
        bits,
        cpu_outputs,
        config.cpu_down_fraction,
        group_size,
        "dual" if dual_ane else "linear",
        config.gpu_suffix_views,
    )
    if key in cache:
        return cache[key]

    with _COMPILE_LOCK:
        if key in cache:
            return cache[key]

        def dense_slice(start: int, end: int) -> mx.array:
            return mx.contiguous(
                mx.concatenate(
                    [
                        mx.dequantize(
                            linear.weight[start:end],
                            linear.scales[start:end],
                            linear.biases[start:end],
                            group_size=group_size,
                            bits=bits,
                        ).astype(mx.float32)
                        for linear in (gate, up)
                    ],
                    axis=0,
                )
            )

        if dual_ane:
            split = ane_outputs // 2
            dense0 = dense_slice(0, split)
            dense1 = dense_slice(split, ane_outputs)
        else:
            dense0 = dense_slice(0, ane_outputs)
            dense1 = None
        cpu_weight = None
        if cpu_outputs:
            cpu_weight = mx.contiguous(
                mx.concatenate(
                    [
                        mx.dequantize(
                            linear.weight[ane_outputs:gpu_start],
                            linear.scales[ane_outputs:gpu_start],
                            linear.biases[ane_outputs:gpu_start],
                            group_size=group_size,
                            bits=bits,
                        ).astype(mx.float16)
                        for linear in (gate, up)
                    ],
                    axis=0,
                )
            )
        if gpu_outputs > 0:
            weight, scales, biases, up_suffix = _gate_up_gpu_suffix(
                gate, up, gpu_start, config
            )
            values = [dense0, weight, scales, biases, *(up_suffix or ())]
        else:
            weight = scales = biases = up_suffix = None
            values = [dense0]
        if cpu_weight is not None:
            values.append(cpu_weight)
        if dense1 is not None:
            values.append(dense1)
        mx.eval(*values)
        model = (
            fast.ane_compile_linear(dense0, config.sequence_length, 1)
            if dual_ane
            else fast.ane_compile_linear(dense0, config.sequence_length)
        )
        model1 = (
            fast.ane_compile_linear(dense1, config.sequence_length, 2)
            if dense1 is not None
            else None
        )
        _pair_dual_models(model, model1)
        state = _CombinedMLPState(
            model=model,
            weight=weight,
            scales=scales,
            biases=biases,
            ane_outputs=ane_outputs,
            gpu_outputs=gpu_outputs,
            bits=bits,
            model1=model1,
            group_size=group_size,
            cpu_weight=cpu_weight,
            cpu_outputs=cpu_outputs,
            down_cpu=_prepare_cpu_linear(
                mlp.down_proj, config.cpu_down_fraction
            ),
            up_suffix=up_suffix,
            dtype=gate.scales.dtype,
        )
        cache[key] = state
        logger.debug(
            "Compiled combined private ANE Qwen gate+up slice %d->%d at "
            "sequence length %d",
            dense0.shape[1],
            dense0.shape[0] + (dense1.shape[0] if dense1 is not None else 0),
            config.sequence_length,
        )
        return state


def _prepare_pair_for_bank(
    mlp: Any, config: _AnePrefillConfig
) -> tuple[_CombinedMLPState, mx.array, mx.array | None] | None:
    from omlx.custom_kernels.quant_matmul import ane as fast

    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    if not _eligible_pair(mlp):
        return None
    output_dim = int(gate.weight.shape[0])
    bits = int(gate.bits)
    group_size = int(gate.group_size)
    dual_ane = bool(config.dual_ane)
    if bits != 4 and not fast.has_symbol(
        _fused_swiglu_symbol(bits, dual=dual_ane)
    ):
        return None
    alignment = 128 if dual_ane else 64
    allow_ane_only = bool(
        dual_ane and config.cpu_fraction <= 0 and fast.has_symbol("ane_dual_only_t")
    )
    if config.fraction >= 0.999 and allow_ane_only:
        ane_outputs = (output_dim // alignment) * alignment
    else:
        ane_outputs = (int(output_dim * config.fraction) // alignment) * alignment
    cpu_enabled = bool(
        config.cpu_fraction > 0
        and gate.scales.dtype == mx.float16
        and up.scales.dtype == mx.float16
        and fast.has_symbol(_cpu_gate_kernel_symbol(bits, dual=dual_ane))
    )
    cpu_outputs = (
        (int(output_dim * config.cpu_fraction) // 64) * 64 if cpu_enabled else 0
    )
    gpu_start = ane_outputs + cpu_outputs
    gpu_outputs = output_dim - gpu_start
    if ane_outputs <= 0 or gpu_outputs < 0 or gpu_outputs % 64:
        return None
    if gpu_outputs == 0 and not allow_ane_only:
        return None

    def dense_slice(start: int, end: int) -> mx.array:
        return mx.contiguous(
            mx.concatenate(
                [
                    mx.dequantize(
                        linear.weight[start:end],
                        linear.scales[start:end],
                        linear.biases[start:end],
                        group_size=group_size,
                        bits=bits,
                    ).astype(mx.float32)
                    for linear in (gate, up)
                ],
                axis=0,
            )
        )

    if dual_ane:
        split = ane_outputs // 2
        dense0 = dense_slice(0, split)
        dense1 = dense_slice(split, ane_outputs)
    else:
        dense0 = dense_slice(0, ane_outputs)
        dense1 = None
    cpu_weight = None
    if cpu_outputs:
        cpu_weight = mx.contiguous(
            mx.concatenate(
                [
                    mx.dequantize(
                        linear.weight[ane_outputs:gpu_start],
                        linear.scales[ane_outputs:gpu_start],
                        linear.biases[ane_outputs:gpu_start],
                        group_size=group_size,
                        bits=bits,
                    ).astype(mx.float16)
                    for linear in (gate, up)
                ],
                axis=0,
            )
        )
    if gpu_outputs > 0:
        weight, scales, biases, up_suffix = _gate_up_gpu_suffix(
            gate, up, gpu_start, config
        )
        values = [dense0, weight, scales, biases, *(up_suffix or ())]
    else:
        weight = scales = biases = up_suffix = None
        values = [dense0]
    if dense1 is not None:
        values.append(dense1)
    if cpu_weight is not None:
        values.append(cpu_weight)
    mx.eval(*values)
    down_ane = _prepare_down_for_bank(mlp.down_proj, config)
    return (
        _CombinedMLPState(
            model=None,
            weight=weight,
            scales=scales,
            biases=biases,
            ane_outputs=ane_outputs,
            gpu_outputs=gpu_outputs,
            bits=bits,
            model1=None,
            group_size=group_size,
            cpu_weight=cpu_weight,
            cpu_outputs=cpu_outputs,
            down_cpu=(
                None
                if down_ane is not None
                else _prepare_cpu_linear(
                    mlp.down_proj, config.cpu_down_fraction
                )
            ),
            down_ane=down_ane,
            up_suffix=up_suffix,
            dtype=gate.scales.dtype,
        ),
        dense0,
        dense1,
    )


def _prepare_pair_runtime_state(
    mlp: Any,
    config: _AnePrefillConfig,
    model: Any,
    model1: Any,
) -> _CombinedMLPState | None:
    """Prepare only the mutable CPU/GPU slices for a compiled ANE width.

    Hardware tuning compiles one representative procedure for each ANE width
    into a small calibration bank.  CPU and GPU boundaries can then move
    without dequantizing or recompiling the ANE prefix again.  Keeping this
    helper beside the production preparation code also guarantees that the
    tuner exercises the same row alignment, q4 eligibility, and down-split
    implementation as normal inference.
    """
    from omlx.custom_kernels.quant_matmul import ane as fast

    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    if not _eligible_pair(mlp):
        return None
    output_dim = int(gate.weight.shape[0])
    bits = int(gate.bits)
    group_size = int(gate.group_size)
    alignment = 128 if config.dual_ane else 64
    allow_ane_only = bool(
        config.dual_ane
        and config.cpu_fraction <= 0
        and fast.has_symbol("ane_dual_only_t")
    )
    if config.fraction >= 0.999 and allow_ane_only:
        ane_outputs = (output_dim // alignment) * alignment
    else:
        ane_outputs = (int(output_dim * config.fraction) // alignment) * alignment
    cpu_enabled = bool(
        config.cpu_fraction > 0
        and gate.scales.dtype == mx.float16
        and up.scales.dtype == mx.float16
        and fast.has_symbol(
            _cpu_gate_kernel_symbol(bits, dual=bool(config.dual_ane))
        )
    )
    cpu_outputs = (
        (int(output_dim * config.cpu_fraction) // 64) * 64 if cpu_enabled else 0
    )
    gpu_start = ane_outputs + cpu_outputs
    gpu_outputs = output_dim - gpu_start
    if ane_outputs <= 0 or gpu_outputs < 0 or gpu_outputs % 64:
        return None
    if gpu_outputs == 0 and not allow_ane_only:
        return None

    cpu_weight = None
    if cpu_outputs:
        cpu_weight = mx.contiguous(
            mx.concatenate(
                [
                    mx.dequantize(
                        linear.weight[ane_outputs:gpu_start],
                        linear.scales[ane_outputs:gpu_start],
                        linear.biases[ane_outputs:gpu_start],
                        group_size=group_size,
                        bits=bits,
                    ).astype(mx.float16)
                    for linear in (gate, up)
                ],
                axis=0,
            )
        )
    if gpu_outputs > 0:
        weight, scales, biases, up_suffix = _gate_up_gpu_suffix(
            gate, up, gpu_start, config
        )
        values = [weight, scales, biases, *(up_suffix or ())]
    else:
        weight = scales = biases = up_suffix = None
        values = []
    if cpu_weight is not None:
        values.append(cpu_weight)
    if values:
        mx.eval(*values)
    return _CombinedMLPState(
        model=model,
        weight=weight,
        scales=scales,
        biases=biases,
        ane_outputs=ane_outputs,
        gpu_outputs=gpu_outputs,
        model1=model1,
        group_size=group_size,
        bits=bits,
        cpu_weight=cpu_weight,
        cpu_outputs=cpu_outputs,
        down_cpu=_prepare_cpu_linear(mlp.down_proj, config.cpu_down_fraction),
        up_suffix=up_suffix,
        dtype=gate.scales.dtype,
    )


def _gdn_linears(gdn: Any) -> tuple[Any, Any, Any, Any]:
    return (
        getattr(gdn, "in_proj_qkv", None),
        getattr(gdn, "in_proj_z", None),
        getattr(gdn, "in_proj_b", None),
        getattr(gdn, "in_proj_a", None),
    )


def _post_ane_linear(
    linear: Any,
    x: mx.array,
    variant: int,
    *,
    cpu_state: _CpuLinearState | None = None,
    cpu_threads: int = 8,
    cpu_shared_resource: bool = True,
) -> mx.array:
    """Use the measured short-q8 winner for projections outside the split.

    The custom q8 tile only overtakes MLX's stock affine matmul at long token
    counts. ANE operates on a fixed 2K shape, so forcing that tile for the MLP
    down or the small GDN b/a projections would give back part of the offload
    gain. Other quantizations retain the existing exact native route.
    """
    if cpu_state is not None:
        from omlx.custom_kernels.quant_matmul import ane as fast

        return fast.cpu_fp16_affine_qmm_t(
            x,
            cpu_state.weight,
            cpu_state.gpu_weight,
            cpu_state.gpu_scales,
            cpu_state.gpu_biases,
            cpu_state.bits,
            variant,
            cpu_state.group_size,
            cpu_threads,
            cpu_shared_resource,
        )

    from omlx.patches.qwen35_q4_mlp import _Q8_MIN_TOKENS, _linear_qmm

    if getattr(linear, "bits", None) == 8:
        if x.ndim >= 3 and int(x.shape[-2]) < _Q8_MIN_TOKENS:
            return linear(x)
    return _linear_qmm(linear, x, variant)


def _post_ane_down(
    linear: Any,
    x: mx.array,
    state: _AneDownState | None,
    config: _AnePrefillConfig,
    fallback: _CpuLinearState | None,
) -> mx.array:
    if state is None:
        return _post_ane_linear(
            linear,
            x,
            config.variant,
            cpu_state=fallback,
            cpu_threads=config.cpu_threads,
            cpu_shared_resource=config.cpu_shared_resource,
        )
    if (
        state.model is None
        or state.model1 is None
        or state.scales.dtype != x.dtype
    ):
        raise RuntimeError("ANE down-projection state is incomplete")

    from omlx.custom_kernels.quant_matmul import ane as fast

    if state.cpu_weight is not None:
        return fast.ane_dual_cpu_fp16_affine_qmm_t(
            x,
            state.cpu_weight,
            state.weight,
            state.scales,
            state.biases,
            state.model,
            state.model1,
            state.bits,
            config.variant,
            state.group_size,
            0,
            config.cpu_threads,
            config.cpu_shared_resource,
        )
    return fast.ane_dual_affine_qmm_t(
        x,
        state.weight,
        state.scales,
        state.biases,
        state.model,
        state.model1,
        state.bits,
        config.variant,
        state.group_size,
        0,
    )


def _register_gdn_module(gdn: Any) -> None:
    qkv, _, _, _ = _gdn_linears(gdn)
    if qkv is not None:
        _GDN_MODULES[id(qkv)] = gdn


def _eligible_gdn(gdn: Any) -> bool:
    qkv, z, b, a = _gdn_linears(gdn)
    dtype = getattr(getattr(qkv, "scales", None), "dtype", None)
    specs = [_affine_spec(linear, dtype) for linear in (qkv, z, b, a)]
    return bool(
        all(spec is not None for spec in specs)
        and all(
            int(linear.weight.shape[1]) * 32 // int(linear.bits)
            == int(qkv.weight.shape[1]) * 32 // int(qkv.bits)
            for linear in (qkv, z, b, a)
        )
        and int(qkv.weight.shape[0]) % 64 == 0
        and int(z.weight.shape[0]) % 64 == 0
    )


def _recurrent_safe_gdn_ane_outputs(
    z_outputs: int,
    qkv_outputs: int,
    fraction: float,
    alignment: int,
) -> int:
    """Return an aligned ANE slice that never enters recurrent QKV rows.

    The ANE compiler requantizes its source slice to per-output-channel INT8.
    Applying that approximation to QKV changes the recurrent state at every
    token, so the error can accumulate over a long prompt. Z is a token-local
    output gate: offloading all of it preserves useful ANE/GPU overlap without
    feeding approximate values back into the next recurrent step.
    """
    if z_outputs <= 0 or qkv_outputs <= 0 or z_outputs % alignment:
        return 0
    total_outputs = z_outputs + qkv_outputs
    requested = (int(total_outputs * fraction) // alignment) * alignment
    return z_outputs if requested >= z_outputs else 0


def _pack_affine_gdn_suffix(
    qkv: Any,
    b: Any,
    a: Any,
    qkv_offset: int,
    qkv_spec: tuple[int, int],
) -> tuple[mx.array, mx.array, mx.array, int, int] | None:
    if qkv_spec[0] != 6:
        return None
    dtype = qkv.scales.dtype
    if _affine_spec(b, dtype) != qkv_spec or _affine_spec(a, dtype) != qkv_spec:
        return None

    b_outputs = int(b.weight.shape[0])
    a_outputs = int(a.weight.shape[0])
    suffix_outputs = int(qkv.weight.shape[0]) - qkv_offset + b_outputs + a_outputs
    padding = (-suffix_outputs) % 128
    weights = [qkv.weight[qkv_offset:], b.weight, a.weight]
    scales = [qkv.scales[qkv_offset:], b.scales, a.scales]
    biases = [qkv.biases[qkv_offset:], b.biases, a.biases]
    if padding:
        weights.append(mx.zeros((padding, qkv.weight.shape[1]), dtype=mx.uint32))
        scales.append(mx.zeros((padding, qkv.scales.shape[1]), dtype=dtype))
        biases.append(mx.zeros((padding, qkv.biases.shape[1]), dtype=dtype))
    return (
        mx.contiguous(mx.concatenate(weights, axis=0)),
        mx.contiguous(mx.concatenate(scales, axis=0)),
        mx.contiguous(mx.concatenate(biases, axis=0)),
        b_outputs,
        a_outputs,
    )


def _compile_gdn(gdn: Any, config: _AneGDNConfig) -> _CombinedGDNState | None:
    from omlx.custom_kernels.quant_matmul import ane as fast

    if not _eligible_gdn(gdn) or not fast.has_symbol("ane_affine_qmm_t"):
        return None
    qkv, z, b, a = _gdn_linears(gdn)
    cache = getattr(gdn, "_omlx_ane_gdn_cache", None)
    if cache is None:
        cache = {}
        gdn._omlx_ane_gdn_cache = cache

    # Put z first so the approximate ANE slice can stop at the token-local
    # gate boundary. Recurrent q/k/v channels remain on the source-precision
    # GPU path (or the explicitly configured FP16 CPU path).
    logical = (z, qkv)
    z_outputs = int(z.weight.shape[0])
    qkv_outputs = int(qkv.weight.shape[0])
    total_outputs = z_outputs + qkv_outputs
    qkv_spec = _affine_spec(qkv, qkv.scales.dtype)
    z_spec = _affine_spec(z, qkv.scales.dtype)
    if qkv_spec is None or z_spec is None:
        return None
    qkv_bits, qkv_group_size = qkv_spec
    dual_ane = bool(config.dual_ane and fast.has_symbol("ane_dual_affine_qmm_t"))
    alignment = 128 if dual_ane else 64
    ane_outputs = _recurrent_safe_gdn_ane_outputs(
        z_outputs,
        qkv_outputs,
        config.fraction,
        alignment,
    )
    cpu_enabled = bool(
        config.cpu_fraction > 0
        and qkv.scales.dtype == mx.float16
        and fast.has_symbol(_cpu_gdn_kernel_symbol(dual=dual_ane))
    )
    cpu_outputs = (
        (int(total_outputs * config.cpu_fraction) // 64) * 64
        if cpu_enabled
        else 0
    )
    gpu_outputs = total_outputs - ane_outputs - cpu_outputs
    # The native GPU suffix accepts one quantization format. The quality-safe
    # split puts exactly all of z on ANE, leaving homogeneous qkv on the GPU.
    if ane_outputs != z_outputs:
        return None
    qkv_offset = ane_outputs - z_outputs
    packed_suffix = (
        None
        if cpu_outputs
        else _pack_affine_gdn_suffix(qkv, b, a, qkv_offset, qkv_spec)
    )
    b_outputs = a_outputs = 0
    if packed_suffix is None:
        if gpu_outputs <= 0 or gpu_outputs % 64:
            return None
        gpu_offset = qkv_offset + cpu_outputs
        weight = mx.contiguous(qkv.weight[gpu_offset:])
        scales = mx.contiguous(qkv.scales[gpu_offset:])
        biases = mx.contiguous(qkv.biases[gpu_offset:])
    else:
        weight, scales, biases, b_outputs, a_outputs = packed_suffix
    key = (
        config.sequence_length,
        ane_outputs,
        cpu_outputs,
        qkv_spec,
        z_spec,
        (
            "z_qkv_b_a_pad_dual_affine"
            if dual_ane
            else "z_qkv_b_a_pad_affine"
        )
        if packed_suffix is not None
        else ("z_qkv_dual_row_int8" if dual_ane else "z_qkv_row_int8"),
    )
    if key in cache:
        return cache[key]

    with _COMPILE_LOCK:
        if key in cache:
            return cache[key]

        def dense_logical_slice(start: int, end: int) -> mx.array:
            parts: list[mx.array] = []
            offset = 0
            for linear in logical:
                outputs = int(linear.weight.shape[0])
                lo = max(start - offset, 0)
                hi = min(end - offset, outputs)
                if lo < hi:
                    spec = _affine_spec(linear, qkv.scales.dtype)
                    if spec is None:
                        raise RuntimeError("Unsupported mixed GDN quantization")
                    bits, group_size = spec
                    parts.append(
                        mx.dequantize(
                            linear.weight[lo:hi],
                            linear.scales[lo:hi],
                            linear.biases[lo:hi],
                            group_size=group_size,
                            bits=bits,
                        ).astype(mx.float32)
                    )
                offset += outputs
            return mx.contiguous(mx.concatenate(parts, axis=0))

        if dual_ane:
            split = ane_outputs // 2
            dense0 = dense_logical_slice(0, split)
            dense1 = dense_logical_slice(split, ane_outputs)
        else:
            dense0 = dense_logical_slice(0, ane_outputs)
            dense1 = None
        qkv_offset = ane_outputs - z_outputs
        gpu_offset = qkv_offset + cpu_outputs
        cpu_weight = None
        if cpu_outputs:
            cpu_weight = mx.contiguous(
                mx.dequantize(
                    qkv.weight[qkv_offset:gpu_offset],
                    qkv.scales[qkv_offset:gpu_offset],
                    qkv.biases[qkv_offset:gpu_offset],
                    group_size=qkv_group_size,
                    bits=qkv_bits,
                ).astype(mx.float16)
            )
        values = [dense0, weight, scales, biases]
        if cpu_weight is not None:
            values.append(cpu_weight)
        if dense1 is not None:
            values.append(dense1)
        mx.eval(*values)
        model = (
            fast.ane_compile_linear(dense0, config.sequence_length, 1)
            if dual_ane
            else fast.ane_compile_linear(dense0, config.sequence_length)
        )
        model1 = (
            fast.ane_compile_linear(dense1, config.sequence_length, 2)
            if dense1 is not None
            else None
        )
        _pair_dual_models(model, model1)
        state = _CombinedGDNState(
            model=model,
            weight=weight,
            scales=scales,
            biases=biases,
            qkv_outputs=qkv_outputs,
            z_outputs=z_outputs,
            bits=qkv_bits,
            group_size=qkv_group_size,
            model1=model1,
            b_outputs=b_outputs,
            a_outputs=a_outputs,
            cpu_weight=cpu_weight,
            cpu_outputs=cpu_outputs,
        )
        cache[key] = state
        return state


def _min_viable_gdn_fraction(gdn: Any, alignment: int) -> float | None:
    """Smallest 6-decimal fraction whose aligned slice covers exactly z on ``gdn``.

    Wider requests are capped at z so approximate ANE rows never enter the
    recurrent qkv projection. ``None`` means z cannot be represented exactly
    with this ANE alignment.
    """
    qkv, z, _, _ = _gdn_linears(gdn)
    if qkv is None or z is None:
        return None
    z_outputs = int(z.weight.shape[0])
    total_outputs = z_outputs + int(qkv.weight.shape[0])
    if total_outputs <= 0 or z_outputs <= 0 or z_outputs % alignment:
        return None
    ane_min = z_outputs
    # Round up to 6 decimals: the Mac app stores fractions at that precision,
    # and an exact non-terminating floor such as 1/3 falls one channel short.
    units = -(-ane_min * 1_000_000 // total_outputs)
    fraction = units / 1_000_000
    if (int(total_outputs * fraction) // alignment) * alignment < ane_min:
        fraction = (units + 1) / 1_000_000
    return fraction


def _log_gdn_recurrent_safe_cap(
    model: Any,
    requested_fraction: float,
    gdn_count: int,
    dual_ane: bool,
) -> None:
    """Report when a wider requested GDN slice is precision-capped at z."""
    if not gdn_count:
        return
    gdn = next(
        (
            module
            for module in (model.modules() if hasattr(model, "modules") else ())
            if getattr(module, "_omlx_ane_gdn_state", None) is not None
        ),
        None,
    )
    if gdn is None:
        return
    qkv, z, _, _ = _gdn_linears(gdn)
    z_outputs = int(z.weight.shape[0])
    qkv_outputs = int(qkv.weight.shape[0])
    total_outputs = z_outputs + qkv_outputs
    alignment = 128 if dual_ane else 64
    requested_outputs = (
        int(total_outputs * requested_fraction) // alignment
    ) * alignment
    if requested_outputs <= z_outputs:
        return
    logger.info(
        "Capped ANE GDN output rows from requested %.3f to %.3f: ANE handles "
        "only token-local z while recurrent qkv stays off the approximate "
        "ANE INT8 path",
        requested_fraction,
        z_outputs / total_outputs,
    )


def _warn_gdn_below_floor(
    model: Any, requested: bool, gdn_count: int, gdn_fraction: float, dual_ane: bool
) -> None:
    """Name the floor when a too-small fraction compiled no GDN procedure.

    Without this the only symptom of a below-floor fraction is gdn_layers=0
    in the status payload, which reads the same as a compile failure.
    """
    if not requested or gdn_count:
        return
    gdn = next(
        (
            module
            for module in (model.modules() if hasattr(model, "modules") else ())
            if _eligible_gdn(module)
        ),
        None,
    )
    if gdn is None:
        return
    floor = _min_viable_gdn_fraction(gdn, 128 if dual_ane else 64)
    if floor is None or gdn_fraction >= floor:
        return
    logger.warning(
        "ANE GDN prefill fraction %.6f is below this model's %.6f floor, so "
        "no GDN procedure could be compiled and GDN prefill stays on GPU",
        gdn_fraction,
        floor,
    )


def _prepare_gdn_for_bank(
    gdn: Any, config: _AneGDNConfig
) -> tuple[_CombinedGDNState, mx.array, mx.array | None] | None:
    if not _eligible_gdn(gdn):
        return None
    qkv, z, b, a = _gdn_linears(gdn)
    logical = (z, qkv)
    z_outputs = int(z.weight.shape[0])
    qkv_outputs = int(qkv.weight.shape[0])
    total_outputs = z_outputs + qkv_outputs
    qkv_spec = _affine_spec(qkv, qkv.scales.dtype)
    z_spec = _affine_spec(z, qkv.scales.dtype)
    if qkv_spec is None or z_spec is None:
        return None
    qkv_bits, qkv_group_size = qkv_spec
    dual_ane = bool(config.dual_ane)
    alignment = 128 if dual_ane else 64
    ane_outputs = _recurrent_safe_gdn_ane_outputs(
        z_outputs,
        qkv_outputs,
        config.fraction,
        alignment,
    )
    from omlx.custom_kernels.quant_matmul import ane as fast

    cpu_enabled = bool(
        config.cpu_fraction > 0
        and qkv.scales.dtype == mx.float16
        and fast.has_symbol(_cpu_gdn_kernel_symbol(dual=dual_ane))
    )
    cpu_outputs = (
        (int(total_outputs * config.cpu_fraction) // 64) * 64
        if cpu_enabled
        else 0
    )
    gpu_outputs = total_outputs - ane_outputs - cpu_outputs
    if ane_outputs != z_outputs or gpu_outputs <= 0 or gpu_outputs % 64:
        return None
    qkv_offset = ane_outputs - z_outputs
    packed_suffix = (
        None
        if cpu_outputs
        else _pack_affine_gdn_suffix(qkv, b, a, qkv_offset, qkv_spec)
    )
    b_outputs = a_outputs = 0
    if packed_suffix is None:
        if gpu_outputs <= 0 or gpu_outputs % 64:
            return None
        gpu_offset = qkv_offset + cpu_outputs
        weight = mx.contiguous(qkv.weight[gpu_offset:])
        scales = mx.contiguous(qkv.scales[gpu_offset:])
        biases = mx.contiguous(qkv.biases[gpu_offset:])
    else:
        weight, scales, biases, b_outputs, a_outputs = packed_suffix

    def dense_logical_slice(start: int, end: int) -> mx.array:
        parts: list[mx.array] = []
        offset = 0
        for linear in logical:
            outputs = int(linear.weight.shape[0])
            lo = max(start - offset, 0)
            hi = min(end - offset, outputs)
            if lo < hi:
                spec = _affine_spec(linear, qkv.scales.dtype)
                if spec is None:
                    raise RuntimeError("Unsupported mixed GDN quantization")
                bits, group_size = spec
                parts.append(
                    mx.dequantize(
                        linear.weight[lo:hi],
                        linear.scales[lo:hi],
                        linear.biases[lo:hi],
                        group_size=group_size,
                        bits=bits,
                    ).astype(mx.float32)
                )
            offset += outputs
        return mx.contiguous(mx.concatenate(parts, axis=0))

    if dual_ane:
        split = ane_outputs // 2
        dense0 = dense_logical_slice(0, split)
        dense1 = dense_logical_slice(split, ane_outputs)
    else:
        dense0 = dense_logical_slice(0, ane_outputs)
        dense1 = None
    cpu_weight = None
    if cpu_outputs:
        cpu_weight = mx.contiguous(
            mx.dequantize(
                qkv.weight[qkv_offset : qkv_offset + cpu_outputs],
                qkv.scales[qkv_offset : qkv_offset + cpu_outputs],
                qkv.biases[qkv_offset : qkv_offset + cpu_outputs],
                group_size=qkv_group_size,
                bits=qkv_bits,
            ).astype(mx.float16)
        )
    values = [dense0, weight, scales, biases]
    if dense1 is not None:
        values.append(dense1)
    if cpu_weight is not None:
        values.append(cpu_weight)
    mx.eval(*values)
    return (
        _CombinedGDNState(
            model=None,
            weight=weight,
            scales=scales,
            biases=biases,
            qkv_outputs=qkv_outputs,
            z_outputs=z_outputs,
            bits=qkv_bits,
            group_size=qkv_group_size,
            model1=None,
            b_outputs=b_outputs,
            a_outputs=a_outputs,
            cpu_weight=cpu_weight,
            cpu_outputs=cpu_outputs,
        ),
        dense0,
        dense1,
    )


def _prepare_gdn_runtime_state(
    gdn: Any,
    config: _AneGDNConfig,
    model: Any,
    model1: Any,
) -> _CombinedGDNState | None:
    """Move the CPU/GPU QKV boundary without recompiling the ANE prefix."""
    from omlx.custom_kernels.quant_matmul import ane as fast

    if not _eligible_gdn(gdn):
        return None
    qkv, z, _, _ = _gdn_linears(gdn)
    qkv_spec = _affine_spec(qkv, qkv.scales.dtype)
    if qkv_spec is None:
        return None
    bits, group_size = qkv_spec
    z_outputs = int(z.weight.shape[0])
    qkv_outputs = int(qkv.weight.shape[0])
    total_outputs = z_outputs + qkv_outputs
    alignment = 128 if config.dual_ane else 64
    ane_outputs = _recurrent_safe_gdn_ane_outputs(
        z_outputs,
        qkv_outputs,
        config.fraction,
        alignment,
    )
    cpu_enabled = bool(
        config.cpu_fraction > 0
        and qkv.scales.dtype == mx.float16
        and fast.has_symbol(
            _cpu_gdn_kernel_symbol(dual=bool(config.dual_ane))
        )
    )
    cpu_outputs = (
        (int(total_outputs * config.cpu_fraction) // 64) * 64
        if cpu_enabled
        else 0
    )
    gpu_outputs = total_outputs - ane_outputs - cpu_outputs
    if ane_outputs != z_outputs or gpu_outputs <= 0 or gpu_outputs % 64:
        return None
    qkv_offset = ane_outputs - z_outputs
    gpu_offset = qkv_offset + cpu_outputs
    cpu_weight = None
    if cpu_outputs:
        cpu_weight = mx.contiguous(
            mx.dequantize(
                qkv.weight[qkv_offset:gpu_offset],
                qkv.scales[qkv_offset:gpu_offset],
                qkv.biases[qkv_offset:gpu_offset],
                group_size=group_size,
                bits=bits,
            ).astype(mx.float16)
        )
    weight = mx.contiguous(qkv.weight[gpu_offset:])
    scales = mx.contiguous(qkv.scales[gpu_offset:])
    biases = mx.contiguous(qkv.biases[gpu_offset:])
    values = [weight, scales, biases]
    if cpu_weight is not None:
        values.append(cpu_weight)
    mx.eval(*values)
    return _CombinedGDNState(
        model=model,
        weight=weight,
        scales=scales,
        biases=biases,
        qkv_outputs=qkv_outputs,
        z_outputs=z_outputs,
        bits=bits,
        group_size=group_size,
        model1=model1,
        cpu_weight=cpu_weight,
        cpu_outputs=cpu_outputs,
    )


def _raise_if_latched(*models: Any) -> None:
    """Detect a wedged ANE program at graph-construction time.

    A failed or timed-out evaluation latches the program in native code
    (has_error); every later begin() would throw at evaluation time, where
    the per-module fallback cannot catch it. Raising here instead keeps the
    failure inside the module's existing try/except latch.
    """
    for model in models:
        has_error = getattr(model, "has_error", None)
        if has_error is not None and has_error():
            raise RuntimeError(
                "ANE program latched after a failed or timed-out evaluation"
            )


def _gdn_backend_exact(
    gdn: Any, x: mx.array, target_verify: bool = False
) -> tuple[mx.array, mx.array, mx.array, mx.array] | None:
    pre = gdn.__dict__.pop("_omlx_ane_preprojected", None)
    if pre is not None and not target_verify:
        mixed_qkv, z = pre
        b, a = gdn._project_gates(x)
        return mixed_qkv, z, b, a
    config = getattr(gdn, "_omlx_ane_gdn_config", None)
    if config is None or target_verify or not _eligible_input(x, config):
        return None
    if getattr(gdn, "_omlx_ane_gdn_failed", False):
        return None
    state = getattr(gdn, "_omlx_ane_gdn_state", None)
    if state is None:
        try:
            state = _compile_gdn(gdn, config)
            gdn._omlx_ane_gdn_state = state
        except Exception:
            gdn._omlx_ane_gdn_failed = True
            logger.warning(
                "Disabling ANE GDN prefill after a runtime failure", exc_info=True
            )
            return None
    if state is None or state.scales.dtype != x.dtype:
        return None
    try:
        from omlx.custom_kernels.quant_matmul import ane as fast
        from omlx.patches.qwen35_q4_mlp import _post_ane_qmm_or_linear

        _raise_if_latched(state.model, state.model1)
        if state.cpu_weight is not None:
            if state.model1 is not None:
                combined = fast.ane_dual_cpu_fp16_affine_qmm_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.model1,
                    state.bits,
                    config.variant,
                    state.group_size,
                    1,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                )
            else:
                combined = fast.ane_cpu_fp16_affine_qmm_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.bits,
                    config.variant,
                    state.group_size,
                    1,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                )
        elif state.model1 is not None:
            combined = fast.ane_dual_affine_qmm_t(
                x,
                state.weight,
                state.scales,
                state.biases,
                state.model,
                state.model1,
                state.bits,
                config.variant,
                state.group_size,
            )
        else:
            combined = fast.ane_affine_qmm_t(
                x,
                state.weight,
                state.scales,
                state.biases,
                state.model,
                state.bits,
                config.variant,
                state.group_size,
            )
        z = combined[..., : state.z_outputs]
        mixed_qkv = combined[..., state.z_outputs : state.z_outputs + state.qkv_outputs]
        if state.b_outputs:
            suffix_start = state.z_outputs + state.qkv_outputs
            b = combined[..., suffix_start : suffix_start + state.b_outputs]
            a_start = suffix_start + state.b_outputs
            a = combined[..., a_start : a_start + state.a_outputs]
        else:
            _, _, b_proj, a_proj = _gdn_linears(gdn)
            b = _post_ane_qmm_or_linear(b_proj, x, config.variant)
            a = _post_ane_qmm_or_linear(a_proj, x, config.variant)
        return mixed_qkv, z, b, a
    except Exception:
        gdn._omlx_ane_gdn_failed = True
        if config.pipeline is not None:
            config.pipeline.active = False
        logger.warning(
            "Disabling ANE GDN prefill after a runtime failure", exc_info=True
        )
        return None


def _gdn_backend(
    gdn: Any, x: mx.array, target_verify: bool = False
) -> tuple[mx.array, mx.array, mx.array, mx.array] | None:
    """Route exact or internally tiled tokenwise GDN input projections.

    The recurrent GDN update remains outside this backend, so concatenating
    independently projected row blocks is algebraically identical to one wide
    projection. Inputs without a complete fixed-shape tile fall through to the
    original GPU operation.
    """
    pre = gdn.__dict__.pop("_omlx_ane_preprojected", None)
    if pre is not None and not target_verify:
        mixed_qkv, z = pre
        b, a = gdn._project_gates(x)
        return mixed_qkv, z, b, a
    config = getattr(gdn, "_omlx_ane_gdn_config", None)
    if config is None or target_verify:
        return None
    input_dim = int(x.shape[-1]) if x.ndim else 0
    rows = int(x.size // input_dim) if input_dim else 0
    if rows == config.sequence_length:
        return _gdn_backend_exact(gdn, x, target_verify)
    if rows < config.sequence_length:
        if _tail_padding_profitable(rows, config):
            padded = _gdn_backend_exact(
                gdn,
                _pad_fixed_shape_tail(x, config.sequence_length),
                target_verify,
            )
            if padded is not None:
                return tuple(value[..., :rows, :] for value in padded)
        # Decode and unprofitable short chunks exit before the tiling planner;
        # this wrapper runs on every GDN call of every layer of every decode.
        return None

    plan = _tiled_input_plan(
        x,
        config.sequence_length,
    )
    if plan is None:
        return None
    full_blocks, tail_rows = plan
    projected: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
    for block in range(full_blocks):
        start = block * config.sequence_length
        stop = start + config.sequence_length
        block_x = mx.contiguous(x[:, start:stop, :])
        output = _gdn_backend_exact(gdn, block_x, target_verify)
        if output is None:
            return None
        projected.append(output)

    if tail_rows:
        tail_x = x[:, full_blocks * config.sequence_length :, :]
        padded = None
        if _tail_padding_profitable(tail_rows, config):
            padded = _gdn_backend_exact(
                gdn,
                _pad_fixed_shape_tail(tail_x, config.sequence_length),
                target_verify,
            )
        if padded is not None:
            projected.append(
                tuple(value[..., :tail_rows, :] for value in padded)
            )
        else:
            projected.append(
                tuple(
                    _tail_qmm_or_linear(linear, tail_x, config.variant)
                    for linear in _gdn_linears(gdn)
                )
            )

    result = tuple(
        mx.concatenate([part[index] for part in projected], axis=-2)
        for index in range(4)
    )
    # The four tiled projections are sibling consumers of the same native
    # hybrid outputs. Schedule them together before the recurrent GDN graph
    # consumes individual branches; otherwise MLX can interleave their Metal
    # merge/lifetime boundaries after a prefix-cache restore (#3117). This is
    # asynchronous, so ANE/GPU overlap is preserved without a host fence.
    mx.async_eval(*result)
    return result


def _backend_exact(
    mlp: Any,
    x: mx.array,
    target_verify: bool = False,
) -> mx.array | None:
    config = getattr(mlp, "_omlx_ane_prefill_config", None)
    if config is None or target_verify or not _eligible_input(x, config):
        return None
    if getattr(mlp, "_omlx_ane_prefill_failed", False):
        return None

    fused_down_state = getattr(mlp, "_omlx_ane_fused_down_state", None)
    if fused_down_state is not None:
        try:
            from omlx.custom_kernels.quant_matmul import ane as fast

            _raise_if_latched(fused_down_state.model, fused_down_state.model1)
            if fused_down_state.cpu_gate_up_weight is not None:
                if fused_down_state.cpu_down_weight is None:
                    raise RuntimeError("Incomplete fused CPU MLP state")
                return fast.ane_dual_cpu_fp16_q4_swiglu_down_t(
                    x,
                    fused_down_state.cpu_gate_up_weight,
                    fused_down_state.cpu_down_weight,
                    fused_down_state.gate_up_weight,
                    fused_down_state.gate_up_scales,
                    fused_down_state.gate_up_biases,
                    fused_down_state.down_weight,
                    fused_down_state.down_scales,
                    fused_down_state.down_biases,
                    fused_down_state.model,
                    fused_down_state.model1,
                    config.variant,
                    128,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                )
            return fast.ane_dual_q4_swiglu_down_t(
                x,
                fused_down_state.gate_up_weight,
                fused_down_state.gate_up_scales,
                fused_down_state.gate_up_biases,
                fused_down_state.down_weight,
                fused_down_state.down_scales,
                fused_down_state.down_biases,
                fused_down_state.model,
                fused_down_state.model1,
                config.variant,
                128,
            )
        except Exception:
            mlp._omlx_ane_prefill_failed = True
            logger.warning(
                "Disabling fused ANE down prefill for one Qwen MLP after a "
                "runtime failure",
                exc_info=True,
            )
            return None

    state = getattr(mlp, "_omlx_ane_prefill_state", None)
    if state is None:
        try:
            state = _compile_pair(mlp, config)
            mlp._omlx_ane_prefill_state = state
        except Exception:
            mlp._omlx_ane_prefill_failed = True
            logger.warning(
                "Disabling ANE prefill for one Qwen MLP after a runtime failure",
                exc_info=True,
            )
            return None
    if state is None:
        return None
    state_dtype = (
        state.dtype
        if state.dtype is not None
        else getattr(state.scales, "dtype", None)
    )
    if state.gpu_outputs == 0:
        if (
            state.model is None
            or state.model1 is None
            or state_dtype != x.dtype
            or int(x.shape[-1]) != int(state.model.input_dim)
        ):
            return None
    elif state_dtype != x.dtype or int(state.weight.shape[1]) * 32 != int(
        x.shape[-1]
    ) * state.bits:
        return None

    try:
        from omlx.custom_kernels.quant_matmul import ane as fast

        _raise_if_latched(state.model, state.model1, state.down_ane)
        if state.gpu_outputs == 0 and state.model1 is not None:
            activation = fast.ane_dual_only_t(
                x,
                state.model,
                state.model1,
                fuse_swiglu=True,
                profile_category=0,
            )
            return _post_ane_down(
                mlp.down_proj,
                activation,
                state.down_ane,
                config,
                state.down_cpu,
            )
        if state.cpu_weight is not None:
            if state.model1 is not None and state.bits == 4:
                activation = fast.ane_dual_cpu_fp16_q4_swiglu_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.model1,
                    config.variant,
                    state.group_size,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                    **_split_suffix_kwargs(state),
                )
            elif state.model1 is not None:
                activation = fast.ane_dual_cpu_fp16_swiglu_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.model1,
                    state.bits,
                    config.variant,
                    state.group_size,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                    **_split_suffix_kwargs(state),
                )
            elif state.bits == 4:
                activation = fast.ane_cpu_fp16_q4_swiglu_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    config.variant,
                    state.group_size,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                    **_split_suffix_kwargs(state),
                )
            else:
                activation = fast.ane_cpu_fp16_swiglu_t(
                    x,
                    state.cpu_weight,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.bits,
                    config.variant,
                    state.group_size,
                    config.cpu_threads,
                    config.cpu_shared_resource,
                    **_split_suffix_kwargs(state),
                )
            return _post_ane_down(
                mlp.down_proj,
                activation,
                state.down_ane,
                config,
                state.down_cpu,
            )

        if state.model1 is not None:
            if state.bits == 4:
                activation = fast.ane_dual_q4_swiglu_t(
                    x,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.model1,
                    config.variant,
                    state.group_size,
                    **_split_suffix_kwargs(state),
                )
            else:
                if not fast.has_symbol(_fused_swiglu_symbol(state.bits, dual=True)):
                    return None
                activation = fast.ane_dual_affine_swiglu_t(
                    x,
                    state.weight,
                    state.scales,
                    state.biases,
                    state.model,
                    state.model1,
                    state.bits,
                    config.variant,
                    state.group_size,
                    **_split_suffix_kwargs(state),
                )
            return _post_ane_down(
                mlp.down_proj,
                activation,
                state.down_ane,
                config,
                state.down_cpu,
            )

        if state.bits != 4:
            if not fast.has_symbol(_fused_swiglu_symbol(state.bits, dual=False)):
                return None
            activation = fast.ane_affine_swiglu_t(
                x,
                state.weight,
                state.scales,
                state.biases,
                state.model,
                state.bits,
                config.variant,
                state.group_size,
                **_split_suffix_kwargs(state),
            )
            return _post_ane_down(
                mlp.down_proj,
                activation,
                state.down_ane,
                config,
                state.down_cpu,
            )

        if fast.has_symbol("ane_q4_swiglu_t"):
            activation = fast.ane_q4_swiglu_t(
                x,
                state.weight,
                state.scales,
                state.biases,
                state.model,
                config.variant,
                state.group_size,
                **_split_suffix_kwargs(state),
            )
            return _post_ane_down(
                mlp.down_proj,
                activation,
                state.down_ane,
                config,
                state.down_cpu,
            )

        combined = fast.ane_q4_affine_qmm_t(
            x,
            state.weight,
            state.scales,
            state.biases,
            state.model,
            config.variant,
            state.group_size,
        )
        ane_end = 2 * state.ane_outputs
        gpu_gate_end = ane_end + state.gpu_outputs

        gate = mx.concatenate(
            (
                combined[..., : state.ane_outputs],
                combined[..., ane_end:gpu_gate_end],
            ),
            axis=-1,
        )
        up = mx.concatenate(
            (
                combined[..., state.ane_outputs : ane_end],
                combined[..., gpu_gate_end:],
            ),
            axis=-1,
        )

        return _post_ane_down(
            mlp.down_proj,
            swiglu(gate, up),
            state.down_ane,
            config,
            state.down_cpu,
        )
    except Exception:
        mlp._omlx_ane_prefill_failed = True
        if config.pipeline is not None:
            config.pipeline.active = False
        logger.warning(
            "Disabling ANE prefill for one Qwen MLP after a runtime failure",
            exc_info=True,
        )
        return None


def _backend(
    mlp: Any,
    x: mx.array,
    target_verify: bool = False,
) -> mx.array | None:
    """Route exact or internally tiled MLP rows without shrinking attention.

    Full fixed-shape blocks use the existing ANE/GPU/CPU implementation.  A
    residual tail stays on the ordinary quantized linears. Inputs without a
    complete fixed-shape tile fall through to the original wide GPU operation.
    """
    config = getattr(mlp, "_omlx_ane_prefill_config", None)
    if config is None or target_verify:
        return None
    input_dim = int(x.shape[-1]) if x.ndim else 0
    rows = int(x.size // input_dim) if input_dim else 0
    if rows == config.sequence_length:
        return _backend_exact(mlp, x, target_verify)
    if rows < config.sequence_length:
        if _tail_padding_profitable(rows, config):
            padded = _backend_exact(
                mlp,
                _pad_fixed_shape_tail(x, config.sequence_length),
                target_verify,
            )
            if padded is not None:
                return padded[..., :rows, :]
        # Decode and unprofitable short chunks exit before the tiling planner;
        # this wrapper runs on every MLP call of every layer of every decode.
        return None

    plan = _tiled_input_plan(
        x,
        config.sequence_length,
    )
    if plan is None:
        return None
    full_blocks, tail_rows = plan
    outputs: list[mx.array] = []
    for block in range(full_blocks):
        start = block * config.sequence_length
        stop = start + config.sequence_length
        block_x = mx.contiguous(x[:, start:stop, :])
        output = _backend_exact(mlp, block_x, target_verify)
        if output is None:
            return None
        outputs.append(output)

    if tail_rows:
        tail_x = x[:, full_blocks * config.sequence_length :, :]
        padded = None
        if _tail_padding_profitable(tail_rows, config):
            padded = _backend_exact(
                mlp,
                _pad_fixed_shape_tail(tail_x, config.sequence_length),
                target_verify,
            )
        if padded is not None:
            outputs.append(padded[..., :tail_rows, :])
        else:
            gate = _tail_qmm_or_linear(mlp.gate_proj, tail_x, config.variant)
            up = _tail_qmm_or_linear(mlp.up_proj, tail_x, config.variant)
            outputs.append(
                _tail_qmm_or_linear(
                    mlp.down_proj, swiglu(gate, up), config.variant
                )
            )
    return mx.concatenate(outputs, axis=-2)


def _wrap_class(cls: type) -> None:
    if cls in _PATCHED_CLASSES:
        return
    original: Callable[..., mx.array] = cls.__call__

    def patched(self, x, *args, **kwargs):
        output = _backend(self, x, _target_verify(args, kwargs))
        if output is not None:
            return output
        return original(self, x, *args, **kwargs)

    cls.__call__ = patched
    cls._omlx_ane_prefill_original_call = original
    _PATCHED_CLASSES.add(cls)


def _eligible_attn_q_gate(attn: Any) -> bool:
    """True if ``attn`` has an interleaved affine Q+gate ``q_proj`` suitable for dual ANE."""
    q_proj = getattr(attn, "q_proj", None)
    nh = int(getattr(attn, "num_attention_heads", 0) or 0)
    hd = int(getattr(attn, "head_dim", 0) or 0)
    if q_proj is None or nh <= 0 or hd <= 0:
        return False
    dtype = getattr(getattr(q_proj, "scales", None), "dtype", None)
    spec = _affine_spec(q_proj, dtype, allowed_bits=(4, 5, 6, 8))
    if spec is None:
        return False
    gate_outputs = nh * hd
    return bool(
        int(q_proj.weight.shape[0]) == 2 * gate_outputs
        and gate_outputs % 128 == 0
    )


def _prepare_attn_q_gate_for_bank(
    attn: Any,
    config: _AnePrefillConfig,
) -> tuple[_CombinedAttnQGateState, mx.array, mx.array] | None:
    """Split ``attn.q_proj`` into GPU query rows and dual-ANE gate rows.

    Leaves ``attn.q_proj`` untouched so decode, verify, and fallback paths
    continue using the original projection unchanged.
    """
    if not config.dual_ane or not config.attn_q_gate or not _eligible_attn_q_gate(attn):
        return None
    q_proj = attn.q_proj
    nh = int(attn.num_attention_heads)
    hd = int(attn.head_dim)
    gate_outputs = nh * hd
    half_gate = gate_outputs // 2
    bits = int(q_proj.bits)
    group_size = int(q_proj.group_size)
    dtype = q_proj.scales.dtype

    q_weight = mx.contiguous(
        q_proj.weight.reshape(nh, 2, hd, -1)[:, 0, :, :].reshape(gate_outputs, -1)
    )
    q_scales = mx.contiguous(
        q_proj.scales.reshape(nh, 2, hd, -1)[:, 0, :, :].reshape(gate_outputs, -1)
    )
    q_biases = mx.contiguous(
        q_proj.biases.reshape(nh, 2, hd, -1)[:, 0, :, :].reshape(gate_outputs, -1)
    )
    gate_dense = mx.dequantize(
        mx.contiguous(
            q_proj.weight.reshape(nh, 2, hd, -1)[:, 1, :, :].reshape(gate_outputs, -1)
        ),
        mx.contiguous(
            q_proj.scales.reshape(nh, 2, hd, -1)[:, 1, :, :].reshape(gate_outputs, -1)
        ),
        mx.contiguous(
            q_proj.biases.reshape(nh, 2, hd, -1)[:, 1, :, :].reshape(gate_outputs, -1)
        ),
        group_size=group_size,
        bits=bits,
    ).astype(mx.float32)
    dense0 = mx.contiguous(gate_dense[:half_gate])
    dense1 = mx.contiguous(gate_dense[half_gate:])
    mx.eval(q_weight, q_scales, q_biases, dense0, dense1)
    return (
        _CombinedAttnQGateState(
            model=None,
            model1=None,
            q_weight=q_weight,
            q_scales=q_scales,
            q_biases=q_biases,
            bits=bits,
            group_size=group_size,
            gate_outputs=gate_outputs,
            dtype=dtype,
        ),
        dense0,
        dense1,
    )


def _clear_causal_pipeline(model, text_models):
    pipeline = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    if pipeline is not None:
        pipeline.active = False
    model._omlx_ane_causal_pipeline_config = None
    for text_model in text_models:
        text_model._omlx_ane_causal_pipeline_config = None


def _find_qwen35_text_models(model: Any) -> list[Any]:
    """Return dense Qwen3.5/3.6/3.8 text model backbones inside ``model``."""
    found: list[Any] = []
    seen: set[int] = set()
    for module in model.modules() if hasattr(model, "modules") else ():
        if id(module) in seen:
            continue
        layers = getattr(module, "layers", None)
        if (
            isinstance(layers, list)
            and len(layers) >= 2
            and hasattr(module, "norm")
            and hasattr(module, "embed_tokens")
            and all(hasattr(layer, "is_linear") for layer in layers)
        ):
            seen.add(id(module))
            found.append(module)
    return found


def _find_qwen4_text_models(model: Any) -> list[Any]:
    """Return Qwen4ExpModel text backbones inside ``model``."""
    found: list[Any] = []
    seen: set[int] = set()
    for module in model.modules() if hasattr(model, "modules") else ():
        if id(module) in seen:
            continue
        layers = getattr(module, "layers", None)
        if (
            isinstance(layers, list)
            and len(layers) >= 2
            and hasattr(module, "hyper_connection_mixer")
            and hasattr(module, "embed_tokens")
            and all(hasattr(layer, "is_linear") for layer in layers)
        ):
            seen.add(id(module))
            found.append(module)
    return found


def _dequantize_qwen4_linear(linear: Any) -> tuple[mx.array, mx.Dtype] | None:
    """Return contiguous float32 ``(out_dim, in_dim)`` weights and compute dtype."""
    if linear is None or "bias" in linear:
        return None
    if isinstance(linear, nn.QuantizedLinear):
        dtype = getattr(getattr(linear, "scales", None), "dtype", None)
        bits = getattr(linear, "bits", None)
        group_size = getattr(linear, "group_size", None)
        if (
            dtype not in (mx.float16, mx.bfloat16)
            or bits not in (2, 3, 4, 5, 6, 8)
            or group_size not in (32, 64, 128)
            or not _eligible_affine_linear(
                linear, dtype, bits=int(bits), group_size=int(group_size)
            )
        ):
            return None
        w = mx.dequantize(
            linear.weight,
            linear.scales,
            linear.biases,
            group_size=int(group_size),
            bits=int(bits),
            dtype=mx.float32,
        )
        return mx.contiguous(w), dtype
    weight = getattr(linear, "weight", None)
    if (
        isinstance(linear, nn.Linear)
        and isinstance(weight, mx.array)
        and weight.ndim == 2
        and weight.dtype in (mx.float16, mx.bfloat16)
    ):
        return mx.contiguous(weight.astype(mx.float32)), weight.dtype
    return None


def _qwen4_layer_projections(layer: Any) -> tuple[Any, tuple[Any, ...]] | None:
    """Return ``(attn_module, linears)`` for a Qwen4 decoder layer."""
    if getattr(layer, "is_linear", False):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            return None
        qkv = getattr(gdn, "in_proj_qkv", None)
        z = getattr(gdn, "in_proj_z", None)
        if qkv is None or z is None:
            return None
        return gdn, (qkv, z)
    attn = getattr(layer, "self_attn", None)
    indexer = getattr(attn, "indexer", None)
    if attn is None or indexer is None:
        return None
    linears = (
        getattr(attn, "q_proj", None),
        getattr(attn, "k_proj", None),
        getattr(attn, "v_proj", None),
        getattr(indexer, "index_qk_proj", None),
    )
    if any(lin is None for lin in linears):
        return None
    return attn, linears


def _enable_qwen4_causal_pipeline(
    model: Any,
    text_models: list[Any],
    config: _AnePrefillConfig,
    pipeline: _AneCausalPipelineConfig,
) -> int:
    """Compile dual-ANE attention-input banks for Qwen4 causal 2-chunk prefill."""
    from omlx.custom_kernels.quant_matmul import ane as fast

    seq_len = config.sequence_length
    entries: list[tuple[Any, bool, tuple[int, ...], mx.Dtype]] = []
    source_bytes: list[int] = []
    builder0 = (
        fast.ane_linear_bank_builder(seq_len)
        if fast.ane_bank_compiler_available()
        and hasattr(fast, "ane_linear_bank_builder")
        else None
    )
    builder1 = fast.ane_linear_bank_builder(seq_len) if builder0 is not None else None
    weights0: list[mx.array] = []
    weights1: list[mx.array] = []

    for text_model in text_models:
        for layer in getattr(text_model, "layers", ()):
            spec = _qwen4_layer_projections(layer)
            if spec is None:
                continue
            attn_mod, linears = spec
            parts: list[mx.array] = []
            dtype: mx.Dtype | None = None
            ok = True
            for lin in linears:
                deq = _dequantize_qwen4_linear(lin)
                if deq is None:
                    ok = False
                    break
                w, dt = deq
                if dtype is None:
                    dtype = dt
                elif dt != dtype:
                    ok = False
                    break
                parts.append(w)
            if not ok or dtype is None:
                continue
            dims = [int(p.shape[0]) for p in parts]
            total_out = sum(dims)
            if total_out < 128:
                continue
            half = ((total_out // 2) // 64) * 64
            if half <= 0 or total_out - half <= 0:
                continue
            combined = mx.concatenate(parts, axis=0)
            d0 = mx.contiguous(combined[:half])
            d1 = mx.contiguous(combined[half:])
            mx.eval(d0, d1)
            source_bytes.append(int(d0.nbytes + d1.nbytes))
            if builder0 is not None and builder1 is not None:
                builder0.add(d0)
                builder1.add(d1)
            else:
                weights0.append(d0)
                weights1.append(d1)
            split_points: list[int] = []
            acc = 0
            for dim in dims[:-1]:
                acc += dim
                split_points.append(acc)
            entries.append(
                (attn_mod, bool(getattr(layer, "is_linear", False)), tuple(split_points), dtype)
            )

    if not entries or len(entries) > 256:
        return 0

    if builder0 is not None and builder1 is not None:
        banked = _bank_split_ladder(
            source_bytes,
            lambda start, stop: (
                builder0.compile(1, start, stop),
                builder1.compile(2, start, stop),
            ),
        )
    else:
        mx.eval(*weights0, *weights1)
        banked = _compile_dual_banks(weights0, weights1, seq_len)
    weights0 = []
    weights1 = []
    builder0 = builder1 = None
    if banked is None:
        return 0

    models0, models1, resident_programs = banked
    for m0, m1 in zip(models0, models1, strict=True):
        _pair_dual_models(m0, m1)
    _warm_ane_models([*models0, *models1])

    gdn_count = 0
    qsa_count = 0
    for (attn_mod, is_linear, split_points, dtype), m0, m1 in zip(
        entries, models0, models1, strict=True
    ):
        attn_mod._omlx_ane_qwen4_state = _Qwen4AneProjState(
            model=m0,
            model1=m1,
            split_points=split_points,
            dtype=dtype,
        )
        attn_mod._omlx_ane_qwen4_failed = False
        if is_linear:
            gdn_count += 1
        else:
            qsa_count += 1

    total = gdn_count + qsa_count
    model._omlx_ane_mlp_prefill_count = 0
    model._omlx_ane_gdn_prefill_count = gdn_count
    model._omlx_ane_qgate_prefill_count = qsa_count
    model._omlx_ane_dual_prefill_count = total
    model._omlx_ane_resident_program_count = resident_programs
    model._omlx_ane_procedure_count = total
    model._omlx_ane_causal_pipeline_config = pipeline
    for text_model in text_models:
        text_model._omlx_ane_causal_pipeline_config = pipeline
        text_model._omlx_ane_tail_padding_min_tokens = config.tail_padding_min_tokens
    logger.info(
        "Eagerly compiled %d Qwen4 GDN and %d QSA causal-pipeline procedures into %d "
        "instance-pinned ANE programs (sequence_length=%d)",
        gdn_count,
        qsa_count,
        resident_programs,
        seq_len,
    )
    return total


def _qwen4_causal_layers_ready(
    layers: list[Any], dtype: mx.Dtype, sequence_length: int
) -> bool:
    """Return True if at least one Qwen4 layer has a healthy ANE state for ``dtype``."""
    found = 0
    for layer in layers:
        attn_mod = (
            getattr(layer, "linear_attn", None)
            if getattr(layer, "is_linear", False)
            else getattr(layer, "self_attn", None)
        )
        if attn_mod is None or getattr(attn_mod, "_omlx_ane_qwen4_failed", False):
            continue
        state: _Qwen4AneProjState | None = getattr(
            attn_mod, "_omlx_ane_qwen4_state", None
        )
        if state is None:
            continue
        if (
            state.model is None
            or state.model1 is None
            or int(state.model.sequence_length) != sequence_length
            or state.dtype != dtype
        ):
            return False
        _raise_if_latched(state.model, state.model1)
        found += 1
    return found > 0


def _qwen4_pad_chunk(x: mx.array, seq_len: int) -> mx.array:
    cur = int(x.shape[1])
    if cur == seq_len:
        return mx.contiguous(x)
    pad = mx.zeros((x.shape[0], seq_len - cur, x.shape[2]), dtype=x.dtype)
    return mx.contiguous(mx.concatenate([x, pad], axis=1))


def run_qwen4_causal_pair(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array | None,
    layer_caches: list[Any],
    config: _AneCausalPipelineConfig,
    *,
    position_ids: mx.array | None = None,
    capture: set[int] | None = None,
    draft_capture: str | None = None,
) -> tuple[mx.array, mx.array, dict[int, mx.array]]:
    """Run one ``seq_len + rem_len`` causal 2-chunk pair on main's Qwen4 layers.

    Overlaps dual-ANE attention-input projections of chunk ``t`` behind GPU
    execution of the alternate chunk while calling ``layer["linear_attn"]``,
    ``layer["self_attn"]``, and ``_prefill_moe(layer["mlp"], ...)`` directly.
    """
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from omlx.custom_kernels.quant_matmul import ane as fast

    seq_len = config.sequence_length
    total_len = int(hidden_states.shape[1])
    rem_len = total_len - seq_len
    inp0 = inputs[:, :seq_len] if inputs is not None else None
    inp1 = inputs[:, seq_len:] if inputs is not None else None
    pos0 = _slice_position_ids(position_ids, 0, seq_len)
    pos1 = _slice_position_ids(position_ids, seq_len, total_len)
    h0 = mx.contiguous(hidden_states[:, :seq_len])
    h1 = mx.contiguous(hidden_states[:, seq_len:])
    layers = model_inner.layers
    n_layers = len(layers)
    cap = capture or set()
    captured: dict[int, mx.array] = {}
    hc_write_fn = q4_lang._hc_write
    prefill_moe_fn = q4_lang._prefill_moe
    create_fa_mask = q4_lang._create_qwen3_5_attention_mask

    def _state_for(layer: Any) -> tuple[Any, _Qwen4AneProjState | None]:
        attn_mod = layer["linear_attn"] if layer.is_linear else layer["self_attn"]
        if getattr(attn_mod, "_omlx_ane_qwen4_failed", False):
            return attn_mod, None
        return attn_mod, getattr(attn_mod, "_omlx_ane_qwen4_state", None)

    def _run_body(
        layer: Any,
        attn_mod: Any,
        m_in: mx.array,
        hi: mx.array,
        iw: mx.array,
        lcache: Any,
        pos: mx.array | None,
        proj: mx.array | None,
        state: _Qwen4AneProjState | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        if proj is not None and state is not None:
            object.__setattr__(
                attn_mod,
                "_omlx_ane_preprojected",
                tuple(mx.split(proj, state.split_points, axis=-1)),
            )
        try:
            if layer.is_linear:
                branch = attn_mod(m_in, mask=None, cache=lcache)
            else:
                fa_mask = create_fa_mask(m_in, lcache)
                branch = attn_mod(
                    m_in,
                    mask=fa_mask,
                    cache=lcache,
                    position_ids=pos,
                    target_verify=False,
                )
        finally:
            attn_mod.__dict__.pop("_omlx_ane_preprojected", None)
        mm, hi_out, iw_out = layer["mlp_hyper_connection"](
            hi, target_verify=False, write=(branch, iw)
        )
        mlp_out = prefill_moe_fn(layer["mlp"], mm)
        return hi_out, (mlp_out, iw_out)

    w0: Any = None
    w1: Any = None

    m0, hi0, iw0 = layers[0]._pre_attn(h0, inp0, None, layer_caches[0], False, w0)
    _, st0 = _state_for(layers[0])
    tok0 = None
    if st0 is not None:
        tok0 = fast.ane_dual_launch(
            mx.contiguous(m0), st0.model, st0.model1, slot=0, profile_category=1
        )
        mx.async_eval(tok0)

    for i in range(n_layers):
        layer = layers[i]
        lcache = layer_caches[i]
        attn_mod, st = _state_for(layer)
        sa0 = (2 * i) & 3
        sa1 = (2 * i + 1) & 3

        proj0 = None
        if st is not None and tok0 is not None:
            proj0 = fast.ane_dual_consume(
                tok0,
                st.model,
                st.model1,
                slot=sa0,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m0.dtype,
            )

        m1, hi1, iw1 = layer._pre_attn(h1, inp1, None, lcache, False, w1)
        if cap and draft_capture == "attention_input" and (i - 1) in cap:
            captured[i - 1] = mx.concatenate([m0, m1], axis=1)

        tok1 = None
        if st is not None:
            tok1 = fast.ane_dual_launch(
                _qwen4_pad_chunk(m1, seq_len),
                st.model,
                st.model1,
                slot=sa1,
                profile_category=1,
            )
            mx.async_eval(tok1)

        h0, w0 = _run_body(layer, attn_mod, m0, hi0, iw0, lcache, pos0, proj0, st)
        mx.async_eval(h0, *w0)

        proj1 = None
        if st is not None and tok1 is not None:
            proj1 = fast.ane_dual_consume(
                tok1,
                st.model,
                st.model1,
                slot=sa1,
                fuse_swiglu=False,
                profile_category=1,
                output_dtype=m1.dtype,
            )
            if rem_len < seq_len:
                proj1 = proj1[:, :rem_len, :]

        if i + 1 < n_layers:
            m0, hi0, iw0 = layers[i + 1]._pre_attn(
                h0, inp0, None, layer_caches[i + 1], False, w0
            )
            _, next_st = _state_for(layers[i + 1])
            if next_st is not None:
                tok0 = fast.ane_dual_launch(
                    mx.contiguous(m0),
                    next_st.model,
                    next_st.model1,
                    slot=(2 * (i + 1)) & 3,
                    profile_category=1,
                )
                mx.async_eval(tok0)
            else:
                tok0 = None

        h1, w1 = _run_body(layer, attn_mod, m1, hi1, iw1, lcache, pos1, proj1, st)
        mx.async_eval(h1, *w1)

        if cap and i in cap:
            if draft_capture == "stream_mean":
                c0 = hc_write_fn(h0, *w0)
                c1 = hc_write_fn(h1, *w1)
                c = mx.concatenate([c0, c1], axis=1)
                captured[i] = c.reshape(
                    *c.shape[:-1], model_inner.args.hc_count, -1
                ).mean(axis=-2)
            elif not draft_capture:
                mx0, h0 = model_inner.hyper_connection_mixer(
                    h0, target_verify=False, write=w0
                )
                mx1, h1 = model_inner.hyper_connection_mixer(
                    h1, target_verify=False, write=w1
                )
                w0 = w1 = None
                captured[i] = mx.concatenate([mx0, mx1], axis=1)

    if w0 is not None:
        mixed0, final_h0 = model_inner.hyper_connection_mixer(
            h0, target_verify=False, write=w0
        )
    else:
        mixed0 = model_inner.hyper_connection_mixer(h0, target_verify=False)
        final_h0 = h0
    if w1 is not None:
        mixed1, final_h1 = model_inner.hyper_connection_mixer(
            h1, target_verify=False, write=w1
        )
    else:
        mixed1 = model_inner.hyper_connection_mixer(h1, target_verify=False)
        final_h1 = h1

    config.pairs += 1
    return (
        mx.concatenate([mixed0, mixed1], axis=1),
        mx.concatenate([final_h0, final_h1], axis=1),
        captured,
    )


def run_qwen4_causal_pairs(
    model_inner: Any,
    hidden_states: mx.array,
    inputs: mx.array | None,
    layer_caches: list[Any],
    config: _AneCausalPipelineConfig,
    *,
    position_ids: mx.array | None = None,
    capture: set[int] | None = None,
    draft_capture: str | None = None,
) -> tuple[bool, int, list[mx.array], list[mx.array], dict[int, list[mx.array]]]:
    """Run all eligible causal 2-chunk pairs on ``model_inner`` and return ``(ran, offset, ...)``."""
    seq_len = int(config.sequence_length)
    tail_pad_min = int(
        getattr(model_inner, "_omlx_ane_tail_padding_min_tokens", 0) or 0
    )
    min_pair = (seq_len + tail_pad_min) if tail_pad_min > 0 else 2 * seq_len
    total_len = int(hidden_states.shape[1])
    if total_len < min_pair:
        return False, 0, [], [], {}
    try:
        ready = _qwen4_causal_layers_ready(
            model_inner.layers, hidden_states.dtype, seq_len
        )
    except Exception:
        config.active = False
        logger.warning(
            "Disabling Qwen4 causal ANE pipeline after detecting a latched procedure",
            exc_info=True,
        )
        return False, 0, [], [], {}
    if not ready:
        return False, 0, [], [], {}

    mixed_parts: list[mx.array] = []
    final_parts: list[mx.array] = []
    cap_tiles: dict[int, list[mx.array]] = {}
    offset = 0
    while total_len - offset >= min_pair:
        end = min(offset + 2 * seq_len, total_len)
        m_pair, h_pair, cap_map = run_qwen4_causal_pair(
            model_inner,
            hidden_states[:, offset:end],
            inputs[:, offset:end] if inputs is not None else None,
            layer_caches,
            config,
            position_ids=_slice_position_ids(position_ids, offset, end),
            capture=capture,
            draft_capture=draft_capture,
        )
        mixed_parts.append(m_pair)
        final_parts.append(h_pair)
        for layer_i, tensor in cap_map.items():
            cap_tiles.setdefault(layer_i, []).append(tensor)
        offset = end
    return True, offset, mixed_parts, final_parts, cap_tiles


def _raw_affine_qmm(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    bits: int,
    group_size: int,
    variant: int,
) -> mx.array:
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.qwen35_q4_mlp import (
        _Q8_MIN_TOKENS,
        _native_qmm_for_bits,
        _native_qmm_has_nax,
        _qmm_supports_group_size,
    )

    seq_len = int(x.shape[-2])
    input_dim = int(x.shape[-1])
    qmm = _native_qmm_for_bits(bits)
    if (
        qmm is not None
        and group_size in (64, 128)
        and _qmm_supports_group_size(group_size)
        and not (
            is_nax_available()
            and (group_size == 128 or not _native_qmm_has_nax())
        )
        and (bits != 8 or seq_len >= _Q8_MIN_TOKENS)
        and input_dim % 64 == 0
        and int(weight.shape[0]) % 64 == 0
    ):
        return qmm(x, weight, scales, biases, variant, group_size)
    return mx.quantized_matmul(
        x,
        weight,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
    )


def _mlp_gpu_suffix_for_consume(
    state: _CombinedMLPState, h_norm: mx.array, variant: int
) -> mx.array | None:
    if state.gpu_outputs <= 0:
        return None
    if state.up_suffix is None:
        return _raw_affine_qmm(
            h_norm,
            state.weight,
            state.scales,
            state.biases,
            state.bits,
            state.group_size,
            variant,
        )
    up_w, up_s, up_b = state.up_suffix
    g = _raw_affine_qmm(
        h_norm,
        state.weight,
        state.scales,
        state.biases,
        state.bits,
        state.group_size,
        variant,
    )
    u = _raw_affine_qmm(
        h_norm, up_w, up_s, up_b, state.bits, state.group_size, variant
    )
    return mx.contiguous(mx.concatenate([g, u], axis=-1))


def _causal_gdn_gpu_part1(
    gdn: Any, x_norm: mx.array, cache: Any, variant: int
) -> mx.array:
    from omlx.patches.qwen35_q4_mlp import _post_ane_qmm_or_linear

    B, S, _ = x_norm.shape
    qkv = _post_ane_qmm_or_linear(gdn.in_proj_qkv, x_norm, variant)
    b = _post_ane_qmm_or_linear(gdn.in_proj_b, x_norm, variant)
    a = _post_ane_qmm_or_linear(gdn.in_proj_a, x_norm, variant)

    if cache is not None and cache[0] is not None and cache[0].shape[0] == B:
        conv_state = cache[0]
    else:
        conv_state = mx.zeros(
            (B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=x_norm.dtype
        )
    is_vlm = gdn.__class__.__module__.startswith("mlx_vlm")
    if is_vlm:
        vlm_mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        mask = vlm_mod._create_qwen3_5_ssm_mask(x_norm, cache)
        update = vlm_mod.gated_delta_update
    else:
        mask = create_ssm_mask(x_norm, cache)
        update = gated_delta_update
    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = gdn.conv_kernel_size - 1
        if getattr(cache, "lengths", None) is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(gdn.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]

    state = cache[1] if cache is not None else None
    if state is not None and state.shape[0] != B:
        state = None
    if is_vlm:
        q, k = gdn._normalize_qk(q, k)
    else:
        q, k = normalize_qk(q, k, inv_scale=k.shape[-1] ** -0.5, eps=1e-6)

    out, state = update(
        q,
        k,
        v,
        a,
        b,
        gdn.A_log,
        gdn.dt_bias,
        state,
        mask,
        use_kernel=not getattr(gdn, "training", False),
    )
    if cache is not None:
        cache[1] = state
        if hasattr(cache, "advance"):
            cache.advance(S)
            if is_vlm:
                adv_lp = getattr(vlm_mod, "_qwen3_5_advance_left_padding_info", None)
                adv_len = getattr(vlm_mod, "_qwen3_5_advance_lengths_info", None)
                if adv_lp is not None:
                    adv_lp(cache, S)
                if adv_len is not None:
                    adv_len(cache, S)
    return out


def _causal_gdn_gpu_part2(
    gdn: Any,
    gdn_out: mx.array,
    z_flat: mx.array,
    x: mx.array,
    post_norm: Any,
    variant: int,
) -> tuple[mx.array, mx.array]:
    from omlx.patches.qwen35_q4_mlp import _post_ane_qmm_or_linear

    B, S, _ = x.shape
    z = z_flat.reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    out = gdn.norm(gdn_out, z)
    r = _post_ane_qmm_or_linear(gdn.out_proj, out.reshape(B, S, -1), variant)
    h = x + r
    return h, mx.contiguous(post_norm(h))


def _causal_attn_gpu_part1_no_gate(
    attn: Any,
    q_state: _CombinedAttnQGateState,
    x_norm: mx.array,
    cache: Any,
    variant: int,
    position_ids: mx.array | None = None,
    position_embeddings: tuple[mx.array, mx.array] | None = None,
) -> mx.array:
    from omlx.patches.qwen35_q4_mlp import _post_ane_qmm_or_linear

    B, L, _ = x_norm.shape
    queries = _raw_affine_qmm(
        x_norm,
        q_state.q_weight,
        q_state.q_scales,
        q_state.q_biases,
        q_state.bits,
        q_state.group_size,
        variant,
    ).reshape(B, L, attn.num_attention_heads, attn.head_dim)
    keys = _post_ane_qmm_or_linear(attn.k_proj, x_norm, variant)
    values = _post_ane_qmm_or_linear(attn.v_proj, x_norm, variant)

    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(
        keys.reshape(B, L, attn.num_key_value_heads, -1)
    ).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(
        0, 2, 1, 3
    )

    if hasattr(attn, "rotary_emb"):
        vlm_mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        if position_ids is None:
            cache_offset = cache.offset if cache is not None else 0
            if isinstance(cache_offset, mx.array):
                cache_offset = int(cache_offset.item())
            pos_ids = mx.arange(cache_offset, cache_offset + L)
            pos_ids = mx.tile(mx.expand_dims(pos_ids, axis=0), (3, 1, 1))
        else:
            pos_ids = position_ids
        if position_embeddings is None:
            queries, keys = attn.rotary_emb.apply_rotary(
                queries, keys, pos_ids, unsqueeze_dim=1
            )
        else:
            cos, sin = position_embeddings
            queries, keys = vlm_mod.apply_multimodal_rotary_pos_emb(
                queries, keys, cos, sin
            )
        fa_mask = vlm_mod._create_qwen3_5_attention_mask(x_norm, cache)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        output = vlm_mod.scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=attn.scale, mask=fa_mask
        )
    else:
        from mlx_lm.models.base import (
            create_attention_mask,
            scaled_dot_product_attention,
        )

        fa_mask = create_attention_mask(x_norm, cache)
        if cache is not None:
            queries = attn.rope(queries, offset=cache.offset)
            keys = attn.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = attn.rope(queries)
            keys = attn.rope(keys)
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=attn.scale, mask=fa_mask
        )
    return output.transpose(0, 2, 1, 3).reshape(B, L, -1)


def _causal_attn_gpu_part2_with_gate(
    attn: Any,
    sdpa_out: mx.array,
    gate_flat: mx.array,
    x: mx.array,
    post_norm: Any,
    variant: int,
) -> tuple[mx.array, mx.array]:
    from omlx.patches.qwen35_q4_mlp import _post_ane_qmm_or_linear

    r = _post_ane_qmm_or_linear(
        attn.o_proj, sdpa_out * mx.sigmoid(gate_flat), variant
    )
    h = x + r
    return h, mx.contiguous(post_norm(h))


def _causal_attn_full_gpu(
    attn: Any,
    x_norm: mx.array,
    x: mx.array,
    cache: Any,
    post_norm: Any,
    position_ids: mx.array | None = None,
    position_embeddings: tuple[mx.array, mx.array] | None = None,
) -> tuple[mx.array, mx.array]:
    if hasattr(attn, "rotary_emb"):
        vlm_mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        fa_mask = vlm_mod._create_qwen3_5_attention_mask(x_norm, cache)
        r = attn(
            x_norm,
            mask=fa_mask,
            cache=cache,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
    else:
        from mlx_lm.models.base import create_attention_mask

        fa_mask = create_attention_mask(x_norm, cache)
        r = attn(x_norm, mask=fa_mask, cache=cache)
    h = x + r
    return h, mx.contiguous(post_norm(h))


def _causal_mlp_down_and_norm(
    layer: Any,
    act: mx.array,
    h: mx.array,
    next_in_norm: Any | None,
    variant: int,
) -> tuple[mx.array, mx.array | None]:
    out = h + _post_ane_linear(layer.mlp.down_proj, act, variant)
    if next_in_norm is not None:
        return out, mx.contiguous(next_in_norm(out))
    return out, None


def _causal_pipeline_layers_ready(
    layers: list[Any], dtype: mx.Dtype | None, sequence_length: int
) -> bool:
    """Verify every layer in ``layers`` has healthy dual-ANE state for pipelining."""
    if len(layers) < 2 or not getattr(layers[0], "is_linear", False):
        return False
    prev_full = False
    for layer in layers:
        is_linear = bool(getattr(layer, "is_linear", False))
        if not is_linear and prev_full:
            return False
        prev_full = not is_linear

        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "_omlx_ane_prefill_failed", False):
            return False
        mlp_state = getattr(mlp, "_omlx_ane_prefill_state", None)
        if (
            mlp_state is None
            or mlp_state.model is None
            or mlp_state.model1 is None
            or mlp_state.cpu_weight is not None
            or mlp_state.down_ane is not None
            or mlp_state.down_cpu is not None
            or int(mlp_state.model.sequence_length) != sequence_length
        ):
            return False
        mlp_dtype = (
            mlp_state.dtype
            if mlp_state.dtype is not None
            else getattr(mlp_state.scales, "dtype", None)
        )
        if dtype is None:
            dtype = mlp_dtype
        if mlp_dtype != dtype:
            return False
        _raise_if_latched(mlp_state.model, mlp_state.model1)

        if is_linear:
            gdn = getattr(layer, "linear_attn", None)
            if gdn is None or getattr(gdn, "_omlx_ane_gdn_failed", False):
                return False
            gdn_state = getattr(gdn, "_omlx_ane_gdn_state", None)
            if (
                gdn_state is None
                or gdn_state.model is None
                or gdn_state.model1 is None
                or gdn_state.cpu_weight is not None
                or int(gdn_state.model.sequence_length) != sequence_length
                or getattr(gdn_state.scales, "dtype", None) != dtype
            ):
                return False
            _raise_if_latched(gdn_state.model, gdn_state.model1)
        else:
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                return False
            qg_state = getattr(attn, "_omlx_ane_qgate_state", None)
            if qg_state is not None and not getattr(
                attn, "_omlx_ane_qgate_failed", False
            ):
                if (
                    qg_state.model is None
                    or qg_state.model1 is None
                    or int(qg_state.model.sequence_length) != sequence_length
                    or qg_state.dtype != dtype
                ):
                    return False
                _raise_if_latched(qg_state.model, qg_state.model1)
    return True


def _slice_position_ids(
    position_ids: mx.array | None, start: int, stop: int
) -> mx.array | None:
    if position_ids is None:
        return None
    return position_ids[..., start:stop]


def _slice_position_embeddings(
    position_embeddings: tuple[mx.array, mx.array] | None, start: int, stop: int
) -> tuple[mx.array, mx.array] | None:
    if position_embeddings is None:
        return None
    cos, sin = position_embeddings
    return cos[..., start:stop, :], sin[..., start:stop, :]


def _run_causal_staggered_pair(
    layers: list[Any],
    caches: list[Any],
    x0: mx.array,
    x1: mx.array,
    *,
    variant: int = 8,
    pos_ids0: mx.array | None = None,
    pos_ids1: mx.array | None = None,
    pos_emb0: tuple[mx.array, mx.array] | None = None,
    pos_emb1: tuple[mx.array, mx.array] | None = None,
) -> mx.array:
    """Execute one causal pair ``(x0, x1)`` of ``2 * sequence_length`` tokens.

    Overlaps dual-ANE projections for one chunk with GPU down-projection, GDN
    recurrence, and Full-Attention work for the adjacent chunk using hardware
    firmware shared events and double-buffered ANE I/O slots (zero host waits).
    """
    from omlx.custom_kernels.quant_matmul import ane as fast

    n_layers = len(layers)
    dtype = x0.dtype

    def launch_gdn_z(layer: Any, x_norm: mx.array, slot: int) -> mx.array:
        st = layer.linear_attn._omlx_ane_gdn_state
        tok = fast.ane_dual_launch(
            x_norm, st.model, st.model1, slot=slot, profile_category=1
        )
        mx.async_eval(tok)
        return tok

    def consume_gdn_z(layer: Any, tok: mx.array, slot: int) -> mx.array:
        st = layer.linear_attn._omlx_ane_gdn_state
        return fast.ane_dual_consume(
            tok,
            st.model,
            st.model1,
            slot=slot,
            fuse_swiglu=False,
            profile_category=1,
            gpu_suffix=None,
            output_dtype=dtype,
        )

    def launch_mlp(layer: Any, h_norm: mx.array, slot: int) -> mx.array:
        st = layer.mlp._omlx_ane_prefill_state
        tok = fast.ane_dual_launch(
            h_norm, st.model, st.model1, slot=slot, profile_category=0
        )
        mx.async_eval(tok)
        return tok

    def consume_mlp(
        layer: Any,
        tok: mx.array,
        h_norm: mx.array,
        slot: int,
        precomputed_suffix: mx.array | None = None,
    ) -> mx.array:
        st = layer.mlp._omlx_ane_prefill_state
        gpu_suffix = (
            precomputed_suffix
            if precomputed_suffix is not None
            else _mlp_gpu_suffix_for_consume(st, h_norm, variant)
        )
        return fast.ane_dual_consume(
            tok,
            st.model,
            st.model1,
            slot=slot,
            fuse_swiglu=True,
            profile_category=0,
            gpu_suffix=gpu_suffix,
            output_dtype=dtype,
        )

    def get_qgate_state(layer: Any) -> _CombinedAttnQGateState | None:
        attn = layer.self_attn
        if getattr(attn, "_omlx_ane_qgate_failed", False):
            return None
        return getattr(attn, "_omlx_ane_qgate_state", None)

    def launch_qgate(
        qg_state: _CombinedAttnQGateState, x_norm: mx.array, slot: int
    ) -> mx.array:
        tok = fast.ane_dual_launch(
            x_norm, qg_state.model, qg_state.model1, slot=slot, profile_category=1
        )
        mx.async_eval(tok)
        return tok

    def consume_qgate(
        qg_state: _CombinedAttnQGateState, tok: mx.array, slot: int
    ) -> mx.array:
        return fast.ane_dual_consume(
            tok,
            qg_state.model,
            qg_state.model1,
            slot=slot,
            fuse_swiglu=False,
            profile_category=1,
            gpu_suffix=None,
            output_dtype=dtype,
        )

    # Prologue (L0 GDN):
    # Use 4 distinct I/O slots across the 4-op cycle so launches never stall on
    # a prior op still sharing the bank's input IOSurface:
    #   slot 0: mlp(T0), slot 1: z/qgate(T1), slot 2: mlp(T1), slot 3: z/qgate(T0).
    x0_norm = mx.contiguous(layers[0].input_layernorm(x0))
    x1_norm = mx.contiguous(layers[0].input_layernorm(x1))
    tok_z0 = launch_gdn_z(layers[0], x0_norm, slot=3)
    tok_z1 = launch_gdn_z(layers[0], x1_norm, slot=1)
    gdn0_out = _causal_gdn_gpu_part1(
        layers[0].linear_attn, x0_norm, caches[0], variant
    )
    mx.async_eval(gdn0_out)
    z0 = consume_gdn_z(layers[0], tok_z0, slot=3)
    h0, h0_norm = _causal_gdn_gpu_part2(
        layers[0].linear_attn,
        gdn0_out,
        z0,
        x0,
        layers[0].post_attention_layernorm,
        variant,
    )
    # 2) Launch L0.mlp(T0) [slot 0]; run GDN(T1) -> h1, h1_norm.
    tok_mlp0 = launch_mlp(layers[0], h0_norm, slot=0)
    gdn1_out = _causal_gdn_gpu_part1(
        layers[0].linear_attn, x1_norm, caches[0], variant
    )
    mx.async_eval(gdn1_out)
    z1 = consume_gdn_z(layers[0], tok_z1, slot=1)
    h1, h1_norm = _causal_gdn_gpu_part2(
        layers[0].linear_attn,
        gdn1_out,
        z1,
        x1,
        layers[0].post_attention_layernorm,
        variant,
    )

    # Symmetric Half-Layer Stagger loop invariant entering layer `i`:
    #   - `tok_mlp0` is in-flight (or completed) on ANE slot 0 for L{i}.mlp(T0)
    #   - `h1, h1_norm` are ready for L{i}.mlp(T1), and slot 2 is free.
    # Every phase overlaps ONE (mlp + z/q_gate) on Dual ANE (~42 ms) with
    # ONE (down + gdn/self_attn) on GPU (~43-53 ms), eliminating the Step-1
    # GPU bubble and the Step-2+3 ANE bubble.
    i = 0
    while i < n_layers:
        layer = layers[i]
        if i + 1 >= n_layers:
            # Epilogue at final layer (GDN or Full-Attention).
            tok_mlp1 = launch_mlp(layer, h1_norm, slot=2)
            act0 = consume_mlp(layer, tok_mlp0, h0_norm, slot=0)
            out0, _ = _causal_mlp_down_and_norm(layer, act0, h0, None, variant)
            suf1 = _mlp_gpu_suffix_for_consume(
                layer.mlp._omlx_ane_prefill_state, h1_norm, variant
            )
            if suf1 is not None:
                mx.async_eval(out0, suf1)
            else:
                mx.async_eval(out0)
            act1 = consume_mlp(
                layer, tok_mlp1, h1_norm, slot=2, precomputed_suffix=suf1
            )
            mx.async_eval(act1)
            out1, _ = _causal_mlp_down_and_norm(layer, act1, h1, None, variant)
            return mx.concatenate([out0, out1], axis=1)

        next_layer = layers[i + 1]
        if next_layer.is_linear:
            # Phase 1: ANE runs L{i}.mlp(T1)[slot 2] -> L{i+1}.z(T0)[slot 3]
            #          GPU runs consume L{i}.mlp(T0)[slot 0] -> L{i}.down(T0) -> L{i+1}.gdn(T0)
            tok_mlp1 = launch_mlp(layer, h1_norm, slot=2)
            act0 = consume_mlp(layer, tok_mlp0, h0_norm, slot=0)
            x0, x0_norm = _causal_mlp_down_and_norm(
                layer, act0, h0, next_layer.input_layernorm, variant
            )
            tok_z0 = launch_gdn_z(next_layer, x0_norm, slot=3)
            gdn0_out = _causal_gdn_gpu_part1(
                next_layer.linear_attn, x0_norm, caches[i + 1], variant
            )
            mx.async_eval(gdn0_out)
            z0 = consume_gdn_z(next_layer, tok_z0, slot=3)
            h0, h0_norm = _causal_gdn_gpu_part2(
                next_layer.linear_attn,
                gdn0_out,
                z0,
                x0,
                next_layer.post_attention_layernorm,
                variant,
            )

            # Phase 2: ANE runs L{i+1}.mlp(T0)[slot 0] -> L{i+1}.z(T1)[slot 1]
            #          GPU runs consume L{i}.mlp(T1)[slot 2] -> L{i}.down(T1) -> L{i+1}.gdn(T1)
            tok_mlp0 = launch_mlp(next_layer, h0_norm, slot=0)
            act1 = consume_mlp(layer, tok_mlp1, h1_norm, slot=2)
            x1, x1_norm = _causal_mlp_down_and_norm(
                layer, act1, h1, next_layer.input_layernorm, variant
            )
            tok_z1 = launch_gdn_z(next_layer, x1_norm, slot=1)
            gdn1_out = _causal_gdn_gpu_part1(
                next_layer.linear_attn, x1_norm, caches[i + 1], variant
            )
            mx.async_eval(gdn1_out)
            z1 = consume_gdn_z(next_layer, tok_z1, slot=1)
            h1, h1_norm = _causal_gdn_gpu_part2(
                next_layer.linear_attn,
                gdn1_out,
                z1,
                x1,
                next_layer.post_attention_layernorm,
                variant,
            )
            i += 1
        else:
            fa_layer = next_layer
            qg_state = get_qgate_state(fa_layer)

            # FA Phase 1: ANE runs L{i}.mlp(T1)[slot 2] (+ L{a}.qgate(T0)[slot 3])
            #             GPU runs consume L{i}.mlp(T0)[slot 0] -> L{i}.down(T0) -> L{a}.self_attn(T0)
            tok_mlp1 = launch_mlp(layer, h1_norm, slot=2)
            act0 = consume_mlp(layer, tok_mlp0, h0_norm, slot=0)
            x0, x0_norm = _causal_mlp_down_and_norm(
                layer, act0, h0, fa_layer.input_layernorm, variant
            )
            if qg_state is not None:
                tok_qg0 = launch_qgate(qg_state, x0_norm, slot=3)
                sdpa0 = _causal_attn_gpu_part1_no_gate(
                    fa_layer.self_attn,
                    qg_state,
                    x0_norm,
                    caches[i + 1],
                    variant,
                    pos_ids0,
                    pos_emb0,
                )
                mx.async_eval(sdpa0)
                qg0 = consume_qgate(qg_state, tok_qg0, slot=3)
                h0, h0_norm = _causal_attn_gpu_part2_with_gate(
                    fa_layer.self_attn,
                    sdpa0,
                    qg0,
                    x0,
                    fa_layer.post_attention_layernorm,
                    variant,
                )
            else:
                h0, h0_norm = _causal_attn_full_gpu(
                    fa_layer.self_attn,
                    x0_norm,
                    x0,
                    caches[i + 1],
                    fa_layer.post_attention_layernorm,
                    pos_ids0,
                    pos_emb0,
                )

            # FA Phase 2: ANE runs L{a}.mlp(T0)[slot 0] (+ L{a}.qgate(T1)[slot 1])
            #             GPU runs consume L{i}.mlp(T1)[slot 2] -> L{i}.down(T1) -> L{a}.self_attn(T1)
            tok_mlp0 = launch_mlp(fa_layer, h0_norm, slot=0)
            act1 = consume_mlp(layer, tok_mlp1, h1_norm, slot=2)
            x1, x1_norm = _causal_mlp_down_and_norm(
                layer, act1, h1, fa_layer.input_layernorm, variant
            )
            if qg_state is not None:
                tok_qg1 = launch_qgate(qg_state, x1_norm, slot=1)
                sdpa1 = _causal_attn_gpu_part1_no_gate(
                    fa_layer.self_attn,
                    qg_state,
                    x1_norm,
                    caches[i + 1],
                    variant,
                    pos_ids1,
                    pos_emb1,
                )
                mx.async_eval(sdpa1)
                qg1 = consume_qgate(qg_state, tok_qg1, slot=1)
                h1, h1_norm = _causal_attn_gpu_part2_with_gate(
                    fa_layer.self_attn,
                    sdpa1,
                    qg1,
                    x1,
                    fa_layer.post_attention_layernorm,
                    variant,
                )
            else:
                h1, h1_norm = _causal_attn_full_gpu(
                    fa_layer.self_attn,
                    x1_norm,
                    x1,
                    caches[i + 1],
                    fa_layer.post_attention_layernorm,
                    pos_ids1,
                    pos_emb1,
                )
            i += 1

    raise RuntimeError("Unexpected termination of causal staggered pipeline")


def run_qwen35_causal_pipeline_layers(
    layers: list[Any],
    hidden_states: mx.array,
    caches: list[Any],
    *,
    sequence_length: int,
    variant: int = 8,
    position_ids: mx.array | None = None,
    position_embeddings: tuple[mx.array, mx.array] | None = None,
) -> mx.array:
    """Run ``hidden_states`` (exact multiple of ``2 * sequence_length``) through ``layers``."""
    pair_len = 2 * sequence_length
    total_len = int(hidden_states.shape[1])
    if total_len < pair_len or total_len % pair_len != 0:
        raise ValueError(
            f"Causal pipeline requires an exact multiple of {pair_len} tokens, got {total_len}"
        )
    parts: list[mx.array] = []
    for offset in range(0, total_len, pair_len):
        mid = offset + sequence_length
        end = offset + pair_len
        x0 = mx.contiguous(hidden_states[:, offset:mid, :])
        x1 = mx.contiguous(hidden_states[:, mid:end, :])
        parts.append(
            _run_causal_staggered_pair(
                layers,
                caches,
                x0,
                x1,
                variant=variant,
                pos_ids0=_slice_position_ids(position_ids, offset, mid),
                pos_ids1=_slice_position_ids(position_ids, mid, end),
                pos_emb0=_slice_position_embeddings(position_embeddings, offset, mid),
                pos_emb1=_slice_position_embeddings(position_embeddings, mid, end),
            )
        )
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


def _wrap_text_model_class(cls: type) -> None:
    existing = cls.__dict__.get("__call__")
    if getattr(existing, "_omlx_ane_causal_call_marker", False):
        return
    original: Callable[..., mx.array] = cls.__call__
    is_lm_mtp_original = bool(getattr(original, "_omlx_mtp_call_marker", False))
    wraps_vlm_mtp_prime = bool(
        getattr(cls, "_omlx_mtp_prime_capture_patched", False)
        and getattr(original, "__module__", "").endswith("qwen35_vlm_runtime")
    )

    def patched(self, inputs, *args, **kwargs):
        cfg: _AneCausalPipelineConfig | None = getattr(
            self, "_omlx_ane_causal_pipeline_config", None
        )
        if (
            cfg is None
            or getattr(self, "_omlx_ane_prefill_shed", False)
            or not cfg.active
            or getattr(self, "pipeline_size", 1) > 1
        ):
            return original(self, inputs, *args, **kwargs)

        # Inspect positional/keyword arguments for both mlx_vlm and mlx_lm signatures:
        #   mlx_vlm: (inputs, inputs_embeds=None, mask=None, cache=None, position_ids=None,
        #             capture_layer_ids=None, hidden_sink=None, gdn_sink=None)
        #   mlx_lm:  (inputs, cache=None, input_embeddings=None, n_confirmed=0,
        #             capture_layer_ids=None, capture_sink=None)
        is_lm = cls.__name__ == "Qwen3_5TextModel"
        if is_lm:
            cache = kwargs.get("cache", args[0] if len(args) > 0 else None)
            inputs_embeds = kwargs.get(
                "input_embeddings", args[1] if len(args) > 1 else None
            )
            n_confirmed = kwargs.get("n_confirmed", args[2] if len(args) > 2 else 0)
            capture_layer_ids = kwargs.get(
                "capture_layer_ids", args[3] if len(args) > 3 else None
            )
            capture_sink = kwargs.get(
                "capture_sink", args[4] if len(args) > 4 else None
            )
            mask = None
            position_ids = None
            hidden_sink = None
            gdn_sink = None
        else:
            inputs_embeds = kwargs.get(
                "inputs_embeds", args[0] if len(args) > 0 else None
            )
            mask = kwargs.get("mask", args[1] if len(args) > 1 else None)
            cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
            position_ids = kwargs.get(
                "position_ids", args[3] if len(args) > 3 else None
            )
            capture_layer_ids = kwargs.get(
                "capture_layer_ids", args[4] if len(args) > 4 else None
            )
            hidden_sink = kwargs.get(
                "hidden_sink", args[5] if len(args) > 5 else None
            )
            gdn_sink = kwargs.get("gdn_sink", args[6] if len(args) > 6 else None)
            n_confirmed = 0
            capture_sink = None

        if (
            mask is not None
            or n_confirmed
            or capture_layer_ids is not None
            or capture_sink is not None
            or hidden_sink is not None
            or gdn_sink is not None
        ):
            return original(self, inputs, *args, **kwargs)

        seq_len = cfg.sequence_length
        pair_len = 2 * seq_len
        probe = inputs_embeds if inputs_embeds is not None else inputs
        if (
            probe is None
            or probe.ndim < 2
            or int(probe.shape[0]) != 1
            or int(probe.shape[1]) < pair_len
        ):
            return original(self, inputs, *args, **kwargs)

        layers = getattr(self, "pipeline_layers", None) or getattr(
            self, "layers", None
        )
        if not layers:
            return original(self, inputs, *args, **kwargs)

        if cache is None:
            caches = lm_cache if is_lm else importlib.import_module("mlx_vlm.models.cache")
            active_cache = [
                caches.ArraysCache(size=2) if layer.is_linear else caches.KVCache()
                for layer in layers
            ]
        else:
            active_cache = cache
            fa_idx = getattr(self, "fa_idx", None)
            fa_cache = (
                active_cache[fa_idx]
                if fa_idx is not None and fa_idx < len(active_cache)
                else None
            )
            # Let original unwrap single-row batch caches (which have a 1-D
            # mx.array offset) and recurse into patched() with a normal KVCache.
            fa_offset = getattr(fa_cache, "offset", None)
            if (
                fa_cache is not None
                and isinstance(fa_offset, mx.array)
                and fa_offset.ndim > 0
                and hasattr(fa_cache, "extract")
                and hasattr(fa_cache.__class__, "merge")
            ):
                return original(self, inputs, *args, **kwargs)

        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(inputs)
        if h.ndim != 3 or int(h.shape[0]) != 1 or h.dtype not in (mx.float16, mx.bfloat16):
            return original(self, inputs, *args, **kwargs)

        try:
            ready = _causal_pipeline_layers_ready(layers, h.dtype, seq_len)
        except Exception:
            cfg.active = False
            logger.warning(
                "Disabling Qwen causal ANE pipeline after detecting a latched procedure",
                exc_info=True,
            )
            return original(self, inputs, *args, **kwargs)
        if not ready:
            return original(self, inputs, *args, **kwargs)

        position_embeddings = None
        if position_ids is not None and not is_lm:
            for layer in layers:
                if not layer.is_linear:
                    if not layer.self_attn.rotary_emb.fused_apply:
                        position_embeddings = layer.self_attn.rotary_emb(
                            h, position_ids
                        )
                    break

        total_len = int(h.shape[1])
        paired_len = (total_len // pair_len) * pair_len
        out_paired = run_qwen35_causal_pipeline_layers(
            layers,
            h[:, :paired_len, :],
            active_cache,
            sequence_length=seq_len,
            variant=cfg.variant,
            position_ids=_slice_position_ids(position_ids, 0, paired_len),
            position_embeddings=_slice_position_embeddings(
                position_embeddings, 0, paired_len
            ),
        )

        cfg.pairs += paired_len // pair_len
        returns_pre_norm = bool(is_lm and is_lm_mtp_original)

        if paired_len == total_len:
            result = out_paired if returns_pre_norm else self.norm(out_paired)
        else:
            # Residual tail (< 2 * sequence_length) runs through the standard layer
            # loop, which still uses Point 2 FW-event dual-ANE kernels for a full
            # sequence_length tile if present.
            tail_h = h[:, paired_len:, :]
            tail_pos_ids = _slice_position_ids(position_ids, paired_len, total_len)
            tail_pos_emb = _slice_position_embeddings(
                position_embeddings, paired_len, total_len
            )
            if is_lm:
                fa_mask = (
                    create_attention_mask(tail_h, active_cache[self.fa_idx])
                    if self.fa_idx is not None
                    else None
                )
                ssm_mask = (
                    create_ssm_mask(tail_h, active_cache[self.ssm_idx])
                    if self.ssm_idx is not None
                    else None
                )
                for layer, c in zip(layers, active_cache):
                    layer_mask = ssm_mask if layer.is_linear else fa_mask
                    tail_h = layer(tail_h, mask=layer_mask, cache=c)
            else:
                vlm_mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
                fa_mask = vlm_mod._create_qwen3_5_attention_mask(
                    tail_h, active_cache[self.fa_idx]
                )
                ssm_mask = vlm_mod._create_qwen3_5_ssm_mask(
                    tail_h, active_cache[self.ssm_idx]
                )
                for layer, c in zip(layers, active_cache):
                    layer_mask = ssm_mask if layer.is_linear else fa_mask
                    tail_h = layer(
                        tail_h,
                        mask=layer_mask,
                        cache=c,
                        position_ids=tail_pos_ids,
                        position_embeddings=tail_pos_emb,
                    )
            combined = mx.concatenate([out_paired, tail_h], axis=1)
            result = combined if returns_pre_norm else self.norm(combined)

        if (
            wraps_vlm_mtp_prime
            and not is_lm
            and inputs_embeds is None
            and cache is not None
        ):
            host_ref = getattr(self, "_omlx_mtp_prime_host", None)
            host = host_ref() if host_ref is not None else None
            if host is not None:
                try:
                    from .mlx_lm_mtp import prompt_priming

                    prompt_priming.maybe_capture(host, inputs, result, cache)
                except Exception:
                    logger.debug(
                        "MTP prompt-priming capture failed on causal ANE prefill",
                        exc_info=True,
                    )
        return result

    patched._omlx_ane_causal_call_marker = True
    if is_lm_mtp_original:
        # Preserve Lightning MTP's marker so mlx_lm_mtp.qwen35_model.apply()
        # does not mistake this wrapper for a clobber and overwrite it.
        patched._omlx_mtp_call_marker = True
    cls.__call__ = patched
    cls._omlx_ane_causal_original_call = original
    _PATCHED_TEXT_MODEL_CLASSES.add(cls)


def _install_dispatch() -> bool:
    from omlx.patches.qwen35_q4_mlp import (
        apply_qwen35_vlm_gdn_projection_hook,
        register_qwen35_lm_gdn_prefill_backend,
    )

    register_qwen35_lm_gdn_prefill_backend(_gdn_backend)
    installed = False
    try:
        vlm = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        if vlm.Qwen3_5MLP is not None:
            _wrap_class(vlm.Qwen3_5MLP)
        vlm_model_cls = getattr(vlm, "Qwen3_5Model", None)
        if vlm_model_cls is not None:
            _wrap_text_model_class(vlm_model_cls)
        apply_qwen35_vlm_gdn_projection_hook()
        installed = True
    except Exception:
        logger.debug("mlx-vlm Qwen ANE dispatch hook unavailable", exc_info=True)

    try:
        lm = importlib.import_module("mlx_lm.models.qwen3_5")
        cls = getattr(lm, "MLP", None)
        if cls is not None:
            _wrap_class(cls)
        lm_model_cls = getattr(lm, "Qwen3_5TextModel", None)
        if lm_model_cls is not None:
            _wrap_text_model_class(lm_model_cls)
        installed = True
    except Exception:
        logger.debug("mlx-lm Qwen ANE dispatch hook unavailable", exc_info=True)
    return installed


def install_qwen35_ane_prefill_dispatch() -> bool:
    """Install the class hooks that route prefill to the compiled slices."""
    if _install_dispatch():
        return True
    logger.warning(
        "Qwen ANE prefill: dispatch hook could not be installed "
        "(mlx-vlm/mlx-lm Qwen backend not registered); ANE prefill inactive, "
        "running prefill on GPU"
    )
    return False


def _bank_chunk_spans(
    weights: list[mx.array], max_bytes: int
) -> list[tuple[int, int]]:
    """Split procedure weights into contiguous spans of at most ``max_bytes``.

    A span always holds at least one procedure, so an oversized single
    procedure still gets its own bank.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    span_bytes = 0
    for index, weight in enumerate(weights):
        nbytes = getattr(weight, "nbytes", weight)
        if index > start and span_bytes + nbytes > max_bytes:
            spans.append((start, index))
            start = index
            span_bytes = 0
        span_bytes += nbytes
    spans.append((start, len(weights)))
    return spans


def _bank_split_ladder(
    source_bytes: list[int],
    compile_span: Any,
) -> tuple[list[Any], list[Any], int] | None:
    """Compile the two instance-pinned procedure banks with a split ladder.

    A monolithic bank maps its entire weight blob into the owning ANE's
    ~4 GiB device address window at program-create, so a single-die chip that
    must host both dual banks rejects the layout that fits one bank per die
    on M3 Ultra (issue #2781, load failure 0x20004). Smaller banks keep every
    program-create under the window while per-eval mapping pages between
    them, matching the behaviour that lets the per-layer path work there.

    ``compile_span(start, stop)`` compiles that span for both instances and
    returns ``(models0, models1)``. Returns ``(models0, models1,
    resident_program_count)``, or ``None`` when every attempt failed and the
    caller should use the per-layer fallback.
    The per-bank byte cap counts the packed source weights handed to the bank
    compiler, which run about four times the compiled INT8 program size.
    """
    total_bytes = sum(source_bytes)
    largest_bytes = max(source_bytes, default=0)
    cap = 0
    if total_bytes > _ANE_BANK_INITIAL_MAX_SOURCE_BYTES:
        n_banks = (
            total_bytes + _ANE_BANK_INITIAL_MAX_SOURCE_BYTES - 1
        ) // _ANE_BANK_INITIAL_MAX_SOURCE_BYTES
        cap = min(
            _ANE_BANK_INITIAL_MAX_SOURCE_BYTES,
            max(total_bytes // n_banks + largest_bytes, largest_bytes, 1),
        )

    for attempt in range(4):
        if not _ane_bank_memory_headroom_ok():
            current, total = _ane_bank_memory_footprint_snapshot()
            logger.warning(
                "Skipping ANE procedure bank compile attempt %d/4: phys "
                "footprint %.2f GiB / %.2f GiB total already past the "
                "%.0f%% safety fraction of system memory. Falling back to "
                "per-layer programs instead of risking a jetsam kill.",
                attempt + 1,
                current / (1 << 30),
                total / (1 << 30),
                _ANE_BANK_RETRY_MAX_MEMORY_FRACTION * 100,
            )
            return None
        spans = (
            [(0, len(source_bytes))]
            if cap <= 0
            else _bank_chunk_spans(source_bytes, cap)
        )
        try:
            models0: list[Any] = []
            models1: list[Any] = []
            for start, stop in spans:
                span0, span1 = compile_span(start, stop)
                models0.extend(span0)
                models1.extend(span1)
        except Exception:
            # Drop banks that loaded before the failure so their device
            # mappings are released before the smaller retry. The ANE
            # driver's own release is asynchronous, so force a GC pass and
            # give it a moment to actually land before the next attempt's
            # headroom check measures phys_footprint -- otherwise the check
            # can see this attempt's not-yet-reclaimed memory and either
            # falsely block the next attempt or (worse) not yet reflect it
            # and let the next attempt pile on top.
            models0 = models1 = []
            gc.collect()
            time.sleep(_ANE_BANK_RETRY_SETTLE_SECONDS)
            logger.warning(
                "ANE procedure bank compilation failed (%d banks per "
                "instance, %d procedures, %.2f GiB per instance)",
                len(spans),
                len(source_bytes),
                total_bytes / (1 << 30),
                exc_info=True,
            )
            if all(stop - start == 1 for start, stop in spans):
                break
            if cap <= 0:
                # First retry aims at two near-halves per instance: the fewest
                # banks that can load where the monolithic bank cannot, and the
                # fewest resident programs. A measured M3 Ultra A/B stayed
                # bit-stable across greedy reruns at two banks while many
                # small banks occasionally diverged at a greedy tie.
                cap = max(total_bytes // 2 + largest_bytes, 1)
            elif cap > _ANE_BANK_RETRY_MAX_BYTES:
                cap = max(cap // 2, _ANE_BANK_RETRY_MAX_BYTES)
            else:
                cap = min(cap // 2, _ANE_BANK_RETRY_MAX_BYTES)
            if cap < 1:
                break
            logger.info(
                "Retrying ANE procedure banks split at %d MB per bank",
                cap // (1 << 20),
            )
            continue
        if len(spans) > 1:
            logger.info(
                "Compiled %d ANE procedures into %d split banks per instance",
                len(source_bytes),
                len(spans),
            )
        return models0, models1, 2 * len(spans)

    logger.warning(
        "Packed dual-ANE compilation failed; falling back to per-layer programs"
    )
    return None


def _compile_dual_banks(
    weights0: list[mx.array],
    weights1: list[mx.array],
    sequence_length: int,
) -> tuple[list[Any], list[Any], int] | None:
    """Compile the dual banks from fully staged fp32 slices.

    Kept for the calibration path and stale extensions; the production
    enable path streams slices through the incremental builder instead
    (issue #2781). See :func:`_bank_split_ladder` for the retry contract.
    """
    from omlx.custom_kernels.quant_matmul import ane as fast

    return _bank_split_ladder(
        [int(weight.nbytes) for weight in weights0],
        lambda start, stop: (
            fast.ane_compile_linear_bank(
                weights0[start:stop], sequence_length, 1
            ),
            fast.ane_compile_linear_bank(
                weights1[start:stop], sequence_length, 2
            ),
        ),
    )


def _compile_single_banks(
    weights: list[mx.array],
    sequence_length: int,
) -> tuple[list[Any], int] | None:
    """Compile instance-0 procedure banks with the same split retry ladder."""
    from omlx.custom_kernels.quant_matmul import ane as fast

    cap = 0
    total_bytes = sum(weight.nbytes for weight in weights)
    largest_bytes = max((weight.nbytes for weight in weights), default=0)

    for attempt in range(4):
        if not _ane_bank_memory_headroom_ok():
            current, total = _ane_bank_memory_footprint_snapshot()
            logger.warning(
                "Skipping single-ANE procedure bank compile attempt %d/4: "
                "phys footprint %.2f GiB / %.2f GiB total already past the "
                "%.0f%% safety fraction of system memory. Falling back to "
                "per-layer programs instead of risking a jetsam kill.",
                attempt + 1,
                current / (1 << 30),
                total / (1 << 30),
                _ANE_BANK_RETRY_MAX_MEMORY_FRACTION * 100,
            )
            return None
        spans = (
            [(0, len(weights))] if cap <= 0 else _bank_chunk_spans(weights, cap)
        )
        try:
            models: list[Any] = []
            for start, stop in spans:
                models.extend(
                    fast.ane_compile_linear_bank(
                        weights[start:stop], sequence_length, 0
                    )
                )
        except Exception:
            models = []
            gc.collect()
            time.sleep(_ANE_BANK_RETRY_SETTLE_SECONDS)
            logger.warning(
                "Single-ANE procedure bank compilation failed (%d banks, "
                "%d procedures, %.2f GiB)",
                len(spans),
                len(weights),
                total_bytes / (1 << 30),
                exc_info=True,
            )
            if all(stop - start == 1 for start, stop in spans):
                break
            if cap <= 0:
                cap = max(total_bytes // 2 + largest_bytes, 1)
            else:
                cap = min(cap // 2, _ANE_BANK_RETRY_MAX_BYTES)
            if cap < 1:
                break
            logger.info(
                "Retrying single-ANE procedure banks split at %d MB per bank",
                cap // (1 << 20),
            )
            continue
        if len(spans) > 1:
            logger.info(
                "Compiled %d single-ANE procedures into %d split banks",
                len(weights),
                len(spans),
            )
        return models, len(spans)

    logger.warning("Packed single-ANE calibration bank compilation failed")
    return None


def _warm_ane_models(models: tuple[Any, ...] | list[Any]) -> None:
    """Pay private-runtime first-evaluation cost without making load fatal."""
    warm_start = time.perf_counter()
    warmed = 0
    try:
        for model in models:
            warmup = getattr(model, "warmup", None)
            if warmup is None:
                continue
            warmup()
            warmed += 1
    except Exception:
        logger.warning(
            "ANE warmup failed after %d procedures; continuing, the runtime "
            "failure latch handles broken procedures at first use",
            warmed,
            exc_info=True,
        )
    if warmed:
        logger.info(
            "Warmed %d ANE procedures in %.1fs at load",
            warmed,
            time.perf_counter() - warm_start,
        )


def _warm_cpu_sharing_path(
    sequence_length: int,
    cpu_mlps: list[Any],
    cpu_gdns: list[Any],
) -> None:
    """Dispatch one discarded dummy chunk through each CPU-shared module.

    When CPU sharing is on, the first dispatch additionally pays BNNS setup
    and the first touch of the eagerly dequantized FP16 CPU rows, which
    measured as a collapsed first request (prefill and decode). One dummy
    chunk per shared module moves that cost to load time; the merged output
    is discarded. Same soft-failure contract as the ANE warm loop.
    """
    if not cpu_mlps and not cpu_gdns:
        return
    warm_start = time.perf_counter()
    warmed = 0
    inputs: dict[int, mx.array] = {}

    def _warm_input(linear: Any) -> mx.array:
        dim = int(linear.weight.shape[1]) * 32 // int(linear.bits)
        x = inputs.get(dim)
        if x is None:
            x = mx.zeros((1, sequence_length, dim), dtype=linear.scales.dtype)
            mx.eval(x)
            inputs[dim] = x
        return x

    try:
        for module in cpu_mlps:
            out = _backend(module, _warm_input(module.gate_proj))
            if out is not None:
                mx.eval(out)
                warmed += 1
        for module in cpu_gdns:
            out = _gdn_backend(module, _warm_input(module.in_proj_qkv))
            if out is not None:
                mx.eval(*out)
                warmed += 1
    except Exception:
        logger.warning(
            "CPU sharing warmup failed after %d modules; continuing, "
            "the runtime failure latch handles broken modules at "
            "first use",
            warmed,
            exc_info=True,
        )
    if warmed:
        logger.info(
            "Warmed the CPU sharing path on %d modules in %.1fs at load",
            warmed,
            time.perf_counter() - warm_start,
        )


def _enable_dual_procedure_banks(
    model: Any,
    mlp_candidates: list[Any],
    config: _AnePrefillConfig,
    *,
    gdn: bool,
    gdn_fraction: float,
    gdn_max_layers: int,
    cpu_gdn_fraction: float = 0.0,
) -> tuple[int, int, int, int] | None:
    from omlx.custom_kernels.quant_matmul import ane as fast

    if not (
        config.dual_ane
        and fast.has_symbol("ane_compile_linear_bank")
        and fast.has_symbol("ane_dual_affine_qmm_t")
    ):
        return None
    candidate_bits = {
        int(getattr(getattr(module, "gate_proj", None), "bits", 0))
        for module in mlp_candidates
    }
    if 4 in candidate_bits and not fast.has_symbol("ane_dual_q4_swiglu_t"):
        return None
    if any(
        bits != 4
        and not fast.has_symbol(_fused_swiglu_symbol(bits, dual=True))
        for bits in candidate_bits
    ):
        return None

    prepared_mlps: list[tuple[Any, _CombinedMLPState, _AnePrefillConfig]] = []
    prepared_gdns: list[tuple[Any, _CombinedGDNState]] = []
    prepared_qgates: list[tuple[Any, _CombinedAttnQGateState]] = []
    full_attn_mlp_ids: set[int] = set()
    full_attn_modules: list[Any] = []
    for text_model in _find_qwen35_text_models(model):
        for layer in getattr(text_model, "layers", ()):
            if not getattr(layer, "is_linear", True):
                mlp_mod = getattr(layer, "mlp", None)
                if mlp_mod is not None:
                    full_attn_mlp_ids.add(id(mlp_mod))
                attn_mod = getattr(layer, "self_attn", None)
                if attn_mod is not None:
                    full_attn_modules.append(attn_mod)
    gdn_config = _AneGDNConfig(
        config.sequence_length,
        gdn_fraction,
        config.variant,
        True,
        cpu_fraction=cpu_gdn_fraction,
        cpu_threads=config.cpu_threads,
        cpu_shared_resource=config.cpu_shared_resource,
        tail_padding_min_tokens=config.tail_padding_min_tokens,
        pipeline=config.pipeline,
    )
    with _COMPILE_LOCK:
        # Incremental staging (issue #2781): with the native builder each fp32
        # slice is handed over as soon as its layer is prepared and released
        # right away, so the peak fp32 staging is one layer instead of every
        # layer at once (~16 GiB on a 27B). The builder retains quarter-size
        # INT8 chunks and the split ladder recompiles spans from those chunks
        # without touching the fp32 sources. A stale extension without the
        # builder falls back to the previous hold-everything path.
        builder0 = builder1 = None
        if fast.has_symbol("AneLinearBankBuilder"):
            try:
                builder0 = fast.ane_linear_bank_builder(
                    config.sequence_length
                )
                builder1 = fast.ane_linear_bank_builder(
                    config.sequence_length
                )
            except Exception:
                logger.debug(
                    "ANE bank builder unavailable; staging all slices at once"
                )
                builder0 = builder1 = None
        weights0: list[mx.array] = []
        weights1: list[mx.array] = []
        source_bytes: list[int] = []

        def _stage(dense0: mx.array, dense1: mx.array) -> None:
            source_bytes.append(int(dense0.nbytes))
            if builder0 is not None:
                # The builder reads the raw fp32 buffers from C++, outside
                # MLX's own accessors, so make the GPU writes fully visible
                # before handing the pointers over.
                mx.eval(dense0, dense1)
                mx.synchronize()
                builder0.add(dense0)
                builder1.add(dense1)
            else:
                weights0.append(dense0)
                weights1.append(dense1)

        procedure_entries: list[tuple[str, int]] = []
        staged_mlp_ids: set[int] = set()
        staged_gdn_ids: set[int] = set()
        staged_qgate_ids: set[int] = set()
        mlp_candidate_ids = {id(module) for module in mlp_candidates}

        def _stage_mlp(module: Any) -> None:
            if id(module) in staged_mlp_ids or id(module) not in mlp_candidate_ids:
                return
            layer_config = (
                replace(config, fraction=config.attn_mlp_fraction)
                if config.attn_mlp_fraction is not None
                and id(module) in full_attn_mlp_ids
                else config
            )
            try:
                prepared = _prepare_pair_for_bank(module, layer_config)
            except Exception:
                logger.warning(
                    "Skipping one Qwen MLP while preparing its ANE procedure",
                    exc_info=True,
                )
                return
            if prepared is not None:
                state, dense0, dense1 = prepared
                _stage(dense0, dense1)
                idx = len(prepared_mlps)
                prepared_mlps.append((module, state, layer_config))
                procedure_entries.append(("mlp", idx))
                staged_mlp_ids.add(id(module))

        def _stage_gdn(module: Any) -> None:
            if (
                not (gdn and gdn_max_layers)
                or len(prepared_gdns) >= gdn_max_layers
                or id(module) in staged_gdn_ids
                or not _eligible_gdn(module)
            ):
                return
            try:
                prepared = _prepare_gdn_for_bank(module, gdn_config)
            except Exception:
                logger.warning(
                    "Skipping one Qwen GDN while preparing its ANE procedure",
                    exc_info=True,
                )
                return
            if prepared is not None:
                state, dense0, dense1 = prepared
                _stage(dense0, dense1)
                idx = len(prepared_gdns)
                prepared_gdns.append((module, state))
                procedure_entries.append(("gdn", idx))
                staged_gdn_ids.add(id(module))

        def _stage_qgate(attn_mod: Any) -> None:
            if not config.attn_q_gate or id(attn_mod) in staged_qgate_ids:
                return
            try:
                prepared_qg = _prepare_attn_q_gate_for_bank(attn_mod, config)
            except Exception:
                logger.warning(
                    "Skipping one Qwen Full-Attention q_gate while preparing "
                    "its ANE procedure",
                    exc_info=True,
                )
                return
            if prepared_qg is not None:
                state, dense0, dense1 = prepared_qg
                _stage(dense0, dense1)
                idx = len(prepared_qgates)
                prepared_qgates.append((attn_mod, state))
                procedure_entries.append(("qgate", idx))
                staged_qgate_ids.add(id(attn_mod))

        # Stage procedures in layer execution order so split banks keep each
        # layer's GDN/q_gate and MLP procedures in the same resident ANE bank
        # instead of thrashing between an MLP bank and a GDN/q_gate bank on
        # every layer.
        for text_model in _find_qwen35_text_models(model):
            for layer in getattr(text_model, "layers", ()):
                if getattr(layer, "is_linear", False):
                    gdn_mod = getattr(layer, "linear_attn", None)
                    if gdn_mod is not None:
                        _stage_gdn(gdn_mod)
                else:
                    attn_mod = getattr(layer, "self_attn", None)
                    if attn_mod is not None:
                        _stage_qgate(attn_mod)
                mlp_mod = getattr(layer, "mlp", None)
                if mlp_mod is not None:
                    _stage_mlp(mlp_mod)

        # Stage any remaining standalone modules (e.g. unit-test fixtures).
        for module in mlp_candidates:
            _stage_mlp(module)
        if gdn and gdn_max_layers:
            for module in model.modules() if hasattr(model, "modules") else ():
                if len(prepared_gdns) >= gdn_max_layers:
                    break
                _stage_gdn(module)
        if config.attn_q_gate and full_attn_modules:
            for attn_mod in full_attn_modules:
                _stage_qgate(attn_mod)

        down_entries = [
            (index, state.down_ane)
            for index, (_, state, _) in enumerate(prepared_mlps)
            if state.down_ane is not None
        ]
        down_weights0 = [state.compile_weight0 for _, state in down_entries]
        down_weights1 = [state.compile_weight1 for _, state in down_entries]
        procedure_count = len(procedure_entries) + len(down_entries)
        if not procedure_count:
            return (0, 0, 0, 0)
        if procedure_count > 256:
            logger.warning(
                "ANE procedure bank exceeds the private 256-procedure limit; "
                "falling back to per-layer programs"
            )
            return None
        if builder0 is not None:
            banked_models = _bank_split_ladder(
                source_bytes,
                lambda start, stop: (
                    builder0.compile(1, start, stop),
                    builder1.compile(2, start, stop),
                ),
            )
        else:
            mx.eval(*weights0, *weights1)
            banked_models = _compile_dual_banks(
                weights0, weights1, config.sequence_length
            )
        weights0 = []
        weights1 = []
        builder0 = builder1 = None
        if banked_models is None:
            return None
        models0, models1, resident_program_count = banked_models
        down_models0: list[Any] = []
        down_models1: list[Any] = []
        if down_entries:
            down_banks = _compile_dual_banks(
                down_weights0,
                down_weights1,
                config.sequence_length,
            )
            if down_banks is None:
                logger.warning(
                    "ANE down-projection bank compilation failed; "
                    "continuing with the established gate/GDN bank"
                )
                down_entries = []
            else:
                down_models0, down_models1, down_programs = down_banks
                resident_program_count += down_programs
        down_weights0 = []
        down_weights1 = []

        if len(models0) != len(procedure_entries) or len(models1) != len(
            procedure_entries
        ):
            raise RuntimeError("ANE procedure bank returned an incomplete model list")

        selected_down_layers = {index for index, _ in down_entries}
        assigned_mlp_states = [
            state
            if index in selected_down_layers
            else replace(state, down_ane=None)
            for index, (_, state, _) in enumerate(prepared_mlps)
        ]
        assigned_gdn_states = [entry[1] for entry in prepared_gdns]
        assigned_qgate_states = [entry[1] for entry in prepared_qgates]
        if config.ane_down_fraction > 0 and not down_entries:
            assigned_mlp_states = [
                replace(state, down_ane=None) for state in assigned_mlp_states
            ]
        for procedure, (kind, index) in enumerate(procedure_entries):
            _pair_dual_models(models0[procedure], models1[procedure])
            if kind == "mlp":
                assigned_mlp_states[index] = replace(
                    assigned_mlp_states[index],
                    model=models0[procedure],
                    model1=models1[procedure],
                )
            elif kind == "gdn":
                assigned_gdn_states[index] = replace(
                    assigned_gdn_states[index],
                    model=models0[procedure],
                    model1=models1[procedure],
                )
            else:
                assigned_qgate_states[index] = replace(
                    assigned_qgate_states[index],
                    model=models0[procedure],
                    model1=models1[procedure],
                )

        for procedure, (index, down_state) in enumerate(down_entries):
            _pair_dual_models(down_models0[procedure], down_models1[procedure])
            state = assigned_mlp_states[index]
            down_state = replace(
                down_state,
                model=down_models0[procedure],
                model1=down_models1[procedure],
                compile_weight0=None,
                compile_weight1=None,
            )
            assigned_mlp_states[index] = replace(
                state,
                down_ane=down_state,
            )

        for (module, _, layer_config), state in zip(
            prepared_mlps, assigned_mlp_states, strict=True
        ):
            module._omlx_ane_prefill_config = layer_config
            module._omlx_ane_prefill_state = state
        for (module, _), state in zip(
            prepared_gdns, assigned_gdn_states, strict=True
        ):
            module._omlx_ane_gdn_config = gdn_config
            module._omlx_ane_gdn_state = state
            _register_gdn_module(module)
        for (module, _), state in zip(
            prepared_qgates, assigned_qgate_states, strict=True
        ):
            module._omlx_ane_qgate_state = state
            module._omlx_ane_qgate_failed = False

        # Pay every procedure's first-evaluation cost now, while the model is
        # still loading, so the first user request measures inference rather
        # than ANE warmup. Guarded per-model so an older compiled extension
        # without warmup() degrades to the previous behavior instead of
        # failing the load.
        # A warmup failure latches ANE off for the owning module right here.
        # The per-module flag is checked at graph construction, which is the
        # only place the failure can still be intercepted: by evaluation time
        # the sticky per-procedure error re-raises inside the scheduler and
        # fails every request instead of falling back (#2940). Remaining
        # procedures keep warming, so one broken procedure costs one module
        # its ANE path rather than taking down the request path.
        warm_start = time.perf_counter()
        warmed = 0
        disabled = 0
        for procedure, (kind, index) in enumerate(procedure_entries):
            if kind == "gdn":
                module = prepared_gdns[index][0]
            elif kind == "qgate":
                module = prepared_qgates[index][0]
            else:
                module = prepared_mlps[index][0]
            try:
                for warm_model in (models0[procedure], models1[procedure]):
                    warmup = getattr(warm_model, "warmup", None)
                    if warmup is None:
                        continue
                    warmup()
                    warmed += 1
            except Exception:
                if kind == "gdn":
                    module._omlx_ane_gdn_failed = True
                elif kind == "qgate":
                    module._omlx_ane_qgate_failed = True
                else:
                    module._omlx_ane_prefill_failed = True
                disabled += 1
                logger.warning(
                    "ANE warmup failed for procedure %d; disabling ANE for "
                    "its %s module and continuing",
                    procedure,
                    "GDN" if kind == "gdn" else ("q_gate" if kind == "qgate" else "MLP"),
                    exc_info=True,
                )
        for procedure, (index, _) in enumerate(down_entries):
            module = prepared_mlps[index][0]
            try:
                for warm_model in (
                    down_models0[procedure],
                    down_models1[procedure],
                ):
                    warmup = getattr(warm_model, "warmup", None)
                    if warmup is None:
                        continue
                    warmup()
                    warmed += 1
            except Exception:
                module._omlx_ane_prefill_failed = True
                disabled += 1
                logger.warning(
                    "ANE down warmup failed for procedure %d; disabling ANE "
                    "for its MLP module and continuing",
                    procedure,
                    exc_info=True,
                )
        if disabled:
            logger.warning(
                "Disabled ANE on %d of %d modules after warmup failures; "
                "they fall back to GPU",
                disabled,
                procedure_count,
            )
        if warmed:
            logger.info(
                "Warmed %d ANE procedures in %.1fs at load",
                warmed,
                time.perf_counter() - warm_start,
            )

        # When CPU sharing is on, the first dispatch additionally pays BNNS
        # setup and the first touch of the eagerly dequantized FP16 CPU rows,
        # which measured as a collapsed first request (prefill and decode).
        # One dummy chunk per shared module moves that cost to load time; the
        # merged output is discarded. Same soft-failure contract as above.
        cpu_mlps = [
            module
            for module, state, _ in prepared_mlps
            if getattr(state, "cpu_outputs", 0)
            or getattr(state, "down_cpu", None) is not None
            or getattr(getattr(state, "down_ane", None), "cpu_outputs", 0)
        ]
        cpu_gdns = [
            module
            for module, state in prepared_gdns
            if getattr(state, "cpu_outputs", 0)
        ]
        _warm_cpu_sharing_path(config.sequence_length, cpu_mlps, cpu_gdns)

    model._omlx_ane_down_prefill_count = sum(
        state.down_ane is not None for state in assigned_mlp_states
    )
    model._omlx_ane_qgate_prefill_count = len(prepared_qgates)
    if config.pipeline is not None:
        config.pipeline.attn_q_gate = any(
            not module._omlx_ane_qgate_failed for module, _ in prepared_qgates
        )

    # Return the staging buffers to the OS now that compilation and warmup
    # are done. Synchronize first so no in-flight command buffer still
    # references a cached allocation (the issue #300 recipe); this runs on
    # the MLX executor thread like the engine pool's own calls (issue #2781).
    # The native INT8 chunks are freed malloc blocks that stay resident.
    mx.synchronize()
    mx.clear_cache()
    proc_memory.release_free_malloc_memory()

    return (
        len(prepared_mlps),
        len(prepared_mlps),
        len(prepared_gdns),
        resident_program_count,
    )


def _enable_fused_down_banks(
    model: Any,
    candidates: list[Any],
    config: _AnePrefillConfig,
) -> tuple[int, int] | None:
    """Compile contiguous 32-layer dual-ANE fused SwiGLU/down banks."""
    if not config.fused_down or not config.dual_ane or not candidates:
        return None
    from omlx.custom_kernels.quant_matmul import ane as fast

    count = 0
    resident_programs = 0
    for chunk_start in range(0, len(candidates), 32):
        modules = candidates[chunk_start : chunk_start + 32]
        # Stream one gate/up/down triple at a time into the incremental
        # builders so each layer's fp32 staging arrays are released before
        # the next layer dequantizes (the issue #2781 recipe; the one-shot
        # path below kept a whole 32-layer chunk of fp32 alive at once).
        builder0 = builder1 = None
        if hasattr(fast, "ane_fused_bank_builder"):
            try:
                builder0 = fast.ane_fused_bank_builder(
                    config.sequence_length
                )
                builder1 = fast.ane_fused_bank_builder(
                    config.sequence_length
                )
            except Exception:
                builder0 = builder1 = None
        staged: list[tuple[Any, Any]] = []
        legacy_weights: list[tuple[mx.array, ...]] = []
        for module in modules:
            value = _prepare_fused_down_for_bank(module, config)
            if value is None:
                continue
            state, weights = value
            if builder0 is not None:
                mx.eval(*weights)
                builder0.add(weights[0], weights[1], weights[2])
                builder1.add(weights[3], weights[4], weights[5])
            else:
                legacy_weights.append(weights)
            staged.append((module, state))
        if not staged:
            continue
        if builder0 is not None:
            models0 = builder0.compile(1, 0, builder0.size)
            models1 = builder1.compile(2, 0, builder1.size)
        else:
            mx.eval(*[w for weights in legacy_weights for w in weights])
            models0 = fast.ane_compile_swiglu_down_bank(
                [weights[0] for weights in legacy_weights],
                [weights[1] for weights in legacy_weights],
                [weights[2] for weights in legacy_weights],
                config.sequence_length,
                1,
            )
            models1 = fast.ane_compile_swiglu_down_bank(
                [weights[3] for weights in legacy_weights],
                [weights[4] for weights in legacy_weights],
                [weights[5] for weights in legacy_weights],
                config.sequence_length,
                2,
            )
        for m0, m1 in zip(models0, models1, strict=True):
            _pair_dual_models(m0, m1)
        _warm_ane_models([*models0, *models1])
        for index, (module, state) in enumerate(staged):
            module._omlx_ane_prefill_config = config
            module._omlx_ane_fused_down_state = replace(
                state, model=models0[index], model1=models1[index]
            )
        count += len(staged)
        resident_programs += 2
        del staged, legacy_weights, builder0, builder1
        mx.clear_cache()
    if not count:
        return None
    model._omlx_ane_down_prefill_count = count
    return count, resident_programs


def _prepare_fused_down_for_bank(
    mlp: Any,
    config: _AnePrefillConfig,
) -> tuple[_FusedDownMLPState, tuple[mx.array, ...]] | None:
    """Prepare one fused MLP using the same slices in serving and tuning."""
    if not config.fused_down or not config.dual_ane:
        return None
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if any(
        int(getattr(linear, "bits", 0)) != 4
        or int(getattr(linear, "group_size", 0)) != 128
        for linear in (gate, up, down)
    ):
        return None
    hidden = int(gate.weight.shape[0])
    per_ane = (int(hidden * config.ane_down_fraction) // 128) * 128
    total_ane = 2 * per_ane
    cpu_hidden = (int(hidden * config.cpu_fraction) // 128) * 128
    gpu_start = total_ane + cpu_hidden
    if per_ane <= 0 or gpu_start >= hidden or (hidden - gpu_start) % 128:
        return None

    def dense_rows(linear: Any, start: int, stop: int) -> mx.array:
        return mx.contiguous(
            mx.dequantize(
                linear.weight[start:stop],
                linear.scales[start:stop],
                linear.biases[start:stop],
                group_size=128,
                bits=4,
            ).astype(mx.float32)
        )

    # Only columns [0:gpu_start] of the down matrix are ever consumed below
    # (down0/down1/cpu_down_weight); the GPU portion reads down.weight
    # directly, still quantized, at gate_up_weight/down_weight below.
    # Dequantizing the full matrix wasted a ~(hidden - gpu_start)-column
    # fp32 transient (~0.5GB/layer) that was computed and immediately
    # discarded. gpu_start is a multiple of 128 (per_ane/cpu_hidden are
    # both rounded down to 128 above), so slicing the packed axis at
    # gpu_start // 8 (4-bit: 8 values/int32) and gpu_start // 128 (the
    # quantization group_size) yields exactly the first gpu_start
    # unpacked columns -- same values as before, just without the wasted
    # suffix. See docs/qwen35-hardening-and-optimization.md C3.
    dense_down = mx.dequantize(
        down.weight[:, : gpu_start // 8],
        down.scales[:, : gpu_start // 128],
        down.biases[:, : gpu_start // 128],
        group_size=128,
        bits=4,
    ).astype(mx.float32)
    gate0 = dense_rows(gate, 0, per_ane)
    up0 = dense_rows(up, 0, per_ane)
    down0 = mx.contiguous(dense_down[:, :per_ane])
    gate1 = dense_rows(gate, per_ane, total_ane)
    up1 = dense_rows(up, per_ane, total_ane)
    down1 = mx.contiguous(dense_down[:, per_ane:total_ane])
    cpu_gate_up_weight = None
    cpu_down_weight = None
    if cpu_hidden:
        cpu_gate_up_weight = mx.contiguous(
            mx.concatenate(
                (
                    dense_rows(gate, total_ane, gpu_start),
                    dense_rows(up, total_ane, gpu_start),
                ),
                axis=0,
            ).astype(mx.float16)
        )
        cpu_down_weight = mx.contiguous(
            dense_down[:, total_ane:gpu_start].astype(mx.float16)
        )
    state = _FusedDownMLPState(
        model=None,
        model1=None,
        gate_up_weight=mx.contiguous(
            mx.concatenate((gate.weight[gpu_start:], up.weight[gpu_start:]), axis=0)
        ),
        gate_up_scales=mx.contiguous(
            mx.concatenate((gate.scales[gpu_start:], up.scales[gpu_start:]), axis=0)
        ),
        gate_up_biases=mx.contiguous(
            mx.concatenate((gate.biases[gpu_start:], up.biases[gpu_start:]), axis=0)
        ),
        down_weight=mx.contiguous(down.weight[:, gpu_start // 8 :]),
        down_scales=mx.contiguous(down.scales[:, gpu_start // 128 :]),
        down_biases=mx.contiguous(down.biases[:, gpu_start // 128 :]),
        cpu_gate_up_weight=cpu_gate_up_weight,
        cpu_down_weight=cpu_down_weight,
    )
    values = [
        state.gate_up_weight,
        state.gate_up_scales,
        state.gate_up_biases,
        state.down_weight,
        state.down_scales,
        state.down_biases,
        gate0,
        up0,
        down0,
        gate1,
        up1,
        down1,
    ]
    if cpu_gate_up_weight is not None and cpu_down_weight is not None:
        values.extend((cpu_gate_up_weight, cpu_down_weight))
    mx.eval(*values)
    return state, (gate0, up0, down0, gate1, up1, down1)


def _enable_fused_gdn_banks(
    model: Any,
    config: _AnePrefillConfig,
    *,
    fraction: float,
    max_layers: int,
    cpu_fraction: float,
) -> tuple[int, int] | None:
    """Compile the established dual-ANE GDN path alongside fused MLP/down."""
    if not config.dual_ane or max_layers <= 0:
        return None

    gdn_config = _AneGDNConfig(
        config.sequence_length,
        fraction,
        config.variant,
        True,
        cpu_fraction=cpu_fraction,
        cpu_threads=config.cpu_threads,
        cpu_shared_resource=config.cpu_shared_resource,
        tail_padding_min_tokens=config.tail_padding_min_tokens,
    )
    prepared: list[tuple[Any, _CombinedGDNState, mx.array, mx.array]] = []
    with _COMPILE_LOCK:
        for module in model.modules() if hasattr(model, "modules") else ():
            if len(prepared) >= max_layers:
                break
            if not _eligible_gdn(module):
                continue
            try:
                entry = _prepare_gdn_for_bank(module, gdn_config)
            except Exception:
                logger.warning(
                    "Skipping one Qwen GDN while preparing its fused-mode "
                    "ANE procedure",
                    exc_info=True,
                )
                continue
            if entry is not None:
                state, dense0, dense1 = entry
                if dense1 is None:
                    continue
                prepared.append((module, state, dense0, dense1))

        if not prepared:
            return None
        weights0 = [entry[2] for entry in prepared]
        weights1 = [entry[3] for entry in prepared]
        mx.eval(*weights0, *weights1)
        banked = _compile_dual_banks(
            weights0,
            weights1,
            config.sequence_length,
        )
        if banked is None:
            return None
        models0, models1, resident_programs = banked
        if len(models0) != len(prepared) or len(models1) != len(prepared):
            raise RuntimeError("ANE GDN bank returned an incomplete model list")
        for m0, m1 in zip(models0, models1, strict=True):
            _pair_dual_models(m0, m1)
        _warm_ane_models([*models0, *models1])
        for index, (module, state, _, _) in enumerate(prepared):
            module._omlx_ane_gdn_config = gdn_config
            module._omlx_ane_gdn_state = replace(
                state,
                model=models0[index],
                model1=models1[index],
            )
            _register_gdn_module(module)

    return len(prepared), resident_programs


def enable_qwen35_ane_prefill(
    model: Any,
    *,
    sequence_length: int = 2048,
    fraction: float = 0.53,
    variant: int = 8,
    max_layers: int = 64,
    gdn: bool = False,
    gdn_fraction: float = 0.50,
    gdn_max_layers: int = 48,
    dual_ane: bool = True,
    cpu_fraction: float = 0.0,
    cpu_down_fraction: float = 0.0,
    ane_down_fraction: float = 0.0,
    fused_down: bool = False,
    cpu_gdn_fraction: float = 0.0,
    cpu_threads: int = 8,
    cpu_shared_resource: bool = True,
    tail_padding_min_tokens: int = 0,
    install_dispatch: bool = True,
    packed_projections: bool = False,
    causal_pipeline: bool = False,
    attn_mlp_fraction: float | None = None,
    attn_q_gate: bool = False,
) -> int:
    """Enable the private ANE backend on eligible MLPs in ``model``.

    Returns the number of marked dense Qwen MLP modules. A return value of zero
    is a safe no-op for other model families and unsupported runtimes.

    With ``install_dispatch=False`` only the slices are compiled. The caller
    must then call ``install_qwen35_ane_prefill_dispatch`` before serving.
    ``packed_projections`` tells it that ``qwen35_packed_linear.pack_model``
    replaces the dense projections after this call.
    """
    if (
        sequence_length < _ANE_MIN_SEQUENCE_LENGTH
        or sequence_length % _ANE_SEQUENCE_LENGTH_ALIGNMENT
    ):
        raise ValueError(
            "ANE prefill sequence_length must be a multiple of "
            f"{_ANE_SEQUENCE_LENGTH_ALIGNMENT} >= {_ANE_MIN_SEQUENCE_LENGTH}"
        )
    if not 0.05 <= fraction <= 1.0:
        raise ValueError("ANE prefill fraction must be between 0.05 and 1.0")
    if attn_mlp_fraction is not None and not 0.05 <= attn_mlp_fraction <= 1.0:
        raise ValueError(
            "ANE Full-Attention MLP fraction must be between 0.05 and 1.0"
        )
    if max_layers < 1:
        raise ValueError("ANE prefill max_layers must be positive")
    if not 0.05 <= gdn_fraction <= 0.90:
        raise ValueError("ANE GDN prefill fraction must be between 0.05 and 0.90")
    if getattr(model, "_omlx_ane_prefill_shed", False):
        # A fresh enable supersedes a runtime shed on this object.
        model._omlx_ane_prefill_shed = False
    if gdn_max_layers < 0:
        raise ValueError("ANE GDN prefill max_layers must be non-negative")
    if not 0.0 <= cpu_fraction <= 0.25:
        raise ValueError("ANE CPU fp16 fraction must be between 0.0 and 0.25")
    if not 0.0 <= cpu_down_fraction <= 0.50:
        raise ValueError(
            "ANE CPU down-projection fraction must be between 0.0 and 0.50"
        )
    if dual_ane and not 0.0 <= ane_down_fraction <= 0.50:
        raise ValueError(
            "ANE down-projection fraction must be between 0.0 and 0.50"
        )
    if not 0.0 <= cpu_gdn_fraction <= 0.50:
        raise ValueError("ANE CPU GDN fraction must be between 0.0 and 0.50")
    if not 0 <= cpu_threads <= 64:
        raise ValueError("ANE CPU worker count must be between 0 and 64")
    if not 0 <= tail_padding_min_tokens < sequence_length:
        raise ValueError(
            "ANE tail padding threshold must be zero or less than sequence_length"
        )

    try:
        from omlx.custom_kernels.quant_matmul import ane as fast

        if not fast.ane_available():
            logger.warning("Private ANE runtime unavailable; Qwen ANE prefill skipped")
            return 0
    except Exception:
        logger.warning("ANE native extension unavailable; Qwen ANE prefill skipped")
        return 0
    if install_dispatch and not install_qwen35_ane_prefill_dispatch():
        return 0

    effective_causal_pipeline = bool(
        causal_pipeline
        and dual_ane
        and not fused_down
        and cpu_fraction <= 0
        and cpu_down_fraction <= 0
        and ane_down_fraction <= 0
        and cpu_gdn_fraction <= 0
        and hasattr(fast, "ane_fw_events_available")
        and fast.ane_fw_events_available()
        and fast.has_symbol("ane_dual_launch")
        and fast.has_symbol("ane_dual_consume")
    )
    if causal_pipeline and not effective_causal_pipeline:
        logger.warning(
            "Qwen ANE causal 2-chunk pipeline requires dual_ane without CPU/fused-down "
            "splits and firmware shared events; falling back to sequential ANE prefill"
        )
    pipeline = (
        _AneCausalPipelineConfig(sequence_length, variant)
        if effective_causal_pipeline
        else None
    )
    config = _AnePrefillConfig(
        sequence_length=sequence_length,
        fraction=fraction,
        variant=variant,
        dual_ane=dual_ane,
        cpu_fraction=cpu_fraction,
        cpu_down_fraction=cpu_down_fraction,
        cpu_threads=cpu_threads,
        cpu_shared_resource=cpu_shared_resource,
        ane_down_fraction=ane_down_fraction if dual_ane else 0.0,
        fused_down=fused_down and dual_ane,
        tail_padding_min_tokens=tail_padding_min_tokens,
        pipeline=pipeline,
        attn_mlp_fraction=attn_mlp_fraction if effective_causal_pipeline else None,
        attn_q_gate=attn_q_gate and effective_causal_pipeline,
    )
    model._omlx_ane_tail_padding_min_tokens = tail_padding_min_tokens
    model._omlx_ane_qgate_prefill_count = 0
    text_models = _find_qwen35_text_models(model)
    qwen4_models = _find_qwen4_text_models(model)
    _clear_causal_pipeline(model, [*text_models, *qwen4_models])
    if qwen4_models and pipeline is not None:
        return _enable_qwen4_causal_pipeline(model, qwen4_models, config, pipeline)
    if ane_down_fraction > 0 and not dual_ane:
        logger.warning(
            "Experimental ANE down projection currently requires dual ANE; "
            "continuing without ANE down offload"
        )
    candidates = []
    scanned_mlp = 0
    seen_candidate_ids: set[int] = set()
    # Collect backbone decoder-layer MLPs in layer order first so auxiliary
    # decode-only heads (e.g. Lightning MTP's mtp.layers[0].mlp, which
    # mlx.nn.Module.modules() visits before backbone layers) never steal a
    # slot from the 64-layer prefill backbone.
    for text_model in text_models:
        for layer in getattr(text_model, "layers", ()):
            module = getattr(layer, "mlp", None)
            if module is None or id(module) in seen_candidate_ids:
                continue
            if not all(
                hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")
            ):
                continue
            scanned_mlp += 1
            if not _eligible_pair(module):
                continue
            seen_candidate_ids.add(id(module))
            candidates.append(module)
            if len(candidates) >= max_layers:
                break
        if len(candidates) >= max_layers:
            break

    # Fall back to scanning all submodules only when no Qwen text backbone was
    # found (e.g. standalone MLP unit-test fixtures).
    if not text_models and len(candidates) < max_layers:
        modules = model.modules() if hasattr(model, "modules") else ()
        for module in modules:
            if id(module) in seen_candidate_ids:
                continue
            if not all(
                hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")
            ):
                continue
            scanned_mlp += 1
            if not _eligible_pair(module):
                continue
            seen_candidate_ids.add(id(module))
            candidates.append(module)
            if len(candidates) >= max_layers:
                break

    # Row-slice suffixes keep the checkpoint gate/up alive, so keep a copy when
    # packed projections replace those layers after this compile.
    if candidates and fast.has_symbol("ane_split_gate_up_suffix"):
        packed = packed_projections and any(
            qwen35_packed_linear.eligible(module.gate_proj) for module in candidates
        )
        config = replace(config, gpu_suffix_views=not packed)

    if not candidates:
        logger.warning(
            "Qwen ANE prefill requested but no eligible MLP layers found "
            "(%d dense MLP module(s) scanned; ANE requires affine int4/5/6/8 "
            "quantization with group_size 64 or 128)",
            scanned_mlp,
        )

    if (
        cpu_fraction > 0 or cpu_down_fraction > 0 or cpu_gdn_fraction > 0
    ) and candidates:
        gate = getattr(candidates[0], "gate_proj", None)
        if getattr(getattr(gate, "scales", None), "dtype", None) != mx.float16:
            logger.warning(
                "Qwen ANE CPU sharing requires an FP16 checkpoint clone; "
                "continuing with ANE/GPU only"
            )
            config = replace(
                config, cpu_fraction=0.0, cpu_down_fraction=0.0
            )
            cpu_gdn_fraction = 0.0
        elif cpu_shared_resource:
            if fast.cpu_shared_resource_available():
                logger.info(
                    "Qwen ANE CPU sharing using performance-aware scheduling "
                    "with %d workers",
                    cpu_threads or 8,
                )
            else:
                logger.warning(
                    "Performance-aware CPU scheduling is unavailable; "
                    "falling back to ordinary Accelerate scheduling"
                )
                config = replace(config, cpu_shared_resource=False)

    if config.fused_down:
        if config.cpu_down_fraction > 0:
            logger.warning(
                "Fused ANE MLP/down uses one CPU hidden-channel share for "
                "gate/up and partial down; ignoring the output-row CPU down "
                "fraction"
            )
            config = replace(config, cpu_down_fraction=0.0)
        fused = _enable_fused_down_banks(model, candidates, config)
        if fused is not None:
            count, resident_programs = fused
            gdn_count = 0
            if gdn:
                fused_gdn = _enable_fused_gdn_banks(
                    model,
                    config,
                    fraction=gdn_fraction,
                    max_layers=gdn_max_layers,
                    cpu_fraction=cpu_gdn_fraction,
                )
                if fused_gdn is None:
                    logger.warning(
                        "Fused ANE down mode could not compile the requested "
                        "GDN procedures; leaving GDN on GPU"
                    )
                else:
                    gdn_count, gdn_programs = fused_gdn
                    resident_programs += gdn_programs
            model._omlx_ane_mlp_prefill_count = count
            model._omlx_ane_gdn_prefill_count = gdn_count
            model._omlx_ane_dual_prefill_count = count
            model._omlx_ane_resident_program_count = resident_programs
            model._omlx_ane_procedure_count = count + gdn_count
            _warn_gdn_below_floor(
                model,
                bool(gdn and gdn_max_layers),
                gdn_count,
                gdn_fraction,
                dual_ane,
            )
            _log_gdn_recurrent_safe_cap(
                model, gdn_fraction, gdn_count, dual_ane
            )
            logger.info(
                "Eagerly compiled %d fused MLP/down and %d GDN procedures "
                "into %d "
                "instance-pinned ANE programs (sequence_length=%d, "
                "gpu_suffix=%s)",
                count,
                gdn_count,
                resident_programs,
                sequence_length,
                (
                    "NAX"
                    if fast.ane_hybrid_nax_enabled()
                    else "classic Metal"
                ),
            )
            cpu_mlps = []
            for module in candidates:
                fused_state = getattr(
                    module, "_omlx_ane_fused_down_state", None
                )
                if (
                    fused_state is not None
                    and fused_state.cpu_gate_up_weight is not None
                ):
                    cpu_mlps.append(module)
            cpu_gdns = [
                module
                for module in (
                    model.modules() if hasattr(model, "modules") else ()
                )
                if getattr(
                    getattr(module, "_omlx_ane_gdn_state", None),
                    "cpu_outputs",
                    0,
                )
            ]
            _warm_cpu_sharing_path(sequence_length, cpu_mlps, cpu_gdns)
            # Return the staging buffers to the OS; this branch skips the
            # dual-bank epilogue that normally does this (issue #2781).
            mx.synchronize()
            mx.clear_cache()
            proc_memory.release_free_malloc_memory()
            return count

    banked = _enable_dual_procedure_banks(
        model,
        candidates,
        config,
        gdn=gdn,
        gdn_fraction=gdn_fraction,
        gdn_max_layers=gdn_max_layers,
        cpu_gdn_fraction=cpu_gdn_fraction,
    )
    if banked is not None:
        count, dual_count, gdn_count, resident_programs = banked
        model._omlx_ane_mlp_prefill_count = count
        model._omlx_ane_gdn_prefill_count = gdn_count
        model._omlx_ane_dual_prefill_count = dual_count
        model._omlx_ane_resident_program_count = resident_programs
        down_count = int(getattr(model, "_omlx_ane_down_prefill_count", 0))
        qgate_count = int(getattr(model, "_omlx_ane_qgate_prefill_count", 0))
        model._omlx_ane_procedure_count = count + gdn_count + down_count + qgate_count
        if pipeline is not None and text_models and all(
            _causal_pipeline_layers_ready(text.layers, None, sequence_length)
            for text in text_models
        ):
            model._omlx_ane_causal_pipeline_config = pipeline
            for text_model in text_models:
                text_model._omlx_ane_causal_pipeline_config = pipeline
        _warn_gdn_below_floor(
            model, bool(gdn and gdn_max_layers), gdn_count, gdn_fraction, dual_ane
        )
        _log_gdn_recurrent_safe_cap(model, gdn_fraction, gdn_count, dual_ane)
        if count or gdn_count:
            logger.info(
                "Eagerly compiled %d MLP, %d GDN, and %d q_gate procedures into %d "
                "instance-pinned ANE programs (sequence_length=%d, causal_pipeline=%s)",
                count,
                gdn_count,
                qgate_count,
                resident_programs,
                sequence_length,
                model._omlx_ane_causal_pipeline_config is not None,
            )
        else:
            logger.warning(
                "Qwen ANE prefill enabled but 0 procedures were compiled; "
                "the whole model runs prefill on GPU"
            )
        return count

    count = 0
    dual_count = 0
    resident_programs = 0
    mlp_budget_exhausted = False
    compiled_models: list[Any] = []
    for module in candidates:
        requested_programs = 2 if dual_ane else 1
        if resident_programs + requested_programs > _ANE_RESIDENT_PROGRAM_LIMIT:
            mlp_budget_exhausted = True
            break
        try:
            state = _compile_pair(module, config)
        except Exception:
            module._omlx_ane_prefill_failed = True
            logger.warning(
                "Skipping one Qwen MLP after eager ANE compilation failed",
                exc_info=True,
            )
            continue
        if state is None:
            continue
        module._omlx_ane_prefill_config = config
        module._omlx_ane_prefill_state = state
        compiled_models.extend(
            (getattr(state, "model", None), getattr(state, "model1", None))
        )
        actual_programs = 2 if getattr(state, "model1", None) is not None else 1
        resident_programs += actual_programs
        dual_count += int(actual_programs == 2)
        count += 1

    gdn_count = 0
    gdn_budget_exhausted = False
    if gdn and gdn_max_layers:
        gdn_config = _AneGDNConfig(
            sequence_length,
            gdn_fraction,
            variant,
            dual_ane,
            cpu_fraction=cpu_gdn_fraction,
            cpu_threads=cpu_threads,
            cpu_shared_resource=config.cpu_shared_resource,
            tail_padding_min_tokens=config.tail_padding_min_tokens,
        )
        for module in model.modules() if hasattr(model, "modules") else ():
            if gdn_count >= gdn_max_layers:
                break
            requested_programs = 2 if dual_ane else 1
            if resident_programs + requested_programs > _ANE_RESIDENT_PROGRAM_LIMIT:
                gdn_budget_exhausted = True
                break
            if not _eligible_gdn(module):
                continue
            try:
                state = _compile_gdn(module, gdn_config)
            except Exception:
                module._omlx_ane_gdn_failed = True
                logger.warning(
                    "Skipping one Qwen GDN after eager ANE compilation failed",
                    exc_info=True,
                )
                continue
            if state is None:
                continue
            module._omlx_ane_gdn_config = gdn_config
            module._omlx_ane_gdn_state = state
            _register_gdn_module(module)
            compiled_models.extend(
                (getattr(state, "model", None), getattr(state, "model1", None))
            )
            resident_programs += 2 if getattr(state, "model1", None) is not None else 1
            gdn_count += 1
    # Per-layer programs own their I/O surfaces. Dirty them at load like the
    # banks so phys_footprint counts them before admission prices a prefill.
    _warm_ane_models([m for m in compiled_models if m is not None])
    mx.synchronize()
    mx.clear_cache()
    proc_memory.release_free_malloc_memory()
    model._omlx_ane_mlp_prefill_count = count
    model._omlx_ane_gdn_prefill_count = gdn_count
    model._omlx_ane_dual_prefill_count = dual_count
    model._omlx_ane_down_prefill_count = 0
    model._omlx_ane_resident_program_count = resident_programs
    model._omlx_ane_procedure_count = count + gdn_count
    _warn_gdn_below_floor(
        model, bool(gdn and gdn_max_layers), gdn_count, gdn_fraction, dual_ane
    )
    _log_gdn_recurrent_safe_cap(model, gdn_fraction, gdn_count, dual_ane)

    if count:
        logger.info(
            "Eagerly compiled and enabled ANE/GPU Qwen prefill on %d MLPs "
            "(sequence_length=%d, ANE fraction=%.3f, dual_ane=%s)",
            count,
            sequence_length,
            fraction,
            dual_ane,
        )
    if mlp_budget_exhausted or gdn_budget_exhausted:
        logger.info(
            "Stopped eager ANE preparation at the %d-program private-runtime "
            "budget (%d MLPs, %d dual)",
            _ANE_RESIDENT_PROGRAM_LIMIT,
            count,
            dual_count,
        )
    if gdn and gdn_max_layers and gdn_budget_exhausted:
        logger.warning(
            "ANE program budget exhausted before GDN completed; %d of %d "
            "requested GDN layers compiled and the rest stay on GPU",
            gdn_count,
            gdn_max_layers,
        )
    if gdn_count:
        logger.info(
            "Eagerly compiled and enabled ANE/GPU Qwen GDN input "
            "projections on %d layers (fraction=%.3f, dual_ane=%s)",
            gdn_count,
            gdn_fraction,
            dual_ane,
        )
    if not count and not gdn_count:
        logger.warning(
            "Qwen ANE prefill enabled but 0 procedures were compiled; "
            "the whole model runs prefill on GPU"
        )
    return count


def ane_prefill_transient_bytes(model: Any) -> int:
    """Bytes of ANE program weights for ``model``'s compiled slices.

    The ANE driver wires these outside phys_footprint while a prefill runs
    and for several seconds after (issue #2841). The fixed-shape I/O surfaces
    are resident from compile time, so phys_footprint already counts them.
    0 when no ANE slice is attached.
    """
    total = 0
    for module in model.modules() if hasattr(model, "modules") else ():
        states = []
        for state_attr in (
            "_omlx_ane_prefill_state",
            "_omlx_ane_gdn_state",
            "_omlx_ane_fused_down_state",
            "_omlx_ane_qgate_state",
            "_omlx_ane_qwen4_state",
        ):
            state = getattr(module, state_attr, None)
            if state is None:
                continue
            states.append(state)
            down_ane = getattr(state, "down_ane", None)
            if down_ane is not None:
                states.append(down_ane)
        for state in states:
            for ane_model in (state.model, getattr(state, "model1", None)):
                if ane_model is None:
                    continue
                try:
                    weight_bytes = getattr(ane_model, "weight_bytes", None)
                    if weight_bytes is None:
                        # Extensions without the counter: INT8 rows.
                        weight_bytes = int(ane_model.input_dim) * int(
                            ane_model.output_dim
                        )
                    total += int(weight_bytes)
                except (AttributeError, TypeError, ValueError):
                    continue
    return total


def qwen35_ane_prefill_status(model: Any) -> dict:
    """Return JSON-serialisable ANE prefill configuration counters."""
    pipeline = getattr(model, "_omlx_ane_causal_pipeline_config", None)
    attempted = hasattr(model, "_omlx_ane_mlp_prefill_count")
    mlp = int(getattr(model, "_omlx_ane_mlp_prefill_count", 0) or 0)
    gdn = int(getattr(model, "_omlx_ane_gdn_prefill_count", 0) or 0)
    return {
        "attempted": attempted,
        "configured": bool(mlp or gdn),
        "shed": bool(getattr(model, "_omlx_ane_prefill_shed", False)),
        "mlp_layers": mlp,
        "gdn_layers": gdn,
        "qgate_layers": int(
            getattr(model, "_omlx_ane_qgate_prefill_count", 0) or 0
        ),
        "causal_pipeline": bool(pipeline and pipeline.active),
        "dual_ane_layers": int(
            getattr(model, "_omlx_ane_dual_prefill_count", 0) or 0
        ),
        "resident_programs": int(
            getattr(model, "_omlx_ane_resident_program_count", 0) or 0
        ),
        "tail_padding_min_tokens": int(
            getattr(model, "_omlx_ane_tail_padding_min_tokens", 0) or 0
        ),
    }


def release_qwen35_ane_prefill(model: Any) -> tuple[int, int]:
    """Drop every compiled ANE prefill slice on ``model``; GPU-only from here.

    The native programs own the ANE I/O surfaces and the program weights the
    ANE driver wires during every prefill, memory a long-context prefill
    needs back once the KV cache has grown into the guard's sizing target.
    Latches every sliced module through the existing per-module
    failure flags first (so the dispatch sites fall back to stock GPU compute
    and never lazily recompile), then drops the state references and clears the
    per-module state caches that hold the same objects; the native models free
    their programs and mapped blobs when the last reference dies.
    Idempotent, and scoped to this engine instance: the next load of the
    model rebuilds the banks from its settings.

    Returns ``(modules_released, resident_programs_before)``.
    """
    modules_released = 0
    programs_before = int(
        getattr(model, "_omlx_ane_resident_program_count", 0) or 0
    )
    _clear_causal_pipeline(
        model, [*_find_qwen35_text_models(model), *_find_qwen4_text_models(model)]
    )
    for module in model.modules() if hasattr(model, "modules") else ():
        for state_attr, failed_attr in (
            ("_omlx_ane_prefill_state", "_omlx_ane_prefill_failed"),
            ("_omlx_ane_fused_down_state", "_omlx_ane_prefill_failed"),
            ("_omlx_ane_gdn_state", "_omlx_ane_gdn_failed"),
            ("_omlx_ane_qgate_state", "_omlx_ane_qgate_failed"),
            ("_omlx_ane_qwen4_state", "_omlx_ane_qwen4_failed"),
        ):
            if getattr(module, state_attr, None) is None:
                continue
            # Latch BEFORE dropping the state: the fetch sites lazily
            # recompile a missing state, and the failure flag is the one
            # switch they all check first.
            setattr(module, failed_attr, True)
            setattr(module, state_attr, None)
            modules_released += 1
        # Clear cached references too, including states no longer attached.
        # Loading has finished and the engine step loop is paused for release.
        for cache_attr in ("_omlx_ane_prefill_cache", "_omlx_ane_gdn_cache"):
            cache = getattr(module, cache_attr, None)
            if cache:
                cache.clear()
    if modules_released:
        # Zero (not delete) the status counters and set the shed marker:
        # attempted=True/configured=False alone is indistinguishable from a
        # load-time compile failure, and a shed changes serving behavior
        # until the next load.
        model._omlx_ane_prefill_shed = True
        for counter in (
            "_omlx_ane_mlp_prefill_count",
            "_omlx_ane_gdn_prefill_count",
            "_omlx_ane_qgate_prefill_count",
            "_omlx_ane_dual_prefill_count",
            "_omlx_ane_resident_program_count",
        ):
            if hasattr(model, counter):
                setattr(model, counter, 0)
    return modules_released, programs_before
