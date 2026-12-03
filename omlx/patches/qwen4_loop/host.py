# SPDX-License-Identifier: Apache-2.0
"""Recurrent-depth loop host for Looped Qwen3.8 Flash-Next.

Two layers, deliberately split by what can be proven where:

* :class:`LoopState` and :func:`run_plan` are pure MLX (no ``mlx_vlm``, no
  vendored model): they walk a :class:`~.schedule.LoopSchedule` plan, thread the
  stream ``h`` through the workspace-entry / cross-pass mixer / contrastive exit
  from :mod:`~.math`, and hold the per-pass anchor / m_prev / cd_ref. They are
  unit-testable on CPU with a stub ``run_layer`` and small dims.

* :func:`apply_qwen4_loop_adapter` runs at model load, mirrors ``apply_loopcd``,
  and loads plus validates the adapter for a ``qwen4_exp`` model, then installs
  :func:`~.forward_patch.apply_qwen4_loop_patch` so the model's transformer trunk
  runs the plan. Inert loads never reach the patch, and a patched model whose
  adapter is absent runs the stock trunk untouched -- that pair is the on/off
  contract: disabled output is bit-identical, and T=1 plans are the 48 stock
  applications with no adapter math.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import mlx.core as mx

from .math import loop_cd_hidden, workspace_entry
from .schedule import LoopSchedule, Visit

logger = logging.getLogger(__name__)


@dataclass
class LoopState:
    """The streams the loop threads between applications.

    ``anchor`` is the last prelude stream (the workspace entry's reference),
    ``m_prev`` the previous pass's core-end stream (the workspace entry's other
    input and the cross-pass mixer's), ``m_ref`` the contrastive-exit reference.
    Each is ``[B, L, hc_count*hidden]``. They start ``None``; the schedule marks
    exactly where each is written, ahead of its first read.
    """

    anchor: Optional[mx.array] = None
    m_prev: Optional[mx.array] = None
    m_ref: Optional[mx.array] = None


def _gate(ws: dict, base: str, pass_delta: Optional[mx.array], rem_delta: Optional[mx.array], v: Visit) -> mx.array:
    """Combine a workspace/mixer gate: ``base + pass_delta[pass] + rem_delta[rem]``.

    Rows are clamped to the delta height (same as ``fold_b_eff``'s ``clamp_slot``)
    so an out-of-range pass never indexes out of bounds.
    """
    value = ws[base].astype(mx.float32)
    if pass_delta is not None and v.gate_row_index < pass_delta.shape[0]:
        value = value + pass_delta[v.gate_row_index].astype(mx.float32)
    if rem_delta is not None and v.rem_index < rem_delta.shape[0]:
        value = value + rem_delta[v.rem_index].astype(mx.float32)
    return value


def run_plan(
    h: mx.array,
    schedule: LoopSchedule,
    run_layer: Callable[[mx.array, Visit], mx.array],
    *,
    workspace: Optional[dict] = None,
    state: Optional[LoopState] = None,
    omega: Optional[float] = None,
) -> tuple[mx.array, LoopState]:
    """Thread ``h`` through the plan; ``run_layer(h, visit)`` applies one weight layer.

    The host holds the schedule-driven boundary math the schedule guarantees
    (workspace entry, anchor, m_prev, cd_ref, contrastive exit); ``run_layer`` is
    the model's own weight application (a stub in tests, the vendored decoder in
    the forward). ``workspace`` supplies the entry tensors from
    :meth:`~.materialize.LoopAdapterWeights`. ``omega`` defaults to the config's.
    The cross-pass mixer and per-application LoRA fold are wired in the GPU host
    (their math is :func:`~.math.cross_pass_mixer` and :meth:`CoreLoRA.b_eff`).
    """
    state = state or LoopState()
    omega = schedule.config.loop_cd_omega if omega is None else omega

    for v in schedule.plan():
        if v.workspace_entry and workspace is not None:
            # The reference folds g_state through tanh and g_mix raw
            # (LoopedQwen4Exp.cpp:219-221).
            gs = mx.tanh(_gate(workspace, "g_state_base", workspace.get("g_state_pass"), workspace.get("g_state_rem"), v))
            gm = _gate(workspace, "g_mix_base", workspace.get("g_mix_pass"), workspace.get("g_mix_rem"), v)
            h = workspace_entry(
                state.anchor, state.m_prev,
                workspace["norm_s.weight"], workspace["norm_a.weight"],
                workspace["entry_a"], workspace["entry_b"], gs, gm,
            )

        h = run_layer(h, v)

        # The boundary saves record the *output* stream of the marked
        # application, so they run after run_layer; the workspace entry
        # replaces the stream *before* the core layer runs, so it stays above.
        if v.saves_anchor:
            state.anchor = h
        if v.saves_m_prev:
            state.m_prev = h
        if v.saves_cd_ref:
            state.m_ref = h
        if v.runs_loop_cd and state.m_ref is not None:
            h = loop_cd_hidden(h, state.m_ref, omega, rms_match=schedule.config.loop_cd_rms_match)

    return h, state


@dataclass(frozen=True)
class LoopAdapterRequest:
    """A validated request to activate the loop adapter for one model load."""

    path: str
    enabled: bool


def resolve_loop_adapter_request(
    *, enabled: object, path: object, model_type: object
) -> Optional[LoopAdapterRequest]:
    """Pure decision: activate only when enabled, the family is qwen4_exp, and a
    path is set. Any other combination is inert (the stock forward runs).

    Kept separate from :func:`apply_qwen4_loop_adapter` so the whole rule is
    unit-testable without a model. Mirrors the loopcd guard (flag first, then a
    family/type check, then a required path).
    """
    if not bool(enabled):
        return None
    if str(model_type).lower() != "qwen4_exp":
        return None
    if not path or not str(path).strip():
        return None
    return LoopAdapterRequest(path=str(path), enabled=True)


_MODEL_TYPE = "qwen4_exp"


def model_is_qwen4_exp(model) -> bool:
    """The qwen4_exp family as oMLX sees it on a loaded mlx-vlm model.

    ``Qwen4ExpModel.args`` is the checkpoint's ``text_config``, whose own
    ``model_type`` is ``qwen4_exp_text``, so the family is the prefix the trunk's
    own config types share and either of the two types a load can carry.
    """
    language_model = getattr(model, "language_model", None) or model
    args = getattr(language_model, "args", None) or getattr(language_model, "config", None)
    model_type = getattr(args, "model_type", None) or getattr(language_model, "model_type", None)
    return str(model_type).lower().startswith(_MODEL_TYPE)


def apply_qwen4_loop_adapter(model, settings) -> None:
    """Activate the loop adapter for a qwen4_exp load, mirroring ``apply_loopcd``.

    Inert unless ``loop_adapter_enabled`` is set for a qwen4_exp model with a
    path. When active it loads and validates the adapter
    (:func:`~.materialize.build_adapter_weights` plus
    :class:`~.schedule.LoopSchedule`.valid()), records it on the model, and
    installs both patches: the trunk diversion and the projection LoRA wrappers.
    An inert load installs neither, so it runs the stock forward bit-identically.
    """
    enabled = bool(getattr(settings, "loop_adapter_enabled", False))
    is_qwen4_exp = model_is_qwen4_exp(model)
    if enabled and not is_qwen4_exp:
        logger.warning("loop_adapter_enabled but not a qwen4_exp model; using stock forward")
    request = resolve_loop_adapter_request(
        enabled=enabled,
        path=getattr(settings, "loop_adapter_path", None),
        model_type=_MODEL_TYPE if is_qwen4_exp else None,
    )
    if request is None:
        return
    from .forward_patch import apply_qwen4_loop_patch, attach_loop_adapter
    from .loader import load_loop_config
    from .lora_patch import apply_qwen4_lora_patch, check_slot_widths
    from .materialize import build_adapter_weights
    from .schedule import LoopSchedule

    # The setting accepts the checkpoint directory or the weights file itself;
    # ckpt_final.json always sits next to the weights.
    weights_path = Path(request.path)
    if not weights_path.is_file():
        weights_path = weights_path / "ckpt_final.safetensors"
    ckpt_dir = weights_path.parent
    config = load_loop_config(ckpt_dir / "ckpt_final.json")
    schedule = LoopSchedule(config)
    if not schedule.valid():
        raise ValueError(f"loop adapter {request.path} yields an invalid schedule: {config}")
    weights = build_adapter_weights(weights_path, config)
    language_model = getattr(model, "language_model", model)
    trunk = getattr(language_model, "model", model)
    for step, slot in weights.core_loras.items():
        check_slot_widths(trunk.layers[schedule.core_start + step], slot)
    for coda_index, slot in weights.coda_loras.items():
        check_slot_widths(trunk.layers[schedule.core_end + coda_index], slot)
    attach_loop_adapter(trunk, config, schedule, weights)
    apply_qwen4_loop_patch()
    apply_qwen4_lora_patch(trunk)
    logger.info(
        "loop adapter loaded from %s (T=%d, core %d..%d, %d applications); forward diverted to the loop host",
        request.path, config.num_passes, config.core_start, config.core_end, schedule.applications,
    )
