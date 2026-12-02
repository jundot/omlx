# SPDX-License-Identifier: Apache-2.0
"""Recurrent-depth loop host for Looped Qwen3.8 Flash-Next.

Two layers, deliberately split by what can be proven where:

* :class:`RecurrentState` and :func:`run_plan` are pure MLX (no ``mlx_vlm``, no
  vendored model): they walk a :class:`~.schedule.LoopSchedule` plan, thread the
  stream ``h`` through the workspace-entry / cross-pass mixer / contrastive exit
  from :mod:`~.math`, and hold the per-pass anchor / m_prev / cd_ref. They are
  unit-testable on CPU with a stub ``run_layer`` and small dims.

* :func:`apply_qwen4_loop_adapter` runs at model load, mirrors ``apply_loopcd``,
  and loads plus validates the adapter for a ``qwen4_exp`` model. It records the
  adapter on the model but does not yet divert the vendored
  ``Qwen4ExpModel.__call__``, so the stock forward still runs bit-identically.
  Diverting the forward is the GPU-parity step; the ``disabled == stock`` guard
  is what this file guarantees structurally.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import mlx.core as mx

from .math import loop_cd_hidden, workspace_entry
from .schedule import LoopSchedule, Visit

logger = logging.getLogger(__name__)


@dataclass
class RecurrentState:
    """Per-run buffers the loop threads between applications.

    ``anchor`` is the last prelude stream (workspace reference), ``m_prev`` the
    previous pass's core-end stream (cross-pass mixer input), ``m_ref`` the
    contrastive-exit reference. Each is ``[B, L, W]`` (or the HC stream). They
    start ``None``; the host sets them at the boundary visits the schedule marks.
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
    if pass_delta is not None and v.pass_index < pass_delta.shape[0]:
        value = value + pass_delta[v.pass_index].astype(mx.float32)
    if rem_delta is not None and v.rem_index < rem_delta.shape[0]:
        value = value + rem_delta[v.rem_index].astype(mx.float32)
    return value


def run_plan(
    h: mx.array,
    schedule: LoopSchedule,
    run_layer: Callable[[mx.array, Visit], mx.array],
    *,
    workspace: Optional[dict] = None,
    state: Optional[RecurrentState] = None,
    omega: Optional[float] = None,
) -> tuple[mx.array, RecurrentState]:
    """Thread ``h`` through the plan; ``run_layer(h, visit)`` applies one weight layer.

    The host holds the schedule-driven boundary math the schedule guarantees
    (workspace entry, anchor, m_prev, cd_ref, contrastive exit); ``run_layer`` is
    the model's own weight application (a stub in tests, the vendored decoder in
    the forward). ``workspace`` supplies the entry tensors from
    :meth:`~.materialize.LoopAdapterWeights`. ``omega`` defaults to the config's.
    The cross-pass mixer and per-application LoRA fold are wired in the GPU host
    (their math is :func:`~.math.cross_pass_mixer` and :meth:`CoreLoRA.b_eff`).
    """
    state = state or RecurrentState()
    omega = schedule.config.loop_cd_omega if omega is None else omega

    for v in schedule.plan():
        if v.workspace_entry and workspace is not None:
            gs = _gate(workspace, "g_state_base", workspace.get("g_state_pass"), workspace.get("g_state_rem"), v)
            gm = _gate(workspace, "g_mix_base", workspace.get("g_mix_pass"), workspace.get("g_mix_rem"), v)
            h = workspace_entry(
                h, state.m_prev if state.m_prev is not None else h,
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


def model_is_qwen4_exp(model) -> bool:
    """The qwen4_exp family as oMLX sees it on a loaded mlx-vlm model."""
    language_model = getattr(model, "language_model", None) or model
    args = getattr(language_model, "args", None) or getattr(language_model, "config", None)
    model_type = getattr(args, "model_type", None) or getattr(language_model, "model_type", None)
    return str(model_type).lower() == "qwen4_exp"


def apply_qwen4_loop_adapter(model, settings) -> None:  # pragma: no cover - needs a model + checkpoint
    """Activate the loop adapter for a qwen4_exp load, mirroring ``apply_loopcd``.

    Inert unless ``loop_adapter_enabled`` is set for a qwen4_exp model with a
    path. When active it loads and validates the adapter (:func:`build_adapter_weights`
    + :class:`LoopSchedule`.valid()) and records it on the model, but does NOT
    yet divert the forward — that wiring is the GPU-parity step in
    loopedSplash.md. So the model still runs the stock forward bit-identically
    while the enabled path proves the offline pipeline on the real checkpoint.
    """
    request = resolve_loop_adapter_request(
        enabled=getattr(settings, "loop_adapter_enabled", False),
        path=getattr(settings, "loop_adapter_path", None),
        model_type=getattr(getattr(model, "language_model", None) or model, "model_type", None)
        or getattr(getattr(model, "args", None), "model_type", None),
    )
    if request is None:
        return
    if not model_is_qwen4_exp(model):
        logger.warning("loop_adapter_enabled but not a qwen4_exp model; using stock forward")
        return
    from .loader import load_loop_config
    from .materialize import build_adapter_weights
    from .schedule import LoopSchedule
    from pathlib import Path

    ckpt_dir = Path(request.path)
    config = load_loop_config(ckpt_dir / "ckpt_final.json")
    schedule = LoopSchedule(config)
    if not schedule.valid():
        raise ValueError(f"loop adapter {request.path} yields an invalid schedule: {config}")
    weights = build_adapter_weights(ckpt_dir / "ckpt_final.safetensors", config)
    model._omlx_loop_adapter = (config, schedule, weights)
    logger.info(
        "loop adapter loaded from %s (T=%d, core %d..%d, %d applications); forward wiring pending, running stock forward",
        request.path, config.num_passes, config.core_start, config.core_end, schedule.applications,
    )
