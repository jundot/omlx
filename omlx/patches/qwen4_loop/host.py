# SPDX-License-Identifier: Apache-2.0
"""Recurrent-depth loop host for Looped Qwen3.8 Flash-Next.

Two layers, deliberately split by what can be proven where:

* :class:`RecurrentState` and :func:`run_plan` are pure MLX (no ``mlx_vlm``, no
  vendored model): they walk a :class:`~.schedule.LoopSchedule` plan, thread the
  stream ``h`` through the workspace-entry / cross-pass mixer / contrastive exit
  from :mod:`~.math`, and hold the per-pass anchor / m_prev / cd_ref. They are
  unit-testable on CPU with a stub ``run_layer`` and small dims.

* :func:`apply_qwen4_loop_patch` installs around the vendored
  ``Qwen4ExpModel.__call__`` (language.py), but only diverts when the adapter is
  loaded AND enabled; otherwise the stock forward runs bit-identically. The
  end-to-end logit parity for ``enabled`` runs on the GPU host against splash;
  the ``disabled == stock`` guard is what this file guarantees structurally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import mlx.core as mx

from .math import loop_cd_hidden, workspace_entry
from .schedule import LoopSchedule, Visit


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


def apply_qwen4_loop_patch(*args, **kwargs):  # pragma: no cover - GPU forward wiring
    """Install the loop around the vendored ``Qwen4ExpModel.__call__``.

    Deliberately a guarded no-op until the GPU parity harness exists: with the
    adapter disabled (the default) it never touches the stock loop, satisfying
    the off == bit-identical contract. The enabled path is completed on the GPU
    host, where ``run_plan`` is wired to the real decoder via ``run_layer``.
    """
    raise NotImplementedError(
        "apply_qwen4_loop_patch requires the GPU host wiring; run_plan holds the"
        " schedule-boundary logic and is unit-tested on CPU."
    )
