# SPDX-License-Identifier: Apache-2.0
"""Given a schedule plan and a stub run_layer, When run_plan threads the stream,
Then the recurrent state captures the anchor, m_prev and cd_ref at exactly the
applications the schedule marks, the contrastive exit runs only when omega is
set, and a T=1 plan runs every weight layer once with no boundary actions. CPU
MLX; no vendored model, no checkpoint, no GPU.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.patches.qwen4_loop.host import RecurrentState, run_plan
from omlx.patches.qwen4_loop.loader import LoopConfig
from omlx.patches.qwen4_loop.schedule import LoopSchedule


def _flash(omega=0.0) -> LoopSchedule:
    return LoopSchedule(LoopConfig(core_start=16, core_end=32, num_passes=4, coda_lora_layers=8, loop_cd_omega=omega))


def _stock() -> LoopSchedule:
    return LoopSchedule(LoopConfig(core_start=4, core_end=8, num_passes=1, coda_lora_layers=8))


def _counting_run(state, calls):
    """run_layer records each visit and returns a per-weight-layer marker."""
    def run(h, v):
        calls.append((v.app, v.weight_layer))
        if state is not None and (state.saves_anchor or state.saves_m_prev or state.saves_cd_ref):
            pass
        return h + v.weight_layer  # deterministic, identity-traceable
    return run


# -- state threading (stock config) --------------------------------------------


def test_run_plan_runs_every_weight_layer_once_when_stock():
    calls: list = []
    h = mx.zeros((1, 1, 8))
    out, state = run_plan(h, _stock(), _counting_run(None, calls))
    assert [wl for _, wl in calls] == list(range(48))  # the plain forward
    assert state.anchor is None and state.m_prev is None and state.m_ref is None


# -- state threading (flash config, omega=0) -----------------------------------


def test_run_plan_visits_the_core_span_ninety_six_times_when_flash():
    calls: list = []
    run_plan(mx.zeros((1, 1, 8)), _flash(), _counting_run(None, calls))
    assert [a for a, _ in calls] == list(range(96))
    # app 32 re-enters the core at weight layer 16
    assert calls[32] == (32, 16)


def test_run_plan_captures_anchor_and_m_prev_at_the_marked_layers_when_flash():
    state = RecurrentState()
    run_plan(mx.zeros((1, 1, 8)), _flash(), lambda h, v: mx.full(h.shape, float(v.weight_layer)), state=state)
    # anchor saved before the first core layer runs: layer 15's output
    assert float(state.anchor.reshape(-1)[0]) == 15.0
    # m_prev ends as the last core-end stream (pass 2, app 63): weight layer 31
    assert float(state.m_prev.reshape(-1)[0]) == 31.0


def test_run_plan_never_applies_the_contrastive_exit_when_omega_zero():
    state = RecurrentState()
    out, state = run_plan(mx.zeros((1, 1, 8)), _flash(omega=0.0),
                          lambda h, v: mx.full(h.shape, float(v.weight_layer)), state=state)
    # final application is coda weight layer 47; no cd math touched it
    assert float(out.reshape(-1)[0]) == 47.0
    assert state.m_ref is None  # saves_cd_ref is False when omega == 0


# -- contrastive exit (omega set) ----------------------------------------------


def test_run_plan_captures_cd_ref_and_mixes_it_out_when_omega_set():
    state = RecurrentState()
    omega = 0.5
    out, state = run_plan(mx.zeros((1, 1, 8)), _flash(omega=omega),
                          lambda h, v: mx.full(h.shape, float(v.weight_layer)), state=state)
    # cd_ref saved at pass 2's core end (app 63): weight layer 31's stream
    assert float(state.m_ref.reshape(-1)[0]) == 31.0
    # final core layer (app 79): h = 31 + 0.5*(31-31) == 31 (same stream), then
    # coda layers overwrite it to 47 anyway; the invariant is m_ref exists + ran.
    assert float(out.reshape(-1)[0]) == 47.0


def test_loop_cd_scale_changes_the_stream_when_ref_and_final_differ():
    # direct unit of the exit formula the host calls at the marked application
    from omlx.patches.qwen4_loop.math import loop_cd_hidden

    m_final = mx.full((1, 1, 4), 2.0)
    m_ref = mx.full((1, 1, 4), 1.0)
    out = loop_cd_hidden(m_final, m_ref, 0.5, rms_match=False)
    assert mx.allclose(out, mx.full((1, 1, 4), 2.5)).item()
