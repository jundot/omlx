# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the adaptive MTP draft-depth controller.

The controller scores each depth as expected committed tokens over measured
cycle cost and keeps every per-depth cost estimate FRESH via bidirectional,
staleness-directed, duty-bounded probes — no hand-tuned per-chip / per-model
decision constant. These tests exercise the host-side logic in isolation
(no MLX / GPU): warmup measurement, self-calibrated marginal cost, the
wall-time cost EMA and spike guard, bidirectional rival probing (the fix for
the stale-cost depth lock), staleness-directed exploration, and the probe
duty bound on heavy models.
"""

import math
import random
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.mlx_lm_mtp.batch_generator import _DepthController
from omlx.speculative.dflash import depth as draft_depth
from omlx.speculative.dflash.depth import (
    AcceptanceRates,
    ConfidenceSizer,
    DepthStats,
    DraftDepthController,
    SizerStats,
)


def _simulate(controller, cycles, p_by_depth, ms_by_depth, seed=0):
    """Drive the controller like the real loop: draft ``cur``, observe outcome."""
    rng = random.Random(seed)
    for _ in range(cycles):
        depth = controller.cur
        accepted = 0
        for j in range(depth):
            if rng.random() < p_by_depth[j]:
                accepted += 1
            else:
                break
        controller.observe(depth, accepted, ms_by_depth[depth])
    return controller


def test_observe_signature_is_three_positional():
    # Guards the call site batch_generator.py: controller.observe(k, m, ms).
    c = _DepthController(2)
    c.observe(2, 1, 12.5)
    assert c.cycles == 1


def test_warmup_measures_every_depth_once():
    c = _DepthController(3)
    assert c.cur == 3  # sweep walks 3 -> 2 -> 1 -> 0,0,0 (plain-step baseline)
    c.observe(3, 3, 30.0)
    assert c.cur == 2
    c.observe(2, 2, 20.0)
    assert c.cur == 1
    c.observe(1, 1, 10.0)
    assert c.cur == 0
    # Three plain cycles measure the exit baseline; the fastest sample wins
    # (first-run shape warmup inflates the early ones).
    c.observe(0, 0, 14.0)
    assert c.cur == 0
    c.observe(0, 0, 8.5)
    assert c.cur == 0
    c.observe(0, 0, 9.0)
    assert c.t == {0: 8.5, 1: 10.0, 2: 20.0, 3: 30.0}
    assert c._warmup == []


def test_marginal_est_uses_measured_slope_not_prior():
    c = _DepthController(3, marginal_ms=7.0)
    assert c._marginal_est() == 7.0  # fallback prior before two depths measured
    c.t = {1: 10.0, 2: 40.0, 3: 70.0}
    assert math.isclose(c._marginal_est(), 30.0, rel_tol=1e-9)
    c.t = {1: 10.0, 3: 70.0}
    assert math.isclose(c._t_est(2), 10.0 + 30.0 * 1, rel_tol=1e-9)


def test_time_alpha_horizon_is_wall_clock():
    c = _DepthController(2)
    assert math.isclose(c._time_alpha(c.TAU_MS), 1.0 - math.exp(-1.0), rel_tol=1e-9)
    assert c._time_alpha(80.0) > c._time_alpha(8.0)
    assert c._time_alpha(0.0) == 0.0


def test_spike_guard_damps_one_off_outlier():
    c = _DepthController(2)
    c.t[2] = 20.0
    c._update_time(2, 200.0)  # a 10x spike must not drag the estimate near 200
    assert c.t[2] < 60.0


def test_expensive_extra_verify_settles_at_depth_1():
    # MoE on a bandwidth-limited chip (M4 Max analog): depth-2 nearly doubles
    # the cycle cost at low d2 acceptance, so even starting deep it drops to 1.
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.8, 0.25]
    c.t = {1: 10.0, 2: 19.0}
    c.cur = 2
    assert c._score(1) > c._score(2)
    assert c._best() == 1


def test_cheap_extra_verify_keeps_depth_2():
    # High-bandwidth chip (M3 Ultra analog) with a genuine depth-2 win: cheap
    # extra verify and high d2 acceptance -> the measured score keeps depth 2
    # (no shallow bias suppressing a real deep win — the GLM case).
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.85, 0.7]
    c.t = {1: 10.0, 2: 10.5}
    c.cur = 1
    assert c._best() == 2


def test_exact_tie_does_not_move_deeper():
    # On an exact score tie, hysteresis + the strict '>' shallow-to-deep scan
    # keep the current (shallow) depth: no churn, no drift deeper.
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.5, 0.0]
    c.t = {1: 10.0, 2: 10.0}
    c.cur = 1
    assert math.isclose(c._score(1), c._score(2), rel_tol=1e-12)
    assert c._best() == 1


def test_best_rival_is_bidirectional():
    # Sitting DEEP with a shallower rival within PROBE_MARGIN: the rival probe
    # must target the shallower depth — this is what breaks the depth-2 lock
    # (stale-high t[1] can only be corrected by re-running depth 1).
    c = _DepthController(2)
    c._warmup = []
    c.cur = 2
    c.p = [0.8, 0.5]
    c.t = {1: 11.0, 2: 12.0}  # t[1] stale-high; scores land within the margin
    assert c._score(2) >= c._score(1)  # cur currently looks better...
    assert c._best_rival() == 1  # ...but depth 1 is worth re-measuring

    # And a clearly-worse rival is not probed (no probe tax).
    c2 = _DepthController(2)
    c2._warmup = []
    c2.cur = 1
    c2.p = [0.8, 0.1]
    c2.t = {1: 10.0, 2: 19.0}
    assert c2._best_rival() is None


def test_most_stale_prefers_unmeasured_then_oldest():
    c = _DepthController(3)
    c._warmup = []
    c.cur = 1
    c.t_age = {1: 0.0, 2: 500.0}  # depth 3 never measured -> infinitely stale
    assert c._most_stale() == 3
    # Baseline measured (the realistic post-seed state): oldest depth wins.
    c.t_age = {0: 100.0, 1: 0.0, 2: 900.0, 3: 200.0}
    assert c._most_stale() == 2
    # An unmeasured baseline outranks any finite age (discovery path).
    c.t_age = {1: 0.0, 2: 900.0, 3: 200.0}
    assert c._most_stale() == 0


def test_stale_lock_is_broken_by_repeated_probes():
    # Reproduce the measured failure: warmup right after prefill measures t[1]
    # inflated (11ms vs true 10ms), the controller settles at depth 2, and
    # without bidirectional probes t[1] would never refresh (the depth-2 lock).
    # With rival probes re-running depth 1 every ~1s, the slow EMA converges
    # over a few bursts and the lock breaks.
    c = _DepthController(2)
    c._warmup = []
    c.cur = 2
    c.p = [0.8, 0.3]
    c.t = {0: 8.0, 1: 11.0, 2: 12.0}  # baseline measured, not competitive here  # stale-high t[1] hides depth 1's advantage
    c.t_age = {0: 0.0, 1: 0.0, 2: 0.0}
    assert c._best() == 2  # locked on the stale estimate
    # Drive real cycles: depth 2 truly costs 12ms, depth 1 truly costs 10ms.
    _simulate(c, 1500, p_by_depth=[0.8, 0.3], ms_by_depth={0: 8.0, 1: 10.0, 2: 12.0})
    assert c.t[1] < 10.5  # repeated probes converged t[1] toward the truth
    assert c._best() == 1  # lock broken


def test_probe_duty_bound_scales_period_on_heavy_models():
    # On a 100ms-cycle model, a 1s cadence would spend ~40% of cycles probing
    # (4-cycle burst every 10 cycles). The duty bound stretches the period so
    # probes stay under ~PROBE_DUTY of cycles.
    c = _DepthController(2)
    c._warmup = []
    c.cur = 1
    c.p = [0.8, 0.25]  # rival within PROBE_MARGIN but below HYSTERESIS
    c.t = {1: 100.0, 2: 110.0}
    c.t_age = {1: 0.0, 2: 0.0}
    c._ms_probe = c.PROBE_PERIOD_MS + 1.0  # past the light-model cadence...
    c.observe(1, 1, 100.0)
    assert c.probe_left == 0  # ...but under the duty-bounded period: no probe
    assert c.cur == 1
    # Past the duty-bounded period the rival probe fires.
    c._ms_probe = c.PROBE_LEN * 100.0 / c.PROBE_DUTY + 1.0
    c.observe(1, 1, 100.0)
    assert c.probe_left == c.PROBE_LEN
    assert c.cur == 2


def test_uncertain_rival_gets_probed_after_wall_clock_period():
    c = _DepthController(2)
    c._warmup = []
    c.probe_left = 0
    c.p = [0.85, 0.5]
    c.t = {1: 10.0, 2: 13.0}
    c.t_age = {1: 0.0, 2: 0.0}
    c.cur = 1
    c._ms_probe = c.PROBE_PERIOD_MS - 100.0
    c.observe(1, 1, 10.0)  # under the period -> no probe yet
    assert c.probe_left == 0
    assert c.cur == 1
    c._ms_probe = c.PROBE_PERIOD_MS - 5.0
    c.observe(1, 1, 10.0)  # crosses the period while rival is close -> probe
    assert c.probe_left == c.PROBE_LEN
    assert c.cur == 2


def test_exploration_probe_targets_most_stale_depth():
    # When the exploration clock lapses, the probe goes to the most-stale
    # depth even if it is not a close rival (bounded staleness for all depths).
    c = _DepthController(3)
    c._warmup = []
    c.probe_left = 0
    c.cur = 1
    c.p = [0.9, 0.1, 0.1]  # depths 2/3 score far below depth 1
    c.t = {0: 7.0, 1: 10.0, 2: 30.0, 3: 50.0}  # baseline measured, not stale
    c.t_age = {0: 50.0, 1: 0.0, 2: 100.0, 3: 9000.0}
    assert c._best_rival() is None  # no close rival
    c._ms_probe = c.PROBE_PERIOD_MS + 1.0
    c._ms_explore = c.PROBE_PERIOD_MAX_MS + 1.0
    c.observe(1, 1, 10.0)
    assert c.probe_left == c.PROBE_LEN
    assert c.cur == 3  # the never/least-recently measured depth


def test_probe_burst_completes_and_resets_cadence():
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.85, 0.55]
    c.t = {1: 10.0, 2: 11.5}
    c.cur = 2
    c.probe_left = c.PROBE_LEN
    for _ in range(c.PROBE_LEN):
        c.observe(2, 1, 11.5)
    assert c.probe_left == 0
    assert c._ms_probe == 0.0


def test_expensive_extra_verify_settles_at_depth_1_end_to_end():
    # Baseline (depth 0) is measured by the warmup tail but stays clearly
    # non-competitive at 80% acceptance, so the run settles at depth 1.
    c = _DepthController(2)
    _simulate(c, 200, p_by_depth=[0.8, 0.25], ms_by_depth={0: 8.0, 1: 10.0, 2: 19.0})
    assert c._best() == 1


def test_max_depth_one_is_inert():
    c = _DepthController(1)
    _simulate(c, 40, p_by_depth=[0.9], ms_by_depth={1: 10.0})
    assert c.cur == 1
    assert c._best() == 1


# ---------------------------------------------------------------------------
# Depth 0 — the no-speculation escape hatch.
# ---------------------------------------------------------------------------


def _simulate_with_zero(controller, cycles, p_by_depth, ms_by_depth, seed=0):
    """Like _simulate, but honors depth-0 selections (no drafts, base cost)."""
    rng = random.Random(seed)
    picks = []
    for _ in range(cycles):
        depth = controller.cur
        picks.append(depth)
        accepted = 0
        for j in range(depth):
            if rng.random() < p_by_depth[j]:
                accepted += 1
            else:
                break
        controller.observe(depth, accepted, ms_by_depth[depth])
    return picks


def test_zero_not_selectable_without_measurement():
    # Extrapolated baselines must never park the sequence — only a measured
    # (or seeded) t[0] makes depth 0 selectable.
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.1, 0.1]
    c.t = {1: 20.0, 2: 22.0}
    c.cur = 1
    assert 0 not in c._select_candidates()
    assert c._best() >= 1


def test_unmeasured_zero_is_most_stale_probe_target():
    # Discovery path without a post-init seed: the staleness explorer sees
    # the unmeasured baseline as infinitely stale and probes it (a probe of
    # depth 0 is just a plain decode step, so it is always safe).
    c = _DepthController(2)
    c._warmup = []
    c.t = {1: 10.0, 2: 12.0}
    c.t_age = {1: 0.0, 2: 50.0}
    c.cur = 1
    assert c._most_stale() == 0


def test_observe_zero_updates_base_cost_only():
    c = _DepthController(2)
    c._warmup = []
    c.p = [0.5, 0.5]
    c.t = {1: 20.0, 2: 22.0}
    c.cur = 1
    p_before = list(c.p)
    c.observe(0, 0, 10.0)
    assert c.t[0] == 10.0
    assert c.t[1] == 20.0 and c.t[2] == 22.0
    assert c.p == p_before  # no acceptance evidence from a plain step


def test_parks_at_zero_when_every_depth_loses():
    # gemma4 26B story/16k analog: baseline 11.5 ms/token, the L=1->2 verify
    # step makes even depth 1 cost ~26 ms at ~55% acceptance. Every
    # speculative depth scores below the plain step, so the controller must
    # park at 0 for the bulk of the run (probe bursts excepted).
    c = _DepthController(3)
    picks = _simulate_with_zero(
        c,
        300,
        p_by_depth=[0.55, 0.5, 0.45],
        ms_by_depth={0: 11.5, 1: 26.0, 2: 27.5, 3: 29.0},
    )
    parked = sum(1 for d in picks[50:] if d == 0)
    assert parked / len(picks[50:]) > 0.7
    assert c._best() == 0


def test_reenters_speculation_when_content_turns_predictable():
    # Park first (story analog), then flip the content to code-like accept
    # rates: rival probes re-measure the speculative depths, acceptance
    # evidence refreshes, and the controller must leave depth 0.
    c = _DepthController(3)
    _simulate_with_zero(
        c,
        200,
        p_by_depth=[0.55, 0.5, 0.45],
        ms_by_depth={0: 11.5, 1: 26.0, 2: 27.5, 3: 29.0},
        seed=1,
    )
    picks = _simulate_with_zero(
        c,
        600,
        p_by_depth=[0.95, 0.92, 0.9],
        ms_by_depth={0: 11.5, 1: 13.0, 2: 14.0, 3: 15.0},
        seed=2,
    )
    tail = picks[-100:]
    speculative = sum(1 for d in tail if d >= 1)
    assert speculative / len(tail) > 0.7
    assert c._best() >= 1


def test_high_accept_workload_never_parks():
    # code/4k analog: speculation clearly wins; the escape hatch must not
    # tax it (depth 0 may appear only inside rare probe bursts).
    c = _DepthController(3)
    picks = _simulate_with_zero(
        c,
        300,
        p_by_depth=[0.9, 0.85, 0.8],
        ms_by_depth={0: 10.0, 1: 12.0, 2: 13.0, 3: 14.5},
    )
    zero_share = sum(1 for d in picks[20:] if d == 0) / len(picks[20:])
    assert zero_share < 0.2
    assert c._best() >= 1



def test_losing_speculation_builds_exit_streak():
    # story/4k analog: best speculative score sits between 1.0x and
    # EXIT_MARGIN of the taxed baseline — locally "fine", globally losing
    # to the pipelined standard step. The streak must build toward exit.
    c = _DepthController(3)
    picks = _simulate_with_zero(
        c,
        60,
        p_by_depth=[0.6, 0.5, 0.4],
        ms_by_depth={0: 12.0, 1: 20.0, 2: 21.5, 3: 23.0},
    )
    assert c.should_exit()
    assert c.exit_streak >= c.EXIT_STREAK
    del picks


def _stale_dip_at_depth_zero():
    # Flash-Next story analog: a run of rejects dropped the acceptance EMA
    # well below the content's true rate and the controller settled at depth
    # 0. Depth 0 drafts nothing, so p cannot recover there on its own. The
    # exit margin is the loop tax measured on Flash-Next (1.00-1.10).
    c = _DepthController(3, exit_margin=1.04)
    c._warmup = []
    c.t = {0: 13.3, 1: 18.2, 2: 24.0, 3: 28.0}
    c.t_age = {d: 0.0 for d in c.t}
    c.p = [0.3, 0.3, 0.3]
    c.cur = 0
    return c


def _drive(controller, cycles, p_by_depth, ms_by_depth, seed=0):
    """Like _simulate_with_zero, but records should_exit after every cycle
    (the real loop checks it after each emit)."""
    rng = random.Random(seed)
    exits = []
    for _ in range(cycles):
        depth = controller.cur
        accepted = 0
        for j in range(depth):
            if rng.random() < p_by_depth[j]:
                accepted += 1
            else:
                break
        controller.observe(depth, accepted, ms_by_depth[depth])
        exits.append(controller.should_exit())
    return exits


def test_stale_losing_verdict_at_depth_zero_is_remeasured_before_exit():
    # The true acceptance (0.62) makes depth 1 beat the plain step by ~20%,
    # but the stale EMA says otherwise. Handing off on that verdict is the
    # depth-0 trap: re-measure a speculative depth first. Acceptance is
    # random, so assert a rate over many draws (before the gate every draw
    # parked; with it most recover).
    ms = {0: 13.3, 1: 18.2, 2: 24.0, 3: 28.0}
    parked = 0
    for seed in range(50):
        c = _stale_dip_at_depth_zero()
        exits = _drive(c, 120, p_by_depth=[0.62, 0.6, 0.55], ms_by_depth=ms, seed=seed)
        parked += any(exits)
    assert parked <= 10


def test_confirmation_probe_runs_a_speculative_depth():
    c = _stale_dip_at_depth_zero()
    ms = {0: 13.3, 1: 18.2, 2: 24.0, 3: 28.0}
    _drive(c, c.EXIT_STREAK, p_by_depth=[0.62, 0.6, 0.55], ms_by_depth=ms)
    assert c.cur >= 1
    assert not c.should_exit()


def test_confirmed_losing_speculation_still_exits():
    # The re-measurement agrees that speculation loses: exit as before,
    # only a confirmation burst later.
    c = _stale_dip_at_depth_zero()
    ms = {0: 13.3, 1: 18.2, 2: 24.0, 3: 28.0}
    exits = _drive(c, 80, p_by_depth=[0.2, 0.2, 0.2], ms_by_depth=ms)
    assert any(exits)
    assert exits.index(True) <= c.EXIT_STREAK + c.EXIT_CONFIRM + 2


def test_clear_loss_parks_much_faster_than_full_streak():
    # Qwen4 long-context + PLE SSD offload analog (#6096): verify costs are
    # clearly slower than ordinary decode (best < 0.90 * base). The controller
    # must confirm with a short speculative burst and exit well before the
    # ~39-cycle full streak.
    ms = {0: 25.0, 1: 60.0, 2: 80.0}
    for seed in range(20):
        c = _DepthController(2)
        exits = _drive(c, 40, p_by_depth=[0.69, 0.50], ms_by_depth=ms, seed=seed)
        assert any(exits)
        # Warmup (5) + clear streak (4) + clear confirm (4) = 13 cycles.
        assert exits.index(True) < 15


def test_deep_stale_dip_at_depth_zero_still_recovers():
    # Even a deep stale acceptance dip below CLEAR_LOSS at depth 0 must not
    # fast-exit when the confirmation burst observes real winning acceptance.
    ms = {0: 13.3, 1: 18.2, 2: 24.0, 3: 28.0}
    parked = 0
    for seed in range(50):
        c = _stale_dip_at_depth_zero()
        c.p = [0.05, 0.05, 0.05]
        exits = _drive(c, 120, p_by_depth=[0.62, 0.6, 0.55], ms_by_depth=ms, seed=seed)
        parked += any(exits)
    assert parked <= 10


def test_winning_speculation_never_exits():
    # code analogs: clear speculative wins keep the exit streak at zero.
    c = _DepthController(3)
    _simulate_with_zero(
        c,
        120,
        p_by_depth=[0.9, 0.85, 0.8],
        ms_by_depth={0: 10.0, 1: 12.0, 2: 13.0, 3: 14.5},
    )
    assert not c.should_exit()
    assert c.exit_streak == 0


def test_exit_margin_arg_overrides_prior_with_clamp():
    # A measured loop tax seeds later controllers; the fallback prior only
    # applies until the first hand-off measured the real ratio.
    from omlx.patches.mlx_lm_mtp.batch_generator import _STD_TAX_MAX

    c = _DepthController(3, exit_margin=1.06)
    assert math.isclose(c.EXIT_MARGIN, 1.06, rel_tol=1e-9)
    assert math.isclose(_DepthController(3).EXIT_MARGIN, 1.15, rel_tol=1e-9)
    assert _DepthController(3, exit_margin=9.0).EXIT_MARGIN == _STD_TAX_MAX
    assert _DepthController(3, exit_margin=0.5).EXIT_MARGIN == 1.0


def test_std_tax_probe_measures_and_smooths(monkeypatch):
    from types import SimpleNamespace

    from omlx.patches.mlx_lm_mtp import batch_generator
    from omlx.patches.mlx_lm_mtp.batch_generator import (
        _STD_TAX_SAMPLES,
        _STD_TAX_SKIP,
        _arm_std_tax_probe,
        _record_std_tax_sample,
    )

    # The process-wide prefill tracker may hold another test's prefill.
    monkeypatch.setattr(batch_generator, "_prefill_activity_recent", lambda: False)
    model = SimpleNamespace()
    gb = SimpleNamespace(model=model)
    _arm_std_tax_probe(gb, 12.0)
    # Transition steps are skipped, then the median of the samples is used.
    for _ in range(_STD_TAX_SKIP):
        _record_std_tax_sample(gb, 99.0)
    for _ in range(_STD_TAX_SAMPLES):
        _record_std_tax_sample(gb, 10.0)
    assert math.isclose(model._omlx_mtp_loop_tax, 1.2, rel_tol=1e-9)
    assert not hasattr(gb, "_omlx_mtp_tax_probe")

    # A second hand-off EMA-blends toward the new measurement.
    _arm_std_tax_probe(gb, 11.0)
    for _ in range(_STD_TAX_SKIP):
        _record_std_tax_sample(gb, 99.0)
    for _ in range(_STD_TAX_SAMPLES):
        _record_std_tax_sample(gb, 11.0)
    assert 1.0 < model._omlx_mtp_loop_tax < 1.2


def test_unreached_position_borrows_previous_estimate():
    c = _DepthController(3)
    c._warmup = []
    c.p = [0.9, None, None]
    assert c._p_eff(2) == 0.9
    # First reach of position 2 starts its EMA from position 1's estimate.
    c.observe(2, 2, 10.0)
    assert c.p[1] > 0.9
    assert c.p[2] is None


def test_seed_revalidates_costs_before_selecting_depth():
    prev = _simulate(_DepthController(2), 20, [0.9, 0.9], {0: 8.0, 1: 10.0, 2: 12.0})
    prev.t = {0: 1.0, 1: 40.0, 2: 3.0}
    c = _DepthController(3, seed=prev)
    assert c.p[:2] == prev.p and c.p[2] is None
    assert c.t == prev.t
    for depth, cost in [(3, 14.0), (2, 12.0), (1, 10.0), (0, 9.0), (0, 8.0), (0, 9.0)]:
        assert c.cur == depth
        c.observe(depth, depth, cost)
    assert c.t == {0: 8.0, 1: 10.0, 2: 12.0, 3: 14.0}
    assert c._warmup == []
    assert c.cur > 0
    assert not c.should_exit()
    assert prev.t == {0: 1.0, 1: 40.0, 2: 3.0}


def test_seed_revalidation_waits_for_a_valid_timing_sample():
    prev = _DepthController(2)
    prev.t = {0: 1.0, 1: 2.0, 2: 3.0}
    c = _DepthController(2, seed=prev)
    c.observe(2, 2, 100.0, time_sample=False)
    assert c.cur == 2
    assert c.t[2] == 3.0
    assert math.isinf(c.t_age[2])
    c.observe(2, 2, 15.0)
    assert c.t[2] == 15.0
    assert c.t_age[2] == 0.0
    assert c.cur == 1


def _note_block(controller, k, accepted, tokens, emitted):
    controller.note_block(
        SimpleNamespace(block_drafts=np.array(tokens)), k, accepted, emitted
    )


def test_draft_depth_explores_after_settling_and_reprices_a_slow_sample():
    stats = DepthStats(3)
    stats.acceptance = AcceptanceRates(3, (0.38,), (0.38,))
    first = DraftDepthController(stats, 3)
    ms = {0: 9.0, 1: 9.5, 2: 10.8, 3: 12.2}
    for _ in range(80):
        first.observe(first.cur, 0, ms[first.cur])
    table = stats.table(0)
    assert table.samples[0] >= 2 and table.samples[1] >= 2
    table.clean[1] = 1.4 * table.costs[2]
    later = DraftDepthController(stats, 3)
    later.observe(later.cur, 0, ms[later.cur])
    assert later.cur == 2
    for _ in range(800):
        later.observe(later.cur, 0, ms[later.cur])
    assert table.costs[1] < table.costs[2]


def test_full_block_deepens_the_next_verify_and_labels_its_unverified_row():
    stats = DepthStats(4)
    stats.table(0).clean.update({0: 0.8, 1: 1.0, 2: 1.25, 3: 1.5, 4: 1.75})
    stats.acceptance = AcceptanceRates(4, (0.6, 0.69), (0.88,))
    c = DraftDepthController(stats, 4)
    _note_block(c, 1, 1, [5, 6, 7], emitted=6)
    assert c.after_full and sum(map(len, c.rates._labels.values())) == 2
    c.observe(1, 1, 10.0)
    assert c.cur == 4
    _note_block(c, 4, 0, [5, 6, 7, 8, 9], emitted=3)
    c.observe(4, 0, 17.5)
    assert not c.after_full and c.cur == 2


def test_probe_past_the_drafted_rows_runs_until_a_steady_sample():
    stats = DepthStats(6)
    stats.acceptance = AcceptanceRates(6, (0.6,), (0.97,))
    table = stats.table(0)
    for d in range(7):
        table.clean[d] = 7.0 + 0.2 * d
        table.samples[d] = 1 if d == 4 else 5
        table.measured_at[d] = 0.0
    c = DraftDepthController(stats, 6)
    c.after_full = True
    c.cur = c._best()
    c._last_used = 2
    assert c.cur == 6 and c._probe_plan() == [4, 4, 4]


def test_draft_depth_checks_shared_costs_before_parking():
    stats = DepthStats(3)
    stats.acceptance = AcceptanceRates(3, (0.7,), (0.7,))
    table = stats.table(0)
    for d, ms in {0: 9.0, 1: 30.0, 2: 33.0, 3: 36.0}.items():
        table.clean[d] = ms
        table.samples[d] = 20
        table.counts[(d, False)] = 20
        table.measured_at[d] = 0.0
    c = DraftDepthController(stats, 3)
    ms = {0: 9.0, 1: 10.0, 2: 11.0, 3: 12.0}
    for _ in range(c.SETTLE_CYCLES):
        c.observe(c.cur, 1, ms[c.cur])
    assert c._warmup and not c.should_exit()


def _priced_stats(row_ms=1.1, fixed=False):
    stats = SizerStats()
    stats.table(0)[1].update({d: [10.0 + row_ms * d, 16] for d in range(1, 8)})
    if fixed:
        stats.table(0)[0].update({d: [10.0 + row_ms * d, 16] for d in range(1, 4)})
    return stats


def _depth(sizer, conf):
    return int(sizer.depth(mx.array(conf)).item())


def test_wide_blocks_follow_the_running_mean_of_accepted_drafts():
    sizer = ConfidenceSizer(SizerStats(), 7, 3, greedy=True)
    assert not sizer.sizes_next
    sizer.note(3, 3)
    assert not sizer.sizes_next
    for _ in range(5):
        sizer.note(3, 3)
    assert sizer.sizes_next
    sizer.note(2, 0)
    assert sizer.sizes_next
    for _ in range(6):
        sizer.note(2, 0)
    assert not sizer.sizes_next


def test_sampled_requests_keep_the_wide_block_where_it_gives_more_tokens_per_ms():
    stats = SizerStats()
    assert not ConfidenceSizer(stats, 7, 3).sizes_next
    fixed, wide = stats.table(0)
    fixed.update({1: [10.0, 4], 2: [11.0, 4], 3: [13.0, 4]})
    wide.update({d: [10.0 + d, 4] for d in range(1, 8)})
    accepts, rejects = ConfidenceSizer(stats, 7, 3), ConfidenceSizer(stats, 7, 3)
    assert accepts.sizes_next and rejects.sizes_next
    for _ in range(12):
        accepts.note(7, 5)
        rejects.note(1, 0)
    assert accepts.sizes_next and not rejects.sizes_next
    wide.update({d: [30.0 + d, 4] for d in range(1, 8)})
    accepts.note(7, 5)
    assert not accepts.sizes_next


def test_a_sampled_request_times_the_wide_block_again_before_it_leaves_it():
    stats = _priced_stats(row_ms=9.0, fixed=True)
    stats.table(0)[0].update({d: [10.0 + d, 16] for d in range(1, 4)})
    sizer = ConfidenceSizer(stats, 7, 3)
    kept = []
    for _ in range(ConfidenceSizer.WIDE_TRIALS + 1):
        kept.append(sizer.sizes_next)
        sizer.note(3, 1)
    assert kept == [True] * ConfidenceSizer.WIDE_TRIALS + [False]


def test_accepted_drafts_past_the_fixed_depth_count_no_more_than_it():
    deep = ConfidenceSizer(SizerStats(), 7, 3, greedy=True)
    full = ConfidenceSizer(SizerStats(), 7, 3, greedy=True)
    for _ in range(8):
        deep.note(7, 7)
        full.note(3, 3)
    assert deep._accepted == full._accepted


def test_greedy_depth_takes_the_most_expected_tokens_per_ms():
    sizer = ConfidenceSizer(_priced_stats(), 7, 3, greedy=True)
    assert _depth(sizer, [0.99] * 7) == 7
    assert _depth(sizer, [0.99, 0.99, 0.05, 0.99, 0.99, 0.99, 0.99]) == 2
    assert _depth(sizer, [0.05] * 7) == 1
    costly = ConfidenceSizer(_priced_stats(row_ms=9.0), 7, 3, greedy=True)
    assert _depth(costly, [0.9] * 7) < _depth(sizer, [0.9] * 7)


def test_depth_before_any_measured_cost_uses_the_row_cost_prior():
    sizer = ConfidenceSizer(SizerStats(), 7, 3, greedy=True)
    assert _depth(sizer, [0.99] * 7) == 7
    assert _depth(sizer, [0.05] * 7) == 1


def test_live_cycles_price_their_own_depths(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(draft_depth.time, "monotonic", lambda: clock[0])
    stats = SizerStats()
    sure = [0.97] * 7
    for _ in range(2):
        sizer = ConfidenceSizer(stats, 7, 3, greedy=True)
        for cycle in range(6):
            sizer.begin(sure if cycle else None)
            clock[0] += 0.030
            sizer.note(7, 7)
    wide = stats.table(0)[1]
    assert wide[7][0] == pytest.approx(30.0)
    assert wide[7][1] == 8
    assert stats.tokens > 0 and stats.ms > 0


def test_confidence_is_sharpened_when_it_overstates_acceptance(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(draft_depth.time, "monotonic", lambda: clock[0])
    stats = SizerStats()
    sizer = ConfidenceSizer(stats, 7, 3, greedy=True)
    sure = [0.97] * 7
    for _ in range(40):
        sizer.begin(sure)
        clock[0] += 0.02
        sizer.note(7, 1)
    assert stats.sharp > 1.0


def test_sampled_verify_length_ignores_the_rows_it_cuts():
    stats = SizerStats()
    stats.table(0)[1].update({d: [10.0 + 1.5 * d, 8] for d in range(1, 8)})
    stats.tokens, stats.ms = 64.0, 256.0
    sizer = ConfidenceSizer(stats, 7, 3, greedy=False)
    rng = random.Random(3)
    depths = set()
    for _ in range(100):
        conf = [rng.choice((0.99, 0.9, 0.6, 0.2)) for _ in range(7)]
        depth = _depth(sizer, conf)
        depths.add(depth)
        other = conf[: depth + 1] + [rng.random() for _ in conf[depth + 1 :]]
        assert _depth(sizer, other) == depth
    assert len(depths) > 3


def test_interrupted_cycle_is_not_timed(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(draft_depth.time, "monotonic", lambda: clock[0])
    stats = _priced_stats()
    sizer = ConfidenceSizer(stats, 7, 3, greedy=True)
    sizer.begin(None)
    sizer.note(3, 3)
    sizer.begin(None)
    sizer.note(3, 3)
    sizer.interrupt()
    clock[0] += 5.0
    sizer.note(3, 3)
    sizer.begin(None)
    assert stats.table(0)[1][3] == [13.3, 16] and stats.ms == 0.0


def _accepting(sizer, cycles=8):
    for _ in range(cycles):
        sizer.note(3, 3)
    return sizer.sizes_next


def test_wide_blocks_stop_where_a_live_window_costs_far_more_than_a_fixed_cycle():
    cheap, costly = SizerStats(), SizerStats()
    for stats, window_ms in ((cheap, 11.0), (costly, 20.0)):
        fixed, wide = stats.table(0)
        fixed[3] = [10.0, 4]
        wide.update({d: [window_ms + 1.1 * (d - 3), 4] for d in range(3, 8)})
    assert _accepting(ConfidenceSizer(cheap, 7, 3, greedy=True))
    assert not _accepting(ConfidenceSizer(costly, 7, 3, greedy=True))
    assert _accepting(ConfidenceSizer(costly, 7, 3, greedy=True, context=70000))


def test_wide_blocks_are_tried_until_both_cycle_kinds_are_timed():
    stats = SizerStats()
    stats.table(0)[1].update({d: [40.0, 4] for d in range(3, 8)})
    assert _accepting(ConfidenceSizer(stats, 7, 3, greedy=True))
    stats.table(0)[0][3] = [10.0, 1]
    assert not _accepting(ConfidenceSizer(stats, 7, 3, greedy=True))


def test_fixed_cycles_are_timed_apart_from_live_windows(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(draft_depth.time, "monotonic", lambda: clock[0])
    stats = SizerStats()
    sizer = ConfidenceSizer(stats, 7, 3, greedy=True)
    for _ in range(3):
        sizer.begin_fixed()
        clock[0] += 0.012
        sizer.note(3, 1)
    sizer.begin(None)
    fixed, wide = stats.table(0)
    assert fixed[3][0] == pytest.approx(12.0) and fixed[3][1] == 2
    assert wide == {}


def test_read_depth_takes_the_most_expected_tokens_per_ms():
    sizer = ConfidenceSizer(_priced_stats(fixed=True), 7, 3, greedy=True, reads=True)
    assert sizer.sizes_next
    assert sizer.choose([0.99] * 7) == 7
    assert sizer.choose([0.99, 0.99, 0.05, 0.99, 0.99, 0.99, 0.99]) == 2
    assert sizer.choose([0.05] * 7) == 1
    costly = ConfidenceSizer(
        _priced_stats(row_ms=9.0, fixed=True), 7, 3, greedy=True, reads=True
    )
    assert costly.choose([0.9] * 7) < sizer.choose([0.9] * 7)
    sizer.note(2, 0)
    assert sizer.sizes_next


def test_read_depth_matches_the_lazy_depth_on_the_same_confidences():
    rng = random.Random(5)
    for greedy in (True, False):
        stats = _priced_stats(row_ms=1.5, fixed=True)
        stats.tokens, stats.ms = 64.0, 256.0
        read = ConfidenceSizer(stats, 7, 3, greedy=greedy, reads=True)
        lazy = ConfidenceSizer(stats, 7, 3, greedy=greedy)
        for _ in range(60):
            conf = [rng.choice((0.99, 0.9, 0.6, 0.2)) for _ in range(7)]
            assert read.choose(conf) == _depth(lazy, conf)


def test_read_calibration_follows_confidences_that_overstate_acceptance(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(draft_depth.time, "monotonic", lambda: clock[0])

    def sharpened(reads):
        stats = SizerStats()
        sizer = ConfidenceSizer(stats, 7, 3, greedy=True, reads=reads)
        for _ in range(400):
            sizer.begin([0.97] * 7)
            clock[0] += 0.02
            sizer.note(7, 0)
        return stats.sharp

    assert sharpened(False) == pytest.approx(ConfidenceSizer.SHARP_RANGE[1])
    assert sharpened(True) > ConfidenceSizer.SHARP_RANGE[1]


def _wide_reader(deep_ms):
    stats = SizerStats()
    narrow, wide = stats.table(0)
    narrow.update({d: [20.0 + 0.5 * d, 16] for d in range(1, 8)})
    wide.update({7: [24.0, 16], 15: [deep_ms, 16]})
    return ConfidenceSizer(stats, 15, 7, greedy=True, reads=True)


def test_wide_read_block_costs_each_depth_from_its_own_measurements():
    cheap, costly = _wide_reader(26.0), _wide_reader(60.0)
    sure = [0.97] * 15
    for sizer in (cheap, costly):
        sizer.begin(None, 15)
    assert cheap.choose(sure) == 15
    assert costly.choose(sure) == 7
    assert cheap._costs()[11] == pytest.approx(25.0)
    assert cheap._costs()[2] == pytest.approx(21.5)
    sampled = ConfidenceSizer(cheap.stats, 15, 7, reads=True)
    sampled.begin(None, 15)
    steps = [b - a for a, b in zip(sampled._costs(), sampled._costs()[1:])]
    assert max(steps) == pytest.approx(min(steps))
    cheap.stats.table(0)[1][9] = [22.0, 16]
    assert cheap._costs()[8] == pytest.approx(23.0)
    assert cheap.choose([0.97] * 9 + [0.3] * 6) == 9
    cheap.begin(None, 7)
    assert cheap._costs()[4] == pytest.approx(22.0)
    narrow_only = ConfidenceSizer(_priced_stats(), 7, 7, greedy=True, reads=True)
    narrow_only.begin(None, 7)
    assert narrow_only._costs()[4] == pytest.approx(14.4)


def test_wide_read_block_follows_accepted_drafts_and_deep_costs():
    cheap, costly = _wide_reader(26.0), _wide_reader(60.0)
    assert not cheap.wide_block
    for _ in range(12):
        cheap.note(7, 7)
        costly.note(7, 7)
    assert cheap.wide_block and not costly.wide_block
    far = _wide_reader(26.0)
    far.stats.table(0)[1][12] = [80.0, 1]
    far.stats.table(0)[1].pop(15)
    for _ in range(12):
        far.note(7, 7)
    assert not far.wide_block
    for _ in range(12):
        cheap.note(15, 1)
    assert not cheap.wide_block
    unmeasured = ConfidenceSizer(SizerStats(), 15, 7, greedy=True, reads=True)
    elsewhere = ConfidenceSizer(costly.stats, 15, 7, greedy=True, context=40000, reads=True)
    for _ in range(12):
        unmeasured.note(7, 7)
        elsewhere.note(7, 7)
    assert unmeasured.wide_block and not elsewhere.wide_block
    plain = ConfidenceSizer(SizerStats(), 7, 7, greedy=True, reads=True)
    for _ in range(12):
        plain.note(7, 7)
    assert not plain.wide_block


def test_reading_stops_where_measured_cycles_leave_no_room():
    def reader(deep_ms, max_depth=15):
        stats = SizerStats()
        stats.table(0)[int(max_depth == 7)].update(
            {1: [30.0, 8], 2: [30.5, 8], 6: [deep_ms, 8], 7: [deep_ms + 0.4, 8]}
        )
        return ConfidenceSizer(stats, max_depth, 7, greedy=True, reads=True)

    flat, steep = reader(32.0), reader(45.0)
    assert not flat.reading(7) and flat.reading(15)
    assert steep.reading(7)
    assert not reader(32.0, max_depth=7).reading(7)
    unmeasured = ConfidenceSizer(SizerStats(), 15, 7, greedy=True, reads=True)
    assert unmeasured.reading(7)
    elsewhere = ConfidenceSizer(flat.stats, 15, 7, greedy=True, context=40000, reads=True)
    assert not elsewhere.reading(7)
    for _ in range(12):
        steep.note(1, 0)
    assert not steep.reading(7) and steep.reading(15)
    for _ in range(3):
        steep.note(7, 5)
    assert steep.reading(7)
    prose = ConfidenceSizer(SizerStats(), 15, 7, greedy=True, reads=True)
    prose.stats.table(0)[0].update({1: [30.0, 8], 3: [31.0, 8]})
    assert not prose.reading(7)
    prose.stats.table(0)[0][3] = [33.5, 8]
    assert prose.reading(7)
    rows_cost = reader(45.0)
    rows_cost.stats.table(0)[0][2] = [36.0, 8]
    for _ in range(12):
        rows_cost.note(1, 0)
    assert rows_cost.reading(7)
    assert flat.whole_block() and not elsewhere.whole_block()
    assert not steep.whole_block() and not unmeasured.whole_block()
    for _ in range(12):
        flat.note(1, 0)
    assert not flat.reading(7) and not flat.whole_block()


def test_a_reader_measures_shallow_depths_until_room_is_known():
    sure = [0.99] * 15
    sizer = ConfidenceSizer(SizerStats(), 15, 7, greedy=True, reads=True)
    cycles = sizer.stats.table(0)[0]
    cycles[7] = [32.0, 8]
    assert sizer.choose(sure) == 2
    cycles[2] = [30.5, sizer.READ_ROOM_SAMPLES]
    assert sizer.choose(sure) == 1
    cycles[1] = [30.0, sizer.READ_ROOM_SAMPLES]
    assert sizer.choose(sure) > 2
    elsewhere = ConfidenceSizer(sizer.stats, 15, 7, greedy=True, context=40000, reads=True)
    assert elsewhere.choose(sure) > 2


@pytest.mark.parametrize("cheap", [True, False])
def test_a_draft_tree_is_grown_and_widened_where_it_pays(cheap):
    def after(*accepted):
        sizer = ConfidenceSizer(SizerStats(), 15, 7, reads=True, cheap_rows=cheap)
        for count in accepted * 20:
            sizer.note(8, count)
        return sizer.trusts_drafts, sizer.wide_tree

    assert after(0) == (False, cheap)
    assert after(1, 1, 1, 0) == (cheap, cheap)
    assert after(3) == (True, cheap)
    assert after(7) == (True, True)
