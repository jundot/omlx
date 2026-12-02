# SPDX-License-Identifier: Apache-2.0
"""Given a validated loop config, When the schedule maps applications, Then the
application count, the application->weight-layer map, the pass/core indices and
every boundary flag match splash's LoopedQwen4ExpSchedule exactly, and T=1
reduces to the plain 48-layer forward with no adapter activations. Pure integer
math; no weights, no GPU.
"""

from __future__ import annotations

import pytest

from omlx.patches.qwen4_loop.loader import LoopConfig
from omlx.patches.qwen4_loop.schedule import (
    MAX_PASSES,
    WEIGHT_LAYERS,
    LoopSchedule,
)


def _flash(omega: float = 0.0) -> LoopSchedule:
    cfg = LoopConfig(
        core_start=16, core_end=32, num_passes=4, coda_lora_layers=8,
        loop_cd_omega=omega, loop_cd_ref="prev",
    )
    return LoopSchedule(cfg)


def _stock() -> LoopSchedule:
    # A valid T=1 core span (4..8): no repeated passes.
    return LoopSchedule(LoopConfig(core_start=4, core_end=8, num_passes=1, coda_lora_layers=8))


# -- shape ---------------------------------------------------------------------


def test_schedule_applications_matches_pr_when_flash_config_loaded():
    s = _flash()
    assert s.valid() is True
    # 48 + (T-1)*core = 48 + 3*16 = 96 applications (PR header).
    assert s.applications == 96
    assert s.core_count == 16
    assert s.extra_passes == 3


def test_valid_refuses_when_core_span_off_attention_period():
    cfg = LoopConfig(core_start=18, core_end=32, num_passes=4)  # 18 % 4 != 0
    assert LoopSchedule(cfg).valid() is False


def test_valid_refuses_when_core_starts_inside_ple_or_out_of_range():
    assert LoopSchedule(LoopConfig(core_start=1, core_end=32, num_passes=4)).valid() is False
    assert LoopSchedule(LoopConfig(core_start=16, core_end=48, num_passes=4)).valid() is False
    assert LoopSchedule(LoopConfig(core_start=16, core_end=32, num_passes=MAX_PASSES + 1)).valid() is False


# -- application -> weight layer ----------------------------------------------


@pytest.mark.parametrize("app,expected", [(0, 0), (15, 15), (16, 16), (31, 31), (32, 16), (79, 31), (80, 32), (95, 47)])
def test_weight_layer_repeats_the_core_and_continues_the_coda(app, expected):
    assert _flash().weight_layer(app) == expected


@pytest.mark.parametrize("app,expected", [(16, 0), (31, 0), (32, 1), (63, 2), (79, 3)])
def test_pass_index_increments_per_core_repetition(app, expected):
    s = _flash()
    assert s.is_core(app) and s.pass_index(app) == expected


def test_span_predicates_partition_the_applications():
    s = _flash()
    assert s.is_prelude(15) and not s.is_prelude(16)
    assert s.is_core(16) and s.is_core(79) and not s.is_core(80)
    assert s.is_coda(80) and not s.is_coda(79)


# -- boundary flags (workspace / m_prev / adapters) ----------------------------


def test_anchor_saved_once_at_last_prelude_layer():
    s = _flash()
    assert [a for a in range(s.applications) if s.saves_anchor(a)] == [15]


def test_workspace_entry_runs_at_each_non_first_pass_start():
    s = _flash()
    # First layer of passes 1,2,3 => applications 32, 48, 64.
    assert [a for a in range(s.applications) if s.runs_workspace_entry(a)] == [32, 48, 64]


def test_m_prev_saved_at_each_core_end_except_the_last_pass():
    s = _flash()
    # Last core layer (core_index 15) of passes 0,1,2 => 31, 47, 63.
    assert [a for a in range(s.applications) if s.saves_m_prev(a)] == [31, 47, 63]


def test_core_adapter_used_on_every_pass_after_the_first():
    s = _flash()
    first, last = 32, 79  # pass 1 start .. pass 3 end
    used = [a for a in range(s.applications) if s.uses_core_adapter(a)]
    assert used == list(range(first, last + 1))


# -- contrastive exit (only when omega is set) ---------------------------------


def test_loop_cd_never_runs_when_omega_zero():
    s = _flash(omega=0.0)
    assert [a for a in range(s.applications) if s.runs_loop_cd(a)] == []
    assert [a for a in range(s.applications) if s.saves_cd_ref(a)] == []


def test_loop_cd_runs_at_final_core_end_when_omega_set():
    s = _flash(omega=0.25)
    # Final pass core end => application 79.
    assert [a for a in range(s.applications) if s.runs_loop_cd(a)] == [79]
    # "prev" ref pass (T-1=3 -> 0-indexed 2) core end => application 63.
    assert [a for a in range(s.applications) if s.saves_cd_ref(a)] == [63]


# -- coda ----------------------------------------------------------------------


def test_coda_lora_indices_cover_first_tail_layers_only():
    s = _flash()
    # coda begins at core_start + T*core = 16 + 64 = 80; first 8 take LoRA.
    assert s.coda_index(80) == 0
    assert s.coda_index(87) == 7
    assert s.coda_index(88) is None


def test_dflash_taps_map_to_final_applications_when_repeated():
    s = _flash()
    # PR dflash_tap_layers [5,15,25,35,45]; <core_start unchanged, else +48.
    assert [s.map_physical_to_final(p) for p in (5, 15, 25, 35, 45)] == [5, 15, 73, 83, 93]


# -- visit plan (the host's single contract) ------------------------------------


def test_flash_plan_is_ninety_six_visits_with_the_core_repeated():
    plan = _flash().plan()
    assert len(plan) == 96
    assert [v.weight_layer for v in plan] == [_flash().weight_layer(a) for a in range(96)]
    # visits are contiguous in app index
    assert [v.app for v in plan] == list(range(96))


def test_visit_carries_the_full_boundary_flags_at_a_pass_start():
    v = _flash().visit(32)  # first layer of pass 1
    assert v.weight_layer == 16 and v.pass_index == 1 and v.use_adapter
    assert v.workspace_entry and v.rem_index == 2  # T-1-p = 4-1-1
    assert not v.saves_m_prev and v.coda_index is None


def test_visit_flags_the_core_end_stream_save():
    v = _flash().visit(31)  # last core layer of pass 0
    assert not v.use_adapter and v.saves_m_prev and not v.workspace_entry


def test_coda_visit_names_its_ungated_slot():
    v = _flash().visit(80)
    assert v.coda_index == 0 and not v.use_adapter and v.weight_layer == 32


def test_rem_index_counts_down_with_the_pass():
    s = _flash()
    assert [s.rem_index(p) for p in range(s.num_passes)] == [3, 2, 1, 0]


def test_stock_plan_is_the_plain_forty_seven_layer_forward():
    plan = _stock().plan()
    assert [v.weight_layer for v in plan] == list(range(48))
    assert not any(v.use_adapter or v.workspace_entry or v.runs_loop_cd or v.saves_m_prev or v.saves_anchor for v in plan)
    assert all(v.coda_index is None for v in plan)


# -- T=1 reduces to the plain stock forward ------------------------------------


def test_stock_schedule_is_forty_eight_layers():
    s = _stock()
    assert s.valid() and s.applications == WEIGHT_LAYERS == 48
    for app in range(s.applications):
        assert s.weight_layer(app) == app  # straight 0..47, no repeats


def test_stock_schedule_activates_no_adapter_or_workspace():
    s = _stock()
    for app in range(s.applications):
        assert s.pass_index(app) == 0
        assert not s.uses_core_adapter(app)
        assert not s.saves_anchor(app)
        assert not s.runs_workspace_entry(app)
        assert not s.saves_m_prev(app)
        assert not s.runs_loop_cd(app)
        assert s.coda_index(app) is None
