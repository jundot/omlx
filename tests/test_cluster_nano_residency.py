# SPDX-License-Identifier: Apache-2.0

import subprocess
from dataclasses import replace
from types import ModuleType
from unittest.mock import Mock

import pytest

from omlx.cluster import nano_residency
from omlx.cluster.performance import ExecutionSettings
from omlx.cluster.planner import PipelineAssignment


@pytest.fixture()
def input_stage(monkeypatch):
    probe = Mock(return_value=b"0\n")
    monkeypatch.setattr(nano_residency.subprocess, "check_output", probe)
    mx = ModuleType("fake_mlx")
    mx.set_wired_limit = Mock()
    mx.device_info = Mock(
        return_value={"max_recommended_working_set_size": 31_000_000_000}
    )
    args = {
        "assignment": PipelineAssignment(
            node_id="input",
            rank=1,
            start_layer=0,
            end_layer=21,
            layer_weight_bytes=28_000_000_000,
            fixed_weight_bytes=1_800_000_000,
            reserve_bytes=450_000_000,
            capacity_bytes=31_000_000_000,
        ),
        "execution": ExecutionSettings(nano_prediction=True, nano_input_residency=True),
        "world_size": 2,
        "existing_limit": 0,
        "load_budget": 30_000_000_000,
        "available": lambda: 31_466_382_168,
    }
    return mx, probe, args


def test_input_residency_respects_allocation_and_headroom(input_stage):
    mx, _, args = input_stage
    assert nano_residency.apply_input_residency(mx, **args) == 29_466_382_168
    mx.set_wired_limit.assert_called_once_with(29_466_382_168)
    args["load_budget"] = 29_000_000_000
    assert nano_residency.apply_input_residency(mx, **args) == 29_000_000_000
    mx.device_info.return_value = {"max_recommended_working_set_size": 28_900_000_000}
    assert nano_residency.apply_input_residency(mx, **args) == 28_900_000_000
    mx.set_wired_limit.assert_called_with(28_900_000_000)
    args["available"] = lambda: 30_899_999_999
    assert nano_residency.apply_input_residency(mx, **args) == 0
    assert mx.set_wired_limit.call_count == 3


def test_input_residency_only_on_opted_in_input_stage(input_stage):
    mx, probe, args = input_stage
    stage = args["assignment"]
    for change in (
        {"execution": ExecutionSettings(nano_prediction=True)},
        {"assignment": replace(stage, rank=0, start_layer=21, end_layer=40)},
        {"assignment": replace(stage, end_layer=20)},
        {"assignment": replace(stage, ssd_weight_bytes=1)},
        {"assignment": replace(stage, tensor_parallel_size=2)},
        {"existing_limit": 1},
        {"world_size": 3},
        {"load_budget": 0},
    ):
        assert nano_residency.apply_input_residency(mx, **(args | change)) == 0
    probe.assert_not_called()
    mx.set_wired_limit.assert_not_called()


def test_input_residency_preserves_system_cap_or_failed_probe(input_stage):
    mx, probe, args = input_stage
    for response in (b"16384", b"", b"unknown", subprocess.TimeoutExpired("sysctl", 2)):
        probe.side_effect = [response]
        assert nano_residency.apply_input_residency(mx, **args) == 0
    mx.set_wired_limit.assert_not_called()
