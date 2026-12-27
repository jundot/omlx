# SPDX-License-Identifier: Apache-2.0
"""An optional process-local MLX wired limit for a Nano input stage."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .performance import ExecutionSettings
    from .planner import PipelineAssignment

logger = logging.getLogger(__name__)

# Upper bound tested for the 21-layer input stage with local prediction on
# rank zero. This is a ceiling, never an addition to a rank's admitted budget.
_MAX_INPUT_BYTES = 29_466_382_168
_FREE_RESERVE = 2_000_000_000


def apply_input_residency(
    mx: ModuleType,
    assignment: PipelineAssignment,
    *,
    execution: ExecutionSettings,
    world_size: int,
    existing_limit: int,
    load_budget: int,
    available: Callable[[], int],
) -> int:
    """Run once after admission. Preserve existing MLX and system policy."""
    if (
        not execution.nano_input_residency
        or not execution.nano_prediction
        or existing_limit != 0
        or world_size != 2
        or load_budget <= 0
        or assignment.rank != 1
        or assignment.start_layer != 0
        or assignment.end_layer != 21
        or assignment.tensor_parallel_size != 1
        or assignment.ssd_weight_bytes
    ):
        return 0
    try:
        # Only an explicit system default is eligible. Never write a sysctl.
        cap = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"],
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        if cap.strip() != b"0":
            return 0
        recommended = mx.device_info()["max_recommended_working_set_size"]
        free = available()
        if type(free) is not int or type(recommended) is not int:
            return 0
        target = min(
            _MAX_INPUT_BYTES,
            assignment.planned_weight_bytes,
            assignment.capacity_bytes - assignment.reserve_bytes,
            load_budget,
            recommended,
        )
        if target <= 0 or target > free - _FREE_RESERVE:
            logger.warning("Skipping Nano input residency due to limited headroom")
            return 0
        mx.set_wired_limit(target)
    except (
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        AttributeError,
        OverflowError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        logger.warning("Leaving Nano input residency at default (%s)", exc)
        return 0
    logger.info("Applied Nano input Metal wired limit of %d bytes", target)
    return target
