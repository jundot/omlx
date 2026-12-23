# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5-MoE (``qwen3_5_moe``): planning without a GPU library."""

from __future__ import annotations

from .._qwen35_plan import (
    CONTRACT,
    FIRST_STAGE_MIN,
    PACKS_WEIGHTS,
    check_layout,
    linear_layers,
    plan,
    resident,
    text_config,
)

__all__ = [
    "CONTRACT",
    "FIRST_STAGE_MIN",
    "PACKS_WEIGHTS",
    "check_layout",
    "linear_layers",
    "plan",
    "resident",
    "text_config",
]
