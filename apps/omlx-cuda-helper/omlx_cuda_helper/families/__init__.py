# SPDX-License-Identifier: Apache-2.0
"""Model families this helper can run.

A family's ``__init__`` needs no GPU library; only workers import its ``stage``.
A host uses this helper for a family only when ``contract`` equals its adapter's.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class Family:
    contract: int
    module: str
    oqh: tuple[int, ...] = ()
    streams: bool = False


FAMILIES: dict[str, Family] = {
    "qwen4_exp": Family(1, "omlx_cuda_helper.families.qwen4_exp", (1, 2), streams=True),
    "qwen4_moe": Family(1, "omlx_cuda_helper.families.qwen4_exp", (1, 2), streams=True),
    "minimax_m3_vl": Family(1, "omlx_cuda_helper.families.minimax_m3_vl", streams=True),
    "glm5_next": Family(1, "omlx_cuda_helper.families.glm5_next", (1, 2), streams=True),
    "bailing_moe_v3_vl": Family(
        1, "omlx_cuda_helper.families.bailing_moe_v3_vl", (2,), streams=True
    ),
    "deepseek_v41": Family(1, "omlx_cuda_helper.families.deepseek_v41", oqh=(1, 2)),
    "qwen3_5": Family(1, "omlx_cuda_helper.families.qwen3_5", (1, 2), streams=True),
    "inkling2": Family(1, "omlx_cuda_helper.families.inkling2"),
    "muse_glimmer": Family(1, "omlx_cuda_helper.families.muse_glimmer", streams=True),
}


def contracts() -> dict[str, int]:
    return {name: family.contract for name, family in FAMILIES.items()}


def oqh_formats() -> dict[str, tuple[int, ...]]:
    """{model type: oQh format versions} of the families that read oQh weights."""
    return {name: f.oqh for name, f in FAMILIES.items() if f.oqh}


def streaming() -> list[str]:
    """Model types whose layers may read their weights for each group of chunks."""
    return [name for name, family in FAMILIES.items() if family.streams]


def planner(model_type: str) -> ModuleType:
    """The family's GPU-free part: ``plan`` and ``FIRST_STAGE_MIN``."""
    return importlib.import_module(FAMILIES[model_type].module)


def stage_module(model_type: str) -> ModuleType:
    """The family's GPU part: ``load_stage(model_dir, first, last)``."""
    return importlib.import_module(FAMILIES[model_type].module + ".stage")
