# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer (``muse_glimmer``): planning without a GPU library."""

from ..qwen3_5 import (  # noqa: F401
    FIRST_STAGE_MIN,
    PACKS_WEIGHTS,
    check_layout,
    plan,
    resident,
)

CONTRACT = 1
