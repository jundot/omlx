# SPDX-License-Identifier: Apache-2.0
"""Register the xing4_1_flash architecture with mlx-lm."""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.xing4_1_flash"


def apply_xing4_1_flash_mlx_lm_patch() -> bool:
    try:
        from . import model
    except Exception as exc:
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    sys.modules[_QUALNAME] = model
    importlib.import_module("mlx_lm.models").xing4_1_flash = model
    return True


__all__ = ["apply_xing4_1_flash_mlx_lm_patch"]
