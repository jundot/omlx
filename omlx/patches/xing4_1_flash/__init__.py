# SPDX-License-Identifier: Apache-2.0
"""Register the xing4_1_flash architecture with mlx-lm."""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.xing4_1_flash"
_PARSER_QUALNAME = "mlx_lm.tool_parsers.xing4_1_flash"


def apply_xing4_1_flash_mlx_lm_patch() -> bool:
    try:
        from . import model, tool_parser
    except Exception as exc:
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    sys.modules[_QUALNAME] = model
    importlib.import_module("mlx_lm.models").xing4_1_flash = model
    sys.modules[_PARSER_QUALNAME] = tool_parser
    importlib.import_module("mlx_lm.tool_parsers").xing4_1_flash = tool_parser
    return True


__all__ = ["apply_xing4_1_flash_mlx_lm_patch"]
