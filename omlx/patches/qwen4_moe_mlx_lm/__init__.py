# SPDX-License-Identifier: Apache-2.0
"""Let mlx-lm load Qwen4 MoE (``qwen4_moe``), so the cluster can serve it.

A cluster rank is an ``mlx_lm.server``. Pinned mlx-lm has no ``qwen4_moe``, and
oMLX serves the model on one Mac through its vendored mlx-vlm tree. This
registers ``mlx_lm.models.qwen4_moe`` as a text-only adapter over that tree.
"""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.qwen4_moe"


def apply_qwen4_moe_mlx_lm_patch() -> bool:
    """Make ``qwen4_moe`` loadable by mlx-lm. Safe to call repeatedly."""

    try:
        from . import model
    except ImportError as exc:
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    sys.modules[_QUALNAME] = model
    # ``from mlx_lm.models import qwen4_moe`` reads the package attribute.
    importlib.import_module("mlx_lm.models").qwen4_moe = model
    return True


__all__ = ["apply_qwen4_moe_mlx_lm_patch"]
