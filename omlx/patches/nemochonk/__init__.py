# SPDX-License-Identifier: Apache-2.0
"""NemoChonk (Mistral 5) monkey-patch for mlx-lm.

Registers ``mlx_lm.models.nemochonk`` when the pinned mlx-lm package does not
yet include NemoChonk support.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_APPLIED = False


def _register_module() -> None:
    qualname = "mlx_lm.models.nemochonk"
    if qualname in sys.modules:
        return

    here = Path(__file__).parent
    file_path = here / "nemochonk_model.py"
    spec = importlib.util.spec_from_file_location(qualname, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for {qualname} from {file_path}")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mlx_lm.models"
    sys.modules[qualname] = module
    spec.loader.exec_module(module)

    import mlx_lm.models as models_pkg

    models_pkg.nemochonk = module
    logger.info("Registered %s from %s", qualname, file_path.name)


def apply_nemochonk_patch() -> bool:
    """Register ``mlx_lm.models.nemochonk`` when upstream does not provide it."""
    global _APPLIED
    if _APPLIED:
        return False

    try:
        module = importlib.import_module("mlx_lm.models.nemochonk")
    except ImportError:
        try:
            import mlx_lm  # noqa: F401
        except ImportError:
            logger.debug("mlx_lm not importable - nemochonk patch skipped")
            return False
        _register_module()
        _APPLIED = True
        logger.info("NemoChonk mlx-lm patch applied")
        return True

    import mlx_lm.models as models_pkg

    models_pkg.nemochonk = module
    _APPLIED = True
    logger.debug("mlx_lm.models.nemochonk already available upstream")
    return False


def is_applied() -> bool:
    return _APPLIED


__all__ = ["apply_nemochonk_patch", "is_applied"]
