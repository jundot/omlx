# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 (``inkling2``) model registration for mlx-lm."""

from __future__ import annotations

import importlib
import logging
import sys

logger = logging.getLogger(__name__)

_QUALNAME = "mlx_lm.models.inkling2"
# Looped checkpoints have their own model_type and the same model.
INKLING2_MODEL_TYPES = frozenset({"inkling2", "inkling2_loop"})


_transformers_config_patched = False


def apply_inkling2_transformers_patch() -> bool:
    """Defuse the transformers ``inkling2_loop`` config validator crash (#6101).

    transformers 5.25's ``Inkling2LoopConfig.validate_architecture`` reads
    ``vision_config.text_hidden_size`` unconditionally. Its ``SubConfigSpec``
    resolves ``vision_config`` through ``AutoConfig``, so a checkpoint whose
    vision tower declares ``model_type: "clip"`` lands on ``CLIPConfig`` —
    which carries no ``text_hidden_size`` — and ``AutoConfig.from_pretrained``
    (and therefore ``AutoTokenizer.from_pretrained``) dies with
    ``AttributeError`` before the model can load. The check is meaningful only
    when the field exists; a vision config that cannot carry it has nothing to
    compare, so the wrapped validator skips instead of crashing. A field that
    is present still raises on a real mismatch, exactly as upstream intended.
    Idempotent; no-ops on transformers releases without the module.
    """

    global _transformers_config_patched
    if _transformers_config_patched:
        return True
    try:
        from transformers.models.inkling2_loop import (
            configuration_inkling2_loop as cfg,
        )
    except ImportError:
        return False

    def _validate_architecture(self):
        vision = self.vision_config
        text_hidden = getattr(vision, "text_hidden_size", None)
        expected = getattr(self.text_config, "hidden_size", None)
        if text_hidden is None or expected is None:
            return
        if text_hidden != expected:
            raise ValueError(
                f"`vision_config.text_hidden_size` ({text_hidden}) must match "
                f"`text_config.hidden_size` ({expected})."
            )

    cfg.Inkling2LoopConfig.validate_architecture = _validate_architecture
    # @strict collected validators into __class_validators__ at class
    # definition; the list still holds the original function, so swap the
    # matching entry or the crash survives the attribute patch.
    for index, validator in enumerate(
        getattr(cfg.Inkling2LoopConfig, "__class_validators__", ())
    ):
        if getattr(validator, "__name__", "") == "validate_architecture":
            cfg.Inkling2LoopConfig.__class_validators__[index] = _validate_architecture
    _transformers_config_patched = True
    return True


def apply_inkling2_patch() -> bool:
    """Make ``mlx_lm.models.inkling2`` resolve to oMLX's model."""
    apply_inkling2_transformers_patch()
    try:
        from . import model
    except Exception as exc:  # noqa: BLE001 - a missing dependency must not abort
        logger.warning("Could not register %s: %s", _QUALNAME, exc)
        return False
    sys.modules[_QUALNAME] = model
    importlib.import_module("mlx_lm.models").inkling2 = model
    remapping = importlib.import_module("mlx_lm.utils").MODEL_REMAPPING
    remapping["inkling2_loop"] = "inkling2"
    return True


__all__ = [
    "INKLING2_MODEL_TYPES",
    "apply_inkling2_patch",
    "apply_inkling2_transformers_patch",
]
