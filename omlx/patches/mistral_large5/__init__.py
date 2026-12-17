# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) architecture support for oMLX."""

import sys

from mlx_vlm import prompt_utils

from . import config, language, model

MODEL_TYPE = "mistral_large5"


def apply_mistral_large5_patch() -> None:
    """Register mistral_large5 modules and multimodal message format."""
    sys.modules.setdefault(f"mlx_vlm.models.{MODEL_TYPE}", model)
    sys.modules.setdefault(f"mlx_lm.models.{MODEL_TYPE}", language)
    prompt_utils.MODEL_CONFIG.setdefault(
        MODEL_TYPE, prompt_utils.MessageFormat.LIST_WITH_IMAGE_FIRST
    )


__all__ = ["MODEL_TYPE", "apply_mistral_large5_patch", "config", "language", "model"]
