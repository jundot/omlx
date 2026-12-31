# SPDX-License-Identifier: Apache-2.0
"""Register Nemotron-Labs Dory2.0 until mlx-lm provides native support."""

import sys

import mlx_lm.models
from transformers import AutoConfig, PreTrainedConfig

_APPLIED = False


class Dory2Config(PreTrainedConfig):
    model_type = "dory2"

    def validate_layer_type(self):
        """Accept Dory2's ``mlp`` layers, a type transformers does not know."""


def apply_dory2_patch() -> bool:
    global _APPLIED
    if _APPLIED:
        return False
    from . import dory2_model

    sys.modules["mlx_lm.models.dory2"] = dory2_model
    mlx_lm.models.dory2 = dory2_model
    AutoConfig.register("dory2", Dory2Config)
    _APPLIED = True
    return True
