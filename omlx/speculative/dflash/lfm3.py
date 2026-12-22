# SPDX-License-Identifier: Apache-2.0
"""Load LiquidAI's LFM3 DFlash2 drafters into mlx-vlm's DFlash2 model.

The checkpoints keep native parameter names and a flat config that names
neither the mask token nor the target depth.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

LFM3_DFLASH2_ARCHITECTURE = "DFlash2DraftLfm3"
# LFM3's <|pad|>, which fills the undrafted block positions.
_MASK_TOKEN_ID = 124893
_RENAMES = (
    (".self_attn.out_proj.", ".self_attn.o_proj."),
    (".self_attn.q_layernorm.", ".self_attn.q_norm."),
    (".self_attn.k_layernorm.", ".self_attn.k_norm."),
    (".mlp.w1.", ".mlp.gate_proj."),
    (".mlp.w2.", ".mlp.down_proj."),
    (".mlp.w3.", ".mlp.up_proj."),
)


def is_lfm3_dflash2(config: dict) -> bool:
    return LFM3_DFLASH2_ARCHITECTURE in (config.get("architectures") or ())


def _rename(name: str) -> str:
    for native, ours in _RENAMES:
        name = name.replace(native, ours)
    return name


def load_lfm3_dflash2(
    local: Path, config: dict, num_target_layers: int
) -> DFlash2DraftModel:
    """Build the drafter from ``local``; the caller binds it to its target."""
    model = DFlash2DraftModel(
        DFlash2Config.from_dict(
            {
                **config,
                "rms_norm_eps": config["norm_eps"],
                "num_target_layers": num_target_layers,
                "dflash_config": {"mask_token_id": _MASK_TOKEN_ID},
            }
        )
    )
    weights: dict[str, mx.array] = {}
    for shard in sorted(local.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))
    renamed = {_rename(name): value for name, value in weights.items()}
    model.load_weights(list(model.sanitize(renamed).items()), strict=True)
    return model
