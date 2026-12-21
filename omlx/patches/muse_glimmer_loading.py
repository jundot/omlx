# SPDX-License-Identifier: Apache-2.0
"""Load Muse Glimmer's text path without constructing its vision modules."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import utils
from mlx_vlm.models import muse_glimmer

from ..model_discovery import GLIMMER_VISION_PREFIXES


class TextOnlyGlimmer(muse_glimmer.Model):
    """Keep Glimmer's embedding normalization, cache and DFlash interfaces."""

    def __init__(self, config):
        # The upstream constructor unconditionally builds the vision stack.
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = muse_glimmer.LanguageModel(config.text_config)


def load_text_only(path: str, *, trust_remote_code: bool = False, lazy: bool = False):
    model_path = Path(path)
    config = utils.load_config(model_path)
    args = muse_glimmer.ModelConfig.from_dict(config)
    args = utils.apply_generation_config_defaults(args, config)
    model = TextOnlyGlimmer(args)
    weights = {}
    for shard in sorted(model_path.glob("*.safetensors")):
        # mx.load is lazy. Discard vision arrays before quantization or evaluation.
        weights.update(
            (key, value)
            for key, value in mx.load(str(shard)).items()
            if not key.startswith(GLIMMER_VISION_PREFIXES)
        )
    utils.load_model_weights(
        model, config, model.sanitize(weights), model_path, lazy=lazy
    )
    processor = utils.load_processor(
        model_path,
        True,
        eos_token_ids=args.eos_token_id,
        trust_remote_code=trust_remote_code,
    )
    return model, processor
