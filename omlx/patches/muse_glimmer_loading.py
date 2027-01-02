# SPDX-License-Identifier: Apache-2.0
"""Keep only the Muse Glimmer language model resident between requests."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import utils
from mlx_vlm.models import muse_glimmer

from ..model_discovery import GLIMMER_VISION_PREFIXES


class TextOnlyGlimmer(muse_glimmer.Model):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = muse_glimmer.LanguageModel(config.text_config)


def is_text_only_export(path: str) -> bool:
    """True for a checkpoint converted without its vision modules."""
    return not utils.load_config(Path(path)).get("vision_config")


def load_text_only(path: str, *, trust_remote_code: bool = False, lazy: bool = False):
    return _load(path, trust_remote_code, lazy, vision_on_demand=False)


def load_on_demand(path: str, *, trust_remote_code: bool = False, lazy: bool = False):
    return _load(path, trust_remote_code, lazy, vision_on_demand=True)


class _VisionEncoder(muse_glimmer.Model):
    """The vision half of the same model, with the original checkpoint keys."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self._init_vision(config)


class _OnDemandGlimmer(TextOnlyGlimmer):
    # The tower is absent from modules() until a cache miss. Its image
    # position convention still determines which SSD pages are compatible.
    _omlx_deferred_vision_module = muse_glimmer.VisionModel.__module__

    def __init__(self, config, checkpoint_config):
        super().__init__(config)
        self._checkpoint_config = checkpoint_config
        self._vision_shards = []

    def _encode_image(self, pixel_values, image_grid_thw=None):
        # Both encode_image and uncached get_input_embeddings reach this
        # method. A local encoder leaves the serving model unchanged, even
        # if an image fails or the next request uses cached features.
        encoder = _VisionEncoder(self.config)
        weights = {}
        for shard in self._vision_shards:
            weights.update(
                (key, value)
                for key, value in mx.load(str(shard)).items()
                if key.startswith(GLIMMER_VISION_PREFIXES)
            )
        utils.load_model_weights(
            encoder,
            self._checkpoint_config,
            encoder.sanitize(weights),
            self.model_path,
            lazy=True,
        )
        features = encoder.encode_image(pixel_values, image_grid_thw=image_grid_thw)
        # Resolve the lazy graph here so cached features cannot pin the tower.
        mx.eval(features)
        return features


def _load(path: str, trust_remote_code: bool, lazy: bool, *, vision_on_demand: bool):
    model_path = Path(path)
    config = utils.load_config(model_path)
    # An export without a vision configuration has no tower to load later.
    vision_on_demand = vision_on_demand and bool(config.get("vision_config"))
    args = muse_glimmer.ModelConfig.from_dict(config)
    args = utils.apply_generation_config_defaults(args, config)
    model = (
        _OnDemandGlimmer(args, config) if vision_on_demand else TextOnlyGlimmer(args)
    )
    weights = {}
    for shard in sorted(model_path.glob("*.safetensors")):
        has_vision = False
        for key, value in mx.load(str(shard)).items():
            if key.startswith(GLIMMER_VISION_PREFIXES):
                has_vision = True
            else:
                weights[key] = value
        if has_vision and isinstance(model, _OnDemandGlimmer):
            model._vision_shards.append(shard)
    if isinstance(model, _OnDemandGlimmer) and not model._vision_shards:
        raise ValueError("No Muse Glimmer vision weights found for on-demand loading")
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
