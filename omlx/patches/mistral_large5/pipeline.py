# SPDX-License-Identifier: Apache-2.0
"""Text-only MLX-LM pipeline stages for converted NemoChonk Nano checkpoints."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx_lm.models
from mlx.utils import tree_flatten

from ...cluster.progressive_loading import materialize_parameters_progressively
from .config import ModelConfig
from .language import MistralLarge5DecoderLayer, MistralLarge5Model
from .loading import _MTP_PREFIX, _VISION_WEIGHT_PREFIXES, load_weights
from .model import Model as MultimodalModel
from .nano_session import NanoSession

if TYPE_CHECKING:
    from ...cluster.performance import ExecutionSettings

CLUSTER_UNLOADED_WEIGHT_PREFIXES = (*_VISION_WEIGHT_PREFIXES, _MTP_PREFIX)
CLUSTER_NANO_HEAD_PREFIX = _MTP_PREFIX
SUPPORTS_PIPELINE = True


def register() -> None:
    """Expose the same stage implementation to the cluster planner and worker."""
    module = sys.modules[__name__]
    sys.modules["mlx_lm.models.mistral_large5"] = module
    mlx_lm.models.mistral_large5 = module


class ModelArgs(ModelConfig):
    """The converted Nano text layout with self-contained sparse indexers."""

    @classmethod
    def from_dict(cls, raw: dict) -> ModelArgs:
        config = super().from_dict(raw)
        text = config.text_config
        quant = config.quantization or {}
        if (
            text.num_hidden_layers != 40
            or text.num_residual_streams != 3
            or len(text.layer_types) != text.num_hidden_layers
            or len(text.ffn_layer_types) != text.num_hidden_layers
            or quant.get("mode") != "affine"
            or quant.get("bits") != 4
        ):
            raise ValueError("NemoChonk pipeline requires a converted Nano oQ4e model")
        if any(
            not layer.is_linear_attention and not layer.has_indexer
            for layer in text.layer_specs()
        ):
            raise ValueError("NemoChonk pipeline requires independent sparse indexers")
        config.vision_config = None
        return config


class Model(MultimodalModel):
    """MLX-LM interface to the assigned text decoder and its local caches."""

    _omlx_supports_rank_zero_logits = True

    @property
    def model(self) -> MistralLarge5Model:
        return self.language_model.model

    @property
    def layers(self) -> list[MistralLarge5DecoderLayer]:
        return self.model.pipeline_layers

    @property
    def _omlx_output_vocab_size(self) -> int:
        return self.config.vocab_size

    def make_cache(self) -> list:
        return self.language_model.make_cache()

    def generation_session(
        self,
        group: mx.distributed.Group,
        *,
        check: Callable[[], int],
        max_context: int,
        mtp_path: Path | None = None,
        execution: ExecutionSettings | None = None,
    ) -> NanoSession:
        """Create a private two-rank decoder. The memory check returns available bytes."""
        return NanoSession(self, group, check, max_context, mtp_path, execution)

    def _omlx_stage_cache_bytes(self, dtype_size: float) -> tuple[int, int]:
        """Per-token attention storage and fixed recurrent state for this stage."""
        per_token = fixed = 0
        for layer in self.layers:
            attn = layer.self_attn
            if layer.is_linear_attention:
                # GDP keeps an fp32 recurrent matrix and a short input history.
                fixed += attn.num_v_heads * attn.head_k_dim * attn.head_v_dim * 4
                fixed += (attn.conv_kernel_size - 1) * attn.conv_dim * dtype_size
            else:
                per_token += (attn.k_size + attn.v_size) * dtype_size
                # Sparse MQA stores just one key and a zero-width value per index.
                if attn.indexer is not None:
                    per_token += attn.indexer.head_dim * dtype_size
        return int(per_token), int(fixed)

    def __call__(
        self,
        inputs: mx.array,
        cache: list | None = None,
        skip_logits: bool = False,
        **kwargs,
    ) -> mx.array:
        return self.language_model(
            inputs, cache=cache, skip_logits=skip_logits, **kwargs
        ).logits


def load_pipeline_stage(
    model_path: str | Path,
    group: mx.distributed.Group,
    *,
    engram_ssd_offload: bool = False,
    nano_session: bool = False,
) -> Model:
    """Apply the worker's layer assignment before reading any tensor data."""
    root = Path(model_path)
    config = ModelArgs.from_dict(json.loads((root / "config.json").read_text()))
    model = Model(config, pipeline_group=group)
    stage = model.model
    excluded = tuple(
        i
        for i in range(config.text_config.num_hidden_layers)
        if not stage.start_idx <= i < stage.end_idx
    )
    # MLX filename loads are lazy. File-object loads eagerly read a full shard.
    load_weights(
        model,
        root,
        lazy=True,
        excluded_layers=excluded,
        skip_lm_head=nano_session and stage.start_idx == 0 and group.rank() == 1,
    )
    materialize_parameters_progressively(
        model.parameters(), mx_module=mx, tree_flatten=tree_flatten
    )
    return model
