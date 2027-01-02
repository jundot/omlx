# SPDX-License-Identifier: Apache-2.0
"""``mlx_lm.models.qwen4_moe``: Qwen4 MoE for a cluster rank.

The layers and kernels are the vendored mlx-vlm tree's. This adds a text-only
root and a forward over one pipeline stage. Single-node serving does not use
this module.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.utils import load_model

from omlx.cluster.pipeline_compat import _cache_dependency
from omlx.cluster.progressive_loading import materialize_parameters_progressively
from omlx.model_discovery import _VISION_WEIGHT_PREFIXES
from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    apply_mlx_vlm_qwen4_exp_compat_patch,
    configure_qwen4_exp_runtime,
)

# ``mlx_vlm.models.qwen4_exp`` resolves to oMLX's vendored tree only after this.
apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp import language as _language  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig  # noqa: E402
from mlx_vlm.models.qwen4_exp.qwen4_exp import Model as _VisionModel  # noqa: E402

# Read by the planner, which would otherwise refuse a checkpoint with a vision
# config. The worker replaces the inherited PipelineMixin.pipeline with the
# planner's split.
SUPPORTS_PIPELINE = True
CLUSTER_UNLOADED_WEIGHT_PREFIXES = ("mtp.", "language_model.mtp.")


def pipeline_stage_starts(config: dict[str, Any]) -> tuple[int, ...]:
    """Layers a later stage may start at: those right after a sparse-attention layer.

    Every stage then ends with one. Its cache is the only one that counts
    tokens, which the stage needs for its masks and positions.
    """

    kinds = TextConfig.from_dict(config["text_config"]).layer_types
    return tuple(
        i for i in range(1, len(kinds)) if kinds[i - 1] == "qwen_sparse_attention"
    )


def ssd_table_tensors(config: dict[str, Any]) -> frozenset[str]:
    """N-gram table tensors a rank can leave on SSD."""

    text = TextConfig.from_dict(config["text_config"])
    return frozenset(
        f"language_model.model.layers.{layer_id - 1}.ple.ple_embedding."
        f"ngram_embedding.shards.{shard}.{name}"
        for layer_id in text.ple_layer_ids
        for shard in range(text.split_ngram_parts)
        for name in ("weight", "scales", "biases")
    )


class ModelArgs(ModelConfig):
    """``ModelConfig`` with the nested configs built, as mlx-vlm's loader does."""

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> ModelArgs:
        text_config = TextConfig.from_dict(params["text_config"])
        return super().from_dict(
            {**params, "text_config": text_config, "vision_config": None}
        )


class PipelinedTextModel(_language.Qwen4ExpModel, PipelineMixin):
    """``Qwen4ExpModel`` that may hold one pipeline stage.

    Ranks are numbered in reverse: the highest rank holds layer 0 and rank 0
    holds the last layers and produces the output.
    """

    # The vendored __init__ does not chain to PipelineMixin.__init__.
    pipeline_rank = 0
    pipeline_size = 1
    start_idx = 0
    end_idx = None

    # Cache slots are local to this stage.
    @property
    def fa_idx(self) -> int:
        return next(i for i, x in enumerate(self.pipeline_layers) if not x.is_linear)

    @property
    def ssm_idx(self) -> int:
        return next((i for i, x in enumerate(self.pipeline_layers) if x.is_linear), 0)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: Any = None,
        position_ids: mx.array | None = None,
        **kwargs: Any,
    ) -> mx.array:
        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size
        layers = self.pipeline_layers
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        h = mx.tile(h, (1, 1, self.args.hc_count))
        if cache is None:
            cache = [None] * len(layers)
        fa_mask = _language._create_qwen3_5_attention_mask(h, cache[self.fa_idx])
        ssm_mask = _language.q35_language._create_qwen3_5_ssm_mask(
            h, cache[self.ssm_idx]
        )
        if mask is not None and mask.ndim == 2:
            ssm_mask = mask

        # Later stages use the embedding only as the shape to receive into.
        boundary_dtype = h.dtype
        if pipeline_rank < pipeline_size - 1:
            h = mx.distributed.recv_like(h, pipeline_rank + 1)

        for layer, layer_cache in zip(layers, cache):
            if "ple" in layer:
                layer["ple"].ple_embedding.schedule_host_inputs(inputs, layer_cache)
        defer_write = _language.hc_fused.write_enabled()
        eager = (
            _language._EAGER_DISPATCH
            and h.shape[0] * h.shape[1] <= _language._EAGER_DISPATCH_MAX_ROWS
        )
        write = None
        for i, (layer, layer_cache) in enumerate(zip(layers, cache)):
            h = layer(
                h,
                inputs,
                mask=ssm_mask if layer.is_linear else fa_mask,
                cache=layer_cache,
                position_ids=position_ids,
                write=write,
                defer_write=defer_write,
            )
            if defer_write:
                h, write = h[0], h[1:]
            if eager and (
                i < _language._EAGER_DISPATCH_WARMUP
                or i % _language._EAGER_DISPATCH_EVERY == 0
            ):
                mx.async_eval(h, *(write or ()))

        if pipeline_rank != 0:
            if write is not None:
                h = _language._hc_write(h, *write)
            h = mx.distributed.send(h.astype(boundary_dtype), pipeline_rank - 1)
            # A batched sparse-attention cache derives its keys, so they cannot
            # carry the send.
            _cache_dependency(cache[self.ssm_idx], h, mx)
            # Only rank 0's rows of the gather are kept.
            out = h[..., : self.args.hidden_size]
        elif write is not None:
            out, _ = self.hyper_connection_mixer(h, write=write)
        else:
            out = self.hyper_connection_mixer(h)
        if pipeline_size > 1:
            out = mx.distributed.all_gather(out.astype(boundary_dtype))[: h.shape[0]]
        return out


class Model(_VisionModel):
    """Qwen4 MoE text model, presented the way mlx-lm loads and serves one."""

    # Worker ranks may advance their stage without the vocabulary projection.
    _omlx_supports_rank_zero_logits = True

    def __init__(self, args: ModelArgs) -> None:
        super().__init__(args)
        self.args = args
        self.model_type = args.model_type
        # Same instance and parameters, with the pipeline contract added.
        self.language_model.model.__class__ = PipelinedTextModel

    def __call__(
        self, inputs: mx.array, cache: Any = None, skip_logits: bool = False
    ) -> Any:
        if skip_logits:
            return self.language_model.model(inputs, cache=cache)
        return self.language_model(inputs, cache=cache).logits

    @property
    def model(self) -> PipelinedTextModel:
        """mlx-lm and the worker read the pipeline stage from ``model.model``."""

        return self.language_model.model

    @property
    def layers(self) -> list:
        return self.language_model.model.pipeline_layers

    @property
    def _omlx_output_vocab_size(self) -> int:
        return int(self.args.text_config.vocab_size)

    def make_cache(self) -> list:
        # The vendored make_cache only reads ``layers``; give it this stage's.
        return _language.LanguageModel.make_cache(SimpleNamespace(layers=self.layers))

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return super().sanitize(
            {
                key: value
                for key, value in weights.items()
                if not key.startswith(_VISION_WEIGHT_PREFIXES)
            }
        )


def load_pipeline_stage(
    model_path: Any, group: Any, *, engram_ssd_offload: bool = False
) -> Model:
    """This rank's stage of a checkpoint, text model only."""

    configure_qwen4_exp_runtime(
        model_path, mode="mmap" if engram_ssd_offload else "resident"
    )
    model, _ = load_model(Path(model_path), lazy=True)
    model.model.pipeline(group)
    materialize_parameters_progressively(
        model.parameters(), mx_module=mx, tree_flatten=tree_flatten
    )
    return model
