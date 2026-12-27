# SPDX-License-Identifier: Apache-2.0
"""Sequential Multi-Token Prediction (MTP) drafter for Mistral Large 5."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache

from .config import TextConfig
from .moe import ClampedReLU2FeedForward, MistralLatentMoE
from .sparse_mqa import MistralSparseMQAAttention


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + ShortcutLatentMoE layer for ML5 MTP."""

    def __init__(self, config: TextConfig, mtp_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        dsa = mtp_cfg.get("dsa") or {}
        self.self_attn = MistralSparseMQAAttention(
            config,
            has_indexer=bool(dsa.get("topk")),
            index_topk=int(dsa["topk"]) if dsa.get("topk") else None,
            index_n_heads=int(dsa.get("n_heads", config.index_n_heads)),
            index_head_dim=int(dsa.get("head_dim", config.index_head_dim)),
            indexer_norm_eps=float(dsa.get("norm_eps", config.indexer_norm_eps)),
        )
        self.has_shortcut = bool(mtp_cfg.get("shortcut_moe"))
        is_moe = bool(mtp_cfg.get("is_moe", True))
        if is_moe:
            self.mlp: nn.Module = MistralLatentMoE(
                config, has_shortcut=self.has_shortcut, uses_wide_residual=False
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                config.hidden_size,
                config.intermediate_size,
                config.activation_tanh_clamp_scale,
            )

    def __call__(
        self,
        hidden_states: mx.array,
        residual: mx.array | None,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> tuple[mx.array, mx.array]:
        residual = hidden_states if residual is None else residual + hidden_states
        normed_attn = self.input_layernorm(residual)

        shortcut_in = residual if self.has_shortcut else None
        attn_out, _ = self.self_attn(normed_attn, mask=mask, cache=cache)
        residual = residual + attn_out
        normed_ffn = self.post_attention_layernorm(residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            ffn_out = self.mlp(normed_ffn, routed_in)
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


class MistralLarge5MTP(nn.Module):
    """Shared sequential MTP draft head for Mistral Large 5."""

    def __init__(self, config: TextConfig, mtp_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.mtp_cfg = mtp_cfg
        self.depth = int(mtp_cfg.get("depth", 3))
        self.num_layers = int(mtp_cfg.get("n_layers", 1))
        self.norm_strategy = str(mtp_cfg.get("norm_strategy", "megatron"))

        if self.norm_strategy == "megatron":
            self.norm_e: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.norm_h: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.norm_e = None
            self.norm_h = None

        self.eagle_linear = nn.Linear(
            config.hidden_size * 2, config.hidden_size, bias=False
        )
        self.layers = [
            MistralLarge5MTPDecoderLayer(config, mtp_cfg)
            for _ in range(self.num_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def make_cache(self) -> list[Any]:
        """Return flat per-layer KVCache entries so batch_generator._mtp_head_trim_to trims directly."""
        caches: list[Any] = []
        for layer in self.layers:
            caches.append(KVCache())
            if layer.self_attn.has_indexer:
                caches.append(KVCache())
        return caches

    def _project_inputs(
        self, inputs_embeds: mx.array, hidden_states: mx.array
    ) -> mx.array:
        if self.norm_e is not None and self.norm_h is not None:
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)
        inputs = mx.concatenate([inputs_embeds, hidden_states], axis=-1)
        return self.eagle_linear(inputs)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        embed_tokens: nn.Module,
        cache: list[Any] | None = None,
    ) -> mx.array:
        x = self._project_inputs(embed_tokens(input_ids), hidden_states)
        first_kv = None
        if cache:
            first_kv = cache[0][0] if isinstance(cache[0], CacheList) else cache[0]
        mask = create_attention_mask(x, first_kv)

        residual: mx.array | None = None
        cache_idx = 0
        for layer in self.layers:
            layer_cache: Any = None
            if cache:
                if isinstance(cache[cache_idx], CacheList):
                    layer_cache = cache[cache_idx]
                    cache_idx += 1
                elif layer.self_attn.has_indexer:
                    layer_cache = cache[cache_idx : cache_idx + 2]
                    cache_idx += 2
                else:
                    layer_cache = cache[cache_idx]
                    cache_idx += 1
            x, residual = layer(x, residual, mask=mask, cache=layer_cache)

        return self.norm(residual + x) if residual is not None else self.norm(x)
