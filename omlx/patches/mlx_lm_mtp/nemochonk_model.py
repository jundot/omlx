# SPDX-License-Identifier: Apache-2.0
"""Native depth-3 MTP support for NemoChonk (Mistral 5) in oMLX."""

from __future__ import annotations

import logging
import sys
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache

from . import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed, prompt_priming

logger = logging.getLogger(__name__)


def _is_our_method(cls: Any, attr: str, marker: str) -> bool:
    existing = cls.__dict__.get(attr)
    return getattr(existing, marker, False)


def apply() -> bool:
    """Attach native NemoChonk MTP hooks onto ``mlx_lm.models.nemochonk.Model``."""
    mod = sys.modules.get("mlx_lm.models.nemochonk")
    if mod is None:
        try:
            import mlx_lm.models.nemochonk as mod  # type: ignore
        except ImportError:
            return False

    if not hasattr(mod, "Model"):
        return False

    _register_mtp_classes(mod)
    _patch_model(mod)
    mod.Model._omlx_mtp_patched = "patch"
    return True


def _register_mtp_classes(mod: Any) -> None:
    if hasattr(mod, "NemoChonkMTPModule"):
        return

    DSAAttention = mod.DSAAttention
    LatentMoE = mod.LatentMoE

    class NemoChonkMTPLayer(nn.Module):
        def __init__(self, args: Any):
            super().__init__()
            mtp_cfg = getattr(args, "mtp", None) or {}
            mtp_dsa = mtp_cfg.get("dsa") or {}
            self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.self_attn = DSAAttention(
                args,
                topk=mtp_dsa.get("topk", args.dsa_topk),
                idx_heads=mtp_dsa.get("n_heads", args.dsa_n_heads),
                idx_head_dim=mtp_dsa.get("head_dim", args.dsa_head_dim),
                idx_norm_eps=mtp_dsa.get("norm_eps", args.dsa_norm_eps),
            )
            self.shortcut_pre_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = LatentMoE(args)

        def __call__(
            self,
            x: mx.array,
            mask: Optional[Any] = None,
            cache: Optional[Any] = None,
        ) -> mx.array:
            shortcut = self.shortcut_pre_norm(x)
            x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
            x = x + self.mlp(self.post_attention_layernorm(x), shortcut)
            return x

    class NemoChonkMTPModule(nn.Module):
        def __init__(self, args: Any):
            super().__init__()
            self.norm_h = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.norm_e = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.linear = nn.Linear(args.hidden_size * 2, args.hidden_size, bias=False)
            self.out_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            self.layer = NemoChonkMTPLayer(args)

        def __call__(
            self,
            hidden_states: mx.array,
            next_token_ids: mx.array,
            embed_tokens: nn.Embedding,
            mtp_cache: Optional[Any] = None,
        ) -> mx.array:
            e = embed_tokens(next_token_ids)
            en = self.norm_e(e)
            hn = self.norm_h(hidden_states)
            x = self.linear(mx.concatenate([en, hn], axis=-1))

            layer_cache = mtp_cache[0] if mtp_cache else None
            fa_cache = layer_cache[0] if layer_cache is not None else None
            mask = create_attention_mask(x, fa_cache, return_array=True)
            x = self.layer(x, mask=mask, cache=layer_cache)
            return self.out_norm(x)

    mod.NemoChonkMTPLayer = NemoChonkMTPLayer
    mod.NemoChonkMTPModule = NemoChonkMTPModule


def _patch_model(mod: Any) -> None:
    cls = mod.Model
    if _is_our_method(cls, "__call__", "_omlx_mtp_call_marker"):
        return

    orig_init = cls.__init__
    orig_sanitize = cls.sanitize

    def __init__(self, args: Any):
        orig_init(self, args)
        has_mtp_cfg = bool(getattr(args, "mtp", None)) or (
            getattr(args, "num_nextn_predict_layers", 0) > 0
        )
        mtp_enabled = is_mtp_active() and has_mtp_cfg
        self._omlx_mtp_decode_enabled = mtp_enabled
        if mtp_enabled:
            self.mtp = mod.NemoChonkMTPModule(args)
            self._omlx_mtp_chain = True
            self._omlx_mtp_depth = get_mtp_depth()
            self._omlx_mtp_depth_fixed = is_mtp_depth_fixed()

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        return_hidden: bool = False,
        **kwargs: Any,
    ):
        record_snaps = bool(
            return_hidden
            and cache is not None
            and inputs is not None
            and inputs.ndim == 2
            and inputs.shape[1] > 1
        )
        normed = self.model(inputs, cache=cache, record_snapshots=record_snaps)
        if not return_hidden:
            try:
                prompt_priming.maybe_capture(self, inputs, normed, cache)
            except Exception:
                logger.debug("NemoChonk MTP prompt-priming failed", exc_info=True)
        out = self.lm_head(normed)
        if return_hidden:
            return out, normed
        return out

    __call__._omlx_mtp_call_marker = True

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        mtp_cache: Any,
        return_hidden: bool = False,
        logits_keep: int = 0,
    ):
        mtp_out = self.mtp(
            hidden_states,
            next_token_ids,
            self.model.embed_tokens,
            mtp_cache,
        )
        logits_source = mtp_out
        if logits_keep and logits_source.shape[1] > logits_keep:
            logits_source = logits_source[:, -logits_keep:, :]
        logits = self.lm_head(logits_source)
        if return_hidden:
            return logits, mtp_out
        return logits

    def make_mtp_cache(self):
        if hasattr(self, "mtp"):
            return [CacheList(KVCache(), KVCache())]
        return []

    def mtp_partial_rollback(self, cache: Any, accepted: int, num_drafts: int) -> bool:
        layers = self.model.layers
        if len(cache) != len(layers):
            return False
        trim_n = num_drafts - accepted
        if trim_n <= 0:
            for layer, c in zip(layers, cache):
                if getattr(layer, "is_linear", False):
                    c._mtp_conv_snaps = None
                    c._mtp_ssm_snaps = None
            return True

        for layer, c in zip(layers, cache):
            if getattr(layer, "is_linear", False):
                conv_snaps = getattr(c, "_mtp_conv_snaps", None)
                ssm_snaps = getattr(c, "_mtp_ssm_snaps", None)
                if conv_snaps is None or ssm_snaps is None or accepted >= len(conv_snaps):
                    return False
            else:
                if not (hasattr(c, "is_trimmable") and c.is_trimmable()):
                    return False

        for layer, c in zip(layers, cache):
            if getattr(layer, "is_linear", False):
                c[0] = c._mtp_conv_snaps[accepted]
                c[1] = c._mtp_ssm_snaps[accepted]
                c._mtp_conv_snaps = None
                c._mtp_ssm_snaps = None
            else:
                c.trim(trim_n)
        return True

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        mtp_weights = {}
        if hasattr(self, "mtp"):
            for k, v in weights.items():
                if k.startswith("mtp."):
                    mtp_weights[k] = v
        base = orig_sanitize(self, weights)
        if mtp_weights:
            base.update(mtp_weights)
        return base

    cls.__init__ = __init__
    cls.__call__ = __call__
    cls.mtp_forward = mtp_forward
    cls.make_mtp_cache = make_mtp_cache
    cls.mtp_partial_rollback = mtp_partial_rollback
    cls.sanitize = sanitize
