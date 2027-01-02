# SPDX-License-Identifier: Apache-2.0
"""Fused greedy quantized lm_head argmax for T=1 decode steps."""

from __future__ import annotations

import logging
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

try:
    from mlx_vlm.models.quantized_verifier import (
        optimized_affine_argmax,
        supports_optimized_affine_head,
    )
except ImportError:
    optimized_affine_argmax = None
    supports_optimized_affine_head = None

logger = logging.getLogger(__name__)


def _is_greedy_batch(gen_batch: Any) -> bool:
    samplers = getattr(gen_batch, "samplers", None)
    sampler = samplers[0] if samplers and samplers[0] is not None else getattr(
        gen_batch, "fallback_sampler", None
    )
    if sampler is None:
        return True
    return getattr(sampler, "temp", 0.0) == 0.0


def _resolve_greedy_head(model: Any) -> Optional[tuple[Any, nn.QuantizedLinear]]:
    """Return ``(inner_model, lm_head)`` when ``model`` is safe for T=1 fused argmax."""
    if supports_optimized_affine_head is None:
        return None
    cached = getattr(model, "_omlx_greedy_head_cache", False)
    if cached is not False:
        return cached
    resolved = _probe_greedy_head(model)
    try:
        model._omlx_greedy_head_cache = resolved
    except Exception:
        pass
    return resolved


def _probe_greedy_head(model: Any) -> Optional[tuple[Any, nn.QuantizedLinear]]:
    if getattr(model, "_omlx_greedy_head_skip", False):
        return None
    lang = getattr(model, "_language_model", None) or getattr(
        model, "language_model", None
    )
    if lang is None:
        lang = model
    if getattr(lang, "_omlx_greedy_head_skip", False):
        return None
    args = getattr(lang, "args", None) or getattr(lang, "config", None)
    if args is not None:
        if getattr(args, "tie_word_embeddings", False):
            return None
        for attr in (
            "final_logit_softcapping",
            "logit_scale",
            "output_scale",
            "unpadded_vocab_size",
        ):
            if getattr(args, attr, None) is not None:
                return None
    inner = getattr(lang, "model", None)
    lm_head = getattr(lang, "lm_head", None)
    if inner is None or not callable(inner) or lm_head is None:
        return None
    if not isinstance(lm_head, nn.QuantizedLinear) or "bias" in lm_head:
        return None
    if not supports_optimized_affine_head(lm_head):
        return None
    # Models whose outer __call__ runs extra work (such as VLM multimodal
    # wrappers or LoRA hooks) stay on the standard forward path.
    if lang is not model and getattr(model, "_language_model", None) is None:
        return None
    return inner, lm_head


def apply_greedy_argmax_head_patch() -> bool:
    """Wrap ``GenerationBatch._step`` to skip T=1 logit materialization on greedy decode.

    Only engages when ``_omlx_skip_logprobs`` is True, batch size is 1, there
    are no active logits processors, temperature is 0, and ``lm_head`` is an
    eligible affine ``QuantizedLinear``. Multi-token verify steps (T > 1) are
    never routed here.
    """
    if optimized_affine_argmax is None:
        return False
    try:
        from mlx_lm.generate import GenerationBatch
    except ImportError:
        return False
    if getattr(GenerationBatch, "_omlx_greedy_argmax_patched", False):
        return True

    original_step = GenerationBatch._step

    def patched_step(self):
        if (
            not getattr(self, "_omlx_skip_logprobs", False)
            or len(self.uids) != 1
            or any(self.logits_processors)
            or not _is_greedy_batch(self)
            or not mx.metal.is_available()
            or mx.default_device() != mx.gpu
        ):
            return original_step(self)
        pair = _resolve_greedy_head(self.model)
        if pair is None:
            return original_step(self)

        inner, lm_head = pair
        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens

        hidden = inner(inputs[:, None], cache=self.prompt_cache)
        if not isinstance(hidden, mx.array):
            return original_step(self)
        last_hidden = hidden[:, -1:, :]
        sampled = optimized_affine_argmax(lm_head, last_hidden)
        if sampled is None:
            logits = lm_head(last_hidden)[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            sampled = mx.argmax(logprobs, axis=-1)
            self._next_tokens = sampled.reshape(-1)
            self._next_logprobs = list(logprobs)
            mx.async_eval(self._next_tokens, self._next_logprobs)
        else:
            self._next_tokens = sampled.reshape(-1).astype(mx.uint32)
            self._next_logprobs = [None]
            mx.async_eval(self._next_tokens)

        mx.eval(inputs, self._current_logprobs)
        token_ids = inputs.tolist()
        for sti, ti in zip(self.tokens, token_ids):
            sti.append(ti)
        return token_ids, self._current_logprobs

    GenerationBatch._step = patched_step
    GenerationBatch._omlx_greedy_argmax_patched = True
    GenerationBatch._omlx_greedy_argmax_original_step = original_step
    logger.debug("Greedy quantized argmax head patch applied to GenerationBatch._step")
    return True


__all__ = ["apply_greedy_argmax_head_patch"]
