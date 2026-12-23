# SPDX-License-Identifier: Apache-2.0
"""Take Qwen3.5/3.6 prefill tail snapshots inside the chunk that passes them.

The prefill stops once at each tail position (a shared tail such as the system
prefix end, and the start of the generation prompt) so the recurrent state
there can be stored for the next turn of the conversation. Each stop costs one
more model pass for a handful of tokens: on Qwen3.8-27B with a 128K-token
cached document, the 6-token tail chunk takes ~170 ms (all weights are read
again and every attention layer runs again).

This patch implements the scheduler's tail-capture hooks for mlx-vlm's Qwen3.5
language model. A Gated DeltaNet layer whose cache carries capture offsets runs
its projections and causal conv once over the whole chunk, splits only the
recurrence at each offset, and keeps the conv window and recurrent state there.
Attention layers need nothing: their KV is sliced at the tail when the prompt
is stored.

Fail-closed: only unmasked single-row prefill chunks are split; any other
chunk keeps no state and the scheduler stores no snapshot for it.
"""

from __future__ import annotations

import copy
import logging

import mlx.core as mx
import mlx.nn as nn

try:
    from mlx_vlm.models.qwen3_5 import language as lang
except ImportError:
    lang = None

logger = logging.getLogger(__name__)

_PATCHED = False
_CAPTURE_AT = "_omlx_capture_at"
_CAPTURED = "_omlx_captured"


def _capture_forward(self, inputs, cache, offsets):
    batch, length, _ = inputs.shape
    mixed_qkv = self.in_proj_qkv(inputs)
    z = self.in_proj_z(inputs).reshape(batch, length, -1, self.head_v_dim)
    b, a = self._project_gates(inputs)
    conv_state = cache[0]
    if conv_state is None or conv_state.shape[0] != batch:
        conv_state = mx.zeros(
            (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
        )
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    width = self.conv_kernel_size - 1
    conv_at = [mx.contiguous(conv_input[:, c : c + width]) for c in offsets]
    cache.update_window(0, conv_input, width, lengths=cache.lengths)
    conv_out = nn.silu(self.conv1d(conv_input))
    q, k, v = [
        t.reshape(batch, length, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]
    q, k = self._normalize_qk(q, k)
    # Resolved at call time: oMLX rebinds the module's prefill kernel.
    update = lang.gated_delta_update
    outs, state_at, start = [], [], 0
    for end in (*offsets, length):
        out, _ = update(
            q[:, start:end],
            k[:, start:end],
            v[:, start:end],
            a[:, start:end],
            b[:, start:end],
            self.A_log,
            self.dt_bias,
            mask=None,
            use_kernel=not self.training,
            cache=cache,
        )
        outs.append(out)
        state_at.append(cache[1])
        start = end
    out = mx.concatenate(outs, axis=1)
    if hasattr(cache, "advance"):
        cache.advance(length)
        lang._qwen3_5_advance_lengths_info(cache, length)
    setattr(cache, _CAPTURED, list(zip(conv_at, state_at)))
    out = self.norm(out, z)
    return self.out_proj(out.reshape(batch, length, -1))


def _can_capture_tail(self, cache: list) -> bool:
    """Prefix-cache hook: every recurrent layer is a patched Gated DeltaNet."""
    return len(cache) == len(self.layers) and all(
        isinstance(layer.linear_attn, lang.Qwen3_5GatedDeltaNet)
        for layer in self.layers
        if layer.is_linear
    )


def _arm_tail_capture(self, cache: list, offsets: list[int]) -> None:
    """Prefix-cache hook: the next forward also keeps the state after each of
    its first ``offsets`` tokens, for ``take_tail_capture``."""
    for layer, c in zip(self.layers, cache):
        if layer.is_linear:
            setattr(c, _CAPTURE_AT, offsets)


def _take_tail_capture(self, cache: list) -> list[list]:
    """``cache`` as a prefill stopping at each armed offset leaves it: the
    recurrent layers are shallow copies holding the kept arrays, the attention
    caches are the live ones, past the offsets. Empty when a layer kept none."""
    kept = [
        c.__dict__.pop(_CAPTURED, None) if layer.is_linear else None
        for layer, c in zip(self.layers, cache)
    ]
    if any(k is None for layer, k in zip(self.layers, kept) if layer.is_linear):
        return []
    out = []
    for index in range(len(next(k for k in kept if k is not None))):
        snapshot = []
        for c, k in zip(cache, kept):
            if k is None:
                snapshot.append(c)
                continue
            proxy = copy.copy(c)
            proxy.cache = list(k[index])
            snapshot.append(proxy)
        out.append(snapshot)
    return out


def apply_qwen35_gdn_tail_capture_patch() -> bool:
    """Patch mlx-vlm's Qwen3.5 Gated DeltaNet and language model; True when the
    patch is in place."""
    global _PATCHED
    if _PATCHED:
        return True
    if lang is None:
        return False
    cls = lang.Qwen3_5GatedDeltaNet
    original = cls.__call__

    def call(self, inputs, mask=None, cache=None):
        offsets = cache.__dict__.pop(_CAPTURE_AT, None) if cache is not None else None
        if offsets is not None:
            batch, length, _ = inputs.shape
            if mask is None and batch == 1 and offsets[0] > 0 and offsets[-1] < length:
                return _capture_forward(self, inputs, cache, offsets)
        return original(self, inputs, mask=mask, cache=cache)

    cls.__call__ = call
    lang.LanguageModel.can_capture_tail = _can_capture_tail
    lang.LanguageModel.arm_tail_capture = _arm_tail_capture
    lang.LanguageModel.take_tail_capture = _take_tail_capture
    _PATCHED = True
    logger.info("Qwen3.5 GDN tail capture on")
    return True
