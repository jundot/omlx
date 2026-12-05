# SPDX-License-Identifier: Apache-2.0
"""DFlash block-drafter hooks for GigaChat4 hybrid GDN + MLA models.

GigaChat4 interleaves GatedDeltaNet linear-attention layers (ArraysCache) with
MLA + sparse-indexer attention layers (CacheList of two KVCaches). Plain
attention KV trimming is not enough for rejected draft tokens, so this module:

1. Captures requested decoder-layer outputs for DFlash2 seeding and verify.
2. Records per-token (conv_state, ssm_state) snapshots in GatedDeltaNet during
   multi-token verify forwards (zero overhead on prefill or 1-token decode).
3. Restores the exact GDN recurrent state and trims both sub-caches in each
   CacheList when rolling back rejected draft tokens.
"""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn

_CAPTURE = threading.local()


class _Sink:
    """Collects outputs of requested decoder layers by call order."""

    def __init__(self, wanted: set[int]):
        self.wanted = wanted
        self.count = 0
        self.outputs: dict[int, Any] = {}

    def add(self, hidden: Any) -> None:
        if self.count in self.wanted:
            self.outputs[self.count] = hidden
        self.count += 1


def _wrap_layer(layer_cls: Any) -> None:
    if getattr(layer_cls, "_omlx_gigachat4_capture_wrapped", False):
        return
    original_call = layer_cls.__call__

    def __call__(self, *args, **kwargs):
        out = original_call(self, *args, **kwargs)
        sink = getattr(_CAPTURE, "sink", None)
        if sink is not None:
            sink.add(out)
        return out

    layer_cls.__call__ = __call__
    layer_cls._omlx_gigachat4_capture_wrapped = True


def _wrap_gdn(gdn_cls: Any) -> None:
    if getattr(gdn_cls, "_omlx_gigachat4_gdn_wrapped", False):
        return
    original_call = gdn_cls.__call__
    mod = sys.modules[gdn_cls.__module__]

    def __call__(self, inputs, mask=None, cache=None):
        if not getattr(_CAPTURE, "snapshot_gdn", False) or cache is None:
            return original_call(self, inputs, mask=mask, cache=cache)

        B, S, _ = inputs.shape
        if S <= 1:
            return original_call(self, inputs, mask=mask, cache=cache)

        nk, dk = self.num_k_heads, self.head_k_dim
        nv, dv = self.num_v_heads, self.head_v_dim
        qkvz = self.in_proj_qkvz(inputs).reshape(B, S, nk, -1)
        ba = self.in_proj_ba(inputs).reshape(B, S, nk, -1)
        q, k, v, z = mx.split(
            qkvz, [dk, 2 * dk, 2 * dk + nv // nk * dv], axis=-1
        )
        b, a = mx.split(ba, [nv // nk], axis=-1)
        v = v.reshape(B, S, nv, dv)
        z = z.reshape(B, S, nv, dv)
        b = b.reshape(B, S, nv)
        a = a.reshape(B, S, nv)

        n_keep = self.conv_kernel_size - 1
        if cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, n_keep, self.conv_dim), dtype=inputs.dtype
            )
        mixed = mx.concatenate(
            [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)],
            axis=-1,
        )
        if mask is not None:
            mixed = mx.where(mask[..., None], mixed, 0)
        conv_input = mx.concatenate([conv_state, mixed], axis=1)
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [nk, nk, nv],
                [dk, dk, dv],
            )
        ]
        q, k = mod.normalize_qk(q, k, inv_scale=dk**-0.5, eps=1e-6)
        a_f32 = a.astype(mx.float32)
        dt_bias_f32 = self.dt_bias.astype(mx.float32)

        state = cache[1]
        states = [state]
        outs = []
        for t in range(S):
            m_t = mask[:, t : t + 1] if mask is not None else None
            out_t, state = mod.gated_delta_update(
                q[:, t : t + 1],
                k[:, t : t + 1],
                v[:, t : t + 1],
                a_f32[:, t : t + 1],
                b[:, t : t + 1],
                self.A_log,
                dt_bias_f32,
                state,
                m_t,
                use_kernel=not self.training,
            )
            outs.append(out_t)
            states.append(state)

        out = mx.concatenate(outs, axis=1)
        cache[1] = state
        cache.advance(S)
        cache._omlx_gdn_snapshots = (conv_input, states, n_keep)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))

    gdn_cls.__call__ = __call__
    gdn_cls._omlx_gigachat4_gdn_wrapped = True


def _trim_cache_entry(entry: Any, rejected: int) -> bool:
    if entry is None:
        return True
    snapshots = getattr(entry, "_omlx_gdn_snapshots", None)
    if snapshots is not None:
        conv_input, states, n_keep = snapshots
        entry._omlx_gdn_snapshots = None
        total = len(states) - 1
        keep = total - rejected
        if keep < 0 or keep > total:
            return False
        entry[0] = mx.contiguous(conv_input[:, keep : keep + n_keep, :])
        entry[1] = states[keep]
        if getattr(entry, "lengths", None) is not None:
            entry.lengths = entry.lengths - rejected
        return True
    sub_caches = getattr(entry, "caches", None)
    if sub_caches is not None:
        return all(
            sub.trim(rejected) == rejected
            for sub in sub_caches
            if sub is not None
        )
    if hasattr(entry, "trim"):
        return entry.trim(rejected) == rejected
    return True


def _patch_model(model_cls: Any) -> None:
    if getattr(model_cls, "_omlx_drafter_target", False):
        return
    original_call = model_cls.__call__

    def __call__(
        self,
        inputs=None,
        cache=None,
        *args,
        return_hidden: bool = False,
        n_confirmed: int = 0,
        capture_layer_ids=None,
        **kwargs,
    ):
        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        observe = bool(
            capture_layer_ids is None
            and not return_hidden
            and scope
            and inputs is not None
            and inputs.ndim == 2
            and tuple(inputs.shape) == (len(scope), 1)
        )
        if observe:
            capture_layer_ids = list(drafter.target_layer_ids)
        if not capture_layer_ids and not return_hidden:
            return original_call(self, inputs, cache, *args, **kwargs)

        last = len(self.model.layers) - 1
        sink = _Sink({*(capture_layer_ids or ()), last})
        _CAPTURE.sink = sink
        _CAPTURE.snapshot_gdn = bool(return_hidden)
        try:
            out = original_call(self, inputs, cache, *args, **kwargs)
        finally:
            _CAPTURE.sink = None
            _CAPTURE.snapshot_gdn = False

        captures = [sink.outputs[i] for i in capture_layer_ids or ()]
        if observe:
            drafter.observe(scope, captures)
            return out
        logits = getattr(out, "logits", out)
        if return_hidden:
            return SimpleNamespace(
                logits=logits,
                hidden_states=captures + [sink.outputs[last]],
                gdn_states=None,
            )
        return SimpleNamespace(logits=logits, hidden_states=captures)

    def mtp_partial_rollback(
        self, cache, accepted: int, num_drafts: int
    ) -> bool:
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            for c in cache or ():
                if c is not None and hasattr(c, "_omlx_gdn_snapshots"):
                    c._omlx_gdn_snapshots = None
            return True
        return all(_trim_cache_entry(c, rejected) for c in cache)

    def rollback_speculative_cache(
        self, caches, gdn_states, accepted, block_size
    ):
        accepted = int(accepted)
        self.mtp_partial_rollback(caches, accepted, int(block_size) - 1)
        return accepted

    model_cls.__call__ = __call__
    model_cls.mtp_partial_rollback = mtp_partial_rollback
    model_cls.rollback_speculative_cache = rollback_speculative_cache
    model_cls._omlx_drafter_single_row = True
    model_cls._omlx_drafter_target = True


def apply(model: Any) -> bool:
    """Install GigaChat4 DFlash hooks on ``model``'s classes. Idempotent."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        return False
    for layer in layers:
        _wrap_layer(type(layer))
        if getattr(layer, "is_linear", False):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                _wrap_gdn(type(attn))
    _patch_model(type(model))
    return True
