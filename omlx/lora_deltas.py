"""LoRA deltas that live beside the weights, so a switch is a rebind.

An expert LoRA cannot wrap a projection: the routed experts run as one packed
stack, and the adapter is a per-expert low-rank update. The arrays are held
here, off the module tree, and the runtimes read them where the experts run.
Swapping one adapter for another rewrites the holder and bumps the KV cache
signature; nothing about the model is rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class ExpertDelta:
    """Per-expert low-rank deltas of one MoE block, rank ``r``.

    gate/up: ``gate(x) += scale * (A_gu[k] x) . B_gu[k, e]``
    down:    ``down(y) += scale * (A_dn[e] y) . B_dn``

    ``a_gu`` is [2, r, hidden] (shared) or [2, experts, r, hidden]; ``b_gu`` is
    [2, experts, inter, r]; ``a_dn`` is [experts, r, inter] or [1, r, inter];
    ``b_dn`` is [hidden, r]. The planner materializes the broadcast side of the
    weights it keeps per expert.
    """

    scale: float
    a_gu: mx.array | None = None
    b_gu: mx.array | None = None
    a_dn: mx.array | None = None
    b_dn: mx.array | None = None

    @property
    def rank(self) -> int:
        for array in (self.a_gu, self.a_dn):
            if array is not None:
                return array.shape[-2]
        raise ValueError("an expert delta needs a gate/up or a down term")

    @property
    def experts(self) -> int:
        """The expert count the arrays are indexed by."""
        for array, axis in ((self.b_gu, 1), (self.a_dn, 0)):
            if array is not None:
                return array.shape[axis]
        raise ValueError("an expert delta needs a gate/up or a down term")

    def gate_up(self, x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
        """Per-slot gate and up biases, shaped [rows, k, inter]."""
        if self.a_gu is None or self.b_gu is None:
            raise ValueError("this delta has no gate/up term")
        rows = x.size // x.shape[-1]
        k = indices.size // rows
        idx = indices.reshape(rows, k).astype(mx.uint32)
        flat = x.reshape(rows, x.shape[-1]).astype(mx.float32)
        # a_gu is [2, rank, hidden] or [2, experts, rank, hidden].
        if self.a_gu.ndim == 3:
            s = mx.einsum("nh,trh->ntr", flat, self.a_gu.astype(mx.float32))
            s = mx.broadcast_to(s[:, None], (rows, k, 2, s.shape[-1]))
        else:
            picked = mx.take(self.a_gu, idx, axis=1)
            s = mx.einsum("nh,tnkrh->ntkr", flat, picked.astype(mx.float32))
            s = s.transpose(0, 2, 1, 3)
        s = s * self.scale
        b = mx.take(self.b_gu, idx, axis=1).astype(x.dtype)
        gate = mx.einsum("nkr,nkir->nki", s[:, :, 0, :], b[0]).astype(x.dtype)
        up = mx.einsum("nkr,nkir->nki", s[:, :, 1, :], b[1]).astype(x.dtype)
        return gate, up

    def down(self, y: mx.array, indices: mx.array, rows: int) -> mx.array:
        """Per-slot down biases, shaped [rows, k, hidden]."""
        if self.a_dn is None or self.b_dn is None:
            raise ValueError("this delta has no down term")
        k = indices.size // rows
        idx = indices.reshape(rows, k).astype(mx.uint32)
        slots = y.reshape(rows, k, y.shape[-1]).astype(mx.float32)
        if self.a_dn.shape[0] == 1:
            s = mx.einsum("nkh,rh->nkr", slots, self.a_dn[0])
        else:
            picked = mx.take(self.a_dn, idx, axis=0)
            s = mx.einsum("nkh,nkrh->nkr", slots, picked.astype(mx.float32))
        return mx.einsum("nkr,hr->nkh", s * self.scale, self.b_dn).astype(y.dtype)


class DeltaHolder:
    """The expert delta of one MoE block, rebound when the adapter switches."""

    __slots__ = ("delta", "signature")

    def __init__(self):
        self.delta: ExpertDelta | None = None
        self.signature = ""


def holder(moe: nn.Module) -> DeltaHolder:
    """The holder of one MoE block, created on first use."""
    found = getattr(moe, "_omlx_delta_holder", None)
    if found is None:
        found = DeltaHolder()
        object.__setattr__(moe, "_omlx_delta_holder", found)
    return found


def expert_delta(moe: nn.Module) -> ExpertDelta | None:
    found = getattr(moe, "_omlx_delta_holder", None)
    return None if found is None else found.delta


def set_expert_delta(
    moe: nn.Module, delta: ExpertDelta | None, signature: str = ""
) -> None:
    """Bind the delta one MoE block applies, and drop plans built without it."""
    inner = getattr(moe, "experts", None)
    targets = [moe] if not isinstance(inner, nn.Module) else [moe, inner]
    if delta is not None:
        # The block is built on the prefill thread, and MLX binds a lazy array
        # to the stream of the thread that made it, so evaluate here.
        mx.eval(*(a for a in (delta.a_gu, delta.b_gu, delta.a_dn, delta.b_dn)
                  if a is not None))
    for target in targets:
        found = holder(target)
        found.delta, found.signature = delta, signature
        object.__setattr__(target, "_omlx_lora_signature", signature or None)
        blocks = getattr(target, "_blocks", None)
        if blocks is not None:
            blocks.clear()
        if getattr(target, "_trellis_block", None) is not None:
            object.__setattr__(target, "_trellis_block", None)


@dataclass(frozen=True)
class ProjDelta:
    """A low-rank delta bound to one oQh projection that must stay trellis coded."""

    scale: float
    a: mx.array  # [rank, in]
    b: mx.array  # [out, rank]

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        s = mx.einsum("ni,ri->nr", flat, self.a.astype(mx.float32))
        out = mx.einsum("nr,or->no", s * self.scale, self.b.astype(mx.float32))
        return out.astype(x.dtype).reshape(*lead, out.shape[-1])


class ProjHolder:
    """The projection delta of one oQh projection, rebound when the adapter switches."""

    __slots__ = ("delta", "signature")

    def __init__(self):
        self.delta: ProjDelta | None = None
        self.signature = ""


def proj_delta(module: nn.Module) -> ProjDelta | None:
    found = getattr(module, "_omlx_proj_holder", None)
    return None if found is None else found.delta


def set_proj_delta(
    module: nn.Module, delta: ProjDelta | None, signature: str = ""
) -> None:
    """Bind a projection delta where the projection's callers can read it."""
    found = getattr(module, "_omlx_proj_holder", None)
    if found is None:
        found = ProjHolder()
        object.__setattr__(module, "_omlx_proj_holder", found)
    if delta is not None:
        mx.eval(delta.a, delta.b)
    found.delta, found.signature = delta, signature
    object.__setattr__(module, "_omlx_lora_signature", signature or None)
