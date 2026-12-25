"""Low-rank adapter terms kept beside the quantized weights.

A routed expert LoRA cannot wrap a projection, because the experts run as one
packed stack; its update is held per expert and read where the experts run.
Switching adapters rewrites the holder and moves the KV cache signature, so
nothing in the model is rebuilt.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class ExpertDelta:
    """Low-rank update of one MoE block's routed experts, of rank r.

    gate/up: gate(x) += scale * (A_gu x) . B_gu
    down:    down(y) += scale * (A_dn y) . B_dn

    a_gu is [2, rank, hidden], or [2, experts, rank, hidden] when per expert;
    b_gu is [2, experts, inter, rank]; a_dn is [experts, rank, inter] or
    [1, rank, inter]; b_dn is [hidden, rank]. The planner writes out the side
    that is broadcast over experts.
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
        """Number of experts the arrays index."""
        for array, axis in ((self.b_gu, 1), (self.a_dn, 0)):
            if array is not None:
                return array.shape[axis]
        raise ValueError("an expert delta needs a gate/up or a down term")

    def gate_up(self, x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
        """Gate and up bias for each routed slot, [rows, k, inter]."""
        if self.a_gu is None or self.b_gu is None:
            raise ValueError("this delta has no gate/up term")
        rows = x.size // x.shape[-1]
        k = indices.size // rows
        idx = indices.reshape(rows, k).astype(mx.uint32)
        flat = x.reshape(rows, x.shape[-1]).astype(mx.float32)
        # [2, rank, hidden], or [2, experts, rank, hidden] when packed.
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
        """Down bias for each routed slot, [rows, k, hidden]."""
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
    """The expert delta bound to a MoE block, or None."""

    __slots__ = ("delta", "signature")

    def __init__(self):
        self.delta: ExpertDelta | None = None
        self.signature = ""


def holder(moe: nn.Module) -> DeltaHolder:
    """The per-block holder, made on first use."""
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
    """Bind the delta a MoE block applies, dropping plans built without it."""
    inner = getattr(moe, "experts", None)
    targets = [moe] if not isinstance(inner, nn.Module) else [moe, inner]
    if delta is not None:
        # MLX ties a lazy array to the thread that made it, and the block is
        # built on the prefill thread, so evaluate the delta here.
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
    """A low-rank term on one projection that has to stay quantized."""

    scale: float
    a: mx.array  # [rank, in]
    b: mx.array  # [out, rank]

    def __call__(self, x: mx.array) -> mx.array:
        lead = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        n = flat.shape[0]
        if n == 0:
            return mx.zeros((*lead, self.b.shape[0]), dtype=x.dtype)
        # Fixed 64-row chunks keep the einsum's accumulation order identical
        # at any row count, so verify rows round exactly as one-row decode.
        a = self.a.astype(mx.float32)
        b = self.b.astype(mx.float32)
        outs = []
        for start in range(0, n, 64):
            chunk = flat[start : start + 64]
            rows = chunk.shape[0]
            if rows < 64:
                chunk = mx.concatenate(
                    [chunk, mx.zeros((64 - rows, chunk.shape[1]), dtype=chunk.dtype)]
                )
            s = mx.einsum("ni,ri->nr", chunk, a)
            outs.append(mx.einsum("nr,or->no", s * self.scale, b)[:rows])
        out = mx.concatenate(outs)
        return out.astype(x.dtype).reshape(*lead, out.shape[-1])


class ProjHolder:
    """The delta bound to a projection, or None."""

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
    """Bind a delta where the projection's callers read it."""
    found = getattr(module, "_omlx_proj_holder", None)
    if found is None:
        found = ProjHolder()
        object.__setattr__(module, "_omlx_proj_holder", found)
    if delta is not None:
        mx.eval(delta.a, delta.b)
    found.delta, found.signature = delta, signature
    object.__setattr__(module, "_omlx_lora_signature", signature or None)
