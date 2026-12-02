# SPDX-License-Identifier: Apache-2.0
"""Map a Looped-Qwen3.8 adapter's safetensors keys to roles, and fold its
low-rank weights — the load-time half of the loop (CPU/numpy; the forward in
Slice C runs this on the GPU via MLX).

Every numeric rule here is an exact port of splash PR #921's
``LoopedQwen4Exp.cpp`` (loadLoraPair fold, per-pass gates) and its constants
from ``Qwen4Exp.hpp`` — not a guess. The structural map is pinned to the real
``ckpt_final.safetensors`` header (see loopedSplash.md), so classification
reads names, never invents them. A role the checkpoint lacks is a hard
LoaderError, never a silent zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .loader import LoaderError, LoopConfig, TensorInfo

# GDN head geometry (Qwen4ExpLayout in runtime/model/Qwen4Exp.hpp). The
# out_proj lora_a has in_dims == gdn_value_heads*gdn_head_dimension and its
# columns are stored Grouped; only that tensor needs the Grouped->Tiled reorder.
GDN_KEY_HEADS = 16
GDN_VALUE_HEADS = 48
GDN_HEAD_DIMENSION = 128
_GDN_OUT_DIMS = GDN_VALUE_HEADS * GDN_HEAD_DIMENSION  # 6144

# The projection families a layer can carry (LoopedQwen4Exp.cpp loadLayerLora).
# (key-suffix under the layer prefix, whether it may take the GDN reorder).
LORA_PROJECTIONS: tuple[tuple[str, bool], ...] = (
    ("linear_attn.in_proj_qkv", False),
    ("linear_attn.in_proj_z", False),
    ("linear_attn.in_proj_b", False),
    ("linear_attn.in_proj_a", False),
    ("linear_attn.out_proj", True),
    ("self_attn.q_proj", False),
    ("self_attn.k_proj", False),
    ("self_attn.v_proj", False),
    ("self_attn.o_proj", False),
    ("mlp.gate", False),
    ("mlp.shared_expert.gate_proj", False),
    ("mlp.shared_expert.up_proj", False),
    ("mlp.shared_expert.down_proj", False),
)


def clamp_slot(index: int, rows: int) -> int:
    """``min(index, rows-1)`` with an empty array pinned to 0 (``clampSlot``)."""
    return 0 if rows == 0 else min(index, rows - 1)


def fold_b_eff(
    lora_b: np.ndarray,
    alpha: float,
    pass_delta: np.ndarray | None = None,
    rem_delta: np.ndarray | None = None,
    pass_index: int | None = None,
    rem_index: int | None = None,
) -> np.ndarray:
    """`b_eff[o,r] = lora_b[o,r] * scale * (1 + pass_delta[pi,r] + rem_delta[ri,r])`.

    ``lora_b`` is ``[out_dims, rank]``; the gate is skipped for a coda (no pass /
    remaining index) or a missing pair, exactly as ``loadLoraPair`` folds it.
    ``scale = alpha/rank`` when both are positive, else 1.0.
    """
    out_dims, rank = lora_b.shape
    scale = (alpha / rank) if (alpha > 0.0 and rank > 0) else 1.0
    rank_scale = np.full(rank, scale, dtype=np.float32)
    if pass_delta is not None and rem_delta is not None and pass_index is not None and rem_index is not None:
        rows_p = pass_delta.shape[0]
        rows_r = rem_delta.shape[0]
        pi = clamp_slot(pass_index, rows_p)
        ri = clamp_slot(rem_index, rows_r)
        rank_scale = rank_scale * (1.0 + pass_delta[pi] + rem_delta[ri])
    return (lora_b * rank_scale[None, :]).astype(np.float32)


def gate_eff(
    base: np.ndarray,
    pass_rows: np.ndarray,
    rem_rows: np.ndarray,
    pass_index: int,
    rem_index: int,
    *,
    tanh: bool = False,
) -> np.ndarray:
    """Compose one per-pass gate vector: ``base + pass[p] + rem[r]`` (``tanh`` for
    the workspace state gate). The rows are clamped like the C++ ``clampSlot``.
    """
    width = base.shape[0]
    p = clamp_slot(pass_index, pass_rows.shape[0])
    r = clamp_slot(rem_index, rem_rows.shape[0])
    value = base + pass_rows[p, :width] + rem_rows[r, :width]
    return np.tanh(value) if tanh else value


def gdn_tiled_permutation(in_dims: int) -> np.ndarray | None:
    """Column permutation reordering a GDN out_proj ``lora_a`` from Grouped to
    Tiled head order, or ``None`` when ``in_dims`` is not the GDN out width.

    Returns ``perm`` with ``tiled[:, d] = a[:, perm[d]]``. Mirrors ``loadLoraPair``
    where ``dst_head = (h % hpk) * keyHeads + (h // hpk)``; inverting for the
    destination column gives ``h = (dst_head % keyHeads) * hpk + (dst_head // keyHeads)``.
    """
    if in_dims != _GDN_OUT_DIMS:
        return None
    hpk = GDN_VALUE_HEADS // GDN_KEY_HEADS
    perm = np.empty(in_dims, dtype=np.int64)
    for dst_head in range(GDN_VALUE_HEADS):
        src_head = (dst_head % GDN_KEY_HEADS) * hpk + (dst_head // GDN_KEY_HEADS)
        for offset in range(GDN_HEAD_DIMENSION):
            perm[dst_head * GDN_HEAD_DIMENSION + offset] = src_head * GDN_HEAD_DIMENSION + offset
    return perm


def gdn_tiled_reorder(a: np.ndarray) -> np.ndarray:
    """Apply :func:`gdn_tiled_permutation` to ``a`` ``[rank, in_dims]`` (no-op
    when the columns are not the GDN out width)."""
    perm = gdn_tiled_permutation(a.shape[-1])
    return a if perm is None else a[:, perm]


# -- structural classification (header only, no weights) -----------------------


@dataclass(frozen=True)
class LoraPair:
    """A projection's three (core) or two (coda) safetensors keys."""

    prefix: str  # e.g. "core_steps.0.layer.linear_attn.out_proj"
    gdn_reorder: bool
    gated: bool


@dataclass(frozen=True)
class AdapterSpec:
    """Which safetensors keys carry which adapter role, counted against the
    config so a missing or extra family fails at load, not silently."""

    stream_width: int
    workspace_keys: tuple[str, ...]
    core_steps: tuple[str, ...]
    core_mixers: tuple[str, ...]
    core_loras: tuple[tuple[LoraPair, ...], ...]
    coda_loras: tuple[tuple[LoraPair, ...], ...]
    ignored: tuple[str, ...] = ()

    def has_all(self, header: dict[str, TensorInfo]) -> None:
        """Raise :class:`LoaderError` naming the first required key the header
        lacks, so a wrong-convention checkpoint is refused, not mis-mapped."""
        required = list(self.workspace_keys)
        for step in self.core_mixers:
            required += [f"{step}norm.weight", f"{step}mix_a", f"{step}mix_b"]
        for pairs in self.core_loras:
            for pair in pairs:
                required += [f"{pair.prefix}.lora_a", f"{pair.prefix}.lora_b"]
        for pairs in self.coda_loras:
            for pair in pairs:
                required += [f"{pair.prefix}.lora_a", f"{pair.prefix}.lora_b"]
        for key in required:
            if key not in header:
                raise LoaderError(f"adapter is missing required tensor {key!r}")


def _layer_pairs(layer_prefix: str, *, gated: bool) -> tuple[LoraPair, ...]:
    return tuple(
        LoraPair(layer_prefix + suffix, gdn, gated) for suffix, gdn in LORA_PROJECTIONS
    )


def classify_header(header: dict[str, TensorInfo], config: LoopConfig) -> AdapterSpec:
    """Resolve a header + :class:`LoopConfig` into an :class:`AdapterSpec`.

    Uses only names and the config's core span and coda count; the workspace is
    one global set, one mixer exists per core step, and dflash bridges are
    ignored in the native path. Nothing here reads weight bytes.
    """
    hidden = header["workspace_entry.norm_s.weight"].shape[0] if "workspace_entry.norm_s.weight" in header else 0
    if hidden == 0:
        raise LoaderError("adapter has no workspace_entry.norm_s.weight (stream width unknown)")
    stream_width = hidden
    core_steps = tuple(f"core_steps.{i}" for i in range(config.core_end - config.core_start))
    core_mixers = tuple(f"{step}.mixer." for step in core_steps)
    core_loras = tuple(_layer_pairs(f"{step}.layer.", gated=True) for step in core_steps)
    coda_loras = tuple(
        _layer_pairs(f"coda.{i}.", gated=False) for i in range(config.coda_lora_layers)
    )
    workspace_keys = (
        "workspace_entry.norm_s.weight",
        "workspace_entry.norm_a.weight",
        "workspace_entry.entry_a",
        "workspace_entry.entry_b",
        "workspace_entry.g_state_base",
        "workspace_entry.g_state_pass",
        "workspace_entry.g_state_rem",
        "workspace_entry.g_mix_base",
        "workspace_entry.g_mix_pass",
        "workspace_entry.g_mix_rem",
    )
    ignored = tuple(sorted(k for k in header if k.startswith("dflash_bridges.")))
    return AdapterSpec(
        stream_width=stream_width,
        workspace_keys=workspace_keys,
        core_steps=core_steps,
        core_mixers=core_mixers,
        core_loras=core_loras,
        coda_loras=coda_loras,
        ignored=ignored,
    )
