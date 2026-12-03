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
GDN_PROJECTIONS: tuple[tuple[str, bool], ...] = (
    ("linear_attn.in_proj_qkv", False),
    ("linear_attn.in_proj_z", False),
    ("linear_attn.in_proj_b", False),
    ("linear_attn.in_proj_a", False),
    ("linear_attn.out_proj", True),
)
ATTENTION_PROJECTIONS: tuple[tuple[str, bool], ...] = (
    ("self_attn.q_proj", False),
    ("self_attn.k_proj", False),
    ("self_attn.v_proj", False),
    ("self_attn.o_proj", False),
)
# loadLayerLora asks for all thirteen, but the struct comments which are
# optional: the mixer family belongs to the layer's own kind, the MoE family is
# "present on all adapted layers".
MOE_PROJECTIONS: tuple[tuple[str, bool], ...] = (
    ("mlp.gate", False),
    ("mlp.shared_expert.gate_proj", False),
    ("mlp.shared_expert.up_proj", False),
    ("mlp.shared_expert.down_proj", False),
)
LORA_PROJECTIONS: tuple[tuple[str, bool], ...] = (
    GDN_PROJECTIONS + ATTENTION_PROJECTIONS + MOE_PROJECTIONS
)

# The key suffixes of each family, for the "a layer carries a whole family" check.
GDN_SUFFIXES: tuple[str, ...] = tuple(suffix for suffix, _ in GDN_PROJECTIONS)
ATTENTION_SUFFIXES: tuple[str, ...] = tuple(suffix for suffix, _ in ATTENTION_PROJECTIONS)
MOE_SUFFIXES: tuple[str, ...] = tuple(suffix for suffix, _ in MOE_PROJECTIONS)

# The per-core-step mixer tensors, required in full for every core step.
MIXER_KEYS: tuple[str, ...] = (
    "norm.weight", "mix_a", "mix_b", "delta_kappa",
    "dkappa_pass", "dkappa_rem", "gamma", "gamma_pass", "gamma_rem",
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
    # The layer prefix each LoRA group hangs under, so has_all can rebuild the
    # family keys from the header instead of trusting the pair list.
    core_layer_prefixes: tuple[str, ...] = ()
    coda_layer_prefixes: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()

    def has_all(self, header: dict[str, TensorInfo]) -> None:
        """Raise :class:`LoaderError` naming the first required key the header
        lacks, so a wrong-convention checkpoint is refused, not mis-mapped.

        The requirement is a family, not a fixed count: a layer carries exactly one
        mixer family and it has to be complete, so a layer carrying part of one, or
        none at all, is refused here. The MoE family is optional per layer, which is
        the guard loadLayerLora applies to it too.
        """
        required = list(self.workspace_keys)
        for step_prefix in self.core_mixers:
            required += [step_prefix + key for key in MIXER_KEYS]
        for layer_prefix, layer_pairs in zip(
            self.core_layer_prefixes + self.coda_layer_prefixes,
            self.core_loras + self.coda_loras,
        ):
            stored = {pair.prefix[len(layer_prefix):] for pair in layer_pairs}
            required += _required_layer_keys(layer_prefix, stored)
        for key in required:
            if key not in header:
                raise LoaderError(f"adapter is missing required tensor {key!r}")


def _required_layer_keys(layer_prefix: str, stored: set[str]) -> tuple[str, ...]:
    """Every projection key a layer prefix must carry.

    The mixer family is the one its stored pairs belong to -- the checkpoint picks
    one per layer -- and it has to be complete; a layer with no mixer pair, or with
    pairs of both mixers, is a wrong-convention checkpoint rather than a partial one.
    The MoE family is optional per layer, but whole when it is there at all.
    """
    families = {
        GDN_SUFFIXES: stored & set(GDN_SUFFIXES),
        ATTENTION_SUFFIXES: stored & set(ATTENTION_SUFFIXES),
        MOE_SUFFIXES: stored & set(MOE_SUFFIXES),
    }
    mixers = [f for f in (GDN_SUFFIXES, ATTENTION_SUFFIXES) if families[f]]
    if len(mixers) != 1:
        named = {0: "no", 2: "mixed GDN and attention"}.get(len(mixers), "ambiguous")
        raise LoaderError(f"adapter has {named} mixer LoRA under {layer_prefix}")
    for family, present in families.items():
        if present and present != set(family):
            missing = sorted(set(family) - present)[0]
            raise LoaderError(f"adapter is missing required tensor {layer_prefix}{missing}.lora_a")
    family = mixers[0] + (MOE_SUFFIXES if families[MOE_SUFFIXES] else ())
    return tuple(f"{layer_prefix}{suffix}.lora_{leaf}" for suffix in family for leaf in ("a", "b"))


def _layer_pairs(
    layer_prefix: str, header: dict[str, TensorInfo], *, gated: bool
) -> tuple[LoraPair, ...]:
    """The pairs a layer prefix actually stores, in :data:`LORA_PROJECTIONS` order.

    Which mixer family a step carries is a fact about the checkpoint, not a
    choice here, so the header decides. The gate deltas are not read separately:
    ``loadLoraPair`` folds a pair without them when they are absent.
    """
    pairs = []
    for suffix, gdn in LORA_PROJECTIONS:
        if f"{layer_prefix}{suffix}.lora_a" in header:
            pairs.append(LoraPair(layer_prefix + suffix, gdn, gated))
    return tuple(pairs)


def classify_header(header: dict[str, TensorInfo], config: LoopConfig) -> AdapterSpec:
    """Resolve a header + :class:`LoopConfig` into an :class:`AdapterSpec`.

    Uses only names and the config's core span and coda count; the workspace is
    one global set, one mixer exists per core step, and dflash bridges are
    ignored in the native path. Nothing here reads weight bytes.

    A layer that stores no LoRA pair at all is a hard error. The reference leaves
    such a layer unadapted (``hasGdnLora`` / ``hasAttnLora`` / and its two MoE
    guards all fall back to the stock path); adapting some families of a layer and
    not the rest is not a shape that checkpoint produces, so a partial family is
    refused here instead of silently dropping the rest of the layer.
    """
    hidden = header["workspace_entry.norm_s.weight"].shape[0] if "workspace_entry.norm_s.weight" in header else 0
    if hidden == 0:
        raise LoaderError("adapter has no workspace_entry.norm_s.weight (stream width unknown)")
    stream_width = hidden
    core_steps = tuple(f"core_steps.{i}" for i in range(config.core_end - config.core_start))
    core_mixers = tuple(f"{step}.mixer." for step in core_steps)
    core_layer_prefixes = tuple(f"{step}.layer." for step in core_steps)
    coda_layer_prefixes = tuple(f"coda.{i}." for i in range(config.coda_lora_layers))
    core_loras = tuple(
        _layer_pairs(prefix, header, gated=True) for prefix in core_layer_prefixes
    )
    coda_loras = tuple(
        _layer_pairs(prefix, header, gated=False) for prefix in coda_layer_prefixes
    )
    for prefix, layer_pairs in zip(
        core_layer_prefixes + coda_layer_prefixes, core_loras + coda_loras
    ):
        stored = {pair.prefix[len(prefix):] for pair in layer_pairs}
        if stored & set(GDN_SUFFIXES) and stored & set(ATTENTION_SUFFIXES):
            raise LoaderError(f"adapter mixes GDN and attention LoRA under {prefix}")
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
        core_layer_prefixes=core_layer_prefixes,
        coda_layer_prefixes=coda_layer_prefixes,
        ignored=ignored,
    )
