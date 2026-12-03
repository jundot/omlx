# SPDX-License-Identifier: Apache-2.0
"""Materialize adapter roles into run-ready tensors from a safetensors source.

The offline assembly step between :func:`read_safetensors_header` (Slice B1:
names/shapes only) and the forward (Slice C). It resolves roles with
:func:`classify_header`, applies the GDN ``lora_a`` Grouped->Tiled reorder where
the spec flags it, and stages every LoRA pair so its ``b_eff`` can be folded on
demand with :func:`fold_b_eff`. No ``mlx_vlm``, no GPU: pure numpy, so a
synthetic small-dimension source exercises the same code the real source uses.

The per-application ``pass_index``/``rem_index`` used to fold a gated core pair
is a *forward-schedule* decision (which pass, how many passes remain); it is
there not chosen here but left to the schedule-driven caller, which can pin it
to the real ``LoopedQwen4Exp.cpp``. The ungated coda fold has no such choice and
is precomputed (``b_eff = lora_b * alpha / rank``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loader import LoopConfig, TensorInfo, load_loop_config, read_safetensors_header
from .mapping import (
    AdapterSpec,
    LoraPair,
    classify_header,
    fold_b_eff,
    gdn_tiled_reorder,
)

# The global workspace-entry tensors (one set, shared across passes).
_WORKSPACE_KEYS = (
    "norm_s.weight", "norm_a.weight", "entry_a", "entry_b",
    "g_state_base", "g_state_pass", "g_state_rem",
    "g_mix_base", "g_mix_pass", "g_mix_rem",
)
# The per-core-step mixer tensors.
_MIXER_KEYS = (
    "norm.weight", "mix_a", "mix_b", "delta_kappa",
    "dkappa_pass", "dkappa_rem", "gamma", "gamma_pass", "gamma_rem",
)


@dataclass(frozen=True)
class CoreLoRA:
    """A staged gated LoRA pair: reordered ``lora_a``, raw ``lora_b`` and its
    per-projection gate deltas. ``b_eff`` is folded by the caller once it knows
    the pass / remaining indices (a schedule decision, not a load-time one)."""

    lora_a: np.ndarray
    lora_b: np.ndarray
    pass_delta: np.ndarray
    rem_delta: np.ndarray
    gdn_reorder: bool

    def b_eff(self, alpha: float, pass_index: int, rem_index: int) -> np.ndarray:
        """Fold the gated ``b_eff`` for one pass / remaining index (the rank comes
        from the ``lora_b`` shape; ``alpha`` is the raw config alpha, as in the
        ungated fold, so the fold divides once)."""
        return fold_b_eff(
            self.lora_b, alpha, self.pass_delta, self.rem_delta,
            pass_index=pass_index, rem_index=rem_index,
        )


@dataclass(frozen=True)
class CodaLoRA:
    """A pre-folded ungated coda pair: ``b_eff = lora_b * alpha / rank``."""

    lora_a: np.ndarray
    b_eff: np.ndarray
    gdn_reorder: bool


class LoopAdapterWeights:
    """Run-ready adapter tensors keyed the way the Slice C loop consumes them."""

    def __init__(self, config: LoopConfig, spec: AdapterSpec) -> None:
        self.config = config
        self.spec = spec
        self.workspace: dict[str, np.ndarray] = {}
        self.mixers: dict[int, dict[str, np.ndarray]] = {}  # core step N -> tensor
        self.core_loras: dict[int, dict[str, CoreLoRA]] = {}  # step N -> proj -> pair
        self.coda_loras: dict[int, dict[str, CodaLoRA]] = {}  # coda N -> proj -> pair


def _sourced(source) -> tuple[dict[str, TensorInfo], callable]:
    """Return ``(header, get(name) -> np.ndarray)`` for a mapping or a path.

    A mapping is a small synthetic source (tests); a path is read lazily with
    ``safe_open`` so the multi-GB base weights stay off-resident.
    """
    if isinstance(source, (str, Path)):
        from safetensors import safe_open

        handle = safe_open(str(source), framework="numpy")
        header = read_safetensors_header(source)
        return header, (lambda name: handle.get_tensor(name))

    header = {
        name: TensorInfo(dtype="F32", shape=tuple(np.shape(value)), begin=0, end=0)
        for name, value in source.items()
    }
    return header, (lambda name: np.asarray(source[name], dtype=np.float32))


def _proj_name(pair: LoraPair) -> str:
    """The projection's short key (final path segment of its prefix)."""
    return pair.prefix.rsplit(".", 1)[-1]


def build_adapter_weights(source, config: LoopConfig) -> LoopAdapterWeights:
    """Resolve every adapter role and stage its LoRA pairs from ``source``.

    ``source`` is a ``{name: array}`` mapping or a safetensors path. A role the
    checkpoint lacks is a hard :class:`LoaderError` from ``spec.has_all``, never
    a silent zero.
    """
    header, get = _sourced(source)
    spec = classify_header(header, config)
    spec.has_all(header)  # raises LoaderError naming the first missing tensor

    out = LoopAdapterWeights(config, spec)

    # 1. Global workspace entry (one shared set).
    out.workspace = {key: get("workspace_entry." + key) for key in _WORKSPACE_KEYS}

    # 2. One cross-pass mixer per core step.
    for step, step_prefix in enumerate(spec.core_steps):
        out.mixers[step] = {key: get(f"{step_prefix}.mixer.{key}") for key in _MIXER_KEYS}

    # 3. Gated core LoRA pairs, per core step, lora_a reordered when flagged.
    for step, (step_prefix, pairs) in enumerate(zip(spec.core_steps, spec.core_loras)):
        staged: dict[str, CoreLoRA] = {}
        for pair in pairs:
            base = pair.prefix  # e.g. "core_steps.0.layer.linear_attn.out_proj"
            staged[_proj_name(pair)] = CoreLoRA(
                lora_a=gdn_tiled_reorder(get(base + ".lora_a")),
                lora_b=get(base + ".lora_b"),
                pass_delta=get(base + ".pass_delta"),
                rem_delta=get(base + ".rem_delta"),
                gdn_reorder=pair.gdn_reorder,
            )
        out.core_loras[step] = staged

    # 4. Ungated coda pairs, pre-folded; reordered lora_a when flagged. ``alpha``
    #    is passed raw and fold_b_eff divides by the tensor rank (as for the
    #    core fold), so the coda rank comes from ``coda.*.lora_b``.
    for coda_index, pairs in enumerate(spec.coda_loras):
        staged = {}
        for pair in pairs:
            b = get(pair.prefix + ".lora_b")
            staged[_proj_name(pair)] = CodaLoRA(
                lora_a=gdn_tiled_reorder(get(pair.prefix + ".lora_a")),
                b_eff=fold_b_eff(b, config.lora_alpha),
                gdn_reorder=pair.gdn_reorder,
            )
        out.coda_loras[coda_index] = staged

    return out


def load_adapter_weights(ckpt_dir: str | Path) -> LoopAdapterWeights:
    """Convenience: read ``ckpt_final.json`` + ``ckpt_final.safetensors`` in a
    directory and build the weights (reads tensors lazily from the path)."""
    ckpt_dir = Path(ckpt_dir)
    config = load_loop_config(ckpt_dir / "ckpt_final.json")
    return build_adapter_weights(ckpt_dir / "ckpt_final.safetensors", config)
