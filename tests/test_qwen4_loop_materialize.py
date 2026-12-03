# SPDX-License-Identifier: Apache-2.0
"""Given a synthetic safetensors source using the real checkpoint key names,
When build_adapter_weights resolves roles, Then every workspace / mixer / core /
coda role is present, the GDN out_proj lora_a is Grouped->Tiled reordered while
other projections are untouched, the gated fold applies caller pass/rem indices,
the coda fold is the ungated alpha/rank, and a missing required tensor fails
loudly. Pure numpy; no checkpoint, no GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from omlx.patches.qwen4_loop.loader import LoaderError, LoopConfig
from omlx.patches.qwen4_loop.mapping import (
    ATTENTION_PROJECTIONS,
    GDN_PROJECTIONS,
    MOE_PROJECTIONS,
    gdn_tiled_permutation,
)
from omlx.patches.qwen4_loop.materialize import build_adapter_weights

RANK = 16
GDN_IN = 6144  # gdn_value_heads * head_dim -> the only width that triggers reorder


def _cfg() -> LoopConfig:
    return LoopConfig(core_start=4, core_end=6, num_passes=2, coda_lora_layers=2, lora_rank=RANK, lora_alpha=32.0)


def _matrix(rows, cols, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols)).astype(np.float32)


def _layer_tensors(src: dict, prefix: str, *, gated: bool, seed: int) -> None:
    """Add the pairs one layer prefix stores (+ gate deltas when gated).

    A step carries exactly one mixer family, as the real checkpoint does: every
    even core step and coda 0 is GDN, the rest self-attention.
    """
    for suffix, gdn in _family_for(prefix) + MOE_PROJECTIONS:
        in_dims = GDN_IN if gdn else 32
        base = f"{prefix}{suffix}"
        # Column-unique values so a permutation of lora_a columns is observable.
        src[f"{base}.lora_a"] = (np.arange(RANK * in_dims, dtype=np.float32).reshape(RANK, in_dims) + seed)
        src[f"{base}.lora_b"] = _matrix(8, RANK, seed)
        if gated:
            src[f"{base}.pass_delta"] = _matrix(7, RANK, seed + 1)
            src[f"{base}.rem_delta"] = _matrix(7, RANK, seed + 2)


def _family_for(prefix: str) -> tuple[tuple[str, bool], ...]:
    """The mixer family a layer prefix carries (the checkpoint picks one)."""
    if prefix.startswith("core_steps.1.") or prefix.startswith("coda.1."):
        return ATTENTION_PROJECTIONS
    return GDN_PROJECTIONS


def _source(cfg: LoopConfig) -> dict:
    src: dict[str, np.ndarray] = {}
    width = 10240
    for key in ("norm_s.weight", "norm_a.weight"):
        src[f"workspace_entry.{key}"] = _matrix(width, 1, 0).reshape(width)
    for key in ("entry_a", "entry_b", "g_state_base", "g_state_pass", "g_state_rem", "g_mix_base", "g_mix_pass", "g_mix_rem"):
        src[f"workspace_entry.{key}"] = _matrix(4, 4, 1)
    for n in range(cfg.core_end - cfg.core_start):
        for key in ("norm.weight", "mix_a", "mix_b", "delta_kappa", "dkappa_pass", "dkappa_rem", "gamma", "gamma_pass", "gamma_rem"):
            src[f"core_steps.{n}.mixer.{key}"] = _matrix(4, 4, n)
        _layer_tensors(src, f"core_steps.{n}.layer.", gated=True, seed=100 + n)
    for i in range(cfg.coda_lora_layers):
        _layer_tensors(src, f"coda.{i}.", gated=False, seed=200 + i)
    return src


# -- role resolution -----------------------------------------------------------


def test_build_resolves_every_role_when_source_is_complete():
    cfg = _cfg()
    out = build_adapter_weights(_source(cfg), cfg)
    assert set(out.workspace) >= {"norm_s.weight", "entry_a", "g_mix_rem"}
    assert set(out.mixers) == {0, 1}
    assert set(out.core_loras) == {0, 1}
    assert set(out.coda_loras) == {0, 1}
    # every family the source stores for that step is staged
    assert set(out.core_loras[0]) == {
        s.split(".")[-1] for s, _ in GDN_PROJECTIONS + MOE_PROJECTIONS
    }
    assert set(out.core_loras[1]) == {
        s.split(".")[-1] for s, _ in ATTENTION_PROJECTIONS + MOE_PROJECTIONS
    }


def test_build_refuses_loudly_when_a_required_tensor_is_absent():
    cfg = _cfg()
    src = _source(cfg)
    del src["coda.0.linear_attn.in_proj_z.lora_a"]
    with pytest.raises(LoaderError, match="missing required tensor"):
        build_adapter_weights(src, cfg)


# -- GDN reorder ---------------------------------------------------------------


def test_gdn_reorder_applies_only_to_the_flagged_projection():
    cfg = _cfg()
    src = _source(cfg)
    out = build_adapter_weights(src, cfg)
    staged = dict(out.core_loras[0], **out.core_loras[1])
    gdn_name = "out_proj"  # final segment of linear_attn.out_proj
    self_name = "o_proj"   # final segment of self_attn.o_proj (not GDN)
    perm = gdn_tiled_permutation(GDN_IN)
    src_gdn = src["core_steps.0.layer.linear_attn.out_proj.lora_a"]
    src_self = src["core_steps.1.layer.self_attn.o_proj.lora_a"]
    # GDN out_proj columns follow the tiled permutation; self_attn.o_proj is a copy.
    assert staged[gdn_name].gdn_reorder and staged[self_name].gdn_reorder is False
    np.testing.assert_array_equal(staged[gdn_name].lora_a, src_gdn[:, perm])
    assert not np.array_equal(staged[gdn_name].lora_a, src_gdn)
    np.testing.assert_array_equal(staged[self_name].lora_a, src_self)


# -- folds ---------------------------------------------------------------------


def test_gated_b_eff_fold_uses_caller_pass_and_rem_indices():
    cfg = _cfg()
    out = build_adapter_weights(_source(cfg), cfg)
    pair = out.core_loras[1]["q_proj"]  # self_attn.q_proj
    p, r = 1, 2
    got = pair.b_eff(cfg.lora_alpha, p, r)
    expected = pair.lora_b * (cfg.lora_alpha / RANK) * (1.0 + pair.pass_delta[p] + pair.rem_delta[r])
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_coda_b_eff_is_ungated_rank_scale():
    cfg = _cfg()
    src = _source(cfg)
    out = build_adapter_weights(src, cfg)
    pair = out.coda_loras[0]["down_proj"]  # mlp.shared_expert.down_proj
    scale = cfg.lora_alpha / RANK
    raw_b = src["coda.0.mlp.shared_expert.down_proj.lora_b"]
    # b_eff is a uniform scale of the raw lora_b (no pass/rem gating in the coda).
    np.testing.assert_allclose(pair.b_eff, raw_b * scale, rtol=1e-6)


def test_staged_roles_are_keyed_by_core_step_number_the_host_indexes_by():
    """Given a built adapter, When the load path maps a step to a model layer,
    Then the mixer and core keys are the step numbers the coda keys already use,
    so core_start + step resolves to a layer instead of failing on a tensor name."""
    cfg = _cfg()
    out = build_adapter_weights(_source(cfg), cfg)
    assert set(out.core_loras) == set(out.mixers) == set(out.coda_loras)
    assert [cfg.core_start + step for step in sorted(out.core_loras)] == [4, 5]
    assert sorted(out.core_loras)[0] == 0
