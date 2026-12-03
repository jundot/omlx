# SPDX-License-Identifier: Apache-2.0
"""Given the Looped-Qwen3.8 fold, gate, GDN-reorder rules and the header
convention, When each is applied, Then it reproduces splash's loadLoraPair /
per-pass gate / Grouped->Tiled semantics exactly, and a header missing a role
is refused rather than silently zeroed. All on numpy, no GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from omlx.patches.qwen4_loop.loader import LoopConfig, LoaderError, TensorInfo
from omlx.patches.qwen4_loop.mapping import (
    ATTENTION_PROJECTIONS,
    GDN_HEAD_DIMENSION,
    GDN_KEY_HEADS,
    GDN_PROJECTIONS,
    GDN_VALUE_HEADS,
    MOE_PROJECTIONS,
    classify_header,
    clamp_slot,
    fold_b_eff,
    gate_eff,
    gdn_tiled_permutation,
    gdn_tiled_reorder,
)


# -- clamp ---------------------------------------------------------------------


def test_clamp_slot_pins_to_last_row_until_empty():
    assert clamp_slot(0, 7) == 0
    assert clamp_slot(5, 7) == 5
    assert clamp_slot(9, 7) == 6      # last row
    assert clamp_slot(3, 0) == 0      # empty array pins to 0


# -- b_eff fold ----------------------------------------------------------------


def test_fold_b_eff_scales_by_alpha_over_rank_when_coda_ungated():
    lora_b = np.arange(12, dtype=np.float32).reshape(3, 4)  # [out=3, rank=4]
    got = fold_b_eff(lora_b, alpha=32.0)
    assert np.allclose(got, lora_b * (32.0 / 4))


def test_fold_b_eff_scales_none_when_rank_zero():
    lora_b = np.ones((2, 0), dtype=np.float32)
    assert np.allclose(fold_b_eff(lora_b, alpha=32.0), lora_b)


def test_fold_b_eff_gates_per_rank_when_pass_and_rem_given():
    rank = 4
    lora_b = np.ones((3, rank), dtype=np.float32)
    pass_delta = np.full((7, rank), 0.1, dtype=np.float32)
    rem_delta = np.full((7, rank), 0.05, dtype=np.float32)
    got = fold_b_eff(lora_b, alpha=32.0, pass_delta=pass_delta, rem_delta=rem_delta, pass_index=2, rem_index=1)
    # alpha/rank = 32/4 = 8.0, gate = 1 + 0.1 + 0.05 = 1.15; product = 9.2.
    assert np.allclose(got, (32.0 / 4) * 1.15)


def test_fold_b_eff_clamps_pass_index_when_beyond_rows():
    rank = 2
    lora_b = np.ones((1, rank), dtype=np.float32)
    pass_delta = np.zeros((1, rank), dtype=np.float32)  # only row 0 exists
    pass_delta[0] = np.array([1.0, 2.0], dtype=np.float32)
    rem_delta = np.zeros((1, rank), dtype=np.float32)
    got = fold_b_eff(lora_b, alpha=0.0, pass_delta=pass_delta, rem_delta=rem_delta, pass_index=9, rem_index=0)
    # alpha<=0 => scale 1.0; clamp slot to row 0; (1 + pd + rd) per rank.
    assert np.allclose(got[0], [2.0, 3.0])


# -- gate ----------------------------------------------------------------------


def test_gate_eff_adds_base_pass_and_rem_when_clamped():
    width = 8
    base = np.ones(width, dtype=np.float32)
    pass_rows = np.full((7, width), 0.5, dtype=np.float32)
    rem_rows = np.full((7, width), 0.25, dtype=np.float32)
    got = gate_eff(base, pass_rows, rem_rows, pass_index=3, rem_index=2)
    assert np.allclose(got, 1.0 + 0.5 + 0.25)
    tanh = gate_eff(base, pass_rows, rem_rows, pass_index=3, rem_index=2, tanh=True)
    assert np.allclose(tanh, np.tanh(1.75))


# -- GDN Grouped -> Tiled ------------------------------------------------------


def test_gdn_tiled_permutation_is_a_full_permutation_for_the_out_width():
    perm = gdn_tiled_permutation(GDN_VALUE_HEADS * GDN_HEAD_DIMENSION)
    assert perm is not None
    assert sorted(perm.tolist()) == list(range(GDN_VALUE_HEADS * GDN_HEAD_DIMENSION))


def test_gdn_tiled_permutation_returns_none_for_other_widths():
    assert gdn_tiled_permutation(2560) is None
    assert gdn_tiled_permutation(10240) is None


def test_gdn_tiled_reorder_maps_head_columns_by_the_splash_rule():
    # Given an a whose block for source head h is filled with h.
    rank = 2
    heads = GDN_VALUE_HEADS
    a = np.zeros((rank, heads * GDN_HEAD_DIMENSION), dtype=np.float32)
    for h in range(heads):
        a[:, h * GDN_HEAD_DIMENSION : (h + 1) * GDN_HEAD_DIMENSION] = h
    tiled = gdn_tiled_reorder(a)
    # Then each destination head carries the source the loadLoraPair rule selects.
    hpk = GDN_VALUE_HEADS // GDN_KEY_HEADS
    for dst_head in range(heads):
        src_head = (dst_head % GDN_KEY_HEADS) * hpk + (dst_head // GDN_KEY_HEADS)
        block = tiled[:, dst_head * GDN_HEAD_DIMENSION : (dst_head + 1) * GDN_HEAD_DIMENSION]
        assert np.allclose(block, src_head)


# -- structural classification -------------------------------------------------


def _tiny_config() -> LoopConfig:
    return LoopConfig(core_start=0, core_end=2, num_passes=4, coda_lora_layers=1)


def _synthetic_header() -> dict[str, TensorInfo]:
    def ti(width: int = 10240) -> TensorInfo:
        return TensorInfo("F32", (width,), 0, width * 4)

    header = {
        "workspace_entry.norm_s.weight": ti(),
        "workspace_entry.norm_a.weight": ti(),
        "workspace_entry.entry_a": TensorInfo("F32", (128, 20480), 0, 0),
        "workspace_entry.entry_b": ti(128),
        "workspace_entry.g_state_base": ti(),
        "workspace_entry.g_state_pass": ti(),
        "workspace_entry.g_state_rem": ti(),
        "workspace_entry.g_mix_base": ti(),
        "workspace_entry.g_mix_pass": ti(),
        "workspace_entry.g_mix_rem": ti(),
    }
    # Each layer stores exactly one mixer family, as the real checkpoint does:
    # core_steps.0 and coda.0 are GDN, core_steps.1 is self-attention.
    families = {
        "core_steps.0.layer.": GDN_PROJECTIONS,
        "core_steps.1.layer.": ATTENTION_PROJECTIONS,
        "coda.0.": GDN_PROJECTIONS,
    }
    for step in ("core_steps.0", "core_steps.1"):
        for suffix in ("norm.weight", "mix_a", "mix_b", "delta_kappa", "dkappa_pass", "dkappa_rem",
                       "gamma", "gamma_pass", "gamma_rem"):
            header[f"{step}.mixer.{suffix}"] = ti()
    for prefix, family in families.items():
        gated = prefix.startswith("core_steps.")
        for suffix, _gdn in family + MOE_PROJECTIONS:
            leaves = ("lora_a", "lora_b", "pass_delta", "rem_delta") if gated else ("lora_a", "lora_b")
            for leaf in leaves:
                header[f"{prefix}{suffix}.{leaf}"] = ti(16)
    header["dflash_bridges.layer_25.norm.weight"] = ti(2560)
    return header


def test_classify_header_counts_families_when_the_convention_matches():
    spec = classify_header(_synthetic_header(), _tiny_config())
    assert spec.stream_width == 10240
    assert spec.core_steps == ("core_steps.0", "core_steps.1")
    assert len(spec.core_mixers) == 2
    assert len(spec.core_loras) == 2 and len(spec.core_loras[0]) == 9
    assert len(spec.core_loras[1]) == 8
    assert len(spec.coda_loras) == 1 and len(spec.coda_loras[0]) == 9
    # Every core pair is gated, every coda pair is not.
    assert all(p.gated for group in spec.core_loras for p in group)
    assert all(not p.gated for group in spec.coda_loras for p in group)
    # Only the GDN out_proj carries the reorder; the attention o_proj does not.
    gdn_by_suffix = {p.prefix.split(".")[-1]: p.gdn_reorder for p in spec.core_loras[0]}
    assert gdn_by_suffix["out_proj"] is True
    assert gdn_by_suffix["in_proj_qkv"] is False
    attention_by_suffix = {p.prefix.split(".")[-1]: p.gdn_reorder for p in spec.core_loras[1]}
    assert attention_by_suffix["o_proj"] is False
    assert spec.ignored == ("dflash_bridges.layer_25.norm.weight",)
    spec.has_all(_synthetic_header())  # must not raise


def test_has_all_refuses_when_a_required_role_is_absent():
    header = _synthetic_header()
    del header["core_steps.1.layer.mlp.gate.lora_b"]
    spec = classify_header(header, _tiny_config())
    with pytest.raises(LoaderError) as exc:
        spec.has_all(header)
    assert "core_steps.1.layer.mlp.gate.lora_b" in str(exc.value)


def test_classify_header_refuses_an_incomplete_mixer_family():
    header = _synthetic_header()
    del header["core_steps.0.layer.linear_attn.in_proj_z.lora_a"]
    spec = classify_header(header, _tiny_config())
    with pytest.raises(LoaderError) as exc:
        spec.has_all(header)
    assert "core_steps.0.layer.linear_attn.in_proj_z.lora_a" in str(exc.value)


def test_classify_header_refuses_a_layer_without_a_mixer_family():
    header = _synthetic_header()
    for suffix, _gdn in GDN_PROJECTIONS:
        del header[f"coda.0.{suffix}.lora_a"]
        del header[f"coda.0.{suffix}.lora_b"]
    spec = classify_header(header, _tiny_config())
    with pytest.raises(LoaderError, match="coda.0"):
        spec.has_all(header)


def test_a_layer_without_a_moe_family_is_accepted():
    # loadLayerLora guards hasMoeLora, so a layer whose LoRA is mixer-only stays
    # unadapted there rather than being refused here. The real checkpoint has five
    # core steps and one coda layer of these.
    header = _synthetic_header()
    for suffix, _gdn in MOE_PROJECTIONS:
        del header[f"coda.0.{suffix}.lora_a"]
        del header[f"coda.0.{suffix}.lora_b"]
    spec = classify_header(header, _tiny_config())
    assert len(spec.coda_loras[0]) == 5
    spec.has_all(header)  # must not raise


def test_a_layer_with_part_of_its_moe_family_is_refused():
    header = _synthetic_header()
    del header["coda.0.mlp.shared_expert.up_proj.lora_a"]
    spec = classify_header(header, _tiny_config())
    with pytest.raises(LoaderError, match="coda.0.mlp.shared_expert.up_proj"):
        spec.has_all(header)


def test_classify_header_refuses_when_workspace_is_missing():
    with pytest.raises(LoaderError):
        classify_header({"some.other": TensorInfo("F32", (4,), 0, 16)}, _tiny_config())
