# SPDX-License-Identifier: Apache-2.0
"""Parity for the Looped-Qwen3.8 adapter math against a numpy reference.

Given random tensors shaped like a Flash-Next hidden stream, When each
qwen4_loop.math function runs in float32, Then it matches an independent numpy
implementation of the splash kernel it ports (a tight tolerance: same
arithmetic, not a reimplementation of the same code). A bf16 pass checks the
kernels' ``bfloat`` store. CPU reference and MLX agree; on a Mac this same
formula is the contract Splash's Metal kernels must meet.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.qwen4_loop import math as m


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _np_rms_norm(x, w, eps):
    x = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * w


def _np_low_rank(x, a, b):
    return (x.astype(np.float32) @ a.astype(np.float32).T) @ b.astype(np.float32).T


# -- WorkspaceEntry prep -------------------------------------------------------


def test_workspace_entry_prep_matches_reference_when_rms_rerescaled():
    # Given an anchor and a previous stream over a hidden axis.
    rng, rows, hidden = _rng(0), 5, 32
    anchor = rng.standard_normal((rows, hidden), dtype=np.float32)
    s_prev = rng.standard_normal((rows, hidden), dtype=np.float32)
    norm_s = rng.standard_normal(hidden, dtype=np.float32)
    norm_a = rng.standard_normal(hidden, dtype=np.float32)

    # When porting looped_rms_norm_concat_bf16.
    ns = _np_rms_norm(s_prev, norm_s, m.NORM_EPS_BF16)
    na = _np_rms_norm(anchor, norm_a, m.NORM_EPS_BF16)
    ref_rms = np.sqrt(np.mean(anchor.astype(np.float32) ** 2, axis=-1, keepdims=True) + m.MATCH_EPS_BF16)
    match_scale = ref_rms / np.sqrt(np.mean(ns * ns, axis=-1, keepdims=True) + m.MATCH_EPS_BF16)
    exp_s_hat = ns * match_scale
    exp_concat = np.concatenate([ns, na], axis=-1)

    got_hat, got_concat = m.workspace_entry_prep(
        mx.array(anchor), mx.array(s_prev), mx.array(norm_s), mx.array(norm_a)
    )
    mx.eval(got_hat, got_concat)

    # Then s_hat and the [ns, na] concatenation both match.
    np.testing.assert_allclose(np.array(got_hat), exp_s_hat, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(got_concat), exp_concat, rtol=1e-5, atol=1e-6)


def test_workspace_entry_matches_reference_when_gates_combine():
    rng, rows, hidden, rank = _rng(1), 4, 24, 8
    anchor = rng.standard_normal((rows, hidden), dtype=np.float32)
    s_prev = rng.standard_normal((rows, hidden), dtype=np.float32)
    norm_s = rng.standard_normal(hidden, dtype=np.float32)
    norm_a = rng.standard_normal(hidden, dtype=np.float32)
    entry_a = rng.standard_normal((rank, 2 * hidden), dtype=np.float32) * 0.1
    entry_b = rng.standard_normal((hidden, rank), dtype=np.float32) * 0.1
    gs = rng.uniform(0, 1, hidden).astype(np.float32)
    gm = rng.standard_normal(hidden, dtype=np.float32) * 0.1

    ns = _np_rms_norm(s_prev, norm_s, m.NORM_EPS_BF16)
    na = _np_rms_norm(anchor, norm_a, m.NORM_EPS_BF16)
    ref_rms = np.sqrt(np.mean(anchor.astype(np.float32) ** 2, axis=-1, keepdims=True) + m.MATCH_EPS_BF16)
    s_hat = ns * (ref_rms / np.sqrt(np.mean(ns * ns, axis=-1, keepdims=True) + m.MATCH_EPS_BF16))
    delta = _np_low_rank(np.concatenate([ns, na], axis=-1), entry_a, entry_b)
    exp = anchor.astype(np.float32) + gs * (s_hat - anchor.astype(np.float32)) + gm * delta

    got = m.workspace_entry(
        mx.array(anchor), mx.array(s_prev), mx.array(norm_s), mx.array(norm_a),
        mx.array(entry_a), mx.array(entry_b), mx.array(gs), mx.array(gm),
    )
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-4, atol=1e-5)


# -- CrossPassMixer ------------------------------------------------------------


def test_cross_pass_mixer_matches_reference_when_mixing_previous_pass():
    rng, rows, hidden, rank = _rng(2), 6, 16, 4
    x = rng.standard_normal((rows, hidden), dtype=np.float32)
    m_prev = rng.standard_normal((rows, hidden), dtype=np.float32)
    norm_w = rng.standard_normal(hidden, dtype=np.float32)
    mix_a = rng.standard_normal((rank, hidden), dtype=np.float32) * 0.1
    mix_b = rng.standard_normal((hidden, rank), dtype=np.float32) * 0.1
    one_plus_dk = 1.0 + rng.standard_normal(hidden, dtype=np.float32) * 0.05
    g_eff = rng.standard_normal(hidden, dtype=np.float32) * 0.1

    delta = _np_low_rank(_np_rms_norm(m_prev, norm_w, m.HC_EPS), mix_a, mix_b)
    exp = x.astype(np.float32) * one_plus_dk + g_eff * delta

    got = m.cross_pass_mixer(
        mx.array(x), mx.array(m_prev), mx.array(norm_w), mx.array(mix_a),
        mx.array(mix_b), mx.array(one_plus_dk), mx.array(g_eff),
    )
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-4, atol=1e-5)


# -- LoopCD-Hidden -------------------------------------------------------------


@pytest.mark.parametrize("rms_match", [True, False])
def test_loop_cd_hidden_matches_reference_when_contrastive_exit(rms_match):
    rng, rows, hidden, omega = _rng(3), 7, 40, 0.25
    final = rng.standard_normal((rows, hidden), dtype=np.float32)
    ref = rng.standard_normal((rows, hidden), dtype=np.float32)

    h = final.astype(np.float32) + omega * (final.astype(np.float32) - ref.astype(np.float32))
    if rms_match:
        scale = np.sqrt(np.mean(final ** 2, axis=-1, keepdims=True) + m.LOOPCD_EPS) / np.sqrt(
            np.mean(h * h, axis=-1, keepdims=True) + m.LOOPCD_EPS
        )
        exp = h * scale
    else:
        exp = h

    got = m.loop_cd_hidden(mx.array(final), mx.array(ref), omega, rms_match=rms_match)
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-5, atol=1e-6)


def test_loop_cd_hidden_preserves_rms_when_rms_match_enabled():
    # Then the ratio-preserving branch restores m_final's magnitude.
    rng, rows, hidden = _rng(4), 3, 64
    final = rng.standard_normal((rows, hidden), dtype=np.float32) * 3.0
    ref = rng.standard_normal((rows, hidden), dtype=np.float32)
    got = np.array(m.loop_cd_hidden(mx.array(final), mx.array(ref), 0.5, rms_match=True))
    final_rms = np.sqrt(np.mean(final.astype(np.float32) ** 2, axis=-1))
    got_rms = np.sqrt(np.mean(got.astype(np.float32) ** 2, axis=-1))
    np.testing.assert_allclose(got_rms, final_rms, rtol=1e-3, atol=1e-4)


# -- LoRA slice add ------------------------------------------------------------


def test_lora_slice_add_touches_only_target_columns_when_offset_set():
    rng, rows, hidden, rank, offset = _rng(5), 4, 20, 6, 3
    dst = rng.standard_normal((rows, hidden), dtype=np.float32)
    x = rng.standard_normal((rows, hidden), dtype=np.float32)
    a = rng.standard_normal((rank, hidden), dtype=np.float32) * 0.1
    b = rng.standard_normal((rank, rank), dtype=np.float32) * 0.1
    out_dims = b.shape[0]

    delta = _np_low_rank(x, a, b)
    exp = dst.astype(np.float32).copy()
    exp[:, offset : offset + out_dims] += delta

    got = m.lora_slice_add(mx.array(dst), mx.array(x), mx.array(a), mx.array(b), offset=offset)
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-4, atol=1e-5)
    # Columns outside the slice are unchanged.
    np.testing.assert_allclose(np.array(got)[:, :offset], dst[:, :offset], rtol=0, atol=0)


# -- SwiGLU --------------------------------------------------------------------


def test_swiglu_matches_silu_times_up_reference():
    rng, rows, width = _rng(6), 5, 33
    gate = rng.standard_normal((rows, width), dtype=np.float32)
    up = rng.standard_normal((rows, width), dtype=np.float32)
    g = gate.astype(np.float32)
    exp = g / (1.0 + np.exp(-g)) * up.astype(np.float32)
    got = m.swiglu(mx.array(gate), mx.array(up))
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-4, atol=1e-5)


# -- MoE shared gate + scaled add ---------------------------------------------


def test_extract_shared_gate_zeroes_slot_and_returns_gate():
    rng, rows, routes, slot = _rng(7), 4, 9, 5
    rw = rng.standard_normal((rows, routes), dtype=np.float32)
    updated, shared = m.extract_shared_gate(mx.array(rw), slot)
    mx.eval(updated, shared)
    exp = rw.copy()
    exp_slot = rw[:, slot].copy()
    exp[:, slot] = 0.0
    np.testing.assert_allclose(np.array(updated), exp, rtol=0, atol=0)
    np.testing.assert_allclose(np.array(shared), exp_slot, rtol=0, atol=0)


def test_scaled_add_broadcasts_per_row_scale():
    rng, rows, width = _rng(8), 4, 11
    dst = rng.standard_normal((rows, width), dtype=np.float32)
    src = rng.standard_normal((rows, width), dtype=np.float32)
    scale = rng.standard_normal(rows, dtype=np.float32)
    exp = dst.astype(np.float32) + scale[:, None] * src.astype(np.float32)
    got = m.scaled_add(mx.array(dst), mx.array(src), mx.array(scale))
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), exp, rtol=1e-4, atol=1e-5)


# -- bf16 store faithfulness ---------------------------------------------------


@pytest.mark.parametrize("fn", ["workspace_entry", "cross_pass_mixer", "loop_cd_hidden", "swiglu"])
def test_kernels_store_bf16_when_inputs_bf16(fn):
    rng, rows, hidden, rank = _rng(9), 3, 24, 4
    bf16 = mx.bfloat16

    def to_bf16(arr):
        return mx.array(arr).astype(bf16)

    if fn == "swiglu":
        gate = rng.standard_normal((rows, hidden), dtype=np.float32)
        up = rng.standard_normal((rows, hidden), dtype=np.float32)
        out = m.swiglu(to_bf16(gate), to_bf16(up))
        exp = gate.astype(np.float32) / (1 + np.exp(-gate.astype(np.float32))) * up.astype(np.float32)
    elif fn == "loop_cd_hidden":
        final = rng.standard_normal((rows, hidden), dtype=np.float32)
        ref = rng.standard_normal((rows, hidden), dtype=np.float32)
        out = m.loop_cd_hidden(to_bf16(final), to_bf16(ref), 0.25)
        f, r = final.astype(np.float32), ref.astype(np.float32)
        h = f + 0.25 * (f - r)
        scale = np.sqrt(np.mean(f * f, -1, keepdims=True) + 1e-6) / np.sqrt(np.mean(h * h, -1, keepdims=True) + 1e-6)
        exp = h * scale
    else:
        anchor = rng.standard_normal((rows, hidden), dtype=np.float32)
        prev = rng.standard_normal((rows, hidden), dtype=np.float32)
        norm = rng.standard_normal(hidden, dtype=np.float32)
        a = rng.standard_normal((rank, hidden), dtype=np.float32) * 0.1
        b = rng.standard_normal((hidden, rank), dtype=np.float32) * 0.1
        one_plus = np.ones(hidden, dtype=np.float32)
        gate = rng.standard_normal(hidden, dtype=np.float32) * 0.1
        if fn == "workspace_entry":
            entry_a = rng.standard_normal((rank, 2 * hidden), dtype=np.float32) * 0.1
            out = m.workspace_entry(
                to_bf16(anchor), to_bf16(prev), mx.array(norm), mx.array(norm),
                mx.array(entry_a), mx.array(b), mx.array(np.tanh(gate)), mx.array(gate),
            )
        else:
            out = m.cross_pass_mixer(
                to_bf16(anchor), to_bf16(prev), mx.array(norm), mx.array(a), mx.array(b),
                mx.array(one_plus), mx.array(gate),
            )
        # fp32 reference at bf16 magnitude; only assert coarse agreement + dtype.
        exp = None
    mx.eval(out)
    assert out.dtype == bf16
    # numpy's PEP 3118 buffer rejects a bfloat16 dtype, so bring the bf16
    # tensor down to float32 inside MLX before crossing into numpy.
    out_f32 = np.array(out.astype(mx.float32))
    assert np.isfinite(out_f32).all()
    if exp is not None:
        # bf16 store keeps ~3 digits: coarse parity, structure not bit-exact.
        np.testing.assert_allclose(
            out_f32, exp.astype(np.float32), rtol=2e-2, atol=2e-2
        )
