# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 row-exact verify experts in expert order: each (row, expert) pair
keeps the bits ``gather_qmm`` gives it in the row's one-row decode step."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.quant_matmul import fast
from omlx.patches import m5_gather_qmm, m5_gather_qmm_nax
from omlx.patches.inkling2 import expert_mma, verify_experts
from omlx.patches.inkling2 import model as inkling2
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

_EXPERTS, _TOP_K = 10, 4


@cache
def _experts(hidden, inter, fmt="nvfp4", experts=_EXPERTS):
    args = inkling2.TextArgs(
        hidden_size=hidden,
        intermediate_size=inter,
        n_routed_experts=experts,
        num_experts_per_tok=_TOP_K,
    )
    spec = inkling2.expert_quant_spec(fmt)
    mod = inkling2.Inkling2Experts(args, spec, spec)
    rng = np.random.default_rng(0)
    for proj, out_dims, in_dims in (
        (mod.w13, 2 * inter, hidden),
        (mod.w2, hidden, inter),
    ):
        codes, scales, amaxes = [], [], []
        for _ in range(experts):
            w = mx.array(
                (0.05 * rng.standard_normal((out_dims, in_dims))).astype(np.float32)
            )
            if fmt == "nvfp4":
                amax = mx.abs(w).max()
                q, s = mx.quantize(w, mode="nvfp4", global_scale=amax)
                amaxes.append(amax)
            else:
                q, s = mx.quantize(w, mode=fmt)
            codes.append(q)
            scales.append(s)
        proj.weight = mx.stack(codes)
        proj.scales = mx.stack(scales)
        if amaxes:
            proj.global_scale = mx.stack(amaxes).astype(mx.float32)
    return mod


def _block(rows, hidden, seed, dtype=mx.bfloat16, experts=_EXPERTS):
    """Activations, routing and weights of a verify block whose rows share
    experts: each row keeps half of the previous row's experts."""
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    x = (mx.random.normal((rows, hidden)) * 0.7).astype(dtype)
    ids = [rng.permutation(experts)[:_TOP_K]]
    for _ in range(rows - 1):
        keep = rng.permutation(ids[-1])[: _TOP_K // 2]
        rest = [e for e in rng.permutation(experts) if e not in keep]
        ids.append(rng.permutation(np.concatenate([keep, rest[: _TOP_K - keep.size]])))
    inds = mx.array(np.stack(ids).astype(np.uint32))
    weights = mx.random.uniform(shape=(rows, _TOP_K)).astype(mx.float32)
    return x, inds, weights


def _armed(mod, x, inds, weights):
    set_verify_qmm_armed(True, row_exact=True)
    try:
        z, w = mod.unreduced(x, inds, weights)
        mx.eval(z, w)
    finally:
        set_verify_qmm_armed(False)
    return z, w


def _count_gathers(monkeypatch, kernel=verify_experts):
    calls = []
    gather = kernel.gather

    def counted(*args, **kwargs):
        calls.append(1)
        return gather(*args, **kwargs)

    monkeypatch.setattr(kernel, "gather", counted)
    return calls


# K = 304 leaves 48 values past the last full 256-value block (lanes 0 to 5),
# K = 144 and 80 have no full block, 2304 and 1152 are Inkling 2 Mini's.
@pytest.mark.parametrize(
    "hidden, inter, rows, dtype",
    [
        (304, 144, 3, mx.bfloat16),
        (272, 80, 16, mx.float16),
        (2304, 1152, 16, mx.bfloat16),
        (2304, 1152, 3, mx.float16),
    ],
    ids=str,
)
def test_verify_rows_keep_their_decode_step_bits(
    hidden, inter, rows, dtype, monkeypatch
):
    mod = _experts(hidden, inter)
    calls = _count_gathers(monkeypatch)
    for seed in range(2):
        x, inds, weights = _block(rows, hidden, seed, dtype)
        z, w = _armed(mod, x, inds, weights)
        # Each row alone, as its decode step runs it, and the block as
        # ``gather_qmm`` runs it (unarmed, 64 pairs and more are sorted by
        # expert, which changes their arithmetic).
        alone = mx.concatenate(
            [
                mod.unreduced(x[r : r + 1], inds[r : r + 1], weights[r : r + 1])[0]
                for r in range(rows)
            ]
        )
        assert mx.array_equal(z, alone)
        if inds.size < 64:
            with monkeypatch.context() as m:
                m.setattr(verify_experts, "PAIRS_PER_EXPERT", 0)
                ref_z, ref_w = mod.unreduced(x, inds, weights)
            assert mx.array_equal(z, ref_z)
            assert mx.array_equal(w, ref_w)
    # w13 and w2 for the block and for each row alone, twice.
    assert len(calls) == 2 * 2 * (1 + rows)


@pytest.mark.parametrize("case", ["unarmed", "wide"])
def test_other_blocks_keep_gather_qmm(case, monkeypatch):
    mod = _experts(304, 144)
    calls = _count_gathers(monkeypatch)
    # Unarmed from four pairs per expert on (gather_qmm's batched kernel).
    rows = {
        "wide": verify_experts.MAX_ROWS + 1,
        "unarmed": verify_experts.PAIRS_PER_EXPERT * _EXPERTS // _TOP_K,
    }[case]
    x, inds, weights = _block(rows, 304, 5)
    if case == "unarmed":
        z, _ = mod.unreduced(x, inds, weights)
    else:
        z, _ = _armed(mod, x, inds, weights)
    mx.eval(z)
    assert not calls
    assert z.shape == (rows, _TOP_K, 304)


@pytest.mark.parametrize("table", [True, False], ids=["threadgroup", "plain"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
@pytest.mark.parametrize(
    "fmt, inter", [("nvfp4", 1152), ("mxfp8", 1120)], ids=["nvfp4", "mxfp8"]
)
def test_both_code_decodes_keep_gather_qmm_bits(table, dtype, fmt, inter, monkeypatch):
    # M1/M2 decode the codes through a threadgroup table, later GPUs one value
    # at a time; both must keep gather_qmm's bits on every host.
    monkeypatch.setattr(verify_experts, "_threadgroup_table", lambda: table)
    verify_experts._kernel.cache_clear()
    try:
        mod = _experts(1024, inter, fmt)
        x, inds, weights = _block(3, 1024, 13, dtype)
        calls = _count_gathers(monkeypatch)
        z, _ = _armed(mod, x, inds, weights)
        one, _ = mod.unreduced(x[:1], inds[:1], weights[:1])
        monkeypatch.setattr(verify_experts, "supported", lambda proj, dt: False)
        ref, _ = mod.unreduced(x, inds, weights)
        assert len(calls) == 4
        assert mx.array_equal(z, ref)
        assert mx.array_equal(one, ref[:1])
    finally:
        verify_experts._kernel.cache_clear()


# 40 experts, 4 per row: 3 rows run unsorted, 39 rows sorted, both one pair
# at a time in gather_qmm (under four pairs per expert).
@pytest.mark.parametrize("rows", [3, 39])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_short_blocks_take_the_kernel_with_gather_qmm_bits(rows, dtype, monkeypatch):
    mod = _experts(304, 144, experts=40)
    x, inds, weights = _block(rows, 304, 11, dtype, experts=40)
    monkeypatch.setattr(verify_experts, "PAIRS_PER_EXPERT", 0)
    ref_z, ref_w = mod.unreduced(x, inds, weights)
    mx.eval(ref_z, ref_w)
    monkeypatch.undo()
    calls = _count_gathers(monkeypatch)
    z, w = mod.unreduced(x, inds, weights)
    mx.eval(z, w)
    assert len(calls) == 2
    assert mx.array_equal(z, ref_z)
    assert mx.array_equal(w, ref_w)


def _affine_experts(bits, dtype):
    args = inkling2.TextArgs(
        hidden_size=2304,
        intermediate_size=1152,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=_TOP_K,
    )
    spec = {"mode": "affine", "bits": bits, "group_size": 64}
    mod = inkling2.Inkling2Experts(args, spec, spec)
    mx.random.seed(0)
    for proj in (mod.w13, mod.w2):
        e, n, _ = proj.weight.shape
        w = mx.random.normal((e, n, proj.scales.shape[-1] * 64)) * 0.05
        q, s, b = mx.quantize(w, group_size=64, bits=bits)
        proj.weight, proj.scales, proj.biases = q, s.astype(dtype), b.astype(dtype)
    return mod


def _prefill_block(dtype):
    x, inds, weights = _block(70, 2304, 21, dtype, experts=8)
    return x, mx.array([0, 1, 2, 4, 5, 6, 8, 9], dtype=mx.uint32)[inds], weights


@pytest.mark.skipif(is_nax_available(), reason="NAX hosts keep gather_qmm")
def test_prefill_chunks_take_the_q3_kernel_with_gather_qmm_bits(monkeypatch):
    mod = _affine_experts(3, mx.float16)
    x, inds, weights = _prefill_block(mx.float16)
    calls = _count_gathers(monkeypatch, expert_mma)
    z, _ = mod.unreduced(x, inds, weights)
    monkeypatch.setattr(expert_mma, "supported", lambda proj, dtype: False)
    ref, _ = mod.unreduced(x, inds, weights)
    assert len(calls) == 2
    assert mx.array_equal(z, ref)


@pytest.mark.skipif(
    is_nax_available() or not fast.is_native_available(),
    reason="needs the native kernels on a non-NAX GPU",
)
@pytest.mark.parametrize("rows, kernel_calls", [(40, 2), (39, 0)])
def test_prefill_chunks_take_the_nvfp4_kernel_with_gather_qmm_bits(
    rows, kernel_calls, monkeypatch
):
    mod = _experts(256, 128, experts=40)
    x, inds, weights = _block(rows, 256, 17, experts=40)
    calls = []
    native = fast.nvfp4_gather_qmm_rhs
    monkeypatch.setattr(
        fast, "nvfp4_gather_qmm_rhs", lambda *a: calls.append(1) or native(*a)
    )
    z, _ = mod.unreduced(x, inds, weights)
    monkeypatch.setattr(fast, "has_symbol", lambda name: False)
    ref, _ = mod.unreduced(x, inds, weights)
    assert len(calls) == kernel_calls
    assert mx.array_equal(z, ref)


@pytest.mark.parametrize(
    "bits, dtype, nax",
    [(3, mx.bfloat16, False), (4, mx.float16, False), (3, mx.float16, True)],
    ids=["bfloat16", "bits4", "nax"],
)
def test_other_prefill_chunks_keep_gather_qmm(bits, dtype, nax, monkeypatch):
    monkeypatch.setattr(expert_mma, "is_nax_available", lambda: nax)
    mod = _affine_experts(bits, dtype)
    x, inds, weights = _prefill_block(dtype)
    calls = _count_gathers(monkeypatch, expert_mma)
    mx.eval(mod.unreduced(x, inds, weights)[0])
    assert not calls


def test_inkling2_nax_eligibility_thresholds(monkeypatch):
    nv = _experts(2304, 1152, fmt="nvfp4", experts=16)
    af = _affine_experts(4, mx.bfloat16)
    monkeypatch.setattr(m5_gather_qmm, "_on_nax_host", lambda: True)
    monkeypatch.setattr(mx.gather_qmm, "_omlx_m5_reroute", True, raising=False)

    # Single-request (batched=False) keeps MLX's 4 pairs/expert boundary so
    # every B=1 prompt length stays bit-identical to stock.
    assert not m5_gather_qmm._inkling2_nax_eligible(nv.w13, nv.w2, mx.bfloat16, 63, 16)
    assert m5_gather_qmm._inkling2_nax_eligible(nv.w13, nv.w2, mx.bfloat16, 64, 16)
    assert not m5_gather_qmm._inkling2_nax_eligible(af.w13, af.w2, mx.bfloat16, 63, 16)
    assert m5_gather_qmm._inkling2_nax_eligible(af.w13, af.w2, mx.bfloat16, 64, 16)

    # Multi-request (batched=True): NVFP4 >= 1.5 pairs/expert (skips float16).
    assert not m5_gather_qmm._inkling2_nax_eligible(
        nv.w13, nv.w2, mx.bfloat16, 23, 16, batched=True
    )
    assert m5_gather_qmm._inkling2_nax_eligible(
        nv.w13, nv.w2, mx.bfloat16, 24, 16, batched=True
    )
    assert not m5_gather_qmm._inkling2_nax_eligible(
        nv.w13, nv.w2, mx.float16, 64, 16, batched=True
    )

    # Multi-request (batched=True): 4-bit affine >= 1.0 pair/expert and >= 16 pairs.
    assert not m5_gather_qmm._inkling2_nax_eligible(
        af.w13, af.w2, mx.bfloat16, 15, 16, batched=True
    )
    assert m5_gather_qmm._inkling2_nax_eligible(
        af.w13, af.w2, mx.bfloat16, 16, 16, batched=True
    )
    assert not m5_gather_qmm._inkling2_nax_eligible(
        af.w13, af.w2, mx.bfloat16, 12, 10, batched=True
    )
    assert m5_gather_qmm._inkling2_nax_eligible(
        af.w13, af.w2, mx.bfloat16, 16, 10, batched=True
    )


@pytest.mark.skipif(not is_nax_available(), reason="requires M5 NAX")
@pytest.mark.parametrize("fmt", ["nvfp4", "affine"])
@pytest.mark.parametrize("rows", [6, 16])
def test_inkling2_nax_experts_bitwise_exact_vs_unfused(fmt, rows, monkeypatch):
    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    if fmt == "nvfp4":
        mod = _experts(2304, 1152, fmt="nvfp4", experts=_EXPERTS)
    else:
        mod = _affine_experts(4, mx.bfloat16)
    x, inds, weights = _block(rows, 2304, seed=31, dtype=mx.bfloat16, experts=_EXPERTS)
    mx.eval(x, inds, weights)

    # Unfused NAX reference: sorted_gather_qmm -> post_scale -> _softcapped_swiglu -> sorted_gather_qmm
    xe = mx.expand_dims(x, (-2, -3))
    x_tok, row_map, idxs, inv = inkling2.sort_routes(xe, inds)
    xs = x_tok[row_map]
    idx32 = idxs.astype(mx.uint32)
    y = m5_gather_qmm_nax.sorted_gather_qmm(
        xs,
        mod.w13.weight,
        mod.w13.scales,
        mod.w13.get("biases"),
        idx32,
        group_size=mod.w13.group_size,
        bits=mod.w13.bits,
        mode=mod.w13.mode,
    )
    s13 = mod.w13.post_scale(idxs, x.dtype)
    if s13 is not None:
        s13 = s13[..., None, None].astype(y.dtype)
    act = inkling2._softcapped_swiglu(
        y[..., 0::2], y[..., 1::2], mod._gcap, mod._ucap, s13
    )
    z_ref_sorted = m5_gather_qmm_nax.sorted_gather_qmm(
        act,
        mod.w2.weight,
        mod.w2.scales,
        mod.w2.get("biases"),
        idx32,
        group_size=mod.w2.group_size,
        bits=mod.w2.bits,
        mode=mod.w2.mode,
    )
    z_ref = inkling2._scatter_unsort(z_ref_sorted, inv, inds.shape).squeeze(-2)

    z_got = mod.routes(x, inds, batched=(rows < 10))
    z_sorted, got_inv = mod.routes(x, inds, sorted_rows=True, batched=(rows < 10))
    mx.eval(z_ref, z_ref_sorted, z_got, z_sorted, got_inv)
    assert m5_gather_qmm_nax._bits_equal(z_got, z_ref)
    assert m5_gather_qmm_nax._bits_equal(z_sorted, z_ref_sorted)
    assert mx.array_equal(got_inv, inv).item()

    # Row-exact verify (armed=True) must NOT take the NAX path; it keeps verify_experts.
    if fmt == "nvfp4":
        calls = _count_gathers(monkeypatch, verify_experts)
        _armed(mod, x, inds, weights)
        assert len(calls) == 2


def test_nax_warmup_skips_offloaded_experts(monkeypatch):
    """OffloadedInkling2Experts has no resident w13/w2; warmup must no-op."""

    class _NoResidentExperts:
        pass

    # Both when NAX is disabled and when NAX is mocked active on an M5 host.
    m5_gather_qmm.warmup_inkling2_nax(_NoResidentExperts(), mx.bfloat16, 256, batched=True)
    monkeypatch.setattr(m5_gather_qmm, "_on_nax_host", lambda: True)
    monkeypatch.setattr(mx.gather_qmm, "_omlx_m5_reroute", True, raising=False)
    m5_gather_qmm.warmup_inkling2_nax(_NoResidentExperts(), mx.bfloat16, 256, batched=True)
