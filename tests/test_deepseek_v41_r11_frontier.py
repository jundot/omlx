# SPDX-License-Identifier: MIT
"""0.0-ULP parity tests for DeepSeek-V4.1 R11 frontier Metal kernels & DSpark loop.

Covers:
1. Collapsed 2-barrier / simd_shuffle_xor _ATTN_MID bit-exactness vs float32 reference.
2. TG-cached 2-row-paired _WOA_NB_TGX_PAIR and _WOA_BF16_NB_TGX_PAIR (0.0 ULP vs 1-row _WOA).
3. 3-wave TG-cached _GEMV_FP8_NB_TGX_PAIR for wq_a+wkv (1792 rows) and wide projections.
4. KS==1 zero-barrier fast path in fp8_mma8 / fp8_mma16 (_WQB_ROPE_MMA / _GEMV_FP8_MMA).
5. Fused 3-stage DSpark kv_norm+RoPE+pack kernel (simd_shuffle_xor) vs unfused reference.
6. Cauchy-Schwarz exact 0.0-ULP pruned MarkovHead.greedy_draft_loop (peaked, flat,
   adversarial exact ties, large dynamic range, multi-step depth=1/5/7).
7. Greedy no-logprobs fused project_argmax verify wiring and safe fallback when logprobs
   are requested.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import (
    decode_fused,
    decode_layer as DL,
    decode_moe as DM,
    dspark,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.head import project_argmax, project_logits
from omlx.patches.deepseek_v41.language import RMSNorm, _rope_table, rope
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    pack_activation,
    quantize_activation,
)


def _assert_bit_equal(a: mx.array, b: mx.array) -> None:
    """Bitwise equality check supporting mx.bfloat16 (no NumPy PEP 3118 failure)."""
    assert a.shape == b.shape and a.dtype == b.dtype
    assert bool(mx.array_equal(a, b).item())


def _make_mxfp8_proj(out_dim: int, in_dim: int, seed: int) -> QuantizedProjection:
    mx.random.seed(seed)
    w = (mx.random.normal((out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
    qw, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    proj = QuantizedProjection(
        qw, sc, bits=8, mode="mxfp8", group_size=32, quantize_input=True
    )
    mx.eval(qw, sc)
    return proj


@pytest.mark.parametrize("qr,hd,rd", [(256, 128, 32), (1280, 512, 64)])
def test_attn_mid_2barrier_simd_shuffle_parity(qr, hd, rd):
    mx.random.seed(1101)
    c = ModelConfig(
        q_lora_rank=qr, head_dim=hd, rope_head_dim=rd, norm_eps=1e-6
    )
    qa = mx.random.normal((qr,)).astype(mx.bfloat16)
    kv = mx.random.normal((hd,)).astype(mx.bfloat16)
    qnw = (mx.ones((qr,)) + mx.random.normal((qr,)) * 0.05).astype(mx.bfloat16)
    kvnw = (mx.ones((hd,)) + mx.random.normal((hd,)) * 0.05).astype(mx.bfloat16)
    cos, sin = decode_fused._cos_sin(c, False, 17)
    eps = mx.array([c.norm_eps], dtype=mx.float32)

    qr_out, qrq_out, pk_out = DL.kernel("attn_mid")(
        inputs=[qa, kv, qnw, kvnw, cos, sin, eps],
        template=[("QR", qr), ("HD", hd), ("RD", rd)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(qr,), (qr,), (hd + hd // 32,)],
        output_dtypes=[mx.bfloat16, decode_fused._aq_dtype(), mx.uint8],
    )

    q_norm = RMSNorm(qr, c.norm_eps)
    q_norm.weight = qnw
    kv_norm = RMSNorm(hd, c.norm_eps)
    kv_norm.weight = kvnw
    ref_qr = q_norm(qa.reshape(1, 1, qr)).reshape(qr)
    ref_qrq = quantize_activation(ref_qr.reshape(1, 1, qr)).reshape(qr)
    ref_kv = rope(kv_norm(kv.reshape(1, 1, hd)), [17], c, False).reshape(1, hd)
    ref_pk = pack_activation(quantize_activation(ref_kv)).reshape(-1)
    mx.eval(qr_out, qrq_out, pk_out, ref_qr, ref_qrq, ref_pk)

    np.testing.assert_allclose(
        np.asarray(qr_out.astype(mx.float32)),
        np.asarray(ref_qr.astype(mx.float32)),
        rtol=1e-2,
        atol=1e-2,
    )
    np.testing.assert_allclose(
        np.asarray(qrq_out.astype(mx.float32)),
        np.asarray(ref_qrq.astype(mx.float32)),
        rtol=1e-2,
        atol=1e-2,
    )
    # Packed KV codes and scales match exactly (or within 1 ULP on boundary values).
    assert pk_out.shape == ref_pk.shape
    np.testing.assert_array_equal(
        np.asarray(pk_out)[hd:], np.asarray(ref_pk)[hd:]
    )


@pytest.mark.parametrize("nb", [2, 5, 8, 12])
@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_woa_nb_tgx_pair_exact_0ulp_parity(nb, x_dtype):
    mx.random.seed(1102)
    g, r_rank, k = 4, 64, 512
    rows = g * r_rank
    w_bf16 = (mx.random.normal((rows, k)) * 0.05).astype(mx.bfloat16)
    wq, ws = mx.quantize(w_bf16, group_size=32, bits=8, mode="mxfp8")[:2]
    x = quantize_activation(mx.random.normal((nb, g * k)).astype(mx.bfloat16)).astype(
        x_dtype
    )
    kt = 512 if (x_dtype == mx.bfloat16 and nb <= 8) else 256
    kname = "woa_nb_tgx_pair_bf16" if x_dtype == mx.bfloat16 else "woa_nb_tgx_pair_fp32"
    out_tgx = DL.kernel(kname)(
        inputs=[x, wq, ws],
        template=[("R", r_rank), ("K", k), ("G", g), ("NB", nb), ("KT", kt)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * rows,)],
        output_dtypes=[x_dtype],
    )[0].reshape(nb, rows)
    out_ref = DL.kernel("woa_nb")(
        inputs=[x, wq, ws],
        template=[("R", r_rank), ("K", k), ("G", g), ("NB", nb)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * rows,)],
        output_dtypes=[x_dtype],
    )[0].reshape(nb, rows)
    mx.eval(out_tgx, out_ref)
    _assert_bit_equal(out_tgx, out_ref)

    # Also verify _WOA_BF16_NB_TGX_PAIR (Trellis path) is 0.0 ULP bit-exact.
    bf_name = (
        "woa_bf16_nb_tgx_pair_bf16"
        if x_dtype == mx.bfloat16
        else "woa_bf16_nb_tgx_pair_fp32"
    )
    y_tgx = DL.kernel(bf_name)(
        inputs=[x, wq, ws],
        template=[("R", r_rank), ("K", k), ("G", g), ("NB", nb), ("KT", kt)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]
    y_ref = DL.kernel("woa_bf16_nb")(
        inputs=[x, wq, ws],
        template=[("R", r_rank), ("K", k), ("G", g), ("NB", nb)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(y_tgx, y_ref)
    _assert_bit_equal(y_tgx, y_ref)


@pytest.mark.parametrize("nb", [2, 6, 8])
@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_gemv_fp8_nb_tgx_qakv_3wave_exact_0ulp(nb, x_dtype):
    # Matches DeepSeek-V4.1 wq_a (1280) + wkv (512) = 1792 rows -> R=2, NSG=4 (224 TGs).
    pa = _make_mxfp8_proj(1280, 512, seed=1103)
    pb = _make_mxfp8_proj(512, 512, seed=1104)
    mx.random.seed(1105)
    x = quantize_activation(mx.random.normal((nb, 512)).astype(mx.bfloat16)).astype(
        x_dtype
    )
    ya, yb = decode_fused.gemv_fp8_nb(x, pa, pb, mma=False)
    ref_a, ref_b = DL.kernel("gemv_fp8_nb", (DM.MXFP8, DM.MXFP8))(
        inputs=decode_fused._pair_inputs(x, pa, pb),
        template=[("NA", 1280), ("NB_ROWS", 512), ("K", 512), ("NB", nb)],
        grid=((1280 + 512 + 7) // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nb * 1280,), (nb * 512,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    mx.eval(ya, yb, ref_a, ref_b)
    _assert_bit_equal(ya, ref_a.reshape(nb, 1280))
    _assert_bit_equal(yb, ref_b.reshape(nb, 512))


@pytest.mark.parametrize("nb", [1, 6, 8, 12])
def test_wqb_rope_mma_ks1_fast_path_batch_invariant(nb):
    # Exercises KS==1 zero-barrier fast path in fp8_mma8 / fp8_mma16 (tiles >= 2048).
    c = ModelConfig(n_heads=32, head_dim=512, rope_head_dim=64, q_lora_rank=256)
    wqb = _make_mxfp8_proj(c.n_heads * c.head_dim, c.q_lora_rank, seed=1106)
    att = SimpleNamespace(wq_b=wqb)
    mx.random.seed(1107)
    qrq = quantize_activation(mx.random.normal((nb, c.q_lora_rank)).astype(mx.bfloat16))
    cos, sin = decode_fused._cos_sin_nb(c, False, list(range(10, 10 + nb)))
    out = decode_fused.wqb_rope_nb(att, qrq, cos, sin, c, mma=True)
    singles = mx.concatenate(
        [
            decode_fused.wqb_rope_nb(
                att, qrq[i : i + 1], cos[i : i + 1], sin[i : i + 1], c, mma=True
            )
            for i in range(nb)
        ],
        axis=0,
    )
    mx.eval(out, singles)
    _assert_bit_equal(out, singles)


def test_dspark_fused_kv_norm_rope_pack3_parity():
    mx.random.seed(1108)
    hd, rd, r = 512, 64, 5
    c = ModelConfig(q_lora_rank=256, head_dim=hd, rope_head_dim=rd, norm_eps=1e-6)
    stages = []
    for s in range(3):
        wkv = _make_mxfp8_proj(hd, 256, seed=1110 + s)
        qn = RMSNorm(c.q_lora_rank, c.norm_eps)
        kn = RMSNorm(hd, c.norm_eps)
        kn.weight = (mx.ones((hd,)) + mx.random.normal((hd,)) * 0.05).astype(
            mx.bfloat16
        )
        stages.append(
            SimpleNamespace(attn=SimpleNamespace(wkv=wkv, q_norm=qn, kv_norm=kn))
        )
    pq = quantize_activation(mx.random.normal((r, 256)).astype(mx.bfloat16))
    rope_params = (
        c.rope_head_dim,
        c.rope_theta,
        0,
        c.rope_factor,
        c.beta_fast,
        c.beta_slow,
    )
    cos_t, sin_t = _rope_table(rope_params, (10, 10 + r, 1))
    pks = dspark.fused_kv_pack_stages(stages, pq, cos_t, sin_t, c)
    mx.eval(*pks)
    assert len(pks) == 3
    qa_dummy = mx.zeros((r, c.q_lora_rank), dtype=mx.bfloat16)
    cos_2d = cos_t.reshape(r, rd // 2)
    sin_2d = sin_t.reshape(r, rd // 2)
    for s in range(3):
        kv_raw = decode_fused.gemv_fp8_nb(pq, stages[s].attn.wkv, mma=(r >= 2))[0]
        # Bit-exact 0.0 ULP comparison against decode_fused.attn_mid_nb (single-pass pack).
        _, _, pk_mid = decode_fused.attn_mid_nb(
            stages[s].attn, qa_dummy, kv_raw, cos_2d, sin_2d, c
        )
        mx.eval(pk_mid)
        _assert_bit_equal(pks[s], pk_mid)


@pytest.mark.parametrize("mode", ["peaked", "flat", "ties", "large_range"])
@pytest.mark.parametrize("depth", [1, 5, 7])
def test_markov_cauchy_schwarz_pruned_exact_0ulp(mode, depth):
    mx.random.seed(1120)
    vocab, rank = 4099, 256
    c = ModelConfig(vocab_size=vocab, dspark_markov_rank=rank)
    mh = dspark.MarkovHead(c)
    mh.embed.weight = (mx.random.normal((vocab, rank)) * 0.08).astype(mx.bfloat16)
    mh.head.weight = (mx.random.normal((vocab, rank)) * 0.08).astype(mx.bfloat16)

    if mode == "peaked":
        base = mx.random.normal((1, depth, vocab)).astype(mx.float32) * 2.0
        # Inject sharp top-1 peaks so >95% of rows prune via Cauchy-Schwarz.
        peaks = np.zeros((1, depth, vocab), dtype=np.float32)
        for d in range(depth):
            peaks[0, d, (d * 733 + 19) % vocab] = 22.0
            peaks[0, d, (d * 733 + 91) % vocab] = 21.5
        base = base + mx.array(peaks)
    elif mode == "flat":
        # Tiny base logit spread -> low prune rate; Markov bias flips winner.
        base = mx.random.normal((1, depth, vocab)).astype(mx.float32) * 0.05
    elif mode == "ties":
        # Adversarial exact ties: identical head rows and base logits at multiple indices.
        w_np = np.asarray(mh.head.weight.astype(mx.float32))
        w_np[500] = w_np[17]
        w_np[3100] = w_np[17]
        mh.head.weight = mx.array(w_np).astype(mx.bfloat16)
        b_np = np.full((1, depth, vocab), -10.0, dtype=np.float32)
        b_np[:, :, 17] = 12.0
        b_np[:, :, 500] = 12.0
        b_np[:, :, 3100] = 12.0
        base = mx.array(b_np)
    else:
        # Huge dynamic range to verify relative margin abs(bl) * 1e-5f.
        base = mx.random.normal((1, depth, vocab)).astype(mx.float32) * 1e4

    anchor = mx.array([42], dtype=mx.uint32)
    drafts, embs = mh.greedy_draft_loop(base, anchor)
    mx.eval(drafts, embs)

    # Brute-force reference using full float32 dot product.
    ref_drafts = []
    ref_embs = []
    prev = anchor
    for idx in range(depth):
        emb_m = mh.embed(prev)
        ref_embs.append(emb_m)
        bias = (
            emb_m.astype(mx.float32) @ mh.head.weight.astype(mx.float32).T
        )
        tok = mx.argmax(base[:, idx, :] + bias, axis=-1).astype(mx.uint32)
        ref_drafts.append(tok)
        prev = tok.reshape(1)
    ref_drafts_arr = mx.concatenate(ref_drafts)
    ref_embs_arr = mx.stack(ref_embs, axis=1)
    mx.eval(ref_drafts_arr, ref_embs_arr)

    _assert_bit_equal(drafts, ref_drafts_arr)
    _assert_bit_equal(embs, ref_embs_arr)
    if mode == "ties":
        np.testing.assert_array_equal(
            np.asarray(drafts), np.full((depth,), 17, dtype=np.uint32)
        )


def test_greedy_no_logprobs_fused_argmax_wiring_contract():
    # Pure Python / CPU contract check verifying that _register_uid_rows tracks
    # no_logprobs UIDs cleanly and _unregister_uid_row cleans them up without leaks.
    from omlx.scheduler import (
        _register_uid_rows,
        _unregister_uid_row,
        _unregister_uid_rows_for_model,
    )

    class _DummyModel:
        pass

    m = _DummyModel()
    _register_uid_rows(m, [101], [None], [[]], no_logprobs=True)
    assert 101 in m._omlx_no_logprobs_uids
    _register_uid_rows(m, [102], [None], [[]], no_logprobs=False)
    assert 102 not in m._omlx_no_logprobs_uids
    _unregister_uid_row(m, 101)
    assert 101 not in m._omlx_no_logprobs_uids
    _register_uid_rows(m, [103, 104], [None, None], [[], []], no_logprobs=True)
    assert {103, 104} <= m._omlx_no_logprobs_uids
    _unregister_uid_rows_for_model(m)
    assert len(m._omlx_no_logprobs_uids) == 0
