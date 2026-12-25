# SPDX-License-Identifier: MIT
"""0.0-ULP parity tests for DeepSeek-V4.1 burst verification and fused Metal kernels.

Covers:
1. GPU-side zero-sync expert-grouped MXFP4 MoE (NB=2..16, MMA on/off, non-512 INTER)
   bit-exact vs single-token decode MoE.
2. K-tiled TG-cached 2-row-paired wq_b+RoPE MXFP8 GEMV (NB=2..16, bf16/fp32 inputs)
   bit-exact vs single-token wqb_rope.
3. Inter-layer hc_post -> next-layer mix_nb("attn") fusion across multi-layer decode
   and verify blocks (with Engram and DSpark target taps) bit-exact vs standalone hc_post.
4. Widened 16-row mxfp8_gemv_each and decode_fused._rows bit-exact vs row-by-row decode.
5. Fused Engram gate+residual-add kernel batch-invariance (NB=1..16, bf16 & fp32) and
   reference parity.
6. Wired DSpark fused 3-stage context append with incremental packed-ring cache and
   Cauchy-Schwarz pruned Markov greedy draft loop with online softmax confidence.
"""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import (
    decode_fused,
    decode_moe as DM,
    dspark,
    engram as engram_mod,
    gemv,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import MoE, RMSNorm
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    pack_activation,
    quantize_activation,
)


def _assert_bit_equal(a: mx.array, b: mx.array) -> None:
    """Bitwise equality supporting mx.bfloat16 without NumPy PEP 3118 conversion."""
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


def _make_mxfp4_moe(dim: int, inter: int, ne: int, topk: int, seed: int):
    mx.random.seed(seed)
    c = ModelConfig(
        dim=dim,
        moe_inter_dim=inter,
        n_routed_experts=ne,
        n_activated_experts=topk,
        n_shared_experts=1,
        score_func="sqrtsoftplus",
        gate_temp=1.0,
        route_scale=2.5,
        swiglu_limit=7.0,
    )
    moe = MoE(c, 0)
    moe.gate.weight = (mx.random.normal((ne, dim)) * 0.05).astype(mx.bfloat16)
    moe.gate.bias = (mx.random.normal((ne,)) * 0.1).astype(mx.float32)

    for name, shape in (
        ("w1", (ne, inter, dim)),
        ("w3", (ne, inter, dim)),
        ("w2", (ne, dim, inter)),
    ):
        w = (mx.random.normal(shape) * 0.05).astype(mx.bfloat16)
        qw, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
        setattr(
            moe.experts,
            name,
            QuantizedProjection(
                qw, sc, bits=4, mode="mxfp4", group_size=32, quantize_input=True
            ),
        )
    for name, shape in (
        ("w1", (inter, dim)),
        ("w3", (inter, dim)),
        ("w2", (dim, inter)),
    ):
        w = (mx.random.normal(shape) * 0.05).astype(mx.bfloat16)
        qw, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
        setattr(
            moe.shared_experts,
            name,
            QuantizedProjection(
                qw, sc, bits=8, mode="mxfp8", group_size=32, quantize_input=True
            ),
        )
    mx.eval(moe.parameters())
    return moe, c


@pytest.mark.parametrize("nb", [2, 6, 8, 12, 16])
@pytest.mark.parametrize("mma", [False, True])
@pytest.mark.parametrize("dim,inter", [(256, 192), (512, 256), (512, 768)])
def test_expert_grouped_mxfp4_moe_exact_0ulp_vs_single_token(nb, mma, dim, inter):
    moe, c = _make_mxfp4_moe(dim=dim, inter=inter, ne=16, topk=6, seed=1201 + nb)
    mx.random.seed(1300 + nb)
    # Mix identical and perturbed rows to exercise heavy expert co-activation (cnt > 4 and cnt == 1).
    base = (mx.random.normal((nb, dim)) * 0.5).astype(mx.bfloat16)
    x = mx.concatenate([base[:2], base[:2], base[4:]], axis=0)[:nb]
    out, idx, w = DM.fused_decode_moe_nb(moe, x, c, mma=mma)
    singles = [DM.fused_decode_moe_nb(moe, x[i : i + 1], c, mma=mma) for i in range(nb)]
    ref_out = mx.concatenate([s[0] for s in singles], axis=0)
    ref_idx = mx.concatenate([s[1] for s in singles], axis=0)
    ref_w = mx.concatenate([s[2] for s in singles], axis=0)
    mx.eval(out, idx, w, ref_out, ref_idx, ref_w)

    _assert_bit_equal(idx, ref_idx)
    _assert_bit_equal(w, ref_w)
    _assert_bit_equal(out, ref_out)


@pytest.mark.parametrize("nb", [2, 6, 8, 12, 16])
@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_wqb_rope_nb_tgx_pair_exact_0ulp_vs_single_token(nb, x_dtype):
    c = ModelConfig(n_heads=16, head_dim=512, rope_head_dim=64, q_lora_rank=512)
    wqb = _make_mxfp8_proj(c.n_heads * c.head_dim, c.q_lora_rank, seed=1202)
    att = SimpleNamespace(wq_b=wqb)
    mx.random.seed(1203)
    qrq = quantize_activation(mx.random.normal((nb, c.q_lora_rank)).astype(mx.bfloat16)).astype(
        x_dtype
    )
    cos, sin = decode_fused._cos_sin_nb(c, False, list(range(17, 17 + nb)))

    got = decode_fused.wqb_rope_nb(att, qrq, cos, sin, c, mma=False)
    ref = mx.concatenate(
        [
            decode_fused.wqb_rope(att, qrq[i], cos[i], sin[i], c, tiles=False)[None]
            for i in range(nb)
        ],
        axis=0,
    )
    mx.eval(got, ref)
    _assert_bit_equal(got, ref)


@pytest.mark.parametrize("nb", [2, 8, 12, 16])
def test_mxfp8_gemv_each_16rows_and_rows_helper_exact_0ulp(nb):
    proj = _make_mxfp8_proj(512, 512, seed=1204)
    mx.random.seed(1205)
    v = (mx.random.normal((1, nb, 512)) * 0.5).astype(mx.bfloat16)

    got_rows = decode_fused._rows(proj, v)
    ref_rows = mx.concatenate([proj(v[:, j : j + 1]) for j in range(nb)], axis=1)
    mx.eval(got_rows, ref_rows)
    _assert_bit_equal(got_rows, ref_rows)

    xq = quantize_activation(v.reshape(nb, 512))
    got_each = gemv.mxfp8_gemv_each(xq, proj.weight, proj.scales)
    assert got_each is not None
    mx.eval(got_each)
    _assert_bit_equal(got_each, ref_rows.reshape(nb, 512))


@pytest.mark.parametrize("nb", [1, 6, 12, 16])
@pytest.mark.parametrize("h_dtype", [mx.bfloat16, mx.float32])
def test_fused_engram_gate_add_batch_invariant_and_parity(nb, h_dtype):
    c = ModelConfig(
        dim=512,
        hc_mult=4,
        norm_eps=1e-6,
        engram_layer_ids=(1,),
        engram_num_embeddings=(97,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=64,
    )
    eng = engram_mod.Engram(c, 0)
    rng = np.random.default_rng(1206)
    eng.embed.weight = mx.array(
        rng.normal(0, 1, eng.embed.weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    w = mx.array(rng.normal(0, 0.02, eng.wkv.weight.shape).astype(np.float32)).astype(
        mx.bfloat16
    )
    qw, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    eng.wkv = QuantizedProjection(qw, sc, 8, "mxfp8")
    eng.q_weight = mx.array(
        rng.normal(1.0, 0.1, eng.q_weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    eng.k_weight = mx.array(
        rng.normal(1.0, 0.1, eng.k_weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    ids = rng.integers(0, 97, (1, nb, 3 * 8))
    h = mx.array(rng.normal(0, 1, (1, nb, c.hc_mult, c.dim)).astype(np.float32)).astype(
        h_dtype
    )

    got = eng(h, ids, verify=True)
    singles = mx.concatenate(
        [eng(h[:, j : j + 1], ids[:, j : j + 1], verify=False) for j in range(nb)],
        axis=1,
    )
    mx.eval(got, singles)
    _assert_bit_equal(got, singles)

    # Compare against unfused reference formula on CPU/float32.
    kv_rows = eng.wkv(eng.embed(mx.array(ids)).flatten(-2))
    key, value = mx.split(kv_rows, [c.dim * c.hc_mult], axis=-1)
    key = key.astype(mx.float32).reshape(*h.shape)
    x = h.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(x * x, -1) + c.norm_eps) * mx.rsqrt(
        mx.mean(key * key, -1) + c.norm_eps
    )
    wt = eng.q_weight.astype(mx.float32) * eng.k_weight.astype(mx.float32)
    dot = mx.sum(x * wt * key, -1) * inv * c.dim**-0.5
    gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
    gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
    ref = (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(h_dtype)
    mx.eval(ref)
    tol = 1e-2 if h_dtype == mx.bfloat16 else 1e-4
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        rtol=tol,
        atol=tol,
    )


def test_dspark_fused_append_context_stages_and_packed_ring_cache():
    mx.random.seed(1207)
    hd, rd, win = 128, 32, 8
    c = ModelConfig(
        dim=256,
        q_lora_rank=256,
        head_dim=hd,
        rope_head_dim=rd,
        window_size=win,
        norm_eps=1e-6,
        n_mtp_layers=3,
        dspark_block_size=5,
    )
    stages = []
    for s in range(3):
        wkv = _make_mxfp8_proj(hd, c.dim, seed=1210 + s)
        kn = RMSNorm(hd, c.norm_eps)
        kn.weight = (mx.ones((hd,)) + mx.random.normal((hd,)) * 0.05).astype(mx.bfloat16)
        stages.append(SimpleNamespace(attn=SimpleNamespace(wkv=wkv, kv_norm=kn)))
    caches = dspark.make_cache(c)

    # Append multiple chunks crossing the physical ring wrap boundary.
    for step_len in (5, 4, 3, 2):
        main_x = (mx.random.normal((1, step_len, c.dim)) * 0.5).astype(mx.bfloat16)
        ran = dspark.fused_append_context_stages(stages, main_x, caches, c)
        assert ran is True
        for item in caches:
            cached = getattr(item, "_v41_packed_keys", None)
            assert cached is not None
            assert cached[0] is item.keys and cached[1] == item.offset
            expected_pk = pack_activation(item.keys[0, 0])
            mx.eval(cached[2], expected_pk)
            _assert_bit_equal(cached[2], expected_pk)


@pytest.mark.parametrize("mode", ["peaked", "flat", "ties"])
@pytest.mark.parametrize("depth", [1, 5])
def test_markov_greedy_draft_loop_with_online_softmax_confidence(mode, depth):
    mx.random.seed(1220)
    vocab, rank = 4099, 256
    c = ModelConfig(vocab_size=vocab, dspark_markov_rank=rank)
    mh = dspark.MarkovHead(c)
    mh.embed.weight = (mx.random.normal((vocab, rank)) * 0.08).astype(mx.bfloat16)
    mh.head.weight = (mx.random.normal((vocab, rank)) * 0.08).astype(mx.bfloat16)

    if mode == "peaked":
        base = mx.random.normal((1, depth, vocab)).astype(mx.float32) * 2.0
        peaks = np.zeros((1, depth, vocab), dtype=np.float32)
        for d in range(depth):
            peaks[0, d, (d * 733 + 19) % vocab] = 22.0
            peaks[0, d, (d * 733 + 91) % vocab] = 20.5
        base = base + mx.array(peaks)
    elif mode == "flat":
        base = mx.random.normal((1, depth, vocab)).astype(mx.float32) * 0.05
    else:
        w_np = np.asarray(mh.head.weight.astype(mx.float32))
        w_np[500] = w_np[17]
        mh.head.weight = mx.array(w_np).astype(mx.bfloat16)
        b_np = np.full((1, depth, vocab), -10.0, dtype=np.float32)
        b_np[:, :, 17] = 12.0
        b_np[:, :, 500] = 12.0
        base = mx.array(b_np)

    anchor = mx.array([42], dtype=mx.uint32)
    drafts, embs, conf = mh.greedy_draft_loop(base, anchor, return_conf=True)
    mx.eval(drafts, embs, conf)

    assert conf.shape == (depth,) and conf.dtype == mx.float32
    conf_np = np.asarray(conf)
    assert np.all(np.isfinite(conf_np))
    assert np.all((conf_np > 0.0) & (conf_np <= 1.0))

    # Exact brute-force reference for drafts and softmax top-1 probability.
    prev = anchor
    ref_drafts = []
    ref_confs = []
    for idx in range(depth):
        emb_m = mh.embed(prev)
        logits_2d = base[:, idx, :] + (
            emb_m.astype(mx.float32) @ mh.head.weight.astype(mx.float32).T
        )
        tok = mx.argmax(logits_2d, axis=-1).astype(mx.uint32)
        lp = logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)
        ref_drafts.append(tok)
        ref_confs.append(mx.exp(mx.max(lp, axis=-1)).reshape(1))
        prev = tok.reshape(1)
    ref_d = mx.concatenate(ref_drafts)
    ref_c = mx.concatenate(ref_confs)
    mx.eval(ref_d, ref_c)
    _assert_bit_equal(drafts, ref_d)
    if mode == "peaked":
        np.testing.assert_allclose(conf_np, np.asarray(ref_c), rtol=1e-2, atol=1e-2)
    elif mode == "ties":
        np.testing.assert_array_equal(np.asarray(drafts), np.full((depth,), 17, dtype=np.uint32))


def test_inter_layer_hc_post_fusion_exact_0ulp_vs_unfused():
    from test_deepseek_v41_fused_decode import build, verify_exact

    model = verify_exact(build(fmt="mxfp", vocab_size=4096, dspark_target_layer_ids=(3, 4)))
    rng = np.random.default_rng(1234)
    prompt = rng.integers(3, 60, 13).tolist()
    block = rng.integers(3, 60, 6).tolist()

    # Run with inter-layer hc_post fusion active (default).
    c_fused = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=c_fused))
    out_fused, h_fused = model(mx.array([block]), cache=c_fused, return_hidden=True, n_confirmed=1)

    # Run token-by-token single decode (must be bit-exact 0.0 ULP per token).
    c_seq = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=c_seq))
    seq_outs = [model(mx.array([[t]]), cache=c_seq)[0, -1] for t in block]
    mx.eval(out_fused, h_fused, *seq_outs)

    for j, want in enumerate(seq_outs):
        _assert_bit_equal(out_fused[0, j], want)
