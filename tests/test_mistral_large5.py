# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mistral Large 5 (NemoChonk) architecture and oMLX integration."""

import tempfile
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from jinja2 import Template
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from omlx.adapter.output_parser import detect_output_parser
from omlx.api.utils import (
    cache_reasoning_output,
    chat_template_preserves_mid_system,
    uses_native_reasoning_content,
)
from omlx.engine.vlm import TOKENIZER_CHAT_TEMPLATE_MODEL_TYPES, VLMBatchedEngine
from omlx.model_discovery import VLM_MODEL_TYPES, VLM_NATIVE_TEXT_MODEL_TYPES
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5.config import (
    ModelConfig,
    TextConfig,
    VisionConfig,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from omlx.patches.mistral_large5.convert import _CHAT_TEMPLATE
from omlx.patches.mistral_large5.gdp import (
    RMSNormGated,
    gdp_recurrence,
    gdp_recurrence_ref,
)
from omlx.patches.mistral_large5.kernels import (
    clamped_relu2_fast,
    rms_norm_gated_64,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)
from omlx.patches.mistral_large5.loading import (
    _infer_quant_specs,
    _quantize_model_for_weights,
)
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.moe import (
    WideResidualConnection,
    clamped_relu2,
)
from omlx.patches.mistral_large5.processing import parse_mistral5_tool_calls
from omlx.patches.mistral_large5.vision import MistralLarge5PatchMerger
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.utils.model_loading import _has_mtp_heads, _is_mtp_compatible

NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)


def _tiny_config(*, with_vision: bool = False, index_topk: int = 8) -> ModelConfig:
    text = TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern="M-M*E",
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_latent_size=32,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        index_topk=index_topk,
        index_n_heads=2,
        index_head_dim=16,
        unemb_logits_in_fp32=True,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": index_topk, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        },
    )
    vis = (
        VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=8,
            image_size=56,
            patch_size=14,
        )
        if with_vision
        else None
    )
    return ModelConfig(text_config=text, vision_config=vis, spatial_merge_size=2)


def test_nemochonk_hybrid_layer_pattern() -> None:
    mixers, ffns = parse_hybrid_layer_pattern(NEMOCHONK_PATTERN)
    assert len(NEMOCHONK_PATTERN) == 72
    assert len(mixers) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8
    sub_blocks = blocks_of_sublayers(NEMOCHONK_PATTERN)
    assert len(sub_blocks) == 72
    assert sub_blocks[0] == 0 and sub_blocks[1] == 0
    assert sub_blocks[4] == 2 and sub_blocks[5] == 3 and sub_blocks[6] == 3
    assert sub_blocks[-1] == 39


@pytest.mark.parametrize("batch,seq_len,use_state,use_mask", [
    (1, 1, False, False),
    (1, 1, True, False),
    (2, 4, True, False),
    (2, 16, False, False),
    (2, 8, True, True),
])
def test_gdp_metal_matches_reference(
    batch: int, seq_len: int, use_state: bool, use_mask: bool
) -> None:
    mx.random.seed(42)
    n_heads, head_k, head_v, h_steps = 4, 128, 64, 3
    q = mx.random.normal((batch, seq_len, n_heads, head_k), dtype=mx.bfloat16) * 0.2
    k = mx.random.normal((batch, seq_len, n_heads, h_steps, head_k), dtype=mx.bfloat16) * 0.2
    v = mx.random.normal((batch, seq_len, n_heads, h_steps, head_v), dtype=mx.bfloat16) * 0.2
    g = mx.sigmoid(mx.random.normal((batch, seq_len, n_heads), dtype=mx.float32))
    beta = mx.sigmoid(mx.random.normal((batch, seq_len, n_heads, h_steps), dtype=mx.float32))
    state = (
        mx.random.normal((batch, n_heads, head_v, head_k), dtype=mx.float32) * 0.1
        if use_state
        else None
    )
    mask = None
    if use_mask:
        mask = mx.array(
            [
                [True] * (seq_len - 2) + [False, False],
                [False, False] + [True] * (seq_len - 2),
            ]
        )

    y_ref, s_ref = gdp_recurrence_ref(q, k, v, g, beta, state=state, mask=mask)
    y_got, s_got = gdp_recurrence(q, k, v, g, beta, state=state, mask=mask)
    mx.eval(y_ref, s_ref, y_got, s_got)

    assert float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32)))) < 5e-3
    assert float(mx.max(mx.abs(s_got - s_ref))) < 1e-4


def test_rms_norm_gated_mamba2_order() -> None:
    mx.random.seed(7)
    norm = RMSNormGated(128, group_size=64, eps=1e-5)
    norm.weight = mx.random.normal((128,), dtype=mx.bfloat16)
    x = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
    gate = mx.random.normal((2, 3, 128), dtype=mx.bfloat16)
    got = norm(x, gate)

    # Reference: rms_norm(x * silu(gate)) * weight per 64-dim group
    xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
    xg = xf.reshape(2, 3, 2, 64)
    ref = (xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + 1e-5)).reshape(2, 3, 128)
    ref = (ref * norm.weight.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 1e-4


def test_wide_residual_read_write() -> None:
    conn = WideResidualConnection(3, max_forget=0.1)
    conn.read_logit = mx.array([0.0, 1.0, -1.0], dtype=mx.float32)
    conn.write_logit = mx.array([0.5, -0.5, 0.0], dtype=mx.float32)
    conn.retention_logit = mx.array([2.0, 0.0, -2.0], dtype=mx.float32)
    streams = mx.ones((1, 2, 3, 4), dtype=mx.float32)
    update = mx.full((1, 2, 4), 2.0, dtype=mx.float32)
    new_streams = conn.write(streams, update)
    read_out = conn.read(new_streams)
    mx.eval(new_streams, read_out)

    expected_w = 2.0 * mx.sigmoid(conn.write_logit)
    expected_ret = 1.0 - 0.1 * mx.sigmoid(-conn.retention_logit)
    expected_s = expected_ret + 2.0 * expected_w
    expected_r = mx.sum(mx.sigmoid(conn.read_logit) * expected_s)
    assert float(mx.max(mx.abs(read_out - expected_r))) < 1e-5


def test_clamped_relu2_bounds() -> None:
    x = mx.array([-100.0, -1.0, 0.0, 2.0, 100.0], dtype=mx.float32)
    y = clamped_relu2(x, clamp_scale=16.0)
    mx.eval(y)
    vals = y.tolist()
    assert vals[0] == 0.0 and vals[1] == 0.0 and vals[2] == 0.0
    assert 3.9 < vals[3] < 4.0
    assert abs(vals[4] - 256.0) < 1e-2


def test_tiny_model_prefill_decode_equivalence_and_sparse_topk() -> None:
    mx.random.seed(123)
    cfg = _tiny_config(with_vision=False, index_topk=4)
    model = Model(cfg)
    model.language_model.attach_mtp()
    mx.eval(model.parameters())

    caches_full = model.language_model.make_cache()
    assert isinstance(caches_full[0], ArraysCache)
    assert isinstance(caches_full[1], ArraysCache)
    assert isinstance(caches_full[2], CacheList)
    assert isinstance(caches_full[2][0], KVCache)
    assert isinstance(caches_full[2][1], KVCache)

    # Sequence of length 7 (> index_topk=4 to exercise sparse top-k attention!)
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    out_full = model.language_model(tokens, cache=caches_full)

    # Split: prefill first 4 tokens, then decode tokens 4, 5, 6 one by one
    caches_step = model.language_model.make_cache()
    model.language_model(tokens[:, :4], cache=caches_step)
    step_logits = []
    for pos in range(4, 7):
        step_out = model.language_model(tokens[:, pos : pos + 1], cache=caches_step)
        step_logits.append(step_out.logits)
    got = mx.concatenate(step_logits, axis=1)
    ref = out_full.logits[:, 4:, :]
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got - ref))) < 1e-3

    # Exercise MTP forward pass
    mtp = model.language_model.mtp
    mtp_cache = mtp.make_cache()
    trunk_out = model.language_model(tokens[:, :4], return_hidden=True)
    emb = model.language_model.model.embed_tokens(tokens[:, 1:5])
    mtp_h = mtp(emb, trunk_out.hidden_states, cache=mtp_cache)
    mx.eval(mtp_h)
    assert mtp_h.shape == (1, 4, cfg.text_config.hidden_size)


def test_patch_merger_matches_unfold_order() -> None:
    cfg = _tiny_config(with_vision=True)
    merger = MistralLarge5PatchMerger(cfg)
    # Single 4x4 patch grid (56x56 pixels with patch_size=14), dim=32
    x = mx.arange(16 * 32, dtype=mx.float32).reshape(16, 32)
    image_sizes = mx.array([[56, 56]])
    # Identity-check channel-major unfold ordering via raw linear weight
    merger.merging_layer.weight = mx.eye(32, 32 * 4, dtype=mx.float32)
    out = merger(x, image_sizes)
    mx.eval(out)
    assert out.shape == (4, 32)
    # Patch (0,0) has 2x2 sub-patches at rows [0, 1, 4, 5]; channel 0 is indices 0..3
    # With eye(32, 128), row 0 picks channel 0..7 across the first 4*8 entries:
    # Specifically entry 0 = x[0,0], entry 1 = x[1,0], entry 2 = x[4,0], entry 3 = x[5,0]
    assert out[0, 0].item() == x[0, 0].item()
    assert out[0, 1].item() == x[1, 0].item()
    assert out[0, 2].item() == x[4, 0].item()
    assert out[0, 3].item() == x[5, 0].item()


def test_tool_parser_and_discovery_registration() -> None:
    assert "mistral_large5" in VLM_MODEL_TYPES
    assert "mistral_large5" in VLM_NATIVE_TEXT_MODEL_TYPES

    parsed = parse_mistral5_tool_calls(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]get_time[ARGS]{"tz": "CET"}'
    )
    assert parsed == [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_time", "arguments": {"tz": "CET"}},
    ]


def test_output_parser_normalizes_mistral5_think_tokens() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"[THINK]": [34], "[/THINK]": [35]}.get(text, [100])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join({34: "[THINK]", 35: "[/THINK]", 100: "hi"}.get(i, "") for i in ids)

    tok = _FakeTok()
    factory = detect_output_parser("nemochonk", tok, {"model_type": "mistral_large5"})
    assert factory is not None
    assert factory.kind == "mistral_large5"
    session = factory.create_session(tok)
    assert session.process_token(34).stream_text == "<think>\n"
    assert session.process_token(100).stream_text == "hi"
    assert session.process_token(35).stream_text == "</think>"


def test_fused_metal_kernels_match_references() -> None:
    mx.random.seed(99)
    streams = mx.random.normal((2, 3, 3, 128)).astype(mx.bfloat16)
    r1 = mx.array([0.2, -0.5, 0.9], dtype=mx.float32)
    r2 = mx.array([-0.3, 0.7, 0.1], dtype=mx.float32)
    w1 = mx.random.normal((128,)).astype(mx.bfloat16)
    w2 = mx.random.normal((128,)).astype(mx.bfloat16)
    eps = 1e-5

    # Reference wide_read + RMSNorm (exact BF16 readout -> mx.fast.rms_norm)
    def ref_read_norm(s: mx.array, logit: mx.array, weight: mx.array) -> mx.array:
        weights = mx.sigmoid(logit).astype(s.dtype).astype(mx.float32).reshape(1, 1, 3, 1)
        x = mx.sum(s.astype(mx.float32) * weights, axis=-2).astype(s.dtype)
        return mx.fast.rms_norm(x, weight, eps)

    got1 = wide_read_rms_norm(streams, r1, w1, eps)
    exp1 = ref_read_norm(streams, r1, w1)
    assert mx.allclose(got1.astype(mx.float32), exp1.astype(mx.float32), rtol=2e-2, atol=2e-2).item()

    got1_f32 = wide_read_rms_norm(streams.astype(mx.float32), r1, w1.astype(mx.float32), eps)
    exp1_f32 = ref_read_norm(streams.astype(mx.float32), r1, w1.astype(mx.float32))
    assert mx.max(mx.abs(got1_f32 - exp1_f32)).item() < 1e-5

    got_a, got_b = wide_read2_rms_norm(streams, r1, w1, r2, w2, eps)
    exp_b = ref_read_norm(streams, r2, w2)
    assert mx.allclose(got_a.astype(mx.float32), exp1.astype(mx.float32), rtol=2e-2, atol=2e-2).item()
    assert mx.allclose(got_b.astype(mx.float32), exp_b.astype(mx.float32), rtol=2e-2, atol=2e-2).item()

    # Reference wide_write
    upd = mx.random.normal((2, 3, 128)).astype(mx.bfloat16)
    wl = mx.array([0.1, 0.4, -0.2], dtype=mx.float32)
    ret = mx.array([-0.6, 0.2, 0.8], dtype=mx.float32)
    got_w = wide_write(streams, upd, wl, ret, 0.1)
    scale_w = (2.0 * mx.sigmoid(wl)).astype(mx.bfloat16).reshape(1, 1, 3, 1)
    scale_r = (1.0 - 0.1 * mx.sigmoid(-ret)).astype(mx.bfloat16).reshape(1, 1, 3, 1)
    exp_w = streams * scale_r + upd[:, :, None, :] * scale_w
    assert mx.allclose(got_w.astype(mx.float32), exp_w.astype(mx.float32), rtol=2e-2, atol=2e-2).item()

    # Reference rms_norm_gated_64
    x = mx.random.normal((2, 4, 256)).astype(mx.bfloat16)
    g = mx.random.normal((2, 4, 256)).astype(mx.bfloat16)
    ow = mx.random.normal((256,)).astype(mx.bfloat16)
    got_rg = rms_norm_gated_64(x, g, ow, eps)
    gated = x.astype(mx.float32) * nn.silu(g.astype(mx.float32))
    gated = gated.reshape(2, 4, 4, 64)
    exp_rg = (
        mx.fast.rms_norm(gated, None, eps).reshape(2, 4, 256) * ow.astype(mx.float32)
    ).astype(mx.bfloat16)
    assert mx.allclose(got_rg.astype(mx.float32), exp_rg.astype(mx.float32), rtol=2e-2, atol=2e-2).item()

    # Reference clamped_relu2_fast
    z = mx.random.normal((3, 5, 128)).astype(mx.bfloat16) * 4.0
    got_act = clamped_relu2_fast(z, 16.0)
    exp_act = clamped_relu2(z, 16.0)
    assert mx.allclose(got_act.astype(mx.float32), exp_act.astype(mx.float32), rtol=2e-2, atol=2e-2).item()


def test_mixed_affine8_and_mxfp4_quantization_roundtrip() -> None:
    cfg = _tiny_config(with_vision=False)
    model = Model(cfg)
    raw_weights = dict(tree_flatten(model.parameters()))
    quant_weights: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if k.endswith(("embed_tokens.weight", "lm_head.weight", ".self_attn.wqkv_gate.weight")):
            stem = k.removesuffix(".weight")
            w, s, b = mx.quantize(v, group_size=64, bits=8, mode="affine")
            quant_weights[f"{stem}.weight"] = w
            quant_weights[f"{stem}.scales"] = s
            quant_weights[f"{stem}.biases"] = b
        elif ".switch_mlp." in k and k.endswith(".weight"):
            stem = k.removesuffix(".weight")
            w, s = mx.quantize(v, group_size=32, bits=4, mode="mxfp4")
            quant_weights[f"{stem}.weight"] = w
            quant_weights[f"{stem}.scales"] = s
        else:
            quant_weights[k] = v

    specs = _infer_quant_specs(quant_weights)
    assert specs["language_model.model.embed_tokens"] == {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    assert specs["language_model.lm_head"] == {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    assert any(
        ".switch_mlp." in k and v == {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        for k, v in specs.items()
    )

    reloaded = Model(cfg)
    _quantize_model_for_weights(reloaded, quant_weights, cfg)
    reloaded.load_weights(list(quant_weights.items()), strict=True)
    assert isinstance(reloaded.language_model.model.embed_tokens, nn.QuantizedEmbedding)
    assert isinstance(reloaded.language_model.lm_head, nn.QuantizedLinear)

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = reloaded(ids)
    assert out.logits.shape == (1, 4, cfg.text_config.vocab_size)


@pytest.mark.parametrize("accepted", [0, 1, 3])
def test_mtp_verify_and_gdp_rollback_matches_clean_decode(accepted: int) -> None:
    mx.random.seed(123)
    cfg = _tiny_config(with_vision=False)
    model = Model(cfg)
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True, depth=3, depth_fixed=True)
    assert lm.get_mtp_module() is not None
    assert lm._omlx_mtp_decode_enabled is True
    assert lm._omlx_mtp_head_hidden_normed is True

    prefix = mx.array([[3, 7, 11]], dtype=mx.int32)
    draft_block = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_tok = mx.array([[42]], dtype=mx.int32)

    # 1. Speculative path: prefill prefix, verify 4-token block with return_hidden=True,
    #    rollback to `accepted`, then decode `next_tok`.
    spec_cache = lm.make_cache()
    lm(prefix, cache=spec_cache)
    verify_out = lm(draft_block, cache=spec_cache, return_hidden=True)
    assert verify_out.gdn_states is not None
    assert len(verify_out.gdn_states) == 2  # Two GDP layers in "M-M*E"
    lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, 4)
    spec_next = lm(next_tok, cache=spec_cache).logits

    # 2. Clean reference path: prefill prefix + accepted+1 tokens, then decode `next_tok`.
    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_block[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits

    diff = mx.max(mx.abs(spec_next - ref_next)).item()
    assert diff < 1e-4

    # 3. Smoke-test MTP forward with flat cache list.
    mtp_cache = lm.make_mtp_cache()
    assert len(mtp_cache) == 2
    mtp_logits, mtp_h = lm.mtp_forward(
        verify_out.hidden_states[:, :1, :],
        draft_block[:, :1],
        mtp_cache,
        return_hidden=True,
        logits_keep=1,
    )
    assert mtp_logits.shape == (1, 1, cfg.text_config.vocab_size)
    assert mtp_h.shape == (1, 1, cfg.text_config.hidden_size)


def test_mtp_compatibility_registration() -> None:
    cfg = _tiny_config(with_vision=False).to_dict()
    assert cfg["text_config"]["num_nextn_predict_layers"] == 1
    assert _has_mtp_heads(cfg) is True
    assert _is_mtp_compatible(cfg, "mistral_large5") is True


def test_dsa_indexer_nax_dispatch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    mx.random.seed(21)
    idx_mod = mistral5_sparse_mqa.MistralLarge5Indexer(
        hidden_size=128, n_heads=4, head_dim=128, topk=8, norm_eps=1e-6
    )
    for sub in (idx_mod.q_input_norm, idx_mod.wq_b, idx_mod.wk, idx_mod.weights_proj, idx_mod.k_norm):
        for name, val in sub.parameters().items():
            setattr(sub, name, val.astype(mx.bfloat16))

    x = mx.random.normal((1, 16, 128)).astype(mx.bfloat16)
    ref_topk = idx_mod(x)
    assert ref_topk is not None

    calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int, int]] = []

    def fake_nax(q, k, w, before, pool_len, ratio, rounded=False, out_dtype=mx.bfloat16):
        del rounded
        calls.append((q.shape, k.shape, w.shape, before, pool_len, ratio))
        assert q.dtype == mx.bfloat16
        assert k.dtype == mx.bfloat16
        assert w.dtype == mx.bfloat16
        dots = mx.einsum("shd,pd->shp", q.astype(mx.float32), k.astype(mx.float32))
        scores = mx.sum(mx.maximum(dots, 0.0) * w.astype(mx.float32)[..., None], axis=1)
        s_idx = mx.arange(q.shape[0], dtype=mx.int32)[:, None] + before
        p_idx = mx.arange(pool_len, dtype=mx.int32)[None, :]
        scores = mx.where(p_idx <= s_idx, scores, mx.array(-1e30, dtype=mx.float32))
        return scores.astype(out_dtype)

    monkeypatch.setattr(mistral5_sparse_mqa, "is_nax_available", lambda: True)
    monkeypatch.setattr(mistral5_sparse_mqa, "indexer_scores_nax", fake_nax)

    nax_topk = idx_mod(x)
    assert nax_topk is not None
    assert calls == [((16, 4, 128), (16, 128), (16, 4), 0, 16, 1)]
    assert nax_topk.shape == (1, 16, 8)
    # Last row attends all 16 keys; top-8 index sets should agree.
    assert set(nax_topk[0, -1].tolist()) == set(ref_topk[0, -1].tolist())


def test_sparse_mqa_gathered_matches_dense_masked_sdpa() -> None:
    mx.random.seed(37)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=16,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q_len, kv_len, topk = 20, 40, 16
        q = mx.random.normal((batch, 16, q_len, 64)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, 64)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.random.normal((batch, q_len, kv_len))
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos, rand_scores, -1e9
        )
        idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )
        valid = idx <= q_pos

        got = attn._sparse_mqa(q, k, v, idx, None)
        sel_mask = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
        b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
        l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
        sel_mask = sel_mask.at[b_i, l_i, idx].add(valid)
        ref = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=attn.scale, mask=sel_mask[:, None, :, :]
        )
        diff = mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert diff < 2e-2


def test_gdp_8lane_kernel_parity_production_dims() -> None:
    mx.random.seed(55)
    for seq_len in (1, 4, 24):
        q = mx.random.normal((1, seq_len, 4, 128)).astype(mx.bfloat16)
        k = mx.random.normal((1, seq_len, 4, 3, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, seq_len, 4, 3, 64)).astype(mx.bfloat16)
        g = mx.exp(-mx.abs(mx.random.normal((1, seq_len, 4))) * 0.1).astype(mx.float32)
        beta = mx.sigmoid(mx.random.normal((1, seq_len, 4, 3))).astype(mx.float32)
        s0 = mx.random.normal((1, 4, 64, 128)).astype(mx.float32) * 0.1
        mask = (
            mx.array([[i % 3 != 0 for i in range(seq_len)]], dtype=mx.bool_)
            if seq_len == 4
            else None
        )
        y_got, s_got = gdp_recurrence(q, k, v, g, beta, state=s0, mask=mask)
        y_ref, s_ref = gdp_recurrence_ref(q, k, v, g, beta, state=s0, mask=mask)
        assert mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item() < 2e-2
        assert mx.max(mx.abs(s_got - s_ref)).item() < 1e-4


def test_native_reasoning_and_mid_system_prefix_stability() -> None:
    assert (
        uses_native_reasoning_content(
            "NemoChonk-Nano-95BA7B",
            config_model_type="mistral_large5",
            engine_model_type="mistral_large5",
        )
        is True
    )
    assert (
        cache_reasoning_output(
            None, native_reasoning=True, chat_template_kwargs=None
        )
        is True
    )

    tpl = Template(_CHAT_TEMPLATE)

    class _TemplateTok:
        chat_template = _CHAT_TEMPLATE
        bos_token = "<s>"
        eos_token = "</s>"

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            **kwargs,
        ):
            del tokenize, add_generation_prompt
            return tpl.render(
                messages=messages,
                tools=tools,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
                continue_final_message=continue_final_message,
                **kwargs,
            )

    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(tok, preceding_role="user", placement="tail")
    assert chat_template_preserves_mid_system(tok, preceding_role="tool", placement="tail")

    # Multi-turn prefix stability with reasoning_content + tool call + mid-system
    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [{"function": {"name": "Read", "arguments": {"path": "a.py"}}}],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    p1 = tok.apply_chat_template(t1)
    p2 = tok.apply_chat_template(t2)
    assert p2.startswith(p1)
    assert "[THINK]plan[/THINK]" in p2
    assert "[SYSTEM_PROMPT]reminder[/SYSTEM_PROMPT]" in p2

    # enable_thinking=False suppresses MODEL_SETTINGS reasoning_effort block
    p_no_think = tok.apply_chat_template(t1, enable_thinking=False)
    assert "[MODEL_SETTINGS]" not in p_no_think


def test_scheduler_hot_cache_only_prefix_hit_mistral_large5() -> None:
    cfg = _tiny_config(with_vision=False, index_topk=8)
    model = Model(cfg)
    adapter = VLMModelAdapter(model)

    class _FakeTok:
        eos_token_id = 2
        eos_token_ids = {2}

        def encode(self, text: str, **kw):
            del kw
            return [int(x) for x in text.split()]

        def decode(self, ids, **kw):
            del kw
            return " ".join(str(i) for i in ids)

    with tempfile.TemporaryDirectory() as td:
        sc = SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=td,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        )
        sched = Scheduler(adapter, _FakeTok(), sc)

        p1 = [10 + (i % 100) for i in range(2100)]
        r1 = Request(
            request_id="ml5-t1",
            prompt=" ".join(str(x) for x in p1),
            prompt_token_ids=p1,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r1)
        while not r1.is_finished():
            sched.step()
        assert r1.cached_tokens == 0

        p2 = p1 + [50, 51, 52, 53]
        r2 = Request(
            request_id="ml5-t2",
            prompt=" ".join(str(x) for x in p2),
            prompt_token_ids=p2,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r2)
        while not r2.is_finished():
            sched.step()
        assert r2.cached_tokens == 2099


def test_vlm_prompt_formatting_preserves_text_prefix_for_image_turns() -> None:
    assert "mistral_large5" in TOKENIZER_CHAT_TEMPLATE_MODEL_TYPES
    tpl = Template(_CHAT_TEMPLATE)

    class _TemplateTok:
        chat_template = _CHAT_TEMPLATE
        bos_token = "<s>"
        eos_token = "</s>"

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            **kwargs,
        ):
            del tokenize, add_generation_prompt
            return tpl.render(
                messages=messages,
                tools=tools,
                bos_token=self.bos_token,
                eos_token=self.eos_token,
                continue_final_message=continue_final_message,
                **kwargs,
            )

    tok = _TemplateTok()
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._tokenizer = tok
    eng._processor = SimpleNamespace(tokenizer=tok)
    eng._vlm_model = SimpleNamespace(config=_tiny_config(with_vision=True))
    eng._model_type = "mistral_large5"
    eng._enable_thinking = None

    tools = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    t1 = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "Read diagram.png"},
        {
            "role": "assistant",
            "reasoning_content": "reading file",
            "content": "",
            "tool_calls": [{"function": {"name": "Read", "arguments": {"path": "a.png"}}}],
        },
        {"role": "tool", "content": "Image loaded"},
    ]
    t2 = t1 + [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
                {"type": "text", "text": "What is in this diagram?"},
            ],
        }
    ]

    p_text = eng._apply_chat_template(t1, tools=tools, add_generation_prompt=True)
    p_vlm, img_ranges, fmt_msgs, tpl_target = eng._render_vlm_prompt(
        t2,
        model_type="mistral_large5",
        num_images=1,
        num_audios=0,
        num_videos=0,
        chat_template_kwargs=None,
        tools=tools,
        is_partial=False,
    )
    assert tpl_target is tok
    assert img_ranges == [(4, 1)]
    assert p_vlm.startswith(p_text)
    assert "[IMG]What is in this diagram?" in p_vlm
    p_prefix = tpl_target.apply_chat_template(
        fmt_msgs[: img_ranges[0][0]],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    assert p_prefix == p_text
