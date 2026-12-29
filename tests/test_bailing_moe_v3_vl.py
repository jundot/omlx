# SPDX-License-Identifier: Apache-2.0
import json
import re
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_model
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from mlx_vlm.utils import process_inputs

from omlx.custom_kernels.nax import is_nax_available
from omlx.models.vlm import VLMModelAdapter
from omlx import oq
from omlx.oq import quantize_oq_streaming
from omlx.oqh import format as oqh_format
from omlx.oqh.loading import install_load_hook, require_native
from omlx.patches.bailing_moe_v3_vl import apply_ling_vl_patch, vlm
from omlx.patches.bailing_moe_v3_vl import model as ling_model
from omlx.patches.bailing_moe_v3_vl.model import Model, ModelArgs, bailing_hybrid
from omlx.patches.bailing_moe_v3_vl.vlm import Processor
from omlx.patches.mlx_lm_mtp import prompt_priming, set_mtp_active
from omlx.utils.model_loading import (
    lightning_mtp_supported,
    maybe_apply_pre_load_patches,
)
from tests.test_bailing_hybrid_dspark import _draft_weights
from tests.test_bailing_hybrid_patch import _checkpoint_weights, _minimal_config

IMAGE, VISION_START, VISION_END = 120, 121, 122


def _config():
    text = _minimal_config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        qk_rope_head_dim=8,
        mrope_section=[1, 2, 1],
    )
    vision = {
        "model_type": "qwen3_moe_vit",
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "in_channels": 3,
        "patch_size": 4,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
        "hidden_act": "gelu_pytorch_tanh",
        "disable_merger_proj": True,
    }
    return {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "text_config": text,
        "vision_config": vision,
        "image_token_id": IMAGE,
    }


def _ling33_config():
    config = _config()
    config["video_token_id"] = 123
    config["text_config"].update(
        layer_group_size=[1, 1, 1, 0],
        router_dtype="fp32",
        use_interleaved_frame_timestamp=True,
        num_nextn_predict_layers=0,
        q_lora_rank=16,
        index_compress_ratio=4,
        index_topk=8,
        index_n_heads=2,
        index_head_dim=16,
        index_weighted_pooling=True,
        index_k_norm_type="LayerNorm",
        index_k_norm_eps=1e-6,
        indexer_rope_interleave=True,
        gated_attention_proj_granularity_type="head_wise",
    )
    return config


def _ling33_trellis_config(layer_group_size=None):
    config = _ling33_config()
    if layer_group_size is None:
        layer_group_size = ([1] * 7 + [0]) * 9
    routed_layer = len(layer_group_size) - 1
    config["text_config"].update(
        num_hidden_layers=len(layer_group_size),
        layer_group_size=layer_group_size,
        first_k_dense_replace=routed_layer,
        hidden_size=128,
        moe_intermediate_size=384,
    )
    prefix = f"model.layers.{routed_layer}.mlp.switch_mlp"
    config[oqh_format.CONFIG_KEY] = {
        "version": oqh_format.TRELLIS_VERSION,
        "tensors": {
            f"{prefix}.{proj}": {"code": "t3"}
            for proj in ("gate_up_proj", "down_proj")
        },
    }
    return config, prefix


def test_ling33_trellis_direct_load_requires_declared_banks():
    install_load_hook()
    config, _ = _ling33_trellis_config()
    model = Model(ModelArgs.from_dict(config))
    original = model.model.layers[71].mlp.switch_mlp
    with pytest.raises(ValueError, match="requires strict loading"):
        model.load_weights([], strict=False)
    with pytest.raises(ValueError, match=r"gate_up_proj\.tq_words"):
        model.load_weights([("lm_head.weight", model.lm_head.weight)], strict=True)
    assert model.model.layers[71].mlp.switch_mlp is original


def test_ling33_trellis_checkpoint_is_admitted():
    config, _ = _ling33_trellis_config()
    require_native(config)


def _ling33_trellis_bank(prefix, words):
    gate_up, down = f"{prefix}.gate_up_proj", f"{prefix}.down_proj"
    return {
        f"{gate_up}.tq_words": mx.zeros((2, 768, words), mx.uint32),
        f"{gate_up}.tq_rscale": mx.ones((2, 768), mx.float32),
        f"{gate_up}.tq_isign": mx.zeros((1, 4), mx.uint32),
        f"{gate_up}.tq_osign": mx.zeros((2, 6, 4), mx.uint32),
        f"{down}.tq_words": mx.zeros((2, 128, words * 3), mx.uint32),
        f"{down}.tq_rscale": mx.ones((2, 128), mx.float32),
        f"{down}.tq_isign": mx.zeros((2, 3, 4), mx.uint32),
        f"{down}.tq_osign": mx.zeros((2, 1, 4), mx.uint32),
    }


@pytest.mark.parametrize("code,words", [("t2", 8), ("t2p5", 10), ("t3", 12), ("t3p5", 14), ("t4", 16), ("t5", 20), ("t6", 24)])
def test_ling33_trellis_rejects_wrong_down_input_rotation_shape(code, words):
    config, prefix = _ling33_trellis_config()
    for spec in config[oqh_format.CONFIG_KEY]["tensors"].values():
        spec["code"] = code
    model = Model(ModelArgs.from_dict(config))
    signs = f"{prefix}.down_proj.tq_isign"
    weights = _ling33_trellis_bank(prefix, words)
    assert model.sanitize(weights.copy())[signs].shape == (2, 3, 4)
    weights[signs] = weights[signs].reshape(2, 1, 12)
    with pytest.raises(ValueError, match=r"down_proj\.tq_isign"):
        model.sanitize(weights)
    install_load_hook()
    original = model.model.layers[71].mlp.switch_mlp
    with pytest.raises(ValueError, match=r"down_proj\.tq_isign"):
        model.load_weights(list(weights.items()), strict=True)
    assert model.model.layers[71].mlp.switch_mlp is original


@pytest.mark.parametrize("loader", ["direct", "disk"])
@pytest.mark.parametrize("projection", ["gate_up_proj", "down_proj"])
@pytest.mark.parametrize(
    "scale", [0.0, float("nan"), float("inf"), -float("inf"), -0.25],
    ids=["zero", "nan", "posinf", "neginf", "negative"],
)
def test_ling33_trellis_row_scale_admission(
    tmp_path, monkeypatch, loader, projection, scale
):
    config, prefix = _ling33_trellis_config(layer_group_size=[0])
    monkeypatch.setattr(ling_model, "is_ling_dspark_target", lambda _: True)
    install_load_hook()
    model = Model(ModelArgs.from_dict(config))
    original_bank = model.model.layers[0].mlp.switch_mlp
    original_head = model.lm_head.weight
    weights = {
        key: mx.zeros_like(value)
        for key, value in tree_flatten(model.parameters())
        if not key.startswith(f"{prefix}.")
    }
    weights.update(_ling33_trellis_bank(prefix, words=12))
    key = f"{prefix}.{projection}.tq_rscale"
    weights[key][-1, -1] = scale
    if loader == "disk":
        apply_ling_vl_patch()
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
        load_weights_calls = []
        load_weights = Model.load_weights

        def track_load_weights(self, *args, **kwargs):
            load_weights_calls.append(self)
            return load_weights(self, *args, **kwargs)

        monkeypatch.setattr(Model, "load_weights", track_load_weights)

        def load():
            return load_model(tmp_path, strict=True)[0]

    else:

        def load():
            model.load_weights(list(weights.items()), strict=True)
            return model

    if scale == 0.0:
        loaded = dict(tree_flatten(load().parameters()))
        assert mx.array_equal(loaded[key], weights[key]).item()
    else:
        with pytest.raises(ValueError, match=re.escape(key)):
            load()
        if loader == "disk":
            assert not load_weights_calls
        else:
            assert model.model.layers[0].mlp.switch_mlp is original_bank
            assert model.lm_head.weight is original_head


@pytest.mark.parametrize("field,value", [("num_experts", 1024), ("moe_intermediate_size", 192)])
def test_ling33_trellis_rejects_invalid_kernel_dimensions(field, value):
    config, _ = _ling33_trellis_config()
    model = Model(ModelArgs.from_dict(config))
    setattr(model.args, field, value)
    with pytest.raises(ValueError, match="expert dimensions"):
        model.sanitize({})


def test_ling33_dspark_captures_committed_taps_and_verifies_at_mrope_offset(
    tmp_path,
):
    config = _ling33_config()
    config["text_config"].update(
        num_hidden_layers=72, layer_group_size=([1] * 7 + [0]) * 9, num_shared_experts=1
    )
    mx.random.seed(713)
    model = Model(ModelArgs.from_dict(config))
    for layer in model.layers:
        if layer.is_global:
            attn = layer.attention
            attn.w_kc = mx.random.normal(attn.w_kc.shape) * 0.1
            attn.w_vc = mx.random.normal(attn.w_vc.shape) * 0.1
    model.eval()
    model.set_dtype(mx.bfloat16)
    prompt = mx.arange(13)[None]
    block = mx.array([[31, 32, 33]])
    cache = model.make_cache()
    mx.eval(model(prompt[:, :-1], cache=cache))
    mx.eval(model(prompt[:, -1:], cache=cache))
    serial = [
        model(row, cache=cache, position_ids=mx.full((3, 1, 1), 10 + i))
        for i, row in enumerate(mx.split(block, 3, axis=1))
    ]
    assert model.make_mtp_cache() == []
    weights = _draft_weights(tmp_path, config["text_config"])
    mx.save_safetensors(str(tmp_path / "draft_model.safetensors"), weights)
    model.attach_dspark(tmp_path)
    cache = model.make_cache()
    mx.eval(model(prompt[:, :-1], cache=cache))
    with prompt_priming.suppress_capture():
        _, last = model(prompt[:, -1:], cache=cache, return_hidden=True)
    draft_cache, offset = model.mtp_take_primed(cache, block[:, 0])
    assert offset == 12
    mx.eval(model.dspark_forward(last, block[:, :1], draft_cache, draft_length=2))
    logits, taps = model(
        block,
        cache=cache,
        return_hidden=True,
        n_confirmed=1,
        position_ids=mx.broadcast_to(mx.arange(10, 13), (3, 1, 3)),
    )
    assert taps.shape == (1, 3, 3 * model.args.hidden_size)
    assert mx.array_equal(logits, mx.concatenate(serial, axis=1))
    assert model.mtp_partial_rollback(cache, 1, 2)
    assert cache[-1].offset == 15
    mx.eval(model.dspark_forward(taps[:, :2], block[:, 2:], draft_cache, draft_length=2))
    assert [c.offset for c in draft_cache] == [15, 15, 15]
    resumed, _ = model(
        block[:, 2:], cache=cache, position_ids=mx.full((3, 1, 1), 12), return_hidden=True
    )
    assert mx.array_equal(resumed, serial[-1])


def test_ling33_oqe_captures_the_untied_head_without_mtp(tmp_path, monkeypatch):
    config = _ling33_config()
    mx.random.seed(827)
    model = Model(ModelArgs.from_dict(config))
    attn = model.layers[-1].attention
    attn.w_kc = mx.random.normal(attn.w_kc.shape) * 0.1
    attn.w_vc = mx.random.normal(attn.w_vc.shape) * 0.1
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    weights = _checkpoint_weights(model, config["text_config"])
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    tokens = mx.array(np.random.default_rng(29).integers(0, 100, (4, 16)))
    model.eval()
    head_input = np.array(model.model(tokens))
    expected = np.square(head_input, dtype=np.float32).sum(axis=(0, 1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)

    resident, _ = oq._collect_imatrix_from_model(
        model, object(), config, calib_dataset=oq._OQE_CALIB_DATASET,
        num_samples=4, seq_length=16,
    )
    streamed, _ = oq._collect_imatrix_streaming(
        source, object(), config, num_samples=4, seq_length=16, calib_data=tokens
    )
    for entries in (resident, streamed):
        head = entries["lm_head"]
        assert head.counts.tolist() == [64]
        np.testing.assert_allclose(head.in_sum2, expected, rtol=1e-5)
        assert not any(name.startswith("mtp.") for name in entries)


def test_ling33_config_uses_checkpoint_attention_layout():
    model = Model(ModelArgs.from_dict(_ling33_config()))
    assert [layer.is_global for layer in model.layers] == [False, False, False, True]
    attention = model.layers[-1].attention
    assert attention.w_kc.shape == (2, 4, 8)
    assert attention.w_vc.shape == (2, 8, 4)
    assert attention.indexer.wk_gate_ape.shape == (4, 16)
    assert model.make_mtp_cache() == []


def test_ling33_sparse_attention_keeps_unfinished_group_across_decode():
    mx.random.seed(73)
    model = Model(ModelArgs.from_dict(_ling33_config()))
    attention = model.layers[-1].attention
    attention.w_kc = mx.random.normal(attention.w_kc.shape) * 0.1
    attention.w_vc = mx.random.normal(attention.w_vc.shape) * 0.1
    x = mx.random.normal((1, 15, 64))
    positions = mx.broadcast_to(mx.arange(15)[None, None], (3, 1, 15))
    full = attention(
        x, create_attention_mask(x, return_array=True), rotary=model.rotary(positions)
    )
    cache = model.make_cache()[-1]
    prefix = attention(
        x[:, :11], create_attention_mask(x[:, :11], return_array=True), cache
    )
    decoded = [attention(x[:, i : i + 1], cache=cache) for i in range(11, 15)]
    assert mx.allclose(mx.concatenate([prefix, *decoded], axis=1), full, atol=1e-5)
    assert cache.offset == 15


@pytest.mark.skipif(not is_nax_available(), reason="requires NAX")
def test_ling33_csa_prefill_rejects_uint32_key_offset_wrap():
    q = mx.zeros((1, 64, 2, 576), dtype=mx.bfloat16)
    row = mx.zeros((1, 1, 1, 576), dtype=q.dtype)
    safe = mx.broadcast_to(row, (1, 1, 7_456_540, 576))
    overflow = mx.broadcast_to(row, (1, 1, 7_456_541, 576))
    assert bailing_hybrid.supports_csa_prefill(q, safe, 64, 2051)
    assert not bailing_hybrid.supports_csa_prefill(q, overflow, 64, 2051)


@pytest.mark.skipif(not is_nax_available(), reason="requires NAX")
@pytest.mark.parametrize("tf32", [0, 1])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ling33_indexed_prefill_matches_masked_attention(dtype, tf32):
    mx.random.seed(76)
    q = mx.random.normal((1, 64, 4, 576)).astype(dtype)
    k = mx.random.normal((1, 1, 4096, 576)).astype(dtype)
    ids = (mx.arange(4 * 2051).reshape(1, 4, 2051) * 13) % 4096
    pos = mx.arange(2051)
    keep = mx.stack([pos < 0, pos == 2050, pos % 3 != 1, pos < 2049])[None]
    scale = 192**-0.5
    assert bailing_hybrid.supports_csa_prefill(q, k, 64, 2051)
    assert not bailing_hybrid.supports_csa_prefill(q, k, 64, 4097)
    assert not bailing_hybrid.supports_csa_prefill(q[:, :, :1], k, 64, 2051)
    with mx.config.scoped_update(MLX_ENABLE_TF32=tf32):
        actual = bailing_hybrid.csa_prefill(q, k, ids, keep, scale)
        selected = mx.take_along_axis(k, ids[..., None], axis=2)
        keys = selected.astype(mx.float32).swapaxes(-1, -2)
        logits = q.swapaxes(1, 2).astype(mx.float32) @ keys
        mask = keep[:, :, None, :]
        probs = mx.softmax(mx.where(mask, logits * scale, -1e30), axis=-1)
        expected = mx.where(mask, probs, 0).astype(dtype) @ selected[..., :512]
        assert actual.shape == expected.shape and actual.dtype == dtype
        assert mx.all(actual[:, 0] == 0)
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.skipif(not is_nax_available(), reason="requires NAX")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ling33_indexed_prefill_rounds_after_normalizing_across_tiles(dtype):
    q = mx.zeros((1, 64, 2, 576), dtype=dtype)
    k = mx.zeros((1, 1, 35, 576), dtype=dtype)
    k[:, :, 0, 0] = 3
    k[:, :, 16, 0] = 1
    k[:, :, 34, 0] = 1
    # The large products must cancel before the final unit enters the dot.
    q[:, :, 1, 8] = 8192
    q[:, :, 1, 288] = 8192
    q[:, :, 1, 575] = 1
    k[:, :, 34, 8] = 4096
    k[:, :, 34, 288] = -4096
    k[:, :, 34, 575] = 1
    ids = mx.broadcast_to(mx.arange(35), (1, 2, 35))
    keep = (ids == 0) | (ids == 16) | (ids == 34)
    actual = bailing_hybrid.csa_prefill(q, k, ids, keep, 1.0)
    logits = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    probs = mx.softmax(logits, axis=-1).astype(dtype)
    expected = probs @ mx.array([[3], [1], [1]], dtype=dtype)
    assert mx.all(actual[0, :, :, 0] == expected)


@pytest.mark.parametrize("prefix", [10, 15])
def test_ling33_verify_uses_one_pool_and_each_rows_original_prefix(monkeypatch, prefix):
    mx.random.seed(117)
    model = Model(ModelArgs.from_dict(_ling33_config()))
    layer = model.layers[-1]
    attn = layer.attention
    attn.w_kc = mx.random.normal(attn.w_kc.shape) * 0.1
    attn.w_vc = mx.random.normal(attn.w_vc.shape) * 0.1
    model.set_dtype(mx.bfloat16)
    model.eval()
    end = prefix + 6
    x = mx.random.normal((1, end, 64)).astype(mx.bfloat16)
    grouped, serial = (model.make_cache()[-1] for _ in range(2))
    for cache in (serial, grouped):
        mask = create_attention_mask(x[:, :prefix], return_array=True)
        mx.eval(layer(x[:, :prefix], mask, cache))
    expected = mx.concatenate(
        [layer(row, cache=serial) for row in mx.split(x[:, prefix:], 6, axis=1)], axis=1
    )
    sizes = []
    pool = bailing_hybrid.CSAIndexer._pool

    def record(self, features, start):
        sizes.append(features.shape[2])
        return pool(self, features, start)

    monkeypatch.setattr(bailing_hybrid.CSAIndexer, "_pool", record)
    mask = create_attention_mask(x[:, prefix:], grouped, return_array=True)
    actual = layer(x[:, prefix:], mask, grouped, n_confirmed=1, verify=True)
    assert mx.array_equal(actual, expected)
    # Blocks crossing the dense/sparse boundary switch to per-row decode.
    assert sizes == ([12, 13, 14, 15, 16] if prefix == 10 else [end])
    assert grouped.offset == serial.offset == end
    assert mx.array_equal(grouped.keys[:, :, :end], serial.keys[:, :, :end])
    assert mx.array_equal(grouped.values[:, :, :end], serial.values[:, :, :end])


def test_ling33_indexer_excludes_low_scoring_group_but_not_partial_tail():
    model = Model(ModelArgs.from_dict(_ling33_config()))
    indexer = model.layers[-1].attention.indexer
    for projection in (indexer.wq_b, indexer.wk, indexer.weights_proj):
        projection.weight = mx.zeros_like(projection.weight)
    indexer.wq_b.weight[8, 0] = 1
    indexer.wk.weight[8, 0] = 1
    indexer.weights_proj.weight[0, 1] = -1
    x = mx.ones((1, 15, 64))
    x[:, 4:, 0] = -1
    query = mx.zeros((1, 2, 15, 16))
    key = mx.zeros((1, 1, 15, 16))
    key[:, :, :4, :8] = 100
    key[:, :, 12:, :8] = 1
    mask = create_attention_mask(x, return_array=True)
    mask[12, 6] = False
    mask[13, 13] = False
    out = indexer(x, mx.ones((1, 15, 16)), query, key, None, mask, 0, 1.0)
    assert mx.allclose(out[0, :, 12], mx.full((2, 8), 401 / 12))
    assert mx.allclose(out[0, :, 13], mx.full((2, 8), 1 / 9))
    assert mx.allclose(out[0, :, -1], mx.full((2, 8), 3 / 11))


def test_ling33_routing_keeps_negative_scores_in_the_selected_group():
    config = _ling33_config()
    config["text_config"].update(num_experts=4, n_group=2, num_experts_per_tok=2)
    model = Model(ModelArgs.from_dict(config))
    gate = model.layers[1].mlp.gate
    gate.gate_proj.weight = mx.zeros((4, 64), dtype=mx.bfloat16)
    gate.gate_proj.weight[1, 0] = 1
    gate.expert_bias = mx.array([-1.0, -1.0, -2.0, -2.0])
    ids, scores = gate(mx.ones((1, 1, 64), dtype=mx.bfloat16))
    assert sorted(ids[0, 0].tolist()) == [0, 1]
    assert scores.dtype == mx.float32
    expected = mx.sigmoid(mx.array([0.0, 1.0]))
    assert mx.allclose(mx.sort(scores[0, 0]), expected / expected.sum())
    assert not model.quant_predicate(
        "model.layers.1.mlp.gate.gate_proj", gate.gate_proj
    )


def test_ling33_image_positions_resume_text_after_the_temporal_plane():
    model = Model(ModelArgs.from_dict(_ling33_config()))
    ids, features, delta = _image_prompt(model, (7, 8))
    assert features.position_ids.tolist() == [
        [[0, 1, 2, 2, 2, 2, 2, 2, 3, 4, 5]],
        [[0, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5]],
        [[0, 1, 1, 2, 3, 1, 2, 3, 3, 4, 5]],
    ]
    assert delta == -5
    with pytest.raises(ValueError, match="placeholder"):
        model.get_input_embeddings(
            ids[:, 3:],
            mx.zeros((24, 96)),
            image_grid_thw=mx.array([[1, 4, 6]]),
            cached_image_features=mx.zeros((5, 64)),
        )


def test_ling33_interleaved_video_scatter_uses_one_grid_per_frame():
    config = _ling33_config()
    model = Model(ModelArgs.from_dict(config))
    video = config["video_token_id"]
    frame = [VISION_START, video, video, VISION_END]
    ids = mx.array([[5, *frame, 6, *frame]])
    pixels = mx.random.normal((16, 96), key=mx.random.key(1))
    grid = mx.array([[2, 2, 4]])
    features = model.get_input_embeddings(
        ids, pixel_values_videos=pixels, video_grid_thw=grid
    )
    rows = mx.array([2, 3, 7, 8])
    assert mx.allclose(
        features.inputs_embeds[0, rows], model.encode_image(pixels, grid)
    )
    assert features.position_ids[0, 0].tolist() == [0, 1, 2, 2, 3, 4, 5, 6, 6, 7]
    assert model._rope_deltas.item() == -2


def test_released_config_without_shared_expert_count_keeps_one_shared_expert():
    config = _config()
    del config["text_config"]["num_shared_experts"]
    model = Model(ModelArgs.from_dict(config))
    blocks = [m for _, m in model.named_modules() if hasattr(m, "shared_experts")]
    assert blocks
    assert model.args.num_shared_experts == 1
    assert all(m.shared_experts is not None for m in blocks)


def _reference_scores(positions, q, k, section, theta):
    dim = q.shape[-1]
    freqs = positions[..., None] / theta ** (np.arange(0, dim, 2) / dim)
    emb = np.concatenate([freqs, freqs], -1)
    blocks = [section[1] + section[2], section[0]] * 2
    columns, index = [], 0
    for i, size in enumerate(blocks):
        if i % 2 == 0:
            for j in range(size):
                columns.append(emb[1 if j % 2 == 0 else 2, ..., index])
                index += 1
        else:
            columns.extend(emb[0, ..., index + j] for j in range(size))
            index += size
    angles = np.stack(columns, -1)[:, None]

    def rotate(x):
        b, h, length, d = x.shape
        x = x.reshape(b, h, length, d // 2, 2).swapaxes(3, 4).reshape(x.shape)
        half = np.concatenate([-x[..., d // 2 :], x[..., : d // 2]], -1)
        return x * np.cos(angles) + half * np.sin(angles)

    return rotate(q) @ rotate(k).swapaxes(-1, -2)


@pytest.fixture
def mtp_active():
    set_mtp_active(True)
    yield
    set_mtp_active(False)


def _write_fp8_checkpoint(path, model, config):
    text = {**config["text_config"], "num_nextn_predict_layers": 1}
    weights = {}
    for key, value in _checkpoint_weights(model, text).items():
        if key.endswith("patch_embed.proj.weight"):
            value = value.transpose(0, 4, 1, 2, 3)
        weights[key.replace("linear_proj.layers.", "linear_proj.")] = value
    fp8 = "model.layers.0.attention.q_proj.weight"
    weights[fp8] = mx.to_fp8(weights[fp8].astype(mx.float32))
    weights[f"{fp8}_scale_inv"] = mx.ones((1, 1), dtype=mx.float32)
    path.mkdir()
    file = path / "model.safetensors"
    mx.save_safetensors(str(file), weights)
    raw = file.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    header[fp8]["dtype"] = "F8_E4M3"
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    file.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + size :])
    released = {
        **config,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (path / "config.json").write_text(json.dumps(released))


def test_text_prompt_matches_ling_text_model():
    config = _config()
    model = Model(ModelArgs.from_dict(config))
    text = bailing_hybrid.Model(
        bailing_hybrid.ModelArgs.from_dict(config["text_config"])
    )
    text.load_weights(
        [
            (key, value)
            for key, value in tree_flatten(model.parameters())
            if not key.startswith(("model.visual.", "linear_proj."))
        ],
        strict=True,
    )
    ids = mx.array([[3, 5, 7, 9, 11]])
    expected = text(ids)
    assert model.args.num_nextn_predict_layers == 1
    assert not model._omlx_dspark_decode_enabled

    features = model.get_input_embeddings(ids)
    positions = mx.broadcast_to(mx.arange(5)[None, None], (3, 1, 5))

    assert features.position_ids is None
    assert mx.allclose(
        model.language_model(ids, inputs_embeds=features.inputs_embeds), expected
    )
    assert mx.allclose(
        model.language_model(ids, position_ids=positions), expected, atol=1e-5
    )


def test_mrope_rotation_matches_reference_video_rope():
    config = _config()
    config["text_config"].update(
        qk_rope_head_dim=64, mrope_section=[8, 12, 12], rope_theta=6000000.0
    )
    model = Model(ModelArgs.from_dict(config))
    rng = np.random.default_rng(0)
    positions = rng.integers(0, 50, size=(3, 1, 7))
    q, k = rng.standard_normal((2, 1, 1, 7, 64)).astype(np.float32)

    cos, sin = model.rotary(mx.array(positions))
    q_rot, k_rot = (
        bailing_hybrid.rotate_interleaved(mx.array(x), cos, sin) for x in (q, k)
    )

    expected = _reference_scores(positions, q, k, (8, 12, 12), 6000000.0)
    assert np.allclose(
        np.array(q_rot @ k_rot.swapaxes(-1, -2)), expected, rtol=1e-4, atol=1e-4
    )


def test_image_prompt_scatters_features_at_ling_rope_positions():
    model = Model(ModelArgs.from_dict(_config()))
    ids = mx.array([[5, VISION_START, *[IMAGE] * 6, VISION_END, 7, 8]])
    grid = mx.array([[1, 4, 6]])
    pixels = mx.random.normal((24, 96), key=mx.random.key(0))

    features = model.get_input_embeddings(ids, pixels, image_grid_thw=grid)

    assert features.position_ids.tolist() == [
        [[0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7]],
        [[0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7]],
        [[0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7]],
    ]
    assert model.language_model._rope_deltas.tolist() == [[-3]]
    embeds = features.inputs_embeds[0]
    assert mx.allclose(embeds[2:8], model.encode_image(pixels, grid), atol=1e-6)
    text_rows = mx.array([0, 1, 8, 9, 10])
    assert mx.array_equal(
        embeds[text_rows], model.model.word_embeddings(ids[0, text_rows])
    )

    model.get_input_embeddings(mx.array([[5, 7]]))
    assert model.language_model._rope_deltas is None


def _load_released(tmp_path, monkeypatch):
    config = _config()
    path = tmp_path / "ling32"
    _write_fp8_checkpoint(path, Model(ModelArgs.from_dict(config)), config)
    monkeypatch.setattr(vlm, "load_processor", lambda *args, **kwargs: None)
    maybe_apply_pre_load_patches(str(path))
    return vlm.load(path)[0]


def test_released_config_decodes_at_registered_rope_delta(tmp_path, monkeypatch):
    model = _load_released(tmp_path, monkeypatch)
    adapter = VLMModelAdapter(model)
    prompt = mx.array([[3, 5, 7, 9], [4, 6, 8, 10]])
    step = mx.array([[11], [12]])
    caches = [model.make_cache(), model.make_cache()]
    for cache in caches:
        model.language_model(prompt, cache=cache)
    positions = mx.broadcast_to(mx.array([[1], [4]]), (3, 2, 1))
    expected = model.language_model(
        step,
        cache=caches[1],
        inputs_embeds=model.model.word_embeddings(step),
        position_ids=positions,
    )

    adapter.set_batch_rope_deltas(mx.array([-3, 0]))
    logits = adapter(step, cache=caches[0])

    assert adapter._uses_mrope
    assert mx.allclose(logits, expected, atol=1e-5)


def _image_prompt(model, tail):
    ids = mx.array([[5, VISION_START, *[IMAGE] * 6, VISION_END, *tail]])
    pixels = mx.random.normal((24, 96), key=mx.random.key(0))
    features = model.get_input_embeddings(
        ids, pixels, image_grid_thw=mx.array([[1, 4, 6]])
    )
    return ids, features, model.language_model._rope_deltas.item()


@pytest.mark.parametrize(
    "tail, primed_from, insert_last, scheduled",
    [
        ((7, 8), 0, False, False),
        ((7, 8, 9, 10, 11, 12, 13, 14, 15, 16), 0, False, False),
        ((7, 8), 4, False, False),
        ((7,), 0, True, False),
        ((), 0, False, False),
        ((7,), 0, True, True),
    ],
    ids=[
        "image",
        "image-then-text",
        "head-starts-inside-image",
        "last-token-inserted-after-image",
        "prompt-ends-on-the-image",
        "last-token-decoded-in-a-scheduled-batch",
    ],
)
def test_mtp_head_drafts_at_the_trunk_mrope_positions(
    mtp_active, tail, primed_from, insert_last, scheduled
):
    model = Model(ModelArgs.from_dict(_config()))
    lm = model.language_model
    ids, features, delta = _image_prompt(model, tail)
    length = ids.shape[1]
    prefilled = length - 1 if insert_last else length
    cache = model.make_cache()
    uid = 0 if scheduled else None
    if scheduled:
        prompt_priming.prepare_prefix_context(
            lm,
            request_id="image",
            prompt_tokens=ids[0].tolist(),
            cached_tokens=0,
            prefix_cache=None,
        )
    for start in range(0, prefilled, 4):
        end = min(start + 4, prefilled)
        chunk = dict(
            cache=cache,
            inputs_embeds=features.inputs_embeds[:, start:end],
            position_ids=features.position_ids[..., start:end],
        )
        if start < primed_from:
            with prompt_priming.suppress_capture():
                lm(ids[:, start:end], **chunk)
        else:
            lm(ids[:, start:end], **chunk)
    if scheduled:
        prompt_priming.bind_uid(lm, "image", uid)
    if insert_last:
        with prompt_priming.decode_scope(lm, [uid]):
            lm(
                ids[:, -1:],
                cache=cache,
                position_ids=mx.full((3, 1, 1), prefilled + delta),
            )
    main, following = 17, 19
    decode_positions = mx.full((3, 1, 1), length + delta)
    _, hidden = lm(
        mx.array([[main]]),
        cache=cache,
        position_ids=decode_positions,
        return_hidden=True,
    )
    host = VLMModelAdapter(model) if scheduled else lm
    head_cache, _ = prompt_priming.take_primed(host, cache, mx.array([main]), uid=uid)
    drafted = lm.mtp_forward(hidden, mx.array([[following]]), head_cache)

    tokens = mx.concatenate([ids, mx.array([[main]])], axis=1)
    embeds = mx.concatenate(
        [features.inputs_embeds, model.model.word_embeddings(mx.array([[main]]))],
        axis=1,
    )
    positions = mx.concatenate([features.position_ids, decode_positions], axis=-1)
    _, trunk = lm(
        tokens, inputs_embeds=embeds, rotary=model.rotary(positions), return_hidden=True
    )
    following_ids = mx.concatenate([tokens[:, 1:], mx.array([[following]])], axis=1)
    layer, rows = model.mtp[0], slice(primed_from, None)
    embeds = layer.enorm(model.model.word_embeddings(following_ids[:, rows]))
    x = layer.eh_proj(mx.concatenate([embeds, layer.hnorm(trunk[:, rows])], axis=-1))
    mask = create_attention_mask(x, None, return_array=True)
    rotary = model.rotary(positions[..., rows])
    out = bailing_hybrid.DecoderLayer.__call__(layer, x, mask, None, rotary=rotary)
    expected = model.lm_head(layer.final_layernorm(out[:, -1]))
    assert mx.allclose(drafted[0, -1], expected[0], atol=1e-5)


def test_fp8_checkpoint_loads_vision_tower_and_nextn_layer(tmp_path, mtp_active):
    config = _config()
    source = Model(ModelArgs.from_dict(config))
    path = tmp_path / "ling32"
    _write_fp8_checkpoint(path, source, config)

    maybe_apply_pre_load_patches(str(path))
    set_mtp_active(True)
    model, loaded_config = load_model(path, strict=True)

    assert loaded_config["quantization"] == {"group_size": 64, "bits": 8}
    assert isinstance(model.model.layers[0].attention.q_proj, nn.QuantizedLinear)
    assert lightning_mtp_supported(path)
    expected = dict(tree_flatten(source.parameters()))
    loaded = dict(tree_flatten(model.parameters()))
    for key in (
        "model.visual.patch_embed.proj.weight",
        "linear_proj.layers.2.weight",
        "mtp.0.eh_proj.weight",
    ):
        assert mx.array_equal(loaded[key], expected[key]), key


def test_oq_keeps_vision_tower_and_mtp_head(tmp_path, mtp_active):
    config = _config()
    source = tmp_path / "ling32"
    _write_fp8_checkpoint(source, Model(ModelArgs.from_dict(config)), config)
    output = tmp_path / "oQ4"

    quantize_oq_streaming(
        str(source),
        str(output),
        4,
        enhanced=False,
        preserve_mtp=True,
        sensitivity_map_override={i: i + 1.0 for i in range(4)},
    )
    maybe_apply_pre_load_patches(str(output))
    set_mtp_active(True)
    model, _ = load_model(output, strict=True)

    assert type(model.linear_proj.layers[0]) is nn.Linear
    assert isinstance(model.model.layers[1].attention.q_proj, nn.QuantizedLinear)
    assert type(model.mtp[0].eh_proj) is nn.Linear


def test_processor_ends_each_image_block_with_a_newline_and_escapes_markers(
    monkeypatch,
):
    seen = {}
    monkeypatch.setattr(
        Qwen3VLProcessor,
        "__call__",
        lambda self, images=None, text=None, **kwargs: seen.setdefault("text", text),
    )
    processor = object.__new__(Processor)
    processor.image_token = "<|image_pad|>"
    processor.vision_start_token = "<|vision_start|>"
    processor.vision_end_token = "<|vision_end|>"

    processor(
        images=[object()],
        text="<|vision_start|><|image_pad|><|vision_end|>A<|image_pad|>B"
        "<|placeholder|>",
    )

    block = "<|vision_start|><|image_pad|><|vision_end|>\n"
    assert seen["text"] == [f"{block}A<\\|image_pad|>B<\\|placeholder|>"]


def test_ling33_processor_wraps_video_for_timestamp_expansion(monkeypatch):
    monkeypatch.setattr(Qwen3VLProcessor, "__call__", lambda self, **kwargs: kwargs)
    processor = object.__new__(Processor)
    processor.image_token = "<|image_pad|>"
    processor.video_token = "<|video_pad|>"
    processor.vision_start_token = "<|vision_start|>"
    processor.vision_end_token = "<|vision_end|>"
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    clip = "<|video_start|><|video_pad|><|video_end|>"
    frame = "<|vision_start|><|video_pad|><|vision_end|>"
    videos = [object()]
    metadata = [object()]
    result = process_inputs(
        processor,
        prompts=[image + clip + "<|video_pad|>"],
        images=[object()],
        videos=videos,
        fps=[2.0],
        video_metadata=metadata,
    )
    assert result["videos"] == videos
    assert result["fps"] == [2.0]
    assert result["video_metadata"] == metadata
    assert result["text"] == [
        f"{image}\n<|video_start|>{frame}<|video_end|><\\|video_pad|>"
    ]
