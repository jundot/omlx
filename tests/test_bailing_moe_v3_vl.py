# SPDX-License-Identifier: Apache-2.0
"""Tests for Ling 3.2 Flash (bailing_moe_v3_vl) on the vendored Ling 3.x model."""

import json
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_model
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

from omlx.models.vlm import VLMModelAdapter
from omlx.oq import quantize_oq_streaming
from omlx.patches.bailing_moe_v3_vl import vlm
from omlx.patches.bailing_moe_v3_vl.model import Model, ModelArgs, bailing_hybrid
from omlx.patches.bailing_moe_v3_vl.vlm import Processor
from omlx.patches.mlx_lm_mtp import prompt_priming, set_mtp_active
from omlx.utils.model_loading import (
    lightning_mtp_supported,
    maybe_apply_pre_load_patches,
)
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


@pytest.mark.parametrize("shared", [None, 0])
def test_released_config_without_shared_expert_count_keeps_one_shared_expert(shared):
    # The released Ling 3.2 Flash config omits num_shared_experts; the reference
    # configuration class defaults it to 1. An explicit value still wins.
    config = _config()
    del config["text_config"]["num_shared_experts"]
    if shared is not None:
        config["text_config"]["num_shared_experts"] = shared
    model = Model(ModelArgs.from_dict(config))
    blocks = [m for _, m in model.named_modules() if hasattr(m, "shared_experts")]
    assert blocks
    expected = 1 if shared is None else 0
    assert model.args.num_shared_experts == expected
    assert all((m.shared_experts is not None) == bool(expected) for m in blocks)


def _reference_scores(positions, q, k, section, theta):
    """q . k^T with BailingMoeV3VLRotaryEmbedding's video_rope and its rotation."""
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
    """Save ``model`` as the released checkpoint: HF names, FP8 text weights."""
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
    # MLX cannot write F8_E4M3, so relabel the uint8 codes.
    raw = file.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    header[fp8]["dtype"] = "F8_E4M3"
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    file.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + size :])
    # The released config does not declare the nextn layer it ships.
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

    # T, H, W planes: the 2 x 3 merged image starts at 2 and advances by 3.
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
    # The first row follows an image: it decodes at position 4 - 3 = 1.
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


def test_served_text_prompt_rotates_like_the_ling_text_model(tmp_path, monkeypatch):
    model = _load_released(tmp_path, monkeypatch)
    adapter = VLMModelAdapter(model)
    prompt, step = mx.array([[3, 5, 7, 9]]), mx.array([[11]])
    cache = model.make_cache()
    expected = [model(prompt, cache=cache), model(step, cache=cache)]
    monkeypatch.setattr(
        bailing_hybrid,
        "rotate_interleaved",
        lambda *args: pytest.fail("text rows took the M-RoPE rotation"),
    )

    cache = model.make_cache()
    adapter.set_text_prefill_rope_delta(0.0)
    logits = [adapter(prompt, cache=cache)]
    adapter.set_step_rope_deltas(mx.array([0.0]), [0])
    logits.append(adapter(step, cache=cache))

    assert all(mx.array_equal(a, b) for a, b in zip(logits, expected))


def test_mtp_takes_the_prompt_primed_through_the_language_model(mtp_active):
    model = Model(ModelArgs.from_dict(_config()))
    lm = model.language_model
    cache = model.make_cache()
    ids = [3, 5, 7, 9, 11, 13]
    with prompt_priming.prefill_scope(lm, [0], [ids], cache):
        lm(mx.array([ids]), cache=cache)
    with prompt_priming.decode_scope(lm, [0]):
        lm(mx.array([[17]]), cache=cache, return_hidden=True)

    primed = prompt_priming.take_primed(lm, cache, mx.array([17]), uid=0)

    assert primed is not None
    assert primed[1] == len(ids)


def _image_prompt(model, tail):
    """Prompt ids with a 2 x 3 merged image, its embeddings and M-RoPE rows."""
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
    # 4-token chunks split the image rows 2..7 at row 4 and end one on row 7.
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
        # The prompt's last token goes through the decode path, without offsets.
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
    # BailingMoeV3MTPLayer.forward runs on the trunk's position embeddings.
    layer, rows = model.mtp[0], slice(primed_from, None)
    embeds = layer.enorm(model.model.word_embeddings(following_ids[:, rows]))
    x = layer.eh_proj(mx.concatenate([embeds, layer.hnorm(trunk[:, rows])], axis=-1))
    mask = create_attention_mask(x, None, return_array=True)
    rotary = model.rotary(positions[..., rows])
    out = bailing_hybrid.DecoderLayer.__call__(layer, x, mask, None, rotary=rotary)
    expected = model.lm_head(layer.final_layernorm(out[:, -1]))
    assert mx.allclose(drafted[0, -1], expected[0], atol=1e-5)


def test_text_prompt_mtp_head_drafts_with_ling_rope(mtp_active, monkeypatch):
    model = Model(ModelArgs.from_dict(_config()))
    lm = model.language_model
    prompt = [3, 5, 7, 9, 11, 13, 15]
    # The VLM adapter decodes text at the cache offset plus a zero delta.
    positions = mx.broadcast_to(mx.arange(len(prompt) + 1)[None, None], (3, 1, 8))

    def draft():
        cache = model.make_cache()
        for start in range(0, len(prompt), 4):
            end = min(start + 4, len(prompt))
            chunk = mx.array([prompt[start:end]])
            lm(chunk, cache=cache, position_ids=positions[..., start:end])
        _, hidden = lm(
            mx.array([[17]]),
            cache=cache,
            position_ids=positions[..., -1:],
            return_hidden=True,
        )
        head_cache, _ = prompt_priming.take_primed(lm, cache, mx.array([17]))
        return lm.mtp_forward(hidden, mx.array([[19]]), head_cache)

    drafted = draft()
    monkeypatch.setattr(Model, "mtp_forward", bailing_hybrid.Model.mtp_forward)
    assert mx.array_equal(drafted, draft())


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

    # As the reference processor: markers outside an image block stay text.
    block = "<|vision_start|><|image_pad|><|vision_end|>\n"
    assert seen["text"] == [f"{block}A<\\|image_pad|>B<\\|placeholder|>"]
