"""Small-weight regression checks against recorded official outputs.

Expected values come from the independent PyTorch reference with CPU kernel
substitutions. See fixtures/deepseek_v41_expected.md for provenance and limits.
"""

import json
import sys
import zlib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.server import ToolCallFormatter
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omlx import oq
from omlx.api.utils import extract_text_content, uses_native_reasoning_content
from omlx.cache.deepseek_v41_delta import compact_state
from omlx.patches.deepseek_v41 import encoding
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.encoding import IMAGE_PLACEHOLDER, encode_messages
from omlx.patches.deepseek_v41.language import LanguageModel
from omlx.patches.deepseek_v41.model import Model
from omlx.patches.deepseek_v41.processing import Processor
from omlx.scheduler import _eval_generation_batch_cache


def control_tokenizer():
    backend = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    controls = [
        encoding.bos_token,
        encoding.eos_token,
        encoding.SYSTEM_SP_TOKEN,
        encoding.USER_SP_TOKEN,
        encoding.ASSISTANT_SP_TOKEN,
        encoding.thinking_start_token,
        encoding.thinking_end_token,
        encoding.dsml_token,
    ]
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        additional_special_tokens=controls,
    )


def tiny(**kwargs):
    values = dict(
        vocab_size=64,
        dim=32,
        moe_inter_dim=32,
        n_layers=5,
        n_heads=2,
        q_lora_rank=32,
        head_dim=32,
        rope_head_dim=8,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=3,
        n_routed_experts=4,
        n_activated_experts=2,
        window_size=4,
        dtype="bf16",
        expert_dtype=None,
        n_mtp_layers=0,
        max_seq_len=64,
        max_batch_size=2,
        hc_sinkhorn_iters=3,
        candidate_source_layer=3,
        candidate_block_size=2,
        candidate_topk_blocks=2,
        index_source_layers=(1, 3, 4),
    )
    values.update(kwargs)
    return ModelConfig(**values)


def decode_e4m3(raw):
    """Decode the E4M3FN bit fields independently of MLX."""
    raw = np.asarray(raw, dtype=np.uint8)
    exponent = ((raw >> 3) & 15).astype(np.int32)
    fraction = (raw & 7).astype(np.float32)
    magnitude = np.where(
        exponent == 0, fraction * 2.0**-9,
        np.ldexp(1.0 + fraction / 8, exponent - 7),
    )
    magnitude = np.where((raw & 127) == 127, np.nan, magnitude)
    return np.copysign(magnitude, np.where(raw & 128, -1, 1)).astype(np.float32)


def reference_activation(raw, bits=8, group=32, e4m3=False):
    """Nearest representable value, with even-code tie breaking."""
    def nearest(values, levels):
        order = np.concatenate([np.arange(0, len(levels), 2), np.arange(1, len(levels), 2)])
        index = np.abs(np.abs(values)[..., None] - levels[order]).argmin(-1)
        return np.copysign(levels[order[index]], values)

    fp8 = decode_e4m3(np.arange(127, dtype=np.uint8))
    levels = fp8 if bits == 8 else np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    rows = raw.reshape(*raw.shape[:-1], -1, group)
    scale = np.maximum(np.abs(rows).max(-1, keepdims=True) / levels[-1],
                       2.0**-9 if e4m3 else 2.0**-126)
    scale = nearest(scale, fp8) if e4m3 else np.exp2(np.ceil(np.log2(scale)))
    return (nearest(rows / scale, levels) * scale).reshape(raw.shape)


@pytest.fixture
def expected():
    with np.load(Path(__file__).parent / "fixtures/deepseek_v41_expected.npz") as data:
        return dict(data)


def load_reference_weights(model, seed=341, scale=0.08, vision=False):
    from mlx.utils import tree_flatten

    def values(name, shape):
        rng = np.random.default_rng(seed + zlib.crc32(name.encode()))
        data = rng.normal(0, scale, shape).astype(np.float32)
        if (
            ("norm" in name and name.endswith("weight"))
            if vision
            else "norm.weight" in name
        ):
            data += 1
        if "weights_proj.weight" in name:
            data = np.abs(data)
        return data

    weights = []
    for name, parameter in tree_flatten(model.parameters()):
        original = name.replace(".ffn.", ".mlp.") if vision else name
        if ".experts." in original and parameter.ndim == 3:
            prefix, suffix = original.split(".experts.")
            data = np.stack(
                [
                    values(f"{prefix}.experts.{expert}.{suffix}", parameter.shape[1:])
                    for expert in range(parameter.shape[0])
                ]
            )
        else:
            data = values(original, parameter.shape)
        weights.append((name, mx.array(data)))
    model.load_weights(weights, strict=True)


@pytest.mark.parametrize("length", [1, 3, 17])
def test_official_prefill_decode(expected, length):
    model = LanguageModel(tiny())
    load_reference_weights(model)
    # Seed 16 keeps every act_quant(o) input at least 500 ulps from an FP8 rounding
    # boundary (see fixtures/record_deepseek_v41_expected.py).
    ids = np.random.default_rng(16).integers(3, 60, (1, length + 3), dtype=np.int32)
    cache = model.make_cache()
    actual = np.asarray(model(mx.array(ids[:, :length]), cache=cache))[:, -1]
    np.testing.assert_allclose(
        actual, expected[f"prefill{length}_0"], atol=2e-5, rtol=2e-4
    )
    for index, position in enumerate(range(length, length + 3), 1):
        actual = np.asarray(
            model(mx.array(ids[:, position : position + 1]), cache=cache)
        )[:, -1]
        np.testing.assert_allclose(
            actual, expected[f"prefill{length}_{index}"], atol=3e-5, rtol=3e-4
        )


@pytest.mark.parametrize("mode", [None, "mxfp8", "affine"])
def test_grouped_wo_a_lora_matches_merged_weights(mode):
    from omlx.lora_adapters import LoRALinear
    from omlx.patches.deepseek_v41.language import Attention

    c = tiny(n_heads=4, o_lora_rank=32)
    attn = Attention(c, 0)
    load_reference_weights(attn)
    dense = base = attn.wo_a
    weight = base.weight
    if mode is not None:
        bits = 8 if mode == "mxfp8" else 4
        base = dense.to_quantized(group_size=32, bits=bits, mode=mode)
        weight = mx.dequantize(
            base.weight,
            base.scales,
            base.get("biases"),
            group_size=32,
            bits=bits,
            mode=mode,
            dtype=mx.float32,
        )

    rng = np.random.default_rng(2017)
    out_dims, in_dims = weight.shape
    a = mx.array(rng.normal(0, 0.2, (3, in_dims)).astype(np.float32))
    b = mx.array(rng.normal(0, 0.2, (3, out_dims)).astype(np.float32))
    x = mx.array(rng.normal(0, 1, (1, 3, c.dim)).astype(np.float32))

    attn.wo_a = LoRALinear(base, a, b)
    actual = attn(x, DeepseekV41Cache(), {}, 0)

    dense.weight = weight + (a.T @ b).T
    attn.wo_a = dense
    expected = attn(x, DeepseekV41Cache(), {}, 0)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_in_place_cache_growth_matches_concatenation(monkeypatch):
    from omlx.patches.deepseek_v41 import growth

    model = LanguageModel(tiny())
    load_reference_weights(model)
    ids = mx.array(np.random.default_rng(17).integers(3, 60, (1, 19), dtype=np.int32))

    def run():
        cache = model.make_cache()
        logits = [model(ids[:, :9], cache=cache)]
        for position in range(9, 19):
            if position == 14:
                # Extracting a single row keeps its storage.
                cache = [layer.extract(0) for layer in cache]
            logits.append(model(ids[:, position : position + 1], cache=cache))
        return logits, cache

    actual_logits, actual_cache = run()
    assert any(
        layer._ds41_buffers[2]["idle"] is not None
        for layer in actual_cache
        if getattr(layer, "_ds41_buffers", None) and 2 in layer._ds41_buffers
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            growth,
            "append",
            lambda cache, slot, previous, values, start: mx.concatenate(
                [previous[:, :start], values], 1
            ),
        )
        expected_logits, expected_cache = run()
    for actual, expected in zip(actual_logits, expected_logits):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(actual_cache, expected_cache):
        for a, b in zip(actual.cache, expected.cache):
            assert (a is None) == (b is None)
            if a is not None:
                np.testing.assert_array_equal(a, b)


def test_chunk_boundaries_and_late_join():
    mx.random.seed(32)
    model = LanguageModel(tiny())
    a, b = mx.array([[4, 5, 6, 7, 8, 9, 10]]), mx.array([[12, 13, 14]])
    ca, cb = model.make_cache(), model.make_cache()
    expected = model(a)
    actual = mx.concatenate(
        [
            model(a[:, :3], cache=ca),
            model(a[:, 3:5], cache=ca),
            model(a[:, 5:], cache=ca),
        ],
        1,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    model(b, cache=cb)
    merged = [DeepseekV41Cache.merge([x, y]) for x, y in zip(ca, cb)]
    next_ids = mx.array([[15], [16]])
    result = model(next_ids, cache=merged)
    solo_a = model(mx.concatenate([a, next_ids[:1]], 1))[:, -1:]
    solo_b = model(mx.concatenate([b, next_ids[1:]], 1))[:, -1:]
    np.testing.assert_allclose(result, mx.concatenate([solo_a, solo_b], 0), atol=1e-5)
    for c in merged:
        c.filter(mx.array([1]))
    result = model(mx.array([[17]]), cache=merged)
    np.testing.assert_allclose(
        result, model(mx.array([[12, 13, 14, 16, 17]]))[:, -1:], atol=1e-5
    )


def test_bos_sink_guard_keeps_first_tokens_out_of_batched_decode(monkeypatch):
    monkeypatch.setattr(
        "omlx.patches.deepseek_v41.decode_fused.supported", lambda layer, c: True
    )
    model = LanguageModel(tiny(bos_sink_guard=True))
    filled = DeepseekV41Cache(0)
    filled.cache[0] = mx.array([5], mx.int32)

    def batch_ok(*rows):
        cache = [DeepseekV41Cache.merge(list(rows)) for _ in model.layers]
        return model._batched_decode_ok((len(rows), 1), cache, None, None, False, {})

    assert batch_ok(filled, filled)
    assert not batch_ok(filled, DeepseekV41Cache(0))


def test_extract_trims_batch_padding_to_row_offset():
    model = LanguageModel(tiny(window_size=8))
    a = mx.array([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
    b = mx.array([[12, 13, 14, 15]])
    ca, cb = model.make_cache(), model.make_cache()
    model(a, cache=ca)
    model(b, cache=cb)
    merged = [DeepseekV41Cache.merge([x, y]) for x, y in zip(ca, cb)]
    next_ids = mx.array([[16], [17]])
    model(next_ids, cache=merged)
    for row, offset in ((0, 12), (1, 5)):
        for layer in merged:
            ratio = layer.compress_ratio
            extracted = layer.extract(row)
            assert int(extracted.offset.item()) == offset
            assert extracted[1].shape[1] == min(offset, 8)
            assert (
                extracted[2].shape[1]
                == extracted[3].shape[1]
                == (offset // ratio if ratio else 0)
            )
            assert (
                extracted[4].shape[1]
                == extracted[5].shape[1]
                == (offset % ratio if ratio > 1 else 0)
            )
            if ratio:
                compact_state(tuple(extracted.cache), extracted.meta_state, 0, offset)
        solo = model.make_cache()
        prompt = mx.concatenate([a if row == 0 else b, next_ids[row : row + 1]], 1)
        model(prompt, cache=solo)
        rows = [layer.extract(row) for layer in merged]
        np.testing.assert_allclose(
            model(mx.array([[18]]), cache=rows),
            model(mx.array([[18]]), cache=solo),
            atol=1e-5,
        )


def test_periodic_cache_eval_does_not_concatenate_batch_rows():
    model = LanguageModel(tiny(window_size=8))
    ca, cb = model.make_cache(), model.make_cache()
    model(mx.array([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]), cache=ca)
    model(mx.array([[12, 13, 14, 15]]), cache=cb)
    merged = [DeepseekV41Cache.merge([x, y]) for x, y in zip(ca, cb)]
    model(mx.array([[16], [17]]), cache=merged)
    row_arrays = sum(
        value is not None
        for layer in merged
        for row in layer._rows
        for value in row.cache
    )
    padding_arrays = sum(
        value is not None
        for layer in merged
        for value in (layer.left_padding, layer.lengths)
    )
    generator = SimpleNamespace(
        _generation_batch=SimpleNamespace(prompt_cache=merged)
    )

    assert _eval_generation_batch_cache(generator) == row_arrays + padding_arrays
    assert [layer._dense for layer in merged] == [None] * len(merged)


def test_echoed_reasoning_renders_one_think_block():
    tools = [
        {
            "type": "function",
            "function": {"name": "write_file", "parameters": {"type": "object"}},
        }
    ]
    messages = [
        SimpleNamespace(role="user", content="Fix the bug."),
        SimpleNamespace(
            role="assistant", content="", reasoning_content="Let me write."
        ),
        SimpleNamespace(role="user", content="Continue."),
    ]
    native = uses_native_reasoning_content(config_model_type="deepseek_v41")
    processor = Processor(control_tokenizer(), SimpleNamespace(image_token_id=129264))
    prompt = processor.apply_chat_template(
        extract_text_content(messages, native_reasoning_content=native), tools=tools
    )
    turn = prompt[prompt.index("<｜Assistant｜>") : prompt.index("<｜User｜>Continue.")]
    assert turn.startswith("<｜Assistant｜><think>Let me write.</think>")
    assert turn.count("<think>") == 1


def test_literal_control_text_is_ordinary_text():
    tokenizer = control_tokenizer()
    processor = Processor(tokenizer, SimpleNamespace(image_token_id=129264))
    token_ids = processor.apply_chat_template(
        [{"role": "user", "content": "Quote </think> and ｜DSML｜ here."}],
        tokenize=True,
        enable_thinking=False,
    )
    think_end, dsml = tokenizer.convert_tokens_to_ids(["</think>", "｜DSML｜"])
    assert token_ids.count(think_end) == 1 and token_ids[-1] == think_end
    assert dsml not in token_ids


@pytest.mark.parametrize("content", ["Marker: <｜Assistant｜></think>", ""])
def test_partial_assistant_keeps_its_header(content):
    processor = Processor(control_tokenizer(), SimpleNamespace(image_token_id=129264))
    prompt = processor.apply_chat_template(
        [
            {"role": "user", "content": "Show the marker."},
            {"role": "assistant", "content": content},
        ],
        add_generation_prompt=False,
        enable_thinking=False,
        continue_final_message=True,
    )
    assert prompt.endswith("Show the marker.<｜Assistant｜></think>" + content)


def test_partial_assistant_continues_without_eos():
    processor = Processor(control_tokenizer(), SimpleNamespace(image_token_id=129264))
    prompt = processor.apply_chat_template(
        [
            {"role": "user", "content": "Is it urgent?"},
            {"role": "assistant", "content": "Answer:"},
        ],
        add_generation_prompt=False,
        enable_thinking=False,
        continue_final_message=True,
    )
    assert prompt.endswith("<｜User｜>Is it urgent?<｜Assistant｜></think>Answer:")


def test_literal_image_placeholder_in_text_is_replaced():
    literal = f"log {IMAGE_PLACEHOLDER}"
    messages = [
        {"role": "user", "content": literal},
        {"role": "assistant", "content": "ok", "reasoning_content": literal},
        {"role": "tool", "content": [{"type": "text", "text": literal}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": literal},
                {"type": "image_url", "image_url": {"url": "data:x"}},
            ],
        },
    ]
    prompt, media = encode_messages(
        messages, thinking_mode="chat", return_multi_modal_data=True
    )
    # Only the real image block may render the placeholder token.
    assert prompt.count(IMAGE_PLACEHOLDER) == len(media["images"]) == 1
    assert prompt.count("log [image]") == 3


def test_left_padding():
    model = LanguageModel(tiny())
    cache = model.make_cache()
    for c in cache:
        c.left_padding = mx.array([0, 3])
    x = mx.array([[3, 4, 5, 6, 7], [0, 0, 0, 8, 9]])
    actual = model(x, cache=cache)
    np.testing.assert_allclose(actual[1:2, -1:], model(x[1:2, -2:])[:, -1:], atol=1e-5)
    assert cache[0].offset.tolist() == [5, 2]


def test_engram_hash_history_and_image_boundary(expected):
    from omlx.patches.deepseek_v41.engram import NgramHash

    c = tiny(
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    hasher = NgramHash(c, np.arange(64))
    ids = np.array([[3, 4, 5, 6, 7, 8, 9]])
    image = np.array([[False, False, True, True, False, False, False]])
    first, history = hasher(ids[:, :3], image_mask=image[:, :3])
    second, history = hasher(ids[:, 3:], history, image[:, 3:])
    np.testing.assert_array_equal(
        np.concatenate([first, second], 1), expected["hash_0"]
    )
    np.testing.assert_array_equal(history, [[7, 8, 9]])
    with pytest.raises(ValueError, match="vocabulary"):
        NgramHash(c, np.arange(63))


def test_vision_and_aligner_reference(expected):
    from omlx.patches.deepseek_v41.vision import Aligner, ViT

    c = tiny(
        vision_n_layers=2,
        vision_dim=32,
        vision_n_heads=4,
        vision_inter_dim=32,
        vision_patch_size=2,
    )
    rng = np.random.default_rng(7)
    for index, cls in enumerate([ViT, Aligner]):
        model = cls(c)
        load_reference_weights(model, seed=7, scale=0.1, vision=True)
        x = rng.normal(0, 1, (20, 3, 2, 2) if cls is ViT else (20, 32)).astype(
            np.float32
        )
        np.testing.assert_allclose(
            model(mx.array(x), 4, 5), expected[f"vision_{index}"], atol=2e-6, rtol=1e-4
        )


@pytest.mark.parametrize(
    "shape", [(120, 50), (30, 190), (1, 2000), (2000, 1), (12, 12)]
)
def test_image_processor_matches_reference(expected, shape):
    from PIL import Image

    from omlx.patches.deepseek_v41.processing import image_patches

    c = tiny(
        vision_n_layers=1,
        vision_patch_size=2,
        vision_min_pixels=64,
        vision_max_n_token=32,
    )
    actual, ah, aw, types_ = image_patches(Image.new("RGB", shape, (19, 101, 220)), c)
    if shape in ((1, 2000), (2000, 1)):
        assert actual.shape[0] == ah * aw and len(types_) <= c.vision_max_n_token
        return
    key = f"image{shape[0]}x{shape[1]}"
    np.testing.assert_array_equal([ah, aw], expected[f"{key}_grid"])
    np.testing.assert_array_equal(actual.astype(mx.float32), expected[f"{key}_patch"])
    np.testing.assert_array_equal(types_, expected[f"{key}_types"])


def test_fp8_and_fp4_roundtrip():
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    rng = np.random.default_rng(8)
    raw = np.concatenate([rng.normal(0, 4, (4, 32)), np.zeros((1, 32))]).astype(
        np.float32
    )
    np.testing.assert_array_equal(
        quantize_activation(mx.array(raw)),
        reference_activation(raw),
    )
    for group, e4m3 in [(32, False), (16, True)]:
        expected = reference_activation(raw, 4, group, e4m3)
        np.testing.assert_array_equal(
            quantize_activation(mx.array(raw), 4, group, e4m3),
            expected,
        )


def test_mmap_engram_selected_rows_and_close(tmp_path):
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding

    path = tmp_path / "table.safetensors"
    # Byte-compatible E4M3 data and E8M0 scales represented by source dtypes.
    values = mx.arange(8 * 32, dtype=mx.float32).reshape(8, 32) / 32
    mx.save_safetensors(str(path), {"weight": values.astype(mx.bfloat16)})
    table = DiskEngramEmbedding(path, "weight", None)
    actual = table(mx.array([[6, 1, 6]]))
    table.close()
    np.testing.assert_array_equal(
        actual.astype(mx.float32), values[mx.array([[6, 1, 6]])]
    )
    with pytest.raises(RuntimeError, match="closed"):
        table(mx.array([0]))


def test_cache_handler_restores_type_and_continuation():
    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.patches.deepseek_v41 import apply_patch

    apply_patch()
    model = LanguageModel(tiny())
    prompt = mx.array([[3, 4, 5, 6, 7]])
    live, cache = model.make_cache(), model.make_cache()
    model(prompt, cache=live)
    model(prompt, cache=cache)
    restored = []
    for item in cache:
        handler = CacheTypeRegistry.get_handler_by_class_name(type(item).__name__)
        state = handler.serialize_state(item)
        restored.append(handler.deserialize_state(state, item.meta_state))
    assert all(isinstance(c, DeepseekV41Cache) for c in restored)
    np.testing.assert_array_equal(
        model(mx.array([[9]]), cache=restored),
        model(mx.array([[9]]), cache=live),
    )


def test_sensitivity_backward_runs_through_the_v41_kernels(monkeypatch):
    model = Model(
        tiny(n_heads=64, head_dim=512, n_routed_experts=8, n_activated_experts=6)
    )
    load_reference_weights(model)
    model.set_dtype(mx.bfloat16)
    tokens = (mx.arange(64).reshape(2, 32) * 7 % 60 + 1).astype(mx.int32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    before = model.language_model(tokens[:1])
    config = {"model_type": "deepseek_v41", "n_routed_experts": 8}

    scores = oq._measure_sensitivity_from_model(
        model, object(), config, 2.5, hadamard=True
    )

    assert sorted(scores) == list(range(5))
    assert all(np.isfinite(v) and v > 0 for v in scores.values())
    assert any(v > 0 for v in config["_oq_routed_sensitivity_map"].values())
    assert mx.array_equal(model.language_model(tokens[:1]), before).item()


def write_checkpoint(tmp_path, vision=True, **config_overrides):
    import json
    import re

    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41.model import Model

    vision_defaults = dict(
        vision_n_layers=1 if vision else 0,
        vision_dim=32,
        vision_n_heads=4,
        vision_inter_dim=32,
        vision_patch_size=2,
        vision_min_pixels=64,
        vision_max_n_token=32,
        image_token_id=63,
    )
    vision_defaults.update(config_overrides)
    c = tiny(**vision_defaults)
    model = Model(c)
    source = tmp_path / "source"
    source.mkdir()
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        name = name.removeprefix("language_model.")
        match = re.match(r"((?:layers|mtp)\.\d+\.ffn\.experts)\.(w[123])\.weight", name)
        if match:
            for e in range(value.shape[0]):
                weights[f"{match[1]}.{e}.{match[2]}.weight"] = value[e]
        else:
            weights[
                name.replace(".ffn.", ".mlp.") if name.startswith("vision.") else name
            ] = value
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    config = {
        "model_type": "deepseek_v41",
        "text_config": asdict(c),
        "image_token_id": 63,
    }
    if vision:
        config["vision_config"] = {
            "num_hidden_layers": vision_defaults["vision_n_layers"],
            "hidden_size": vision_defaults["vision_dim"],
            "num_attention_heads": vision_defaults["vision_n_heads"],
            "intermediate_size": vision_defaults["vision_inter_dim"],
            "patch_size": vision_defaults["vision_patch_size"],
            "max_image_tokens": vision_defaults["vision_max_n_token"],
            "min_pixels": vision_defaults["vision_min_pixels"],
        }
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in weights}})
    )
    special = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<pad>",
        "hello",
        "world",
        "<unk>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<think>",
        "</think>",
    ]
    vocabulary = (
        special + [f"t{i}" for i in range(len(special), 63)] + ["<｜deepseek_image｜>"]
    )
    backend = Tokenizer(
        models.WordLevel(dict(zip(vocabulary, range(64))), unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=special[0],
        eos_token=special[1],
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=special[6:] + [vocabulary[-1]],
    )
    tokenizer.save_pretrained(source)
    return source, model


def write_affine_checkpoint(
    tmp_path,
    vision=False,
    bits=2,
    group_size=64,
    index_order="sorted",
    **config_overrides,
):
    """Write mixed dense/affine weights with mlx_lm quantization metadata."""
    import json

    source, model = write_checkpoint(
        tmp_path,
        vision=vision,
        dim=64,
        moe_inter_dim=64,
        vision_dim=64,
        vision_inter_dim=64,
        **config_overrides,
    )
    originals = dict(mx.load(str(source / "model.safetensors")))
    tensors, quantized = {}, {}
    for name, value in originals.items():
        base = name.removesuffix(".weight") if name.endswith(".weight") else ""
        # Keep the router dense and preserve linear biases beside packed weights.
        if (
            base
            and not base.endswith("ffn.gate")
            and value.ndim == 2
            and value.shape[-1] % group_size == 0
            and value.shape[-1] >= group_size
        ):
            weight, scales, biases = mx.quantize(
                value.astype(mx.bfloat16),
                group_size=group_size,
                bits=bits,
                mode="affine",
            )
            base = name.removesuffix(".weight")
            tensors[base + ".weight"] = weight
            tensors[base + ".scales"] = scales
            tensors[base + ".biases"] = biases
            quantized[base] = {"bits": bits, "group_size": group_size, "mode": "affine"}
        else:
            tensors[name] = value
            if name.endswith(".weight"):
                quantized[name.removesuffix(".weight")] = False
    # Materialize lazy reads before overwriting their source file.
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(source / "model.safetensors"), tensors)
    # Match mlx_lm's sorted index by default, with biases before weights.
    keys = sorted(tensors) if index_order == "sorted" else list(tensors)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in keys}})
    )
    config = json.loads((source / "config.json").read_text())
    config["quantization"] = config["quantization_config"] = {
        "bits": bits,
        "group_size": group_size,
        "mode": "affine",
        **quantized,
    }
    (source / "config.json").write_text(json.dumps(config))
    return source, model


def test_dspark_matches_official_single_pass_reference(expected):
    c = tiny(
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
        temperature=0,
    )
    model = LanguageModel(c)
    load_reference_weights(model)
    target, draft = model.make_cache(), model.make_dspark_cache()
    index = 0
    for start, ids in [(0, [3, 4, 5, 6, 7]), (5, [8]), (6, [9])]:
        logits, hidden = model(mx.array([ids]), cache=target, return_dspark_hidden=True)
        np.testing.assert_allclose(
            hidden, expected[f"dspark_{index}"], atol=2e-5, rtol=2e-4
        )
        np.testing.assert_allclose(
            logits[:, -1], expected[f"dspark_{index + 1}"], atol=2e-5, rtol=2e-4
        )
        index += 2
        actual = model.forward_spec(mx.array([[10]]), hidden, draft)
        if start == 0:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual[0], expected[f"dspark_{index}"])
            for component in [1, 2]:
                np.testing.assert_allclose(
                    actual[component],
                    expected[f"dspark_{index + component}"],
                    atol=3e-5,
                    rtol=3e-4,
                )
            index += 3
        assert all(item.offset == start + len(ids) for item in draft)


@pytest.mark.parametrize("preserve", [False, True])
def test_convert_preserves_complete_dspark(tmp_path, preserve):
    import json

    from mlx.utils import tree_flatten

    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load

    source, before = write_checkpoint(
        tmp_path,
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
    )
    target = tmp_path / "converted"
    convert(source, target, preserve_mtp=preserve)
    after, _ = load(target)
    direct, _ = load(source, preserve_mtp=preserve)
    try:
        expected = dict(tree_flatten(before.parameters()))
        for loaded in (after, direct):
            values = dict(tree_flatten(loaded.parameters()))
            assert any(".mtp." in name for name in values) == preserve
            for name, value in values.items():
                np.testing.assert_array_equal(value, expected[name])
            assert loaded.config.preserve_mtp == preserve
        config = json.loads((target / "config.json").read_text())
        assert config["omlx_deepseek_v41"]["preserve_mtp"] == preserve
    finally:
        after.close()
        direct.close()


def test_conversion_loading_and_image_path(tmp_path):
    from PIL import Image

    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load

    source, before = write_checkpoint(tmp_path)
    target = tmp_path / "converted"
    convert(source, target)
    model, processor = load(target)
    images = [Image.new("RGB", (6, 8), "red"), Image.new("RGB", (8, 6), "blue")]
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "url": "first"},
                    {"type": "text", "text": "world"},
                    {"type": "image", "url": "second"},
                ],
            }
        ],
        enable_thinking=False,
    )
    inputs = processor(text=[prompt], images=images)
    features = model.get_input_embeddings(**inputs)
    expected = before(**inputs)
    adapter = VLMModelAdapter(model)
    actual = adapter(
        inputs["input_ids"],
        inputs_embeds=features.inputs_embeds,
        cache=adapter.make_cache(),
    )
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    model.close()


def test_batch_generator_ragged_prefill_and_admission():
    from mlx_lm.generate import BatchGenerator

    model = LanguageModel(tiny())
    generator = BatchGenerator(
        model,
        max_tokens=3,
        prefill_batch_size=2,
        prefill_step_size=3,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    uids = generator.insert([[3, 4, 5, 6, 7], [8, 9]])
    result = {uid: [] for uid in uids}
    while len(result[uids[0]]) < 1:
        for response in generator.next()[1]:
            result[response.uid].append(response.token)
    late = generator.insert([[10, 11, 12]])[0]
    result[late] = []
    for _ in range(20):
        prefill, outputs = generator.next()
        if not outputs and not prefill:
            break
        for response in outputs:
            result[response.uid].append(response.token)
    for uid, prompt in zip([*uids, late], [[3, 4, 5, 6, 7], [8, 9], [10, 11, 12]]):
        expected, cache = [], model.make_cache()
        ids = prompt
        for _ in range(3):
            token = int(mx.argmax(model(mx.array([ids]), cache=cache)[0, -1]).item())
            expected.append(token)
            ids = [token]
        assert result[uid] == expected


def test_dsml_and_reasoning_encoding(tmp_path):
    from omlx.api.tool_calling import ToolCallStreamFilter, parse_tool_calls
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load

    source, _ = write_checkpoint(tmp_path, vision=False)
    convert(source, tmp_path / "mlx")
    model, processor = load(tmp_path / "mlx")
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": "hello"}], reasoning_effort=33
    )
    assert "Reasoning Effort: 33" in prompt and prompt.endswith("<think>")
    text = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="weather">\n<｜DSML｜ parameter name="city" string="true">Seoul</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    visible, calls = parse_tool_calls(text, processor.tokenizer)
    assert len(calls) == 1 and calls[0].function.name == "weather"
    assert "Seoul" in calls[0].function.arguments
    stream_filter = ToolCallStreamFilter(processor.tokenizer)
    output = "".join(stream_filter.feed(char) for char in text) + stream_filter.finish()
    assert "<｜DSML｜" not in output
    model.close()


def test_mxfp_repacking_has_exact_source_values():
    from omlx.patches.deepseek_v41.convert import repack_weight

    raw = np.arange(128, dtype=np.uint8).reshape(4, 32)
    scale = np.full((1, 1), 125, np.uint8)
    values, spec = repack_weight(raw, "F8_E4M3", scale, "F8_E8M0")
    actual = mx.dequantize(values["weight"], values["scales"], group_size=32, **spec)
    expected = decode_e4m3(raw) * 0.25
    # Code 127 is NaN and is outside a finite converted checkpoint.
    np.testing.assert_array_equal(
        np.asarray(actual.astype(mx.float32))[:3], expected[:3]
    )
    raw4 = np.arange(64, dtype=np.uint8).reshape(4, 16)
    values, spec = repack_weight(raw4, "I8", np.full((4, 1), 127, np.uint8), "F8_E8M0")
    actual = mx.dequantize(values["weight"], values["scales"], group_size=32, **spec)
    table = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    expected = np.stack([table[raw4 & 15], table[raw4 >> 4]], -1).reshape(4, 32)
    np.testing.assert_array_equal(actual.astype(mx.float32), expected)


def test_engram_gate_matches_official(expected):
    from omlx.patches.deepseek_v41.engram import Engram

    c = tiny(
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
    )
    model = Engram(c, 0)
    load_reference_weights(model, seed=41, scale=0.05)
    rng = np.random.default_rng(41)
    h = rng.normal(0, 1, (1, 3, 4, 32)).astype(np.float32)
    ids = rng.integers(0, 72, (1, 3, 6), dtype=np.int32)
    mask = np.array([[False, True, False]])
    actual = model(mx.array(h), ids, mx.array(mask))
    np.testing.assert_allclose(actual, expected["engram_0"], atol=2e-6, rtol=1e-5)
    np.testing.assert_array_equal(actual[:, 1], h[:, 1])


def test_engram_dedupes_prefill_rows_but_not_request_batches():
    """Rows of several requests (batched decode, shared verify blocks, up to DECODE_ROWS)
    stay one per request; a single request's prefill chunk dedupes repeated tuples."""
    from omlx.patches.deepseek_v41.storage import DECODE_ROWS, dedupe_tuple_ids

    rng = np.random.default_rng(5)
    batch = rng.integers(0, 97, (DECODE_ROWS, 1, 24))
    batch[1] = batch[0]
    assert dedupe_tuple_ids(batch)[1] is None
    chunk = rng.integers(0, 97, (1, 12, 24))
    chunk[0, 1] = chunk[0, 0]
    unique, inverse = dedupe_tuple_ids(chunk)
    assert unique.shape[0] == 11 and inverse is not None


def test_prefill_engram_dedupe_matches_undeduped(monkeypatch):
    from mlx.nn import Module

    from omlx.patches.deepseek_v41 import engram as engram_mod
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from omlx.patches.deepseek_v41.storage import dedupe_tuple_ids

    class RecordingWkv(Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.seen = []

        def __call__(self, x):
            self.seen.append(tuple(x.shape))
            return self.inner(x)

    c = tiny(
        dim=512,
        engram_layer_ids=(1,),
        engram_num_embeddings=(97,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=64,
    )
    model = engram_mod.Engram(c, 0)
    rng = np.random.default_rng(19)
    model.embed.weight = mx.array(
        rng.normal(0, 1, model.embed.weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    weight = mx.array(
        rng.normal(0, 0.02, model.wkv.weight.shape).astype(np.float32)
    ).astype(mx.bfloat16)
    packed, scales = mx.quantize(weight, group_size=32, bits=8, mode="mxfp8")[:2]
    model.wkv = RecordingWkv(QuantizedProjection(packed, scales, 8, "mxfp8"))
    ids = rng.integers(0, 97, (1, 32, 24), dtype=np.int32)
    ids[0, 8:16] = ids[0, :8]
    h = mx.array(rng.normal(0, 1, (1, 32, c.hc_mult, c.dim)).astype(np.float32))
    mask = np.zeros((1, 32), dtype=bool)
    mask[0, 1] = True

    with monkeypatch.context() as m:
        m.setattr(
            engram_mod,
            "dedupe_tuple_ids",
            lambda values, verify: (np.asarray(values, dtype=np.int64), None),
        )
        expected = model(h, ids, mx.array(mask))
    actual = model(h, ids, mx.array(mask))
    unique_ids, _ = dedupe_tuple_ids(ids)
    assert unique_ids.shape[0] < 32
    assert [shape[0] for shape in model.wkv.seen] == [1, unique_ids.shape[0]]
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), atol=2e-6, rtol=1e-5
    )
    np.testing.assert_array_equal(actual[:, 1], h[:, 1])


async def _run_vlm_engine(tmp_path):
    import asyncio

    from PIL import Image

    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.scheduler import SchedulerConfig

    source, _ = write_checkpoint(tmp_path)
    target = tmp_path / "mlx"
    # The engine passes source and converted checkpoints to the same load().
    # Conversion also runs the source weight reader.
    convert(source, target)
    engine = VLMBatchedEngine(
        str(target),
        enable_thinking=False,
        scheduler_config=SchedulerConfig(prefill_step_size=4),
    )
    try:
        await engine.start()
        text = await asyncio.wait_for(
            engine.generate("hello world", max_tokens=3, temperature=0), 30
        )
        # Random fixture weights can select EOS on the first step. EOS is
        # excluded from completion_tokens by the engine contract.
        assert text.finished, text
        assert text.finish_reason in ("stop", "length"), text
        assert 0 <= text.completion_tokens <= 3, text
        assert text.completion_tokens > 0 or text.finish_reason == "stop", text
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "url": "prepared"},
                    {"type": "text", "text": "world"},
                ],
            }
        ]
        inputs = engine._prepare_vision_inputs(
            messages, [Image.new("RGB", (6, 8), "red")]
        )
        ids, embeds, extras = inputs[:3]
        assert len(ids) == embeds.shape[1] and len(ids) > 3
        outputs = []
        async for chunk in engine.stream_generate(
            ids,
            max_tokens=3,
            temperature=0,
            vlm_inputs_embeds=embeds,
            vlm_extra_kwargs=extras,
        ):
            outputs.append(chunk)
        assert outputs and outputs[-1].finished
    finally:
        await engine.stop()


def raw_safetensors(path, tensors):
    import json
    import struct

    header, payload, offset = {}, [], 0
    for name, (value, dtype) in tensors.items():
        data = np.ascontiguousarray(value).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(value.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        payload.append(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(payload))


def test_mmap_fp8_rows_use_per_channel_scales(tmp_path):
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding

    raw = np.arange(5 * 64, dtype=np.uint8).reshape(5, 64) % 120
    scales = np.arange(10, dtype=np.uint8).reshape(5, 2) + 120
    path = tmp_path / "engram.safetensors"
    raw_safetensors(path, {"weight": (raw, "F8_E4M3"), "scale": (scales, "F8_E8M0")})
    table = DiskEngramEmbedding(path, "weight", "scale")
    actual = table(mx.array([[4, 0, 2, 4]]))
    table.close()
    selected = decode_e4m3(raw[[4, 0, 2, 4]])
    scale = np.exp2(scales[[4, 0, 2, 4]].astype(np.float32) - 127)
    # E4M3 values scaled by these powers of two are exactly representable in BF16.
    expected = (selected.reshape(4, 2, 32) * scale[..., None]).reshape(1, 4, 64)
    np.testing.assert_array_equal(actual.astype(mx.float32), expected)


def test_quantized_conversion_and_loaded_projection(tmp_path):
    import json

    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    source, _ = write_checkpoint(tmp_path, vision=False)
    name = "layers.0.attn.wq_a"
    fp8 = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32) % 120
    scale = np.full((1, 1), 124, np.uint8)
    path = source / "quant.safetensors"
    raw_safetensors(
        path, {name + ".weight": (fp8, "F8_E4M3"), name + ".scale": (scale, "F8_E8M0")}
    )
    data = mx.load(str(source / "model.safetensors"))
    data.pop(name + ".weight")
    mx.eval(data)
    mx.save_safetensors(str(source / "model.safetensors"), data)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    index["weight_map"].update(
        {name + ".weight": "quant.safetensors", name + ".scale": "quant.safetensors"}
    )
    (source / "model.safetensors.index.json").write_text(json.dumps(index))
    convert(source, tmp_path / "converted")
    model, _ = load(tmp_path / "converted")
    projection = model.language_model.layers[0].attn.wq_a
    assert isinstance(projection, QuantizedProjection)
    assert (projection.input_dims, projection.output_dims) == (32, 32)
    values = np.random.default_rng(14).normal(0, 0.1, (2, 32)).astype(np.float32)
    x = reference_activation(values)
    weight = decode_e4m3(fp8) * 0.125
    expected = x @ weight.T
    np.testing.assert_allclose(
        projection(mx.array(values)), expected, atol=2e-6, rtol=1e-5
    )
    model.close()


def test_real_vlm_engine_text_and_images(tmp_path):
    import subprocess

    script = """
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import test_deepseek_v41 as t

asyncio.run(asyncio.wait_for(t._run_vlm_engine(Path(sys.argv[2])), timeout=60))
"""
    # Engine startup installs process-wide Metal routes. Keep those real hooks
    # in a subprocess so unrelated estimator unit tests retain their fixtures.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).parent),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "bits,group,e4", [(8, 32, False), (4, 32, False), (4, 16, True)]
)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_packed_cache_arithmetic_and_bytes(bits, group, e4, dtype):
    from omlx.patches.deepseek_v41.quantization import (
        pack_activation,
        quantize_activation,
        unpack_activation,
    )

    raw = np.random.default_rng(18).normal(0, 4, (2, 7, 512)).astype(np.float32)
    raw[0, 0] = 0
    x = mx.array(raw).astype(dtype)
    packed = pack_activation(x, bits, group, e4)
    assert packed.dtype == mx.uint8
    assert packed.nbytes == 2 * 7 * (512 * bits // 8 + 512 // group)
    np.testing.assert_array_equal(
        unpack_activation(packed, bits, group, e4, dtype).astype(mx.float32),
        quantize_activation(x, bits, group, e4).astype(mx.float32),
    )


def test_persistent_cache_is_packed_and_decode_only_unpacks_selected_rows(monkeypatch):
    c = tiny(index_topk=2)
    model = LanguageModel(c)
    cache = model.make_cache()
    mx.eval(model(mx.array([[3] * 32]), cache=cache))
    for state in cache:
        for slot, width in [(1, 33), (2, 18), (3, 17)]:
            assert state[slot].dtype == mx.uint8
            assert state[slot].shape[-1] == width
    from omlx.patches.deepseek_v41 import quantization

    def no_expansion(*args, **kwargs):
        raise AssertionError("Production attention must decode inside Metal")

    monkeypatch.setattr(quantization, "unpack_activation", no_expansion)
    actual = model(mx.array([[4]]), cache=cache)
    mx.eval(actual)
    assert any(state[2].shape[1] > c.index_topk for state in cache)
    np.testing.assert_allclose(
        actual, model(mx.array([[3] * 32 + [4]]))[:, -1:], atol=1e-5
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize(
    "bits,group,e4m3", [(8, 32, False), (4, 32, False), (4, 16, True)]
)
def test_compiled_activation_is_exact(dtype, bits, group, e4m3):
    from omlx.patches.deepseek_v41.quantization import (
        _quantize_activation,
        quantize_activation,
    )

    mx.random.seed(49)
    values = mx.random.normal((2, 19, 128)) * mx.power(
        2.0, mx.arange(-9, 10)[None, :, None]
    )
    for x in [values, mx.zeros_like(values), values * 1e-20, values * 1e-38]:
        x = x.astype(dtype)
        expected = _quantize_activation(x, bits, group, e4m3)
        actual = quantize_activation(x, bits, group, e4m3)
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )


@pytest.mark.parametrize("quantized", [False, True])
def test_sorted_prefill_preserves_weighted_expert_output(quantized):
    from omlx.patches.deepseek_v41.language import MoE
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    mx.random.seed(1204)
    layer = MoE(tiny())
    if quantized:
        for name in ("w1", "w2", "w3"):
            projection = getattr(layer.experts, name)
            weight, scales = mx.quantize(
                projection.weight.astype(mx.bfloat16),
                bits=4,
                group_size=32,
                mode="mxfp4",
            )
            setattr(
                layer.experts, name, QuantizedProjection(weight, scales, 4, "mxfp4")
            )
    for length in (1, 6, 32, 65):
        x = mx.random.normal((2, length, 32)).astype(
            mx.bfloat16 if quantized else mx.float32
        )
        indices, weights = layer.gate(x, None)
        routed = layer.experts(x[..., None, None, :], indices, weights).squeeze(-2)
        expected = (
            routed.astype(mx.float32).sum(-2)
            + layer.shared_experts(x).astype(mx.float32)
        ).astype(x.dtype)
        actual = layer(x, None)
        # Sorted GEMM may change FP32 reduction order relative to vector QMM.
        np.testing.assert_allclose(
            actual.astype(mx.float32),
            expected.astype(mx.float32),
            rtol=1e-5,
            atol=2e-7,
        )
        mx.eval(actual)
        repeated = layer(x, None)
        mx.eval(repeated)
        np.testing.assert_array_equal(
            actual.astype(mx.float32), repeated.astype(mx.float32)
        )


@pytest.mark.parametrize("length", [1, 32])
def test_quantized_moe_gate_up_delta_uses_original_input(length):
    from omlx.lora_deltas import ExpertDelta, set_expert_delta
    from omlx.patches.deepseek_v41.language import MoE
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    c = tiny()
    layer = MoE(c)
    shape = (c.n_routed_experts, c.moe_inter_dim, c.dim)
    weight, scales = mx.quantize(
        mx.zeros(shape, mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
    )
    for name in ("w1", "w3"):
        setattr(layer.experts, name, QuantizedProjection(weight, scales, 4, "mxfp4"))
    layer.experts.w2.weight = mx.ones_like(layer.experts.w2.weight).astype(mx.bfloat16)
    layer.shared_experts.w2.weight = mx.zeros_like(layer.shared_experts.w2.weight)

    row = mx.eye(c.dim, dtype=mx.bfloat16)[:1]
    set_expert_delta(
        layer,
        ExpertDelta(
            scale=1.0,
            a_gu=mx.stack([row, row]),
            b_gu=mx.ones((2, c.n_routed_experts, c.moe_inter_dim, 1), mx.bfloat16),
        ),
    )
    x = mx.broadcast_to((row * 1.0625)[None], (1, length, c.dim))
    indices, weights = layer.gate(x, None)
    expected = layer.experts(x[..., None, None, :], indices, weights).squeeze(-2)
    expected = expected.astype(mx.float32).sum(-2).astype(x.dtype)
    actual = layer(x, None, routing=(indices, weights))
    np.testing.assert_array_equal(actual.astype(mx.float32), expected.astype(mx.float32))


def test_load_preserves_bf16_head_without_changing_prefill_logits(tmp_path):
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load

    source, _ = write_checkpoint(tmp_path, vision=False)
    filename = source / "model.safetensors"
    weights = mx.load(str(filename))
    weights["head.weight"] = weights["head.weight"].astype(mx.bfloat16)
    mx.eval(weights)
    mx.save_safetensors(str(filename), weights)
    expected = weights["head.weight"].astype(mx.float32)
    target = tmp_path / "converted"
    convert(source, target)
    for path in (source, target):
        model, _ = load(path)
        try:
            head = model.language_model.head
            assert head.weight.dtype == mx.bfloat16
            np.testing.assert_array_equal(head.weight.astype(mx.float32), expected)
            ids = mx.array([[3, 4, 5]])
            actual = model(ids)
            mx.eval(actual)
            head.weight = head.weight.astype(mx.float32)
            reference = model(ids)
            np.testing.assert_array_equal(actual, reference)
        finally:
            model.close()


# ---------------------------------------------------------------------------
# CED prefill: the decoder half forwards only the trailing window tokens.
# ---------------------------------------------------------------------------


def tiny_ced(**kwargs):
    values = dict(
        n_layers=6,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 4, 5),
        candidate_source_layer=3,
        window_size=4,
        ced_prefill=True,
    )
    values.update(kwargs)
    return tiny(**values)


def ced_pair():
    off, on = LanguageModel(tiny_ced(ced_prefill=False)), LanguageModel(tiny_ced())
    load_reference_weights(off)
    load_reference_weights(on)
    return off, on


def test_ced_layout_supported():
    assert tiny_ced(ced_prefill=False).ced_layout_supported()
    assert not tiny_ced(n_layers=5).ced_layout_supported()
    assert not tiny_ced(window_size=0).ced_layout_supported()
    assert not tiny_ced(kv_source_layers=(1, 3, 5)).ced_layout_supported()
    assert not tiny_ced(compress_ratios=(0, 2, 2, 1, 1, 2)).ced_layout_supported()
    assert not tiny_ced(engram_layer_ids=(4,)).ced_layout_supported()
    with pytest.raises(ValueError, match="CED"):
        tiny_ced(kv_source_layers=(1, 3, 5), ced_prefill=True).validate()


def test_ced_preserves_encoder_and_global_kv_bitwise():
    off, on = ced_pair()
    ids = mx.array([[5, 9, 3, 12, 20, 7, 33, 41, 2, 18]])
    co, cn = off.make_cache(), on.make_cache()
    off(ids, cache=co)
    ln = np.asarray(on._omlx_prefill(ids, cache=cn)[:, -1])
    # Determinism: two CED runs are bit-identical.
    ln2 = np.asarray(on._omlx_prefill(ids, cache=on.make_cache())[:, -1])
    np.testing.assert_array_equal(ln, ln2)
    # Encoder caches are untouched by CED.
    for i in range(3):
        np.testing.assert_array_equal(np.asarray(co[i][1]), np.asarray(cn[i][1]))
    # The midpoint CSA2 layer sees the identical encoder-final hidden
    # states, so its global KV and index K are bit-identical.
    np.testing.assert_array_equal(np.asarray(co[3][2]), np.asarray(cn[3][2]))
    np.testing.assert_array_equal(np.asarray(co[3][3]), np.asarray(cn[3][3]))
    np.testing.assert_array_equal(np.asarray(co[3][1]), np.asarray(cn[3][1]))
    assert co[3].size() == cn[3].size() == ids.shape[1]
    # Decoder window KV may legitimately differ (bounded replay), but the
    # stored window still covers exactly the last window_size positions.
    for i in (4, 5):
        assert cn[i][1].shape[1] == min(ids.shape[1], 4)


def test_ced_inactive_within_window_is_bitwise_full_compute():
    off, on = ced_pair()
    ids = mx.array([[5, 9, 3, 12, 20, 7]])
    ln = np.asarray(on._omlx_prefill(ids, cache=on.make_cache()))
    # Cache-only prefill returns computed tail logits, not fabricated zeros.
    assert ln.shape == (1, 6, 64)
    assert np.isfinite(ln).all()
    np.testing.assert_array_equal(np.asarray(off(ids, cache=off.make_cache())), ln)
    # A sequence within the window stays on the full-compute path bitwise.
    short = mx.array([[5, 9, 3, 12]])
    np.testing.assert_array_equal(
        np.asarray(off(short, cache=off.make_cache())),
        np.asarray(on._omlx_prefill(short, cache=on.make_cache())),
    )


def test_ced_chunked_continuity_and_decode_seam():
    _, on = ced_pair()
    full = mx.array([[5, 9, 3, 12, 20, 7, 33, 41, 2, 18]])
    ca = on.make_cache()
    first = np.asarray(on._omlx_prefill(full[:, :6], cache=ca))
    second = np.asarray(on._omlx_prefill(full[:, 6:], cache=ca))
    assert (first.shape[1], second.shape[1]) == (6, 4)
    decoded = np.asarray(on(mx.array([[11]]), cache=ca))[:, -1]
    assert np.isfinite(decoded).all()
    for i in (3, 4, 5):
        assert ca[i].size() == 11
        assert ca[i][1].shape[1] == 4
    # A short suffix extends the contiguous replay window normally.
    cb = on.make_cache()
    on._omlx_prefill(full[:, :6], cache=cb)
    on(full[:, 6:], cache=cb)
    solo = np.asarray(on(mx.array([[11]]), cache=cb))[:, -1]
    np.testing.assert_array_equal(decoded, solo)


_PIPELINE_RANK = """
import json
import sys
import time

import mlx.core as mx
import numpy as np

group = mx.distributed.init(backend="ring", strict=True)
sys.path.insert(0, sys.argv[1])
import test_deepseek_v41 as t
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan

# Engram layer 3 opens rank 0's stage, which keeps its own n-gram history.
config = t.tiny(**t._ENGRAM)
assert config.pipeline_stage_starts() == (1, 3)

def build():
    model = t.LanguageModel(config)
    t.load_reference_weights(model)
    model.set_token_map(np.arange(64))
    return model

# Two rows, so each forward makes one handoff and gather per row.
ids = np.random.default_rng(16).integers(3, 60, (2, 14), dtype=np.int32)
steps = [ids[:, :9], ids[:, 9:12], ids[:, 12:13], ids[:, 13:14]]

def run(model):
    cache = model.make_cache()
    outs = []
    for chunk in steps:
        outs.append(model(mx.array(chunk), cache=cache))
        mx.eval(outs[-1])
    return outs

reference = run(build())
model = build()
if group.rank() == 1:
    # Rank 0 waits past the Metal watchdog (a few seconds) for this stage.
    time.sleep(8)
plan = (
    PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1),
    PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1),
)
with install_unequal_pipeline_plan(plan):
    model.pipeline(group)
assert all(mx.array_equal(r, g).item() for r, g in zip(reference, run(model)))
print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
"""


def run_two_ranks(tmp_path, script, *args):
    """Run ``script`` as ranks 0 and 1 of a loopback ring; each prints ok."""
    import json
    import os
    import socket
    import subprocess

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    hostfile = tmp_path / "ring.json"
    hostfile.write_text(
        json.dumps([[f"127.0.0.1:{free_port()}"], [f"127.0.0.1:{free_port()}"]])
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, *map(str, args)],
            env=dict(os.environ, MLX_RANK=str(rank), MLX_HOSTFILE=str(hostfile)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank in (0, 1)
    ]
    outputs = []
    for proc in procs:
        try:
            outputs.append(proc.communicate(timeout=300)[0])
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            raise
    for rank, (proc, out) in enumerate(zip(procs, outputs)):
        assert proc.returncode == 0, f"rank {rank} failed:\n{out[-2000:]}"
        assert '"ok": true' in out


# Two real ranks on one GPU: a rank can hit the Metal timeout on a busy runner.
@pytest.mark.slow
def test_pipelined_forward_matches_single_process(tmp_path):
    run_two_ranks(tmp_path, _PIPELINE_RANK, Path(__file__).parent)


_ENGRAM = dict(
    engram_layer_ids=(1, 3),
    engram_num_embeddings=(72, 204),
    engram_vocab_size=5,
    engram_max_ngram_size=4,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_compressed_vocab_size=64,
)


def test_cluster_stage_loads_only_its_text_weights(tmp_path):
    from mlx.utils import tree_flatten

    from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41.loading import load
    from omlx.patches.deepseek_v41_mlx_lm import apply_deepseek_v41_mlx_lm_patch

    # Converted Engram tables live in their own file under unprefixed keys.
    source, _ = write_checkpoint(tmp_path, **_ENGRAM)
    target = tmp_path / "converted"
    convert(source, target)
    full, _ = load(target)
    reference = dict(tree_flatten(full.parameters()))
    full.close()

    assert apply_deepseek_v41_mlx_lm_patch()
    from mlx_lm.models import deepseek_v41

    plan = (
        PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1),
        PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1),
    )
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    with install_unequal_pipeline_plan(plan):
        stage = deepseek_v41.load_pipeline_stage(target, group)
        offloaded = deepseek_v41.load_pipeline_stage(
            target, group, engram_ssd_offload=True
        )
    loaded = dict(tree_flatten(stage.parameters()))

    def resident_tables(model):
        return [
            layer.engram.embed._resident is not None
            for layer in model.language_model.pipeline_layers
            if "engram" in layer
        ]

    assert resident_tables(stage) == [True]
    assert resident_tables(offloaded) == [False]
    offloaded.close()

    assert stage.model.start_idx == 3
    assert len(stage.make_cache()) == len(stage.layers) == 2
    assert not any(
        key.startswith(("vision", "aligner", "image_"))
        or key.startswith(tuple(f"language_model.layers.{i}." for i in range(3)))
        for key in loaded
    )
    assert any(key.startswith("language_model.layers.4.") for key in loaded)
    assert all(
        mx.array_equal(value, reference[key]).item() for key, value in loaded.items()
    )
    stage.close()


def test_cluster_lightning_mtp_head_loads_on_rank_zero_only(tmp_path):
    from mlx.utils import tree_flatten

    from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
    from omlx.patches import mlx_lm_mtp
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.patches.deepseek_v41_mlx_lm import apply_deepseek_v41_mlx_lm_patch

    source, _ = write_checkpoint(
        tmp_path,
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
        compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
    )
    target = tmp_path / "converted"
    convert(source, target, preserve_mtp=True)
    assert apply_deepseek_v41_mlx_lm_patch()
    from mlx_lm.models import deepseek_v41

    def stage(rank, split):
        plan = (
            PipelineAssignment("a", 0, split, 5, 1, 0, 0, 1),
            PipelineAssignment("b", 1, 0, split, 1, 0, 0, 1),
        )
        group = SimpleNamespace(rank=lambda: rank, size=lambda: 2)
        with install_unequal_pipeline_plan(plan):
            return deepseek_v41.load_pipeline_stage(target, group)

    def holds_head(model):
        return any(".mtp." in key for key, _ in tree_flatten(model.parameters()))

    was_active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    try:
        drafter, follower, short = stage(0, 2), stage(1, 2), stage(0, 3)
    finally:
        mlx_lm_mtp.set_mtp_active(was_active)
    try:
        assert holds_head(drafter) and drafter.language_model._omlx_mtp_decode_enabled
        assert not holds_head(follower)
        assert follower.language_model._omlx_mtp_verify_only
        # Rank zero without target layer 2 cannot draft, so MTP stays off.
        assert not short.language_model._omlx_mtp_decode_enabled
        assert not short.language_model._omlx_dspark_decode_enabled
    finally:
        for model in (drafter, follower, short):
            model.close()


def test_cluster_layout_of_converted_and_source_checkpoints(tmp_path, monkeypatch):
    from omlx.cluster.autoconfigure import choose_parallelism
    from omlx.cluster.catalogue import assess_model_path
    from omlx.cluster.planner import NodeBudget, PlanningError, complete_model_layout
    from omlx.patches.deepseek_v41.convert import convert
    from omlx.prefill_helper.adapters import adapter_for_model

    source, _ = write_checkpoint(tmp_path, **_ENGRAM)
    target = tmp_path / "converted"
    convert(source, target)
    raw = complete_model_layout(source)
    # The catalogue may run before anything registers the rank module.
    monkeypatch.delitem(sys.modules, "mlx_lm.models.deepseek_v41", raising=False)
    nodes = [
        NodeBudget(node_id=n, capacity_bytes=1024**3, rank=i)
        for i, n in enumerate("ab")
    ]
    fit = assess_model_path(target, nodes)
    layout = complete_model_layout(target)

    # Ranks load their part of converted shards only.
    assert not raw.supports_pipeline and not raw.supports_tensor_parallel
    with pytest.raises(PlanningError, match="converted by oMLX"):
        choose_parallelism(raw, nodes)
    assert adapter_for_model("deepseek_v41", "vlm", source) is None
    assert adapter_for_model("deepseek_v41", "vlm", target) is not None
    assert fit.supports_pipeline and fit.supports_tensor_parallel
    # The converter keeps the tables outside the index, in a file that holds
    # other tensors too. Stages hold the tables; tensor ranks read them from SSD.
    tables = mx.load(str(target / "engram" / "model.safetensors"))
    expected = [0] * 5
    for layer in (1, 3):
        expected[layer] = tables[f"layers.{layer}.engram.embed.weight"].nbytes
    assert list(layout.tensor_parallel_ssd_layer_bytes) == expected
    assert all(
        whole > part
        for whole, part in zip(
            layout.layer_weight_bytes, layout.tensor_parallel_ssd_layer_bytes
        )
    )


# One rank of the tensor-parallel test below: the whole model, then this rank's
# slice of it, read from the same converted checkpoint.
_TENSOR_RANK = """
import json
import sys

import mlx.core as mx
import numpy as np

group = mx.distributed.init(backend="ring", strict=True)
from omlx.patches.deepseek_v41.config import TensorSplit
from omlx.patches.deepseek_v41.loading import load

split = TensorSplit.from_dict(json.loads(sys.argv[2]))
ids = np.random.default_rng(16).integers(3, 60, (2, 14), dtype=np.int32)
steps = [ids[:, :9], ids[:, 9:12], ids[:, 12:13], ids[:, 13:14]]

def run(model):
    cache = model.language_model.make_cache()
    outs = []
    for chunk in steps:
        outs.append(model.language_model(mx.array(chunk), cache=cache))
        mx.eval(outs[-1])
    return outs

full, _ = load(sys.argv[1])
reference = run(full)
full.close()
model, _ = load(sys.argv[1], tensor=group, engram_ssd_offload=True, tensor_split=split)
# One head per output group.
heads = split.attention[group.rank()] if split else 1
assert model.language_model.layers[0].attn.attn_sink.shape == (heads,)
for r, g in zip(reference, run(model)):
    assert mx.allclose(r, g, atol=1e-3, rtol=1e-3).item(), mx.abs(r - g).max()
print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
"""


def pack_split_projections(target):
    """Pack the projections tensor ranks split, as released checkpoints do."""
    import json

    shard = next(target.glob("model-*.safetensors"))
    tensors = dict(mx.load(str(shard)))
    config = json.loads((target / "config.json").read_text())
    index = json.loads((target / "model.safetensors.index.json").read_text())
    modules = config["omlx_deepseek_v41"].setdefault("quantized_modules", {})
    for key in [k for k in tensors if k.endswith(".weight")]:
        name = key.removesuffix(".weight")
        if not name.endswith(
            ("attn.wq_b", "attn.wo_b", "experts.w1", "experts.w2", "experts.w3")
        ):
            continue
        mode = "mxfp4" if ".ffn.experts." in key else "affine"
        packed = mx.quantize(tensors[key], group_size=32, bits=4, mode=mode)
        for suffix, value in zip((".weight", ".scales", ".biases"), packed):
            tensors[name + suffix] = value
            index["weight_map"][name + suffix] = shard.name
        modules[name] = {"bits": 4, "mode": mode, "group_size": 32}
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(shard), tensors, metadata={"format": "mlx"})
    (target / "config.json").write_text(json.dumps(config))
    (target / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("shape", "split"),
    [
        # Two heads, output groups and 32-wide quantization groups per split width.
        (dict(moe_inter_dim=64), None),
        # Rank 0 holds three of four output groups and two of three 32-neuron
        # expert blocks.
        (
            dict(moe_inter_dim=96, n_heads=4, o_groups=4),
            {"attention": [3, 1], "experts": [2, 1]},
        ),
    ],
)
def test_tensor_parallel_ranks_match_single_process(tmp_path, shape, split):
    from omlx.patches.deepseek_v41.convert import convert

    # Some random weights put a discrete choice (routing, top-k) within
    # rounding of a tie, so even an equal split differs. Fix the weights.
    mx.random.seed(0)
    source, _ = write_checkpoint(tmp_path, o_lora_rank=32, **shape, **_ENGRAM)
    target = tmp_path / "converted"
    convert(source, target)
    pack_split_projections(target)

    run_two_ranks(tmp_path, _TENSOR_RANK, target, json.dumps(split))


def test_uneven_tensor_shard_shapes():
    from omlx.patches.deepseek_v41.config import TensorSplit

    config = ModelConfig(n_heads=64, o_groups=8, moe_inter_dim=2304)
    shard = config.tensor_shard(2, 1, TensorSplit((5, 3), (12, 6)))

    # Blocks are moe_inter_dim / sum(experts) wide: 18 blocks of 128 here.
    assert (shard.n_heads, shard.o_groups, shard.moe_inter_dim) == (24, 3, 768)
    with pytest.raises(ValueError):
        config.tensor_shard(2, 0, TensorSplit((5, 3), (25, 10)))


@pytest.mark.parametrize(
    ("key", "shape", "axis", "first"),
    [
        ("attn.wq_b.weight", (64 * 4, 6), 0, 160),
        ("attn.wo_b.weight", (6, 8 * 16), 1, 80),
        ("attn.attn_sink", (64,), 0, 40),
        ("ffn.experts.w1.weight", (2, 2304, 4), 1, 1600),
        ("ffn.shared_experts.w2.scales", (4, 2304 // 32), 1, 50),
        ("attn.wkv.weight", (8, 8), None, None),
    ],
)
def test_uneven_tensor_slices_partition_each_split_axis(key, shape, axis, first):
    from omlx.patches.deepseek_v41.config import TensorSplit
    from omlx.patches.deepseek_v41.loading import tensor_slice

    split = TensorSplit((5, 3), (25, 11))
    value = mx.arange(int(np.prod(shape))).reshape(shape)

    parts = [
        tensor_slice(f"language_model.layers.0.{key}", value, rank, 2, split)
        for rank in range(2)
    ]

    if axis is None:
        assert parts[0] is value
        return
    assert parts[0].shape[axis] == first
    assert mx.array_equal(mx.concatenate(parts, axis=axis), value).item()


# One tensor-parallel rank prefilling through mlx-lm's prompt loop with the
# worker's cache-only routing, against the single-process scheduler CED path.
_TENSOR_CED_RANK = """
import importlib
import json
import sys

import mlx.core as mx
import numpy as np

group = mx.distributed.init(backend="ring", strict=True)
from mlx_lm.generate import BatchGenerator
from omlx.cluster.inference_worker import _cache_only_prompt_prefill
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.patches.deepseek_v41 import language
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41_mlx_lm import apply_deepseek_v41_mlx_lm_patch

assert apply_deepseek_v41_mlx_lm_patch()
from mlx_lm.models import deepseek_v41

mlx_generate = importlib.import_module("mlx_lm.generate")
prompt = np.random.default_rng(16).integers(3, 60, 13).tolist()
second = np.random.default_rng(17).integers(3, 60, 11).tolist()
full, _ = load(sys.argv[1], ced_prefill=True)
lm = full.language_model
def ced_reference(tokens):
    cache = lm.make_cache()
    for a in range(0, len(tokens) - 1, 7):
        lm._omlx_prefill(mx.array([tokens[a : min(a + 7, len(tokens) - 1)]]), cache=cache)
    logits = lm(mx.array([tokens[-1:]]), cache=cache)[0, -1].astype(mx.float32)
    return logits - mx.logsumexp(logits)
expected = ced_reference(prompt)
second_expected = ced_reference(second)
full.close()

ced_layers = []
block_call = language.Block.__call__
def counted(self, *args, ced_tail=None, **kwargs):
    if ced_tail is not None:
        ced_layers.append(self)
    return block_call(self, *args, ced_tail=ced_tail, **kwargs)
language.Block.__call__ = counted

# Only rank 0 has INT8 tensor units, so neither rank runs A8.
quant_fast.oq_a8_available = lambda: group.rank() == 0
model = deepseek_v41.load_tensor_shard(
    sys.argv[1], group, ced_prefill=True, a8_prefill=True
)
assert not model.language_model._config.a8_prefill
# A plain forward, such as a Lightning MTP history rebuild, keeps every row.
assert model(mx.array([prompt[:7]]), cache=model.make_cache()).shape[1] == 7
assert not ced_layers

def check(got, want=expected):
    got = got.astype(mx.float32)
    assert mx.allclose(got, want, atol=1e-3, rtol=1e-3).item(), mx.abs(
        got - want
    ).max()

gen = BatchGenerator(model, max_tokens=1, prefill_step_size=7)
with _cache_only_prompt_prefill(mlx_generate):
    gen.insert([prompt], max_tokens=[1])
    responses = []
    while not responses:
        responses = gen.next()[1]
gen.close()
assert ced_layers
check(responses[0].logprobs)

# mlx-lm serves a seeded request through generate_step, outside the batch.
ced_layers.clear()
with _cache_only_prompt_prefill(mlx_generate):
    steps = mlx_generate.generate_step(
        mx.array(prompt), model, prefill_step_size=7, max_tokens=1
    )
    _, logprobs = next(steps)
    steps.close()
assert ced_layers
check(logprobs)

ced_layers.clear()
gen = BatchGenerator(model, max_tokens=1, prefill_step_size=7, prefill_batch_size=2)
with _cache_only_prompt_prefill(mlx_generate):
    first_uid, second_uid = gen.insert([prompt, second], max_tokens=[1, 1])
    batched = {}
    while len(batched) < 2:
        batched.update((r.uid, r.logprobs) for r in gen.next()[1])
gen.close()
assert ced_layers
check(batched[first_uid])
check(batched[second_uid], second_expected)
print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
"""


@pytest.mark.slow
def test_tensor_parallel_ranks_run_ced_prefill(tmp_path):
    from omlx.patches.deepseek_v41.convert import convert

    source, _ = write_checkpoint(
        tmp_path,
        moe_inter_dim=64,
        o_lora_rank=32,
        n_layers=6,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 4, 5),
    )
    target = tmp_path / "converted"
    convert(source, target)
    pack_split_projections(target)

    run_two_ranks(tmp_path, _TENSOR_CED_RANK, target)


def test_mlx_lm_tokenizer_gets_the_v41_protocol(tmp_path):
    from mlx_lm.utils import load_tokenizer

    from omlx.patches.deepseek_v41.processing import install_tokenizer_protocol

    source, model = write_checkpoint(tmp_path)
    config = {"model_type": "deepseek_v41", "text_config": asdict(model.config)}
    tokenizer = load_tokenizer(source)
    install_tokenizer_protocol(tokenizer, config)
    messages = [{"role": "user", "content": "hello"}]

    assert tokenizer.has_chat_template and tokenizer.has_tool_calling
    assert tokenizer.tool_call_start == "<｜DSML｜ calls>"
    assert tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False
    ) == encode_messages(messages, thinking_mode="chat")
    body = (
        '\n<｜DSML｜ invoke name="get">\n'
        '<｜DSML｜ parameter name="city" string="true">서울</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
    )
    (call,) = ToolCallFormatter(tokenizer.tool_parser, None)([body])
    assert json.loads(call["function"]["arguments"]) == {"city": "서울"}


# One rank of a two-stage V4.1 deployment decoding with Lightning MTP: rank zero
# drafts with its DSpark head and decides, rank one replays its decisions. The
# oracle mode drafts the expected tokens with every third block corrupted, so
# full and partial accepts both occur. Greedy output must equal plain decoding
# of the whole model on both ranks.
_MTP_RANK = """
import importlib
import json
import sys

from contextlib import nullcontext

import mlx.core as mx

group = mx.distributed.init(backend="ring", strict=True)
from mlx_lm.generate import BatchGenerator
from omlx.cluster.control_plane import RankControlPlane
from omlx.cluster.inference_worker import _cache_only_prompt_prefill
from omlx.cluster.mtp_sync import ClusterMtpSync
from omlx.cluster.performance import execution_profile
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.cluster.runtime_optimizations import (
    install_runtime_optimizations,
    wait_for_pipeline_peers_on_host,
)
from omlx.patches import mlx_lm_mtp
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41_mlx_lm import apply_deepseek_v41_mlx_lm_patch
from omlx.patches.mlx_lm_mtp import batch_generator as bg

assert apply_deepseek_v41_mlx_lm_patch() and mlx_lm_mtp.apply_mlx_lm_mtp_patch()
from mlx_lm.models import deepseek_v41

target, port, oracle = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "oracle"
pipeline, ced = sys.argv[4] == "pipeline", sys.argv[5] == "ced"
rank, depth, limit = group.rank(), 3, 20
prompt = [5, 9, 13, 2, 40, 7, 33, 21, 8, 17, 44, 3]

full, _ = load(target, ced_prefill=ced)
cache = full.language_model.make_cache()
if ced:
    full.language_model._omlx_prefill(mx.array([prompt[:-1]]), cache=cache)
    logits = full.language_model(mx.array([prompt[-1:]]), cache=cache)
else:
    logits = full.language_model(mx.array([prompt]), cache=cache)
reference = []
for _ in range(limit):
    token = mx.argmax(logits[:, -1], -1)
    reference.append(int(token.item()))
    logits = full.language_model(token[None], cache=cache)
full.close()

mlx_lm_mtp.set_mtp_active(True)
mlx_lm_mtp.set_mtp_depth(depth)
plan = (
    PipelineAssignment("a", 0, 1, 5, 1, 0, 0, 1),
    PipelineAssignment("b", 1, 0, 1, 1, 0, 0, 1),
)
if pipeline:
    with install_unequal_pipeline_plan(plan):
        model = deepseek_v41.load_pipeline_stage(target, group)
else:
    model = deepseek_v41.load_tensor_shard(target, group, ced_prefill=ced)

cycles, accepted = [], []
original = bg._run_verify_cycle_chain
def counted(*a, **k):
    cycles.append(1)
    return original(*a, **k)
bg._run_verify_cycle_chain = counted
share_result = ClusterMtpSync.share_cycle_result
def recorded(self, *a):
    result = share_result(self, *a)
    accepted.append(result[0])
    return result
ClusterMtpSync.share_cycle_result = recorded

def oracle_drafts(gen_batch, state, *_args, **_kwargs):
    done = len(gen_batch.tokens[0]) - len(prompt) + len(state.queue)
    count = state.controller.cur if state.controller is not None else depth
    ids = (reference[done : done + count] + [0] * count)[:count]
    if done % 3 == 0:
        ids[-1] = (ids[-1] + 1) % 64
    state.drafts = mx.array(ids, dtype=mx.uint32)
    state.draft_lps, state.draft_accept_lps = [], []
if oracle and rank == 0:
    bg._chain_next_drafts = oracle_drafts

with (
    RankControlPlane(
        rank=rank, world_size=2, host="127.0.0.1", port=port, token="v41-mtp-test"
    ) as plane,
    install_runtime_optimizations(
        model,
        group,
        execution_profile("balanced"),
        batchable=True,
        pipeline_parallel=pipeline,
    ),
    wait_for_pipeline_peers_on_host(model),
    (
        _cache_only_prompt_prefill(importlib.import_module("mlx_lm.generate"))
        if ced
        else nullcontext()
    ),
):
    model._omlx_cluster_mtp = ClusterMtpSync(rank=rank, control_plane=plane)
    gen = BatchGenerator(model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=limit)
    tokens = []
    try:
        gen.insert([prompt], max_tokens=[limit])
        for _ in range(4 * limit):
            _, responses = gen.next()
            tokens.extend(response.token for response in responses)
            if any(response.finish_reason for response in responses):
                break
    finally:
        gen.close()
model.close()
assert cycles, "Lightning MTP never ran a verify cycle"
assert tokens == reference, (tokens, reference)
assert len(accepted) == len(cycles)
if oracle:
    assert max(accepted) > 0 and min(accepted) < max(accepted), accepted
print(json.dumps({"rank": rank, "ok": True, "cycles": len(cycles)}), flush=True)
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("drafts", "split", "ced"),
    [
        ("head", "pipeline", False),
        ("oracle", "pipeline", False),
        ("oracle", "tensor", False),
        ("oracle", "tensor", True),
    ],
)
def test_cluster_lightning_mtp_matches_greedy_decoding(tmp_path, drafts, split, ced):
    import socket

    from omlx.patches.deepseek_v41.convert import convert

    tensor = {"moe_inter_dim": 64, "o_lora_rank": 32} if split == "tensor" else {}
    # CED needs the midpoint layer to start the ratio-1 half; the DSpark targets
    # follow it, as on released checkpoints.
    layout = (
        dict(
            n_layers=8,
            compress_ratios=(0, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0),
            kv_source_layers=(1, 4),
            index_source_layers=(1, 4, 6),
            candidate_source_layer=4,
            dspark_target_layer_ids=(5, 6, 7),
        )
        if ced
        else dict(
            compress_ratios=(0, 2, 2, 1, 1, 0, 0, 0),
            dspark_target_layer_ids=(2, 3, 4),
        )
    )
    source, _ = write_checkpoint(
        tmp_path,
        **tensor,
        **layout,
        preserve_mtp=True,
        n_mtp_layers=3,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
    )
    target = tmp_path / "converted"
    convert(source, target, preserve_mtp=True)
    if tensor:
        pack_split_projections(target)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    mode = "ced" if ced else "full"
    run_two_ranks(tmp_path, _MTP_RANK, target, port, drafts, split, mode)
