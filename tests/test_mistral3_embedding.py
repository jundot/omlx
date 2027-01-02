# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Mistral3 / Nemotron-3.5-Embed adapter."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from PIL import Image

from omlx.model_discovery import detect_model_type
from omlx.models.mistral3_embedding import EmbeddingInputs, Model, ModelArgs


class FakeTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"
        self.chat_template = None
        self._ids = {"[IMG]": 10, "[IMG_BREAK]": 11, "[IMG_END]": 12}

    def apply_chat_template(self, messages, tokenize=False):
        assert tokenize is False
        system = ""
        user = ""
        for message in messages:
            content = message["content"]
            if message["role"] == "system":
                system = str(content).rstrip(" ") + " "
                continue
            if isinstance(content, str):
                user = content
                continue
            images = [b for b in content if b.get("type") == "image"]
            texts = [b["text"] for b in content if b.get("type") == "text"]
            user = " ".join(["[IMG]"] * len(images) + texts)
        return system + user

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        tokens = re.findall(r"\[IMG_BREAK\]|\[IMG_END\]|\[IMG\]|[^\s\[]+", text)
        ids = []
        for token in tokens:
            if token in self._ids:
                ids.append(self._ids[token])
            else:
                ids.append(20 + sum(ord(c) for c in token) % 100)
        return {"input_ids": ids}


def _config_dict():
    return {
        "architectures": ["Mistral3Model"],
        "model_type": "mistral3",
        "pooling": "avg",
        "is_causal": False,
        "image_token_index": 10,
        "vision_feature_layer": -1,
        "spatial_merge_size": 2,
        "multimodal_projector_bias": False,
        "text_config": {
            "model_type": "ministral3",
            "architectures": ["Ministral3Model"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "max_position_embeddings": 1024,
        },
        "vision_config": {"model_type": "pixtral", "patch_size": 14, "num_channels": 3},
    }


def _make_inputs(tmp_path: Path, max_input_length: int = 1024):
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "image_token": "[IMG]",
                "image_break_token": "[IMG_BREAK]",
                "image_end_token": "[IMG_END]",
                "spatial_merge_size": 2,
                "image_processor": {
                    "size": {"longest_edge": 56},
                    "patch_size": 14,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "resample": 3,
                },
            }
        )
    )
    (tmp_path / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": {"query": "query: ", "document": "passage: "}})
    )
    config = ModelArgs.from_config(_config_dict())
    config.max_input_length = max_input_length
    return EmbeddingInputs(tmp_path, config, FakeTokenizer())


def test_model_args_from_config():
    args = ModelArgs.from_config(_config_dict())
    assert args.hidden_size == 64
    assert args.vocab_size == 128
    assert args.max_position_embeddings == 1024
    assert args.model_type == "mistral3"
    assert args.text_config["model_type"] == "ministral3"
    assert args.image_token_index == 10
    assert args.vision_feature_layer == -1


def test_detect_mistral3_model_as_embedding(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_config_dict()))
    assert detect_model_type(tmp_path) == "embedding"


def test_text_inputs_default_document_prompt_and_query_override(tmp_path):
    inputs = _make_inputs(tmp_path)
    rendered, media = inputs._render({"text": "hello world"})
    assert rendered.startswith("passage: ")
    assert media is None
    rendered, _ = inputs._render({"text": "hello", "instruction": "query: "})
    assert rendered.startswith("query: ")
    batch = inputs.prepare_embedding_inputs(
        [{"text": "hello"}, {"text": "a longer text"}]
    )
    assert batch["input_ids"].shape[0] == 2
    assert np.array(batch["attention_mask"]).sum() > 0
    assert "pixel_values" not in batch


def test_image_text_and_image_only_inputs(tmp_path):
    inputs = _make_inputs(tmp_path)
    image = Image.new("RGB", (56, 56), "white")
    batch = inputs.prepare_embedding_inputs([{"image": image, "text": "caption"}])
    assert tuple(batch["pixel_values"].shape) == (3, 56, 56)
    assert batch["image_sizes"] == [(56, 56)]
    ids = np.array(batch["input_ids"])[0]
    assert int((ids == 10).sum()) == 4  # 2x2 [IMG] tokens
    assert int((ids == 11).sum()) == 1
    assert int((ids == 12).sum()) == 1
    only = inputs.prepare_embedding_inputs([{"image": image}])
    assert tuple(only["pixel_values"].shape) == (3, 56, 56)
    assert np.array(only["attention_mask"]).all()


def test_multiple_media_rows_rejected(tmp_path):
    inputs = _make_inputs(tmp_path)
    image = Image.new("RGB", (56, 56), "white")
    try:
        inputs.prepare_embedding_inputs([{"image": image}, {"image": image}])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for multiple media rows")


def test_too_long_input_rejected(tmp_path):
    inputs = _make_inputs(tmp_path, max_input_length=5)
    try:
        inputs.prepare_embedding_inputs([{"text": "one two three four five six"}])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for oversized input")


def test_sanitize_maps_vision_and_projector_keys():
    args = ModelArgs.from_config(_config_dict())
    raw = {
        "model.language_model.layers.0.weight": mx.zeros((1,)),
        "model.language_model.layers.0.rotary_emb.inv_freq": mx.zeros((1,)),
        "language_model.norm.weight": mx.zeros((1,)),
        "lm_head.weight": mx.zeros((1,)),
        "vision_tower.patch_conv.weight": mx.zeros((4, 3, 14, 14)),
        "vision_tower.ln_pre.weight": mx.zeros((4,)),
        "vision_tower.position_ids": mx.zeros((1,)),
        "vision_tower.transformer.layers.0.attention.q_proj.weight": mx.zeros((1,)),
        "vision_tower.transformer.layers.0.attention.q_proj.scales": mx.zeros(
            (1,), dtype=mx.uint8
        ),
        "vision_tower.transformer.layers.0.attention.q_proj.weight_global_scale": mx.ones(
            (1,)
        ),
        "multi_modal_projector.linear_1.weight": mx.zeros((1,)),
    }
    sanitized = Model.sanitize(SimpleNamespace(config=args), raw)
    assert "language_model.layers.0.weight" in sanitized
    assert "language_model.norm.weight" in sanitized
    assert "lm_head.weight" not in sanitized
    assert "vision_tower.position_ids" not in sanitized
    conv = sanitized["vision_tower.vision_model.patch_conv.weight"]
    assert tuple(conv.shape) == (4, 14, 14, 3)
    assert "vision_tower.vision_model.ln_pre.weight" in sanitized
    q = "vision_tower.vision_model.transformer.layers.0.attention.q_proj"
    assert f"{q}.weight" in sanitized
    assert f"{q}.scales" in sanitized
    assert f"{q}.weight_global_scale" in sanitized
    assert "multi_modal_projector.linear_1.weight" in sanitized
