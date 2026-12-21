# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.models.nemotron_parse_v3_5 import nemotron_parse_v3_5 as np_model
from mlx_vlm.models.nemotron_parse_v3_5 import (
    processing_nemotron_parse_v3_5 as np_processing,
)

from omlx.patches import mlx_vlm_nemotron_parse_compat as compat
from omlx.utils import model_loading


@pytest.fixture
def patched():
    compat.apply_mlx_vlm_nemotron_parse_compat_patch()


def test_nemotron_parse_processor_reserves_a_placeholder_per_visual_token(patched):
    def image_processor(images):
        return {
            "pixel_values": np.zeros(((32 // 16) * (64 // 16), 768), dtype=np.float32),
            "image_sizes": np.array([[32, 64]], dtype=np.int32),
            "content_sizes": np.array([[32, 64]], dtype=np.int32),
        }

    def tokenizer(text, add_special_tokens=False, return_tensors="np"):
        return {
            "input_ids": np.array([[5, 6]], dtype=np.int32),
            "attention_mask": np.array([[1, 1]], dtype=np.int32),
        }

    processor = np_processing.Processor(image_processor, tokenizer)
    data = processor(images=[object()], text="a page")

    assert data["input_ids"].tolist() == [[1, 1, 1, 5, 6]]
    assert data["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]


def test_nemotron_parse_embeddings_drop_the_placeholders(patched):
    vision = mx.full((1, 3, 64), 0.25, dtype=mx.bfloat16)
    embed_tokens = nn.QuantizedEmbedding(16, 64)
    stub = SimpleNamespace(
        config=SimpleNamespace(pad_token_id=1),
        vision_tower=lambda pixel_values, image_sizes, content_sizes: vision,
        language_model=SimpleNamespace(embed=embed_tokens, embed_tokens=embed_tokens),
    )

    out = np_model.Model.get_input_embeddings(
        stub, mx.array([[1, 1, 1, 7, 8]]), mx.zeros((2, 768))
    ).inputs_embeds

    assert out.shape == (1, 5, 64)
    assert mx.array_equal(out[:, :3], vision.astype(out.dtype)).item()

    plain = np_model.Model.get_input_embeddings(
        stub, mx.array([[7, 8, 9, 10, 11]]), mx.zeros((2, 768))
    ).inputs_embeds

    assert plain.shape == (1, 8, 64)


def test_nemotron_parse_compat_layer_is_wired_into_vlm_loads(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "nemotron_parse_v3_5"})
    )
    calls: list[bool] = []
    monkeypatch.setattr(
        compat,
        "apply_mlx_vlm_nemotron_parse_compat_patch",
        lambda: calls.append(True) or False,
    )

    model_loading.maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)

    assert calls
