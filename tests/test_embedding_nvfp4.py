# SPDX-License-Identifier: Apache-2.0
"""Unit test for compressed-tensors NVFP4 loading in the native embedding loader."""

import json
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from omlx.models.embedding import MLXEmbeddingModel
from omlx.models.ministral3_embedding import Model, ModelArgs


def test_load_native_compressed_tensors_nvfp4(tmp_path):
    mx.random.seed(0)
    text_config = {
        "model_type": "ministral3",
        "architectures": ["Ministral3Model"],
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128,
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "layer_types": ["full_attention", "full_attention"],
        "sliding_window": None,
        "is_causal": False,
        "pooling": "avg",
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    known = {f.name for f in ModelArgs.__dataclass_fields__.values()}
    args = ModelArgs(**{k: v for k, v in text_config.items() if k in known})
    ref = Model(args)
    nn.quantize(
        ref,
        group_size=16,
        bits=4,
        mode="nvfp4",
        class_predicate=lambda p, m: isinstance(m, nn.Linear)
        and hasattr(m, "to_quantized"),
    )
    mx.eval(ref.parameters())
    params = dict(tree_flatten(ref.parameters()))
    weights = {}
    quantized = 0
    for key, value in params.items():
        if key.endswith(".scales"):
            continue
        if key.endswith(".weight") and value.dtype == mx.uint32:
            prefix = key[: -len(".weight")]
            weights[f"{prefix}.weight_packed"] = value.view(mx.uint8)
            weights[f"{prefix}.weight_scale"] = params[f"{prefix}.scales"]
            weights[f"{prefix}.weight_global_scale"] = mx.array(1.0, dtype=mx.float32)
            weights[f"{prefix}.input_global_scale"] = mx.array(1.0, dtype=mx.float32)
            quantized += 1
        else:
            weights[key] = value
    assert quantized > 0
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = dict(text_config)
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "nvfp4": {
                "format": "nvfp4-pack-quantized",
                "weights": {
                    "type": "float",
                    "num_bits": 4,
                    "group_size": 16,
                    "scale_dtype": "torch.float8_e4m3fn",
                    "symmetric": True,
                },
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=object()):
        model = MLXEmbeddingModel(str(tmp_path), trust_remote_code=False)
        assert model._load_native() is True
    assert model._using_native is True
    assert model._hidden_size == 64
    loaded = dict(tree_flatten(model.model.parameters()))
    assert any(k.endswith(".weight_global_scale") for k in loaded)
    ids = mx.array([[1, 5, 7, 2]], dtype=mx.int32)
    mask = mx.ones((1, 4), dtype=mx.int32)
    out = model.model(ids, attention_mask=mask)
    emb = np.array(out.text_embeds)
    mx.eval(out.text_embeds)
    assert emb.shape == (1, 64)
    assert np.isfinite(emb).all()
