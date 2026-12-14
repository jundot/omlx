# SPDX-License-Identifier: Apache-2.0
"""Tests for native Ministral-3 embedding model support (e.g. Nemotron-3-Embed-1B)."""

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten  # noqa: E402

from omlx.model_discovery import detect_model_type  # noqa: E402
from omlx.models.embedding import MLXEmbeddingModel  # noqa: E402
from omlx.models.ministral3_embedding import Model, ModelArgs  # noqa: E402


def _tiny_config(*, is_causal: bool = False, pooling: str = "avg") -> dict:
    return {
        "architectures": ["Ministral3Model"],
        "model_type": "ministral3",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128,
        "max_position_embeddings": 1024,
        "is_causal": is_causal,
        "pooling": pooling,
        "rope_parameters": {
            "apply_yarn_scaling": False,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 64,
            "rope_theta": 1000000.0,
            "rope_type": "yarn",
            "type": "yarn",
        },
        "sliding_window": None,
        "tie_word_embeddings": True,
    }


def test_ministral3_bidirectional_vs_causal_and_padding_invariance():
    mx.random.seed(7)
    bidir = Model(ModelArgs(**_tiny_config(is_causal=False)))
    causal = Model(ModelArgs(**_tiny_config(is_causal=True)))
    causal.load_weights(tree_flatten(bidir.parameters()))
    mx.eval(bidir.parameters(), causal.parameters())

    a = mx.array([[5, 10, 15, 20]], dtype=mx.int32)
    b = mx.array([[5, 10, 15, 99]], dtype=mx.int32)

    out_bi_a = bidir(a)
    out_bi_b = bidir(b)
    out_ca_a = causal(a)
    out_ca_b = causal(b)
    mx.eval(
        out_bi_a.last_hidden_state,
        out_bi_b.last_hidden_state,
        out_ca_a.last_hidden_state,
        out_ca_b.last_hidden_state,
    )

    # Bidirectional: changing the last token alters earlier token representations.
    assert float(mx.max(mx.abs(out_bi_a.last_hidden_state[:, 0] - out_bi_b.last_hidden_state[:, 0])).item()) > 1e-4
    # Causal: changing the last token does not alter token 0.
    assert float(mx.max(mx.abs(out_ca_a.last_hidden_state[:, 0] - out_ca_b.last_hidden_state[:, 0])).item()) < 1e-5

    # Padded mixed-length batch matches unpadded single-row embedding and stays unit-norm.
    single = bidir(mx.array([[5, 10]], dtype=mx.int32)).text_embeds
    batched = bidir(
        mx.array([[5, 10, 0, 0], [5, 10, 15, 20]], dtype=mx.int32),
        attention_mask=mx.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=mx.int32),
    ).text_embeds
    mx.eval(single, batched)
    assert np.allclose(np.asarray(single[0].tolist()), np.asarray(batched[0].tolist()), atol=1e-4)
    norms = np.linalg.norm(np.asarray(batched.tolist()), axis=-1)
    assert np.allclose(norms, [1.0, 1.0], atol=1e-5)


def test_ministral3_sanitize_discovery_and_native_quantized_load(tmp_path, monkeypatch):
    cfg = _tiny_config(is_causal=False)
    model_dir = tmp_path / "Nemotron-3-Embed-1B-Test"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert detect_model_type(model_dir) == "embedding"

    mx.random.seed(13)
    model = Model(ModelArgs(**cfg))
    mx.eval(model.parameters())
    # Bare HF keys (no model. prefix) plus lm_head + inv_freq should sanitize cleanly.
    raw_weights = {
        k.removeprefix("model."): v for k, v in tree_flatten(model.parameters())
    }
    raw_weights["lm_head.weight"] = mx.zeros((128, 64))
    raw_weights["layers.0.self_attn.rotary_emb.inv_freq"] = mx.zeros((8,))
    sanitized = model.sanitize(raw_weights)
    assert "lm_head.weight" not in sanitized
    assert not any("inv_freq" in k for k in sanitized)
    assert "model.embed_tokens.weight" in sanitized
    assert "model.layers.0.self_attn.q_proj.weight" in sanitized

    # Quantized checkpoint load through MLXEmbeddingModel._load_native().
    q_dir = tmp_path / "Nemotron-3-Embed-1B-8bit"
    q_dir.mkdir()
    q_cfg = {**cfg, "quantization": {"group_size": 32, "bits": 8, "mode": "affine"}}
    (q_dir / "config.json").write_text(json.dumps(q_cfg), encoding="utf-8")
    q_model = Model(ModelArgs(**cfg))
    nn.quantize(q_model, group_size=32, bits=8, mode="affine")
    mx.eval(q_model.parameters())
    q_weights = {
        k.removeprefix("model."): v for k, v in tree_flatten(q_model.parameters())
    }
    mx.save_safetensors(str(q_dir / "model.safetensors"), q_weights)

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: object(),
    )
    wrapper = MLXEmbeddingModel(str(q_dir))
    assert wrapper._load_native() is True
    assert wrapper._using_native is True
    assert wrapper._hidden_size == 64
    out = wrapper.model(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(out.text_embeds)
    assert out.text_embeds.shape == (1, 64)
