# SPDX-License-Identifier: Apache-2.0
"""Tests for the Agnes-3.1-Pro (agnes_pro) text port."""

import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import mlx.utils
import pytest

from omlx.patches.agnes_3_1_pro import apply_agnes_3_1_pro_mlx_lm_patch
from omlx.patches.agnes_3_1_pro.model import (
    Attention,
    GatedDeltaNet,
    Model,
    ModelArgs,
    PLELayer,
    _build_layer_multipliers,
    _find_nth_prime_after,
    _is_prime,
)

CHECKPOINT = Path("/Volumes/CORE-Σ/Models/Agnes-3.1-Pro")

# The checkpoint ships 56 layers in a 3x linear + 1x global pattern; the test
# config mirrors that structure (and the one-indexed PLE layer) with tiny dims.
LAYER_TYPES = (["agnes_delta_attention"] * 3 + ["agnes_global_attention"]) * 14

MINI = {
    "model_type": "agnes_pro",
    "vocab_size": 512,
    "hidden_size": 64,
    "num_hidden_layers": 56,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "layer_types": LAYER_TYPES,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "hc_count": 4,
    "hc_lowrank": 16,
    "ple_layer_ids": [2],
    "ple_embed_dim": 64,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 128,
    "seed": 1234,
    "split_ngram_parts": 128,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "output_gate_type": "sigmoid",
    "partial_rotary_factor": 0.25,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 2.0,
        "original_max_position_embeddings": 512,
    },
    "eos_token_id": 3,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "attention_bias": False,
}


def _mini_args() -> ModelArgs:
    return ModelArgs.from_dict(MINI)


def _text_decoder_keys() -> list[str]:
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())
    return sorted(
        key
        for key in index["weight_map"]
        if not key.startswith("model.visual.") and not key.startswith("mtp.")
    )


def _sanitized_name(key: str) -> str:
    if key.startswith("model.language_model."):
        return "model." + key[len("model.language_model.") :]
    return key


def _expected_sanitized_keys(keys: list[str]) -> set[str]:
    expected = set()
    for key in keys:
        if key.startswith("mtp."):
            continue
        name = _sanitized_name(key)
        if name.endswith(".mlp.experts.gate_up_proj"):
            prefix = name[: -len(".mlp.experts.gate_up_proj")]
            expected.add(f"{prefix}.mlp.switch_mlp.gate_proj.weight")
            expected.add(f"{prefix}.mlp.switch_mlp.up_proj.weight")
        elif name.endswith(".mlp.experts.down_proj"):
            prefix = name[: -len(".mlp.experts.down_proj")]
            expected.add(f"{prefix}.mlp.switch_mlp.down_proj.weight")
        else:
            expected.add(name)
    return expected


def _ngram_constants(args: ModelArgs):
    ngram_heads = (args.ngram_size - 1) * args.heads_per_ngram
    sizes = [
        _find_nth_prime_after(args.ngram_vocab_size_base - 1, head + 1)
        for head in range(ngram_heads)
    ]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    total = offsets[-1]
    divisor = args.make_ngram_vocab_size_divisible_by
    padded = -(-total // divisor) * divisor
    return sizes, offsets[:-1], padded // args.split_ngram_parts


def _synthetic_weights(model: Model, keys: list[str]) -> dict:
    args = model.args
    param_shapes = {
        name: tuple(p.shape) for name, p in mlx.utils.tree_flatten(model.parameters())
    }
    weights = {}
    for key in keys:
        if key.endswith(".mlp.experts.gate_up_proj"):
            prefix = _sanitized_name(key)[: -len(".mlp.experts.gate_up_proj")]
            gate = param_shapes[f"{prefix}.mlp.switch_mlp.gate_proj.weight"]
            weights[key] = mx.random.normal((gate[0], 2 * gate[1], gate[2])) * 0.02
        elif key.endswith(".mlp.experts.down_proj"):
            prefix = _sanitized_name(key)[: -len(".mlp.experts.down_proj")]
            weights[key] = (
                mx.random.normal(
                    param_shapes[f"{prefix}.mlp.switch_mlp.down_proj.weight"]
                )
                * 0.02
            )
        elif key.endswith("conv1d.weight"):
            shape = param_shapes[_sanitized_name(key)]
            weights[key] = mx.random.normal((shape[0], 1, shape[1])) * 0.02
        elif key.endswith("layer_multipliers"):
            weights[key] = mx.array(
                _build_layer_multipliers(
                    args.vocab_size, args.ngram_size, 0, args.seed
                ),
                dtype=mx.int64,
            )
        elif key.endswith("ngram_heads_vocab_sizes"):
            sizes, _, _ = _ngram_constants(args)
            weights[key] = mx.array(sizes, dtype=mx.int64)
        elif key.endswith("ngram_heads_offsets"):
            _, offsets, _ = _ngram_constants(args)
            weights[key] = mx.array(offsets, dtype=mx.int64)
        else:
            weights[key] = mx.random.normal(param_shapes[_sanitized_name(key)]) * 0.02
    return weights


@pytest.fixture(scope="module")
def registered():
    assert apply_agnes_3_1_pro_mlx_lm_patch() is True
    return True


def test_registration_resolves_classes(registered):
    from mlx_lm.utils import _get_classes

    model_class, args_class = _get_classes(MINI)
    assert model_class is Model
    assert args_class is ModelArgs
    assert sys.modules["mlx_lm.models.agnes_pro"].Model is Model


def test_layer_placement_matches_layer_types(registered):
    model = Model(_mini_args())
    layers = model.layers
    assert len(layers) == MINI["num_hidden_layers"]
    for idx, layer in enumerate(layers):
        if MINI["layer_types"][idx] == "agnes_global_attention":
            assert isinstance(layer.self_attn, Attention)
            assert not hasattr(layer, "linear_attn")
        else:
            assert isinstance(layer.linear_attn, GatedDeltaNet)
            assert not hasattr(layer, "self_attn")
    assert isinstance(layers[1].ple, PLELayer)
    assert all(layers[i].ple is None for i in (0, 2, 3, 4))


def test_prefill_forward_with_cache(registered):
    model = Model(_mini_args())
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 32)))
    cache = model.make_cache()
    logits = model(ids, cache)
    mx.eval(logits)
    assert logits.shape == (1, 32, MINI["vocab_size"])
    assert bool(mx.isfinite(logits).all())


def test_decode_steps_with_cache(registered):
    model = Model(_mini_args())
    # A 24-token prompt keeps the QSA indexer in its sparse regime (more than
    # block_topk complete blocks) across the decode steps below.
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 24)))
    cache = model.make_cache()
    logits = model(ids, cache)
    mx.eval(logits)
    for _ in range(3):
        nxt = logits[:, -1:].argmax(axis=-1)
        logits = model(nxt, cache)
        mx.eval(logits)
        assert logits.shape == (1, 1, MINI["vocab_size"])
        assert bool(mx.isfinite(logits).all())


def _read_i64(key: str) -> list[int]:
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())
    fname = index["weight_map"][key]
    with open(CHECKPOINT / fname, "rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        start, end = header[key]["data_offsets"]
        handle.seek(8 + header_size + start)
        raw = handle.read(end - start)
    return list(struct.unpack(f"<{len(raw) // 8}q", raw))


@pytest.mark.skipif(
    not (CHECKPOINT / "model.safetensors.index.json").exists(),
    reason="Agnes-3.1-Pro checkpoint not available",
)
def test_sanitize_matches_hf_checkpoint_layout(registered):
    keys = _text_decoder_keys()
    model = Model(_mini_args())
    cleaned = model.sanitize(_synthetic_weights(model, keys))
    # Every sanitized key traces to a real checkpoint name and back.
    assert set(cleaned) == _expected_sanitized_keys(keys)
    # The sanitized keys are exactly the model's parameters, so strict load works.
    assert set(cleaned) == {
        name for name, _ in mlx.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(cleaned.items()), strict=True)
    assert cleaned["model.layers.0.mlp.switch_mlp.gate_proj.weight"].shape == (
        8,
        32,
        64,
    )
    assert cleaned["model.layers.0.mlp.switch_mlp.up_proj.weight"].shape == (8, 32, 64)
    assert cleaned["model.layers.0.mlp.switch_mlp.down_proj.weight"].shape == (
        8,
        64,
        32,
    )
    assert cleaned["model.layers.0.linear_attn.conv1d.weight"].shape == (128, 4, 1)
    assert "model.layers.0.mlp.experts.gate_up_proj" not in cleaned
    assert "model.layers.0.mlp.experts.down_proj" not in cleaned
    # The PLE ngram table stays sharded under its checkpoint names.
    assert "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight" in cleaned
    ids = mx.array(mx.random.randint(0, MINI["vocab_size"], (1, 16)))
    logits = model(ids, model.make_cache())
    mx.eval(logits)
    assert bool(mx.isfinite(logits).all())


@pytest.mark.skipif(
    not (CHECKPOINT / "model.safetensors.index.json").exists(),
    reason="Agnes-3.1-Pro checkpoint not available",
)
def test_ngram_hash_helpers_match_checkpoint():
    # The ported helpers must reproduce the checkpoint's stored I64 buffers.
    multipliers = _read_i64(
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    )
    assert _build_layer_multipliers(248320, 3, 0, 1234) == multipliers
    sizes = _read_i64(
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
    )
    computed = [_find_nth_prime_after(20000000 - 1, k) for k in range(1, 17)]
    assert computed == sizes
    assert all(_is_prime(size) for size in computed)
    offsets = _read_i64(
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    )
    cumulative = [0]
    for size in computed:
        cumulative.append(cumulative[-1] + size)
    assert cumulative[:-1] == offsets


def test_ngram_ssd_plan_and_reader(tmp_path):
    from omlx.patches.agnes_3_1_pro import ngram_ssd

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "agnes_pro"}))
    shard0 = mx.arange(32, dtype=mx.bfloat16).reshape(16, 2)
    shard1 = mx.arange(32, 64, dtype=mx.bfloat16).reshape(16, 2)
    key0 = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    key1 = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    file0 = "model-00001-of-00002.safetensors"
    file1 = "model-00002-of-00002.safetensors"
    mx.save_safetensors(
        str(tmp_path / file0), {key0: shard0}, metadata={"format": "mlx"}
    )
    mx.save_safetensors(
        str(tmp_path / file1), {key1: shard1}, metadata={"format": "mlx"}
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key0: file0, key1: file1}})
    )
    plan = ngram_ssd.plan_ngram_ssd(tmp_path)
    assert plan.table_bytes == shard0.nbytes + shard1.nbytes
    assert plan.shards[0] == [(tmp_path / file0, key0), (tmp_path / file1, key1)]
    token = ngram_ssd.begin_ngram_ssd_load(tmp_path)
    try:
        readers = ngram_ssd.open_ngram_embeddings(0)
        assert len(readers) == 2
        rows = readers[0](mx.array([3, 5]))
        assert rows.tolist() == shard0[[3, 5]].tolist()
    finally:
        ngram_ssd.end_ngram_ssd_load(token)
    assert not ngram_ssd.ngram_ssd_active()


def test_sharded_ngram_reads_each_row_once():
    import mlx.nn as mxnn

    from omlx.patches.agnes_3_1_pro.model import ShardedNGramEmbedding

    class CountingReader(mxnn.Module):
        def __init__(self, rows: int, dim: int):
            super().__init__()
            self.weight = mx.arange(rows * dim, dtype=mx.bfloat16).reshape(rows, dim)
            self.read_rows = 0

        def __call__(self, idx):
            self.read_rows += idx.size
            return self.weight[idx]

    rows, dim, shards = 64, 4, 4
    readers = [CountingReader(rows, dim) for _ in range(shards)]
    emb = ShardedNGramEmbedding(rows, shards, dim, readers=readers)
    idx = mx.random.randint(0, rows * shards, (32,))
    out = emb(idx).reshape(-1, dim)
    flat = idx.reshape(-1)
    expected = mx.stack(
        [
            readers[int(flat[p]) // rows].weight[int(flat[p]) % rows]
            for p in range(flat.size)
        ]
    )
    assert mx.allclose(out, expected)
    assert sum(reader.read_rows for reader in readers) == flat.size
