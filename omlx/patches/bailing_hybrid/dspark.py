# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash DSpark: a bidirectional MLA block and a causal Markov head."""

import json
from pathlib import Path

import mlx.core as mx

from ..bailing_moe_v3_vl import has_ling_dspark_head_wise_gate

_TARGET_LAYERS = [55, 63, 71]
_BLOCK = 5
_WINDOW = 2048
_FILE = "draft_model.safetensors"


def _shapes(args, rank):
    h, v = args.hidden_size, args.vocab_size
    n, k, q = args.num_attention_heads, args.kv_lora_rank, args.q_lora_rank
    d, r, value = args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim
    shapes = {
        "dspark.target_proj.weight": (h, len(_TARGET_LAYERS) * h),
        "dspark.target_norm.weight": (h,),
        "dspark.final_layernorm.weight": (h,),
        "dspark.markov_head.markov_w1.weight": (v, rank),
        "dspark.markov_head.markov_w2.weight": (v, rank),
        "dspark.confidence_head.proj.weight": (1, h + rank),
        "dspark.confidence_head.proj.bias": (1,),
    }
    layer = {
        "input_layernorm.weight": (h,),
        "post_attention_layernorm.weight": (h,),
        "attention.q_a_proj.weight": (q, h),
        "attention.q_a_layernorm.weight": (q,),
        "attention.q_b_proj.weight": (n * (d + r), q),
        "attention.kv_a_proj_with_mqa.weight": (k + r, h),
        "attention.kv_a_layernorm.weight": (k,),
        "attention.kv_b_proj.weight": (n * (d + value), k),
        "attention.g_proj.weight": (n, h),
        "attention.dense.weight": (h, n * value),
        "mlp.gate.weight": (args.num_experts, h),
        "mlp.gate.expert_bias": (args.num_experts,),
    }
    experts = {f"experts.{i}": 1 for i in range(args.num_experts)}
    experts["shared_experts"] = args.num_shared_experts
    for path, size in experts.items():
        width = size * args.moe_intermediate_size
        layer[f"mlp.{path}.gate_proj.weight"] = (width, h)
        layer[f"mlp.{path}.up_proj.weight"] = (width, h)
        layer[f"mlp.{path}.down_proj.weight"] = (h, width)
    for i in range(args.num_hidden_layers):
        shapes.update({f"dspark.layers.{i}.{k}": s for k, s in layer.items()})
    return shapes


def _weights(path, args, rank):
    index = json.loads((path / f"{_FILE}.index.json").read_text())
    shapes = _shapes(args, rank)
    if index["weight_map"] != dict.fromkeys(shapes, _FILE):
        raise ValueError("Unexpected Ling DSpark tensor index")
    weights = mx.load(str(path / _FILE))
    if weights.keys() != shapes.keys():
        raise ValueError("Ling DSpark tensor names do not match the index")
    for name, shape in shapes.items():
        w = weights[name]
        dtype = mx.float32 if name.endswith(".expert_bias") else mx.bfloat16
        if w.shape != shape or w.dtype != dtype:
            raise ValueError(
                f"Invalid {name}: {w.shape} {w.dtype}, expected {shape} {dtype}"
            )
    if sum(w.nbytes for w in weights.values()) != index["metadata"]["total_size"]:
        raise ValueError("Incorrect Ling DSpark tensor byte count")
    return {name.removeprefix("dspark."): w for name, w in weights.items()}


def _load_layer(layer, args, weights, i):
    prefix = f"layers.{i}."
    params = {
        k.removeprefix(prefix): weights.pop(k)
        for k in list(weights)
        if k.startswith(prefix)
    }
    params["mlp.gate.gate_proj.weight"] = params.pop("mlp.gate.weight")
    layer.mlp.gate.fp32_router = args.router_dtype == "fp32"
    for proj in ("gate_proj", "up_proj", "down_proj"):
        rows = [
            params.pop(f"mlp.experts.{e}.{proj}.weight")
            for e in range(args.num_experts)
        ]
        packed = mx.stack(rows)
        mx.eval(packed)
        params[f"mlp.switch_mlp.{proj}.weight"] = packed
    kv = params.pop("attention.kv_b_proj.weight").reshape(
        args.num_attention_heads, -1, args.kv_lora_rank
    )
    key, value = mx.split(kv, [args.qk_nope_head_dim], axis=1)
    params["attention.embed_q.weight"] = mx.contiguous(key.swapaxes(-1, -2))
    params["attention.unembed_out.weight"] = mx.contiguous(value)
    layer.load_weights(list(params.items()), strict=True)
    layer.eval()
    mx.eval(layer.parameters())


class _Context:
    def __init__(self):
        self.keys = None
        self.offset = 0

    def update_and_fetch(self, latent, rotary):
        # The bidirectional block attends to itself but never enters history.
        keys, positions = mx.split(self.keys, [latent.shape[-1]], axis=-1)
        return (
            mx.concatenate([keys, latent], axis=2),
            mx.concatenate([positions, rotary], axis=2),
        )


class _Drafter:
    def __init__(self, model, args, draft, weights):
        self.embed = model.model.word_embeddings
        self.head = model.lm_head
        self.mask = draft["mask_token_id"]
        self.args = args
        self.layers = []
        decoder = type(model.model.layers[0])
        for i in range(args.num_hidden_layers):
            layer = decoder(args, i)
            _load_layer(layer, args, weights, i)
            self.layers.append(layer)
        self.proj = weights["target_proj.weight"]
        self.target_norm = weights["target_norm.weight"]
        self.norm = weights["final_layernorm.weight"]
        self.w1 = weights["markov_head.markov_w1.weight"]
        self.w2 = weights["markov_head.markov_w2.weight"]
        mx.eval(self.proj, self.target_norm, self.norm, self.w1, self.w2)

    def make_cache(self):
        return [_Context() for _ in self.layers]

    def append_context(self, hidden_rows, cache, start_offset=None):
        batch, length, width = hidden_rows.shape
        if batch != 1 or length == 0 or width != self.proj.shape[1]:
            raise ValueError("Expected batch-one committed Ling DSpark target taps")
        start = cache[0].offset if start_offset is None else int(start_offset)
        if start < 0 or (cache[0].keys is not None and start != cache[0].offset):
            raise ValueError("Ling DSpark context must be contiguous")
        end = start + length
        x = hidden_rows[:, -_WINDOW:]
        x = mx.fast.rms_norm(x @ self.proj.T, self.target_norm, self.args.rms_norm_eps)
        keep = _WINDOW - x.shape[1]
        for layer, context in zip(self.layers, cache):
            attn = layer.attention
            kv = attn.kv_a_proj_with_mqa(x)[:, None]
            latent, rotary = mx.split(kv, [self.args.kv_lora_rank], axis=-1)
            latent = attn.kv_a_layernorm(latent)
            rotary = attn.rope(rotary, end - x.shape[1])
            keys = mx.concatenate([latent, rotary], axis=-1)
            if keep and context.keys is not None:
                keys = mx.concatenate([context.keys[:, :, -keep:], keys], axis=2)
            context.keys = keys
            context.offset = end

    def forward(self, hidden_rows, anchor, cache, draft_length):
        if anchor.shape != (1, 1) or not 1 <= draft_length <= _BLOCK:
            raise ValueError("Expected one DSpark anchor and 1-5 proposals")
        self.append_context(hidden_rows, cache)
        # Both bidirectional attention and vocabulary projection use the trained width.
        masks = mx.full((1, _BLOCK - 1), self.mask, dtype=anchor.dtype)
        x = self.embed(mx.concatenate([anchor, masks], axis=1))
        for layer, context in zip(self.layers, cache):
            x = layer(x, cache=context, rotary=context.offset)
        hidden = mx.fast.rms_norm(x, self.norm, self.args.rms_norm_eps)
        return self.head(hidden)[:, :draft_length], hidden

    def markov(self, previous):
        features = self.w1[previous]
        return features @ self.w2.T, features


def load_drafter(path, model):
    """Load the bundled BF16 draft, sharing the target vocabulary."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if not has_ling_dspark_head_wise_gate(config):
        raise ValueError(
            "Unsupported Ling DSpark bundle: expected head_wise attention gate "
            "in text_config without a conflicting dspark_config override"
        )
    draft = config["dspark_config"]
    expected = {
        "architectures": ["LingV3ForCausalLMDSparkMLA"],
        "attention_type": "mla",
        "num_hidden_layers": 3,
        "num_target_layers": model.args.num_hidden_layers,
        "target_layer_ids": _TARGET_LAYERS,
        "block_size": _BLOCK,
        "swa_window_size": _WINDOW,
        "markov_head_type": "vanilla",
        "confidence_head_with_markov": True,
        "layer_group_size": 1,
        "first_k_dense_replace": 0,
        "num_nextn_predict_layers": 0,
        "quantization_config": None,
    }
    if (
        config["dspark_bundle_format"] != "namespaced_safetensors"
        or config["dspark_bundle_version"] != 1
        or any(k not in draft or draft[k] != v for k, v in expected.items())
        or not draft.get("sample_from_anchor", True)
    ):
        raise ValueError("Unsupported Ling DSpark bundle")
    args = type(model.args).from_dict(
        {**config["text_config"], **draft, "index_compress_ratio": 1}
    )
    if (
        args.hidden_size != model.args.hidden_size
        or args.vocab_size != model.args.vocab_size
        or not 0 <= draft["mask_token_id"] < args.vocab_size
    ):
        raise ValueError("Incompatible DSpark target or mask token")
    weights = _weights(path, args, draft["markov_rank"])
    return _Drafter(model, args, draft, weights)
