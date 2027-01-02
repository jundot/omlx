# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash DSpark: a bidirectional MLA block and a causal Markov head."""

import json

import mlx.core as mx
import mlx.nn as nn

from ..bailing_moe_v3_vl import LING_DSPARK_BLOCK as _BLOCK

_DRAFT_BITS = {"group_size": 64, "bits": 8}


def _load_layer(layer, args, weights):
    params = dict(weights)
    params["mlp.gate.gate_proj.weight"] = params.pop("mlp.gate.weight")
    layer.mlp.gate.fp32_router = args.router_dtype == "fp32"
    for proj in ("gate_proj", "up_proj", "down_proj"):
        params[f"mlp.switch_mlp.{proj}.weight"] = mx.stack(
            [params.pop(f"mlp.experts.{e}.{proj}.weight") for e in range(args.num_experts)]
        )
    kv = params.pop("attention.kv_b_proj.weight").reshape(
        args.num_attention_heads, -1, args.kv_lora_rank
    )
    key, value = mx.split(kv, [args.qk_nope_head_dim], axis=1)
    params["attention.embed_q.weight"] = mx.contiguous(key.swapaxes(-1, -2))
    params["attention.unembed_out.weight"] = mx.contiguous(value)
    layer.load_weights(list(params.items()), strict=True)
    nn.quantize(
        layer,
        **_DRAFT_BITS,
        class_predicate=lambda path, module: (
            path.startswith("mlp.")
            and not path.startswith("mlp.gate.")
            and hasattr(module, "to_quantized")
        ),
    )
    layer.eval()
    mx.eval(layer.parameters())
    mx.clear_cache()


class _Context:
    def __init__(self):
        self.keys = None
        self.offset = 0

    def update_and_fetch(self, latent, rotary):
        keys, positions = mx.split(self.keys, [latent.shape[-1]], axis=-1)
        return (
            mx.concatenate([keys, latent], axis=2),
            mx.concatenate([positions, rotary], axis=2),
        )


class Drafter:
    """The bundled draft, sharing the target's embedding and output head."""

    def __init__(self, path, model):
        config = json.loads((path / "config.json").read_text())
        draft = {**config["text_config"], **config["dspark_config"]}
        args = type(model.args).from_dict({**draft, "index_compress_ratio": 1})
        self.args = args
        self.embed = model.model.word_embeddings
        self.head = model.lm_head
        self.mask = draft["mask_token_id"]
        self.window = draft["swa_window_size"]
        weights = {
            name.removeprefix("dspark."): value
            for name, value in mx.load(str(path / "draft_model.safetensors")).items()
        }
        self.layers = []
        for i in range(args.num_hidden_layers):
            prefix = f"layers.{i}."
            names = [name for name in weights if name.startswith(prefix)]
            layer = type(model.model.layers[0])(args, i)
            _load_layer(
                layer, args, {n.removeprefix(prefix): weights.pop(n) for n in names}
            )
            self.layers.append(layer)
        self.proj = weights["target_proj.weight"]
        self.target_norm = weights["target_norm.weight"]
        self.norm = weights["final_layernorm.weight"]
        self.w1 = weights["markov_head.markov_w1.weight"]
        self.w2 = weights["markov_head.markov_w2.weight"]
        self.sure = weights["confidence_head.proj.weight"][0].astype(mx.float32)
        self.bias = weights["confidence_head.proj.bias"].astype(mx.float32)
        mx.eval(self.proj, self.target_norm, self.norm, self.w1, self.w2, self.sure, self.bias)

    def make_cache(self):
        return [_Context() for _ in self.layers]

    def append_context(self, hidden_rows, cache, start_offset=None):
        start = cache[0].offset if start_offset is None else int(start_offset)
        end = start + hidden_rows.shape[1]
        x = hidden_rows[:, -self.window :]
        x = mx.fast.rms_norm(x @ self.proj.T, self.target_norm, self.args.rms_norm_eps)
        keep = self.window - x.shape[1]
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
        self.append_context(hidden_rows, cache)
        # Invariant: attention is bidirectional, so a block always has its trained width.
        masks = mx.full((1, _BLOCK - 1), self.mask, dtype=anchor.dtype)
        x = self.embed(mx.concatenate([anchor, masks], axis=1))
        for layer, context in zip(self.layers, cache):
            x = layer(x, cache=context, rotary=context.offset)
        hidden = mx.fast.rms_norm(x, self.norm, self.args.rms_norm_eps)
        return self.head(hidden[:, :draft_length]), x[:, :draft_length]

    def markov(self, previous):
        features = self.w1[previous]
        return features @ self.w2.T, features

    def confidence(self, hidden, previous):
        """How likely the target keeps each draft, given the token before it."""
        rows = mx.concatenate([hidden[0], self.w1[previous]], axis=-1)
        return mx.sigmoid(rows.astype(mx.float32) @ self.sure + self.bias)
