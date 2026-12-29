# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash DSpark: a bidirectional MLA block and a causal Markov head."""

import mlx.core as mx

from ..bailing_moe_v3_vl import LING_DSPARK_BLOCK as _BLOCK
from ..bailing_moe_v3_vl import LING_DSPARK_WINDOW as _WINDOW
from ..bailing_moe_v3_vl import read_ling_dspark_bundle


def _weights(bundle):
    weights = mx.load(str(bundle.weights))
    # Keep validating the loaded tensors: the shard could have been replaced
    # after the metadata check. Never cast a non-BF16 draft into admission.
    if weights.keys() != bundle.tensors.keys():
        raise ValueError("Ling DSpark tensor names do not match the index")
    for name, (shape, kind) in bundle.tensors.items():
        w = weights[name]
        dtype = mx.float32 if kind == "F32" else mx.bfloat16
        if w.shape != shape or w.dtype != dtype:
            raise ValueError(
                f"Invalid {name}: {w.shape} {w.dtype}, expected {shape} {dtype}"
            )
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
    def __init__(self, model, args, mask_token_id, weights):
        self.embed = model.model.word_embeddings
        self.head = model.lm_head
        self.mask = mask_token_id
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
    bundle = read_ling_dspark_bundle(path, vars(model.args))
    args = type(model.args).from_dict(bundle.model_args)
    return _Drafter(model, args, bundle.mask_token_id, _weights(bundle))
