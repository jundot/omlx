# Copyright © 2026. MLX port of Amazon Ergo (model_type "ergo").
#
# Reference: transformers/models/ergo/modeling_ergo.py and the "ergo" entry of
# transformers/conversion_mapping.py. Loads the raw Amazon checkpoints
# (Amazon-FMR/Ergo MXFP4, Ergo-bf16), transformers-named weights, and the
# converted MLX checkpoint written by convert_ergo.py.

import re
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.models.switch_layers import SwitchLinear, _gather_sort, _scatter_unsort

_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "ergo"
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int | None = None
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    moe_routing_method: str = "sigmoid_topk"
    moe_expert_output_rms_norm: bool = True
    moe_latent_size: int = 0
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    rope_parameters: dict | None = None
    sliding_window: int | None = None
    local_attention_window: int | None = None
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    layer_types: list | None = None
    mlp_layer_types: list | None = None
    tie_word_embeddings: bool = False
    torch_dtype: str = "bfloat16"

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.sliding_window is None:
            self.sliding_window = self.local_attention_window or 512
        if self.layer_types is None:
            n = self.global_attention_every_n_layers
            self.layer_types = [
                "sliding_attention" if (i + 1) % n else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.num_dense_blocks else "sparse"
                for i in range(self.num_hidden_layers)
            ]
        # transformers-style rope_parameters, either flat or keyed by layer type
        rp = self.rope_parameters
        if rp:
            rp = rp.get("sliding_attention", rp) if "rope_type" not in rp else rp
            if rp.get("rope_type", "default") != "default":
                raise NotImplementedError(f"Ergo rope_type {rp['rope_type']!r}")
            self.rope_theta = rp.get("rope_theta", self.rope_theta)
        if self.moe_routing_method != "sigmoid_topk":
            raise NotImplementedError(f"routing {self.moe_routing_method!r}")
        if self.moe_latent_size:
            raise NotImplementedError("moe_latent_size > 0")
        if self.tie_word_embeddings:
            raise NotImplementedError("tied embeddings")


def _rms_norm(x, weight, eps):
    """RMSNorm computed in float32, returned in the input dtype (ErgoRMSNorm)."""
    w = None if weight is None else weight.astype(mx.float32)
    return mx.fast.rms_norm(x.astype(mx.float32), w, eps).astype(x.dtype)


def relu2(x):
    return mx.square(nn.relu(x))


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return _rms_norm(x, self.weight, self.eps)


class ResidualGate(nn.Module):
    """branch * sigmoid(w) + residual * sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2)"""

    def __init__(self, dims: int):
        super().__init__()
        self.weight = mx.zeros((dims,))

    def __call__(self, branch, residual):
        w = self.weight.astype(mx.float32)
        g = mx.sigmoid(w)
        r = mx.sqrt(1.0 + g) * mx.exp(-0.5 * nn.softplus(w))
        return g * branch + r * residual


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = hd = args.head_dim
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"
        self.scale = hd**-0.5

        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(self.n_heads * hd, args.hidden_size, bias=False)
        self.q_norm = RMSNorm(hd, args.rms_norm_eps)
        self.k_norm = RMSNorm(hd, args.rms_norm_eps)

        # Sliding layers use interleaved-pair RoPE; full-attention layers use none.
        if self.is_sliding:
            self.rope = nn.RoPE(hd, traditional=True, base=args.rope_theta)
        self.qk_scale = (
            args.global_attention_scale**0.5
            if not self.is_sliding and args.global_attention_scale is not None
            else None
        )

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, -1))
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, -1))
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))

        if self.is_sliding:
            offset = cache.offset if cache is not None else 0
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
        if self.qk_scale is not None:
            s = mx.array(self.qk_scale, dtype=q.dtype)
            q, k = q * s, k * s

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class DenseMLP(nn.Module):
    def __init__(self, dims: int, hidden: int):
        super().__init__()
        self.up_proj = nn.Linear(dims, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dims, bias=False)

    def __call__(self, x):
        return self.down_proj(relu2(self.up_proj(x)))


class SharedExpert(DenseMLP):
    def __init__(self, args: ModelArgs):
        super().__init__(args.hidden_size, args.shared_intermediate_size)
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, x):
        return self.norm(super().__call__(x))


class Router(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.linear = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.e_score_correction_bias = mx.zeros((args.num_experts,))
        self.top_k = args.num_experts_per_tok
        self.scaling = args.moe_routed_scaling_factor

    def __call__(self, x):
        # fp32 logits, sigmoid scores; bias only affects which experts are picked
        logits = x.astype(mx.float32) @ self.linear.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        biased = scores + self.e_score_correction_bias.astype(mx.float32)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k])
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (w.sum(axis=-1, keepdims=True) + 1e-20) * self.scaling
        return inds, w


class ExpertNorm(nn.Module):
    """One learned RMSNorm scale per expert, applied to that expert's output."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.weight = mx.ones((args.num_experts, args.hidden_size))
        self.eps = args.rms_norm_eps

    def __call__(self, y, inds):
        n = mx.fast.rms_norm(y.astype(mx.float32), None, self.eps)
        return (n * self.weight[inds].astype(mx.float32)).astype(y.dtype)


class Experts(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        h, i, e = args.hidden_size, args.moe_intermediate_size, args.num_experts
        self.up_proj = SwitchLinear(h, i, e, bias=False)
        self.down_proj = SwitchLinear(i, h, e, bias=False)
        self.post_expert_norm = (
            ExpertNorm(args) if args.moe_expert_output_rms_norm else None
        )

    def __call__(self, x, inds):
        # x: [..., H], inds: [..., k] -> per-route outputs [..., k, H]
        x = mx.expand_dims(x, (-2, -3))
        do_sort = inds.size >= 64
        idx, inv = inds, None
        if do_sort:
            x, idx, inv = _gather_sort(x, inds)
        y = self.up_proj(x, idx, sorted_indices=do_sort)
        y = self.down_proj(relu2(y), idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv, inds.shape)
        y = y.squeeze(-2)
        if self.post_expert_norm is not None:
            y = self.post_expert_norm(y, inds)
        return y


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = Router(args)
        self.experts = Experts(args)
        self.shared_experts = SharedExpert(args)

    def __call__(self, x):
        inds, w = self.gate(x)
        w = w.astype(x.dtype).astype(
            mx.float32
        )  # transformers rounds weights to branch dtype
        y = self.experts(x, inds)
        y = (y * w[..., None]).sum(axis=-2).astype(x.dtype)
        return y + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.branch_dtype = _DTYPES.get(args.torch_dtype, mx.bfloat16)
        self.self_attn = Attention(args, layer_idx)
        self.mlp = (
            DenseMLP(args.hidden_size, args.first_dense_intermediate_size)
            if args.mlp_layer_types[layer_idx] == "dense"
            else MoE(args)
        )
        eps = args.rms_norm_eps
        self.input_layernorm = RMSNorm(args.hidden_size, eps)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, eps)
        self.pre_feedforward_layernorm = RMSNorm(args.hidden_size, eps)
        self.post_feedforward_layernorm = RMSNorm(args.hidden_size, eps)
        self.attention_residual_gate = ResidualGate(args.hidden_size)
        self.feedforward_residual_gate = ResidualGate(args.hidden_size)

    def __call__(self, x, mask=None, cache=None):
        # The residual stream stays float32; branches run in the checkpoint dtype.
        h = self.input_layernorm(x).astype(self.branch_dtype)
        h = self.self_attn(h, mask, cache)
        h = self.post_attention_layernorm(h.astype(mx.float32))
        x = self.attention_residual_gate(h, x)

        h = self.pre_feedforward_layernorm(x).astype(self.branch_dtype)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h.astype(mx.float32))
        return self.feedforward_residual_gate(h, x)


class ErgoModel(PipelineMixin, nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )
        h = h.astype(mx.float32)
        layers = self.pipeline_layers
        if cache is None:
            cache = [None] * len(layers)

        masks = {}
        for l, c in zip(layers, cache):
            sliding = l.self_attn.is_sliding
            if sliding not in masks:
                masks[sliding] = create_attention_mask(
                    h, c, window_size=self.args.sliding_window if sliding else None
                )

        rank, size = self.pipeline_rank, self.pipeline_size
        if rank < size - 1:
            h = mx.distributed.recv_like(h, rank + 1)
        for l, c in zip(layers, cache):
            h = l(h, masks[l.self_attn.is_sliding], c)
        if rank != 0:
            h = mx.distributed.send(h, (rank - 1) % size)
            if cache[-1] is not None:
                cache[-1].keys = mx.depends(cache[-1].keys, h)
        if size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]
        return self.norm(h)


# Raw Amazon checkpoint names -> MLX names (mirrors transformers' conversion_mapping)
_RAW_RENAMES = [
    (r"^tok_embeddings\.", "model.embed_tokens."),
    (r"^norm\.", "model.norm."),
    (r"^output\.", "lm_head."),
    (r"^layers\.", "model.layers."),
    (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.post_attention_norm\.", ".post_attention_layernorm."),
    (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    (r"\.post_attention_residual\.scale$", ".attention_residual_gate.weight"),
    (r"\.post_ffn_residual\.scale$", ".feedforward_residual_gate.weight"),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
    (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
    (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    (r"\.feed_forward\.up\.", ".mlp.up_proj."),
    (r"\.feed_forward\.down\.", ".mlp.down_proj."),
    (r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.weight"),
    (r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction_bias"),
    (r"\.feed_forward\.up_proj_scale$", ".mlp.experts.up_proj.scales"),
    (r"\.feed_forward\.down_proj_scale$", ".mlp.experts.down_proj.scales"),
    (r"\.feed_forward\.up_proj$", ".mlp.experts.up_proj"),
    (r"\.feed_forward\.down_proj$", ".mlp.experts.down_proj"),
    (
        r"\.feed_forward\.expert_output_norm\.scale$",
        ".mlp.experts.post_expert_norm.weight",
    ),
    (r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.weight"),
    (r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.weight"),
    (
        r"\.feed_forward\.shared_expert_output_norm\.scale$",
        ".mlp.shared_experts.norm.weight",
    ),
]
# Stored as (in_features, out_features) in the raw checkpoint
_RAW_TRANSPOSED = (
    "feed_forward.gate_kernel",
    "feed_forward.shared_up_proj",
    "feed_forward.shared_down_proj",
)


def sanitize_weights(weights: dict, args: ModelArgs) -> dict:
    """Map any supported checkpoint layout to this module's parameter names.

    Works on one shard at a time (it never needs tensors from other shards) and
    is idempotent on already-converted weights.
    """
    out = {}
    q_rows = args.num_attention_heads * args.head_dim
    kv_rows = args.num_key_value_heads * args.head_dim
    for k, v in weights.items():
        if "rotary_emb" in k:
            continue
        if not k.startswith(("model.", "lm_head.")):  # raw Amazon layout
            if k.endswith(_RAW_TRANSPOSED):
                v = v.T
            for pat, rep in _RAW_RENAMES:
                k = re.sub(pat, rep, k)
        if k.endswith("self_attn.qkv_proj.weight"):
            p = k[: -len("qkv_proj.weight")]
            out[p + "q_proj.weight"] = v[:q_rows]
            out[p + "k_proj.weight"] = v[q_rows : q_rows + kv_rows]
            out[p + "v_proj.weight"] = v[q_rows + kv_rows :]
            continue
        if k.endswith(("mlp.experts.up_proj", "mlp.experts.down_proj")):
            if v.dtype == mx.uint8:
                # MXFP4 blocks [E, out, in/2] -> MLX packed uint32 [E, out, in/8]
                v = v.view(mx.uint32)
            else:
                # dense experts are stored [E, in, out]; SwitchLinear wants [E, out, in]
                v = v.swapaxes(-1, -2)
            k = k + ".weight"
        out[k] = v
    return out


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ErgoModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self._branch_dtype = _DTYPES.get(args.torch_dtype, mx.bfloat16)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache, input_embeddings)
        return self.lm_head(h.astype(self._branch_dtype))

    def sanitize(self, weights):
        return sanitize_weights(weights, self.args)

    @property
    def layers(self):
        return self.model.pipeline_layers

    def make_cache(self):
        return [
            RotatingKVCache(max_size=self.args.sliding_window)
            if l.self_attn.is_sliding
            else KVCache()
            for l in self.layers
        ]

    @property
    def cast_predicate(self):
        # Parameters transformers keeps in float32
        keep = (
            "norm",
            "residual_gate",
            "gate.linear",
            "e_score_correction_bias",
            "embed_tokens",
        )

        def predicate(k):
            return not any(s in k for s in keep)

        return predicate

    @property
    def quant_predicate(self):
        # Router and norms stay unquantized if someone requantizes the model
        def predicate(path, module):
            return not path.endswith("mlp.gate.linear")

        return predicate
