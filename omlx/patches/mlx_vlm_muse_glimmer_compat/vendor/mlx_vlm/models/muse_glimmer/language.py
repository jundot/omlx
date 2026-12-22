from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..cache import KVCache, RotatingKVCache

# oMLX: the pinned mlx-vlm's rope_utils has no initialize_rope (only MRoPE
# machinery); source it from mlx-lm, whose signature matches upstream usage.
from mlx_lm.models.rope_utils import initialize_rope

from omlx.patches.qwen35_verify_sdpa_split import _chunked_causal_sdpa

from .config import TextConfig

# mlx: the split SDPA kernel takes at most 8 query rows and no mask or window.
_SPLIT_ROWS = 8
_MAX_VERIFY_ROWS = 16


def _attention_sdpa(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    cache: Optional[Any],
    scale: float,
    mask: Optional[mx.array],
    sliding_window: Optional[int],
) -> mx.array:
    if sliding_window and mask is None and not isinstance(keys, tuple):
        return mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask="causal",
            window_size=sliding_window,
        )
    if (
        _SPLIT_ROWS < queries.shape[2] <= _MAX_VERIFY_ROWS
        and isinstance(mask, str)
        and isinstance(keys, mx.array)
    ):
        return _chunked_causal_sdpa(queries, keys, values, scale, _SPLIT_ROWS)
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )


@mx.compile
def _centered_rms_norm_ref(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dtype = x.dtype
    x = x.astype(mx.float32)
    variance = mx.mean(mx.square(x), axis=-1, keepdims=True)
    x = x * mx.rsqrt(variance + eps)
    x = x * (1.0 + weight.astype(mx.float32))
    return x.astype(dtype)


_RMS_REDUCE_HEADER = r"""
inline float tg_sum_f32(float v, threadgroup float* shared, uint tid, uint nt) {
    v = simd_sum(v);
    uint sg = tid >> 5;
    uint sl = tid & 31;
    if (sl == 0) shared[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = sl < (nt >> 5) ? shared[sl] : 0.0f;
        s = simd_sum(s);
        if (sl == 0) shared[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return shared[0];
}
"""

_CENTERED_RMS_KERNELS: dict[str, Any] = {}
_PREP_MLP_KERNELS: dict[str, Any] = {}
_FINISH_MLP_KERNELS: dict[str, Any] = {}
_QK_SCALE_NORM_KERNELS: dict[str, Any] = {}


def _get_norm_tg(dim: int) -> int:
    return 256 if dim >= 256 else 32


def _make_centered_rms_kernel(tname: str):
    k = _CENTERED_RMS_KERNELS.get(tname)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"muse_centered_rms_{tname}",
            input_names=["x", "w", "params"],
            output_names=["out"],
            header=_RMS_REDUCE_HEADER,
            source=f"""
                const uint K = uint(params[0]);
                const float eps = params[1];
                uint row = threadgroup_position_in_grid.x;
                uint tid = thread_index_in_threadgroup;
                uint nt = threads_per_threadgroup.x;
                uint offset = row * K;
                threadgroup float shared[32];
                float sum_sq = 0.0f;
                for (uint i = tid; i < K; i += nt) {{
                    float v = float(x[offset + i]);
                    sum_sq += v * v;
                }}
                float inv_rms = metal::rsqrt(tg_sum_f32(sum_sq, shared, tid, nt) / float(K) + eps);
                for (uint i = tid; i < K; i += nt) {{
                    out[offset + i] = {tname}(float(x[offset + i]) * inv_rms * (1.0f + float(w[i])));
                }}
            """,
        )
        _CENTERED_RMS_KERNELS[tname] = k
    return k


def _make_prep_mlp_kernel(tname: str):
    k = _PREP_MLP_KERNELS.get(tname)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"muse_prep_mlp_{tname}",
            input_names=["res", "ao", "pw", "prew", "params"],
            output_names=["hs", "mi"],
            header=_RMS_REDUCE_HEADER,
            source=f"""
                const uint K = uint(params[0]);
                const float eps1 = params[1];
                const float eps2 = params[2];
                uint row = threadgroup_position_in_grid.x;
                uint tid = thread_index_in_threadgroup;
                uint nt = threads_per_threadgroup.x;
                uint offset = row * K;
                threadgroup float shared[32];
                float sum_sq1 = 0.0f;
                for (uint i = tid; i < K; i += nt) {{
                    float v = float(ao[offset + i]);
                    sum_sq1 += v * v;
                }}
                float inv_rms1 = metal::rsqrt(tg_sum_f32(sum_sq1, shared, tid, nt) / float(K) + eps1);
                float sum_sq2 = 0.0f;
                for (uint i = tid; i < K; i += nt) {{
                    float normed = float(ao[offset + i]) * inv_rms1 * (1.0f + float(pw[i]));
                    {tname} h = res[offset + i] + {tname}(normed);
                    hs[offset + i] = h;
                    float hf = float(h);
                    sum_sq2 += hf * hf;
                }}
                float inv_rms2 = metal::rsqrt(tg_sum_f32(sum_sq2, shared, tid, nt) / float(K) + eps2);
                for (uint i = tid; i < K; i += nt) {{
                    mi[offset + i] = {tname}(float(hs[offset + i]) * inv_rms2 * (1.0f + float(prew[i])));
                }}
            """,
        )
        _PREP_MLP_KERNELS[tname] = k
    return k


def _make_finish_mlp_kernel(tname: str):
    k = _FINISH_MLP_KERNELS.get(tname)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"muse_finish_mlp_{tname}",
            input_names=["res", "mo", "w", "params"],
            output_names=["out"],
            header=_RMS_REDUCE_HEADER,
            source=f"""
                const uint K = uint(params[0]);
                const float eps = params[1];
                uint row = threadgroup_position_in_grid.x;
                uint tid = thread_index_in_threadgroup;
                uint nt = threads_per_threadgroup.x;
                uint offset = row * K;
                threadgroup float shared[32];
                float sum_sq = 0.0f;
                for (uint i = tid; i < K; i += nt) {{
                    float v = float(mo[offset + i]);
                    sum_sq += v * v;
                }}
                float inv_rms = metal::rsqrt(tg_sum_f32(sum_sq, shared, tid, nt) / float(K) + eps);
                for (uint i = tid; i < K; i += nt) {{
                    float normed = float(mo[offset + i]) * inv_rms * (1.0f + float(w[i]));
                    out[offset + i] = res[offset + i] + {tname}(normed);
                }}
            """,
        )
        _FINISH_MLP_KERNELS[tname] = k
    return k


def _make_qk_scale_norm_kernel(tname: str):
    k = _QK_SCALE_NORM_KERNELS.get(tname)
    if k is None:
        k = mx.fast.metal_kernel(
            name=f"muse_qk_scale_norm_{tname}",
            input_names=["x", "params"],
            output_names=["out"],
            header=_RMS_REDUCE_HEADER,
            source=f"""
                const uint K = uint(params[0]);
                const float eps = params[1];
                const float qscale = params[2];
                uint row = threadgroup_position_in_grid.x;
                uint tid = thread_index_in_threadgroup;
                uint nt = threads_per_threadgroup.x;
                uint offset = row * K;
                threadgroup float shared[32];
                float sum_sq = 0.0f;
                for (uint i = tid; i < K; i += nt) {{
                    float v = float(x[offset + i]);
                    sum_sq += v * v;
                }}
                float inv_rms = metal::rsqrt(tg_sum_f32(sum_sq, shared, tid, nt) / float(K) + eps);
                for (uint i = tid; i < K; i += nt) {{
                    out[offset + i] = {tname}(float(x[offset + i]) * inv_rms * qscale);
                }}
            """,
        )
        _QK_SCALE_NORM_KERNELS[tname] = k
    return k


def _metal_tname(dtype: mx.Dtype) -> str | None:
    if dtype == mx.bfloat16:
        return "bfloat16_t"
    if dtype == mx.float16:
        return "float16_t"
    return None


_NORM_PARAMS_CACHE: dict[tuple[float, ...], mx.array] = {}


def _norm_params(*vals: float) -> mx.array:
    key = tuple(float(v) for v in vals)
    arr = _NORM_PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(key, dtype=mx.float32)
        mx.eval(arr)
        _NORM_PARAMS_CACHE[key] = arr
    return arr


_FUSED_NORM_MIN_ROWS = 64


@mx.compile
def _prepare_mlp_input_ref(
    residual: mx.array,
    attention_output: mx.array,
    post_attention_weight: mx.array,
    pre_feedforward_weight: mx.array,
    post_attention_eps: float,
    pre_feedforward_eps: float,
) -> tuple[mx.array, mx.array]:
    hidden_states = residual + _centered_rms_norm_ref(
        attention_output, post_attention_weight, post_attention_eps
    )
    mlp_input = _centered_rms_norm_ref(
        hidden_states, pre_feedforward_weight, pre_feedforward_eps
    )
    return hidden_states, mlp_input


@mx.compile
def _finish_mlp_ref(
    residual: mx.array,
    mlp_output: mx.array,
    post_feedforward_weight: mx.array,
    post_feedforward_eps: float,
) -> mx.array:
    return residual + _centered_rms_norm_ref(
        mlp_output, post_feedforward_weight, post_feedforward_eps
    )


def _centered_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dim = x.shape[-1]
    rows = x.size // dim
    tname = _metal_tname(x.dtype) if mx.default_device() == mx.gpu else None
    if tname is None or weight.dtype != x.dtype or rows < _FUSED_NORM_MIN_ROWS:
        return _centered_rms_norm_ref(x, weight, eps)
    tg = _get_norm_tg(dim)
    out = _make_centered_rms_kernel(tname)(
        inputs=[mx.contiguous(x).reshape(rows, dim), mx.contiguous(weight), _norm_params(dim, eps)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(x.shape)


def _prepare_mlp_input(
    residual: mx.array,
    attention_output: mx.array,
    post_attention_weight: mx.array,
    pre_feedforward_weight: mx.array,
    post_attention_eps: float,
    pre_feedforward_eps: float,
) -> tuple[mx.array, mx.array]:
    dim = residual.shape[-1]
    rows = residual.size // dim
    tname = _metal_tname(residual.dtype) if mx.default_device() == mx.gpu else None
    if (
        tname is None
        or rows < _FUSED_NORM_MIN_ROWS
        or attention_output.dtype != residual.dtype
        or post_attention_weight.dtype != residual.dtype
        or pre_feedforward_weight.dtype != residual.dtype
    ):
        return _prepare_mlp_input_ref(
            residual,
            attention_output,
            post_attention_weight,
            pre_feedforward_weight,
            post_attention_eps,
            pre_feedforward_eps,
        )
    tg = _get_norm_tg(dim)
    hs, mi = _make_prep_mlp_kernel(tname)(
        inputs=[
            mx.contiguous(residual).reshape(rows, dim),
            mx.contiguous(attention_output).reshape(rows, dim),
            mx.contiguous(post_attention_weight),
            mx.contiguous(pre_feedforward_weight),
            _norm_params(dim, post_attention_eps, pre_feedforward_eps),
        ],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, dim), (rows, dim)],
        output_dtypes=[residual.dtype, residual.dtype],
    )
    return hs.reshape(residual.shape), mi.reshape(residual.shape)


def _finish_mlp(
    residual: mx.array,
    mlp_output: mx.array,
    post_feedforward_weight: mx.array,
    post_feedforward_eps: float,
) -> mx.array:
    dim = residual.shape[-1]
    rows = residual.size // dim
    tname = _metal_tname(residual.dtype) if mx.default_device() == mx.gpu else None
    if (
        tname is None
        or rows < _FUSED_NORM_MIN_ROWS
        or mlp_output.dtype != residual.dtype
        or post_feedforward_weight.dtype != residual.dtype
    ):
        return _finish_mlp_ref(
            residual, mlp_output, post_feedforward_weight, post_feedforward_eps
        )
    tg = _get_norm_tg(dim)
    out = _make_finish_mlp_kernel(tname)(
        inputs=[
            mx.contiguous(residual).reshape(rows, dim),
            mx.contiguous(mlp_output).reshape(rows, dim),
            mx.contiguous(post_feedforward_weight),
            _norm_params(dim, post_feedforward_eps),
        ],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[residual.dtype],
    )[0]
    return out.reshape(residual.shape)


def _qk_norm_scaled(x: mx.array, eps: float, scale: float) -> mx.array:
    dim = x.shape[-1]
    rows = x.size // dim
    tokens = x.size // (x.shape[-2] * dim) if x.ndim >= 3 else rows
    tname = _metal_tname(x.dtype) if mx.default_device() == mx.gpu else None
    if tname is None or tokens < _FUSED_NORM_MIN_ROWS:
        return (mx.fast.rms_norm(x, None, eps).astype(mx.float32) * scale).astype(x.dtype)
    tg = _get_norm_tg(dim)
    out = _make_qk_scale_norm_kernel(tname)(
        inputs=[mx.contiguous(x).reshape(rows, dim), _norm_params(dim, eps, scale)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(x.shape)


class RMSNormNoScale(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, None, self.eps)


class CenteredRMSNorm(nn.Module):
    """RMSNorm whose checkpoint scale is centered at zero (effective scale 1+w)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        # Transformers applies the centered scale in FP32 before casting back
        # to the activation dtype. Casting earlier changes BF16 decode choices.
        return _centered_rms_norm(x, self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Attention(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor
        self.use_rope = bool(args.layer_rope_theta[layer_idx])
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = args.sliding_window if self.is_sliding else None

        dim = args.hidden_size
        self.q_proj = nn.Linear(
            dim, self.n_heads * self.head_dim, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, dim, bias=args.attention_bias
        )
        self.qk_norm = RMSNormNoScale(args.rms_norm_eps)

        theta = (
            float(args.layer_rope_theta[layer_idx])
            if self.use_rope
            else float(args.rope_parameters.get("rope_theta", 500000.0))
        )
        self.rope = initialize_rope(
            self.head_dim,
            base=theta,
            traditional=False,
            scaling_config={"rope_type": "default", "rope_theta": theta},
            max_position_embeddings=args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        queries = self.q_proj(x).reshape(batch, length, self.n_heads, self.head_dim)
        keys = self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
        values = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)

        queries = _qk_norm_scaled(queries, self.qk_norm.eps, self.qk_scale_factor)
        queries = queries.transpose(0, 2, 1, 3)
        keys = self.qk_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if self.use_rope:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = _attention_sdpa(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
            sliding_window=self.sliding_window,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        output = output * mx.sigmoid(self.gate_proj(x))
        return self.o_proj(output)


class DecoderLayer(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        residual = x
        x = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        residual, mlp_input = _prepare_mlp_input(
            residual,
            x,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
        return _finish_mlp(
            residual,
            self.mlp(mlp_input),
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )


class TextModel(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = RMSNormNoScale(args.rms_norm_eps)
        self.layers = [DecoderLayer(args, idx) for idx in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layer_types = args.layer_types
        self.sliding_window = args.sliding_window

        self.full_attention_idx = self.layer_types.index("full_attention")
        self.sliding_attention_idx = (
            self.layer_types.index("sliding_attention")
            if "sliding_attention" in self.layer_types
            else None
        )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        hidden_states = inputs_embeds
        if hidden_states is None:
            hidden_states = self.embed_norm(self.embed_tokens(inputs))
        if cache is None:
            cache = [None] * len(self.layers)

        full_mask = create_attention_mask(hidden_states, cache[self.full_attention_idx])
        sliding_mask = None
        if self.sliding_attention_idx is not None:
            sliding_cache = cache[self.sliding_attention_idx]
            if not isinstance(sliding_cache, RotatingKVCache):
                sliding_mask = create_attention_mask(
                    hidden_states, sliding_cache, window_size=self.sliding_window
                )

        for layer, layer_cache in zip(self.layers, cache):
            mask = sliding_mask if layer.is_sliding else full_mask
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
        return self.norm(hidden_states)


class LanguageModel(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = TextModel(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.final_logit_softcapping = args.final_logit_softcapping
        self.output_multiplier = args.output_multiplier

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        hidden_states = self.model(inputs, cache=cache, inputs_embeds=inputs_embeds)
        logits = self.lm_head(hidden_states) * self.output_multiplier
        softcap = self.final_logit_softcapping
        logits = mx.tanh(logits / softcap) * softcap
        return LanguageModelOutput(logits=logits)

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

    def make_cache(self):
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window)
                if layer.is_sliding
                else KVCache()
            )
            for layer in self.layers
        ]
