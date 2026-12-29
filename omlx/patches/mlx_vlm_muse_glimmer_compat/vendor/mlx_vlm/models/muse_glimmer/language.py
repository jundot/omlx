import copy
import math
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
)

# oMLX: the pinned mlx-vlm's rope_utils has no initialize_rope (only MRoPE
# machinery); source it from mlx-lm, whose signature matches upstream usage.
from mlx_lm.models import cache as lm_cache
from mlx_lm.models.rope_utils import initialize_rope

from omlx.affine4 import Affine4KVCache
from omlx.custom_kernels import nax_skinny_qmm
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.patches.mlx_vlm_muse_glimmer_compat import norm_kernels, span_attention
from omlx.patches.qwen35_deferred_realign import tails
from omlx.patches.qwen35_verify_qmm import _is_armed as is_verify_armed
from omlx.patches.qwen35_verify_qmm import is_row_exact_armed, project
from omlx.patches.qwen35_verify_sdpa_split import _chunked_causal_sdpa

from .config import TextConfig

# mlx: the split SDPA kernel takes at most 8 query rows and no mask or window.
_SPLIT_ROWS = 8
_MAX_VERIFY_ROWS = 32
_FLUSH_AFTER = (1, 9)


def _row_spans(caches, length: int):
    cache = caches[0]
    if not all(
        isinstance(
            c,
            (
                BatchKVCache,
                BatchRotatingKVCache,
                lm_cache.BatchKVCache,
                lm_cache.BatchRotatingKVCache,
            ),
        )
        for c in caches
    ):
        return None
    starts = cache.left_padding.tolist()
    if not hasattr(cache, "max_size"):
        behind = tails(cache) or [0] * len(starts)
        return [
            (start, cache._idx - tail + length) for start, tail in zip(starts, behind)
        ]
    if length == 1:
        if not cache.rotated and cache._idx < cache.max_size:
            return [(start, cache._idx + 1) for start in starts]
        oversize = max(0, cache.keys.shape[2] - cache.max_size)
        whole = all(start <= oversize + 1 for start in starts)
        return [(0, cache.max_size)] * len(starts) if whole else None
    width = cache.keys.shape[2] if cache.rotated else cache._idx
    dropped = max(0, width - cache.max_size + 1)
    end = width - dropped + length
    return [(max(0, start - dropped), end) for start in starts]


def _causal_sdpa(queries, keys, values, scale, window):
    if queries.shape[2] > _MAX_VERIFY_ROWS or keys.shape[2] > (window or math.inf):
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask="causal", window_size=window or -1
        )
    return _chunked_causal_sdpa(queries, keys, values, scale, _SPLIT_ROWS)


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
    plain = isinstance(keys, mx.array) and (
        isinstance(mask, str) or (sliding_window and mask is None)
    )
    if (isinstance(mask, list) or (plain and queries.shape[2] > 1)) and (
        span_attention.fits(queries, keys, sliding_window)
    ):
        whole = ((0, keys.shape[2]),) * queries.shape[0]
        rows = whole if plain else tuple(mask)
        spans = span_attention.query_spans(rows, queries.shape[2], sliding_window)
        return span_attention.span_attention(queries, keys, values, scale, spans)
    if isinstance(mask, list):
        rows = [
            _causal_sdpa(
                queries[row : row + 1],
                keys[row : row + 1, :, start:end],
                values[row : row + 1, :, start:end],
                scale,
                sliding_window,
            )
            for row, (start, end) in enumerate(mask)
        ]
        return mx.concatenate(rows)
    if plain:
        return _causal_sdpa(queries, keys, values, scale, sliding_window)
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )


@mx.compile
def _centered_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    dtype = x.dtype
    x = x.astype(mx.float32)
    variance = mx.mean(mx.square(x), axis=-1, keepdims=True)
    x = x * mx.rsqrt(variance + eps)
    x = x * (1.0 + weight.astype(mx.float32))
    return x.astype(dtype)


@mx.compile
def _prepare_mlp_input(
    residual: mx.array,
    attention_output: mx.array,
    post_attention_weight: mx.array,
    pre_feedforward_weight: mx.array,
    post_attention_eps: float,
    pre_feedforward_eps: float,
) -> tuple[mx.array, mx.array]:
    hidden_states = residual + _centered_rms_norm(
        attention_output,
        post_attention_weight,
        post_attention_eps,
    )
    mlp_input = _centered_rms_norm(
        hidden_states,
        pre_feedforward_weight,
        pre_feedforward_eps,
    )
    return hidden_states, mlp_input


@mx.compile
def _finish_mlp(
    residual: mx.array,
    mlp_output: mx.array,
    post_feedforward_weight: mx.array,
    post_feedforward_eps: float,
) -> mx.array:
    return residual + _centered_rms_norm(
        mlp_output,
        post_feedforward_weight,
        post_feedforward_eps,
    )


@mx.compile
def _rescale(x: mx.array, factor: float) -> mx.array:
    return (x.astype(mx.float32) * factor).astype(x.dtype)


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
        if norm_kernels.fits(x):
            return norm_kernels.norm_add_norm(None, x, self)
        return _centered_rms_norm(x, self.weight, self.eps)


class _TiledProjection(nn.Module):
    def __init__(self, layer):
        super().__init__()
        arrays = nax_skinny_qmm.interleave_q4(layer.weight, layer.scales, layer.biases)
        self.codes, self.scales, self.biases = arrays
        # Keep only the module metadata. Other owners of a shared linear must
        # still see the original tensors until their references are released.
        layer = copy.copy(layer)
        del layer.weight, layer.scales, layer.biases
        self.freeze()

        def restore(codes, scales, biases):
            arrays = nax_skinny_qmm.restore_q4(codes, scales, biases)
            layer.weight, layer.scales, layer.biases = arrays
            return layer

        self.restore = restore

    def __call__(self, x):
        rows = x.reshape(-1, x.shape[-1])
        weights = (self.codes, self.scales, self.biases)
        out = nax_skinny_qmm.interleaved_qmm(rows, weights)
        return out.reshape(*x.shape[:-1], -1)


class MLP(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    _tiled_dtype = None

    def _layout(self, tiled, dtype):
        pending = []
        for name in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(self, name)
            if tiled and (
                type(layer) is nn.QuantizedLinear
                and layer.bits == 4
                and layer.scales.shape[0] >= 512
                and layer.scales.shape[0] % 64 == 0
                and layer.weight.shape[1] >= 128
                and layer.weight.shape[1] % 64 == 0
                and nax_skinny_qmm.reads(layer, dtype, 128)
            ):
                layer = _TiledProjection(layer)
            elif not tiled and isinstance(layer, _TiledProjection):
                layer = layer.restore(layer.codes, layer.scales, layer.biases)
            else:
                continue
            pending.append(layer.parameters())
            setattr(self, name, layer)
        # Finish one layer before the next can allocate another layout.
        if pending:
            mx.eval(pending)
        self._tiled_dtype = dtype if tiled else None

    def __call__(self, x: mx.array) -> mx.array:
        rows = x.size // x.shape[-1]
        tiled = (
            x.ndim == 3
            and x.dtype in (mx.bfloat16, mx.float16)
            and not is_row_exact_armed()
            and (
                (self._tiled_dtype is not None and (rows in (1, 2) or 6 <= rows <= 32))
                or (x.shape[0] > 1 and 17 <= rows <= 32 and is_verify_armed())
            )
            and is_nax_available()
        )
        if self._tiled_dtype is not None and (not tiled or self._tiled_dtype != x.dtype):
            self._layout(False, x.dtype)
        if tiled and self._tiled_dtype is None:
            self._layout(True, x.dtype)
        gate, up = project(x, self.gate_proj, self.up_proj)
        return project(swiglu(gate, up), self.down_proj)[0]


class Attention(nn.Module):
    def __init__(self, args: TextConfig, layer_idx: int):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor
        self.use_rope = bool(args.layer_rope_theta[layer_idx])
        self.rope_base = args.layer_rope_theta[layer_idx] or None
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
        layout = packed_rows.current()
        if layout is not None:
            return self._packed(x, mask, cache, layout)
        batch, length, _ = x.shape
        queries, keys, values, gate = project(
            x, self.q_proj, self.k_proj, self.v_proj, self.gate_proj
        )
        values = values.reshape(batch, length, self.n_kv_heads, self.head_dim)
        values = values.transpose(0, 2, 1, 3)
        offset = cache.offset if self.use_rope and cache is not None else 0
        if (
            batch > 1
            and 1 < length <= _MAX_VERIFY_ROWS
            and self.head_dim == 128
            and queries.dtype in (mx.bfloat16, mx.float16)
            and is_verify_armed()
            and span_attention.available()
            and (
                not self.use_rope
                or (
                    isinstance(offset, mx.array)
                    and offset.shape == (batch,)
                    and offset.dtype == mx.int32
                )
            )
        ):
            queries, keys = norm_kernels.queries_keys(
                queries,
                keys,
                (self.n_heads, self.n_kv_heads),
                self.qk_norm.eps,
                self.qk_scale_factor,
                offset if self.use_rope else None,
                self.rope_base,
            )
            keys = keys.reshape(batch, length, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        else:
            queries = queries.reshape(batch, length, self.n_heads, self.head_dim)
            keys = keys.reshape(batch, length, self.n_kv_heads, self.head_dim)
            queries = _rescale(self.qk_norm(queries), self.qk_scale_factor)
            queries = queries.transpose(0, 2, 1, 3)
            keys = self.qk_norm(keys).transpose(0, 2, 1, 3)
            if self.use_rope:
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
        return project(output * mx.sigmoid(gate), self.o_proj)[0]

    def _packed(self, x: mx.array, spans: mx.array, cache: Any, layout: Any):
        rows = layout.total
        queries, keys, values, gate = project(
            x, self.q_proj, self.k_proj, self.v_proj, self.gate_proj
        )
        queries, keys = norm_kernels.queries_keys(
            queries.squeeze(0),
            keys.squeeze(0),
            (self.n_heads, self.n_kv_heads),
            self.qk_norm.eps,
            self.qk_scale_factor,
            layout.positions,
            self.rope_base,
        )
        values = values.reshape(rows, self.n_kv_heads, self.head_dim)
        keys, values = cache.append_rows(keys, values, layout)
        plain = isinstance(keys, mx.array)
        if plain and span_attention.reads(queries, keys):
            output = span_attention.span_attention(
                queries, keys, values, self.scale, spans, layout.leads, gate
            )
            return project(output, self.o_proj)[0]
        queries = queries.transpose(2, 1, 0, 3)
        if plain:
            output = mx.fast.scaled_dot_product_attention(
                queries,
                keys[layout.request],
                values[layout.request],
                scale=self.scale,
                mask=layout.seen(spans, keys.shape[2])[:, None, None],
            )
        else:
            output = cache.attend_rows(queries, keys, values, self.scale, spans, layout)
        output = output.transpose(2, 0, 1, 3).reshape(1, rows, -1)
        return project(output * mx.sigmoid(gate), self.o_proj)[0]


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
        if norm_kernels.fits(x):
            residual, mlp_input = norm_kernels.norm_add_norm(
                residual,
                x,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
            )
            return norm_kernels.norm_add_norm(
                residual, self.mlp(mlp_input), self.post_feedforward_layernorm
            )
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

    def _packed_spans(self, cache, layout):
        offsets = mx.array(cache[0].offset).reshape(-1)
        layout.positions = offsets[layout.request] + layout.depth
        bounds = [layer_cache.open_rows(layout.cap) for layer_cache in cache]
        full_mask = layout.spans(*bounds[self.full_attention_idx], None)
        if self.sliding_attention_idx is None:
            return full_mask, None
        sliding = bounds[self.sliding_attention_idx]
        return full_mask, layout.spans(*sliding, self.sliding_window)

    def _masks(self, hidden_states, cache, verify):
        length = hidden_states.shape[1]
        full_mask = create_attention_mask(hidden_states, cache[self.full_attention_idx])
        sliding_mask = None
        if self.sliding_attention_idx is not None:
            sliding_cache = cache[self.sliding_attention_idx]
            if not isinstance(sliding_cache, RotatingKVCache):
                sliding_mask = create_attention_mask(
                    hidden_states, sliding_cache, window_size=self.sliding_window
                )

        if verify and (length > 1 or span_attention.available()):
            sliding = [c for c, layer in zip(cache, self.layers) if layer.is_sliding]
            full = [c for c, layer in zip(cache, self.layers) if not layer.is_sliding]
            full_mask = _row_spans(full, length) or full_mask
            if sliding:
                sliding_mask = _row_spans(sliding, length) or sliding_mask
        return full_mask, sliding_mask

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        hidden_states = inputs_embeds
        if hidden_states is None:
            hidden_states = self.embed_norm(self.embed_tokens(inputs))
        layout = packed_rows.current()
        if layout is not None:
            hidden_states = layout.pack(hidden_states)[None]
        elif self._is_lone_chain(hidden_states, cache):
            return self._run_lone_chain(hidden_states, cache)
        return self._run_layers(hidden_states, cache, layout)

    def _is_lone_chain(self, hidden_states, cache) -> bool:
        batch, length, _ = hidden_states.shape
        return (
            cache is not None
            and batch == 1
            and 1 < length <= _MAX_VERIFY_ROWS
            and is_verify_armed()
            and LanguageModel.packs_rows(cache)
            and self.takes_spans()
        )

    def takes_spans(self) -> bool:
        """Whether this GPU runs the span kernels on the model's attention."""
        return span_attention.takes(
            self.args.num_attention_heads,
            self.args.num_key_value_heads,
            self.args.head_dim,
            self.norm.weight.dtype,
        )

    def _run_lone_chain(self, hidden_states, cache) -> mx.array:
        length = hidden_states.shape[1]
        depth = mx.arange(length, dtype=mx.int32)
        layout = packed_rows.RowLayout(mx.zeros_like(depth), depth, 1, length)
        with packed_rows.window(layout):
            hidden_states = self._run_layers(hidden_states, cache, layout)
        for layer_cache in cache:
            layer_cache.commit_rows([length])
        return hidden_states

    def _run_layers(self, hidden_states, cache, layout) -> mx.array:
        length = hidden_states.shape[1]
        flush = cache is not None
        verify = flush and length <= _MAX_VERIFY_ROWS
        if cache is None:
            cache = [None] * len(self.layers)

        if layout is not None:
            full_mask, sliding_mask = self._packed_spans(cache, layout)
        else:
            full_mask, sliding_mask = self._masks(hidden_states, cache, verify)

        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            mask = sliding_mask if layer.is_sliding else full_mask
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
            if flush and index in _FLUSH_AFTER:
                mx.async_eval(hidden_states)
        return self.norm(hidden_states)


class LanguageModel(nn.Module):
    _omlx_mtp_max_verify_rows = _MAX_VERIFY_ROWS
    _omlx_mtp_wide_copy_rows = _MAX_VERIFY_ROWS
    prefills_last_token = True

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
        logits_to_keep: int = 0,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        hidden_states = self.model(inputs, cache=cache, inputs_embeds=inputs_embeds)
        hidden_states = hidden_states[:, -logits_to_keep:]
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

    @staticmethod
    def packs_rows(cache) -> bool:
        """Whether a verify may give each request its own number of rows."""
        return all(
            hasattr(type(layer), "open_rows")
            and (not isinstance(layer, Affine4KVCache) or layer.attends_rows())
            for layer in cache
        )

    def takes_trees(self, cache) -> bool:
        """Whether a verify step may hold draft trees."""
        return self.packs_rows(cache) and self.model.takes_spans()

    def make_cache(self):
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window)
                if layer.is_sliding
                else KVCache()
            )
            for layer in self.layers
        ]
