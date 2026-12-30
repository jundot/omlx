# SPDX-License-Identifier: Apache-2.0
"""Dense Clamped-ReLU2 FFN and Latent Shortcut MoE for Mistral Large 5."""

from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchLinear,
    _scatter_unsort,
)

from ...custom_kernels.quant_matmul import fast as quant_fast
from .. import qwen35_verify_qmm
from ..inkling2.kernels import route_topk
from ..m5_gather_qmm import sorted_gather_qmm_rows
from ..moe_routes import sort_routes
from ..moe_verify_gather import MAX_ROWS, gather_qmv, pair_order, supported
from . import prefill_m3
from .config import TextConfig
from .kernels import (
    A8_CALL,
    a8_or_none,
    clamped_relu2_fast,
    decode_exact_linear,
    mxfp4_relu2,
    mxfp4_w2_weighted_sum,
    project,
    wide_read_rms_norm,
    wide_write,
)


def clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    """Apply Mistral Large 5 tanh-clamped squared ReLU activation."""
    return clamped_relu2_fast(x, clamp_scale)


@partial(mx.compile, shapeless=True)
def _route_scores(
    logits: mx.array, bias: mx.array | None, sigmoid: bool, bias_on_logits: bool
) -> tuple[mx.array, mx.array]:
    logits = logits.astype(mx.float32)
    scores = mx.sigmoid(logits) if sigmoid else mx.softmax(logits, axis=-1)
    if bias is None:
        return scores, -scores
    keys = (logits if bias_on_logits else scores) + bias.astype(mx.float32)
    return scores, -keys


@partial(mx.compile, shapeless=True)
def _scale_route_weights(weights: mx.array, scale: float, renorm: bool) -> mx.array:
    if renorm:
        weights = weights / mx.maximum(mx.sum(weights, axis=-1, keepdims=True), 1e-20)
    return weights * scale


@partial(mx.compile, shapeless=True)
def _combine_experts(expert_outs: mx.array, scores: mx.array) -> mx.array:
    return mx.sum(expert_outs * scores[..., None].astype(expert_outs.dtype), axis=-2)


def _sort_experts(indices):
    return indices.size >= 64 or indices.shape[-2] > 2


def _can_sum_routes(y, indices):
    return (
        y.dtype in (mx.bfloat16, mx.float16)
        and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
    )


def _expert_output(y, inv_order, indices, scores, weighted_sum):
    if inv_order is not None:
        if weighted_sum and _can_sum_routes(y, indices):
            return quant_fast.moe_weighted_sum(y, inv_order, scores)
        y = _scatter_unsort(y, inv_order, indices.shape)
    y = y.squeeze(-2)
    if weighted_sum:
        return _combine_experts(y, scores)
    return y


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward network with tanh-clamped squared ReLU."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, clamp_scale: float
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        ane_ffn = self.__dict__.get("_omlx_ane_ffn_state")
        if (
            ane_ffn is not None
            and not self.training
            and x.ndim == 3
            and x.shape[0] == 1
            and ane_ffn.accepts(int(x.shape[1]))
            and not qwen35_verify_qmm.is_row_exact_armed()
        ):
            return ane_ffn.forward(x, self.clamp_scale)
        if (
            prefill_m3.eligible(x)
            and not hasattr(self.w1, A8_CALL)
            and not hasattr(self.w2, A8_CALL)
        ):
            y = prefill_m3.feed_forward(self, x)
            if y is not None:
                return y
        h = clamped_relu2(project(self.w1, x), self.clamp_scale)
        return project(self.w2, h)


def _can_fuse_relu2(x, indices, weight, scales, qparams):
    return (
        x.ndim == 5
        and 1 <= x.shape[0] * x.shape[1] <= 16
        and x.shape[2:] == (1, 1, 768)
        and x.dtype == mx.bfloat16
        and indices.shape == (*x.shape[:2], 10)
        and qparams == (32, 4, "mxfp4")
        and weight.shape[1:] == (4096, 96)
        and scales.shape == (weight.shape[0], 4096, 24)
        and scales.dtype == mx.uint8
        and weight.dtype == mx.uint32
        and mx.default_device() == mx.gpu
    )


class SwitchClampedReLU2MLP(nn.Module):
    """Non-gated switched expert MLP with clamped squared-ReLU activation."""

    offloaded = False

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_scale: float,
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        weighted_sum: bool = False,
    ) -> mx.array:
        inputs = x
        x = mx.expand_dims(x, (-2, -3))
        w = self.w1
        fused = (
            not self.training
            and type(w) is QuantizedSwitchLinear
            and "bias" not in w
            and _can_fuse_relu2(
                x, indices, w.weight, w.scales, (w.group_size, w.bits, w.mode)
            )
        )
        if (
            not fused
            and not self.training
            and 1 < x.shape[0] * x.shape[1] <= MAX_ROWS
            and mx.default_device() == mx.gpu
            and supported(w, x.dtype)
            and supported(self.w2, x.dtype)
        ):
            return self._affine_rows(x, indices, scores if weighted_sum else None)
        do_sort = not fused and _sort_experts(indices)
        idx = indices
        inv_order = None
        h = None
        if do_sort:
            x_tok, row_map, idx, inv_order = sort_routes(x, indices)
            if type(w) is QuantizedSwitchLinear:
                h = a8_or_none(w, x_tok, row_map, idx)
                if h is None and prefill_m3.can_pair_experts(self, inputs, indices):
                    y = prefill_m3.experts(self, x_tok, row_map, idx)
                    return _expert_output(y, inv_order, indices, scores, weighted_sum)
                if h is None:
                    h = sorted_gather_qmm_rows(
                        x_tok,
                        row_map,
                        w.weight,
                        w.scales,
                        w.get("biases"),
                        idx,
                        group_size=w.group_size,
                        bits=w.bits,
                        mode=w.mode,
                    )
            x = x_tok[row_map]
        if fused:
            h = mxfp4_relu2(x, w.weight, w.scales, indices, self.clamp_scale)
            w2 = self.w2
            if (
                weighted_sum
                and type(w2) is QuantizedSwitchLinear
                and w2.mode == "mxfp4"
                and w2.bits == 4
                and w2.group_size == 32
                and w2.weight.shape[1:] == (768, 512)
                and "bias" not in w2
            ):
                return mxfp4_w2_weighted_sum(h, w2.weight, w2.scales, indices, scores)
        else:
            if h is None:
                h = w(x, idx, sorted_indices=do_sort)
            h = clamped_relu2(h, self.clamp_scale)
        y = self.w2(h, idx, sorted_indices=do_sort)
        return _expert_output(y, inv_order, indices, scores, weighted_sum)


    def _affine_rows(self, x, indices, scores):
        routes = indices.reshape(-1)
        order = pair_order(routes)
        h = gather_qmv(
            self.w1, x.reshape(-1, x.shape[-1]), routes, indices.shape[-1], order
        )
        h = clamped_relu2(h, self.clamp_scale)
        y = gather_qmv(self.w2, h, routes, 1, order)
        if scores is None:
            return y.reshape(*indices.shape, -1)
        if _sort_experts(indices) and _can_sum_routes(y, indices):
            identity = mx.arange(routes.size, dtype=mx.uint32)
            return quant_fast.moe_weighted_sum(y[:, None], identity, scores)
        return _combine_experts(y.reshape(*indices.shape, -1), scores)


class WideResidualReadout(nn.Module):
    """Mix wide residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return wide_read_rms_norm(streams, self.read_logit, norm.weight, norm.eps)


class WideResidualConnection(WideResidualReadout):
    """Wide residual stream reader + retention-discounted writer."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(
        self,
        config: TextConfig,
        *,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.router_bias_space = config.router_bias_space
        self.has_shortcut = has_shortcut
        self.uses_wide_residual = uses_wide_residual

        if uses_wide_residual:
            self.shortcut_wide_residual: WideResidualReadout | None = (
                WideResidualReadout(config.num_residual_streams)
            )
        else:
            self.shortcut_wide_residual = None

        if has_shortcut:
            self.shortcut_norm: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.shortcut_norm = None

        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        if config.use_load_balancing_bias:
            self.router_biases: mx.array | None = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )
        else:
            self.router_biases = None

        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, self.latent_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(self.latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(
            self.latent_size, config.hidden_size, bias=False
        )
        self.switch_mlp = SwitchClampedReLU2MLP(
            self.latent_size,
            config.moe_intermediate_size,
            self.num_experts,
            config.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        logits = decode_exact_linear(self.gate, router_input)
        if (
            self.scoring_func == "sigmoid"
            and self.norm_topk_prob
            and self.router_biases is not None
            and self.router_bias_space != "logit"
            and self.num_experts % 32 == 0
            and mx.default_device() == mx.gpu
        ):
            inds, weights = route_topk(
                logits.reshape(-1, self.num_experts),
                self.router_biases,
                self.top_k,
                self.routed_scaling_factor,
            )
            shape = (*logits.shape[:-1], self.top_k)
            return inds.reshape(shape), weights.reshape(shape)
        scores, neg_keys = _route_scores(
            logits,
            self.router_biases,
            self.scoring_func == "sigmoid",
            self.router_bias_space == "logit",
        )
        inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = _scale_route_weights(
            mx.take_along_axis(scores, inds, axis=-1),
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )
        return inds, weights

    def _routed_inputs(self, shortcut_input, routes=None):
        if routes is None:
            routes = self._route(shortcut_input)
        return project(self.routed_expert_down_proj, shortcut_input), *routes

    def _forward_routed(self, shortcut_input: mx.array) -> mx.array:
        routed_in, inds, weights = self._routed_inputs(shortcut_input)
        routed_out = self.switch_mlp(
            routed_in, inds, scores=weights, weighted_sum=True
        )
        return project(
            self.routed_expert_up_proj, self.routed_expert_norm(routed_out)
        )

    def _combine(self, ffn_input, routed_out, shared_out=None):
        routed_out = project(
            self.routed_expert_up_proj, self.routed_expert_norm(routed_out)
        )
        if shared_out is None:
            shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out

    def __call__(
        self,
        ffn_input: mx.array,
        shortcut_input: mx.array,
        routes: tuple[mx.array, mx.array, mx.array | None] | None = None,
    ) -> mx.array:
        inputs = self._routed_inputs(shortcut_input, routes)
        if routes is None:
            routed_out = self.switch_mlp(*inputs, weighted_sum=True)
            return self._combine(ffn_input, routed_out)
        routed_out, shared_out = self.switch_mlp.decode(
            self.shared_experts, ffn_input, *inputs
        )
        return self._combine(ffn_input, routed_out, shared_out)
