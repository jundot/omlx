# SPDX-License-Identifier: Apache-2.0
"""Fused launches for one-token Nemotron-H decode.

mlx-lm runs each Mamba2 and each MoE layer of a decode step as a dozen or more
small launches, and most of them wait for the one before. This patch runs part
of each layer in fewer launches:

- Mamba2: the conv step, both SiLUs, the time step and the SSM update are one
  launch. Any batch size.
- MoE: after the router's product, the expert selection and the experts' up
  projections are one launch, their down projections and weighted sum another.
  One token.

Both give the bits of the mlx-lm code they replace. Calls with more tokens,
masked Mamba2 rows and layouts the kernels do not cover keep that code.
"""

from functools import cache, wraps

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import nemotron_h as nh
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchMLP

from .module_cache import cached_per_module
from .qwen35_moe_routed_decode import (
    _COMMON,
    _expert_view,
    _format_header,
    _mlx_format,
    _name,
    _quantized_ok,
)

_MAMBA_WEIGHTS = ["conv_w", "conv_b", "A_log", "D", "dt_bias", "limits"]
_UP_ROWS = 4
_DOWN_ROWS = 2

_MAMBA_HEADER = r"""
template <typename T>
inline T nemotron_silu(T x) {
  return x * omlx_mlx_sigmoid<T>(x);
}

// One output of the depthwise conv step, its bias and SiLU, as MLX rounds them.
template <typename T, int C, int TAPS, typename W, typename B>
inline T nemotron_conv_step(
    const device T* state, const device T* token, W w, B bias, int c) {
  float acc = 0;
  for (int i = 0; i < TAPS - 1; i++) {
    acc += static_cast<float>(state[i * C + c]) * w[c * TAPS + i];
  }
  acc += static_cast<float>(token[c]) * w[c * TAPS + TAPS - 1];
  const T y = static_cast<T>(acc);
  const T z = y + bias[c];
  return nemotron_silu<T>(z);
}
"""

# A threadgroup holds 8 channels of one head, one simdgroup each, like
# mlx-lm's ssm_kernel. Its threads first compute the B and C of that head.
_MAMBA_SOURCE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int n = thread_position_in_grid.z;
  const int head = n % H;
  const int batch = n / H;
  const int channel = head * DH + thread_position_in_grid.y;
  const int b_channel = X + head / G * DS;
  const int c_channel = b_channel + H / G * DS;
  const device T* gate = projected + batch * (X + C + H);
  const device T* token = gate + X;
  const device T* dt = token + C;
  const device T* state = conv_state + batch * (TAPS - 1) * C;

  threadgroup T bc[2 * DS];
  for (int t = thread_position_in_threadgroup.y * 32 + lane; t < 2 * DS; t += 256) {
    const int c = t < DS ? b_channel + t : c_channel + t - DS;
    bc[t] = nemotron_conv_step<T, C, TAPS>(state, token, conv_w, conv_b, c);
  }
  const float x =
      nemotron_conv_step<T, C, TAPS>(state, token, conv_w, conv_b, channel);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // softplus is logaddexp(x, 0).
  const float raw = static_cast<float>(dt[head]) + static_cast<float>(dt_bias[head]);
  const float high = metal::max(raw, 0.0f);
  const float low = metal::min(raw, 0.0f);
  const float step = metal::min(
      metal::max(high + log1p(metal::exp(low - high)), limits[0]), limits[1]);

  const float a = -fast::exp(static_cast<float>(A_log[head]));
  const float decay = fast::exp(a * step);
  constexpr int PER_LANE = DS / 32;
  const size_t first = (size_t(batch) * X + channel) * DS;
  float acc = 0;
  for (int i = 0; i < PER_LANE; i++) {
    const int s = PER_LANE * lane + i;
    const float input = x * step * static_cast<float>(bc[s]);
    const float value = decay * ssm_state[first + s] + input;
    ssm_out[first + s] = static_cast<U>(value);
    acc += value * bc[DS + s];
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    const T value = static_cast<T>(acc + x * static_cast<T>(D[head]));
    const T g = nemotron_silu<T>(gate[channel]);
    y[batch * X + channel] = g * value;
  }
"""

# Each simdgroup selects the experts up to its own slot, so no launch sits
# between the router and the experts. Only the last slot has all the scores.
_UP_SOURCE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int slot = thread_position_in_grid.z;
  const int row = thread_position_in_grid.y * RPS;
  constexpr int PER_LANE = NE / 32;
  const int base = lane * PER_LANE;
  float prob[PER_LANE];
  int key[PER_LANE];
  for (int i = 0; i < PER_LANE; i++) {
    prob[i] = omlx_mlx_sigmoid<float>(logits[base + i]);
    // The order of MLX's argpartition as integers: signed zeros are equal and
    // NaN ranks below -inf. INT_MIN marks the experts already taken.
    const int bits = as_type<int>(prob[i] + bias[base + i]);
    const int mag = bits & INT_MAX;
    key[i] = mag > as_type<int>(INFINITY) ? INT_MIN + 1 : (bits < 0 ? -mag : mag);
  }
  float score[TOPK];
  float total = 0;
  int expert = 0;
  for (int k = 0; k <= slot; k++) {
    int best = 0;
    for (int i = 1; i < PER_LANE; i++) {
      best = key[i] > key[best] ? i : best;
    }
    // MLX sorts stably, so equal keys go to the lower expert.
    const int top = simd_max(key[best]);
    expert = simd_min(key[best] == top ? base + best : NE);
    score[k] = simd_sum(expert == base + best ? prob[best] : 0.0f);
    total = score[k] + total;
    if (expert == base + best) {
      key[best] = INT_MIN;
    }
  }
  if (row == 0 && lane == 0) {
    experts[slot] = expert;
    if (slot == TOPK - 1) {
      for (int k = 0; k < TOPK; k++) {
        const float normalized = score[k] / (total + 1e-20f);
        scores[k] = normalized * scale[0];
      }
    }
  }
  float result[RPS];
  const size_t first = size_t(expert) * NI + row;
  rt::qmv_rows<T, K, RPS, 0>(
      (const device uint8_t*)w, s, b, first,
      (const device uint8_t*)w, s, b, first, x, lane, result);
  if (lane == 0) {
    for (int i = 0; i < RPS; i++) {
      const T value = static_cast<T>(result[i]);
      const T positive = value < 0 ? T(0) : value;
      y[slot * NI + row + i] = positive * positive;
    }
  }
"""

# Simdgroup k computes the rows of selected expert k. The first one then adds
# them in the order of MLX's sum.
_DOWN_SOURCE = r"""
  const uint lane = thread_index_in_simdgroup;
  const int slot = thread_position_in_grid.y;
  const int row = thread_position_in_grid.z * RPS;
  threadgroup T part[TOPK * RPS];
  float result[RPS];
  const size_t first = size_t(experts[slot]) * K + row;
  rt::qmv_rows<T, NI, RPS, 0>(
      (const device uint8_t*)w, s, b, first,
      (const device uint8_t*)w, s, b, first, h + slot * NI, lane, result);
  if (lane == 0) {
    for (int i = 0; i < RPS; i++) {
      part[slot * RPS + i] = static_cast<T>(result[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slot == 0 && lane < RPS) {
    float acc = 0;
    for (int k = 0; k < TOPK; k++) {
      const float weighted = static_cast<float>(part[k * RPS + lane]) * scores[k];
      acc = weighted + acc;
    }
    y[row + lane] = static_cast<T>(acc);
  }
"""


@cache
def _mamba_kernel():
    return mx.fast.metal_kernel(
        name="omlx_nemotron_h_mamba_step",
        input_names=["projected", "conv_state", "ssm_state", *_MAMBA_WEIGHTS],
        output_names=["ssm_out", "y"],
        header=_COMMON + _MAMBA_HEADER,
        source=_MAMBA_SOURCE,
    )


@cache
def _up_kernel(fmt):
    return mx.fast.metal_kernel(
        name=f"omlx_nemotron_h_experts_up_{_name(fmt)}",
        input_names=["x", "logits", "bias", "scale", "w", "s", "b"],
        output_names=["y", "experts", "scores"],
        header=_COMMON + _format_header("rt", fmt),
        source=_UP_SOURCE,
    )


@cache
def _down_kernel(fmt):
    return mx.fast.metal_kernel(
        name=f"omlx_nemotron_h_experts_down_{_name(fmt)}",
        input_names=["h", "experts", "scores", "w", "s", "b"],
        output_names=["y"],
        header=_format_header("rt", fmt),
        source=_DOWN_SOURCE,
    )


def _build_mamba_step(mixer):
    conv, dtype = mixer.conv1d, mixer.conv1d.weight.dtype
    if (
        dtype not in (mx.bfloat16, mx.float16)
        or "bias" not in conv
        or conv.bias.dtype != dtype
        or mixer.head_dim % 8
    ):
        return None
    inner, channels, heads = mixer.intermediate_size, mixer.conv_dim, mixer.num_heads
    head_dim = mixer.head_dim
    limits = mx.array(mixer.time_step_limit, dtype=mx.float32)
    weights = [conv.weight, conv.bias, mixer.A_log, mixer.D, mixer.dt_bias, limits]
    template = [
        ("T", dtype),
        ("X", inner),
        ("C", channels),
        ("H", heads),
        ("TAPS", conv.weight.shape[1]),
        ("DH", head_dim),
        ("DS", mixer.ssm_state_size),
        ("G", mixer.heads_per_group),
    ]

    def step(projected, cache):
        conv_state, ssm_state = cache[0], cache[1]
        batch = projected.shape[0]
        token = projected[..., inner : inner + channels]
        cache[0] = mx.concatenate([conv_state[:, 1:], token], axis=1)
        cache[1], y = _mamba_kernel()(
            inputs=[projected, conv_state, ssm_state, *weights],
            template=[*template, ("U", ssm_state.dtype)],
            grid=(32, head_dim, heads * batch),
            threadgroup=(32, 8, 1),
            output_shapes=[ssm_state.shape, (batch, 1, inner)],
            output_dtypes=[ssm_state.dtype, dtype],
        )
        return y

    return dtype, step


def _build_experts_step(moe):
    gate, experts, top_k = moe.gate, moe.switch_mlp, moe.gate.top_k
    # MLX sums more than 8 experts in another order. They would also need more
    # than 256 threads per threadgroup, which M1 and M2 may not allow.
    if (
        type(experts) is not SwitchMLP
        or type(experts.activation) is not nn.ReLU2
        or gate.n_group != 1
        or not gate.norm_topk_prob
        or not 1 < top_k <= 8
        or gate.n_routed_experts % 32
        or not _quantized_ok(experts.fc1, QuantizedSwitchLinear)
        or not _quantized_ok(experts.fc2, QuantizedSwitchLinear)
        or experts.fc1.scales.dtype != experts.fc2.scales.dtype
    ):
        return None
    hidden, width = experts.fc2.weight.shape[1], experts.fc1.weight.shape[1]
    up_format = _mlx_format(experts.fc1, hidden, width)
    down_format = _mlx_format(experts.fc2, width, hidden)
    dtype = experts.fc1.scales.dtype
    router, bias = gate.weight, gate.e_score_correction_bias
    scale = mx.array([gate.routed_scaling_factor], dtype=mx.float32)
    up_weights, down_weights = (
        [_expert_view(layer[k]) for k in ("weight", "scales", "biases")]
        for layer in (experts.fc1, experts.fc2)
    )
    template = [("T", dtype), ("K", hidden), ("NI", width), ("TOPK", top_k)]
    up_template = [*template, ("RPS", _UP_ROWS), ("NE", gate.n_routed_experts)]

    def step(x):
        h, picked, scores = _up_kernel(up_format)(
            inputs=[x, x @ router.T, bias, scale, *up_weights],
            template=up_template,
            grid=(32, width // _UP_ROWS, top_k),
            threadgroup=(32, 2, 1),
            output_shapes=[(top_k * width,), (top_k,), (top_k,)],
            output_dtypes=[dtype, mx.uint32, mx.float32],
        )
        return _down_kernel(down_format)(
            inputs=[h, picked, scores, *down_weights],
            template=[*template, ("RPS", _DOWN_ROWS)],
            grid=(32, top_k, hidden // _DOWN_ROWS),
            threadgroup=(32, top_k, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    return dtype, step


def _plan(module, build, x):
    if mx.default_device() != mx.gpu:
        return None
    plan = cached_per_module(module, "_omlx_nemotron_h_decode", build, depth=2)
    return plan[1] if plan is not None and plan[0] == x.dtype else None


def apply_nemotron_h_decode_patch() -> bool:
    """Run one-token Nemotron-H Mamba2 and MoE layers on the fused launches."""
    mixer_class, moe_class = nh.NemotronHMamba2Mixer, nh.NemotronHMoE
    if not mx.metal.is_available():
        return False
    if hasattr(moe_class, "_omlx_fused_decode"):
        return True
    mixer_call, moe_call = mixer_class.__call__, moe_class.__call__

    @wraps(mixer_call)
    def fused_mixer_call(self, hidden_states, mask, cache=None, **kwargs):
        if (
            hidden_states.shape[1] == 1
            and mask is None
            and cache is not None
            and cache[1] is not None
            and cache[0].dtype == hidden_states.dtype
        ):
            step = _plan(self, _build_mamba_step, hidden_states)
            if step is not None:
                y = step(self.in_proj(hidden_states), cache)
                return self.out_proj(self.norm(y))
        return mixer_call(self, hidden_states, mask, cache, **kwargs)

    @wraps(moe_call)
    def fused_moe_call(self, x):
        if x.shape[:-1] == (1, 1) and self.moe_latent_size is None:
            step = _plan(self, _build_experts_step, x)
            if step is not None:
                y = step(x)
                shared = self.get("shared_experts")
                return y if shared is None else y + shared(x)
        return moe_call(self, x)

    mixer_class.__call__ = fused_mixer_call
    moe_class.__call__ = fused_moe_call
    moe_class._omlx_fused_decode = True
    return True
