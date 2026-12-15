# SPDX-License-Identifier: Apache-2.0
"""Fused Metal kernel for Ling 3.x (bailing_hybrid) KDA decode, verify, and rollback."""

from __future__ import annotations

from functools import cache

import mlx.core as mx

# Stage 3 maps one thread per (token, head_dim) element in a 1024-thread group.
MAX_FUSED_TOKENS = 8

_HEADER = r"""
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

// Match MLX unary_ops.h Sigmoid intermediate rounding in U.
template <typename U>
inline U bailing_sigmoid(U x) {
  const U e = static_cast<U>(metal::precise::exp(metal::abs(static_cast<float>(x))));
  const U y = U(1) / (U(1) + e);
  return (x < U(0)) ? y : U(1) - y;
}
"""

_KDA_SOURCE = r"""
  const size_t bb = size_t(threadgroup_position_in_grid.y);
  const int h = int(threadgroup_position_in_grid.x);
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const device T* proj = proj_rows + bb * size_t(TOK) * size_t(PROJ_W);
#if HAS_STATE
  const device float* state_in = state_in_rows + bb * size_t(H) * size_t(DK) * size_t(DK);
#endif
  device float* state_out = state_out_rows + bb * size_t(H) * size_t(DK) * size_t(DK);
#if COMPUTE_Y
  device T* y = y_rows + bb * size_t(TOK) * size_t(QKV);
#endif

  constexpr int CK = 4;
  constexpr int NROW = CK - 1 + TOK;
  const float inv_scale_q = consts[0];
  const float inv_scale_k = consts[1];
  const float rms_eps = consts[2];
#if COMPUTE_Y
  const float norm_eps = consts[3];
#endif
  const float lower_bound = consts[4];

  threadgroup T qs[TOK][DK];
  threadgroup T ks[TOK][DK];
  threadgroup T vs[TOK][DK];
#if COMPUTE_Y
  threadgroup T ys[TOK][DK];
#endif
  threadgroup float gs[TOK][DK];
  threadgroup T betas[TOK];

  if (tid < uint(3 * DK)) {
    const int part = int(tid) / DK;
    const int i = int(tid) % DK;
    const int ch = h * DK + i;
    const size_t c_off = (bb * size_t(QKV) + size_t(ch)) * CK;

    const device T* cw =
        (part == 0) ? q_conv_w : ((part == 1) ? k_conv_w : v_conv_w);
    device T* c_out =
        ((part == 0) ? conv_q_out : ((part == 1) ? conv_k_out : conv_v_out)) + c_off;
#if HAS_CONV_STATE
    const device T* c_in =
        ((part == 0) ? conv_q_in : ((part == 1) ? conv_k_in : conv_v_in)) + c_off;
#endif

    // DepthwiseConv1d reads the last CK - 1 entries of its 4-slot cache.
    T win[NROW];
    for (int r = 0; r < CK - 1; ++r) {
#if HAS_CONV_STATE
      win[r] = c_in[r + 1];
#else
      win[r] = static_cast<T>(0);
#endif
    }
    const size_t p_col = size_t(part) * size_t(QKV) + size_t(ch);
    for (int t = 0; t < TOK; ++t) {
      win[CK - 1 + t] = proj[size_t(t) * PROJ_W + p_col];
    }

    const device T* w = cw + size_t(ch) * CK;
    for (int t = 0; t < TOK; ++t) {
      float acc = 0.0f;
      for (int j = 0; j < CK; ++j) {
        acc += static_cast<float>(win[t + j]) * static_cast<float>(w[j]);
      }
      const T co = static_cast<T>(acc);
      const T sv = co * bailing_sigmoid<T>(co);
      if (part == 0) {
        qs[t][i] = sv;
      } else if (part == 1) {
        ks[t][i] = sv;
      } else {
        vs[t][i] = sv;
      }
    }

    // Rolling 4-slot conv cache: concat(c_in[0..3], proj[0..TOK-1])[-4:].
    for (int r = 0; r < CK; ++r) {
      const int idx = TOK + r;
      if (idx < CK) {
#if HAS_CONV_STATE
        c_out[r] = c_in[idx];
#else
        c_out[r] = static_cast<T>(0);
#endif
      } else {
        c_out[r] = proj[size_t(idx - CK) * PROJ_W + p_col];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < uint(2 * TOK)) {
    const int t = int(sg) / 2;
    const bool is_q = (sg % 2) == 0;
    threadgroup T* row = is_q ? qs[t] : ks[t];
    float xv[4];
    float tot = 0.0f;
    for (int e = 0; e < 4; ++e) {
      xv[e] = static_cast<float>(row[4 * lane + e]);
      tot += xv[e] * xv[e];
    }
    tot = simd_sum(tot);
    const float r = metal::precise::rsqrt(tot * (1.0f / float(DK)) + rms_eps);
    const T sc = static_cast<T>(is_q ? inv_scale_q : inv_scale_k);
    for (int e = 0; e < 4; ++e) {
      const T normed = static_cast<T>(xv[e] * r);
      row[4 * lane + e] = normed * sc;
    }
  }

  if (tid < uint(TOK * DK)) {
    const int t = int(tid) / DK;
    const int i = int(tid) % DK;
    const float ea = metal::precise::exp(a_log[h]);
    const float fv = static_cast<float>(
        proj[size_t(t) * PROJ_W + size_t(OFF_F) + size_t(h) * DK + i]);
    const float gate_in = fv + dt_bias[size_t(h) * DK + i];
    const float sig = bailing_sigmoid<float>(ea * gate_in);
    gs[t][i] = metal::precise::exp(lower_bound * sig);
  }
  if (tid < uint(TOK)) {
    betas[tid] = bailing_sigmoid<T>(
        proj[size_t(tid) * PROJ_W + size_t(OFF_B) + size_t(h)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int j = 0; j < DK / 32; ++j) {
    const int dv_idx = int(sg) + 32 * j;
    constexpr int n_per_t = DK / 32;
    const int dk_idx = int(lane);
    float st[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
#if HAS_STATE
      const int s_idx = n_per_t * dk_idx + i;
      st[i] = state_in[(size_t(h) * DK + size_t(dv_idx)) * DK + size_t(s_idx)];
#else
      st[i] = 0.0f;
#endif
    }
    for (int t = 0; t < TOK; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        st[i] = st[i] * gs[t][s_idx];
        kv_mem += st[i] * static_cast<float>(ks[t][s_idx]);
      }
      kv_mem = simd_sum(kv_mem);

      const float delta =
          (static_cast<float>(vs[t][dv_idx]) - kv_mem) * static_cast<float>(betas[t]);

      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        st[i] = st[i] + static_cast<float>(ks[t][s_idx]) * delta;
        out += st[i] * static_cast<float>(qs[t][s_idx]);
      }
      out = simd_sum(out);
#if COMPUTE_Y
      if (lane == 0) {
        ys[t][dv_idx] = static_cast<T>(out);
      }
#endif
    }
    for (int i = 0; i < n_per_t; ++i) {
      const int s_idx = n_per_t * dk_idx + i;
      state_out[(size_t(h) * DK + size_t(dv_idx)) * DK + size_t(s_idx)] = st[i];
    }
  }
#if COMPUTE_Y
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < uint(TOK)) {
    const int t = int(sg);
    float xv[4];
    float tot = 0.0f;
    for (int e = 0; e < 4; ++e) {
      xv[e] = static_cast<float>(ys[t][4 * lane + e]);
      tot += xv[e] * xv[e];
    }
    tot = simd_sum(tot);
    const float r = metal::precise::rsqrt(tot * (1.0f / float(DK)) + norm_eps);
    for (int e = 0; e < 4; ++e) {
      const int c = 4 * int(lane) + e;
      const T rn = static_cast<T>(static_cast<float>(norm_w[c]) * (xv[e] * r));
      const float gf = static_cast<float>(
          proj[size_t(t) * PROJ_W + size_t(OFF_G) + size_t(h) * DK + c]);
      const T gsg = static_cast<T>(bailing_sigmoid<float>(gf));
      y[size_t(t) * QKV + size_t(h) * DK + c] = rn * gsg;
    }
  }
#endif
"""


def _source(has_conv_state: bool, has_state: bool, compute_y: bool) -> str:
    defines = (
        f"#define HAS_CONV_STATE {int(has_conv_state)}\n"
        f"#define HAS_STATE {int(has_state)}\n"
        f"#define COMPUTE_Y {int(compute_y)}\n"
    )
    return defines + _KDA_SOURCE


@cache
def _kda_kernel(has_conv_state: bool, has_state: bool, compute_y: bool):
    inputs = [
        "proj_rows",
        "q_conv_w",
        "k_conv_w",
        "v_conv_w",
        "a_log",
        "dt_bias",
    ]
    if compute_y:
        inputs.append("norm_w")
    inputs.append("consts")
    if has_conv_state:
        inputs += ["conv_q_in", "conv_k_in", "conv_v_in"]
    if has_state:
        inputs.append("state_in_rows")
    outputs = ["conv_q_out", "conv_k_out", "conv_v_out", "state_out_rows"]
    if compute_y:
        outputs = ["y_rows"] + outputs
    return mx.fast.metal_kernel(
        name=(
            f"omlx_bailing_kda_decode_c{int(has_conv_state)}"
            f"_s{int(has_state)}_y{int(compute_y)}"
        ),
        input_names=inputs,
        output_names=outputs,
        header=_HEADER,
        source=_source(has_conv_state, has_state, compute_y),
    )


def bailing_kda_decode_step(
    proj: mx.array,
    q_conv_w: mx.array,
    k_conv_w: mx.array,
    v_conv_w: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    norm_w: mx.array | None,
    state: tuple[mx.array | None, ...],
    *,
    heads: int,
    head_dim: int,
    norm_eps: float,
    lower_bound: float,
    compute_y: bool = True,
) -> tuple[mx.array | None, tuple[mx.array, mx.array, mx.array, mx.array]] | None:
    """Run one fused KDA decode, verify, or rollback replay step on Metal.

    Takes fused ``[q|k|v|f|g|b]`` rows ``[B, T, 5 * QKV + H]`` and the 4-slot
    ``(h, conv_q, conv_k, conv_v)`` cache state, returning ``(y, next_state)``
    or ``None`` when the device or shapes are not supported.
    """
    if (
        mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or proj.ndim != 3
        or proj.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    batch, tokens, width = proj.shape
    qkv = heads * head_dim
    if (
        batch < 1
        or not 1 <= tokens <= MAX_FUSED_TOKENS
        or head_dim != 128
        or heads < 1
        or width != 5 * qkv + heads
    ):
        return None

    h_in, conv_q, conv_k, conv_v = state
    has_conv = conv_q is not None and conv_k is not None and conv_v is not None
    if not has_conv and (
        conv_q is not None or conv_k is not None or conv_v is not None
    ):
        return None
    if has_conv:
        expected_conv = (batch, qkv, 4)
        for c in (conv_q, conv_k, conv_v):
            if c.shape != expected_conv or c.dtype != proj.dtype:
                return None

    has_state = h_in is not None
    if has_state:
        if h_in.shape != (batch, heads, head_dim, head_dim):
            return None
        state_in = h_in.swapaxes(-1, -2)
        if state_in.dtype != mx.float32:
            state_in = state_in.astype(mx.float32)
    else:
        state_in = None

    conv_w_shape = (qkv, 1, 4)
    if (
        q_conv_w.shape != conv_w_shape
        or k_conv_w.shape != conv_w_shape
        or v_conv_w.shape != conv_w_shape
    ):
        return None
    if a_log.size != heads or dt_bias.size != qkv:
        return None
    if compute_y and (norm_w is None or norm_w.shape != (head_dim,)):
        return None

    dtype = proj.dtype
    inv_scale = head_dim**-0.5
    consts = mx.array(
        [
            inv_scale * inv_scale,
            inv_scale,
            1e-6 * inv_scale * inv_scale,
            norm_eps,
            float(lower_bound),
        ],
        dtype=mx.float32,
    )
    a_log_in = a_log.reshape(heads)
    if a_log_in.dtype != mx.float32:
        a_log_in = a_log_in.astype(mx.float32)
    dt_bias_in = dt_bias.reshape(qkv)
    if dt_bias_in.dtype != mx.float32:
        dt_bias_in = dt_bias_in.astype(mx.float32)

    inputs = [
        proj,
        q_conv_w.astype(dtype) if q_conv_w.dtype != dtype else q_conv_w,
        k_conv_w.astype(dtype) if k_conv_w.dtype != dtype else k_conv_w,
        v_conv_w.astype(dtype) if v_conv_w.dtype != dtype else v_conv_w,
        a_log_in,
        dt_bias_in,
    ]
    if compute_y:
        inputs.append(norm_w.astype(dtype) if norm_w.dtype != dtype else norm_w)
    inputs.append(consts)
    if has_conv:
        inputs += [conv_q, conv_k, conv_v]
    if has_state:
        inputs.append(state_in)

    out_shapes = [
        (batch, qkv, 4),
        (batch, qkv, 4),
        (batch, qkv, 4),
        (batch, heads, head_dim, head_dim),
    ]
    out_dtypes = [dtype, dtype, dtype, mx.float32]
    if compute_y:
        out_shapes = [(batch, tokens, qkv)] + out_shapes
        out_dtypes = [dtype] + out_dtypes

    kernel = _kda_kernel(has_conv, has_state, compute_y)
    template = [
        ("T", dtype),
        ("TOK", tokens),
        ("DK", head_dim),
        ("H", heads),
        ("QKV", qkv),
        ("PROJ_W", width),
        ("OFF_F", 3 * qkv),
        ("OFF_B", 5 * qkv),
    ]
    if compute_y:
        template.append(("OFF_G", 4 * qkv))
    outs = kernel(
        inputs=inputs,
        template=template,
        grid=(1024 * heads, batch, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if compute_y:
        y, cq, ck, cv, state_out = outs
    else:
        y = None
        cq, ck, cv, state_out = outs
    return y, (state_out.swapaxes(-1, -2), cq, ck, cv)
