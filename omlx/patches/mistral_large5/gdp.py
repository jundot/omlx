# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct (GDP) linear-attention layer for Mistral Large 5."""

from functools import cache, partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.nax_skinny_qmm import gpu_cores
from .config import TextConfig
from .kernels import gdp_conv_silu_split, rms_norm_gated_64

_GDP_METAL_SOURCE = """
    // 8 lanes per value row -> 4 rows in parallel per simdgroup (32 threads/tg).
    // Grid: (32, Dv/4, B*Hv), threadgroup: (32, 1, 1).
    uint lane = thread_position_in_threadgroup.x;       // 0..31
    uint row_in_sg = lane >> 3;                         // 0..3
    uint rlane = lane & 7;                              // 0..7
    uint v_row = threadgroup_position_in_grid.y * 4 + row_in_sg;
    uint bh = threadgroup_position_in_grid.z;           // 0..(B*Hv - 1)

    const uint T = q_shape[1];
    const uint HV = q_shape[2];
    const uint B_HV = q_shape[0] * HV;
    if (bh >= B_HV) return;

    uint b = bh / HV;
    uint h = bh % HV;

    // Coalesced 4-element chunks per lane: 8 lanes * 4 = 32 contiguous K-elements/chunk.
    // State layout: [B, HV, DV, DK]
    const uint state_row_off = (bh * DV + v_row) * DK;
    float s[K_PER_LANE];
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32 + rlane * 4;
        s[c * 4 + 0] = state_in[base + 0];
        s[c * 4 + 1] = state_in[base + 1];
        s[c * 4 + 2] = state_in[base + 2];
        s[c * 4 + 3] = state_in[base + 3];
    }

    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-6f;

    for (uint t = 0; t < T; ++t) {
        const uint bth = (b * T + t) * HV + h;
__MASK_CHECK__

        // 1. Apply per-token scalar decay once before Householder updates.
        float g_val = g[bth];
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            s[ki] *= g_val;
        }

        // 2. Apply H_STEPS sequential rank-1 Householder delta updates.
        // k: [B, T, HV, H_STEPS, DK], v: [B, T, HV, H_STEPS, DV], beta: [B, T, HV, H_STEPS]
        for (uint m = 0; m < H_STEPS; ++m) {
            const uint bthm = bth * H_STEPS + m;
            const uint k_base = bthm * DK;
            float kv[K_PER_LANE];
            float k_sq = 0.0f;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint off = k_base + c * 32 + rlane * 4;
                float k0 = float(k[off + 0]);
                float k1 = float(k[off + 1]);
                float k2 = float(k[off + 2]);
                float k3 = float(k[off + 3]);
                kv[c * 4 + 0] = k0;
                kv[c * 4 + 1] = k1;
                kv[c * 4 + 2] = k2;
                kv[c * 4 + 3] = k3;
                k_sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, fma(k3, k3, k_sq))));
            }
            k_sq += simd_shuffle_xor(k_sq, 4);
            k_sq += simd_shuffle_xor(k_sq, 2);
            k_sq += simd_shuffle_xor(k_sq, 1);
            float k_inv = rsqrt(k_sq + eps);

            float pred = 0.0f;
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                kv[ki] *= k_inv;
                pred = fma(s[ki], kv[ki], pred);
            }
            pred += simd_shuffle_xor(pred, 4);
            pred += simd_shuffle_xor(pred, 2);
            pred += simd_shuffle_xor(pred, 1);

            float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                s[ki] = fma(delta, kv[ki], s[ki]);
            }
        }

        // 3. Read output with L2-normalized & scaled q after all updates.
        const uint q_base = bth * DK;
        float qv[K_PER_LANE];
        float q_sq = 0.0f;
        for (uint c = 0; c < K_CHUNKS; ++c) {
            const uint off = q_base + c * 32 + rlane * 4;
            float q0 = float(q[off + 0]);
            float q1 = float(q[off + 1]);
            float q2 = float(q[off + 2]);
            float q3 = float(q[off + 3]);
            qv[c * 4 + 0] = q0;
            qv[c * 4 + 1] = q1;
            qv[c * 4 + 2] = q2;
            qv[c * 4 + 3] = q3;
            q_sq = fma(q0, q0, fma(q1, q1, fma(q2, q2, fma(q3, q3, q_sq))));
        }
        q_sq += simd_shuffle_xor(q_sq, 4);
        q_sq += simd_shuffle_xor(q_sq, 2);
        q_sq += simd_shuffle_xor(q_sq, 1);
        float q_inv = rsqrt(q_sq + eps) * q_scale;

        float acc = 0.0f;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            acc = fma(s[ki], qv[ki] * q_inv, acc);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (rlane == 0) {
            y[bth * DV + v_row] = T_IO(acc);
        }
__STEP_STORE__
    }

__FINAL_STORE__
"""

_GDP_STEP_STORE = """
        {
            const uint step_row_off = (bth * DV + v_row) * DK;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint sbase = step_row_off + c * 32 + rlane * 4;
                state_out[sbase + 0] = s[c * 4 + 0];
                state_out[sbase + 1] = s[c * 4 + 1];
                state_out[sbase + 2] = s[c * 4 + 2];
                state_out[sbase + 3] = s[c * 4 + 3];
            }
        }
"""

_GDP_FINAL_STORE = """
    // Store final state slice back to global memory.
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32 + rlane * 4;
        state_out[base + 0] = s[c * 4 + 0];
        state_out[base + 1] = s[c * 4 + 1];
        state_out[base + 2] = s[c * 4 + 2];
        state_out[base + 3] = s[c * 4 + 3];
    }
"""

_GDP_MASK_CHECK = """
        if (!mask[b * T + t]) {
            if (rlane == 0) {
                y[bth * DV + v_row] = T_IO(0.0f);
            }
__MASK_STEP_STORE__
            continue;
        }
"""

_GDP_KERNEL_CACHE: dict[tuple[bool, int, bool], Any] = {}


def _get_gdp_kernel(
    has_mask: bool, k_chunks: int, return_all_states: bool = False
) -> Any:
    key = (has_mask, k_chunks, return_all_states)
    kernel = _GDP_KERNEL_CACHE.get(key)
    if kernel is None:
        inputs = ["q", "k", "v", "g", "beta", "state_in"]
        if has_mask:
            inputs.append("mask")
        mask_code = (
            _GDP_MASK_CHECK.replace(
                "__MASK_STEP_STORE__",
                _GDP_STEP_STORE if return_all_states else "",
            )
            if has_mask
            else ""
        )
        source = (
            _GDP_METAL_SOURCE.replace("__MASK_CHECK__", mask_code)
            .replace("__STEP_STORE__", _GDP_STEP_STORE if return_all_states else "")
            .replace("__FINAL_STORE__", "" if return_all_states else _GDP_FINAL_STORE)
        )
        kernel = mx.fast.metal_kernel(
            name=f"ml5_gdp_recur8_m{int(has_mask)}_c{k_chunks}_a{int(return_all_states)}",
            input_names=inputs,
            output_names=["y", "state_out"],
            source=source,
        )
        _GDP_KERNEL_CACHE[key] = kernel
    return kernel


_GDP_TOKEN_BLOCK = 8
_GDP_ROWS_PER_GROUP = 16
# Metal: an M2 Max GPU core holds three of these groups; more run a second full wave.
_GDP_WY_GROUPS_PER_CORE = 3


def _gdp_wy_source(h_steps: int, return_all_states: bool) -> str:
    steps = range(h_steps)
    pairs = [(a, b) for a in steps for b in steps if a < b]
    sc_g = {pair: 2 * h_steps + 1 + i for i, pair in enumerate(pairs)}
    sc_gt = 2 * h_steps + 1 + len(pairs)
    sc_beta = sc_gt + 1
    sc_mask = sc_beta + h_steps
    n_sc = sc_mask + 1
    prework_decl = " ".join(
        [f"float n{m} = 0.0f, kq{m} = 0.0f;" for m in steps]
        + ["float nq = 0.0f;"]
        + [f"float g{a}{b} = 0.0f;" for a, b in pairs]
    )
    prework_body = "".join(
        [f"const float a{m} = float(k_s[r][{m}][c]);\n" for m in steps]
        + ["const float aq = float(q_s[r][c]);\n", "nq = fma(aq, aq, nq);\n"]
        + [
            f"n{m} = fma(a{m}, a{m}, n{m}); kq{m} = fma(a{m}, aq, kq{m});\n"
            for m in steps
        ]
        + [f"g{a}{b} = fma(a{a}, a{b}, g{a}{b});\n" for a, b in pairs]
    )
    prework_sum = "".join(
        [f"n{m} = simd_sum(n{m}); kq{m} = simd_sum(kq{m});\n" for m in steps]
        + ["nq = simd_sum(nq);\n"]
        + [f"g{a}{b} = simd_sum(g{a}{b});\n" for a, b in pairs]
    )
    prework_store = "".join(
        [
            f"const float i{m} = rsqrt(n{m} + 1e-6f); sc_s[r][{m}] = i{m};\n"
            for m in steps
        ]
        + [f"const float iq = rsqrt(nq + 1e-6f) * q_scale; sc_s[r][{h_steps}] = iq;\n"]
        + [f"sc_s[r][{h_steps + 1 + m}] = kq{m} * i{m} * iq;\n" for m in steps]
        + [f"sc_s[r][{sc_g[(a, b)]}] = g{a}{b} * i{a} * i{b};\n" for a, b in pairs]
        + [f"sc_s[r][{sc_gt}] = g[bth];\n"]
        + [f"sc_s[r][{sc_beta + m}] = beta[bth * {h_steps} + {m}];\n" for m in steps]
        + [f"sc_s[r][{sc_mask}] = MASK_VALUE;\n"]
    )

    def tg_vec(src: str) -> str:
        return f"float4(*(const threadgroup vec<T_IO, 4>*)(&{src}[4 * (seg + 8 * i)]))"

    dots = (
        "".join(f"float4 a{m} = 0.0f;\n" for m in steps)
        + "float4 aq = 0.0f;\nfor (int i = 0; i < 4; ++i) {\n"
        + "".join(
            f"a{m} = fma(st[i], {tg_vec(f'k_s[r][{m}]')}, a{m});\n" for m in steps
        )
        + f"aq = fma(st[i], {tg_vec('q_s[r]')}, aq);\n}}\n"
        + "".join(
            f"float d{m} = (a{m}.x + a{m}.y) + (a{m}.z + a{m}.w);\n" for m in steps
        )
        + "float dq = (aq.x + aq.y) + (aq.z + aq.w);\n"
    )
    reduce = "".join(
        "".join(f"d{m} += simd_shuffle_xor(d{m}, {lvl}); " for m in steps)
        + f"dq += simd_shuffle_xor(dq, {lvl});\n"
        for lvl in (4, 2, 1)
    )
    solve = "".join(
        f"const float u{m} = sc_s[r][{sc_beta + m}] * (v_s[r][{m}][rg] - gt * d{m} * sc_s[r][{m}]"
        + "".join(f" - sc_s[r][{sc_g[(a, m)]}] * u{a}" for a in range(m))
        + ");\n"
        for m in steps
    )
    out = (
        f"const float yv = gt * dq * sc_s[r][{h_steps}]"
        + "".join(f" + sc_s[r][{h_steps + 1 + m}] * u{m}" for m in steps)
        + ";\n"
        + "".join(f"const float c{m} = u{m} * sc_s[r][{m}];\n" for m in steps)
    )
    update = "st[i] * gt"
    for m in steps:
        update = f"fma(float4(c{m}), {tg_vec(f'k_s[r][{m}]')}, {update})"
    step_store = (
        """
            {
                device float4* s_step = (device float4*)(state_out
                    + ((((size_t)b * T + t0 + r) * HV + hv) * DV + dv0 + rg) * DK);
                for (int i = 0; i < 4; ++i) s_step[seg + 8 * i] = st[i];
            }"""
        if return_all_states
        else ""
    )
    final_store = (
        ""
        if return_all_states
        else """
    {
        device float4* s_out = (device float4*)(
            state_out + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i];
    }"""
    )
    return f"""
    constexpr int NT = DB * 8;
    constexpr int HS = {h_steps};
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;
    const int seg = tid % 8;
    const int sg = tid / 32;
    const int lane = tid % 32;
    const int T = q_shape[1];
    const int HV = q_shape[2];

    threadgroup T_IO k_s[TB][HS][DK];
    threadgroup T_IO q_s[TB][DK];
    threadgroup float v_s[TB][HS][DB];
    threadgroup float sc_s[TB][{n_sc}];
    threadgroup T_IO y_s[TB][DB];

    const size_t qrow = q_strides[1];
    const size_t krow = k_strides[1];
    const size_t vrow = v_strides[1];
    const size_t ksub = k_strides[3];
    const size_t vsub = v_strides[3];
    const size_t yrow = (size_t)HV * DV;
    const device T_IO* q_base = q + b * q_strides[0] + hv * q_strides[2];
    const device T_IO* k_base = k + b * k_strides[0] + hv * k_strides[2];
    const device T_IO* v_base = v + b * v_strides[0] + hv * v_strides[2] + dv0;
    device T_IO* y_base = y + ((size_t)b * T * HV + hv) * DV + dv0;

    float4 st[4];
    {{
        const device float4* s_in = (const device float4*)(
            state_in + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i];
    }}
    const float q_scale = rsqrt(float(DK));

    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        for (int p = tid; p < tt * (HS + 1) * (DK / 4); p += NT) {{
            const int r = p / ((HS + 1) * (DK / 4));
            const int which = (p % ((HS + 1) * (DK / 4))) / (DK / 4);
            const int c4 = p % (DK / 4);
            const size_t tok = (size_t)(t0 + r);
            if (which < HS) {{
                *(threadgroup vec<T_IO, 4>*)(&k_s[r][which][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(k_base + tok * krow + which * ksub + 4 * c4);
            }} else {{
                *(threadgroup vec<T_IO, 4>*)(&q_s[r][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(q_base + tok * qrow + 4 * c4);
            }}
        }}
        for (int p = tid; p < tt * HS * DB; p += NT) {{
            const int r = p / (HS * DB);
            const int m = (p % (HS * DB)) / DB;
            v_s[r][m][p % DB] = float(v_base[(size_t)(t0 + r) * vrow + m * vsub + p % DB]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sg; r < tt; r += NT / 32) {{
            {prework_decl}
            for (int c = lane; c < DK; c += 32) {{
{prework_body}
            }}
{prework_sum}
            if (lane == 0) {{
                const size_t bth = ((size_t)b * T + t0 + r) * HV + hv;
{prework_store}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < tt; ++r) {{
            if (sc_s[r][{sc_mask}] != 0.0f) {{
{dots}
{reduce}
                const float gt = sc_s[r][{sc_gt}];
{solve}
{out}
                for (int i = 0; i < 4; ++i) st[i] = {update};
                if (seg == 0) y_s[r][rg] = T_IO(yv);
            }} else if (seg == 0) {{
                y_s[r][rg] = T_IO(0.0f);
            }}{step_store}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * DB; p += NT) {{
            y_base[(size_t)(t0 + p / DB) * yrow + p % DB] = y_s[p / DB][p % DB];
        }}
    }}
{final_store}
"""


def _use_wy(batch: int, seq_len: int, n_heads: int, head_k: int, head_v: int) -> bool:
    if seq_len < 2 or head_k != 128 or head_v % _GDP_ROWS_PER_GROUP:
        return False
    groups = batch * n_heads * (head_v // _GDP_ROWS_PER_GROUP)
    return groups <= _GDP_WY_GROUPS_PER_CORE * gpu_cores()


@cache
def _gdp_wy_kernel(has_mask: bool, h_steps: int, return_all_states: bool):
    mask_value = "(mask[(size_t)b * T + t0 + r] ? 1.0f : 0.0f)" if has_mask else "1.0f"
    return mx.fast.metal_kernel(
        name=f"ml5_gdp_wy_m{int(has_mask)}_h{h_steps}_a{int(return_all_states)}",
        input_names=["q", "k", "v", "g", "beta", "state_in"]
        + (["mask"] if has_mask else []),
        output_names=["y", "state_out"],
        source=_gdp_wy_source(h_steps, return_all_states).replace(
            "MASK_VALUE", mask_value
        ),
        ensure_row_contiguous=False,
    )


def _gdp_wy(q, k, v, g, beta, state_in, mask, return_all_states):
    batch, seq_len, n_heads, head_k = q.shape
    head_v = v.shape[-1]
    inputs = [
        q,
        k,
        v,
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if mask is not None:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))
    y, state_out = _gdp_wy_kernel(mask is not None, k.shape[3], return_all_states)(
        inputs=inputs,
        template=[
            ("T_IO", q.dtype),
            ("DK", head_k),
            ("DV", head_v),
            ("TB", _GDP_TOKEN_BLOCK),
            ("DB", _GDP_ROWS_PER_GROUP),
        ],
        grid=(8 * head_v, n_heads, batch),
        threadgroup=(8 * _GDP_ROWS_PER_GROUP, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (
                (batch, seq_len, n_heads, head_v, head_k)
                if return_all_states
                else (batch, n_heads, head_v, head_k)
            ),
        ],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y, state_out


def gdp_recurrence_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX reference implementation of Gated DeltaProduct recurrence."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    io_dtype = q.dtype
    scale = head_k**-0.5

    if state is None:
        s = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        s = state.astype(mx.float32)

    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)

    outs = []
    state_hist = [] if return_all_states else None
    for t in range(seq_len):
        s_prev = s
        s = s * g_f[:, t, :, None, None]
        for m in range(h_steps):
            km = k_f[:, t, :, m, :]
            vm = v_f[:, t, :, m, :]
            bm = beta_f[:, t, :, m]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = bm[:, :, None] * (vm - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        qt = q_f[:, t, :, :]
        yt = mx.sum(s * qt[:, :, None, :], axis=-1)
        if mask is not None:
            mt = mask[:, t].astype(mx.bool_)[:, None, None]
            s = mx.where(mt[:, :, :, None], s, s_prev)
            yt = mx.where(mt, yt, mx.zeros_like(yt))
        outs.append(yt)
        if state_hist is not None:
            state_hist.append(s)

    final_state = mx.stack(state_hist, axis=1) if state_hist is not None else s
    return mx.stack(outs, axis=1).astype(io_dtype), final_state


def gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Run the Gated DeltaProduct recurrence on the GPU.

    For two or more tokens whose threadgroups fit in one resident wave, a
    token-step kernel solves each token's Householder substeps together (one
    cross-lane reduction per token); otherwise the 8-lane-per-row
    register-resident kernel runs.
    """
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    if head_k % 32 != 0 or head_v % 4 != 0 or mx.default_device() != mx.gpu:
        return gdp_recurrence_ref(
            q, k, v, g, beta, state=state, mask=mask, return_all_states=return_all_states
        )

    io_dtype = q.dtype
    if state is None:
        state_in = mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
    else:
        state_in = state.astype(mx.float32)
    if _use_wy(batch, seq_len, n_heads, head_k, head_v):
        return _gdp_wy(q, k, v, g, beta, state_in, mask, return_all_states)

    k_chunks = head_k // 32
    k_per_lane = head_k // 8
    has_mask = mask is not None
    kernel = _get_gdp_kernel(has_mask, k_chunks, return_all_states=return_all_states)

    inputs = [
        mx.contiguous(q),
        mx.contiguous(k),
        mx.contiguous(v),
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if has_mask:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))

    y, state_out = kernel(
        inputs=inputs,
        template=[
            ("T_IO", io_dtype),
            ("DV", head_v),
            ("DK", head_k),
            ("H_STEPS", h_steps),
            ("K_PER_LANE", k_per_lane),
            ("K_CHUNKS", k_chunks),
        ],
        grid=(32, head_v // 4, batch * n_heads),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (batch, seq_len, n_heads, head_v, head_k)
            if return_all_states
            else (batch, n_heads, head_v, head_k),
        ],
        output_dtypes=[io_dtype, mx.float32],
    )
    return y, state_out


@partial(mx.compile, shapeless=True)
def _gdp_gates(
    decay: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    lower_bound: float | None,
) -> tuple[mx.array, mx.array]:
    log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
        decay.astype(mx.float32) + dt_bias.astype(mx.float32)
    )
    if lower_bound is not None:
        log_decay = mx.maximum(log_decay, lower_bound)
    return mx.exp(log_decay), mx.sigmoid(beta_logits.astype(mx.float32))


class RMSNormGated(nn.Module):
    """Mamba2-style grouped RMSNorm with SiLU gating before normalization."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if self.group_size == 64:
            return rms_norm_gated_64(x, gate, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        shape = xf.shape
        xg = xf.reshape(*shape[:-1], -1, self.group_size)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + self.eps)).reshape(shape)
        return (normed * self.weight.astype(mx.float32)).astype(orig_dtype)


class MistralGDPAttention(nn.Module):
    """Mistral Large 5 Gated DeltaProduct linear-attention mixer."""

    offloaded_prefill = False

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm = RMSNormGated(
            self.output_dim, group_size=self.head_v_dim, eps=config.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        gdn_sink: list[Any] | None = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape

        qkv_gate = self.wqkv_gate(x)
        gate = qkv_gate[..., self.conv_dim :]

        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )

        if (
            mask is None
            and 1 <= seq_len <= 16
            and self.conv_kernel_size == 4
            and (cache is None or cache.lengths is None)
            and qkv_gate.dtype in (mx.bfloat16, mx.float16)
            and conv_state.dtype == qkv_gate.dtype
            and self.conv1d.weight.dtype == qkv_gate.dtype
            and mx.default_device() == mx.gpu
        ):
            capture_input = gdn_sink is not None
            q_flat, k_flat, v_flat, conv_out = gdp_conv_silu_split(
                qkv_gate,
                conv_state,
                self.conv1d.weight,
                q_dim=self.q_dim,
                k_dim=self.k_dim,
                v_dim=self.v_dim,
                capture_input=capture_input,
            )
            if capture_input:
                conv_input = conv_out
                if cache is not None:
                    cache[0] = conv_input[:, -(self.conv_kernel_size - 1) :, :]
            else:
                conv_input = None
                if cache is not None:
                    cache[0] = conv_out
            q = q_flat.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
            k = k_flat.reshape(
                batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
            )
            v = v_flat.reshape(
                batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
            )
        else:
            mixed_qkv = qkv_gate[..., : self.conv_dim]
            if mask is not None:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                if cache.lengths is not None:
                    ends = mx.clip(cache.lengths, 0, seq_len)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    state = conv_input[:, -n_keep:, :]
                    cache[0] = mx.contiguous(state) if seq_len > 8 else state
            mixed_qkv = nn.silu(self.conv1d(conv_input))

            q, k, v = mx.split(
                mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1
            )
            q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
            k = k.reshape(
                batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
            )
            v = v.reshape(
                batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
            )

        g, beta = _gdp_gates(
            decay, beta_logits, self.A_log, self.dt_bias, self.decay_lower_bound
        )

        state = cache[1] if cache is not None else None
        capture_snapshot = gdn_sink is not None and 1 < seq_len <= 8
        out, state_out = gdp_recurrence(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            mask=mask,
            return_all_states=capture_snapshot,
        )
        if capture_snapshot:
            new_state = state_out[:, -1]
            gdn_sink.append(("snapshot", state_out, conv_input, self.conv_kernel_size))
        else:
            new_state = state_out
            if gdn_sink is not None:
                gdn_sink.append(
                    (q, k, v, g, beta, state, conv_input, self.conv_kernel_size, mask)
                )
        if cache is not None:
            cache[1] = new_state
            cache.advance(seq_len)

        out = out.reshape(batch, seq_len, self.output_dim)
        out = self.o_norm(out, gate)
        out = self.o_proj(out)
        if self.offloaded_prefill and cache is not None and seq_len > 8:
            mx.async_eval(out, cache[0])
        return out
