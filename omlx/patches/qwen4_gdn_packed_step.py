# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 GDN step of a packed verify, with the last commit folded in.

Each request owns ``counts[b]`` consecutive rows of the step. Within a block the
state only ever gains one outer product a row, ``delta_t k_t^T``, and decays by a
scalar, so every row reads the state from before the block in one pass and the
rows' effect on each other goes through their keys' dot products.

The step stores its rows' keys, deltas and decays instead of a final state. The
next step adds the rows its request kept to the state while it loads it, so a
commit launches nothing. A cache slot holds that same state as a lazy array for
any other reader.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import mlx.core as mx
from mlx_vlm.models.qwen3_5.language import _qwen3_5_advance_lengths_info

from ..custom_kernels.launch import launches
from . import qwen35_gdn_prework as prework
from .mlx_lm_mtp import packed_rows
from .qwen35_gdn_verify_fused import deferred_states_ready, record_deferred_states
from .qwen35_verify_qmm import is_row_exact_armed

_PENDING = "_omlx_qwen4_gdn_fold"

_PREAMBLE = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.z / uint(HV);
    const uint hv = threadgroup_position_in_grid.z % uint(HV);
    const uint hk = hv / uint(HV / HK);
    constexpr uint simdgroups = uint(DV) / 8;
    constexpr uint WIDE = uint(DK) / 16;
    const uint dv_idx = sg * 8 + lane / 4;
    const uint first_k = (lane % 4) * WIDE * 4;
"""

_FOLD = """
    float4 state[WIDE];
    {
        const uint kept = uint(keeps[b]);
        const uint last = uint(last_keys_shape[2]);
        const device float* from = state_in + ((b * uint(HV) + hv) * uint(DV) + dv_idx) * uint(DK) + first_k;
        const device T* key = last_keys + (b * uint(HK) + hk) * last * uint(DK) + first_k;
        const device float* delta = last_deltas + (b * uint(HV) + hv) * last * uint(DV) + dv_idx;
        const device float* decay = last_decays + (b * uint(HV) + hv) * last;
        float scale = 1.0f;
        for (uint e = 0; e < WIDE; ++e) state[e] = 0.0f;
        for (uint t = kept; t-- > 0;) {
            const float push = scale * delta[t * uint(DV)];
            for (uint e = 0; e < WIDE; ++e) {
                state[e] += push * float4(((const device vec<T, 4>*)(key + t * uint(DK)))[e]);
            }
            scale *= decay[t];
        }
        device float4* to = (device float4*)(state_out + (from - state_in));
        for (uint e = 0; e < WIDE; ++e) {
            state[e] += scale * ((const device float4*)from)[e];
            to[e] = state[e];
        }
    }
"""

_PREWORK = """
    constexpr uint z_off = uint(C);
    constexpr uint b_off = z_off + uint(HV) * uint(DV);
    constexpr uint a_off = b_off + uint(HV);
    constexpr uint P = a_off + uint(HV);
    const uint steps = min(uint(S), uint(counts[b]));
    const device T* rows = proj + uint(first[b]) * P;
    const device T* past = history + (b * uint(history_shape[1]) + uint(keeps[b])) * uint(C);
    device T* window_out = window + b * uint(3 + S) * uint(C);
    threadgroup T tq[S * DK];
    threadgroup T tk[S * DK];
    threadgroup T tv[S * DV];
    threadgroup T ty[S * DV];
    threadgroup float decay[S];
    threadgroup float beta[S];
    threadgroup float2 overlap[S * S];

    for (uint task = sg; task < 3 * steps; task += simdgroups) {
        const uint t = task / 3;
        const uint kind = task % 3;
        const uint channel_base = kind == 0 ? hk * uint(DK)
                                : (kind == 1 ? uint(HK + hk) * uint(DK)
                                             : 2 * uint(HK) * uint(DK) + hv * uint(DV));
        const bool write_window = kind == 2 || hv % uint(HV / HK) == 0;
        T activated[4];
        T squares = T(0);
        for (uint i = 0; i < 4; ++i) {
            const uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 4; ++tap) {
                const uint src = t + tap;
                const T x = src < 3 ? past[src * uint(C) + channel]
                                    : rows[(src - 3) * P + channel];
                acc += float(x) * float(conv_w[channel * 4 + tap]);
            }
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            activated[i] = conv * T((conv < T(0)) ? sy : 1 - sy);
            squares = T(float(squares) + float(T(float(activated[i]) * float(activated[i]))));
            if (write_window) {
                window_out[(3 + t) * uint(C) + channel] = rows[t * P + channel];
                if (t < 3) {
                    window_out[t * uint(C) + channel] = past[t * uint(C) + channel];
                }
                if (t + 1 == steps) {
                    for (uint row = steps; row < 3; ++row) {
                        window_out[row * uint(C) + channel] = past[row * uint(C) + channel];
                    }
                }
            }
        }
        if (kind == 2) {
            for (uint i = 0; i < 4; ++i) tv[t * uint(DV) + lane * 4 + i] = activated[i];
            continue;
        }
        const T total = T(float(T(omlx_l2_row_sum(squares))) + float(T(1e-6f)));
        const T inv = T(metal::precise::rsqrt(float(total)));
        for (uint i = 0; i < 4; ++i) {
            const T unit = T(float(activated[i]) * float(inv));
            if (kind == 0) {
                tq[t * uint(DK) + lane * 4 + i] = T(float(unit) * float(q_scale));
            } else {
                tk[t * uint(DK) + lane * 4 + i] = unit;
                if (write_window) {
                    keys[((b * uint(HK) + hk) * uint(S) + t) * uint(DK) + lane * 4 + i] = unit;
                }
            }
        }
    }
    if (sg == simdgroups - 1 && lane < steps) {
        const T gate = rows[lane * P + b_off + hv];
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gate)));
        beta[lane] = float(T((gate < T(0)) ? sy : 1 - sy));
        const T rate = omlx_softplus(T(float(rows[lane * P + a_off + hv]) + float(dt_bias[hv])));
        decay[lane] = metal::precise::exp(-(metal::precise::exp(float(A_log[hv])) * float(rate)));
        decays[(b * uint(HV) + hv) * uint(S) + lane] = decay[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint cell = sg; cell < steps * steps; cell += simdgroups) {
        const uint t = cell / steps;
        const uint s = cell % steps;
        if (s > t) continue;
        const float4 at_s = float4(((const threadgroup vec<T, 4>*)(tk + s * uint(DK)))[lane]);
        const float4 key = float4(((const threadgroup vec<T, 4>*)(tk + t * uint(DK)))[lane]);
        const float4 query = float4(((const threadgroup vec<T, 4>*)(tq + t * uint(DK)))[lane]);
        const float2 sum = simd_sum(float2(dot(at_s, key), dot(at_s, query)));
        if (lane == 0) overlap[t * uint(S) + s] = sum;
    }
"""

_READ = """
    float2 reads[S];
    for (uint t = 0; t < steps; ++t) {
        const threadgroup vec<T, 4>* k = (const threadgroup vec<T, 4>*)(tk + t * uint(DK) + first_k);
        const threadgroup vec<T, 4>* q = (const threadgroup vec<T, 4>*)(tq + t * uint(DK) + first_k);
        float2 sum = 0.0f;
        for (uint e = 0; e < WIDE; ++e) {
            sum += float2(dot(state[e], float4(k[e])), dot(state[e], float4(q[e])));
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        reads[t] = sum + simd_shuffle_xor(sum, ushort(2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane % 4 == 0) {
        float held = 1.0f;
        float push[S];
        for (uint t = 0; t < steps; ++t) {
            held *= decay[t];
            float2 seen = held * reads[t];
            for (uint s = 0; s < t; ++s) {
                push[s] *= decay[t];
                seen += push[s] * overlap[t * uint(S) + s];
            }
            push[t] = (float(tv[t * uint(DV) + dv_idx]) - seen.x) * beta[t];
            deltas[((b * uint(HV) + hv) * uint(S) + t) * uint(DV) + dv_idx] = push[t];
            ty[t * uint(DV) + dv_idx] = T(seen.y + push[t] * overlap[t * uint(S) + t].y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < steps) {
        const uint at = hv * uint(DV) + lane * 4;
        const device T* z = rows + sg * P + z_off + at;
        device T* to = out + (uint(first[b]) + sg) * uint(HV * DV) + at;
        const float4 y = float4(((const threadgroup vec<T, 4>*)(ty + sg * uint(DV)))[lane]);
        const float inv = metal::precise::rsqrt(simd_sum(dot(y, y)) / float(DV) + float(eps));
        for (uint i = 0; i < 4; ++i) {
            const T normed = norm_w[lane * 4 + i] * T(y[i] * inv);
            const float gate = float(z[i]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
            to[i] = T(float(normed) * (gate < 0.0f ? sy : 1.0f - sy));
        }
    }
"""

_FOLD_INPUTS = ["state_in", "last_keys", "last_deltas", "last_decays", "keeps"]


class _Fold(NamedTuple):
    state: mx.array
    conv: mx.array
    start: mx.array
    tape: tuple[mx.array, mx.array, mx.array]
    keeps: mx.array
    history: mx.array


@functools.cache
def _nothing_kept(batch: int, dtype) -> tuple:
    # mlx: a custom kernel reads arrays under eight elements from constant memory.
    shape = (1, 1, 1, 8)
    keys, none = mx.zeros(shape, dtype=dtype), mx.zeros(shape, dtype=mx.float32)
    return (keys, none, none), mx.zeros((batch,), dtype=mx.int32)


@functools.cache
def _fold_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_gdn_fold_rows",
        input_names=_FOLD_INPUTS,
        output_names=["state_out"],
        source=_PREAMBLE + _FOLD,
    )


@functools.cache
def _step_kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_gdn_packed_step",
        input_names=[
            "proj",
            "first",
            "counts",
            "history",
            "conv_w",
            "q_scale",
            "A_log",
            "dt_bias",
            "norm_w",
            "eps",
            *_FOLD_INPUTS,
        ],
        output_names=["out", "window", "keys", "deltas", "decays", "state_out"],
        header=prework._QWEN4_DECODE_HEADER,
        source=_PREAMBLE + _PREWORK + _FOLD + _READ,
    )


def _geometry(sizes, batch: int) -> dict:
    hk, hv, dk, dv, dtype = sizes
    return {
        "template": [("T", dtype), ("HK", hk), ("HV", hv), ("DK", dk), ("DV", dv)],
        "grid": (32, dv // 8, hv * batch),
        "threadgroup": (32, dv // 8, 1),
    }


def _step(sizes, proj, first, counts, operands, last: _Fold, cap: int):
    hk, hv, dk, dv, dtype = sizes
    batch, channels = last.start.shape[0], last.history.shape[-1]
    launch = _geometry(sizes, batch)
    launch["template"] += [("C", channels), ("S", cap)]
    return _step_kernel()(
        inputs=[
            proj,
            first,
            counts,
            last.history,
            *operands,
            last.start,
            *last.tape,
            last.keeps,
        ],
        output_shapes=[
            (1, proj.shape[1], hv * dv),
            (batch, 3 + cap, channels),
            (batch, hk, cap, dk),
            (batch, hv, cap, dv),
            (batch, hv, cap),
            last.start.shape,
        ],
        output_dtypes=[dtype] * 3 + [mx.float32] * 3,
        **launch,
    )


def _runs(sizes, operands, channels: int, cap: int) -> bool:
    _, hv, dk, dv, dtype = sizes

    def launch():
        state = mx.zeros((1, hv, dv, dk))
        conv = mx.zeros((1, 3, channels), dtype=dtype)
        proj = mx.zeros((1, cap, channels + hv * (dv + 2)), dtype=dtype)
        last = _Fold(state, conv, state, *_nothing_kept(1, dtype), conv)
        first, counts = mx.array([0]), mx.array([cap])
        return _step(sizes, proj, first, counts, operands, last, cap)

    return launches(("qwen4_gdn_packed_step", *sizes, channels, cap), launch)


def verify_rows(layer, rows, mask, cache) -> mx.array | None:
    """The layer's output for the rows ``[1, total, width]`` of a packed verify,
    or None for a layer, cache or step this kernel does not take. The cache gets
    the kept rows at commit."""
    layout = packed_rows.current()
    pending = None if cache is None else cache.__dict__.pop(_PENDING, None)
    if (
        layout is None
        or mask is not None
        or is_row_exact_armed()
        or cache.lengths is not None
        or layout.cap > prework._QWEN4_VERIFY_MAX_ROWS
        or not deferred_states_ready(cache, 1, layout.cap)
    ):
        return None
    plan = prework._qwen4_verify_plan(layer)
    if plan is None:
        return None
    _, _, *operands, hk, hv, dk, dv, in_batch, out_batch = plan
    batch, cap, dtype = layout.requests, layout.cap, operands[0].dtype
    sizes = hk, hv, dk, dv, dtype
    if (
        rows.dtype != dtype
        or not prework._qwen4_states_ok(layer, cache, batch, dtype)
        or not _runs(sizes, operands, cache[0].shape[-1], cap)
    ):
        return None
    if pending is None or pending.state is not cache[1] or pending.conv is not cache[0]:
        nothing = _nothing_kept(batch, dtype)
        pending = _Fold(cache[1], cache[0], cache[1], *nothing, cache[0])
    proj = in_batch(rows)
    if isinstance(proj, tuple):
        proj = mx.concatenate(proj, axis=-1)
    out, window, *tape, start = _step(
        sizes, proj, layout.first, layout.counts, operands, pending, cap
    )

    def commit(kept):
        kept = [kept] * batch if isinstance(kept, int) else kept
        keeps = mx.array(kept, dtype=mx.int32)
        (state,) = _fold_kernel()(
            inputs=[start, *tape, keeps],
            output_shapes=[start.shape],
            output_dtypes=[mx.float32],
            **_geometry(sizes, batch),
        )
        cache.__dict__[_PENDING] = _Fold(state, cache[0], start, tape, keeps, window)
        return state

    cache.record_speculative_window(0, window, 3)
    record_deferred_states(cache, 1, cache[1], None, cap, commit)
    cache.advance(cap)
    _qwen3_5_advance_lengths_info(cache, cap)
    return out_batch(out)
