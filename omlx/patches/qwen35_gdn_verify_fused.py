# SPDX-License-Identifier: Apache-2.0
#
# The recurrence keeps the thread layout of mlx-vlm's gated_delta kernel
# (MIT, https://github.com/Blaizzy/mlx-vlm).
"""Fused Qwen3.5 GDN verify recurrence with deferred state commit.

The stock speculative verify runs, per GDN layer, the gate/beta ops, a
recurrence kernel that also stores the state after every draft position,
the gated RMSNorm and its SiLU gate. On the 27B the stored states alone are
about 1 GB per verify.

This module runs the gates, both state passes and the recurrence in one
launch per layer, then the gated norm in a second one, and stores no
per-position state. The cache records the block's k/v/a/b rows instead. A commit keeps
``m`` positions by assigning a lazy replay of those rows to the state slot.
The next verify launch detects that pending replay and applies it in
registers before its own block, so the replay costs no extra launch or state
read. Any other reader of the slot evaluates the lazy replay normally.

The arithmetic follows the stock chain: the per-row reduction order of
``gated_delta_update``, the bf16 or fp16 rounding points of ``compute_g`` and
``sigmoid``, MLX ``rms_norm`` and ``_precise_swiglu``. The decay helpers use
precise transcendentals, and the SiLU gate follows the installed MLX build. The result is bit-exact on M3 and
later GPUs. On M1/M2 MLX's own softplus rounds very small values differently,
so the decay of such rows can differ by one ulp.
"""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from ..utils.hardware import get_apple_gpu_generation
from . import qwen35_verify_qmm

logger = logging.getLogger(__name__)

_KERNELS: dict = {}
_PATCHED = False
_NORM_CLASS: type | None = None

_HELPERS = """
template <typename InT>
inline float gdn_decay(InT a, InT dt, float neg_a) {
    InT s = a + dt;
    InT zero = InT(0);
    InT hi = s > zero ? s : zero;
    InT lo = s > zero ? zero : s;
    InT sp;
    if (metal::isnan(s)) {
        sp = s;
    } else if (lo == -metal::numeric_limits<InT>::infinity()
               || hi == metal::numeric_limits<InT>::infinity()) {
        sp = hi;
    } else {
        InT e = static_cast<InT>(metal::precise::exp(static_cast<float>(lo - hi)));
        float xp1 = 1.0f + static_cast<float>(e);
        InT l1p;
        if (xp1 == metal::numeric_limits<float>::max()) {
            l1p = metal::numeric_limits<InT>::max();
        } else if (xp1 == 1.0f) {
            l1p = e;
        } else {
            l1p = static_cast<InT>(e * (metal::precise::log(xp1) / (xp1 - 1.0f)));
        }
        sp = hi + l1p;
    }
    return metal::precise::exp(neg_a * static_cast<float>(sp));
}

// MLX's Sigmoid functor, rounded to InT once.
template <typename InT>
inline float gdn_beta(InT x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return static_cast<float>(static_cast<InT>((x < InT(0)) ? y : 1 - y));
}

// MLX's half softplus rounds every half op, which fast math would
// fuse away here, so each step runs in float and rounds to half explicitly.
inline half gdn_h(float x) {
    return static_cast<half>(x);
}

inline float gdn_decay(half a, half dt, float neg_a) {
    half s = gdn_h(static_cast<float>(a) + static_cast<float>(dt));
    half hi = s > half(0) ? s : half(0);
    half lo = s > half(0) ? half(0) : s;
    half sp;
    if (metal::isnan(s)) {
        sp = s;
    } else if (lo == -metal::numeric_limits<half>::infinity()
               || hi == metal::numeric_limits<half>::infinity()) {
        sp = hi;
    } else {
        half d = gdn_h(static_cast<float>(lo) - static_cast<float>(hi));
        float e = static_cast<float>(gdn_h(metal::precise::exp(static_cast<float>(d))));
        // MLX's float log1p on the half exp; the sum rounds once.
        float xp1 = 1.0f + e;
        float l1p;
        if (xp1 == metal::numeric_limits<float>::max()) {
            l1p = metal::numeric_limits<float>::max();
        } else if (xp1 == 1.0f) {
            l1p = e;
        } else {
            l1p = e * metal::precise::divide(metal::precise::log(xp1), xp1 - 1.0f);
        }
        sp = gdn_h(static_cast<float>(hi) + l1p);
    }
    return metal::precise::exp(neg_a * static_cast<float>(sp));
}

"""

_PROLOGUE = """
    constexpr int NK = Dk / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint n = thread_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);
    uint dv = thread_position_in_grid.y;
    float st[NK];
    {
        auto s = state_in + (n * Dv + dv) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i)
            st[i] = static_cast<float>(s[i]);
    }
    float neg_a = -metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb = dt_bias[hv];
"""

_REPLAY = """
    {
        int keep = keep_rows[b_idx];
        float lane_g = 0.0f, lane_b = 0.0f;
        if (int(lane) < keep) {
            int gi = (b_idx * P + lane) * Hv + hv;
            lane_g = gdn_decay(pa[gi], dtb, neg_a);
            lane_b = gdn_beta(pb[gi]);
        }
        for (int t = 0; t < keep; ++t) {
            float gt = simd_shuffle(lane_g, ushort(t));
            float bt = simd_shuffle(lane_b, ushort(t));
            auto kp = pk + ((b_idx * P + t) * Hk + hk) * Dk + lane * NK;
            float kv = 0.0f;
            for (int i = 0; i < NK; ++i) {
                st[i] = st[i] * gt;
                kv += st[i] * kp[i];
            }
            kv = simd_sum(kv);
            float delta = (pv[((b_idx * P + t) * Hv + hv) * Dv + dv] - kv) * bt;
            for (int i = 0; i < NK; ++i)
                st[i] = st[i] + kp[i] * delta;
        }
        auto o = state_out + (n * Dv + dv) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i)
            o[i] = st[i];
    }
"""

_MAIN = """
    float lane_g = 0.0f, lane_b = 0.0f;
    if (int(lane) < T) {
        int gi = (b_idx * T + lane) * Hv + hv;
        lane_g = gdn_decay(a[gi], dtb, neg_a);
        lane_b = gdn_beta(b[gi]);
    }
    for (int t = 0; t < T; ++t) {
        float gt = simd_shuffle(lane_g, ushort(t));
        float bt = simd_shuffle(lane_b, ushort(t));
        auto kp = k + ((b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        auto qp = q + ((b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        float kv = 0.0f;
        for (int i = 0; i < NK; ++i) {
            st[i] = st[i] * gt;
            kv += st[i] * kp[i];
        }
        kv = simd_sum(kv);
        float delta = (v[((b_idx * T + t) * Hv + hv) * Dv + dv] - kv) * bt;
        float acc = 0.0f;
        for (int i = 0; i < NK; ++i) {
            st[i] = st[i] + kp[i] * delta;
            acc += st[i] * qp[i];
        }
        acc = simd_sum(acc);
        if (lane == 0)
            y[((b_idx * T + t) * Hv + hv) * Dv + dv] = static_cast<InT>(acc);
    }
"""

_TREE_TRANSFORM = """
    constexpr int NK = Dk / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint r = thread_position_in_grid.y;
    uint n = thread_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);

    float neg_a = -metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb = dt_bias[hv];
    float lane_g = 0.0f, lane_b = 0.0f;
    if (int(lane) < T) {
        int gi = (b_idx * T + int(lane)) * Hv + hv;
        lane_g = gdn_decay(a[gi], dtb, neg_a);
        lane_b = gdn_beta(b[gi]);
    }

    float z[NK];
    auto qp = q + ((b_idx * T + r) * Hk + hk) * Dk + lane * NK;
    for (int i = 0; i < NK; ++i)
        z[i] = static_cast<float>(qp[i]);

    uint anc = ancestors[b_idx * T + r];
    uint c_base = (n * T + r) * T;
    if (int(lane) < T)
        c_out[c_base + lane] = 0.0f;

    for (int j = int(r); j >= 0; --j) {
        if (!((anc >> j) & 1u))
            continue;
        float gj = simd_shuffle(lane_g, ushort(j));
        float bj = simd_shuffle(lane_b, ushort(j));
        auto kp = k + ((b_idx * T + j) * Hk + hk) * Dk + lane * NK;
        float kv = 0.0f;
        for (int i = 0; i < NK; ++i)
            kv += static_cast<float>(kp[i]) * z[i];
        kv = simd_sum(kv);
        float cj = bj * kv;
        if (lane == 0)
            c_out[c_base + j] = cj;
        for (int i = 0; i < NK; ++i)
            z[i] = gj * (z[i] - cj * static_cast<float>(kp[i]));
    }

    auto zp = z_out + (n * T + r) * Dk + lane * NK;
    for (int i = 0; i < NK; ++i)
        zp[i] = z[i];
"""

_TREE_APPLY = """
    for (int r = 0; r < T; ++r) {
        auto zp = z_in + (n * T + r) * Dk + lane * NK;
        float acc = 0.0f;
        for (int i = 0; i < NK; ++i)
            acc += st[i] * zp[i];
        acc = simd_sum(acc);
        if (lane == 0) {
            uint anc = ancestors[b_idx * T + r];
            uint c_base = (n * T + r) * T;
            for (int j = 0; j <= r; ++j) {
                if ((anc >> j) & 1u) {
                    acc += c_in[c_base + j]
                        * static_cast<float>(v[((b_idx * T + j) * Hv + hv) * Dv + dv]);
                }
            }
            y[((b_idx * T + r) * Hv + hv) * Dv + dv] = static_cast<InT>(acc);
        }
    }
"""

_TREE_FUSED_PROLOGUE = """
    constexpr int NK = Dk / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint n = threadgroup_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);

    threadgroup InT y_tg[T * 128];

    float neg_a = -metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb = dt_bias[hv];
"""

_TREE_FUSED_BODY_NO_REPLAY = """
    for (uint dv0 = sg * 16; dv0 < sg * 16 + 16; dv0 += 2) {
        uint dv1 = dv0 + 1;
        float st0[NK], st1[NK];
        auto s0 = state_in + (n * Dv + dv0) * Dk + lane * NK;
        auto s1 = state_in + (n * Dv + dv1) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i) {
            st0[i] = static_cast<float>(s0[i]);
            st1[i] = static_cast<float>(s1[i]);
        }
        for (int r = 0; r < T; ++r) {
            auto zp = z_in + (n * T + r) * Dk + lane * NK;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int i = 0; i < NK; ++i) {
                float zv = zp[i];
                acc0 += st0[i] * zv;
                acc1 += st1[i] * zv;
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0) {
                uint anc = ancestors[b_idx * T + r];
                uint c_base = (n * T + r) * T;
                for (int j = 0; j <= r; ++j) {
                    if ((anc >> j) & 1u) {
                        float cj = c_in[c_base + j];
                        uint vbase = ((b_idx * T + j) * Hv + hv) * Dv;
                        acc0 += cj * static_cast<float>(v[vbase + dv0]);
                        acc1 += cj * static_cast<float>(v[vbase + dv1]);
                    }
                }
                y_tg[r * 128 + dv0] = static_cast<InT>(acc0);
                y_tg[r * 128 + dv1] = static_cast<InT>(acc1);
            }
        }
    }
"""

_TREE_FUSED_BODY_REPLAY = """
    int keep = keep_rows[b_idx];
    float lane_g = 0.0f, lane_b = 0.0f;
    if (int(lane) < keep) {
        int gi = (b_idx * P + int(lane)) * Hv + hv;
        lane_g = gdn_decay(pa[gi], dtb, neg_a);
        lane_b = gdn_beta(pb[gi]);
    }
    for (uint dv0 = sg * 16; dv0 < sg * 16 + 16; dv0 += 2) {
        uint dv1 = dv0 + 1;
        float st0[NK], st1[NK];
        auto s0 = state_in + (n * Dv + dv0) * Dk + lane * NK;
        auto s1 = state_in + (n * Dv + dv1) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i) {
            st0[i] = static_cast<float>(s0[i]);
            st1[i] = static_cast<float>(s1[i]);
        }
        for (int t = 0; t < keep; ++t) {
            float gt = simd_shuffle(lane_g, ushort(t));
            float bt = simd_shuffle(lane_b, ushort(t));
            auto kp = pk + ((b_idx * P + t) * Hk + hk) * Dk + lane * NK;
            float kv0 = 0.0f, kv1 = 0.0f;
            for (int i = 0; i < NK; ++i) {
                float kvi = static_cast<float>(kp[i]);
                st0[i] = st0[i] * gt;
                st1[i] = st1[i] * gt;
                kv0 += st0[i] * kvi;
                kv1 += st1[i] * kvi;
            }
            kv0 = simd_sum(kv0);
            kv1 = simd_sum(kv1);
            uint pvbase = ((b_idx * P + t) * Hv + hv) * Dv;
            float d0 = (static_cast<float>(pv[pvbase + dv0]) - kv0) * bt;
            float d1 = (static_cast<float>(pv[pvbase + dv1]) - kv1) * bt;
            for (int i = 0; i < NK; ++i) {
                float kvi = static_cast<float>(kp[i]);
                st0[i] = st0[i] + kvi * d0;
                st1[i] = st1[i] + kvi * d1;
            }
        }
        auto o0 = state_out + (n * Dv + dv0) * Dk + lane * NK;
        auto o1 = state_out + (n * Dv + dv1) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i) {
            o0[i] = st0[i];
            o1[i] = st1[i];
        }
        for (int r = 0; r < T; ++r) {
            auto zp = z_in + (n * T + r) * Dk + lane * NK;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int i = 0; i < NK; ++i) {
                float zv = zp[i];
                acc0 += st0[i] * zv;
                acc1 += st1[i] * zv;
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0) {
                uint anc = ancestors[b_idx * T + r];
                uint c_base = (n * T + r) * T;
                for (int j = 0; j <= r; ++j) {
                    if ((anc >> j) & 1u) {
                        float cj = c_in[c_base + j];
                        uint vbase = ((b_idx * T + j) * Hv + hv) * Dv;
                        acc0 += cj * static_cast<float>(v[vbase + dv0]);
                        acc1 += cj * static_cast<float>(v[vbase + dv1]);
                    }
                }
                y_tg[r * 128 + dv0] = static_cast<InT>(acc0);
                y_tg[r * 128 + dv1] = static_cast<InT>(acc1);
            }
        }
    }
"""

_TREE_FUSED_EPILOGUE = """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < T; r += 8) {
        auto yp = y_tg + r * 128 + lane * 4;
        float x[4];
        float ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            x[i] = static_cast<float>(yp[i]);
            ss += x[i] * x[i];
        }
        ss = simd_sum(ss);
        float inv = metal::precise::rsqrt(ss / 128.0f + EPS);
        uint row_id = (b_idx * uint(T) + uint(r)) * uint(Hv) + hv;
        auto zp = z + row_id * 128 + lane * 4;
        auto op = out + row_id * 128 + lane * 4;
        float part = 0.0f;
        for (int i = 0; i < 4; ++i) {
            InT normed = norm_w[lane * 4 + i] * static_cast<InT>(x[i] * inv);
            float g = static_cast<float>(zp[i]);
            float sy = 1 / (1 + SIGMOID_EXP(metal::abs(g)));
            float sig = (g < 0) ? sy : 1 - sy;
            InT o = static_cast<InT>((g * sig) * static_cast<float>(normed));
            op[i] = o;
            part += float(o);
        }
        for (int off = 1; off < 16; off <<= 1)
            part += simd_shuffle_xor(part, ushort(off));
        if ((lane & 15) == 0)
            xs[row_id * 2 + lane / 16] = part;
    }
"""

# One simdgroup per (row, head) of 128 values: MLX rms_norm then the
# fp32 SiLU gate of ``_precise_swiglu``.
_NORM_GATE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    auto yp = y + row * 128 + lane * 4;
    float x[4];
    float ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        x[i] = yp[i];
        ss += x[i] * x[i];
    }
    ss = simd_sum(ss);
    float inv = metal::precise::rsqrt(ss / 128.0f + EPS);
    auto zp = z + row * 128 + lane * 4;
    auto op = out + row * 128 + lane * 4;
    float part = 0.0f;
    for (int i = 0; i < 4; ++i) {
        InT normed = norm_w[lane * 4 + i] * static_cast<InT>(x[i] * inv);
        float g = static_cast<float>(zp[i]);
        // Match the installed MLX float32 sigmoid arithmetic.
        float sy = 1 / (1 + SIGMOID_EXP(metal::abs(g)));
        float sig = (g < 0) ? sy : 1 - sy;
        InT o = static_cast<InT>((g * sig) * static_cast<float>(normed));
        op[i] = o;
        part += float(o);
    }
    // Per-64 sums of the output feed the out projection.
    for (int off = 1; off < 16; off <<= 1)
        part += simd_shuffle_xor(part, ushort(off));
    if ((lane & 15) == 0)
        xs[row * 2 + lane / 16] = part;
"""


def _kernel(main: bool, replay: bool):
    key = (main, replay)
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel
    inputs = ["state_in", "A_log", "dt_bias"]
    outputs = []
    body = _PROLOGUE
    if replay:
        inputs += ["pk", "pv", "pa", "pb", "keep_rows"]
        outputs.append("state_out")
        body += _REPLAY
    if main:
        inputs += ["q", "k", "v", "a", "b"]
        outputs.insert(0, "y")
        body += _MAIN
    name = "omlx_gdn_verify" + ("_main" if main else "") + ("_replay" if replay else "")
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        source=body,
        header=_HELPERS,
    )
    _KERNELS[key] = kernel
    return kernel


@cache
def _sigmoid_exp():
    """Match served SiLU across all gate encodings before fusing the norm.

    Released and nightly MLX builds differ in their float32 exponential.
    Probe both expressions once; decline fusion if neither is equivalent.
    """
    from mlx_vlm.models.qwen3_5.language import _precise_swiglu

    encodings = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    gates = mx.concatenate(
        [
            encodings.view(dtype).astype(mx.float32)
            for dtype in (mx.float16, mx.bfloat16)
        ]
    )
    expected = _precise_swiglu(gates, gates, mx.ones_like(gates))
    for expression in ("metal::exp", "metal::precise::exp"):
        kernel = mx.fast.metal_kernel(
            name="omlx_gdn_sigmoid_probe",
            input_names=["gates"],
            output_names=["out"],
            source="""
                uint i = thread_position_in_grid.x;
                float g = gates[i];
                float sy = 1 / (1 + EXP(metal::abs(g)));
                out[i] = g * (g < 0 ? sy : 1 - sy);
            """.replace("EXP", expression),
        )
        (actual,) = kernel(
            inputs=[gates],
            grid=(gates.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[gates.shape],
            output_dtypes=[mx.float32],
        )
        same = (actual == expected) | (mx.isnan(actual) & mx.isnan(expected))
        if mx.all(same).item():
            return expression
    logger.warning("GDN fused norm disabled: unsupported MLX sigmoid arithmetic")
    return None


_MEGA_BODY = """
    constexpr int NK = Dk / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint n = threadgroup_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);

    threadgroup InT sq[T * Dk];
    threadgroup InT sk[T * Dk];
    threadgroup float sy[T * Dv];
    threadgroup float tg_g[T];
    threadgroup float tg_b[T];
    __REPLAY_DECL__

    float neg_a = -metal::precise::exp(static_cast<float>(A_log[hv]));
    InT dtb = dt_bias[hv];

    for (int t = int(sg); t < T; t += 8) {
        auto qp = q + ((b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        auto kp = k + ((b_idx * T + t) * Hk + hk) * Dk + lane * NK;
        for (int i = 0; i < NK; ++i) {
            sq[t * Dk + lane * NK + i] = qp[i];
            sk[t * Dk + lane * NK + i] = kp[i];
        }
    }
    if (sg == 0 && int(lane) < T) {
        int gi = (b_idx * T + lane) * Hv + hv;
        tg_g[lane] = gdn_decay(a[gi], dtb, neg_a);
        tg_b[lane] = gdn_beta(b[gi]);
    }
    __REPLAY_LOAD__
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int PAIRS = Dv / 16;
    auto st_base = state_in + n * Dv * Dk + lane * NK;
    __REPLAY_OUT_BASE__

    float st0[NK], st1[NK];
    float nx0[NK], nx1[NK];
    {
        uint dv0 = sg * 2;
        uint dv1 = dv0 + 1;
        auto s0 = st_base + dv0 * Dk;
        auto s1 = st_base + dv1 * Dk;
        for (int i = 0; i < NK; ++i) {
            st0[i] = static_cast<float>(s0[i]);
            st1[i] = static_cast<float>(s1[i]);
        }
    }

    for (int pair = 0; pair < PAIRS; ++pair) {
        uint dv0 = sg * 2 + uint(pair) * 16;
        uint dv1 = dv0 + 1;
        if (pair + 1 < PAIRS) {
            uint ndv0 = dv0 + 16;
            uint ndv1 = ndv0 + 1;
            auto s0 = st_base + ndv0 * Dk;
            auto s1 = st_base + ndv1 * Dk;
            for (int i = 0; i < NK; ++i) {
                nx0[i] = static_cast<float>(s0[i]);
                nx1[i] = static_cast<float>(s1[i]);
            }
        }
        __REPLAY_STEP__
        for (int t = 0; t < T; ++t) {
            float gt = tg_g[t];
            float bt = tg_b[t];
            auto kp = sk + t * Dk + lane * NK;
            auto qp = sq + t * Dk + lane * NK;
            float kv0 = 0.0f, kv1 = 0.0f;
            float kreg[NK];
            for (int i = 0; i < NK; ++i) {
                kreg[i] = static_cast<float>(kp[i]);
                st0[i] *= gt;
                st1[i] *= gt;
                kv0 += st0[i] * kreg[i];
                kv1 += st1[i] * kreg[i];
            }
            kv0 = simd_sum(kv0);
            kv1 = simd_sum(kv1);
            uint vbase = ((b_idx * T + t) * Hv + hv) * Dv;
            float d0 = (static_cast<float>(v[vbase + dv0]) - kv0) * bt;
            float d1 = (static_cast<float>(v[vbase + dv1]) - kv1) * bt;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int i = 0; i < NK; ++i) {
                float qv = static_cast<float>(qp[i]);
                st0[i] += kreg[i] * d0;
                st1[i] += kreg[i] * d1;
                acc0 += st0[i] * qv;
                acc1 += st1[i] * qv;
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0) {
                sy[t * Dv + dv0] = static_cast<float>(static_cast<InT>(acc0));
                sy[t * Dv + dv1] = static_cast<float>(static_cast<InT>(acc1));
            }
        }
        if (pair + 1 < PAIRS) {
            for (int i = 0; i < NK; ++i) {
                st0[i] = nx0[i];
                st1[i] = nx1[i];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = int(sg); t < T; t += 8) {
        uint row = (b_idx * T + t) * Hv + hv;
        auto yp = sy + t * Dv + lane * 4;
        float x[4];
        float ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            x[i] = yp[i];
            ss += x[i] * x[i];
        }
        ss = simd_sum(ss);
        float inv = metal::precise::rsqrt(ss / 128.0f + EPS);
        auto zp = z + row * 128 + lane * 4;
        auto op = out + row * 128 + lane * 4;
        float part = 0.0f;
        for (int i = 0; i < 4; ++i) {
            InT normed = norm_w[lane * 4 + i] * static_cast<InT>(x[i] * inv);
            float g = static_cast<float>(zp[i]);
            float sy_g = 1 / (1 + SIGMOID_EXP(metal::abs(g)));
            float sig = (g < 0) ? sy_g : 1 - sy_g;
            InT o = static_cast<InT>((g * sig) * static_cast<float>(normed));
            op[i] = o;
            part += float(o);
        }
        for (int off = 1; off < 16; off <<= 1)
            part += simd_shuffle_xor(part, ushort(off));
        if ((lane & 15) == 0)
            xs[row * 2 + lane / 16] = part;
    }
"""

_MEGA_REPLAY_DECL = """
    threadgroup float tg_pg[32];
    threadgroup float tg_pb[32];
    int keep = keep_rows[b_idx];
"""

_MEGA_REPLAY_LOAD = """
    if (sg == 1 && int(lane) < keep) {
        int gi = (b_idx * P + lane) * Hv + hv;
        tg_pg[lane] = gdn_decay(pa[gi], dtb, neg_a);
        tg_pb[lane] = gdn_beta(pb[gi]);
    }
"""

_MEGA_REPLAY_OUT_BASE = """
    auto so_base = state_out + n * Dv * Dk + lane * NK;
"""

_MEGA_REPLAY_STEP = """
        for (int t = 0; t < keep; ++t) {
            float gt = tg_pg[t];
            float bt = tg_pb[t];
            auto kp = pk + ((b_idx * P + t) * Hk + hk) * Dk + lane * NK;
            float kv0 = 0.0f, kv1 = 0.0f;
            float kreg[NK];
            for (int i = 0; i < NK; ++i) {
                kreg[i] = static_cast<float>(kp[i]);
                st0[i] *= gt;
                st1[i] *= gt;
                kv0 += st0[i] * kreg[i];
                kv1 += st1[i] * kreg[i];
            }
            kv0 = simd_sum(kv0);
            kv1 = simd_sum(kv1);
            uint vbase = ((b_idx * P + t) * Hv + hv) * Dv;
            float d0 = (static_cast<float>(pv[vbase + dv0]) - kv0) * bt;
            float d1 = (static_cast<float>(pv[vbase + dv1]) - kv1) * bt;
            for (int i = 0; i < NK; ++i) {
                st0[i] += kreg[i] * d0;
                st1[i] += kreg[i] * d1;
            }
        }
        auto o0 = so_base + dv0 * Dk;
        auto o1 = so_base + dv1 * Dk;
        for (int i = 0; i < NK; ++i) {
            o0[i] = st0[i];
            o1[i] = st1[i];
        }
"""


_MEGA_REPLAY_PARTS = {
    "__REPLAY_DECL__": _MEGA_REPLAY_DECL,
    "__REPLAY_LOAD__": _MEGA_REPLAY_LOAD,
    "__REPLAY_OUT_BASE__": _MEGA_REPLAY_OUT_BASE,
    "__REPLAY_STEP__": _MEGA_REPLAY_STEP,
}


def _mega_kernel(replay: bool, eps: float):
    key = ("mega", replay, float(eps))
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel
    inputs = ["state_in", "A_log", "dt_bias"]
    outputs = ["out", "xs"]
    body = _MEGA_BODY
    for marker, part in _MEGA_REPLAY_PARTS.items():
        body = body.replace(marker, part if replay else "")
    if replay:
        inputs += ["pk", "pv", "pa", "pb", "keep_rows"]
        outputs.append("state_out")
    inputs += ["q", "k", "v", "a", "b", "z", "norm_w"]
    body = body.replace("SIGMOID_EXP", _sigmoid_exp()).replace(
        "EPS", f"{float(eps)!r}f"
    )
    name = (
        "omlx_gdn_verify_mega"
        + ("_replay" if replay else "")
        + "_eps"
        + f"{eps:.0e}".replace("-", "m")
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        source=body,
        header=_HELPERS,
    )
    _KERNELS[key] = kernel
    return kernel


def _norm_gate_kernel(eps: float):
    key = ("norm_gate", float(eps))
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name="omlx_gdn_norm_gate_eps" + f"{eps:.0e}".replace("-", "m"),
            input_names=["y", "z", "norm_w"],
            output_names=["out", "xs"],
            source=_NORM_GATE.replace("EPS", f"{float(eps)!r}f").replace(
                "SIGMOID_EXP", _sigmoid_exp()
            ),
        )
        _KERNELS[key] = kernel
    return kernel


def _geometry(layer, batch):
    return dict(
        Hk=layer.num_k_heads,
        Hv=layer.num_v_heads,
        Dk=layer.head_k_dim,
        Dv=layer.head_v_dim,
        grid=(32, layer.head_v_dim, batch * layer.num_v_heads),
    )


def replay_eligible(layer, q, cache, length) -> bool:
    """One bf16/fp16 block over the whole speculative window that replay can commit."""
    transaction = getattr(cache, "_speculation", None)
    state = cache[1]
    return (
        _PATCHED
        and transaction is not None
        and transaction["length"] == length
        and 1 not in transaction["records"]
        and q.dtype in (mx.bfloat16, mx.float16)
        and layer.head_k_dim == 128
        and layer.head_v_dim == 128
        and layer.num_v_heads % layer.num_k_heads == 0
        and layer.A_log.dtype == q.dtype
        and layer.dt_bias.dtype == q.dtype
        and (state is None or state.dtype == mx.float32)
        and (state is None or state.shape[0] == q.shape[0])
        and length <= 32
    )


def fused_eligible(layer, q, cache, length) -> bool:
    """A replayable block whose stock norm the fused kernel also computes."""
    return (
        replay_eligible(layer, q, cache, length)
        and isinstance(layer.norm, _NORM_CLASS)
        and layer.norm.weight.dtype == q.dtype
        and _sigmoid_exp() is not None
    )


def replay_state(layer, base, rows, keep):
    """State after the first ``keep[b]`` recorded rows of each batch row."""
    pk, pv, pa, pb = rows
    geo = _geometry(layer, base.shape[0])
    (state,) = _kernel(False, True)(
        inputs=[base, layer.A_log, layer.dt_bias, pk, pv, pa, pb, keep],
        template=[
            ("InT", pk.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("Dv", geo["Dv"]),
            ("P", pk.shape[1]),
        ],
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=[base.shape],
        output_dtypes=[mx.float32],
    )
    return state


def verify_block(layer, cache, q, k, v, a, b, z):
    """Gated RMSNorm output of one verify block; records the block for commit.

    Returns ``(B, T, Hv * Dv)`` with its per-64 sums registered for the out
    projection. ``cache[1]`` becomes the lazy state after
    the whole block, and the speculative record keeps the block rows.
    """
    batch, length = q.shape[:2]
    geo = _geometry(layer, batch)
    state = cache[1]
    if state is None:
        state = mx.zeros((batch, geo["Hv"], geo["Dv"], geo["Dk"]), dtype=mx.float32)
    pending = getattr(cache, "_omlx_gdn_pending", None)
    replay = pending is not None and pending[0] is state
    a = a.reshape(batch, length, geo["Hv"])
    b = b.reshape(batch, length, geo["Hv"])
    z = z.reshape(batch, length, geo["Hv"], geo["Dv"])
    inputs = [state, layer.A_log, layer.dt_bias]
    template = [
        ("InT", q.dtype),
        ("Hk", geo["Hk"]),
        ("Hv", geo["Hv"]),
        ("Dk", geo["Dk"]),
        ("Dv", geo["Dv"]),
        ("T", length),
    ]
    output_shapes = [(batch, length, geo["Hv"], geo["Dv"])]
    output_dtypes = [q.dtype]
    if replay:
        _, base, rows, keep = pending
        inputs = [base, layer.A_log, layer.dt_bias, *rows, keep]
        template.append(("P", rows[0].shape[1]))
        output_shapes.append(base.shape)
        output_dtypes.append(mx.float32)
    if length <= 16 and get_apple_gpu_generation() >= 17:
        width = geo["Hv"] * geo["Dv"]
        out, sums, *final = _mega_kernel(replay, layer.norm.eps)(
            inputs=inputs + [q, k, v, a, b, z, layer.norm.weight],
            template=template,
            grid=(32, 8, batch * geo["Hv"]),
            threadgroup=(32, 8, 1),
            output_shapes=[(batch, length, width), (batch * length, width // 64)]
            + output_shapes[1:],
            output_dtypes=[q.dtype, mx.float32] + output_dtypes[1:],
        )
        qwen35_verify_qmm.register_group_sums(out, sums)
        start = final[0] if replay else state
        record_block(cache, 1, layer, start, (k, v, a, b), length)
        return out
    inputs += [q, k, v, a, b]
    outs = _kernel(True, replay)(
        inputs=inputs,
        template=template,
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    rows_total = batch * length * geo["Hv"]
    width = geo["Hv"] * geo["Dv"]
    out, sums = _norm_gate_kernel(layer.norm.eps)(
        inputs=[outs[0], z, layer.norm.weight],
        template=[("InT", q.dtype)],
        grid=(32, rows_total, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, length, width), (batch * length, width // 64)],
        output_dtypes=[q.dtype, mx.float32],
    )
    qwen35_verify_qmm.register_group_sums(out, sums)
    start = outs[1] if replay else state
    rows = (k, v, a, b)
    record_block(cache, 1, layer, start, rows, length)
    return out


def _tree_transform_kernel():
    key = ("tree_transform",)
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name="omlx_gdn_tree_transform",
            input_names=["q", "k", "a", "b", "A_log", "dt_bias", "ancestors"],
            output_names=["z_out", "c_out"],
            source=_TREE_TRANSFORM,
            header=_HELPERS,
        )
        _KERNELS[key] = kernel
    return kernel


def _tree_apply_kernel(replay: bool):
    key = ("tree_apply", replay)
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel
    inputs = ["state_in", "A_log", "dt_bias"]
    outputs = ["y"]
    body = _PROLOGUE
    if replay:
        inputs += ["pk", "pv", "pa", "pb", "keep_rows"]
        outputs.append("state_out")
        body += _REPLAY
    inputs += ["z_in", "c_in", "v", "ancestors"]
    body += _TREE_APPLY
    name = "omlx_gdn_tree_apply" + ("_replay" if replay else "")
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        source=body,
        header=_HELPERS,
    )
    _KERNELS[key] = kernel
    return kernel


def _tree_fused_kernel(replay: bool, eps: float):
    key = ("tree_fused", replay, float(eps))
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel
    inputs = ["state_in", "A_log", "dt_bias"]
    outputs = ["out", "xs"]
    body = _TREE_FUSED_PROLOGUE
    if replay:
        inputs += ["pk", "pv", "pa", "pb", "keep_rows"]
        outputs.append("state_out")
        body += _TREE_FUSED_BODY_REPLAY
    else:
        body += _TREE_FUSED_BODY_NO_REPLAY
    inputs += ["z_in", "c_in", "v", "ancestors", "z", "norm_w"]
    body += _TREE_FUSED_EPILOGUE.replace("EPS", f"{float(eps)!r}f").replace(
        "SIGMOID_EXP", _sigmoid_exp()
    )
    name = (
        "omlx_gdn_tree_fused"
        + ("_replay" if replay else "")
        + "_eps"
        + f"{eps:.0e}".replace("-", "m")
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        source=body,
        header=_HELPERS,
    )
    _KERNELS[key] = kernel
    return kernel


def tree_scan_norm_gate(layer, cache, q, k, v, a, b, z, state, ancestors):
    batch, length = q.shape[:2]
    geo = _geometry(layer, batch)
    sig_exp = _sigmoid_exp()
    if (
        sig_exp is not None
        and geo["Dv"] == 128
        and length <= 16
        and hasattr(layer.norm, "weight")
        and layer.norm.weight.dtype == q.dtype
    ):
        if state is None:
            state = mx.zeros(
                (batch, geo["Hv"], geo["Dv"], geo["Dk"]), dtype=mx.float32
            )
        pending = (
            getattr(cache, "_omlx_gdn_pending", None) if cache is not None else None
        )
        replay = pending is not None and pending[0] is state
        a_r = a.reshape(batch, length, geo["Hv"])
        b_r = b.reshape(batch, length, geo["Hv"])
        z_r = z.reshape(batch, length, geo["Hv"], geo["Dv"])
        ancestors_u = ancestors.reshape(batch, length).astype(mx.uint32)
        z_tr, c_tr = _tree_transform_kernel()(
            inputs=[q, k, a_r, b_r, layer.A_log, layer.dt_bias, ancestors_u],
            template=[
                ("InT", q.dtype),
                ("Hk", geo["Hk"]),
                ("Hv", geo["Hv"]),
                ("Dk", geo["Dk"]),
                ("T", length),
            ],
            grid=(32, length, batch * geo["Hv"]),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (batch * geo["Hv"], length, geo["Dk"]),
                (batch * geo["Hv"], length, length),
            ],
            output_dtypes=[mx.float32, mx.float32],
        )
        width = geo["Hv"] * geo["Dv"]
        inputs = [state, layer.A_log, layer.dt_bias]
        template = [
            ("InT", q.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("Dv", geo["Dv"]),
            ("T", length),
        ]
        output_shapes = [(batch, length, width), (batch * length, width // 64)]
        output_dtypes = [q.dtype, mx.float32]
        if replay:
            _, base, rows, keep = pending
            inputs = [base, layer.A_log, layer.dt_bias, *rows, keep]
            template.append(("P", rows[0].shape[1]))
            output_shapes.append(base.shape)
            output_dtypes.append(mx.float32)
        inputs += [z_tr, c_tr, v, ancestors_u, z_r, layer.norm.weight]
        outs = _tree_fused_kernel(replay, layer.norm.eps)(
            inputs=inputs,
            template=template,
            grid=(32, 8, batch * geo["Hv"]),
            threadgroup=(32, 8, 1),
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
        )
        qwen35_verify_qmm.register_group_sums(outs[0], outs[1])
        start = outs[2] if replay else state
        return outs[0], start, True
    y, start = tree_scan_with_pending(layer, cache, q, k, v, a, b, state, ancestors)
    return y, start, False


def tree_scan_with_pending(layer, cache, q, k, v, a, b, state, ancestors):
    batch, length = q.shape[:2]
    geo = _geometry(layer, batch)
    if state is None:
        state = mx.zeros((batch, geo["Hv"], geo["Dv"], geo["Dk"]), dtype=mx.float32)
    pending = getattr(cache, "_omlx_gdn_pending", None) if cache is not None else None
    replay = pending is not None and pending[0] is state
    a_r = a.reshape(batch, length, geo["Hv"])
    b_r = b.reshape(batch, length, geo["Hv"])
    ancestors = ancestors.reshape(batch, length).astype(mx.uint32)
    z_tr, c_tr = _tree_transform_kernel()(
        inputs=[q, k, a_r, b_r, layer.A_log, layer.dt_bias, ancestors],
        template=[
            ("InT", q.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("T", length),
        ],
        grid=(32, length, batch * geo["Hv"]),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch * geo["Hv"], length, geo["Dk"]),
            (batch * geo["Hv"], length, length),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    inputs = [state, layer.A_log, layer.dt_bias]
    template = [
        ("InT", q.dtype),
        ("Hk", geo["Hk"]),
        ("Hv", geo["Hv"]),
        ("Dk", geo["Dk"]),
        ("Dv", geo["Dv"]),
        ("T", length),
    ]
    output_shapes = [(batch, length, geo["Hv"], geo["Dv"])]
    output_dtypes = [q.dtype]
    if replay:
        _, base, rows, keep = pending
        inputs = [base, layer.A_log, layer.dt_bias, *rows, keep]
        template.append(("P", rows[0].shape[1]))
        output_shapes.append(base.shape)
        output_dtypes.append(mx.float32)
    inputs += [z_tr, c_tr, v, ancestors]
    outs = _tree_apply_kernel(replay)(
        inputs=inputs,
        template=template,
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    start = outs[1] if replay else state
    return outs[0], start


def verify_tree_block(layer, cache, q, k, v, a, b, z, ancestors):
    batch, length = q.shape[:2]
    geo = _geometry(layer, batch)
    state = cache[1]
    if state is None:
        state = mx.zeros((batch, geo["Hv"], geo["Dv"], geo["Dk"]), dtype=mx.float32)
    pending = getattr(cache, "_omlx_gdn_pending", None)
    replay = pending is not None and pending[0] is state
    a = a.reshape(batch, length, geo["Hv"])
    b = b.reshape(batch, length, geo["Hv"])
    z = z.reshape(batch, length, geo["Hv"], geo["Dv"])
    ancestors = ancestors.reshape(batch, length).astype(mx.uint32)

    z_tr, c_tr = _tree_transform_kernel()(
        inputs=[q, k, a, b, layer.A_log, layer.dt_bias, ancestors],
        template=[
            ("InT", q.dtype),
            ("Hk", geo["Hk"]),
            ("Hv", geo["Hv"]),
            ("Dk", geo["Dk"]),
            ("T", length),
        ],
        grid=(32, length, batch * geo["Hv"]),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch * geo["Hv"], length, geo["Dk"]),
            (batch * geo["Hv"], length, length),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )

    inputs = [state, layer.A_log, layer.dt_bias]
    template = [
        ("InT", q.dtype),
        ("Hk", geo["Hk"]),
        ("Hv", geo["Hv"]),
        ("Dk", geo["Dk"]),
        ("Dv", geo["Dv"]),
        ("T", length),
    ]
    output_shapes = [(batch, length, geo["Hv"], geo["Dv"])]
    output_dtypes = [q.dtype]
    if replay:
        _, base, rows, keep = pending
        inputs = [base, layer.A_log, layer.dt_bias, *rows, keep]
        template.append(("P", rows[0].shape[1]))
        output_shapes.append(base.shape)
        output_dtypes.append(mx.float32)
    inputs += [z_tr, c_tr, v, ancestors]
    outs = _tree_apply_kernel(replay)(
        inputs=inputs,
        template=template,
        grid=geo["grid"],
        threadgroup=(32, 4, 1),
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    rows_total = batch * length * geo["Hv"]
    width = geo["Hv"] * geo["Dv"]
    out, sums = _norm_gate_kernel(layer.norm.eps)(
        inputs=[outs[0], z, layer.norm.weight],
        template=[("InT", q.dtype)],
        grid=(32, rows_total, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(batch, length, width), (batch * length, width // 64)],
        output_dtypes=[q.dtype, mx.float32],
    )
    qwen35_verify_qmm.register_group_sums(out, sums)
    start = outs[1] if replay else state
    rows = (k, v, a, b)
    record_block(cache, 1, layer, start, rows, length)
    return out


def remap_tree_gdn_records(caches, paths: list[list[int]], tree_size: int) -> None:
    if not paths or all(path == list(range(len(path))) for path in paths):
        return
    padded = [path + [path[-1]] * (tree_size - len(path)) for path in paths]
    batch = len(paths)
    if batch == 1:
        idx_1d = mx.array(padded[0], dtype=mx.int32)
    else:
        idx_2d = mx.array(padded, dtype=mx.int32)

    def _gather(arr: mx.array) -> mx.array:
        if batch == 1:
            return arr[:, idx_1d]
        idx = idx_2d.reshape(batch, tree_size, *([1] * (arr.ndim - 2)))
        return mx.take_along_axis(arr, idx, axis=1)

    for cache in caches:
        transaction = getattr(cache, "_speculation", None)
        if transaction is None:
            continue
        records = transaction.get("records")
        if not records:
            continue
        win = records.get(0)
        if win is not None and win[0] == "window_pair":
            _, previous, rows, width = win
            records[0] = ("window_pair", previous, _gather(rows), width)
        rep = records.get(1)
        if rep is not None and rep[0] == "replay":
            _, start, rows, length, layer, _final = rep
            gathered = tuple(_gather(t) for t in rows)
            records[1] = ("replay", start, gathered, length, layer, None)


def record_block(cache, index, layer, start, rows, length):
    """Record a replayable block; the slot holds its lazy final state."""
    full = mx.full((start.shape[0],), length, dtype=mx.int32)
    final = replay_state(layer, start, rows, full)
    record = ("replay", start, rows, int(length), layer, final)
    cache._speculation["records"][int(index)] = record
    cache[index] = final
    cache._omlx_gdn_pending = (final, start, rows, full)


def record_replay(cache, index, layer, start, rows, length, final):
    """Record a block computed outside the fused kernel by its rows only."""
    record = ("replay", start, rows, int(length), layer, final)
    cache._speculation["records"][int(index)] = record
    cache[index] = final


def record_window(cache, index, previous, rows, width):
    """Record a causal window as its previous state plus the block rows.

    The commit slices the kept window from ``rows`` when it lies inside the
    block, so no concatenation runs per verify.
    """
    transaction = cache._speculation
    transaction["records"][int(index)] = ("window_pair", previous, rows, int(width))


def _commit_window(cache, index, record, lengths):
    _, previous, rows, width = record
    if len(set(lengths)) == 1:
        keep = lengths[0]
        if keep == 0:
            state = previous
        elif keep >= width:
            state = rows[:, keep - width : keep]
        else:
            state = mx.concatenate([previous[:, keep:], rows[:, :keep]], axis=1)
    else:
        source = mx.concatenate([previous, rows], axis=1)
        positions = mx.array(lengths, dtype=mx.int32)[:, None] + mx.arange(width)
        positions = positions.reshape(*positions.shape, *([1] * (source.ndim - 2)))
        state = mx.take_along_axis(source, positions, axis=1)
    cache[index] = state


def _commit_replay(cache, index, record, lengths):
    _, start, rows, length, layer, final = record
    if all(value == 0 for value in lengths):
        cache[index] = start
        return
    if all(value == length for value in lengths) and final is not None:
        cache[index] = final
        return
    keep = mx.array(lengths, dtype=mx.int32)
    state = replay_state(layer, start, rows, keep)
    cache[index] = state
    # Only the fused verify of the next block reads the pending replay.
    pending = getattr(cache, "_omlx_gdn_pending", None)
    if pending is not None and pending[1] is start:
        cache._omlx_gdn_pending = (state, start, rows, keep)


def deferred_states_ready(cache, index, length) -> bool:
    """Whether ``record_deferred_states`` can record slot ``index`` for one
    block covering the whole speculative window."""
    transaction = getattr(cache, "_speculation", None)
    return (
        _PATCHED
        and transaction is not None
        and transaction["length"] == length
        and int(index) not in transaction["records"]
    )


def record_deferred_states(cache, index, start, final, length, resolve):
    """Record a recurrent slot without its per-token states: a commit keeping
    ``0 < m < length`` tokens assigns ``resolve(m)`` (a lazy recomputation
    of the state after ``m`` tokens), ``m = length`` keeps ``final`` and
    ``m = 0`` restores ``start``."""
    transaction = cache._speculation
    transaction["records"][int(index)] = ("deferred", start, final, int(length), resolve)


def _commit_deferred(cache, index, record, lengths):
    _, start, final, length, resolve = record
    if len(set(lengths)) != 1:
        raise ValueError("Deferred recurrent states commit one shared length.")
    keep = lengths[0]
    if keep == 0:
        cache[index] = start
    elif keep == length:
        cache[index] = final
    else:
        cache[index] = resolve(keep)


def apply_arrays_cache_replay_patch() -> bool:
    """Teach ArraysCache transactions the ``replay``, ``window_pair`` and
    ``deferred`` kinds."""
    global _PATCHED, _NORM_CLASS
    if _PATCHED:
        return True
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated

    orig_recorded = ArraysCache._recorded_length
    orig_commit = ArraysCache.commit_speculation

    def _recorded_length(self, index):
        record = self._speculation["records"].get(index)
        if record is not None and record[0] in ("replay", "deferred"):
            return record[3]
        if record is not None and record[0] == "window_pair":
            return record[2].shape[1]
        return orig_recorded(self, index)

    def commit_speculation(self, lengths, generation=None):
        transaction = self._speculation
        custom = {}
        if transaction is not None:
            custom = {
                index: record
                for index, record in transaction["records"].items()
                if record[0] in ("replay", "window_pair", "deferred")
            }
        if not custom:
            return orig_commit(self, lengths, generation)
        _, resolved = self.validate_speculation(lengths, generation)
        # The stock commit then sees these slots as untouched.
        for index in custom:
            del transaction["records"][index]
            self.cache[index] = transaction["initial_state"][index]
        orig_commit(self, lengths, generation)
        for index, record in custom.items():
            if record[0] == "replay":
                _commit_replay(self, index, record, resolved)
            elif record[0] == "deferred":
                _commit_deferred(self, index, record, resolved)
            else:
                _commit_window(self, index, record, resolved)

    ArraysCache._recorded_length = _recorded_length
    ArraysCache.commit_speculation = commit_speculation
    _NORM_CLASS = Qwen3_5RMSNormGated
    _PATCHED = True
    logger.info("GDN verify replay commit patch applied")
    return True
