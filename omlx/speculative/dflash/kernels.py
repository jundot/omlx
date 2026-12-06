# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the DFlash2 dynamic convolutions and candidate selector."""

from __future__ import annotations

import functools

import mlx.core as mx

# Match the per-op rounding of ``_grouped_dynamic_convolve`` in ``OT``.
_CONV_VEC4_BODY = """
    static_assert(GS % 4 == 0, "GS must be a multiple of 4");
    uint e4 = thread_position_in_grid.x;
    uint c4 = e4 % H4;
    uint bl = e4 / H4;
    uint t = bl % L;
    uint g = (c4 * 4) / GS;
    const device vec<XT, 4>* x4 = reinterpret_cast<const device vec<XT, 4>*>(x);
    const device vec<BT, 4>* b4 = reinterpret_cast<const device vec<BT, 4>*>(base);
    device vec<OT, 4>* out4 = reinterpret_cast<device vec<OT, 4>*>(out);
    vec<OT, 4> acc = vec<OT, 4>(OT(0));
    for (int o = 0; o < KS; ++o) {
        vec<XT, 4> xv = int(t) >= o ? x4[e4 - uint(o) * H4] : vec<XT, 4>(XT(0));
        vec<BT, 4> bv = b4[(SET * KS + o) * H4 + c4];
        float dv = float(dyn[((bl * 2 + SET) * KS + o) * G + g]);
        for (int i = 0; i < 4; ++i) {
            OT k = static_cast<OT>(float(bv[i]) + dv);
            OT prod = static_cast<OT>(float(k) * float(xv[i]));
            acc[i] = static_cast<OT>(float(acc[i]) + float(prod));
        }
    }
"""
_CONV_VEC4_STORE = """
    out4[e4] = acc;
"""
_CONV_VEC4_STORE_ADD = """
    const device vec<OT, 4>* res4 = reinterpret_cast<const device vec<OT, 4>*>(res);
    vec<OT, 4> rv = res4[e4];
    out4[e4] = vec<OT, 4>(
        rv[0] + acc[0], rv[1] + acc[1], rv[2] + acc[2], rv[3] + acc[3]);
"""

_CONV_SCALAR_BODY = """
    uint e = thread_position_in_grid.x;
    uint c = e % H;
    uint bl = e / H;
    uint t = bl % L;
    uint g = c / GS;
    OT acc = OT(0);
    for (int o = 0; o < KS; ++o) {
        XT xv = int(t) >= o ? x[e - uint(o) * H] : XT(0);
        BT bv = base[(SET * KS + o) * H + c];
        float dv = float(dyn[((bl * 2 + SET) * KS + o) * G + g]);
        OT k = static_cast<OT>(float(bv) + dv);
        OT prod = static_cast<OT>(float(k) * float(xv));
        acc = static_cast<OT>(float(acc) + float(prod));
    }
"""
_CONV_SCALAR_STORE = """
    out[e] = acc;
"""
_CONV_SCALAR_STORE_ADD = """
    out[e] = res[e] + acc;
"""


@functools.cache
def _conv_kernel(vec4: bool, add_res: bool):
    if vec4:
        body = _CONV_VEC4_BODY
        tail = _CONV_VEC4_STORE_ADD if add_res else _CONV_VEC4_STORE
    else:
        body = _CONV_SCALAR_BODY
        tail = _CONV_SCALAR_STORE_ADD if add_res else _CONV_SCALAR_STORE
    kind = "vec4" if vec4 else "scalar"
    suffix = "_add" if add_res else ""
    input_names = ["x", "dyn", "base", "res"] if add_res else ["x", "dyn", "base"]
    return mx.fast.metal_kernel(
        name=f"omlx_dflash2_conv_{kind}{suffix}",
        input_names=input_names,
        output_names=["out"],
        source=body + tail,
    )


@functools.lru_cache(maxsize=256)
def _conv_launch(
    shape: tuple[int, int, int],
    group_size: int,
    kernel_size: int,
    x_dtype: mx.Dtype,
    base_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    which: int,
    add_res: bool,
):
    batch, length, width = shape
    vec4 = width % 4 == 0 and group_size % 4 == 0
    cols = width // 4 if vec4 else width
    total = batch * length * cols
    return (
        _conv_kernel(vec4, add_res),
        (
            ("XT", x_dtype),
            ("BT", base_dtype),
            ("OT", out_dtype),
            ("H4" if vec4 else "H", cols),
            ("L", length),
            ("GS", group_size),
            ("G", width // group_size),
            ("KS", kernel_size),
            ("SET", which),
        ),
        (total, 1, 1),
        (min(256, total), 1, 1),
        (shape,),
        (out_dtype,),
    )


def _convolve(
    conv,
    hidden: mx.array,
    dynamic: mx.array,
    which: int,
    residual: mx.array | None = None,
) -> mx.array:
    base = conv.base_kernel
    add_res = residual is not None
    out_dtype = residual.dtype if add_res else hidden.dtype
    kernel, template, grid, threadgroup, output_shapes, output_dtypes = _conv_launch(
        hidden.shape,
        conv.group_size,
        conv.kernel_size,
        hidden.dtype,
        base.dtype,
        out_dtype,
        which,
        add_res,
    )
    inputs = [hidden, dynamic, base, residual] if add_res else [hidden, dynamic, base]
    (out,) = kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
    )
    return out


def conv_prepare(conv, hidden: mx.array) -> tuple[mx.array, mx.array]:
    """``GroupedDynamicCausalConv.prepare``; returns both kernel sets."""
    groups = hidden.shape[-1] // conv.group_size
    dynamic = conv.kernel_projection(hidden).reshape(
        *hidden.shape[:-1], 2, conv.kernel_size, groups
    )
    return _convolve(conv, hidden, dynamic, 0), dynamic


def conv_finish(conv, hidden: mx.array, dynamic: mx.array) -> mx.array:
    """``GroupedDynamicCausalConv.finish`` on the second kernel set."""
    return _convolve(conv, hidden, dynamic, 1)


def conv_finish_add(
    conv, hidden: mx.array, dynamic: mx.array, residual: mx.array
) -> mx.array:
    """Fused ``residual + conv_finish(conv, hidden, dynamic)`` in ``residual.dtype``."""
    return _convolve(conv, hidden, dynamic, 1, residual)


# One threadgroup per row walks the positions: simdgroup c scores candidate
# c against the previous pick, then simdgroup 0 applies the row's filters
# (as ``selection.sample_candidates``) and draws by inverse CDF. Temperature <= 0
# takes the first argmax.
_SELECT_SOURCE = """
    constexpr int C = 16;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.x;
    threadgroup float scores[C];
    threadgroup int pred_tg;
    if (sg == 0 && lane == 0)
        pred_tg = anchors[b];
    float temp = params[b * 5 + 0];
    float top_p = params[b * 5 + 1];
    int top_k = int(params[b * 5 + 2]);
    float min_p = params[b * 5 + 3];
    float post_softcap = params[b * 5 + 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = 0; p < P; ++p) {
        int row = int(b) * P + p;
        int pred = pred_tg;
        int cid = cand[row * C + int(sg)];
        auto pc = pcb + long(pred) * R;
        auto sc = scb + long(cid) * R;
        auto pj = proj + long(row) * R;
        float acc = 0.0f;
        for (int i = 0; i < R / 32; ++i) {
            int d = int(lane) + i * 32;
            acc += float(pc[d]) * float(pj[d]) * float(sc[d]);
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float score = float(unary[row * C + int(sg)]) + acc;
            if (post_softcap > 0.0f)
                score = post_softcap * tanh(score / post_softcap);
            scores[sg] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            bool live = int(lane) < C;
            float s = live ? scores[lane] : -INFINITY;
            float m = simd_max(s);
            int pick;
            float q = -INFINITY;
            if (temp <= 0.0f) {
                pick = simd_min((live && s == m) ? int(lane) : C);
            } else {
                float lp = s - m - log(simd_sum(live ? exp(s - m) : 0.0f));
                if (!live)
                    lp = -INFINITY;
                if (top_k > 0 && top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j)
                        greater += simd_shuffle(lp, ushort(j)) > lp ? 1 : 0;
                    if (greater >= top_k)
                        lp = -INFINITY;
                }
                if (top_p > 0.0f && top_p < 1.0f) {
                    float prefix = 0.0f;
                    for (int j = 0; j < C; ++j) {
                        float o = simd_shuffle(lp, ushort(j));
                        if (o > lp || (o == lp && j < int(lane)))
                            prefix += exp(o);
                    }
                    if (!(prefix < top_p))
                        lp = -INFINITY;
                }
                if (min_p > 0.0f) {
                    float floor_ = simd_max(lp) + log(min_p);
                    if (lp < floor_)
                        lp = -INFINITY;
                }
                float scaled = lp / temp;
                float sm = simd_max(scaled);
                float e = scaled == -INFINITY ? 0.0f : exp(scaled - sm);
                float total = simd_sum(e);
                q = scaled == -INFINITY ? -INFINITY : scaled - sm - log(total);
                float cdf = simd_prefix_inclusive_sum(e) / total;
                float u = uniforms[row];
                int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : C);
                int last = simd_max(e > 0.0f ? int(lane) : -1);
                pick = first < C ? first : last;
            }
            if (live)
                logq[row * C + int(lane)] = q;
            if (lane == 0) {
                int token = cand[row * C + pick];
                tokens[row] = token;
                pred_tg = token;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_SELECT_KERNEL = None


def select_kernel():
    global _SELECT_KERNEL
    if _SELECT_KERNEL is None:
        _SELECT_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_select",
            input_names=[
                "cand",
                "unary",
                "proj",
                "anchors",
                "pcb",
                "scb",
                "params",
                "uniforms",
            ],
            output_names=["tokens", "logq"],
            source=_SELECT_SOURCE,
        )
    return _SELECT_KERNEL
