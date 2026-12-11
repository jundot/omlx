# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the DFlash2 dynamic convolutions and candidate selector."""

from __future__ import annotations

import time

import mlx.core as mx

# ``_grouped_dynamic_convolve`` for one of the two kernel sets in
# ``dynamic`` (B, L, 2, KS, G), one thread per output element, with the bf16
# rounding of each op in the composed version.
_CONV_SOURCE = """
    uint e = thread_position_in_grid.x;
    uint c = e % H;
    uint t = (e / H) % L;
    uint bl = e / H;
    uint g = c / GS;
    T acc = T(0);
    for (int o = 0; o < KS; ++o) {
        T xv = int(t) >= o ? x[e - uint(o) * H] : T(0);
        T k = static_cast<T>(
            float(base[(SET * KS + o) * H + c]) + float(dyn[((bl * 2 + SET) * KS + o) * G + g]));
        T prod = static_cast<T>(float(k) * float(xv));
        acc = static_cast<T>(float(acc) + float(prod));
    }
    out[e] = acc;
"""
_CONV_KERNEL = None


def _convolve(conv, hidden: mx.array, dynamic: mx.array, which: int) -> mx.array:
    global _CONV_KERNEL
    if _CONV_KERNEL is None:
        _CONV_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_conv",
            input_names=["x", "dyn", "base"],
            output_names=["out"],
            source=_CONV_SOURCE,
        )
    batch, length, width = hidden.shape
    (out,) = _CONV_KERNEL(
        inputs=[hidden, dynamic, conv.base_kernel],
        template=[
            ("T", hidden.dtype),
            ("H", width),
            ("L", length),
            ("GS", conv.group_size),
            ("G", width // conv.group_size),
            ("KS", conv.kernel_size),
            ("SET", which),
        ],
        grid=(hidden.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hidden.shape],
        output_dtypes=[hidden.dtype],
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
    return _convolve(conv, hidden, dynamic, 1)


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
            float sure = 0.0f;
            if (temp <= 0.0f) {
                pick = simd_min((live && s == m) ? int(lane) : C);
                sure = 1.0f / simd_sum(live ? exp(s - m) : 0.0f);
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
                sure = 1.0f / total;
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
                conf[row] = sure;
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
            output_names=["tokens", "logq", "conf"],
            source=_SELECT_SOURCE,
        )
    return _SELECT_KERNEL


_ATTENTION_STRIPES = 16

# Invariant: one threadgroup holds one (head, row).
# - Simdgroup g takes the keys g, g + STRIPES, g + 2 * STRIPES and so on.
# - A stripe's softmax is relative to its own maximum; the end rescales the stripes.
# Metal: a GPU thread is slow at a long serial loop, so the stripes are short.
_ATTENTION_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint kv = head / uint(H / KV);
    const uint C = uint(ring[0]);
    const uint KEYS = C + uint(B);
    constexpr uint PER = uint(D) / 32;
    threadgroup float tg_acc[STRIPES * D];
    threadgroup float tg_best[STRIPES];
    threadgroup float tg_sum[STRIPES];
    const device bool* mrow = mask + size_t(row) * KEYS;
    const device T* qp = q + (size_t(head) * B + row) * D + lane * PER;
    float qv[PER];
    float acc[PER];
    for (uint d = 0; d < PER; ++d) {
        qv[d] = float(qp[d]) * scale[0];
        acc[d] = 0.0f;
    }
    float best = -1e30f;
    float sum = 0.0f;
    for (uint j = sg; j < KEYS; j += STRIPES) {
        if (!mrow[j]) {
            continue;
        }
        const device T* kp = (j < C ? rk + (size_t(kv) * C + j) * D
                                    : pk + (size_t(kv) * B + (j - C)) * D) + lane * PER;
        const device T* vp = (j < C ? rv + (size_t(kv) * C + j) * D
                                    : pv + (size_t(kv) * B + (j - C)) * D) + lane * PER;
        float part = 0.0f;
        for (uint d = 0; d < PER; ++d) {
            part += qv[d] * float(kp[d]);
        }
        const float score = simd_sum(part);
        if (score > best) {
            const float keep = metal::exp(max(best - score, -80.0f));
            sum = sum * keep + 1.0f;
            for (uint d = 0; d < PER; ++d) {
                acc[d] = acc[d] * keep + float(vp[d]);
            }
            best = score;
        } else if (score - best > -60.0f) {
            const float p = metal::exp(score - best);
            sum += p;
            for (uint d = 0; d < PER; ++d) {
                acc[d] += p * float(vp[d]);
            }
        }
    }
    for (uint d = 0; d < PER; ++d) {
        tg_acc[sg * D + lane * PER + d] = acc[d];
    }
    if (lane == 0) {
        tg_best[sg] = best;
        tg_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32 + lane;
    if (tid < uint(D)) {
        float top = -1e30f;
        for (int g = 0; g < STRIPES; ++g) {
            top = max(top, tg_best[g]);
        }
        float total = 0.0f;
        float value = 0.0f;
        for (int g = 0; g < STRIPES; ++g) {
            const float gap = tg_best[g] - top;
            if (gap < -60.0f) {
                continue;
            }
            const float w = metal::exp(gap);
            total += tg_sum[g] * w;
            value += tg_acc[g * D + tid] * w;
        }
        out[(size_t(head) * B + row) * D + tid] = T(value / total);
    }
"""
_ATTENTION_KERNEL = None
_ATTENTION_CONSTANTS: dict = {}


def _attention_constant(value, dtype) -> mx.array:
    key = (value, dtype)
    array = _ATTENTION_CONSTANTS.get(key)
    if array is None:
        array = _ATTENTION_CONSTANTS[key] = mx.array([value], dtype=dtype)
    return array


def block_attention_eligible(queries: mx.array, mask: mx.array) -> bool:
    """One row of block queries with a per-position mask over ring and block keys."""
    dim = queries.shape[-1]
    return (
        queries.shape[0] == 1
        and dim % 32 == 0
        and dim <= 32 * _ATTENTION_STRIPES
        and mask.dtype == mx.bool_
        and mask.ndim == 4
        and mask.shape[:3] == (1, 1, queries.shape[2])
    )


def block_attention(
    queries, ring_keys, ring_values, block_keys, block_values, mask, scale
):
    """Attention of block queries (1, H, B, D) over ring keys (1, KV, C, D)
    followed by the block's own keys (1, KV, B, D), under ``mask`` (B, C + B).

    Float32 softmax and value sums, rounded once to the query dtype. The time
    does not grow with the block's rows the way the stock op's does on some
    GPUs.
    """
    global _ATTENTION_KERNEL
    if _ATTENTION_KERNEL is None:
        _ATTENTION_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash_block_attention",
            input_names=["q", "rk", "rv", "pk", "pv", "mask", "scale", "ring"],
            output_names=["out"],
            source=_ATTENTION_SOURCE,
        )
    _, heads, block, dim = queries.shape
    kv_heads, ring = ring_keys.shape[1], ring_keys.shape[2]
    (out,) = _ATTENTION_KERNEL(
        inputs=[
            queries,
            ring_keys,
            ring_values,
            block_keys,
            block_values,
            mask,
            _attention_constant(float(scale), mx.float32),
            _attention_constant(int(ring), mx.int32),
        ],
        template=[
            ("T", queries.dtype),
            ("D", dim),
            ("H", heads),
            ("KV", kv_heads),
            ("B", block),
            ("STRIPES", _ATTENTION_STRIPES),
        ],
        grid=(32 * _ATTENTION_STRIPES * heads, block, 1),
        threadgroup=(32 * _ATTENTION_STRIPES, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out


_FASTER: dict = {}
_FASTER_MARGIN = 0.9
_FASTER_ROUNDS = 3


def faster_on_this_gpu(key, candidate, stock) -> bool:
    """Whether ``candidate()`` beats ``stock()`` on the running GPU.

    Both are lazy arrays of the same shape. Timed once per ``key``, on the
    caller's own inputs; later calls return the verdict.
    """
    verdict = _FASTER.get(key)
    if verdict is None:

        def best(build):
            fastest = float("inf")
            for _ in range(_FASTER_ROUNDS):
                array = build()
                mx.synchronize()
                started = time.perf_counter()
                mx.eval(array)
                mx.synchronize()
                fastest = min(fastest, time.perf_counter() - started)
            return fastest

        mx.eval(candidate(), stock())
        verdict = _FASTER[key] = best(candidate) < _FASTER_MARGIN * best(stock)
    return verdict
