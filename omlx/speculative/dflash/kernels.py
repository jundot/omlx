# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the DFlash2 dynamic convolutions and candidate selector."""

from __future__ import annotations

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


_SELECT_TREE_SOURCE = """
    constexpr int C = 16;
    constexpr int MAX_K = 4;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.x;

    threadgroup float scores[C];
    threadgroup int tokens_tg[T];
    threadgroup int parents_tg[T];
    threadgroup int depths_tg[T];
    threadgroup uint ancestors_tg[T];
    threadgroup float est_tg[T];
    threadgroup float node_q_tg[T * C];
    threadgroup int cand_draws_tg[T * MAX_K];
    threadgroup float draw_score_tg[T * MAX_K];
    threadgroup int open_child_tg[T];
    threadgroup float open_score_tg[T];

    float temp = params[b * 5 + 0];
    float post_softcap = params[b * 5 + 4];

    if (sg == 0 && int(lane) < T) {
        int r = int(lane);
        tokens_tg[r] = 0;
        parents_tg[r] = -1;
        depths_tg[r] = 0;
        ancestors_tg[r] = 1u;
        est_tg[r] = 0.0f;
        open_child_tg[r] = MAX_K;
        open_score_tg[r] = -1.0f;
        for (int k = 0; k < MAX_K; ++k) {
            cand_draws_tg[r * MAX_K + k] = -1;
            draw_score_tg[r * MAX_K + k] = -1.0f;
            draws[(int(b) * T + r) * MAX_K + k] = -1;
        }
        for (int c = 0; c < C; ++c) {
            node_q_tg[r * C + c] = 0.0f;
            node_q[(int(b) * T + r) * C + c] = 0.0f;
        }
    }
    if (sg == 0 && lane == 0) {
        tokens_tg[0] = anchors[b];
        parents_tg[0] = -1;
        depths_tg[0] = 0;
        ancestors_tg[0] = 1u;
        est_tg[0] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = 0; r < T; ++r) {
        int d = depths_tg[r];
        if (d < P && r < T - 1 && est_tg[r] > 0.0f) {
            int row = int(b) * P + d;
            int pred = tokens_tg[r];
            int cid = cand[row * C + int(sg)];
            auto pc = pcb + long(pred) * R;
            auto sc = scb + long(cid) * R;
            auto pj = proj + long(row) * R;
            float acc = 0.0f;
            for (int i = 0; i < R / 32; ++i) {
                int idx = int(lane) + i * 32;
                acc += float(pc[idx]) * float(pj[idx]) * float(sc[idx]);
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                float score = float(unary[row * C + int(sg)]) + acc;
                if (post_softcap > 0.0f)
                    score = post_softcap * metal::precise::tanh(score / post_softcap);
                scores[sg] = score;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                bool live = int(lane) < C;
                float s = live ? scores[lane] : -INFINITY;
                float m = simd_max(s);
                float q_val = 0.0f;
                if (temp <= 0.0f) {
                    int pick = simd_min((live && s == m) ? int(lane) : C);
                    q_val = (int(lane) == pick) ? 1.0f : 0.0f;
                    if (live) {
                        node_q_tg[r * C + int(lane)] = q_val;
                        node_q[(int(b) * T + r) * C + int(lane)] = q_val;
                    }
                    if (lane == 0 && pick < C) {
                        cand_draws_tg[r * MAX_K + 0] = pick;
                        draw_score_tg[r * MAX_K + 0] = est_tg[r];
                        open_child_tg[r] = 0;
                        open_score_tg[r] = est_tg[r];
                    }
                } else {
                    float scaled = live ? ((s - m) / temp) : -INFINITY;
                    float e = live ? exp(scaled) : 0.0f;
                    float total = simd_sum(e);
                    q_val = (live && total > 0.0f) ? (e / total) : 0.0f;
                    if (live) {
                        node_q_tg[r * C + int(lane)] = q_val;
                        node_q[(int(b) * T + r) * C + int(lane)] = q_val;
                    }
                    float key = -INFINITY;
                    if (live && q_val > 0.0f) {
                        float u = uniforms[(int(b) * T + r) * C + int(lane)];
                        u = metal::clamp(u, 1e-7f, 1.0f - 1e-7f);
                        float gumbel = -log(-log(u));
                        key = log(q_val) + gumbel;
                    }
                    for (int k = 0; k < MAX_K; ++k) {
                        float best_k = simd_max(key);
                        if (best_k == -INFINITY)
                            break;
                        int pick = simd_min((live && key == best_k) ? int(lane) : C);
                        if (int(lane) == pick)
                            key = -INFINITY;
                        if (lane == 0 && pick < C)
                            cand_draws_tg[r * MAX_K + k] = pick;
                    }
                    if (lane == 0 && cand_draws_tg[r * MAX_K + 0] >= 0) {
                        float left = 1.0f;
                        float bound = est_tg[r];
                        for (int k = 0; k < MAX_K; ++k) {
                            int ck = cand_draws_tg[r * MAX_K + k];
                            if (ck < 0)
                                break;
                            float qk = node_q_tg[r * C + ck];
                            float cal = metal::pow(metal::max(qk, 1e-6f), 0.75f);
                            float own = metal::min(cal, left);
                            left = metal::max(0.0f, left - own);
                            bound = metal::min(bound, est_tg[r] * own);
                            draw_score_tg[r * MAX_K + k] = bound;
                        }
                        open_child_tg[r] = 0;
                        open_score_tg[r] = draw_score_tg[r * MAX_K + 0];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (r + 1 < T) {
            if (sg == 0 && lane == 0) {
                int best_p = -1;
                float best_s = -1.0f;
                for (int p = 0; p <= r; ++p) {
                    if (open_child_tg[p] < MAX_K && open_score_tg[p] > best_s) {
                        best_s = open_score_tg[p];
                        best_p = p;
                    }
                }
                int next_r = r + 1;
                if (best_p >= 0 && best_s > 0.0f) {
                    int k_idx = open_child_tg[best_p];
                    int c_idx = cand_draws_tg[best_p * MAX_K + k_idx];
                    int nd = depths_tg[best_p] + 1;
                    int cand_row = int(b) * P + (nd - 1);
                    tokens_tg[next_r] = cand[cand_row * C + c_idx];
                    parents_tg[next_r] = best_p;
                    depths_tg[next_r] = nd;
                    ancestors_tg[next_r] = ancestors_tg[best_p] | (1u << next_r);
                    est_tg[next_r] = best_s;
                    draws[(int(b) * T + best_p) * MAX_K + k_idx] = c_idx;
                    int next_k = k_idx + 1;
                    open_child_tg[best_p] = next_k;
                    if (next_k < MAX_K && cand_draws_tg[best_p * MAX_K + next_k] >= 0) {
                        open_score_tg[best_p] = draw_score_tg[best_p * MAX_K + next_k];
                    } else {
                        open_score_tg[best_p] = -1.0f;
                    }
                } else {
                    tokens_tg[next_r] = tokens_tg[0];
                    parents_tg[next_r] = 0;
                    depths_tg[next_r] = 1;
                    ancestors_tg[next_r] = 1u | (1u << next_r);
                    est_tg[next_r] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg == 0 && int(lane) < T) {
        int r = int(lane);
        tokens[int(b) * T + r] = tokens_tg[r];
        parents[int(b) * T + r] = parents_tg[r];
        depths[int(b) * T + r] = depths_tg[r];
        ancestors[int(b) * T + r] = ancestors_tg[r];
    }
"""
_SELECT_TREE_KERNEL = None


def select_tree_kernel():
    global _SELECT_TREE_KERNEL
    if _SELECT_TREE_KERNEL is None:
        _SELECT_TREE_KERNEL = mx.fast.metal_kernel(
            name="omlx_dflash2_select_tree",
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
            output_names=[
                "tokens",
                "parents",
                "depths",
                "ancestors",
                "draws",
                "node_q",
            ],
            source=_SELECT_TREE_SOURCE,
        )
    return _SELECT_TREE_KERNEL
