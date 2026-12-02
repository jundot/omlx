# SPDX-License-Identifier: Apache-2.0
"""Tree verification acceptance via recursive rejection sampling without replacement."""

from __future__ import annotations

import mlx.core as mx

from ...utils.sampling import top_k_indices
from .selection import VerifyTree

_ACCEPT_TOPK_SOURCE = """
    constexpr int C = 16;
    constexpr int MAX_D = 4;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint b = threadgroup_position_in_grid.y;

    threadgroup int selected_tg[T];

    if (int(sg) < T && lane == 0) {
        int r = int(sg);
        float temp = params[int(b) * 4 + 0];
        float top_p = params[int(b) * 4 + 1];
        int req_k = int(params[int(b) * 4 + 2]);
        float min_p = params[int(b) * 4 + 3];
        if (req_k <= 0 || req_k > K)
            req_k = K;

        float v[K];
        int ids[K];
        int base = (int(b) * T + r) * K;
        for (int i = 0; i < K; ++i) {
            v[i] = tk_lp[base + i];
            ids[i] = tk_idx[base + i];
        }
        for (int i = 1; i < K; ++i) {
            float kv = v[i];
            int ki = ids[i];
            int j = i - 1;
            while (j >= 0 && v[j] < kv) {
                v[j + 1] = v[j];
                ids[j + 1] = ids[j];
                --j;
            }
            v[j + 1] = kv;
            ids[j + 1] = ki;
        }

        float filtered[K];
        float top_val = v[0];
        float min_floor = (min_p > 0.0f) ? (top_val + log(min_p)) : -INFINITY;
        float cum_raw = 0.0f;
        float max_scaled = -INFINITY;
        for (int i = 0; i < K; ++i) {
            float lp = (i < req_k) ? v[i] : -INFINITY;
            if (lp > -INFINITY) {
                if (top_p > 0.0f && top_p < 1.0f && i > 0 && !(cum_raw < top_p))
                    lp = -INFINITY;
                if (lp > -INFINITY)
                    cum_raw += exp(lp);
                if (min_p > 0.0f && lp < min_floor)
                    lp = -INFINITY;
            }
            float sc = (lp > -INFINITY) ? (lp / temp) : -INFINITY;
            filtered[i] = sc;
            if (sc > max_scaled)
                max_scaled = sc;
        }

        float p_tk[K];
        float p_sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            float w = (filtered[i] > -INFINITY) ? exp(filtered[i] - max_scaled) : 0.0f;
            p_tk[i] = w;
            p_sum += w;
        }
        if (p_sum > 0.0f) {
            for (int i = 0; i < K; ++i)
                p_tk[i] /= p_sum;
        } else {
            p_tk[0] = 1.0f;
        }

        float u_r = u_res[int(b) * T + r];
        int draw0 = draws[(int(b) * T + r) * MAX_D + 0];
        int chosen = ids[0];
        bool picked = false;

        if (draw0 >= 0) {
            int d = depths[int(b) * T + r];
            int cand_base = (int(b) * P + d) * C;
            int q_base = (int(b) * T + r) * C;
            int cand_ids[C];
            float p_cand[C];
            float q_cand[C];
            bool in_cand[K];
            for (int j = 0; j < K; ++j)
                in_cand[j] = false;
            for (int c = 0; c < C; ++c) {
                int cid = cand[cand_base + c];
                cand_ids[c] = cid;
                q_cand[c] = node_q[q_base + c];
                float pc = 0.0f;
                for (int j = 0; j < K; ++j) {
                    if (ids[j] == cid) {
                        pc = p_tk[j];
                        in_cand[j] = true;
                        break;
                    }
                }
                p_cand[c] = pc;
            }
            float outside_orig = 0.0f;
            for (int j = 0; j < K; ++j) {
                if (!in_cand[j])
                    outside_orig += p_tk[j];
            }
            float outside = outside_orig;

            for (int ci = 0; ci < MAX_D; ++ci) {
                int dc = draws[(int(b) * T + r) * MAX_D + ci];
                if (dc < 0)
                    break;
                float u_a = u_acc[(int(b) * T + r) * MAX_D + ci];
                if (u_a * q_cand[dc] < p_cand[dc]) {
                    chosen = cand_ids[dc];
                    picked = true;
                    break;
                }
                float residual = outside;
                for (int c = 0; c < C; ++c) {
                    float diff = p_cand[c] - q_cand[c];
                    if (diff > 0.0f)
                        residual += diff;
                }
                if (!(residual > 0.0f))
                    break;
                for (int c = 0; c < C; ++c) {
                    float diff = p_cand[c] - q_cand[c];
                    p_cand[c] = (diff > 0.0f) ? (diff / residual) : 0.0f;
                }
                outside /= residual;
                q_cand[dc] = 0.0f;
                float rest = 0.0f;
                for (int c = 0; c < C; ++c)
                    rest += q_cand[c];
                if (rest > 0.0f) {
                    for (int c = 0; c < C; ++c)
                        q_cand[c] /= rest;
                }
            }

            if (!picked) {
                float inside = 0.0f;
                for (int c = 0; c < C; ++c)
                    inside += p_cand[c];
                float total = inside + outside;
                if (total > 0.0f) {
                    float pt = u_r * total;
                    if (pt < inside || !(outside_orig > 0.0f)) {
                        float acc = 0.0f;
                        int last = 0;
                        for (int c = 0; c < C; ++c) {
                            if (p_cand[c] > 0.0f) {
                                last = c;
                                acc += p_cand[c];
                                if (pt < acc)
                                    break;
                            }
                        }
                        chosen = cand_ids[last];
                        picked = true;
                    } else {
                        float target = ((pt - inside) / outside) * outside_orig;
                        float acc = 0.0f;
                        int last = 0;
                        for (int j = 0; j < K; ++j) {
                            if (!in_cand[j] && p_tk[j] > 0.0f) {
                                last = j;
                                acc += p_tk[j];
                                if (target < acc)
                                    break;
                            }
                        }
                        chosen = ids[last];
                        picked = true;
                    }
                }
            }
        }

        if (!picked) {
            float acc = 0.0f;
            int last = 0;
            for (int j = 0; j < K; ++j) {
                if (p_tk[j] > 0.0f) {
                    last = j;
                    acc += p_tk[j];
                    if (u_r < acc)
                        break;
                }
            }
            chosen = ids[last];
        }
        selected_tg[r] = chosen;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane == 0) {
        int path_local[T];
        int emit_local[T];
        for (int i = 0; i < T; ++i) {
            path_local[i] = 0;
            emit_local[i] = 0;
        }
        path_local[0] = 0;
        int acc = 0;
        int row = 0;
        for (;;) {
            int tok = selected_tg[row];
            int nxt = -1;
            for (int ch = row + 1; ch < T; ++ch) {
                if (parents[int(b) * T + ch] == row && tokens[int(b) * T + ch] == tok) {
                    nxt = ch;
                    break;
                }
            }
            if (nxt < 0) {
                emit_local[acc] = tok;
                break;
            }
            emit_local[acc] = tok;
            ++acc;
            path_local[acc] = nxt;
            row = nxt;
        }
        accepted_out[int(b)] = acc;
        for (int i = 0; i < T; ++i) {
            path_out[int(b) * T + i] = path_local[i];
            emit_out[int(b) * T + i] = emit_local[i];
        }
    }
"""

_ACCEPT_TOPK_KERNEL = None


def _accept_topk_kernel():
    global _ACCEPT_TOPK_KERNEL
    if _ACCEPT_TOPK_KERNEL is None:
        _ACCEPT_TOPK_KERNEL = mx.fast.metal_kernel(
            name="omlx_tree_verify_accept_topk",
            input_names=[
                "tk_idx",
                "tk_lp",
                "tokens",
                "parents",
                "depths",
                "draws",
                "cand",
                "node_q",
                "params",
                "u_acc",
                "u_res",
            ],
            output_names=["accepted_out", "path_out", "emit_out"],
            source=_ACCEPT_TOPK_SOURCE,
        )
    return _ACCEPT_TOPK_KERNEL


def tree_sampler_supported(sampler) -> bool:
    if sampler is None:
        return False
    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    xtc_p = float(getattr(sampler, "xtc_probability", 0.0) or 0.0)
    return temp > 0.0 and 0 < top_k <= 64 and xtc_p == 0.0


def verify_tree_accept_gpu(
    logprobs: mx.array,
    trees: list[VerifyTree],
    samplers: list,
) -> tuple[mx.array, mx.array, mx.array]:
    batch, tree_size, _ = logprobs.shape
    proposal_len = int(trees[0].cand.shape[0])
    req_ks = [int(getattr(s, "top_k", 0) or 0) for s in samplers]
    max_k = max(req_ks)

    tk_idx = top_k_indices(logprobs, max_k).astype(mx.int32)
    tk_lp = mx.take_along_axis(logprobs, tk_idx, axis=-1).astype(mx.float32)

    tokens = mx.stack([t.tokens for t in trees], axis=0).astype(mx.int32)
    parents = mx.stack([t.parents for t in trees], axis=0).astype(mx.int32)
    depths = mx.stack([t.depths for t in trees], axis=0).astype(mx.int32)
    draws = mx.stack([t.draws for t in trees], axis=0).astype(mx.int32)
    cand = mx.stack([t.cand for t in trees], axis=0).astype(mx.int32)
    node_q = mx.stack([t.node_q for t in trees], axis=0).astype(mx.float32)

    params = mx.array(
        [
            [
                float(getattr(s, "temp", 1.0) or 1.0),
                float(getattr(s, "top_p", 0.0) or 0.0),
                float(int(getattr(s, "top_k", 0) or 0)),
                float(getattr(s, "min_p", 0.0) or 0.0),
            ]
            for s in samplers
        ],
        dtype=mx.float32,
    )
    u_acc = mx.random.uniform(shape=(batch, tree_size, 4))
    u_res = mx.random.uniform(shape=(batch, tree_size))

    return _accept_topk_kernel()(
        inputs=[
            tk_idx,
            tk_lp,
            tokens,
            parents,
            depths,
            draws,
            cand,
            node_q,
            params,
            u_acc,
            u_res,
        ],
        template=[("T", tree_size), ("K", max_k), ("P", proposal_len)],
        grid=(32 * tree_size, batch, 1),
        threadgroup=(32 * tree_size, 1, 1),
        output_shapes=[(batch,), (batch, tree_size), (batch, tree_size)],
        output_dtypes=[mx.int32, mx.int32, mx.int32],
    )


def verify_tree_accept(
    logprobs: mx.array,
    trees: list[VerifyTree],
    samplers: list,
) -> list[tuple[int, list[int], list[int]]]:
    tree_size = int(logprobs.shape[1])
    accepted, path, emitted = verify_tree_accept_gpu(logprobs, trees, samplers)
    packet = mx.concatenate([accepted[:, None], path, emitted], axis=-1).tolist()
    results = []
    for row in packet:
        m = int(row[0])
        p_row = [int(x) for x in row[1 : 1 + m + 1]]
        e_row = [int(x) for x in row[1 + tree_size : 1 + tree_size + m + 1]]
        results.append((m, p_row, e_row))
    return results
