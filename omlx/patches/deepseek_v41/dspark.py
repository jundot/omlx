# SPDX-License-Identifier: MIT
"""V4.1 DSpark stages, following the published single-pass mHC forward.

The physical context ring is shared with the V4 implementation. Draft keys
never enter that ring. Server acceptance/rollback is a separate integration.
"""

from dataclasses import replace
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from ..mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache
from . import decode_fused, decode_layer as DL, decode_moe as DM
from .head import project_logits
from .language import Attention, Block, RMSNorm, _rope_table, hc_mixes, hc_post, hc_pre, rope
from .quantization import QuantizedProjection, pack_activation, quantize_activation

_DEFAULT_DRAFT_BLOCK_NB = decode_fused.draft_block_nb

# Address-space-agnostic 128-bit vector load helpers for DSpark Metal kernels.
_DSPARK_VEC_HEADER = r"""
template <typename T>
inline uint4 ds_load_u4(const device T* p) {
    return *reinterpret_cast<const device uint4*>(p);
}
template <typename T>
inline uint4 ds_load_u4(const constant T* p) {
    return *reinterpret_cast<const constant uint4*>(p);
}
inline void ds_merge_top2(
    thread float& v1, thread uint& i1,
    thread float& v2, thread uint& i2,
    float cv, uint ci
) {
    if (ci == 0xFFFFFFFFu) return;
    if (cv > v1 || (cv == v1 && ci < i1)) {
        if (ci != i1) { v2 = v1; i2 = i1; }
        v1 = cv; i1 = ci;
    } else if (ci != i1 && (cv > v2 || (cv == v2 && ci < i2))) {
        v2 = cv; i2 = ci;
    }
}
"""

_MARKOV_STAGE1_NSG = 8
_MARKOV_STAGE1_RPS = 32

# Stage 0: 1-simdgroup (32-lane) seed evaluation for Cauchy-Schwarz exact 0.0-ULP Markov
# pruning. Reads embed_w[prev_tok] (256 BF16s), writes emb_out[256] (eliminating a separate
# embed gather), computes ||e||_2 * 1.001f, and evaluates exact lower bound
# lb = base_logits[seed_idx] + dot(e, head_w[seed_idx]).
_MARKOV_SEED_LB_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint prev_id = prev_tok[0];
    const uint sid = seed_idx[0];
    const uint k = lane * 8u;
    const uint4 xr = ds_load_u4(embed_w + size_t(prev_id) * 256u + k);
    *reinterpret_cast<device uint4*>(emb_out + k) = xr;
    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
    const float4 x1 = float4(as_type<bfloat4>(xr.zw));
    const float e_sq = simd_sum(dot(x0, x0) + dot(x1, x1));
    const uint4 wr = ds_load_u4(head_w + size_t(sid) * 256u + k);
    const float s = dot(float4(as_type<bfloat4>(wr.xy)), x0)
                  + dot(float4(as_type<bfloat4>(wr.zw)), x1);
    const float bias_s = simd_sum(s);
    if (lane == 0u) {
        seed_meta[0] = base_logits[sid] + bias_s;
        seed_meta[1] = sqrt(e_sq) * 1.001f;
    }
"""

# Stage 1: Cauchy-Schwarz exact 0.0-ULP pruned Markov bias + base_logits + per-TG argmax
# and online-softmax confidence statistics. All 32 lanes of a simdgroup load
# base_logits[row_base..+31] and w_norm[row_base..+31] coalesced, compute exact strict upper
# bounds ub = bl + ||e||_2 * 1.001 * ||w_r||_2 + margin, and use simd_ballot to skip 512-byte
# head_w[r] DRAM reads for every provably non-winning row. Surviving candidates execute
# bit-identical dot(float4, float4) + simd_sum + lowest-index tie-breaking. NaN/Inf fail
# closed (never pruned). Per-TG online softmax (out_m, out_l) uses exact v on all evaluated
# candidates and bl_mine on pruned rows with zero extra DRAM reads or barriers.
_MARKOV_ARGMAX_PRUNED_STAGE1_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint k = lane * 8u;
    const uint4 xr = ds_load_u4(emb_in + k);
    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
    const float4 x1 = float4(as_type<bfloat4>(xr.zw));

    const float global_lb = seed_meta[0];
    const float norm_e_safe = seed_meta[1];

    const uint row_base = (tg_id * uint(NSG) + sg) * 32u;
    const uint my_row = row_base + lane;
    const bool valid = my_row < uint(N);
    const float bl_mine = valid ? base_logits[my_row] : -INFINITY;
    const float wn_mine = valid ? w_norm[my_row] : 0.0f;
    const float margin = max(1e-4f, abs(bl_mine) * 1e-5f);
    const float ub_mine = fma(norm_e_safe, wn_mine, bl_mine) + margin;

    // Bit r is 1 iff row_base + r is in-bounds and cannot be strictly ruled out by global_lb.
    // Using !(ub < lb) guarantees NaN/Inf fail closed (never falsely pruned).
    uint active_mask = uint(simd_vote::vote_t(simd_ballot(valid && !(ub_mine < global_lb))));

    float eff_mine = bl_mine;
    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;
    while (active_mask != 0u) {
        const uint r = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const float ub_r = simd_broadcast(ub_mine, ushort(r));
        if (ub_r < best_val) continue;
        const uint row = row_base + r;
        const float bl = simd_broadcast(bl_mine, ushort(r));
        const uint4 wr = ds_load_u4(head_w + size_t(row) * 256u + k);
        const float bias = simd_sum(
            dot(float4(as_type<bfloat4>(wr.xy)), x0)
            + dot(float4(as_type<bfloat4>(wr.zw)), x1)
        );
        const float v = bl + bias;
        if (lane == r) eff_mine = v;
        if (v > best_val || (v == best_val && row < best_idx)) {
            best_val = v;
            best_idx = row;
        }
    }

    const float sg_m = simd_max(eff_mine);
    const float sg_l = simd_sum((valid && sg_m > -INFINITY) ? exp(eff_mine - sg_m) : 0.0f);

    threadgroup float tg_val[NSG];
    threadgroup uint tg_idx[NSG];
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    if (lane == 0u) {
        tg_val[sg] = best_val;
        tg_idx[sg] = best_idx;
        tg_m[sg] = sg_m;
        tg_l[sg] = sg_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < uint(NSG)) ? tg_val[lane] : -INFINITY;
        uint idx = (lane < uint(NSG)) ? tg_idx[lane] : 0xFFFFFFFFu;
        for (uint off = uint(NSG) >> 1; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint oidx = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oidx < idx)) {
                v = ov; idx = oidx;
            }
        }
        const float mi = (lane < uint(NSG)) ? tg_m[lane] : -INFINITY;
        const float li = (lane < uint(NSG)) ? tg_l[lane] : 0.0f;
        const float m_all = simd_max(mi);
        const float l_all = simd_sum((lane < uint(NSG) && mi > -INFINITY) ? (li * exp(mi - m_all)) : 0.0f);
        if (lane == 0u) {
            out_val[tg_id] = v;
            out_idx[tg_id] = idx;
            out_m[tg_id] = m_all;
            out_l[tg_id] = l_all;
        }
    }
"""

# Stage 2: single-TG reduction of [NTG] (val, idx, m, l) -> [1] uint32 argmax token + [1] float32 conf.
_MARKOV_ARGMAX_STAGE2_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    float v = -INFINITY;
    uint idx = 0xFFFFFFFFu;
    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    for (uint i = tid; i < uint(NTG); i += 256u) {
        const float cv = in_val[i];
        const uint ci = in_idx[i];
        if (cv > v || (cv == v && ci < idx)) {
            v = cv; idx = ci;
        }
        const float cm = in_m[i];
        const float cl = in_l[i];
        if (cm > -INFINITY && cl > 0.0f) {
            const float nm = max(m_acc, cm);
            l_acc = (m_acc > -INFINITY ? l_acc * exp(m_acc - nm) : 0.0f) + cl * exp(cm - nm);
            m_acc = nm;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oidx = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov; idx = oidx;
        }
        const float om = simd_shuffle_down(m_acc, off);
        const float ol = simd_shuffle_down(l_acc, off);
        if (om > -INFINITY && ol > 0.0f) {
            const float nm = max(m_acc, om);
            l_acc = (m_acc > -INFINITY ? l_acc * exp(m_acc - nm) : 0.0f) + ol * exp(om - nm);
            m_acc = nm;
        }
    }
    threadgroup float tg_val[8];
    threadgroup uint tg_idx[8];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    if (lane == 0u) {
        tg_val[sg] = v;
        tg_idx[sg] = idx;
        tg_m[sg] = m_acc;
        tg_l[sg] = l_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sv = (lane < 8u) ? tg_val[lane] : -INFINITY;
        uint sidx = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        float sm = (lane < 8u) ? tg_m[lane] : -INFINITY;
        float sl = (lane < 8u) ? tg_l[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(sv, off);
            const uint oidx = simd_shuffle_down(sidx, off);
            if (ov > sv || (ov == sv && oidx < sidx)) {
                sv = ov; sidx = oidx;
            }
            const float om = simd_shuffle_down(sm, off);
            const float ol = simd_shuffle_down(sl, off);
            if (om > -INFINITY && ol > 0.0f) {
                const float nm = max(sm, om);
                sl = (sm > -INFINITY ? sl * exp(sm - nm) : 0.0f) + ol * exp(om - nm);
                sm = nm;
            }
        }
        if (lane == 0u) {
            out_tok[0] = sidx;
            const float conf = (sl > 0.0f && isfinite(sv) && isfinite(sm))
                ? clamp(exp(sv - sm) / sl, 0.0f, 1.0f) : 0.0f;
            out_conf[0] = conf;
        }
    }
"""

# Stage 0 (top-2): 1-simdgroup (32-lane) seed evaluation for Cauchy-Schwarz exact 0.0-ULP
# top-2 Markov pruning. Evaluates two distinct base_logits seeds (sid0, sid1) and sets
# global_lb = min(v0, v1) so any row with ub < global_lb is strictly below BOTH top-1 and top-2.
_MARKOV_SEED_TOP2_LB_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint prev_id = prev_tok[0];
    const uint sid0 = seed_ids[0];
    const uint sid1 = seed_ids[1];
    const uint k = lane * 8u;
    const uint4 xr = ds_load_u4(embed_w + size_t(prev_id) * 256u + k);
    *reinterpret_cast<device uint4*>(emb_out + k) = xr;
    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
    const float4 x1 = float4(as_type<bfloat4>(xr.zw));
    const float e_sq = simd_sum(dot(x0, x0) + dot(x1, x1));

    const uint4 wr0 = ds_load_u4(head_w + size_t(sid0) * 256u + k);
    const float bias0 = simd_sum(
        dot(float4(as_type<bfloat4>(wr0.xy)), x0)
        + dot(float4(as_type<bfloat4>(wr0.zw)), x1)
    );
    const uint4 wr1 = ds_load_u4(head_w + size_t(sid1) * 256u + k);
    const float bias1 = simd_sum(
        dot(float4(as_type<bfloat4>(wr1.xy)), x0)
        + dot(float4(as_type<bfloat4>(wr1.zw)), x1)
    );
    if (lane == 0u) {
        const float v0 = base_logits[sid0] + bias0;
        const float v1 = base_logits[sid1] + bias1;
        seed_meta[0] = min(v0, v1);
        seed_meta[1] = sqrt(e_sq) * 1.001f;
    }
"""

# Stage 1 (top-2): Cauchy-Schwarz exact 0.0-ULP pruned top-2 + online-softmax statistics.
# Tracks (v1, i1, v2, i2) with lowest-index tie-breaking and dynamic ub_r < v2 pruning.
_MARKOV_TOP2_PRUNED_STAGE1_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint k = lane * 8u;
    const uint4 xr = ds_load_u4(emb_in + k);
    const float4 x0 = float4(as_type<bfloat4>(xr.xy));
    const float4 x1 = float4(as_type<bfloat4>(xr.zw));

    const float global_lb = seed_meta[0];
    const float norm_e_safe = seed_meta[1];

    const uint row_base = (tg_id * uint(NSG) + sg) * 32u;
    const uint my_row = row_base + lane;
    const bool valid = my_row < uint(N);
    const float bl_mine = valid ? base_logits[my_row] : -INFINITY;
    const float wn_mine = valid ? w_norm[my_row] : 0.0f;
    const float margin = max(1e-4f, abs(bl_mine) * 1e-5f);
    const float ub_mine = fma(norm_e_safe, wn_mine, bl_mine) + margin;

    uint active_mask = uint(simd_vote::vote_t(simd_ballot(valid && !(ub_mine < global_lb))));

    float eff_mine = bl_mine;
    float best1_val = -INFINITY, best2_val = -INFINITY;
    uint best1_idx = 0xFFFFFFFFu, best2_idx = 0xFFFFFFFFu;
    while (active_mask != 0u) {
        const uint r = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const float ub_r = simd_broadcast(ub_mine, ushort(r));
        if (ub_r < best2_val) continue;
        const uint row = row_base + r;
        const float bl = simd_broadcast(bl_mine, ushort(r));
        const uint4 wr = ds_load_u4(head_w + size_t(row) * 256u + k);
        const float bias = simd_sum(
            dot(float4(as_type<bfloat4>(wr.xy)), x0)
            + dot(float4(as_type<bfloat4>(wr.zw)), x1)
        );
        const float v = bl + bias;
        if (lane == r) eff_mine = v;
        ds_merge_top2(best1_val, best1_idx, best2_val, best2_idx, v, row);
    }

    const float sg_m = simd_max(eff_mine);
    const float sg_l = simd_sum((valid && sg_m > -INFINITY) ? exp(eff_mine - sg_m) : 0.0f);

    threadgroup float tg_v1[NSG], tg_v2[NSG], tg_m[NSG], tg_l[NSG];
    threadgroup uint tg_i1[NSG], tg_i2[NSG];
    if (lane == 0u) {
        tg_v1[sg] = best1_val; tg_i1[sg] = best1_idx;
        tg_v2[sg] = best2_val; tg_i2[sg] = best2_idx;
        tg_m[sg] = sg_m; tg_l[sg] = sg_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v1 = (lane < uint(NSG)) ? tg_v1[lane] : -INFINITY;
        uint i1 = (lane < uint(NSG)) ? tg_i1[lane] : 0xFFFFFFFFu;
        float v2 = (lane < uint(NSG)) ? tg_v2[lane] : -INFINITY;
        uint i2 = (lane < uint(NSG)) ? tg_i2[lane] : 0xFFFFFFFFu;
        for (uint off = uint(NSG) >> 1; off > 0u; off >>= 1) {
            const float ov1 = simd_shuffle_down(v1, off);
            const uint oi1 = simd_shuffle_down(i1, off);
            const float ov2 = simd_shuffle_down(v2, off);
            const uint oi2 = simd_shuffle_down(i2, off);
            ds_merge_top2(v1, i1, v2, i2, ov1, oi1);
            ds_merge_top2(v1, i1, v2, i2, ov2, oi2);
        }
        const float mi = (lane < uint(NSG)) ? tg_m[lane] : -INFINITY;
        const float li = (lane < uint(NSG)) ? tg_l[lane] : 0.0f;
        const float m_all = simd_max(mi);
        const float l_all = simd_sum((lane < uint(NSG) && mi > -INFINITY) ? (li * exp(mi - m_all)) : 0.0f);
        if (lane == 0u) {
            out_v1[tg_id] = v1; out_i1[tg_id] = i1;
            out_v2[tg_id] = v2; out_i2[tg_id] = i2;
            out_m[tg_id] = m_all; out_l[tg_id] = l_all;
        }
    }
"""

# Stage 2 (top-2): single-TG reduction of [NTG] -> [1] (tok1, tok2, conf1, conf2).
_MARKOV_TOP2_STAGE2_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    float v1 = -INFINITY, v2 = -INFINITY;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    for (uint i = tid; i < uint(NTG); i += 256u) {
        ds_merge_top2(v1, i1, v2, i2, in_v1[i], in_i1[i]);
        ds_merge_top2(v1, i1, v2, i2, in_v2[i], in_i2[i]);
        const float cm = in_m[i];
        const float cl = in_l[i];
        if (cm > -INFINITY && cl > 0.0f) {
            const float nm = max(m_acc, cm);
            l_acc = (m_acc > -INFINITY ? l_acc * exp(m_acc - nm) : 0.0f) + cl * exp(cm - nm);
            m_acc = nm;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov1 = simd_shuffle_down(v1, off);
        const uint oi1 = simd_shuffle_down(i1, off);
        const float ov2 = simd_shuffle_down(v2, off);
        const uint oi2 = simd_shuffle_down(i2, off);
        ds_merge_top2(v1, i1, v2, i2, ov1, oi1);
        ds_merge_top2(v1, i1, v2, i2, ov2, oi2);
        const float om = simd_shuffle_down(m_acc, off);
        const float ol = simd_shuffle_down(l_acc, off);
        if (om > -INFINITY && ol > 0.0f) {
            const float nm = max(m_acc, om);
            l_acc = (m_acc > -INFINITY ? l_acc * exp(m_acc - nm) : 0.0f) + ol * exp(om - nm);
            m_acc = nm;
        }
    }
    threadgroup float tg_v1[8], tg_v2[8], tg_m[8], tg_l[8];
    threadgroup uint tg_i1[8], tg_i2[8];
    if (lane == 0u) {
        tg_v1[sg] = v1; tg_i1[sg] = i1;
        tg_v2[sg] = v2; tg_i2[sg] = i2;
        tg_m[sg] = m_acc; tg_l[sg] = l_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float sv1 = (lane < 8u) ? tg_v1[lane] : -INFINITY;
        uint si1 = (lane < 8u) ? tg_i1[lane] : 0xFFFFFFFFu;
        float sv2 = (lane < 8u) ? tg_v2[lane] : -INFINITY;
        uint si2 = (lane < 8u) ? tg_i2[lane] : 0xFFFFFFFFu;
        float sm = (lane < 8u) ? tg_m[lane] : -INFINITY;
        float sl = (lane < 8u) ? tg_l[lane] : 0.0f;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov1 = simd_shuffle_down(sv1, off);
            const uint oi1 = simd_shuffle_down(si1, off);
            const float ov2 = simd_shuffle_down(sv2, off);
            const uint oi2 = simd_shuffle_down(si2, off);
            ds_merge_top2(sv1, si1, sv2, si2, ov1, oi1);
            ds_merge_top2(sv1, si1, sv2, si2, ov2, oi2);
            const float om = simd_shuffle_down(sm, off);
            const float ol = simd_shuffle_down(sl, off);
            if (om > -INFINITY && ol > 0.0f) {
                const float nm = max(sm, om);
                sl = (sm > -INFINITY ? sl * exp(sm - nm) : 0.0f) + ol * exp(om - nm);
                sm = nm;
            }
        }
        if (lane == 0u) {
            out_tok1[0] = si1;
            out_tok2[0] = (si2 != 0xFFFFFFFFu) ? si2 : si1;
            const float c1 = (sl > 0.0f && isfinite(sv1) && isfinite(sm))
                ? clamp(exp(sv1 - sm) / sl, 0.0f, 1.0f) : 0.0f;
            const float c2 = (sl > 0.0f && isfinite(sv2) && isfinite(sm))
                ? clamp(exp(sv2 - sm) / sl, 0.0f, 1.0f) : 0.0f;
            out_conf1[0] = c1;
            out_conf2[0] = c2;
        }
    }
"""

# Fused DSpark append_context epilogue: kv_norm + RoPE tail + FP8 act_quant + pack.
# Uses simd_shuffle_xor(normed, 1u) for adjacent RoPE pairs (zero kvn[HD] TG SRAM and only
# 2 barriers total) while staying 0.0 ULP bit-exact with pack_activation(rope(kv_norm(kv))).
_DSPARK_KV_NORM_ROPE_PACK_3_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint st = threadgroup_position_in_grid.z;
    const float x0 = float(((st == 0u) ? kv0 : (st == 1u) ? kv1 : kv2)[size_t(row) * uint(HD) + tid]);
    const float wt = float((st == 0u) ? w0[tid] : (st == 1u) ? w1[tid] : w2[tid]);
    const uint p_base = row * uint(RD / 2);
    device uchar* out_row = ((st == 0u) ? pk0 : (st == 1u) ? pk1 : pk2) + size_t(row) * uint(HD + HD / 32);

    threadgroup float red[16];
    float sq = simd_sum(x0 * x0);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float t = 0.0f;
        for (uint s = 0u; s < uint(HD / 32); ++s) t += red[s];
        red[0] = rsqrt_mean_eps(t, float(HD), eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = red[0];
    const float normed = float(bfloat16_t(wt * (x0 * rk)));
    const float partner = simd_shuffle_xor(normed, 1u);

    float v = normed;
    if (tid >= uint(HD - RD)) {
        const uint p = (tid - uint(HD - RD)) >> 1;
        const float a = (lane & 1u) ? partner : normed;
        const float b = (lane & 1u) ? normed : partner;
        const float cs = cosv[p_base + p];
        const float sn = sinv[p_base + p];
        v = float(bfloat16_t((lane & 1u) ? (a * sn + b * cs) : (a * cs - b * sn)));
    }
    const float sc = act_scale(max(simd_max(abs(v)), 1e-4f));
    const float q = round_e4m3(clamp(v / sc, -448.0f, 448.0f));
    out_row[tid] = e4m3_code(q);
    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc) >> 23) & 255u));
"""

_DSPARK_KV_NORM_ROPE_PACK_1_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const float x0 = float(kv[size_t(row) * uint(HD) + tid]);
    const float wt = float(w[tid]);
    const uint p_base = row * uint(RD / 2);
    device uchar* out_row = pk + size_t(row) * uint(HD + HD / 32);

    threadgroup float red[16];
    float sq = simd_sum(x0 * x0);
    if (lane == 0u) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float t = 0.0f;
        for (uint s = 0u; s < uint(HD / 32); ++s) t += red[s];
        red[0] = rsqrt_mean_eps(t, float(HD), eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = red[0];
    const float normed = float(bfloat16_t(wt * (x0 * rk)));
    const float partner = simd_shuffle_xor(normed, 1u);

    float v = normed;
    if (tid >= uint(HD - RD)) {
        const uint p = (tid - uint(HD - RD)) >> 1;
        const float a = (lane & 1u) ? partner : normed;
        const float b = (lane & 1u) ? normed : partner;
        const float cs = cosv[p_base + p];
        const float sn = sinv[p_base + p];
        v = float(bfloat16_t((lane & 1u) ? (a * sn + b * cs) : (a * cs - b * sn)));
    }
    const float sc = act_scale(max(simd_max(abs(v)), 1e-4f));
    const float q = round_e4m3(clamp(v / sc, -448.0f, 448.0f));
    out_row[tid] = e4m3_code(q);
    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc) >> 23) & 255u));
"""

# Dual-output variant emitting both packed uint8 ring rows AND act_quant bf16 rows in one
# dispatch so DSparkContextCache keeps item.keys valid while incrementally updating its
# packed uint8 ring without re-packing window_size rows every cycle.
# Re-deriving sc2/q2 from the quantized bf16 value qv = bf16(q * sc) via one warp simd_max
# keeps the packed ring 0.0-ULP bit-identical to pack_activation(item.keys[0, 0]) even when
# round_e4m3 rounds a group amax down across a binade boundary (e.g. 225 -> 224 => 448 * sc/2).
_DSPARK_KV_NORM_ROPE_PACK_DUAL_3_SRC = _DSPARK_KV_NORM_ROPE_PACK_3_SRC.replace(
    "    out_row[tid] = e4m3_code(q);\n"
    "    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc) >> 23) & 255u));",
    "    device bfloat16_t* kv_out_row = ((st == 0u) ? qo0 : (st == 1u) ? qo1 : qo2) + size_t(row) * uint(HD);\n"
    "    const float qv = float(bfloat16_t(q * sc));\n"
    "    kv_out_row[tid] = bfloat16_t(qv);\n"
    "    const float sc2 = act_scale(max(simd_max(abs(qv)), 1e-4f));\n"
    "    const float q2 = round_e4m3(clamp(qv / sc2, -448.0f, 448.0f));\n"
    "    out_row[tid] = e4m3_code(q2);\n"
    "    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc2) >> 23) & 255u));",
)

_DSPARK_KV_NORM_ROPE_PACK_DUAL_1_SRC = _DSPARK_KV_NORM_ROPE_PACK_1_SRC.replace(
    "    out_row[tid] = e4m3_code(q);\n"
    "    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc) >> 23) & 255u));",
    "    device bfloat16_t* kv_out_row = qo + size_t(row) * uint(HD);\n"
    "    const float qv = float(bfloat16_t(q * sc));\n"
    "    kv_out_row[tid] = bfloat16_t(qv);\n"
    "    const float sc2 = act_scale(max(simd_max(abs(qv)), 1e-4f));\n"
    "    const float q2 = round_e4m3(clamp(qv / sc2, -448.0f, 448.0f));\n"
    "    out_row[tid] = e4m3_code(q2);\n"
    "    if (lane == 0u) out_row[uint(HD) + sg] = uchar(int((as_type<uint>(sc2) >> 23) & 255u));",
)


@lru_cache(maxsize=1)
def _markov_seed_lb_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_seed_lb",
        input_names=["prev_tok", "seed_idx", "embed_w", "head_w", "base_logits"],
        output_names=["seed_meta", "emb_out"],
        header=_DSPARK_VEC_HEADER,
        source=_MARKOV_SEED_LB_SRC,
    )


@lru_cache(maxsize=1)
def _markov_argmax_pruned_stage1_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_argmax_pruned_stage1",
        input_names=["emb_in", "head_w", "w_norm", "base_logits", "seed_meta"],
        output_names=["out_val", "out_idx", "out_m", "out_l"],
        header=_DSPARK_VEC_HEADER,
        source=_MARKOV_ARGMAX_PRUNED_STAGE1_SRC,
    )


@lru_cache(maxsize=1)
def _markov_argmax_stage2_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_argmax_stage2",
        input_names=["in_val", "in_idx", "in_m", "in_l"],
        output_names=["out_tok", "out_conf"],
        source=_MARKOV_ARGMAX_STAGE2_SRC,
    )


@lru_cache(maxsize=1)
def _markov_seed_top2_lb_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_seed_top2_lb",
        input_names=["prev_tok", "seed_ids", "embed_w", "head_w", "base_logits"],
        output_names=["seed_meta", "emb_out"],
        header=_DSPARK_VEC_HEADER,
        source=_MARKOV_SEED_TOP2_LB_SRC,
    )


@lru_cache(maxsize=1)
def _markov_top2_pruned_stage1_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_top2_pruned_stage1",
        input_names=["emb_in", "head_w", "w_norm", "base_logits", "seed_meta"],
        output_names=["out_v1", "out_i1", "out_v2", "out_i2", "out_m", "out_l"],
        header=_DSPARK_VEC_HEADER,
        source=_MARKOV_TOP2_PRUNED_STAGE1_SRC,
    )


@lru_cache(maxsize=1)
def _markov_top2_stage2_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_markov_top2_stage2",
        input_names=["in_v1", "in_i1", "in_v2", "in_i2", "in_m", "in_l"],
        output_names=["out_tok1", "out_tok2", "out_conf1", "out_conf2"],
        header=_DSPARK_VEC_HEADER,
        source=_MARKOV_TOP2_STAGE2_SRC,
    )


@lru_cache(maxsize=1)
def _kv_norm_rope_pack_3_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_kv_norm_rope_pack_3",
        input_names=["kv0", "kv1", "kv2", "w0", "w1", "w2", "cosv", "sinv", "eps"],
        output_names=["pk0", "pk1", "pk2"],
        header=DL._HEADER,
        source=_DSPARK_KV_NORM_ROPE_PACK_3_SRC,
    )


@lru_cache(maxsize=1)
def _kv_norm_rope_pack_1_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_kv_norm_rope_pack_1",
        input_names=["kv", "w", "cosv", "sinv", "eps"],
        output_names=["pk"],
        header=DL._HEADER,
        source=_DSPARK_KV_NORM_ROPE_PACK_1_SRC,
    )


@lru_cache(maxsize=1)
def _kv_norm_rope_pack_dual_3_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_kv_norm_rope_pack_dual_3",
        input_names=["kv0", "kv1", "kv2", "w0", "w1", "w2", "cosv", "sinv", "eps"],
        output_names=["pk0", "pk1", "pk2", "qo0", "qo1", "qo2"],
        header=DL._HEADER,
        source=_DSPARK_KV_NORM_ROPE_PACK_DUAL_3_SRC,
    )


@lru_cache(maxsize=1)
def _kv_norm_rope_pack_dual_1_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_kv_norm_rope_pack_dual_1",
        input_names=["kv", "w", "cosv", "sinv", "eps"],
        output_names=["pk", "qo"],
        header=DL._HEADER,
        source=_DSPARK_KV_NORM_ROPE_PACK_DUAL_1_SRC,
    )


@lru_cache(maxsize=8)
def _eps_f32(eps: float):
    a = mx.array([float(eps)], dtype=mx.float32)
    mx.eval(a)
    return a


@lru_cache(maxsize=32)
def _pre_init(hc_mult: int, batch: int, width: int):
    a = mx.broadcast_to(
        (mx.arange(hc_mult) == 0).astype(mx.float32), (batch, width, hc_mult)
    )
    mx.eval(a)
    return a


def _noise_embed_rows(model, batch: int, count: int):
    """Cached materialized noise-token embeddings of shape (batch, count, dim)."""
    c = model._config
    w = model.embed.weight
    noise_id = int(c.dspark_noise_token_id)
    cached = getattr(model, "_v41_dspark_noise_emb", None)
    if cached is None or cached[0] is not w or cached[1] != noise_id:
        row = model.embed(mx.array([[noise_id]], dtype=mx.uint32))
        mx.eval(row)
        cached = (w, noise_id, row)
        object.__setattr__(model, "_v41_dspark_noise_emb", cached)
    return mx.broadcast_to(cached[2], (batch, count, cached[2].shape[-1]))


def fused_kv_pack_stages(stages, pq_2d, cos_ctx, sin_ctx, c):
    """Project wkv (paired via gemv_fp8_nb) and fuse kv_norm + RoPE + act_quant + pack
    across DSpark stages into a single Metal dispatch (for 3 stages)."""
    r = int(pq_2d.shape[0])
    mma = r >= 2
    kv_raws = []
    n_stages = len(stages)
    idx = 0
    while idx < n_stages:
        if idx + 1 < n_stages:
            ya, yb = decode_fused.gemv_fp8_nb(
                pq_2d, stages[idx].attn.wkv, stages[idx + 1].attn.wkv, mma=mma
            )
            kv_raws.append(ya)
            kv_raws.append(yb)
            idx += 2
        else:
            ya, _ = decode_fused.gemv_fp8_nb(pq_2d, stages[idx].attn.wkv, mma=mma)
            kv_raws.append(ya)
            idx += 1
    hd = int(c.head_dim)
    rd = int(c.rope_head_dim)
    pdim = hd + hd // 32
    eps_arr = _eps_f32(c.norm_eps)
    cos_2d = cos_ctx.reshape(r, rd // 2).astype(mx.float32)
    sin_2d = sin_ctx.reshape(r, rd // 2).astype(mx.float32)
    if n_stages == 3:
        return list(
            _kv_norm_rope_pack_3_kernel()(
                inputs=[
                    kv_raws[0],
                    kv_raws[1],
                    kv_raws[2],
                    stages[0].attn.kv_norm.weight,
                    stages[1].attn.kv_norm.weight,
                    stages[2].attn.kv_norm.weight,
                    cos_2d,
                    sin_2d,
                    eps_arr,
                ],
                template=[("HD", hd), ("RD", rd)],
                grid=(hd, r, 3),
                threadgroup=(hd, 1, 1),
                output_shapes=[(r, pdim), (r, pdim), (r, pdim)],
                output_dtypes=[mx.uint8, mx.uint8, mx.uint8],
            )
        )
    k1 = _kv_norm_rope_pack_1_kernel()
    return [
        k1(
            inputs=[kv_raws[s], stages[s].attn.kv_norm.weight, cos_2d, sin_2d, eps_arr],
            template=[("HD", hd), ("RD", rd)],
            grid=(hd, r, 1),
            threadgroup=(hd, 1, 1),
            output_shapes=[(r, pdim)],
            output_dtypes=[mx.uint8],
        )[0]
        for s in range(n_stages)
    ]


def _append_packed_ring(prev_ring, prev_offset, new_pk, max_size):
    """Mirror DSparkContextCache.append physical-ring wrap on [L, packed_dim] uint8."""
    if prev_ring is None:
        chron = new_pk
    else:
        if prev_ring.shape[0] < max_size or prev_offset <= max_size:
            chron_prev = prev_ring
        else:
            cutoff = prev_offset % max_size
            chron_prev = (
                prev_ring
                if cutoff == 0
                else mx.concatenate([prev_ring[cutoff:], prev_ring[:cutoff]], axis=0)
            )
        chron = mx.concatenate([chron_prev, new_pk], axis=0)
    next_offset = prev_offset + int(new_pk.shape[0])
    if chron.shape[0] > max_size:
        chron = chron[-max_size:]
    if chron.shape[0] < max_size:
        return chron
    cutoff = next_offset % max_size
    if cutoff == 0:
        return chron
    split = max_size - cutoff
    return mx.concatenate([chron[split:], chron[:split]], axis=0)


def fused_append_context_stages(stages, main_x, caches, c, *, start_offset=None):
    """Fused multi-stage DSpark context append with incremental packed-ring cache update.

    Returns True when the fused Metal path ran, or False if the caller should fall back
    to per-stage ``append_context`` (e.g. non-GPU, prefill length > MAX_BATCH, or
    unfused wkv projections).
    """
    n_stages = len(stages)
    if (
        n_stages == 0
        or len(caches) != n_stages
        or mx.default_device() != mx.gpu
        or main_x.ndim != 3
        or int(main_x.shape[0]) != 1
        or not 1 <= int(main_x.shape[1]) <= decode_fused.MAX_BATCH
        or c.head_dim % 32 != 0
        or c.head_dim > 512
        or not all(decode_fused._fused_projection(st.attn.wkv) for st in stages)
    ):
        return False
    if start_offset is None:
        if len({item.offset for item in caches}) != 1:
            return False
        start = int(caches[0].offset)
    else:
        start = int(start_offset)
        for item in caches:
            if item.keys is not None and item.offset != start:
                return False

    r = int(main_x.shape[1])
    pq_2d = quantize_activation(main_x.reshape(r, -1)).astype(decode_fused._aq_dtype())
    mma = DM.use_mma(r)
    kv_raws = []
    idx = 0
    while idx < n_stages:
        if idx + 1 < n_stages:
            ya, yb = decode_fused.gemv_fp8_nb(
                pq_2d, stages[idx].attn.wkv, stages[idx + 1].attn.wkv, mma=mma
            )
            kv_raws.append(ya)
            kv_raws.append(yb)
            idx += 2
        else:
            ya, _ = decode_fused.gemv_fp8_nb(pq_2d, stages[idx].attn.wkv, mma=mma)
            kv_raws.append(ya)
            idx += 1

    hd = int(c.head_dim)
    rd = int(c.rope_head_dim)
    pdim = hd + hd // 32
    eps_arr = _eps_f32(c.norm_eps)
    cos_2d, sin_2d = decode_fused._cos_sin_nb(c, False, list(range(start, start + r)))
    cos_2d = cos_2d.astype(mx.float32)
    sin_2d = sin_2d.astype(mx.float32)

    if n_stages == 3:
        pk0, pk1, pk2, qo0, qo1, qo2 = _kv_norm_rope_pack_dual_3_kernel()(
            inputs=[
                kv_raws[0],
                kv_raws[1],
                kv_raws[2],
                stages[0].attn.kv_norm.weight,
                stages[1].attn.kv_norm.weight,
                stages[2].attn.kv_norm.weight,
                cos_2d,
                sin_2d,
                eps_arr,
            ],
            template=[("HD", hd), ("RD", rd)],
            grid=(hd, r, 3),
            threadgroup=(hd, 1, 1),
            output_shapes=[
                (r, pdim),
                (r, pdim),
                (r, pdim),
                (r, hd),
                (r, hd),
                (r, hd),
            ],
            output_dtypes=[
                mx.uint8,
                mx.uint8,
                mx.uint8,
                mx.bfloat16,
                mx.bfloat16,
                mx.bfloat16,
            ],
        )
        pks, qos = (pk0, pk1, pk2), (qo0, qo1, qo2)
    else:
        k1 = _kv_norm_rope_pack_dual_1_kernel()
        pks, qos = [], []
        for s in range(n_stages):
            pk_s, qo_s = k1(
                inputs=[kv_raws[s], stages[s].attn.kv_norm.weight, cos_2d, sin_2d, eps_arr],
                template=[("HD", hd), ("RD", rd)],
                grid=(hd, r, 1),
                threadgroup=(hd, 1, 1),
                output_shapes=[(r, pdim), (r, hd)],
                output_dtypes=[mx.uint8, mx.bfloat16],
            )
            pks.append(pk_s)
            qos.append(qo_s)

    for item, pk_s, qo_s in zip(caches, pks, qos):
        prev_keys = item.keys
        prev_offset = start if (prev_keys is None and start_offset is not None) else item.offset
        cached = getattr(item, "_v41_packed_keys", None)
        if prev_keys is None:
            prev_ring = None
        elif cached is not None and cached[0] is prev_keys and cached[1] == item.offset:
            prev_ring = cached[2]
        else:
            prev_ring = pack_activation(prev_keys[0, 0])
        item.append(qo_s[None, None, :, :], start_offset=start_offset)
        new_ring = _append_packed_ring(prev_ring, prev_offset, pk_s, item.max_size)
        item._v41_packed_keys = (item.keys, item.offset, new_ring)
    return True


class DSparkAttention(Attention):
    def append_context(self, main_x, cache, *, start_offset=None):
        c = self._config
        start = cache.offset if start_offset is None else start_offset
        positions = range(start, start + main_x.shape[1])
        kv = quantize_activation(
            rope(self.kv_norm(self.wkv(main_x)), positions, c, False)
        )
        cache.append(kv[:, None], start_offset=start_offset)

    def append_context_rows(self, main_xs, caches):
        """append_context for several requests' newly committed rows in one projection."""
        c = self._config
        positions = [
            p
            for x, item in zip(main_xs, caches)
            for p in range(item.offset, item.offset + x.shape[1])
        ]
        kv = quantize_activation(
            rope(self.kv_norm(self.wkv(mx.concatenate(main_xs, axis=1))), positions, c, False)
        )
        at = 0
        for x, item in zip(main_xs, caches):
            item.append(kv[:, None, at : at + x.shape[1]])
            at += x.shape[1]

    def __call__(self, x, cache):
        c = self._config
        caches = cache if isinstance(cache, list) else [cache]
        batch, length, _ = x.shape
        positions = [p for item in caches for p in range(item.offset, item.offset + length)]

        def flat(t):
            return t.reshape(1, batch * length, *t.shape[2:])

        q = rope(
            flat(self.wq_b(self.q_norm(self.wq_a(x))).reshape(batch, length, c.n_heads, c.head_dim)),
            positions,
            c,
            False,
        ).reshape(batch, length, c.n_heads, c.head_dim)
        draft_kv = quantize_activation(
            rope(flat(self.kv_norm(self.wkv(x))), positions, c, False)
        ).reshape(batch, length, -1)
        sizes = [item.keys.shape[2] for item in caches]
        top = max(sizes)
        rings = mx.concatenate(
            [mx.pad(item.keys[:, 0], [(0, 0), (top - size, 0), (0, 0)]) for item, size in zip(caches, sizes)]
        )
        kv = mx.concatenate([rings, draft_kv], axis=1)
        mask = None
        if min(sizes) != top:
            mask = mx.arange(top + length) >= mx.array([top - size for size in sizes])[:, None, None, None]
        # V4.1 does not apply V4's per-head query RMS normalization.
        # The checkpoint's sink and attention accumulation are FP32. SDPA
        # requires a matching sink dtype, so promote this small draft block
        # instead of rounding the learned sink down to BF16.
        out = (
            mx.fast.scaled_dot_product_attention(
                q.astype(mx.float32).transpose(0, 2, 1, 3),
                kv[:, None].astype(mx.float32),
                kv[:, None].astype(mx.float32),
                scale=c.head_dim**-0.5,
                mask=mask,
                sinks=self.attn_sink.astype(mx.float32),
            )
            .transpose(0, 2, 1, 3)
            .astype(q.dtype)
        )
        out = rope(flat(out), positions, c, False, inverse=True).reshape(
            batch, length, c.n_heads, c.head_dim
        )
        # 1017 reference DSparkAttention: act_quant(o) before the wo_a einsum.
        grouped = quantize_activation(out.reshape(batch, length, c.o_groups, -1))
        weight = self.wo_a.weight
        if isinstance(self.wo_a, nn.QuantizedLinear):
            weight = mx.dequantize(
                weight,
                self.wo_a.scales,
                self.wo_a.get("biases"),
                group_size=self.wo_a.group_size,
                bits=self.wo_a.bits,
                mode=self.wo_a.mode,
                dtype=mx.bfloat16,
            )
        weight = weight.reshape(c.o_groups, c.o_lora_rank, -1)
        return self.wo_b(mx.einsum("bsgd,grd->bsgr", grouped, weight).flatten(-2))


class MarkovHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab_size, c.dspark_markov_rank)
        self.head = nn.Linear(c.dspark_markov_rank, c.vocab_size, bias=False)

    def __call__(self, ids):
        embedding = self.embed(ids)
        return (
            project_logits(embedding, self.head.weight),
            embedding,
        )

    def _row_norms(self, head_w):
        """Lazily cached FP32 per-row L2 norms of head_w for exact Cauchy-Schwarz pruning."""
        cached = getattr(self, "_v41_markov_row_norms", None)
        if cached is not None and cached[0] is head_w:
            return cached[1]
        # Compute in FP32 so ||w_r||_2 is never underestimated by BF16 rounding.
        w32 = head_w.astype(mx.float32)
        norms = mx.sqrt(mx.sum(w32 * w32, axis=-1))
        mx.eval(norms)
        object.__setattr__(self, "_v41_markov_row_norms", (head_w, norms))
        return norms

    def greedy_draft_loop(self, base_logits, anchor_u32, *, return_conf=False):
        """Run the greedy Markov draft loop over ``base_logits`` ([1, depth, V]).

        Uses exact Cauchy-Schwarz 0.0-ULP pruning with simd_ballot to skip DRAM
        reads of head_w rows whose provable upper bound lies strictly below the
        running lower bound, while executing bit-identical FP32 dot + simd_sum
        and lowest-index tie-breaking on all surviving candidates.

        Returns ``(drafts, markov_embs)`` (or ``(drafts, markov_embs, conf)`` when
        ``return_conf=True``) with shapes ``(depth,)`` uint32, ``(1, depth, markov_rank)``,
        and ``(depth,)`` float32.
        """
        depth = int(base_logits.shape[1])
        anchor_1 = anchor_u32.reshape(1).astype(mx.uint32)
        prev = anchor_1
        embed_w = getattr(self.embed, "weight", None)
        head_w = getattr(self.head, "weight", None)
        use_fused = (
            mx.default_device() == mx.gpu
            and depth >= 1
            and embed_w is not None
            and head_w is not None
            and not hasattr(self.embed, "scales")
            and not hasattr(self.head, "scales")
            and embed_w.ndim == 2
            and head_w.ndim == 2
            and int(head_w.shape[0]) > 0
            and int(head_w.shape[1]) == 256
            and int(embed_w.shape[1]) == 256
            and embed_w.dtype == mx.bfloat16
            and head_w.dtype == mx.bfloat16
            and base_logits.ndim == 3
            and int(base_logits.shape[0]) == 1
            and int(base_logits.shape[2]) == int(head_w.shape[0])
            and base_logits.dtype == mx.float32
        )
        if use_fused:
            n_vocab = int(head_w.shape[0])
            w_norm = self._row_norms(head_w)
            nsg = _MARKOV_STAGE1_NSG
            rps = _MARKOV_STAGE1_RPS
            n_tgs = (n_vocab + nsg * rps - 1) // (nsg * rps)
            s0 = _markov_seed_lb_kernel()
            s1 = _markov_argmax_pruned_stage1_kernel()
            s2 = _markov_argmax_stage2_kernel()
            # One batched argmax over base_logits gives tight global lower-bound seeds.
            seed_ids = mx.argmax(base_logits[0], axis=-1).astype(mx.uint32)
            draft_toks = []
            embs = []
            confs = []
            for idx in range(depth):
                bl_row = base_logits[0, idx]
                seed_meta, emb_row = s0(
                    inputs=[prev, seed_ids[idx : idx + 1], embed_w, head_w, bl_row],
                    grid=(32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(2,), (256,)],
                    output_dtypes=[mx.float32, mx.bfloat16],
                )
                ov, oi, om, ol = s1(
                    inputs=[emb_row, head_w, w_norm, bl_row, seed_meta],
                    template=[("N", n_vocab), ("NSG", nsg)],
                    grid=(n_tgs * nsg * 32, 1, 1),
                    threadgroup=(nsg * 32, 1, 1),
                    output_shapes=[(n_tgs,), (n_tgs,), (n_tgs,), (n_tgs,)],
                    output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.float32],
                )
                token, conf = s2(
                    inputs=[ov, oi, om, ol],
                    template=[("NTG", n_tgs)],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1,), (1,)],
                    output_dtypes=[mx.uint32, mx.float32],
                )
                draft_toks.append(token)
                embs.append(emb_row)
                confs.append(conf)
                prev = token
            drafts = draft_toks[0] if depth == 1 else mx.concatenate(draft_toks)
            markov_embs = mx.stack(embs, axis=0)[None, :, :]
            if return_conf:
                conf_arr = confs[0] if depth == 1 else mx.concatenate(confs)
                return drafts, markov_embs, conf_arr
            return drafts, markov_embs

        draft_toks = []
        markov_embs = []
        confs = []
        for idx in range(depth):
            bias, emb_m = self(prev)
            markov_embs.append(emb_m)
            logits_2d = base_logits[:, idx, :] + bias
            token = mx.argmax(logits_2d, axis=-1).astype(mx.uint32)
            draft_toks.append(token)
            if return_conf:
                top_lp = mx.max(logits_2d, axis=-1) - mx.logsumexp(logits_2d, axis=-1)
                confs.append(mx.exp(top_lp).reshape(1))
            prev = token.reshape(1)
        drafts = mx.concatenate(draft_toks)
        if return_conf:
            return drafts, mx.stack(markov_embs, axis=1), mx.concatenate(confs)
        return drafts, mx.stack(markov_embs, axis=1)

    def greedy_draft_tree_candidates(self, base_logits, anchor_u32):
        """Run exact top-2 Cauchy-Schwarz pruned Markov drafting along the primary spine.

        Returns ``(top1_toks, top2_toks, top1_conf, top2_conf)`` each of shape ``(depth,)``
        (uint32, uint32, float32, float32). Top-1 tokens are 0.0-ULP bit-identical to
        ``greedy_draft_loop``; top-2 tokens & confidences feed low-confidence tree branching
        with zero extra head_w DRAM passes.
        """
        depth = int(base_logits.shape[1])
        anchor_1 = anchor_u32.reshape(1).astype(mx.uint32)
        prev = anchor_1
        embed_w = getattr(self.embed, "weight", None)
        head_w = getattr(self.head, "weight", None)
        use_fused = (
            mx.default_device() == mx.gpu
            and depth >= 1
            and embed_w is not None
            and head_w is not None
            and not hasattr(self.embed, "scales")
            and not hasattr(self.head, "scales")
            and embed_w.ndim == 2
            and head_w.ndim == 2
            and int(head_w.shape[0]) >= 2
            and int(head_w.shape[1]) == 256
            and int(embed_w.shape[1]) == 256
            and embed_w.dtype == mx.bfloat16
            and head_w.dtype == mx.bfloat16
            and base_logits.ndim == 3
            and int(base_logits.shape[0]) == 1
            and int(base_logits.shape[2]) == int(head_w.shape[0])
            and base_logits.dtype == mx.float32
        )
        if use_fused:
            n_vocab = int(head_w.shape[0])
            w_norm = self._row_norms(head_w)
            nsg = _MARKOV_STAGE1_NSG
            rps = _MARKOV_STAGE1_RPS
            n_tgs = (n_vocab + nsg * rps - 1) // (nsg * rps)
            seed_kern = _markov_seed_top2_lb_kernel()
            stage1_kern = _markov_top2_pruned_stage1_kernel()
            stage2_kern = _markov_top2_stage2_kernel()
            top2_seeds = mx.argpartition(-base_logits[0], kth=1, axis=-1)[:, :2].astype(
                mx.uint32
            )
            t1_list, t2_list, c1_list, c2_list = [], [], [], []
            for idx in range(depth):
                bl_row = base_logits[0, idx]
                seed_meta, emb_row = seed_kern(
                    inputs=[prev, top2_seeds[idx], embed_w, head_w, bl_row],
                    grid=(32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(2,), (256,)],
                    output_dtypes=[mx.float32, mx.bfloat16],
                )
                ov1, oi1, ov2, oi2, om, ol = stage1_kern(
                    inputs=[emb_row, head_w, w_norm, bl_row, seed_meta],
                    template=[("N", n_vocab), ("NSG", nsg)],
                    grid=(n_tgs * nsg * 32, 1, 1),
                    threadgroup=(nsg * 32, 1, 1),
                    output_shapes=[
                        (n_tgs,),
                        (n_tgs,),
                        (n_tgs,),
                        (n_tgs,),
                        (n_tgs,),
                        (n_tgs,),
                    ],
                    output_dtypes=[
                        mx.float32,
                        mx.uint32,
                        mx.float32,
                        mx.uint32,
                        mx.float32,
                        mx.float32,
                    ],
                )
                tok1, tok2, conf1, conf2 = stage2_kern(
                    inputs=[ov1, oi1, ov2, oi2, om, ol],
                    template=[("NTG", n_tgs)],
                    grid=(256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1,), (1,), (1,), (1,)],
                    output_dtypes=[mx.uint32, mx.uint32, mx.float32, mx.float32],
                )
                t1_list.append(tok1)
                t2_list.append(tok2)
                c1_list.append(conf1)
                c2_list.append(conf2)
                prev = tok1
            if depth == 1:
                return t1_list[0], t2_list[0], c1_list[0], c2_list[0]
            return (
                mx.concatenate(t1_list),
                mx.concatenate(t2_list),
                mx.concatenate(c1_list),
                mx.concatenate(c2_list),
            )

        t1_list, t2_list, c1_list, c2_list = [], [], [], []
        n_vocab = int(base_logits.shape[-1])
        for idx in range(depth):
            bias, _ = self(prev)
            logits_2d = base_logits[:, idx, :] + bias
            lse = mx.logsumexp(logits_2d, axis=-1, keepdims=True)
            tok1 = mx.argmax(logits_2d, axis=-1).astype(mx.uint32)
            v1 = mx.take_along_axis(logits_2d, tok1[:, None], axis=-1)
            conf1 = mx.exp(v1 - lse).reshape(1).astype(mx.float32)
            if n_vocab >= 2:
                masked = mx.where(
                    mx.arange(n_vocab, dtype=mx.uint32)[None, :] == tok1[:, None],
                    -mx.inf,
                    logits_2d,
                )
                tok2 = mx.argmax(masked, axis=-1).astype(mx.uint32)
                v2 = mx.take_along_axis(logits_2d, tok2[:, None], axis=-1)
                conf2 = mx.exp(v2 - lse).reshape(1).astype(mx.float32)
            else:
                tok2 = tok1
                conf2 = mx.zeros((1,), dtype=mx.float32)
            t1_list.append(tok1)
            t2_list.append(tok2)
            c1_list.append(conf1)
            c2_list.append(conf2)
            prev = tok1.reshape(1)
        return (
            mx.concatenate(t1_list),
            mx.concatenate(t2_list),
            mx.concatenate(c1_list),
            mx.concatenate(c2_list),
        )


class ConfidenceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.dim + c.dspark_markov_rank, 1, bias=False)

    def __call__(self, h, markov):
        joined = mx.concatenate([h, markov], axis=-1).astype(mx.float32)
        return (joined @ self.proj.weight.astype(mx.float32).T).squeeze(-1)


class DSparkBlock(Block):
    def __init__(self, c, stage):
        experts, active = c.get_moe_config(c.n_layers + stage)
        draft = replace(
            c,
            n_routed_experts=experts,
            n_activated_experts=active,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            # Drafts keep the A16 path, as their dense projections do.
            a8_prefill=False,
        )
        super().__init__(draft, c.n_layers + stage)
        self.attn = DSparkAttention(draft, c.n_layers + stage)
        if stage == 0:
            self.main_proj = nn.Linear(
                c.dim * len(c.dspark_target_layer_ids), c.dim, bias=False
            )
            self.main_norm = RMSNorm(c.dim, c.norm_eps)
        if stage == c.n_mtp_layers - 1:
            self.norm = RMSNorm(c.dim, c.norm_eps)
            self.markov_head = MarkovHead(c)
            self.confidence_head = ConfidenceHead(c)

    def __call__(self, h, pre, cache):
        c = self._config
        items = cache if isinstance(cache, list) else [cache]
        if (
            h.shape[0] * h.shape[1] <= decode_fused.MAX_BATCH
            and all(item.keys is not None and item.keys.shape[2] == c.window_size for item in items)
            and decode_fused.supported(self, c)
        ):
            return decode_fused.draft_block_nb(self, h, pre, items, c)
        ap, ao, ac = hc_mixes(
            h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config
        )
        h = hc_post(self.attn(self.attn_norm(hc_pre(h, pre)), cache), h, ao, ac)
        fp, fo, fc = hc_mixes(
            h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config
        )
        h = hc_post(self.ffn(self.ffn_norm(hc_pre(h, ap)), None), h, fo, fc)
        return h, fp


def make_stages(c):
    if c.dspark_block_size <= 0 or c.n_mtp_layers <= 0 or not c.dspark_target_layer_ids:
        raise ValueError("MTP preservation requires a complete DSpark configuration")
    if any(i < 0 or i >= c.n_layers for i in c.dspark_target_layer_ids):
        raise ValueError("Invalid DSpark target layer")
    if len(c.compress_ratios) < c.n_layers + c.n_mtp_layers or any(
        c.compress_ratios[c.n_layers : c.n_layers + c.n_mtp_layers]
    ):
        raise ValueError("DSpark stages require uncompressed local attention")
    return [DSparkBlock(c, i) for i in range(c.n_mtp_layers)]


def make_cache(c):
    return [DSparkContextCache(c.window_size) for _ in range(c.n_mtp_layers)]


def forward_spec(model, input_ids, main_hidden, cache, *, temperature=0.0):
    """Seed context on the first call; subsequently propose a full draft block.

    main_hidden must contain only newly committed target positions. Calls after
    priming append exactly one position, matching the published DSpark contract.
    Returned proposals still require verification by the target model.
    """
    c = model._config
    if not c.preserve_mtp:
        raise ValueError("This checkpoint was loaded without DSpark weights")
    if len(cache) != len(model.mtp) or len({item.offset for item in cache}) != 1:
        raise ValueError("DSpark stage cache offsets differ")
    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
        raise ValueError("DSpark requires one initial token per batch row")
    if (
        main_hidden.ndim != 3
        or main_hidden.shape[0] != input_ids.shape[0]
        or main_hidden.shape[-1] != c.dim * len(c.dspark_target_layer_ids)
    ):
        raise ValueError("Invalid DSpark target hidden shape")
    initial = cache[0].offset == 0
    if main_hidden.shape[1] < 1 or (not initial and main_hidden.shape[1] != 1):
        raise ValueError("DSpark decode appends exactly one committed target position")
    first = model.mtp[0]
    main_x = first.main_norm(first.main_proj(main_hidden))
    for stage, item in zip(model.mtp, cache):
        stage.attn.append_context(main_x, item)
    if initial:
        return None
    logits, h = proposal_forward(model, input_ids, cache)
    final = model.mtp[-1]
    proposed, biases, embeddings = [input_ids[:, 0]], [], []
    for i in range(c.dspark_block_size):
        bias, embedding = final.markov_head(proposed[-1])
        step = logits[:, i] + bias
        token = (
            mx.argmax(step, axis=-1)
            if temperature == 0
            else mx.random.categorical(step / temperature)
        )
        proposed.append(token.astype(input_ids.dtype))
        biases.append(step)
        embeddings.append(embedding)
    return (
        mx.stack(proposed, axis=1),
        mx.stack(biases, axis=1),
        final.confidence_head(h, mx.stack(embeddings, axis=1)),
    )


def _fused_stages_forward(model, h, pre, items_per_stage, cos, sin):
    """Run all DSpark stages via fused decode kernels with shared RoPE and
    stage-to-stage hc_post -> mix_nb fusion (0.0 ULP bit-exact with draft_block_nb)."""
    b_n, r_n = h.shape[0], h.shape[1]
    t_n = b_n * r_n
    c0 = model.mtp[0]._config
    hc, dim = c0.hc_mult, c0.dim
    w = int(items_per_stage[0][0].keys.shape[2])
    span = w + r_n
    win_offs = [b * span for b in range(b_n) for _ in range(r_n)]
    mma = DM.use_mma(t_n)
    hf = h.reshape(t_n, hc * dim)
    pre_f = pre.reshape(t_n, hc)
    pending = None
    n_stages = len(model.mtp)
    for s, (blk, items) in enumerate(zip(model.mtp, items_per_stage)):
        c = blk._config
        att = blk.attn
        if pending is not None:
            coef_a, x, xq, hf = decode_fused.mix_nb(
                blk,
                "attn",
                c,
                hf,
                pre_f,
                sub=pending[0],
                post=pending[1],
                comb=pending[2],
            )
        else:
            coef_a, x, xq, _ = decode_fused.mix_nb(blk, "attn", c, hf, pre_f)
        ap, ao, ac = coef_a[:, :hc], coef_a[:, hc : 2 * hc], coef_a[:, 2 * hc :]
        qa, kv_in = decode_fused.gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mma)
        _, qrq, packed = decode_fused.attn_mid_nb(att, qa, kv_in, cos, sin, c)
        q = decode_fused.wqb_rope_nb(att, qrq, cos, sin, c, mma)
        block = packed.reshape(b_n, r_n, -1)
        parts = []
        for b, item in enumerate(items):
            cached = getattr(item, "_v41_packed_keys", None)
            if cached is not None and cached[0] is item.keys and cached[1] == item.offset:
                pk = cached[2]
            else:
                pk = pack_activation(item.keys[0, 0])
                item._v41_packed_keys = (item.keys, item.offset, pk)
            parts.append(pk)
            parts.append(block[b])
        win = mx.concatenate(parts)
        oq = decode_fused.window_attention_bq(
            att,
            q,
            win,
            None,
            {},
            cos,
            sin,
            c,
            win_offs=win_offs,
            window=span,
        )
        a = decode_fused.gemv_fp8_nb(
            decode_fused.woa_nb(att, oq, c, mma), att.wo_b, mma=mma
        )[0]
        coef_f, x2, _, h2 = decode_fused.mix_nb(
            blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac
        )
        fp, fo, fc = coef_f[:, :hc], coef_f[:, hc : 2 * hc], coef_f[:, 2 * hc :]
        f = DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=mma)[0]
        if s + 1 < n_stages:
            pending = (f, fo, fc)
            hf = h2
            pre_f = fp
        else:
            h3 = decode_fused.hc_post_nb(f, h2, fo, fc, c)
            return hc_pre(h3.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc))


def proposal_forward(model, input_ids, cache, draft_length=None):
    """Compute parallel draft logits; the shared loop applies Markov biases."""
    h = proposal_hidden(model, input_ids, cache, draft_length)
    final = model.mtp[-1]
    return project_logits(final.norm(h), model.head.weight), h


def proposal_hidden(model, input_ids, cache, draft_length=None):
    """The last stage's output of proposal_forward, before its norm and vocabulary head
    (several requests' blocks can share one head projection)."""
    c = model._config
    width = max(1, min(draft_length or c.dspark_block_size, c.dspark_block_size))
    input_ids = input_ids.reshape(input_ids.shape[0], -1)[:, -1:]
    batch = input_ids.shape[0]
    anchor_emb = model.embed(input_ids)
    if width > 1:
        emb = mx.concatenate(
            [anchor_emb, _noise_embed_rows(model, batch, width - 1)], axis=1
        )
    else:
        emb = anchor_emb
    h = mx.repeat(emb[..., None, :], c.hc_mult, -2)
    pre = _pre_init(c.hc_mult, batch, width)
    items_per_stage = [item if isinstance(item, list) else [item] for item in cache]
    if (
        decode_fused.draft_block_nb is _DEFAULT_DRAFT_BLOCK_NB
        and batch * width <= decode_fused.MAX_BATCH
        and all(
            decode_fused.supported(stage, stage._config)
            and all(
                item.keys is not None and item.keys.shape[2] == stage._config.window_size
                for item in items
            )
            for stage, items in zip(model.mtp, items_per_stage)
        )
        and all(
            items[b].offset == items_per_stage[0][b].offset
            for items in items_per_stage[1:]
            for b in range(batch)
        )
    ):
        cos, sin = decode_fused._cos_sin_nb(
            model.mtp[0]._config,
            False,
            [item.offset + j for item in items_per_stage[0] for j in range(width)],
        )
        return _fused_stages_forward(model, h, pre, items_per_stage, cos, sin)
    for stage, item in zip(model.mtp, cache):
        h, pre = stage(h, pre, item)
    return hc_pre(h, pre)
