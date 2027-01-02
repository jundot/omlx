# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: N806, UP006, UP035, UP045
"""Optimized Metal Gated DeltaNet prefill kernels for Qwen3.5/3.6.

``gated_delta_pipelined`` serves the layouts ``gated_delta_blocks`` does not
take: the exact sequential recurrence used by mlx-lm with 8 lanes per value row,
16-row threadgroups and a software-pipelined, unrolled 12-token block. Layouts it
does not cover fall back to ``gated_delta_blocked_seq`` (the same recurrence
with threadgroup-staged q/k/v blocks and register-resident state).

The module also keeps the FLA (flash-linear-attention) chunked
WY-representation experiment as two Metal kernels (mx.fast.metal_kernel JIT;
no mlx source modification):

- Kernel A (chunk-parallel): each (batch, v-head, chunk) threadgroup computes
  intra-chunk quantities — log-decay cumsum, A = beta*K.K^T*decay (strict
  lower), X = (I+A)^-1 via forward substitution, Kt = X*(beta*gamma*k),
  U0 = X*(beta*v), M = (q.k^T)*decay (lower incl.), MU0 = M*U0,
  Qeff = gamma*q - M*Kt.
- Kernel B (state-recurrent): each (batch, v-head, Dv-block) threadgroup
  walks chunks sequentially — U = U0 - Kt*S^T, y = MU0 + Qeff*S^T,
  S <- gamma_last*S + (gamma_last/gamma * U)^T * k. The state recurrence is
  fully independent along Dv, so the Dv split adds parallelism for free.

Memory-access design: all device inner loops stream rows (coalesced across
threads that own a fixed feature column d), never columns. Pair dots (KK^T,
qK^T) go through threadgroup-staged 32-wide d-tiles.

Numerics: all accumulation in fp32; state kept fp32 (production accuracy).
"""

import contextlib
from contextvars import ContextVar
from typing import Optional, Tuple

import mlx.core as mx

_NAX_A8_MIN_T: ContextVar[Optional[int]] = ContextVar(
    "omlx_gdn_nax_a8_min_t", default=None
)


@contextlib.contextmanager
def gdn_nax_a8_scope(min_tokens: int):
    """Opt into M5 NAX chunked WY GDN prefill for an A8-enabled model call."""
    token = _NAX_A8_MIN_T.set(int(min_tokens))
    try:
        yield
    finally:
        _NAX_A8_MIN_T.reset(token)

CHUNK = 64
DV_BLK = 32

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_KERNEL_A_SRC = """
    constexpr int C = 64;
    const int tid = thread_position_in_threadgroup.x;   // 0..255
    const int c   = threadgroup_position_in_grid.x;      // chunk index
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int hk  = hv / (Hv / Hk);
    const int t0  = c * C;
    const int tt  = min(C, T - t0);
    const int nC  = (T + C - 1) / C;

    threadgroup float lcg_s[C];
    threadgroup float bet_s[C];
    threadgroup float bg_s[C];   // beta * exp(lcg)
    threadgroup float eg_s[C];   // exp(lcg)
    threadgroup float As[C][C + 1];
    threadgroup InT kst[C][34];  // staged 32-wide d-tile of k
    threadgroup InT qst[C][34];  // staged 32-wide d-tile of q

    // q,k: [B,T,Hk,Dk], v: [B,T,Hv,Dv], g,beta: [B,T,Hv]
    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv;
    const size_t row = (size_t)Hk * Dk;

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            float gi = (i < tt) ? g[((size_t)b * T + t0 + i) * Hv + hv] : 1.0f;
            acc += log(max(gi, 1e-6f));
            lcg_s[i] = acc;
        }
    }
    if (tid == 32) {
        for (int i = 0; i < C; ++i) {
            bet_s[i] = (i < tt) ? beta[((size_t)b * T + t0 + i) * Hv + hv] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
        eg_s[tid] = exp(lcg_s[tid]);
        bg_s[tid] = bet_s[tid] * eg_s[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- A = KK^T and M = qK^T pair dots via staged 32-wide d-tiles ----
    // Each thread owns 16 (i,j) pairs; partial dots accumulate over 4 tiles.
    float accA[16];
    float accM[16];
    for (int r = 0; r < 16; ++r) { accA[r] = 0.0f; accM[r] = 0.0f; }
    for (int dt = 0; dt < Dk; dt += 32) {
        // stage k/q tiles: 64 rows x 32 cols, coalesced (thread -> (row, col))
        for (int p = tid; p < C * 32; p += 256) {
            const int r = p / 32, cc = p % 32;
            kst[r][cc] = k_base[(size_t)(t0 + r) * row + dt + cc];
            qst[r][cc] = q_base[(size_t)(t0 + r) * row + dt + cc];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 16; ++r) {
            const int p = tid * 16 + r;     // pair index
            const int i = p / C, j = p % C;
            if (j <= i) {
                float da = 0.0f, dm = 0.0f;
                for (int dd = 0; dd < 32; ++dd) {
                    const float kjd = (float)kst[j][dd];
                    da += (float)kst[i][dd] * kjd;
                    dm += (float)qst[i][dd] * kjd;
                }
                accA[r] += da;
                accM[r] += dm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // write A (strict lower); stash M in qst-free time later — M recomputed
    // from accM after X is done, so keep accM in registers.
    for (int r = 0; r < 16; ++r) {
        const int p = tid * 16 + r;
        const int i = p / C, j = p % C;
        float a = 0.0f;
        if (j < i && i < tt)
            a = bet_s[i] * exp(lcg_s[i] - lcg_s[j]) * accA[r];
        As[i][j] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- X = (I+A)^{-1} forward substitution (row i overwrites As row i) ----
    for (int i = 0; i < C; ++i) {
        float x = 0.0f;
        if (tid < C) {
            x = (tid == i) ? 1.0f : 0.0f;
            for (int j = 0; j < i; ++j)
                x -= As[i][j] * As[j][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < C) As[i][tid] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // out layouts: [B,Hv,nC,C,D]
    const size_t out_off = (((size_t)b * Hv + hv) * nC + c) * C;
    device InT* Kt_o  = Kt  + out_off * Dk;
    device InT* U0_o  = U0  + out_off * Dv;
    device InT* MU0_o = MU0 + out_off * Dv;
    device InT* Qe_o  = Qeff + out_off * Dk;
    device float* lcg_o = lcg + out_off;
    if (tid < C) lcg_o[tid] = lcg_s[tid];

    // ---- Kt = X @ (bg*k), U0 = X @ (beta*v): row-streaming ----
    // Thread owns column d = tid % Dk and half of the i range; k/v rows are
    // read coalesced once per j and broadcast into 32 register accumulators.
    {
        const int d = tid % Dk;
        const int i0 = (tid / Dk) * 32;   // 0 or 32
        float aK[32];
        float aV[32];
        for (int ii = 0; ii < 32; ++ii) { aK[ii] = 0.0f; aV[ii] = 0.0f; }
        for (int j = 0; j < tt; ++j) {
            const float kb = bg_s[j] * (float)k_base[(size_t)(t0 + j) * row + d];
            const float vb = bet_s[j] * (float)v_base[(size_t)(t0 + j) * Hv * Dv + d];
            for (int ii = 0; ii < 32; ++ii) {
                const float x = As[i0 + ii][j];
                aK[ii] += x * kb;
                aV[ii] += x * vb;
            }
        }
        for (int ii = 0; ii < 32; ++ii) {
            Kt_o[(size_t)(i0 + ii) * Dk + d] = (InT)aK[ii];
            U0_o[(size_t)(i0 + ii) * Dv + d] = (InT)aV[ii];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // ---- write M into As (X no longer needed) ----
    for (int r = 0; r < 16; ++r) {
        const int p = tid * 16 + r;
        const int i = p / C, j = p % C;
        float m = 0.0f;
        if (j <= i && i < tt)
            m = accM[r] * exp(lcg_s[i] - lcg_s[j]);
        As[i][j] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- MU0 = M @ U0 ; Qeff = gamma*q - M @ Kt: row-streaming ----
    {
        const int d = tid % Dk;
        const int i0 = (tid / Dk) * 32;
        float aU[32];
        float aQ[32];
        for (int ii = 0; ii < 32; ++ii) { aU[ii] = 0.0f; aQ[ii] = 0.0f; }
        for (int j = 0; j < C; ++j) {
            const float u0 = (float)U0_o[(size_t)j * Dv + d];
            const float kt = (float)Kt_o[(size_t)j * Dk + d];
            for (int ii = 0; ii < 32; ++ii) {
                const float m = As[i0 + ii][j];
                aU[ii] += m * u0;
                aQ[ii] += m * kt;
            }
        }
        for (int ii = 0; ii < 32; ++ii) {
            const int i = i0 + ii;
            MU0_o[(size_t)i * Dv + d] = (InT)aU[ii];
            const float qg = (i < tt)
                ? eg_s[i] * (float)q_base[(size_t)(t0 + i) * row + d]
                : 0.0f;
            Qe_o[(size_t)i * Dk + d] = (InT)(qg - aQ[ii]);
        }
    }
"""

_KERNEL_B_SRC = """
    constexpr int C = 64;
    constexpr int DB = 32;                                 // Dv block
    const int tid = thread_position_in_threadgroup.x;     // 0..255
    const int blk = threadgroup_position_in_grid.x;        // Dv/DB block
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int nC  = (T + C - 1) / C;
    const int dv0 = blk * DB;

    threadgroup float S_s[DB][Dk + 4];   // state slice; +4 pad keeps float4 alignment, avoids conflicts
    threadgroup half  U_s[C][DB + 4];    // U (v_new) chunk slice
    threadgroup InT   kst[C][68];        // staged 64-wide d-tile of k
    threadgroup float lcg_s[C];
    threadgroup float r_s[C];            // exp(lcg_last - lcg)

    // state: [B,Hv,Dv,Dk]
    device const float* S_in = state_in + (((size_t)b * Hv + hv) * Dv + dv0) * Dk;
    device float* S_out      = state_out + (((size_t)b * Hv + hv) * Dv + dv0) * Dk;

    for (int p = tid; p < DB * Dk; p += 256)
        S_s[p / Dk][p % Dk] = S_in[((size_t)(p / Dk)) * Dk + (p % Dk)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int hk = hv / (Hv / Hk);
    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const size_t krow = (size_t)Hk * Dk;

    for (int c = 0; c < nC; ++c) {
        const int t0 = c * C;
        const int tt = min(C, T - t0);
        const size_t off = (((size_t)b * Hv + hv) * nC + c) * C;
        const device InT* Kt_c  = Kt  + off * Dk;
        const device InT* U0_c  = U0  + off * Dv;
        const device InT* MU0_c = MU0 + off * Dv;
        const device InT* Qe_c  = Qeff + off * Dk;

        if (tid < C) {
            lcg_s[tid] = lcg[off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float lcg_last = lcg_s[C - 1];
        if (tid < C) r_s[tid] = exp(lcg_last - lcg_s[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // U[i][dv] = U0 - Kt.S ; y[i][dv] = MU0 + Qeff.S
        // 2048 outputs / 256 threads = 8 each; float4 rows, S from smem.
        for (int p = tid; p < C * DB; p += 256) {
            const int i = p / DB, dv = p % DB;
            float4 aU4 = 0.0f, aY4 = 0.0f;
            const device vec<InT,4>* Kt4 = (const device vec<InT,4>*)(Kt_c + (size_t)i * Dk);
            const device vec<InT,4>* Qe4 = (const device vec<InT,4>*)(Qe_c + (size_t)i * Dk);
            const threadgroup float4* S4 =
                (const threadgroup float4*)&S_s[dv][0];
            for (int d4 = 0; d4 < Dk / 4; ++d4) {
                const float4 s4 = S4[d4];
                aU4 += float4(Kt4[d4]) * s4;
                aY4 += float4(Qe4[d4]) * s4;
            }
            const float accU = aU4.x + aU4.y + aU4.z + aU4.w;
            const float accY = aY4.x + aY4.y + aY4.z + aY4.w;
            U_s[i][dv] = (half)((float)U0_c[(size_t)i * Dv + dv0 + dv] - accU);
            if (i < tt) {
                const float yv = (float)MU0_c[(size_t)i * Dv + dv0 + dv] + accY;
                y[(((size_t)b * T + t0 + i) * Hv + hv) * Dv + dv0 + dv] = (InT)yv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[dv][d] = exp(lcg_last)*S + sum_i r_i * U[i][dv] * k_i[d]
        // k is staged into smem in 64-wide d-tiles (coalesced rows), so the
        // i-loop below never touches device memory.
        const float gl = exp(lcg_last);
        for (int dt = 0; dt < Dk; dt += 64) {
            for (int p = tid; p < C * 64; p += 256) {
                const int i = p / 64, dd = p % 64;
                kst[i][dd] = k_base[(size_t)(t0 + i) * krow + dt + dd];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = tid; p < DB * 64; p += 256) {
                const int dv = p / 64, dd = p % 64;
                float acc = gl * S_s[dv][dt + dd];
                for (int i = 0; i < tt; ++i) {
                    acc += r_s[i] * (float)U_s[i][dv] * (float)kst[i][dd];
                }
                S_s[dv][dt + dd] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int p = tid; p < DB * Dk; p += 256)
        S_out[((size_t)(p / Dk)) * Dk + (p % Dk)] = S_s[p / Dk][p % Dk];
"""

_kernel_a = None
_kernel_b = None


def _get_kernels():
    global _kernel_a, _kernel_b
    if _kernel_a is None:
        _kernel_a = mx.fast.metal_kernel(
            name="omlx_gdn_chunk_intra",
            input_names=["q", "k", "v", "g", "beta", "T"],
            output_names=["Kt", "U0", "MU0", "Qeff", "lcg"],
            source=_KERNEL_A_SRC,
            header=_HEADER,
        )
        _kernel_b = mx.fast.metal_kernel(
            name="omlx_gdn_chunk_scan",
            input_names=["k", "Kt", "U0", "MU0", "Qeff", "lcg", "state_in", "T"],
            output_names=["y", "state_out"],
            source=_KERNEL_B_SRC,
            header=_HEADER,
        )
    return _kernel_a, _kernel_b


SEGMENT = 4096  # tokens per A->B pipeline segment (bounds intermediate buffers)


def gated_delta_chunked_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Segmented driver: run the fused chunked kernels on SEGMENT-token
    slices so intermediate buffers stay small and get reused."""
    T = q.shape[1]
    if T <= SEGMENT:
        return _gated_delta_chunked_metal_seg(q, k, v, g, beta, state)
    ys = []
    for s0 in range(0, T, SEGMENT):
        s1 = min(s0 + SEGMENT, T)
        y, state = _gated_delta_chunked_metal_seg(
            mx.contiguous(q[:, s0:s1]), mx.contiguous(k[:, s0:s1]),
            mx.contiguous(v[:, s0:s1]), mx.contiguous(g[:, s0:s1]),
            mx.contiguous(beta[:, s0:s1]), state,
        )
        ys.append(y)
    return mx.concatenate(ys, axis=1), state


def _gated_delta_chunked_metal_seg(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Chunked-parallel Gated DeltaNet prefill (scalar gating, fused Metal).

    q,k: [B,T,Hk,Dk]; v: [B,T,Hv,Dv]; g,beta: [B,T,Hv] fp32;
    state: [B,Hv,Dv,Dk] fp32. Returns y [B,T,Hv,Dv] (q.dtype) and fp32 state.
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    nC = (T + CHUNK - 1) // CHUNK
    in_dtype = q.dtype
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    g = g.astype(mx.float32)
    beta = beta.astype(mx.float32)

    ka, kb = _get_kernels()
    tmpl = [("InT", in_dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)]

    Kt, U0, MU0, Qeff, lcg = ka(
        inputs=[q, k, v, g, beta, T],
        template=tmpl,
        grid=(256 * nC, Hv, B),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (B, Hv, nC, CHUNK, Dk),
            (B, Hv, nC, CHUNK, Dv),
            (B, Hv, nC, CHUNK, Dv),
            (B, Hv, nC, CHUNK, Dk),
            (B, Hv, nC, CHUNK),
        ],
        output_dtypes=[in_dtype] * 4 + [mx.float32],
    )
    y, state_out = kb(
        inputs=[k, Kt, U0, MU0, Qeff, lcg, state, T],
        template=tmpl,
        grid=(256 * (Dv // DV_BLK), Hv, B),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[in_dtype, mx.float32],
    )
    return y, state_out


# ---------------------------------------------------------------------------
# Kernel S: blocked-sequential Gated DeltaNet prefill.
#
# Same recurrence as mlx_lm's sequential kernel (exact algorithm, no chunked
# reformulation -> half the FLOPs of the WY-chunked path), but restructured
# for Apple-GPU efficiency:
#   - k/q/v are staged into threadgroup memory in TB-token blocks with
#     coalesced cooperative loads. The stock kernel re-reads k/q from device
#     once per (Dv/4)-slice threadgroup => 32x redundant traffic (~13 GB per
#     16k-token layer). Here each v-head is split into Dv/16 blocks => 8x
#     fewer threadgroups touching the same k/q rows, and each row is read
#     from device exactly once per threadgroup.
#   - State stays in registers: thread owns (dv, 16-wide d-range) fragments;
#     the k.state and q.state contractions reduce across the 8 threads of a
#     dv row via simd_shuffle_down (no threadgroup barriers in the hot loop).
# ---------------------------------------------------------------------------

_KERNEL_S_SRC = """
    constexpr int TB = 32;                             // time block
    constexpr int DB = 32;                             // dv rows per threadgroup
    const int tid = thread_position_in_threadgroup.x;  // 0..255
    const int blk = threadgroup_position_in_grid.x;    // Dv/DB block
    const int hv  = threadgroup_position_in_grid.y;
    const int b   = threadgroup_position_in_grid.z;
    const int hk  = hv / (Hv / Hk);
    const int dv0 = blk * DB;

    // thread -> (dv row, 16-wide d segment); 8 threads per dv row, all in
    // the same simdgroup (lane = (dv%4)*8 + seg).
    const int dv  = tid / 8;            // 0..31
    const int seg = tid % 8;            // 0..7
    const int d0  = seg * 16;

    threadgroup InT k_s[TB][Dk + 8];
    threadgroup InT q_s[TB][Dk + 8];
    threadgroup InT v_s[TB][DB + 8];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];

    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    const size_t krow = (size_t)Hk * Dk;

    // state fragment in registers: [dv0+dv][d0..d0+16]
    float4 st[4];
    {
        const device float4* S_in = (const device float4*)(
            state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
        for (int i = 0; i < 4; ++i) st[i] = S_in[i];
    }

    device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tt = min(TB, T - t0);
        // cooperative staging (coalesced): k/q rows, v slice, g/beta
        for (int p = tid; p < tt * Dk; p += 256) {
            const int r = p / Dk, d = p % Dk;
            k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
            q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
        }
        for (int p = tid; p < tt * DB; p += 256) {
            const int r = p / DB, d = p % DB;
            v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
        }
        for (int p = tid; p < tt; p += 256) {
            g_s[p] = g[((size_t)b * T + t0 + p) * Hv + hv];
            b_s[p] = beta[((size_t)b * T + t0 + p) * Hv + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < tt; ++t) {
            const float gt = g_s[t];
            const float bt = b_s[t];
            const threadgroup vec<InT,4>* k4 =
                (const threadgroup vec<InT,4>*)&k_s[t][d0];
            const threadgroup vec<InT,4>* q4 =
                (const threadgroup vec<InT,4>*)&q_s[t][d0];
            float4 kf[4];
            for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
            // kv_mem = (g*state) . k ; decay applied to state first
            float4 p4 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] *= gt;
                p4 += st[i] * kf[i];
            }
            float part = p4.x + p4.y + p4.z + p4.w;
            // reduce across the 8 segment-threads of this dv row
            part += simd_shuffle_down(part, 4);
            part += simd_shuffle_down(part, 2);
            part += simd_shuffle_down(part, 1);
            const float kv_mem = simd_shuffle(part, (tid % 32) / 8 * 8);
            const float delta = ((float)v_s[t][dv] - kv_mem) * bt;

            float4 o4 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                st[i] += kf[i] * delta;
                o4 += st[i] * float4(q4[i]);
            }
            float out = o4.x + o4.y + o4.z + o4.w;
            out += simd_shuffle_down(out, 4);
            out += simd_shuffle_down(out, 2);
            out += simd_shuffle_down(out, 1);
            if (seg == 0) {
                y_base[(size_t)(t0 + t) * Hv * Dv + dv] = (InT)out;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        device float4* S_out = (device float4*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
        for (int i = 0; i < 4; ++i) S_out[i] = st[i];
    }
"""

_SUPPORTED_BLOCK_T = (16, 32, 48)
_kernel_s_by_tb = {}


def _normalize_block_t(block_t: int | str | None, input_dtype=None) -> int:
    if block_t is None:
        # Qwen3.6 GDN inputs use float32 (mamba_ssm_dtype). TB=32 needs
        # 40,192 bytes for the 128/128, 16/32 layout, exceeding Metal's
        # 32 KiB threadgroup-memory limit. TB=16 needs 20,096 bytes.
        block_t = 16 if input_dtype == mx.float32 else 32
    block_t = int(block_t)
    if block_t not in _SUPPORTED_BLOCK_T:
        raise ValueError(f"block_t must be one of {_SUPPORTED_BLOCK_T}, got {block_t}")
    return block_t


def _get_kernel_s(block_t: int | str | None = None, input_dtype=None):
    block_t = _normalize_block_t(block_t, input_dtype)
    kernel = _kernel_s_by_tb.get(block_t)
    if kernel is None:
        source = _KERNEL_S_SRC.replace(
            "constexpr int TB = 32;", f"constexpr int TB = {block_t};"
        )
        kernel = mx.fast.metal_kernel(
            name=f"omlx_gdn_blocked_seq_tb{block_t}",
            input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
            output_names=["y", "state_out"],
            source=source,
            header=_HEADER,
        )
        _kernel_s_by_tb[block_t] = kernel
    return kernel


def gated_delta_blocked_seq(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    block_t: int | None = None,
) -> Tuple[mx.array, mx.array]:
    """Blocked-sequential Gated DeltaNet prefill (exact recurrence).

    q,k: [B,T,Hk,Dk]; v: [B,T,Hv,Dv]; g,beta: [B,T,Hv] fp32;
    state: [B,Hv,Dv,Dk] fp32. Returns y [B,T,Hv,Dv] (q.dtype), fp32 state.
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    in_dtype = q.dtype
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    g = g.astype(mx.float32)
    beta = beta.astype(mx.float32)
    ks = _get_kernel_s(block_t, in_dtype)
    y, state_out = ks(
        inputs=[q, k, v, g, beta, state, T],
        template=[("InT", in_dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(256 * (Dv // 32), Hv, B),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[in_dtype, mx.float32],
    )
    return y, state_out


# ---------------------------------------------------------------------------
# Kernel P: software-pipelined blocked-sequential Gated DeltaNet prefill.
#
# Same per-step math as mlx_lm's gated_delta_kernel and Kernel S; only the
# fp32 summation order of the two 128-wide dots differs:
#     S = S * g_t;  p = S.k_t;  delta = (v_t - p) * beta_t;
#     S = S + k_t * delta;  y_t = S.q_t
# The recurrence is issue- and latency-bound (the per-step dependency chain
# runs through two cross-lane reductions), so the layout trades a little
# reduction work for parallelism and hides the rest by scheduling:
#   - 8 lanes own a value row, 16 fp32 state channels each, held in
#     registers as four float4 granules at columns seg, seg+8, seg+16, seg+24
#     (bank-conflict-free threadgroup reads). A 128-thread threadgroup covers
#     16 rows, so 8 x Hv threadgroups spread evenly over the GPU cores.
#   - q/k (input dtype), v, g and beta are staged in threadgroup memory per
#     12-token block; the next block is prefetched into registers while the
#     current one runs.
#   - The 12 steps of a block are unrolled and software pipelined: step
#     t+1's k/g/beta/v are read during step t, and the q.S partials of four
#     steps are reduced together (a reduce-scatter that leaves each step's y
#     on its own lane pair, with the same pairwise tree as a per-step
#     reduction) after the next step's decay and k.S FMAs, so the in-order
#     issue does not stall on those shuffles.
#   - Dots accumulate in float2 (one horizontal add each) and the k.S dot is
#     all-reduced over the 8 lanes with xor shuffles; y is buffered per
#     block and written with 8-byte stores.
# ---------------------------------------------------------------------------

_PIPE_TB = 12  # tokens staged per block
_PIPE_DB = 16  # value rows per threadgroup
_PIPE_THREADS = _PIPE_DB * 8  # 8 lanes per row


def _pipe_load_vec(arr: str, dst: str, t: str) -> str:
    return "".join(
        f"{dst}[{i}] = float4(*(const threadgroup vec<InT, 4>*)"
        f"(&{arr}[{t}][4 * (seg + 8 * {i})]));\n"
        for i in range(4)
    )


def _pipe_reduce_q(t: str) -> str:
    # q.S partials of step t (carried in pq_prev) -> y_s[t][row] on lane 0.
    return (
        "{\n"
        "float yq = pq_prev;\n"
        "yq += simd_shuffle_down(yq, 4);\n"
        "yq += simd_shuffle_down(yq, 2);\n"
        "yq += simd_shuffle_down(yq, 1);\n"
        f"if (seg == 0) y_s[{t}][rg] = static_cast<InT>(yq);\n"
        "}\n"
    )


def _pipe_reduce_q4(s0: int) -> str:
    # q.S partials of steps s0..s0+3 (pq4[0..3]) -> y_s: a reduce-scatter
    # over the 8 lanes that leaves step s0 + 2*b2 + b1 on lanes (b2, b1, *).
    # Each sum uses the pairwise tree of _pipe_reduce_q (lane ^4, ^2, ^1),
    # so the result is bit-identical to reducing every step on its own.
    return (
        "{\n"
        "const bool qb2 = (seg & 4) != 0, qb1 = (seg & 2) != 0;\n"
        "float qa = qb2 ? pq4[2] : pq4[0];\n"
        "float qb = qb2 ? pq4[3] : pq4[1];\n"
        "qa += simd_shuffle_xor(qb2 ? pq4[0] : pq4[2], 4);\n"
        "qb += simd_shuffle_xor(qb2 ? pq4[1] : pq4[3], 4);\n"
        "float qx = qb1 ? qb : qa;\n"
        "qx += simd_shuffle_xor(qb1 ? qa : qb, 2);\n"
        "qx += simd_shuffle_xor(qx, 1);\n"
        f"if ((seg & 1) == 0) y_s[{s0} + (qb2 ? 2 : 0) + (qb1 ? 1 : 0)][rg] ="
        " static_cast<InT>(qx);\n"
        "}\n"
    )


def _pipe_step(t, load_next, reduce_prev) -> str:
    """One recurrence step at block-local index ``t``.

    Full blocks pass ``t`` as an int: step t+1's operands are read when
    ``load_next``, the q.S partial goes to pq4[t % 4], and the four steps
    before t are reduced here when t is a multiple of 4. The tail block
    passes C expressions (``t``, ``load_next``) and ``reduce_prev=None``:
    per-step q.S reduction of step t-1 when t > 0, partial in pq_prev.
    """
    nxt = (
        _pipe_load_vec("k_s", "k_next", f"({t}) + 1")
        + f"g_next = g_s[({t}) + 1]; b_next = b_s[({t}) + 1]; "
        f"v_next = v_s[({t}) + 1][rg];\n"
    )
    code = "{\n"
    code += "float4 kc[4];\nfor (int i = 0; i < 4; ++i) kc[i] = k_next[i];\n"
    code += "const float gc = g_next, bc = b_next, vc = v_next;\n"
    if load_next is True:
        code += nxt
    elif load_next is not False:
        code += f"if ({load_next}) {{\n{nxt}}}\n"
    # decay, then the k.S partial dot
    code += (
        "float2 a2 = 0.0f;\n"
        "for (int i = 0; i < 4; ++i) {\n"
        "    st[i] = st[i] * gc;\n"
        "    a2 = fma(st[i].xy, kc[i].xy, a2);\n"
        "    a2 = fma(st[i].zw, kc[i].zw, a2);\n"
        "}\n"
    )
    if reduce_prev is None:
        code += f"if (({t}) > 0) " + _pipe_reduce_q(f"({t}) - 1")
    elif reduce_prev:
        code += _pipe_reduce_q4(t - 4)
    code += (
        "float p = a2.x + a2.y;\n"
        "p += simd_shuffle_xor(p, 4);\n"
        "p += simd_shuffle_xor(p, 2);\n"
        "p += simd_shuffle_xor(p, 1);\n"
        "float4 qc[4];\n"
        + _pipe_load_vec("q_s", "qc", t)
        + "const float delta = (vc - p) * bc;\n"
        "float2 o2 = 0.0f;\n"
        "for (int i = 0; i < 4; ++i) {\n"
        "    st[i] = fma(kc[i], float4(delta), st[i]);\n"
        "    o2 = fma(st[i].xy, qc[i].xy, o2);\n"
        "    o2 = fma(st[i].zw, qc[i].zw, o2);\n"
        "}\n"
    )
    if reduce_prev is None:
        code += "pq_prev = o2.x + o2.y;\n"
    else:
        code += f"pq4[{t % 4}] = o2.x + o2.y;\n"
    return code + "}\n"


def _pipelined_source(tb: int = _PIPE_TB) -> str:
    assert tb % 4 == 0
    full_block = "".join(
        f"// step {t}\n" + _pipe_step(t, t + 1 < tb, t > 0 and t % 4 == 0)
        for t in range(tb)
    ) + _pipe_reduce_q4(tb - 4)
    tail_block = (
        "for (int t = 0; t < tt; ++t) "
        + _pipe_step("t", "t + 1 < tt", None)
        + _pipe_reduce_q("tt - 1")
    )
    first_operands = (
        _pipe_load_vec("k_s", "k_next", "0")
        + "g_next = g_s[0]; b_next = b_s[0]; v_next = v_s[0][rg];\n"
    )
    return f"""
    constexpr int TB = {tb};
    constexpr int DB = {_PIPE_DB};
    constexpr int NT = {_PIPE_THREADS};
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int hk = hv / (Hv / Hk);
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;   // value row within the threadgroup
    const int seg = tid % 8;  // lane within the row

    threadgroup InT k_s[TB][Dk];
    threadgroup InT q_s[TB][Dk];
    threadgroup float v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];
    threadgroup InT y_s[TB][DB];

    const size_t krow = (size_t)Hk * Dk;
    const size_t vrow = (size_t)Hv * Dv;
    const device InT* k_base = k + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* q_base = q + ((size_t)b * T * Hk + hk) * Dk;
    const device InT* v_base = v + ((size_t)b * T * Hv + hv) * Dv + dv0;
    device InT* y_base = y + ((size_t)b * T * Hv + hv) * Dv + dv0;

    // fp32 state row fragment: channels 4*(seg + 8*i) .. +3, i = 0..3
    float4 st[4];
    {{
        const device float4* S_in = (const device float4*)(
            state_in + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) st[i] = S_in[seg + 8 * i];
    }}

    // register prefetch of one block (k/q rows, v slice, g, beta)
    constexpr int KQ4 = TB * Dk / 4;
    constexpr int NKQ = (KQ4 + NT - 1) / NT;
    constexpr int V4 = TB * DB / 4;
    constexpr int NV = (V4 + NT - 1) / NT;
    vec<InT, 4> pk[NKQ];
    vec<InT, 4> pq[NKQ];
    vec<InT, 4> pv[NV];
    float pg = 0.0f, pb = 0.0f;
#define GDN_PIPE_FETCH(T0N) {{ \\
        const int ttn = min(TB, T - (T0N)); \\
        for (int j = 0; j < NKQ; ++j) {{ \\
            const int p = tid + j * NT; \\
            if (p < ttn * (Dk / 4)) {{ \\
                const int r = p / (Dk / 4), c4 = p % (Dk / 4); \\
                const size_t off = (size_t)((T0N) + r) * krow + 4 * c4; \\
                pk[j] = *(const device vec<InT, 4>*)(k_base + off); \\
                pq[j] = *(const device vec<InT, 4>*)(q_base + off); \\
            }} \\
        }} \\
        for (int j = 0; j < NV; ++j) {{ \\
            const int p = tid + j * NT; \\
            if (p < ttn * (DB / 4)) {{ \\
                const int r = p / (DB / 4), c4 = p % (DB / 4); \\
                pv[j] = *(const device vec<InT, 4>*)( \\
                    v_base + (size_t)((T0N) + r) * vrow + 4 * c4); \\
            }} \\
        }} \\
        if (tid < ttn) {{ \\
            pg = g[((size_t)b * T + (T0N) + tid) * Hv + hv]; \\
            pb = beta[((size_t)b * T + (T0N) + tid) * Hv + hv]; \\
        }} \\
    }}
    GDN_PIPE_FETCH(0)

    float4 k_next[4];
    float g_next = 0.0f, b_next = 0.0f, v_next = 0.0f;
    float pq_prev = 0.0f;
    float pq4[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        for (int j = 0; j < NKQ; ++j) {{
            const int p = tid + j * NT;
            if (p < tt * (Dk / 4)) {{
                const int r = p / (Dk / 4), c4 = p % (Dk / 4);
                *(threadgroup vec<InT, 4>*)(&k_s[r][4 * c4]) = pk[j];
                *(threadgroup vec<InT, 4>*)(&q_s[r][4 * c4]) = pq[j];
            }}
        }}
        for (int j = 0; j < NV; ++j) {{
            const int p = tid + j * NT;
            if (p < tt * (DB / 4)) {{
                const int r = p / (DB / 4), c4 = p % (DB / 4);
                *(threadgroup float4*)(&v_s[r][4 * c4]) = float4(pv[j]);
            }}
        }}
        if (tid < tt) {{
            g_s[tid] = pg;
            b_s[tid] = pb;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t0 + TB < T) GDN_PIPE_FETCH(t0 + TB)
{first_operands}
        if (tt == TB) {{
{full_block}
        }} else {{
{tail_block}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * (DB / 4); p += NT) {{
            const int r = p / (DB / 4), c4 = p % (DB / 4);
            *(device vec<InT, 4>*)(y_base + (size_t)(t0 + r) * vrow + 4 * c4) =
                *(threadgroup vec<InT, 4>*)(&y_s[r][4 * c4]);
        }}
    }}
#undef GDN_PIPE_FETCH

    {{
        device float4* S_out = (device float4*)(
            state_out + (((size_t)b * Hv + hv) * Dv + dv0 + rg) * Dk);
        for (int i = 0; i < 4; ++i) S_out[seg + 8 * i] = st[i];
    }}
"""


_kernel_p = None


def _get_kernel_p():
    global _kernel_p
    if _kernel_p is None:
        _kernel_p = mx.fast.metal_kernel(
            name=f"omlx_gdn_pipelined_tb{_PIPE_TB}",
            input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
            output_names=["y", "state_out"],
            source=_pipelined_source(_PIPE_TB),
            header=_HEADER,
        )
    return _kernel_p


_PIPE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def gated_delta_pipelined_supported(q: mx.array, k: mx.array, v: mx.array) -> bool:
    """True for the layouts Kernel P covers (128-wide keys, 16-row value blocks)."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    return (
        Dk == 128
        and Dv % _PIPE_DB == 0
        and Hk > 0
        and Hv % Hk == 0
        and T > 0
        and q.dtype in _PIPE_DTYPES
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    )


def gated_delta_pipelined(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Software-pipelined blocked-sequential Gated DeltaNet prefill.

    q,k: [B,T,Hk,Dk]; v: [B,T,Hv,Dv]; g,beta: [B,T,Hv]; state: [B,Hv,Dv,Dk]
    fp32. Returns y [B,T,Hv,Dv] (q.dtype) and the fp32 state. Layouts that
    ``gated_delta_pipelined_supported`` rejects run ``gated_delta_blocked_seq``.
    """
    if not gated_delta_pipelined_supported(q, k, v):
        return gated_delta_blocked_seq(q, k, v, g, beta, state)
    a8_min_t = _NAX_A8_MIN_T.get()
    if (
        a8_min_t is not None
        and q.shape[1] >= a8_min_t
        and gated_delta_nax_chunked_supported(q, k, v)
    ):
        out = gated_delta_nax_chunked(q, k, v, g, beta, state)
        if out is not None:
            return out
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    in_dtype = q.dtype
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    y, state_out = _get_kernel_p()(
        inputs=[
            q,
            k,
            v,
            g.astype(mx.float32),
            beta.astype(mx.float32),
            state.astype(mx.float32),
            T,
        ],
        template=[("InT", in_dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(_PIPE_THREADS * (Dv // _PIPE_DB), Hv, B),
        threadgroup=(_PIPE_THREADS, 1, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[in_dtype, mx.float32],
    )
    return y, state_out


# ---------------------------------------------------------------------------
# M5 NAX 3-stage register-resident-S chunked WY GDN prefill (C=64, Dk=Dv=128)
# ---------------------------------------------------------------------------

_NAX_CHUNK = 64
_NAX_MIN_T = 256
_NAX_DTYPES = (mx.bfloat16, mx.float16)
_nax_kernels = None
_nax_failed = False
_nax_available_cache: Optional[bool] = None

_NAX_GDN_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define GDN_UNROLL _Pragma("clang loop unroll(full)")

inline short2 gdn_nax_fc(ushort lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
    return short2(fn, fm);
}
"""

_NAX_GDN_S1_SRC = r"""
    constexpr int C = 64;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int hv = int(threadgroup_position_in_grid.x);
    const int c = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int hk = hv / (Hv / Hk);
    const int t0 = c * C;
    const int tt = min(C, T - t0);
    const int nC = (T + C - 1) / C;

    threadgroup float As[C][C];
    threadgroup float lcg_s[C];
    threadgroup float bet_s[C];
    threadgroup float bg_s[C];
    threadgroup float sg0_tot[1];

    const size_t krow = size_t(Hk) * Dk;
    const size_t vrow = size_t(Hv) * Dv;
    const device InT* k_base = k + (size_t(b) * T * Hk + hk) * Dk;
    const device InT* v_base = v + (size_t(b) * T * Hv + hv) * Dv;

    if (tid < C) {
        const float gi = (int(tid) < tt) ? g[(size_t(b) * T + t0 + int(tid)) * Hv + hv] : 1.0f;
        const float lg = log(max(gi, 1e-30f));
        const float p = simd_prefix_inclusive_sum(lg);
        lcg_s[tid] = p;
        if (tid == 31) sg0_tot[0] = p;
        bet_s[tid] = (int(tid) < tt) ? beta[(size_t(b) * T + t0 + int(tid)) * Hv + hv] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32 && tid < C) {
        lcg_s[tid] += sg0_tot[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t chunk_off = ((size_t(b) * Hv + hv) * nC + c) * C;
    if (tid < C) {
        const float lv = lcg_s[tid];
        lcg_out[chunk_off + tid] = lv;
        bg_s[tid] = bet_s[tid] * exp(lv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 fc = gdn_nax_fc(lane);
    constexpr auto desc_nt = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_nt, metal::execution_simdgroup> op_nt;
    auto ca = op_nt.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = op_nt.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ta_t = metal::remove_addrspace_t<decltype(ca)>;
    using tb_t = metal::remove_addrspace_t<decltype(cb)>;

    auto a0 = op_nt.template get_destination_cooperative_tensor<ta_t, tb_t, float>();
    auto a1 = op_nt.template get_destination_cooperative_tensor<ta_t, tb_t, float>();
    GDN_UNROLL for (short e = 0; e < 16; ++e) { a0[e] = 0.0f; a1[e] = 0.0f; }

    const int mr0 = int(sg) * 16 + fc.y;
    const int mr1 = mr0 + 8;
    auto load_k4 = [&](int r, int k_off) -> vec<bfloat, 4> {
        if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(k_base + size_t(t0 + r) * krow + k_off)));
        return vec<bfloat, 4>(0);
    };
    for (int kk = 0; kk < Dk; kk += 32) {
        const vec<bfloat, 4> ka00 = load_k4(mr0, kk + fc.x);
        const vec<bfloat, 4> ka10 = load_k4(mr1, kk + fc.x);
        const vec<bfloat, 4> ka01 = load_k4(mr0, kk + 16 + fc.x);
        const vec<bfloat, 4> ka11 = load_k4(mr1, kk + 16 + fc.x);
        GDN_UNROLL for (short j = 0; j < 4; ++j) {
            ca[j] = ka00[j]; ca[4 + j] = ka10[j]; ca[8 + j] = ka01[j]; ca[12 + j] = ka11[j];
        }
        {
            const vec<bfloat, 4> kb00 = load_k4(0 + fc.y, kk + fc.x), kb10 = load_k4(8 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb20 = load_k4(16 + fc.y, kk + fc.x), kb30 = load_k4(24 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb01 = load_k4(0 + fc.y, kk + 16 + fc.x), kb11 = load_k4(8 + fc.y, kk + 16 + fc.x);
            const vec<bfloat, 4> kb21 = load_k4(16 + fc.y, kk + 16 + fc.x), kb31 = load_k4(24 + fc.y, kk + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb[j] = kb00[j]; cb[4 + j] = kb10[j]; cb[8 + j] = kb20[j]; cb[12 + j] = kb30[j];
                cb[16 + j] = kb01[j]; cb[20 + j] = kb11[j]; cb[24 + j] = kb21[j]; cb[28 + j] = kb31[j];
            }
            op_nt.run(ca, cb, a0);
        }
        if (sg >= 2) {
            const vec<bfloat, 4> kb00 = load_k4(32 + fc.y, kk + fc.x), kb10 = load_k4(40 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb20 = load_k4(48 + fc.y, kk + fc.x), kb30 = load_k4(56 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb01 = load_k4(32 + fc.y, kk + 16 + fc.x), kb11 = load_k4(40 + fc.y, kk + 16 + fc.x);
            const vec<bfloat, 4> kb21 = load_k4(48 + fc.y, kk + 16 + fc.x), kb31 = load_k4(56 + fc.y, kk + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb[j] = kb00[j]; cb[4 + j] = kb10[j]; cb[8 + j] = kb20[j]; cb[12 + j] = kb30[j];
                cb[16 + j] = kb01[j]; cb[20 + j] = kb11[j]; cb[24 + j] = kb21[j]; cb[28 + j] = kb31[j];
            }
            op_nt.run(ca, cb, a1);
        }
    }

    auto store_a = [&](int r, int c0, float v0, float v1, float v2, float v3) {
        const float lr = lcg_s[r], br = bet_s[r];
        const bool ok = r < tt;
        float v[4] = {v0, v1, v2, v3};
        GDN_UNROLL for (int j = 0; j < 4; ++j) {
            const int col = c0 + j;
            As[r][col] = (ok && col < r) ? (br * exp(lr - lcg_s[col]) * v[j]) : 0.0f;
        }
    };
    store_a(mr0, 0 + fc.x, a0[0], a0[1], a0[2], a0[3]);
    store_a(mr1, 0 + fc.x, a0[4], a0[5], a0[6], a0[7]);
    store_a(mr0, 16 + fc.x, a0[8], a0[9], a0[10], a0[11]);
    store_a(mr1, 16 + fc.x, a0[12], a0[13], a0[14], a0[15]);
    store_a(mr0, 32 + fc.x, a1[0], a1[1], a1[2], a1[3]);
    store_a(mr1, 32 + fc.x, a1[4], a1[5], a1[6], a1[7]);
    store_a(mr0, 48 + fc.x, a1[8], a1[9], a1[10], a1[11]);
    store_a(mr1, 48 + fc.x, a1[12], a1[13], a1[14], a1[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16) {
        const int b0 = int(sg) * 16, col = int(lane);
        float xcol[16];
        GDN_UNROLL for (int i = 0; i < 16; ++i) xcol[i] = (i == col) ? 1.0f : 0.0f;
        for (int i = col + 1; i < 16; ++i) {
            float acc = 0.0f;
            for (int j = col; j < i; ++j) acc = fma(As[b0 + i][b0 + j], xcol[j], acc);
            xcol[i] = -acc;
        }
        GDN_UNROLL for (int i = 0; i < 16; ++i) As[b0 + i][b0 + col] = xcol[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const int blk = int(sg >> 1), sub = int(sg & 1), p0 = sub * 32 + int(lane), base = blk * 32, t_r0 = blk * 16;
        GDN_UNROLL for (int u = 0; u < 4; ++u) {
            const int idx = p0 * 4 + u, r = idx >> 4, cl = idx & 15;
            float acc = 0.0f;
            for (int k_i = 0; k_i <= r; ++k_i) acc = fma(As[base + 16 + r][base + 16 + k_i], As[base + 16 + k_i][base + cl], acc);
            As[t_r0 + r][32 + cl] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GDN_UNROLL for (int u = 0; u < 4; ++u) {
            const int idx = p0 * 4 + u, r = idx >> 4, cl = idx & 15;
            float acc = 0.0f;
            for (int k_i = cl; k_i < 16; ++k_i) acc = fma(As[t_r0 + r][32 + k_i], As[base + k_i][base + cl], acc);
            As[base + 16 + r][base + cl] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_nn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn_set = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_nn, metal::execution_simdgroup> op_nn;
    mpp::tensor_ops::matmul2d<desc_nn_set, metal::execution_simdgroup> op_nn_set;
    auto xa = op_nn.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto xb = op_nn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using xa_t = metal::remove_addrspace_t<decltype(xa)>;
    using xb_t = metal::remove_addrspace_t<decltype(xb)>;

    auto t_acc = op_nn_set.template get_destination_cooperative_tensor<xa_t, xb_t, float>();
    if (sg >= 2) {
        const int r0 = int(sg - 2) * 16 + fc.y;
        const int r1 = r0 + 8;
        const vec<bfloat, 4> l00 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + r0][32 + fc.x]));
        const vec<bfloat, 4> l10 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + r1][32 + fc.x]));
        const vec<bfloat, 4> l01 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + r0][48 + fc.x]));
        const vec<bfloat, 4> l11 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + r1][48 + fc.x]));
        GDN_UNROLL for (short j = 0; j < 4; ++j) { xa[j] = l00[j]; xa[4 + j] = l10[j]; xa[8 + j] = l01[j]; xa[12 + j] = l11[j]; }
        const vec<bfloat, 4> b00 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 0 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> b10 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 8 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> b01 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 0 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> b11 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 8 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> b20 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 16 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> b30 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 24 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> b21 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 16 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> b31 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[32 + 24 + fc.y][16 + fc.x]));
        GDN_UNROLL for (short j = 0; j < 4; ++j) {
            xb[j] = b00[j]; xb[4 + j] = b10[j]; xb[8 + j] = b01[j]; xb[12 + j] = b11[j];
            xb[16 + j] = b20[j]; xb[20 + j] = b30[j]; xb[24 + j] = b21[j]; xb[28 + j] = b31[j];
        }
        op_nn_set.run(xa, xb, t_acc);
        GDN_UNROLL for (short e = 0; e < 16; ++e) xa[e] = bfloat(-t_acc[e]);
        const vec<bfloat, 4> c00 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[0 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> c10 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[8 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> c01 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[0 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> c11 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[8 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> c20 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[16 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> c30 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[24 + fc.y][0 + fc.x]));
        const vec<bfloat, 4> c21 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[16 + fc.y][16 + fc.x]));
        const vec<bfloat, 4> c31 = vec<bfloat, 4>(*(const threadgroup float4*)(&As[24 + fc.y][16 + fc.x]));
        GDN_UNROLL for (short j = 0; j < 4; ++j) {
            xb[j] = c00[j]; xb[4 + j] = c10[j]; xb[8 + j] = c01[j]; xb[12 + j] = c11[j];
            xb[16 + j] = c20[j]; xb[20 + j] = c30[j]; xb[24 + j] = c21[j]; xb[28 + j] = c31[j];
        }
        op_nn_set.run(xa, xb, t_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2) {
        const int r0 = int(sg - 2) * 16 + fc.y;
        const int r1 = r0 + 8;
        *(threadgroup float4*)(&As[32 + r0][0 + fc.x]) = float4(t_acc[0], t_acc[1], t_acc[2], t_acc[3]);
        *(threadgroup float4*)(&As[32 + r1][0 + fc.x]) = float4(t_acc[4], t_acc[5], t_acc[6], t_acc[7]);
        *(threadgroup float4*)(&As[32 + r0][16 + fc.x]) = float4(t_acc[8], t_acc[9], t_acc[10], t_acc[11]);
        *(threadgroup float4*)(&As[32 + r1][16 + fc.x]) = float4(t_acc[12], t_acc[13], t_acc[14], t_acc[15]);
    }
    GDN_UNROLL for (int u = 0; u < 8; ++u) {
        const int idx = int(tid) * 8 + u;
        As[idx >> 5][32 + (idx & 31)] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* W_o = W_out + chunk_off * Dk;
    device bfloat* U0_o = U0_out + chunk_off * Dv;

    vec<bfloat, 4> x_r0[4], x_r1[4];
    GDN_UNROLL for (int kt = 0; kt < 4; ++kt) {
        x_r0[kt] = vec<bfloat, 4>(*(const threadgroup float4*)(&As[mr0][kt * 16 + fc.x]));
        x_r1[kt] = vec<bfloat, 4>(*(const threadgroup float4*)(&As[mr1][kt * 16 + fc.x]));
    }

    GDN_UNROLL for (int d0 = 0; d0 < Dk; d0 += 32) {
        auto w_acc = op_nn.template get_destination_cooperative_tensor<xa_t, xb_t, float>();
        auto u_acc = op_nn.template get_destination_cooperative_tensor<xa_t, xb_t, float>();
        GDN_UNROLL for (short e = 0; e < 16; ++e) { w_acc[e] = 0.0f; u_acc[e] = 0.0f; }

        GDN_UNROLL for (int kb = 0; kb < 2; ++kb) {
            if (kb * 32 > int(sg) * 16 + 15) continue;
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                xa[j] = x_r0[kb * 2][j]; xa[4 + j] = x_r1[kb * 2][j];
                xa[8 + j] = x_r0[kb * 2 + 1][j]; xa[12 + j] = x_r1[kb * 2 + 1][j];
            }
            const int r0 = kb * 32 + fc.y;
            auto load_bgk = [&](int r, int c_off) -> vec<bfloat, 4> {
                if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(k_base + size_t(t0 + r) * krow + c_off)) * bg_s[r]);
                return vec<bfloat, 4>(0);
            };
            {
                const vec<bfloat, 4> b00 = load_bgk(r0 + 0, d0 + fc.x), b10 = load_bgk(r0 + 8, d0 + fc.x);
                const vec<bfloat, 4> b01 = load_bgk(r0 + 0, d0 + 16 + fc.x), b11 = load_bgk(r0 + 8, d0 + 16 + fc.x);
                const vec<bfloat, 4> b20 = load_bgk(r0 + 16, d0 + fc.x), b30 = load_bgk(r0 + 24, d0 + fc.x);
                const vec<bfloat, 4> b21 = load_bgk(r0 + 16, d0 + 16 + fc.x), b31 = load_bgk(r0 + 24, d0 + 16 + fc.x);
                GDN_UNROLL for (short j = 0; j < 4; ++j) {
                    xb[j] = b00[j]; xb[4 + j] = b10[j]; xb[8 + j] = b01[j]; xb[12 + j] = b11[j];
                    xb[16 + j] = b20[j]; xb[20 + j] = b30[j]; xb[24 + j] = b21[j]; xb[28 + j] = b31[j];
                }
                op_nn.run(xa, xb, w_acc);
            }
            auto load_bv = [&](int r, int c_off) -> vec<bfloat, 4> {
                if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(v_base + size_t(t0 + r) * vrow + c_off)) * bet_s[r]);
                return vec<bfloat, 4>(0);
            };
            {
                const vec<bfloat, 4> b00 = load_bv(r0 + 0, d0 + fc.x), b10 = load_bv(r0 + 8, d0 + fc.x);
                const vec<bfloat, 4> b01 = load_bv(r0 + 0, d0 + 16 + fc.x), b11 = load_bv(r0 + 8, d0 + 16 + fc.x);
                const vec<bfloat, 4> b20 = load_bv(r0 + 16, d0 + fc.x), b30 = load_bv(r0 + 24, d0 + fc.x);
                const vec<bfloat, 4> b21 = load_bv(r0 + 16, d0 + 16 + fc.x), b31 = load_bv(r0 + 24, d0 + 16 + fc.x);
                GDN_UNROLL for (short j = 0; j < 4; ++j) {
                    xb[j] = b00[j]; xb[4 + j] = b10[j]; xb[8 + j] = b01[j]; xb[12 + j] = b11[j];
                    xb[16 + j] = b20[j]; xb[20 + j] = b30[j]; xb[24 + j] = b21[j]; xb[28 + j] = b31[j];
                }
                op_nn.run(xa, xb, u_acc);
            }
        }
        *(device vec<bfloat, 4>*)(W_o + mr0 * Dk + d0 + fc.x) = vec<bfloat, 4>(float4(w_acc[0], w_acc[1], w_acc[2], w_acc[3]));
        *(device vec<bfloat, 4>*)(W_o + mr1 * Dk + d0 + fc.x) = vec<bfloat, 4>(float4(w_acc[4], w_acc[5], w_acc[6], w_acc[7]));
        *(device vec<bfloat, 4>*)(W_o + mr0 * Dk + d0 + 16 + fc.x) = vec<bfloat, 4>(float4(w_acc[8], w_acc[9], w_acc[10], w_acc[11]));
        *(device vec<bfloat, 4>*)(W_o + mr1 * Dk + d0 + 16 + fc.x) = vec<bfloat, 4>(float4(w_acc[12], w_acc[13], w_acc[14], w_acc[15]));

        *(device vec<bfloat, 4>*)(U0_o + mr0 * Dv + d0 + fc.x) = vec<bfloat, 4>(float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
        *(device vec<bfloat, 4>*)(U0_o + mr1 * Dv + d0 + fc.x) = vec<bfloat, 4>(float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
        *(device vec<bfloat, 4>*)(U0_o + mr0 * Dv + d0 + 16 + fc.x) = vec<bfloat, 4>(float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
        *(device vec<bfloat, 4>*)(U0_o + mr1 * Dv + d0 + 16 + fc.x) = vec<bfloat, 4>(float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
    }
"""

_NAX_GDN_S2_SRC = r"""
    constexpr int C = 64;
    constexpr int DB = 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int blk = int(threadgroup_position_in_grid.x);
    const int hv = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int hk = hv / (Hv / Hk);
    const int dv0 = blk * DB;
    const int d0 = int(sg) * 32;
    const int nC = (T + C - 1) / C;

    threadgroup float ws_red[4][16][DB];
    threadgroup bfloat Ut_s[DB][C];
    threadgroup float r_s[C];
    threadgroup float eg_s[C];

    const short2 fc = gdn_nax_fc(lane);
    constexpr auto desc_nt = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_nn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_nt, metal::execution_simdgroup> op_nt;
    mpp::tensor_ops::matmul2d<desc_nn, metal::execution_simdgroup> op_nn;
    auto ca_nt = op_nt.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb_nt = op_nt.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ca_nn = op_nn.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb_nn = op_nn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ta_nt = metal::remove_addrspace_t<decltype(ca_nt)>;
    using tb_nt = metal::remove_addrspace_t<decltype(cb_nt)>;
    using ta_nn = metal::remove_addrspace_t<decltype(ca_nn)>;
    using tb_nn = metal::remove_addrspace_t<decltype(cb_nn)>;

    auto s_top = op_nn.template get_destination_cooperative_tensor<ta_nn, tb_nn, float>();
    auto s_bot = op_nn.template get_destination_cooperative_tensor<ta_nn, tb_nn, float>();
    const device float* S_in = state_in + ((size_t(b) * Hv + hv) * Dv + dv0) * Dk;
    {
        const float4 t00 = *(const device float4*)(S_in + (0 + fc.y) * Dk + d0 + fc.x);
        const float4 t10 = *(const device float4*)(S_in + (8 + fc.y) * Dk + d0 + fc.x);
        const float4 t01 = *(const device float4*)(S_in + (0 + fc.y) * Dk + d0 + 16 + fc.x);
        const float4 t11 = *(const device float4*)(S_in + (8 + fc.y) * Dk + d0 + 16 + fc.x);
        const float4 b00 = *(const device float4*)(S_in + (16 + fc.y) * Dk + d0 + fc.x);
        const float4 b10 = *(const device float4*)(S_in + (24 + fc.y) * Dk + d0 + fc.x);
        const float4 b01 = *(const device float4*)(S_in + (16 + fc.y) * Dk + d0 + 16 + fc.x);
        const float4 b11 = *(const device float4*)(S_in + (24 + fc.y) * Dk + d0 + 16 + fc.x);
        GDN_UNROLL for (short j = 0; j < 4; ++j) {
            s_top[j] = t00[j]; s_top[4 + j] = t10[j]; s_top[8 + j] = t01[j]; s_top[12 + j] = t11[j];
            s_bot[j] = b00[j]; s_bot[4 + j] = b10[j]; s_bot[8 + j] = b01[j]; s_bot[12 + j] = b11[j];
        }
    }

    const size_t krow = size_t(Hk) * Dk;
    const device InT* k_base = k + (size_t(b) * T * Hk + hk) * Dk;
    const device InT* q_base = q + (size_t(b) * T * Hk + hk) * Dk;

    for (int c = 0; c < nC; ++c) {
        const int t0 = c * C;
        const int tt = min(C, T - t0);
        const size_t chunk_off = ((size_t(b) * Hv + hv) * nC + c) * C;
        const device bfloat* W_c = W + chunk_off * Dk;
        const device bfloat* U0_c = U0 + chunk_off * Dv + dv0;
        device bfloat* U_c = U_all + chunk_off * Dv + dv0;
        device bfloat* Y_c = Y_inter + chunk_off * Dv + dv0;

        GDN_UNROLL for (short j = 0; j < 8; ++j) {
            cb_nt[j] = bfloat(s_top[j]);
            cb_nt[8 + j] = bfloat(s_bot[j]);
            cb_nt[16 + j] = bfloat(s_top[8 + j]);
            cb_nt[24 + j] = bfloat(s_bot[8 + j]);
        }

        const float lcg_last = lcg[chunk_off + C - 1];
        if (tid < C) {
            const float lv = lcg[chunk_off + tid];
            r_s[tid] = exp(lcg_last - lv);
            eg_s[tid] = exp(lv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int lr = int(tid) >> 3;
        const int ld = (int(tid) & 7) * 4;

        GDN_UNROLL for (int rb = 0; rb < 4; ++rb) {
            const int mr0 = rb * 16 + fc.y;
            const int mr1 = mr0 + 8;
            {
                const vec<bfloat, 4> w00 = *(const device vec<bfloat, 4>*)(W_c + mr0 * Dk + d0 + fc.x);
                const vec<bfloat, 4> w10 = *(const device vec<bfloat, 4>*)(W_c + mr1 * Dk + d0 + fc.x);
                const vec<bfloat, 4> w01 = *(const device vec<bfloat, 4>*)(W_c + mr0 * Dk + d0 + 16 + fc.x);
                const vec<bfloat, 4> w11 = *(const device vec<bfloat, 4>*)(W_c + mr1 * Dk + d0 + 16 + fc.x);
                GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nt[j] = w00[j]; ca_nt[4 + j] = w10[j]; ca_nt[8 + j] = w01[j]; ca_nt[12 + j] = w11[j]; }
                auto p_ws = op_nt.template get_destination_cooperative_tensor<ta_nt, tb_nt, float>();
                op_nt.run(ca_nt, cb_nt, p_ws);
                *(threadgroup float4*)(&ws_red[sg][0 + fc.y][0 + fc.x]) = float4(p_ws[0], p_ws[1], p_ws[2], p_ws[3]);
                *(threadgroup float4*)(&ws_red[sg][8 + fc.y][0 + fc.x]) = float4(p_ws[4], p_ws[5], p_ws[6], p_ws[7]);
                *(threadgroup float4*)(&ws_red[sg][0 + fc.y][16 + fc.x]) = float4(p_ws[8], p_ws[9], p_ws[10], p_ws[11]);
                *(threadgroup float4*)(&ws_red[sg][8 + fc.y][16 + fc.x]) = float4(p_ws[12], p_ws[13], p_ws[14], p_ws[15]);
            }
            auto p_qs = op_nt.template get_destination_cooperative_tensor<ta_nt, tb_nt, float>();
            {
                auto load_q4 = [&](int r, int c_off) -> vec<bfloat, 4> {
                    if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(q_base + size_t(t0 + r) * krow + c_off)) * eg_s[r]);
                    return vec<bfloat, 4>(0);
                };
                const vec<bfloat, 4> q00 = load_q4(mr0, d0 + fc.x), q10 = load_q4(mr1, d0 + fc.x);
                const vec<bfloat, 4> q01 = load_q4(mr0, d0 + 16 + fc.x), q11 = load_q4(mr1, d0 + 16 + fc.x);
                GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nt[j] = q00[j]; ca_nt[4 + j] = q10[j]; ca_nt[8 + j] = q01[j]; ca_nt[12 + j] = q11[j]; }
                op_nt.run(ca_nt, cb_nt, p_qs);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int r = rb * 16 + lr;
            const float4 ws4 = *(const threadgroup float4*)(&ws_red[0][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[1][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[2][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[3][lr][ld]);
            const float4 u04 = float4(*(const device vec<bfloat, 4>*)(U0_c + r * Dv + ld));
            const float4 u4 = u04 - ws4;
            *(device vec<bfloat, 4>*)(U_c + r * Dv + ld) = vec<bfloat, 4>(u4);
            const float4 ur4 = (r < tt) ? (u4 * r_s[r]) : float4(0.0f);
            GDN_UNROLL for (int j = 0; j < 4; ++j) Ut_s[ld + j][r] = bfloat(ur4[j]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *(threadgroup float4*)(&ws_red[sg][0 + fc.y][0 + fc.x]) = float4(p_qs[0], p_qs[1], p_qs[2], p_qs[3]);
            *(threadgroup float4*)(&ws_red[sg][8 + fc.y][0 + fc.x]) = float4(p_qs[4], p_qs[5], p_qs[6], p_qs[7]);
            *(threadgroup float4*)(&ws_red[sg][0 + fc.y][16 + fc.x]) = float4(p_qs[8], p_qs[9], p_qs[10], p_qs[11]);
            *(threadgroup float4*)(&ws_red[sg][8 + fc.y][16 + fc.x]) = float4(p_qs[12], p_qs[13], p_qs[14], p_qs[15]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float4 qs4 = *(const threadgroup float4*)(&ws_red[0][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[1][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[2][lr][ld])
                             + *(const threadgroup float4*)(&ws_red[3][lr][ld]);
            *(device vec<bfloat, 4>*)(Y_c + r * Dv + ld) = vec<bfloat, 4>(qs4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float gl = exp(lcg_last);
        GDN_UNROLL for (short e = 0; e < 16; ++e) { s_top[e] *= gl; s_bot[e] *= gl; }

        GDN_UNROLL for (int kb = 0; kb < 2; ++kb) {
            const int kr0 = kb * 32 + fc.y;
            auto load_k4 = [&](int r, int c_off) -> vec<bfloat, 4> {
                if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(k_base + size_t(t0 + r) * krow + c_off)));
                return vec<bfloat, 4>(0);
            };
            const vec<bfloat, 4> k00 = load_k4(kr0 + 0, d0 + fc.x), k10 = load_k4(kr0 + 8, d0 + fc.x);
            const vec<bfloat, 4> k01 = load_k4(kr0 + 0, d0 + 16 + fc.x), k11 = load_k4(kr0 + 8, d0 + 16 + fc.x);
            const vec<bfloat, 4> k20 = load_k4(kr0 + 16, d0 + fc.x), k30 = load_k4(kr0 + 24, d0 + fc.x);
            const vec<bfloat, 4> k21 = load_k4(kr0 + 16, d0 + 16 + fc.x), k31 = load_k4(kr0 + 24, d0 + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb_nn[j] = k00[j]; cb_nn[4 + j] = k10[j]; cb_nn[8 + j] = k01[j]; cb_nn[12 + j] = k11[j];
                cb_nn[16 + j] = k20[j]; cb_nn[20 + j] = k30[j]; cb_nn[24 + j] = k21[j]; cb_nn[28 + j] = k31[j];
            }
            {
                const vec<bfloat, 4> a00 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[0 + fc.y][kb * 32 + fc.x]);
                const vec<bfloat, 4> a10 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[8 + fc.y][kb * 32 + fc.x]);
                const vec<bfloat, 4> a01 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[0 + fc.y][kb * 32 + 16 + fc.x]);
                const vec<bfloat, 4> a11 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[8 + fc.y][kb * 32 + 16 + fc.x]);
                GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nn[j] = a00[j]; ca_nn[4 + j] = a10[j]; ca_nn[8 + j] = a01[j]; ca_nn[12 + j] = a11[j]; }
                op_nn.run(ca_nn, cb_nn, s_top);
            }
            {
                const vec<bfloat, 4> a00 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[16 + fc.y][kb * 32 + fc.x]);
                const vec<bfloat, 4> a10 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[24 + fc.y][kb * 32 + fc.x]);
                const vec<bfloat, 4> a01 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[16 + fc.y][kb * 32 + 16 + fc.x]);
                const vec<bfloat, 4> a11 = *(const threadgroup vec<bfloat, 4>*)(&Ut_s[24 + fc.y][kb * 32 + 16 + fc.x]);
                GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nn[j] = a00[j]; ca_nn[4 + j] = a10[j]; ca_nn[8 + j] = a01[j]; ca_nn[12 + j] = a11[j]; }
                op_nn.run(ca_nn, cb_nn, s_bot);
            }
        }
    }

    device float* S_out = state_out + ((size_t(b) * Hv + hv) * Dv + dv0) * Dk;
    *(device float4*)(S_out + (0 + fc.y) * Dk + d0 + fc.x) = float4(s_top[0], s_top[1], s_top[2], s_top[3]);
    *(device float4*)(S_out + (8 + fc.y) * Dk + d0 + fc.x) = float4(s_top[4], s_top[5], s_top[6], s_top[7]);
    *(device float4*)(S_out + (0 + fc.y) * Dk + d0 + 16 + fc.x) = float4(s_top[8], s_top[9], s_top[10], s_top[11]);
    *(device float4*)(S_out + (8 + fc.y) * Dk + d0 + 16 + fc.x) = float4(s_top[12], s_top[13], s_top[14], s_top[15]);
    *(device float4*)(S_out + (16 + fc.y) * Dk + d0 + fc.x) = float4(s_bot[0], s_bot[1], s_bot[2], s_bot[3]);
    *(device float4*)(S_out + (24 + fc.y) * Dk + d0 + fc.x) = float4(s_bot[4], s_bot[5], s_bot[6], s_bot[7]);
    *(device float4*)(S_out + (16 + fc.y) * Dk + d0 + 16 + fc.x) = float4(s_bot[8], s_bot[9], s_bot[10], s_bot[11]);
    *(device float4*)(S_out + (24 + fc.y) * Dk + d0 + 16 + fc.x) = float4(s_bot[12], s_bot[13], s_bot[14], s_bot[15]);
"""

_NAX_GDN_S3_SRC = r"""
    constexpr int C = 64;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int hv = int(threadgroup_position_in_grid.x);
    const int c = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int hk = hv / (Hv / Hk);
    const int t0 = c * C;
    const int tt = min(C, T - t0);
    const int nC = (T + C - 1) / C;

    threadgroup bfloat Ms[C][C];
    threadgroup float lcg_s[C];

    const size_t chunk_off = ((size_t(b) * Hv + hv) * nC + c) * C;
    if (tid < C) lcg_s[tid] = lcg[chunk_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t krow = size_t(Hk) * Dk;
    const size_t vrow = size_t(Hv) * Dv;
    const device InT* k_base = k + (size_t(b) * T * Hk + hk) * Dk;
    const device InT* q_base = q + (size_t(b) * T * Hk + hk) * Dk;
    const device bfloat* U_c = U_all + chunk_off * Dv;
    const device bfloat* Yi_c = Y_inter + chunk_off * Dv;
    device InT* y_base = y + (size_t(b) * T * Hv + hv) * Dv;

    const short2 fc = gdn_nax_fc(lane);
    const int mr0 = int(sg) * 16 + fc.y;
    const int mr1 = mr0 + 8;

    constexpr auto desc_nt = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_nt, metal::execution_simdgroup> op_nt;
    mpp::tensor_ops::matmul2d<desc_nn, metal::execution_simdgroup> op_nn;
    auto ca_nt = op_nt.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb_nt = op_nt.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ca_nn = op_nn.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb_nn = op_nn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using ta_nt = metal::remove_addrspace_t<decltype(ca_nt)>;
    using tb_nt = metal::remove_addrspace_t<decltype(cb_nt)>;
    using ta_nn = metal::remove_addrspace_t<decltype(ca_nn)>;
    using tb_nn = metal::remove_addrspace_t<decltype(cb_nn)>;

    auto m0 = op_nt.template get_destination_cooperative_tensor<ta_nt, tb_nt, float>();
    auto m1 = op_nt.template get_destination_cooperative_tensor<ta_nt, tb_nt, float>();
    GDN_UNROLL for (short e = 0; e < 16; ++e) { m0[e] = 0.0f; m1[e] = 0.0f; }

    auto load_v4 = [&](const device InT* base, int r, int k_off) -> vec<bfloat, 4> {
        if (r < tt) return vec<bfloat, 4>(float4(*(const device vec<InT, 4>*)(base + size_t(t0 + r) * krow + k_off)));
        return vec<bfloat, 4>(0);
    };
    for (int kk = 0; kk < Dk; kk += 32) {
        const vec<bfloat, 4> qa00 = load_v4(q_base, mr0, kk + fc.x), qa10 = load_v4(q_base, mr1, kk + fc.x);
        const vec<bfloat, 4> qa01 = load_v4(q_base, mr0, kk + 16 + fc.x), qa11 = load_v4(q_base, mr1, kk + 16 + fc.x);
        GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nt[j] = qa00[j]; ca_nt[4 + j] = qa10[j]; ca_nt[8 + j] = qa01[j]; ca_nt[12 + j] = qa11[j]; }
        {
            const vec<bfloat, 4> kb00 = load_v4(k_base, 0 + fc.y, kk + fc.x), kb10 = load_v4(k_base, 8 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb20 = load_v4(k_base, 16 + fc.y, kk + fc.x), kb30 = load_v4(k_base, 24 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb01 = load_v4(k_base, 0 + fc.y, kk + 16 + fc.x), kb11 = load_v4(k_base, 8 + fc.y, kk + 16 + fc.x);
            const vec<bfloat, 4> kb21 = load_v4(k_base, 16 + fc.y, kk + 16 + fc.x), kb31 = load_v4(k_base, 24 + fc.y, kk + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb_nt[j] = kb00[j]; cb_nt[4 + j] = kb10[j]; cb_nt[8 + j] = kb20[j]; cb_nt[12 + j] = kb30[j];
                cb_nt[16 + j] = kb01[j]; cb_nt[20 + j] = kb11[j]; cb_nt[24 + j] = kb21[j]; cb_nt[28 + j] = kb31[j];
            }
            op_nt.run(ca_nt, cb_nt, m0);
        }
        if (sg >= 2) {
            const vec<bfloat, 4> kb00 = load_v4(k_base, 32 + fc.y, kk + fc.x), kb10 = load_v4(k_base, 40 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb20 = load_v4(k_base, 48 + fc.y, kk + fc.x), kb30 = load_v4(k_base, 56 + fc.y, kk + fc.x);
            const vec<bfloat, 4> kb01 = load_v4(k_base, 32 + fc.y, kk + 16 + fc.x), kb11 = load_v4(k_base, 40 + fc.y, kk + 16 + fc.x);
            const vec<bfloat, 4> kb21 = load_v4(k_base, 48 + fc.y, kk + 16 + fc.x), kb31 = load_v4(k_base, 56 + fc.y, kk + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb_nt[j] = kb00[j]; cb_nt[4 + j] = kb10[j]; cb_nt[8 + j] = kb20[j]; cb_nt[12 + j] = kb30[j];
                cb_nt[16 + j] = kb01[j]; cb_nt[20 + j] = kb11[j]; cb_nt[24 + j] = kb21[j]; cb_nt[28 + j] = kb31[j];
            }
            op_nt.run(ca_nt, cb_nt, m1);
        }
    }
    auto store_m = [&](int r, int c0, float v0, float v1, float v2, float v3) {
        const float lr = lcg_s[r];
        const bool ok = r < tt;
        float v[4] = {v0, v1, v2, v3};
        vec<bfloat, 4> mv;
        GDN_UNROLL for (int j = 0; j < 4; ++j) {
            const int col = c0 + j;
            mv[j] = (ok && col <= r) ? bfloat(exp(lr - lcg_s[col]) * v[j]) : bfloat(0);
        }
        *(threadgroup vec<bfloat, 4>*)(&Ms[r][c0]) = mv;
    };
    store_m(mr0, 0 + fc.x, m0[0], m0[1], m0[2], m0[3]);
    store_m(mr1, 0 + fc.x, m0[4], m0[5], m0[6], m0[7]);
    store_m(mr0, 16 + fc.x, m0[8], m0[9], m0[10], m0[11]);
    store_m(mr1, 16 + fc.x, m0[12], m0[13], m0[14], m0[15]);
    store_m(mr0, 32 + fc.x, m1[0], m1[1], m1[2], m1[3]);
    store_m(mr1, 32 + fc.x, m1[4], m1[5], m1[6], m1[7]);
    store_m(mr0, 48 + fc.x, m1[8], m1[9], m1[10], m1[11]);
    store_m(mr1, 48 + fc.x, m1[12], m1[13], m1[14], m1[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    GDN_UNROLL for (int d0 = 0; d0 < Dv; d0 += 32) {
        auto y_acc = op_nn.template get_destination_cooperative_tensor<ta_nn, tb_nn, float>();
        const float4 y00 = float4(*(const device vec<bfloat, 4>*)(Yi_c + mr0 * Dv + d0 + fc.x));
        const float4 y10 = float4(*(const device vec<bfloat, 4>*)(Yi_c + mr1 * Dv + d0 + fc.x));
        const float4 y01 = float4(*(const device vec<bfloat, 4>*)(Yi_c + mr0 * Dv + d0 + 16 + fc.x));
        const float4 y11 = float4(*(const device vec<bfloat, 4>*)(Yi_c + mr1 * Dv + d0 + 16 + fc.x));
        GDN_UNROLL for (short j = 0; j < 4; ++j) { y_acc[j] = y00[j]; y_acc[4 + j] = y10[j]; y_acc[8 + j] = y01[j]; y_acc[12 + j] = y11[j]; }

        GDN_UNROLL for (int kb = 0; kb < 2; ++kb) {
            if (kb * 32 > int(sg) * 16 + 15) continue;
            const vec<bfloat, 4> m00 = *(const threadgroup vec<bfloat, 4>*)(&Ms[mr0][kb * 32 + fc.x]);
            const vec<bfloat, 4> m10 = *(const threadgroup vec<bfloat, 4>*)(&Ms[mr1][kb * 32 + fc.x]);
            const vec<bfloat, 4> m01 = *(const threadgroup vec<bfloat, 4>*)(&Ms[mr0][kb * 32 + 16 + fc.x]);
            const vec<bfloat, 4> m11 = *(const threadgroup vec<bfloat, 4>*)(&Ms[mr1][kb * 32 + 16 + fc.x]);
            GDN_UNROLL for (short j = 0; j < 4; ++j) { ca_nn[j] = m00[j]; ca_nn[4 + j] = m10[j]; ca_nn[8 + j] = m01[j]; ca_nn[12 + j] = m11[j]; }

            const int ur = kb * 32 + fc.y;
            const vec<bfloat, 4> u00 = *(const device vec<bfloat, 4>*)(U_c + (ur + 0) * Dv + d0 + fc.x);
            const vec<bfloat, 4> u10 = *(const device vec<bfloat, 4>*)(U_c + (ur + 8) * Dv + d0 + fc.x);
            const vec<bfloat, 4> u01 = *(const device vec<bfloat, 4>*)(U_c + (ur + 0) * Dv + d0 + 16 + fc.x);
            const vec<bfloat, 4> u11 = *(const device vec<bfloat, 4>*)(U_c + (ur + 8) * Dv + d0 + 16 + fc.x);
            const vec<bfloat, 4> u20 = *(const device vec<bfloat, 4>*)(U_c + (ur + 16) * Dv + d0 + fc.x);
            const vec<bfloat, 4> u30 = *(const device vec<bfloat, 4>*)(U_c + (ur + 24) * Dv + d0 + fc.x);
            const vec<bfloat, 4> u21 = *(const device vec<bfloat, 4>*)(U_c + (ur + 16) * Dv + d0 + 16 + fc.x);
            const vec<bfloat, 4> u31 = *(const device vec<bfloat, 4>*)(U_c + (ur + 24) * Dv + d0 + 16 + fc.x);
            GDN_UNROLL for (short j = 0; j < 4; ++j) {
                cb_nn[j] = u00[j]; cb_nn[4 + j] = u10[j]; cb_nn[8 + j] = u01[j]; cb_nn[12 + j] = u11[j];
                cb_nn[16 + j] = u20[j]; cb_nn[20 + j] = u30[j]; cb_nn[24 + j] = u21[j]; cb_nn[28 + j] = u31[j];
            }
            op_nn.run(ca_nn, cb_nn, y_acc);
        }
        if (mr0 < tt) {
            *(device vec<InT, 4>*)(y_base + size_t(t0 + mr0) * vrow + d0 + fc.x) = vec<InT, 4>(float4(y_acc[0], y_acc[1], y_acc[2], y_acc[3]));
            *(device vec<InT, 4>*)(y_base + size_t(t0 + mr0) * vrow + d0 + 16 + fc.x) = vec<InT, 4>(float4(y_acc[8], y_acc[9], y_acc[10], y_acc[11]));
        }
        if (mr1 < tt) {
            *(device vec<InT, 4>*)(y_base + size_t(t0 + mr1) * vrow + d0 + fc.x) = vec<InT, 4>(float4(y_acc[4], y_acc[5], y_acc[6], y_acc[7]));
            *(device vec<InT, 4>*)(y_base + size_t(t0 + mr1) * vrow + d0 + 16 + fc.x) = vec<InT, 4>(float4(y_acc[12], y_acc[13], y_acc[14], y_acc[15]));
        }
    }
"""


def _is_nax_available() -> bool:
    global _nax_available_cache
    if _nax_available_cache is None:
        try:
            from omlx.custom_kernels.nax import is_nax_available

            _nax_available_cache = bool(is_nax_available())
        except Exception:
            _nax_available_cache = False
    return _nax_available_cache


def _get_nax_kernels():
    global _nax_kernels, _nax_failed
    if _nax_kernels is not None or _nax_failed:
        return _nax_kernels
    try:
        k1 = mx.fast.metal_kernel(
            name="omlx_gdn_nax3_s1",
            input_names=["k", "v", "g", "beta", "T"],
            output_names=["W_out", "U0_out", "lcg_out"],
            header=_NAX_GDN_HEADER,
            source=_NAX_GDN_S1_SRC,
        )
        k2 = mx.fast.metal_kernel(
            name="omlx_gdn_nax3_s2",
            input_names=["q", "k", "W", "U0", "lcg", "state_in", "T"],
            output_names=["U_all", "Y_inter", "state_out"],
            header=_NAX_GDN_HEADER,
            source=_NAX_GDN_S2_SRC,
        )
        k3 = mx.fast.metal_kernel(
            name="omlx_gdn_nax3_s3",
            input_names=["q", "k", "U_all", "Y_inter", "lcg", "T"],
            output_names=["y"],
            header=_NAX_GDN_HEADER,
            source=_NAX_GDN_S3_SRC,
        )
        _nax_kernels = (k1, k2, k3)
    except Exception:
        _nax_failed = True
        return None
    return _nax_kernels


def gated_delta_nax_chunked_supported(q: mx.array, k: mx.array, v: mx.array) -> bool:
    """True for M5 NAX chunked WY prefill (C=64, Dk=Dv=128, bf16/fp16, T>=256)."""
    if _nax_failed or not _is_nax_available():
        return False
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    return (
        T >= _NAX_MIN_T
        and Dk == 128
        and Dv == 128
        and Hk > 0
        and Hv % Hk == 0
        and q.dtype in _NAX_DTYPES
        and k.dtype == q.dtype
        and v.dtype == q.dtype
    )


def gated_delta_nax_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
) -> Optional[Tuple[mx.array, mx.array]]:
    """3-stage register-resident-S FLA-NAX chunked WY Gated DeltaNet prefill.

    Returns ``(y, state_out)`` or ``None`` if unavailable/unsupported.
    """
    global _nax_failed
    if not gated_delta_nax_chunked_supported(q, k, v):
        return None
    kernels = _get_nax_kernels()
    if kernels is None:
        return None
    k1, k2, k3 = kernels
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2:]
    in_dtype = q.dtype
    nC = (T + _NAX_CHUNK - 1) // _NAX_CHUNK
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    else:
        state = state.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)
    tmpl = [("InT", in_dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)]
    try:
        W, U0, lcg = k1(
            inputs=[k, v, g_f, beta_f, T],
            template=tmpl,
            grid=(128 * Hv, nC, B),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (B, Hv, nC, _NAX_CHUNK, Dk),
                (B, Hv, nC, _NAX_CHUNK, Dv),
                (B, Hv, nC, _NAX_CHUNK),
            ],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
        )
        U_all, Y_inter, state_out = k2(
            inputs=[q, k, W, U0, lcg, state, T],
            template=tmpl,
            grid=(128 * (Dv // 32), Hv, B),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (B, Hv, nC, _NAX_CHUNK, Dv),
                (B, Hv, nC, _NAX_CHUNK, Dv),
                (B, Hv, Dv, Dk),
            ],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
        )
        (y,) = k3(
            inputs=[q, k, U_all, Y_inter, lcg, T],
            template=tmpl,
            grid=(128 * Hv, nC, B),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, T, Hv, Dv)],
            output_dtypes=[in_dtype],
        )
        return y, state_out
    except Exception:
        _nax_failed = True
        return None
