# SPDX-License-Identifier: Apache-2.0
"""Expert-grouped routed-expert MMA matmul for prefill chunks (FP16 and BF16).

A threadgroup owns one expert's tile of up to 16 pairs and 64 outputs and
accumulates FP32 simdgroup products in K order, as MLX's ``gather_qmm_rhs``
does. Outputs land at the unsorted pair positions, avoiding the sort and unsort
around sorted ``gather_qmm``. Supports 3-bit affine (FP16), 4-bit affine
(group_size=64, FP16/BF16), and NVFP4 (group_size=16, FP16/BF16), with optional
fused ``w13`` interleaved softcapped SwiGLU via ``gather_swiglu``.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available

MAX_PAIRS = 6144
_BM, _BN, _BK = 16, 64, 64


def _extract_q3_lines() -> str:
    out = []
    for j in range(32):
        bit = 3 * j
        if bit + 3 <= 32:
            q = f"((a >> {bit}u) & 7u)"
        elif bit < 32:
            q = f"(((a >> {bit}u) | (b << {32 - bit}u)) & 7u)"
        elif bit + 3 <= 64:
            q = f"((b >> {bit - 32}u) & 7u)"
        elif bit < 64:
            q = f"(((b >> {bit - 32}u) | (d << {64 - bit}u)) & 7u)"
        else:
            q = f"((d >> {bit - 64}u) & 7u)"
        out.append(f"wt[{j}] = dequant<T>({q}, s, bb);")
    return "\n          ".join(out)


def _extract_nvfp4_lines() -> str:
    out = []
    words = ("ra_v", "rb_v", "rc_v", "rd_v")
    for w_idx, wname in enumerate(words):
        sname = "s0" if w_idx < 2 else "s1"
        for j in range(8):
            idx = w_idx * 8 + j
            shift = 4 * j
            q = f"(({wname} >> {shift}u) & 15u)" if shift else f"({wname} & 15u)"
            out.append(
                f"wt[{idx}] = static_cast<T>(fp4_value(uint8_t({q})) * {sname});"
            )
    return "\n          ".join(out)


def _extract_affine4_lines() -> str:
    out = []
    words = ("ra_v", "rb_v", "rc_v", "rd_v")
    for w_idx, wname in enumerate(words):
        for j in range(8):
            idx = w_idx * 8 + j
            shift = 4 * j
            q = f"(({wname} >> {shift}u) & 15u)" if shift else f"({wname} & 15u)"
            out.append(f"wt[{idx}] = static_cast<T>(float({q}) * s + bb);")
    return "\n          ".join(out)


_HEADER = r"""
using namespace metal;

inline short2 frag_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2{fn, fm};
}

template <typename T>
inline T dequant(uint q, T s, T b) {
  return static_cast<T>(q) * s + b;
}

inline float fp4_value(uint8_t bits) {
  half converted = as_type<half>(ushort((bits & 7) << 9));
  converted *= 16384.0;
  return static_cast<float>(bits & 8 ? -converted : converted);
}

inline float fp8_value(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  return static_cast<float>(converted * 256.0);
}
"""

_COMMON_PROLOGUE = r"""
    constexpr int WN = 4, LD = BK + 8;
    constexpr int TN = BN / WN, FM = BM / 8, FN = TN / 8;
    constexpr int NTH = 32 * WN;
    constexpr int CPR = BK / 32;
    constexpr int NT = (BN * CPR + NTH - 1) / NTH;
    constexpr int XV = (BM * BK / 8 + NTH - 1) / NTH;
    threadgroup T Xs[BM * LD];
    threadgroup T Ws[BN * LD];
    threadgroup uint rows_x[BM];
    threadgroup uint rows_p[BM];

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = sg * 32 + lane;
    const int z = int(threadgroup_position_in_grid.z);
    if (z >= int(item_start[NE])) {
      return;
    }
    int lo = 0, hi = NE;
    while (hi - lo > 1) {
      const int mid = (lo + hi) / 2;
      if (int(item_start[mid]) <= z) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int e = lo;
    const int first = int(seg_start[e]) + (z - int(item_start[e])) * BM;
    const int count = min(BM, int(seg_start[e + 1]) - first);
    const int n0 = int(threadgroup_position_in_grid.y) * BN;
    if (tid < BM) {
      const uint p = order[first + min(int(tid), count - 1)];
      rows_p[tid] = p;
      rows_x[tid] = p / XDIV;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 fc = frag_coord(lane);
    const int sn = int(sg);
    simdgroup_float8x8 acc[FM][FN];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < FM; i++) {
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < FN; j++) {
        acc[i][j] = simdgroup_float8x8(0);
      }
    }
    const size_t wbase = size_t(e) * N_SIZE + n0;
    vec<T, 4> xr[XV][2];
"""

_COMMON_MMA_INNER = r"""
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 + BK < K_SIZE) {
        fetch(k0 + BK);
      }
      _Pragma("clang loop unroll(full)")
      for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 A[FM], B[FN];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < FM; i++) {
          const threadgroup T* p = Xs + (i * 8 + fc.y) * LD + kk + fc.x;
          A[i].thread_elements()[0] = float(p[0]);
          A[i].thread_elements()[1] = float(p[1]);
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < FN; j++) {
          const threadgroup T* p = Ws + (sn * TN + j * 8 + fc.x) * LD + kk + fc.y;
          B[j].thread_elements()[0] = float(p[0]);
          B[j].thread_elements()[1] = float(p[LD]);
        }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < FM; i++) {
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < FN; j++) {
            simdgroup_multiply_accumulate(acc[i][j], A[i], B[j], acc[i][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_EPILOGUE_NO_GSCALE = r"""
#if FUSE_SWIGLU
    const float gcap = caps[0];
    const float ucap = caps[1];
    const int half_n = N_SIZE / 2;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < FM; i++) {
      const int r = i * 8 + fc.y;
      if (r < count) {
        device T* yr = y + size_t(rows_p[r]) * half_n + (n0 + sn * TN + fc.x) / 2;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < FN; j++) {
          float g = acc[i][j].thread_elements()[0];
          float u = acc[i][j].thread_elements()[1];
          float sg = metal::tanh(g / gcap) * gcap * (1.0f / (1.0f + metal::exp(-g)));
          float su = metal::tanh(u / ucap) * ucap;
          yr[j * 4] = static_cast<T>(sg * su);
        }
      }
    }
#else
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < FM; i++) {
      const int r = i * 8 + fc.y;
      if (r < count) {
        device T* yr = y + size_t(rows_p[r]) * N_SIZE + n0 + sn * TN + fc.x;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < FN; j++) {
          yr[j * 8] = static_cast<T>(acc[i][j].thread_elements()[0]);
          yr[j * 8 + 1] = static_cast<T>(acc[i][j].thread_elements()[1]);
        }
      }
    }
#endif
"""

_EPILOGUE_NVFP4 = r"""
#if APPLY_GSCALE
    const float tensor_scale = gscale[e] / (448.0f * 6.0f);
#else
    const float tensor_scale = 1.0f;
#endif
#if FUSE_SWIGLU
    const float gcap = caps[0];
    const float ucap = caps[1];
    const int half_n = N_SIZE / 2;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < FM; i++) {
      const int r = i * 8 + fc.y;
      if (r < count) {
        device T* yr = y + size_t(rows_p[r]) * half_n + (n0 + sn * TN + fc.x) / 2;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < FN; j++) {
          float g = acc[i][j].thread_elements()[0] * tensor_scale;
          float u = acc[i][j].thread_elements()[1] * tensor_scale;
          float sg = metal::tanh(g / gcap) * gcap * (1.0f / (1.0f + metal::exp(-g)));
          float su = metal::tanh(u / ucap) * ucap;
          yr[j * 4] = static_cast<T>(sg * su);
        }
      }
    }
#else
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < FM; i++) {
      const int r = i * 8 + fc.y;
      if (r < count) {
        device T* yr = y + size_t(rows_p[r]) * N_SIZE + n0 + sn * TN + fc.x;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < FN; j++) {
          yr[j * 8] = static_cast<T>(acc[i][j].thread_elements()[0] * tensor_scale);
          yr[j * 8 + 1] = static_cast<T>(acc[i][j].thread_elements()[1] * tensor_scale);
        }
      }
    }
#endif
"""

_SOURCE_Q3 = (
    _COMMON_PROLOGUE
    + r"""
    constexpr int WPR = K_SIZE * 3 / 32;
    constexpr int GPR = K_SIZE / 64;
    uint ra[NT], rb[NT], rd[NT];
    T rs[NT], rbias[NT];
    auto fetch = [&](int k0) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          const device vec<T, 4>* src =
              (const device vec<T, 4>*)(x + size_t(rows_x[r]) * K_SIZE + k0 + c);
          xr[u][0] = src[0];
          xr[u][1] = src[1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const size_t wrow = wbase + row;
          const device uint* p = w + wrow * WPR + (k0 / 32 + ch) * 3;
          ra[u] = p[0];
          rb[u] = p[1];
          rd[u] = p[2];
          const int g = (k0 + ch * 32) / 64;
          rs[u] = scales[wrow * GPR + g];
          rbias[u] = biases[wrow * GPR + g];
        }
      }
    };
    fetch(0);
    for (int k0 = 0; k0 < K_SIZE; k0 += BK) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Xs + r * LD + c);
          dst[0] = xr[u][0];
          dst[1] = xr[u][1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const uint a = ra[u], b = rb[u], d = rd[u];
          const T s = rs[u], bb = rbias[u];
          T wt[32];
          __EXTRACT__
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Ws + row * LD + ch * 32);
          _Pragma("clang loop unroll(full)")
          for (int q = 0; q < 8; q++) {
            dst[q] = vec<T, 4>(wt[4 * q], wt[4 * q + 1], wt[4 * q + 2], wt[4 * q + 3]);
          }
        }
      }
"""
    + _COMMON_MMA_INNER
    + "\n    }\n"
    + _EPILOGUE_NO_GSCALE
).replace("__EXTRACT__", _extract_q3_lines())

_SOURCE_NVFP4 = (
    _COMMON_PROLOGUE
    + r"""
    constexpr int WPR = K_SIZE / 8;
    constexpr int GPR = K_SIZE / 16;
    uint ra[NT], rb[NT], rc[NT], rd[NT];
    uint8_t rs0[NT], rs1[NT];
    auto fetch = [&](int k0) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          const device vec<T, 4>* src =
              (const device vec<T, 4>*)(x + size_t(rows_x[r]) * K_SIZE + k0 + c);
          xr[u][0] = src[0];
          xr[u][1] = src[1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const size_t wrow = wbase + row;
          const device uint* p = w + wrow * WPR + (k0 / 32 + ch) * 4;
          ra[u] = p[0];
          rb[u] = p[1];
          rc[u] = p[2];
          rd[u] = p[3];
          const int g = (k0 + ch * 32) / 16;
          rs0[u] = scales[wrow * GPR + g];
          rs1[u] = scales[wrow * GPR + g + 1];
        }
      }
    };
    fetch(0);
    for (int k0 = 0; k0 < K_SIZE; k0 += BK) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Xs + r * LD + c);
          dst[0] = xr[u][0];
          dst[1] = xr[u][1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const uint ra_v = ra[u], rb_v = rb[u], rc_v = rc[u], rd_v = rd[u];
          const float s0 = fp8_value(rs0[u]);
          const float s1 = fp8_value(rs1[u]);
          T wt[32];
          __EXTRACT__
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Ws + row * LD + ch * 32);
          _Pragma("clang loop unroll(full)")
          for (int q = 0; q < 8; q++) {
            dst[q] = vec<T, 4>(wt[4 * q], wt[4 * q + 1], wt[4 * q + 2], wt[4 * q + 3]);
          }
        }
      }
"""
    + _COMMON_MMA_INNER
    + "\n    }\n"
    + _EPILOGUE_NVFP4
).replace("__EXTRACT__", _extract_nvfp4_lines())

_SOURCE_AFFINE4 = (
    _COMMON_PROLOGUE
    + r"""
    constexpr int WPR = K_SIZE / 8;
    constexpr int GPR = K_SIZE / 64;
    uint ra[NT], rb[NT], rc[NT], rd[NT];
    S rs[NT], rbias[NT];
    auto fetch = [&](int k0) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          const device vec<T, 4>* src =
              (const device vec<T, 4>*)(x + size_t(rows_x[r]) * K_SIZE + k0 + c);
          xr[u][0] = src[0];
          xr[u][1] = src[1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const size_t wrow = wbase + row;
          const device uint* p = w + wrow * WPR + (k0 / 32 + ch) * 4;
          ra[u] = p[0];
          rb[u] = p[1];
          rc[u] = p[2];
          rd[u] = p[3];
          const int g = (k0 + ch * 32) / 64;
          rs[u] = scales[wrow * GPR + g];
          rbias[u] = biases[wrow * GPR + g];
        }
      }
    };
    fetch(0);
    for (int k0 = 0; k0 < K_SIZE; k0 += BK) {
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < XV; u++) {
        const int v = int(tid) + u * NTH;
        if (v < BM * BK / 8) {
          const int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Xs + r * LD + c);
          dst[0] = xr[u][0];
          dst[1] = xr[u][1];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int u = 0; u < NT; u++) {
        const int t = int(tid) + u * NTH;
        if (t < BN * CPR) {
          const int row = t / CPR, ch = t % CPR;
          const uint ra_v = ra[u], rb_v = rb[u], rc_v = rc[u], rd_v = rd[u];
          const float s = float(rs[u]), bb = float(rbias[u]);
          T wt[32];
          __EXTRACT__
          threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(Ws + row * LD + ch * 32);
          _Pragma("clang loop unroll(full)")
          for (int q = 0; q < 8; q++) {
            dst[q] = vec<T, 4>(wt[4 * q], wt[4 * q + 1], wt[4 * q + 2], wt[4 * q + 3]);
          }
        }
      }
"""
    + _COMMON_MMA_INNER
    + "\n    }\n"
    + _EPILOGUE_NO_GSCALE
).replace("__EXTRACT__", _extract_affine4_lines())


@cache
def _kernel_q3(fuse_swiglu: bool = False):
    header = _HEADER + f"\n#define FUSE_SWIGLU {int(fuse_swiglu)}\n"
    inputs = ["x", "w", "scales", "biases", "order", "seg_start", "item_start"]
    if fuse_swiglu:
        inputs.append("caps")
    return mx.fast.metal_kernel(
        name=f"omlx_inkling2_expert_mma_q3_{int(fuse_swiglu)}",
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_SOURCE_Q3,
    )


@cache
def _kernel_nvfp4(apply_gscale: bool = True, fuse_swiglu: bool = False):
    header = (
        _HEADER
        + f"\n#define APPLY_GSCALE {int(apply_gscale)}\n"
        + f"#define FUSE_SWIGLU {int(fuse_swiglu)}\n"
    )
    inputs = ["x", "w", "scales", "gscale", "order", "seg_start", "item_start"]
    if fuse_swiglu:
        inputs.append("caps")
    return mx.fast.metal_kernel(
        name=f"omlx_inkling2_expert_mma_nvfp4_{int(apply_gscale)}{int(fuse_swiglu)}",
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_SOURCE_NVFP4,
    )


@cache
def _kernel_affine4(fuse_swiglu: bool = False):
    header = _HEADER + f"\n#define FUSE_SWIGLU {int(fuse_swiglu)}\n"
    inputs = ["x", "w", "scales", "biases", "order", "seg_start", "item_start"]
    if fuse_swiglu:
        inputs.append("caps")
    return mx.fast.metal_kernel(
        name=f"omlx_inkling2_expert_mma_affine4_{int(fuse_swiglu)}",
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=_SOURCE_AFFINE4,
    )


def supported(proj, dtype) -> bool:
    """True when ``proj`` is a 3-bit affine (fp16), 4-bit affine (g64, fp16/bf16),
    or NVFP4 (g16, fp16/bf16) expert stack supported by this MMA kernel."""
    if (
        dtype not in (mx.float16, mx.bfloat16)
        or mx.default_device() != mx.gpu
        or is_nax_available()
    ):
        return False
    n = proj.weight.shape[-2]
    if n % _BN != 0:
        return False
    if proj.mode == "nvfp4" and proj.bits == 4 and proj.group_size == 16:
        k = proj.weight.shape[-1] * 8
        return k % _BK == 0 and proj.get("global_scale") is not None
    if proj.mode == "affine" and proj.group_size == 64:
        biases = proj.get("biases")
        if biases is None:
            return False
        if proj.bits == 3:
            return (
                dtype == mx.float16
                and proj.scales.dtype == dtype
                and biases.dtype == dtype
            )
        if proj.bits == 4:
            k = proj.weight.shape[-1] * 8
            return k % _BK == 0 and proj.scales.dtype == biases.dtype
    return False


def plan(rhs: mx.array, experts: int):
    """Pairs grouped by expert, on the GPU: (order, seg_start, item_start)."""
    order = mx.argsort(rhs)
    counts = mx.zeros((experts,), mx.int32).at[rhs.astype(mx.int32)].add(1)
    zero = mx.zeros((1,), mx.int32)
    seg = mx.concatenate([zero, mx.cumsum(counts)])
    item = mx.concatenate([zero, mx.cumsum((counts + _BM - 1) // _BM)])
    return order, seg.astype(mx.uint32), item.astype(mx.uint32)


def _launch(
    proj,
    x: mx.array,
    pairs_per_row: int,
    routing,
    *,
    apply_gscale: bool = True,
    fuse_swiglu: bool = False,
    caps: mx.array | None = None,
) -> mx.array:
    order, seg, item = routing
    experts = int(proj.weight.shape[0])
    n = int(proj.weight.shape[-2])
    out_n = n // 2 if fuse_swiglu else n
    pairs = int(order.shape[0])
    grid = (32 * 4, n // _BN, (pairs + _BM - 1) // _BM + experts)
    tg = (32 * 4, 1, 1)

    if proj.mode == "nvfp4":
        inputs = [x, proj.weight, proj.scales, proj.global_scale, order, seg, item]
        if fuse_swiglu:
            inputs.append(caps)
        return _kernel_nvfp4(apply_gscale, fuse_swiglu)(
            inputs=inputs,
            template=[
                ("T", x.dtype),
                ("K_SIZE", int(x.shape[-1])),
                ("N_SIZE", n),
                ("BM", _BM),
                ("BN", _BN),
                ("BK", _BK),
                ("XDIV", int(pairs_per_row)),
                ("NE", experts),
            ],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(pairs, out_n)],
            output_dtypes=[x.dtype],
        )[0]

    inputs = [x, proj.weight, proj.scales, proj.biases, order, seg, item]
    if fuse_swiglu:
        inputs.append(caps)
    if proj.bits == 4:
        return _kernel_affine4(fuse_swiglu)(
            inputs=inputs,
            template=[
                ("T", x.dtype),
                ("S", proj.scales.dtype),
                ("K_SIZE", int(x.shape[-1])),
                ("N_SIZE", n),
                ("BM", _BM),
                ("BN", _BN),
                ("BK", _BK),
                ("XDIV", int(pairs_per_row)),
                ("NE", experts),
            ],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(pairs, out_n)],
            output_dtypes=[x.dtype],
        )[0]

    return _kernel_q3(fuse_swiglu)(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("K_SIZE", int(x.shape[-1])),
            ("N_SIZE", n),
            ("BM", _BM),
            ("BN", _BN),
            ("BK", _BK),
            ("XDIV", int(pairs_per_row)),
            ("NE", experts),
        ],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(pairs, out_n)],
        output_dtypes=[x.dtype],
    )[0]


def gather(
    proj,
    x: mx.array,
    pairs_per_row: int,
    routing,
    *,
    apply_gscale: bool = True,
) -> mx.array:
    """``gather_qmm`` over P (row, expert) pairs grouped by ``plan``."""
    return _launch(
        proj,
        x,
        pairs_per_row,
        routing,
        apply_gscale=apply_gscale,
        fuse_swiglu=False,
    )


def gather_swiglu(
    proj,
    x: mx.array,
    pairs_per_row: int,
    routing,
    caps: mx.array,
) -> mx.array:
    """Fused ``w13`` MMA projection + interleaved softcapped SwiGLU returning ``[P, N/2]``."""
    return _launch(
        proj, x, pairs_per_row, routing, apply_gscale=True, fuse_swiglu=True, caps=caps
    )
