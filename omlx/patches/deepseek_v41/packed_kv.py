# SPDX-License-Identifier: MIT
"""Fused reference-format FP8/FP4 KV packing; preserve rounding boundaries."""

from functools import cache
import mlx.core as mx

_ROUND8 = r"""
 auto power2 = [](int e) { return as_type<float>(uint(e + 127) << 23); };
 auto round8 = [&](float a) {
   float b = min(abs(a), 448.0f);
   // E4M3 binade from the exponent bits (exact), subnormal grid 2^-9 below 2^-6.
   int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
   float step = power2(e);
   return sign(a) * min(rint(b / step) * step, 448.0f);
 };
 auto code8 = [](float q) {
   uint b = as_type<uint>(q);
   uchar s = uchar((b >> 31) << 7);
   uint e = (b >> 23) & 255u;
   if (e <= 120u) return uchar(s | uchar(int(rint(abs(q) * 512.0f))));
   return uchar(s | uchar(((e - 120u) << 3) | ((b >> 20) & 7u)));
 };
"""

_SCALE = r"""
 constexpr float limit = BITS == 8 ? 448.0f : 6.0f;
 amax = max(amax, as_type<float>(uint(MIN_BITS)));
 float scale;
 uchar sb;
 if (E4S) {
   // kernel.py fp4_quant_kernel: s = Cast(FP8, amax / fp4_max) -- a division, not * (1/6).
   scale = round8(amax / limit);
   sb = code8(scale);
 } else {
   // kernel.py fast_round_scale: 2^ceil(log2(amax * fp32(1/limit))) from the product's bits.
   const uint pb = as_type<uint>(amax * (1.0f / limit));
   int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
   scale = power2(e);
   sb = uchar(e + 127);
 }
"""

_CODE4 = r"""
   float a = abs(scaled);
   uchar code = uchar(a > 0.25f) + uchar(a >= 0.75f) + uchar(a > 1.25f)
              + uchar(a >= 1.75f) + uchar(a > 2.5f) + uchar(a >= 3.5f)
              + uchar(a > 5.0f);
   code |= uchar(scaled < 0.0f) << 3;
"""

_SOURCE = (
    r"""
 const uint d = thread_position_in_grid.x;
 const uint row = thread_position_in_grid.y;
 if (d >= D) return;
 const uint lane = thread_index_in_simdgroup;
 const float v = float(x[row * D + d]);
"""
    + _ROUND8
    + r"""
 float amax = abs(v);
 for (uint offset = G / 2; offset > 0; offset >>= 1)
   amax = max(amax, simd_shuffle_xor(amax, offset));
"""
    + _SCALE
    + r"""
 float scaled = clamp(v / scale, -limit, limit);
 constexpr uint BYTES = D * BITS / 8;
 constexpr uint WIDTH = BYTES + D / G;
 if (BITS == 8) {
   y[row * WIDTH + d] = code8(round8(scaled));
 } else {
"""
    + _CODE4
    + r"""
   uint other = simd_shuffle_xor(uint(code), 1);
   if ((d & 1u) == 0u) y[row * WIDTH + d / 2] = code | uchar(other << 4);
 }
 if (lane % G == 0) y[row * WIDTH + BYTES + d / G] = sb;
"""
)

_POOL_HEADER = r"""
template <int R, typename T>
inline float v41_pooled(const device T* kv, const device T* gate, uint stride) {
  #pragma clang fp contract(off)
  float top = gate[0], e[R], total = 0.0f, y = 0.0f;
  for (int r = 1; r < R; ++r) top = max(top, gate[r * stride]);
  for (int r = 0; r < R; ++r) {
    e[r] = exp(gate[r * stride] - top);
    total += e[r];
  }
  for (int r = 0; r < R; ++r) y += kv[r * stride] * (e[r] / total);
  return float(bfloat16_t(y));
}
"""

_ROWS_SOURCE = (
    r"""
 const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
 float v[D / 32], sum = 0.0f;
 for (uint j = 0; j < D / 32; ++j) {
   const size_t at = size_t(row) * R * D + 4 * lane + 32 * (j & ~3u) + (j & 3u);
   v[j] = R > 1 ? v41_pooled<R>(kv + at, gate + at, D) : float(kv[at]);
   sum += v[j] * v[j];
 }
 const float unit = rsqrt(simd_sum(sum) / float(D) + eps[0]);
 for (uint j = 0; j < D / 32; j += 2) {
   const uint d = 4 * lane + 32 * (j & ~3u) + (j & 3u);
   for (uint i = 0; i < 2; ++i) {
     v[j + i] = float(bfloat16_t(v[j + i] * unit * float(weight[d + i])));
     normed[row * D + d + i] = bfloat16_t(v[j + i]);
   }
   if (d >= D - RD) {
     const uint p = row * (RD / 2) + (d - (D - RD)) / 2;
     const float cs = cosv[p], sn = sinv[p], a = v[j], b = v[j + 1];
     v[j] = float(bfloat16_t(a * cs - b * sn));
     v[j + 1] = float(bfloat16_t(a * sn + b * cs));
   }
 }
"""
    + _ROUND8
    + r"""
 for (uint j = 0; j < D / 32; j += 4) {
   float amax = max(max(abs(v[j]), abs(v[j + 1])), max(abs(v[j + 2]), abs(v[j + 3])));
   for (uint offset = G / 8; offset > 0; offset >>= 1)
     amax = max(amax, simd_shuffle_xor(amax, offset));
"""
    + _SCALE
    + r"""
   const uint d = 4 * lane + 32 * j;
   device uchar* out = packed + row * (D / 2 + D / G) + d / 2;
   uchar codes[4];
   for (uint i = 0; i < 4; ++i) {
     const float scaled = clamp(v[j + i] / scale, -limit, limit);
"""
    + _CODE4
    + r"""
     codes[i] = code;
   }
   out[0] = codes[0] | uchar(codes[1] << 4);
   out[1] = codes[2] | uchar(codes[3] << 4);
   if (d % G == 0) packed[row * (D / 2 + D / G) + D / 2 + d / G] = sb;
 }
"""
)

@mx.compile
def _reference_minimum(x, bits, e4m3_scale):
    # DeepSeek-V4.1-Flash kernel.py: act_quant max(amax, 1e-4); fp4_act_quant
    # 6*2^-9 (E4M3 scales) or 6*2^-126 (E8M0 scales).
    if bits == 8:
        return mx.maximum(x, 1e-4)
    return mx.maximum(x, 6.0 * (2.0**-9 if e4m3_scale else 2.0**-126))


@cache
def _minimum_bits(bits, e4m3_scale):
    # MLX compiled scalar literals can round differently from Metal constants.
    # Capture the reference value once, retaining even zero-group scale bytes.
    return int(
        _reference_minimum(mx.zeros((1,), mx.float32), bits, e4m3_scale)
        .view(mx.uint32)
        .item()
    )


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_pack_kv_exact", input_names=["x"], output_names=["y"], source=_SOURCE
    )


def fused_pack_activation(x, bits=8, group_size=32, e4m3_scale=False):
    dim = x.shape[-1]
    rows = x.size // dim
    width = dim * bits // 8 + dim // group_size
    return _kernel()(
        inputs=[x],
        template=[
            ("D", dim),
            ("BITS", bits),
            ("G", group_size),
            ("E4S", e4m3_scale),
            ("MIN_BITS", _minimum_bits(bits, e4m3_scale)),
        ],
        grid=(dim, rows, 1),
        threadgroup=(min(256, dim), 1, 1),
        output_shapes=[(*x.shape[:-1], width)],
        output_dtypes=[mx.uint8],
    )[0]


@cache
def _rows_kernel():
    return mx.fast.metal_kernel(
        name="v41_normed_kv_rows",
        input_names=["kv", "gate", "weight", "eps", "cosv", "sinv"],
        output_names=["normed", "packed"],
        header=_POOL_HEADER,
        source=_ROWS_SOURCE,
    )


def normed_kv_rows(kv, gate, ratio, norm, cos, sin, group_size, e4m3_scale):
    """``norm`` of the rows [1, P, D] that softmax weights ``gate`` pool from every ``ratio``
    rows of ``kv`` (None: of ``kv`` itself) as bf16, and those rows with RoPE as FP4."""
    dim = kv.shape[-1]
    rows = kv.shape[1] // ratio
    return _rows_kernel()(
        inputs=[
            kv,
            kv if gate is None else gate,
            norm.weight,
            mx.array([norm.eps], mx.float32),
            cos,
            sin,
        ],
        template=[
            ("D", dim),
            ("R", ratio),
            ("RD", 2 * cos.shape[-1]),
            ("BITS", 4),
            ("G", group_size),
            ("E4S", e4m3_scale),
            ("MIN_BITS", _minimum_bits(4, e4m3_scale)),
        ],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, dim), (1, rows, dim // 2 + dim // group_size)],
        output_dtypes=[mx.bfloat16, mx.uint8],
    )
