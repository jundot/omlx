# SPDX-License-Identifier: MIT
"""Vocabulary projection with BF16 storage and FP32 accumulation/output."""

from functools import cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import decode_nax

# Each output row: KL lanes stride the K dimension four elements at a time and reduce with
# simd_shuffle_down. All NQ query rows share each weight load (the weight matrix is read once
# per call); every query keeps that same per-row accumulation order, so a row's logits do
# not depend on how many rows are projected with it.
_SOURCE = r"""
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(w[offset], w[offset + 1],
                                w[offset + 2], w[offset + 3]);
        for (int q = 0; q < NQ; ++q) {
            const float4 b = float4(x[q * K + k], x[q * K + k + 1], x[q * K + k + 2], x[q * K + k + 3]);
            sum[q] += dot(a, b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
    }
    if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
"""
MAX_ROWS = decode_nax.MAX_ROWS


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="v41_bf16_head_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE,
    )


def project_logits(x, weight):
    """Keep the full logits contract for prefill and multi-token verification."""
    y = decode_nax.head_bf16_nax(x, weight)
    if y is not None:
        return y
    rows, width = weight.shape
    if (
        weight.dtype != mx.bfloat16
        or x.shape[-1] != width
        or not 1 <= x.size // width <= MAX_ROWS
        or width % 4
        or width < 256
        or mx.default_device() == mx.cpu
    ):
        return x.astype(mx.float32) @ weight.astype(mx.float32).T
    lanes = 16
    return _kernel()(
        inputs=[x.astype(mx.float32), weight],
        template=[("N", rows), ("K", width), ("KL", lanes), ("NQ", x.size // width)],
        grid=(((rows * lanes + 63) // 64) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*x.shape[:-1], rows)],
        output_dtypes=[mx.float32],
    )[0]


_PACKED_HEADER = decode_nax._HEADER + r"""
inline vec<bfloat16_t, 4> packed_bf16x4(uint high, ushort4 low, uint base) {
    const ushort4 h = ushort4(as_type<uchar4>(high));
    return as_type<vec<bfloat16_t, 4>>(ushort4(((h & 0x80) << 8) | ((((h & 0x7F) << 4) | low) + ushort(base << 7))));
}
"""
_PACKED_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int NB = x_shape[0];
    const int sg = int(simdgroup_index_in_threadgroup), tile = int(threadgroup_position_in_grid.x), n0 = tile * 32;
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    const device uint* hrow[2][2];
    const device uint* lrow[2][2];
    const device bfloat16_t* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 16 * q4;
        for (int f = 0; f < 2; ++f) {
            const ulong row = ulong(n0 + 16 * f + fm + 8 * i);
            hrow[f][i] = high + row * (K / 4) + 4 * q4;
            lrow[f][i] = low + row * (K / 8) + 2 * q4;
        }
    }
    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);
    uint4 hn[2][2];
    uint2 ln[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f)
        for (int i = 0; i < 2; ++i) {
            hn[f][i] = *(const device uint4*)(hrow[f][i] + 16 * sg);
            if (!DRAFT) ln[f][i] = *(const device uint2*)(lrow[f][i] + 8 * sg);
        }
    for (int g = sg; g < K / 64; g += S) {
        uint4 hv[2][2];
        uint2 lv[2][2];
        const int next = g + S < K / 64 ? g + S : g;
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i) {
                hv[f][i] = hn[f][i];
                hn[f][i] = *(const device uint4*)(hrow[f][i] + 16 * next);
                if (!DRAFT) { lv[f][i] = ln[f][i]; ln[f][i] = *(const device uint2*)(lrow[f][i] + 8 * next); }
            }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<bfloat16_t> A, B[2];
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 64 * g + 4 * j);
                for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                for (int f = 0; f < 2; ++f) {
                    const ushort4 rest = DRAFT ? ushort4(8) : (ushort4(ushort(lv[f][i][j / 2] >> (16 * (j % 2)))) >> ushort4(0, 4, 8, 12)) & 15;
                    const vec<bfloat16_t, 4> wv = packed_bf16x4(hv[f][i][j], rest, BASE);
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wv[c];
                }
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }
    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg > 0) return;
    const float filler = float(packed_bf16x4(0, ushort4(0), BASE)[0]);
    for (uint e = rare_at[tile]; !DRAFT && e < rare_at[tile + 1]; ++e) {
        const int row = int(rare[2 * e] >> 16), col = int(rare[2 * e] & 0xFFFF), c = row % 16 - fn;
        if (c < 0 || c > 3) continue;
        const float value = float(as_type<bfloat16_t>(ushort(rare[2 * e + 1])));
        for (int i = 0; i < 2; ++i) {
            const float xv = float(x[ulong(min(fm + 8 * i, NB - 1)) * K + col]);
            acc[row / 16][4 * i + c] = fma(xv, value, fma(-xv, filler, acc[row / 16][4 * i + c]));
        }
    }
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i)
        if (fm + 8 * i < NB)
            for (int f = 0; f < 2; ++f)
                for (int c = 0; c < 4; ++c) y[ulong(fm + 8 * i) * N + n0 + 16 * f + fn + c] = acc[f][4 * i + c];
"""


@cache
def _packed_kernel():
    return mx.fast.metal_kernel(
        name="v41_packed_head",
        input_names=["x", "high", "low", "rare", "rare_at"],
        output_names=["y"],
        source=_PACKED_SOURCE,
        header=_PACKED_HEADER,
    )


class PackedHead(nn.Module):
    """A bf16 vocabulary head held in 12 bits a value, without loss.

    A value keeps its sign, its mantissa and four exponent bits above ``base``: ``high``
    holds the upper 8 bits of the 12, ``low`` the lower 4. Values under that range (about
    one in 6,000) are listed in ``rare``. A draft reads ``high`` alone.
    """

    def __init__(self, base, high, low, rare, rare_at):
        super().__init__()
        self._base = base
        self.high, self.low, self.rare, self.rare_at = high, low, rare, rare_at

    @classmethod
    def pack(cls, weight, step=8192):
        """The packed form of a bf16 weight [N, K], or None where it does not apply."""
        rows, width = weight.shape
        if weight.dtype != mx.bfloat16 or rows % 32 or width % 64 or rows < 4096 or not decode_nax.nax_enabled():
            return None
        bits = [weight[start : start + step].view(mx.uint16) for start in range(0, rows, step)]
        base = max(max(int(mx.max((part >> 7) & 255).item()) for part in bits) - 15, 0)
        parts, rare = [], []
        for start, part in zip(range(0, rows, step), bits):
            tiny = ((part >> 7) & 255) < base
            code = mx.where(tiny, 0, (part & 0x7FFF) - (base << 7)).astype(mx.uint16)
            sign = mx.where(tiny, 0, part >> 15).astype(mx.uint16)
            low = (code & 15).astype(mx.uint8)
            parts.append((
                ((sign << 7) | (code >> 4)).astype(mx.uint8).view(mx.uint32),
                (low[:, ::2] | (low[:, 1::2] << 4)).view(mx.uint32),
            ))
            mx.eval(parts[-1], tiny)
            at = np.flatnonzero(np.asarray(tiny))
            row, col = at // width, at % width
            values = np.asarray(part[mx.array(row), mx.array(col)]) if len(at) else at
            rare.append(np.stack([row + start, col, values], 1).astype(np.uint32))
        rare = np.concatenate(rare)
        if len(rare) > weight.size // 1000:
            return None
        counts = np.bincount(rare[:, 0] // 32, minlength=rows // 32)
        listed = np.stack([(rare[:, 0] % 32) << 16 | rare[:, 1], rare[:, 2]], 1)
        packed = cls(
            base,
            mx.concatenate([p[0] for p in parts]),
            mx.concatenate([p[1] for p in parts]),
            mx.array(np.concatenate([listed, np.zeros((4, 2), np.uint32)])),
            mx.array(np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)),
        )
        mx.eval(packed.parameters())
        return packed

    def __call__(self, x, draft=False):
        rows, width = self.high.shape[0], self.high.shape[1] * 4
        flat = x.reshape(-1, width).astype(mx.bfloat16)
        split = min(8, width // 64)
        out = [
            _packed_kernel()(
                inputs=[part, self.high, self.low, self.rare, self.rare_at],
                template=[("N", rows), ("K", width), ("S", split), ("BASE", self._base), ("DRAFT", draft)],
                grid=(rows // 32 * split * 32, 1, 1),
                threadgroup=(split * 32, 1, 1),
                output_shapes=[(part.shape[0], rows)],
                output_dtypes=[mx.float32],
            )[0]
            for part in (flat[i : i + MAX_ROWS] for i in range(0, flat.shape[0], MAX_ROWS))
        ]
        return (out[0] if len(out) == 1 else mx.concatenate(out)).reshape(*x.shape[:-1], rows)


def head_logits(head, x, draft=False):
    """fp32 logits of x through a vocabulary head, packed or not. ``draft`` allows a packed
    head to round its weights to 8 bits: only proposals may come from it."""
    return head(x, draft) if isinstance(head, PackedHead) else project_logits(x, head.weight)
