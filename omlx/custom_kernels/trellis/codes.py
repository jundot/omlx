# SPDX-License-Identifier: Apache-2.0
"""FITQ trellis code types and the Metal snippets that decode them.

A trellis tile is 16 x 16 weights stored in ``W`` 32-bit words. Each of its 64
quads (4 consecutive weights of one row) decodes to 4 bytes ``d`` from a window
of the tile's bit stream: ``t2``..``t3`` multiply one 32-bit window by a
constant (the SyAv family), ``t3p5``..``t6`` add a coarse value from one or two
multiplies to fine bits stored apart (the split family). The weight is
``unit * (byte - centre)`` in the rotated basis. Format and constants:
FITQ FORMAT.md section 6 (https://github.com/Morrowmake/fitq, CC BY 4.0).

Kernels read the words of a tile in groups of 4 quad rows: ``repack`` stores,
for each 32-tile column group, the 4 leading words of every group first so one
``uint4`` load per lane starts each group.
"""

from __future__ import annotations

import numpy as np

TILE_SIZE = 16  # rows and columns
TILE_VALUES = TILE_SIZE ** 2
SPEC = {
    "t2": dict(kind="syav", KS=8, W=16),
    "t2p5": dict(kind="syav", KS=10, W=20),
    "t3": dict(kind="syav", KS=12, W=24),
    "t3p5": dict(kind="step", L=24, KS=6, F=2, NN=2, SC=1, DELTA=4, W=28),
    "t4": dict(kind="step", L=32, KS=8, F=2, NN=3, SC=1, DELTA=4, W=32),
    "t5": dict(kind="step", L=32, KS=8, F=3, NN=3, SC=4, DELTA=7, W=40),
    "t6": dict(kind="step", L=32, KS=8, F=4, NN=3, SC=4, DELTA=3, W=48),
}
CENTRE = {
    "t2": 32347 / 256,
    "t2p5": 32347 / 256,
    "t3": 32347 / 256,
    "t3p5": 21.0,
    "t4": 28.5,
    "t5": 114.5,
    "t6": 112.5,
}
SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
STEP_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
STEP_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def centre_literal(code: str) -> str:
    """The code's centre as a Metal float literal."""
    return f"{float(CENTRE[code])!r}f"


def quad_d(code: str, ql: int) -> str:
    """C statements that set ``d`` (4 bytes) for quad ``ql`` of a 4-row group.

    The group's words are ``pv`` (last word of the previous group), ``c``
    (uint4, the group's leading words) and ``e[0..7]`` (the rest)."""
    s = SPEC[code]
    if s["kind"] == "syav":
        words = ["pv", "c.x", "c.y", "c.z", "c.w", "e[0]", "e[1]"][: 1 + s["W"] // 4]
        st = s["KS"] * (ql + 1)
        i0, r = st >> 5, st & 31
        win = (
            words[i0]
            if r == 0
            else f"(({words[i0]} << {r}u) | ({words[i0 + 1]} >> {32 - r}u))"
        )
        return (
            f"const uint r1 = {win} * 0x{SYAV_K[ql & 3]:08X}u; "
            "const uint d = (r1 & 0x87878787u) * 0x11u + r1;"
        )
    fine_bits, step = s["F"], s["KS"]
    nf = 2 * fine_bits
    fine_words = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    coarse = ["pv"] + [f"e[{nf - 4 + i}]" for i in range(step // 2)]
    st = step * (ql + 1)
    i0, r = st >> 5, st & 31
    win = (
        coarse[i0]
        if r == 0
        else f"(({coarse[i0]} << {r}u) | ({coarse[i0 + 1]} >> {32 - r}u))"
    )
    if s["L"] < 32:
        win = f"({win} & 0x{(1 << s['L']) - 1:08X}u)"
    p = ql & 3
    body = f"const uint xw = {win}; const uint ak = xw * 0x{STEP_K0[p]:08X}u; "
    coarse_val = "ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu)"
    if s["NN"] == 3:
        body += f"const uint bk = xw * 0x{STEP_K1[p]:08X}u; "
        coarse_val += " + (bk & 0x0F0F0F0Fu)"
    if fine_bits == 2:
        fw, sh = fine_words[ql >> 2], 2 * (ql & 3)
        fine4 = {
            0: f"(({fw} << 2u) & 0x0C0C0C0Cu)",
            2: f"({fw} & 0x0C0C0C0Cu)",
            4: f"(({fw} >> 2u) & 0x0C0C0C0Cu)",
            6: f"(({fw} >> 4u) & 0x0C0C0C0Cu)",
        }[sh]
        return body + f"const uint d = {coarse_val} + {fine4};"
    if fine_bits == 4:
        fw = fine_words[ql >> 1]
        fine = f"(({fw} >> 4u) & 0x0F0F0F0Fu)" if ql & 1 else f"({fw} & 0x0F0F0F0Fu)"
    else:
        g8, sl = ql >> 3, ql & 7
        b0, b1, b2 = fine_words[3 * g8], fine_words[3 * g8 + 1], fine_words[3 * g8 + 2]
        fine = [
            f"({b0} & 0x07070707u)",
            f"(({b0} >> 3u) & 0x07070707u)",
            f"({b1} & 0x07070707u)",
            f"(({b1} >> 3u) & 0x07070707u)",
            f"({b2} & 0x07070707u)",
            f"(({b2} >> 3u) & 0x07070707u)",
            f"((({b0} >> 6u) & 0x03030303u) | (({b1} >> 4u) & 0x04040404u))",
            f"((({b1} >> 7u) & 0x01010101u) | (({b2} >> 5u) & 0x06060606u))",
        ][sl]
    return (
        body + f"const uint d = (({coarse_val}) * {s['SC']}u) + {fine} * {s['DELTA']}u;"
    )


def _quartet_words(code: str) -> tuple[list[str], list[str], int] | None:
    s = SPEC[code]
    if s["KS"] != 8:
        return None
    if s["kind"] == "syav":
        return ["pv", "c.x", "c.y", "c.z", "c.w"], [], 0
    nf = 2 * s["F"]
    if nf % 4:
        return None
    fine = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    return ["pv"] + [f"e[{nf - 4 + i}]" for i in range(4)], fine, nf // 4


def _quad_fma(code: str, ql: int, rows: int, acc) -> str:
    i = 4 * (ql & 3)
    cv = (
        "const half2 lo = as_type<half2>(d & 0x00FF00FFu); "
        "const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu);"
    )
    fm = []
    for t in range(rows):
        a, xb = acc(t), t * 16 + i
        fm.append(
            f"{a} = fma(float(xv[{xb}]), float(lo.x), {a}); "
            f"{a} = fma(float(xv[{xb + 1}]), float(hi.x), {a}); "
            f"{a} = fma(float(xv[{xb + 2}]), float(lo.y), {a}); "
            f"{a} = fma(float(xv[{xb + 3}]), float(hi.y), {a});"
        )
    return f"{{ {quad_d(code, ql)} {cv} {' '.join(fm)} }}"


def group_fma(code: str, rows: int = 1) -> str:
    """``group_fma``: decode one 16-quad group and FMA it into ``rows`` inputs.

    Bytes become halves through their bit pattern (subnormal, x 2^-24); the
    caller scales the sum back and subtracts ``centre * sum(x)``."""
    sig = "thread const float* xv" if rows == 1 else "thread const half* xv"
    out = [
        f"__attribute__((always_inline)) inline void group_fma(uint pv, uint4 c, thread const uint* e, {sig}, thread float* a) {{"
    ]
    words = _quartet_words(code) if rows > 1 else None
    if words is None:
        for ql in range(16):
            out.append("  " + _quad_fma(code, ql, rows, lambda t, f=ql >> 2: f"a[{t * 4 + f}]"))
        out.append("}")
        return "\n".join(out)
    window, fine, step = words
    names = {w: f"w{i}" for i, w in enumerate(window)}
    names.update({w: f"f{i}" for i, w in enumerate(fine)})
    out += [f"  uint {n} = {w};" for w, n in names.items()]
    out += [f"  float q{t}_{k} = a[{t * 4 + k}];" for t in range(rows) for k in range(4)]
    out.append("  #pragma clang loop unroll(disable)")
    out.append("  for (int j = 0; j < 4; ++j) {")
    for ql in range(4):
        body = _quad_fma(code, ql, rows, lambda t: f"q{t}_0")
        for word, name in names.items():
            body = body.replace(word, name)
        out.append("    " + body)
    moves = [f"w{i} = w{i + 1};" for i in range(len(window) - 1)]
    moves += [f"f{i} = f{i + step};" for i in range(len(fine) - step)]
    for t in range(rows):
        moves.append(
            f"const float r{t} = q{t}_0; q{t}_0 = q{t}_1; q{t}_1 = q{t}_2; q{t}_2 = q{t}_3; q{t}_3 = r{t};"
        )
    out.append("    " + " ".join(moves))
    out.append("  }")
    out += [f"  a[{t * 4 + k}] = q{t}_{k};" for t in range(rows) for k in range(4)]
    out.append("}")
    return "\n".join(out)


def threadgroup_centre(code: str, halves: bool) -> float:
    """The centre of the fp16 values ``group_store`` writes."""
    return CENTRE[code] + (0.0 if halves else 256.0)


def group_to_threadgroup(
    code: str, row_stride: int, halves: bool, looped: bool = False
) -> str:
    """``group_store``: decode one group (or, with ``halves``, half of it chosen
    by ``h``) into threadgroup fp16 values, rows ``row_stride`` halves apart.

    A half group is stored as its bytes. A whole group is stored as
    ``256 + byte``, built from the fp16 bit pattern (exponent 2^8, the byte in
    the top mantissa bits) without an integer conversion. ``looped`` writes a whole
    ``t3`` group in two passes of the same 8 quads."""
    if not halves:
        out = [
            "__attribute__((always_inline)) inline void group_store(uint pv, uint4 c, thread const uint* e, threadgroup half* o) {"
        ]
        if looped:
            out.append("  uint w0 = pv, w1 = c.x, w2 = c.y, w3 = c.z;")
            out.append("  #pragma clang loop unroll(disable)")
            out.append(f"  for (int j = 0; j < 2; ++j, o += {2 * row_stride}) {{")
        for ql in range(8 if looped else 16):
            f, i = ql >> 2, 4 * (ql & 3)
            quad = quad_d(code, ql)
            if looped:
                for n, word in enumerate(("pv", "c.x", "c.y", "c.z")):
                    quad = quad.replace(word, f"w{n}")
            out.append(
                f"  {{ {quad} "
                "const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); "
                "const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); "
                f"*(threadgroup half4*)(o + {f} * {row_stride} + {i}) = half4(l.x, h.x, l.y, h.y); }}"
            )
        if looped:
            out.append("  w0 = c.z; w1 = c.w; w2 = e[0]; w3 = e[1]; }")
        out.append("}")
        return "\n".join(out)
    out = [
        "__attribute__((always_inline)) inline void group_store(int h, uint pv, uint4 c, thread const uint* e, threadgroup half* o) {",
        "  if (h == 0) {",
    ]
    for hh in range(2):
        if hh == 1:
            out.append("  } else {")
        for ql in range(8 * hh, 8 * hh + 8):
            f, i = (ql >> 2) - 2 * hh, 4 * (ql & 3)
            out.append(
                f"    {{ {quad_d(code, ql)} *(threadgroup half4*)(o + {f} * {row_stride} + {i}) "
                "= half4(as_type<uchar4>(d)); }"
            )
    out.append("  }")
    out.append("}")
    return "\n".join(out)


def group_to_bytes(code: str, row_stride: int) -> str:
    """``group_store`` of a whole group as int8 values ``byte - 128``, rows
    ``row_stride`` bytes apart."""
    out = [
        "__attribute__((always_inline)) inline void group_store(uint pv, uint4 c, thread const uint* e, threadgroup int8_t* o) {"
    ]
    for ql in range(16):
        at = (ql >> 2) * row_stride + 4 * (ql & 3)
        out.append(
            f"  {{ {quad_d(code, ql)} *(threadgroup uint*)(o + {at}) = d ^ 0x80808080u; }}"
        )
    out.append("}")
    return "\n".join(out)


def repack(words: np.ndarray, code: str, n: int, k: int) -> np.ndarray:
    """FITQ tile-major words of an [n, k] matrix -> the kernels' group order.

    A row of tiles splits into column groups of 32 tiles (512 inputs); when
    ``k % 512`` leaves a last group of fewer tiles, its words are stored the
    same way with that group's tile count as the stride.
    """
    s = SPEC[code]
    nw = s["W"]
    row_tiles, column_tiles = n // TILE_SIZE, k // TILE_SIZE
    w = np.asarray(words, np.uint32).reshape(row_tiles, column_tiles, nw)
    if s["kind"] == "step":
        nf, nc, wc = 2 * s["F"], s["KS"] // 2, 2 * s["KS"]
        groups = [
            [wc + nf * g + i for i in range(nf)] + [nc * g + i for i in range(nc)]
            for g in range(4)
        ]
    else:
        wg = nw // 4
        groups = [[wg * g + i for i in range(wg)] for g in range(4)]
    order = [x for g in groups for x in g[:4]] + [x for g in groups for x in g[4:]]
    w = w[..., order]
    full = k // 512 * 32
    head = w[:, :full].reshape(row_tiles, k // 512, 32, nw // 4, 4)
    tail = w[:, full:].reshape(row_tiles, 1, -1, nw // 4, 4)
    parts = [head.transpose(0, 1, 3, 2, 4).reshape(row_tiles, -1)]
    parts.append(tail.transpose(0, 1, 3, 2, 4).reshape(row_tiles, -1))
    return np.ascontiguousarray(np.concatenate(parts, axis=1)).reshape(-1)


HELPERS = r"""
inline void fwht16(thread float* v) {
    #pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
}

inline uint f2bf(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

template <int Width = 128>
inline void fwht128_simd(thread float* z, uint lane) {
    float a, b;
    a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
    a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
    a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    #pragma unroll
    for (uint dl = 1; dl < 32u && dl * 4 < Width; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = simd_shuffle_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}
"""
