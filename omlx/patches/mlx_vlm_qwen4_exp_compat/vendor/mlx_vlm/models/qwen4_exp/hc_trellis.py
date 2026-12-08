# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hyper-connection decode and verify rows on trellis-coded (oQh v2) projections.

The stream norm with the pending write, the inject projection, and per four
rows two trellis decode launches whose stores apply ``silu(y / HC)`` and the
sigmoid gate, stream mean and inject gate. Every row keeps one-row arithmetic,
so a verify window equals serial decode.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.custom_kernels.trellis import codes, gemv
from omlx.oqh.trellis import TrellisLinear
from omlx.patches.module_cache import cached_per_module

from . import hc_fused

_STORE = r"""        device uint* o = (device uint*)(y + size_t(mt) * N + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
"""

_ACT_STORE = r"""        device uint* o = (device uint*)(y + size_t(mt) * N + row0);
        o[0] = hc_silu_bits(f2bf(zz[0]), HC) | (hc_silu_bits(f2bf(zz[1]), HC) << 16);
        o[1] = hc_silu_bits(f2bf(zz[2]), HC) | (hc_silu_bits(f2bf(zz[3]), HC) << 16);
"""

_MIX_STORE = r"""        const int s_in = row0 / H;
        const device uint16_t* xr = xn + size_t(mt) * (HC * H) + row0;
        float pv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bfloat g = omlx_hc_sigmoid(hc_bf(f2bf(zz[q])));
            pv[q] = float(bfloat(float(g) * as_type<float>(uint(xr[q]) << 16)));
        }
        *(device coherent(device) float4*)(prods + (size_t(mt) * HC + s_in) * H + row0 - s_in * H) =
            float4(pv[0], pv[1], pv[2], pv[3]);
"""

_MIX_TAIL = r"""
    {
        device atomic_uint* mc = (device atomic_uint*)((device float*)scratch + SPLITF);
        const int hb = blk % (H / ROWS);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint arrived = 0u;
        if (lane == 0u) arrived = atomic_fetch_add_explicit(mc + hb, 1u, memory_order_relaxed);
        arrived = simd_broadcast(arrived, 0);
        if (arrived != uint(HC - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const int h = hb * ROWS + rb;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float4 acc = *(device coherent(device) float4*)(prods + size_t(mt) * HC * H + h);
            for (int s = 1; s < HC; ++s) {
                const float4 p = *(device coherent(device) float4*)(prods + (size_t(mt) * HC + s) * H + h);
                acc = float4(float(bfloat(acc.x + p.x)), float(bfloat(acc.y + p.y)),
                             float(bfloat(acc.z + p.z)), float(bfloat(acc.w + p.w)));
            }
            device uint* o = (device uint*)(y + size_t(mt) * H + h);
            o[0] = f2bf(acc.x * (1.0f / float(HC))) | (f2bf(acc.y * (1.0f / float(HC))) << 16);
            o[1] = f2bf(acc.z * (1.0f / float(HC))) | (f2bf(acc.w * (1.0f / float(HC))) << 16);
        }
        if (INJ != 0 && hb == 0 && int(lane) < HC) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const bfloat q = bfloat(as_type<float>(uint(injr[mt * HC + int(lane)]) << 16) / float(HC));
                y[MT * H + mt * HC + int(lane)] = as_type<uint16_t>(bfloat(2.0f * float(omlx_hc_sigmoid(q))));
            }
        }
    }
"""

_HEADER = r"""
inline bfloat hc_bf(uint bits) { return as_type<bfloat>(ushort(bits)); }

inline uint hc_silu_bits(uint bits, int hc) {
    const bfloat q = bfloat(float(hc_bf(bits)) / float(hc));
    return uint(as_type<ushort>(bfloat(q * omlx_hc_sigmoid(q))));
}
"""

_KERNELS: dict = {}


def _decode_source(code: str, rows: int, small: bool) -> str:
    return (
        gemv.SOURCE.replace("PREFETCH", gemv.PREFETCH)
        .replace("ROTATE", gemv.ROTATE_SMALL if small else gemv.ROTATE)
        .replace("MAIN", gemv.MAIN_1 if rows == 1 else gemv.MAIN_M)
        .replace("CENTRE", codes.centre_literal(code))
    )


def _kernel(kind: str, code: str, rows: int, small: bool):
    key = (kind, code, rows, small)
    if key not in _KERNELS:
        source = _decode_source(code, rows, small)
        header = (
            codes.HELPERS
            + codes.group_fma(code, rows)
            + hc_fused._DENSE_V2_HEADER
            + _HEADER
        )
        inputs = ["w", "x", "signs", "rs"]
        if kind == "act":
            source = gemv.replace_once(source, _STORE, _ACT_STORE)
        else:
            source = gemv.replace_once(source, _STORE, _MIX_STORE) + _MIX_TAIL
            source = gemv.replace_once(
                source,
                "(device float*)(y + MT * N);",
                "(device float*)(y + MT * H + (MT * HC + 7) / 8 * 8);",
            )
            source = gemv.replace_once(
                source,
                "    const int row0 = blk * ROWS + rb;",
                "    device float* prods = scratch + SPLITF + HB4;\n"
                "    const int row0 = blk * ROWS + rb;",
            )
            inputs += ["xn", "injr"]
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_qwen4_hc_trellis_{kind}_{code}_m{rows}{'_s' if small else ''}",
            input_names=inputs,
            output_names=["y"],
            header=header,
            source=source,
        )
    return _KERNELS[key]


class _Plan:
    def __init__(self, down: gemv.DenseDecode, up: gemv.DenseDecode, hc, hidden):
        self.down, self.up, self.hc, self.hidden = down, up, hc, hidden

    @staticmethod
    def _launch(dec, kind, x, floats, extra, template, shape):
        _, base, grid, _ = dec._plan(x.shape[0])
        (out,) = _kernel(kind, dec.code, x.shape[0], dec.rot_in < 512)(
            inputs=[dec.words, x, dec.signs, dec.rs, *extra],
            template=base + template,
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.uint16],
            init_value=0 if floats else None,
        )
        return out

    def rows(self, normed, injr):
        """(mixed, inj) of up to 16 normed rows, four rows per launch pair."""
        down, up, hc, hidden = self.down, self.up, self.hc, self.hidden
        split = up._plan(gemv.MAX_ROWS)[3]
        hb4 = (hidden // 128 + 3) // 4 * 4
        tail = [("H", hidden), ("HC", hc), ("INJ", int(injr is not None))]
        tail += [("SPLITF", split), ("HB4", hb4)]
        mixed, inj = [], []
        for r0 in range(0, normed.shape[0], gemv.MAX_ROWS):
            xn = normed[r0 : r0 + gemv.MAX_ROWS].view(mx.uint16)
            n = xn.shape[0]
            floats = down._plan(n)[3]
            extra = (2 * floats + down.n - 1) // down.n
            act = self._launch(
                down, "act", xn, floats, [], [("HC", hc)], (n + extra, down.n)
            )[:n]
            ir = xn if injr is None else injr[r0 : r0 + n].view(mx.uint16)
            floats = split + hb4 + n * hc * hidden
            size = n * hidden + (n * hc + 7) // 8 * 8 + 2 * floats
            out = self._launch(up, "mix", act, floats, [xn, ir], tail, (size,))
            mixed.append(out[: n * hidden].reshape(n, hidden))
            inj.append(out[n * hidden : n * hidden + n * hc].reshape(n, hc))
        if len(mixed) > 1:
            mixed, inj = [mx.concatenate(mixed)], [mx.concatenate(inj)]
        return mixed[0].view(mx.bfloat16), inj[0].view(mx.bfloat16)


def _trellis_shape(linear) -> tuple[int, int] | None:
    if not isinstance(linear, TrellisLinear):
        return None
    return linear["tq_words"].shape[0], linear["tq_isign"].size * 32


def _build_plan(module) -> _Plan | None:
    hc, hidden = module.hc_count, module.hidden_size
    inject = module.get("block_inject_weight")
    down = module.get("input_mix_weight_down")
    up = module.get("input_mix_weight_up")
    if not (isinstance(down, TrellisLinear) and isinstance(up, TrellisLinear)):
        return None
    if (
        hidden % 128
        or module["hc_norm"]["weight"].dtype != mx.bfloat16
        or _trellis_shape(down) != (module.hc_lowrank, hc * hidden)
        or _trellis_shape(up) != (hc * hidden, module.hc_lowrank)
        or not (inject is None or hc_fused._quantized_ok(inject, mx.bfloat16))
    ):
        hc_fused._ineligible("trellis projection layout")
        return None
    return _Plan(down.kernels()[0], up.kernels()[0], hc, hidden)


def _plan(module, hyper_input) -> _Plan | None:
    if not (
        hc_fused.enabled()
        and hyper_input.ndim == 3
        and hyper_input.dtype == mx.bfloat16
        and hyper_input.shape[2] == module.hc_count * module.hidden_size
        and mx.default_device() == mx.gpu
    ):
        return None
    return cached_per_module(module, "_omlx_hc_trellis_plan", _build_plan)


def compatible(module, hyper_input) -> bool:
    """Whether ``module`` (a Qwen4ExpGatedResidual) runs these decode or verify rows on its trellis projections."""
    return (
        _plan(module, hyper_input) is not None
        and 0 < hyper_input.shape[0] * hyper_input.shape[1] <= hc_fused.MAX_ROWS
    )


def prefill_compatible(module, hyper_input) -> bool:
    """Whether ``hc_fused.prefill_forward(..., nax=False)`` runs these prefill rows on the trellis projections."""
    return (
        _plan(module, hyper_input) is not None
        and hyper_input.shape[0] * hyper_input.shape[1] > hc_fused.MAX_ROWS
    )


def forward(module, hyper_input, write=None):
    """The hyper-connection outputs of :func:`compatible` rows, or None when the
    pending ``write`` cannot fold into the norm."""
    plan = _plan(module, hyper_input)
    hc, hidden = module.hc_count, module.hidden_size
    lead = hyper_input.shape[:-1]
    rows = lead[0] * lead[1]
    flat = hyper_input.reshape(rows, hc * hidden)
    if write is None:
        normed = hc_fused._kernel_norm(module, flat, rows, hc, hidden, mx.bfloat16)
    else:
        operands = hc_fused._write_operands(hyper_input, write, hidden, hc)
        if operands is None:
            return None
        written, normed = hc_fused._kernel_write_norm(
            module, flat, *operands, rows, hc, hidden, mx.bfloat16, precise=False
        )
        hyper_input = written.reshape(hyper_input.shape)
    inject = module.get("block_inject_weight")
    injr = None
    if inject is not None:
        injr = inject(normed.reshape(*lead, hc * hidden)).reshape(rows, hc)
    mixed, inj = plan.rows(normed, injr)
    mixed = mixed.reshape(*lead, hidden)
    if inject is None:
        return mixed if write is None else (mixed, hyper_input)
    return mixed, hyper_input, inj.reshape(*lead, hc)
