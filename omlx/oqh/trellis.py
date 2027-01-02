"""oQh format version 2: trellis-coded linears and MoE experts.

A trellis linear ``<path>`` stores ``tq_words`` (trellis words in
``codes.repack`` order, ``[N, K * W / 256]``; the words per tile name the code
type), ``tq_rscale`` (float32 row scales with the code unit folded in, ``[N]``)
and the sign bits of its input and output rotations, ``tq_isign``
``[K / rot_in, rot_in / 32]`` and ``tq_osign`` ``[N / 128, 4]``, whose last
axes give the Hadamard blocks. The routed experts of a MoE block
stack these on a leading expert axis under ``switch_mlp.gate_up_proj`` (gate and
up rows of each expert as one ``[2I, H]`` matrix, or the ``[I, H]`` input
projection of non-gated experts, one input sign vector shared with the shared
expert's gate_up) and ``switch_mlp.down_proj``; the shared
expert keeps the same two names. The code type, input rotation block and unit
of every path follow from these shapes. Weight values follow FITQ
FORMAT.md sections 6-7 (https://github.com/Morrowmake/fitq, CC BY 4.0).
"""

from __future__ import annotations

import functools

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_unflatten
from mlx_vlm.models.qwen3_5.language import LanguageModel
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

from ..custom_kernels.trellis import codes, gemm, gemv, moe, nax_rows
from ..patches import live_rows
from ..patches.moe_slot_cache import expert_groups
from ..patches.qwen35_moe_router import (
    router_gemv,
    softmax_topk_eligible,
    softmax_topk_rows,
)
from ..patches.qwen35_oq_a8 import _config_for, _shape_eligible
from ..patches.qwen35_verify_qmm import is_row_exact_armed
from .modules import _EXACT, QMV_MAX_ROWS, _recall, remember
from .runtime import _KEYS, _exact_forward, _rebase

WORDS = ".tq_words"
_PARTS = ("tq_words", "tq_rscale", "tq_isign", "tq_osign")
_ROT_OUT = 128
_SIMD_CHUNKED_ROWS = 12
_GATE_UP = ".gate_up_proj"
_MOE_PATHS = tuple(
    f"{group}.{proj}"
    for group in ("switch_mlp", "shared_expert")
    for proj in ("gate_up_proj", "down_proj")
)
_CODE_BY_WORDS = {spec["W"]: code for code, spec in codes.SPEC.items()}


def _format(path: str, tensors: nn.Module) -> tuple[str, int]:
    words, isign, osign = tensors["tq_words"], tensors["tq_isign"], tensors["tq_osign"]
    k = isign.shape[-2] * isign.shape[-1] * 32
    code = _CODE_BY_WORDS.get(words.shape[-1] * 256 // k)
    rot_out = osign.shape[-1] * 32
    if code is None or rot_out != _ROT_OUT:
        raise ValueError(
            f"oQh trellis tensor {path}: {words.shape[-1]} words per row of {k} inputs "
            f"with output rotation {rot_out} is not supported (codes {sorted(codes.SPEC)}, "
            f"rotation {_ROT_OUT})"
        )
    return code, isign.shape[-1] * 32


class _Tensors(nn.Module):
    def __init__(self, path: str, weights: dict[str, mx.array]):
        super().__init__()
        missing = [name for name in _PARTS if f"{path}.{name}" not in weights]
        if missing:
            raise ValueError(f"oQh trellis tensor {path} lacks {', '.join(missing)}")
        for name in _PARTS:
            setattr(self, name, weights[f"{path}.{name}"])


class TrellisLinear(_Tensors):
    """``x @ W.T`` for one trellis-coded matrix, on bf16 activations."""

    _input_key = None
    _group = None
    _nax = None

    def __init__(self, path: str, weights: dict[str, mx.array]):
        super().__init__(path, weights)
        self.code, self.rot_in = _format(path, self)
        self._kernels = None

    def kernels(self) -> tuple[gemv.DenseDecode, gemm.DensePrefill]:
        """The decode and prefill launchers, built from the loaded tensors once."""
        if self._kernels is None:
            words, rscale = self["tq_words"], self["tq_rscale"]
            isign, osign = self["tq_isign"], self["tq_osign"]
            n, k = words.shape[0], isign.size * 32
            # mlx: compile with a module's state as inputs rejects that module's own arrays, so the launchers keep a view.
            flat = words.reshape(-1)
            mx.eval(flat)
            args = (self.code, n, k, flat)
            signs = (isign.reshape(-1), osign.reshape(-1), self.rot_in)
            rs = gemv.row_scales(rscale, self.rot_in, _ROT_OUT)
            prs = gemv.row_scales(rscale, 1, _ROT_OUT)
            kernels = (
                gemv.DenseDecode(*args, rs, *signs),
                gemm.DensePrefill(*args, prs, *signs),
            )
            object.__setattr__(self, "_kernels", kernels)
        return self._kernels

    def __call__(self, x: mx.array) -> mx.array:
        decode, prefill = self.kernels()
        rows = x.size // x.shape[-1]
        if rows == 0:
            return mx.zeros((*x.shape[:-1], decode.n), x.dtype)
        if rows < gemv.MAX_ROWS:
            return self._decoded(x, decode).astype(x.dtype)
        if rows <= QMV_MAX_ROWS:
            exact = _EXACT.depth or is_row_exact_armed()
            if (
                prefill.nax
                and rows <= nax_rows.ROWS
                and not exact
                and not live_rows.active(rows)
            ):
                return self.nax_rows(x)
            if (
                rows == gemv.MAX_ROWS
                or exact
                or (not prefill.nax and rows <= _SIMD_CHUNKED_ROWS)
            ):
                return self._decoded(x, decode).astype(x.dtype)
        flat = x.reshape(rows, -1).astype(mx.bfloat16)
        if self._takes_a8(x, rows, prefill):
            y = prefill.a8(rows, self._rotated(x, flat, prefill.quantize, True))
        elif prefill.expands(rows):
            y = flat @ prefill.weight().T
        else:
            y = prefill(flat, self._rotated(x, flat, prefill.rotate))
        return y.reshape(*x.shape[:-1], -1).astype(x.dtype)

    def _takes_a8(self, x: mx.array, rows: int, prefill: gemm.DensePrefill) -> bool:
        config = _config_for(self)
        return (
            config is not None and prefill.takes_a8(rows) and _shape_eligible(x, config)
        )

    def trellis_swiglu(self, x: mx.array, gate, up) -> mx.array | None:
        """Fuse a dense bf16 SwiGLU into the down projection's input rotation."""
        if (
            x.dtype != mx.bfloat16
            or type(gate) is not TrellisLinear
            or type(up) is not TrellisLinear
        ):
            return None
        rows = x.size // x.shape[-1]
        prefill = self.kernels()[1]
        a8 = self._takes_a8(x, rows, prefill)
        if not a8 and (
            rows <= QMV_MAX_ROWS or prefill.rot_in < 512 or prefill.expands(rows)
        ):
            return None
        g = gate(x).reshape(rows, -1)
        u = up(x).reshape(rows, -1)
        if a8:
            y = prefill.a8(rows, prefill.quantize(u, g))
        else:
            y = prefill(u, prefill.rotate(u, g))
        return y.reshape(*x.shape[:-1], -1)

    def trellis_norm_gate(
        self, x: mx.array, z: mx.array, norm: nn.Module
    ) -> mx.array | None:
        """Fuse Qwen's per-head RMSNorm and SiLU gate into the A8 output projection."""
        if x.dtype != mx.bfloat16 or z.dtype != x.dtype or norm.weight.dtype != x.dtype:
            return None
        rows = x.shape[1]
        flat = x.reshape(1, rows, -1)
        prefill = self.kernels()[1]
        if not self._takes_a8(flat, rows, prefill):
            return None
        packed = prefill.quantize(flat[0], z.reshape(rows, -1), norm)
        return prefill.a8(rows, packed).reshape(1, rows, -1)

    def nax_rows(self, x: mx.array) -> mx.array:
        """``x @ W.T`` on the tensor unit in 16-row tiles, each row bit-exact at any row count."""
        flat = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16)
        step = nax_rows.ROWS
        if self._group is not None:
            group, index = self._group
            nax = group.nax()
            if flat.shape[0] <= step:
                y = group.nax_output(x, index, flat, self._nax_rotated(x, flat, nax))
            else:
                y = mx.concatenate(
                    [
                        nax.launch(flat[i : i + step])[index]
                        for i in range(0, flat.shape[0], step)
                    ]
                )
        else:
            if self._nax is None:
                object.__setattr__(self, "_nax", nax_rows.NaxRows(self.kernels()[0]))
            if flat.shape[0] <= step:
                y = self._nax(flat, self._nax_rotated(x, flat, self._nax))
            else:
                y = mx.concatenate(
                    [
                        self._nax(flat[i : i + step])
                        for i in range(0, flat.shape[0], step)
                    ]
                )
        return y.reshape(*x.shape[:-1], -1).astype(x.dtype)

    def nax_rope_rows(self, x: mx.array, cos, sin, width: int) -> mx.array:
        """``nax_rows`` of at most 16 bf16 rows ``x`` [M, K] with ``NaxRows.launch``'s
        RoPE on its outputs."""
        if self._nax is None:
            object.__setattr__(self, "_nax", nax_rows.NaxRows(self.kernels()[0]))
        return self._nax.launch(x, rope=(cos, sin, width))[0]

    def _nax_rotated(self, x, flat, nax) -> tuple[mx.array, mx.array] | None:
        key = self._input_key
        if key is None or nax._fused(flat.shape[0]):
            return None
        xd, xsd = _recall(x, key), _recall(x, ~key)
        if xd is None or xsd is None:
            xd, xsd = nax.rotate(flat)
            remember(x, xd, key)
            remember(x, xsd, ~key)
        return xd, xsd

    def _decoded(self, x, decode) -> mx.array:
        xb = x.astype(mx.bfloat16)
        if self._group is None:
            return decode(xb)
        group, index = self._group
        return group.output(x, index, xb)

    def _rotated(self, x, flat, rotate, int8=False) -> tuple[mx.array, ...]:
        if self._input_key is None:
            return rotate(flat)
        key = ~self._input_key if int8 else self._input_key
        rotated = _recall(x, key)
        if rotated is None:
            rotated = rotate(flat)
            remember(x, rotated, key)
        return rotated


class _Group:
    def __init__(self, launch):
        self.launch, self.x, self.outs = launch, None, None
        self._nax, self._nax_x, self._nax_outs = None, None, None

    def output(self, x: mx.array, index: int, *args) -> mx.array:
        if self.x is not x:
            self.outs, self.x = self.launch(*args), x
        return self.outs[index]

    def nax(self) -> nax_rows.NaxRows:
        if self._nax is None:
            self._nax = nax_rows.NaxRows(self.launch)
        return self._nax

    def nax_output(
        self, x: mx.array, index: int, flat: mx.array, rotated=None
    ) -> mx.array:
        if self._nax_x is not x:
            self._nax_outs, self._nax_x = self.nax().launch(flat, rotated), x
        return self._nax_outs[index]


class _RowsPart(nn.Module):
    def __init__(self, weight: mx.array, group: _Group, index: int):
        super().__init__()
        self.weight = weight
        object.__setattr__(self, "_group", (group, index))

    def __call__(self, x: mx.array) -> mx.array:
        group, index = self._group
        return group.output(x, index, x)


def _pair_rows(mixer: nn.Module) -> None:
    linears = [mixer.get(name) for name in ("in_proj_b", "in_proj_a")]
    if not all(
        type(linear) is nn.Linear
        and "bias" not in linear
        and linear.weight.dtype == mx.bfloat16
        for linear in linears
    ):
        return
    weight = mx.concatenate([linear.weight for linear in linears])
    nb = linears[0].weight.shape[0]
    views = [weight[:nb], weight[nb:]]
    mx.eval(weight, *views)
    group = _Group(gemv.DenseRows(weight, (nb, weight.shape[0] - nb)).launch)
    for index, (name, view) in enumerate(zip(("in_proj_b", "in_proj_a"), views)):
        setattr(mixer, name, _RowsPart(view, group, index))


def _bf16_weight(linear: nn.Module) -> mx.array:
    if isinstance(linear, nn.QuantizedLinear):
        weight = mx.dequantize(
            linear["weight"],
            linear["scales"],
            linear.get("biases"),
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
        return weight.astype(mx.bfloat16)
    return linear["weight"].astype(mx.bfloat16)


def _experts(tensors: nn.Module) -> moe.Experts:
    words, isign, osign = tensors["tq_words"], tensors["tq_isign"], tensors["tq_osign"]
    return moe.Experts(
        words.reshape(words.shape[0], -1),
        tensors["tq_rscale"],
        osign.reshape(osign.shape[0], -1),
        isign.reshape(-1) if isign.ndim == 2 else isign.reshape(isign.shape[0], -1),
    )


class _PagedBlock:
    def __init__(self, cache, build, top_k, shared):
        self.shared = shared
        self.top_k = top_k
        self.cache = cache
        self.build = build

    def routed(self, x, logits, residual):
        indices, scores = softmax_topk_rows(logits, self.top_k, QMV_MAX_ROWS)
        return self(x, indices, scores, residual)

    def slots(self, x, indices):
        return self(x, indices, None)

    def _prefill(self, x, indices, scores, residual, a8):
        ids = np.asarray(indices).reshape(-1)
        k = self.top_k
        cache = self.cache
        order, sorted_ids, cuts = expert_groups(cache, ids)
        rows = x.astype(mx.bfloat16)
        weights = (
            mx.ones((ids.size,), mx.bfloat16)
            if scores is None
            else scores.reshape(-1).astype(mx.bfloat16)
        )
        parts = []
        try:
            for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                pos = mx.array(order[a:b], mx.int32)
                slots = cache.route(mx.array(sorted_ids[a:b, None]))
                if i + 2 < len(cuts):
                    cache.read_ahead(sorted_ids[cuts[i + 1] : cuts[i + 2]].tolist())
                block = self.build(1, None)
                part, inv = block._prefill_contributions(
                    rows[pos // k], slots, weights[pos], a8
                )
                parts.append(part[inv])
                mx.eval(parts[-1])
        finally:
            cache.release_read_ahead()
        inverse = mx.array(np.argsort(order), mx.uint32)
        if scores is None:
            return mx.concatenate(parts)[inverse].astype(x.dtype)
        if self.shared is not None:
            block = self.build(0)
            shared, inv = block._prefill_contributions(
                rows, indices[:, :0], weights, a8
            )
            parts.append(shared)
            inverse = mx.concatenate(
                [inverse.reshape(-1, k), (ids.size + inv)[:, None]], axis=1
            )
        return moe.MoEBlock.combine(
            mx.zeros_like(x) if residual is None else residual,
            mx.concatenate(parts),
            inverse,
            k + (self.shared is not None),
            x.dtype,
        )

    def __call__(self, x, indices, scores, residual=None, a8=False):
        hidden, k = x.shape[-1], indices.shape[-1]
        shape = x.shape if scores is not None else (*indices.shape, hidden)
        if not indices.size:
            return mx.zeros(shape, x.dtype)
        rows = x.reshape(-1, hidden)
        ids = indices.reshape(-1, k)
        weights = scores.reshape(-1, k) if scores is not None else None
        skip = residual.reshape(-1, hidden) if residual is not None else None
        if len(rows) > moe.decode_rows():
            return self._prefill(rows, ids, weights, skip, a8).reshape(shape)
        step = self.cache.capacity // k
        outputs = []
        for start in range(0, len(rows), step):
            part = slice(start, start + step)
            slots = self.cache.route(ids[part])
            block = self.build()
            if weights is None:
                y = block.slots(rows[part], slots)
            else:
                r = skip[part] if skip is not None else None
                y = block(rows[part], slots, weights[part], r)
            mx.async_eval(y)
            if len(rows) <= step:
                return y.reshape(shape)
            outputs.append(y)
        return mx.concatenate(outputs).reshape(shape)


def _expert_block(experts, code, shared_code, top_k, shared=None, activation=("silu",)):
    gate_up, down = experts.gate_up_proj, experts.down_proj
    hidden = gate_up["tq_isign"].size * 32
    inter = down["tq_isign"].shape[-2] * down["tq_isign"].shape[-1] * 32

    def build(top_k=top_k, shared=shared):
        return moe.MoEBlock(
            code,
            shared_code,
            hidden,
            inter,
            top_k,
            _experts(gate_up),
            _experts(down),
            shared,
            activation,
        )

    cache = getattr(experts, "cache", None)
    return build() if cache is None else _PagedBlock(cache, build, top_k, shared)


class TrellisMoE(nn.Module):
    """Qwen3.5 / 3.6 sparse MoE block whose routed and shared experts are trellis coded.

    The router ``gate`` and ``shared_expert_gate`` stay the loaded modules.
    Decode and verify rows (up to ``QMV_MAX_ROWS``) take the router logits
    with the one-row arithmetic, and where the fused top-k reproduces their
    routing the gate+up launch selects the experts itself. With ``residual``,
    the block's last launch adds it to the output.
    """

    def __init__(self, block: nn.Module, path: str, weights: dict):
        super().__init__()
        self.gate = block.gate
        self.shared_expert_gate = block.shared_expert_gate
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.switch_mlp = nn.Module()
        self.shared_expert = nn.Module()
        formats = {}
        for name in _MOE_PATHS:
            group, proj = name.split(".")
            tensors = _Tensors(f"{path}.{name}", weights)
            setattr(self[group], proj, tensors)
            code, rot_in = _format(f"{path}.{name}", tensors)
            k = tensors["tq_isign"].shape[-2] * rot_in
            if rot_in != min(k & -k, 4096):
                raise ValueError(
                    f"oQh trellis experts {path}.{name}: input rotation {rot_in} must "
                    f"be the largest power-of-two block of {k} inputs up to 4096"
                )
            if formats.setdefault(group, code) != code:
                raise ValueError(
                    f"oQh trellis experts {path}.{group}: gate_up and down differ "
                    "in code type"
                )
        self.code = formats["switch_mlp"]
        self.shared_code = formats["shared_expert"]
        self._block = None
        self._shared = None

    def _shared_expert(self):
        if self._shared is None:
            gate_up, down = self.switch_mlp.gate_up_proj, self.switch_mlp.down_proj
            shared_gate_up = self.shared_expert.gate_up_proj
            shared_down = self.shared_expert.down_proj
            hidden = gate_up["tq_isign"].size * 32
            inter = down["tq_isign"].shape[-2] * down["tq_isign"].shape[-1] * 32
            gate = _bf16_weight(self.shared_expert_gate)
            if (
                gate.shape != (1, hidden)
                or shared_down["tq_isign"].size * 32 != inter
                or not mx.array_equal(gate_up["tq_isign"], shared_gate_up["tq_isign"])
            ):
                raise ValueError(
                    "oQh trellis experts need a [1, hidden] shared_expert_gate and a "
                    "shared expert with the routed experts' width and gate_up input "
                    "signs"
                )
            shared = moe.Shared(
                shared_gate_up["tq_words"].reshape(-1),
                shared_gate_up["tq_rscale"],
                shared_gate_up["tq_osign"].reshape(-1),
                shared_down["tq_words"].reshape(-1),
                shared_down["tq_rscale"],
                shared_down["tq_osign"].reshape(-1),
                shared_down["tq_isign"].reshape(-1),
                gate,
            )
            object.__setattr__(self, "_shared", shared)
        return self._shared

    def kernels(self) -> moe.MoEBlock:
        """The expert launcher, built from the loaded tensors once."""
        if self._block is None:
            block = _expert_block(
                self.switch_mlp,
                self.code,
                self.shared_code,
                self.top_k,
                self._shared_expert(),
            )
            object.__setattr__(self, "_block", block)
        return self._block

    def _logits(self, x: mx.array) -> mx.array:
        gate = self["gate"]
        launch = None
        if (
            type(gate) is nn.Linear
            and "bias" not in gate
            and x.dtype == gate["weight"].dtype
            and 0 < x.size // x.shape[-1] <= QMV_MAX_ROWS
        ):
            launch = router_gemv(gate["weight"])
        return gate(x) if launch is None else launch(x)

    def _route(self, logits: mx.array) -> tuple[mx.array, mx.array]:
        k = self.top_k
        fused = softmax_topk_rows(logits, k) if self.norm_topk_prob else None
        if fused is not None:
            return fused
        gates = mx.softmax(logits, axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def __call__(self, x: mx.array, residual: mx.array | None = None) -> mx.array:
        block = self.kernels()
        logits = self._logits(x)
        if (
            self.norm_topk_prob
            and logits.dtype == mx.bfloat16
            and softmax_topk_eligible(logits, QMV_MAX_ROWS)
        ):
            return block.routed(x, logits, residual)
        inds, scores = self._route(logits)
        return block(x, inds, scores, residual)


def _activation(experts: nn.Module) -> tuple:
    module = getattr(experts, "activation", None)
    if module is None and getattr(experts, "_limit", None):
        return ("silu", float(experts._limit))
    if module is None and hasattr(experts, "_gcap"):
        return ("situ", experts._gcap.item(), experts._ucap.item())
    if module is None and hasattr(experts, "clamp_scale"):
        return ("relu2", float(experts.clamp_scale))
    if module is None or type(module).__name__ == "SwiGLU":
        return ("silu",)
    if hasattr(module, "beta") and hasattr(module, "linear_beta"):
        return ("situ", float(module.beta), float(module.linear_beta))
    if hasattr(module, "limit"):
        return ("silu",) if module.limit is None else ("silu", float(module.limit))
    raise ValueError(
        f"oQh trellis experts do not support the activation {type(module).__name__}"
    )


class TrellisExperts(nn.Module):
    """Routed experts stored as ``gate_up_proj`` / ``down_proj`` trellis stacks.

    ``(x, indices)`` gives each selected expert's output ``[..., k, hidden]`` like
    ``SwitchGLU``; with ``scores`` and ``weighted_sum`` the score-weighted sum
    ``[..., hidden]``. The activation is the replaced module's: SiLU, SiLU with
    its clamp ``limit``, SiTU with its ``beta`` and ``linear_beta`` (Inkling 2's
    gate and up softcaps), or for non-gated ``w1`` / ``w2`` experts with a
    ``clamp_scale`` the clamped squared ReLU, whose ``gate_up_proj`` holds ``w1``.
    """

    def __init__(self, experts: nn.Module, path: str, weights: dict):
        super().__init__()
        found = set()
        for name in ("gate_up_proj", "down_proj"):
            tensors = _Tensors(f"{path}.{name}", weights)
            setattr(self, name, tensors)
            found.add(_format(f"{path}.{name}", tensors)[0])
        if len(found) != 1:
            raise ValueError(
                f"oQh trellis experts {path}: gate_up and down differ in code type"
            )
        self.code = found.pop()
        object.__setattr__(self, "_activation", _activation(experts))
        object.__setattr__(self, "_blocks", {})

    @property
    def offloaded(self) -> bool:
        return getattr(self, "cache", None) is not None

    def can_overlap(self, shape, top_k) -> bool:
        return False

    def kernels(self, top_k: int) -> moe.MoEBlock:
        """The expert launcher for ``top_k`` routes per row, built once."""
        block = self._blocks.get(top_k)
        if block is None:
            block = _expert_block(
                self, self.code, self.code, top_k, activation=self._activation
            )
            self._blocks[top_k] = block
        return block

    def __call__(self, x, indices, scores=None, weighted_sum=False):
        block = self.kernels(indices.shape[-1])
        if scores is not None and weighted_sum:
            return block(x, indices, scores)
        return block.slots(x, indices)

    def unreduced(self, x, indices, weights, sorted_rows=False):
        """Each selected expert's output and its weight, as the Inkling 2 MoE
        block reads them before their sum."""
        z = self(x, indices)
        return (z, weights, None) if sorted_rows else (z, weights)


def fold_shared(
    experts: TrellisExperts, shared: tuple, top_k: int
) -> moe.MoEBlock | None:
    """``experts`` plus an ungated shared expert in the same launches.

    ``shared`` holds the shared expert's gate, up and down TrellisLinear
    projections; the expert uses the routed activation. None when the shared
    expert is wider than one routed expert. The block serves
    ``(x, indices, scores)`` like ``experts`` with ``weighted_sum``, with the
    shared expert's output added. Raises ValueError for a shared expert that
    is not trellis coded on one code with the routed gate_up input signs, which
    the oQh writer never produces.
    """
    gate, up, down = shared
    routed_gu, routed_dn = experts["gate_up_proj"], experts["down_proj"]
    hidden = routed_gu["tq_isign"].size * 32
    inter = routed_dn["tq_isign"].shape[-2] * routed_dn["tq_isign"].shape[-1] * 32
    if not all(isinstance(m, TrellisLinear) for m in shared):
        raise ValueError(
            "oQh trellis experts have a shared expert that is not trellis coded"
        )
    if gate["tq_words"].shape[0] != inter:
        return None
    if len({m.code for m in shared}) > 1 or not mx.array_equal(
        gate["tq_isign"], routed_gu["tq_isign"]
    ):
        raise ValueError(
            f"oQh shared expert codes {gate.code}/{up.code}/{down.code} differ or its "
            "input signs are not the routed experts'; rebuild the checkpoint with "
            "this oMLX"
        )
    gate_up = bank([gate, up], "shared.gate_up")
    if gate_up is None:
        raise ValueError(
            "oQh shared expert gate and up share a stack with other matrices"
        )
    # Invariant: MoEBlock weights the shared slot by sigmoid(x . 0) = 1/2 exactly,
    # - so doubled down row scales give the ungated expert bit for bit.
    folded = moe.Shared(
        gate_up["tq_words"].reshape(-1),
        gate_up["tq_rscale"],
        gate_up["tq_osign"].reshape(-1),
        down["tq_words"].reshape(-1),
        down["tq_rscale"] * 2,
        down["tq_osign"].reshape(-1),
        down["tq_isign"].reshape(-1),
        mx.zeros((1, hidden), dtype=mx.bfloat16),
    )
    return _expert_block(
        experts, experts.code, down.code, top_k, folded, experts._activation
    )


class _ResidualLayer:
    def __call__(self, x, mask=None, cache=None, *, n_confirmed=0, **attention):
        normed = self.input_layernorm(x)
        if not self.is_linear:
            r = self.self_attn(normed, mask=mask, cache=cache, **attention)
        elif n_confirmed:
            r = self.linear_attn(normed, mask, cache, n_confirmed=n_confirmed)
        else:
            r = self.linear_attn(normed, mask, cache)
        h = x + r
        return self.mlp(self.post_attention_layernorm(h), residual=h)


def swap_modules(model: nn.Module, weights: dict) -> int:
    """Replace the modules whose tensors are trellis coded before the weights load."""
    paths = [k[: -len(WORDS)] for k in weights if k.endswith(WORDS)]
    modules = dict(model.named_modules())
    swapped, owned = {}, set()
    for path in sorted(p[: -len(_GATE_UP)] for p in paths if p.endswith(_GATE_UP)):
        parent = path.rpartition(".")[0]
        if path in owned:
            continue
        if modules.get(path) is None:
            raise ValueError(f"oQh trellis experts {path} have no matching module")
        if f"{parent}.shared_expert{_GATE_UP}{WORDS}" in weights:
            swapped[parent] = TrellisMoE(modules[parent], parent, weights)
            owned.update(f"{parent}.{name}" for name in _MOE_PATHS)
            owned.update((f"{parent}.switch_mlp", f"{parent}.shared_expert"))
        else:
            swapped[path] = TrellisExperts(modules[path], path, weights)
            owned.update(f"{path}.{name}" for name in ("gate_up_proj", "down_proj"))
    for path in paths:
        if path in owned:
            continue
        if not isinstance(modules.get(path), nn.Linear):
            raise ValueError(f"oQh trellis tensor {path} has no matching linear")
        swapped[path] = TrellisLinear(path, weights)
    model.update_modules(tree_unflatten(list(swapped.items())))
    return len(swapped)


def _verify_feed_forward(original):
    @functools.wraps(original)
    def feed_forward(self, module, x):
        if isinstance(module, TrellisMoE):
            return module(x)
        return original(self, module, x)

    feed_forward._omlx_trellis = True
    return feed_forward


def _stack(siblings: list[TrellisLinear]) -> None:
    first = siblings[0]
    if len(siblings) > 4 or any(
        (m.code, m.rot_in) != (first.code, first.rot_in) for m in siblings
    ):
        return
    words = mx.concatenate([m["tq_words"] for m in siblings])
    rscale = mx.concatenate([m["tq_rscale"] for m in siblings])
    osign = mx.concatenate([m["tq_osign"] for m in siblings])
    mx.eval(words, rscale, osign)
    ns = [m["tq_words"].shape[0] for m in siblings]
    start = 0
    for m, n in zip(siblings, ns):
        m.tq_words = words[start : start + n]
        m.tq_rscale = rscale[start : start + n]
        m.tq_osign = osign[start // _ROT_OUT : (start + n) // _ROT_OUT]
        mx.eval(m.tq_words, m.tq_rscale, m.tq_osign)
        start += n
    isign = first["tq_isign"]
    decode = gemv.GroupDecode(
        first.code,
        start,
        isign.size * 32,
        words,
        gemv.row_scales(rscale, first.rot_in, _ROT_OUT),
        isign.reshape(-1),
        osign.reshape(-1),
        first.rot_in,
        tuple(ns),
    )
    group = _Group(decode)
    for index, m in enumerate(siblings):
        object.__setattr__(m, "_group", (group, index))


def bank(siblings: list[TrellisLinear], path: str) -> TrellisLinear | None:
    """One TrellisLinear over the rows of ``siblings`` in order.

    None when their code or input signs differ, or when a stack
    ``install`` built holds other matrices too. The siblings keep views of the
    bank's tensors and leave their stack, so the weights stay stored once.
    """
    first = siblings[0]
    groups = {id(m._group[0]): m._group[0] for m in siblings if m._group is not None}
    if (
        any(
            m.code != first.code or not mx.array_equal(m["tq_isign"], first["tq_isign"])
            for m in siblings
        )
        or len(groups) > 1
        or any(
            len(g.launch.parts) != len(siblings) or m._group is None
            for g in groups.values()
            for m in siblings
        )
    ):
        return None
    tensors = {
        f"{path}.{name}": mx.concatenate([m[name] for m in siblings])
        for name in ("tq_words", "tq_rscale", "tq_osign")
    }
    tensors[f"{path}.tq_isign"] = first["tq_isign"]
    mx.eval(tensors)
    out = TrellisLinear(path, tensors)
    if first._input_key is not None:
        object.__setattr__(out, "_input_key", first._input_key)
    start = 0
    for m in siblings:
        n = m["tq_words"].shape[0]
        m.tq_words = out.tq_words[start : start + n]
        m.tq_rscale = out.tq_rscale[start : start + n]
        m.tq_osign = out.tq_osign[start // _ROT_OUT : (start + n) // _ROT_OUT]
        mx.eval(m.tq_words, m.tq_rscale, m.tq_osign)
        object.__setattr__(m, "_kernels", None)
        object.__setattr__(m, "_group", None)
        object.__setattr__(m, "_nax", None)
        start += n
    return out


def install(model: nn.Module) -> int:
    """Build the trellis launchers and fold the residual into the MoE combine.

    Decoder layers whose MoE block is trellis coded pass the residual to it.
    Returns the number of such layers.
    """
    count = 0
    groups: dict[bytes, list[TrellisLinear]] = {}
    for _, module in model.named_modules():
        if isinstance(module, TrellisLinear):
            sign = module["tq_isign"]
            groups.setdefault(
                bytes(memoryview(sign)) + bytes(str(sign.shape), "ascii"), []
            ).append(module)
    for siblings in (g for g in groups.values() if len(g) > 1):
        key = next(_KEYS)
        for module in siblings:
            object.__setattr__(module, "_input_key", key)
        if len(siblings) <= 4:
            by_code: dict[str, list[TrellisLinear]] = {}
            for module in siblings:
                by_code.setdefault(module.code, []).append(module)
            for sub in by_code.values():
                if len(sub) > 1:
                    _stack(sub)
    for _, module in model.named_modules():
        if isinstance(module.get("in_proj_qkv"), TrellisLinear):
            _pair_rows(module)
    for _, module in model.named_modules():
        if isinstance(module, TrellisLinear):
            module.kernels()
        elif isinstance(module, TrellisMoE):
            module._shared_expert()
        elif (
            "input_layernorm" in module
            and hasattr(module, "is_linear")
            and isinstance(module.get("mlp"), TrellisMoE)
        ):
            _rebase(module, _ResidualLayer)
            count += 1
    language = getattr(model, "language_model", model)
    if type(language) is LanguageModel:
        language._omlx_mtp_row_exact_verify = True
    verifier = Qwen3_5BatchInvariantForward
    if not getattr(verifier.__call__, "_omlx_oqh", False):
        verifier.__call__ = _exact_forward(verifier.__call__)
    if not getattr(verifier._feed_forward, "_omlx_trellis", False):
        verifier._feed_forward = _verify_feed_forward(verifier._feed_forward)
    return count
