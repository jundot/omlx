# SPDX-License-Identifier: MIT
"""Recurrent-depth looping, WorkspaceEntry, LoopCD-Hidden, and side LoRA for DeepSeek-V4.1.

Clean-room runtime module owning all loop data types, fail-closed export
loading (both ``sushi-dsv41-loop-v1`` and trainer ``loop/loop_config.json``
layouts), geometry/layout validation, visit scheduling, and FP32 math ops.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import mlx.core as mx

ENTRY_EPS: float = 1e-6
MAX_DEPTH: int = 8
MAX_CD_OMEGA: float = 4.0
MAX_RANK: int = 128

LOOP_FORMAT: str = "sushi-dsv41-loop-v1"
ADAPTER_FORMAT_BASE: str = "exl3-mlx-deepseek-short-text-v1"
ADAPTER_FORMAT_WIDE: str = "exl3-mlx-deepseek-short-text-v1-wide1"
ENGINE_SEMANTICS: str = "deepseek-v41-sparse-prefill-v4-grouped-vjp-nested-attention"

_MAX_JSON_BYTES: int = 16 << 20
_MAX_HEADER_BYTES: int = 64 << 20
_SHA_CHUNK_BYTES: int = 4 << 20

_SUPPORTED_TARGETS: frozenset[str] = frozenset(
    {
        "wq_a",
        "wq_b",
        "wkv",
        "wo_a",
        "wo_b",
        "shexp_w1",
        "shexp_w2",
        "shexp_w3",
    }
)
_ROUTED_TARGETS: frozenset[str] = frozenset({"rexp_w1", "rexp_w2", "rexp_w3"})
_TARGET_TO_SITE: dict[str, str] = {
    "wq_a": "q",
    "wkv": "kv",
    "wq_b": "qb",
    "wo_a": "oa",
    "wo_b": "o",
    "shexp_w1": "sh1",
    "shexp_w3": "sh3",
    "shexp_w2": "sh2",
}


class LoopError(ValueError):
    """Fail-closed refusal for invalid DeepSeek-V4.1 loop exports or layouts."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_finite_float(value: Any) -> float | None:
    """Convert a strict int/float to finite float, returning None on overflow/non-finite."""
    if not _is_strict_number(value):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) else None


def _parse_f32_positive(value: Any, label: str) -> float:
    """Validate that ``value`` is strictly positive and finite in IEEE-754 float32."""
    fval = _to_finite_float(value)
    if fval is None or fval <= 0.0:
        raise LoopError(f"{label}: must be a positive finite float32, got {value!r}")
    try:
        packed = struct.unpack("<f", struct.pack("<f", fval))[0]
    except OverflowError as exc:
        raise LoopError(f"{label}: value {value!r} overflows float32 range") from exc
    if not math.isfinite(packed) or packed <= 0.0:
        raise LoopError(f"{label}: value {value!r} underflows float32 to zero")
    return fval


def _loads_no_duplicates(raw: str, label: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise LoopError(f"{label}: duplicate JSON key {k!r}")
            obj[k] = v
        return obj

    try:
        return json.loads(raw, object_pairs_hook=_hook)
    except LoopError:
        raise
    except Exception as exc:
        raise LoopError(f"{label}: malformed JSON ({exc})") from exc


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise LoopError(f"{label}: file not found: {path}")
    size = path.stat().st_size
    if size > _MAX_JSON_BYTES:
        raise LoopError(f"{label}: JSON exceeds {_MAX_JSON_BYTES} bytes")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LoopError(f"{label}: invalid UTF-8") from exc
    data = _loads_no_duplicates(raw_text, label)
    if not isinstance(data, dict):
        raise LoopError(f"{label}: expected JSON object")
    return data


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_SHA_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _parse_hex_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise LoopError(f"{label}: invalid sha256 hex digest")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise LoopError(f"{label}: invalid sha256 hex digest") from exc
    return value.lower()


def _read_safetensors_header(path: Path, label: str) -> tuple[dict[str, Any], int]:
    """Parse and validate a safetensors header without reading tensor payloads."""
    if not path.is_file():
        raise LoopError(f"{label}: missing safetensors file: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise LoopError(f"{label}: truncated safetensors file")
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len > _MAX_HEADER_BYTES or 8 + hdr_len > file_size:
            raise LoopError(f"{label}: invalid safetensors header length")
        try:
            hdr_raw = f.read(hdr_len).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LoopError(f"{label}: invalid UTF-8") from exc
    header = _loads_no_duplicates(hdr_raw, label)
    if not isinstance(header, dict):
        raise LoopError(f"{label}: safetensors header must be a JSON object")
    data_len = file_size - (8 + hdr_len)
    return header, data_len


def _validate_safetensors_layout(
    header: dict[str, Any],
    data_len: int,
    expected_shapes: dict[str, tuple[int, ...]],
    label: str,
) -> int:
    """Validate exact key set, F32 dtype, exact shapes, and non-overlapping offsets."""
    actual_keys = {k for k in header if k != "__metadata__"}
    expected_keys = set(expected_shapes.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)[:4]
        extra = sorted(actual_keys - expected_keys)[:4]
        raise LoopError(f"{label}: key set mismatch (missing={missing}, extra={extra})")

    spans: list[tuple[int, int]] = []
    total_bytes = 0
    for key, exp_shape in expected_shapes.items():
        meta = header[key]
        if not isinstance(meta, dict):
            raise LoopError(f"{label}: malformed header entry for {key!r}")
        if meta.get("dtype") != "F32":
            raise LoopError(
                f"{label}: tensor {key!r} dtype must be F32, got {meta.get('dtype')!r}"
            )
        shape = meta.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != len(exp_shape)
            or any(not _is_strict_int(d) for d in shape)
            or tuple(shape) != exp_shape
        ):
            raise LoopError(
                f"{label}: tensor {key!r} shape {shape!r} != expected {list(exp_shape)!r}"
            )
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_strict_int(x) for x in offsets)
        ):
            raise LoopError(f"{label}: invalid data_offsets for {key!r}")
        lo, hi = offsets
        n_elems = 1
        for d in exp_shape:
            n_elems *= d
        n_bytes = n_elems * 4
        if lo < 0 or hi < lo or hi > data_len or (hi - lo) != n_bytes:
            raise LoopError(f"{label}: out-of-bounds or sized data_offsets for {key!r}")
        spans.append((lo, hi))
        total_bytes += n_bytes

    spans.sort()
    prev_end = 0
    for lo, hi in spans:
        if lo < prev_end:
            raise LoopError(f"{label}: overlapping tensor data_offsets")
        prev_end = hi
    return total_bytes


def _load_checked_f32_tensors(
    path: Path,
    expected_shapes: dict[str, tuple[int, ...]],
    label: str,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, mx.array], str, int]:
    """Fail-closed load of F32 tensors: sha256, exact keys, shapes, F32, finiteness."""
    header, data_len = _read_safetensors_header(path, label)
    total_bytes = _validate_safetensors_layout(header, data_len, expected_shapes, label)
    actual_sha = _sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise LoopError(
            f"{label}: sha256 checksum mismatch "
            f"(expected {expected_sha256}, got {actual_sha})"
        )

    loaded = mx.load(str(path))
    if not isinstance(loaded, dict):
        raise LoopError(f"{label}: mx.load did not return a tensor mapping")
    if set(loaded.keys()) != set(expected_shapes.keys()):
        raise LoopError(f"{label}: loaded key set mismatch")

    finite_flags = []
    for key, exp_shape in expected_shapes.items():
        arr = loaded[key]
        if arr.dtype != mx.float32:
            raise LoopError(f"{label}: loaded tensor {key!r} is not float32")
        if tuple(arr.shape) != exp_shape:
            raise LoopError(f"{label}: loaded tensor {key!r} shape mismatch")
        finite_flags.append(mx.all(mx.isfinite(arr)))

    if finite_flags:
        all_finite = mx.all(mx.stack(finite_flags))
        mx.eval(all_finite)
        if not bool(all_finite.item()):
            for key, arr in loaded.items():
                if not bool(mx.all(mx.isfinite(arr)).item()):
                    raise LoopError(
                        f"{label}: tensor {key!r} contains non-finite value (NaN/Inf)"
                    )
            raise LoopError(f"{label}: tensor contains non-finite value (NaN/Inf)")

    return loaded, actual_sha, total_bytes


def _is_power_of_two_fold_scale(scale: float) -> bool:
    """True iff ``scale`` is an exact power of two eligible for exponent-only folding."""
    if scale == 1.0:
        return True
    if not math.isfinite(scale) or scale <= 0.0:
        return False
    mantissa, exp = math.frexp(scale)
    return mantissa == 0.5 and abs(exp) <= 20


def _can_fold_power_of_two_scale(scale: float, b: mx.array) -> bool:
    """True iff folding ``scale`` into ``b`` is IEEE-754 float32 bit-exact.

    Multiplying by an exact power of two shifts only the IEEE-754 exponent
    without changing mantissa bits or rounding, provided no non-zero entry
    approaches subnormal underflow or overflow.
    """
    if scale == 1.0:
        return True
    if not _is_power_of_two_fold_scale(scale):
        return False
    abs_b = mx.abs(b)
    max_b = mx.max(abs_b)
    min_nz = mx.min(mx.where(abs_b > 0, abs_b, mx.array(1.0, mx.float32)))
    mx.eval(max_b, min_nz)
    return float(max_b.item()) < 1e25 and float(min_nz.item()) > 1e-25


# ── Immutable data types ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class LoopSpec:
    """Validated metadata describing a DeepSeek-V4.1 recurrent-depth export."""

    core: range
    passes: int
    entry_rank: int
    hidden: int
    hc_mult: int
    lora_rank: int
    lora_scale: float
    lora_round: Literal["trainer", "sushi"]
    control: bool
    digest: str
    resident_bytes: int = 0


@dataclass(frozen=True)
class EntryWeights:
    """FP32 WorkspaceEntry parameters for one recurrent pass slot."""

    gs: mx.array
    gm: mx.array
    a: mx.array
    b: mx.array
    is_zero: bool
    tanh_gs: mx.array | None = None

    @classmethod
    def create(
        cls,
        gs: mx.array,
        gm: mx.array,
        a: mx.array,
        b: mx.array,
        *,
        is_zero: bool | None = None,
    ) -> EntryWeights:
        gs_c = mx.contiguous(gs.astype(mx.float32))
        gm_c = mx.contiguous(gm.astype(mx.float32))
        a_c = mx.contiguous(a.astype(mx.float32))
        b_c = mx.contiguous(b.astype(mx.float32))
        if is_zero is None:
            nz = mx.any(gs_c != 0) | mx.any(gm_c != 0)
            mx.eval(nz)
            is_zero = not bool(nz.item())
        tanh_gs = None if is_zero else mx.contiguous(mx.tanh(gs_c))
        if tanh_gs is not None:
            mx.eval(gs_c, gm_c, a_c, b_c, tanh_gs)
        else:
            mx.eval(gs_c, gm_c, a_c, b_c)
        return cls(
            gs=gs_c,
            gm=gm_c,
            a=a_c,
            b=b_c,
            is_zero=bool(is_zero),
            tanh_gs=tanh_gs,
        )


@dataclass(frozen=True)
class LoraPair:
    """FP32 low-rank side-branch factors for one projection site.

    Standard sites hold ``a: [in, r]``, ``b: [r, out]``.
    Grouped ``wo_a`` holds ``a: [o_groups, group_in, r]``, ``b: [o_groups, r, o_lora]``.
    """

    a: mx.array
    b: mx.array
    scale: float
    round: Literal["trainer", "sushi"]
    b_scaled: mx.array | None = None
    scale_arr: mx.array | None = None

    @classmethod
    def create(
        cls,
        a: mx.array,
        b: mx.array,
        scale: float,
        round_mode: Literal["trainer", "sushi"],
        *,
        can_fold: bool | None = None,
        eval_now: bool = True,
    ) -> LoraPair:
        if round_mode not in ("trainer", "sushi"):
            raise LoopError(f"unsupported lora_round {round_mode!r}")
        a_c = mx.contiguous(a.astype(mx.float32))
        b_c = mx.contiguous(b.astype(mx.float32))
        b_scaled: mx.array | None = None
        scale_arr: mx.array | None = None
        if scale == 1.0:
            b_scaled = b_c
        else:
            fold = (
                can_fold
                if can_fold is not None
                else _can_fold_power_of_two_scale(scale, b_c)
            )
            if fold:
                b_scaled = mx.contiguous(b_c * mx.array(float(scale), mx.float32))
            else:
                scale_arr = mx.array(float(scale), mx.float32)
        if eval_now:
            to_eval = [a_c, b_c]
            if b_scaled is not None and b_scaled is not b_c:
                to_eval.append(b_scaled)
            if scale_arr is not None:
                to_eval.append(scale_arr)
            mx.eval(*to_eval)
        return cls(
            a=a_c,
            b=b_c,
            scale=float(scale),
            round=round_mode,
            b_scaled=b_scaled,
            scale_arr=scale_arr,
        )


@dataclass(frozen=True)
class SideAdapter:
    """Pass-scoped LoRA side branches for one decoder layer (None sites stay stock)."""

    q: LoraPair | None = None
    kv: LoraPair | None = None
    qb: LoraPair | None = None
    oa: LoraPair | None = None
    o: LoraPair | None = None
    sh1: LoraPair | None = None
    sh3: LoraPair | None = None
    sh2: LoraPair | None = None
    has_attn_in: bool = field(init=False)
    has_out: bool = field(init=False)
    has_shared: bool = field(init=False)
    is_empty: bool = field(init=False)

    def __post_init__(self) -> None:
        has_attn_in = self.q is not None or self.kv is not None
        has_out = self.oa is not None or self.o is not None
        has_shared = (
            self.sh1 is not None or self.sh3 is not None or self.sh2 is not None
        )
        is_empty = not (has_attn_in or self.qb is not None or has_out or has_shared)
        object.__setattr__(self, "has_attn_in", has_attn_in)
        object.__setattr__(self, "has_out", has_out)
        object.__setattr__(self, "has_shared", has_shared)
        object.__setattr__(self, "is_empty", is_empty)


class Visit(NamedTuple):
    """One scheduled layer execution in the recurrent forward pass."""

    layer: int
    q: int
    cache_slot: int
    adapter: SideAdapter | None


@dataclass(frozen=True)
class LoopPlan:
    """Immutable execution plan attached to a DeepSeek-V4.1 LanguageModel."""

    spec: LoopSpec
    depth: int
    cd_omega: float
    cd_ref: Literal["prev", "first"]
    entries: tuple[EntryWeights, ...]
    core: Mapping[int, SideAdapter]
    coda: Mapping[int, SideAdapter]
    cd_omega_arr: mx.array | None = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            object.__setattr__(self, "entries", tuple(self.entries))
        if not isinstance(self.core, MappingProxyType):
            object.__setattr__(self, "core", MappingProxyType(dict(self.core)))
        if not isinstance(self.coda, MappingProxyType):
            object.__setattr__(self, "coda", MappingProxyType(dict(self.coda)))
        if self.cd_omega > 0.0:
            omega_arr = mx.array(float(self.cd_omega), mx.float32)
            mx.eval(omega_arr)
        else:
            omega_arr = None
        object.__setattr__(self, "cd_omega_arr", omega_arr)

    def is_active(self) -> bool:
        """Whether this plan changes execution relative to stock T=1."""
        return self.depth > 1 or self.spec.control

    def extra_caches(self) -> int:
        """Number of per-pass window-only caches appended after backbone layers."""
        return (self.depth - 1) * len(self.spec.core)

    def entry_for_pass(self, q: int) -> EntryWeights:
        """Return pass q's WorkspaceEntry weights, clamping q >= passes to passes - 1."""
        if q < 1:
            raise ValueError(f"pass index q must be >= 1, got {q}")
        slot = min(q, self.spec.passes - 1)
        return self.entries[slot - 1]

    def cd_ref_pass(self) -> int | None:
        """Core pass index (0-based) used as LoopCD reference, or None when off."""
        if self.cd_omega == 0.0 or self.depth < 2:
            return None
        return 0 if self.cd_ref == "first" else self.depth - 2

    def cd_armed(self) -> bool:
        return self.cd_ref_pass() is not None

    def visits(self, n_layers: int, start_idx: int = 0) -> tuple[Visit, ...]:
        """Return the ordered layer visit schedule for ``[start_idx, n_layers)``."""
        cs, ce = self.spec.core.start, self.spec.core.stop
        if start_idx > cs or ce > n_layers:
            raise LoopError(
                f"core [{cs}, {ce}) is not contained in stage [{start_idx}, {n_layers})"
            )
        stage_len = n_layers - start_idx
        core_len = ce - cs
        schedule: list[Visit] = []

        # Prelude: layers [start_idx, core_start), always unadapted.
        for layer in range(start_idx, cs):
            schedule.append(Visit(layer, 0, layer - start_idx, None))

        # Core: layers [core_start, core_end), executed `depth` passes.
        for q in range(self.depth):
            lora_on = (q >= 1) or self.spec.control
            for offset, layer in enumerate(range(cs, ce)):
                cache_slot = (
                    layer - start_idx
                    if q == 0
                    else stage_len + (q - 1) * core_len + offset
                )
                adapter = self.core.get(layer) if lora_on else None
                schedule.append(Visit(layer, q, cache_slot, adapter))

        # Coda: layers [core_end, n_layers), adapted iff T > 1 or control.
        coda_on = (self.depth > 1) or self.spec.control
        for layer in range(ce, n_layers):
            adapter = self.coda.get(layer) if coda_on else None
            schedule.append(Visit(layer, 0, layer - start_idx, adapter))

        return tuple(schedule)

    def cache_revision(self) -> str:
        """Prefix/SSD cache namespace revision tag for this loop configuration."""
        base = f"loop-{self.spec.digest[:16]}-T{self.depth}"
        if self.cd_armed():
            omega_bits = struct.unpack("<I", struct.pack("<f", float(self.cd_omega)))[0]
            return f"{base}-cd{omega_bits:08x}{self.cd_ref}"
        return base


# ── Compiled FP32 math ops ───────────────────────────────────────────────────


def _run_exact_rows(
    fn, tensors: tuple[mx.array, ...], axis: int, *extra: Any
) -> mx.array:
    nd = tensors[0].ndim
    norm_axis = axis if axis >= 0 else nd + axis
    n = tensors[0].shape[norm_axis]
    if n <= 1:
        return fn(*tensors, *extra)
    prefix = (slice(None),) * norm_axis
    parts = [
        fn(*(t[(*prefix, slice(r, r + 1))] for t in tensors), *extra) for r in range(n)
    ]
    return mx.concatenate(parts, axis=norm_axis)


@mx.compile
def _entry_apply_compiled(
    anchor: mx.array,
    prev: mx.array,
    tanh_gs: mx.array,
    gm: mx.array,
    a: mx.array,
    b: mx.array,
) -> mx.array:
    af = anchor.astype(mx.float32)
    sf = prev.astype(mx.float32)
    rms_af = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + ENTRY_EPS)
    rms_sf = mx.sqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + ENTRY_EPS)
    ns = sf / rms_sf
    na = af / rms_af
    rms_ns = mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True) + ENTRY_EPS)
    s_hat = ns * (rms_af / rms_ns)
    pair = mx.concatenate([ns, na], axis=-1)
    delta = (pair @ a) @ b
    out = af + tanh_gs * (s_hat - af) + gm * delta
    return out.astype(anchor.dtype)


def entry_apply(
    anchor: mx.array,
    prev: mx.array,
    weights: EntryWeights,
    *,
    exact_rows: bool = False,
) -> mx.array:
    """WorkspaceEntry residual mix per (row, stream) in FP32, rounded once.

    Accepts ``[L, hc, D]`` or ``[B, L, hc, D]``. Zero gates return ``anchor``
    bit-for-bit without launching kernels.
    """
    if anchor.shape != prev.shape:
        raise ValueError(f"anchor shape {anchor.shape} != prev shape {prev.shape}")
    if anchor.ndim not in (3, 4):
        raise ValueError(
            f"expected 3D or 4D hyper-connection stream, got {anchor.shape}"
        )
    if weights.is_zero:
        return anchor
    tanh_gs = weights.tanh_gs if weights.tanh_gs is not None else mx.tanh(weights.gs)
    if exact_rows and anchor.shape[-3] > 1:
        return _run_exact_rows(
            _entry_apply_compiled,
            (anchor, prev),
            -3,
            tanh_gs,
            weights.gm,
            weights.a,
            weights.b,
        )
    return _entry_apply_compiled(
        anchor, prev, tanh_gs, weights.gm, weights.a, weights.b
    )


@mx.compile
def _loop_cd_compiled(
    final: mx.array,
    ref: mx.array,
    omega: mx.array,
) -> mx.array:
    mf = final.astype(mx.float32)
    rf = ref.astype(mx.float32)
    pushed = mf + omega * (mf - rf)
    rms_mf = mx.sqrt(mx.mean(mf * mf, axis=-1, keepdims=True) + ENTRY_EPS)
    rms_p = mx.sqrt(mx.mean(pushed * pushed, axis=-1, keepdims=True) + ENTRY_EPS)
    return (pushed * (rms_mf / rms_p)).astype(final.dtype)


def loop_cd(
    final: mx.array,
    ref: mx.array,
    omega: float,
    *,
    exact_rows: bool = False,
    omega_arr: mx.array | None = None,
) -> mx.array:
    """LoopCD-Hidden extrapolation in FP32 with per-(row, stream) RMS matching."""
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")
    if final.ndim not in (3, 4):
        raise ValueError(
            f"expected 3D or 4D hyper-connection stream, got {final.shape}"
        )
    omega_f = _to_finite_float(omega)
    if omega_f is None or omega_f < 0.0:
        raise ValueError(f"loop_cd omega must be finite and >= 0, got {omega!r}")
    if omega_f == 0.0:
        return final
    resolved_omega = (
        omega_arr if omega_arr is not None else mx.array(omega_f, mx.float32)
    )
    if exact_rows and final.shape[-3] > 1:
        return _run_exact_rows(_loop_cd_compiled, (final, ref), -3, resolved_omega)
    return _loop_cd_compiled(final, ref, resolved_omega)


def _lora_delta_2d(
    x: mx.array,
    a: mx.array,
    b: mx.array,
    scale_arr: mx.array | None,
) -> mx.array:
    z = (x.astype(mx.float32) @ a) @ b
    return z if scale_arr is None else z * scale_arr


def _lora_delta_grouped(
    x: mx.array,
    a: mx.array,
    b: mx.array,
    scale_arr: mx.array | None,
) -> mx.array:
    # Single vectorized 3D matmul over all output groups:
    # [..., L, G, in] -> [..., G, L, in] @ [G, in, r] @ [G, r, out] -> [..., L, G, out]
    xt = mx.swapaxes(x.astype(mx.float32), -3, -2)
    z = mx.swapaxes((xt @ a) @ b, -3, -2)
    return z if scale_arr is None else z * scale_arr


def apply_lora(
    x: mx.array,
    y: mx.array,
    pair: LoraPair,
    *,
    exact_rows: bool = False,
) -> mx.array:
    """Add FP32 side-branch LoRA delta on unquantized ``x`` onto base output ``y``.

    Supports both standard 2D projections (``a: [in, r]``, ``b: [r, out]``) and
    grouped ``wo_a`` projections (``a: [G, in, r]``, ``b: [G, r, out]``), under
    both ``trainer`` rounding (single round) and ``sushi`` rounding (separate
    round before add).
    """
    if pair.b_scaled is not None:
        b = pair.b_scaled
        scale_arr = None
    else:
        b = pair.b
        scale_arr = (
            pair.scale_arr
            if pair.scale_arr is not None
            else mx.array(pair.scale, mx.float32)
        )

    if pair.a.ndim == 3:
        if exact_rows and x.shape[-3] > 1:
            delta = _run_exact_rows(_lora_delta_grouped, (x,), -3, pair.a, b, scale_arr)
        else:
            delta = _lora_delta_grouped(x, pair.a, b, scale_arr)
    else:
        if exact_rows and x.shape[-2] > 1:
            delta = _run_exact_rows(_lora_delta_2d, (x,), -2, pair.a, b, scale_arr)
        else:
            delta = _lora_delta_2d(x, pair.a, b, scale_arr)

    if pair.round == "trainer":
        return (y.astype(mx.float32) + delta).astype(y.dtype)
    return y + delta.astype(y.dtype)


# ── Geometry & validation ────────────────────────────────────────────────────


def _expected_site_shapes(
    config: Any, rank: int
) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    q_out = config.n_heads * config.head_dim
    gin = q_out // config.o_groups
    o_in = config.o_groups * config.o_lora_rank
    return {
        "wq_a": ((config.dim, rank), (rank, config.q_lora_rank)),
        "wkv": ((config.dim, rank), (rank, config.head_dim)),
        "wq_b": ((config.q_lora_rank, rank), (rank, q_out)),
        "wo_a": ((gin, rank), (rank, config.o_lora_rank)),
        "wo_b": ((o_in, rank), (rank, config.dim)),
        "shexp_w1": ((config.dim, rank), (rank, config.moe_inter_dim)),
        "shexp_w3": ((config.dim, rank), (rank, config.moe_inter_dim)),
        "shexp_w2": ((config.moe_inter_dim, rank), (rank, config.dim)),
    }


def validate(
    config: Any,
    spec: LoopSpec,
    stage: Sequence[tuple[int, Any]] | range | tuple[int, int] | None = None,
    *,
    depth: int | None = None,
    cd_omega: float = 0.0,
    cd_ref: str = "prev",
    tensor_parallel: bool = False,
) -> None:
    """Fail-closed validation of a loop specification against a V4.1 model and stage.

    Depth extrapolation (``spec.passes < depth <= MAX_DEPTH``) is supported for
    non-control exports: pass indices ``q >= spec.passes`` reuse the last trained
    WorkspaceEntry slot (``spec.passes - 1``) via :meth:`LoopPlan.entry_for_pass`.
    """
    if spec.hidden != config.dim or spec.hc_mult != config.hc_mult:
        raise LoopError(
            f"loop geometry mismatch: export (dim={spec.hidden}, hc={spec.hc_mult}) "
            f"!= model (dim={config.dim}, hc={config.hc_mult})"
        )
    cs, ce = spec.core.start, spec.core.stop
    if spec.core.step != 1 or cs < 0 or cs >= ce or ce > config.n_layers:
        raise LoopError(
            f"loop core [{cs}, {ce}) invalid for {config.n_layers}-layer model"
        )
    if not _is_strict_int(spec.passes) or not 2 <= spec.passes <= MAX_DEPTH:
        raise LoopError(f"loop passes must be in 2..{MAX_DEPTH}, got {spec.passes!r}")

    eff_depth = (1 if spec.control else spec.passes) if depth is None else depth
    if not _is_strict_int(eff_depth) or not 1 <= eff_depth <= MAX_DEPTH:
        raise LoopError(
            f"loop_depth must be an int in 1..{MAX_DEPTH}, got {eff_depth!r}"
        )
    if spec.control and eff_depth > 1:
        raise LoopError("control loop export only supports loop_depth=1")
    omega_f = _to_finite_float(cd_omega)
    if omega_f is None or not 0.0 <= omega_f <= MAX_CD_OMEGA:
        raise LoopError(
            f"loopcd_omega must be finite in [0, {MAX_CD_OMEGA}], got {cd_omega!r}"
        )
    if omega_f > 0.0 and struct.unpack("<f", struct.pack("<f", omega_f))[0] == 0.0:
        raise LoopError(
            f"loopcd_omega {cd_omega!r} underflows float32 to zero; use 0.0 to disable"
        )
    if cd_ref not in ("prev", "first"):
        raise LoopError(f"loopcd_ref must be 'prev' or 'first', got {cd_ref!r}")
    if omega_f > 0.0 and eff_depth < 2:
        raise LoopError("LoopCD requires loop_depth >= 2")

    # Core layers must lie strictly past the CED midpoint and be pure ratio-1 consumers.
    ced_mid = config.n_layers // 2
    if cs <= ced_mid:
        raise LoopError(
            f"loop core_start ({cs}) must be strictly after CED midpoint ({ced_mid})"
        )

    kv_sources = set(config.kv_source_layers)
    for lid in range(cs, ce):
        if config.compress_ratios[lid] != 1:
            raise LoopError(
                f"loop core layer {lid} must have compress_ratio=1, "
                f"got {config.compress_ratios[lid]}"
            )
        if lid in kv_sources:
            raise LoopError(f"loop core layer {lid} cannot be a KV source layer")

    if config.candidate_source_layer >= cs:
        raise LoopError(
            f"candidate_source_layer ({config.candidate_source_layer}) "
            f"must precede loop core_start ({cs})"
        )

    for lid in config.engram_layer_ids:
        if cs <= lid < ce:
            raise LoopError(
                f"Engram layer {lid} cannot sit inside loop core [{cs}, {ce})"
            )

    for lid in config.dspark_target_layer_ids:
        if cs <= lid < ce:
            raise LoopError(
                f"DSpark target tap layer {lid} cannot sit inside loop core [{cs}, {ce})"
            )

    if tensor_parallel:
        raise LoopError("DeepSeek-V4.1 loop does not support tensor-parallel ranks")

    if stage is not None:
        if isinstance(stage, range):
            stage_start, stage_end = stage.start, stage.stop
        elif (
            isinstance(stage, tuple)
            and len(stage) == 2
            and _is_strict_int(stage[0])
            and _is_strict_int(stage[1])
        ):
            stage_start, stage_end = stage
        else:
            items = list(stage)
            if not items:
                raise LoopError("empty pipeline stage cannot host loop core")
            for _, block in items:
                if getattr(block, "_tensor_group", None) is not None:
                    raise LoopError(
                        "DeepSeek-V4.1 loop does not support tensor-parallel ranks"
                    )
            stage_start = int(items[0][0])
            stage_end = int(items[-1][0]) + 1
        if stage_start > cs or stage_end < ce:
            raise LoopError(
                f"loop core [{cs}, {ce}) cannot be split across pipeline stage "
                f"[{stage_start}, {stage_end})"
            )


# ── Export loaders (sushi-dsv41-loop-v1 and trainer loop/loop_config.json) ───


def _build_side_adapters(
    tensors: dict[str, mx.array],
    layers: Sequence[int],
    targets: Sequence[str] | Mapping[int, Sequence[str]],
    *,
    key_prefix_for_layer,
    o_groups: int,
    scale: float,
    round_mode: Literal["trainer", "sushi"],
) -> dict[int, SideAdapter]:
    """Assemble SideAdapter per layer, dropping any site whose B matrix is all zero.

    Uses two batched GPU evaluations across the entire role (one for zero-B and
    power-of-two fold-bound checks, one to materialize prepared arrays) instead of
    synchronizing per site.
    """
    per_layer_targets: dict[int, Sequence[str]] = (
        {int(lid): targets[lid] for lid in layers}
        if isinstance(targets, Mapping)
        else {int(lid): targets for lid in layers}
    )

    b_keys: list[str] = []
    for lid in layers:
        pfx = key_prefix_for_layer(lid)
        for tgt in per_layer_targets[int(lid)]:
            if tgt == "wo_a":
                for g in range(o_groups):
                    b_keys.append(f"{pfx}attn.linears.wo_a.g{g}.lora_b")
            elif tgt.startswith("shexp_"):
                sub = tgt[len("shexp_") :]
                b_keys.append(f"{pfx}ffn.shared_experts.{sub}.lora_b")
            else:
                b_keys.append(f"{pfx}attn.linears.{tgt}.lora_b")

    check_fold = scale != 1.0 and _is_power_of_two_fold_scale(scale)
    nz_arrays: dict[str, mx.array] = {}
    fold_ok_arrays: dict[str, mx.array] = {}
    for k in b_keys:
        tb = tensors[k]
        nz_arrays[k] = mx.any(tb != 0)
        if check_fold:
            abs_b = mx.abs(tb)
            min_nz = mx.min(mx.where(abs_b > 0, abs_b, mx.array(1.0, mx.float32)))
            fold_ok_arrays[k] = (mx.max(abs_b) < 1e25) & (min_nz > 1e-25)

    # Single batched GPU reduction for all zero-B and fold-bound checks.
    all_checks = list(nz_arrays.values()) + list(fold_ok_arrays.values())
    if all_checks:
        mx.eval(*all_checks)
    nonzero = {k: bool(v.item()) for k, v in nz_arrays.items()}
    fold_ok = {k: bool(v.item()) for k, v in fold_ok_arrays.items()}

    adapters: dict[int, SideAdapter] = {}
    to_materialize: list[mx.array] = []
    for lid in layers:
        pfx = key_prefix_for_layer(lid)
        pairs: dict[str, LoraPair] = {}
        for tgt in per_layer_targets[int(lid)]:
            site = _TARGET_TO_SITE[tgt]
            if tgt == "wo_a":
                group_b_keys = [
                    f"{pfx}attn.linears.wo_a.g{g}.lora_b" for g in range(o_groups)
                ]
                if not any(nonzero[k] for k in group_b_keys):
                    continue
                a_stack = mx.stack(
                    [
                        tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"]
                        for g in range(o_groups)
                    ],
                    axis=0,
                )
                b_stack = mx.stack([tensors[k] for k in group_b_keys], axis=0)
                can_fold = (
                    True
                    if scale == 1.0
                    else (
                        all(fold_ok[k] for k in group_b_keys) if check_fold else False
                    )
                )
                pair = LoraPair.create(
                    a_stack,
                    b_stack,
                    scale,
                    round_mode,
                    can_fold=can_fold,
                    eval_now=False,
                )
            else:
                if tgt.startswith("shexp_"):
                    sub = tgt[len("shexp_") :]
                    stem = f"{pfx}ffn.shared_experts.{sub}"
                else:
                    stem = f"{pfx}attn.linears.{tgt}"
                kb = f"{stem}.lora_b"
                if not nonzero[kb]:
                    continue
                can_fold = (
                    True if scale == 1.0 else (fold_ok[kb] if check_fold else False)
                )
                pair = LoraPair.create(
                    tensors[f"{stem}.lora_a"],
                    tensors[kb],
                    scale,
                    round_mode,
                    can_fold=can_fold,
                    eval_now=False,
                )
            pairs[site] = pair
            to_materialize.append(pair.a)
            to_materialize.append(pair.b)
            if pair.b_scaled is not None and pair.b_scaled is not pair.b:
                to_materialize.append(pair.b_scaled)
            if pair.scale_arr is not None:
                to_materialize.append(pair.scale_arr)
        adapter = SideAdapter(**pairs)
        if not adapter.is_empty:
            adapters[int(lid)] = adapter
    if to_materialize:
        mx.eval(*to_materialize)
    return adapters


def _load_sushi_role_adapter(
    role_dir: Path,
    role: Literal["core", "coda"],
    *,
    config: Any,
    core: range,
    expected_rank: int | None,
    expected_scale: float,
    round_mode: Literal["trainer", "sushi"],
    loop_role_meta: Any,
) -> tuple[dict[int, SideAdapter], str, int, int]:
    label = f"{role} adapter"
    cfg = _read_json_object(role_dir / "adapter_config.json", f"{label} config")

    fmt = cfg.get("format")
    if fmt == ADAPTER_FORMAT_BASE:
        wide = False
    elif fmt == ADAPTER_FORMAT_WIDE:
        wide = True
    else:
        raise LoopError(
            f"{label}: unsupported format {fmt!r} "
            f"(expected {ADAPTER_FORMAT_BASE!r} or {ADAPTER_FORMAT_WIDE!r})"
        )

    semantics = cfg.get("engine_semantics")
    if semantics is not None and semantics != ENGINE_SEMANTICS:
        raise LoopError(f"{label}: unsupported engine_semantics {semantics!r}")

    if cfg.get("activation_mode") != "checkpoint":
        raise LoopError(
            f"{label}: activation_mode must be 'checkpoint', "
            f"got {cfg.get('activation_mode')!r}"
        )

    rank = cfg.get("rank")
    if not _is_strict_int(rank) or not 1 <= rank <= MAX_RANK:
        raise LoopError(f"{label}: invalid rank {rank!r}")
    if expected_rank is not None and rank != expected_rank:
        raise LoopError(f"{label}: rank {rank} != loop.json lora_rank {expected_rank}")

    alpha = cfg.get("alpha")
    alpha_f = _to_finite_float(alpha)
    if alpha_f is None or alpha_f <= 0.0:
        raise LoopError(f"{label}: invalid alpha {alpha!r}")
    computed_scale = alpha_f / float(rank)
    if not math.isclose(computed_scale, expected_scale, rel_tol=1e-6, abs_tol=0.0):
        raise LoopError(
            f"{label}: alpha/rank ({computed_scale}) != loop.json lora_scale ({expected_scale})"
        )

    expert_layers = cfg.get("expert_adapter_layers")
    if expert_layers is not None and (
        not isinstance(expert_layers, list) or len(expert_layers) > 0
    ):
        raise LoopError(
            f"{label}: routed expert_adapter_layers are not supported ({expert_layers!r})"
        )

    raw_layers = cfg.get("adapter_layers")
    if (
        not isinstance(raw_layers, list)
        or not raw_layers
        or any(not _is_strict_int(x) for x in raw_layers)
        or len(set(raw_layers)) != len(raw_layers)
    ):
        raise LoopError(
            f"{label}: adapter_layers must be a non-empty list of distinct ints"
        )

    for lid in raw_layers:
        if not 0 <= lid < config.n_layers:
            raise LoopError(
                f"{label}: layer {lid} out of backbone range [0, {config.n_layers})"
            )
        if role == "core" and not (core.start <= lid < core.stop):
            raise LoopError(
                f"{label}: core adapter layer {lid} outside core [{core.start}, {core.stop})"
            )
        if role == "coda" and lid < core.stop:
            raise LoopError(
                f"{label}: coda adapter layer {lid} must be >= core_end ({core.stop})"
            )

    if wide:
        raw_targets = cfg.get("targets")
        if (
            not isinstance(raw_targets, list)
            or not raw_targets
            or any(not isinstance(t, str) for t in raw_targets)
            or len(set(raw_targets)) != len(raw_targets)
        ):
            raise LoopError(
                f"{label}: wide adapter must declare distinct string targets"
            )
        targets = list(raw_targets)
    else:
        if "targets" in cfg:
            raise LoopError(f"{label}: base adapter format must not declare targets")
        targets = ["wq_a", "wo_b"]

    for tgt in targets:
        if tgt in _ROUTED_TARGETS or tgt.startswith("rexp_"):
            raise LoopError(f"{label}: routed-expert target {tgt!r} is refused")
        if tgt not in _SUPPORTED_TARGETS:
            raise LoopError(f"{label}: unknown target {tgt!r}")

    if "wo_a" in targets:
        wo_a_groups = cfg.get("wo_a_groups")
        if not _is_strict_int(wo_a_groups) or wo_a_groups != config.o_groups:
            raise LoopError(
                f"{label}: wo_a_groups ({wo_a_groups!r}) != model o_groups ({config.o_groups})"
            )
    elif (wo_a_groups := cfg.get("wo_a_groups")) is not None and (
        not _is_strict_int(wo_a_groups) or wo_a_groups != 0
    ):
        raise LoopError(f"{label}: wo_a_groups set without wo_a target")

    expected_sha = _parse_hex_sha256(
        cfg.get("adapter_sha256"), f"{label} adapter_sha256"
    )
    if not isinstance(loop_role_meta, dict):
        raise LoopError(f"loop.json: adapters.{role} must be a JSON object")
    if "adapter_sha256" in loop_role_meta:
        meta_sha = _parse_hex_sha256(
            loop_role_meta["adapter_sha256"],
            f"loop.json adapters.{role}.adapter_sha256",
        )
        if meta_sha != expected_sha:
            raise LoopError(
                f"{label}: adapter_sha256 disagrees with loop.json adapters.{role}"
            )
    if "layers" in loop_role_meta:
        meta_layers = loop_role_meta["layers"]
        if (
            not isinstance(meta_layers, list)
            or any(not _is_strict_int(x) for x in meta_layers)
            or meta_layers != raw_layers
        ):
            raise LoopError(f"{label}: adapter_layers disagree with loop.json")
    if "targets" in loop_role_meta:
        meta_targets = loop_role_meta["targets"]
        if (
            not isinstance(meta_targets, list)
            or any(not isinstance(t, str) for t in meta_targets)
            or sorted(meta_targets) != sorted(targets)
        ):
            raise LoopError(f"{label}: targets disagree with loop.json")

    shapes = _expected_site_shapes(config, rank)
    expected_tensors: dict[str, tuple[int, ...]] = {}
    for lid in raw_layers:
        for tgt in targets:
            sa, sb = shapes[tgt]
            if tgt == "wo_a":
                for g in range(config.o_groups):
                    stem = f"blocks.{lid}.attn.linears.wo_a.g{g}"
                    expected_tensors[f"{stem}.lora_a"] = sa
                    expected_tensors[f"{stem}.lora_b"] = sb
            elif tgt.startswith("shexp_"):
                sub = tgt[len("shexp_") :]
                stem = f"blocks.{lid}.ffn.shared_experts.{sub}"
                expected_tensors[f"{stem}.lora_a"] = sa
                expected_tensors[f"{stem}.lora_b"] = sb
            else:
                stem = f"blocks.{lid}.attn.linears.{tgt}"
                expected_tensors[f"{stem}.lora_a"] = sa
                expected_tensors[f"{stem}.lora_b"] = sb

    tensors, actual_sha, total_bytes = _load_checked_f32_tensors(
        role_dir / "adapter.safetensors",
        expected_tensors,
        label,
        expected_sha256=expected_sha,
    )

    adapters = _build_side_adapters(
        tensors,
        raw_layers,
        targets,
        key_prefix_for_layer=lambda lid: f"blocks.{lid}.",
        o_groups=config.o_groups,
        scale=expected_scale,
        round_mode=round_mode,
    )
    return adapters, actual_sha, total_bytes, rank


def _load_sushi_export(
    export_dir: Path,
    config: Any,
    *,
    depth: int | None,
    cd_omega: float,
    cd_ref: Literal["prev", "first"],
) -> LoopPlan:
    meta = _read_json_object(export_dir / "loop.json", "loop.json")
    if meta.get("format") != LOOP_FORMAT:
        raise LoopError(
            f"loop.json: format must be {LOOP_FORMAT!r}, got {meta.get('format')!r}"
        )

    raw_core = meta.get("core")
    if (
        not isinstance(raw_core, list)
        or len(raw_core) != 2
        or not all(_is_strict_int(x) for x in raw_core)
    ):
        raise LoopError("loop.json: core must be [start, end)")
    core_start, core_end = raw_core
    if core_start < 0 or core_start >= core_end or core_end > config.n_layers:
        raise LoopError(
            f"loop.json: core [{core_start}, {core_end}) invalid for {config.n_layers} layers"
        )
    core = range(core_start, core_end)

    passes = meta.get("passes")
    if not _is_strict_int(passes) or not 2 <= passes <= MAX_DEPTH:
        raise LoopError(f"loop.json: passes must be in 2..{MAX_DEPTH}, got {passes!r}")

    entry_rank = meta.get("entry_rank")
    if not _is_strict_int(entry_rank) or entry_rank < 1:
        raise LoopError(f"loop.json: invalid entry_rank {entry_rank!r}")

    hidden = meta.get("hidden")
    hc_mult = meta.get("hc_mult")
    if not _is_strict_int(hidden) or hidden != config.dim:
        raise LoopError(f"loop.json: hidden ({hidden!r}) != model dim ({config.dim})")
    if not _is_strict_int(hc_mult) or hc_mult != config.hc_mult:
        raise LoopError(
            f"loop.json: hc_mult ({hc_mult!r}) != model hc_mult ({config.hc_mult})"
        )

    lora_rank_opt = meta.get("lora_rank")
    if lora_rank_opt is not None and (
        not _is_strict_int(lora_rank_opt) or not 1 <= lora_rank_opt <= MAX_RANK
    ):
        raise LoopError(f"loop.json: invalid lora_rank {lora_rank_opt!r}")

    lora_scale_f = _parse_f32_positive(meta.get("lora_scale"), "loop.json: lora_scale")

    lora_round = meta.get("lora_round")
    if lora_round not in ("trainer", "sushi"):
        raise LoopError(
            f"loop.json: lora_round must be 'trainer' or 'sushi', got {lora_round!r}"
        )

    control = meta.get("control", False)
    if not isinstance(control, bool):
        raise LoopError("loop.json: control must be a boolean")

    entry_sha_expected = _parse_hex_sha256(
        meta.get("entry_sha256"), "loop.json entry_sha256"
    )

    adapters_meta = meta.get("adapters")
    if not isinstance(adapters_meta, dict):
        raise LoopError("loop.json: adapters must be a JSON object")
    unknown_roles = set(adapters_meta.keys()) - {"core", "coda"}
    if unknown_roles:
        raise LoopError(f"loop.json: unknown adapter roles {sorted(unknown_roles)}")

    expected_entry_shapes: dict[str, tuple[int, ...]] = {}
    for q in range(1, passes):
        expected_entry_shapes[f"entry.p{q}.gs"] = (hc_mult, hidden)
        expected_entry_shapes[f"entry.p{q}.gm"] = (hc_mult, hidden)
        expected_entry_shapes[f"entry.p{q}.a"] = (2 * hidden, entry_rank)
        expected_entry_shapes[f"entry.p{q}.b"] = (entry_rank, hidden)

    entry_tensors, entry_sha, entry_bytes = _load_checked_f32_tensors(
        export_dir / "entry.safetensors",
        expected_entry_shapes,
        "entry.safetensors",
        expected_sha256=entry_sha_expected,
    )

    # Single batched zero-gate check across all pass entries.
    gate_nz = [
        mx.any(entry_tensors[f"entry.p{q}.gs"] != 0)
        | mx.any(entry_tensors[f"entry.p{q}.gm"] != 0)
        for q in range(1, passes)
    ]
    mx.eval(*gate_nz)
    entries = tuple(
        EntryWeights.create(
            entry_tensors[f"entry.p{q}.gs"],
            entry_tensors[f"entry.p{q}.gm"],
            entry_tensors[f"entry.p{q}.a"],
            entry_tensors[f"entry.p{q}.b"],
            is_zero=not bool(gate_nz[q - 1].item()),
        )
        for q in range(1, passes)
    )

    core_adapters: dict[int, SideAdapter] = {}
    coda_adapters: dict[int, SideAdapter] = {}
    core_sha = ""
    coda_sha = ""
    total_bytes = entry_bytes
    resolved_rank = lora_rank_opt

    if "core" in adapters_meta:
        core_adapters, core_sha, core_bytes, r = _load_sushi_role_adapter(
            export_dir / "core",
            "core",
            config=config,
            core=core,
            expected_rank=resolved_rank,
            expected_scale=lora_scale_f,
            round_mode=lora_round,
            loop_role_meta=adapters_meta["core"],
        )
        total_bytes += core_bytes
        resolved_rank = r

    if "coda" in adapters_meta:
        coda_adapters, coda_sha, coda_bytes, r = _load_sushi_role_adapter(
            export_dir / "coda",
            "coda",
            config=config,
            core=core,
            expected_rank=resolved_rank,
            expected_scale=lora_scale_f,
            round_mode=lora_round,
            loop_role_meta=adapters_meta["coda"],
        )
        total_bytes += coda_bytes
        resolved_rank = r

    h = hashlib.sha256()
    h.update(b"sushi-dsv41-loop-v1\x00")
    h.update(entry_sha.encode("ascii"))
    h.update(b"\x00")
    h.update(core_sha.encode("ascii"))
    h.update(b"\x00")
    h.update(coda_sha.encode("ascii"))
    h.update(
        struct.pack("<IIIfB", core_start, core_end, passes, lora_scale_f, int(control))
    )
    h.update(lora_round.encode("ascii"))

    spec = LoopSpec(
        core=core,
        passes=passes,
        entry_rank=entry_rank,
        hidden=hidden,
        hc_mult=hc_mult,
        lora_rank=int(resolved_rank or 0),
        lora_scale=lora_scale_f,
        lora_round=lora_round,
        control=control,
        digest=h.hexdigest(),
        resident_bytes=total_bytes,
    )
    eff_depth = (1 if control else passes) if depth is None else depth
    validate(config, spec, depth=eff_depth, cd_omega=cd_omega, cd_ref=cd_ref)
    return LoopPlan(
        spec=spec,
        depth=eff_depth,
        cd_omega=float(cd_omega),
        cd_ref=cd_ref,
        entries=entries,
        core=core_adapters,
        coda=coda_adapters,
    )


def _load_trainer_export(
    loop_dir: Path,
    config: Any,
    *,
    depth: int | None,
    cd_omega: float,
    cd_ref: Literal["prev", "first"],
) -> LoopPlan:
    cfg = _read_json_object(loop_dir / "loop_config.json", "loop_config.json")
    raw_spec = cfg.get("spec")
    if not isinstance(raw_spec, dict):
        raise LoopError("loop_config.json: missing 'spec' object")
    if raw_spec.get("lora_mode") != "stem":
        raise LoopError(
            f"loop_config.json: only 'stem' lora_mode is supported, got {raw_spec.get('lora_mode')!r}"
        )

    core_start = raw_spec.get("core_start")
    core_end = raw_spec.get("core_end")
    passes = raw_spec.get("passes")
    lora_rank = raw_spec.get("lora_rank")
    if not _is_strict_int(core_start) or not _is_strict_int(core_end):
        raise LoopError("loop_config.json: core_start and core_end must be integers")
    if core_start < 0 or core_start >= core_end or core_end > config.n_layers:
        raise LoopError(
            f"loop_config.json: core [{core_start}, {core_end}) invalid for {config.n_layers} layers"
        )
    if not _is_strict_int(passes) or not 2 <= passes <= MAX_DEPTH:
        raise LoopError(f"loop_config.json: passes must be in 2..{MAX_DEPTH}")
    if not _is_strict_int(lora_rank) or not 1 <= lora_rank <= MAX_RANK:
        raise LoopError(f"loop_config.json: invalid lora_rank {lora_rank!r}")

    training = cfg.get("training")
    if training is None:
        training = {}
    elif not isinstance(training, dict):
        raise LoopError("loop_config.json: training must be a JSON object")
    tcfg = training.get("cfg")
    if tcfg is None:
        tcfg = {}
    elif not isinstance(tcfg, dict):
        raise LoopError("loop_config.json: training.cfg must be a JSON object")
    lora_scale_f = _parse_f32_positive(
        tcfg.get("scale", 2.0), "loop_config.json: lora scale"
    )

    lora_round = tcfg.get("lora_round", "trainer")
    if lora_round not in ("trainer", "sushi"):
        raise LoopError(f"loop_config.json: invalid lora_round {lora_round!r}")

    control = tcfg.get("control", False)
    if not isinstance(control, bool):
        raise LoopError("loop_config.json: control must be a boolean")

    st_path = loop_dir / "loop.safetensors"
    header, data_len = _read_safetensors_header(st_path, "loop.safetensors")
    actual_keys = sorted(k for k in header if k != "__metadata__")

    # Infer and verify entry_rank from pass-1 entry.a header shape.
    p1_a = header.get("loop.entry.p1.a")
    if (
        not isinstance(p1_a, dict)
        or not isinstance(p1_a.get("shape"), list)
        or len(p1_a["shape"]) != 2
    ):
        raise LoopError("loop.safetensors: missing or malformed loop.entry.p1.a")
    entry_rank = p1_a["shape"][1]
    if not _is_strict_int(entry_rank) or entry_rank < 1:
        raise LoopError(f"loop.safetensors: invalid entry_rank {entry_rank!r}")

    expected_shapes: dict[str, tuple[int, ...]] = {}
    for q in range(1, passes):
        expected_shapes[f"loop.entry.p{q}.gs"] = (config.hc_mult, config.dim)
        expected_shapes[f"loop.entry.p{q}.gm"] = (config.hc_mult, config.dim)
        expected_shapes[f"loop.entry.p{q}.a"] = (2 * config.dim, entry_rank)
        expected_shapes[f"loop.entry.p{q}.b"] = (entry_rank, config.dim)

    site_shapes = _expected_site_shapes(config, lora_rank)
    role_layers: dict[str, set[int]] = {"core": set(), "coda": set()}
    role_layer_targets: dict[tuple[str, int], set[str]] = {}

    for key in actual_keys:
        if key in expected_shapes:
            continue
        if ".experts_shared." in key or ".rexp_" in key:
            raise LoopError(
                f"loop.safetensors: routed-expert LoRA key {key!r} is refused"
            )
        parts = key.split(".")
        if (
            len(parts) < 6
            or parts[0] != "loop"
            or parts[1] not in ("core", "coda")
            or parts[2] != "blocks"
        ):
            raise LoopError(f"loop.safetensors: unexpected key {key!r}")
        role = parts[1]
        try:
            lid = int(parts[3])
        except ValueError as exc:
            raise LoopError(
                f"loop.safetensors: invalid layer index in {key!r}"
            ) from exc
        if role == "core" and not (core_start <= lid < core_end):
            raise LoopError(
                f"loop.safetensors: core key {key!r} outside core [{core_start}, {core_end})"
            )
        if role == "coda" and not (core_end <= lid < config.n_layers):
            raise LoopError(
                f"loop.safetensors: coda key {key!r} outside coda [{core_end}, {config.n_layers})"
            )
        role_layers[role].add(lid)
        suffix = ".".join(parts[4:])
        if suffix.startswith("attn.linears.wo_a.g") and suffix.endswith(
            (".lora_a", ".lora_b")
        ):
            tgt = "wo_a"
        elif suffix.startswith("attn.linears.") and suffix.endswith(
            (".lora_a", ".lora_b")
        ):
            tgt = parts[6]
        elif suffix.startswith("ffn.shared_experts.") and suffix.endswith(
            (".lora_a", ".lora_b")
        ):
            tgt = f"shexp_{parts[6]}"
        else:
            raise LoopError(f"loop.safetensors: unsupported key {key!r}")
        if tgt not in _SUPPORTED_TARGETS:
            raise LoopError(f"loop.safetensors: unsupported target {tgt!r} in {key!r}")
        role_layer_targets.setdefault((role, lid), set()).add(tgt)

    for (role, lid), tgts in role_layer_targets.items():
        pfx = f"loop.{role}.blocks.{lid}."
        for tgt in tgts:
            sa, sb = site_shapes[tgt]
            if tgt == "wo_a":
                for g in range(config.o_groups):
                    expected_shapes[f"{pfx}attn.linears.wo_a.g{g}.lora_a"] = sa
                    expected_shapes[f"{pfx}attn.linears.wo_a.g{g}.lora_b"] = sb
            elif tgt.startswith("shexp_"):
                sub = tgt[len("shexp_") :]
                expected_shapes[f"{pfx}ffn.shared_experts.{sub}.lora_a"] = sa
                expected_shapes[f"{pfx}ffn.shared_experts.{sub}.lora_b"] = sb
            else:
                expected_shapes[f"{pfx}attn.linears.{tgt}.lora_a"] = sa
                expected_shapes[f"{pfx}attn.linears.{tgt}.lora_b"] = sb

    tensors, file_sha, total_bytes = _load_checked_f32_tensors(
        st_path, expected_shapes, "loop.safetensors"
    )

    gate_nz = [
        mx.any(tensors[f"loop.entry.p{q}.gs"] != 0)
        | mx.any(tensors[f"loop.entry.p{q}.gm"] != 0)
        for q in range(1, passes)
    ]
    mx.eval(*gate_nz)
    entries = tuple(
        EntryWeights.create(
            tensors[f"loop.entry.p{q}.gs"],
            tensors[f"loop.entry.p{q}.gm"],
            tensors[f"loop.entry.p{q}.a"],
            tensors[f"loop.entry.p{q}.b"],
            is_zero=not bool(gate_nz[q - 1].item()),
        )
        for q in range(1, passes)
    )

    def build_role(role: str) -> dict[int, SideAdapter]:
        lids = sorted(role_layers[role])
        if not lids:
            return {}
        return _build_side_adapters(
            tensors,
            lids,
            {lid: sorted(role_layer_targets[(role, lid)]) for lid in lids},
            key_prefix_for_layer=lambda x, r=role: f"loop.{r}.blocks.{x}.",
            o_groups=config.o_groups,
            scale=lora_scale_f,
            round_mode=lora_round,
        )

    core_adapters = build_role("core")
    coda_adapters = build_role("coda")

    h = hashlib.sha256()
    h.update(b"trainer-dsv41-loop-v1\x00")
    h.update(file_sha.encode("ascii"))
    h.update(
        struct.pack("<IIIfB", core_start, core_end, passes, lora_scale_f, int(control))
    )
    h.update(lora_round.encode("ascii"))

    spec = LoopSpec(
        core=range(core_start, core_end),
        passes=passes,
        entry_rank=entry_rank,
        hidden=config.dim,
        hc_mult=config.hc_mult,
        lora_rank=lora_rank,
        lora_scale=lora_scale_f,
        lora_round=lora_round,
        control=control,
        digest=h.hexdigest(),
        resident_bytes=total_bytes,
    )
    eff_depth = (1 if control else passes) if depth is None else depth
    validate(config, spec, depth=eff_depth, cd_omega=cd_omega, cd_ref=cd_ref)
    return LoopPlan(
        spec=spec,
        depth=eff_depth,
        cd_omega=float(cd_omega),
        cd_ref=cd_ref,
        entries=entries,
        core=core_adapters,
        coda=coda_adapters,
    )


def load_export(
    path: str | Path,
    config: Any,
    *,
    depth: int | None = None,
    cd_omega: float = 0.0,
    cd_ref: Literal["prev", "first"] = "prev",
) -> LoopPlan:
    """Load and validate a DeepSeek-V4.1 loop export (sushi or trainer layout)."""
    if isinstance(path, str) and not path.strip():
        raise LoopError("empty loop export path")
    p = Path(path)
    if (p / "loop.json").is_file():
        return _load_sushi_export(
            p, config, depth=depth, cd_omega=cd_omega, cd_ref=cd_ref
        )
    if (p / "loop_config.json").is_file():
        return _load_trainer_export(
            p, config, depth=depth, cd_omega=cd_omega, cd_ref=cd_ref
        )
    if (p / "loop" / "loop_config.json").is_file():
        return _load_trainer_export(
            p / "loop", config, depth=depth, cd_omega=cd_omega, cd_ref=cd_ref
        )
    raise LoopError(
        f"{p}: expected sushi-dsv41-loop-v1 (loop.json) or trainer layout "
        "(loop/loop_config.json)"
    )


# ── Lightweight host helpers (memory estimate & cache bypass) ────────────────


def _safetensors_tensor_bytes(path: Path) -> int:
    header, data_len = _read_safetensors_header(path, str(path.name))
    total = 0
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        offsets = meta.get("data_offsets")
        if (
            isinstance(offsets, list)
            and len(offsets) == 2
            and _is_strict_int(offsets[0])
            and _is_strict_int(offsets[1])
            and 0 <= offsets[0] <= offsets[1] <= data_len
        ):
            total += offsets[1] - offsets[0]
        elif offsets is not None:
            raise LoopError(f"{path.name}: malformed data_offsets for {key!r}")
    return total


def loop_adapter_resident_bytes(path: str | Path) -> int:
    """Estimate resident GPU bytes of a loop adapter from safetensors headers only."""
    if isinstance(path, str) and not path.strip():
        return 0
    p = Path(path)
    try:
        if (p / "loop.json").is_file():
            meta = _read_json_object(p / "loop.json", "loop.json")
            total = _safetensors_tensor_bytes(p / "entry.safetensors")
            adapters = meta.get("adapters") or {}
            if isinstance(adapters, dict):
                for role in ("core", "coda"):
                    if role in adapters:
                        total += _safetensors_tensor_bytes(
                            p / role / "adapter.safetensors"
                        )
            return total
        if (p / "loop_config.json").is_file():
            return _safetensors_tensor_bytes(p / "loop.safetensors")
        if (p / "loop" / "loop_config.json").is_file():
            return _safetensors_tensor_bytes(p / "loop" / "loop.safetensors")
    except (OSError, ValueError, TypeError):
        return 0
    return 0


def find_loop_plan(model: Any) -> LoopPlan | None:
    """Return the active LoopPlan attached to ``model`` (or wrapped language_model)."""
    for candidate in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
        getattr(getattr(model, "_vlm_model", None), "language_model", None),
    ):
        if candidate is None:
            continue
        plan = getattr(candidate, "_loop_plan", None)
        if isinstance(plan, LoopPlan):
            return plan
    return None


def loopcd_bypasses_prefix_cache(model: Any, *, thinking: bool = True) -> bool:
    """Whether a request must bypass prefix-cache restore and store under LoopCD.

    When LoopCD is armed (``cd_omega > 0`` and ``depth >= 2``), cached states
    reflect thinking rows (LoopCD applied before the coda). Non-thinking
    requests skip LoopCD, leaving different coda window rings, so they neither
    restore from nor store into the shared prefix cache.
    """
    if thinking:
        return False
    plan = find_loop_plan(model)
    return plan is not None and plan.cd_armed()
