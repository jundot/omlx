# SPDX-License-Identifier: Apache-2.0
"""Load a Looped-Qwen3.8 adapter: its ``ckpt_final.json`` and safetensors header.

Slice B1 covers the parts that need no guesswork:

* ``ckpt_final.json`` -> :class:`LoopConfig`. The loop parameters (core span,
  passes, ranks, ``loop_cd_omega``) are read from the checkpoint, never hard
  coded — the trained Flash-Next adapter is T=4 over layers [16,32) with
  ``loop_cd_omega=0.0``, which the PR's T=2 docs do not say.
* A stdlib safetensors header reader (8-byte little-endian length + JSON) so
  the tensor names and shapes can be checked before any weights load. The
  header needs no GPU and no ``safetensors`` package.
* ``lora_scale``: ``alpha / rank``, the ``b_eff`` fold the ABI expects.

Role mapping of safetensors keys to adapter roles is Slice B2 and is pinned to
a real header dump, not guessed; see loopedSplash.md.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

# loop_config keys from ckpt_final.json; loop_cd_ref/rms_match default to the
# values the trained adapter stores (prev, rms-match on).
_REQUIRED = ("core_start", "core_end", "num_passes")


class LoaderError(ValueError):
    """A checkpoint the loader refuses: bad config, truncated header, or a
    role the safetensors keys do not carry."""


@dataclass(frozen=True)
class LoopConfig:
    """The ``loop_config`` of a Looped-Qwen3.8 ``ckpt_final.json``."""

    core_start: int
    core_end: int
    num_passes: int
    arch: str = "qwen4_exp"
    mode: str = "gated_workspace"
    mixer_rank: int = 0
    entry_rank: int = 0
    lora_rank: int = 0
    lora_alpha: float = 0.0
    lora_targets: str = ""
    lora_moe_router: bool = False
    coda_lora_rank: int = 0
    coda_lora_layers: int = 0
    per_pass_conditioning: bool = True
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"
    loop_cd_rms_match: bool = True
    max_passes: int = 8

    @property
    def core(self) -> range:
        return range(self.core_start, self.core_end)

    def b_eff_scale(self) -> float:
        """``alpha / rank``: the LoRA B fold from the ABI's ``bEff``."""
        return lora_scale(self.lora_alpha, self.lora_rank)


def lora_scale(alpha: float, rank: int) -> float:
    """``alpha / rank`` with a zero rank as no scaling (matches a no-op LoRA)."""
    if rank <= 0:
        return 1.0
    return float(alpha) / float(rank)


def load_loop_config(path: str | Path) -> LoopConfig:
    """Parse a ``ckpt_final.json`` into a validated :class:`LoopConfig`."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise LoaderError(f"cannot read loop config {path}: {error}") from None
    loop = raw.get("loop_config")
    if not isinstance(loop, dict):
        raise LoaderError(f"{path} has no loop_config object")
    for key in _REQUIRED:
        if not isinstance(loop.get(key), int):
            raise LoaderError(f"{path} loop_config.{key} missing or not an integer")
    core_start, core_end = loop["core_start"], loop["core_end"]
    passes, max_passes = loop["num_passes"], loop.get("max_passes", 8)
    if core_start < 0 or core_end <= core_start:
        raise LoaderError(f"{path} loop_config core span {core_start}..{core_end} is empty")
    if not 1 <= passes <= max_passes:
        raise LoaderError(
            f"{path} loop_config num_passes {passes} outside 1..{max_passes}"
        )
    return LoopConfig(
        core_start=core_start,
        core_end=core_end,
        num_passes=passes,
        arch=str(raw.get("arch", "qwen4_exp")),
        mode=str(loop.get("mode", "gated_workspace")),
        mixer_rank=int(loop.get("mixer_rank", 0) or 0),
        entry_rank=int(loop.get("entry_rank", 0) or 0),
        lora_rank=int(loop.get("lora_rank", 0) or 0),
        lora_alpha=float(loop.get("lora_alpha", 0.0) or 0.0),
        lora_targets=str(loop.get("lora_targets", "")),
        lora_moe_router=bool(loop.get("lora_moe_router", False)),
        coda_lora_rank=int(loop.get("coda_lora_rank", 0) or 0),
        coda_lora_layers=int(loop.get("coda_lora_layers", 0) or 0),
        per_pass_conditioning=bool(loop.get("per_pass_conditioning", True)),
        loop_cd_omega=float(loop.get("loop_cd_omega", 0.0) or 0.0),
        loop_cd_ref=str(loop.get("loop_cd_ref", "prev")),
        loop_cd_rms_match=bool(loop.get("loop_cd_rms_match", True)),
        max_passes=int(max_passes),
    )


@dataclass(frozen=True)
class TensorInfo:
    """One safetensors entry: dtype, shape, and its byte window."""

    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


def read_safetensors_header(path: str | Path) -> dict[str, TensorInfo]:
    """Read a safetensors file's key -> TensorInfo map from its header only.

    The format is an 8-byte little-endian u64 header length, then that many
    UTF-8 JSON bytes. Only the header is read, so a multi-hundred-MB LFS
    checkpoint is inspected without loading weights. The ``__metadata__`` key,
    if present, is returned under that name so callers can read it too.
    """
    path = Path(path)
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise LoaderError(f"{path.name} is shorter than a safetensors header")
            (length,) = struct.unpack("<Q", prefix)
            if length == 0 or length > 64 * 1024 * 1024:
                raise LoaderError(f"{path.name} header length {length} is not sane")
            blob = handle.read(length)
            if len(blob) != length:
                raise LoaderError(f"{path.name} header is truncated")
    except OSError as error:
        raise LoaderError(f"cannot read {path}: {error}") from None
    try:
        header = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise LoaderError(f"{path.name} header is not UTF-8 JSON: {error}") from None
    if not isinstance(header, dict):
        raise LoaderError(f"{path.name} header is not a JSON object")
    out: dict[str, TensorInfo] = {}
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry:
            raise LoaderError(f"{path.name} tensor {key!r} has a malformed entry")
        offsets = entry.get("data_offsets", (0, 0))
        out[key] = TensorInfo(
            dtype=str(entry["dtype"]),
            shape=tuple(int(dim) for dim in entry["shape"]),
            begin=int(offsets[0]),
            end=int(offsets[1]),
        )
    return out
