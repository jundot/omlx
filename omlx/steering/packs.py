# SPDX-License-Identifier: Apache-2.0
"""Steering packs: per-layer directions projected out of residual writers.

A pack is a folder under ``<base_path>/steering/`` with ``pack.json``
(``PackFile``) and ``directions.safetensors``: float32 ``directions`` of shape
``[layers, k, hidden_size]``, orthonormal rows per layer and zero rows where a
layer has no direction. Rows past ``num_layers`` belong to the draft (MTP)
stages and are read with ``"mtp": "own"``.

A writer output ``y`` of a steered layer becomes ``y - alpha * R^T (R y)``.
At alpha 1 that equals orthogonalizing the writer's weights against ``R``,
without changing the weights.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import mlx.core as mx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError
from safetensors import SafetensorError, safe_open
from safetensors.numpy import load as load_safetensors

PACK_FILE = "pack.json"
DIRECTIONS_FILE = "directions.safetensors"
MAX_DIRECTIONS = 4
_UNIT_TOL = 1e-3
# Small unquantized tensors that every repack of a DeepSeek-V4.1 checkpoint keeps.
_FINGERPRINT_TENSORS = ("layers.0.hc_attn_base", "layers.{last}.hc_ffn_base")

Writer = Literal["attn", "ffn", "engram"]
# Past 2 the projected component comes out larger than it went in.
Alpha = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]
LayerId = Annotated[int, Field(ge=0)]
LayerRange = Annotated[str, Field(pattern=r"^\d+-\d+$")]


class SteeringPackError(ValueError):
    """A pack that cannot be loaded or does not fit the model."""


class PackFile(BaseModel):
    """The contents of ``pack.json``."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1)
    description: str = ""
    model_type: Literal["deepseek_v41"]
    model_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    hidden_size: PositiveInt
    num_layers: PositiveInt
    layers: list[LayerId | LayerRange] = Field(min_length=1)
    alpha: Alpha | dict[str, Alpha]
    writers: frozenset[Writer] = Field(
        default=frozenset({"attn", "ffn", "engram"}), min_length=1
    )
    mtp: Literal["last", "own", "none"] = "last"


@dataclass(frozen=True, eq=False)
class SteeringPack:
    """A loaded pack; every request that uses it shares one object."""

    pack_id: str
    meta: PackFile
    sha: str
    # Layer id -> ([k, hidden] directions, alpha); draft stages follow the layers.
    steps: dict[int, tuple[mx.array, float]] = field(repr=False)
    last_layer: int

    @property
    def cache_key(self) -> str:
        return f"steering:{self.sha}"

    def step(self, layer: int, writer: Writer):
        """The ``(directions, alpha)`` that ``writer`` of ``layer`` is projected with, or None."""
        return self.steps.get(layer) if writer in self.meta.writers else None

    def draft_step(self, stage: int, writer: Writer):
        """``step`` for draft stage ``stage``."""
        if self.meta.mtp == "none":
            return None
        own = self.meta.mtp == "own"
        return self.step(
            self.meta.num_layers + stage if own else self.last_layer, writer
        )


def steering_root(base_path) -> Path:
    return Path(base_path) / "steering"


def supports_steering(engine_type: str, config: dict) -> bool:
    """Whether the writers of a model with ``config`` (its config.json) call the hooks."""
    return engine_type == "vlm" and config.get("model_type") == "deepseek_v41"


def _ranges(ids) -> str:
    ids, out, i = sorted(int(v) for v in ids), [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def _layer_ids(meta: PackFile) -> set[int]:
    out = set()
    for item in meta.layers:
        low, high = (item, item) if isinstance(item, int) else map(int, item.split("-"))
        if not low <= high < meta.num_layers:
            raise SteeringPackError(
                f"layers: {item!r} is not within the {meta.num_layers} layers"
            )
        out.update(range(low, high + 1))
    return out


def _alphas(spec, layers: set[int]) -> dict[int, float]:
    if not isinstance(spec, dict):
        return dict.fromkeys(layers, spec)
    keys = {str(layer) for layer in layers}
    unknown = set(spec) - keys - {"default"}
    if unknown:
        raise SteeringPackError(f"alpha: not a steered layer: {sorted(unknown)}")
    if "default" not in spec and keys - set(spec):
        raise SteeringPackError('alpha: needs "default" or a value for every layer')
    return {layer: spec.get(str(layer), spec.get("default")) for layer in layers}


def _check_directions(dirs: np.ndarray, meta: PackFile) -> None:
    """Raise unless every layer holds orthonormal rows or exact zero rows."""
    if dirs.dtype != np.float32 or dirs.ndim != 3:
        raise SteeringPackError(
            f"directions must be float32 [layers, k, hidden], got {dirs.dtype} {list(dirs.shape)}"
        )
    total, k, width = dirs.shape
    if not 1 <= k <= MAX_DIRECTIONS:
        raise SteeringPackError(
            f"directions must have 1 to {MAX_DIRECTIONS} rows per layer, got {k}"
        )
    if width != meta.hidden_size or total < meta.num_layers:
        raise SteeringPackError(
            f"directions are [{total}, {k}, {width}], the pack is for "
            f"{meta.num_layers} layers of width {meta.hidden_size}"
        )
    if not np.isfinite(dirs).all():
        raise SteeringPackError("directions are not finite")
    wide = dirs.astype(np.float64)
    gram = wide @ wide.transpose(0, 2, 1)
    live = np.diagonal(gram, axis1=1, axis2=2) > 0
    want = np.eye(k) * live[:, :, None]
    bad = np.flatnonzero(np.abs(gram - want).max(axis=(1, 2)) > _UNIT_TOL)
    if len(bad):
        raise SteeringPackError(
            f"directions are not orthonormal at layers {_ranges(bad)}"
        )


def load_pack(root, pack_id: str) -> SteeringPack:
    """Read and check the pack folder ``root/pack_id``."""
    if Path(pack_id).name != pack_id or pack_id[:1] in ("", "."):
        raise SteeringPackError(f"invalid steering pack id {pack_id!r}")
    folder = Path(root) / pack_id
    try:
        meta_bytes = (folder / PACK_FILE).read_bytes()
        dirs_bytes = (folder / DIRECTIONS_FILE).read_bytes()
    except OSError as exc:
        raise SteeringPackError(
            f"steering pack {pack_id!r}: cannot read {exc.filename}: {exc.strerror}"
        ) from None
    try:
        meta = PackFile.model_validate_json(meta_bytes)
        arrays = load_safetensors(dirs_bytes)
        if set(arrays) != {"directions"}:
            raise SteeringPackError("must hold one array named directions")
        dirs = arrays["directions"]
        _check_directions(dirs, meta)
        layers = _layer_ids(meta)
        drafts = set(range(meta.num_layers, len(dirs))) if meta.mtp == "own" else set()
        empty = [i for i in layers | drafts if not dirs[i].any()]
        if empty:
            raise SteeringPackError(
                f"no directions for steered layers {_ranges(empty)}"
            )
        alphas = _alphas(meta.alpha, layers | drafts)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}"
            for e in exc.errors()
        )
        raise SteeringPackError(
            f"steering pack {pack_id!r}: {PACK_FILE}: {problems}"
        ) from None
    except (SteeringPackError, SafetensorError) as exc:
        raise SteeringPackError(f"steering pack {pack_id!r}: {exc}") from None
    return SteeringPack(
        pack_id=pack_id,
        meta=meta,
        sha=hashlib.sha256(
            hashlib.sha256(meta_bytes).digest() + hashlib.sha256(dirs_bytes).digest()
        ).hexdigest()[:16],
        steps={
            layer: (mx.array(dirs[layer][dirs[layer].any(axis=-1)]), alpha)
            for layer, alpha in alphas.items()
        },
        last_layer=max(layers),
    )


def _config(model_path: Path) -> dict:
    try:
        return json.loads((model_path / "config.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise SteeringPackError(f"cannot read the model's config.json: {exc}") from None


def _text_config(config: dict) -> dict:
    return config.get("text_config") or config


def model_fingerprint(model_path) -> str:
    """16 hex digits that name a checkpoint, the same for every quantization of it."""
    model_path = Path(model_path)
    last = _text_config(_config(model_path))["num_hidden_layers"] - 1
    wanted = [name.format(last=last) for name in _FINGERPRINT_TENSORS]
    index = model_path / "model.safetensors.index.json"
    found = {}
    try:
        if index.exists():
            weight_map = json.loads(index.read_bytes())["weight_map"]
            shards = {
                file
                for key, file in weight_map.items()
                if key.removeprefix("language_model.") in wanted
            }
        else:
            shards = [path.name for path in model_path.glob("*.safetensors")]
        for shard in shards:
            with safe_open(model_path / shard, framework="numpy") as tensors:
                for key in tensors.offset_keys():
                    name = key.removeprefix("language_model.")
                    if name in wanted:
                        found[name] = tensors.get_tensor(key)
    except (OSError, ValueError, KeyError, SafetensorError) as exc:
        raise SteeringPackError(f"cannot read the model's weights: {exc!r}") from None
    if len(found) != len(wanted):
        raise SteeringPackError(f"the model has no {sorted(set(wanted) - set(found))}")
    data = b"".join(found[name].astype(np.float32).tobytes() for name in wanted)
    return hashlib.sha256(data).hexdigest()[:16]


def _misfit(pack: SteeringPack, model_path) -> str | None:
    """Why ``pack`` cannot steer the model in ``model_path``, or None."""
    meta, config = pack.meta, _config(Path(model_path))
    if config.get("model_type") != meta.model_type:
        return f"made for {meta.model_type}, the model is {config.get('model_type')}"
    text = _text_config(config)
    size = text["hidden_size"], text["num_hidden_layers"]
    if size != (meta.hidden_size, meta.num_layers):
        return (
            f"made for {meta.num_layers} layers of width {meta.hidden_size}, "
            f"the model has {size[1]} of width {size[0]}"
        )
    drafts = text.get("num_nextn_predict_layers", 0)
    if meta.mtp == "own" and meta.num_layers + drafts - 1 not in pack.steps:
        return f"no directions for the model's {drafts} draft layers"
    if meta.model_fingerprint:
        actual = model_fingerprint(model_path)
        if actual != meta.model_fingerprint:
            return f"made for the checkpoint {meta.model_fingerprint}, the model is {actual}"
    return None


# (pack folder, model folder) -> (file stamps, pack that fits the model)
_fitted: dict[tuple[Path, Path], tuple[tuple, SteeringPack]] = {}


def _stamp(path: Path):
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


def pack_for_model(root, pack_id: str, model_path) -> SteeringPack:
    """The pack ``root/pack_id`` for the model in ``model_path``, read again when a file changes."""
    key = folder, model = Path(root) / pack_id, Path(model_path)
    files = folder / PACK_FILE, folder / DIRECTIONS_FILE, model / "config.json"
    stamps = tuple(map(_stamp, files))
    if key in _fitted and _fitted[key][0] == stamps:
        return _fitted[key][1]
    pack = load_pack(root, pack_id)
    problem = _misfit(pack, model)
    if problem:
        raise SteeringPackError(f"steering pack {pack_id!r}: {problem}")
    _fitted[key] = stamps, pack
    return pack


def list_packs(root, model_path) -> list[dict]:
    """Every pack folder under ``root``, with why it cannot steer the model in ``model_path``."""
    rows = []
    for file in sorted(Path(root).glob(f"*/{PACK_FILE}")):
        row = {"id": file.parent.name, "name": file.parent.name, "description": ""}
        try:
            pack = load_pack(root, row["id"])
            row |= {"name": pack.meta.name, "description": pack.meta.description}
            row["error"] = _misfit(pack, model_path)
        except SteeringPackError as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows
