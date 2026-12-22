# SPDX-License-Identifier: Apache-2.0
"""Steering packs: per-layer directions projected out of residual writers.

A pack is a folder under ``<base_path>/steering/`` with two files:

- ``pack.json``: ``name``, ``model_type``, ``hidden_size``, ``num_layers``,
  ``layers`` (ids or ``"a-b"`` ranges), ``alpha`` (a number, or per layer with
  a ``"default"``), optional ``writers`` (``attn``, ``ffn``, ``engram``),
  ``mtp`` (``last``, ``own`` or ``none``) and ``description``;
- ``directions.safetensors``: float32 ``directions`` of shape
  ``[layers, k, hidden_size]``, orthonormal rows per layer and zero rows where
  a layer has no direction. Rows past ``num_layers`` belong to the draft
  (MTP) stages and are read with ``"mtp": "own"``.

A writer output ``y`` of a steered layer becomes ``y - alpha * R^T (R y)``.
At alpha 1 that equals orthogonalizing the writer's weights against ``R``,
without changing the weights.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

PACK_FILE = "pack.json"
DIRECTIONS_FILE = "directions.safetensors"
WRITERS = ("attn", "ffn", "engram")
MTP_MODES = ("last", "own", "none")
MAX_DIRECTIONS = 4
# Model types whose writers call the steering hooks.
STEERABLE_MODEL_TYPES = ("deepseek_v41",)
_UNIT_TOL = 1e-3
_KEYS = {
    "name",
    "description",
    "model_type",
    "hidden_size",
    "num_layers",
    "layers",
    "alpha",
    "writers",
    "mtp",
}


class SteeringPackError(ValueError):
    """A pack that cannot be loaded or does not fit the model."""


@dataclass(frozen=True, eq=False)
class SteeringPack:
    """A loaded pack; the same object is shared by every request that uses it."""

    pack_id: str
    name: str
    description: str
    sha: str
    model_type: str
    hidden_size: int
    num_layers: int
    layers: frozenset
    alpha: dict
    writers: frozenset
    mtp: str
    directions: np.ndarray = field(repr=False)
    _rows: dict = field(default_factory=dict, repr=False)

    @property
    def cache_key(self) -> str:
        return f"steering:{self.sha}"

    def _layer_rows(self, layer: int):
        cached = self._rows.get(layer)
        if cached is None:
            rows = self.directions[layer]
            rows = rows[np.linalg.norm(rows, axis=-1) > 0]
            cached = mx.array(rows) if len(rows) else False
            self._rows[layer] = cached
        return cached if cached is not False else None

    def direction(self, layer: int, writer: str):
        """``[k, hidden]`` float32 directions for a backbone writer, or None."""
        if layer not in self.layers or writer not in self.writers:
            return None
        return self._layer_rows(layer)

    def draft_direction(self, stage: int, writer: str):
        """Directions for draft stage ``stage`` (layer id ``num_layers + stage``)."""
        if self.mtp == "none" or writer not in self.writers:
            return None
        if self.mtp == "own":
            return self._layer_rows(self.num_layers + stage)
        return self._layer_rows(max(self.layers))

    def alpha_for(self, layer: int) -> float:
        return self.alpha.get(layer, self.alpha["default"])

    def model_error(self, model_type, hidden_size, num_layers, num_draft_layers):
        """Why this pack cannot steer the given model, or None."""
        if model_type != self.model_type:
            return f"pack is for {self.model_type}, the model is {model_type}"
        if hidden_size != self.hidden_size or num_layers != self.num_layers:
            return (
                f"pack is for hidden size {self.hidden_size} and {self.num_layers} "
                f"layers, the model has {hidden_size} and {num_layers}"
            )
        if (
            self.mtp == "own"
            and self.directions.shape[0] < num_layers + num_draft_layers
        ):
            return f"pack has no directions for the {num_draft_layers} draft layers"
        return None

    def config_error(self, config: dict):
        """Why this pack cannot steer the model of ``config`` (its config.json), or None."""
        model_type = config.get("model_type")
        if model_type not in STEERABLE_MODEL_TYPES:
            return f"activation steering does not support {model_type} models"
        text = config.get("text_config") or config
        return self.model_error(
            model_type,
            text.get("hidden_size"),
            text.get("num_hidden_layers"),
            text.get("num_nextn_predict_layers", 0),
        )


def steering_root(base_path) -> Path:
    return Path(base_path) / "steering"


def _parse_layers(spec) -> frozenset:
    if not isinstance(spec, list) or not spec:
        raise SteeringPackError("layers must be a non-empty list")
    out = set()
    for item in spec:
        if isinstance(item, str) and "-" in item:
            lo, hi = item.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        elif isinstance(item, int) and not isinstance(item, bool):
            out.add(item)
        else:
            raise SteeringPackError(f"invalid layer entry {item!r}")
    return frozenset(out)


def _parse_alpha(spec) -> dict:
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return {"default": float(spec)}
    if not isinstance(spec, dict) or "default" not in spec:
        raise SteeringPackError('alpha must be a number or an object with "default"')
    return {
        ("default" if key == "default" else int(key)): float(value)
        for key, value in spec.items()
    }


def _ranges(ids) -> str:
    ids, out, i = sorted(int(v) for v in ids), [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def validate_directions(dirs: np.ndarray) -> None:
    """Raise unless every layer holds orthonormal rows or exact zero rows."""
    if dirs.ndim != 3 or 0 in dirs.shape:
        raise SteeringPackError(
            f"directions must be [layers, k, hidden], got {list(dirs.shape)}"
        )
    if dirs.shape[1] > MAX_DIRECTIONS:
        raise SteeringPackError(
            f"at most {MAX_DIRECTIONS} directions per layer, got {dirs.shape[1]}"
        )
    finite = np.isfinite(dirs).all(axis=(1, 2))
    if not finite.all():
        raise SteeringPackError(
            f"directions are not finite at layers {_ranges(np.flatnonzero(~finite))}"
        )
    d = dirs.astype(np.float64)
    norms = np.linalg.norm(d, axis=-1)
    live = norms > 0
    bad = np.argwhere(live & (np.abs(norms - 1.0) > _UNIT_TOL))[:, 0]
    if len(bad):
        raise SteeringPackError(
            f"directions are not unit norm at layers {_ranges(set(bad))}"
        )
    skewed = [
        layer
        for layer in range(d.shape[0])
        if live[layer].sum() > 1
        and np.abs(
            d[layer][live[layer]] @ d[layer][live[layer]].T - np.eye(live[layer].sum())
        ).max()
        > _UNIT_TOL
    ]
    if skewed:
        raise SteeringPackError(
            f"directions are not orthogonal at layers {_ranges(skewed)}"
        )


def _read(folder: Path) -> SteeringPack:
    meta_bytes = (folder / PACK_FILE).read_bytes()
    dir_bytes = (folder / DIRECTIONS_FILE).read_bytes()
    try:
        meta = json.loads(meta_bytes)
    except ValueError as exc:
        raise SteeringPackError(f"{PACK_FILE} is not valid JSON: {exc}") from None
    if not isinstance(meta, dict):
        raise SteeringPackError(f"{PACK_FILE} must hold an object")
    unknown = set(meta) - _KEYS
    if unknown:
        raise SteeringPackError(f"unknown keys in {PACK_FILE}: {sorted(unknown)}")
    for key in ("name", "model_type", "hidden_size", "num_layers", "layers", "alpha"):
        if key not in meta:
            raise SteeringPackError(f"{PACK_FILE} has no {key!r}")
    arrays = mx.load(str(folder / DIRECTIONS_FILE))
    if set(arrays) != {"directions"}:
        raise SteeringPackError(f"{DIRECTIONS_FILE} must hold one array 'directions'")
    raw = arrays["directions"]
    if raw.dtype != mx.float32:
        raise SteeringPackError(f"directions must be float32, got {raw.dtype}")
    dirs = np.array(raw)
    validate_directions(dirs)
    hidden, num_layers = int(meta["hidden_size"]), int(meta["num_layers"])
    if dirs.shape[2] != hidden:
        raise SteeringPackError(
            f"directions have width {dirs.shape[2]}, hidden_size is {hidden}"
        )
    if dirs.shape[0] < num_layers:
        raise SteeringPackError(
            f"directions cover {dirs.shape[0]} layers, num_layers is {num_layers}"
        )
    layers = _parse_layers(meta["layers"])
    empty = [
        layer
        for layer in layers
        if not 0 <= layer < num_layers or not dirs[layer].any()
    ]
    if empty:
        raise SteeringPackError(
            f"pack steers layers without directions: {_ranges(empty)}"
        )
    writers = frozenset(meta.get("writers", WRITERS))
    if not writers or writers - set(WRITERS):
        raise SteeringPackError(
            f"writers must be a non-empty subset of {list(WRITERS)}"
        )
    mtp = meta.get("mtp", "last")
    if mtp not in MTP_MODES:
        raise SteeringPackError(f"mtp must be one of {list(MTP_MODES)}")
    sha = hashlib.sha256(
        hashlib.sha256(meta_bytes).digest() + hashlib.sha256(dir_bytes).digest()
    ).hexdigest()[:16]
    return SteeringPack(
        pack_id=folder.name,
        name=str(meta["name"]),
        description=str(meta.get("description", "")),
        sha=sha,
        model_type=str(meta["model_type"]),
        hidden_size=hidden,
        num_layers=num_layers,
        layers=layers,
        alpha=_parse_alpha(meta["alpha"]),
        writers=writers,
        mtp=mtp,
        directions=dirs,
    )


_lock = threading.Lock()
_loaded: dict = {}


def load_pack(root, pack_id: str) -> SteeringPack:
    """The pack ``root/pack_id``, reloaded when one of its files changes."""
    folder = Path(root) / pack_id
    if Path(pack_id).name != pack_id or pack_id.startswith("."):
        raise SteeringPackError(f"invalid steering pack id {pack_id!r}")
    try:
        stamp = tuple(
            (folder / name).stat().st_mtime_ns for name in (PACK_FILE, DIRECTIONS_FILE)
        )
    except FileNotFoundError:
        raise SteeringPackError(
            f"steering pack {pack_id!r} not found in {root}"
        ) from None
    with _lock:
        hit = _loaded.get(folder)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    pack = _read(folder)
    with _lock:
        _loaded[folder] = (stamp, pack)
    return pack


def pack_for_model(root, pack_id: str, model_path) -> SteeringPack:
    """The pack ``root/pack_id``, checked against the model in ``model_path``."""
    pack = load_pack(root, pack_id)
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError) as exc:
        raise SteeringPackError(f"cannot read the model's config.json: {exc}") from None
    error = pack.config_error(config)
    if error:
        raise SteeringPackError(f"steering pack {pack_id!r}: {error}")
    return pack


def list_packs(root) -> list[dict]:
    """Every pack folder under ``root``, with the error of a broken one."""
    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for folder in sorted(p for p in root.iterdir() if (p / PACK_FILE).is_file()):
        try:
            pack = load_pack(root, folder.name)
        except (SteeringPackError, OSError, ValueError) as exc:
            out.append({"id": folder.name, "name": folder.name, "error": str(exc)})
            continue
        out.append(
            {
                "id": pack.pack_id,
                "name": pack.name,
                "description": pack.description,
                "model_type": pack.model_type,
                "hidden_size": pack.hidden_size,
                "num_layers": pack.num_layers,
                "error": None,
            }
        )
    return out
