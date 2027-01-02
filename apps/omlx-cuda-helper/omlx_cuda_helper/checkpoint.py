# SPDX-License-Identifier: Apache-2.0
"""Read an MLX checkpoint folder without a GPU library.

Only the safetensors headers and ``config.json`` are read, so the daemon can
plan which layers fit on which GPU before any worker starts.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import re
import struct
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_FLOAT_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
READ_BYTES = 8 << 20
READ_THREADS = 4
UPLOAD_BUFFERS = 2
_PROBE_SECONDS = 0.5


@dataclass(frozen=True)
class Tensor:
    file: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    offset: int


def weight_files(model_dir: str | Path) -> list[str]:
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return ["model.safetensors"]


def tensors(model_dir: str | Path) -> dict[str, Tensor]:
    """Every tensor of the checkpoint, from the headers of the files present."""
    root = Path(model_dir)
    found: dict[str, Tensor] = {}
    for name in weight_files(root):
        path = root / name
        if not path.exists():
            # The host copies only the files a helper's layers need.
            continue
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        for key, spec in header.items():
            if key != "__metadata__":
                start, end = spec["data_offsets"]
                found[key] = Tensor(
                    name,
                    spec["dtype"],
                    tuple(spec["shape"]),
                    end - start,
                    8 + length + start,
                )
    return found


def layer_of(tensor: str) -> int | None:
    """Index of the transformer layer a tensor belongs to, if any."""
    match = _LAYER.search(tensor)
    return int(match.group(1)) if match else None


def memory_plan(
    model_dir: str | Path, resident: Callable[[str], bool]
) -> tuple[int, list[int]]:
    """(bytes outside the layers, bytes per layer) of the tensors a helper loads."""
    shared, per_layer = 0, {}
    for name, tensor in tensors(model_dir).items():
        if not resident(name):
            continue
        layer = layer_of(name)
        if layer is None:
            shared += tensor.nbytes
        else:
            per_layer[layer] = per_layer.get(layer, 0) + tensor.nbytes
    count = max(per_layer) + 1 if per_layer else 0
    return shared, [per_layer.get(i, 0) for i in range(count)]


def open_direct(path: str | Path) -> int:
    """A file descriptor whose reads skip the page cache. Offsets, sizes and
    memory of its reads are whole pages."""
    return os.open(path, os.O_RDONLY | os.O_DIRECT)


def direct_read_error(folder: Path) -> OSError | None:
    """Why a new file in the folder cannot be read without the page cache."""
    try:
        with tempfile.NamedTemporaryFile(dir=folder) as file:
            os.close(open_direct(file.name))
    except OSError as error:
        return error
    return None


def read_direct(fd: int, offset: int, target: memoryview, needed: int) -> None:
    """Fill ``target`` from ``offset`` on; the file may end after ``needed``
    bytes of it."""
    got = 0
    while got < needed:
        count = os.preadv(fd, [target[got:]], offset + got)
        if not count:
            raise OSError(f"the file ends at {offset + got}")
        got += count


def read_rate(model_dir: str | Path) -> float:
    """Bytes per second the disk delivers for the files of the checkpoint."""
    root = Path(model_dir)
    paths = [root / name for name in weight_files(root) if (root / name).exists()]
    largest = max(paths, key=os.path.getsize)
    fd, pieces = open_direct(largest), os.path.getsize(largest) // READ_BYTES
    began = time.perf_counter()

    def read(first: int) -> int:
        target, done = memoryview(mmap.mmap(-1, READ_BYTES)), 0
        for piece in range(first, pieces, READ_THREADS):
            read_direct(fd, piece * READ_BYTES, target, READ_BYTES)
            done += READ_BYTES
            if time.perf_counter() - began > _PROBE_SECONDS:
                break
        return done

    try:
        with ThreadPoolExecutor(READ_THREADS) as pool:
            done = sum(pool.map(read, range(READ_THREADS)))
    finally:
        os.close(fd)
    return done / (time.perf_counter() - began)


def load_config(model_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(model_dir) / "config.json").read_text())


def quantization(config: dict[str, Any], module: str) -> dict[str, Any] | None:
    """Quantization settings of one module path, or None for a dense checkpoint.

    A per-module entry replaces the checkpoint default. Whether the module is
    quantized at all is decided by its tensors (a ``.scales`` tensor exists).
    """
    quant = config.get("quantization") or config.get("quantization_config")
    if not quant:
        return None
    override = quant.get(module)
    if isinstance(override, dict):
        return override
    return {k: v for k, v in quant.items() if not isinstance(v, dict)}


def unpacked_plan(
    model_dir: str | Path, resident: Callable[[str], bool], packed: tuple[str, ...]
) -> tuple[int, list[int]]:
    """``memory_plan`` of a stage that unpacks its quantized linears at load,
    except the tensors with a part of ``packed`` in their name."""
    found, config = tensors(model_dir), load_config(model_dir)

    def unpacked_bytes(name: str) -> int | None:
        stem, _, leaf = name.rpartition(".")
        scales = found.get(f"{stem}.scales")
        if scales is None or any(mark in name for mark in packed):
            return None
        if leaf != "weight":
            return 0
        bits = (quantization(config, stem) or {}).get("bits", 4)
        weights = found[name].nbytes * 8 // bits
        return weights * _FLOAT_BYTES.get(scales.dtype, 4)

    def loaded(name: str) -> bool:
        return resident(name) and unpacked_bytes(name) != 0

    shared, per_layer = memory_plan(model_dir, loaded)
    for name in found:
        size = unpacked_bytes(name) if resident(name) else None
        if size:
            per_layer[layer_of(name)] += size - found[name].nbytes
    return shared, per_layer


def packable(quant: dict[str, Any] | None) -> bool:
    """Whether a stage may keep a quantized linear packed: affine codes only.
    The floating point modes have no 16-bit scales to compute in."""
    return quant is not None and quant.get("mode", "affine") == "affine"


# oQh tensors (see ``oqh``): the input rotation signs name an oQh linear.
OQH_SIGNS = "oqh_signs"
OQH_VERSION = 1


def oqh_version(config: dict[str, Any]) -> int | None:
    """The oQh format version of a checkpoint, None when it has no oQh tensors."""
    block = config.get("omlx_oqh")
    if block is None:
        return None
    return int(block.get("version", 0)) if isinstance(block, dict) else 0


TRELLIS_PARTS = ("tq_words", "tq_rscale", "tq_isign", "tq_osign")


def trellis_growth(index: dict[str, Tensor], name: str) -> int | None:
    """Bytes a trellis matrix grows by when a stage unpacks it to bf16, for its
    ``tq_words`` tensor; None for every other tensor and for expert banks,
    which stay coded."""
    if not name.endswith(".tq_words") or len(index[name].shape) != 2:
        return None
    base = name.removesuffix(".tq_words")
    inputs = math.prod(index[f"{base}.tq_isign"].shape) * 32
    coded = sum(index[f"{base}.{part}"].nbytes for part in TRELLIS_PARTS)
    return index[name].shape[0] * inputs * 2 - coded
