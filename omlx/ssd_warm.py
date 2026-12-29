"""Standalone warmer for SSD prefix-cache block files.

Reading these files from inside the server process starves on GIL and
thread contention while inference streams, so the scheduler runs this
module in a subprocess: ``python -m omlx.ssd_warm``. The reads warm the
kernel page cache, which the prefix restore later hits.

Lives at the package root and stays stdlib-only on purpose: the parent
``omlx.cache`` package init pulls in mlx, and the subprocess must start
without it.

``ARRAYS_FAMILY_CLASS_NAMES`` mirrors the class names that
``CacheTypeRegistry.is_arrays_family`` classifies as arrays-family for
the on-disk safetensors naming; a test keeps the two in sync.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import BinaryIO

ROTATING_CACHE_TYPES = (
    "RotatingKVCache",
    "BatchRotatingKVCache",
    "BufferedRotatingKVCache",
    "PrefillReadyRotatingKVCache",
)

ARRAYS_FAMILY_CLASS_NAMES = (
    "ArraysCache",
    "SizedArraysCache",
)


def rotating_prefixes(layer_cache_types: list[str] | None) -> tuple[str, ...]:
    return tuple(
        f"layer_{i}_"
        for i, kind in enumerate(layer_cache_types or ())
        if kind in ROTATING_CACHE_TYPES
    )


def superseded_snapshots(
    f: BinaryIO, size: int, include_recurrent: bool
) -> list[tuple[int, int]]:
    length = int.from_bytes(f.read(8), "little")
    if not 0 < length <= min(size - 8, 8 * 1024**2):
        return []
    try:
        header = json.loads(f.read(length))
        types = json.loads(header["__metadata__"]["layer_cache_types"])
        prefixes = rotating_prefixes(types)
        if include_recurrent:
            prefixes += tuple(
                f"layer_{i}_state_"
                for i, kind in enumerate(types)
                if kind in ARRAYS_FAMILY_CLASS_NAMES
            )
        if not prefixes:
            return []
        base = 8 + length
        skips = []
        for name, tensor in header.items():
            if name.startswith(prefixes):
                start, end = tensor["data_offsets"]
                if type(start) is not int or type(end) is not int:
                    return []
                if not 0 <= start <= end <= size - base:
                    return []
                skips.append((base + start, base + end))
        return sorted(skips)
    except (KeyError, ValueError, TypeError, RecursionError):
        return []


def warm_files(
    files: list[tuple[str, int]],
    stop: threading.Event,
    skip_superseded_recurrent: bool = False,
    chunk_bytes: int = 8 * 1024**2,
) -> tuple[int, int]:
    """Warm the pages consumed by a prefix restore.

    Rotating snapshots are read from the last file only, as the restore does.
    Plain file I/O without MLX, so it can run beside inference. Returns
    the number of files and bytes read. Stops early once ``stop`` is set.
    """
    view = memoryview(bytearray(chunk_bytes))
    n_files = 0
    n_bytes = 0
    for i, (path, _size) in enumerate(files):
        try:
            with open(path, "rb", buffering=0) as f:
                size = os.fstat(f.fileno()).st_size
                skips = []
                if i + 1 < len(files):
                    skips = superseded_snapshots(f, size, skip_superseded_recurrent)
                    n_bytes += f.tell()
                    if stop.is_set():
                        return n_files, n_bytes
                for start, end in [*skips, (size, size)]:
                    left = start - f.tell()
                    while left > 0:
                        got = f.readinto(view[:left])
                        if not got:
                            break
                        n_bytes += got
                        left -= got
                        if stop.is_set():
                            return n_files, n_bytes
                    if end > f.tell():
                        f.seek(end)
        except OSError as exc:
            print(f"ssd_warm skipped {path}: {exc}", file=sys.stderr)
            continue
        n_files += 1
    return n_files, n_bytes


def main() -> None:
    spec = json.load(sys.stdin)
    stop = threading.Event()
    n_files, n_bytes = warm_files(
        [(path, size) for path, size in spec["files"]],
        stop,
        bool(spec.get("skip_superseded_recurrent", False)),
    )
    json.dump({"files": n_files, "bytes": n_bytes}, sys.stdout)


if __name__ == "__main__":
    main()
