"""Standalone warmer for SSD prefix-cache block files.

Reading these files from inside the server process starves on GIL and
thread contention while inference streams, so the scheduler runs this
module in a subprocess: ``python -m omlx.ssd_warm``. The reads warm the
kernel page cache, which the prefix restore later hits.

Lives at the package root and stays stdlib-only on purpose: the parent
``omlx.cache`` package init pulls in mlx, and the subprocess must start
without it.

Reads every file end to end instead of only the live snapshot regions:
on a cold disk the scattered seeks around the superseded snapshots cost
far more than the bytes they save.
"""

from __future__ import annotations

import json
import os
import sys
import threading

ROTATING_CACHE_TYPES = (
    "RotatingKVCache",
    "BatchRotatingKVCache",
    "BufferedRotatingKVCache",
    "PrefillReadyRotatingKVCache",
)


def rotating_prefixes(layer_cache_types: list[str] | None) -> tuple[str, ...]:
    return tuple(
        f"layer_{i}_"
        for i, kind in enumerate(layer_cache_types or ())
        if kind in ROTATING_CACHE_TYPES
    )


def warm_files(
    files: list[tuple[str, int]],
    stop: threading.Event,
    chunk_bytes: int = 8 * 1024**2,
) -> tuple[int, int]:
    """Warm the pages consumed by a prefix restore.

    Plain sequential file I/O without MLX, so it can run beside
    inference. Returns the number of files and bytes read. Stops early
    once ``stop`` is set.
    """
    view = memoryview(bytearray(chunk_bytes))
    n_files = 0
    n_bytes = 0
    for path, _size in files:
        try:
            with open(path, "rb", buffering=0) as f:
                while True:
                    got = f.readinto(view)
                    if not got:
                        break
                    n_bytes += got
                    if stop.is_set():
                        return n_files, n_bytes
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
    )
    json.dump({"files": n_files, "bytes": n_bytes}, sys.stdout)


if __name__ == "__main__":
    main()
