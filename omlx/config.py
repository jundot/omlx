# SPDX-License-Identifier: Apache-2.0
"""Config file utilities shared by the CLI, settings and admin routes."""

import math
import os
from datetime import datetime
from pathlib import Path


def parse_size(size_str: str) -> int:
    """
    Parse a human-readable size string to bytes.

    Args:
        size_str: Size string like "100GB", "50MB", "1TB".

    Returns:
        Size in bytes.
    """
    size_str = size_str.strip().upper()

    units = {
        "B": 1,
        "KB": 1024,
        "MB": 1024**2,
        "GB": 1024**3,
        "TB": 1024**4,
    }

    for unit, multiplier in units.items():
        if size_str.endswith(unit):
            try:
                value = float(size_str[: -len(unit)])
                byte_value = value * multiplier
                if not math.isfinite(byte_value):
                    raise ValueError
                return int(byte_value)
            except ValueError:
                pass

    # Try parsing as plain number (bytes)
    try:
        return int(size_str)
    except ValueError:
        raise ValueError(f"Invalid size string: {size_str}")


def quarantine_corrupt_file(path: Path) -> Path:
    """Move an unreadable config file aside as ``<name>.corrupt-<timestamp>``.

    Never overwrites an existing quarantine copy: appends ``-2``, ``-3``, ...
    when the timestamp collides. The move is atomic and raises ``OSError`` on
    failure so callers never overwrite user data silently.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{path.name}.corrupt-{stamp}"
    index = 1
    while True:
        candidate = path.with_name(base if index == 1 else f"{base}-{index}")
        try:
            # O_EXCL reserves the name atomically, so concurrent callers
            # cannot claim the same quarantine copy.
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            index += 1
            continue
        os.close(fd)
        break
    try:
        os.replace(path, candidate)
    except OSError:
        candidate.unlink(missing_ok=True)
        raise
    return candidate

