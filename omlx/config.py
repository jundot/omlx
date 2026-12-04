# SPDX-License-Identifier: Apache-2.0
"""Size parsing shared by the CLI, settings and admin routes."""

import math

DEFAULT_VISION_SSD_CACHE_SIZE = "10GB"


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


def validate_vision_ssd_cache_max_size(value: object) -> None:
    """Validate an explicit, non-negative vision SSD cache size."""
    if not isinstance(value, str):
        raise ValueError("must be a size string")
    text = value.strip().upper()
    if text.startswith("-"):
        raise ValueError("must be non-negative")
    if parse_size(text) == 0 and text not in {"0", "0B", "0KB", "0MB", "0GB", "0TB"}:
        raise ValueError("must be at least one byte or exactly zero to clear the cache")
