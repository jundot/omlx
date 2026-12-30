# SPDX-License-Identifier: Apache-2.0
"""Size parsing shared by the CLI, settings and admin routes."""

import math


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


def parse_ssd_min_free_size(value: str) -> int:
    if not isinstance(value, str) or value.strip().startswith("-"):
        raise ValueError("ssd_cache_min_free_size must be a non-negative size string")
    return parse_size(value)


def validate_ssd_auto_ratio(ratio: float) -> None:
    if type(ratio) not in (float, int) or not 0 < ratio <= 1:
        raise ValueError("ssd_cache_auto_ratio must be a number in (0, 1]")


def validate_ssd_auto_policy(ratio: float, reserve: int) -> None:
    validate_ssd_auto_ratio(ratio)
    if type(reserve) is not int or reserve < 0:
        raise ValueError("ssd_cache_min_free_bytes must be a non-negative integer")


def auto_ssd_budget(available: int, ratio: float, reserve: int) -> int:
    """Available includes both free bytes and reclaimable cache files."""
    validate_ssd_auto_policy(ratio, reserve)
    target = available // 2 if ratio == 0.5 else int(available * ratio)
    return min(target, max(0, available - reserve))

