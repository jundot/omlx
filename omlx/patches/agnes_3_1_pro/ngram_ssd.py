# SPDX-License-Identifier: Apache-2.0
"""Read Agnes PLE n-gram tables from their Safetensors on demand."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..deepseek_v41.residency import header_with_offset

_SHARD_RE = re.compile(
    r"model\.(?:language_model\.)?layers\.(\d+)"
    r"\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight"
)


@dataclass(frozen=True)
class Plan:
    path: Path
    shards: dict[int, list[tuple[Path, str]]]
    table_bytes: int


def plan_ngram_ssd(model_path: str | Path) -> Plan:
    """Locate every PLE n-gram shard without reading its payload."""
    path = Path(model_path).resolve()
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "agnes_pro":
        raise ValueError("This checkpoint has no Agnes PLE tables")
    index = json.loads((path / "model.safetensors.index.json").read_text())
    found: dict[int, list[tuple[int, Path, str]]] = {}
    table_bytes = 0
    for key, file in index["weight_map"].items():
        match = _SHARD_RE.match(key)
        if match is None:
            continue
        layer, shard = int(match.group(1)), int(match.group(2))
        target = path / file
        info = target.stat()
        entries, _ = header_with_offset(str(target), info.st_size, info.st_mtime_ns)
        if entries[key]["dtype"] != "BF16":
            raise ValueError(f"Unsupported PLE shard dtype: {key}")
        start, end = entries[key]["data_offsets"]
        table_bytes += end - start
        found.setdefault(layer, []).append((shard, target, key))
    return Plan(
        path,
        {
            ordinal: [(file, key) for _, file, key in sorted(entries)]
            for ordinal, (_, entries) in enumerate(sorted(found.items()))
        },
        table_bytes,
    )


class _Load:
    def __init__(self, plan: Plan):
        self.plan = plan

    def shards(self, layer: int) -> list[tuple[Path, str]]:
        return self.plan.shards[layer]


# Module-level state, not a ContextVar: the model loads on a worker thread
# while the pre-load patch runs on the caller's thread, and contextvars do
# not cross thread boundaries.
_active_load: _Load | None = None


def begin_ngram_ssd_load(model_path: str | Path) -> object:
    """Activate on-demand PLE reads for the following model load."""
    global _active_load
    previous = _active_load
    _active_load = _Load(plan_ngram_ssd(model_path))
    return previous


def end_ngram_ssd_load(token: object) -> None:
    global _active_load
    _active_load = token


def ngram_ssd_active() -> bool:
    return _active_load is not None


def is_ple_shard_key(key: str) -> bool:
    return _SHARD_RE.match(key) is not None


_MODEL_OVERHEAD_FACTOR = 1.05


@dataclass(frozen=True)
class ResidencyEstimate:
    """Estimated resident bytes with and without the PLE n-gram table."""

    supported: bool
    checkpoint_bytes: int
    ple_bytes: int
    resident_bytes: int
    mmap_bytes: int

    def force_ssd_offload(self, memory_ceiling: int) -> bool:
        """Return True only when mmap turns an otherwise impossible load viable."""
        return (
            self.supported
            and memory_ceiling > 0
            and self.resident_bytes > memory_ceiling
            and self.mmap_bytes <= memory_ceiling
        )


def agnes_ngram_residency_estimate(model_path: str | Path) -> ResidencyEstimate:
    """Inspect Agnes checkpoint headers without materializing tensor data."""
    path = Path(model_path).expanduser().resolve()
    checkpoint_bytes = sum(file.stat().st_size for file in path.glob("*.safetensors"))
    try:
        ple_bytes = plan_ngram_ssd(path).table_bytes
    except ValueError:
        ple_bytes = 0
    return ResidencyEstimate(
        supported=ple_bytes > 0,
        checkpoint_bytes=checkpoint_bytes,
        ple_bytes=ple_bytes,
        resident_bytes=int(checkpoint_bytes * _MODEL_OVERHEAD_FACTOR),
        mmap_bytes=int(max(0, checkpoint_bytes - ple_bytes) * _MODEL_OVERHEAD_FACTOR),
    )


def open_ngram_embeddings(layer: int) -> list | None:
    """Called by the PLE constructor before allocating resident shards."""
    state = _active_load
    if state is None:
        return None
    from ..deepseek_v41.storage import DiskEngramEmbedding

    return [DiskEngramEmbedding(file, key, None) for file, key in state.shards(layer)]
