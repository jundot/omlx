# SPDX-License-Identifier: Apache-2.0
"""Bytes that load-time expert compaction frees, read from the checkpoint."""

import fcntl
import json
import logging
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ...prefill_helper.streaming import _read as _read_pieces
from ...settings import get_settings
from ..moe_expert_offload import CheckpointExpertStore
from .compact_pack import MIN_SAVING, packed_saving
from .config import ModelConfig
from .loading import _compact_candidates

logger = logging.getLogger(__name__)


def _tensor(plan) -> np.ndarray:
    fcntl.fcntl(plan.fd, fcntl.F_NOCACHE, 1)
    raw = np.empty(plan.nbytes, np.uint8)
    for piece in _read_pieces(plan.fd, plan.offset, raw):
        piece.result()
    return raw.view(plan.np_dtype).reshape(plan.shape)


def _expert_width(plan) -> int:
    words = np.bitwise_or.reduce(_tensor(plan), axis=0)
    codes = (words[:, None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 7
    return (int(np.count_nonzero(codes)) + 7) // 8 * 8


def _layer_saving(
    store: CheckpointExpertStore, prefix: str, pool: ThreadPoolExecutor
) -> int:
    for name in ("w1.scales", "w2.scales"):
        if _tensor(store.plan_tensor(prefix + name)).max() == 255:
            return 0
    weight = prefix + "w2.weight"
    experts = store.spec(weight)[0][0]
    plans = [store.plan_expert(weight, e) for e in range(experts)]
    widths = list(pool.map(_expert_width, plans))
    return packed_saving(experts, sum(widths), MIN_SAVING) if all(widths) else 0


def _cache_file() -> Path:
    return get_settings().base_path / "cache" / "mistral_large5_compact.json"


def _cached_savings() -> dict:
    try:
        return json.loads(_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _store_saving(root: str, stamp: list, saving: int) -> None:
    entries = {**_cached_savings(), root: {"stamp": stamp, "saving": saving}}
    try:
        _cache_file().parent.mkdir(parents=True, exist_ok=True)
        _cache_file().write_text(json.dumps(entries), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not store the compaction estimate: %s", exc)


@lru_cache(maxsize=8)
def _saving(root: str, stamp: tuple) -> int:
    listed = [list(item) for item in stamp]
    try:
        config = json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
        candidates = _compact_candidates(ModelConfig.from_dict(config))
        if not candidates:
            return 0
        cached = _cached_savings().get(root)
        if cached and cached["stamp"] == listed:
            return cached["saving"]
        store = CheckpointExpertStore(root)
        with ThreadPoolExecutor(6) as pool:
            saving = sum(_layer_saving(store, prefix, pool) for prefix in candidates)
    except (OSError, ValueError, KeyError, struct.error) as exc:
        logger.warning("Could not read the expert channels of %s: %s", root, exc)
        return 0
    _store_saving(root, listed, saving)
    return saving


def compaction_saving_bytes(model_path: str | Path) -> int:
    """Bytes the loader's expert packing frees for the checkpoint at ``model_path``.

    Zero when the checkpoint does not qualify or cannot be read. The first call
    for a checkpoint reads every routed down projection.
    """
    path = Path(model_path).resolve()
    stats = [(shard.name, shard.stat()) for shard in sorted(path.glob("*.safetensors"))]
    return _saving(str(path), tuple((n, s.st_size, s.st_mtime_ns) for n, s in stats))
