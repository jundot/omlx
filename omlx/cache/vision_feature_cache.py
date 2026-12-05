# SPDX-License-Identifier: Apache-2.0
"""
Vision feature cache with memory LRU and SSD persistence.

Caches the output of vision_tower + projector (image features projected
into language model space) keyed by (model_name, image_hash). This avoids
re-running the vision encoder when the same image appears with different
text contexts across multi-turn conversations.

Two-tier caching:
- In-memory LRU (OrderedDict): fast lookup for recently seen images
- SSD persistence (safetensors): survives engine restarts

Uses the same safetensors serialization infrastructure as PagedSSDCacheManager
for consistency and bfloat16 support.
"""

import errno
import hashlib
import json
import logging
import os
import queue
import threading
import time
import weakref
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx

from .paged_ssd_cache import (
    _STALE_TMP_CLEANUP_SECONDS,
    _extract_tensor_bytes,
    _fsync_parent_dir,
    _safetensors_header,
    _unique_tmp_path,
    _write_safetensors_no_mx,
)

logger = logging.getLogger(__name__)

# Hex chars for subdirectory bucketing
_SUBDIR_CHARS = "0123456789abcdef"


def _composite_key(model_name: str, image_hash: str) -> str:
    """Build a composite cache key from model name and image hash."""
    return f"{model_name}:{image_hash}"


def _composite_hash(model_name: str, image_hash: str) -> str:
    """Compute a SHA256 hex digest for SSD file naming.

    Using a hash avoids filesystem issues with long model paths
    and ensures uniform directory distribution.
    """
    return hashlib.sha256(
        f"{model_name}:{image_hash}".encode()
    ).hexdigest()


@dataclass
class VisionFeatureSSDEntry:
    """Metadata for a cached vision feature stored on SSD."""

    image_hash: str
    model_name: str
    file_path: Path
    file_size: int
    created_at: float
    last_access: float
    num_tensors: int = 1  # 1 for single image, N for multi-image list
    grid: Optional[List[int]] = None  # Per-image patch grid [t, h, w].


class _VisionSSDDirectory:
    def __init__(self, max_size_bytes: int, ttl_seconds: int):
        self.max_size_bytes = max_size_bytes
        self.ttl_seconds = ttl_seconds
        self.index: OrderedDict[str, VisionFeatureSSDEntry] = OrderedDict()
        self.lock = threading.Lock()
        self.writer_lock = threading.Lock()
        self.generation = 0
        self.total_size = 0
        self.pending: set[str] = set()
        self.unreclaimed: dict[Path, int] = {}
        self.temporary: dict[Path, float] = {}

    def is_expired(self, entry: VisionFeatureSSDEntry, now: float) -> bool:
        return self.ttl_seconds > 0 and now - entry.last_access >= self.ttl_seconds

    def lookup(self, key: str, now: float) -> VisionFeatureSSDEntry | None:
        entry = self.index.get(key)
        if entry is not None and self.is_expired(entry, now):
            self.remove(key, "expired")
            return None
        return entry

    def discard_file(self, path: Path, action: str, size_hint: int = 0) -> None:
        previous_size = self.unreclaimed.pop(path, 0)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            try:
                size = path.stat().st_size
            except OSError:
                size = previous_size or size_hint
            self.unreclaimed[path] = size
            self.total_size += size - previous_size
            logger.warning("Failed to %s vision cache file %s: %s", action, path, exc)
        else:
            self.total_size -= previous_size

    def remove(self, key: str, reason: str) -> None:
        entry = self.index.pop(key)
        self.total_size -= entry.file_size
        self.discard_file(entry.file_path, f"remove {reason}", entry.file_size)

    def evict(self, incoming_size: int = 0) -> bool:
        now = time.time()
        for path, seen_mtime in tuple(self.temporary.items()):
            if now - seen_mtime <= _STALE_TMP_CLEANUP_SECONDS:
                continue
            try:
                stat = path.stat()
            except FileNotFoundError:
                del self.temporary[path]
            except OSError:
                continue
            else:
                if now - stat.st_mtime > _STALE_TMP_CLEANUP_SECONDS:
                    del self.temporary[path]
                    self.discard_file(path, "clean up", stat.st_size)
                else:
                    self.temporary[path] = stat.st_mtime
        if self.total_size + incoming_size > self.max_size_bytes:
            for path in tuple(self.unreclaimed):
                self.discard_file(path, "remove unusable")
                if self.total_size + incoming_size <= self.max_size_bytes:
                    break
        while self.index:
            key, oldest = next(iter(self.index.items()))
            if self.is_expired(oldest, now):
                self.remove(key, "expired")
            elif self.total_size + incoming_size > self.max_size_bytes:
                self.remove(key, "evicted")
            else:
                break
        return self.total_size + incoming_size <= self.max_size_bytes


_SSD_DIRECTORIES: weakref.WeakValueDictionary[Path, _VisionSSDDirectory] = (
    weakref.WeakValueDictionary()
)
_SSD_DIRECTORIES_LOCK = threading.Lock()


def _clear_vision_ssd_files(cache_dir: Path) -> None:
    if cache_dir.is_symlink():
        raise OSError(f"Vision SSD cache directory is a symlink: {cache_dir}")
    for shard in _SUBDIR_CHARS:
        directory = cache_dir / shard
        if directory.is_symlink():
            raise OSError(f"Vision SSD cache shard is a symlink: {directory}")
        if directory.is_dir():
            for path in directory.iterdir():
                if path.suffix == ".safetensors":
                    path.unlink(missing_ok=True)


def configure_vision_ssd_directory(
    cache_dir: Path, max_size_bytes: int, ttl_seconds: int
) -> None:
    """Apply vision SSD settings without changing model or KV cache state."""
    with _SSD_DIRECTORIES_LOCK:
        if cache_dir.is_symlink():
            if not max_size_bytes:
                _clear_vision_ssd_files(cache_dir)
            return
        store = _SSD_DIRECTORIES.get(cache_dir.resolve())
        if store is None:
            if not max_size_bytes:
                _clear_vision_ssd_files(cache_dir)
            return
        with store.writer_lock, store.lock:
            if not max_size_bytes or not store.max_size_bytes:
                _clear_vision_ssd_files(cache_dir)
                store.generation += 1
                store.index.clear()
                store.unreclaimed.clear()
                store.temporary.clear()
                store.total_size = 0
            store.max_size_bytes = max_size_bytes
            store.ttl_seconds = ttl_seconds
            store.evict()


class VisionFeatureSSDCache:
    """Two-tier vision feature cache: in-memory LRU + SSD persistence.

    Args:
        cache_dir: SSD storage directory. None for memory-only mode.
        max_size_bytes: Maximum SSD cache size in bytes (default 10 GiB).
        ttl_seconds: SSD idle expiration in seconds. Zero disables expiration.
        max_memory_entries: Maximum in-memory LRU entries (default 20).
        max_memory_bytes: Maximum in-memory LRU size in bytes (default 1GB).
        numerics: The model's numerics revision. Features stored under another
            revision never match.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        max_size_bytes: int = 10 * 1024**3,
        max_memory_entries: int = 20,
        max_memory_bytes: int = 1024**3,
        numerics: str | None = None,
        ttl_seconds: int = 0,
    ):
        if cache_dir is not None and cache_dir.is_symlink():
            logger.warning("Vision SSD cache directory is a symlink: %s", cache_dir)
            cache_dir = None
        self._cache_dir = cache_dir.resolve() if cache_dir is not None else None
        self._numerics = numerics
        self._max_memory_entries = max_memory_entries
        self._max_memory_bytes = max_memory_bytes

        # In-memory LRU cache: composite_key -> mx.array (or list[mx.array])
        self._memory_cache: OrderedDict[str, Any] = OrderedDict()
        self._memory_bytes = 0
        self._memory_entry_bytes: Dict[str, int] = {}
        # Lets a cache hit rebuild placeholder tokens without the processor.
        self._memory_grid: Dict[str, List[int]] = {}
        self._memory_lock = threading.Lock()

        self._ssd: _VisionSSDDirectory | None = None
        self._write_queue: queue.Queue = queue.Queue(maxsize=32)
        self._writer_shutdown = threading.Event()
        self._writer_thread: threading.Thread | None = None

        # Stats
        self._stats: Dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "ssd_loads": 0,
            "errors": 0,
        }

        if self._cache_dir is not None:
            with _SSD_DIRECTORIES_LOCK:
                self._ssd = _SSD_DIRECTORIES.get(self._cache_dir)
                if self._ssd is None:
                    self._ssd = _VisionSSDDirectory(max_size_bytes, ttl_seconds)
                    if max_size_bytes:
                        self._cache_dir.mkdir(parents=True, exist_ok=True)
                        self._scan_existing_files()
                        self._ssd.evict()
                    else:
                        try:
                            _clear_vision_ssd_files(cache_dir)
                        except OSError as exc:
                            logger.warning(
                                "Unable to clear disabled vision SSD cache: %s", exc
                            )
                    _SSD_DIRECTORIES[self._cache_dir] = self._ssd
            self._writer_thread = threading.Thread(
                target=self._writer_loop, daemon=True, name="vision-cache-writer"
            )
            self._writer_thread.start()

    def get(self, image_hash: str, model_name: str) -> Optional[Any]:
        """Look up cached vision features.

        Checks memory LRU first, then SSD. Returns None on miss.

        Args:
            image_hash: SHA256 hash from compute_image_hash().
            model_name: Model path for cache isolation.

        Returns:
            Cached mx.array features, or None on miss.
        """
        model_name = self._model_key(model_name)
        key = _composite_key(model_name, image_hash)

        with self._memory_lock:
            features = self._memory_cache.get(key)
            if features is not None:
                self._memory_cache.move_to_end(key)
        if features is not None:
            if self._ssd is not None:
                with self._ssd.lock:
                    self._touch_ssd(key)
            self._stats["hits"] += 1
            return features

        # Check SSD
        if self._ssd is not None:
            features = self._load_from_ssd(key)
            if features is not None:
                # Promote to memory cache
                with self._ssd.lock:
                    entry = self._ssd.lookup(key, time.time())
                    grid = entry.grid if entry is not None else None
                with self._memory_lock:
                    resident = self._memory_put(key, features)
                    if grid is not None and resident:
                        self._memory_grid[key] = grid
                self._stats["hits"] += 1
                self._stats["ssd_loads"] += 1
                return features

        self._stats["misses"] += 1
        return None

    def put(
        self,
        image_hash: str,
        model_name: str,
        features: Any,
        grid: Optional[List[int]] = None,
    ) -> None:
        """Store vision features in the cache.

        Must be called after mx.eval(features) on the MLX executor thread.

        Args:
            image_hash: SHA256 hash from compute_image_hash().
            model_name: Model path for cache isolation.
            features: Evaluated mx.array (or list of mx.array for multi-image).
            grid: Optional per-image patch grid ``[t, h, w]``.
        """
        if not self._features_finite(features):
            logger.warning(
                "Refusing to cache non-finite vision features for %s (%s)",
                model_name,
                image_hash[:16],
            )
            return

        model_name = self._model_key(model_name)
        key = _composite_key(model_name, image_hash)

        # Store in memory LRU
        with self._memory_lock:
            resident = self._memory_put(key, features)
            if grid is not None and resident:
                self._memory_grid[key] = list(grid)

        # Enqueue SSD write
        if self._ssd is not None:
            self._enqueue_ssd_write(key, image_hash, model_name, features, grid)

        self._stats["saves"] += 1

    def get_grid(self, image_hash: str, model_name: str) -> Optional[List[int]]:
        """Return the cached patch grid ``[t, h, w]``, or None if not stored."""
        key = _composite_key(self._model_key(model_name), image_hash)
        with self._memory_lock:
            grid = self._memory_grid.get(key)
        if grid is not None:
            return grid
        if self._ssd is not None:
            with self._ssd.lock:
                entry = self._ssd.lookup(key, time.time())
                return entry.grid if entry is not None else None
        return None

    def _model_key(self, model_name: str) -> str:
        # Stored in SSD metadata too, so the revision survives a restart scan.
        if self._numerics is None:
            return model_name
        return f"{model_name}#numerics={self._numerics}"

    def close(self) -> None:
        """Shut down the background writer and flush pending writes."""
        with self._memory_lock:
            self._memory_cache.clear()
            self._memory_grid.clear()
            self._memory_entry_bytes.clear()
            self._memory_bytes = 0
        if self._writer_thread is not None:
            self._writer_shutdown.set()
            with suppress(queue.Full):
                self._write_queue.put_nowait(None)
            self._writer_thread.join(timeout=10.0)
            if not self._writer_thread.is_alive():
                self._ssd = None
                self._writer_thread = None
        logger.debug(
            "Vision feature cache closed: %s",
            {k: v for k, v in self._stats.items() if v > 0},
        )

    @property
    def ssd_enabled(self) -> bool:
        """Return whether this cache has an enabled SSD tier."""
        return self._ssd is not None and self._ssd.max_size_bytes > 0

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of cache statistics."""
        return dict(self._stats)

    # ── Memory LRU helpers ──────────────────────────────────────────

    def _memory_put(self, key: str, features: Any) -> bool:
        """Insert into memory LRU, evicting oldest if over limits.

        Returns False when an entry larger than the budget evicts itself.

        Caller must hold _memory_lock.
        """
        nbytes = self._features_bytes(features)
        if key in self._memory_cache:
            self._memory_cache.move_to_end(key)
            self._memory_bytes += nbytes - self._memory_entry_bytes.get(key, 0)
        else:
            self._memory_bytes += nbytes
        self._memory_cache[key] = features
        self._memory_entry_bytes[key] = nbytes

        # Evict oldest if over either limit, including after a replace.
        while self._memory_cache and (
            self._memory_bytes > self._max_memory_bytes
            or len(self._memory_cache) > self._max_memory_entries
        ):
            evicted_key, _ = self._memory_cache.popitem(last=False)
            self._memory_bytes -= self._memory_entry_bytes.pop(evicted_key, 0)
            self._memory_grid.pop(evicted_key, None)
        return key in self._memory_cache

    @staticmethod
    def _features_bytes(features: Any) -> int:
        """Accounted bytes of a cached feature tensor (or tensor list)."""
        if isinstance(features, (list, tuple)):
            return sum(int(f.nbytes) for f in features)
        return int(features.nbytes)

    @staticmethod
    def _features_finite(features: mx.array | list[mx.array]) -> bool:
        tensors = features if isinstance(features, (list, tuple)) else [features]
        return mx.stack([mx.isfinite(t).all() for t in tensors]).all().item()

    # ── SSD persistence ─────────────────────────────────────────────

    def _file_path_for_key(self, key: str) -> Path:
        """Compute SSD file path from composite key."""
        h = hashlib.sha256(key.encode()).hexdigest()
        subdir = h[0]
        return self._cache_dir / subdir / f"{h}.safetensors"

    def _enqueue_ssd_write(
        self,
        key: str,
        image_hash: str,
        model_name: str,
        features: Any,
        grid: Optional[List[int]] = None,
    ) -> None:
        """Extract tensor bytes and enqueue background SSD write."""
        with self._ssd.lock:
            if key in self._ssd.pending or self._touch_ssd(key):
                return
            if (
                not self._ssd.max_size_bytes
                or self._features_bytes(features) > self._ssd.max_size_bytes
            ):
                return
            self._ssd.pending.add(key)
            generation = self._ssd.generation

        try:
            if isinstance(features, (list, tuple)):
                tensors_raw = {
                    f"feature_{i}": _extract_tensor_bytes(feat)
                    for i, feat in enumerate(features)
                }
            else:
                tensors_raw = {"feature": _extract_tensor_bytes(features)}

            now = time.time()
            metadata = {
                "image_hash": image_hash,
                "model_name": model_name,
                "num_tensors": str(len(tensors_raw)),
                "created_at": str(now),
            }
            if grid is not None:
                metadata["grid_thw"] = json.dumps(list(grid))
            entry = VisionFeatureSSDEntry(
                image_hash=image_hash,
                model_name=model_name,
                file_path=self._file_path_for_key(key),
                file_size=0,
                created_at=now,
                last_access=now,
                num_tensors=len(tensors_raw),
                grid=list(grid) if grid is not None else None,
            )
            self._write_queue.put_nowait(
                (key, tensors_raw, metadata, entry, generation)
            )
        except queue.Full:
            with self._ssd.lock:
                self._ssd.pending.discard(key)
        except (
            BufferError,
            KeyError,
            MemoryError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            logger.debug("Failed to prepare vision feature for SSD write: %s", exc)
            with self._ssd.lock:
                self._ssd.pending.discard(key)

    def _touch_ssd(self, key: str) -> bool:
        now = time.time()
        entry = self._ssd.lookup(key, now)
        if entry is None:
            return False
        try:
            os.utime(entry.file_path, (now, now))
        except FileNotFoundError:
            self._ssd.remove(key, "missing")
            return False
        except OSError as exc:
            logger.warning(
                "Failed to update vision cache access time for %s: %s",
                entry.file_path,
                exc,
            )
        entry.last_access = now
        self._ssd.index.move_to_end(key)
        return True

    def _load_from_ssd(self, key: str) -> Optional[Any]:
        """Load cached features from SSD.

        Args:
            key: Composite cache key.

        Returns:
            mx.array (or list[mx.array]) if found, None otherwise.
        """
        with self._ssd.lock:
            entry = self._ssd.lookup(key, time.time())
            if entry is None:
                return None
            file_path = entry.file_path
            num_tensors = entry.num_tensors

        try:
            if not file_path.exists():
                # File was deleted externally
                with self._ssd.lock:
                    if self._ssd.index.get(key) is entry:
                        self._ssd.remove(key, "missing")
                return None

            arrays = mx.load(str(file_path))

            if num_tensors == 1 and "feature" in arrays:
                features = arrays["feature"]
            else:
                features = []
                for i in range(num_tensors):
                    tensor_key = f"feature_{i}"
                    if tensor_key in arrays:
                        features.append(arrays[tensor_key])
                    else:
                        logger.warning(
                            "Missing tensor %s in %s", tensor_key, file_path
                        )
                        return None

            if not self._features_finite(features):
                raise ValueError("cached vision features contain NaN or Inf")

            # Update access time
            with self._ssd.lock:
                if self._ssd.index.get(key) is not entry or not self._touch_ssd(key):
                    return None

            return features

        except Exception as e:
            logger.warning("Failed to load vision features from %s: %s", file_path, e)
            self._stats["errors"] += 1
            with self._ssd.lock:
                if self._ssd.index.get(key) is entry:
                    self._ssd.remove(key, "unusable")
            return None

    def _scan_existing_files(self) -> None:
        """Scan SSD cache directory for existing files and rebuild index."""
        if self._cache_dir is None:
            return

        scanned = 0
        indexed = 0
        errors = 0

        for subdir_char in _SUBDIR_CHARS:
            subdir_path = self._cache_dir / subdir_char
            if subdir_path.is_symlink() or not subdir_path.is_dir():
                continue

            for file_path in subdir_path.glob("*.safetensors"):
                digest, temporary, _ = file_path.stem.partition("_tmp")
                if (
                    len(digest) != 64
                    or digest[0] != subdir_char
                    or any(char not in _SUBDIR_CHARS for char in digest)
                ):
                    continue
                scanned += 1
                size = 0
                try:
                    file_stat = file_path.stat()
                    size = file_stat.st_size
                    if temporary:
                        self._ssd.temporary[file_path] = file_stat.st_mtime
                        continue
                    _, metadata = mx.load(str(file_path), return_metadata=True)
                    image_hash = metadata.get("image_hash", "")
                    model_name = metadata.get("model_name", "")
                    num_tensors = int(metadata.get("num_tensors", "1"))
                    key = _composite_key(model_name, image_hash)
                    if (
                        not image_hash
                        or not model_name
                        or self._file_path_for_key(key) != file_path
                    ):
                        raise ValueError(
                            "vision cache file name does not match its metadata"
                        )

                    grid = None
                    grid_raw = metadata.get("grid_thw")
                    if grid_raw:
                        try:
                            parsed = json.loads(grid_raw)
                            if (
                                isinstance(parsed, list)
                                and len(parsed) == 3
                                and all(isinstance(v, int) for v in parsed)
                            ):
                                grid = parsed
                        except (ValueError, TypeError):
                            grid = None

                    entry = VisionFeatureSSDEntry(
                        image_hash=image_hash,
                        model_name=model_name,
                        file_path=file_path,
                        file_size=file_stat.st_size,
                        created_at=file_stat.st_ctime,
                        last_access=file_stat.st_mtime,
                        num_tensors=num_tensors,
                        grid=grid,
                    )
                    self._ssd.index[key] = entry
                    self._ssd.total_size += file_stat.st_size
                    indexed += 1

                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed to read vision cache file %s: %s", file_path, exc
                    )
                    self._ssd.discard_file(file_path, "remove unusable", size)
                    errors += 1

        self._ssd.index = OrderedDict(
            sorted(self._ssd.index.items(), key=lambda item: item[1].last_access)
        )
        if scanned > 0:
            logger.info(
                "Vision feature SSD cache scan: scanned=%d, indexed=%d, errors=%d, "
                "total_size=%.1fMB",
                scanned,
                indexed,
                errors,
                self._ssd.total_size / (1024 * 1024),
            )

    # ── Background writer ───────────────────────────────────────────

    def _writer_loop(self) -> None:
        """Background writer thread. Writes safetensors files using pure Python I/O."""
        while True:
            with self._ssd.lock:
                self._ssd.evict()
            try:
                item = self._write_queue.get(timeout=1.0)
            except queue.Empty:
                if self._writer_shutdown.is_set():
                    break
                continue
            if item is None:
                break

            key, tensors_raw, metadata, entry, generation = item
            file_path = entry.file_path
            temp_path = None
            with self._ssd.writer_lock:
                try:
                    if file_path.parent.is_symlink():
                        continue
                    _, file_size = _safetensors_header(tensors_raw, metadata)
                    with self._ssd.lock:
                        if (
                            generation != self._ssd.generation
                            or file_size > self._ssd.max_size_bytes
                            or not self._ssd.evict(file_size)
                        ):
                            continue
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    temp_path = _unique_tmp_path(file_path)
                    actual_size = _write_safetensors_no_mx(
                        str(temp_path), tensors_raw, metadata
                    )

                    with self._ssd.lock:
                        now = time.time()
                        os.utime(temp_path, (now, now))
                        os.replace(temp_path, file_path)
                        entry.file_size = actual_size
                        entry.last_access = now
                        self._ssd.index[key] = entry
                        self._ssd.total_size += actual_size - self._ssd.unreclaimed.pop(
                            file_path, 0
                        )
                    _fsync_parent_dir(file_path)
                except (OSError, MemoryError) as exc:
                    if isinstance(exc, OSError) and exc.errno in (
                        errno.ENOSPC,
                        errno.EDQUOT,
                    ):
                        logger.warning("Vision cache disk full: %s", exc)
                    else:
                        logger.warning("Vision cache background write failed: %s", exc)
                    self._stats["errors"] += 1
                    with self._ssd.lock:
                        if key in self._ssd.index:
                            self._ssd.remove(key, "unusable")
                        else:
                            self._ssd.discard_file(file_path, "clean up")
                        if temp_path is not None:
                            self._ssd.discard_file(temp_path, "clean up")
                finally:
                    with self._ssd.lock:
                        self._ssd.pending.discard(key)
