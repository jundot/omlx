# SPDX-License-Identifier: Apache-2.0
"""Sync-before-clear primitive for the Metal buffer cache.

``mx.clear_cache()`` releases buffers from MLX's Metal buffer pool. If work
that references those buffers is still in flight, the driver can hit a
kernel panic, so every cache clear in oMLX has to drain the stream that
carried the work first. This module is the single home for that primitive
plus the lock that keeps it from racing the async store-cache worker.

Callers on an inference thread pass the stream their work rode on (the
per-engine stream for scheduler paths, ``BatchGenerator._stream`` inside
mlx-lm patches, the dependency's own stream where the dependency dispatched
the work). An mlx ``ThreadLocalStream`` resolves to a different concrete
``mx.Stream`` per calling thread, so the drain only covers the stream it is
given, resolved on the calling thread.
"""

import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.generate import generation_stream

from .fatal import exit_if_gpu_submissions_ignored
from .proc_memory import get_graphics_footprint

# Module-level alias so callers can fall back to mlx-lm's default stream
# when no per-engine stream is provided.
_default_generation_stream = generation_stream

# Serializes Metal buffer-protocol access from the async store-cache worker
# against inference-thread mx.clear_cache / mx.synchronize calls that can
# invalidate the underlying buffer pool. Closes a SIGABRT path where
# _async_store_cache_worker reads tensor bytes via memoryview while the
# inference thread concurrently issues a reclaim-triggering mx op.
# See: https://github.com/jundot/omlx/issues/1106
_mx_buffer_access_lock = threading.RLock()

_peak_lock = threading.Lock()
_peak_before_chunk = 0
_active_decodes = 0


@dataclass(eq=False)
class ChunkPeak:
    """Active peak and reclaim accounting for one prefill chunk."""

    growth_bytes: int | None = None
    reclaim_delta_bytes: int = 0
    shared: bool = False


_running_chunk_peaks: set[ChunkPeak] = set()


@contextmanager
def decode_memory_activity() -> Iterator[None]:
    """Exclude prefill samples that overlap decode on another engine."""
    global _active_decodes
    with _peak_lock:
        _active_decodes += 1
        for peak in _running_chunk_peaks:
            peak.shared = True
    try:
        yield
    finally:
        with _peak_lock:
            _active_decodes -= 1


@contextmanager
def chunk_peak() -> Iterator[ChunkPeak]:
    """Measure prefill residency growth and attribute peaks and release on isolated chunks."""
    global _peak_before_chunk
    peak = ChunkPeak()
    with _peak_lock:
        active_bytes = int(mx.get_active_memory())
        resident_bytes = active_bytes + int(mx.get_cache_memory())
        _peak_before_chunk = max(_peak_before_chunk, int(mx.get_peak_memory()))
        mx.reset_peak_memory()
        _running_chunk_peaks.add(peak)
        if _active_decodes or len(_running_chunk_peaks) > 1:
            for running in _running_chunk_peaks:
                running.shared = True
    try:
        yield peak
    finally:
        with _peak_lock:
            _running_chunk_peaks.remove(peak)
            if not peak.shared:
                peak.growth_bytes = max(0, int(mx.get_peak_memory()) - active_bytes)
            post_active = int(mx.get_active_memory())
            resident_growth = post_active + int(mx.get_cache_memory()) - resident_bytes
            active_growth = 0 if peak.shared else post_active - active_bytes
            peak.reclaim_delta_bytes = max(resident_growth, min(0, active_growth))


def reset_peak_memory() -> None:
    """Start a new peak for ``get_peak_memory``."""
    global _peak_before_chunk
    with _peak_lock:
        _peak_before_chunk = 0
        mx.reset_peak_memory()


def get_peak_memory() -> int:
    """Return MLX's peak since ``reset_peak_memory``, prefill chunks included."""
    with _peak_lock:
        return max(_peak_before_chunk, int(mx.get_peak_memory()))


def clear_thread_streams() -> None:
    """Release every MLX stream owned by the current worker thread.

    MLX keeps a per-thread stream registry. Synchronizing and clearing the
    buffer cache does not remove those entries, so a worker that touched MLX
    must call ``mx.clear_streams()`` immediately before it exits.
    """
    # A ThreadPoolExecutor starts lazily. If this is the worker's first task,
    # no default stream exists yet and there is nothing to synchronize.
    with suppress(RuntimeError):
        mx.synchronize()
    mx.clear_streams()


def _sync_and_clear_cache(stream=None):
    """Synchronize in-flight GPU work before clearing the Metal buffer cache.

    Without synchronization, mx.clear_cache() can release Metal buffers that
    are still referenced by in-flight command buffers submitted via
    mx.async_eval(). This causes the GPU driver to hit a
    'completeMemory() prepare count underflow' kernel panic on M4 hardware
    (and SIGSEGV/SIGABRT on M3).

    Held under _mx_buffer_access_lock so the async store-cache worker cannot
    observe a half-reclaimed Metal buffer pool while it is in the middle of
    reading tensor bytes via the Python buffer protocol (#1106).

    See: https://github.com/jundot/omlx/issues/300, #888, #1106
    """
    with _mx_buffer_access_lock:
        # The engine stream may not have in-flight work on the current thread
        # (for example, during teardown before that thread submits work). On
        # some MLX builds mx.synchronize raises "There is no Stream(gpu, 0) in
        # current thread" in that case; swallow it since there is nothing to
        # drain. Any other error is a failed command buffer, and MLX clears it
        # on raise, so swallowing it would hide the discarded results.
        target = stream if stream is not None else _default_generation_stream
        try:
            mx.synchronize(target)
        except RuntimeError as exc:
            exit_if_gpu_submissions_ignored(exc)
            if "no Stream" not in str(exc):
                raise
        try:
            mx.synchronize()  # default stream
            mx.clear_cache()
        except RuntimeError as exc:
            exit_if_gpu_submissions_ignored(exc)
            raise


# The kernel footprint keeps charging freed Metal buffers until the driver
# finishes releasing them: 0.1-0.3s on macOS 27, over 1s on some macOS 26
# builds. MLX releases buffers on mx.clear_cache, when a pool trim makes room
# under its memory limit, and on free past the cache limit, so the lag is
# measured instead of tracked per release: the graphics footprint above MLX's
# own bytes, less the settled level of other Metal memory.
_RESIDUAL_WINDOW_S = 10.0
_FRESH_RESULT_S = 2.0
_residuals: deque[tuple[float, int]] = deque()
_last_unreleased: tuple[float, int, int] = (0.0, 0, 0)
_residual_lock = threading.Lock()
_torch_mps_bytes = 0


def record_torch_mps_bytes(value: int) -> None:
    """Record the bytes PyTorch MPS tensors hold, sampled on the PyTorch
    thread, so :func:`unreleased_graphics_bytes` counts them as live."""
    global _torch_mps_bytes
    _torch_mps_bytes = value


def unreleased_graphics_bytes(mlx_bytes: int, *, fresh: bool = True) -> int:
    """Freed Metal bytes the kernel footprint still charges.

    ``mlx_bytes`` is MLX active + pool, which drops the moment MLX releases a
    buffer; the last recorded PyTorch MPS tensor bytes count as live too. The
    recent minimum of graphics footprint minus both is other Metal memory;
    anything above it is pending driver release.

    ``fresh=False`` marks a cached, possibly stale MLX sample (the enforcer
    thread must not call MLX): it reuses the last fresh result, bounded by
    what still remains above that sample's settled graphics floor so bytes
    the driver has already returned are not subtracted twice.
    """
    global _last_unreleased
    now = time.monotonic()
    if not fresh:
        with _residual_lock:
            at, value, floor = _last_unreleased
            if now - at > _FRESH_RESULT_S:
                return 0
            value = min(value, max(0, get_graphics_footprint() - floor))
            _last_unreleased = (at, value, floor)
        return value
    graphics = get_graphics_footprint()
    if graphics <= 0:
        return 0
    residual = graphics - max(0, int(mlx_bytes)) - _torch_mps_bytes
    with _residual_lock:
        _residuals.append((now, residual))
        while _residuals and now - _residuals[0][0] > _RESIDUAL_WINDOW_S:
            _residuals.popleft()
        settled = max(0, min(value for _, value in _residuals))
        unreleased = max(0, residual - settled)
        _last_unreleased = (now, unreleased, graphics - unreleased)
    return unreleased


# Per-owner MLX memory limits requested by in-flight prefill chunks. MLX's
# limit is process-wide, so the tightest request wins and the original limit
# returns when no chunk holds one.
_limit_lock = threading.Lock()
_chunk_memory_limits: dict[int, int] = {}
_default_memory_limit: int | None = None


def set_chunk_memory_limit(owner: int, limit: int | None) -> None:
    """Apply or drop one owner's MLX memory limit.

    Above the limit, MLX stops encoding ahead of the GPU until in-flight
    command buffers retire and free their intermediates, and it trims the
    buffer pool before growing it. It never refuses an allocation, so this
    bounds a lazy prefill graph's peak without failing the chunk.
    """
    global _default_memory_limit
    with _limit_lock:
        if limit is None:
            if _chunk_memory_limits.pop(owner, None) is None:
                return
        else:
            _chunk_memory_limits[owner] = max(1, int(limit))
        if _chunk_memory_limits:
            effective = min(_chunk_memory_limits.values())
            previous = mx.set_memory_limit(effective)
            if _default_memory_limit is None:
                _default_memory_limit = previous
        elif _default_memory_limit is not None:
            mx.set_memory_limit(_default_memory_limit)
            _default_memory_limit = None
