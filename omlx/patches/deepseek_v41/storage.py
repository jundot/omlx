# SPDX-License-Identifier: Apache-2.0
"""Selected-row Engram I/O, following Qwen4-Exp's _SafeTensorMMap pattern.

DeepSeek uses per-row/per-32-channel scales instead of Qwen's shared scale.
Copies leave the mapping under the lock, so close cannot invalidate a live view.
Resident tables retain their packed bytes; prefetch workers only copy CPU rows.
"""

import ctypes
import fcntl
import json
import math
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import mlx.core as mx
import mlx.nn as nn
import numpy as np

RESIDENT_READ_BYTES = 8 * 1024 * 1024
# safetensors dtype tag -> numpy transport dtype (bf16 travels as raw uint16).
SAFETENSORS_NUMPY_DTYPES = {
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "U32": "<u4",
    "U8": "u1",
    "I8": "i1",
    "F8_E4M3": "u1",
    "F8_E8M0": "u1",
    "F8_E4M3FN": "u1",
    "F8_E8M0FNU": "u1",
}
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
PAGE_IO_WORKERS = 48
_PAGE_IO_POOL = ThreadPoolExecutor(
    max_workers=PAGE_IO_WORKERS, thread_name_prefix="v41-page-io"
)


# Rows per positional read, and the largest hole read through instead of split.
# On a cold SSD one read across a hole up to 64KiB is faster than two reads.
ROW_BATCH_ROWS = 256
ROW_BATCH_MAX_GAP = 65536
ROW_READ_RETRY_SECONDS = 60.0
# Lookups up to this many rows (16 decode or verify tokens of 24 rows) advise
# their pages, then copy from the mapping: missing pages read all at once.
ADVISE_MAX_ROWS = 384

# mincore observes the file cache without faulting the mapping into memory.
_MINCORE = ctypes.CDLL(None).mincore
_MINCORE.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_MINCORE.restype = ctypes.c_int


def _read_row_runs(fd, rows, base, row_bytes):
    """Copy rows in input order, one positional read per run of nearby rows."""
    unique, inverse = np.unique(rows, return_inverse=True)
    index = np.arange(unique.size)
    first = np.ones(unique.size, dtype=bool)
    first[1:] = (np.diff(unique) - 1) * row_bytes > ROW_BATCH_MAX_GAP
    run = np.maximum.accumulate(np.where(first, index, 0))
    first |= (index - run) % ROW_BATCH_ROWS == 0
    run = np.maximum.accumulate(np.where(first, index, 0))
    # Byte offset of each row inside the read of its run.
    inner = ((unique - unique[run]) * row_bytes).tolist()
    starts = np.flatnonzero(first)
    stops = np.append(starts[1:], unique.size)
    runs = list(
        zip(
            starts.tolist(),
            stops.tolist(),
            (base + unique[starts] * row_bytes).tolist(),
            ((unique[stops - 1] - unique[starts] + 1) * row_bytes).tolist(),
        )
    )
    packed = np.empty((unique.size, row_bytes), dtype=np.uint8)
    target = memoryview(packed).cast("B")

    def copy(group):
        for low, high, offset, length in group:
            data = os.pread(fd, length, offset)
            while len(data) < length:
                more = os.pread(fd, length - len(data), offset + len(data))
                if not more:
                    raise ValueError("Truncated Engram rows")
                data += more
            if length == (high - low) * row_bytes:
                target[low * row_bytes : high * row_bytes] = data
                continue
            data = memoryview(data)
            for row in range(low, high):
                start = inner[row]
                target[row * row_bytes : (row + 1) * row_bytes] = data[
                    start : start + row_bytes
                ]

    # Bound the queue as well as the active reads. The caller holds _lock;
    # drain every worker, including on error, before close can release fd.
    futures = []
    try:
        for worker in range(min(PAGE_IO_WORKERS, len(runs))):
            futures.append(_PAGE_IO_POOL.submit(copy, runs[worker::PAGE_IO_WORKERS]))
    finally:
        wait(futures)
    for future in futures:
        future.result()
    return packed[inverse]


def _resident_buffer(shape, dtype):
    """Share packed Metal storage with CPU gathers, without a host copy."""
    types = {
        np.dtype("<u4"): mx.uint32,
        np.dtype("<u2"): mx.uint16,
        np.dtype("u1"): mx.uint8,
        np.dtype("i1"): mx.int8,
        np.dtype("<f4"): mx.float32,
        np.dtype("<f2"): mx.float16,
    }
    # Materialize on the GPU before exposing a NumPy view. Otherwise zeros
    # remains a scalar broadcast and NumPy materializes unwired CPU storage.
    value = mx.contiguous(mx.zeros(shape, dtype=types[dtype]))
    mx.eval(value)
    # Submit after allocation so newly created residency sets are attached.
    corner = tuple(slice(0, 1) for _ in shape)
    mx.eval(mx.sum(value[corner].astype(mx.float32)))
    mx.synchronize()
    return np.asarray(value)


def coalesce_page_runs(pages):
    """Merge sorted unique page indices into contiguous ``(start_page, count)`` runs."""
    arr = np.asarray(pages, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return []
    uniq = np.unique(arr)
    splits = np.flatnonzero(np.diff(uniq) != 1) + 1
    starts = np.concatenate(([0], splits))
    stops = np.concatenate((splits, [uniq.size]))
    return [
        (int(uniq[s]), int(e - s))
        for s, e in zip(starts.tolist(), stops.tolist())
    ]


class TensorFile:
    def __init__(self, path):
        self._lock = RLock()
        self._file = Path(path).open("rb")  # noqa: SIM115 -- owned until close()
        try:
            length = struct.unpack("<Q", self._file.read(8))[0]
            self.header = json.loads(self._file.read(length))
            self._start = length + 8
            self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._file_size = os.fstat(self._file.fileno()).st_size
            self._seen_pages = None
            self._last_rearm = 0.0
            # Per tensor: weights can leave the file cache while scales stay.
            self._row_reads_until = {}
            # Engram hashes select sparse rows throughout the table. Whole-tensor
            # resident reads use readinto below and do not use this mapping.
            if hasattr(self._mapping, "madvise"):
                self._mapping.madvise(mmap.MADV_RANDOM)
        except Exception:
            mapping = getattr(self, "_mapping", None)
            if mapping is not None:
                mapping.close()
            self._file.close()
            raise

    def advise_rows(self, key, rows):
        """Start reading the unseen pages of ``rows`` of ``key`` in the background."""
        with self._lock:
            entry = self.header[key]
            start, end = entry["data_offsets"]
            row_bytes = (end - start) // entry["shape"][0]
            if row_bytes <= 0:
                return
            flat = np.asarray(rows).reshape(-1)
            if flat.size == 0:
                return
            offsets = self._start + start + flat * row_bytes
            first, last = offsets // PAGE_SIZE, (offsets + row_bytes - 1) // PAGE_SIZE
            pages = np.unique(np.concatenate((first, last)))
            if self._seen_pages is not None:
                pages = pages[self._seen_pages[pages] == 0]
            for run_start, run_count in coalesce_page_runs(pages):
                byte_offset = run_start * PAGE_SIZE
                byte_len = min(run_count * PAGE_SIZE, self._file_size - byte_offset)
                if byte_len > 0:
                    self._mapping.madvise(mmap.MADV_WILLNEED, byte_offset, byte_len)

    def read(self, key, rows=None, *, metal_backed=False):
        with self._lock:
            if self._mapping is None:
                raise RuntimeError("Engram tensor file is closed")
            entry = self.header[key]
            dtype = entry["dtype"]
            if dtype not in SAFETENSORS_NUMPY_DTYPES:
                raise ValueError(f"Unsupported source tensor dtype: {dtype}")
            dt = np.dtype(SAFETENSORS_NUMPY_DTYPES[dtype])
            start, end = entry["data_offsets"]
            if end - start != math.prod(entry["shape"]) * dt.itemsize:
                raise ValueError(f"Invalid tensor byte length: {key}")
            view = np.ndarray(
                entry["shape"],
                dtype=dt,
                buffer=self._mapping,
                offset=self._start + start,
            )
            if rows is None:
                # Avoid faulting a whole mmap alongside its resident copy.
                # Read directly into the destination with bounded I/O requests.
                result = (
                    _resident_buffer(view.shape, dt)
                    if metal_backed and view.size
                    else np.empty(view.shape, dtype=dt)
                )
                if not result.size:
                    return result, dtype
                target = memoryview(result).cast("B")
                # Resident tensors already have a full host-memory copy. Avoid
                # retaining a second copy in the macOS unified file cache.
                nocache = getattr(fcntl, "F_NOCACHE", None)
                if nocache is not None:
                    fcntl.fcntl(self._file.fileno(), nocache, 1)
                try:
                    self._file.seek(self._start + start)
                    offset = 0
                    while offset < len(target):
                        stop = min(offset + RESIDENT_READ_BYTES, len(target))
                        count = self._file.readinto(target[offset:stop])
                        if not count:
                            raise ValueError(f"Truncated tensor data: {key}")
                        offset += count
                finally:
                    if nocache is not None:
                        fcntl.fcntl(self._file.fileno(), nocache, 0)
                return result, dtype
            if rows is not None:
                rows = np.asarray(rows, dtype=np.intp)
                if rows.size and (rows.min() < 0 or rows.max() >= view.shape[0]):
                    raise IndexError("Engram row outside table")
                gather_start = None
                gather_rows = rows.size
                copied = None
                row_bytes = (end - start) // view.shape[0] if view.shape[0] else 0
                if rows.size <= ADVISE_MAX_ROWS and 0 < row_bytes <= PAGE_SIZE:
                    # _read_rows advised these pages, so the copy waits about one read.
                    fresh, _ = self._unseen_rows(
                        rows.reshape(-1), self._start + start, row_bytes
                    )
                    copied = view[rows]
                    self._seen_pages[fresh] = 1
                    return copied, dtype
                if rows.size and 0 < row_bytes <= PAGE_SIZE:
                    base = self._start + start
                    flat = rows.reshape(-1)
                    fresh, cold = self._unseen_rows(flat, base, row_bytes)
                    # Wide reads gather warm rows from the mapping only while
                    # their pages are still cached. Narrow mixed reads read all.
                    if flat.size > PAGE_IO_WORKERS * ROW_BATCH_ROWS:
                        if self._warm_evicted(key, flat[~cold], base, row_bytes):
                            cold[:] = True
                    elif cold.any():
                        cold[:] = True
                    if cold.any():
                        exact = (
                            _read_row_runs(
                                self._file.fileno(), flat[cold], base, row_bytes
                            )
                            .view(dt)
                            .reshape((-1,) + view.shape[1:])
                        )
                        if cold.all():
                            copied = exact
                        else:
                            copied = np.empty((flat.size,) + view.shape[1:], dtype=dt)
                            copied[cold] = exact
                            gather_rows = int(np.count_nonzero(~cold))
                            gather_start = time.perf_counter()
                            copied[~cold] = view[flat[~cold]]
                        copied = copied.reshape(rows.shape + view.shape[1:])
                        self._seen_pages[fresh] = 1
                    else:
                        gather_start = time.perf_counter()
                if copied is None:
                    copied = view[rows]  # Advanced indexing already copies the rows.
                if gather_start is not None:
                    elapsed = time.perf_counter() - gather_start
                    now = time.monotonic()
                    # As in Qwen4-Exp, a slow warm gather can indicate eviction.
                    # This only changes I/O scheduling, never the selected rows.
                    if (
                        elapsed > 0.0005 + 2e-6 * gather_rows
                        and now - self._last_rearm >= 60
                    ):
                        self._seen_pages = None
                        self._last_rearm = now
                return copied, dtype
            return np.array(view, copy=True), dtype

    def _warm_evicted(self, key, rows, base, row_bytes):
        """Sample warm rows; one uncached page keeps the key on reads for a while."""
        now = time.monotonic()
        if now < self._row_reads_until.get(key, 0.0):
            return True
        count = min(rows.size, PAGE_IO_WORKERS)
        offsets = (
            base + rows[np.linspace(0, rows.size - 1, count, dtype=np.intp)] * row_bytes
        )
        pages = np.unique(
            np.concatenate(
                (offsets // PAGE_SIZE, (offsets + row_bytes - 1) // PAGE_SIZE)
            )
        )
        address = np.frombuffer(self._mapping, dtype=np.uint8, count=1).ctypes.data
        state = ctypes.c_ubyte()
        for page in pages.tolist():
            if (
                _MINCORE(address + page * PAGE_SIZE, PAGE_SIZE, ctypes.byref(state))
                or not state.value & 1
            ):
                self._row_reads_until[key] = now + ROW_READ_RETRY_SECONDS
                return True
        return False

    def _unseen_rows(self, rows, base, row_bytes):
        """Unseen pages and a mask of rows touching any of those pages."""
        if self._seen_pages is None:
            self._seen_pages = np.zeros(
                (self._file_size + PAGE_SIZE - 1) // PAGE_SIZE, dtype=np.uint8
            )
        offsets = base + rows.reshape(-1) * row_bytes
        first = offsets // PAGE_SIZE
        last = (offsets + row_bytes - 1) // PAGE_SIZE
        cold = (self._seen_pages[first] == 0) | (self._seen_pages[last] == 0)
        pages = np.unique(np.concatenate((first[cold], last[cold])))
        return pages[self._seen_pages[pages] == 0], cold

    def close(self):
        with self._lock:
            self._seen_pages = None
            self._row_reads_until.clear()
            if self._mapping is not None:
                self._mapping.close()
                self._mapping = None
            self._file.close()


def decode_array(raw, dtype):
    if dtype == "BF16":
        return mx.array((raw.astype(np.uint32) << 16).view(np.float32)).astype(
            mx.bfloat16
        )
    if dtype.startswith("F8_E4M3"):
        return mx.from_fp8(mx.array(raw), dtype=mx.float32)
    if dtype.startswith("F8_E8M0"):
        if np.any(raw == 255):
            raise ValueError("NaN E8M0 scale in checkpoint")
        return mx.array(np.exp2(raw.astype(np.float32) - 127))
    return mx.array(raw)


def decode_rows(data, shape, bits, group_size, scaled):
    """bf16 rows of shape ``shape + (dim,)`` from packed table rows.

    ``data`` holds ``(raw, dtype)`` for the weight, then scales and biases.
    """
    values = decode_array(*data[0])
    if bits is not None:
        values = mx.dequantize(
            values,
            decode_array(*data[1]),
            decode_array(*data[2]),
            bits=bits,
            group_size=group_size,
            mode="affine",
        )
    elif scaled:
        scales = decode_array(*data[1])
        values = (values.reshape(values.shape[0], -1, 32) * scales[..., None]).reshape(
            values.shape
        )
    return values.reshape(*shape, values.shape[-1]).astype(mx.bfloat16)


# Engram inputs of several requests with at most this many rows (batched decode, verify
# blocks) are projected row by row in input order.
DECODE_ROWS = 16


def dedupe_tuple_ids(ids, verify=False):
    """Unique Engram 24-id tuples for wide prefill rows, and their inverse.

    Decode/verify rows stay in input order; wide prefill rows can repeat the
    same (ngram, head) tuple, so embedding and wkv work would be duplicated.
    Returns the original ids with no inverse when every tuple is unique.
    ``verify``: one request's MTP verify block, whose rows Engram projects one by one.
    """
    host = np.asarray(ids, dtype=np.int64)
    rows = host.shape[0] * host.shape[1] if host.ndim == 3 else 0
    if (
        host.ndim != 3
        or rows <= 8
        or ((host.shape[0] > 1 or verify) and rows <= DECODE_ROWS)
    ):
        return host, None
    flat = host.reshape(-1, host.shape[-1])
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    if unique.shape[0] == flat.shape[0]:
        return host, None
    return unique, inverse.reshape(host.shape[:-1])


class DiskEngramEmbedding(nn.Module):
    def __init__(
        self,
        path,
        weight_key,
        scale_key,
        scale_path=None,
        *,
        bias_key=None,
        bits=None,
        group_size=32,
    ):
        super().__init__()
        self._lock = RLock()
        self._weights = TensorFile(path)
        try:
            self._scales = (
                self._weights
                if scale_path is None or Path(scale_path) == Path(path)
                else TensorFile(scale_path)
            )
        except Exception:
            self._weights.close()
            raise
        self._weight_key, self._scale_key = weight_key, scale_key
        self._bias_key, self._bits, self._group_size = bias_key, bits, group_size
        if (bits is None) != (bias_key is None) or (
            bits is not None and scale_key is None
        ):
            self._weights.close()
            self._scales.close()
            raise ValueError("Affine Engram requires bits, scales and biases")
        self._closed = False
        self._resident = None
        self._prefetched = None

    def make_resident(self):
        """Keep packed tensors in Metal-managed RAM with shared CPU views."""
        with self._lock:
            resident = {
                self._weight_key: self._weights.read(
                    self._weight_key, metal_backed=True
                ),
            }
            if self._scale_key is not None:
                resident[self._scale_key] = self._scales.read(
                    self._scale_key, metal_backed=True
                )
            if self._bias_key is not None:
                resident[self._bias_key] = self._scales.read(
                    self._bias_key, metal_backed=True
                )
            self._resident = resident
            self._weights.close()
            if self._scales is not self._weights:
                self._scales.close()

    def selected_bytes(self, rows):
        total = 0
        for reader, key in (
            (self._weights, self._weight_key),
            (self._scales, self._scale_key),
            (self._scales, self._bias_key),
        ):
            if key is not None:
                entry = reader.header[key]
                start, end = entry["data_offsets"]
                total += (end - start) // entry["shape"][0] * rows
        return total

    def _read_rows(self, host):
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram embedding is closed")
            pairs = (
                (self._weights, self._weight_key),
                (self._scales, self._scale_key),
                (self._scales, self._bias_key),
            )
            if self._resident is None and host.size <= ADVISE_MAX_ROWS:
                # Start every page of all three tensors before copying any.
                for reader, key in pairs:
                    if key is not None:
                        reader.advise_rows(key, host)
            result = []
            for reader, key in pairs:
                if key is None:
                    continue
                if self._resident is None:
                    result.append(reader.read(key, host.reshape(-1)))
                else:
                    raw, dtype = self._resident[key]
                    rows = host.reshape(-1)
                    if rows.size and (rows.min() < 0 or rows.max() >= raw.shape[0]):
                        raise IndexError("Engram row outside table")
                    result.append((raw[rows], dtype))
            return result

    def read_packed(self, host):
        """Packed rows of ``host`` and the ``decode_rows`` settings for them."""
        settings = (self._bits, self._group_size, self._scale_key is not None)
        return self._read_rows(host), settings

    def __call__(self, indices):
        host = np.asarray(indices).astype(np.int64)
        pending, self._prefetched = self._prefetched, None
        if pending is not None:
            requested, future = pending
            data = future.result()
            if not np.array_equal(requested, host):
                data = self._read_rows(host)
        else:
            data = self._read_rows(host)
        return decode_rows(
            data, host.shape, self._bits, self._group_size, self._scale_key is not None
        )

    def close(self):
        with self._lock:
            self._closed = True
            self._resident = None
            self._weights.close()
            if self._scales is not self._weights:
                self._scales.close()


# Include packed rows and their IDs for wider prefill chunks. Only one read
# remains pending per model; larger gathers still use the synchronous path.
PREFETCH_BYTES = 128 * 1024 * 1024


class EngramPrefetch:
    """Byte-bounded upfront FIFO CPU reader per forward, plus next-chunk carry."""

    def __init__(self):
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="v41-engram"
        )
        self._pending = None
        self._pending_list = []
        self._waiting_queue = []
        self._inflight_bytes = 0
        self._plan_on_done = None
        self._deferred = None
        self._closed = False

    def has_pending(self) -> bool:
        with self._lock:
            return (
                self._pending is not None
                or bool(self._pending_list)
                or bool(self._waiting_queue)
                or self._deferred is not None
            )

    def _sync_head(self):
        self._pending = self._pending_list[0][:3] if self._pending_list else None

    def _promote_waiting(self):
        """Submit waiting upfront-plan tables as byte budget becomes available."""
        while self._waiting_queue:
            embed, host, nbytes = self._waiting_queue[0]
            if self._pending_list and self._inflight_bytes + nbytes > PREFETCH_BYTES:
                break
            self._waiting_queue.pop(0)
            future = self._executor.submit(embed._read_rows, host)
            embed._prefetched = (host, future)
            self._pending_list.append((embed, future, host, nbytes))
            self._inflight_bytes += nbytes
        self._sync_head()
        if not self._waiting_queue and self._plan_on_done is not None:
            on_done, self._plan_on_done = self._plan_on_done, None
            if self._pending_list:
                self._pending_list[-1][1].add_done_callback(lambda _f: on_done())
            else:
                on_done()

    def notify_consumed(self, embed):
        """Release a consumed table's byte budget and promote any queued tables."""
        with self._lock:
            if self._closed:
                return
            remaining = []
            removed_bytes = 0
            for entry in self._pending_list:
                if entry[0] is embed:
                    removed_bytes += entry[3]
                else:
                    remaining.append(entry)
            if removed_bytes:
                self._pending_list = remaining
                self._inflight_bytes = max(0, self._inflight_bytes - removed_bytes)
                self._sync_head()
            if self._waiting_queue or (
                not self._pending_list and self._plan_on_done is not None
            ):
                self._promote_waiting()

    def submit_plan(self, items, *, verify=False, on_done=None):
        """Queue all Engram tables of a forward upfront in strict layer order.

        Input token hashes for every Engram layer are deterministic before
        layer 0 runs. Queuing them upfront on the single-worker FIFO executor
        overlaps later tables' SSD reads with non-Engram GPU layers and keeps
        total in-flight payload strictly bounded by ``PREFETCH_BYTES``.
        ``on_done`` fires only after the final active table finishes reading.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram prefetch is closed")
            prepared = []
            reused_embeds = set()
            for embed, ids in items:
                if (
                    not isinstance(embed, DiskEngramEmbedding)
                    or embed._resident is not None
                ):
                    continue
                host = np.asarray(ids, dtype=np.int64).copy()
                host, _ = dedupe_tuple_ids(host, verify)
                nbytes = embed.selected_bytes(host.size) + host.nbytes
                pending = embed._prefetched
                if pending is not None and np.array_equal(pending[0], host):
                    prepared.append((embed, host, nbytes, pending[1]))
                    reused_embeds.add(id(embed))
                elif nbytes <= PREFETCH_BYTES:
                    prepared.append((embed, host, nbytes, None))

            # Drain any stale pending entries that are not being reused.
            stale = [
                entry
                for entry in self._pending_list
                if id(entry[0]) not in reused_embeds
            ]
            if self._pending is not None and not self._pending_list:
                if id(self._pending[0]) not in reused_embeds:
                    stale.append((*self._pending, 0))
            self._waiting_queue.clear()
            self._plan_on_done = None
            self._pending_list = []
            self._inflight_bytes = 0
            self._pending = None

        if stale:
            self._drain_entries(stale)

        with self._lock:
            if self._closed:
                raise RuntimeError("Engram prefetch is closed")
            if not prepared:
                if on_done is not None:
                    on_done()
                return
            for embed, host, nbytes, existing_future in prepared:
                if existing_future is not None:
                    self._pending_list.append((embed, existing_future, host, nbytes))
                    self._inflight_bytes += nbytes
                elif (
                    not self._pending_list
                    or self._inflight_bytes + nbytes <= PREFETCH_BYTES
                ):
                    future = self._executor.submit(embed._read_rows, host)
                    embed._prefetched = (host, future)
                    self._pending_list.append((embed, future, host, nbytes))
                    self._inflight_bytes += nbytes
                else:
                    self._waiting_queue.append((embed, host, nbytes))
            self._sync_head()
            if on_done is not None:
                if self._waiting_queue:
                    self._plan_on_done = on_done
                elif self._pending_list:
                    self._pending_list[-1][1].add_done_callback(lambda _f: on_done())
                else:
                    on_done()

    def submit(self, embed, ids, verify=False, *, on_done=None):
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram prefetch is closed")
            host = np.asarray(ids, dtype=np.int64).copy()
            if (
                not isinstance(embed, DiskEngramEmbedding)
                or embed._resident is not None
            ):
                if on_done is not None:
                    on_done()
                return
            host, _ = dedupe_tuple_ids(host, verify)
            pending = embed._prefetched
            if pending is not None and np.array_equal(pending[0], host):
                if on_done is not None:
                    pending[1].add_done_callback(lambda _f: on_done())
                return
            self.drain()
            nbytes = embed.selected_bytes(host.size) + host.nbytes
            if nbytes > PREFETCH_BYTES:
                if on_done is not None:
                    on_done()
                return
            future = self._executor.submit(embed._read_rows, host)
            embed._prefetched = (host, future)
            self._pending_list = [(embed, future, host, nbytes)]
            self._inflight_bytes = nbytes
            self._pending = (embed, future, host)
            if on_done is not None:
                future.add_done_callback(lambda _f: on_done())

    def submit_carry(self, embed, ids, *, defer=False):
        """Queue a next-chunk read without installing it on the embed.

        The row data stays owned by this manager until ``activate()``; the
        active forward's own ``_prefetched`` slot remains untouched. When
        ``defer=True``, I/O submission waits for ``start_deferred()`` so the
        active chunk's later Engram tables do not queue behind the next chunk
        in the shared page-I/O pool.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram prefetch is closed")
            if (
                self._pending is not None
                or self._pending_list
                or self._deferred is not None
            ):
                raise ValueError("Engram carry prefetch already pending")
            host = np.asarray(ids, dtype=np.int64).copy()
            if (
                not isinstance(embed, DiskEngramEmbedding)
                or embed._resident is not None
            ):
                return False
            host, _ = dedupe_tuple_ids(host)
            nbytes = embed.selected_bytes(host.size) + host.nbytes
            if nbytes > PREFETCH_BYTES:
                return False
            if defer:
                self._deferred = (embed, host)
                return True
            future = self._executor.submit(embed._read_rows, host)
            self._pending_list = [(embed, future, host, nbytes)]
            self._inflight_bytes = nbytes
            self._pending = (embed, future, host)
            return True

    def start_deferred(self) -> bool:
        """Submit a deferred next-chunk carry once active-chunk I/O finishes."""
        with self._lock:
            if self._closed or self._deferred is None:
                return False
            embed, host = self._deferred
            self._deferred = None
            nbytes = embed.selected_bytes(host.size) + host.nbytes
            future = self._executor.submit(embed._read_rows, host)
            self._pending_list = [(embed, future, host, nbytes)]
            self._inflight_bytes = nbytes
            self._pending = (embed, future, host)
            return True

    def activate(self) -> bool:
        """Install a next-chunk carry as the active embed read."""
        with self._lock:
            if self._deferred is not None:
                self.start_deferred()
            pending = self._pending
            if pending is None:
                return False
            embed, future, host = pending
            embed._prefetched = (host, future)
            return True

    @staticmethod
    def _drain_entries(entries):
        first_exc = None
        for embed, future, _, _ in entries:
            installed = embed._prefetched
            if installed is not None and installed[1] is future:
                embed._prefetched = None
            if not future.cancel():
                try:
                    future.result()
                except BaseException as exc:  # noqa: BLE001 - drain all before raising
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def drain(self):
        with self._lock:
            self._deferred = None
            self._waiting_queue.clear()
            self._plan_on_done = None
            entries = list(self._pending_list)
            if not entries and self._pending is not None:
                entries = [(*self._pending, 0)]
            self._pending_list.clear()
            self._inflight_bytes = 0
            self._pending = None
        if entries:
            self._drain_entries(entries)

    @contextmanager
    def forward(self, on_exit=None):
        try:
            yield self
        finally:
            self.drain()
            if on_exit is not None:
                on_exit()

    def close(self):
        with self._lock:
            self._closed = True
            self._deferred = None
            self._waiting_queue.clear()
            self._plan_on_done = None
        try:
            self.drain()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
