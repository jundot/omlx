# SPDX-License-Identifier: Apache-2.0
"""Selected-row Engram I/O, following Qwen4-Exp's _SafeTensorMMap pattern.

DeepSeek uses per-row/per-32-channel scales instead of Qwen's shared scale.
Copies leave the mapping under the lock, so close cannot invalidate a live view.
Resident tables retain their packed bytes; prefetch workers only copy CPU rows.
"""

import ctypes
import fcntl
import json
import logging
import math
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from threading import RLock, Thread

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.custom_kernels.quant_matmul import fast as quant_kernels
from omlx.prefill_helper.streaming import read_uncached

logger = logging.getLogger(__name__)

from . import _row_runs_native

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
_MLX_DTYPES = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "U32": mx.uint32,
    "U8": mx.uint8,
    "I8": mx.int8,
}
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
PAGE_IO_WORKERS = 48
_USE_NATIVE_READS = True
_READ_ROWS = getattr(quant_kernels._ext, "read_rows", None)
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

IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_UTILITY = 0, 1, 4
CODE_WORKERS = 4
CODE_ROWS = 1 << 19
CODE_SAMPLES, CODE_SAMPLE_ROWS = 64, 16384

# mincore observes the file cache without faulting the mapping into memory.
_MINCORE = ctypes.CDLL(None).mincore
_MINCORE.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_MINCORE.restype = ctypes.c_int


def _read_row_runs(fd, rows, base, row_bytes):
    """Copy rows in input order, one positional read per run of nearby rows."""
    unique, inverse = np.unique(rows, return_inverse=True)
    if not unique.size:
        return np.empty((0, row_bytes), dtype=np.uint8)
    index = np.arange(unique.size)
    first = np.ones(unique.size, dtype=bool)
    first[1:] = (np.diff(unique) - 1) * row_bytes > ROW_BATCH_MAX_GAP
    run = np.maximum.accumulate(np.where(first, index, 0))
    first |= (index - run) % ROW_BATCH_ROWS == 0
    run = np.maximum.accumulate(np.where(first, index, 0))
    # Byte offset of each row inside the read of its run.
    inner = (unique - unique[run]) * row_bytes
    starts = np.flatnonzero(first)
    stops = np.append(starts[1:], unique.size)
    runs = np.empty((starts.size, 4), dtype=np.int64)
    runs[:, 0] = starts
    runs[:, 1] = stops
    runs[:, 2] = base + unique[starts] * row_bytes
    runs[:, 3] = (unique[stops - 1] - unique[starts] + 1) * row_bytes
    packed = np.empty((unique.size, row_bytes), dtype=np.uint8)

    if _USE_NATIVE_READS and _row_runs_native._load() is not None:
        status = _row_runs_native.read_runs(
            fd,
            min(PAGE_IO_WORKERS, starts.size),
            runs,
            inner,
            packed,
            row_bytes,
        )
        if status == 0:
            return packed[inverse]
        if status == -1:
            raise ValueError("Truncated Engram rows")
        raise OSError(status, os.strerror(status))

    inner = inner.tolist()
    runs = runs.tolist()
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
            if hasattr(self._mapping, "madvise"):
                self._mapping.madvise(mmap.MADV_RANDOM)
        except Exception:
            mapping = getattr(self, "_mapping", None)
            if mapping is not None:
                mapping.close()
            self._file.close()
            raise

    def advise_rows(self, key, rows):
        """Start reading the pages of ``rows`` of ``key`` in the background."""
        with self._lock:
            entry = self.header[key]
            start, end = entry["data_offsets"]
            row_bytes = (end - start) // entry["shape"][0]
            offsets = self._start + start + np.asarray(rows).reshape(-1) * row_bytes
            first, last = offsets // PAGE_SIZE, (offsets + row_bytes - 1) // PAGE_SIZE
            for page in np.unique(np.concatenate((first, last))).tolist():
                self._mapping.madvise(mmap.MADV_WILLNEED, page * PAGE_SIZE, PAGE_SIZE)

    def tensor_bytes(self, key):
        start, end = self.header[key]["data_offsets"]
        return end - start

    def fill_file_cache(self, key):
        """Read ``key`` once, so that its rows come from the evictable file cache."""
        with self._lock:
            if self._mapping is None:
                return
            fd = os.dup(self._file.fileno())
            start, end = (self._start + o for o in self.header[key]["data_offsets"])
        block = bytearray(RESIDENT_READ_BYTES)
        try:
            for offset in range(start, end, len(block)):
                if self._mapping is None or not os.preadv(fd, [block], offset):
                    return
        finally:
            os.close(fd)
        with self._lock:
            if self._mapping is not None:
                self._pages_seen()[start // PAGE_SIZE : (end - 1) // PAGE_SIZE + 1] = 1

    def row_offsets(self, key, rows):
        """Where ``rows`` of ``key`` lie: (file descriptor, file offsets, bytes a row)."""
        entry = self.header[key]
        start, end = entry["data_offsets"]
        row_bytes = (end - start) // entry["shape"][0]
        offsets = self._start + start + np.asarray(rows).reshape(-1) * row_bytes
        return self._file.fileno(), offsets.tolist(), row_bytes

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
                result = (
                    _resident_buffer(view.shape, dt)
                    if metal_backed and view.size
                    else np.empty(view.shape, dtype=dt)
                )
                if not result.size:
                    return result, dtype
                target = result.reshape(-1).view(np.uint8)
                # Resident tensors already have a full host-memory copy. Avoid
                # retaining a second copy in the macOS unified file cache.
                nocache = getattr(fcntl, "F_NOCACHE", None)
                if nocache is not None:
                    fcntl.fcntl(self._file.fileno(), nocache, 1)
                try:
                    read_uncached(self._file.fileno(), self._start + start, target)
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
        seen = self._pages_seen()
        offsets = base + rows.reshape(-1) * row_bytes
        first = offsets // PAGE_SIZE
        last = (offsets + row_bytes - 1) // PAGE_SIZE
        cold = (seen[first] == 0) | (seen[last] == 0)
        pages = np.unique(np.concatenate((first[cold], last[cold])))
        return pages[seen[pages] == 0], cold

    def _pages_seen(self):
        if self._seen_pages is None:
            self._seen_pages = np.zeros(
                (self._file_size + PAGE_SIZE - 1) // PAGE_SIZE, dtype=np.uint8
            )
        return self._seen_pages

    def close(self):
        with self._lock:
            self._seen_pages = None
            self._row_reads_until.clear()
            if self._mapping is not None:
                self._mapping.close()
                self._mapping = None
            self._file.close()


def _decode_bytes(raw, dtype):
    if dtype.startswith("F8_E4M3"):
        return mx.from_fp8(raw, dtype=mx.float32)
    if dtype.startswith("F8_E8M0"):
        return mx.view(raw.astype(mx.uint32) << 23, mx.float32)
    return mx.view(raw, _MLX_DTYPES[dtype])


def decode_array(raw, dtype):
    if isinstance(raw, mx.array):
        return _decode_bytes(raw, dtype)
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


def _pair_codes(scales, biases):
    found, seen = np.unique(scales.astype(np.uint32) << 16 | biases, return_counts=True)
    found = found[np.argsort(-seen)[:255]]
    scale, bias = found >> 16, found & 0xFFFF
    row_of, column_of = np.zeros((2, 1 << 16), dtype=np.uint16)
    row_of[scale] = (np.unique(scale, return_inverse=True)[1] + 1) << 8
    column_of[bias] = np.unique(bias, return_inverse=True)[1] + 1
    code_of = np.zeros(1 << 16, dtype=np.uint8)
    code_of[row_of[scale] + column_of[bias]] = np.arange(1, found.size + 1)
    pairs = np.zeros(256, dtype=np.uint32)
    pairs[1 : found.size + 1] = found
    return pairs, lambda scales, biases: code_of[row_of[scales] + column_of[biases]]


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
        self._started = None
        self._codes = None
        self._pairs = np.zeros(256, dtype=np.uint32)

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

    def scale_tensors(self):
        """``(file, key)`` of the tensors that hold a few bytes for every row."""
        keys = (self._scale_key, self._bias_key)
        return [(self._scales, key) for key in keys if key is not None]

    def _tensors(self):
        return [(self._weights, self._weight_key), *self.scale_tensors()]

    def code_bytes(self):
        """RAM that ``code_scales`` takes, 0 if this table has no use for it."""
        types = {file.header[key]["dtype"] for file, key in self.scale_tensors()}
        if self._resident is not None or self._bias_key is None or types != {"BF16"}:
            return 0
        return math.prod(self._scales.header[self._scale_key]["shape"])

    def code_scales(self):
        """Keep every (scale, bias) pair in RAM as one byte, so that a row takes one
        read. A thread fills the codes in. Pairs without a code stay in the file."""
        shape = self._scales.header[self._scale_key]["shape"]
        self._codes = np.zeros(shape, dtype=np.uint8)
        Thread(
            target=self._code, args=shape, name="v41-engram-codes", daemon=True
        ).start()

    def drop_codes(self):
        """Give the RAM of the codes back and end their thread. Return the bytes."""
        codes, self._codes = self._codes, None
        return 0 if codes is None else codes.nbytes

    def _store_codes(self, first, values):
        codes = self._codes
        if codes is not None:
            codes[first : first + CODE_ROWS] = values
        return codes is not None

    def _code(self, rows, groups):
        began = time.perf_counter()
        for first in range(0, rows, CODE_ROWS):
            self._store_codes(first, 0)
        starts = [
            self._scales._start + file.header[key]["data_offsets"][0]
            for file, key in self.scale_tensors()
        ]
        with open(self._scales._file.name, "rb") as file:
            fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)

            def read(first, count):
                size, at = count * groups * 2, first * groups * 2
                parts = [os.pread(file.fileno(), size, start + at) for start in starts]
                return [np.frombuffer(p, np.uint16).reshape(count, groups) for p in parts]

            count = min(rows, CODE_SAMPLE_ROWS)
            places = np.linspace(0, rows - count, CODE_SAMPLES, dtype=int).tolist()
            samples = zip(*(read(place, count) for place in places))
            self._pairs, encode = _pair_codes(*map(np.concatenate, samples))

            def fill(worker):
                ctypes.CDLL(None).setiopolicy_np(
                    IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_UTILITY
                )
                for first in range(worker * CODE_ROWS, rows, CODE_WORKERS * CODE_ROWS):
                    values = encode(*read(first, min(rows - first, CODE_ROWS)))
                    if not self._store_codes(first, values):
                        return

            workers = [
                Thread(target=fill, args=(worker,), daemon=True)
                for worker in range(CODE_WORKERS)
            ]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
        if self._codes is not None:
            logger.info(
                "Read the scales of %d n-gram rows into %.2f GB of codes in %.1f s",
                rows,
                rows * groups / 1024**3,
                time.perf_counter() - began,
            )

    def _coded_scales(self, codes):
        pairs = self._pairs[codes]
        parts = (pairs >> 16).astype(np.uint16), pairs.astype(np.uint16)
        return [(part, "BF16") for part in parts], np.flatnonzero((codes == 0).any(1))

    def selected_bytes(self, rows):
        return sum(
            file.tensor_bytes(key) // file.header[key]["shape"][0] * rows
            for file, key in self._tensors()
        )

    def start(self, ids):
        """Start reading a decode-sized lookup for the next __call__ with the same ids, which
        then returns without waiting for the file. False if this table cannot."""
        host = np.asarray(ids, dtype=np.int64)
        if _READ_ROWS is None or host.size > ADVISE_MAX_ROWS:
            return False
        with self._lock:
            if self._closed or self._resident is not None:
                return False
            if self._started is None or not np.array_equal(self._started[0], host):
                tensors, scales, codes = self._tensors(), [], self._codes
                if codes is not None:
                    coded, uncoded = self._coded_scales(codes[host.reshape(-1)])
                    if not uncoded.size:
                        tensors = tensors[:1]
                        scales = [(mx.array(part), tag) for part, tag in coded]
                raw = _READ_ROWS([file.row_offsets(key, host) for file, key in tensors])
                mx.async_eval(raw)
                tags = [file.header[key]["dtype"] for file, key in tensors]
                self._started = host, [*zip(raw, tags), *scales]
            return True

    def _read_rows(self, host):
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram embedding is closed")
            rows, tensors, codes = host.reshape(-1), self._tensors(), self._codes
            if self._resident is not None:
                result = []
                for _, key in tensors:
                    raw, dtype = self._resident[key]
                    if rows.size and (rows.min() < 0 or rows.max() >= raw.shape[0]):
                        raise IndexError("Engram row outside table")
                    result.append((raw[rows], dtype))
                return result
            lookups, scales = [(*tensor, rows) for tensor in tensors], []
            if codes is not None:
                codes = codes[rows]
                scales, uncoded = self._coded_scales(codes)
                lookups[1:] = [(*tensor, rows[uncoded]) for tensor in tensors[1:]]
            if rows.size <= ADVISE_MAX_ROWS:
                for file, key, wanted in lookups:
                    file.advise_rows(key, wanted)
            stored = [file.read(key, wanted) for file, key, wanted in lookups]
            for (part, _), (raw, _) in zip(scales, stored[1:]):
                part[uncoded] = raw
            return stored[:1] + scales if scales else stored

    def read_packed(self, host):
        """Packed rows of ``host`` and the ``decode_rows`` settings for them."""
        settings = (self._bits, self._group_size, self._scale_key is not None)
        return self._read_rows(host), settings

    def __call__(self, indices):
        host = np.asarray(indices).astype(np.int64)
        pending, self._prefetched = self._prefetched, None
        started, self._started = self._started, None
        if started is not None and np.array_equal(started[0], host):
            data = started[1]
        elif pending is not None:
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
            self.drop_codes()
            self._weights.close()
            if self._scales is not self._weights:
                self._scales.close()


SCALE_CACHE_SHARE = 8


def cache_scales(embeds, free_bytes):
    """Fill the file cache with the tables' scales on a thread of its own, if they
    take a small enough share of ``free_bytes`` to stay there.

    A cold row costs one page read for its weights and one for each of its scales.
    """
    tensors = [t for embed in embeds for t in embed.scale_tensors()]
    size = sum(file.tensor_bytes(key) for file, key in tensors)
    if size > free_bytes // SCALE_CACHE_SHARE:
        return None

    def fill():
        for file, key in tensors:
            file.fill_file_cache(key)

    thread = Thread(target=fill, name="v41-engram-scales", daemon=True)
    thread.start()
    return thread


# Include packed rows and their IDs for wider prefill chunks. Only one read
# remains pending per model; larger gathers still use the synchronous path.
PREFETCH_BYTES = 128 * 1024 * 1024


class EngramPrefetch:
    """One pending CPU read per forward, plus an optional next-chunk carry."""

    def __init__(self):
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="v41-engram"
        )
        self._pending = None
        self._deferred = None
        self._closed = False

    def has_pending(self) -> bool:
        with self._lock:
            return self._pending is not None or self._deferred is not None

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
            if embed.selected_bytes(host.size) + host.nbytes > PREFETCH_BYTES:
                if on_done is not None:
                    on_done()
                return
            future = self._executor.submit(embed._read_rows, host)
            embed._prefetched = (host, future)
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
            if self._pending is not None or self._deferred is not None:
                raise ValueError("Engram carry prefetch already pending")
            host = np.asarray(ids, dtype=np.int64).copy()
            if (
                not isinstance(embed, DiskEngramEmbedding)
                or embed._resident is not None
            ):
                return False
            host, _ = dedupe_tuple_ids(host)
            if embed.selected_bytes(host.size) + host.nbytes > PREFETCH_BYTES:
                return False
            if defer:
                self._deferred = (embed, host)
                return True
            future = self._executor.submit(embed._read_rows, host)
            self._pending = (embed, future, host)
            return True

    def start_deferred(self) -> bool:
        """Submit a deferred next-chunk carry once active-chunk I/O finishes."""
        with self._lock:
            if self._closed or self._deferred is None:
                return False
            embed, host = self._deferred
            self._deferred = None
            future = self._executor.submit(embed._read_rows, host)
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

    def drain(self):
        with self._lock:
            self._deferred = None
            pending, self._pending = self._pending, None
        if pending is not None:
            embed, future, _ = pending
            installed = embed._prefetched
            if installed is not None and installed[1] is future:
                embed._prefetched = None
            if not future.cancel():
                future.result()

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
        try:
            self.drain()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
