# SPDX-License-Identifier: Apache-2.0
"""Decode-time sparse KV paging on SSD for Apple Silicon (MFlashKV adaptation).

Enables 10x-100x context capacity and concurrency on sparse-attention models
(Qwen4-35B-A3B QSA, DeepSeek-V4.1 CSA2, MiniMax-M3 MSA, GLM-5.2 DSA) by:

  1. Keeping the tiny compressed indexer cache 100% resident in UMA RAM so
     top-k block selection incurs zero SSD I/O.
  2. Offloading cold full-KV blocks to a 16 KiB-aligned ``F_NOCACHE`` NVMe
     slab packed into 16-64 KiB coalesced super-blocks (avoiding macOS's
     43K IOPS ceiling at 4 KiB while exploiting sparse-attention spatial
     locality).
  3. Maintaining a global exact-LRU UMA slot pool with per-step active
     pinning, prefill-tail warm-up (MFlashKV Section 6.3), and zero-error async
     lookahead prefetch for shared-indexer architectures (CSA2 / DSA).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import fcntl
import logging
import mmap
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False

logger = logging.getLogger(__name__)

# Apple Silicon native VM page & APFS allocation alignment.
SLAB_ALIGN = 16384  # 16 KiB
# fcntl.F_RDAHEAD is None on Python 3.11+ on macOS.
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", None) or 48
_F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", None) or 45

_LIBC: ctypes.CDLL | None = None
if sys.platform == "darwin":
    try:
        _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        _LIBC.pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        _LIBC.pread.restype = ctypes.c_ssize_t
        _LIBC.pwrite.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        _LIBC.pwrite.restype = ctypes.c_ssize_t
    except OSError:
        _LIBC = None

_MX_TO_ST_DTYPE = (
    {
        mx.float32: "F32",
        mx.float16: "F16",
        mx.bfloat16: "BF16",
        mx.int32: "I32",
        mx.uint16: "U16",
        mx.uint32: "U32",
    }
    if HAS_MLX
    else {}
)
_ST_DTYPE_TO_NP: dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "I32": np.int32,
    "U16": np.uint16,
    "U32": np.uint32,
}


def align_up(n: int, align: int = SLAB_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _set_nocache(fd: int) -> None:
    if sys.platform == "darwin":
        for cmd, val in ((_F_NOCACHE, 1), (_F_RDAHEAD, 0)):
            try:
                fcntl.fcntl(fd, cmd, val)
            except OSError:
                pass


class _AlignedReadBuffer:
    """Page-aligned anonymous mmap buffer for zero-bounce-buffer F_NOCACHE pread."""

    __slots__ = ("_mm", "_fallback", "_length")

    def __init__(
        self,
        *,
        mm: mmap.mmap | None = None,
        fallback: bytes | bytearray | None = None,
        length: int = 0,
    ) -> None:
        self._mm = mm
        self._fallback = fallback
        self._length = length

    def __len__(self) -> int:
        return self._length

    def view(self) -> memoryview:
        if self._mm is not None:
            return memoryview(self._mm)[: self._length]
        assert self._fallback is not None
        return memoryview(self._fallback)[: self._length]

    def close(self) -> None:
        mm = self._mm
        self._mm = None
        if mm is not None:
            mm.close()
        self._fallback = None


def _pread_exact(fd: int, length: int, offset: int) -> bytes | bytearray:
    first = os.pread(fd, length, offset)
    got = len(first)
    if got == length:
        return first
    if got == 0:
        raise OSError(f"Short pread on sparse slab: expected {length}B at {offset}, got 0B")
    buf = bytearray(length)
    view = memoryview(buf)
    view[:got] = first
    while got < length:
        chunk = os.pread(fd, length - got, offset + got)
        if not chunk:
            raise OSError(f"Short pread on sparse slab: expected {length}B at {offset}, got {got}B")
        n = len(chunk)
        view[got : got + n] = chunk
        got += n
    return buf


def _pread_aligned(fd: int, length: int, offset: int) -> _AlignedReadBuffer:
    """Read ``length`` bytes at 16 KiB-aligned ``offset`` using a page-aligned mmap buffer."""
    if _LIBC is not None and length > 0:
        aligned_len = align_up(length, SLAB_ALIGN)
        mm = mmap.mmap(-1, aligned_len)
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            got = 0
            while got < aligned_len:
                n = _LIBC.pread(
                    fd,
                    ctypes.c_void_p(addr + got),
                    ctypes.c_size_t(aligned_len - got),
                    ctypes.c_int64(offset + got),
                )
                if n < 0:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    raise OSError(err, os.strerror(err))
                if n == 0:
                    if got >= length:
                        break
                    raise OSError(
                        f"Short pread on sparse slab: expected {length}B at {offset}, got {got}B"
                    )
                got += n
            return _AlignedReadBuffer(mm=mm, length=length)
        except Exception:
            mm.close()
            raise
    return _AlignedReadBuffer(fallback=_pread_exact(fd, length, offset), length=length)


def _pwrite_all(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite on sparse slab at offset {offset + written}")
        written += n


def _pwrite_aligned_mmap(fd: int, mm: mmap.mmap, total: int, offset: int) -> None:
    """Write ``total`` bytes (16 KiB-aligned) from a page-aligned mmap buffer via libc.pwrite."""
    if _LIBC is not None and total > 0:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        written = 0
        while written < total:
            n = _LIBC.pwrite(
                fd,
                ctypes.c_void_p(addr + written),
                ctypes.c_size_t(total - written),
                ctypes.c_int64(offset + written),
            )
            if n < 0:
                err = ctypes.get_errno()
                if err == errno.EINTR:
                    continue
                raise OSError(err, os.strerror(err))
            if n == 0:
                raise OSError(f"Short pwrite on sparse slab at offset {offset + written}")
            written += n
        return
    view = memoryview(mm)[:total]
    try:
        _pwrite_all(fd, view, offset)
    finally:
        view.release()


def extract_tensor_view(arr: Any) -> tuple[memoryview, str, list[int]]:
    dtype_str = _MX_TO_ST_DTYPE[arr.dtype]
    shape = list(arr.shape)
    if arr.dtype == mx.bfloat16:
        u16 = arr.view(mx.uint16)
        mx.eval(u16)
        return memoryview(u16).cast("B"), dtype_str, shape
    return memoryview(arr).cast("B"), dtype_str, shape


def array_from_buffer(buf: memoryview, dtype_str: str, shape: list[int]) -> Any:
    np_arr = np.frombuffer(buf, dtype=_ST_DTYPE_TO_NP[dtype_str])
    arr = mx.array(np_arr)
    if dtype_str == "BF16":
        arr = arr.view(mx.bfloat16)
    return arr.reshape(shape)


@dataclass(frozen=True)
class SparseAttentionGeometry:
    """Model-specific sparse-attention KV paging geometry."""

    name: str
    block_tokens: int
    topk_blocks: int
    coalesce_blocks: int
    n_kv_heads: int
    head_dim: int
    dtype_name: str = "bfloat16"
    # Optional mapping: source_layer_idx -> tuple of downstream layers sharing its indexer
    shared_indexer_map: dict[int, tuple[int, ...]] = field(default_factory=dict)

    @property
    def superblock_tokens(self) -> int:
        return self.block_tokens * self.coalesce_blocks

    @property
    def dtype(self) -> Any:
        if not HAS_MLX:
            return None
        return mx.bfloat16 if self.dtype_name == "bfloat16" else mx.float16

    @property
    def elem_bytes(self) -> int:
        return 2

    @property
    def superblock_payload_bytes(self) -> int:
        # K + V for one layer, one superblock
        return 2 * self.n_kv_heads * self.superblock_tokens * self.head_dim * self.elem_bytes

    @property
    def superblock_aligned_bytes(self) -> int:
        return align_up(self.superblock_payload_bytes, SLAB_ALIGN)


def qwen4_qsa_geometry(
    *,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    coalesce_blocks: int = 8,
    dtype_name: str = "bfloat16",
) -> SparseAttentionGeometry:
    """Qwen4-35B-A3B QSA: 4-tok logical blocks, top-512 (2048 tok), 64 KiB coalesced super-blocks."""
    return SparseAttentionGeometry(
        name="qwen4-qsa",
        block_tokens=4,
        topk_blocks=512,
        coalesce_blocks=coalesce_blocks,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_name=dtype_name,
    )


def deepseek_v41_csa2_geometry(
    *,
    num_layers: int = 60,
    n_kv_heads: int = 1,
    head_dim: int = 576,
    shared_group: int = 4,
    dtype_name: str = "bfloat16",
) -> SparseAttentionGeometry:
    """DeepSeek-V4.1 CSA2: 64-tok blocks, top-32, shared candidate_source_layer lookahead."""
    shared_map: dict[int, tuple[int, ...]] = {}
    for src in range(0, num_layers, shared_group):
        downstream = tuple(range(src + 1, min(num_layers, src + shared_group)))
        if downstream:
            shared_map[src] = downstream
    return SparseAttentionGeometry(
        name="deepseek-v41-csa2",
        block_tokens=64,
        topk_blocks=32,
        coalesce_blocks=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_name=dtype_name,
        shared_indexer_map=shared_map,
    )


def minimax_m3_msa_geometry(
    *,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    dtype_name: str = "bfloat16",
) -> SparseAttentionGeometry:
    """MiniMax-M3 MSA: 128-tok blocks, top-16 (2048 tok)."""
    return SparseAttentionGeometry(
        name="minimax-m3-msa",
        block_tokens=128,
        topk_blocks=16,
        coalesce_blocks=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_name=dtype_name,
    )


def glm52_dsa_geometry(
    *,
    num_layers: int = 48,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    shared_group: int = 2,
    dtype_name: str = "bfloat16",
) -> SparseAttentionGeometry:
    """GLM-5.2 DSA: 64-tok blocks, top-32, Full->Shared indexer lookahead."""
    shared_map: dict[int, tuple[int, ...]] = {}
    for src in range(0, num_layers, shared_group):
        downstream = tuple(range(src + 1, min(num_layers, src + shared_group)))
        if downstream:
            shared_map[src] = downstream
    return SparseAttentionGeometry(
        name="glm52-dsa",
        block_tokens=64,
        topk_blocks=32,
        coalesce_blocks=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_name=dtype_name,
        shared_indexer_map=shared_map,
    )


@dataclass(slots=True)
class _ResidentSuperblock:
    """One super-block resident in the UMA LRU pool."""

    key: tuple[int, int, int]  # (session_id, layer_idx, superblock_id)
    keys: Any  # mx.array [1, n_kv_heads, superblock_tokens, head_dim]
    values: Any  # mx.array [1, n_kv_heads, superblock_tokens, head_dim]
    nbytes: int


@dataclass
class SparsePagerStats:
    total_superblock_lookups: int = 0
    uma_hits: int = 0
    prefetch_hits: int = 0
    ssd_misses: int = 0
    bytes_written_to_ssd: int = 0
    bytes_read_from_ssd: int = 0
    evictions: int = 0
    total_miss_fetch_s: float = 0.0
    total_decode_steps: int = 0

    @property
    def hit_rate(self) -> float:
        if self.total_superblock_lookups == 0:
            return 1.0
        return (self.uma_hits + self.prefetch_hits) / self.total_superblock_lookups

    @property
    def avg_miss_fetch_us(self) -> float:
        if self.total_decode_steps == 0:
            return 0.0
        return (self.total_miss_fetch_s / self.total_decode_steps) * 1e6


class SparseKVSlabPager:
    """Global exact-LRU UMA KV slot pool backed by a 16 KiB-aligned F_NOCACHE SSD slab."""

    def __init__(
        self,
        slab_dir: Path,
        geometry: SparseAttentionGeometry,
        *,
        max_uma_bytes: int,
        io_workers: int = 8,
        use_nocache: bool = True,
    ) -> None:
        self.slab_dir = Path(slab_dir)
        self.slab_dir.mkdir(parents=True, exist_ok=True)
        self.geometry = geometry
        self.max_uma_bytes = max(geometry.superblock_payload_bytes * 4, int(max_uma_bytes))
        self.use_nocache = bool(use_nocache)

        self.slab_path = self.slab_dir / f"sparse_kv_{geometry.name}.slab"
        self._fd = os.open(
            str(self.slab_path),
            os.O_RDWR | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        if self.use_nocache:
            _set_nocache(self._fd)

        self._lock = threading.RLock()
        self._closed = False
        self._slab_tail = 0
        self._free_offsets: list[int] = []

        # (session_id, layer_idx, superblock_id) -> slab byte offset
        self._disk_offsets: dict[tuple[int, int, int], int] = {}
        # Exact-LRU resident UMA map: key -> _ResidentSuperblock
        self._uma_lru: OrderedDict[tuple[int, int, int], _ResidentSuperblock] = OrderedDict()
        self._uma_bytes = 0

        # Background I/O pool for parallel cold fetches and zero-error shared-indexer lookahead.
        self._io_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(io_workers)),
            thread_name_prefix="sparse-kv-io",
        )
        # In-flight async prefetch futures: key -> Future[(bytearray)]
        self._prefetches: dict[tuple[int, int, int], concurrent.futures.Future] = {}
        self.stats = SparsePagerStats()

        self._dtype_str = "BF16" if geometry.dtype_name == "bfloat16" else "F16"
        self._sb_shape = [1, geometry.n_kv_heads, geometry.superblock_tokens, geometry.head_dim]
        self._half_bytes = geometry.superblock_payload_bytes // 2

    def _alloc_slot_offset_locked(self) -> int:
        if self._free_offsets:
            return self._free_offsets.pop()
        off = self._slab_tail
        self._slab_tail += self.geometry.superblock_aligned_bytes
        return off

    def _evict_until_budget_locked(self, needed_bytes: int, pinned: set[tuple[int, int, int]]) -> None:
        while self._uma_bytes + needed_bytes > self.max_uma_bytes and self._uma_lru:
            victim_key = None
            for k in self._uma_lru:
                if k not in pinned:
                    victim_key = k
                    break
            if victim_key is None:
                break
            entry = self._uma_lru.pop(victim_key)
            self._uma_bytes -= entry.nbytes
            self.stats.evictions += 1

    def _put_uma_locked(
        self,
        key: tuple[int, int, int],
        k_arr: Any,
        v_arr: Any,
        pinned: set[tuple[int, int, int]],
    ) -> _ResidentSuperblock:
        existing = self._uma_lru.get(key)
        if existing is not None:
            self._uma_lru.move_to_end(key)
            return existing
        nbytes = self.geometry.superblock_payload_bytes
        self._evict_until_budget_locked(nbytes, pinned)
        entry = _ResidentSuperblock(key=key, keys=k_arr, values=v_arr, nbytes=nbytes)
        self._uma_lru[key] = entry
        self._uma_bytes += nbytes
        return entry

    def _decode_superblock_view(self, view: memoryview) -> tuple[Any, Any]:
        k_sub = view[: self._half_bytes]
        v_sub = view[self._half_bytes : self._half_bytes * 2]
        try:
            k_arr = array_from_buffer(k_sub, self._dtype_str, self._sb_shape)
            v_arr = array_from_buffer(v_sub, self._dtype_str, self._sb_shape)
            return k_arr, v_arr
        finally:
            k_sub.release()
            v_sub.release()

    def offload_prefill_layer(
        self,
        session_id: int,
        layer_idx: int,
        keys: Any,
        values: Any,
        *,
        sink_superblocks: int = 2,
        recency_superblocks: int = 4,
        warm_logical_blocks: list[int] | None = None,
    ) -> int:
        """Write all complete super-blocks of a prefill layer to the aligned SSD slab,
        keeping ONLY sink + recency + prefill-tail hot super-blocks resident in UMA.

        Returns the number of complete super-blocks committed to SSD.
        """
        mx.eval(keys, values)
        sb_tok = self.geometry.superblock_tokens
        total_tokens = int(keys.shape[2])
        num_sb = total_tokens // sb_tok
        if num_sb == 0:
            return 0

        # Identify which super-blocks stay warm in UMA (MFlashKV Section 6.3 prefill tail warm-up).
        hot_sbs: set[int] = set()
        for sb in range(min(sink_superblocks, num_sb)):
            hot_sbs.add(sb)
        for sb in range(max(0, num_sb - recency_superblocks), num_sb):
            hot_sbs.add(sb)
        if warm_logical_blocks:
            c = self.geometry.coalesce_blocks
            for lb in warm_logical_blocks:
                sb = int(lb) // c
                if 0 <= sb < num_sb:
                    hot_sbs.add(sb)

        # Pack contiguous super-blocks in chunks for high-bandwidth sequential pwrite.
        aligned_sz = self.geometry.superblock_aligned_bytes
        payload_sz = self.geometry.superblock_payload_bytes
        half_sz = self._half_bytes

        # Extract views once for the whole prefill tensor [1, H, num_sb * sb_tok, D]
        k_trim = mx.contiguous(keys[:, :, : num_sb * sb_tok, :])
        v_trim = mx.contiguous(values[:, :, : num_sb * sb_tok, :])
        # Reshape into [num_sb, 1, H, sb_tok, D] via transpose/reshape so each sb is contiguous!
        # Original layout: [1, H, num_sb, sb_tok, D] -> transpose to [num_sb, 1, H, sb_tok, D]
        H = self.geometry.n_kv_heads
        D = self.geometry.head_dim
        k_sbs = mx.contiguous(
            k_trim.reshape(1, H, num_sb, sb_tok, D).transpose(2, 0, 1, 3, 4)
        )
        v_sbs = mx.contiguous(
            v_trim.reshape(1, H, num_sb, sb_tok, D).transpose(2, 0, 1, 3, 4)
        )
        mx.eval(k_sbs, v_sbs)
        k_view, _, _ = extract_tensor_view(k_sbs)
        v_view, _, _ = extract_tensor_view(v_sbs)

        # Write all super-blocks in sequential 4 MiB coalesced batches to F_NOCACHE slab.
        batch_sbs = max(1, (4 * 1024 * 1024) // aligned_sz)
        with self._lock:
            offsets = [self._alloc_slot_offset_locked() for _ in range(num_sb)]
            for sb in range(num_sb):
                self._disk_offsets[(session_id, layer_idx, sb)] = offsets[sb]

        for start in range(0, num_sb, batch_sbs):
            end = min(num_sb, start + batch_sbs)
            # Check if offsets are contiguous (true for fresh prefill!)
            contiguous = all(
                offsets[i] == offsets[start] + (i - start) * aligned_sz
                for i in range(start + 1, end)
            )
            if contiguous:
                total_sz = (end - start) * aligned_sz
                mm = mmap.mmap(-1, total_sz)
                try:
                    mv = memoryview(mm)
                    try:
                        for i in range(start, end):
                            base = (i - start) * aligned_sz
                            mv[base : base + half_sz] = k_view[i * half_sz : (i + 1) * half_sz]
                            mv[base + half_sz : base + payload_sz] = v_view[
                                i * half_sz : (i + 1) * half_sz
                            ]
                    finally:
                        mv.release()
                    _pwrite_aligned_mmap(self._fd, mm, total_sz, offsets[start])
                finally:
                    mm.close()
                self.stats.bytes_written_to_ssd += total_sz
            else:
                mm = mmap.mmap(-1, aligned_sz)
                try:
                    for i in range(start, end):
                        mv = memoryview(mm)
                        try:
                            mv[:half_sz] = k_view[i * half_sz : (i + 1) * half_sz]
                            mv[half_sz:payload_sz] = v_view[i * half_sz : (i + 1) * half_sz]
                        finally:
                            mv.release()
                        _pwrite_aligned_mmap(self._fd, mm, aligned_sz, offsets[i])
                        self.stats.bytes_written_to_ssd += aligned_sz
                finally:
                    mm.close()

        # Populate ONLY the hot super-blocks into UMA LRU pool.
        pinned = {(session_id, layer_idx, sb) for sb in hot_sbs}
        with self._lock:
            for sb in sorted(hot_sbs):
                self._put_uma_locked(
                    (session_id, layer_idx, sb),
                    k_sbs[sb],
                    v_sbs[sb],
                    pinned,
                )

        return num_sb

    def prefetch_logical_blocks_async(
        self,
        session_id: int,
        downstream_layers: tuple[int, ...],
        selected_logical_blocks: list[int] | np.ndarray,
    ) -> int:
        """Launch zero-error async NVMe prefetches for downstream shared-indexer layers."""
        if not downstream_layers:
            return 0
        c = self.geometry.coalesce_blocks
        unique_sbs = sorted({int(b) // c for b in selected_logical_blocks})
        submitted = 0
        payload_sz = self.geometry.superblock_payload_bytes
        fd = self._fd

        with self._lock:
            if self._closed:
                return 0
            for layer_idx in downstream_layers:
                for sb in unique_sbs:
                    key = (session_id, layer_idx, sb)
                    if key in self._uma_lru or key in self._prefetches:
                        continue
                    off = self._disk_offsets.get(key)
                    if off is None:
                        continue
                    self._prefetches[key] = self._io_pool.submit(_pread_aligned, fd, payload_sz, off)
                    submitted += 1
        return submitted

    def gather_logical_blocks(
        self,
        session_id: int,
        layer_idx: int,
        selected_logical_blocks: list[int] | np.ndarray,
    ) -> tuple[Any, Any]:
        """Gather exact chronological (K, V) tensors for ``selected_logical_blocks``.

        Resolves UMA hits in O(1), awaits any in-flight shared-indexer prefetches,
        and parallel-fetches remaining cold misses from the aligned F_NOCACHE slab.
        """
        c = self.geometry.coalesce_blocks
        bt = self.geometry.block_tokens
        logical_list = [int(b) for b in selected_logical_blocks]
        unique_sbs = sorted({b // c for b in logical_list})
        keys_needed = [(session_id, layer_idx, sb) for sb in unique_sbs]
        pinned = set(keys_needed)

        resident: dict[int, _ResidentSuperblock] = {}
        prefetched_futs: list[tuple[int, tuple[int, int, int], concurrent.futures.Future]] = []
        misses: list[tuple[int, tuple[int, int, int], int]] = []

        t_fetch0 = time.perf_counter()
        with self._lock:
            self.stats.total_decode_steps += 1
            self.stats.total_superblock_lookups += len(unique_sbs)
            for sb, key in zip(unique_sbs, keys_needed):
                entry = self._uma_lru.get(key)
                if entry is not None:
                    self._uma_lru.move_to_end(key)
                    resident[sb] = entry
                    self.stats.uma_hits += 1
                    continue
                fut = self._prefetches.pop(key, None)
                if fut is not None:
                    prefetched_futs.append((sb, key, fut))
                    self.stats.prefetch_hits += 1
                    continue
                off = self._disk_offsets.get(key)
                if off is None:
                    raise KeyError(f"Superblock {key} not found on SSD slab")
                misses.append((sb, key, off))
                self.stats.ssd_misses += 1

        # Dispatch true cold misses in parallel (coalescing adjacent disk offsets!).
        payload_sz = self.geometry.superblock_payload_bytes
        aligned_sz = self.geometry.superblock_aligned_bytes
        fd = self._fd

        newly_loaded: list[tuple[int, tuple[int, int, int], Any, Any]] = []
        if misses:
            # Sort by disk offset to coalesce contiguous super-blocks into single preads.
            misses_sorted = sorted(misses, key=lambda item: item[2])
            miss_keys = {sb: key for sb, key, _off in misses}
            runs: list[tuple[int, int, list[tuple[int, int]]]] = []
            r_start = -1
            r_end = -1
            r_items: list[tuple[int, int]] = []
            for sb, _key, off in misses_sorted:
                if r_items and off == r_end and (r_end - r_start + aligned_sz) <= 1024 * 1024:
                    r_items.append((sb, off - r_start))
                    r_end += aligned_sz
                else:
                    if r_items:
                        runs.append((r_start, r_end - r_start, r_items))
                    r_start = off
                    r_end = off + aligned_sz
                    r_items = [(sb, 0)]
            if r_items:
                runs.append((r_start, r_end - r_start, r_items))

            def _fetch_run(run):
                off, length, items = run
                read_len = payload_sz if len(items) == 1 else length
                return _pread_aligned(fd, read_len, off), items

            if len(runs) == 1:
                buf, items = _fetch_run(runs[0])
                fetched_runs = [(buf, items)]
            else:
                futs = [self._io_pool.submit(_fetch_run, r) for r in runs]
                fetched_runs = [f.result() for f in futs]

            bytes_read = 0
            for buf, items in fetched_runs:
                bytes_read += len(buf)
                mv = buf.view()
                try:
                    for sb, rel in items:
                        sub = mv[rel : rel + payload_sz]
                        try:
                            k_arr, v_arr = self._decode_superblock_view(sub)
                        finally:
                            sub.release()
                        newly_loaded.append((sb, miss_keys[sb], k_arr, v_arr))
                finally:
                    mv.release()
                    buf.close()
            self.stats.bytes_read_from_ssd += bytes_read

        # Collect completed prefetches into UMA LRU pool.
        for sb, key, fut in prefetched_futs:
            buf = fut.result()
            self.stats.bytes_read_from_ssd += len(buf)
            mv = buf.view()
            try:
                k_arr, v_arr = self._decode_superblock_view(mv)
            finally:
                mv.release()
                buf.close()
            newly_loaded.append((sb, key, k_arr, v_arr))

        if newly_loaded:
            with self._lock:
                for sb, key, k_arr, v_arr in newly_loaded:
                    resident[sb] = self._put_uma_locked(key, k_arr, v_arr, pinned)

        if misses or prefetched_futs:
            self.stats.total_miss_fetch_s += time.perf_counter() - t_fetch0

        # Assemble exact chronological [1, H, len(logical_list) * bt, D] tensors!
        # Group consecutive logical blocks that belong to the SAME superblock to minimize slice ops.
        k_slices: list[Any] = []
        v_slices: list[Any] = []
        i = 0
        n = len(logical_list)
        while i < n:
            sb = logical_list[i] // c
            local_start = (logical_list[i] % c) * bt
            j = i + 1
            while (
                j < n
                and (logical_list[j] // c) == sb
                and logical_list[j] == logical_list[j - 1] + 1
            ):
                j += 1
            local_end = local_start + (j - i) * bt
            entry = resident[sb]
            k_slices.append(entry.keys[:, :, local_start:local_end, :])
            v_slices.append(entry.values[:, :, local_start:local_end, :])
            i = j

        if len(k_slices) == 1:
            return k_slices[0], v_slices[0]
        return mx.concatenate(k_slices, axis=2), mx.concatenate(v_slices, axis=2)

    @property
    def uma_resident_bytes(self) -> int:
        with self._lock:
            return self._uma_bytes

    @property
    def ssd_offloaded_bytes(self) -> int:
        with self._lock:
            return len(self._disk_offsets) * self.geometry.superblock_payload_bytes

    def release_session(self, session_id: int) -> None:
        dropped_futs: list[concurrent.futures.Future] = []
        with self._lock:
            to_remove = [k for k in self._uma_lru if k[0] == session_id]
            for k in to_remove:
                entry = self._uma_lru.pop(k)
                self._uma_bytes -= entry.nbytes
            disk_keys = [k for k in self._disk_offsets if k[0] == session_id]
            for k in disk_keys:
                self._free_offsets.append(self._disk_offsets.pop(k))
            for k in [k for k in self._prefetches if k[0] == session_id]:
                fut = self._prefetches.pop(k, None)
                if fut is not None:
                    dropped_futs.append(fut)
        for fut in dropped_futs:
            if not fut.cancel():
                try:
                    fut.result().close()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._prefetches.values())
            self._prefetches.clear()
            self._io_pool.shutdown(wait=True)
            for fut in pending:
                if fut.done() and not fut.cancelled() and fut.exception() is None:
                    fut.result().close()
            try:
                os.close(self._fd)
            except OSError:
                pass
            try:
                self.slab_path.unlink(missing_ok=True)
            except OSError:
                pass
