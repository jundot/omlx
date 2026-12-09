# SPDX-License-Identifier: Apache-2.0
"""Tests for the 16 KiB-aligned F_NOCACHE slab store and layer-major prefetcher."""

from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.slab_store import SLAB_ALIGN


def _resident_ubc_pages(path: Path) -> int:
    """Return the number of OS Unified Buffer Cache pages resident for ``path`` on macOS."""
    size = path.stat().st_size
    if size == 0:
        return 0
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.mincore.restype = ctypes.c_int
    page_size = os.sysconf("SC_PAGESIZE")
    fd = os.open(path, os.O_RDWR)
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            n_pages = (size + page_size - 1) // page_size
            vec = ctypes.create_string_buffer(n_pages)
            rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
            if rc != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            return sum(1 for b in vec.raw if b & 1)
        finally:
            mm.close()
    finally:
        os.close(fd)


def _finite_bf16(rng: np.random.Generator, shape: tuple[int, ...]) -> mx.array:
    u16 = rng.integers(0, 65535, size=shape, dtype=np.uint16) & np.uint16(0xFEFF)
    arr = mx.array(u16).view(mx.bfloat16)
    mx.eval(arr)
    return arr


class TestAlignedSlabStoreAndPagedManager(unittest.TestCase):
    def test_slab_alignment_batch_commit_reopen_prefetch_and_eviction(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory(prefix="omlx_slab_test_") as td:
            cache_dir = Path(td)
            num_layers = 4
            block_size = 32
            shape = (1, 2, block_size, 64)

            mgr = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=64 * 1024 * 1024,
                hot_cache_max_bytes=0,
                expected_model_name="test-slab-model",
                expected_num_layers=num_layers,
                expected_block_size=block_size,
                storage_backend="slab",
            )
            blocks = []
            hashes = []
            for i in range(6):
                layers = [
                    (_finite_bf16(rng, shape), _finite_bf16(rng, shape))
                    for _ in range(num_layers)
                ]
                bh = hashlib.sha256(f"blk-{i}".encode()).digest()
                ok = mgr.save_block(
                    bh,
                    layers,
                    token_count=block_size,
                    model_name="test-slab-model",
                    parent_hash=hashes[-1] if hashes else None,
                )
                self.assertTrue(ok)
                blocks.append(layers)
                hashes.append(bh)

            self.assertTrue(mgr.wait_for_pending_writes(timeout=30.0))
            assert mgr._slab_store is not None
            for bh in hashes:
                rec = mgr._slab_store.get_record(bh)
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertEqual(rec.slab_offset % SLAB_ALIGN, 0)
                self.assertEqual(rec.slab_length % SLAB_ALIGN, 0)
                self.assertEqual(len(rec.layer_extents), num_layers)
            mgr.close()

            # Reopen fresh manager and verify cold-start SQLite index scan & batch restore.
            mgr2 = PagedSSDCacheManager(
                cache_dir=cache_dir,
                max_size_bytes=64 * 1024 * 1024,
                hot_cache_max_bytes=0,
                expected_model_name="test-slab-model",
                expected_num_layers=num_layers,
                expected_block_size=block_size,
                storage_backend="slab",
            )
            for bh in hashes:
                self.assertTrue(mgr2.has_block(bh))
            # Slab mode bypasses buffered OS-page-cache warming (warm_files) to keep UBC clean.
            self.assertEqual(mgr2.prefetch_candidates(hashes), [])

            restored_batch = mgr2.load_blocks_batch(hashes)
            self.assertEqual(len(restored_batch), len(hashes))
            for i, (ref_layers, got_layers) in enumerate(zip(blocks, restored_batch)):
                self.assertIsNotNone(got_layers, f"Block {i} missing")
                assert got_layers is not None
                for l in range(num_layers):
                    diff_k = float(
                        mx.max(
                            mx.abs(
                                ref_layers[l][0].astype(mx.float32)
                                - got_layers[l][0].astype(mx.float32)
                            )
                        ).item()
                    )
                    diff_v = float(
                        mx.max(
                            mx.abs(
                                ref_layers[l][1].astype(mx.float32)
                                - got_layers[l][1].astype(mx.float32)
                            )
                        ).item()
                    )
                    self.assertEqual(diff_k, 0.0)
                    self.assertEqual(diff_v, 0.0)

            # Verify LayerMajorPrefetcher restores layer-by-layer bit-identically.
            prefetcher = mgr2.create_layer_prefetcher(
                hashes, num_layers=num_layers, lookahead=2
            )
            self.assertIsNotNone(prefetcher)
            assert prefetcher is not None
            try:
                for l in range(num_layers):
                    layer_dicts = prefetcher.get_layer(l)
                    self.assertEqual(len(layer_dicts), len(hashes))
                    for i, d in enumerate(layer_dicts):
                        self.assertIsNotNone(d)
                        assert d is not None
                        k_got = d.get(f"layer_{l}_state_0", d.get(f"layer_{l}_keys"))
                        v_got = d.get(f"layer_{l}_state_1", d.get(f"layer_{l}_values"))
                        self.assertIsNotNone(k_got)
                        self.assertIsNotNone(v_got)
                        self.assertEqual(
                            float(
                                mx.max(
                                    mx.abs(
                                        blocks[i][l][0].astype(mx.float32)
                                        - k_got.astype(mx.float32)
                                    )
                                ).item()
                            ),
                            0.0,
                        )
                        self.assertEqual(
                            float(
                                mx.max(
                                    mx.abs(
                                        blocks[i][l][1].astype(mx.float32)
                                        - v_got.astype(mx.float32)
                                    )
                                ).item()
                            ),
                            0.0,
                        )
            finally:
                prefetcher.close()

            if sys.platform == "darwin":
                slab_path = cache_dir / "kv_slab.bin"
                self.assertEqual(_resident_ubc_pages(slab_path), 0)

            # Delete middle blocks & verify free-extent coalescing & reuse.
            self.assertTrue(mgr2.delete_block(hashes[1]))
            self.assertTrue(mgr2.delete_block(hashes[2]))
            assert mgr2._slab_store is not None
            self.assertEqual(len(mgr2._slab_store._free_extents), 1)
            new_bh = hashlib.sha256(b"reused-slot").digest()
            self.assertTrue(
                mgr2.save_block(
                    new_bh, blocks[0], token_count=block_size, model_name="test-slab-model"
                )
            )
            self.assertTrue(mgr2.wait_for_pending_writes(timeout=30.0))
            rec_new = mgr2._slab_store.get_record(new_bh)
            self.assertIsNotNone(rec_new)
            assert rec_new is not None
            self.assertEqual(
                rec_new.slab_offset, SLAB_ALIGN * (rec_new.slab_length // SLAB_ALIGN)
            )

            cleared = mgr2.clear()
            self.assertGreaterEqual(cleared, 5)
            mgr2.close()


if __name__ == "__main__":
    unittest.main()
