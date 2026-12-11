# SPDX-License-Identifier: Apache-2.0
"""Tests for decode-time sparse KV SSD paging (SparseKVSlabPager)."""

from __future__ import annotations

import importlib
import ctypes
import mmap
import os
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np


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

from omlx.cache.sparse_kv_pager import (
    SparseKVSlabPager,
    deepseek_v41_csa2_geometry,
    qwen4_qsa_geometry,
)
from omlx.patches import mlx_vlm_qwen4_exp_compat as _qwen4_compat

_qwen4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
_qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
contiguous_causal_gathered_qsa_decode = _qsa_fast.contiguous_causal_gathered_qsa_decode
contiguous_causal_gathered_qsa_decode_paged = (
    _qsa_fast.contiguous_causal_gathered_qsa_decode_paged
)


def _finite_bf16(rng: np.random.Generator, shape: tuple[int, ...]) -> mx.array:
    u16 = rng.integers(0, 65535, size=shape, dtype=np.uint16) & np.uint16(0xFEFF)
    arr = mx.array(u16).view(mx.bfloat16)
    mx.eval(arr)
    return arr


class TestSparseKVSlabPager(unittest.TestCase):
    def test_qwen4_qsa_paged_decode_exact_parity(self) -> None:
        rng = np.random.default_rng(101)
        geom = qwen4_qsa_geometry(n_kv_heads=2, head_dim=256, coalesce_blocks=8)
        key_tokens = 4096 + 2
        max_blocks = key_tokens // geom.block_tokens
        indexer_head_dim = 128
        num_q_heads = 16

        q = mx.array(
            rng.standard_normal((1, num_q_heads, 1, geom.head_dim)).astype(np.float16)
        ).astype(mx.bfloat16)
        k = mx.array(
            rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(
                np.float16
            )
        ).astype(mx.bfloat16)
        v = mx.array(
            rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(
                np.float16
            )
        ).astype(mx.bfloat16)
        idx_q = mx.array(
            rng.standard_normal((1, 1, 4, indexer_head_dim)).astype(np.float16)
        ).astype(mx.bfloat16)
        pooled_idx_k = mx.array(
            rng.standard_normal((1, max_blocks, indexer_head_dim)).astype(np.float16)
        ).astype(mx.bfloat16)
        mx.eval(q, k, v, idx_q, pooled_idx_k)

        ref = contiguous_causal_gathered_qsa_decode(
            q,
            k,
            v,
            idx_q,
            pooled_idx_k,
            num_query_heads=num_q_heads,
            num_key_value_heads=geom.n_kv_heads,
            head_dim=geom.head_dim,
            indexer_head_dim=indexer_head_dim,
            compress_ratio=geom.block_tokens,
            token_budget=geom.topk_blocks * geom.block_tokens,
        )
        mx.eval(ref)

        with tempfile.TemporaryDirectory(prefix="omlx_qsa_pager_") as td:
            pager = SparseKVSlabPager(Path(td), geom, max_uma_bytes=2 * 1024 * 1024)
            try:
                sb_tok = geom.superblock_tokens
                complete = (key_tokens // sb_tok) * sb_tok
                pager.offload_prefill_layer(
                    1,
                    0,
                    k[:, :, :complete, :],
                    v[:, :, :complete, :],
                    sink_superblocks=1,
                    recency_superblocks=1,
                )
                got = contiguous_causal_gathered_qsa_decode_paged(
                    q,
                    k[:, :, complete:, :],
                    v[:, :, complete:, :],
                    idx_q,
                    pooled_idx_k,
                    pager=pager,
                    session_id=1,
                    layer_idx=0,
                    key_tokens=key_tokens,
                    num_query_heads=num_q_heads,
                    num_key_value_heads=geom.n_kv_heads,
                    head_dim=geom.head_dim,
                    indexer_head_dim=indexer_head_dim,
                    compress_ratio=geom.block_tokens,
                    token_budget=geom.topk_blocks * geom.block_tokens,
                )
                mx.eval(got)
                max_diff = float(
                    mx.max(
                        mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
                    ).item()
                )
                self.assertEqual(max_diff, 0.0)
                self.assertGreater(pager.stats.ssd_misses, 0)
                if sys.platform == "darwin":
                    self.assertEqual(_resident_ubc_pages(pager.slab_path), 0)
            finally:
                pager.close()

    def test_csa2_zero_error_shared_indexer_lookahead(self) -> None:
        rng = np.random.default_rng(202)
        geom = deepseek_v41_csa2_geometry(num_layers=4, shared_group=4)
        ctx = 4096
        k = _finite_bf16(rng, (1, geom.n_kv_heads, ctx, geom.head_dim))
        v = _finite_bf16(rng, (1, geom.n_kv_heads, ctx, geom.head_dim))
        with tempfile.TemporaryDirectory(prefix="omlx_csa2_pager_") as td:
            pager = SparseKVSlabPager(Path(td), geom, max_uma_bytes=4 * 1024 * 1024)
            try:
                for l in range(4):
                    pager.offload_prefill_layer(
                        1, l, k, v, sink_superblocks=1, recency_superblocks=1
                    )
                selected = [5, 12, 20, 33, 44]
                submitted = pager.prefetch_logical_blocks_async(1, (1, 2, 3), selected)
                self.assertGreater(submitted, 0)
                for l in (1, 2, 3):
                    kg, vg = pager.gather_logical_blocks(1, l, selected)
                    mx.eval(kg, vg)
                    self.assertEqual(kg.shape[2], len(selected) * geom.block_tokens)
                self.assertGreater(pager.stats.prefetch_hits, 0)
                self.assertEqual(pager.stats.ssd_misses, 0)
            finally:
                pager.close()


if __name__ == "__main__":
    unittest.main()
