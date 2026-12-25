# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for expert-route grouping, Qwen4 8-bit PLE I/O, and MTP burst wiring.

Does NOT import ``mlx`` or touch the GPU; safe to run during peak GPU reservation.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import mmap
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import test_qwen4_runtime_ple_fork_cpu as ple_runtime

ROOT = Path(__file__).resolve().parents[1]


def _simulate_bitonic_group_routes(
    indices: list[int], active_s: int | None = None
) -> tuple[list[int], list[int], list[int], int]:
    """Reference CPU simulation of the 1-TG bitonic-sort expert-route grouper."""
    s = len(indices)
    nt = 64 if s <= 64 else (128 if s <= 128 else 256)
    active = s if active_s is None else min(s, active_s)
    keys = [
        ((int(indices[i]) << 16) | i) if i < active else 0xFFFFFFFFFFFFFFFF
        for i in range(nt)
    ]
    size = 2
    while size <= nt:
        stride = size >> 1
        while stride > 0:
            nxt = list(keys)
            for tid in range(nt):
                partner = tid ^ stride
                if partner > tid:
                    asc = (tid & size) == 0
                    a, b = keys[tid], keys[partner]
                    if (a > b) if asc else (a < b):
                        nxt[tid], nxt[partner] = b, a
            keys = nxt
            stride >>= 1
        size <<= 1

    sorted_slots = [0] * s
    is_start = [0] * nt
    my_exps = [0xFFFFFFFF] * nt
    for tid in range(active):
        kv = keys[tid]
        my_exp = kv >> 16
        my_exps[tid] = my_exp
        sorted_slots[tid] = kv & 0xFFFF
        prev_exp = 0xFFFFFFFF if tid == 0 else (keys[tid - 1] >> 16)
        is_start[tid] = 1 if (tid == 0 or my_exp != prev_exp) else 0

    incl = []
    running = 0
    for v in is_start:
        running += v
        incl.append(running)
    total_groups = running

    unique_experts = [0xFFFFFFFF] * s
    group_offsets = [active] * (s + 1)
    for tid in range(active):
        if is_start[tid] == 1:
            g = incl[tid] - 1
            unique_experts[g] = my_exps[tid]
            group_offsets[g] = tid
    return unique_experts, group_offsets, sorted_slots, total_groups


def _write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (arr, dtype) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    encoded = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(chunks))


class ExpertRouteGroupingCPUTests(unittest.TestCase):
    def test_bitonic_grouping_invariants_across_verify_sizes(self):
        rng = np.random.default_rng(2026)
        cases = [
            ([5] * 20, None),  # all tokens pick same expert
            (list(range(160)), None),  # all distinct experts (T=16, TOPK=10)
            (rng.integers(0, 12, size=80).tolist(), None),  # heavy co-activation
            (rng.integers(0, 64, size=64).tolist(), None),  # GLM-5.3 T=8, TOPK=8
            (rng.integers(0, 8, size=160).tolist(), 40),  # live_rows truncation
            (rng.integers(0, 8, size=80).tolist(), 0),  # zero live rows
            ([42], None),  # S=1 edge case
        ]
        for indices, active_s in cases:
            with self.subTest(s=len(indices), active_s=active_s):
                uexp, goff, sslots, gcnt = _simulate_bitonic_group_routes(
                    indices, active_s=active_s
                )
                eff = len(indices) if active_s is None else min(len(indices), active_s)
                expected_groups: dict[int, list[int]] = {}
                for slot, exp in enumerate(indices[:eff]):
                    expected_groups.setdefault(exp, []).append(slot)
                expected_order = sorted(expected_groups)

                self.assertEqual(gcnt, len(expected_order))
                self.assertEqual(uexp[:gcnt], expected_order)
                self.assertTrue(all(x == 0xFFFFFFFF for x in uexp[gcnt:]))
                self.assertEqual(goff[gcnt], eff)
                self.assertTrue(all(o == eff for o in goff[gcnt:]))
                for g, exp in enumerate(expected_order):
                    start, end = goff[g], goff[g + 1]
                    self.assertEqual(sslots[start:end], expected_groups[exp])


class Qwen4EightBitPLECPUTests(unittest.TestCase):
    def test_advise_page_runs_coalesces_contiguous_and_deduplicates(self):
        page_size = ple_runtime.NS["_PLE_PAGE_SIZE"]
        calls: list[tuple[int, int, int]] = []

        class FakeMapping:
            def madvise(self, advice, start, length):
                calls.append((advice, start, length))

        pages = np.array([10, 3, 4, 5, 3, 12, 11, 20], dtype=np.int64)
        ple_runtime.NS["_ple_advise_page_runs"](FakeMapping(), pages)
        self.assertEqual(
            calls,
            [
                (mmap.MADV_WILLNEED, 3 * page_size, 3 * page_size),
                (mmap.MADV_WILLNEED, 10 * page_size, 3 * page_size),
                (mmap.MADV_WILLNEED, 20 * page_size, 1 * page_size),
            ],
        )

    def test_configure_fd_sets_f_rdahead_zero_on_darwin(self):
        if sys.platform != "darwin":
            self.skipTest("macOS-specific F_RDAHEAD check")
        import fcntl

        with patch.object(fcntl, "fcntl") as mock_fcntl:
            with patch.dict(os.environ, {"OMLX_PLE_RDAHEAD": "0"}):
                ple_runtime.NS["_ple_configure_fd"](99)
            mock_fcntl.assert_called_once()
            args = mock_fcntl.call_args[0]
            self.assertEqual(args[0], 99)
            self.assertEqual(args[2], 0)

        with patch.object(fcntl, "fcntl") as mock_fcntl:
            with patch.dict(os.environ, {"OMLX_PLE_RDAHEAD": "1"}):
                ple_runtime.NS["_ple_configure_fd"](99)
            mock_fcntl.assert_not_called()

    def test_8bit_ple_assemble_small_and_prefetch_host_dedup(self):
        """8-bit group_size=32 sharded PLE gathers exact bytes with memoryview copy and dedup."""
        dims = 64
        shard_rows = 12
        num_shards = 3
        words = dims * 8 // 32  # 16 uint32 words per row for bits=8
        groups = dims // 32  # 2 groups per row for group_size=32
        rng = np.random.default_rng(77)

        all_w, all_s, all_b = [], [], []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            weight_map: dict[str, str] = {}
            for s in range(num_shards):
                w = rng.integers(0, 2**32 - 1, size=(shard_rows, words), dtype=np.uint32)
                sc = rng.integers(15000, 17000, size=(shard_rows, groups), dtype=np.uint16)
                bi = rng.integers(15000, 17000, size=(shard_rows, groups), dtype=np.uint16)
                all_w.append(w)
                all_s.append(sc)
                all_b.append(bi)
                fname = f"ple_shard_{s}.safetensors"
                prefix = f"table.shard_{s}"
                _write_safetensors(
                    tmp_path / fname,
                    {
                        f"{prefix}.weight": (w, "U32"),
                        f"{prefix}.scales": (sc, "BF16"),
                        f"{prefix}.biases": (bi, "BF16"),
                    },
                )
                for field in ("weight", "scales", "biases"):
                    weight_map[f"{prefix}.{field}"] = fname
            (tmp_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )

            class FakeArray:
                def __init__(self, arr: np.ndarray):
                    self.arr = arr
                    self.dtype = arr.dtype

                def view(self, dtype):
                    return FakeArray(self.arr)

                def astype(self, dtype):
                    return self

                def __mul__(self, other):
                    return self

                def reshape(self, *shape):
                    return FakeArray(self.arr.reshape(*shape))

            fake_mx = types.SimpleNamespace(
                ones=lambda shape, dtype: FakeArray(np.ones(shape, dtype=np.float32)),
                bfloat16=np.uint16,
                int32=np.int32,
                array=lambda x, dtype=None: FakeArray(np.asarray(x, dtype=dtype)),
                dequantize=lambda w, s, b, **kw: FakeArray(
                    w.arr.view(np.uint8).reshape(w.arr.shape[0], dims).astype(np.float32)
                ),
                take=lambda x, idx, axis=0: FakeArray(np.take(x.arr, idx.arr, axis=axis)),
            )

            real_mx = ple_runtime.NS["mx"]
            ple_runtime.NS["mx"] = fake_mx
            try:
                emb = ple_runtime.NS["DiskBackedShardedEmbedding"](
                    tmp_path, "table", (shard_rows,) * num_shards, dims
                )
                try:
                    # Verify inferred 8-bit, group_size=32 affine specs on all shards.
                    for s in range(num_shards):
                        spec = emb._shard_specs[s]
                        self.assertEqual(spec[3:], (8, 32, "affine"))

                    # 1. _assemble_small exact byte parity across shards & duplicates.
                    host = np.array([0, 15, 35, 15, 2, 24, 35, 0, 11, 23], dtype=np.int64)
                    plan = emb._plan(host)
                    self.assertIsNotNone(plan)
                    bufs = emb._assemble_small(host, plan)
                    cat_w = np.concatenate(all_w, axis=0)
                    cat_s = np.concatenate(all_s, axis=0)
                    cat_b = np.concatenate(all_b, axis=0)
                    np.testing.assert_array_equal(bufs[0], cat_w[host])
                    np.testing.assert_array_equal(bufs[1], cat_s[host])
                    np.testing.assert_array_equal(bufs[2], cat_b[host])

                    # 2. _gather_owned deduplicates repeated indices while preserving rows_read.
                    out = emb.gather_host(host, (2, 5))
                    self.assertEqual(emb.rows_read, 10)
                    self.assertEqual(emb.unique_rows_read, 7)
                    expected = cat_w[host].view(np.uint8).reshape(2, 5, dims).astype(np.float32)
                    np.testing.assert_array_equal(out.arr, expected)

                    # 3. prefetch_host hits on subsequent gather_host call.
                    host2 = np.array([1, 13, 25, 30], dtype=np.int64)
                    emb.prefetch_host(host2, small=True)
                    out2 = emb.gather_host(host2, (1, 4))
                    self.assertTrue(emb.last_prefetch_hit)
                    expected2 = cat_w[host2].view(np.uint8).reshape(1, 4, dims).astype(np.float32)
                    np.testing.assert_array_equal(out2.arr, expected2)
                finally:
                    emb.close()
            finally:
                ple_runtime.NS["mx"] = real_mx


class Qwen4ContextCopyExtensionCPUTests(unittest.TestCase):
    def test_context_copy_extension_engages_for_qwen4_wide_window_without_explicit_cap(self):
        """Qwen4 sets _omlx_mtp_row_exact_verify=True and _omlx_mtp_wide_copy_rows=512
        without _omlx_mtp_max_verify_rows; _context_copy_extension must still fire."""
        cc_spec = importlib.util.spec_from_file_location(
            "omlx_context_copy_cpu",
            ROOT / "omlx/patches/mlx_lm_mtp/context_copy.py",
        )
        cc_mod = importlib.util.module_from_spec(cc_spec)
        cc_spec.loader.exec_module(cc_mod)

        bg_tree = ast.parse((ROOT / "omlx/patches/mlx_lm_mtp/batch_generator.py").read_text())
        funcs = [
            node
            for node in bg_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"_max_verify_rows", "_context_copy_extension"}
        ]
        ns = {
            "Any": object,
            "List": list,
            "Optional": object,
            "_MtpState": object,
            "_context_copy": cc_mod,
        }
        exec(compile(ast.Module(body=funcs, type_ignores=[]), "bg_ext", "exec"), ns)

        qwen4_like_model = types.SimpleNamespace(
            _omlx_mtp_row_exact_verify=True,
            _omlx_mtp_wide_copy_rows=512,
        )
        copier = cc_mod.ContextCopy(wide_window=True)
        # 10-token suffix match (below 12-token full copy, inside 6..11 hybrid extension)
        pattern = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
        continuation = [201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211]
        history = [1, 2, 3] + pattern + continuation + [999, 998] + pattern
        copier.extend(history, [])

        gen_batch = types.SimpleNamespace(
            model=qwen4_like_model,
            max_tokens=[1024],
            _num_tokens=[10],
            tokens=[history],
        )
        state = types.SimpleNamespace(context_copy=copier)
        ext = ns["_context_copy_extension"](gen_batch, state, [], mtp_depth=3)
        self.assertEqual(ext, continuation[3:11])

        # Narrow non-row-exact model without explicit cap stays safely disabled.
        narrow_state = types.SimpleNamespace(context_copy=cc_mod.ContextCopy(wide_window=False))
        self.assertEqual(ns["_context_copy_extension"](gen_batch, narrow_state, [], mtp_depth=3), [])


if __name__ == "__main__":
    unittest.main()
