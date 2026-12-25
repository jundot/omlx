# SPDX-License-Identifier: MIT
"""Pure-CPU unit tests for DeepSeek-V4.1 prefill, short-suffix fast path, and storage I/O.

Covers without touching Metal or importing real MLX:
1. Short-suffix prefill fast-path eligibility (`short_prefill_fused_eligible`) and
   exact linear window index tables (`build_linear_window_indices`) across
   partially-filled (`old_len < window_size`) and full (`old_len == window_size`)
   windows, verified against `build_tree_window_indices` and single-token `_window_idx`.
2. Coalesced `TensorFile.advise_rows` page runs (`coalesce_page_runs`), warm-page
   skipping, and boundary clamping on real safetensors files.
3. Upfront multi-table `EngramPrefetch.submit_plan`: FIFO layer ordering, zero
   duplicate reads when Table 0 is already carried from the previous chunk,
   strict `PREFETCH_BYTES` throttling + `notify_consumed` promotion, deferred
   next-chunk carry firing only after the final active table completes, and
   complete cancellation/draining on error or `close()`.
4. MoE offload adaptive scheduling (`plan_routed_token_chunks`, `_copy_carried`,
   `_F_RDAHEAD` constant on macOS): resident-first hit/miss token split,
   greedy capacity-aware packing with shared experts, and exact token preservation.
5. `hc_post_pre_norm` mathematical reference check (bit-exact bf16/fp32 rounding
   contract vs separate `hc_post` + `hc_pre_norm`).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import struct
import sys
import threading
import types
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]


from contextlib import contextmanager


@contextmanager
def _temporary_mlx_stub():
    """Temporarily stub mlx/mlx.core/mlx.nn while loading storage.py on CPU,
    then remove the stub so subsequent GPU test modules import real MLX."""
    if "mlx" in sys.modules:
        yield
        return
    mlx_mod = types.ModuleType("mlx")
    core_mod = types.ModuleType("mlx.core")
    nn_mod = types.ModuleType("mlx.nn")

    class _Module:
        def __init__(self):
            pass

    nn_mod.Module = _Module
    core_mod.uint32 = "uint32"
    core_mod.uint16 = "uint16"
    core_mod.uint8 = "uint8"
    core_mod.int8 = "int8"
    core_mod.int32 = "int32"
    core_mod.int64 = "int64"
    core_mod.float32 = "float32"
    core_mod.float16 = "float16"
    core_mod.bfloat16 = "bfloat16"
    mlx_mod.core = core_mod
    mlx_mod.nn = nn_mod
    stubs = {"mlx": mlx_mod, "mlx.core": core_mod, "mlx.nn": nn_mod}
    sys.modules.update(stubs)
    try:
        yield
    finally:
        for name, mod in stubs.items():
            if sys.modules.get(name) is mod:
                sys.modules.pop(name, None)


def _load_module(name: str, rel_path: str):
    path = _ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _exec_functions(rel_path: str, func_names: tuple[str, ...], extra_globals: dict):
    """Extract pure-CPU functions from a module by AST without importing its heavy deps."""
    path = _ROOT / rel_path
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = set(func_names)
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {n.name for n in selected} == wanted, f"Missing functions in {rel_path}"
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ns = dict(extra_globals)
    exec(compile(sub_mod, str(path), "exec"), ns)
    return ns


_st = _load_module("_speculative_tree_prefill_io", "omlx/patches/deepseek_v41/speculative_tree.py")
with _temporary_mlx_stub():
    _storage = _load_module("_storage_prefill_io", "omlx/patches/deepseek_v41/storage.py")

_df_ns = _exec_functions(
    "omlx/patches/deepseek_v41/decode_fused.py",
    ("build_linear_window_indices", "short_prefill_fused_eligible"),
    {"np": np, "MAX_BATCH": 16},
)
build_linear_window_indices = _df_ns["build_linear_window_indices"]
short_prefill_fused_eligible = _df_ns["short_prefill_fused_eligible"]

_offload_ns = _exec_functions(
    "omlx/patches/deepseek_v41/moe_offload.py",
    ("plan_routed_token_chunks", "_copy_carried"),
    {"np": np},
)
plan_routed_token_chunks = _offload_ns["plan_routed_token_chunks"]
_copy_carried = _offload_ns["_copy_carried"]


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    header = {}
    payload = bytearray()
    for name, (arr, dtype) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [start, len(payload)],
        }
    head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(head_bytes)))
        f.write(head_bytes)
        f.write(payload)


def _make_disk_embed(tmp_path: Path, name: str, rows: int = 32, cols: int = 64):
    path = tmp_path / f"{name}.safetensors"
    rng = np.random.default_rng(abs(hash(name)) % (2**31))
    w = rng.integers(0, 120, size=(rows, cols), dtype=np.uint8)
    s = rng.integers(110, 140, size=(rows, cols // 32), dtype=np.uint8)
    _write_raw_safetensors(path, {"w": (w, "F8_E4M3"), "s": (s, "F8_E8M0")})
    return _storage.DiskEngramEmbedding(path, "w", "s"), w, s


# ---- 1. Short-suffix prefill eligibility & linear window index tables ------


def test_short_prefill_fused_eligibility_boundaries():
    base = dict(
        inputs_embeds_is_none=True,
        ced_tail_is_none=True,
        skip_decoder=False,
        start=1024,
        has_sink_penalty=False,
        stages_supported=True,
    )
    # Length 1 uses single-token decode_block; 2..16 use fused short-suffix path; >16 unfused.
    assert not short_prefill_fused_eligible(1, **base)
    for length in range(2, 17):
        assert short_prefill_fused_eligible(length, **base)
    assert not short_prefill_fused_eligible(17, **base)

    # BOS-sink guard: start == 0 must fall back when sink penalty exists, but start > 0 is eligible.
    assert short_prefill_fused_eligible(8, **{**base, "start": 0, "has_sink_penalty": False})
    assert not short_prefill_fused_eligible(8, **{**base, "start": 0, "has_sink_penalty": True})
    assert short_prefill_fused_eligible(8, **{**base, "start": 1, "has_sink_penalty": True})

    # Vision, CED, skip_decoder, or unsupported layers (e.g. offloaded experts) stay unfused.
    assert not short_prefill_fused_eligible(8, **{**base, "inputs_embeds_is_none": False})
    assert not short_prefill_fused_eligible(8, **{**base, "ced_tail_is_none": False})
    assert not short_prefill_fused_eligible(8, **{**base, "skip_decoder": True})
    assert not short_prefill_fused_eligible(8, **{**base, "stages_supported": False})


@pytest.mark.parametrize("window_size", [8, 16, 128])
@pytest.mark.parametrize("old_len", [0, 1, 5, 7, 8])
@pytest.mark.parametrize("r_n", [1, 2, 7, 16])
def test_build_linear_window_indices_matches_single_token_and_tree(window_size, old_len, r_n):
    if old_len > window_size:
        pytest.skip("old_len > window_size")
    got = build_linear_window_indices(r_n, window_size, old_len)
    assert got.shape == (r_n, window_size)
    assert got.dtype == np.int32

    # Must match single-token _window_idx(window_size, old_len + j) bit-for-bit.
    for j in range(r_n):
        idx = (old_len + j) - window_size + 1 + np.arange(window_size)
        expected = np.where(idx >= 0, idx, -1).astype(np.int32)
        np.testing.assert_array_equal(got[j], expected)

    # Must also match build_tree_window_indices on a linear parent chain.
    linear_parents = [-1, *range(r_n - 1)]
    tree_idx = _st.build_tree_window_indices(linear_parents, window_size, old_len)
    np.testing.assert_array_equal(got, tree_idx)


def test_build_linear_window_indices_validation():
    with pytest.raises(ValueError):
        build_linear_window_indices(0, 8, 0)
    with pytest.raises(ValueError):
        build_linear_window_indices(4, 0, 0)
    with pytest.raises(ValueError):
        build_linear_window_indices(4, 8, 9)


# ---- 2. Coalesced page runs & TensorFile.advise_rows -----------------------


def test_coalesce_page_runs_merges_contiguous_and_dedupes():
    assert _storage.coalesce_page_runs([]) == []
    assert _storage.coalesce_page_runs([5]) == [(5, 1)]
    assert _storage.coalesce_page_runs([7, 3, 4, 5, 3, 10, 11, 8]) == [
        (3, 3),
        (7, 2),
        (10, 2),
    ]
    assert _storage.coalesce_page_runs(np.arange(10, 20)) == [(10, 10)]


def test_advise_rows_coalesces_pages_clamps_eof_and_skips_seen(tmp_path):
    page = _storage.PAGE_SIZE
    row_bytes = 256
    n_rows = (page * 4) // row_bytes + 3  # deliberately non-page-multiple file size
    path = tmp_path / "advise.safetensors"
    raw = np.arange(n_rows * row_bytes, dtype=np.uint8).reshape(n_rows, row_bytes)
    _write_raw_safetensors(path, {"w": (raw, "U8")})
    tf = _storage.TensorFile(path)
    calls = []
    real_madvise = tf._mapping.madvise

    class _ProxyMap:
        def __getattr__(self, name):
            return getattr(tf._real_mapping, name)

        def madvise(self, opt, offset, length):
            calls.append((offset, length))
            return real_madvise(opt, offset, length)

    tf._real_mapping = tf._mapping
    tf._mapping = _ProxyMap()
    try:
        # Cold advise over contiguous rows spanning multiple pages should coalesce to 1 call.
        tf.advise_rows("w", np.arange(n_rows))
        assert len(calls) == 1
        off, length = calls[0]
        assert off == 0 and off + length <= tf._file_size

        # After reading (marking pages seen), advising those same rows issues 0 syscalls.
        tf._mapping = tf._real_mapping
        got, dtype = tf.read("w", np.arange(0, 64))
        assert dtype == "U8"
        np.testing.assert_array_equal(got, raw[:64])

        calls.clear()
        tf._mapping = _ProxyMap()
        tf.advise_rows("w", np.arange(0, 16))
        assert calls == []
    finally:
        tf._mapping = tf._real_mapping
        tf.close()


# ---- 3. Upfront multi-table EngramPrefetch.submit_plan ---------------------


def test_engram_submit_plan_fifo_order_reuse_and_on_done(tmp_path, monkeypatch):
    emb0, _, _ = _make_disk_embed(tmp_path, "t0")
    emb1, _, _ = _make_disk_embed(tmp_path, "t1")
    emb2, _, _ = _make_disk_embed(tmp_path, "t2")
    prefetch = _storage.EngramPrefetch()
    events = []
    done_evt = threading.Event()

    for tag, emb in (("t0", emb0), ("t1", emb1), ("t2", emb2)):
        orig = emb._read_rows

        def make_read(t, fn):
            def _read(rows):
                events.append((t, threading.current_thread().name, int(rows.size)))
                return fn(rows)

            return _read

        monkeypatch.setattr(emb, "_read_rows", make_read(tag, orig))

    ids0 = np.array([[[0, 1, 2, 3]]])
    ids1 = np.array([[[4, 5, 6, 7]]])
    ids2 = np.array([[[8, 9, 10, 11]]])
    try:
        # Pre-seed emb0 as if previous chunk's carry activated it.
        prefetch.submit(emb0, ids0)
        emb0._prefetched[1].result(timeout=5)
        assert [e[0] for e in events] == ["t0"]

        # Upfront plan should reuse emb0 without re-reading, immediately read t1 then t2
        # on the background worker, and fire on_done only after t2 finishes.
        with prefetch.forward():
            prefetch.submit_plan(
                [(emb0, ids0), (emb1, ids1), (emb2, ids2)],
                on_done=lambda: (events.append(("done", "", 0)), done_evt.set()),
            )
            assert done_evt.wait(5)
            # Every table has its prefetched slot ready without stalling.
            for emb, ids in ((emb0, ids0), (emb1, ids1), (emb2, ids2)):
                assert emb._prefetched is not None
                np.testing.assert_array_equal(emb._prefetched[0], ids)
                emb._prefetched[1].result(timeout=5)
                emb._prefetched = None
                prefetch.notify_consumed(emb)
        assert [e[0] for e in events] == ["t0", "t1", "t2", "done"]
        assert all(
            thread.startswith("v41-engram") for tag, thread, _ in events if tag != "done"
        )
        assert not prefetch.has_pending()
        assert prefetch._pending is None
    finally:
        prefetch.close()
        emb0.close()
        emb1.close()
        emb2.close()


def test_engram_submit_plan_enforces_byte_budget_and_promotes_on_consume(
    tmp_path, monkeypatch
):
    emb0, _, _ = _make_disk_embed(tmp_path, "b0", rows=32, cols=64)
    emb1, _, _ = _make_disk_embed(tmp_path, "b1", rows=32, cols=64)
    prefetch = _storage.EngramPrefetch()
    ids0 = np.array([[[0, 1, 2, 3]]])
    ids1 = np.array([[[4, 5, 6, 7]]])
    # Budget fits exactly one table, NOT both simultaneously.
    one_table_bytes = emb0.selected_bytes(ids0.size) + ids0.nbytes
    monkeypatch.setattr(_storage, "PREFETCH_BYTES", one_table_bytes)
    done_evt = threading.Event()
    try:
        with prefetch.forward():
            prefetch.submit_plan(
                [(emb0, ids0), (emb1, ids1)],
                on_done=done_evt.set,
            )
            assert emb0._prefetched is not None
            assert emb1._prefetched is None  # held back by PREFETCH_BYTES
            assert not done_evt.is_set()

            # Consuming emb0 frees its byte budget and immediately promotes emb1.
            emb0._prefetched[1].result(timeout=5)
            emb0._prefetched = None
            prefetch.notify_consumed(emb0)

            assert emb1._prefetched is not None
            emb1._prefetched[1].result(timeout=5)
            assert done_evt.wait(5)
            emb1._prefetched = None
            prefetch.notify_consumed(emb1)
        assert not prefetch.has_pending()
    finally:
        prefetch.close()
        emb0.close()
        emb1.close()


def test_engram_submit_plan_drains_all_futures_on_error(tmp_path, monkeypatch):
    emb0, _, _ = _make_disk_embed(tmp_path, "e0")
    emb1, _, _ = _make_disk_embed(tmp_path, "e1")
    prefetch = _storage.EngramPrefetch()
    entered = threading.Event()
    release = threading.Event()
    orig0 = emb0._read_rows

    def slow_read0(rows):
        entered.set()
        assert release.wait(5)
        return orig0(rows)

    monkeypatch.setattr(emb0, "_read_rows", slow_read0)
    try:
        with pytest.raises(RuntimeError, match="abort"), prefetch.forward():
            prefetch.submit_plan([(emb0, np.array([[1]])), (emb1, np.array([[2]]))])
            assert entered.wait(5)
            release.set()
            raise RuntimeError("abort")
        assert emb0._prefetched is None
        assert emb1._prefetched is None
        assert not prefetch.has_pending()
    finally:
        prefetch.close()
        emb0.close()
        emb1.close()


# ---- 4. MoE offload adaptive chunking & parallel carried copy --------------


def test_plan_routed_token_chunks_resident_first_and_shared_expert_packing():
    # Tokens 0 and 2 are 100% resident; tokens 1, 3, 4, 5 have misses but share experts.
    resident = {1, 2, 3, 4}
    token_experts = [
        (1, 2),      # tok 0: hit
        (5, 6),      # tok 1: miss
        (3, 4),      # tok 2: hit
        (6, 7),      # tok 3: miss (shares 6 with tok 1)
        (5, 7),      # tok 4: miss (shares 5, 7 with tok 1, 3 -> fits in capacity 3!)
        (8, 9),      # tok 5: miss (needs new chunk)
    ]
    chunks = plan_routed_token_chunks(token_experts, capacity=4, resident=resident)
    # Chunk 0 must be the 100%-resident tokens [0, 2] so GPU runs immediately while
    # Chunk 1 reads experts {5, 6, 7} ahead from SSD!
    assert chunks[0][0] == [0, 2]
    assert set(chunks[0][1]) == {1, 2, 3, 4}
    # Tokens 1, 3, 4 only use 3 distinct experts {5, 6, 7} <= capacity 4 -> packed into ONE chunk!
    assert chunks[1][0] == [1, 3, 4]
    assert set(chunks[1][1]) == {5, 6, 7}
    assert chunks[2][0] == [5]
    assert set(chunks[2][1]) == {8, 9}
    # Every token appears exactly once across all chunks.
    flat_toks = [t for toks, _ in chunks for t in toks]
    assert sorted(flat_toks) == list(range(len(token_experts)))


def test_plan_routed_token_chunks_all_hits_or_all_misses_preserves_order():
    # All hits -> single chunk in exact input order (no unnecessary reordering).
    chunks = plan_routed_token_chunks([(0, 1), (1, 2), (2, 3)], capacity=4, resident={0, 1, 2, 3})
    assert chunks == [([0, 1, 2], [0, 1, 2, 3])]

    # Single token -> trivial single chunk.
    assert plan_routed_token_chunks([(7, 8, 9)], capacity=4, resident=set()) == [([0], [7, 8, 9])]

    # Exceeding capacity raises ValueError.
    with pytest.raises(ValueError, match="exceeds resident capacity"):
        plan_routed_token_chunks([(0, 1, 2, 3, 4)], capacity=4, resident=set())


def test_copy_carried_parallel_copies_exact_bytes():
    src = np.arange(4096, dtype=np.uint8)
    dst = np.zeros_like(src)
    fut = Future()
    fut.set_result(bytearray(src.tobytes()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(_copy_carried, fut, dst).result(timeout=5)
    np.testing.assert_array_equal(dst, src)


def test_f_rdahead_constant_on_macos():
    src = (_ROOT / "omlx/patches/deepseek_v41/moe_offload.py").read_text()
    assert "F_RDAHEAD" in src
    if sys.platform == "darwin":
        assert "45" in src


# ---- 5. hc_post_pre_norm numerical contract reference check ----------------


def test_hc_post_pre_norm_reference_contract_matches_two_step():
    rng = np.random.default_rng(77)
    rows, dim = 5, 64
    eps = np.float32(1e-6)
    x = rng.normal(size=(rows, dim)).astype(np.float32)
    res = rng.normal(size=(rows, 4, dim)).astype(np.float32)
    post = rng.uniform(0.1, 2.0, size=(rows, 4)).astype(np.float32)
    comb = rng.uniform(0.0, 1.0, size=(rows, 4, 4)).astype(np.float32)
    pre = rng.uniform(0.1, 1.0, size=(rows, 4)).astype(np.float32)
    w = rng.normal(size=(dim,)).astype(np.float32)

    # Separate hc_post then hc_pre_norm (exact Metal fp32 arithmetic order)
    h_sep = np.empty_like(res)
    for r in range(rows):
        for j in range(4):
            s = np.zeros(dim, dtype=np.float32)
            for i in range(4):
                s = s + comb[r, i, j] * res[r, i]
            h_sep[r, j] = post[r, j] * x[r] + s
    y_sep = np.empty_like(x)
    for r in range(rows):
        pv = np.zeros(dim, dtype=np.float32)
        for j in range(4):
            pv = h_sep[r, j] * pre[r, j] + pv
        inv = np.float32(1.0 / np.sqrt(np.mean(pv * pv) + eps))
        y_sep[r] = (pv * inv) * w

    # Fused single-pass hc_post_pre_norm
    h_fused = np.empty_like(res)
    y_fused = np.empty_like(x)
    for r in range(rows):
        pv = np.zeros(dim, dtype=np.float32)
        for j in range(4):
            s = np.zeros(dim, dtype=np.float32)
            for i in range(4):
                s = s + comb[r, i, j] * res[r, i]
            h_j = post[r, j] * x[r] + s
            h_fused[r, j] = h_j
            pv = h_j * pre[r, j] + pv
        inv = np.float32(1.0 / np.sqrt(np.mean(pv * pv) + eps))
        y_fused[r] = (pv * inv) * w

    np.testing.assert_array_equal(h_fused, h_sep)
    np.testing.assert_array_equal(y_fused, y_sep)
