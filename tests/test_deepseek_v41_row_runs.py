# SPDX-License-Identifier: Apache-2.0
"""Byte-level equivalence and fallback coverage for Engram row-run reads."""

import errno
import os

import numpy as np
import pytest

from omlx.patches.deepseek_v41 import _row_runs_native, storage

NATIVE_AVAILABLE = _row_runs_native._load() is not None


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(7132)
    row_bytes = 519
    data = rng.integers(0, 256, size=(2048, row_bytes), dtype=np.uint8)
    prefix = b"HEADER-PADDING" * 7
    path = tmp_path / "table.bin"
    path.write_bytes(prefix + data.tobytes())
    fd = os.open(path, os.O_RDONLY)
    try:
        yield fd, len(prefix), data
    finally:
        os.close(fd)


def row_cases():
    rng = np.random.default_rng(28)
    return [
        ("empty", np.array([], dtype=np.int64)),
        ("single", np.array([0], dtype=np.int64)),
        ("table_end", np.array([2047], dtype=np.int64)),
        ("adjacent", np.arange(0, 512, dtype=np.int64)),
        ("small_gaps", np.arange(0, 2048, 7, dtype=np.int64)),
        ("large_gaps", np.arange(0, 2048, 200, dtype=np.int64)),
        ("random", rng.integers(0, 2048, 1000, dtype=np.int64)),
        ("duplicates", np.tile([0, 1, 2047, 1024, 1024], 200)),
        ("order", np.array([5, 5, 0, 2047, 5, 0, 1023], dtype=np.int64)),
        ("descending", np.arange(2047, -1, -1, dtype=np.int64)),
        ("whole_table", np.arange(2048, dtype=np.int64)),
    ]


@pytest.mark.parametrize(
    "name,rows", row_cases(), ids=[name for name, _ in row_cases()]
)
@pytest.mark.parametrize("workers", [1, 2, 48])
def test_native_matches_reference_and_python(table, monkeypatch, name, rows, workers):
    fd, base, data = table
    monkeypatch.setattr(storage, "PAGE_IO_WORKERS", workers)
    expected = data[rows].tobytes()
    monkeypatch.setattr(storage, "_USE_NATIVE_READS", False)
    python = storage._read_row_runs(fd, rows, base, data.shape[1])
    assert python.tobytes() == expected
    if not NATIVE_AVAILABLE:
        pytest.skip("no C compiler available")
    monkeypatch.setattr(storage, "_USE_NATIVE_READS", True)
    native = storage._read_row_runs(fd, rows, base, data.shape[1])
    assert native.tobytes() == expected


@pytest.mark.parametrize("row_bytes", [1, 3, 64, 4096, 8192])
def test_native_row_sizes_with_gaps_and_duplicates(tmp_path, monkeypatch, row_bytes):
    path = tmp_path / "sizes.bin"
    rng = np.random.default_rng(row_bytes)
    data = rng.integers(0, 256, size=(600, row_bytes), dtype=np.uint8)
    base = 128
    path.write_bytes(b"\x00" * base + data.tobytes())
    fd = os.open(path, os.O_RDONLY)
    rows = np.concatenate(
        [np.arange(0, 600, 13), np.array([599, 0, 599, 12]), rng.integers(0, 600, 300)]
    )
    try:
        monkeypatch.setattr(storage, "_USE_NATIVE_READS", False)
        python = storage._read_row_runs(fd, rows, base, row_bytes)
        assert python.tobytes() == data[rows].tobytes()
        if not NATIVE_AVAILABLE:
            pytest.skip("no C compiler available")
        monkeypatch.setattr(storage, "_USE_NATIVE_READS", True)
        native = storage._read_row_runs(fd, rows, base, row_bytes)
        assert native.tobytes() == python.tobytes()
    finally:
        os.close(fd)


@pytest.mark.skipif(not NATIVE_AVAILABLE, reason="needs C compiler")
def test_native_truncation_and_invalid_fd_match_python(tmp_path, monkeypatch):
    path = tmp_path / "short.bin"
    row_bytes = 64
    data = np.arange(20 * row_bytes, dtype=np.uint8).reshape(20, row_bytes)
    path.write_bytes(data.tobytes())
    fd = os.open(path, os.O_RDONLY)
    try:
        for use_native in (False, True):
            monkeypatch.setattr(storage, "_USE_NATIVE_READS", use_native)
            with pytest.raises(ValueError, match="Truncated Engram rows"):
                storage._read_row_runs(fd, np.array([0, 19, 100]), 0, row_bytes)
    finally:
        os.close(fd)
    for use_native in (False, True):
        monkeypatch.setattr(storage, "_USE_NATIVE_READS", use_native)
        with pytest.raises(OSError) as exc:
            storage._read_row_runs(fd, np.array([0]), 0, row_bytes)
        assert exc.value.errno == errno.EBADF


def test_compiler_unavailable_falls_back_to_python(table, monkeypatch):
    fd, base, data = table
    monkeypatch.setattr(_row_runs_native, "_TRIED", False)
    monkeypatch.setattr(_row_runs_native, "_LIB", None)
    monkeypatch.setattr(_row_runs_native.shutil, "which", lambda *args: None)
    monkeypatch.setattr(storage, "_USE_NATIVE_READS", True)
    assert _row_runs_native._load() is None
    rows = np.array([2047, 0, 12, 12, 513], dtype=np.int64)
    result = storage._read_row_runs(fd, rows, base, data.shape[1])
    assert result.tobytes() == data[rows].tobytes()
