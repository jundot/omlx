# SPDX-License-Identifier: Apache-2.0
"""Tests for F_RDAHEAD disable and zero-copy os.preadv in CheckpointExpertStore."""

from __future__ import annotations

import fcntl
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from omlx.patches.moe_expert_offload import (
    CheckpointExpertStore,
    _F_RDAHEAD,
    _ReadPlan,
)


def _write_safetensors_shard(path: Path, arrays: dict[str, np.ndarray]) -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    offset = 0
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.uint16): "BF16",
        np.dtype(np.uint8): "U8",
    }
    for name, arr in arrays.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


def test_read_into_byte_parity_with_read(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((8, 16), dtype=np.float32)
    _write_safetensors_shard(tmp_path / "model-00001-of-00001.safetensors", {"w": weights})

    store = CheckpointExpertStore(tmp_path)
    for expert in range(8):
        plan = store.plan_expert("w", expert)
        expected = store.read(plan)
        buf = bytearray(plan.nbytes)
        store.read_into(plan, memoryview(buf))
        assert bytes(buf) == expected

        arr = store.read_array(plan)
        assert arr.shape == plan.shape
        assert arr.dtype == plan.np_dtype
        assert arr.tobytes() == expected


def test_read_into_handles_short_preadv_and_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"0123456789abcdef"
    r_fd, w_fd = os.pipe()
    try:
        os.write(w_fd, data)
        os.close(w_fd)
        w_fd = -1

        plan = _ReadPlan(
            fd=r_fd,
            offset=0,
            nbytes=len(data),
            np_dtype=np.uint8,
            mx_view=None,
            shape=(len(data),),
        )

        calls: list[int] = []

        def partial_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            calls.append(len(buffers[0]))
            chunk = data[offset : offset + 5]
            buffers[0][: len(chunk)] = chunk
            return len(chunk)

        monkeypatch.setattr(os, "preadv", partial_preadv, raising=False)
        out = bytearray(len(data))
        CheckpointExpertStore.read_into(plan, memoryview(out))
        assert bytes(out) == data
        assert calls == [16, 11, 6, 1]

        def eof_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            return 0

        monkeypatch.setattr(os, "preadv", eof_preadv, raising=False)
        with pytest.raises(EOFError):
            CheckpointExpertStore.read_into(plan, memoryview(bytearray(len(data))))
    finally:
        os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)


def test_shard_open_disables_f_rdahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
    _write_safetensors_shard(tmp_path / "model-00001-of-00001.safetensors", {"w": arr})

    recorded: list[tuple[int, int, int]] = []
    orig_fcntl = fcntl.fcntl

    def spy_fcntl(fd: int, cmd: int, arg: int = 0) -> int:
        recorded.append((fd, cmd, arg))
        if _F_RDAHEAD is not None and cmd == _F_RDAHEAD:
            return 0
        return orig_fcntl(fd, cmd, arg)

    monkeypatch.setattr(fcntl, "fcntl", spy_fcntl)
    store = CheckpointExpertStore(tmp_path)
    assert _F_RDAHEAD == 45
    assert any(cmd == _F_RDAHEAD and arg == 0 for _, cmd, arg in recorded)
    del store
