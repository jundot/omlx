# SPDX-License-Identifier: Apache-2.0
"""Run helper layers whose weights do not all fit in the helper's memory.

Some layers keep their weights. The others read theirs from disk for every group
of chunks, into a few shared buffers that are filled while earlier layers run.
"""

from __future__ import annotations

import ctypes
import fcntl
import math
import mmap
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from ..patches.moe_expert_offload import CheckpointExpertStore
from .adapter import layer_tensors

BUFFERS = 3
HAND_BACK_ABOVE = 0.95
_MOST_KEPT = 0.03
_THREADS = 12
_PAGE = 16384
_PIECE = 8 << 20
_MIN_TENSOR_BYTES = 64 << 10
_MS_INVALIDATE = 2
_PROBE_SECONDS = 0.5
_READERS = ThreadPoolExecutor(_THREADS, thread_name_prefix="omlx-layer-io")
_LOCAL = threading.local()
_DTYPES = {
    "U32": mx.uint32,
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "U8": mx.uint8,
}


def streamed_layers(count: int, resident: int) -> list[int]:
    """Which of ``count`` layers read their weights from disk, evenly spread."""
    missing = max(0, count - resident)
    return [int((i + 0.5) * count / missing) for i in range(missing)]


def _read(fd: int, offset: int, target: np.ndarray) -> list[Future]:
    futures, at = [], 0
    while at < len(target):
        stop = ((offset + at) // _PIECE + 1) * _PIECE - offset
        piece = target[at : min(len(target), stop)]
        futures.append(_READERS.submit(_read_piece, fd, offset + at, piece))
        at += len(piece)
    return futures


def read_uncached(fd: int, offset: int, target: np.ndarray) -> None:
    """Fill the bytes ``target`` from ``fd``, which has F_NOCACHE set."""
    # macOS: F_NOCACHE keeps only the first MiB of an unaligned read out of the cache.
    pieces = _read(fd, offset, target)
    wait(pieces)
    for piece in pieces:
        piece.result()


def _read_piece(fd: int, offset: int, target: np.ndarray) -> None:
    # macOS: preadv into a Metal buffer stalls the GPU work running beside it.
    staging = getattr(_LOCAL, "staging", None)
    if staging is None:
        staging = np.frombuffer(mmap.mmap(-1, _PIECE + 2 * _PAGE), dtype=np.uint8)
        _LOCAL.staging = staging
    start = offset // _PAGE * _PAGE
    skip = offset - start
    needed, got = skip + len(target), 0
    whole = -(-needed // _PAGE) * _PAGE
    while got < needed:
        count = os.preadv(fd, [staging[got:whole]], start + got)
        if not count:
            raise OSError(f"short read of {len(target)} bytes at {offset}")
        got += count
    np.copyto(target, staging[skip:needed])


def _drop_cached(fd: int) -> None:
    libc = ctypes.CDLL(None)
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as view:
        pages = np.frombuffer(view, dtype=np.uint8)
        # macOS: F_NOCACHE reads still return pages that are already cached.
        libc.msync(pages.ctypes.data, len(pages), _MS_INVALIDATE)
        del pages


def read_rate(model_path: str | Path) -> float:
    """Bytes per second the model's disk delivers, measured on its files."""
    target = np.empty(_PIECE * _THREADS, dtype=np.uint8)
    done, began = 0, time.perf_counter()
    for path in sorted(Path(model_path).glob("*.safetensors")):
        with open(path, "rb") as file:
            _drop_cached(file.fileno())
            fcntl.fcntl(file, fcntl.F_NOCACHE, 1)
            for offset in range(0, os.path.getsize(path) - len(target), len(target)):
                for future in _read(file.fileno(), offset, target):
                    future.result()
                done += len(target)
                elapsed = time.perf_counter() - began
                if elapsed >= _PROBE_SECONDS:
                    return done / elapsed
    return done / (time.perf_counter() - began)


@dataclass(frozen=True)
class _Tensor:
    owner: Any
    field: str
    source: Any
    dtype: mx.Dtype
    word: int


def _layout(layer: Any, names: dict[str, str], store: CheckpointExpertStore):
    tensors, words = [], 0
    for path, array in tree_flatten(layer.parameters()):
        name = names.get(path)
        if name is None or array.nbytes < _MIN_TENSOR_BYTES:
            continue
        shape, tag = store.spec(name)
        if tag not in _DTYPES or (shape, _DTYPES[tag]) != (array.shape, array.dtype):
            continue
        *parents, field = path.split(".")
        owner = layer
        for parent in parents:
            owner = owner[int(parent)] if isinstance(owner, list) else owner[parent]
        source = store.plan_tensor(name)
        tensors.append(_Tensor(owner, field, source, array.dtype, words))
        words += -(-source.nbytes // 256) * 64
    return tensors, words


def _arrays(tree: Any) -> list[mx.array]:
    return [leaf for _, leaf in tree_flatten(tree) if isinstance(leaf, mx.array)]


class LayerStream:
    """The shared buffers and the layers that take turns in them."""

    def __init__(self, adapter: Any, model_path: str | Path, resident: int):
        self._resident = resident
        self._store = CheckpointExpertStore(model_path)
        self._names = layer_tensors(adapter, self._store.names())
        self._layouts: list[list[_Tensor]] = []
        self._buffers: list[tuple[mx.array, np.ndarray]] = []
        self._reads: list[list[Future]] = [[] for _ in range(BUFFERS)]
        self._ready: deque[int] = deque()
        self._held: deque[tuple[int, list[mx.array]]] = deque()

    def attach(self, layers: list) -> list:
        """Take the weights of the layers that do not stay in memory and return
        the other layers.

        Call it before anything evaluates the layers' lazily loaded weights.
        """
        self._chosen = streamed_layers(len(layers), self._resident)
        words = 0
        for index in self._chosen:
            tensors, size = _layout(layers[index], self._names[index], self._store)
            loaded = sum(a.nbytes for a in _arrays(layers[index].parameters()))
            kept = loaded - sum(t.source.nbytes for t in tensors)
            if kept > _MOST_KEPT * loaded:
                raise ValueError(
                    f"layer {index} cannot be read from disk: {kept >> 20} of its "
                    f"{loaded >> 20} MiB are not stored the way they are used"
                )
            self._layouts.append(tensors)
            words = max(words, size)
        for tensor in (t for tensors in self._layouts for t in tensors):
            fcntl.fcntl(tensor.source.fd, fcntl.F_NOCACHE, 1)
        for _ in range(BUFFERS if self._chosen else 0):
            array = mx.zeros((words,), dtype=mx.uint32)
            mx.eval(array)
            host = np.array(array, copy=False).view(np.uint8)
            self._buffers.append((array, host))
        for turn, index in enumerate(self._chosen):
            self._bind(turn)
            layer, base = layers[index], type(layers[index])
            layer.__class__ = type(
                base.__name__, (base,), {"__call__": self._streamed(turn, base)}
            )
        return [layer for i, layer in enumerate(layers) if i not in self._chosen]

    def begin(self, k: int) -> None:
        """Get ready for a job on the first ``k`` layers, whatever the last job
        left behind."""
        mx.synchronize()
        self._held.clear()
        self._turns = [turn for turn, index in enumerate(self._chosen) if index < k]
        ahead = list(self._ready)
        if ahead != list(islice(cycle(self._turns), len(ahead))) or any(
            read.done() and read.exception()
            for turn in ahead
            for read in self._reads[turn % BUFFERS]
        ):
            self._ready.clear()
        busy = self._busy()
        wait([r for i, reads in enumerate(self._reads) if i not in busy for r in reads])
        self._next, self.waited = len(self._ready), 0.0
        self._fill()

    def _busy(self) -> set[int]:
        turns = (*self._ready, *(turn for turn, _ in self._held))
        return {turn % BUFFERS for turn in turns}

    def _fill(self) -> None:
        while self._turns:
            turn = self._turns[self._next % len(self._turns)]
            if turn % BUFFERS in self._busy():
                return
            self._next += 1
            self._ready.append(turn)
            host, reads = self._buffers[turn % BUFFERS][1], []
            for t in self._layouts[turn]:
                target = host[t.word * 4 :][: t.source.nbytes]
                reads += _read(t.source.fd, t.source.offset, target)
            self._reads[turn % BUFFERS] = reads

    def _bind(self, turn: int) -> None:
        # Invariant: a layer always reads the same buffer.
        # - Functions compiled with mx.compile keep the arrays they first saw.
        array = self._buffers[turn % BUFFERS][0]
        for t in self._layouts[turn]:
            shape = t.source.shape
            part = array[t.word : t.word - (-t.source.nbytes // 4)].view(t.dtype)
            setattr(t.owner, t.field, part[: math.prod(shape)].reshape(shape))

    def _take(self, turn: int, inputs: list[mx.array]) -> list[mx.array]:
        mx.async_eval(inputs)
        same_layer = bool(self._held) and self._held[-1][0] == turn
        self._release(1)
        if not same_layer:
            if not self._ready:
                self._release(0)
            if self._ready.popleft() != turn:
                raise RuntimeError("a prefill helper ran its layers out of order")
        outputs: list[mx.array] = []
        self._held.append((turn, outputs))
        if not same_layer:
            self._wait(self._reads[turn % BUFFERS])
        return outputs

    def _release(self, keep: int) -> None:
        while len(self._held) > keep:
            mx.eval(self._held.popleft()[1])
        self._fill()

    def _wait(self, reads: list[Future]) -> None:
        if not all(read.done() for read in reads):
            mx.synchronize()
        began = time.perf_counter()
        for read in reads:
            read.result()
        self.waited += time.perf_counter() - began

    def _streamed(self, turn: int, base: type) -> Callable[..., Any]:
        def call(layer: Any, *args: Any, **kwargs: Any) -> Any:
            values = [*args, *kwargs.values()]
            outputs = self._take(turn, _arrays(values))
            out = base.__call__(layer, *args, **kwargs)
            # Invariant: a buffer is refilled only after every array made from it.
            outputs += _arrays([out, [v.state for v in values if hasattr(v, "state")]])
            mx.async_eval(outputs)
            return out

        return call
