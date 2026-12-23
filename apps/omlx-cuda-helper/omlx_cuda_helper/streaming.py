# SPDX-License-Identifier: Apache-2.0
"""Run stage layers whose weights do not all fit in GPU memory.

Some layers keep their weights on the GPU. The others take turns: the packed
tensors of the checkpoint move from pinned RAM or from the disk into one of two
upload buffers while earlier layers run, and the family's own loader unpacks
them there. A group of prompt chunks passes a layer before the next layer, so
each layer moves once per group.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import math
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from . import checkpoint, tensors
from .checkpoint import UPLOAD_BUFFERS
from .wire import HostArray

_PAGE = 4096
Arrays = dict[str, HostArray]
_Block = tuple[int, memoryview]


@dataclass(frozen=True)
class _Piece:
    fd: int
    page: int
    skip: int
    size: int
    in_block: int
    on_gpu: int


class _Layout:
    def __init__(
        self, found: dict[str, checkpoint.Tensor], open_file: Callable[[str], int]
    ):
        self.tensors: dict[str, tuple[checkpoint.Tensor, int]] = {}
        self.pieces: list[_Piece] = []
        self.block_size = self.gpu_size = 0
        for name, tensor in found.items():
            self.tensors[name] = tensor, self.gpu_size
            fd, done = open_file(tensor.file), 0
            while done < tensor.nbytes:
                skip = (tensor.offset + done) % _PAGE
                size = min(tensor.nbytes - done, checkpoint.READ_BYTES - skip)
                page, on_gpu = tensor.offset + done - skip, self.gpu_size + done
                self.pieces.append(
                    _Piece(fd, page, skip, size, self.block_size, on_gpu)
                )
                self.block_size += -(-(skip + size) // _PAGE) * _PAGE
                done += size
            self.gpu_size += -(-tensor.nbytes // 256) * 256


class _Driver:
    def __init__(self):
        self._cuda = ctypes.CDLL("libcuda.so.1")
        self._context = ctypes.c_void_p()
        self._call("cuDevicePrimaryCtxRetain", ctypes.byref(self._context), 0)
        self.thread = threading.local()
        self.enter_thread()

    def _call(self, name: str, *args: Any) -> None:
        status = getattr(self._cuda, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA error {status}")

    def enter_thread(self, blocks: Sequence[_Block | None] = ()) -> None:
        self._call("cuCtxSetCurrent", self._context)
        self.thread.queue = ctypes.c_void_p()
        self._call("cuStreamCreate", ctypes.byref(self.thread.queue), 0)
        self.thread.block = blocks.pop() if blocks else None

    def pinned(self, size: int) -> _Block | None:
        start = ctypes.c_void_p()
        if self._cuda.cuMemHostAlloc(ctypes.byref(start), ctypes.c_size_t(size), 0):
            return None
        block = (ctypes.c_uint8 * size).from_address(start.value)
        return start.value, memoryview(block).cast("B")

    def free(self, block: _Block) -> None:
        self._call("cuMemFreeHost", ctypes.c_void_p(block[0]))

    def copy(self, gpu: int, host: int, size: int) -> None:
        self._call(
            "cuMemcpyHtoDAsync_v2",
            ctypes.c_uint64(gpu),
            ctypes.c_void_p(host),
            ctypes.c_size_t(size),
            self.thread.queue,
        )
        self._call("cuStreamSynchronize", self.thread.queue)


def _gpu_address(array: mx.array) -> int:
    # mlx: numpy moves an array to managed memory, which kernels read slowly.
    kernel = mx.fast.cuda_kernel(
        name="omlx_gpu_address",
        input_names=["a"],
        output_names=["p"],
        source="if (threadIdx.x == 0) p[0] = reinterpret_cast<uint64_t>(a);",
    )
    (address,) = kernel(
        inputs=[array],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint64],
    )
    return address.item()


class LayerStream:
    """The upload buffers of a stage and the layers that take turns in them.

    ``in_ram`` layers stay in pinned RAM, ``on_disk`` layers are read again at
    every turn, and so are ``in_ram`` ones once no more RAM can be pinned. A
    layer's worth of it stays free for the arrays MLX sends. Every copy to the
    GPU is one small piece that ends before the next one starts: longer ones
    hold up the kernels that run meanwhile.
    """

    def __init__(
        self,
        model_dir: str | Path,
        resident: Callable[[str], bool],
        in_ram: list[int],
        on_disk: list[int],
    ):
        found: dict[int, dict[str, checkpoint.Tensor]] = {
            i: {} for i in sorted([*in_ram, *on_disk])
        }
        for name, tensor in checkpoint.tensors(model_dir).items():
            layer = checkpoint.layer_of(name)
            if layer in found and resident(name):
                found[layer][name] = tensor
        open_file = functools.cache(
            lambda file: checkpoint.open_direct(Path(model_dir) / file)
        )
        self._layouts = {i: _Layout(layer, open_file) for i, layer in found.items()}
        self.layers: dict[int, Any] = dict.fromkeys(self._layouts)
        self.loaded: set[int] = set()
        self.views: dict[str, mx.array] | None = None
        self.waited = self.unpack_seconds = 0.0

        words = max(layout.gpu_size for layout in self._layouts.values()) // 4
        self._buffers = [
            mx.zeros((words,), dtype=mx.uint32) for _ in range(UPLOAD_BUFFERS)
        ]
        mx.eval(self._buffers)
        self._addresses = [_gpu_address(buffer) for buffer in self._buffers]
        driver = self._driver = _Driver()
        count = checkpoint.READ_THREADS
        blocks = [driver.pinned(checkpoint.READ_BYTES) for _ in range(count)]
        if None in blocks:
            raise RuntimeError("no RAM can be pinned here")
        self._readers = ThreadPoolExecutor(
            count, "omlx-layer-read", driver.enter_thread, (blocks,)
        )
        self._copiers = ThreadPoolExecutor(
            UPLOAD_BUFFERS, "omlx-layer-copy", driver.enter_thread
        )
        self._staging: list[_Block] = []
        if in_ram and on_disk:
            largest = max(layout.block_size for layout in self._layouts.values())
            staging = [driver.pinned(largest) for _ in range(UPLOAD_BUFFERS)]
            self._staging = [block for block in staging if block is not None]
        self.held: dict[int, _Block] = {}
        reads, spare = [], None
        for layer in [*in_ram, *in_ram[-1:]]:
            block = driver.pinned(self._layouts[layer].block_size)
            if block is None:
                break
            if spare is not None:
                self.held[spare[0]] = spare[1]
                reads += self._read(*spare)
            spare = layer, block
        if spare is not None:
            driver.free(spare[1])
        for read in reads:
            read.result()
        self._uploads: dict[int, list[Future]] = {}
        self._at = 0
        self._start_turns([])

    def unload(self) -> None:
        """Free the weights that stay, until other layers take turns."""
        for layer in self.loaded:
            free_weights(self.layers[layer])
        self.loaded.clear()
        self._keep = False

    def _start_turns(self, turns: list[int]) -> None:
        self.unload()
        self._keep = len(turns) <= UPLOAD_BUFFERS
        self._turns, self._start = turns, self._at
        self._staged: dict[int, tuple[_Block, list[Future]]] = {}
        disk = [layer for layer in turns if layer not in self.held]
        self._free = list(self._staging) if disk else []
        positions = itertools.count(self._at)
        self._disk_turns = (n for n in positions if self._layer(n) in disk)

    def begin(self, last: int) -> None:
        """Get ready for a group on the layers below ``last``, whatever the last
        group left behind."""
        self.waited = 0.0
        turns = [i for i in self._layouts if i < last]
        if not turns:
            return
        if [_gpu_address(buffer) for buffer in self._buffers] != self._addresses:
            raise RuntimeError("reading an upload buffer on the CPU moved it")
        moves = [f for futures in self._uploads.values() for f in futures]
        moves += [f for _, futures in self._staged.values() for f in futures]
        good = (self._at - self._start) % max(1, len(self._turns)) == 0 and not any(
            move.done() and move.exception() for move in moves
        )
        if not good or turns != self._turns:
            buffered = self._turns[:UPLOAD_BUFFERS]
            if self._staging or not good or turns[:UPLOAD_BUFFERS] != buffered:
                for move in moves:
                    move.cancel()
                wait(moves)
                self._uploads.clear()
            self._start_turns(turns)
        self._fill()

    def _layer(self, position: int) -> int:
        return self._turns[(position - self._start) % len(self._turns)]

    def _fill(self) -> None:
        while self._free:
            position, block = next(self._disk_turns), self._free.pop()
            self._staged[position] = block, self._read(self._layer(position), block)
        for position in range(self._at, self._at + UPLOAD_BUFFERS):
            if position not in self._uploads:
                self._uploads[position] = self._upload(
                    self._layer(position),
                    position % UPLOAD_BUFFERS,
                    self._staged.pop(position, None),
                )

    def _read(self, layer: int, block: _Block) -> list[Future]:
        return [
            self._readers.submit(self._read_piece, piece, block[1][piece.in_block :])
            for piece in self._layouts[layer].pieces
        ]

    @staticmethod
    def _read_piece(piece: _Piece, target: memoryview) -> None:
        needed = piece.skip + piece.size
        whole_pages = target[: -(-needed // _PAGE) * _PAGE]
        checkpoint.read_direct(piece.fd, piece.page, whole_pages, needed)

    def _upload(
        self,
        layer: int,
        buffer: int,
        staged: tuple[_Block, list[Future]] | None = None,
    ) -> list[Future]:
        pieces, gpu = self._layouts[layer].pieces, self._addresses[buffer]
        block, reads = staged or (self.held.get(layer), [])
        if block is None:
            return [
                self._readers.submit(self._read_and_copy, piece, gpu)
                for piece in pieces
            ]
        copy = self._copiers.submit(self._copy, pieces, block, reads, gpu)
        return [copy, *reads]

    def _read_and_copy(self, piece: _Piece, gpu: int) -> None:
        address, target = self._driver.thread.block
        self._read_piece(piece, target)
        self._driver.copy(gpu + piece.on_gpu, address + piece.skip, piece.size)

    def _copy(
        self, pieces: list[_Piece], block: _Block, reads: list[Future], gpu: int
    ) -> None:
        for piece, read in itertools.zip_longest(pieces, reads):
            if read is not None:
                read.result()
            host = block[0] + piece.in_block + piece.skip
            self._driver.copy(gpu + piece.on_gpu, host, piece.size)
        if reads:
            self._free.append(block)

    def _build(
        self, index: int, buffer: int, load: Callable[[int], Any], own: bool
    ) -> Any:
        words, views = self._buffers[buffer], {}
        for name, (tensor, on_gpu) in self._layouts[index].tensors.items():
            first = on_gpu // 4
            flat = words[first : first - (-tensor.nbytes // 4)]
            flat = (flat + 0 if own else flat).view(tensors.DTYPES[tensor.dtype])
            views[name] = flat[: math.prod(tensor.shape)].reshape(tensor.shape)
        if own:
            mx.eval(views)
        self.views = views
        try:
            return load(index)
        finally:
            self.views = None

    def first_load(self, index: int, load: Callable[[int], Any]) -> Any:
        """Layer ``index`` as ``load`` builds it, without its weights. What else
        it keeps does not view the upload buffer."""
        for move in self._upload(index, 0):
            move.result()
        layer = self.layers[index] = self._build(index, 0, load, own=True)
        free_weights(layer)
        return layer

    def take(self, index: int, load: Callable[[int], Any]) -> None:
        """Give layer ``index`` the weights ``load`` builds from the upload
        buffer. The layer object stays, and with it the kernels it takes. With
        no more layers than buffers the weights stay too."""
        if index in self.loaded:
            return
        began = time.perf_counter()
        for move in self._uploads[self._at]:
            move.result()
        arrived = time.perf_counter()
        fresh = self._build(index, self._at % UPLOAD_BUFFERS, load, own=False)
        held = self.layers[index].parameters()
        for array, weights in zip(held, fresh.parameters(), strict=True):
            array[...] = weights
        self.unpack_seconds = time.perf_counter() - arrived
        self.waited += time.perf_counter() - began
        if self._keep:
            self.loaded.add(index)

    def next_turn(self) -> None:
        """Let the next upload have the buffer of the layer that ran last."""
        mx.synchronize()
        done = self._uploads.pop(self._at)
        if len(self._turns) <= UPLOAD_BUFFERS:
            self._uploads[self._at + UPLOAD_BUFFERS] = done
        self._at += 1
        self._fill()


def free_weights(layer: Any) -> None:
    """Free the weights of a layer; its arrays keep their shapes and types."""
    for array in layer.parameters():
        array[...] = mx.zeros((), array.dtype)


class LayerwiseStage:
    """What the stages of families whose layers may take turns share.

    A stage sets ``first`` and ``last`` and loads its layers with
    ``load_layers``. Its ``steps`` runs one chunk: it yields after each layer,
    with everything the layer made evaluated, and then yields the boundary and
    the state of the chunk.
    """

    first: int
    last: int
    layers: list[Any]

    def load_layers(self, load: Callable[[int], Any]) -> None:
        def load_one_array_at_a_time(index: int) -> Any:
            layer = load(index)
            for array in layer.parameters():
                mx.eval(array)
            return layer

        self._load = load_one_array_at_a_time
        self.layers = [self._loaded(i) for i in range(self.first, self.last)]

    def _loaded(self, index: int) -> Any:
        stream = tensors.stream
        if stream is not None and index in stream.layers:
            layer = stream.first_load(index, self._load)
        else:
            layer = self._load(index)
        mx.clear_cache()
        return layer

    def take_kernels(self, layer: Any) -> None:
        """Let a layer that was loaded again use the kernels of the others."""

    def in_turn(self, count: int) -> Iterator[Any]:
        """The first ``count`` layers, each with its weights on the GPU until
        the next one is asked for."""
        stream = tensors.stream
        if stream is not None:
            stream.begin(self.first + count)
        for index, layer in enumerate(self.layers[:count], self.first):
            if stream is None or index not in stream.layers:
                yield layer
                continue
            stream.take(index, self._load)
            try:
                yield layer
            finally:
                if index not in stream.loaded:
                    free_weights(layer)
            stream.next_turn()

    def run_group(
        self,
        job: list[Any],
        chunks: list[dict[str, Any]],
        stopped: Callable[[], bool] = lambda: False,
    ) -> list[tuple[Arrays, Arrays]] | None:
        """Run consecutive chunks, each layer on all of them before the next
        layer. Returns the boundary and the state of each chunk, or None once
        ``stopped`` is true."""
        runs = [self.steps(job, **chunk) for chunk in chunks]
        for _ in self.in_turn(len(job)):
            if stopped():
                return None
            for run in runs:
                next(run)
        return [next(run) for run in runs]

    def run(self, job: list[Any], **chunk: Any) -> tuple[Arrays, Arrays]:
        return self.run_group(job, [chunk])[0]

    def memory_bytes(self) -> int:
        return mx.get_active_memory()

    def peak_bytes(self) -> int:
        return tensors.peak_bytes()

    def drop_layer(self) -> None:
        """Free the weights of the last layer held."""
        self.layers.pop()
        self.last -= 1
        mx.clear_cache()

    def add_layer(self) -> None:
        """Load the layer after the last one held, as the stage loaded it."""
        stream = tensors.stream
        if stream is not None and self.last in stream.layers:
            layer = stream.layers[self.last]
        else:
            layer = self._loaded(self.last)
            self.take_kernels(layer)
        self.layers.append(layer)
        self.last += 1

    def trim(self, job: list[Any], layers: int) -> None:
        del job[layers:]
