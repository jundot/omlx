# SPDX-License-Identifier: Apache-2.0
"""Runs the GPU stages of at most one prefill session, or one oQh search.

MLX uses one CUDA device per process, so each GPU gets its own stage worker;
the last stage is the endpoint the oMLX host connects to. An oQh search
session runs one search worker per GPU and splits each request across them.
"""

from __future__ import annotations

import importlib.metadata
import itertools
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from . import READY_PREFIX, checkpoint, families, gpus, wire

logger = logging.getLogger("omlx_cuda_helper.supervisor")

# Activations of one chunk and allocator headroom on each GPU.
RESERVE_BYTES = 6 << 30
_RAM_RESERVE_BYTES = 12 << 30
_UNPACKED_LAYER_BYTES = 3 << 29
_KEEPS_UP_BPS = 8e9
_READY_TIMEOUT_S = 900.0
_SEARCH_READY_S = 60.0
_SEARCH_FLOOR_S = 60.0
_SEARCH_MIN_RATE = 500


def plan_stages(
    shared: int,
    per_layer: list[int],
    layers: int,
    free: list[int],
    first_stage_min: int = 1,
) -> list[tuple[int, int, int, int]]:
    """Stages as (gpu position, first layer, last layer, bytes).

    Two GPUs split the layers as evenly as memory allows, since the stages
    overlap in time. The first stage also holds the tensors outside the layers.
    """
    sizes = per_layer[:layers]
    if len(sizes) < layers:
        raise RuntimeError(f"the checkpoint has only {len(sizes)} layers")

    def cost(first: int, last: int) -> int:
        return sum(sizes[first:last]) + (shared if first == 0 else 0)

    if len(free) >= 2 and layers > first_stage_min:
        cuts = sorted(range(first_stage_min, layers), key=lambda a: abs(a - layers / 2))
        a, b = sorted(sorted(range(len(free)), key=lambda i: -free[i])[:2])
        for cut in cuts:
            head, tail = cost(0, cut), cost(cut, layers)
            # Either GPU may take the first stage, whichever has the room.
            for first, second in ((a, b), (b, a)):
                if (
                    head + RESERVE_BYTES <= free[first]
                    and tail + RESERVE_BYTES <= free[second]
                ):
                    return [(first, 0, cut, head), (second, cut, layers, tail)]
    whole = cost(0, layers)
    for position in sorted(range(len(free)), key=lambda i: -free[i]):
        if whole + RESERVE_BYTES <= free[position]:
            return [(position, 0, layers, whole)]
    raise RuntimeError(f"{layers} layers do not fit in the free GPU memory")


def _fit(
    shared: int, per_layer: list[int], layers: int, free: list[int], first_min: int
) -> tuple[int, list[tuple[int, int, int, int]]] | None:
    """The most layers up to ``layers`` that fit, and their stages."""
    for count in range(layers, 0, -1):
        try:
            return count, plan_stages(shared, per_layer, count, free, first_min)
        except RuntimeError:
            continue
    return None


@dataclass
class _Placement:
    stages: list[tuple[int, int, int, int]]
    packed: bool = False
    in_ram: list[int] = field(default_factory=list)
    on_disk: list[int] = field(default_factory=list)
    streamed_last: bool = False

    @property
    def layers(self) -> int:
        return self.stages[-1][2]


def _spread(layers: Sequence[int], count: int) -> list[int]:
    return [layers[int((i + 0.5) * len(layers) / count)] for i in range(count)]


def plan_streamed(
    shared: int,
    per_layer: list[int],
    stored: list[int],
    layers: int,
    found: list[dict[str, Any]],
    ram: int,
    first_stage_min: int = 1,
    streamed_last: bool = False,
) -> _Placement | None:
    """Stages for more layers than the GPUs hold, some of which take turns in
    upload buffers: from RAM as far as it goes, the others from disk.

    ``stored`` is the size of each layer in the checkpoint. Only the GPU with
    the fastest link streams, as the last stage, since the buffers take memory
    no layer can use. The streamed layers are spread out, but the last layer
    stays if any does, so a long prompt that drops layers gets memory back from
    the first one. With ``streamed_last`` they all come after the others, so a
    short prompt can do without them. On a small GPU the unpacked layer takes
    from the reserve, and the embedding does not count: it stays in system RAM.
    None when the layers do not fit.
    """
    if layers > len(per_layer):
        return None
    order = sorted(
        range(len(found)), key=lambda i: (found[i]["link_bps"], found[i]["free"])
    )
    last = order.pop()
    stages, cut, head = [], 0, shared
    if order:
        first = max(order, key=lambda i: found[i]["free"])
        room = found[first]["free"] - RESERVE_BYTES
        while cut < layers - 1 and head + per_layer[cut] <= room:
            head += per_layer[cut]
            cut += 1
        if cut < first_stage_min:
            cut = 0
        else:
            stages.append((first, 0, cut, head))
    room, embedding = found[last]["free"] - RESERVE_BYTES, 0 if cut else shared
    rooms = room - _UNPACKED_LAYER_BYTES, room + embedding
    whole = sum(per_layer[cut:layers]) + embedding
    for room, count in itertools.product(rooms, range(1, layers - cut + 1)):
        streamed = list(range(layers - count, layers))
        if not streamed_last and count < layers - cut:
            streamed = _spread(range(cut, layers - 1), count)
        buffer = max(stored[i] for i in streamed)
        buffers = checkpoint.UPLOAD_BUFFERS * buffer
        held = whole - sum(per_layer[i] for i in streamed) + buffers
        if held <= room:
            break
    else:
        return None
    in_ram = ram // buffer
    if in_ram < count:
        in_ram = max(0, in_ram - checkpoint.UPLOAD_BUFFERS)
    on_disk = _spread(streamed, max(0, count - in_ram))
    stages.append((last, cut, layers, held))
    kept = [i for i in streamed if i not in on_disk]
    return _Placement(stages, in_ram=kept, on_disk=on_disk, streamed_last=streamed_last)


class _Placer:
    def __init__(
        self, model_dir: str, model_type: str, found: list[dict[str, Any]], ram: int
    ):
        self.model_dir, self.found, self.ram = model_dir, found, ram
        self._family = families.planner(model_type)
        self._first_min = getattr(self._family, "FIRST_STAGE_MIN", 1)
        self._sizes = self._family.plan(model_dir)

    @cached_property
    def _stored(self) -> list[int]:
        return checkpoint.memory_plan(self.model_dir, self._family.resident)[1]

    @cached_property
    def _disk_bps(self) -> float:
        return checkpoint.read_rate(self.model_dir)

    def held(self, layers: int) -> _Placement | None:
        free, first_min = [gpu["free"] for gpu in self.found], self._first_min
        fit, more = _fit(*self._sizes, layers, free, first_min), None
        short = fit is None or fit[0] < layers
        if short and getattr(self._family, "PACKS_WEIGHTS", False):
            packed = self._family.plan(self.model_dir, True)
            more = _fit(*packed, layers, free, first_min)
        if more is not None and (fit is None or more[0] > fit[0]):
            return _Placement(more[1], packed=True)
        return _Placement(fit[1]) if fit else None

    def streamed(self, layers: int) -> _Placement | None:
        sizes = *self._sizes, self._stored
        given = *sizes, layers, self.found, self.ram, self._first_min
        spread = plan_streamed(*given)
        if spread and all(p["bps"] >= _KEEPS_UP_BPS for p in self.lanes(spread)):
            return plan_streamed(*given, streamed_last=True)
        return spread

    def correct(self, placed: _Placement, in_ram: list[int]) -> None:
        not_pinned = set(placed.in_ram).difference(in_ram)
        placed.on_disk, placed.in_ram = sorted({*placed.on_disk, *not_pinned}), in_ram
        self.ram = sum(self._stored[i] for i in in_ram)

    def lanes(self, placed: _Placement) -> list[dict[str, Any]]:
        moved, lanes = placed.in_ram + placed.on_disk, []
        gpu = self.found[placed.stages[-1][0]]
        if placed.on_disk:
            lanes.append((self._disk_bps, placed.on_disk))
        if moved and not gpu.get("integrated"):
            lanes.append((gpu["link_bps"], moved))

        def weights(layers: list[int]) -> list[int]:
            sizes = enumerate(self._stored[: placed.layers])
            return [size if i in layers else 0 for i, size in sizes]

        more = {}
        if placed.streamed_last and all(bps >= _KEEPS_UP_BPS for bps, _ in lanes):
            more["resident"] = min(moved) + checkpoint.UPLOAD_BUFFERS
            more["runs_before"] = [placed.stages[-1][1], min(moved)]
        return [{"bps": bps, "bytes": weights(on), **more} for bps, on in lanes]


@dataclass
class _Session:
    owner: object
    host: dict[str, str]
    model_dir: str
    model_type: str
    placer: _Placer
    placed: _Placement
    procs: list[subprocess.Popen] = field(default_factory=list)
    state: str = "loading"


@dataclass
class _Search:
    owner: object
    host: dict[str, str]
    procs: list[subprocess.Popen] = field(default_factory=list)
    socks: list[socket.socket] = field(default_factory=list)


def _ask(
    sock: socket.socket, code: str, tiles: np.ndarray
) -> dict[str, wire.HostArray]:
    sock.settimeout(_SEARCH_FLOOR_S + len(tiles) / _SEARCH_MIN_RATE)
    wire.send(sock, {"code": code}, {"tiles": (tiles, "float32")})
    reply, arrays = wire.recv(sock)
    if reply.get("op") == "error":
        raise RuntimeError(str(reply.get("error")))
    return arrays


def _reap(procs: list[subprocess.Popen]) -> None:
    deadline = time.monotonic() + 10
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Supervisor:
    def __init__(
        self,
        gpu_indices: list[int] | None,
        run_dir: Path,
        *,
        data_port: int = 0,
        worker: list[str] | None = None,
        search_worker: list[str] | None = None,
    ):
        self.gpu_indices, self.run_dir = gpu_indices, run_dir
        self.data_port = data_port
        # The command that runs one stage; arguments are appended.
        self.worker = worker or [sys.executable, "-m", "omlx_cuda_helper.worker"]
        self.search_worker = search_worker or [
            sys.executable,
            "-m",
            "omlx_cuda_helper.trellis_search",
        ]
        self._lock = threading.Lock()
        # Sessions load one after another: a start that takes over waits for
        # a loading session, so the host of that one hears why it ends.
        self._starting = threading.Lock()
        self._session: _Session | None = None
        self._most_ram = sys.maxsize
        self._search: _Search | None = None

    def model_dir(self) -> str:
        """Real path of the running session's model folder, or ""."""
        session = self._session
        return os.path.realpath(session.model_dir) if session else ""

    def status(self) -> dict[str, Any] | None:
        search = self._search
        if search is not None:
            return {
                "host": search.host.get("name"),
                "host_node_id": search.host.get("node_id"),
                "model": "oQh search",
                "state": "searching",
            }
        session = self._session
        if session is None:
            return None
        count = len(gpus.gpus(self.gpu_indices)) or 1 + max(
            s[0] for s in session.placed.stages
        )
        held = [0] * count
        for position, _, _, size in session.placed.stages:
            if position < count:
                held[position] = size
        return {
            "host": session.host.get("name"),
            "host_node_id": session.host.get("node_id"),
            "model": Path(session.model_dir).name,
            "model_type": session.model_type,
            "layers": session.placed.layers,
            "stages": [stage[2] for stage in session.placed.stages],
            "gpu_bytes": held,
            "state": session.state,
        }

    def _new_placer(self, model_dir: str, model_type: str) -> _Placer:
        if self._session is not None:
            running = self._session.placer
            return _Placer(model_dir, model_type, running.found, running.ram)
        found = gpus.gpus(self.gpu_indices)
        if not found:
            raise RuntimeError("no NVIDIA GPU is available")
        shares_ram = any(gpu.get("integrated") for gpu in found)
        ram = 0 if shares_ram else max(0, gpus.memory()[1] - _RAM_RESERVE_BYTES)
        ram = min(ram, self._most_ram)
        return _Placer(model_dir, model_type, found, ram)

    def plan(
        self, model_dir: str, model_type: str, layers: int
    ) -> list[list[dict[str, Any]] | None]:
        """What each number of layers up to *layers* would move for a group of
        chunks, over the disk and the GPU's link, if a session started with
        ``stream``. An empty list when they all stay on the GPUs, None when
        they do not fit. ``resident`` is there when the lane keeps up with the
        GPU: nothing moves for a prompt that uses only so many layers.
        ``runs_before`` are the layers the GPU of the lane runs before the first
        that moves. The running session makes way for the new one."""
        with self._lock:
            placer = self._new_placer(model_dir, model_type)
        held = placer.held(layers)
        plans: list[list[dict[str, Any]] | None] = [[]] * (held.layers if held else 0)
        for count in range(len(plans) + 1, layers + 1):
            placed = placer.streamed(count)
            plans.append(placer.lanes(placed) if placed else None)
        return plans

    def start(
        self,
        owner: object,
        *,
        model_dir: str,
        model_type: str,
        layers: int,
        warm_tokens: int,
        host: dict[str, str],
        token: bytes,
        bind: str,
        stream: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> dict[str, Any]:
        """Load and warm the stages; returns the endpoint port and greeting.

        With ``stream`` layers that do not fit take turns on the GPU, and the
        greeting says what they move as ``lanes``. The load ends early on
        ``stop`` or when ``cancelled`` turns true.
        """
        with self._starting:
            with self._lock:
                if self._search is not None:
                    raise RuntimeError("busy: oQh search in progress")
                self._stop(replaced=True)
                placer = self._new_placer(model_dir, model_type)
                # The host sizes the layers from the file sizes; what a stage
                # really loads can be larger, so hold as many as fit.
                placed = placer.held(layers)
                if stream and (placed is None or placed.layers < layers):
                    placed = placer.streamed(layers) or placed
                if placed is None:
                    raise RuntimeError("not even one layer fits in the free GPU memory")
                if placed.layers < layers:
                    logger.warning(
                        "%s of the %s requested layers fit in GPU memory",
                        placed.layers,
                        layers,
                    )
                logger.info("%s", placed)
                found, lanes = placer.found, placer.lanes(placed)
                session = _Session(owner, host, model_dir, model_type, placer, placed)
                self._session = session
                try:
                    readers = self._launch(session, found, warm_tokens, token, bind)
                except BaseException:
                    self._stop()
                    raise
            # The lock is free while the stages load, so the load can be stopped.
            deadline = time.monotonic() + _READY_TIMEOUT_S
            hello: dict[str, Any] | None = None
            for reader in readers:
                hello = reader.wait(deadline, cancelled)
                if hello is None:
                    break
            with self._lock:
                if self._session is not session:
                    raise RuntimeError("the session was stopped while it loaded")
                if hello is None:
                    self._stop()
                    raise RuntimeError("a GPU stage did not start; see the helper log")
                session.state = "ready"
                in_ram = hello.pop("in_ram", placed.in_ram)
                if len(in_ram) < len(placed.in_ram):
                    logger.warning("RAM could be pinned only for layers %s", in_ram)
                    placer.correct(placed, in_ram)
                    lanes = placer.lanes(placed)
                    if gpus.wsl():
                        self._most_ram = placer.ram
                threading.Thread(
                    target=self._watch,
                    args=(session,),
                    name="omlx-helper-watch",
                    daemon=True,
                ).start()
                logger.info(
                    "session ready for %s: %s layers %s on %s",
                    host.get("name") or host.get("node_id"),
                    Path(model_dir).name,
                    [(first, last) for _, first, last, _ in placed.stages],
                    [found[position]["name"] for position, *_ in placed.stages],
                )
                hello["lanes"] = lanes
                return {"port": int(hello["port"]), "hello": hello}

    def _launch(
        self,
        session: _Session,
        found: list[dict[str, Any]],
        warm_tokens: int,
        token: bytes,
        bind: str,
    ) -> list[_ReadyLine]:
        """Start one worker per stage; each reader waits for its ready line."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        previous_socket, previous_token = "", b""
        placed = session.placed
        readers = []
        for number, (position, first, last, _) in enumerate(placed.stages):
            endpoint = number == len(placed.stages) - 1
            own_token = token if endpoint else secrets.token_hex(32).encode()
            socket_path = str(self.run_dir / f"stage{number}.sock")
            listen = (
                f"tcp:{bind}:{self.data_port}" if endpoint else f"unix:{socket_path}"
            )
            command = [
                *self.worker,
                "--model",
                session.model_dir,
                "--model-type",
                session.model_type,
                "--first",
                str(first),
                "--last",
                str(last),
                "--listen",
                listen,
                "--warm-tokens",
                str(warm_tokens),
                "--memory-limit",
                str(gpus.memory_limit(found[position])),
            ]
            if previous_socket:
                command += ["--upstream", f"unix:{previous_socket}"]
            gpu = found[position]
            if gpu.get("integrated") or gpus.wsl():
                # Kernels read managed memory slowly there; weights go to the
                # GPU's own memory pool.
                command.append("--weights-on-gpu")
            if placed.packed:
                command.append("--packed-weights")
            if endpoint and placed.in_ram:
                command += ["--from-ram", ",".join(map(str, placed.in_ram))]
            if endpoint and placed.on_disk:
                command += ["--from-disk", ",".join(map(str, placed.on_disk))]
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env=self._env(gpu),
                text=True,
            )
            session.procs.append(proc)
            proc.stdin.write(own_token.decode() + "\n")
            if previous_socket:
                proc.stdin.write(previous_token.decode() + "\n")
            proc.stdin.flush()
            readers.append(_ReadyLine(proc))
            previous_socket, previous_token = socket_path, own_token
        return readers

    def _env(self, gpu: dict[str, Any]) -> dict[str, str]:
        env = {
            **os.environ,
            # CUDA: the default device order (fastest first) is not nvidia-smi's PCI bus order on mixed GPUs.
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu["index"]),
            # mlx: a compiled kernel is named by its source only, so each MLX build needs its own cache.
            "MLX_PTX_CACHE_DIR": str(self._kernel_cache()),
            # mlx: TF32 products would change which sparse-attention blocks win.
            "MLX_ENABLE_TF32": "0",
        }
        if gpu.get("integrated"):
            # CUDA: prefill kernels run slower inside CUDA graphs on an integrated GPU.
            env["MLX_USE_CUDA_GRAPHS"] = "0"
        return env

    def open_search(self, owner: object, host: dict[str, str]) -> int:
        """Start one oQh search worker per GPU for *owner*; returns how many."""
        with self._lock:
            if self._session is not None:
                host = self._session.host.get("name") or "another host"
                raise RuntimeError(f"busy: prefill session of {host}")
            if self._search is not None:
                raise RuntimeError("busy: oQh search in progress")
            found = gpus.gpus(self.gpu_indices)
            if not found:
                raise RuntimeError("no NVIDIA GPU is available")
            search = self._search = _Search(owner, host)
            try:
                for gpu in found:
                    ours, theirs = socket.socketpair()
                    search.socks.append(ours)
                    stdin, env = theirs.fileno(), self._env(gpu)
                    search.procs.append(
                        subprocess.Popen(self.search_worker, stdin=stdin, env=env)
                    )
                    theirs.close()
            except OSError:
                self._stop_search(search)
                raise
        try:
            for sock in search.socks:
                sock.settimeout(_SEARCH_READY_S)
                wire.recv(sock)
        except (OSError, wire.ProtocolError) as error:
            self._close_search(search)
            raise RuntimeError(
                "an oQh search worker did not start; see the helper log"
            ) from error
        return len(found)

    def search(
        self, owner: object, code: str, tiles: np.ndarray
    ) -> dict[str, wire.HostArray]:
        """Split *tiles* evenly across the search workers; join their results."""
        search = self._search
        if search is None or search.owner is not owner:
            raise RuntimeError("no oQh search session is open on this connection")
        parts = np.array_split(tiles, len(search.socks))
        with ThreadPoolExecutor(len(parts)) as pool:
            asks = [
                pool.submit(_ask, sock, code, part)
                for sock, part in zip(search.socks, parts)
            ]
        errors = [ask.exception() for ask in asks]
        lost = next(
            (e for e in errors if isinstance(e, (OSError, wire.ProtocolError))), None
        )
        if lost is not None:
            self._close_search(search)
            reason = "timed out" if isinstance(lost, TimeoutError) else "failed"
            raise RuntimeError(
                f"an oQh search worker {reason}; the search session is closed"
            ) from lost
        replies = [ask.result() for ask in asks]
        return {
            name: (np.concatenate([reply[name][0] for reply in replies]), dtype)
            for name, (_, dtype) in replies[0].items()
        }

    def _kernel_cache(self) -> Path:
        try:
            build = importlib.metadata.version("mlx")
        except importlib.metadata.PackageNotFoundError:
            build = "unknown"
        return self.run_dir.parent / "cache" / f"mlx-ptx-{build}"

    def _watch(self, session: _Session) -> None:
        while self._session is session:
            if any(proc.poll() is not None for proc in session.procs):
                with self._lock:
                    if self._session is session:
                        logger.warning("a stage worker exited; the session ends")
                        self._stop()
                return
            time.sleep(1.0)

    def stop(self, owner: object | None = None) -> None:
        """End the session, if *owner* started it (or always with None)."""
        with self._lock:
            session = self._session
            if session is not None and (owner is None or session.owner is owner):
                self._stop()
            search = self._search
            if search is not None and (owner is None or search.owner is owner):
                self._stop_search(search)

    def _stop(self, replaced: bool = False) -> None:
        session, self._session = self._session, None
        if session is None:
            return
        procs = [proc for proc in session.procs if proc.poll() is None]
        if replaced and procs and session.state == "ready":
            # The endpoint tells its host why it goes, so the host stays off.
            procs[-1].send_signal(signal.SIGUSR1)
            procs = procs[:-1]
        for proc in procs:
            proc.terminate()
        _reap(session.procs)
        logger.info("session ended: GPU memory is free")

    def _close_search(self, search: _Search) -> None:
        with self._lock:
            if self._search is search:
                self._stop_search(search)

    def _stop_search(self, search: _Search) -> None:
        self._search = None
        for sock in search.socks:
            sock.close()
        for proc in search.procs:
            proc.terminate()
        _reap(search.procs)
        logger.info("oQh search ended: GPU memory is free")


class _ReadyLine:
    """Reads a worker's stdout until its ready line."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self._hello: dict[str, Any] | None = None
        self._done = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            if line.startswith(READY_PREFIX) and self._hello is None:
                self._hello = json.loads(line[len(READY_PREFIX) :])
                self._done.set()
        self._done.set()

    def wait(
        self, deadline: float, cancelled: Callable[[], bool]
    ) -> dict[str, Any] | None:
        """The ready line, or None: the worker ended, the deadline passed or
        ``cancelled`` turned true."""
        while not self._done.wait(0.2):
            if cancelled() or time.monotonic() > deadline:
                break
        return self._hello
