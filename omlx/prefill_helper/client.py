# SPDX-License-Identifier: Apache-2.0
"""This Mac's side of a prefill helper connection.

A receiver thread fills numpy buffers; MLX arrays are made on the caller's
thread when a chunk is taken. Taking a chunk acknowledges it, which lets the
helper compute the next group. A job with a feed has a thread that sends each
chunk's host inputs one step ahead of what the helper may compute. While any
job is open, a tiny GPU kernel ticks on a separate stream: the scheduler waits
for the helper between chunks, and an idle GPU stalls the next command buffer
for seconds.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import queue
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import wire

_KEEP_WARM_SECONDS = 0.5
# Smaller frames sit in the socket buffers; their time says little of the link.
_LINK_FRAME_BYTES = 32 << 20
# Short chunks are mostly fixed-size state.
_LINK_TOKENS = 1024
_EWMA = 0.5
_STALL_TOKENS = 8192


class HelperError(RuntimeError):
    """The helper failed or went away; the request prefills here instead."""


@dataclass
class Chunk:
    index: int
    start: int
    size: int
    seconds: float
    boundary: dict[str, mx.array]
    state: dict[str, mx.array]
    # Layers the helper ran, when it may run fewer than the job asked for.
    layers: int | None = None


class HelperJob:
    def __init__(
        self, client: HelperClient, job_id: str, chunks: list[int], group: int
    ):
        self.client, self.job_id, self.chunks = client, job_id, chunks
        self._ahead = wire.WINDOW + 2 * group - 1
        self.patience = max(1.0, group * max(chunks, default=0) / _STALL_TOKENS)
        self._frames: queue.Queue = queue.Queue()
        self._arrived = threading.Event()
        self._taken = threading.Condition()
        self.acked = -1
        self.finished = False

    def ready(self) -> bool:
        """True when the next chunk (or an error) is waiting."""
        return not self._frames.empty()

    def wait(self, timeout: float) -> bool:
        """Block until a frame is waiting or ``timeout`` seconds pass."""
        return self.ready() or self._arrived.wait(timeout)

    def take(self, timeout: float | None = None) -> Chunk:
        """The next chunk as MLX arrays. Raises HelperError on failure."""
        try:
            meta, arrays = self._frames.get(timeout=timeout)
        except queue.Empty as error:
            raise HelperError("prefill helper did not answer in time") from error
        if self._frames.empty():
            self._arrived.clear()
        if meta.get("op") != "chunk":
            self._finish()
            raise HelperError(meta.get("error") or "prefill helper stopped")
        # A chunk received in full stays usable even if the link just dropped;
        # the error frame queued behind it ends the job on the next take.
        with contextlib.suppress(HelperError):
            self.client._send(
                {"op": "ack", "job_id": self.job_id, "index": meta["index"]}
            )
        self.client.heard = time.monotonic()
        with self._taken:
            self.acked = meta["index"]
            self._taken.notify_all()
        boundary, state = {}, {}
        for name, value in arrays.items():
            target = boundary if name.startswith("b:") else state
            target[name[2:]] = wire.from_host(*value)
        if meta["index"] == len(self.chunks) - 1:
            self._finish()
        return Chunk(
            meta["index"],
            meta["start"],
            meta["size"],
            meta["seconds"],
            boundary,
            state,
            meta.get("layers"),
        )

    def cancel(self) -> None:
        if not self.finished:
            with contextlib.suppress(HelperError):
                self.client._send({"op": "cancel", "job_id": self.job_id})
            self._finish()

    def _deliver(self, meta: dict, arrays: dict) -> None:
        self._frames.put((meta, arrays))
        self._arrived.set()

    def _finish(self) -> None:
        if not self.finished:
            self.finished = True
            self.client._job_closed(self)
            with self._taken:
                self._taken.notify_all()

    def _feed(self, feed: Callable[[int], dict]) -> None:
        for index in range(len(self.chunks)):
            with self._taken:
                while not self.finished and index > self.acked + self._ahead:
                    self._taken.wait()
            if self.finished:
                return
            meta = {"op": "inputs", "job_id": self.job_id, "index": index}
            try:
                self.client._send(meta, feed(index))
            except HelperError:
                return
            except Exception as error:  # the job cannot go on without its inputs
                self._deliver({"op": "error", "error": f"host inputs: {error!r}"}, {})
                with contextlib.suppress(HelperError):
                    self.client._send({"op": "cancel", "job_id": self.job_id})
                return


class HelperClient:
    """One authenticated connection to a running helper."""

    def __init__(self, host: str, port: int, token: bytes, *, timeout: float = 10.0):
        sock = socket.create_connection((host, port), timeout=timeout)
        try:
            wire.tune(sock)
            wire.authenticate(sock, token, server=False)
            meta, _ = wire.recv(sock)
            if meta.get("op") != "hello" or meta.get("protocol") != wire.PROTOCOL:
                raise wire.ProtocolError("unexpected prefill helper greeting")
        except BaseException:
            sock.close()
            raise
        sock.settimeout(None)
        self.sock, self.info = sock, meta
        self._jobs: dict[str, HelperJob] = {}
        self._ids = itertools.count()
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._open = threading.Event()
        self.alive = True
        self.stopped_by_helper = False
        self.replaced_on_helper = False
        # A job ran out of the helper's GPU memory and its prompt ran here.
        self.out_of_memory = False
        # Measured on received chunks: the link's bytes per second, and the
        # bytes per prompt token of the boundary (key -1) and each layer's
        # state. The split treats the link as one more stage.
        self.link_bps: float | None = None
        self.token_bytes: dict[int, float] = {}
        # Last frame from the helper, or the last job sent to it.
        self.heard = time.monotonic()
        threading.Thread(target=self._receive, daemon=True).start()
        threading.Thread(target=self._keep_warm, daemon=True).start()

    def submit(
        self,
        tokens: np.ndarray,
        chunks: list[int],
        prefix: dict[str, mx.array] | None = None,
        *,
        layers: int | None = None,
        feed: Callable[[int], dict] | None = None,
        capture: dict | None = None,
        group: int = 1,
    ) -> HelperJob:
        """A helper daemon may run fewer layers than ``layers`` from some
        chunk on, to fit a long prompt; each chunk says how many it ran. Only a
        Mac with layers on its disk runs ``group`` chunks at a time."""
        if not self.alive:
            raise HelperError("prefill helper connection is closed")
        job = HelperJob(self, f"job-{next(self._ids)}", list(chunks), group)
        with self._lock:
            if not self._jobs:
                # The helper was idle; its silence until now does not count.
                self.heard = time.monotonic()
            self._jobs[job.job_id] = job
            self._open.set()
        arrays = {"tokens": (np.asarray(tokens, np.int32).reshape(1, -1), "int32")}
        for name, value in (prefix or {}).items():
            arrays[f"p:{name}"] = wire.to_host(value)
        meta = {"op": "job", "job_id": job.job_id, "chunks": job.chunks}
        if layers is not None:
            meta["layers"] = int(layers)
            meta["fewer_layers"] = True
        if feed is not None:
            meta["feed"] = True
        if capture is not None:
            meta["capture"] = capture
        if group > 1:
            meta["group"] = group
        self._send(meta, arrays)
        if feed is not None:
            threading.Thread(target=job._feed, args=(feed,), daemon=True).start()
        return job

    def close(self) -> None:
        if self.alive:
            with contextlib.suppress(HelperError):
                self._send({"op": "bye"})
        self._fail("prefill helper connection closed")
        with contextlib.suppress(OSError):
            self.sock.close()

    def _send(self, meta: dict, arrays: dict | None = None) -> None:
        try:
            with self._send_lock:
                wire.send(self.sock, meta, arrays)
        except OSError as error:
            self._fail(f"prefill helper connection lost: {error}")
            raise HelperError("prefill helper connection lost") from error

    def _receive(self) -> None:
        try:
            while True:
                meta, specs = wire.recv_header(self.sock)
                began = time.perf_counter()
                arrays = wire.recv_arrays(self.sock, specs)
                if meta.get("op") == "chunk":
                    self._measure(meta, arrays, time.perf_counter() - began)
                self.heard = time.monotonic()
                if meta.get("op") == "stopped":
                    self.stopped_by_helper = True
                    self.replaced_on_helper = bool(meta.get("replaced"))
                    self._fail("stopped on the helper Mac")
                    return
                if meta.get("op") == "error" and meta.get("out_of_memory"):
                    self.out_of_memory = True
                with self._lock:
                    job = self._jobs.get(meta.get("job_id", ""))
                if job is not None:
                    job._deliver(meta, arrays)
        except (OSError, ValueError, wire.ProtocolError) as error:
            self._fail(f"prefill helper connection lost: {error}")

    def _measure(self, meta: dict, arrays: dict, seconds: float) -> None:
        sizes: dict[int, int] = {}
        for name, (data, _) in arrays.items():
            # State arrays are named "s:{layer}.{slot}".
            layer = name[2:].split(".", 1)[0] if name.startswith("s:") else ""
            key = int(layer) if layer.isdigit() else -1
            sizes[key] = sizes.get(key, 0) + data.nbytes
        total = sum(sizes.values())
        if total >= _LINK_FRAME_BYTES and seconds > 0:
            rate = total / seconds
            self.link_bps = (
                rate
                if self.link_bps is None
                else _EWMA * rate + (1 - _EWMA) * self.link_bps
            )
        tokens = int(meta.get("size") or 0)
        if tokens >= _LINK_TOKENS:
            # A job sends only the layers it used; keep what the others cost.
            least = {
                key: min(n / tokens, self.token_bytes.get(key, math.inf))
                for key, n in sizes.items()
            }
            self.token_bytes = {**self.token_bytes, **least}

    def _fail(self, reason: str) -> None:
        self.alive = False
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job._deliver({"op": "error", "error": reason}, {})

    def _job_closed(self, job: HelperJob) -> None:
        with self._lock:
            self._jobs.pop(job.job_id, None)
            if not self._jobs:
                self._open.clear()

    def _keep_warm(self) -> None:
        stream = mx.new_stream(mx.gpu)
        while self.alive:
            if not self._open.wait(_KEEP_WARM_SECONDS):
                continue
            with mx.stream(stream):
                mx.eval(mx.zeros((1,), dtype=mx.float32) + 1)
            time.sleep(_KEEP_WARM_SECONDS)

    def job_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def stalled(self, seconds: float) -> bool:
        """True when jobs are open but the helper has sent nothing for
        ``seconds`` (a frozen helper, or a link that dropped silently). A group
        of more than 8,192 tokens, which sends nothing until it is done, gets
        as much longer."""
        with self._lock:
            patience = max((job.patience for job in self._jobs.values()), default=0)
        silent = time.monotonic() - self.heard
        return self.alive and bool(patience) and silent > seconds * patience
