# SPDX-License-Identifier: Apache-2.0
"""The helper process: runs layers ``[0, k)`` of prompt chunks for one host.

Started over SSH by the host (``python -m omlx.prefill_helper.worker``). It
loads its layers, warms the kernels at the chunk size, prints a ready line and
then serves one authenticated connection at a time. Jobs run in arrival order.
Each job streams one frame per chunk and stays at most ``WINDOW`` frames ahead
of the host's acknowledgements, so a slow host never piles chunks in memory.
A job that takes host inputs (``feed``) also waits for each chunk's inputs.
A job may ask for groups of chunks that run together, layer by layer; the next
group then starts once the host has taken all chunks before the last group.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import psutil

from .. import __version__
from ..exceptions import is_metal_out_of_memory
from ..utils.model_loading import cast_bf16_params_to_fp16
from . import wire
from .adapter import Capture
from .adapters import adapter_for
from .lease import WorkerBusyError, legacy_guard, nonpreemptive, worker_lease
from .lending import active_lending, active_marker_path
from .streaming import HAND_BACK_ABOVE, LayerStream, read_rate

WINDOW = wire.WINDOW
_KEEP_WARM_SECONDS = 0.5
READY_PREFIX = "OMLX_PREFILL_HELPER_READY "


class _OutOfMemoryError(RuntimeError):
    """A job's caches outgrew the helper's share of GPU memory."""


@dataclass
class _Job:
    job_id: str
    tokens: np.ndarray
    chunks: list[int]
    layers: int
    prefix: dict[str, mx.array] | None = None
    feed: bool = False
    # Block drafter layers to return: {"layers": [...], "from": job row}.
    capture: dict | None = None
    group: int = 1
    inputs: dict[int, dict] = field(default_factory=dict)
    acked: int = -1
    cancelled: bool = False


@dataclass
class _Session:
    """One host connection: jobs queued by the reader, frames for the sender."""

    sock: socket.socket
    jobs: deque = field(default_factory=deque)
    by_id: dict = field(default_factory=dict)
    outbox: queue.Queue = field(default_factory=queue.Queue)
    changed: threading.Condition = field(default_factory=threading.Condition)
    closed: bool = False


class HelperServer:
    """Serves prompt chunks for layers ``[0, k)`` of one loaded model."""

    def __init__(
        self,
        lm: Any,
        adapter: Any,
        k: int,
        token: bytes,
        info: dict,
        memory_limit: int = 0,
        stream: LayerStream | None = None,
    ):
        self.lm, self.adapter, self.k, self.token = lm, adapter, k, token
        # A job whose caches outgrow this hands the prompt back to the host.
        self.memory_limit = memory_limit
        self.stream = stream
        self.info = info
        self.state = "idle"
        self._session: _Session | None = None

    def notify_stopped(self, replaced: bool = False, timeout: float = 2.0) -> None:
        """Tell the host this helper was stopped here or replaced by another
        model's, so it stays off."""
        session = self._session
        if session is None or session.closed:
            return
        sent = threading.Event()
        with contextlib.suppress(queue.Empty):
            while True:
                session.outbox.get_nowait()
        session.outbox.put(({"op": "stopped", "replaced": replaced}, None))
        session.outbox.put(("flush", sent))
        sent.wait(timeout)

    def serve(self, listener: socket.socket, *, once: bool = False) -> None:
        while True:
            try:
                sock, _ = listener.accept()
            except OSError:
                return
            try:
                wire.tune(sock)
                wire.authenticate(sock, self.token, server=True)
            except (OSError, wire.ProtocolError):
                sock.close()
                continue
            self._serve_session(_Session(sock))
            if once:
                return

    def _serve_session(self, session: _Session) -> None:
        self._session = session
        stop_warm = _keep_gpu_warm()
        reader = threading.Thread(target=self._read, args=(session,), daemon=True)
        sender = threading.Thread(target=self._send, args=(session,), daemon=True)
        reader.start()
        sender.start()
        session.outbox.put(({"op": "hello", **self.info}, None))
        try:
            while True:
                job = self._next_job(session)
                if job is None:
                    break
                self._run_job(session, job)
        finally:
            stop_warm()
            session.outbox.put(None)
            sender.join(timeout=30)
            session.sock.close()
            self.state = "idle"

    def _read(self, session: _Session) -> None:
        try:
            while True:
                meta, arrays = wire.recv(session.sock)
                op = meta.get("op")
                with session.changed:
                    if op == "job":
                        prefix = {
                            name[2:]: wire.from_host(*value)
                            for name, value in arrays.items()
                            if name.startswith("p:")
                        }
                        job = _Job(
                            meta["job_id"],
                            arrays["tokens"][0].reshape(-1),
                            [int(n) for n in meta["chunks"]],
                            min(int(meta.get("layers", self.k)), self.k),
                            prefix or None,
                            bool(meta.get("feed")),
                            meta.get("capture"),
                            int(meta.get("group", 1)),
                        )
                        session.jobs.append(job)
                        session.by_id[job.job_id] = job
                    elif op == "inputs":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.inputs[int(meta["index"])] = arrays
                    elif op == "ack":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.acked = max(job.acked, int(meta["index"]))
                    elif op == "cancel":
                        job = session.by_id.get(meta["job_id"])
                        if job is not None:
                            job.cancelled = True
                    elif op == "bye":
                        break
                    session.changed.notify_all()
        except (OSError, ValueError, wire.ProtocolError):
            pass
        finally:
            with session.changed:
                session.closed = True
                session.changed.notify_all()

    def _send(self, session: _Session) -> None:
        while True:
            item = session.outbox.get()
            if item is None:
                return
            if item[0] == "flush":
                item[1].set()
                continue
            try:
                wire.send(session.sock, *item)
            except OSError:
                with session.changed:
                    session.closed = True
                    session.changed.notify_all()
                return

    def _next_job(self, session: _Session) -> _Job | None:
        with session.changed:
            while not session.jobs and not session.closed:
                session.changed.wait()
            if not session.jobs:
                return None
            return session.jobs.popleft()

    def _run_job(self, session: _Session, job: _Job) -> None:
        self.state = "working"
        cache = None
        try:
            if self.stream is not None:
                self.stream.begin(job.layers)
            with self.adapter.use_first(self.lm, job.layers):
                cache = self.lm.make_cache()
                self._run_chunks(session, job, cache)
        except Exception as error:  # reported to the host, which prefills locally
            meta = {"op": "error", "job_id": job.job_id, "error": repr(error)}
            if isinstance(error, _OutOfMemoryError) or is_metal_out_of_memory(error):
                meta["out_of_memory"] = True
            session.outbox.put((meta, None))
        finally:
            session.by_id.pop(job.job_id, None)
            del cache
            mx.clear_cache()
            self.state = "idle"

    def _run_chunks(self, session: _Session, job: _Job, cache: list) -> None:
        if job.prefix:
            self.adapter.load_prefix(cache, job.prefix)
        for first in range(0, len(job.chunks), job.group):
            group = range(first, min(first + job.group, len(job.chunks)))
            with session.changed:
                while (
                    first - job.acked >= WINDOW + job.group
                    or (job.feed and any(i not in job.inputs for i in group))
                ) and not (job.cancelled or session.closed):
                    session.changed.wait()
                if job.cancelled or session.closed:
                    return
            self._compute(session, job, cache, group)
        session.outbox.put(({"op": "done", "job_id": job.job_id}, None))

    def _compute(self, session: _Session, job: _Job, cache: list, group: range) -> None:
        sizes = [job.chunks[i] for i in group]
        starts = [sum(job.chunks[:i]) for i in group]
        chunks = []
        for index, start, size in zip(group, starts, sizes):
            tokens = mx.array(job.tokens[start : start + size])[None]
            following = job.chunks[index + 1] if index + 1 < len(job.chunks) else 0
            inputs = job.inputs.pop(index, {})
            capture = None
            if job.capture and start + size > job.capture["from"]:
                capture = Capture(
                    job.capture["layers"], max(0, job.capture["from"] - start)
                )
            chunks.append((tokens, following, inputs, capture))

        def stopped() -> bool:
            return job.cancelled or session.closed

        began = time.perf_counter()
        results = self.adapter.run_group(self.lm, cache, chunks, stopped)
        elapsed = time.perf_counter() - began
        if stopped():
            return
        if self.stream is not None:
            elapsed -= self.stream.waited
            self.stream.waited = 0.0
        if self.memory_limit and mx.get_active_memory() > self.memory_limit:
            raise _OutOfMemoryError(
                "the helper Mac has no GPU memory left for this prompt"
            )
        for index, start, size, (*_, capture), (boundary, state) in zip(
            group, starts, sizes, chunks, results
        ):
            if capture is not None:
                boundary.update({f"cap.{i}": v for i, v in capture.out.items()})
            arrays = {f"b:{n}": wire.to_host(v) for n, v in boundary.items()}
            arrays.update({f"s:{n}": wire.to_host(v) for n, v in state.items()})
            session.outbox.put(
                (
                    {
                        "op": "chunk",
                        "job_id": job.job_id,
                        "index": index,
                        "start": start,
                        "size": size,
                        "seconds": elapsed * size / sum(sizes),
                    },
                    arrays,
                )
            )


def _keep_gpu_warm():
    """Tick a tiny kernel on a separate stream so the GPU never parks between
    chunks (an idle GPU stalls the next command buffer for seconds)."""
    stop = threading.Event()

    def tick() -> None:
        stream = mx.new_stream(mx.gpu)
        while not stop.wait(_KEEP_WARM_SECONDS):
            with mx.stream(stream):
                mx.eval(mx.zeros((1,), dtype=mx.float32) + 1)

    threading.Thread(target=tick, name="omlx-prefill-helper-warm", daemon=True).start()
    return stop.set


def _write_marker(info: dict) -> Path:
    path = active_marker_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({**info, "pid": os.getpid(), "since": time.time()}))
    tmp.replace(path)
    return path


def _clear_marker(path: Path) -> None:
    try:
        data = json.loads(path.read_text())
        if data.get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def _replace_running_helper(timeout: float = 30.0) -> None:
    """One helper per Mac: stop the one running here and wait until its
    memory is free."""
    previous = active_lending()
    if previous is None:
        return
    pid = int(previous["pid"])
    os.kill(pid, signal.SIGUSR1)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omlx.prefill_helper.worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--warm-tokens", type=int, default=8192)
    parser.add_argument("--host-name", default="")
    parser.add_argument("--a8-min-tokens", type=int)
    parser.add_argument("--activation-fp16", action="store_true")
    parser.add_argument("--resident", type=int)
    args = parser.parse_args(argv)
    # The session token arrives on stdin so it never shows up in ps.
    token = sys.stdin.readline().strip().encode()
    if not token:
        print("prefill helper: no session token on stdin", file=sys.stderr)
        return 2

    adapter = adapter_for(args.model_type)
    if adapter is None:
        print(
            f"prefill helper: unsupported model type {args.model_type}", file=sys.stderr
        )
        return 2
    try:
        if not nonpreemptive():
            with legacy_guard():
                _replace_running_helper()
                return _run(args, adapter, token)
        with worker_lease():
            # Older workers publish a marker but do not take the lease.
            if active_lending() is not None:
                raise WorkerBusyError("prefill helper: busy")
            return _run(args, adapter, token)
    except WorkerBusyError as exc:
        print(exc, file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, adapter: Any, token: bytes) -> int:
    info = mx.device_info()
    mx.set_cache_limit(int(info["memory_size"]))
    mx.set_wired_limit(int(info["max_recommended_working_set_size"]))
    stream, options = None, {}
    if args.resident is not None:
        stream = options["stream"] = LayerStream(adapter, args.model, args.resident)
    lm = adapter.load_first(args.model, args.layers, args.a8_min_tokens, **options)
    if args.activation_fp16:
        cast_bf16_params_to_fp16(lm)

    as_is = args.a8_min_tokens is None and not args.activation_fp16
    read_bps = read_rate(args.model) if adapter.streams_layers and as_is else None
    if stream is not None:
        stream.begin(args.layers)
    began = time.perf_counter()
    warm = np.arange(args.warm_tokens, dtype=np.int32) % 1000 + 3
    adapter.run_first(lm, lm.make_cache(), mx.array(warm)[None], 0)
    warm_seconds = time.perf_counter() - began
    if stream is not None:
        warm_seconds -= stream.waited
    mx.clear_cache()

    # getaddrinfo keeps the interface scope of a link-local address.
    family, _, _, _, address = socket.getaddrinfo(
        args.bind, args.port, type=socket.SOCK_STREAM
    )[0]
    listener = socket.socket(family)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(address)
    listener.listen(1)
    port = listener.getsockname()[1]
    hello = {
        "protocol": wire.PROTOCOL,
        "version": __version__,
        "model_type": args.model_type,
        "layers": args.layers,
        "warm_tokens": args.warm_tokens,
        "warm_seconds": warm_seconds,
        "read_bps": read_bps,
        "active_gib": mx.get_active_memory() / 2**30,
        "device": info.get("device_name", ""),
        "start_seconds": time.time() - psutil.Process().create_time(),
    }
    marker = _write_marker(
        {
            "host": args.host_name,
            "model": args.model,
            "layers": args.layers,
            "port": port,
            "active_gib": hello["active_gib"],
        }
    )

    server = HelperServer(
        lm,
        adapter,
        args.layers,
        token,
        hello,
        memory_limit=int(info["max_recommended_working_set_size"] * HAND_BACK_ABOVE),
        stream=stream,
    )

    def stop(*_: Any) -> None:
        _clear_marker(marker)
        os._exit(0)

    def stopped_here(*_: Any) -> None:
        # SIGTERM comes from this Mac's oMLX (the user pressed Stop).
        server.notify_stopped()
        stop()

    def replaced(*_: Any) -> None:
        # SIGUSR1 comes from a helper starting here for another model.
        server.notify_stopped(replaced=True)
        stop()

    signal.signal(signal.SIGTERM, stopped_here)
    signal.signal(signal.SIGUSR1, replaced)
    signal.signal(signal.SIGHUP, stop)

    def watch_stdin() -> None:
        # The host's SSH session holds stdin open; when it ends, so does this.
        for _ in sys.stdin:
            pass
        stop()

    threading.Thread(target=watch_stdin, daemon=True).start()
    print(READY_PREFIX + json.dumps({**hello, "port": port}), flush=True)
    try:
        server.serve(listener)
    finally:
        _clear_marker(marker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
