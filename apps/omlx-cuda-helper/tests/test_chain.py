# SPDX-License-Identifier: Apache-2.0
"""Two GPU stages in a chain must answer like one stage with all the layers."""

from __future__ import annotations

import json
import queue
import shutil
import socket
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import fake_family  # noqa: E402
from fake_family.stage import FakeStage  # noqa: E402
from omlx_cuda_helper import (  # noqa: E402
    checkpoint,
    families,
    gpus,
    tensors,
    wire,
    worker,
)
from omlx_cuda_helper.control import ControlServer  # noqa: E402
from omlx_cuda_helper.files import ModelStore  # noqa: E402
from omlx_cuda_helper.state import State  # noqa: E402
from omlx_cuda_helper.streaming import LayerStream  # noqa: E402
from omlx_cuda_helper.supervisor import (  # noqa: E402
    RESERVE_BYTES,
    Supervisor,
    plan_stages,
    plan_streamed,
)
from omlx_cuda_helper.worker import (  # noqa: E402
    WINDOW,
    StageError,
    StageServer,
    Upstream,
)

TOKEN = b"t" * 64
KEY = bytes(range(32))
GIB = 1 << 30
CHUNKS = [5, 3, 4, 2, 6]
TOKENS = np.arange(3, 3 + sum(CHUNKS), dtype=np.int32)
INFO = {"protocol": 1, "warm_seconds": 0.0, "active_gib": 0.0}
FIXTURES = Path(__file__).parents[3] / "tests/fixtures/prefill_contract"


@pytest.fixture
def tmp_path():
    """A short folder: Unix socket paths are limited to about 100 bytes."""
    path = Path(tempfile.mkdtemp(prefix="och-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _serve(stage, tmp_path, name, upstream=None, limit=0):
    """A stage server on a Unix socket; returns a host connection to it."""
    path = str(tmp_path / name)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(1)
    server = StageServer(stage, TOKEN, INFO, upstream, limit)
    threading.Thread(target=server.serve, args=(listener,), daemon=True).start()
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(path)
    host = Upstream(sock, TOKEN)
    host.server = server
    return host


def _whole(layers, tmp_path):
    return _serve(FakeStage(0, layers), tmp_path, "whole")


def _chain(cut, layers, tmp_path):
    first = _serve(FakeStage(0, cut), tmp_path, "s0")
    return _serve_streaming(FakeStage(cut, layers), tmp_path, first)


def _serve_streaming(stage, tmp_path, first):
    with patch.object(tensors, "stream", SimpleNamespace(waited=0.0)):
        return _serve(stage, tmp_path, "s1", upstream=first)


def _run(
    host,
    job_id="job",
    *,
    layers=None,
    prefix=None,
    feed=False,
    capture=None,
    late=0.0,
    ran=None,
    group=1,
    chunks=CHUNKS,
):
    """The arrays of each chunk. With a ``ran`` list the job lets the stages
    drop layers, and the list gets the layers each chunk ran."""
    meta = {"op": "job", "job_id": job_id, "chunks": chunks, "group": group}
    if layers is not None:
        meta["layers"] = layers
    if ran is not None:
        meta["fewer_layers"] = True
    if feed:
        meta["feed"] = True
    if capture:
        meta["capture"] = capture
    arrays = {"tokens": (TOKENS[: sum(chunks)].reshape(1, -1), "int32")}
    arrays.update({f"p:{n}": v for n, v in (prefix or {}).items()})
    host.submit(meta, arrays)
    out = []
    for index, size in enumerate(chunks):
        if feed:
            # A host may send a chunk's inputs after the stages reached it.
            time.sleep(late)
            rows = np.full((1, size, 4), index + 1, np.float32)
            host.send(
                {"op": "inputs", "job_id": job_id, "index": index},
                {"rows": (rows, "float32")},
            )
        meta, arrays = host.take(job_id, index)
        if ran is not None:
            ran.append(meta["layers"])
        out.append({name: data for name, (data, _) in arrays.items()})
    return out


def _until(ready, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not (found := ready()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
    return found


def _same(a, b):
    assert len(a) == len(b)
    for left, right in zip(a, b):
        assert sorted(left) == sorted(right)
        for name in left:
            np.testing.assert_array_equal(left[name], right[name], err_msg=name)


@pytest.mark.parametrize(
    "options",
    [
        {"capture": {"layers": [1, 4], "from": 7}},
        # The second stage's first layer reads the prefix rows of the layer
        # before it, which only the first stage holds.
        {
            "prefix": {
                **{f"{i}.acc": (np.array([i + 0.5]), "float64") for i in range(6)},
                **{
                    f"{i}.rows": (np.full((1, 2, 1), i + 0.25, np.float32), "float32")
                    for i in range(6)
                },
            }
        },
        # A job may use fewer layers than the helper holds: the cut moves into
        # the first stage, or the second stage runs only part of its layers.
        {"layers": 2},
        {"layers": 5, "feed": True},
        {"feed": True, "late": 0.03},
        {"group": 3},
    ],
    ids=[
        "capture",
        "prefix",
        "first-stage-only",
        "partial-second",
        "late-feed",
        "group",
    ],
)
def test_two_stages_answer_like_one(tmp_path, options):
    _same(_run(_chain(3, 6, tmp_path), **options), _run(_whole(6, tmp_path), **options))


@pytest.mark.parametrize("group", [1, 2])
def test_stages_stay_a_window_ahead_of_the_host(tmp_path, group):
    host = _chain(3, 6, tmp_path)
    host.submit(
        {"op": "job", "job_id": "job", "chunks": CHUNKS, "group": group},
        {"tokens": (TOKENS.reshape(1, -1), "int32")},
    )
    frames = host._frames["job"]
    for _ in range(WINDOW * group):
        frames.get(timeout=10)
    with pytest.raises(queue.Empty):
        frames.get(timeout=0.5)
    host.send({"op": "ack", "job_id": "job", "index": group - 1})
    assert frames.get(timeout=10)[0]["index"] == WINDOW * group


class _FailsFirst(FakeStage):
    """Fails the first chunk it runs, like a GPU out of memory."""

    failed = False

    def run(self, job, **chunk):
        if not self.failed:
            self.failed = True
            raise RuntimeError("out of memory")
        return super().run(job, **chunk)


class _Caches(FakeStage):
    """Sends a view of an MLX buffer each chunk, as real stages do."""

    def run(self, job, **chunk):
        boundary, state = super().run(job, **chunk)
        return boundary, {
            **state,
            f"{self.first}.mlx": tensors.to_host(mx.zeros(1 << 20)),
        }


def test_a_job_gives_the_mlx_cache_back(tmp_path):
    _run(_serve(_Caches(0, 6), tmp_path, "s0"))
    _until(lambda: mx.get_cache_memory() == 0)


def test_a_job_that_ends_early_frees_both_stages(tmp_path, monkeypatch):
    # A stage that stays in an ended job shows here as a timeout.
    monkeypatch.setattr(worker, "_UPSTREAM_TIMEOUT_S", 10.0)
    first = _serve(FakeStage(0, 3), tmp_path, "s0")
    host = _serve(_FailsFirst(3, 6), tmp_path, "s1", upstream=first)
    # Cancelled while the first stage waits for the host's inputs and the
    # second stage for the first one's chunk.
    host.submit(
        {"op": "job", "job_id": "cancelled", "chunks": CHUNKS, "feed": True},
        {"tokens": (TOKENS.reshape(1, -1), "int32")},
    )
    host.send({"op": "cancel", "job_id": "cancelled"})
    # The second stage fails while the first one is chunks ahead of it.
    with pytest.raises(StageError, match="out of memory"):
        _run(host, "failed")
    _same(_run(host, "next"), _run(_whole(6, tmp_path)))


class _Tight(FakeStage):
    """Holds 1 GiB per layer and 64 MiB per token and layer of a running job."""

    fixed = 0
    _job = staticmethod(lambda: None)

    def new_job(self, layers):
        job = super().new_job(layers)
        job.tokens = 0
        self._job = weakref.ref(job)
        return job

    def trim(self, job, layers):
        super().trim(job, layers)
        job.cache = mx.zeros(layers * (self.fixed + (job.tokens << 26)) // 8, mx.int64)

    def memory_bytes(self):
        return super().memory_bytes() + tensors.held_bytes(self._job())

    def run(self, job, **chunk):
        job.tokens += len(chunk["tokens"])
        self.trim(job, len(job.acc))
        return super().run(job, **chunk)


class _Stream:
    waited = 0.0

    def __init__(self, layers):
        self.layers, self.loaded, self.keeps = layers, set(), True

    def unload(self):
        self.loaded, self.keeps = set(), False


class _LastLayersStream(_Tight):
    fixed = 1 << 29
    replies = 0

    def memory_bytes(self):
        stream = tensors.stream
        weights = sum(i in stream.layers for i in range(self.last))
        kept_unpacked = len(stream.loaded) << 31
        return super().memory_bytes() - (weights << 30) + kept_unpacked + self.replies

    def drop_layer(self):
        raise AssertionError("the last layers hold no weights")

    def run(self, job, **chunk):
        self.replies = len(chunk["tokens"]) << 20
        if tensors.stream.keeps:
            tensors.stream.loaded.add(3)
        return super().run(job, **chunk)


@pytest.mark.parametrize(
    ("chain", "group"),
    [(False, 1), (True, 1), (True, 3)],
    ids=["one-stage", "chain", "chain-group"],
)
def test_a_long_prompt_drops_layers_from_the_end_and_loads_them_again(
    tmp_path, chain, group
):
    if chain:
        # The first stage runs out of room; the second cannot follow it.
        tight, want = _Tight(0, 3), [6, 2, 2, 2, 1]
        first = _serve(tight, tmp_path, "s0", limit=4 << 30)
        host = _serve_streaming(FakeStage(3, 6), tmp_path, first)
    else:
        tight, want = _Tight(0, 6), [6, 5, 4, 4, 3]
        host = _serve(tight, tmp_path, "s0", limit=8 << 30)
    top, ran = tight.last, []
    got = _run(host, ran=ran, group=group)
    assert ran == want
    # The layers a chunk ran give what they give in the whole model; the host
    # runs the others.
    for k, mine, whole in zip(ran, got, _run(_whole(6, tmp_path))):
        names = [n for n in whole if not n.startswith("s:") or _layer(n) < k]
        assert sorted(mine) == sorted(names)
        for name, data in mine.items():
            if name == "b:h":
                np.testing.assert_array_equal(data[..., :1], whole[f"s:{k - 1}.rows"])
            else:
                np.testing.assert_array_equal(data, whole[name])
    _until(lambda: tight.last == top)
    if not chain:
        # A host that runs a fixed split gets the prompt back instead.
        with pytest.raises(StageError, match="no GPU memory left"):
            _run(host, "fixed")


def _layer(name):
    return int(name[2:].split(".")[0])


@pytest.mark.parametrize(
    ("gib", "chunks", "group", "want"),
    [
        (13, CHUNKS, 1, [6, 6, 6, 6, 5]),
        (11, CHUNKS, 1, [6, 4, 4, 4, 4]),
        (11.5, [2] * 8, 4, [6, 6, 6, 6, 6, 6, 6, 5]),
    ],
)
def test_a_short_prompt_does_not_cost_the_next_one_its_layers(
    tmp_path, monkeypatch, gib, chunks, group, want
):
    monkeypatch.setattr(tensors, "stream", _Stream({3, 4, 5}))
    host = _serve(_LastLayersStream(0, 6), tmp_path, "s0", limit=int(gib * GIB))
    ran = []
    _run(host, "short", layers=2, ran=ran, chunks=[1, 2])
    _run(host, "long", ran=ran, chunks=chunks, group=group)
    _run(host, "one chunk", layers=2, ran=ran, chunks=[1])
    assert ran == [2, 2, *want, 2]
    assert host.server._opening.kept == 1 << 26


def test_a_silent_peer_does_not_hold_the_data_port(monkeypatch):
    monkeypatch.setattr(worker, "_AUTH_TIMEOUT_S", 0.2)
    listener, port = worker._listen("tcp:127.0.0.1:0")
    server = StageServer(FakeStage(0, 3), TOKEN, INFO)
    threading.Thread(target=server.serve, args=(listener,), daemon=True).start()
    silent = socket.create_connection(("127.0.0.1", port))
    # The host came second and waits only 10 s for its greeting.
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    assert Upstream(sock, TOKEN).info["protocol"] == 1
    silent.close()


def test_plan_splits_layers_evenly_within_each_gpu_memory():
    gib = 1 << 30
    even = plan_stages(gib, [2 * gib] * 20, 16, [48 * gib, 48 * gib], 2)
    assert [(g, a, b) for g, a, b, _ in even] == [(0, 0, 8), (1, 8, 16)]
    # A full first GPU moves the cut; a full second GPU leaves one stage.
    tight = plan_stages(gib, [2 * gib] * 20, 16, [17 * gib, 48 * gib], 2)
    assert [(g, a, b) for g, a, b, _ in tight] == [(0, 0, 5), (1, 5, 16)]
    single = plan_stages(gib, [2 * gib] * 20, 8, [48 * gib, 7 * gib], 2)
    assert [(g, a, b) for g, a, b, _ in single] == [(0, 0, 8)]
    with pytest.raises(RuntimeError, match="do not fit"):
        plan_stages(gib, [2 * gib] * 20, 16, [10 * gib, 10 * gib], 2)
    # A busy first GPU: the stages swap places instead of giving up a GPU.
    swapped = plan_stages(gib, [2 * gib] * 20, 8, [12 * gib, 48 * gib], 2)
    assert [(g, a, b) for g, a, b, _ in swapped] == [(1, 0, 5), (0, 5, 8)]
    # Of three GPUs, the two with the most free memory hold the stages.
    three = plan_stages(gib, [2 * gib] * 20, 16, [9 * gib, 48 * gib, 48 * gib], 2)
    assert [(g, a, b) for g, a, b, _ in three] == [(1, 0, 8), (2, 8, 16)]


def test_streamed_layers_go_to_the_gpu_with_the_fast_link():
    gib = 1 << 30
    slow = {"free": 48 * gib, "link_bps": 6e9}
    fast = {"free": 48 * gib, "link_bps": 25e9}

    def plan(layers, ram, found=(slow, fast)):
        return plan_streamed(gib, [4 * gib] * 60, [4 * gib] * 60, layers, found, ram)

    placed = plan(22, 0)
    moved = placed.on_disk
    assert [(g, a, b) for g, a, b, _ in placed.stages] == [(0, 0, 10), (1, 10, 22)]
    assert placed.in_ram == [] and len(moved) == 4
    assert plan(22, 20 * gib).in_ram == moved
    mixed = plan(22, 12 * gib)
    assert len(mixed.in_ram) == 1 and sorted(mixed.in_ram + mixed.on_disk) == moved
    alone = [{"free": 21 * gib, "link_bps": 6e9}]
    assert plan(5, 0, alone).on_disk == [0, 1, 2, 3]
    assert plan(6, 0, alone).on_disk == [0, 1, 2, 3, 4]
    assert plan(61, 0, alone) is None
    alone[0]["free"] = 14 * gib
    assert plan(5, 0, alone).on_disk == [0, 1, 2, 3, 4]
    alone[0]["free"] -= 1
    assert plan(5, 0, alone) is None


def test_supervisor_starts_a_session_whose_layers_take_turns(tmp_path, monkeypatch):
    free = RESERVE_BYTES + (24 << 30)
    gpu = {"name": "GPU", "total": 48 << 30, "free": free, "link_bps": 25e9}
    monkeypatch.setattr(gpus, "gpus", lambda only=None: [{"index": 0, **gpu}])
    monkeypatch.setattr(gpus, "memory", lambda: (64 << 30, 12 << 30))
    sizes, packed = (0, [4 << 30] * 8), (0, [3 << 30] * 7 + [4 << 30])
    monkeypatch.setattr(
        fake_family, "plan", lambda *args: (sizes, packed)[args[1:] == (True,)]
    )
    monkeypatch.setattr(checkpoint, "memory_plan", lambda *_: sizes)
    monkeypatch.setattr(checkpoint, "read_rate", lambda _: 9e9)
    monkeypatch.setitem(
        families.FAMILIES, "fake", families.Family(contract=7, module="fake_family")
    )
    worker = [sys.executable, str(Path(__file__).parent / "fake_worker.py")]
    supervisor = Supervisor(None, tmp_path / "run", worker=worker)
    model = {"model_dir": str(tmp_path / "Model"), "model_type": "fake"}
    disk = supervisor.plan(**model, layers=8)[7][0]
    moved = [i for i, size in enumerate(disk["bytes"]) if size]
    assert (
        moved
        == list(range(disk["resident"] - 2, 8))
        == list(range(disk["runs_before"][1], 8))
    )
    monkeypatch.setattr(checkpoint, "read_rate", lambda _: 3e9)
    before = supervisor.plan(**model, layers=9)
    assert before[:7] == [[]] * 7 and before[8] is None
    assert "resident" not in before[7][0]

    def start(layers):
        options = {"warm_tokens": 8, "host": {}, "token": TOKEN, "bind": "127.0.0.1"}
        ready = supervisor.start(
            object(), **model, layers=layers, stream=True, **options
        )
        assert ready["hello"]["layers"] == layers
        return ready["hello"]["lanes"], supervisor._session.procs[0].args

    lanes, args = start(7)
    assert lanes == [] and args[-1] == "--packed-weights"
    lanes, args = start(8)
    assert lanes == before[7] and [lane["bps"] for lane in lanes] == [3e9, 25e9]
    on_disk = [str(i) for i, size in enumerate(lanes[0]["bytes"]) if size]
    assert args[-2:] == ["--from-disk", ",".join(on_disk)] and on_disk
    monkeypatch.setattr(gpus, "gpus", lambda only=None: [])
    assert supervisor.plan(**model, layers=9) == before
    monkeypatch.setattr(gpus, "gpus", lambda only=None: [{"index": 0, **gpu}])
    monkeypatch.setattr(gpus, "memory", lambda: (64 << 30, 28 << 30))
    monkeypatch.setattr(gpus, "wsl", lambda: True)
    lanes, args = start(8)
    in_ram, on_disk = (args[args.index(f"--from-{x}") + 1] for x in ("ram", "disk"))
    from_disk = {str(i) for i, size in enumerate(lanes[0]["bytes"]) if size}
    assert from_disk == {*in_ram.split(",")[1:], *on_disk.split(",")} > {on_disk[0]}
    supervisor.stop()
    lanes, args = start(8)
    assert "--from-ram" not in args
    supervisor.stop()


@pytest.mark.skipif(not mx.cuda.is_available(), reason="needs the CUDA driver")
@pytest.mark.parametrize(
    "family",
    [
        "qwen3_5",
        "qwen4_exp",
        "glm5_next",
        "bailing_moe_v3_vl",
        "minimax_m3_vl",
        "muse_glimmer",
    ],
)
def test_layers_that_take_turns_give_the_bytes_of_held_ones(family, monkeypatch):
    folder = FIXTURES / family
    meta = json.loads((folder / "meta.json").read_text())
    data = np.load(folder / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    skip, layers = meta["prefix_chunks"], meta["model_layers"]
    tokens = np.asarray(meta["ids"], np.int32)[sum(meta["sizes"][:skip]) :]
    sizes = meta["sizes"][skip:]

    def tagged(tag):
        return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}

    def run(stage, stopped=lambda: False):
        job = stage.new_job(meta["layers"])
        stage.load_prefix(job, tagged("p:"))
        starts = [sum(sizes[:i]) for i in range(len(sizes))]
        chunks = [
            {
                "start": start,
                "tokens": tokens[start : start + size],
                "boundary": None,
                "inputs": tagged(f"in{index}:"),
                "following": 0,
                "capture": None,
            }
            for index, (start, size) in enumerate(zip(starts, sizes))
        ]
        return stage.run_group(job, chunks, stopped)

    load_stage = families.stage_module(family).load_stage
    held = load_stage(folder / "model", 0, layers)
    held.warm(8)
    want = [_merged(chunk) for chunk in run(held)]
    read = checkpoint.read_direct
    for in_ram, on_disk in (([0, 1], []), ([], [0, 1, 2]), ([0], [1, 2])):
        resident = families.planner(family).resident
        stream = LayerStream(folder / "model", resident, in_ram, on_disk)
        monkeypatch.setattr(tensors, "stream", stream)
        stage = load_stage(folder / "model", 0, layers)
        stage.warm(8)
        _same([_merged(chunk) for chunk in run(stage)], want)
        assert run(stage, iter([False, True]).__next__) is None
        if on_disk:
            monkeypatch.setattr(checkpoint, "read_direct", _unreadable)
            with pytest.raises(OSError, match="unreadable"):
                run(stage)
            monkeypatch.setattr(checkpoint, "read_direct", read)
        _same([_merged(chunk) for chunk in run(stage)], want)


def _merged(chunk):
    return {name: data for part in chunk for name, (data, _) in part.items()}


def _unreadable(*_):
    raise OSError("unreadable")


def test_supervisor_runs_stage_processes_and_frees_them(tmp_path, monkeypatch):
    fake_gpus = [
        {"index": 0, "name": "GPU A", "total": 48 << 30, "free": 48 << 30},
        {"index": 1, "name": "GPU B", "total": 48 << 30, "free": 48 << 30},
    ]
    monkeypatch.setattr(gpus, "gpus", lambda only=None: fake_gpus)
    monkeypatch.setitem(
        families.FAMILIES, "fake", families.Family(contract=7, module="fake_family")
    )
    worker = [sys.executable, str(Path(__file__).parent / "fake_worker.py")]
    supervisor = Supervisor(None, tmp_path / "run", worker=worker)
    owner = object()
    ready = supervisor.start(
        owner,
        model_dir=str(tmp_path / "Model"),
        model_type="fake",
        layers=6,
        warm_tokens=8,
        host={"node_id": "studio", "name": "Studio"},
        token=TOKEN,
        bind="127.0.0.1",
    )
    status = supervisor.status()
    assert (status["stages"], status["state"]) == ([3, 6], "ready")
    assert ready["hello"]["layers"] == 6 and ready["hello"]["contract"] == 7
    # The endpoint adds up what both stages hold.
    assert ready["hello"]["active_gib"] == 6.0
    assert "--packed-weights" not in supervisor._session.procs[0].args

    sock = socket.create_connection(("127.0.0.1", ready["port"]), timeout=10)
    host = Upstream(sock, TOKEN)
    _same(_run(host), _run(_whole(6, tmp_path)))

    supervisor.stop(object())  # another connection cannot end the session
    assert supervisor.status() is not None
    procs = list(supervisor._session.procs)
    supervisor.stop(owner)
    assert supervisor.status() is None
    assert all(proc.poll() is not None for proc in procs)


def test_supervisor_keeps_weights_packed_to_hold_more_layers(tmp_path, monkeypatch):
    # 1 MiB shared, 1 MiB an unpacked layer, 512 KiB a packed one.
    gpu = {
        "index": 0,
        "name": "GPU",
        "total": 24 << 30,
        "free": RESERVE_BYTES + (5 << 20),
    }
    monkeypatch.setattr(gpus, "gpus", lambda only=None: [gpu])
    monkeypatch.setitem(
        families.FAMILIES, "fake", families.Family(contract=7, module="fake_family")
    )
    worker = [sys.executable, str(Path(__file__).parent / "fake_worker.py")]
    supervisor = Supervisor(None, tmp_path / "run", worker=worker)
    owner = object()
    ready = supervisor.start(
        owner,
        model_dir=str(tmp_path / "Model"),
        model_type="fake",
        layers=8,
        warm_tokens=8,
        host={"node_id": "studio", "name": "Studio"},
        token=TOKEN,
        bind="127.0.0.1",
    )
    assert ready["hello"]["layers"] == 8
    assert "--packed-weights" in supervisor._session.procs[0].args
    supervisor.stop(owner)


def test_a_loading_session_ends_with_a_stop_or_with_its_host(tmp_path, monkeypatch):
    gpu = {"name": "GPU", "total": 48 << 30, "free": 48 << 30}
    monkeypatch.setattr(
        gpus, "gpus", lambda only=None: [{"index": 0, **gpu}, {"index": 1, **gpu}]
    )
    monkeypatch.setitem(
        families.FAMILIES, "fake", families.Family(contract=7, module="fake_family")
    )
    # Stages that never get ready, like a model that loads for minutes.
    asleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    supervisor = Supervisor(None, tmp_path / "run", worker=asleep)

    def loading():
        session = supervisor._session
        return list(session.procs) if session and len(session.procs) == 2 else None

    def exited(procs):
        return all(proc.poll() is not None for proc in procs)

    # The daemon stops (SIGTERM) while a session loads.
    errors = []

    def start():
        try:
            supervisor.start(
                object(),
                model_dir=str(tmp_path / "Model"),
                model_type="fake",
                layers=6,
                warm_tokens=8,
                host={},
                token=TOKEN,
                bind="127.0.0.1",
            )
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=start)
    thread.start()
    procs = _until(loading)
    supervisor.stop()
    thread.join(timeout=10)
    assert errors == ["the session was stopped while it loaded"] and exited(procs)

    # The host that asked for a session goes away while it loads.
    state = State(tmp_path / "state")
    state.save_host("studio", {"cluster_key": KEY.hex()})
    control = ControlServer(
        state,
        ModelStore(tmp_path / "models"),
        supervisor,
        {"fake": 7},
        bind="127.0.0.1",
    )
    control.start()
    sock = socket.create_connection(("127.0.0.1", control.port), timeout=10)
    wire.send(sock, {"op": "control", "v": 1, "node_id": "studio"})
    wire.authenticate(sock, wire.control_key(KEY), server=False)
    wire.recv(sock)
    request = {"model": "Model", "model_type": "fake", "layers": 6, "contract": 7}
    wire.send(sock, {"op": "start", "session": "00", **request})
    procs = _until(loading)
    sock.close()
    _until(lambda: exited(procs))
    assert supervisor.status() is None
    control.stop()
