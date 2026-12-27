# SPDX-License-Identifier: Apache-2.0
"""Keeps one loaded model's prefill helper running, attached and reported.

One worker thread walks the steps (find the Mac, check its oMLX and memory,
find or copy the files, start the helper, attach it) and then watches the
connection. A lost helper is detached at once and retried with backoff;
problems a retry cannot fix (version, memory, disk, pairing) wait for the
user. Model files are copied at once when 50 GB stay free, else after the
user agrees. While this Mac loads the model, the helper is copied to and
started on the other Mac, and the loaded model takes it over; nothing is
copied or started twice. The measured speeds of each model and helper Mac are kept on disk, so
a restarted helper splits its first prompt by them instead of guessing.
On Auto, a helper that runs out of GPU memory at start tries one layer fewer.
A helper Mac also gets the files of the layers that do not fit there. Between
prompts Auto restarts it with some layers read from its disk, or without, once
that would have saved more time since its last start than a start takes. A
helper daemon with all files starts with every layer it can feed in time.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cluster.identity import get_node_identity
from ..cluster.pairing import get_pairing_manager
from ..cluster.registry import default_devices_path
from ..exceptions import is_metal_out_of_memory
from ..oqh import format as oqh_format
from . import agent
from . import launcher as default_launcher
from .adapter import StageAdapter, in_mlx_format
from .client import HelperClient
from .launcher import UnreachableError
from .lending import forget_host
from .session import (
    GROUP_TOKENS,
    LONG_PROMPT_TOKENS,
    PrefillHelperSession,
    sent_bytes,
)
from .streaming import BUFFERS, HAND_BACK_ABOVE, streamed_layers

logger = logging.getLogger(__name__)

# Activations of one chunk and allocator headroom on a helper that does not
# say what it keeps.
_RESERVE_BYTES = 8 << 30
# The OS and other apps on a helper with unified memory; the GPU budget alone
# let the helper swap (105 GiB of layers on a 128 GB Mac or DGX Spark).
_OS_BYTES = 16 << 30
# Disk a model copy leaves free on the helper Mac without asking.
_DISK_SPARE_BYTES = 50 << 30
_RETRY_DELAYS_S = (15.0, 30.0, 60.0, 120.0, 300.0)
# A prompt that could use a helper in backoff retries it at most this often.
_RETRY_ON_USE_S = 15.0
_WATCH_S = 2.0
# Long prompts that run here while the helper is not ready log each of its
# states at most this often.
_NOTE_LOCAL_S = 60.0
# A helper with open jobs that sends nothing for this long is gone.
_STALL_S = 60.0
_SPEEDS_LOCK = threading.Lock()


def default_speeds_path() -> Path:
    return default_devices_path().with_name("prefill_helper_speeds.json")


def _load_speeds(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _token_bytes(speeds: dict[str, Any]) -> dict[int, float]:
    return {int(layer): n for layer, n in speeds.get("bytes", {}).items()}


class _PermanentError(Exception):
    """A problem only the user can fix; no automatic retry."""


class _CancelledError(Exception):
    """The helper choice changed while its files were being prepared."""


def transport_for(node_id: str) -> Any:
    """What drives a paired device: SSH for a Mac, the control channel for a
    helper daemon. Both modules offer the same functions."""
    try:
        key = get_pairing_manager().control_key(node_id)
    except RuntimeError:
        # No pairing manager, so no helper daemon was ever paired here.
        key = None
    return agent if key is not None else default_launcher


def helper_budget(info: dict) -> list[int]:
    """Bytes the helper may hold on each of its GPUs, from its ``remote_info``."""
    if "budgets" in info:
        # A helper daemon reports the free memory of each GPU itself. An
        # integrated GPU (DGX Spark) holds its layers in the RAM the OS needs.
        budgets = [int(b) for b in info["budgets"]]
        if info.get("integrated"):
            budgets = [min(b, int(info["memory"]) - _OS_BYTES) for b in budgets]
        return budgets
    budget = int(info["budget"])
    if info.get("memory"):
        budget = min(budget, int(info["memory"]) - _OS_BYTES)
    if info.get("available"):
        # Models the helper Mac's own server holds stay where they are; a
        # helper running there for another model makes way for this one.
        lending = info.get("lending") or {}
        freed = int(float(lending.get("active_gib") or 0) * 2**30)
        budget = min(budget, int(info["available"]) + freed)
    return [budget]


def helper_reserve(info: dict) -> int:
    """Bytes the helper keeps free on each GPU besides its layers; a helper
    daemon reports the reserve it plans its stages with."""
    reserve = info.get("reserve")
    return _RESERVE_BYTES if reserve is None else int(reserve)


def no_gpu(info: dict, name: str) -> str:
    """Why a helper daemon that answers has no GPU left."""
    error = info.get("gpu_error")
    return f"{name} lost its GPU, restart its helper" + (f": {error}" if error else "")


def copy_plan(size: int, free: int, copies: list[dict]) -> dict:
    """How to fit *size* bytes of model files on the helper Mac.

    ``copy`` leaves the spare free and runs at once. ``make_room`` first removes
    the least recently used other copies, ``low_space`` fills the disk past the
    spare; both wait for the user. ``no_space`` cannot fit without removing
    more than the other copies.
    """
    if free - size >= _DISK_SPARE_BYTES:
        return {"kind": "copy", "delete": [], "left": free - size}
    freed, delete = 0, []
    for copy in sorted(copies, key=lambda item: item["used"]):
        delete.append(copy)
        freed += copy["bytes"]
        if free + freed - size >= _DISK_SPARE_BYTES:
            return {"kind": "make_room", "delete": delete, "left": free + freed - size}
    kind = "low_space" if free >= size else "no_space"
    return {"kind": kind, "delete": [], "left": free - size}


def fit_layers(
    shared: int,
    per_layer: list[int],
    budgets: list[int],
    limit: int,
    reserve: int = _RESERVE_BYTES,
) -> int:
    """How many leading layers fit in a helper's memory, one GPU after another.

    The GPU with the most room comes first and also holds the tensors outside
    the layers; the helper places its stages the same way, on at most two GPUs.
    """
    held, layers = 0, per_layer[:limit]
    for index, budget in enumerate(sorted(budgets, reverse=True)[:2]):
        start, used = held, reserve + (shared if index == 0 else 0)
        while held < len(layers) and used + layers[held] <= budget:
            used, held = used + layers[held], held + 1
        if held == start:
            # The layers stay in order, so a GPU that holds none ends the chain.
            break
    return held


def _with_time_left(status: dict[str, Any]) -> dict[str, Any]:
    finish_at = status.pop("finish_at", None)
    if finish_at is not None:
        status["seconds_left"] = max(0, round(finish_at - time.time()))
    return status


def streamed_bytes(
    plan: tuple[int, list[int]], info: dict, count: int, token_bytes: dict[int, float]
) -> list[int] | None:
    """Bytes each of ``count`` layers reads from the helper's disk per group of
    chunks; ``plan`` is the adapter's ``memory_plan``. ``info["most_layers"]``
    is how many whole layers loaded when that was fewer than the files' sizes say.
    A helper daemon picks the layers that read itself, so all of them count.

    All 0 when they fit in its memory. Else as many stay there as leave room for
    the shared buffers and, by the measured ``token_bytes``, for the cache of a
    long prompt and one group's output. None when that does not fit.
    """
    shared, per_layer = plan
    layers, reserve = per_layer[:count], helper_reserve(info)
    if "budgets" in info:
        return layers
    (budget,) = helper_budget(info)
    budget = min(budget, reserve + shared + sum(per_layer[: info.get("most_layers")]))
    if fit_layers(shared, layers, [budget], count, reserve) == count:
        return [0] * count
    group = GROUP_TOKENS * sent_bytes(token_bytes, count)
    cache = LONG_PROMPT_TOKENS * sent_bytes({**token_bytes, -1: 0.0}, count)
    hand_back = HAND_BACK_ABOVE * info["budget"]
    room = min(budget - reserve, hand_back - group - cache) - shared
    for resident in range(count - 1, -1, -1):
        chosen = streamed_layers(count, resident)
        sizes = [size if i in chosen else 0 for i, size in enumerate(layers)]
        if sum(layers) - sum(sizes) + BUFFERS * max(sizes) <= room:
            return sizes
    return None


def can_stream(adapter: StageAdapter, model_path: str, info: dict, as_is: bool) -> bool:
    """Whether helper layers may read their weights from disk: a helper daemon
    that can, or a helper Mac and a model that computes with the arrays as its
    files hold them.

    ``as_is`` is false with A8 or Float16 activations, which a helper daemon
    does not have. Checkpoints in another format than MLX's and oQh's are
    converted while they load.
    """
    if "budgets" in info:
        able = not set(info.get("streams") or ()).isdisjoint(adapter.model_types)
    else:
        oqh = oqh_format.checkpoint_version(model_path)
        able = as_is and adapter.streams_layers and oqh is None
    return able and in_mlx_format(model_path)


def _too_many(layers: int, name: str, most: int) -> str:
    return f"{layers} layers do not fit in {name}'s GPU memory; at most {most} do."


def held_layers(
    adapter: StageAdapter,
    model_path: str,
    info: dict,
    name: str,
    fixed: int | None = None,
) -> int:
    """Layers the helper holds: as many as fit, or the fixed number."""
    shared, per_layer = adapter.memory_plan(model_path)
    limit = adapter.split_limit(len(per_layer))
    budgets = helper_budget(info)
    if not budgets:
        # A helper daemon starts only with a GPU, so a lost one may come back.
        raise UnreachableError(no_gpu(info, name))
    fitting = per_layer[: info.get("most_layers")]
    held = fit_layers(shared, fitting, budgets, limit, helper_reserve(info))
    if fixed is not None:
        if fixed > limit:
            raise _PermanentError(
                f"At most {limit} layers of this model can run on a helper."
            )
        if fixed > held:
            raise _PermanentError(_too_many(fixed, name, held))
        held = fixed
    return held


def _most_fed(plans: dict[int, list[dict[str, Any]]]) -> int:
    fed = [n for n, lanes in plans.items() if all("resident" in lane for lane in lanes)]
    return max(fed, default=0)


def _place(
    launcher: Any,
    target: Any,
    info: dict,
    adapter: StageAdapter,
    model_path: str,
    fixed: int | None,
    saved: dict[str, Any],
    as_is: bool,
) -> list[list[int]]:
    plan = adapter.memory_plan(model_path)
    limit = adapter.split_limit(len(plan[1]))
    wanted, streamed = fixed or saved.get("layers") or 0, None
    streams = can_stream(adapter, model_path, info, as_is)
    if streams and not wanted and "budgets" in info:
        files = launcher, target, model_path, limit, adapter
        if not _missing_files(*files)[1]:
            with suppress(launcher.LaunchError):
                wanted = _most_fed(launcher.plans(target, model_path, adapter, limit))
    if streams and 0 < wanted <= limit:
        streamed = streamed_bytes(plan, info, wanted, _token_bytes(saved))
    if fixed and streamed:
        return [streamed]
    held = held_layers(adapter, model_path, info, target.name, fixed)
    placements = [[0] * held] if held else []
    args = launcher, target, model_path, wanted, adapter
    if streamed and any(streamed) and not _missing_files(*args)[1]:
        placements.insert(0, streamed)
    if not placements:
        raise _PermanentError(f"Not even one layer fits in {target.name}'s GPU memory.")
    return placements


def _launch_fitting(
    launcher: Any,
    target: Any,
    info: dict,
    model_dir: str,
    model_type: str,
    placements: list[list[int]],
    *,
    auto: bool,
    report: Callable[..., None],
    cancelled: Callable[[], bool],
    adapter: StageAdapter | None = None,
    **launch: Any,
) -> tuple:
    """The started helper and the layers it holds.

    The file sizes leave out what loaded layers allocate besides weights.
    On Auto, a helper out of GPU memory at start tries one layer fewer.
    """
    negotiated = (
        agent.negotiated_contract(info, adapter) if adapter is not None else None
    )
    if negotiated is not None and negotiated != adapter.contract:
        launch = {**launch, "contract": negotiated}
    while True:
        streamed, *placements = placements
        held = len(streamed)
        report("starting", layers=held)
        options = {"resident": streamed.count(0)} if any(streamed) else {}
        args = target, model_dir, model_type, held
        try:
            process = launcher.launch(*args, **options, **launch)
            most = process.hello.get("layers", held)
            if options and not auto and most < held:
                process.stop()
                raise _PermanentError(_too_many(held, target.name, most))
            return process, streamed
        except launcher.LaunchError as error:
            # The error ends with the helper's last lines of stderr.
            falls_back = placements and "budgets" in info
            if not auto or not (falls_back or is_metal_out_of_memory(error)):
                raise
            if held == 1:
                raise _PermanentError(
                    f"Not even one layer fits in {target.name}'s GPU memory."
                ) from error
        if not any(streamed):
            info["most_layers"] = held - 1
        placements = placements or [[0] * (held - 1)]
        logger.warning(
            "Prefill helper on %s did not start with %d layers; trying %d",
            target.name,
            held,
            len(placements[0]),
        )
        if cancelled():
            raise _CancelledError("cancelled while starting the helper")


def this_host() -> dict | None:
    """This Mac as the helper Mac records it, once the cluster identity exists."""
    try:
        identity = get_node_identity()
    except RuntimeError:
        return None
    return {"node_id": identity.node_id, "name": identity.friendly_name}


def release_helper(node_id: str) -> None:
    """Best effort: *node_id* drops its record that this Mac uses it as its
    helper. Only a check over SSH writes that record, so only SSH clears it."""
    host = this_host()
    if host is None or transport_for(node_id) is not default_launcher:
        return
    try:
        target = default_launcher.resolve_target(node_id)
        default_launcher.release_host(target, host["node_id"])
    except (default_launcher.LaunchError, OSError, subprocess.SubprocessError) as error:
        logger.info("Prefill helper %s keeps its host record: %s", node_id, error)


def _reach(
    launcher: Any,
    node_id: str,
    report: Callable[..., None],
    adapter: StageAdapter,
    model_path: str,
) -> tuple:
    """The helper and its ``remote_info``, if it can serve this model."""
    try:
        target = launcher.resolve_target(node_id)
    except UnreachableError:
        # Asleep, unplugged, or off the network: retried with backoff.
        raise
    except launcher.LaunchError as error:
        raise _PermanentError(str(error)) from error
    forget_host(node_id)
    report("connecting", name=target.name, link=target.link)
    info = launcher.remote_info(target, host=this_host())
    oqh = oqh_format.checkpoint_version(model_path)
    problem = launcher.incompatible(info, adapter, target.name, oqh)
    if problem is not None:
        raise _PermanentError(problem)
    if agent.searching(info):
        host = info["lending"]["host"]
        raise UnreachableError(f"busy with an oQh search for {host}")
    update = agent.outdated(info)
    if update:
        logger.warning("Prefill helper on %s is outdated. %s", target.name, update)
    return target, info


def _missing_files(
    launcher: Any, target: Any, model_path: str, held: int, adapter: StageAdapter
) -> tuple[dict[str, Any], dict[str, int]]:
    files = launcher.required_files(model_path, held, adapter)
    where = launcher.locate_files(target, Path(model_path).name, files)
    names = [] if where.get("found") else where["missing"]
    return where, {name: files[name] for name in names}


def _prepare_files(
    launcher: Any,
    target: Any,
    model_path: str,
    held: int,
    adapter: StageAdapter,
    report: Callable[..., None],
    ask: Callable[..., None] | None,
    cancelled: Callable[[], bool] | None = None,
) -> str:
    """The folder on the helper Mac with the files for *held* layers.

    Missing files are copied there. ``ask`` blocks until the user agrees to
    remove other copies or fill the disk.
    """
    where, missing = _missing_files(launcher, target, model_path, held, adapter)
    model_dir = where.get("found") or where["copy"]
    if not missing:
        return model_dir
    size = sum(missing.values())
    plan = copy_plan(size, where["free"], where.get("copies", []))
    if plan["kind"] == "no_space" or (plan["kind"] != "copy" and ask is None):
        raise _PermanentError(
            f"{target.name} needs {size / 2**30:.0f} GiB free for the "
            f"model files; {where['free'] / 2**30:.0f} GiB is free."
        )
    if plan["kind"] != "copy":
        ask(
            path=model_dir,
            bytes=size,
            free=where["free"],
            prompt=plan["kind"],
            left=plan["left"],
            delete=[{"name": c["name"], "bytes": c["bytes"]} for c in plan["delete"]],
        )
    if plan["delete"]:
        launcher.delete_copies(target, [item["name"] for item in plan["delete"]])
    done, started = 0, time.time()

    def progress(name: str) -> None:
        nonlocal done
        done += missing[name]
        # The average speed so far sets when the copy should end.
        finish_at = started + (time.time() - started) * size / done
        report("copying", path=model_dir, done=done, bytes=size, finish_at=finish_at)

    report("copying", path=model_dir, done=0, bytes=size)
    launcher.copy_files(
        target, model_path, model_dir, list(missing), progress, cancelled=cancelled
    )
    if cancelled is not None and cancelled():
        raise _CancelledError
    return model_dir


@dataclass
class _Copy:
    plan: tuple[int, list[int]]
    info: dict
    stop: threading.Event = field(default_factory=threading.Event)
    progress: dict[str, Any] = field(default_factory=dict)
    layers: int = 0
    daemon_plans: dict[int, list[dict[str, Any]]] | None = None
    layers_now_fed: int = 0

    def plans(self, client: HelperClient) -> dict[int, list[dict[str, Any]]]:
        if self.daemon_plans is not None:
            return self.daemon_plans
        bps, sent, found = client.info["read_bps"], client.token_bytes, {}
        for count in range(1, self.layers + 1):
            streamed = streamed_bytes(self.plan, self.info, count, sent)
            if streamed is not None and bps:
                found[count] = [{"bps": bps, "bytes": streamed}]
        return found

    def run(
        self, launcher: Any, target: Any, adapter: Any, path: str, client: HelperClient
    ) -> None:
        name, stopped = Path(path).name, self.stop.is_set

        def report(state: str, **fields: Any) -> None:
            if not fields["done"]:
                size = fields["bytes"] >> 30
                logger.info("Copying %d GiB more of %s to %s", size, name, target.name)
            self.progress = fields

        for layers in range(adapter.split_limit(len(self.plan[1])), 0, -1):
            try:
                _prepare_files(
                    launcher, target, path, layers, adapter, report, None, stopped
                )
                if "budgets" in self.info:
                    self.daemon_plans = launcher.plans(target, path, adapter, layers)
                    if self.progress:
                        self.layers_now_fed = _most_fed(self.daemon_plans)
            except _PermanentError:
                continue
            except Exception as error:
                if not stopped():
                    logger.warning("Could not copy more of %s: %s", name, error)
                break
            if self.progress:
                logger.info("%s has %d layers of %s", target.name, layers, name)
            self.layers = layers
            break
        if self.progress:
            client.link_bps, self.progress = None, {}


def _speeds_key(node_id: str | None, model_path: str, a8_min_tokens: int | None) -> str:
    a8 = ":a8" if a8_min_tokens is not None else ""
    return f"{node_id}:{Path(model_path).name}{a8}"


class FilePrep:
    """Copies a model's helper files before the model is loaded.

    With ``launch`` ({model_type, warm_tokens, a8_min_tokens,
    activation_fp16}) it then starts the helper, for the model being loaded
    to take over. ``check_only`` only reports whether the files are there.
    """

    def __init__(
        self,
        model_path: str,
        adapter: StageAdapter,
        node_id: str,
        layers: int | None,
        launcher: Any = None,
        after: FilePrep | None = None,
        launch: dict[str, Any] | None = None,
        check_only: bool = False,
        as_is: bool = False,
    ):
        self.model_path, self.adapter = model_path, adapter
        self.as_is = as_is
        self.launcher = launcher or transport_for(node_id)
        self.check_only = check_only
        self.node_id, self.layers, self._after = node_id, layers, after
        self._launch, self._sealed = launch, False
        self.launched: tuple | None = None
        self._status: dict[str, Any] = {"state": "connecting", "node_id": node_id}
        self._ok, self._cancel = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="omlx-prefill-helper-files", daemon=True
        )
        self._thread.start()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return _with_time_left(dict(self._status))

    def copy_files(self) -> None:
        self._ok.set()

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            launched, self.launched = self.launched, None
        if launched is not None:
            launched[3].stop()

    def launch_with(self, launch: dict[str, Any]) -> bool:
        """Start the helper after the files; False once that step has passed."""
        with self._lock:
            if self._sealed:
                return False
            self._launch = launch
            return True

    def adopt(
        self,
        node_id: str,
        layers: int | None,
        a8: int | None,
        activation_fp16: bool,
    ) -> tuple | None:
        """The started helper if it matches the loaded model's choice."""
        with self._lock:
            launched, self.launched = self.launched, None
            wanted = (
                self.node_id,
                self.layers,
                (self._launch or {}).get("a8_min_tokens"),
                (self._launch or {}).get("activation_fp16", False),
            )
        if launched is not None and wanted != (
            node_id,
            layers,
            a8,
            activation_fp16,
        ):
            launched[3].stop()
            return None
        return launched

    def running(self) -> bool:
        return self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _set(self, state: str, **fields: Any) -> None:
        with self._lock:
            keep = {k: self._status[k] for k in ("name", "link") if k in self._status}
            self._status = {"state": state, "node_id": self.node_id, **keep, **fields}

    def _ask(self, **fields: Any) -> None:
        self._set("needs_files", **fields)
        while not self._ok.wait(timeout=1.0):
            if self._cancel.is_set():
                raise _CancelledError

    def _check(self, target: Any, held: int) -> None:
        where, missing = _missing_files(
            self.launcher, target, self.model_path, held, self.adapter
        )
        if missing:
            size = sum(missing.values())
            self._set("files_missing", held=held, bytes=size, free=where["free"])
        else:
            self._set("files_ready", held=held)

    def _run(self) -> None:
        if self._after is not None:
            # Its last files may still be in flight to the same folder.
            self._after.join()
        try:
            if self._cancel.is_set():
                raise _CancelledError
            target, info = _reach(
                self.launcher, self.node_id, self._set, self.adapter, self.model_path
            )
            where = self.launcher, target, info, self.adapter, self.model_path
            a8 = (self._launch or {}).get("a8_min_tokens")
            key = _speeds_key(self.node_id, self.model_path, a8)
            saved = _load_speeds(default_speeds_path()).get(key, {})
            placements = _place(*where, self.layers, saved, self.as_is)
            held = len(placements[0])
            if self.check_only:
                self._check(target, held)
                return
            model_dir = _prepare_files(
                self.launcher,
                target,
                self.model_path,
                held,
                self.adapter,
                self._set,
                self._ask,
                self._cancel.is_set,
            )
            with self._lock:
                launch, self._sealed = self._launch, True
            if launch is None:
                self._set("files_ready", held=held)
                return
            process, streamed = _launch_fitting(
                self.launcher,
                target,
                info,
                model_dir,
                launch["model_type"],
                placements,
                auto=self.layers is None,
                report=self._set,
                cancelled=self._cancel.is_set,
                adapter=self.adapter,
                host_name=computer_name(),
                warm_tokens=launch["warm_tokens"],
                a8_min_tokens=launch["a8_min_tokens"],
                activation_fp16=launch["activation_fp16"],
            )
            with self._lock:
                if not self._cancel.is_set():
                    self.launched, process = (
                        target,
                        info,
                        streamed,
                        process,
                        placements,
                    ), None
            if process is not None:
                process.stop()
                raise _CancelledError
        except _CancelledError:
            self._set("stopped")
        except Exception as error:  # SSH, version, memory, disk
            logger.warning("Prefill helper files not prepared: %s", error)
            self._set("error", reason=str(error))


_PREPS: dict[str, FilePrep] = {}
_PREPS_LOCK = threading.Lock()


def prepare(
    model_path: str,
    adapter: StageAdapter,
    node_id: str | None,
    layers: int | None,
    *,
    restart: bool = False,
    launch: dict[str, Any] | None = None,
    check_only: bool = False,
    launcher: Any = None,
    as_is: bool = False,
) -> None:
    """Start, keep or cancel the file copy (and with ``launch`` the helper).

    ``as_is`` says whether the model's saved settings leave its weights as
    its files hold them; ``launch`` carries those settings itself.
    """
    key = str(Path(model_path).expanduser())
    if launch is not None:
        as_is = launch["a8_min_tokens"] is None and not launch["activation_fp16"]
    with _PREPS_LOCK:
        prep = _PREPS.pop(key, None)
        if prep is not None and restart:
            as_is = prep.as_is
        if (
            prep is not None
            and not restart
            and (prep.node_id, prep.layers) == (node_id, layers)
            and prep.status()["state"] not in ("error", "stopped")
            # A check never replaces a copy; a copy replaces a check.
            and (check_only or not prep.check_only)
            and (launch is None or prep.as_is == as_is and prep.launch_with(launch))
        ):
            # Saving the same choice again keeps the copy going.
            _PREPS[key] = prep
            return
        if prep is not None:
            prep.cancel()
        if node_id is not None:
            _PREPS[key] = FilePrep(
                key, adapter, node_id, layers, launcher, prep, launch, check_only, as_is
            )


def file_prep(model_path: str) -> FilePrep | None:
    with _PREPS_LOCK:
        return _PREPS.get(str(Path(model_path).expanduser()))


def _take_prep(model_path: str) -> FilePrep | None:
    with _PREPS_LOCK:
        return _PREPS.pop(model_path, None)


def computer_name() -> str:
    try:
        name = subprocess.run(
            ["scutil", "--get", "ComputerName"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return name or socket.gethostname()


class PrefillHelperManager:
    def __init__(
        self,
        *,
        model_path: str,
        model_type: str,
        adapter: StageAdapter,
        language_model: Any,
        attach: Callable[[PrefillHelperSession | None], None],
        chunk_tokens: int,
        launcher: Any = None,
        connect: Callable[..., HelperClient] = HelperClient,
        speeds_path: Path | None = None,
    ):
        self.model_path = str(Path(model_path).expanduser())
        # The model's A8 prefill setting, which the helper's layers follow.
        self.a8_min_tokens: int | None = None
        self.activation_fp16: bool = False
        self.speeds_path = speeds_path or default_speeds_path()
        self._saved: tuple | None = None
        self.model_type, self.adapter, self.lm = model_type, adapter, language_model
        self.attach, self.chunk_tokens = attach, chunk_tokens
        self.launcher, self.connect = launcher, connect
        self.node_id: str | None = None
        self.fixed_layers: int | None = None
        self._auto_layers: int | None = None
        self._most_layers: int | None = None
        self.keep_layers = False
        self._copy: _Copy | None = None
        self._status: dict[str, Any] = {"state": "off"}
        self._commands: queue.Queue = queue.Queue()
        self._process = None
        self._session: PrefillHelperSession | None = None
        self._copy_ok = threading.Event()
        self._noted: dict[str, float] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="omlx-prefill-helper", daemon=True
        )
        self._thread.start()

    # -- commands (any thread) ------------------------------------------------

    def configure(
        self,
        node_id: str | None,
        layers: int | None,
        a8_min_tokens: int | None = None,
        activation_fp16: bool = False,
    ) -> None:
        self._commands.put(
            ("configure", node_id, layers, a8_min_tokens, activation_fp16)
        )

    def copy_files(self) -> None:
        self._copy_ok.set()

    def retry(self) -> None:
        self._commands.put(("retry",))

    def retry_if_offline(self) -> None:
        """Log that a long prompt runs here, and retry a helper that is offline.

        Only when offline: any queued command cancels a copy waiting for the user.
        """
        with self._lock:
            status = self._status
            state, now = status["state"], time.monotonic()
            # A helper that is being detached still says ready.
            if (
                state not in ("off", "stopped", "ready")
                and now - self._noted.get(state, float("-inf")) >= _NOTE_LOCAL_S
            ):
                self._noted[state] = now
                logger.warning(
                    "Prefill helper for %s is not ready (%s); a long prompt runs "
                    "on this Mac alone",
                    Path(self.model_path).name,
                    status.get("reason") or state,
                )
            if (
                state == "offline"
                and time.time() - status["since"] >= _RETRY_ON_USE_S
                and self._commands.empty()
            ):
                # Unlike Retry, a tick keeps the backoff growing if it fails.
                self._commands.put(("tick",))

    def stop(self) -> None:
        """Stop the helper but keep the choice; Retry starts it again."""
        self._commands.put(("stop",))

    def close(self) -> None:
        self._commands.put(("close",))
        self._thread.join(timeout=30)

    def status(self) -> dict[str, Any]:
        with self._lock:
            status = dict(self._status)
        copy, session = self._copy, self._session
        status = _with_time_left({**status, **(copy.progress if copy else {})})
        if session is not None and status.get("state") == "ready":
            status["layers"] = session.pick_layers()
            status["last_prompt"] = session.last_prompt
            # A prompt went past the helper's memory and ran on this Mac.
            status["out_of_memory"] = session.client.out_of_memory
            if session.client.job_count():
                status["state"] = "working"
        return status

    # -- worker thread ---------------------------------------------------------

    def _set(self, state: str, **fields: Any) -> None:
        with self._lock:
            keep = {k: self._status[k] for k in ("name", "link") if k in self._status}
            self._status = {"state": state, **keep, **fields, "since": time.time()}

    def _run(self) -> None:
        attempt, wanted = 0, False
        while True:
            timeout = None
            if wanted and self._session is not None:
                timeout = _WATCH_S
            elif wanted and attempt:
                timeout = _RETRY_DELAYS_S[min(attempt - 1, len(_RETRY_DELAYS_S) - 1)]
            try:
                command = self._commands.get(timeout=timeout)
            except queue.Empty:
                command = ("tick",)
            kind = command[0]
            if kind == "close":
                self._teardown()
                return
            if kind == "configure":
                _, node_id, layers, a8, fp16 = command
                if (node_id, layers, a8, fp16) == (
                    self.node_id,
                    self.fixed_layers,
                    self.a8_min_tokens,
                    self.activation_fp16,
                ):
                    # Saving other settings must not restart a stopped helper.
                    continue
                # Speeds are saved under the helper that measured them.
                self._teardown()
                self.node_id, self.fixed_layers, self.a8_min_tokens = (
                    node_id,
                    layers,
                    a8,
                )
                self.activation_fp16 = fp16
                self._auto_layers = self._saved_speeds().get("layers")
                wanted, attempt = node_id is not None, 0
                if not wanted:
                    self._set("off")
                    continue
            elif kind == "stop":
                self._teardown()
                wanted = False
                self._set("stopped", node_id=self.node_id)
                continue
            elif kind == "retry":
                wanted, attempt = self.node_id is not None, 0
            if not wanted:
                continue
            self._move_layers()
            if self._session is not None:
                client = self._session.client
                if client.stalled(_STALL_S):
                    self._session.note_failure("the helper stopped answering")
                    client.close()
                if self._session.alive:
                    self._save_speeds()
                    continue
                name = self._session.name
                stopped = self._session.client.stopped_by_helper
                replaced = self._session.client.replaced_on_helper
                reason = self._session.last_error or "the connection was lost"
                self._teardown()
                if stopped:
                    # The user stopped it on that Mac; do not start it again.
                    wanted = False
                    self._set(
                        "stopped",
                        node_id=self.node_id,
                        reason=(
                            f"{name} is now helping another model"
                            if replaced
                            else f"Stopped on {name}"
                        ),
                    )
                else:
                    attempt = 1
                    self._set("offline", reason=reason)
                continue
            try:
                self._start()
                attempt = 0
            except _PermanentError as error:
                wanted = False
                self._set("error", reason=str(error))
            except Exception as error:  # network, SSH, helper crash
                logger.warning("Prefill helper did not start: %s", error)
                attempt += 1
                self._set("offline", reason=str(error))

    def _report(self, state: str, **fields: Any) -> None:
        self._set(state, node_id=self.node_id, **fields)

    def _start(self) -> None:
        launcher = self.launcher or transport_for(self.node_id)
        self._set("connecting", node_id=self.node_id)
        prep = _take_prep(self.model_path)
        adopted = None
        if prep is not None:
            self._follow(prep)
            adopted = prep.adopt(
                self.node_id,
                self.fixed_layers,
                self.a8_min_tokens,
                self.activation_fp16,
            )
        saved = {**self._saved_speeds(), "layers": self._auto_layers}
        as_is = self.a8_min_tokens is None and not self.activation_fp16
        if adopted is not None:
            target, info, streamed, process, placements = adopted
        else:
            target, info = _reach(
                launcher, self.node_id, self._report, self.adapter, self.model_path
            )
            info["most_layers"], self._most_layers = self._most_layers, None
            where = launcher, target, info, self.adapter, self.model_path
            placements = _place(*where, self.fixed_layers, saved, as_is)
            model_dir = _prepare_files(
                launcher,
                target,
                self.model_path,
                len(placements[0]),
                self.adapter,
                self._report,
                self._ask,
            )
            process, streamed = _launch_fitting(
                launcher,
                target,
                info,
                model_dir,
                self.model_type,
                placements,
                auto=self.fixed_layers is None,
                report=self._report,
                cancelled=lambda: not self._commands.empty(),
                adapter=self.adapter,
                host_name=computer_name(),
                warm_tokens=self.chunk_tokens,
                a8_min_tokens=self.a8_min_tokens,
                activation_fp16=self.activation_fp16,
            )
        try:
            client = self.connect(target.address, process.port, process.token)
        except Exception:
            process.stop()
            raise
        self._process = process
        if streamed != placements[0]:
            self._auto_layers = None
        streams = can_stream(self.adapter, self.model_path, info, as_is)
        if streams:
            client.token_bytes = _token_bytes(saved)
        # A helper daemon counts what it really loads and may hold fewer
        # layers than this Mac's estimate from the file sizes.
        held = min(len(streamed), int(client.info.get("layers") or len(streamed)))
        bps, lanes = client.info.get("read_bps"), process.hello.get("lanes") or []
        if bps:
            lanes = [{"bps": bps, "bytes": streamed}]
        session_adapter = self.adapter.for_contract(
            agent.negotiated_contract(info, self.adapter)
        )
        self._session = PrefillHelperSession(
            client,
            session_adapter,
            self.lm,
            held,
            target.name,
            session_adapter.layer_work(self.lm),
            fixed_layers=self.fixed_layers,
            unit_helper=saved.get("helper"),
            unit_host=saved.get("host"),
            unit_extra=saved.get("extra"),
            alone_ratio=saved.get("alone"),
            lanes=lanes,
        )
        self._saved = tuple(
            saved.get(k) for k in ("helper", "host", "extra", "alone", "layers")
        )
        self.attach(self._session)
        self._set(
            "ready",
            node_id=self.node_id,
            held=held,
            streamed=sum(map(any, zip(*(lane["bytes"] for lane in lanes)))),
            device=info.get("device"),
            memory=info.get("memory"),
            on_battery=bool(info.get("on_battery")),
        )
        if streams and self.fixed_layers is None and streamed not in placements[1:]:
            self._copy = _Copy(self.adapter.memory_plan(self.model_path), info)
            args = launcher, target, self.adapter, self.model_path, client
            threading.Thread(target=self._copy.run, args=args, daemon=True).start()

    def _move_layers(self) -> None:
        session, copy = self._session, self._copy
        if session is None or copy is None or self.keep_layers:
            return
        if copy.layers_now_fed > session.layers and not session.client.job_count():
            logger.info("Prefill helper %s restarts with its new files", session.name)
            self._auto_layers = copy.layers_now_fed
            self._teardown()
            return
        if not (copy.layers and session.idle_after_prompt):
            return
        plans = copy.plans(session.client)
        better = session.better_plan(plans)
        if not session.idle_after_prompt:
            return
        session.new_prompt = False
        if better is None:
            return
        streams = any(any(lane["bytes"]) for lane in plans[better])
        self._auto_layers = better if streams or "budgets" in copy.info else None
        self._most_layers = copy.info.get("most_layers")
        count = self._auto_layers or "only resident"
        logger.info("Prefill helper %s restarts with %s layers", session.name, count)
        self._teardown()

    def _ask(self, **fields: Any) -> None:
        # Removing other copies or filling the disk waits for the user.
        self._copy_ok.clear()
        self._report("needs_files", **fields)
        while not self._copy_ok.wait(timeout=1.0):
            if not self._commands.empty():
                raise RuntimeError("cancelled while waiting to copy files")

    def _follow(self, prep: FilePrep) -> None:
        """Wait for a copy started before the load; never copy alongside it."""
        if prep.node_id != self.node_id:
            prep.cancel()
            prep.join()
            return
        self._copy_ok.clear()
        while prep.running():
            status = prep.status()
            if status["state"] in ("needs_files", "copying", "starting"):
                self._set(**status)
            if self._copy_ok.is_set():
                prep.copy_files()
            if not self._commands.empty():
                prep.cancel()
                prep.join()
                raise RuntimeError("cancelled while copying files")
            prep.join(timeout=1.0)

    def _speeds_key(self) -> str:
        # The folder name survives moving or linking the model elsewhere. A8
        # changes the helper's speed, so each setting keeps its own.
        return _speeds_key(self.node_id, self.model_path, self.a8_min_tokens)

    def _saved_speeds(self) -> dict[str, Any]:
        data = _load_speeds(self.speeds_path)
        if self._speeds_key() in data:
            return data[self._speeds_key()]
        # Older entries were keyed by the full model path.
        a8 = ":a8" if self.a8_min_tokens is not None else ""
        older = [
            value
            for key, value in data.items()
            if key.startswith(f"{self.node_id}:")
            and key.endswith(f"/{Path(self.model_path).name}{a8}")
        ]
        return max(older, key=lambda value: value.get("at", 0), default={})

    def _save_speeds(self) -> None:
        session = self._session
        speeds = (
            session.unit_helper,
            session.unit_host,
            session.unit_extra,
            session.alone_ratio,
            self._auto_layers,
        )
        if None in speeds[:2] or speeds == self._saved:
            return
        with _SPEEDS_LOCK:
            data = _load_speeds(self.speeds_path)
            data[self._speeds_key()] = {
                "layers": self._auto_layers,
                "bytes": session.client.token_bytes,
                "helper": speeds[0],
                "host": speeds[1],
                "extra": speeds[2],
                "alone": speeds[3],
                "at": time.time(),
            }
            try:
                self.speeds_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.speeds_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, indent=1))
                os.replace(temporary, self.speeds_path)
            except OSError as error:
                logger.warning("Could not save prefill helper speeds: %s", error)
                return
        self._saved = speeds

    def _teardown(self) -> None:
        if self._copy is not None:
            self._copy.stop.set()
            self._copy = None
        if self._session is not None:
            self._save_speeds()
            self.attach(None)
            self._session.close()
            self._session = None
        if self._process is not None:
            self._process.stop()
            self._process = None
