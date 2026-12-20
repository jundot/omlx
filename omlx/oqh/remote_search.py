"""oQh trellis search shared between this Mac and paired CUDA helpers.

The tiles of a failed helper request are searched again at once by the other
endpoints while the helper reopens in the background after each delay of
``_RETRY_DELAYS``. It leaves the build when one code keeps failing there
through every delay.

Helpers can also be paused, resumed, added and reconnected while the search is
running. A paused helper stops taking chunks and closes its session so its
GPU is free; the Mac and the other helpers continue the build. Reconnecting a
helper — including one that exhausted its automatic retries — puts it back in
the round-robin for the next search round.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import mlx.core as mx
import numpy as np

from ..cluster.pairing import get_pairing_manager
from ..cluster.registry import get_device_registry
from ..prefill_helper import agent
from ..prefill_helper.launcher import LaunchError
from . import quantize

logger = logging.getLogger(__name__)

_RETRY_DELAYS = (5.0, 30.0, 120.0)
_CHUNK_TILES = 2048
_MIN_CHUNK_TILES = 256


def _open_helper(node_id: str) -> agent.TrellisSearch:
    return agent.open_trellis_search(agent.resolve_target(node_id))


def _display_name(node_id: str) -> str:
    return node_id if len(node_id) <= 16 else node_id[:8]


class _Chunks:
    def __init__(self, rows: np.ndarray, size: int):
        count = -(-len(rows) // size)
        self._parts = deque(np.array_split(rows, count)) if count else deque()
        self._lock = threading.Lock()

    def take(self) -> np.ndarray | None:
        with self._lock:
            return self._parts.popleft() if self._parts else None


class SplitSearch:
    """``quantize.search_tiles`` spread over this Mac and open helper sessions.

    A round cuts the nonzero tiles of a code into chunks that this Mac and
    every helper take until none are left, so a faster endpoint takes more.
    Chunks a failed helper held go to the next round. ``warnings`` collects
    one line per helper that was skipped or left the build.

    The helper set is live: :meth:`add_helper`, :meth:`pause_helper`,
    :meth:`resume_helper` and :meth:`reconnect_helper` can be called while the
    search is running. Intentional pauses never trigger the automatic failure
    retries.
    """

    def __init__(
        self,
        open_helper: Callable[[str], agent.TrellisSearch],
        max_helpers: int,
        delays: tuple[float, ...] = _RETRY_DELAYS,
        *,
        node_ids: tuple[str, ...] = (),
    ):
        self.helpers: list[agent.TrellisSearch] = []
        self.warnings: list[str] = []
        self._open_helper = open_helper
        self._delays = tuple(delays)
        self._max_helpers = max(1, int(max_helpers))
        self._attempts: dict[tuple[str, str], int] = {}
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._started = False
        self._entries: dict[str, dict] = {}
        self._epochs: dict[str, int] = {}
        self._warning_by_key: dict[tuple[str, str], str] = {}
        for node_id in node_ids:
            self._ensure_entry(str(node_id), state="pending")

    # ------------------------------------------------------------------
    # Helper status and lifecycle controls
    # ------------------------------------------------------------------

    def _ensure_entry(
        self, node_id: str, *, name: str | None = None, state: str = "pending"
    ) -> dict:
        node_id = str(node_id)
        entry = self._entries.get(node_id)
        if entry is None:
            entry = {
                "node_id": node_id,
                "name": name or _display_name(node_id),
                "state": state,
                "last_error": "",
                "gpus": 0,
            }
            self._entries[node_id] = entry
        elif name:
            entry["name"] = name
        return entry

    def _sync_entries_locked(self) -> None:
        """Register helpers injected directly into ``helpers`` (tests/compat)."""
        for helper in self.helpers:
            node_id = str(helper.node_id)
            name = str(getattr(helper, "name", node_id))
            entry = self._entries.get(node_id)
            if entry is None:
                entry = {
                    "node_id": node_id,
                    "name": name,
                    "state": "active",
                    "last_error": "",
                    "gpus": int(getattr(helper, "gpus", 0) or 0),
                }
                self._entries[node_id] = entry
            else:
                entry["name"] = name
                entry["state"] = "active"
                entry["last_error"] = ""
                entry["gpus"] = int(getattr(helper, "gpus", 0) or 0)

    def _bump_epoch_locked(self, node_id: str) -> int:
        epoch = self._epochs.get(node_id, 0) + 1
        self._epochs[node_id] = epoch
        return epoch

    def _add_warning_locked(self, key: tuple[str, str] | None, message: str) -> None:
        if key is not None:
            old = self._warning_by_key.get(key)
            if old == message:
                return
            if old is not None:
                try:
                    self.warnings.remove(old)
                except ValueError:
                    pass
            self._warning_by_key[key] = message
        if message not in self.warnings:
            self.warnings.append(message)

    def _clear_helper_warnings_locked(self, node_id: str) -> None:
        for key in [k for k in self._warning_by_key if k[0] == node_id]:
            message = self._warning_by_key.pop(key)
            try:
                self.warnings.remove(message)
            except ValueError:
                pass

    def helper_status(self) -> list[dict]:
        """Snapshot of every known helper and its current state."""
        with self._lock:
            self._sync_entries_locked()
            return [dict(entry) for entry in self._entries.values()]

    @property
    def has_active_helpers(self) -> bool:
        with self._lock:
            self._sync_entries_locked()
            return bool(self.helpers)

    def start(self, node_ids: tuple[str, ...] = ()) -> None:
        """Mark the search started and open the pending initial helpers."""
        pending: list[str] = []
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("oQh search is closed")
            self._started = True
            for raw in node_ids:
                node_id = str(raw)
                entry = self._ensure_entry(node_id)
                if entry["state"] == "pending":
                    entry["state"] = "connecting"
                    if node_id not in pending:
                        pending.append(node_id)
            for node_id, entry in self._entries.items():
                if entry["state"] == "pending":
                    entry["state"] = "connecting"
                    if node_id not in pending:
                        pending.append(node_id)
        for node_id in pending:
            self._open_initial_helper(node_id)

    def _open_initial_helper(self, node_id: str) -> None:
        try:
            helper = self._open_helper(node_id)
        except LaunchError as error:
            with self._lock:
                entry = self._ensure_entry(node_id)
                if entry["state"] != "paused":
                    entry["state"] = "disconnected"
                    entry["last_error"] = str(error)
                    self._add_warning_locked(
                        (node_id, "open"),
                        f"oQh search skips a helper: {error}",
                    )
            return
        close_now = None
        with self._lock:
            entry = self._ensure_entry(node_id)
            duplicate = any(str(h.node_id) == node_id for h in self.helpers)
            if self._closed.is_set() or entry["state"] == "paused" or duplicate:
                close_now = helper
            else:
                self.helpers.append(helper)
                entry["name"] = str(getattr(helper, "name", node_id))
                entry["state"] = "active"
                entry["last_error"] = ""
                entry["gpus"] = int(getattr(helper, "gpus", 0) or 0)
                self._clear_helper_warnings_locked(node_id)
        if close_now is not None:
            close_now.close()

    def _open_manual_helper(self, node_id: str) -> dict:
        """Open one helper for an in-flight search (add/resume/reconnect)."""
        node_id = str(node_id)
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("oQh search is closed")
            entry = self._ensure_entry(node_id)
            if not self._started:
                self._bump_epoch_locked(node_id)
                entry["state"] = "pending"
                entry["last_error"] = ""
                self._clear_helper_warnings_locked(node_id)
                for key in [k for k in self._attempts if k[0] == node_id]:
                    self._attempts.pop(key, None)
                return dict(entry)
            self._sync_entries_locked()
            active = next(
                (h for h in self.helpers if str(h.node_id) == node_id), None
            )
            if active is not None:
                entry["state"] = "active"
                entry["last_error"] = ""
                self._clear_helper_warnings_locked(node_id)
                return dict(entry)
            self._bump_epoch_locked(node_id)
            entry["state"] = "connecting"
            entry["last_error"] = ""
        try:
            helper = self._open_helper(node_id)
        except LaunchError as error:
            with self._lock:
                entry = self._ensure_entry(node_id)
                entry["state"] = "disconnected"
                entry["last_error"] = str(error)
            raise
        close_now = None
        with self._lock:
            entry = self._ensure_entry(node_id)
            duplicate = any(str(h.node_id) == node_id for h in self.helpers)
            if self._closed.is_set() or entry["state"] == "paused" or duplicate:
                close_now = helper
            else:
                self.helpers.append(helper)
                entry["name"] = str(getattr(helper, "name", node_id))
                entry["state"] = "active"
                entry["last_error"] = ""
                entry["gpus"] = int(getattr(helper, "gpus", 0) or 0)
                for key in [k for k in self._attempts if k[0] == node_id]:
                    self._attempts.pop(key, None)
                self._clear_helper_warnings_locked(node_id)
                return dict(entry)
        close_now.close()
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("oQh search is closed")
            return dict(self._ensure_entry(node_id))

    def add_helper(self, node_id: str) -> dict:
        """Add a paired helper to a running or pending search."""
        return self._open_manual_helper(node_id)

    def resume_helper(self, node_id: str) -> dict:
        """Resume a paused helper (or open a pending helper)."""
        return self._open_manual_helper(node_id)

    def reconnect_helper(self, node_id: str) -> dict:
        """Manually reconnect a helper, even after automatic retries gave up."""
        return self._open_manual_helper(node_id)

    def pause_helper(self, node_id: str) -> dict:
        """Stop assigning chunks to a helper and free its GPU session."""
        node_id = str(node_id)
        helper_to_close = None
        with self._lock:
            self._sync_entries_locked()
            if self._closed.is_set():
                raise RuntimeError("oQh search is closed")
            entry = self._entries.get(node_id)
            if entry is None:
                raise ValueError(f"Unknown search helper: {node_id}")
            self._bump_epoch_locked(node_id)
            entry["state"] = "paused"
            entry["last_error"] = ""
            helper_to_close = next(
                (h for h in self.helpers if str(h.node_id) == node_id), None
            )
            if helper_to_close is not None:
                self.helpers.remove(helper_to_close)
            for key in [k for k in self._attempts if k[0] == node_id]:
                self._attempts.pop(key, None)
            self._clear_helper_warnings_locked(node_id)
            result = dict(entry)
        if helper_to_close is not None:
            helper_to_close.close()
        return result

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def __call__(self, x: mx.array, code: str) -> tuple[mx.array, mx.array]:
        with self._lock:
            self._sync_entries_locked()
            has_helpers = bool(self.helpers)
        if not has_helpers:
            return quantize.search_tiles(x, code)
        live = np.array(mx.any(x != 0, axis=(1, 2)))
        states = np.empty((x.shape[0], 64), np.uint32)
        fine = np.empty((x.shape[0], 64), np.uint32)
        rows = np.arange(x.shape[0])
        while len(rows):
            rows = self._round(x, rows, live, code, states, fine)
        return mx.array(states), mx.array(fine)

    def _round(self, x, rows, live, code, states, fine) -> np.ndarray:
        with self._lock:
            self._sync_entries_locked()
            helpers = [h for h in self.helpers if code in h.codes]
            unable = [
                (str(h.node_id), h.name)
                for h in self.helpers
                if code not in h.codes
            ]
        for node_id, name in unable:
            note = f"oQh search skips {name} for {code} tiles; update it"
            with self._lock:
                self._add_warning_locked((node_id, f"code:{code}"), note)
        searched = rows[live[rows]]
        slots = 1 + agent._SEARCH_DEPTH * len(helpers)
        size = -(-len(searched) // (2 * slots)) if len(searched) else 1
        chunks = _Chunks(searched, max(_MIN_CHUNK_TILES, min(_CHUNK_TILES, size)))
        results: queue.Queue = queue.Queue()
        spawned = 0
        if helpers and len(searched):
            host = np.array(x)
            for helper in helpers:

                def serve(helper=helper):
                    try:
                        unfinished, error = self._serve(
                            helper, chunks, host, code, states, fine
                        )
                    except Exception as exc:  # keep the round alive
                        error = (
                            exc
                            if isinstance(exc, LaunchError)
                            else LaunchError(str(exc))
                        )
                        unfinished = np.empty(0, int)
                    results.put((helper, unfinished, error))

                threading.Thread(
                    target=serve,
                    name=f"oqh-helper-{getattr(helper, 'name', helper.node_id)}",
                    daemon=True,
                ).start()
                spawned += 1
        dead = rows[~live[rows]]
        if len(dead):
            self._search_here(x, dead, code, states, fine)
        while (part := chunks.take()) is not None:
            self._search_here(x, part, code, states, fine)
        failed = [np.empty(0, int)]
        for _ in range(spawned):
            helper, unfinished, error = results.get()
            if error is not None:
                node_id = str(helper.node_id)
                with self._lock:
                    entry = self._entries.get(node_id, {})
                    paused = entry.get("state") == "paused"
                    still_active = helper in self.helpers
                if paused or not still_active:
                    # Intentional pause/disconnect: no retry, just requeue.
                    failed.append(unfinished)
                    helper.close()
                else:
                    self._reopen_later(helper, code, error)
                    failed.append(unfinished)
            else:
                with self._lock:
                    self._attempts[(str(helper.node_id), code)] = 0
        return np.concatenate(failed)

    @staticmethod
    def _search_here(x, part, code, states, fine) -> None:
        st, fi = quantize.search_tiles(x[mx.array(part)], code)
        states[part], fine[part] = np.array(st), np.array(fi)

    @staticmethod
    def _serve(helper, chunks, host, code, states, fine):
        pending: deque = deque()

        def take():
            part = chunks.take()
            if part is None:
                return None
            pending.append(part)
            return part, host[part]

        try:
            for part, st, fi in helper.search_stream(take, code):
                pending.popleft()
                states[part], fine[part] = st, fi
        except LaunchError as error:
            return np.concatenate([np.empty(0, int), *pending]), error
        return np.empty(0, int), None

    # ------------------------------------------------------------------
    # Automatic reconnect on unexpected errors
    # ------------------------------------------------------------------

    def _reopen_later(
        self, helper: agent.TrellisSearch, code: str, error: LaunchError
    ) -> None:
        node_id = str(helper.node_id)
        with self._lock:
            if helper in self.helpers:
                self.helpers.remove(helper)
            entry = self._ensure_entry(
                node_id, name=str(getattr(helper, "name", node_id))
            )
            entry["state"] = "disconnected"
            entry["last_error"] = str(error)
        helper.close()
        self._retry((node_id, code), helper.name, error)

    def _retry(self, key: tuple[str, str], name: str, error: LaunchError) -> None:
        node_id = key[0]
        with self._lock:
            attempt = self._attempts.get(key, 0)
            entry = self._ensure_entry(node_id, name=name)
            if attempt == len(self._delays):
                entry["state"] = "disconnected"
                entry["last_error"] = str(error)
                self._add_warning_locked(
                    (node_id, "retry"),
                    f"oQh search goes on without {name}: {error}",
                )
                return
            self._attempts[key] = attempt + 1
            delay = self._delays[attempt]
            epoch = self._epochs.get(node_id, 0)
            entry["state"] = "disconnected"
            entry["last_error"] = str(error)
        logger.warning("oQh search reopens %s in %gs: %s", name, delay, error)
        threading.Thread(
            target=self._reopen,
            args=(key, name, delay, epoch),
            name=f"oqh-reopen-{name}",
            daemon=True,
        ).start()

    def _reopen(
        self,
        key: tuple[str, str],
        name: str,
        delay: float,
        epoch: int | None = None,
    ) -> None:
        if self._closed.wait(delay):
            return
        node_id = key[0]
        with self._lock:
            if self._closed.is_set():
                return
            if epoch is not None and self._epochs.get(node_id, 0) != epoch:
                return
            entry = self._ensure_entry(node_id, name=name)
            if entry.get("state") == "paused":
                return
            if any(str(h.node_id) == node_id for h in self.helpers):
                return
            entry["state"] = "connecting"
        try:
            helper = self._open_helper(node_id)
        except LaunchError as error:
            with self._lock:
                if self._closed.is_set():
                    return
                if epoch is not None and self._epochs.get(node_id, 0) != epoch:
                    return
                entry = self._entries.get(node_id)
                if entry is not None and entry.get("state") == "paused":
                    return
            self._retry(key, name, error)
            return
        close_now = False
        with self._lock:
            entry = self._ensure_entry(node_id, name=name)
            duplicate = any(str(h.node_id) == node_id for h in self.helpers)
            if (
                self._closed.is_set()
                or (epoch is not None and self._epochs.get(node_id, 0) != epoch)
                or entry.get("state") == "paused"
                or duplicate
            ):
                close_now = True
            else:
                self.helpers.append(helper)
                entry["name"] = str(getattr(helper, "name", name))
                entry["state"] = "active"
                entry["last_error"] = ""
                entry["gpus"] = int(getattr(helper, "gpus", 0) or 0)
        if close_now:
            helper.close()

    def close(self) -> None:
        with self._lock:
            already_closed = self._closed.is_set()
            self._closed.set()
            helpers, self.helpers = self.helpers, []
            for node_id in list(self._entries):
                self._bump_epoch_locked(node_id)
        if already_closed:
            return
        for helper in helpers:
            helper.close()


def progress_detail(detail: str, search: SplitSearch | None) -> str:
    """*detail* followed by the warnings of *search*."""
    return "; ".join([detail, *(search.warnings if search else [])])


def _warn(warnings: list[str], message: str) -> None:
    logger.warning(message)
    warnings.append(message)


@contextmanager
def helper_search(
    node_ids: tuple[str, ...], controller: SplitSearch | None = None
) -> Iterator[SplitSearch]:
    """The live search controller with the initial helpers ``node_ids`` started.

    A helper that cannot open is kept in the controller as disconnected so it
    can be reconnected later; the search itself still runs on this Mac.
    """
    search = controller
    if search is None:
        search = SplitSearch(
            _open_helper, max(1, len(node_ids)), node_ids=tuple(node_ids)
        )
    try:
        search.start(tuple(node_ids))
        yield search
    finally:
        search.close()


def make_split_search(node_ids: tuple[str, ...] = ()) -> SplitSearch:
    """Create a live search controller for a task before the oQh pass starts."""
    return SplitSearch(_open_helper, max(1, len(node_ids)), node_ids=tuple(node_ids))


def _helper_row(device: dict) -> dict:
    row = {
        "node_id": device["node_id"],
        "name": device["friendly_name"],
        "gpus": 0,
        "available": False,
        "reason": None,
    }
    try:
        info = agent.remote_info(agent.resolve_target(device["node_id"]))
        search = agent.search_offer(info)
    except LaunchError as error:
        return {**row, "reason": str(error)}
    row["gpus"] = int(search["gpus"])
    lending = info["lending"]
    if lending:
        busy = (
            "with an oQh search for" if agent.searching(info) else "lending prefill to"
        )
        return {**row, "reason": f"Busy {busy} {lending['host']}."}
    return {**row, "available": True}


def helpers() -> list[dict]:
    """The paired CUDA helpers and whether each can search oQh tiles now."""
    pairing = get_pairing_manager()
    devices = [
        d
        for d in get_device_registry().paired()
        if pairing.control_key(d["node_id"]) is not None
    ]
    with ThreadPoolExecutor(max(1, min(len(devices), 4))) as pool:
        return list(pool.map(_helper_row, devices))
