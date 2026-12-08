"""oQh trellis search shared between this Mac and paired CUDA helpers.

The tiles of a failed helper request are searched again at once by the other
endpoints while the helper reopens in the background after each delay of
``_RETRY_DELAYS``. It leaves the build when one code keeps failing there
through every delay.
"""

from __future__ import annotations

import logging
import threading
import time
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

_LOCAL = "local"
_HELPER_PRIOR = 10000.0
_RETRY_DELAYS = (5.0, 30.0, 120.0)


def _open_helper(node_id: str) -> agent.TrellisSearch:
    return agent.open_trellis_search(agent.resolve_target(node_id))


class SplitSearch:
    """``quantize.search_tiles`` spread over this Mac and open helper sessions.

    A step splits the nonzero tiles of a code by the tiles/s each endpoint last
    showed for it. A code starts on this Mac alone, and the first answer of a
    helper session for a code is not measured. ``warnings`` collects one line
    per helper that was skipped or left the build.
    """

    def __init__(
        self,
        open_helper: Callable[[str], agent.TrellisSearch],
        max_helpers: int,
        delays: tuple[float, ...] = _RETRY_DELAYS,
    ):
        self.helpers: list[agent.TrellisSearch] = []
        self.warnings: list[str] = []
        self.rates: dict[tuple[object, str], float] = {}
        self._open_helper = open_helper
        self._delays = delays
        self._attempts: dict[tuple[str, str], int] = {}
        self._sampled: set[tuple[agent.TrellisSearch, str]] = set()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pool = ThreadPoolExecutor(max_helpers)

    def __call__(self, x: mx.array, code: str) -> tuple[mx.array, mx.array]:
        live = np.array(mx.any(x != 0, axis=(1, 2)))
        states = np.empty((x.shape[0], 64), np.uint32)
        fine = np.empty((x.shape[0], 64), np.uint32)
        rows = np.arange(x.shape[0])
        while len(rows):
            rows = self._round(x, rows, live, code, states, fine)
        return mx.array(states), mx.array(fine)

    def _weights(self, code: str, helpers: list) -> list[float]:
        local = self.rates.get((_LOCAL, code))
        if local is None:
            return [1.0] + [0.0] * len(helpers)
        return [local] + [
            self.rates.get((h, code), _HELPER_PRIOR * h.gpus) for h in helpers
        ]

    def _round(self, x, rows, live, code, states, fine) -> np.ndarray:
        with self._lock:
            helpers = [h for h in self.helpers if code in h.codes]
            unable = [h.name for h in self.helpers if code not in h.codes]
        for name in unable:
            note = f"oQh search skips {name} for {code} tiles; update it"
            if note not in self.warnings:
                _warn(self.warnings, note)
        searched = rows[live[rows]]
        cuts = np.cumsum([0.0, *self._weights(code, helpers)])
        bounds = np.round(cuts / cuts[-1] * len(searched)).astype(int)
        sent = []
        for helper, a, b in zip(helpers, bounds[1:-1], bounds[2:]):
            part = searched[a:b]
            if len(part):
                tiles = np.array(x[mx.array(part)])
                future = self._pool.submit(_timed, helper.search, tiles, code)
                sent.append((future, helper, part))
        mine = np.concatenate([rows[~live[rows]], searched[: bounds[1]]])
        if len(mine):
            started = time.perf_counter()
            st, fi = quantize.search_tiles(x[mx.array(mine)], code)
            states[mine], fine[mine] = np.array(st), np.array(fi)
            if bounds[1]:
                self.rates[_LOCAL, code] = bounds[1] / (time.perf_counter() - started)
        failed = [np.empty(0, int)]
        for future, helper, part in sent:
            try:
                (st, fi), seconds = future.result()
            except LaunchError as error:
                self._reopen_later(helper, code, error)
                failed.append(part)
                continue
            states[part], fine[part] = st, fi
            self._attempts[helper.node_id, code] = 0
            if (helper, code) in self._sampled:
                self.rates[helper, code] = len(part) / seconds
            self._sampled.add((helper, code))
        return np.concatenate(failed)

    def _reopen_later(
        self, helper: agent.TrellisSearch, code: str, error: LaunchError
    ) -> None:
        with self._lock:
            self.helpers.remove(helper)
        helper.close()
        self._retry((helper.node_id, code), helper.name, error)

    def _retry(self, key: tuple[str, str], name: str, error: LaunchError) -> None:
        attempt = self._attempts.get(key, 0)
        if attempt == len(self._delays):
            _warn(self.warnings, f"oQh search goes on without {name}: {error}")
            return
        self._attempts[key] = attempt + 1
        delay = self._delays[attempt]
        logger.warning("oQh search reopens %s in %gs: %s", name, delay, error)
        threading.Thread(
            target=self._reopen, args=(key, name, delay), daemon=True
        ).start()

    def _reopen(self, key: tuple[str, str], name: str, delay: float) -> None:
        if self._closed.wait(delay):
            return
        try:
            helper = self._open_helper(key[0])
        except LaunchError as error:
            self._retry(key, name, error)
            return
        with self._lock:
            if not self._closed.is_set():
                self.helpers.append(helper)
                return
        helper.close()

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            helpers, self.helpers = self.helpers, []
        for helper in helpers:
            helper.close()
        self._pool.shutdown()


def _timed(fn, *args):
    started = time.perf_counter()
    return fn(*args), time.perf_counter() - started


def progress_detail(detail: str, search: SplitSearch | None) -> str:
    """*detail* followed by the warnings of *search*."""
    return "; ".join([detail, *(search.warnings if search else ())])


def _warn(warnings: list[str], message: str) -> None:
    logger.warning(message)
    warnings.append(message)


@contextmanager
def helper_search(node_ids: tuple[str, ...]) -> Iterator[SplitSearch | None]:
    """The search over the helpers ``node_ids`` that open; None without helpers.

    A helper that cannot open is skipped with a warning.
    """
    if not node_ids:
        yield None
        return
    search = SplitSearch(_open_helper, len(node_ids))
    try:
        for node_id in node_ids:
            try:
                search.helpers.append(_open_helper(node_id))
            except LaunchError as error:
                _warn(search.warnings, f"oQh search skips a helper: {error}")
        yield search
    finally:
        search.close()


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
