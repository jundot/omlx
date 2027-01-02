# SPDX-License-Identifier: Apache-2.0
"""Exclusive ownership of the prefill helper for one macOS account."""

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class WorkerBusyError(RuntimeError):
    """Another worker owns the helper."""


def _directory() -> Path:
    return Path.home() / ".omlx" / "prefill-helper"


def nonpreemptive() -> bool:
    return (_directory() / "nonpreemptive").is_file()


def _acquire(fd: int, mode: int) -> None:
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise WorkerBusyError("prefill helper: busy") from exc


@contextmanager
def legacy_guard() -> Iterator[None]:
    # Shared locks allow legacy takeover, but not against a protected owner
    # still running after the policy marker was removed.
    directory = _directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        _acquire(lock.fileno(), fcntl.LOCK_SH)
        yield


@contextmanager
def worker_lease() -> Iterator[None]:
    directory = _directory()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Never unlink the lock: contenders must always lock the same inode.
    with (directory / "worker.lock").open("a") as lock:
        _acquire(lock.fileno(), fcntl.LOCK_EX)
        yield
