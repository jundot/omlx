# SPDX-License-Identifier: Apache-2.0
"""A helper must reject a second worker before it starts loading a model."""

import io
import multiprocessing
import os
from unittest.mock import Mock

import pytest


@pytest.fixture
def lease(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    from omlx.prefill_helper.lease import worker_lease

    return worker_lease


def _worker(expect_busy, crash):
    from omlx.prefill_helper.lease import worker_lease

    if expect_busy:
        with pytest.raises(RuntimeError, match="busy"), worker_lease():
            pytest.fail("competing worker reached model loading")
    else:
        with worker_lease():
            if crash:
                os._exit(17)  # Skip context manager cleanup.


def _run_worker(*, expect_busy=False, crash=False):
    ctx = multiprocessing.get_context("spawn")
    child = ctx.Process(target=_worker, args=(expect_busy, crash))
    child.start()
    try:
        child.join(timeout=10)
        assert child.exitcode == (17 if crash else 0)
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def test_worker_lease_is_non_preemptive(lease):
    with lease():
        _run_worker(expect_busy=True)
        # A rejected contender must not remove the owner's lock.
        _run_worker(expect_busy=True)
    _run_worker()


def test_worker_lease_survives_owner_crash(lease):
    _run_worker(crash=True)
    with lease():
        pass


def test_worker_lease_released_on_load_error(lease):
    with pytest.raises(ValueError, match="load failed"), lease():
        raise ValueError("load failed")
    _run_worker()


def test_nonpreemptive_worker_rejects_before_device_setup(
    tmp_path, monkeypatch, capsys
):
    from omlx.prefill_helper import worker
    from omlx.prefill_helper.lease import worker_lease

    monkeypatch.setenv("HOME", str(tmp_path))
    flag = tmp_path / ".omlx" / "prefill-helper" / "nonpreemptive"
    flag.parent.mkdir(parents=True)
    flag.touch()
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO("token\ntoken\ntoken\n"))
    monkeypatch.setattr(worker, "adapter_for", lambda _: object())
    argv = [
        "--model",
        "tiny",
        "--model-type",
        "test",
        "--layers",
        "1",
        "--bind",
        "127.0.0.1",
    ]

    class DeviceReachedError(Exception):
        pass

    device = Mock(side_effect=DeviceReachedError)
    kill = Mock(side_effect=AssertionError("unexpected takeover"))
    monkeypatch.setattr(worker.mx, "device_info", device)
    monkeypatch.setattr(worker.os, "kill", kill)
    with worker_lease():
        assert worker.main(argv) == 1
        assert "busy" in capsys.readouterr().err.lower()
        flag.unlink()
        assert worker.main(argv) == 1
        flag.touch()
        device.assert_not_called()
        kill.assert_not_called()

    with pytest.raises(DeviceReachedError):
        worker.main(argv)
