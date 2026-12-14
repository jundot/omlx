# SPDX-License-Identifier: Apache-2.0
"""Tests for logging configuration filters."""

import logging
import subprocess
import sys

from omlx.logging_config import (
    AdminStatsAccessFilter,
    console_log_level,
    is_console_handler,
)


class TestAdminStatsAccessFilter:
    """Tests for the admin polling access log filter."""

    def setup_method(self):
        self.filter = AdminStatsAccessFilter()

    def _make_record(self, msg: str) -> logging.LogRecord:
        return logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg=msg,
            args=(),
            exc_info=None,
        )

    def test_suppresses_admin_stats(self):
        record = self._make_record('127.0.0.1 - "GET /admin/api/stats HTTP/1.1" 200')
        assert self.filter.filter(record) is False

    def test_suppresses_admin_stats_with_params(self):
        record = self._make_record(
            '127.0.0.1 - "GET /admin/api/stats?scope=alltime HTTP/1.1" 200'
        )
        assert self.filter.filter(record) is False

    def test_suppresses_admin_activity(self):
        record = self._make_record('127.0.0.1 - "GET /admin/api/activity HTTP/1.1" 200')
        assert self.filter.filter(record) is False

    def test_suppresses_admin_login(self):
        record = self._make_record(
            '127.0.0.1 - "POST /admin/api/login HTTP/1.1" 200'
        )
        assert self.filter.filter(record) is False

    def test_allows_other_requests(self):
        record = self._make_record('127.0.0.1 - "GET /v1/models HTTP/1.1" 200')
        assert self.filter.filter(record) is True

    def test_allows_health_check(self):
        record = self._make_record('127.0.0.1 - "GET /health HTTP/1.1" 200')
        assert self.filter.filter(record) is True

    def test_allows_chat_completions(self):
        record = self._make_record(
            '127.0.0.1 - "POST /v1/chat/completions HTTP/1.1" 200'
        )
        assert self.filter.filter(record) is True


def test_supervised_console_keeps_warnings_only(monkeypatch, tmp_path):
    monkeypatch.delenv("OMLX_SUPERVISED", raising=False)
    assert console_log_level(logging.DEBUG) == logging.DEBUG

    monkeypatch.setenv("OMLX_SUPERVISED", "launchd")
    assert console_log_level(logging.DEBUG) == logging.WARNING
    assert console_log_level(logging.ERROR) == logging.ERROR

    file_handler = logging.FileHandler(tmp_path / "server.log", delay=True)
    assert is_console_handler(logging.StreamHandler())
    assert not is_console_handler(file_handler)


def test_unwatched_output_is_discarded():
    script = (
        "import os\n"
        "from omlx.logging_config import discard_unwatched_output\n"
        "print('banner')\n"
        "discard_unwatched_output()\n"
        "print('prompt text', flush=True)\n"
        "os.write(2, b'native prompt text')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0
    assert result.stdout == "banner\n"
    assert result.stderr == ""
