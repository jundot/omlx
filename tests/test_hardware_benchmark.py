# SPDX-License-Identifier: Apache-2.0
"""Tests for hardware detection functions used in omlx.ai benchmark integration."""

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from omlx.utils.hardware import (
    _OWNER_HASH_ALPHABET,
    compute_owner_hash,
    get_chip_name,
    get_gpu_core_count,
    get_io_platform_uuid,
    get_os_version,
    get_total_memory_bytes,
    parse_chip_info,
)


class TestParseChipInfo:
    def test_m4_pro(self):
        assert parse_chip_info("Apple M4 Pro") == ("M4", "Pro")

    def test_m3_max(self):
        assert parse_chip_info("Apple M3 Max") == ("M3", "Max")

    def test_m2_ultra(self):
        assert parse_chip_info("Apple M2 Ultra") == ("M2", "Ultra")

    def test_m1_base(self):
        assert parse_chip_info("Apple M1") == ("M1", "")

    def test_m4_base(self):
        assert parse_chip_info("Apple M4") == ("M4", "")

    def test_m5_pro(self):
        assert parse_chip_info("Apple M5 Pro") == ("M5", "Pro")

    def test_fallback(self):
        # Detection failure must not mislabel the machine as M1 (#6034).
        assert parse_chip_info("Apple Silicon") == ("Unknown", "")

    def test_empty_string(self):
        assert parse_chip_info("") == ("Unknown", "")


class TestSystemToolsUseAbsolutePath:
    """System tools must be invoked by absolute path.

    They live in /usr/sbin, which is not on PATH in some headless launchd
    contexts (e.g. `brew services`). A bare name would raise FileNotFoundError
    there and silently degrade detection (chip -> M1). See issue #1322.
    """

    def _cmd_of(self, mock_run):
        return mock_run.call_args[0][0]

    def test_get_chip_name_absolute_path(self):
        with patch("omlx.utils.hardware.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="Apple M4 Pro\n")
            assert get_chip_name() == "Apple M4 Pro"
            assert self._cmd_of(mock_run)[0] == "/usr/sbin/sysctl"

    def test_get_total_memory_absolute_path(self):
        with patch("omlx.utils.hardware.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="68719476736\n")
            assert get_total_memory_bytes() == 68719476736
            assert self._cmd_of(mock_run)[0] == "/usr/sbin/sysctl"

    def test_get_gpu_core_count_absolute_path(self):
        with patch("omlx.utils.hardware.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="      Total Number of Cores: 40\n"
            )
            assert get_gpu_core_count() == 40
            assert self._cmd_of(mock_run)[0] == "/usr/sbin/system_profiler"

    def test_get_io_platform_uuid_absolute_path(self):
        with patch("omlx.utils.hardware.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout='    "IOPlatformUUID" = "ABC-123"\n'
            )
            assert get_io_platform_uuid() == "ABC-123"
            assert self._cmd_of(mock_run)[0] == "/usr/sbin/ioreg"

    def test_chip_name_falls_back_when_tool_missing(self):
        # Simulates /usr/sbin not on PATH (FileNotFoundError) — every tool is
        # gone, so detection gives up and must not report a specific chip.
        with patch("omlx.utils.hardware.subprocess.run", side_effect=FileNotFoundError):
            assert get_chip_name() == "Apple Silicon"
            assert parse_chip_info(get_chip_name()) == ("Unknown", "")

    def test_chip_name_falls_back_to_system_profiler(self):
        # brand_string absent (VM guest, newer macOS): the SPHardwareDataType
        # "Chip:" line still names the silicon.
        profiler_output = (
            "Hardware:\n\n    Hardware Overview:\n\n"
            "      Model Name: Mac Studio\n"
            "      Chip: Apple M5 Ultra\n"
        )

        def fake_run(cmd, **kwargs):
            if cmd[0] == "/usr/sbin/sysctl":
                raise subprocess.CalledProcessError(1, cmd)
            return MagicMock(stdout=profiler_output)

        with patch("omlx.utils.hardware.subprocess.run", side_effect=fake_run):
            assert get_chip_name() == "Apple M5 Ultra"
            assert parse_chip_info(get_chip_name()) == ("M5", "Ultra")


class TestComputeOwnerHash:
    def test_deterministic(self):
        h1 = compute_owner_hash("UUID-123", "M4", 12, 64)
        h2 = compute_owner_hash("UUID-123", "M4", 12, 64)
        assert h1 == h2

    def test_different_inputs_differ(self):
        h1 = compute_owner_hash("UUID-123", "M4", 12, 64)
        h2 = compute_owner_hash("UUID-456", "M4", 12, 64)
        assert h1 != h2

    def test_format(self):
        h = compute_owner_hash("test-uuid", "M4", 16, 128)
        # SHA-256 hex = 64 chars + 1 verify char = 65
        assert len(h) == 65
        # Last char should be in alphabet
        assert h[-1] in _OWNER_HASH_ALPHABET
        # Hash body should be hex
        assert all(c in "0123456789abcdef" for c in h[:-1])

    def test_verify_char_correct(self):
        h = compute_owner_hash("test-uuid", "M3", 10, 32)
        body = h[:-1]
        verify = h[-1]
        expected_sum = sum(ord(c) for c in body)
        expected_char = _OWNER_HASH_ALPHABET[expected_sum % 36]
        assert verify == expected_char

    def test_none_gpu_cores(self):
        # Should not crash with None gpu_cores
        h = compute_owner_hash("test-uuid", "M1", None, 8)
        assert len(h) == 65


class TestGetOsVersion:
    def test_returns_string(self):
        result = get_os_version()
        assert isinstance(result, str)
        assert result.startswith("macOS")
