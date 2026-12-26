# SPDX-License-Identifier: Apache-2.0

import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGING_BUILD = Path(__file__).resolve().parents[4] / "packaging" / "build.py"


@pytest.mark.parametrize(
    ("tag", "expected"),
    [("26_0", "26.0"), ("15_0", "15.0"), ("14_0", "15.0")],
)
def test_sync_min_macos_version(tmp_path, tag, expected):
    for dist, wheel_tag in (
        ("mlx-0.32.5", f"cp311-cp311-macosx_{tag}_arm64"),
        ("mlx_metal-0.32.5", f"py3-none-macosx_{tag}_arm64"),
    ):
        dist_info = tmp_path / f"{dist}.dist-info"
        dist_info.mkdir()
        (dist_info / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: {wheel_tag}\n")
    info_plist = tmp_path / "Info.plist"
    info_plist.write_bytes(plistlib.dumps({"LSMinimumSystemVersion": "15.0"}))

    result = subprocess.run(
        [
            sys.executable,
            str(PACKAGING_BUILD),
            "--sync-min-macos-version",
            str(info_plist),
            str(tmp_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert result.stdout.strip() == expected
    assert plistlib.loads(info_plist.read_bytes())["LSMinimumSystemVersion"] == expected
