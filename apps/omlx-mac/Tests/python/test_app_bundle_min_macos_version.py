# SPDX-License-Identifier: Apache-2.0
"""Regression tests for bundle LSMinimumSystemVersion synchronization."""

from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
PACKAGING_BUILD = REPO_ROOT / "packaging" / "build.py"
BUILD_SCRIPT = REPO_ROOT / "apps" / "omlx-mac" / "Scripts" / "build.sh"
PLIST_BUDDY = Path("/usr/libexec/PlistBuddy")


def _write_wheel_dist(site_packages: Path, dist_dir: str, tags: list[str]) -> None:
    dist_info = site_packages / f"{dist_dir}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    lines = [
        "Wheel-Version: 1.0",
        "Generator: setuptools (84.2.1)",
        "Root-Is-Purelib: false",
        *[f"Tag: {tag}" for tag in tags],
    ]
    (dist_info / "WHEEL").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_info_plist(path: Path, min_version: str | None) -> Path:
    data: dict[str, object] = {
        "CFBundleIdentifier": "app.omlx",
        "CFBundleName": "oMLX",
    }
    if min_version is not None:
        data["LSMinimumSystemVersion"] = min_version
    with path.open("wb") as f:
        plistlib.dump(data, f)
    return path


def _sync_min_version(
    info_plist: Path, site_packages: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PACKAGING_BUILD),
            "--sync-min-macos-version",
            str(info_plist),
            str(site_packages),
        ],
        check=False,
        text=True,
        capture_output=True,
    )


def _read_min_system_version(info_plist: Path) -> str:
    if PLIST_BUDDY.is_file():
        return subprocess.check_output(
            [str(PLIST_BUDDY), "-c", "Print :LSMinimumSystemVersion", str(info_plist)],
            text=True,
        ).strip()
    with info_plist.open("rb") as f:
        return str(plistlib.load(f)["LSMinimumSystemVersion"])


@pytest.mark.parametrize(
    ("dists", "plist_min_version", "expected"),
    [
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_26_0_arm64"],
                "mlx_metal-0.32.5": ["py3-none-macosx_26_0_arm64"],
            },
            "15.0",
            "26.0",
        ),
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_15_0_arm64"],
                "mlx_metal-0.32.5": ["py3-none-macosx_15_0_arm64"],
            },
            "15.0",
            "15.0",
        ),
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_15_0_arm64"],
                "mlx_metal-0.32.5": ["py3-none-macosx_26_0_arm64"],
            },
            "15.0",
            "26.0",
        ),
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_14_0_arm64"],
                "mlx_metal-0.32.5": ["py3-none-macosx_14_0_arm64"],
            },
            "15.0",
            "15.0",
        ),
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_15_0_arm64"],
                "mlx_lm-0.30.6": ["py3-none-macosx_26_0_arm64"],
            },
            "15.0",
            "15.0",
        ),
        (
            {
                "mlx-0.32.5": [
                    "cp311-cp311-macosx_15_0_arm64",
                    "cp311-cp311-macosx_26_0_arm64",
                ],
            },
            "15.0",
            "15.0",
        ),
        (
            {
                "mlx-0.32.5": ["py3-none-any", "cp311-cp311-macosx_bad_arm64"],
            },
            "15.0",
            "15.0",
        ),
        (
            {
                "mlx-0.32.5": ["cp311-cp311-macosx_26_0_arm64"],
            },
            None,
            "26.0",
        ),
        (
            {},
            None,
            "15.0",
        ),
    ],
)
def test_sync_min_macos_version_updates_info_plist(
    tmp_path, dists, plist_min_version, expected
):
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    for dist_dir, tags in dists.items():
        _write_wheel_dist(site_packages, dist_dir, tags)
    info_plist = _write_info_plist(tmp_path / "Info.plist", plist_min_version)

    result = _sync_min_version(info_plist, site_packages)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected
    assert _read_min_system_version(info_plist) == expected


def test_build_script_syncs_min_macos_version_before_codesign():
    script = BUILD_SCRIPT.read_text(encoding="utf-8")

    embed_mlx = script.index(
        'ditto "$DONOR_LAYERS/framework-mlx-base" "$PYTHON_DIR/framework-mlx-base"'
    )
    sync_step = script.index("--sync-min-macos-version", embed_mlx)
    final_sign = script.index('codesign --force --sign - "$STAGED_APP"', sync_step)

    assert embed_mlx < sync_step < final_sign
