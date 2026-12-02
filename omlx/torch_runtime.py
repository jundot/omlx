# SPDX-License-Identifier: Apache-2.0
"""The PyTorch runtime the Transformers engine downloads on demand.

The macOS app bundle ships no PyTorch. This module downloads pinned wheels
from PyPI, checks their sha256, unpacks them into
``<base_path>/runtimes/torch-<version>-cp311/site-packages`` and, at startup,
appends that folder to ``sys.path``.
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

TORCH_VERSION = "2.15.0"


@dataclass(frozen=True)
class Wheel:
    """One pinned wheel of the runtime."""

    url: str
    sha256: str
    size: int


_PYPI = "https://files.pythonhosted.org/packages"
# PyTorch: also requires filelock, fsspec, jinja2, setuptools and typing-extensions, which the app bundle ships.
WHEELS = (
    Wheel(
        f"{_PYPI}/2d/a5/fa947e2bbb072933f8c0ad5e02bd11126bcfc2b624fe234ac29a7b63600c/"
        f"torch-{TORCH_VERSION}-cp311-cp311-macosx_14_0_arm64.whl",
        "e808b63d616a43b326e1a5677d45a2e5babe7a8ce27edb03ddb48e7dd9b6d663",
        138527954,
    ),
    Wheel(
        f"{_PYPI}/a2/09/77d55d46fd61b4a135c444fc97158ef34a095e5681d0a6c10b75bf356191/"
        "sympy-1.14.0-py3-none-any.whl",
        "e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5",
        6299353,
    ),
    Wheel(
        f"{_PYPI}/43/e3/7d92a15f894aa0c9c4b49b8ee9ac9850d6e63b03c9c32c0367a13ae62209/"
        "mpmath-1.3.0-py3-none-any.whl",
        "a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c",
        536198,
    ),
    Wheel(
        f"{_PYPI}/9e/c9/b2622292ea83fbb4ec318f5b9ab867d0a28ab43c5717bb85b0a5f6b3b0a4/"
        "networkx-3.6.1-py3-none-any.whl",
        "d47fbf302e7d9cbbb9e2555a0d267983d2aa476bac30e90dfbe5669bd57f3762",
        2068504,
    ),
)

_CHUNK_BYTES = 1 << 20


class TorchRuntime:
    """Download, remove and activate the PyTorch runtime of one base path."""

    def __init__(self, base_path: Path) -> None:
        self.path = Path(base_path) / "runtimes" / f"torch-{TORCH_VERSION}-cp311"
        self.site_packages = self.path / "site-packages"
        self._marker = self.path / "installed.json"
        self._thread: threading.Thread | None = None
        self._downloaded = 0
        self._error = ""
        self.active = False

    def installed(self) -> bool:
        """Whether a complete runtime is on disk."""
        return self._marker.is_file()

    def installing(self) -> bool:
        """Whether a download is running."""
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        """State for the admin API: not_installed, installing, installed or error."""
        status = {
            "state": "not_installed",
            "version": TORCH_VERSION,
            "download_bytes": sum(wheel.size for wheel in WHEELS),
            "downloaded_bytes": self._downloaded,
            "size_bytes": None,
            "error": self._error,
            "active": self.active,
        }
        if self.installing():
            status["state"] = "installing"
        elif self.installed():
            status["state"] = "installed"
            status["size_bytes"] = json.loads(self._marker.read_text())["size_bytes"]
        elif self._error:
            status["state"] = "error"
        return status

    def start_install(self) -> None:
        """Download and unpack the runtime on a background thread."""
        if self.installing() or self.installed():
            return
        self._downloaded = 0
        self._error = ""
        self._thread = threading.Thread(
            target=self._install_in_background,
            name="torch-runtime-install",
            daemon=True,
        )
        self._thread.start()

    def _install_in_background(self) -> None:
        try:
            self.install()
        except (
            OSError,
            ValueError,
            zipfile.BadZipFile,
            http.client.HTTPException,
        ) as exc:
            logger.warning("PyTorch runtime download failed: %s", exc)
            self._error = str(exc)

    def install(self) -> None:
        """Download every wheel, check it and unpack it, then mark the runtime
        complete. Nothing stays on disk when a step fails."""
        runtimes = self.path.parent
        runtimes.mkdir(parents=True, exist_ok=True)
        for stale in runtimes.glob(".torch-*"):
            shutil.rmtree(stale)
        with tempfile.TemporaryDirectory(dir=runtimes, prefix=".torch-") as tmp:
            staging = Path(tmp) / "site-packages"
            archive = Path(tmp) / "wheel.zip"
            for wheel in WHEELS:
                self._download(wheel, archive)
                with zipfile.ZipFile(archive) as wheel_zip:
                    wheel_zip.extractall(staging)
            shutil.rmtree(self.path, ignore_errors=True)
            self.path.mkdir()
            staging.rename(self.site_packages)
        size = sum(
            f.stat().st_size for f in self.site_packages.rglob("*") if f.is_file()
        )
        pending = self._marker.with_suffix(".tmp")
        pending.write_text(json.dumps({"version": TORCH_VERSION, "size_bytes": size}))
        os.replace(pending, self._marker)
        logger.info("PyTorch runtime %s installed in %s", TORCH_VERSION, self.path)

    def _download(self, wheel: Wheel, target: Path) -> None:
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(wheel.url, timeout=60) as response,
            target.open("wb") as out,
        ):
            while chunk := response.read(_CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
                self._downloaded += len(chunk)
        if digest.hexdigest() != wheel.sha256:
            name = wheel.url.rsplit("/", 1)[-1]
            raise ValueError(f"{name} does not match its pinned sha256")

    def remove(self) -> None:
        """Delete the runtime folder."""
        self._marker.unlink(missing_ok=True)
        shutil.rmtree(self.path, ignore_errors=True)

    def activate(self) -> bool:
        """Append the runtime to ``sys.path`` when it is installed and no
        other PyTorch is importable. Returns whether it did."""
        if not self.installed() or importlib.util.find_spec("torch") is not None:
            return False
        sys.path.append(str(self.site_packages))
        self.active = True
        return True


@functools.cache
def torch_runtime(base_path: Path) -> TorchRuntime:
    """The process-wide runtime of ``base_path``."""
    return TorchRuntime(base_path)
