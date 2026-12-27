# SPDX-License-Identifier: Apache-2.0
"""Runtimes the server downloads on demand.

The macOS app bundle ships no PyTorch. :class:`TorchRuntime` downloads pinned
wheels from PyPI, checks their sha256, unpacks them into
``<base_path>/runtimes/torch-<version>-<python tag>/site-packages`` and, at
startup, appends that folder to ``sys.path``.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag, interpreter_name, interpreter_version, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from ._version import __version__

logger = logging.getLogger(__name__)

TORCH_VERSION = "2.15.0"


@dataclass(frozen=True)
class Wheel:
    """One wheel of a runtime."""

    url: str
    sha256: str
    size: int

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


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

PYPI_JSON = "https://pypi.org/pypi"
CHECK_MODULES = (
    "transformers",
    "mlx_lm",
    "mlx_vlm",
    "omlx.utils.tokenizer",
    "omlx.model_discovery",
    "omlx.patches.mlx_vlm_embedding_gemma2_compat",
    "omlx.server",
)
_CHECK_SCRIPT = (
    "import sys; sys.path[:] = sys.argv[2:]; "
    "[__import__(name) for name in sys.argv[1].split(',')]"
)
_CHECK_TIMEOUT_S = 300

_CHUNK_BYTES = 1 << 20


def _write_json(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    with pending.open("w") as out:
        json.dump(data, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(pending, path)


def _folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


class _Download:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._downloaded = 0
        self._error = ""

    def installing(self) -> bool:
        """Whether a download is running."""
        return self._thread is not None and self._thread.is_alive()

    def _start(self, name: str, work: Callable[[], None]) -> None:
        if self.installing():
            return
        self._downloaded = 0
        self._error = ""
        self._thread = threading.Thread(
            target=self._run, args=(name, work), name=name, daemon=True
        )
        self._thread.start()

    def _run(self, name: str, work: Callable[[], None]) -> None:
        try:
            work()
        except (
            OSError,
            ValueError,
            KeyError,
            zipfile.BadZipFile,
            http.client.HTTPException,
        ) as exc:
            logger.warning("%s failed: %s", name, exc)
            self._error = str(exc)

    def _unpack(self, wheels: Iterable[Wheel], staging: Path) -> None:
        archive = staging.parent / "wheel.zip"
        for wheel in wheels:
            self._download(wheel, archive)
            with zipfile.ZipFile(archive) as wheel_zip:
                wheel_zip.extractall(staging)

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
            raise ValueError(f"{wheel.filename} does not match its sha256")


class TorchRuntime(_Download):
    """Download, remove and activate the PyTorch runtime of one base path."""

    def __init__(self, base_path: Path) -> None:
        super().__init__()
        python = interpreter_name() + interpreter_version()
        self.path = Path(base_path) / "runtimes" / f"torch-{TORCH_VERSION}-{python}"
        self.site_packages = self.path / "site-packages"
        self._marker = self.path / "installed.json"
        self.active = False

    def installed(self) -> bool:
        """Whether a complete runtime is on disk."""
        return self._marker.is_file()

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
        if not self.installed():
            self._start("PyTorch runtime download", self.install)

    def install(self) -> None:
        """Download every wheel, check it and unpack it, then mark the runtime
        complete. Nothing stays on disk when a step fails."""
        tags = _tag_ranks().keys()
        if any(tags.isdisjoint(parse_wheel_filename(w.filename)[3]) for w in WHEELS):
            raise ValueError(
                "The PyTorch runtime download does not run on Python "
                f"{sys.version_info.major}.{sys.version_info.minor}. Install "
                "omlx[transformers] with pip instead."
            )
        runtimes = self.path.parent
        runtimes.mkdir(parents=True, exist_ok=True)
        for stale in runtimes.glob(".torch-*"):
            shutil.rmtree(stale)
        with tempfile.TemporaryDirectory(dir=runtimes, prefix=".torch-") as tmp:
            staging = Path(tmp) / "site-packages"
            self._unpack(WHEELS, staging)
            shutil.rmtree(self.path, ignore_errors=True)
            self.path.mkdir()
            staging.rename(self.site_packages)
        _write_json(
            self._marker,
            {"version": TORCH_VERSION, "size_bytes": _folder_size(self.site_packages)},
        )
        logger.info("PyTorch runtime %s installed in %s", TORCH_VERSION, self.path)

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


def _pypi_json(name: str, version: str | None = None) -> dict:
    project = name if version is None else f"{name}/{version}"
    with urllib.request.urlopen(f"{PYPI_JSON}/{project}/json", timeout=60) as reply:
        return json.load(reply)


def _requirements(release: dict) -> list[Requirement]:
    requirements = [
        Requirement(text) for text in release["info"]["requires_dist"] or []
    ]
    return [r for r in requirements if not r.marker or r.marker.evaluate({"extra": ""})]


@functools.cache
def _tag_ranks() -> dict[Tag, int]:
    return {tag: rank for rank, tag in enumerate(sys_tags())}


def _best_wheel(files: list[dict]) -> Wheel | None:
    ranks = _tag_ranks()
    fitting = [
        (min(ranks.get(tag, len(ranks)) for tag in parse_wheel_filename(name)[3]), f)
        for f in files
        if (name := f["filename"]).endswith(".whl") and not f["yanked"]
    ]
    rank, best = min(fitting, key=lambda pair: pair[0], default=(len(ranks), {}))
    if rank == len(ranks):
        return None
    return Wheel(best["url"], best["digests"]["sha256"], best["size"])


def _best_release(name: str, specifier: SpecifierSet) -> tuple[str, Wheel]:
    releases = _pypi_json(name)["releases"]
    for version in sorted(specifier.filter(releases), key=Version, reverse=True):
        if wheel := _best_wheel(releases[version]):
            return version, wheel
    raise ValueError(f"No {name}{specifier} wheel on PyPI runs on this Mac")


def _installed_version(name: str, path: list[str]) -> str | None:
    found = next(iter(importlib.metadata.distributions(name=name, path=path)), None)
    return None if found is None else found.version


class LatestTransformers(_Download):
    """A transformers release from PyPI used in place of the bundled one."""

    def __init__(self, base_path: Path) -> None:
        super().__init__()
        self.root = Path(base_path) / "runtimes"
        self._boot = self.root / "transformers-boot.json"
        self._download_bytes = 0
        self.active_path: Path | None = None
        self.active_version: str | None = None

    def _folder(self, version: str) -> Path:
        return self.root / f"transformers-{version}"

    def _bundle_path(self) -> list[str]:
        active = self.active_path and str(self.active_path)
        return [entry for entry in sys.path if entry != active]

    def bundled_version(self) -> str | None:
        """The transformers version the app bundle ships."""
        return _installed_version("transformers", self._bundle_path())

    def _bundle_id(self) -> str:
        return f"oMLX {__version__}, transformers {self.bundled_version()}"

    def installed(self) -> dict | None:
        """The newest download, which passed the import check."""
        markers = sorted(
            self.root.glob("transformers-*/installed.json"),
            key=lambda marker: marker.stat().st_mtime,
        )
        return json.loads(markers[-1].read_text()) if markers else None

    def _boot_record(self) -> dict:
        return json.loads(self._boot.read_text()) if self._boot.is_file() else {}

    def status(self) -> dict:
        """State for the admin API: not_installed, installing, installed or error."""
        installed = self.installed() or {}
        state = "not_installed"
        if self.installing():
            state = "installing"
        elif installed:
            state = "installed"
        elif self._error:
            state = "error"
        return {
            "state": state,
            "version": installed.get("version"),
            "packages": installed.get("packages", []),
            "size_bytes": installed.get("size_bytes"),
            "download_bytes": self._download_bytes,
            "downloaded_bytes": self._downloaded,
            "error": self._error,
            "bundled_version": self.bundled_version(),
            "active_version": self.active_version,
            "failure": self._boot_record().get("reason", ""),
        }

    def latest_on_pypi(self) -> dict:
        """The latest stable transformers on PyPI and whether it is newer
        than the bundled one."""
        version = _pypi_json("transformers")["info"]["version"]
        bundled = self.bundled_version()
        return {
            "version": version,
            "newer": bundled is None or Version(version) > Version(bundled),
        }

    def start_install(self, version: str | None = None) -> None:
        """Download ``version``, or the latest stable release, on a
        background thread."""
        self._start("transformers download", functools.partial(self.install, version))

    def _resolve(self, version: str | None) -> tuple[str, list[Wheel], list[str]]:
        release = _pypi_json("transformers", version)
        found = release["info"]["version"]
        bundled = self.bundled_version()
        if bundled is not None and Version(found) < Version(bundled):
            raise ValueError(
                f"transformers {found} is older than the bundled transformers "
                f"{bundled}. oMLX needs {bundled} or newer"
            )
        wheel = _best_wheel(release["urls"])
        if wheel is None:
            raise ValueError(f"transformers {release['info']['version']} has no wheel")
        wheels, added = [wheel], []
        seen = {"transformers"}
        pending = _requirements(release)
        bundle = self._bundle_path()
        while pending:
            requirement = pending.pop()
            name = canonicalize_name(requirement.name)
            if name in seen:
                continue
            seen.add(name)
            have = _installed_version(name, bundle)
            if have and requirement.specifier.contains(have, prereleases=True):
                continue
            found, wheel = _best_release(name, requirement.specifier)
            wheels.append(wheel)
            added.append(f"{name} {found}")
            pending += _requirements(_pypi_json(name, found))
        return release["info"]["version"], wheels, added

    def install(self, version: str | None = None) -> None:
        """Download transformers and the dependencies the bundle does not
        satisfy, check that oMLX imports with them, then mark the download
        complete. Nothing stays on disk when a step fails."""
        self._download_bytes = 0
        version, wheels, packages = self._resolve(version)
        target = self._folder(version)
        if (target / "installed.json").is_file():
            return
        self._download_bytes = sum(wheel.size for wheel in wheels)
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".transformers-") as tmp:
            staging = Path(tmp) / "site-packages"
            self._unpack(wheels, staging)
            error = self._check(staging)
            if error:
                raise ValueError(
                    f"oMLX does not start with transformers {version}: {error}"
                )
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir()
            staging.rename(target / "site-packages")
        _write_json(
            target / "installed.json",
            {
                "version": version,
                "packages": packages,
                "size_bytes": _folder_size(target),
                "bundle": self._bundle_id(),
            },
        )
        self._prune(keep=target)
        self._boot.unlink(missing_ok=True)
        logger.info("transformers %s installed in %s", version, target)

    def _check(self, site_packages: Path) -> str:
        command = [sys.executable, "-I", "-c", _CHECK_SCRIPT, ",".join(CHECK_MODULES)]
        command += [str(site_packages), *self._bundle_path()]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=_CHECK_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"the import did not finish in {_CHECK_TIMEOUT_S} seconds"
        if result.returncode == 0:
            return ""
        lines = result.stderr.strip().splitlines()
        return lines[-1] if lines else f"exit code {result.returncode}"

    def _prune(self, keep: Path | None) -> None:
        active = self.active_path and self.active_path.parent
        for folder in [
            *self.root.glob("transformers-*"),
            *self.root.glob(".transformers-*"),
        ]:
            if folder.is_dir() and folder not in (keep, active):
                shutil.rmtree(folder)

    def remove(self) -> None:
        """Delete every download the server is not using, and the last
        failure."""
        self._prune(keep=None)
        self._boot.unlink(missing_ok=True)

    def _fail(self, reason: str) -> str:
        _write_json(self._boot, {"state": "failed", "reason": reason})
        return reason

    def activate(self, enabled: bool) -> str:
        """Put the downloaded transformers in front of the bundled packages
        when ``enabled``. Returns why the server stays on the bundled
        transformers instead: the previous start with the download did not
        finish, or the download no longer imports with this oMLX build. The
        caller then switches the option off."""
        boot = self._boot_record()
        if boot.get("state") == "pending":
            return self._fail(
                f"oMLX could not start with transformers {boot['version']}, so it "
                f"went back to the bundled transformers {self.bundled_version()}. "
                "Latest transformers is now off. The server log has the error."
            )
        installed = self.installed()
        if installed is None:
            return ""
        folder = self._folder(installed["version"])
        self._prune(keep=folder)
        if not enabled:
            return ""
        if installed["bundle"] != self._bundle_id():
            error = self._check(folder / "site-packages")
            if error:
                shutil.rmtree(folder)
                return self._fail(
                    f"oMLX could not import transformers {installed['version']} "
                    f"after an update ({error}), so it uses the bundled "
                    f"transformers {self.bundled_version()}. Latest transformers "
                    "is now off."
                )
            _write_json(
                folder / "installed.json",
                {**installed, "bundle": self._bundle_id()},
            )
        _write_json(
            self._boot,
            {"state": "pending", "version": installed["version"]},
        )
        self.active_path = folder / "site-packages"
        self.active_version = installed["version"]
        sys.path.insert(0, str(self.active_path))
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous = signal.getsignal(signum)
            signal.signal(signum, functools.partial(self._stop_before_ready, previous))
        atexit.register(self._exit_before_ready)
        return ""

    def _exit_before_ready(self) -> None:
        # Python: sys.last_value is set only when an unhandled exception ends the program.
        if not hasattr(sys, "last_value"):
            self._boot.unlink(missing_ok=True)

    def _stop_before_ready(
        self, previous: Callable | int, signum: int, frame: FrameType | None
    ) -> None:
        self._boot.unlink(missing_ok=True)
        signal.signal(signum, previous)
        signal.raise_signal(signum)

    def finish_boot(self) -> None:
        """Record that the server imported and initialized with the downloaded
        transformers."""
        if self.active_version is not None:
            self._boot.unlink(missing_ok=True)


@functools.cache
def latest_transformers(base_path: Path) -> LatestTransformers:
    """The process-wide latest transformers of ``base_path``."""
    return LatestTransformers(base_path)
