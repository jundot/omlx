# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import shutil
import signal
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi import HTTPException

from omlx import torch_runtime as runtime_module
from omlx.admin import routes as admin_routes
from omlx.cli import _activate_runtimes
from omlx.settings import GlobalSettings
from omlx.torch_runtime import (
    LatestTransformers,
    TorchRuntime,
    Wheel,
    latest_transformers,
)


def _wheel(
    tmp_path, name: str, files: dict[str, str], version="1.0", tag="py3-none-any"
) -> Wheel:
    path = tmp_path / "wheels" / f"{name}-{version}-{tag}.whl"
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for member, text in files.items():
            archive.writestr(member, text)
    data = path.read_bytes()
    return Wheel(path.as_uri(), hashlib.sha256(data).hexdigest(), len(data))


@pytest.fixture
def wheels(tmp_path, monkeypatch):
    pinned = (
        _wheel(tmp_path, "torch", {"torch/__init__.py": "__version__ = '9'\n"}),
        _wheel(tmp_path, "sympy", {"sympy/__init__.py": ""}),
    )
    monkeypatch.setattr(runtime_module, "WHEELS", pinned)
    return pinned


@pytest.fixture
def pypi(tmp_path, monkeypatch):
    index = tmp_path / "pypi"
    monkeypatch.setattr(runtime_module, "PYPI_JSON", index.as_uri())
    monkeypatch.setattr(runtime_module, "CHECK_MODULES", ("transformers",))

    def publish(name, version, files, requires=(), tag="py3-none-any", sha=None):
        wheel = _wheel(tmp_path, name, files, version, tag)
        file = {
            "filename": wheel.url.rsplit("/", 1)[-1],
            "url": wheel.url,
            "digests": {"sha256": sha or wheel.sha256},
            "size": wheel.size,
            "yanked": False,
        }
        release = index / name / version / "json"
        release.parent.mkdir(parents=True)
        info = {"version": version, "requires_dist": list(requires) or None}
        release.write_text(json.dumps({"info": info, "urls": [file]}))
        project = index / name / "json"
        data = json.loads(project.read_text()) if project.exists() else {}
        data.setdefault("releases", {})[version] = [file]
        if version == max(data["releases"], key=float):
            data.update(info=info, urls=[file])
        project.write_text(json.dumps(data))

    return publish


@pytest.fixture(autouse=True)
def restore_process_state(monkeypatch):
    saved = {
        signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def test_install_unpacks_every_wheel_and_remove_deletes_it(tmp_path, wheels):
    runtime = TorchRuntime(tmp_path / "base")

    runtime.install()

    assert (runtime.site_packages / "torch" / "__init__.py").is_file()
    assert (runtime.site_packages / "sympy" / "__init__.py").is_file()
    status = runtime.status()
    assert status["state"] == "installed"
    assert status["downloaded_bytes"] == sum(w.size for w in wheels)
    assert status["size_bytes"] == len("__version__ = '9'\n")
    assert [p.name for p in runtime.path.parent.iterdir()] == [runtime.path.name]

    runtime.remove()

    assert not runtime.path.exists()
    assert runtime.status()["state"] == "not_installed"


def test_checksum_mismatch_leaves_nothing_behind(tmp_path, wheels, monkeypatch):
    bad = Wheel(wheels[1].url, "0" * 64, wheels[1].size)
    monkeypatch.setattr(runtime_module, "WHEELS", (wheels[0], bad))
    runtime = TorchRuntime(tmp_path / "base")

    runtime.start_install()
    runtime._thread.join()

    status = runtime.status()
    assert status["state"] == "error"
    assert "sympy-1.0-py3-none-any.whl does not match" in status["error"]
    assert list(runtime.path.parent.iterdir()) == []


def test_download_built_for_another_python_is_refused(tmp_path, monkeypatch):
    files = {"torch/__init__.py": ""}
    torch = _wheel(tmp_path, "torch", files, tag="cp310-cp310-macosx_14_0_arm64")
    monkeypatch.setattr(runtime_module, "WHEELS", (torch,))
    runtime = TorchRuntime(tmp_path / "base")

    runtime.start_install()
    runtime._thread.join()

    status = runtime.status()
    assert status["state"] == "error"
    assert "Install omlx[transformers] with pip instead" in status["error"]
    assert not (tmp_path / "base").exists()


def test_runtime_of_another_python_is_not_activated(tmp_path, wheels, monkeypatch):
    TorchRuntime(tmp_path / "base").install()
    monkeypatch.setattr(runtime_module, "interpreter_version", lambda: "399")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(sys, "path", [str(tmp_path / "empty")])

    runtime = TorchRuntime(tmp_path / "base")

    assert not runtime.activate()
    assert runtime.status()["state"] == "not_installed"


def test_activate_appends_once_and_defers_to_an_importable_torch(
    tmp_path, wheels, monkeypatch
):
    runtime = TorchRuntime(tmp_path / "base")
    assert not runtime.activate()
    runtime.install()
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    other = tmp_path / "other"
    (other / "torch").mkdir(parents=True)
    (other / "torch" / "__init__.py").write_text("")
    monkeypatch.setattr(sys, "path", [str(other)])

    assert not runtime.activate()
    assert sys.path == [str(other)]

    monkeypatch.setattr(sys, "path", [str(tmp_path / "empty")])
    assert runtime.activate()
    assert not runtime.activate()
    assert sys.path == [str(tmp_path / "empty"), str(runtime.site_packages)]
    assert runtime.status()["active"]


def test_latest_transformers_downloads_only_what_the_bundle_lacks(tmp_path, pypi):
    pypi(
        "transformers",
        "9.0",
        {"transformers/__init__.py": ""},
        requires=["numpy>=1", "pyyaml>=999", "fakedep<2", 'torch>=9; extra == "torch"'],
    )
    pypi("pyyaml", "999.0", {"yaml999/__init__.py": ""})
    pypi("fakedep", "1.5", {"fakedep/__init__.py": ""}, requires=["subdep"])
    pypi("fakedep", "2.0", {"fakedep2/__init__.py": ""})
    pypi("subdep", "0.9", {"subdep/__init__.py": ""})
    pypi("subdep", "1.0", {"subdep10/__init__.py": ""}, tag="cp311-cp311-win_amd64")
    latest = LatestTransformers(tmp_path / "base")

    latest.install()

    status = latest.status()
    assert (status["state"], status["version"]) == ("installed", "9.0")
    assert sorted(status["packages"]) == ["fakedep 1.5", "pyyaml 999.0", "subdep 0.9"]
    site = latest.root / "transformers-9.0" / "site-packages"
    assert sorted(p.name for p in site.iterdir()) == [
        "fakedep",
        "subdep",
        "transformers",
        "yaml999",
    ]


@pytest.mark.parametrize(
    "version, init, sha, error",
    [
        ("9.0", "", "0" * 64, "does not match its sha256"),
        (
            "9.0",
            "raise RuntimeError('broken build')",
            None,
            "RuntimeError: broken build",
        ),
        ("1.0", "", None, "1.0 is older than the bundled transformers"),
    ],
)
async def test_failed_download_or_import_check_leaves_nothing_to_turn_on(
    tmp_path, pypi, monkeypatch, version, init, sha, error
):
    pypi("transformers", version, {"transformers/__init__.py": init}, sha=sha)
    settings = GlobalSettings(base_path=tmp_path / "base")
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    latest = latest_transformers(settings.base_path)

    latest.start_install()
    latest._thread.join()

    status = latest.status()
    assert status["state"] == "error"
    assert error in status["error"]
    assert list(latest.root.glob("*")) == []
    switch = admin_routes.GlobalSettingsRequest(latest_transformers_enabled=True)
    with pytest.raises(HTTPException, match="passes the import check"):
        await admin_routes.update_global_settings(request=switch, is_admin=True)


def test_latest_goes_before_the_bundle_and_pytorch_after_it(
    tmp_path, pypi, wheels, monkeypatch
):
    pypi("transformers", "9.0", {"transformers/__init__.py": ""})
    settings = GlobalSettings(base_path=tmp_path / "base")
    LatestTransformers(settings.base_path).install()
    TorchRuntime(settings.base_path).install()
    settings.integrations.latest_transformers_enabled = True
    settings.integrations.transformers_engine_enabled = True
    bundle = [str(tmp_path / "bundle")]
    monkeypatch.setattr(sys, "path", list(bundle))
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    _activate_runtimes(settings)

    latest = latest_transformers(settings.base_path)
    torch = runtime_module.torch_runtime(settings.base_path)
    assert sys.path == [str(latest.active_path), *bundle, str(torch.site_packages)]
    assert latest.active_version == "9.0"


def test_download_that_no_longer_imports_after_an_update_is_dropped(
    tmp_path, pypi, monkeypatch
):
    pypi("transformers", "9.0", {"transformers/__init__.py": ""})
    latest = LatestTransformers(tmp_path / "base")
    latest.install()
    site = latest.root / "transformers-9.0" / "site-packages"
    (site / "transformers" / "__init__.py").write_text("raise ImportError('too old')")
    monkeypatch.setattr(runtime_module, "__version__", "99.0")

    reason = latest.activate(True)

    assert "after an update (ImportError: too old)" in reason
    assert not site.parent.exists()
    assert str(site) not in sys.path
    assert latest.status()["failure"] == reason


def test_start_that_did_not_finish_switches_latest_off_with_the_reason(tmp_path, pypi):
    pypi("transformers", "9.0", {"transformers/__init__.py": ""})
    base = tmp_path / "base"
    LatestTransformers(base).install()
    saved = {"integrations": {"latest_transformers_enabled": True}, "custom": 1}
    (base / "settings.json").write_text(json.dumps(saved))
    crashed = LatestTransformers(base)
    assert crashed.activate(True) == ""
    bundle = sys.path[1:]

    settings = GlobalSettings.load(base_path=str(base))
    reason = _activate_runtimes(settings)

    assert reason.startswith("oMLX could not start with transformers 9.0")
    assert sys.path[1:] == bundle
    assert not settings.integrations.latest_transformers_enabled
    saved["integrations"]["latest_transformers_enabled"] = False
    assert json.loads((base / "settings.json").read_text()) == saved
    assert LatestTransformers(base).status()["failure"] == reason

    retried = LatestTransformers(base)
    assert retried.activate(True) == ""
    retried.finish_boot()
    assert LatestTransformers(base).activate(True) == ""
    assert LatestTransformers(base).status()["failure"] == ""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_stop_before_the_server_is_ready_is_not_a_failure(tmp_path, pypi, signum):
    pypi("transformers", "9.0", {"transformers/__init__.py": ""})
    base = tmp_path / "base"
    LatestTransformers(base).install()
    script = (
        "import os, sys, time; from pathlib import Path; "
        "from omlx.torch_runtime import LatestTransformers; "
        "LatestTransformers(Path(sys.argv[1])).activate(True); "
        "os.kill(os.getpid(), int(sys.argv[2])); time.sleep(30)"
    )

    stopped = subprocess.run(
        [sys.executable, "-c", script, str(base), str(int(signum))],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        timeout=60,
    )

    assert stopped.returncode == -signum
    assert LatestTransformers(base).activate(True) == ""


@pytest.mark.parametrize(
    "case, reverted",
    [("port_in_use", False), ("invalid_port", False), ("import_error", True)],
)
def test_only_a_start_that_dies_importing_transformers_switches_it_off(
    tmp_path, pypi, case, reverted
):
    pypi("transformers", "9.0", {"transformers/__init__.py": ""})
    base = tmp_path / "base"
    LatestTransformers(base).install()
    package = base / "runtimes" / "transformers-9.0" / "site-packages" / "transformers"
    if reverted:
        (package / "__init__.py").write_text("raise RuntimeError('broken')")
    else:
        shutil.rmtree(package)
    saved = {"integrations": {"latest_transformers_enabled": True}}
    (base / "settings.json").write_text(json.dumps(saved))
    listener = socket.create_server(("127.0.0.1", 0))
    port = 70000 if case == "invalid_port" else listener.getsockname()[1]
    if case == "import_error":
        listener.close()

    with listener:
        subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--base-path", str(base)]
            + ["--host", "127.0.0.1", "--port", str(port)],
            cwd=Path(__file__).parents[1],
            capture_output=True,
            timeout=120,
        )

    failure = LatestTransformers(base).activate(True)
    assert failure.startswith("oMLX could not start with transformers 9.0") is reverted
