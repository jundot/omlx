# SPDX-License-Identifier: Apache-2.0
import hashlib
import sys
import zipfile

import pytest

from omlx import torch_runtime as runtime_module
from omlx.torch_runtime import TorchRuntime, Wheel


def _wheel(tmp_path, name: str, files: dict[str, str]) -> Wheel:
    path = tmp_path / "wheels" / f"{name}-1.0-py3-none-any.whl"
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
