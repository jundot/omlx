# SPDX-License-Identifier: Apache-2.0
"""Regression tests for deterministic dependencies in the macOS app bundle."""

import hashlib
import importlib.util
import shutil
import zipfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]


def _load_build_module():
    spec = importlib.util.spec_from_file_location(
        "omlx_packaging_build", _REPO / "packaging" / "build.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paroquant_bundle_pin_comes_from_pyproject():
    build = _load_build_module()
    assert build._paroquant_version() == "0.1.16"


@pytest.mark.parametrize(
    ("requirements", "expected"),
    [
        (
            [
                "paroquant==0.1.15; python_version < '3.11'",
                "paroquant[mlx] == 0.1.16; python_version >= '3.11'",
            ],
            "0.1.16",
        ),
        (
            [
                "paroquant==0.1.15; python_full_version < '3.11.10'",
                "paroquant==0.1.16; python_full_version >= '3.11.10'",
            ],
            "0.1.16",
        ),
        (["other==1", "ParoQuant==0.1.17"], "0.1.17"),
    ],
)
def test_paroquant_pin_selects_the_bundle_python_marker(
    monkeypatch, requirements, expected
):
    build = _load_build_module()
    monkeypatch.setattr(
        build, "_read_pyproject_requirements", lambda: {"paroquant": requirements}
    )
    assert build._paroquant_version() == expected


def test_paroquant_pin_does_not_inherit_host_release_markers(monkeypatch):
    build = _load_build_module()
    monkeypatch.setattr(
        build,
        "_read_pyproject_requirements",
        lambda: {
            "paroquant": [
                "paroquant==0.1.15; platform_release == 'host-kernel'",
                "paroquant==0.1.16; platform_release == ''",
            ]
        },
    )
    assert build._paroquant_version() == "0.1.16"


@pytest.mark.parametrize(
    "requirements",
    [
        [],
        ["paroquant>=0.1.16"],
        ["paroquant==0.1.16", "paroquant==0.1.17"],
        ["paroquant @ https://example.invalid/paroquant.whl"],
    ],
)
def test_paroquant_pin_rejects_ambiguous_or_non_exact_requirements(
    monkeypatch, requirements
):
    build = _load_build_module()
    monkeypatch.setattr(
        build, "_read_pyproject_requirements", lambda: {"paroquant": requirements}
    )
    with pytest.raises(RuntimeError, match="paroquant"):
        build._paroquant_version()


def test_spacy_wheel_digest_is_required_before_extraction(tmp_path):
    build = _load_build_module()
    wheel = tmp_path / "model.whl"
    wheel.write_bytes(b"controlled wheel bytes")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()

    build._verify_sha256(wheel, digest, "test wheel")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        build._verify_sha256(wheel, "0" * 64, "test wheel")


def test_spacy_release_wheel_digest_is_pinned():
    build = _load_build_module()
    assert build._SPACY_MODEL_URL.endswith(
        "/en_core_web_sm-3.8.0-py3-none-any.whl"
    )
    assert build._SPACY_MODEL_SHA256 == (
        "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
    )


def _spacy_install_fixture(tmp_path, monkeypatch):
    build = _load_build_module()
    export = tmp_path / "export"
    site = export / "framework-mlx-base/lib/python3.11/site-packages"
    site.mkdir(parents=True)
    source_wheel = tmp_path / "source.whl"
    with zipfile.ZipFile(source_wheel, "w") as wheel:
        wheel.writestr("en_core_web_sm/__init__.py", "__version__ = '3.8.0'\n")
        wheel.writestr("en_core_web_sm-3.8.0.dist-info/METADATA", "Version: 3.8.0\n")
    monkeypatch.setattr(build, "SCRIPT_DIR", tmp_path)
    monkeypatch.setattr(
        build,
        "_SPACY_MODEL_SHA256",
        hashlib.sha256(source_wheel.read_bytes()).hexdigest(),
    )

    def copy_wheel(_url, destination):
        shutil.copyfile(source_wheel, destination)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlretrieve", copy_wheel)
    return build, export, site


def test_spacy_install_is_complete_before_it_is_visible(tmp_path, monkeypatch):
    build, export, site = _spacy_install_fixture(tmp_path, monkeypatch)
    build._install_spacy_model(export)
    assert (site / "en_core_web_sm/__init__.py").is_file()
    assert (site / "en_core_web_sm-3.8.0.dist-info/METADATA").is_file()
    assert not list(site.glob(".en_core_web_sm-staging-*"))


def test_spacy_existing_partial_install_is_replaced(tmp_path, monkeypatch):
    build, export, site = _spacy_install_fixture(tmp_path, monkeypatch)
    partial = site / "en_core_web_sm-3.8.0.dist-info"
    partial.mkdir()
    (partial / "partial").write_text("interrupted")

    build._install_spacy_model(export)

    assert (site / "en_core_web_sm/__init__.py").is_file()
    assert (partial / "METADATA").is_file()
    assert not (partial / "partial").exists()


def test_spacy_package_and_empty_metadata_are_not_treated_as_complete(
    tmp_path, monkeypatch
):
    build, export, site = _spacy_install_fixture(tmp_path, monkeypatch)
    package = site / "en_core_web_sm"
    package.mkdir()
    (package / "partial").write_text("interrupted")
    dist_info = site / "en_core_web_sm-3.8.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("")

    build._install_spacy_model(export)

    assert (package / "__init__.py").is_file()
    assert (dist_info / "METADATA").read_text() == "Version: 3.8.0\n"
    assert not (package / "partial").exists()


def test_spacy_interrupted_extract_leaves_no_partial_install(tmp_path, monkeypatch):
    build, export, site = _spacy_install_fixture(tmp_path, monkeypatch)

    def partial_extract(_self, destination):
        package = Path(destination) / "en_core_web_sm"
        package.mkdir()
        (package / "partial").write_text("incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "extractall", partial_extract)
    with pytest.raises(OSError, match="disk full"):
        build._install_spacy_model(export)
    assert not (site / "en_core_web_sm").exists()
    assert not (site / "en_core_web_sm-3.8.0.dist-info").exists()
    assert not list(site.glob(".en_core_web_sm-staging-*"))
