# SPDX-License-Identifier: Apache-2.0
"""TLS path settings through the global-settings admin API."""

import asyncio
import json
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from omlx.admin import routes as admin_routes
from omlx.admin.routes import GlobalSettingsRequest
from omlx.settings import GlobalSettings
from tests.test_settings import _write_tls_pair


@pytest.fixture
def settings(tmp_path):
    return GlobalSettings(base_path=tmp_path)


def _update(settings, request):
    async def save(global_settings):
        global_settings.save()

    with (
        patch.object(admin_routes, "_get_global_settings", lambda: settings),
        patch.object(admin_routes, "_save_global_settings_async", save),
    ):
        return asyncio.run(admin_routes.update_global_settings(request, is_admin=True))


def test_enable_writes_paths_and_persists_them(settings, tmp_path):
    cert, key = _write_tls_pair(tmp_path, "server")

    response = _update(
        settings,
        GlobalSettingsRequest(
            tls_enabled=True,
            tls_cert_file=str(cert),
            tls_key_file=str(key),
        ),
    )

    assert response["success"] is True
    assert settings.tls.enabled is True
    assert settings.tls.cert_file == str(cert)
    assert settings.tls.key_file == str(key)

    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved["tls"] == {
        "enabled": True,
        "port": 8443,
        "cert_file": str(cert),
        "key_file": str(key),
        "ca_bundle": "",
    }


def test_tls_port_is_persisted(settings):
    response = _update(settings, GlobalSettingsRequest(tls_port=9443))

    assert response["success"] is True
    assert settings.tls.port == 9443


def test_ca_bundle_is_persisted(settings, tmp_path):
    cert, key = _write_tls_pair(tmp_path, "server")

    _update(
        settings,
        GlobalSettingsRequest(
            tls_enabled=True,
            tls_cert_file=str(cert),
            tls_key_file=str(key),
            tls_ca_bundle=str(cert),
        ),
    )

    assert settings.tls.ca_bundle == str(cert)


def test_disable_keeps_the_configured_paths(settings, tmp_path):
    cert, key = _write_tls_pair(tmp_path, "server")
    _update(
        settings,
        GlobalSettingsRequest(
            tls_enabled=True,
            tls_cert_file=str(cert),
            tls_key_file=str(key),
        ),
    )

    _update(settings, GlobalSettingsRequest(tls_enabled=False))

    assert settings.tls.enabled is False
    assert settings.tls.cert_file == str(cert)
    assert settings.tls.key_file == str(key)


def test_enable_with_one_path_is_rejected(settings, tmp_path):
    cert, _ = _write_tls_pair(tmp_path, "server")

    with pytest.raises(HTTPException) as error:
        _update(
            settings,
            GlobalSettingsRequest(
                tls_enabled=True,
                tls_cert_file=str(cert),
            ),
        )

    assert error.value.status_code == 400
    assert any(
        "both a certificate chain and a private key" in detail
        for detail in error.value.detail
    )


def test_enable_without_paths_is_rejected(settings):
    with pytest.raises(HTTPException) as error:
        _update(settings, GlobalSettingsRequest(tls_enabled=True))

    assert error.value.status_code == 400
    assert any(
        "TLS is enabled but no certificate chain" in detail
        for detail in error.value.detail
    )


def test_single_path_update_is_rejected(settings, tmp_path):
    cert, _ = _write_tls_pair(tmp_path, "server")

    with pytest.raises(HTTPException) as error:
        _update(settings, GlobalSettingsRequest(tls_cert_file=str(cert)))

    assert error.value.status_code == 400
    assert any(
        "both a certificate chain and a private key" in detail
        for detail in error.value.detail
    )


def test_global_settings_response_returns_paths_not_pem(settings, tmp_path):
    cert, key = _write_tls_pair(tmp_path, "server")
    settings.tls.enabled = True
    settings.tls.cert_file = str(cert)
    settings.tls.key_file = str(key)

    response = admin_routes._global_settings_response(settings)

    assert response["tls"] == {
        "enabled": True,
        "port": 8443,
        "cert_file": str(cert),
        "key_file": str(key),
        "ca_bundle": "",
    }
    assert "PRIVATE KEY" not in json.dumps(response)
    assert "BEGIN CERTIFICATE" not in json.dumps(response)
