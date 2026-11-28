# SPDX-License-Identifier: Apache-2.0
"""HTTP contract for the browser admin pages and the session flows they use."""

import ast
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from omlx_web import routes as webui

from omlx import server
from omlx._version import __version__
from omlx.admin import auth
from omlx.admin import routes as admin_routes
from omlx.settings import GlobalSettings, SubKeyEntry

MAIN_KEY = "main-key-1234"
SUB_KEY = "sub-key-5678"
HTML = {"Accept": "text/html"}
JSON = {"Accept": "application/json"}


@pytest.fixture
def web(monkeypatch, tmp_path):
    settings = GlobalSettings(base_path=tmp_path)
    settings.server.host = "127.0.0.1"
    settings.auth.api_key = MAIN_KEY
    settings.auth.sub_keys = [SubKeyEntry(key=SUB_KEY, name="sub")]
    monkeypatch.setattr(server._server_state, "global_settings", settings)
    monkeypatch.setattr(server._server_state, "api_key", MAIN_KEY)
    monkeypatch.setattr(server._server_state, "bind_host", "127.0.0.1")
    monkeypatch.setattr(auth, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: server._server_state)
    return TestClient(server.app, follow_redirects=False), settings


def _login(client, remember=False):
    resp = client.post(
        "/admin/api/login", json={"api_key": MAIN_KEY, "remember": remember}
    )
    assert resp.status_code == 200, resp.text
    return resp


class TestLoginPage:
    @pytest.mark.parametrize("path", ["/admin", "/admin/"])
    def test_login_form_when_key_configured(self, web, path):
        client, _ = web
        resp = client.get(path, headers=HTML)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        assert "loginForm(true)" in resp.text

    def test_setup_form_without_key(self, web):
        client, settings = web
        settings.auth.api_key = None
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert "loginForm(false)" in resp.text

    def test_session_redirects_to_dashboard(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/dashboard"

    def test_skip_auth_on_loopback_redirects_to_dashboard(self, web):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin/dashboard"

    def test_skip_auth_on_network_bind_shows_login(self, web, monkeypatch):
        client, settings = web
        settings.auth.skip_api_key_verification = True
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        resp = client.get("/admin", headers=HTML)
        assert resp.status_code == 200
        assert "loginForm(true)" in resp.text


class TestProtectedPages:
    @pytest.mark.parametrize("path", ["/admin/dashboard", "/admin/chat"])
    def test_browser_without_session_redirects_to_login(self, web, path):
        client, _ = web
        resp = client.get(path, headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin"

    @pytest.mark.parametrize("path", ["/admin/dashboard", "/admin/chat"])
    def test_json_without_session_is_401(self, web, path):
        client, _ = web
        resp = client.get(path, headers=JSON)
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Admin authentication required"}

    def test_admin_api_html_without_session_redirects_to_login(self, web):
        client, _ = web
        resp = client.get("/admin/api/global-settings", headers=HTML)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/admin"

    def test_dashboard_renders_locale_version_and_static_urls(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/dashboard", headers=HTML)
        assert resp.status_code == 200
        assert '<html lang="en">' in resp.text
        assert "window._t = {" in resp.text
        assert "Dashboard - oMLX Admin" in resp.text
        assert __version__ in resp.text
        assert "/admin/static/js/dashboard.js?v=" in resp.text

    def test_chat_page_does_not_inject_main_key(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert "serverApiKey" not in resp.text
        assert MAIN_KEY not in resp.text

    def test_language_change_applies_to_next_render(self, web):
        client, _ = web
        _login(client)
        try:
            resp = client.post("/admin/api/global-settings", json={"ui_language": "ko"})
            assert resp.status_code == 200, resp.text
            page = client.get("/admin/dashboard", headers=HTML).text
            assert '<html lang="ko">' in page
            assert "대시보드 - oMLX 관리자" in page
        finally:
            client.post("/admin/api/global-settings", json={"ui_language": "en"})
        page = client.get("/admin/dashboard", headers=HTML).text
        assert '<html lang="en">' in page


class TestStaticFiles:
    @pytest.mark.parametrize(
        "path,media_type",
        [
            ("js/dashboard.js", "application/javascript"),
            ("css/tailwind.css", "text/css"),
            ("favicon.svg", "image/svg+xml"),
            ("omlx_preset.json", "application/octet-stream"),
        ],
    )
    def test_media_types(self, web, path, media_type):
        client, _ = web
        resp = client.get(f"/admin/static/{path}")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(media_type)

    @pytest.mark.parametrize(
        "path", ["missing.js", "..%2f..%2fsettings.py", "%2e%2e/routes.py"]
    )
    def test_missing_or_traversal_is_404(self, web, path):
        client, _ = web
        assert client.get(f"/admin/static/{path}").status_code == 404


class TestSessionFlows:
    def test_login_cookie_attributes(self, web):
        client, _ = web
        cookie = _login(client).headers["set-cookie"]
        assert "omlx_admin_session=" in cookie
        assert "HttpOnly" in cookie
        assert "SameSite=lax" in cookie
        assert "Max-Age=86400" in cookie

    def test_remember_login_extends_cookie(self, web):
        client, _ = web
        cookie = _login(client, remember=True).headers["set-cookie"]
        assert "Max-Age=2592000" in cookie

    def test_auto_login_token_requires_admin_not_inference_key(self, web):
        client, _ = web
        assert client.post("/admin/api/auto-login-token").status_code == 401
        assert client.post(
            "/admin/api/auto-login-token",
            headers={"Authorization": f"Bearer {SUB_KEY}"},
        ).status_code == 401
        assert client.post(
            "/admin/api/auto-login-token",
            headers={"Authorization": f"Bearer {MAIN_KEY}"},
        ).status_code == 200

    def test_auto_login_with_one_time_token(self, web):
        client, _ = web
        _login(client)
        issued = client.post("/admin/api/auto-login-token")
        assert issued.status_code == 200
        token = issued.json()["token"]
        assert MAIN_KEY not in token

        page = client.get("/admin/auto-login")
        assert page.status_code == 200
        assert "/admin/api/auto-login-consume" in page.text
        assert token not in page.text

        resp = client.post(
            "/admin/api/auto-login-consume",
            json={"token": token, "redirect": "/admin/chat"},
        )
        assert resp.status_code == 200
        assert resp.json()["redirect"] == "/admin/chat"
        assert "omlx_admin_session=" in resp.headers["set-cookie"]

        replay = client.post(
            "/admin/api/auto-login-consume",
            json={"token": token, "redirect": "/admin/dashboard"},
        )
        assert replay.status_code == 401
        assert "set-cookie" not in replay.headers

    def test_auto_login_page_ignores_retired_key_query(self, web):
        client, _ = web
        resp = client.get("/admin/auto-login", params={"key": MAIN_KEY})
        assert resp.status_code == 200
        assert "set-cookie" not in resp.headers
        assert MAIN_KEY not in resp.text

    def test_auto_login_rejects_invalid_token(self, web):
        client, _ = web
        resp = client.post(
            "/admin/api/auto-login-consume",
            json={"token": "wrong", "redirect": "/admin/dashboard"},
        )
        assert resp.status_code == 401
        assert "set-cookie" not in resp.headers

    def test_auto_login_rejects_foreign_redirect(self, web):
        client, _ = web
        _login(client)
        token = client.post("/admin/api/auto-login-token").json()["token"]
        resp = client.post(
            "/admin/api/auto-login-consume",
            json={"token": token, "redirect": "https://example.com"},
        )
        assert resp.status_code == 400


class TestMainKeyNeverLeavesTheServer:
    """The admin UI must not hand the main API key to the browser.

    The dashboard is reachable over the network (reverse proxies, tunnels);
    a key that lands in an API response ends up in browser storage and proxy
    logs. The chat page authenticates /v1/* with the session cookie instead.
    """

    def test_stats_response_has_no_key(self, web, monkeypatch):
        # /admin/api/stats needs a running engine; call the handler with its
        # collaborators stubbed so the test is about the response shape.
        client, _ = web
        _login(client)
        snapshot = {"requests_total": 1, "models": {}}
        import omlx.server_metrics as sm

        monkeypatch.setattr(sm, "get_server_metrics", lambda: type(
            "M", (), {"get_snapshot": staticmethod(lambda **_: snapshot)}
        )())
        monkeypatch.setattr(admin_routes, "_build_active_models_data", lambda: {})
        monkeypatch.setattr(admin_routes, "_build_runtime_cache_observability", lambda *a, **k: {})
        monkeypatch.setattr(admin_routes, "_get_engine_info", lambda: [])
        from omlx.utils import install as install_mod

        monkeypatch.setattr(install_mod, "get_cli_prefix", lambda: "omlx")
        import asyncio

        body = asyncio.run(admin_routes.get_server_stats(model="", scope="session", is_admin=True))
        assert "api_key" not in body
        assert body["api_key_set"] is True
        assert MAIN_KEY not in repr(body)

    def test_settings_response_has_no_key(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/api/global-settings")
        assert resp.status_code == 200
        auth_block = resp.json()["auth"]
        assert "api_key" not in auth_block
        assert auth_block["api_key_set"] is True
        assert MAIN_KEY not in resp.text

    def test_chat_page_html_has_no_key(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/admin/chat", headers=HTML)
        assert resp.status_code == 200
        assert MAIN_KEY not in resp.text

    def test_chat_clears_credentials_persisted_by_legacy_releases_once(self, web):
        client, _ = web
        _login(client)
        source = client.get("/admin/chat", headers=HTML).text
        marker = "omlx_chat_session_auth_v1"
        assert marker in source
        migration = source.index("localStorage.removeItem(API_KEY_STORAGE_KEY)")
        read_stored_key = source.index(
            "const storedKey = localStorage.getItem(API_KEY_STORAGE_KEY)"
        )
        assert migration < read_stored_key
        assert "localStorage.setItem(AUTH_STORAGE_MIGRATION_KEY, '1')" in source

    def test_session_cookie_is_accepted_for_inference(self, web):
        client, _ = web
        _login(client)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        assert resp.headers.get("content-type", "").startswith("application/json")

    def test_explicit_bad_key_is_not_masked_by_admin_session_on_management(self, web):
        client, _ = web
        _login(client)
        for headers in (
            {"Authorization": "Bearer revoked-key"},
            {"x-api-key": "revoked-key"},
        ):
            assert client.get(
                "/admin/api/global-settings", headers=headers
            ).status_code == 401

    def test_session_cookie_is_rejected_for_management(self, web):
        # Model load/unload/status stay on the main key only.
        client, _ = web
        _login(client)
        assert client.get("/v1/models/status").status_code == 401
        assert client.post("/v1/models/x/load").status_code == 401

    def test_no_session_no_key_is_rejected_for_inference(self, web):
        client, _ = web
        assert client.get("/v1/models").status_code == 401

    def test_explicit_bad_sub_key_is_not_masked_by_admin_session(self, web):
        client, _ = web
        _login(client)
        resp = client.get(
            "/v1/models", headers={"Authorization": "Bearer revoked-sub-key"}
        )
        assert resp.status_code == 401

    def test_sub_key_still_works_for_inference(self, web):
        client, _ = web
        resp = client.get("/v1/models", headers={"Authorization": f"Bearer {SUB_KEY}"})
        assert resp.status_code == 200

    def test_settings_update_without_api_key_keeps_current_key(self, web):
        client, settings = web
        _login(client)
        resp = client.post("/admin/api/global-settings", json={"ui_language": "en"})
        assert resp.status_code == 200, resp.text
        assert settings.auth.api_key == MAIN_KEY


class TestSessionCookieSecureAttribute:
    """O04: the session cookie transport policy is explicit.

    ``auto`` follows the ASGI request scheme only. A TLS tunnel whose upstream
    hop is HTTP must use ``always``; client-provided forwarded headers are not
    a trust boundary.
    """

    def test_plain_http_cookie_has_no_secure(self, web):
        client, _ = web
        cookie = _login(client).headers["set-cookie"]
        assert "omlx_admin_session=" in cookie
        assert "Secure" not in cookie
        assert "HttpOnly" in cookie

    def test_forwarded_proto_from_client_is_not_trusted(self, web):
        client, _ = web
        resp = client.post(
            "/admin/api/login",
            json={"api_key": MAIN_KEY},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert resp.status_code == 200
        assert "Secure" not in resp.headers["set-cookie"]

    def test_direct_https_sets_secure_in_auto_mode(self, web):
        from omlx import server

        https_client = TestClient(server.app, base_url="https://testserver")
        resp = https_client.post(
            "/admin/api/login", json={"api_key": MAIN_KEY}
        )
        assert resp.status_code == 200
        assert "Secure" in resp.headers["set-cookie"]

    def test_mode_always_sets_secure_even_on_http(self, web):
        client, settings = web
        settings.auth.session_cookie_secure = "always"
        cookie = _login(client).headers["set-cookie"]
        assert "Secure" in cookie

    def test_mode_never_strips_secure(self, web):
        client, settings = web
        settings.auth.session_cookie_secure = "never"
        resp = client.post(
            "/admin/api/login",
            json={"api_key": MAIN_KEY},
            headers={"X-Forwarded-Proto": "https"},
        )
        assert "Secure" not in resp.headers["set-cookie"]

    def test_auto_login_redirect_cookie_is_secure_in_always_mode(self, web):
        client, settings = web
        _login(client)
        token = client.post("/admin/api/auto-login-token").json()["token"]
        settings.auth.session_cookie_secure = "always"
        resp = client.post(
            "/admin/api/auto-login-consume",
            json={"token": token, "redirect": "/admin/chat"},
        )
        assert resp.status_code == 200
        assert "Secure" in resp.headers["set-cookie"]
        assert resp.headers["cache-control"] == "no-store"
        assert resp.headers["referrer-policy"] == "no-referrer"

    def test_setting_is_exposed_and_validated(self, web):
        client, settings = web
        _login(client)
        assert client.get("/admin/api/global-settings").json()["auth"][
            "session_cookie_secure"
        ] == "auto"
        resp = client.post(
            "/admin/api/global-settings", json={"session_cookie_secure": "always"}
        )
        assert resp.status_code == 200, resp.text
        assert settings.auth.session_cookie_secure == "always"
        bad = client.post(
            "/admin/api/global-settings", json={"session_cookie_secure": "maybe"}
        )
        assert bad.status_code == 422


def test_root_is_not_routed(web):
    client, _ = web
    assert client.get("/").status_code == 404


def _imports_omlx(module: str) -> bool:
    return module == "omlx" or module.startswith("omlx.")


def test_web_ui_package_does_not_import_omlx():
    for source in Path(webui.__file__).parent.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                # Relative imports must stay inside the package.
                assert node.level <= 1, f"{source.name}: {ast.unparse(node)}"
                if node.level == 0:
                    assert not _imports_omlx(node.module or ""), ast.unparse(node)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not _imports_omlx(alias.name), ast.unparse(node)
