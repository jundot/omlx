# SPDX-License-Identifier: Apache-2.0
"""Tests for API key authentication."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import URL
from starlette.websockets import WebSocket
from unittest.mock import MagicMock

from omlx import server
from omlx.admin import auth
from omlx.admin import routes as admin_routes
from omlx.api.audio_routes import _verify_ws_api_key
from omlx.settings import GlobalSettings, SubKeyEntry

# Note: These tests need a mock server setup since the actual server requires models


_LOOPBACK_CLIENT = SimpleNamespace(
    client=SimpleNamespace(host="127.0.0.1"),
    url=SimpleNamespace(hostname="127.0.0.1"),
    headers={},
)


def _mock_request(headers=None):
    """Create a mock FastAPI request with given headers."""
    req = MagicMock()
    req.headers = headers or {}
    return req


def _websocket(origin=None):
    headers = [(b"host", b"127.0.0.1:8000")]
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": "/v1/audio/transcriptions/realtime",
        "raw_path": b"/v1/audio/transcriptions/realtime",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "subprotocols": [],
    }

    async def receive():
        return {"type": "websocket.disconnect"}

    async def send(message):
        pass

    return WebSocket(scope, receive, send)


class TestVerifyApiKey:
    """Tests for verify_api_key function."""

    def test_verify_api_key_no_auth_required(self):
        """Test that no auth is required when api_key is None."""
        from omlx.server import verify_api_key, _server_state
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = None

        try:
            # Should return True without any credentials
            result = asyncio.run(verify_api_key(request=_mock_request(), credentials=None))
            assert result is True
        finally:
            _server_state.api_key = original_key

    def test_verify_api_key_missing_credentials(self):
        """Test that missing credentials raises 401 when api_key is set."""
        from omlx.server import verify_api_key, _server_state
        from fastapi import HTTPException
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "test-key"

        try:
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(request=_mock_request(), credentials=None))
            assert exc_info.value.status_code == 401
            assert "required" in exc_info.value.detail.lower()
        finally:
            _server_state.api_key = original_key

    def test_verify_api_key_invalid_key(self):
        """Test that invalid key raises 401."""
        from omlx.server import verify_api_key, _server_state
        from fastapi import HTTPException
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong-key")
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(request=_mock_request(), credentials=credentials))
            assert exc_info.value.status_code == 401
            assert "invalid" in exc_info.value.detail.lower()
        finally:
            _server_state.api_key = original_key

    def test_verify_api_key_valid_key(self):
        """Test that valid key passes."""
        from omlx.server import verify_api_key, _server_state
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="correct-key")
            result = asyncio.run(verify_api_key(request=_mock_request(), credentials=credentials))
            assert result is True
        finally:
            _server_state.api_key = original_key


class TestXApiKeyHeader:
    """Tests for x-api-key header authentication (Anthropic SDK compatibility)."""

    def test_x_api_key_header_accepted(self):
        """Test that x-api-key header is accepted when no Bearer token."""
        from omlx.server import verify_api_key, _server_state
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"

        try:
            request = _mock_request(headers={"x-api-key": "correct-key"})
            result = asyncio.run(verify_api_key(request=request, credentials=None))
            assert result is True
        finally:
            _server_state.api_key = original_key

    def test_x_api_key_header_invalid(self):
        """Test that invalid x-api-key raises 401."""
        from omlx.server import verify_api_key, _server_state
        from fastapi import HTTPException
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"

        try:
            request = _mock_request(headers={"x-api-key": "wrong-key"})
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(request=request, credentials=None))
            assert exc_info.value.status_code == 401
            assert "invalid" in exc_info.value.detail.lower()
        finally:
            _server_state.api_key = original_key

    def test_bearer_takes_priority_over_x_api_key(self):
        """Test that Bearer token takes priority when both are present."""
        from omlx.server import verify_api_key, _server_state
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "bearer-key"

        try:
            # Bearer has correct key, x-api-key has wrong key
            request = _mock_request(headers={"x-api-key": "wrong-key"})
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="bearer-key")
            result = asyncio.run(verify_api_key(request=request, credentials=credentials))
            assert result is True
        finally:
            _server_state.api_key = original_key

    def test_x_api_key_with_sub_keys(self):
        """Test that x-api-key works with sub keys."""
        from omlx.server import verify_api_key, _server_state
        from omlx.settings import SubKeyEntry
        import asyncio

        original_key = _server_state.api_key
        original_gs = _server_state.global_settings
        _server_state.api_key = "main-key"

        mock_gs = MagicMock()
        mock_gs.auth.sub_keys = [
            SubKeyEntry(key="sub-key-1", name="Test Sub Key"),
        ]
        mock_gs.auth.skip_api_key_verification = False
        mock_gs.server.host = "0.0.0.0"
        _server_state.global_settings = mock_gs

        try:
            request = _mock_request(headers={"x-api-key": "sub-key-1"})
            result = asyncio.run(verify_api_key(request=request, credentials=None))
            assert result is True
        finally:
            _server_state.api_key = original_key
            _server_state.global_settings = original_gs


class TestSubKeyVerification:
    """Tests for sub key API authentication."""

    def test_sub_key_accepted_for_api(self):
        """Test that a sub key is accepted for API authentication."""
        from omlx.server import verify_api_key, _server_state
        from omlx.settings import SubKeyEntry
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        original_gs = _server_state.global_settings
        _server_state.api_key = "main-key"

        # Create mock global_settings with sub keys
        mock_gs = MagicMock()
        mock_gs.auth.sub_keys = [
            SubKeyEntry(key="sub-key-1", name="Test Sub Key"),
        ]
        mock_gs.auth.skip_api_key_verification = False
        mock_gs.server.host = "127.0.0.1"
        _server_state.global_settings = mock_gs

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="sub-key-1")
            result = asyncio.run(verify_api_key(request=_mock_request(), credentials=credentials))
            assert result is True
        finally:
            _server_state.api_key = original_key
            _server_state.global_settings = original_gs

    def test_invalid_sub_key_rejected(self):
        """Test that an invalid sub key is rejected."""
        from omlx.server import verify_api_key, _server_state
        from omlx.settings import SubKeyEntry
        from fastapi.security import HTTPAuthorizationCredentials
        from fastapi import HTTPException
        import asyncio

        original_key = _server_state.api_key
        original_gs = _server_state.global_settings
        _server_state.api_key = "main-key"

        mock_gs = MagicMock()
        mock_gs.auth.sub_keys = [
            SubKeyEntry(key="sub-key-1", name="Test Sub Key"),
        ]
        mock_gs.auth.skip_api_key_verification = False
        mock_gs.server.host = "0.0.0.0"
        _server_state.global_settings = mock_gs

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong-key")
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(request=_mock_request(), credentials=credentials))
            assert exc_info.value.status_code == 401
        finally:
            _server_state.api_key = original_key
            _server_state.global_settings = original_gs

    def test_main_key_still_works_for_api(self):
        """Test that the main key still works for API authentication."""
        from omlx.server import verify_api_key, _server_state
        from omlx.settings import SubKeyEntry
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        original_gs = _server_state.global_settings
        _server_state.api_key = "main-key"

        mock_gs = MagicMock()
        mock_gs.auth.sub_keys = [
            SubKeyEntry(key="sub-key-1", name="Test Sub Key"),
        ]
        mock_gs.auth.skip_api_key_verification = False
        mock_gs.server.host = "0.0.0.0"
        _server_state.global_settings = mock_gs

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="main-key")
            result = asyncio.run(verify_api_key(request=_mock_request(), credentials=credentials))
            assert result is True
        finally:
            _server_state.api_key = original_key
            _server_state.global_settings = original_gs


class TestSkipApiKeyVerification:
    """Tests for skip_api_key_verification feature."""

    def _make_global_settings(self, host="127.0.0.1", skip=True):
        from omlx.settings import GlobalSettings, ServerSettings, AuthSettings
        from dataclasses import dataclass
        gs = GlobalSettings.__new__(GlobalSettings)
        gs.server = ServerSettings(host=host)
        gs.auth = AuthSettings(api_key="test-key", skip_api_key_verification=skip)
        return gs

    def test_skip_verification_when_localhost(self):
        """Skip API key verification when enabled."""
        from omlx.server import verify_api_key, _server_state
        import asyncio

        original_key = _server_state.api_key
        original_host = _server_state.bind_host
        original_gs = _server_state.global_settings
        _server_state.api_key = "test-key"
        _server_state.bind_host = "127.0.0.1"
        _server_state.global_settings = self._make_global_settings(
            host="127.0.0.1", skip=True
        )

        try:
            result = asyncio.run(verify_api_key(request=_mock_request(), credentials=None))
            assert result is True
        finally:
            _server_state.api_key = original_key
            _server_state.bind_host = original_host
            _server_state.global_settings = original_gs

    def test_skip_verification_is_ignored_on_network_host(self):
        """The no-auth switch must not bypass API auth on a network bind."""
        import asyncio

        from fastapi import HTTPException

        from omlx.server import _server_state, verify_api_key

        original_key = _server_state.api_key
        original_host = _server_state.bind_host
        original_gs = _server_state.global_settings
        _server_state.api_key = "test-key"
        _server_state.bind_host = "0.0.0.0"
        _server_state.global_settings = self._make_global_settings(
            host="0.0.0.0", skip=True
        )

        try:
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(
                    verify_api_key(request=_mock_request(), credentials=None)
                )
            assert exc_info.value.status_code == 401
        finally:
            _server_state.api_key = original_key
            _server_state.bind_host = original_host
            _server_state.global_settings = original_gs

    def test_network_host_without_configured_key_requires_auth(self):
        """A missing key cannot turn a network-facing API into no-auth mode."""
        import asyncio

        from fastapi import HTTPException

        from omlx.server import _server_state, verify_api_key

        original_key = _server_state.api_key
        original_host = _server_state.bind_host
        original_gs = _server_state.global_settings
        _server_state.api_key = None
        _server_state.bind_host = "0.0.0.0"
        _server_state.global_settings = self._make_global_settings(
            host="0.0.0.0", skip=False
        )

        try:
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(
                    verify_api_key(request=_mock_request(), credentials=None)
                )
            assert exc_info.value.status_code == 401
        finally:
            _server_state.api_key = original_key
            _server_state.bind_host = original_host
            _server_state.global_settings = original_gs

    def test_saved_loopback_host_does_not_change_live_network_auth(self):
        """A pending host change cannot disable auth before restart."""
        import asyncio

        from fastapi import HTTPException

        from omlx.server import _server_state, verify_api_key

        original_key = _server_state.api_key
        original_host = _server_state.bind_host
        original_gs = _server_state.global_settings
        settings = self._make_global_settings(host="127.0.0.1", skip=True)
        _server_state.api_key = "test-key"
        _server_state.bind_host = "0.0.0.0"
        _server_state.global_settings = settings

        try:
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(
                    verify_api_key(request=_mock_request(), credentials=None)
                )
            assert exc_info.value.status_code == 401
        finally:
            _server_state.api_key = original_key
            _server_state.bind_host = original_host
            _server_state.global_settings = original_gs

    def test_skip_verification_disabled_by_default(self):
        """Default skip_api_key_verification is False."""
        from omlx.settings import AuthSettings

        auth = AuthSettings()
        assert auth.skip_api_key_verification is False


class TestAdminAuth:
    """Tests for admin authentication functions."""

    def test_create_session_token(self):
        """Test session token creation."""
        from omlx.admin.auth import create_session_token

        token = create_session_token()
        assert token is not None
        assert isinstance(token, str)
        assert len(token) > 0

    def test_verify_session_token_valid(self):
        """Test valid session token verification."""
        from omlx.admin.auth import create_session_token, verify_session_token

        token = create_session_token()
        assert verify_session_token(token) is True

    def test_verify_session_token_invalid(self):
        """Test invalid session token verification."""
        from omlx.admin.auth import verify_session_token

        assert verify_session_token("invalid-token") is False

    def test_verify_session_token_expired(self):
        """Test expired session token verification."""
        from omlx.admin.auth import create_session_token, verify_session_token

        token = create_session_token()
        # A negative max_age is expired immediately and does not need a delay.
        assert verify_session_token(token, max_age=-1) is False

    def test_verify_api_key_constant_time(self):
        """Test that API key comparison uses constant time."""
        from omlx.admin.auth import verify_api_key
        import secrets

        server_key = "test-api-key-12345"

        # Valid key
        assert verify_api_key("test-api-key-12345", server_key) is True

        # Invalid key
        assert verify_api_key("wrong-key", server_key) is False

        # Empty key
        assert verify_api_key("", server_key) is False


class TestNonAsciiApiKeys:
    """Regression tests for #1717: non-ASCII keys must yield 401, not 500.

    secrets.compare_digest raises TypeError for str arguments containing
    non-ASCII characters, which surfaced as an unhandled 500 on every
    authenticated endpoint. compare_keys compares UTF-8 bytes instead.
    """

    def test_compare_keys_non_ascii_mismatch(self):
        """Non-ASCII client key against ASCII server key returns False."""
        from omlx.admin.auth import compare_keys

        assert compare_keys("café-key", "secret123") is False

    def test_compare_keys_non_ascii_match(self):
        """Matching non-ASCII keys compare equal."""
        from omlx.admin.auth import compare_keys

        assert compare_keys("clé-secrète-héhé", "clé-secrète-héhé") is True

    def test_verify_api_key_non_ascii_client_key(self):
        """verify_api_key must not raise on a non-ASCII client key."""
        from omlx.admin.auth import verify_api_key

        assert verify_api_key("café", "secret123") is False

    def test_verify_api_key_non_ascii_server_key(self):
        """A configured non-ASCII key compares without raising.

        Function-level only: over HTTP, Starlette decodes header values as
        latin-1, so a client sending UTF-8 non-ASCII bytes will not match a
        configured non-ASCII key anyway. The point here is no TypeError.
        """
        from omlx.admin.auth import verify_api_key

        assert verify_api_key("pässwörd", "pässwörd") is True
        assert verify_api_key("password", "pässwörd") is False

    def test_compare_keys_lone_surrogate(self):
        """Lone surrogates (json.loads can produce them) must not raise.

        Strict UTF-8 encoding rejects lone surrogates, which would revive
        the 500 on any JSON route that compares keys without validating
        printability first (delete_sub_key).
        """
        import json

        from omlx.admin.auth import compare_keys

        surrogate_key = json.loads('"\\ud800abcd"')
        assert compare_keys(surrogate_key, "secret123") is False
        assert compare_keys("secret123", surrogate_key) is False
        assert compare_keys(surrogate_key, surrogate_key) is True

    def test_verify_any_api_key_non_ascii_sub_keys(self):
        """verify_any_api_key must not raise when sub keys are checked."""
        from omlx.admin.auth import verify_any_api_key
        from unittest.mock import MagicMock

        sub_key = MagicMock()
        sub_key.key = "sub-key-1"

        assert verify_any_api_key("café", "main-key", [sub_key]) is False
        sub_key.key = "clé-única"
        assert verify_any_api_key("clé-única", "main-key", [sub_key]) is True

    def test_server_dependency_non_ascii_bearer_returns_401(self):
        """The server auth dependency turns a non-ASCII bearer into 401, not 500."""
        from omlx.server import verify_api_key, _server_state
        from fastapi import HTTPException
        from fastapi.security import HTTPAuthorizationCredentials
        import asyncio

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"

        try:
            credentials = HTTPAuthorizationCredentials(
                scheme="Bearer", credentials="smart-quote-’key’"
            )
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(
                    verify_api_key(request=_mock_request(), credentials=credentials)
                )
            assert exc_info.value.status_code == 401
        finally:
            _server_state.api_key = original_key


class TestRejectedKeyFingerprint:
    """Regression tests for #1440 (item 4): a rejected API key must never be
    logged verbatim. The auth path logs a short, non-reversible SHA-256
    fingerprint instead, so operators can correlate repeated bad keys without
    the secret landing in server.log.
    """

    def test_fingerprint_key_short_hex(self):
        """fingerprint_key returns 8 lowercase hex characters."""
        from omlx.admin.auth import fingerprint_key

        fp = fingerprint_key("super-secret-key")
        assert len(fp) == 8
        assert all(c in "0123456789abcdef" for c in fp)

    def test_fingerprint_key_deterministic(self):
        """The same key always fingerprints to the same value."""
        from omlx.admin.auth import fingerprint_key

        assert fingerprint_key("abc123") == fingerprint_key("abc123")

    def test_fingerprint_key_does_not_contain_secret(self):
        """The fingerprint never leaks the raw key material."""
        from omlx.admin.auth import fingerprint_key

        secret = "sk-live-0123456789abcdef"
        fp = fingerprint_key(secret)
        assert secret not in fp
        assert fp not in secret

    def test_fingerprint_key_distinguishes_keys(self):
        """Different keys produce different fingerprints."""
        from omlx.admin.auth import fingerprint_key

        assert fingerprint_key("key-a") != fingerprint_key("key-b")

    def test_fingerprint_key_non_ascii_and_surrogate(self):
        """fingerprint_key tolerates any str the auth path accepts (no raise).

        Mirrors compare_keys: non-ASCII and lone surrogates (which json.loads
        can produce) must fingerprint without a UnicodeEncodeError.
        """
        import json

        from omlx.admin.auth import fingerprint_key

        assert len(fingerprint_key("clé-secrète-héhé")) == 8
        assert len(fingerprint_key("")) == 8
        surrogate_key = json.loads('"\\ud800abcd"')
        assert len(fingerprint_key(surrogate_key)) == 8

    def test_rejected_key_logged_as_fingerprint_not_verbatim(self, caplog):
        """The auth dependency logs the fingerprint, not the raw rejected key."""
        import asyncio
        import logging

        from fastapi import HTTPException
        from fastapi.security import HTTPAuthorizationCredentials

        from omlx.admin.auth import fingerprint_key
        from omlx.server import verify_api_key, _server_state

        original_key = _server_state.api_key
        _server_state.api_key = "correct-key"
        bad_key = "sk-leaky-supersecret-0xCAFE"

        try:
            credentials = HTTPAuthorizationCredentials(
                scheme="Bearer", credentials=bad_key
            )
            with caplog.at_level(logging.WARNING, logger="omlx.server"):
                with pytest.raises(HTTPException) as exc_info:
                    asyncio.run(
                        verify_api_key(request=_mock_request(), credentials=credentials)
                    )
            assert exc_info.value.status_code == 401

            rejection_logs = "\n".join(
                r.getMessage()
                for r in caplog.records
                if "Rejected API key" in r.getMessage()
            )
            assert rejection_logs, "expected a rejection log line"
            assert bad_key not in rejection_logs
            assert fingerprint_key(bad_key) in rejection_logs
        finally:
            _server_state.api_key = original_key


class TestUnauthenticatedInference:
    @pytest.fixture
    def configured_server(self, monkeypatch, tmp_path):
        from omlx import server
        from omlx.admin import auth
        from omlx.settings import GlobalSettings

        settings = GlobalSettings(base_path=tmp_path)
        settings.server.host = "0.0.0.0"
        settings.auth.api_key = "management-key"
        settings.auth.allow_unauthenticated_inference = True
        monkeypatch.setattr(server._server_state, "global_settings", settings)
        monkeypatch.setattr(server._server_state, "api_key", "management-key")
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        monkeypatch.setattr(auth, "_get_global_settings", lambda: settings)
        return server, settings

    @pytest.mark.parametrize(
        "path",
        [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/systemone",
            "/v1/decisions",
            "/v1/responses",
            "/v1/audio/speech",
            "/tokenize",
            "/v1/tokenize",
            "/detokenize",
            "/v1/detokenize",
        ],
    )
    def test_http_inference_auth_gate(self, configured_server, path):
        server, settings = configured_server
        client = TestClient(server.app)
        settings.auth.allow_unauthenticated_inference = False
        assert client.post(path, json={}).status_code == 401
        response = client.post(
            path, json={}, headers={"Authorization": "Bearer management-key"}
        )
        expected = 400 if path.startswith("/v1/messages") else 422
        assert response.status_code == expected
        settings.auth.allow_unauthenticated_inference = True
        # An empty payload reaches request validation only after auth succeeds.
        assert client.post(path, json={}).status_code == expected

    @pytest.mark.parametrize(
        "method,path",
        [
            ("GET", "/api/status"),
            ("GET", "/v1/models/status"),
            ("POST", "/v1/models/example/load"),
            ("POST", "/v1/models/example/unload"),
            ("GET", "/admin/api/global-settings"),
            ("POST", "/admin/api/server/restart"),
        ],
    )
    def test_management_routes_still_reject_anonymous_requests(
        self, configured_server, method, path
    ):
        server, _ = configured_server
        response = TestClient(server.app).request(method, path)
        assert response.status_code == 401

    def test_admin_api_accepts_the_main_key_as_bearer(
        self, configured_server, monkeypatch
    ):
        from omlx.admin import routes as admin_routes

        server, settings = configured_server
        # Other suites can leave a stale settings getter on the routes module.
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
        response = TestClient(server.app).get(
            "/admin/api/global-settings",
            headers={"Authorization": "Bearer management-key"},
        )
        assert response.status_code == 200

    def test_admin_settings_toggle_applies_without_restart(
        self, configured_server, monkeypatch, tmp_path
    ):
        from omlx.admin import routes as admin_routes

        server, settings = configured_server
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
        settings.auth.allow_unauthenticated_inference = False
        client = TestClient(server.app)
        admin = {"Authorization": "Bearer management-key"}
        assert client.post("/v1/chat/completions", json={}).status_code == 401

        response = client.post(
            "/admin/api/global-settings",
            json={"allow_unauthenticated_inference": True},
            headers=admin,
        )
        assert response.status_code == 200, response.text
        saved = json.loads((tmp_path / "settings.json").read_text())
        assert saved["auth"]["allow_unauthenticated_inference"] is True
        auth = client.get("/admin/api/global-settings", headers=admin).json()["auth"]
        assert auth["allow_unauthenticated_inference"] is True
        assert client.post("/v1/chat/completions", json={}).status_code == 422
        assert client.get("/admin/api/global-settings").status_code == 401

    @pytest.mark.parametrize("token", ["sub-key-1234", "wrong-key"])
    def test_admin_api_rejects_other_bearer_keys(
        self, configured_server, token, caplog
    ):
        server, settings = configured_server
        settings.auth.sub_keys = [SubKeyEntry(key="sub-key-1234", name="sub")]
        response = TestClient(server.app, follow_redirects=False).get(
            "/admin/api/global-settings",
            headers={"Authorization": f"Bearer {token}", "Accept": "text/html"},
        )
        # A rejected key gets 401 even from a browser, never the login redirect.
        assert response.status_code == 401
        assert "Rejected admin API key" in caplog.text

    def test_tool_routes_execute_without_key(self, configured_server, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from omlx.api import mcp_routes, websearch_routes

        server, _ = configured_server
        result = SimpleNamespace(
            tool_name="example", content=[], is_error=False, error_message=None
        )
        manager = SimpleNamespace(execute_tool=AsyncMock(return_value=result))
        monkeypatch.setattr(mcp_routes, "_get_mcp_manager", lambda: manager)
        search = AsyncMock(return_value={"ok": True, "results": []})
        monkeypatch.setattr(websearch_routes, "run_web_search", search)
        monkeypatch.setattr(
            websearch_routes,
            "_get_global_settings",
            lambda: server._server_state.global_settings,
        )
        client = TestClient(server.app)
        response = client.post(
            "/v1/mcp/execute", json={"tool_name": "example", "arguments": {}}
        )
        assert response.status_code == 200
        manager.execute_tool.assert_awaited_once_with("example", {})
        assert client.post("/v1/web/search", json={"query": "example"}).json()["ok"]
        search.assert_awaited_once()

    def test_tool_routes_require_key_from_other_sites(
        self, configured_server, monkeypatch
    ):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from omlx.api import mcp_routes, websearch_routes

        server, _ = configured_server
        result = SimpleNamespace(
            tool_name="example", content=[], is_error=False, error_message=None
        )
        manager = SimpleNamespace(execute_tool=AsyncMock(return_value=result))
        monkeypatch.setattr(mcp_routes, "_get_mcp_manager", lambda: manager)
        search = AsyncMock(return_value={"ok": True, "results": []})
        fetch = AsyncMock(return_value={"ok": True, "title": "Example"})
        monkeypatch.setattr(websearch_routes, "run_web_search", search)
        monkeypatch.setattr(websearch_routes, "run_fetch_url", fetch)
        monkeypatch.setattr(
            websearch_routes,
            "_get_global_settings",
            lambda: server._server_state.global_settings,
        )
        client = TestClient(server.app)
        cross_site = {"Origin": "https://evil.example"}
        calls = [
            ("/v1/mcp/execute", {"tool_name": "example", "arguments": {}}),
            ("/v1/web/search", {"query": "example"}),
            ("/v1/web/fetch", {"url": "https://example.com/"}),
        ]
        for path, payload in calls:
            response = client.post(path, json=payload, headers=cross_site)
            assert response.status_code == 401, response.text
        manager.execute_tool.assert_not_awaited()
        search.assert_not_awaited()
        fetch.assert_not_awaited()

        local = {"Origin": "http://testserver"}
        assert (
            client.post(
                "/v1/mcp/execute",
                json={"tool_name": "example", "arguments": {}},
                headers=local,
            ).status_code
            == 200
        )
        key = {"Authorization": "Bearer management-key", **cross_site}
        for path, payload in calls:
            response = client.post(path, json=payload, headers=key)
            assert response.status_code == 200, response.text
        assert manager.execute_tool.await_count == 2
        search.assert_awaited_once()
        fetch.assert_awaited_once()

    def test_realtime_audio_requires_key_from_other_sites(
        self, configured_server, monkeypatch
    ):
        from fastapi import HTTPException
        from omlx.api.audio_routes import _verify_ws_api_key

        server, settings = configured_server
        cross_site = _websocket("https://evil.example")
        assert _verify_ws_api_key(cross_site, None) is False
        assert _verify_ws_api_key(cross_site, "management-key") is True
        assert _verify_ws_api_key(_websocket(), None) is True
        assert _verify_ws_api_key(_websocket("http://127.0.0.1:8000"), None) is True

        monkeypatch.setattr(server._server_state, "api_key", None)
        monkeypatch.setattr(server._server_state, "bind_host", "127.0.0.1")
        settings.server.host = "127.0.0.1"
        with pytest.raises(HTTPException) as exc_info:
            _verify_ws_api_key(cross_site, None)
        assert exc_info.value.status_code == 401

    def test_stored_responses_can_be_read_and_deleted(
        self, configured_server, monkeypatch
    ):
        from omlx.api.responses_utils import ResponseStore

        server, _ = configured_server
        store = ResponseStore()
        store.put("resp_test", {"id": "resp_test", "object": "response"})
        monkeypatch.setattr(server._server_state, "responses_store", store)
        client = TestClient(server.app)
        assert client.get("/v1/responses/resp_test").json()["id"] == "resp_test"
        assert client.delete("/v1/responses/resp_test").json()["deleted"] is True
        assert client.get("/v1/responses/resp_test").status_code == 404

    def test_realtime_audio_uses_manual_opt_in(self, configured_server):
        from omlx.api.audio_routes import _verify_ws_api_key

        _, settings = configured_server
        assert _verify_ws_api_key(_LOOPBACK_CLIENT, None) is True
        settings.auth.allow_unauthenticated_inference = False
        assert _verify_ws_api_key(_LOOPBACK_CLIENT, None) is False
        assert _verify_ws_api_key(_LOOPBACK_CLIENT, "management-key") is True


class TestApiKeyLockout:
    """Wrong API keys share one budget per remote client on every key endpoint."""

    def test_key_endpoints_share_one_budget(self, monkeypatch, tmp_path):
        settings = GlobalSettings(base_path=tmp_path)
        settings.server.host = "0.0.0.0"
        settings.auth.api_key = "management-key"
        monkeypatch.setattr(server._server_state, "global_settings", settings)
        monkeypatch.setattr(server._server_state, "api_key", "management-key")
        monkeypatch.setattr(server._server_state, "bind_host", "0.0.0.0")
        monkeypatch.setattr(auth, "_get_global_settings", lambda: settings)
        monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
        monkeypatch.setattr(auth, "_web_ui_enabled", True)
        client = TestClient(server.app)
        ws_client = SimpleNamespace(
            client=SimpleNamespace(host="testclient"),
            scope={"server": ("testserver", 8000)},
            url=URL("http://testclient/v1/audio/transcriptions/realtime"),
            headers={},
        )
        wrong = {"Authorization": "Bearer wrong-key"}
        good = {"Authorization": "Bearer management-key"}

        login = client.post("/admin/api/login", json={"api_key": "wrong-key"})
        assert login.status_code == 401
        auto_login = client.get(
            "/admin/auto-login?key=wrong-key", follow_redirects=False
        )
        assert auto_login.status_code == 302
        admin = client.get("/admin/api/grammar/parsers", headers=wrong)
        assert admin.status_code == 401
        cli = client.post("/admin/api/models/m/load", headers=wrong)
        assert cli.status_code == 401
        assert _verify_ws_api_key(ws_client, "wrong-key") is False
        for _ in range(auth.KEY_FAILURES_PER_LOCKOUT - 5):
            assert client.get("/v1/models/status", headers=wrong).status_code == 401

        locked = client.get("/v1/models/status", headers=good)
        assert locked.status_code == 429
        assert locked.headers["retry-after"] == "30"
        login = client.post("/admin/api/login", json={"api_key": "management-key"})
        assert login.status_code == 429
        with pytest.raises(auth.KeyLockout):
            _verify_ws_api_key(ws_client, "management-key")

    def test_lockout_escalates_and_resets_on_success(self, monkeypatch):
        now = [0.0]
        monkeypatch.setattr(auth, "time", SimpleNamespace(monotonic=lambda: now[0]))
        remote = SimpleNamespace(client=SimpleNamespace(host="192.168.1.50"))

        def fail_until_locked():
            for _ in range(auth.KEY_FAILURES_PER_LOCKOUT):
                assert auth.check_api_key(remote, lambda: False) is False

        def retry_after():
            with pytest.raises(auth.KeyLockout) as exc_info:
                auth.check_api_key(remote, lambda: pytest.fail("key compared"))
            return exc_info.value.headers["Retry-After"]

        fail_until_locked()
        assert retry_after() == "30"
        now[0] += 30
        fail_until_locked()
        assert retry_after() == "300"
        now[0] += 300
        assert auth.check_api_key(remote, lambda: True) is True
        fail_until_locked()
        assert retry_after() == "30"

        # The Mac app reaches a LAN-IP bind from the server's own address.
        same_host = SimpleNamespace(
            client=SimpleNamespace(host="192.168.1.30"),
            scope={"server": ("192.168.1.30", 8000)},
            url=SimpleNamespace(hostname="192.168.1.30"),
            headers={},
        )
        for local in (_LOOPBACK_CLIENT, same_host):
            for _ in range(3 * auth.KEY_FAILURES_PER_LOCKOUT):
                assert auth.check_api_key(local, lambda: False) is False

    def test_pages_from_other_sites_share_one_budget(self):
        def loopback(url, headers):
            return SimpleNamespace(
                client=SimpleNamespace(host="127.0.0.1"),
                scope={"server": ("127.0.0.1", 8000)},
                url=URL(url),
                headers=headers,
            )

        other_site = loopback(
            "http://127.0.0.1:8000/v1/models", {"origin": "https://attacker.example"}
        )
        rebinding = loopback("http://attacker.example:8000/v1/models", {})
        own_socket = loopback(
            "ws://127.0.0.1:8000/v1/audio/realtime", {"origin": "http://127.0.0.1:8000"}
        )
        for _ in range(auth.KEY_FAILURES_PER_LOCKOUT):
            assert auth.check_api_key(other_site, lambda: False) is False
        with pytest.raises(auth.KeyLockout):
            auth.check_api_key(rebinding, lambda: pytest.fail("key compared"))
        assert auth.check_api_key(own_socket, lambda: True) is True
