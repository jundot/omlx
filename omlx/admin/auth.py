# SPDX-License-Identifier: Apache-2.0
"""Authentication utilities for the oMLX admin panel.

This module provides session-based authentication using signed tokens
and API key verification for admin panel access.
"""

import hashlib
import ipaddress
import logging
import math
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException, Request, WebSocket
from fastapi.responses import Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from starlette.requests import HTTPConnection

from ..utils.network import is_loopback_bind_host

logger = logging.getLogger(__name__)

# Session configuration
SESSION_COOKIE_NAME = "omlx_admin_session"
SESSION_MAX_AGE = 86400  # 24 hours in seconds
REMEMBER_ME_MAX_AGE = 2592000  # 30 days in seconds
AUTO_LOGIN_TOKEN_MAX_AGE = 60  # Short-lived, single-use browser handoff
_AUTO_LOGIN_TOKEN_LIMIT = 128
_auto_login_tokens: dict[str, float] = {}
_auto_login_tokens_lock = threading.Lock()

# Secret key for signing session tokens
# Use environment variable if set, otherwise generate a random key
# Note: Random key means sessions won't persist across server restarts
# This is a fallback; init_auth() should be called with a persistent key
SECRET_KEY = os.environ.get("OMLX_SECRET_KEY") or secrets.token_hex(32)

# Initialize the serializer for creating and verifying session tokens
_serializer = URLSafeTimedSerializer(SECRET_KEY)

# Global settings getter (set by init_auth)
_get_global_settings = None

# Browser requests are redirected to the login page only while it is served.
_web_ui_enabled = True


def init_auth(secret_key: str, global_settings_getter=None) -> None:
    """Initialize authentication with a persistent secret key.

    Should be called during server startup with the secret key from settings.
    Environment variable OMLX_SECRET_KEY takes priority if set.

    Args:
        secret_key: The secret key from settings.json for signing tokens.
        global_settings_getter: Optional callable that returns GlobalSettings.
    """
    global _serializer, SECRET_KEY, _get_global_settings
    # Rotating/reinitializing auth must revoke outstanding browser handoffs.
    with _auto_login_tokens_lock:
        _auto_login_tokens.clear()
    # Environment variable takes priority over settings
    key = os.environ.get("OMLX_SECRET_KEY") or secret_key
    SECRET_KEY = key
    _serializer = URLSafeTimedSerializer(key)
    if global_settings_getter is not None:
        _get_global_settings = global_settings_getter


def set_web_ui_enabled(enabled: bool) -> None:
    """Record whether the server serves the browser admin pages."""
    global _web_ui_enabled
    _web_ui_enabled = enabled


def web_ui_enabled() -> bool:
    """Return whether the server serves the browser admin pages."""
    return _web_ui_enabled


def create_session_token(remember: bool = False) -> str:
    """Create a signed session token for admin authentication.

    Args:
        remember: If True, the token payload includes a remember flag
                  for extended session duration (30 days).

    Returns:
        A URL-safe signed token string containing admin session data.

    Example:
        >>> token = create_session_token()
        >>> verify_session_token(token)
        True
    """
    payload = {"admin": True, "remember": remember}
    return _serializer.dumps(payload)


def create_auto_login_token(now: float | None = None) -> str:
    """Create a short-lived, single-use token for handing a session to a browser.

    The main API key never enters the URL. Only a SHA-256 digest of the random
    token is retained, and the bounded store opportunistically drops expired
    entries on every issue.
    """
    issued_at = time.monotonic() if now is None else now
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    with _auto_login_tokens_lock:
        expired = [
            key
            for key, expires_at in _auto_login_tokens.items()
            if expires_at <= issued_at
        ]
        for key in expired:
            _auto_login_tokens.pop(key, None)
        if len(_auto_login_tokens) >= _AUTO_LOGIN_TOKEN_LIMIT:
            oldest = min(_auto_login_tokens, key=lambda key: _auto_login_tokens[key])
            _auto_login_tokens.pop(oldest, None)
        _auto_login_tokens[digest] = issued_at + AUTO_LOGIN_TOKEN_MAX_AGE
    return token


def consume_auto_login_token(token: str, now: float | None = None) -> bool:
    """Atomically consume a browser handoff token; replay and expiry fail closed."""
    if not token:
        return False
    checked_at = time.monotonic() if now is None else now
    digest = hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()
    with _auto_login_tokens_lock:
        expires_at = _auto_login_tokens.pop(digest, None)
    return expires_at is not None and expires_at > checked_at


def verify_session_token(token: str, max_age: int = SESSION_MAX_AGE) -> bool:
    """Verify and decode a session token.

    The max_age is determined by the token's remember flag:
    - remember=True: 30 days
    - remember=False (default): 24 hours

    Args:
        token: The signed session token to verify.
        max_age: Maximum age of the token in seconds. Defaults to 24 hours.
                 This is overridden by the token's remember flag.

    Returns:
        True if the token is valid and not expired, False otherwise.

    Example:
        >>> token = create_session_token()
        >>> verify_session_token(token)
        True
        >>> verify_session_token("invalid_token")
        False
    """
    try:
        # First load without max_age check to read the remember flag
        data = _serializer.loads(token, max_age=None)
        if data.get("admin", False) is not True:
            return False

        # Determine the appropriate max_age based on remember flag
        effective_max_age = (
            REMEMBER_ME_MAX_AGE if data.get("remember", False) else max_age
        )

        # Re-validate with the correct max_age
        data = _serializer.loads(token, max_age=effective_max_age)
        return data.get("admin", False) is True
    except (BadSignature, SignatureExpired):
        return False


def compare_keys(provided_key: str, expected_key: str) -> bool:
    """Compare two API keys in constant time, tolerating any str input.

    secrets.compare_digest raises TypeError when given str arguments that
    contain non-ASCII characters, which turns a bad client key into an
    unhandled 500 instead of a 401. Comparing UTF-8 bytes accepts any
    input while keeping the constant-time guarantee. surrogatepass covers
    lone surrogates, which json.loads can produce from escape sequences
    and which strict UTF-8 encoding rejects.

    Both arguments must be str; None is the caller's responsibility.

    Args:
        provided_key: The key supplied by the client (untrusted).
        expected_key: The configured key to compare against.

    Returns:
        True if the keys match, False otherwise.
    """
    return secrets.compare_digest(
        provided_key.encode("utf-8", "surrogatepass"),
        expected_key.encode("utf-8", "surrogatepass"),
    )


def fingerprint_key(api_key: str) -> str:
    """Return a short, non-reversible fingerprint of an API key for logging.

    Logging a rejected key verbatim leaks the client's secret into the server
    log. A truncated SHA-256 digest lets operators correlate repeated
    rejections of the same key without exposing the key itself. surrogatepass
    matches compare_keys() so any str the auth path accepts can be
    fingerprinted, including lone surrogates from json escape sequences.

    Args:
        api_key: The (untrusted) key to fingerprint. Empty string is allowed.

    Returns:
        The first 8 hex characters of the SHA-256 digest of the UTF-8 bytes.
    """
    digest = hashlib.sha256(api_key.encode("utf-8", "surrogatepass")).hexdigest()
    return digest[:8]


def verify_api_key(api_key: str, server_api_key: str) -> bool:
    """Verify an API key using constant-time comparison.

    This function uses constant-time comparison to prevent timing attacks
    when comparing the provided API key with the server's API key.

    Args:
        api_key: The API key provided by the client.
        server_api_key: The server's configured API key.

    Returns:
        True if the API keys match, False otherwise.

    Example:
        >>> verify_api_key("secret123", "secret123")
        True
        >>> verify_api_key("wrong", "secret123")
        False
    """
    if not api_key or not server_api_key:
        return False
    return compare_keys(api_key, server_api_key)


def verify_any_api_key(api_key: str, main_key: str, sub_keys: list) -> bool:
    """Verify an API key against the main key and all sub keys.

    Uses constant-time comparison for each key to prevent timing attacks.
    Checks the main key first, then iterates through sub keys.

    Args:
        api_key: The API key provided by the client.
        main_key: The server's main API key.
        sub_keys: List of SubKeyEntry objects with .key attribute.

    Returns:
        True if the API key matches any configured key, False otherwise.
    """
    if not api_key:
        return False
    # Check main key
    if main_key and compare_keys(api_key, main_key):
        return True
    # Check sub keys
    for sk in sub_keys:
        if sk.key and compare_keys(api_key, sk.key):
            return True
    return False


# Wrong API keys allowed per remote client before each lockout.
KEY_FAILURES_PER_LOCKOUT = 8
KEY_FIRST_LOCKOUT_SECONDS = 30
KEY_REPEAT_LOCKOUT_SECONDS = 300
_MAX_TRACKED_CLIENTS = 4096


@dataclass(slots=True)
class _KeyFailures:
    failures: int = 0
    locked_before: bool = False
    locked_until: float = 0.0


# Insertion order is least recently failed first.
_key_failures: dict[str, _KeyFailures] = {}
_key_failures_lock = threading.Lock()


class KeyLockout(HTTPException):
    """Raised while a client is locked out after repeated wrong API keys."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(
            status_code=429,
            detail=f"Too many wrong API keys. Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def _client_key(conn: HTTPConnection) -> str | None:
    """Return the failure-budget key for a client, or None for this machine."""
    host = getattr(getattr(conn, "client", None), "host", None)
    if not isinstance(host, str):
        return "unknown"
    # A peer with the local socket address is this machine on a LAN-IP bind.
    server = getattr(conn, "scope", {}).get("server") or (None,)
    if is_loopback_bind_host(host) or host == server[0]:
        return None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    # Count an IPv4 client the same on IPv4 and dual-stack sockets.
    return str(getattr(address, "ipv4_mapped", None) or address)


def check_api_key(conn: HTTPConnection, verify: Callable[[], bool]) -> bool:
    """Run one API key comparison under the client's failure budget.

    Every endpoint that accepts an API key calls this, so all of them share
    one budget per client. A locked-out client gets KeyLockout before the
    key is compared. Clients on this machine are not limited.
    """
    client = _client_key(conn)
    if client is None:
        return verify()
    with _key_failures_lock:
        now = time.monotonic()
        state = _key_failures.get(client)
        if state is not None and state.locked_until > now:
            raise KeyLockout(math.ceil(state.locked_until - now))
        if verify():
            _key_failures.pop(client, None)
            return True
        if state is None:
            if len(_key_failures) >= _MAX_TRACKED_CLIENTS:
                # Drop active lockouts only when no other entry is left.
                oldest = next(
                    (k for k, v in _key_failures.items() if v.locked_until <= now),
                    next(iter(_key_failures)),
                )
                del _key_failures[oldest]
            state = _key_failures[client] = _KeyFailures()
        else:
            _key_failures[client] = _key_failures.pop(client)
        state.failures += 1
        if state.failures >= KEY_FAILURES_PER_LOCKOUT:
            seconds = (
                KEY_REPEAT_LOCKOUT_SECONDS
                if state.locked_before
                else KEY_FIRST_LOCKOUT_SECONDS
            )
            state.failures = 0
            state.locked_before = True
            state.locked_until = now + seconds
            logger.warning(
                "Locked out %s for %ds after %d wrong API keys",
                client,
                seconds,
                KEY_FAILURES_PER_LOCKOUT,
            )
        return False


def validate_api_key(api_key: str) -> tuple[bool, str]:
    """Validate API key format requirements.

    Rules:
    - Minimum 4 characters
    - No whitespace characters (space, tab, newline, etc.)
    - Printable characters only (no control characters)
    - ASCII characters only

    The ASCII-only rule is not cosmetic: HTTP request headers are decoded as
    latin-1 by the ASGI layer, so a client cannot transmit a non-ASCII key
    intact. A configured key such as "café" therefore starts the server
    fine but can never be matched over the wire, yielding silent 401s on every
    authenticated request. Rejecting it at configuration time surfaces the
    misconfiguration immediately instead.

    Args:
        api_key: The API key string to validate.

    Returns:
        Tuple of (is_valid, error_message). Error message is empty if valid.
    """
    if len(api_key) < 4:
        return False, "API key must be at least 4 characters"
    if any(c.isspace() for c in api_key):
        return False, "API key must not contain whitespace"
    if not api_key.isprintable():
        return False, "API key must contain only printable characters"
    if not api_key.isascii():
        return False, "API key must contain only ASCII characters"
    return True, ""


def verify_session(request: Request | WebSocket) -> bool:
    """Verify if the request has a valid admin session.

    Checks for a valid session cookie in the request (HTTP or WebSocket:
    same-origin browser WebSocket handshakes carry the cookie too).

    Args:
        request: The FastAPI request or websocket object.

    Returns:
        True if the session is valid, False otherwise.
    """
    cookies = getattr(request, "cookies", None)
    if not cookies:
        return False
    token = cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return False
    return verify_session_token(token)


def session_cookie_secure(request: Request) -> bool:
    """Whether the admin session cookie should carry the Secure attribute.

    Follows ``auth.session_cookie_secure``: ``always``/``never`` are literal;
    ``auto`` sets it only when the ASGI request scheme is HTTPS. Deployments
    behind a TLS tunnel or reverse proxy whose upstream hop is HTTP must set
    ``always`` explicitly; client-controlled forwarded headers are not trusted.
    """
    mode = "auto"
    if _get_global_settings is not None:
        gs = _get_global_settings()
        if gs is not None:
            mode = (getattr(gs.auth, "session_cookie_secure", None) or "auto").lower()
    if mode == "always":
        return True
    if mode == "never":
        return False
    scheme = getattr(getattr(request, "url", None), "scheme", None)
    return scheme == "https"


def set_session_cookie(response: Response, request: Request, token: str, max_age: int) -> None:
    """Set the admin session cookie with the right flags for this request."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=session_cookie_secure(request),
        max_age=max_age,
    )


def _bearer_token(request: Request) -> Optional[str]:
    """Return the Bearer token from the Authorization header, if any."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return token.strip()


async def require_admin(request: Request) -> bool:
    """FastAPI dependency to require admin authentication.

    This dependency can be used in route definitions to protect
    admin-only endpoints. It accepts a valid session cookie or the main
    API key as a Bearer token.

    Args:
        request: The FastAPI request object (injected by FastAPI).

    Returns:
        True if authentication is successful.

    Raises:
        HTTPException: 401 Unauthorized if not authenticated.

    Example:
        >>> from fastapi import Depends
        >>> @app.get("/admin/settings")
        ... async def get_settings(is_admin: bool = Depends(require_admin)):
        ...     return {"settings": "..."}
    """
    # Skip admin auth when skip_api_key_verification is enabled
    if _get_global_settings is not None:
        gs = _get_global_settings()
        if gs is not None and gs.auth.skip_api_key_verification:
            from ..server import _server_state
            from ..utils.network import is_loopback_bind

            active_host = gs.server.host
            if getattr(_server_state, "global_settings", None) is gs:
                bind_host = getattr(_server_state, "bind_host", None)
                if isinstance(bind_host, str):
                    active_host = bind_host
            if is_loopback_bind(active_host):
                return True

    # Explicit credentials take precedence over the browser session. A revoked
    # or malformed key must not be masked by a still-valid admin cookie.
    has_authorization = "authorization" in request.headers
    has_x_api_key = "x-api-key" in request.headers
    if has_authorization or has_x_api_key:
        token = _bearer_token(request)
        if token is None and has_x_api_key:
            token = request.headers.get("x-api-key")
        gs = _get_global_settings() if _get_global_settings is not None else None
        main_key = gs.auth.api_key if gs is not None else None
        if token and main_key and check_api_key(
            request, lambda: verify_api_key(token, main_key)
        ):
            return True
        if token:
            logger.warning("Rejected admin API key (fp=%s)", fingerprint_key(token))
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if verify_session(request):
        return True

    # Browser requests (Accept: text/html) get redirected to login page.
    accept = request.headers.get("accept", "")
    if "text/html" in accept and _web_ui_enabled:
        raise _RedirectToLogin()
    raise HTTPException(
        status_code=401,
        detail="Admin authentication required",
        headers={"WWW-Authenticate": "Cookie"},
    )


class _RedirectToLogin(Exception):
    """Raised to trigger a redirect to the admin login page."""
    pass
