# SPDX-License-Identifier: Apache-2.0
"""TLS listener validation and client trust helpers for oMLX."""

from __future__ import annotations

import os
import ssl
from pathlib import Path


def normalize_tls_path(value: str) -> str:
    """Return an absolute TLS path with ``~`` expanded, or ``""``."""
    text = (value or "").strip()
    if not text:
        return ""
    return os.path.abspath(os.path.expanduser(text))


def tls_config_error(
    enabled: bool,
    cert_file: str,
    key_file: str,
    ca_bundle: str = "",
) -> str | None:
    """Return an error when the HTTPS listener configuration is invalid."""
    if type(enabled) is not bool:
        return "tls.enabled must be a boolean"
    if not isinstance(cert_file, str) or not isinstance(key_file, str):
        return "TLS certificate and private key paths must be strings."
    if not isinstance(ca_bundle, str):
        return "TLS CA bundle path must be a string."
    if not cert_file and not key_file:
        if enabled:
            return "TLS is enabled but no certificate chain and private key are configured."
        return None
    if not cert_file or not key_file:
        return "TLS requires both a certificate chain and a private key."
    if not enabled:
        return None

    cert_path = Path(cert_file).expanduser()
    key_path = Path(key_file).expanduser()
    if not cert_path.is_file():
        return f"TLS certificate file not found: {cert_file}"
    if not key_path.is_file():
        return f"TLS private key file not found: {key_file}"
    try:
        cert_text = cert_path.read_text(encoding="utf-8")
        key_text = key_path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"TLS certificate or private key could not be read: {exc}"
    if "BEGIN CERTIFICATE" not in cert_text:
        return "TLS certificate file must contain a PEM certificate chain."
    if "PRIVATE KEY" not in key_text:
        return "TLS private key file must contain a PEM private key."
    if "ENCRYPTED" in key_text:
        return "Encrypted TLS private keys are not supported."
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(cert_path), str(key_path))
    except (OSError, ssl.SSLError, ValueError) as exc:
        return f"TLS certificate and private key do not match or are invalid: {exc}"

    if ca_bundle:
        ca_path = Path(ca_bundle).expanduser()
        if not ca_path.is_file():
            return f"TLS CA bundle file not found: {ca_bundle}"
        try:
            ca_text = ca_path.read_text(encoding="utf-8")
        except OSError as exc:
            return f"TLS CA bundle could not be read: {exc}"
        if "BEGIN CERTIFICATE" not in ca_text:
            return "TLS CA bundle must contain a PEM certificate."
        try:
            ssl.create_default_context(cafile=str(ca_path))
        except (OSError, ssl.SSLError, ValueError) as exc:
            return f"TLS CA bundle is invalid: {exc}"
    return None


def client_ssl_context(ca_bundle: str = "") -> ssl.SSLContext:
    """Return a client context using the configured CA bundle or the default store."""
    path = normalize_tls_path(ca_bundle)
    if path:
        return ssl.create_default_context(cafile=path)
    return ssl.create_default_context()


def url_scheme(tls_enabled: bool) -> str:
    """Return the URL scheme for an oMLX listener."""
    return "https" if tls_enabled else "http"
