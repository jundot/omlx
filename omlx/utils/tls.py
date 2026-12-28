# SPDX-License-Identifier: Apache-2.0
"""TLS listener validation for oMLX."""

from __future__ import annotations

import os
import ssl
from pathlib import Path


def normalize_tls_path(value: str) -> str:
    """Return an absolute TLS path with ``~`` expanded, or ``""``."""
    text = value.strip()
    if not text:
        return ""
    return os.path.abspath(os.path.expanduser(text))


def tls_config_error(enabled: bool, cert_file: str, key_file: str) -> str | None:
    """Return an error when the HTTPS listener configuration is invalid."""
    if type(enabled) is not bool:
        return "tls.enabled must be a boolean"
    if not enabled:
        return None
    if not cert_file or not key_file:
        return "TLS requires both a certificate chain and a private key."
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        context.load_cert_chain(
            str(Path(cert_file).expanduser()),
            str(Path(key_file).expanduser()),
            password="",
        )
    except OSError as exc:
        return f"TLS certificate chain and private key cannot be loaded: {exc}"
    return None
