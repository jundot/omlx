# SPDX-License-Identifier: Apache-2.0
"""Reuse the tokens of a recent prompt that shares a long text prefix with a new one.

Byte-level BPE behind a regex pre-tokenizer is local: once a re-encode from a
cut point reproduces the tokens a previous encode produced for the same text,
the rest of the shared prefix tokenizes the same way. A new text that shares a
long prefix with a recent one is therefore encoded from a cut a margin before
the end of the shared prefix, and the re-encoded margin must equal the cached
tokens exactly. Anything else falls back to a full encode, so the result is
always the tokenizer's own.
"""

from __future__ import annotations

import json
import threading
from typing import Any

from tokenizers.models import BPE

MIN_CHARS = 32_768
_MARGIN_CHARS = 256
_CHECK_TOKENS = 64
_ENTRIES = 4


class PrefixTokenCache:
    """Encodes texts without special tokens, reusing a recent shared prefix."""

    def __init__(self, backend: Any):
        self._backend = backend
        self._items: list[tuple[str, list[int], list[tuple[int, int]]]] = []
        self._lock = threading.Lock()
        self.reused = 0
        self.full = 0

    @staticmethod
    def _shared_chars(a: str, b: str) -> int:
        lo, hi = 0, min(len(a), len(b))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if a[:mid] == b[:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _reuse(self, text: str, item, shared: int):
        _, ids, offsets = item
        limit = shared - _MARGIN_CHARS
        lo, hi = 0, len(offsets)
        while lo < hi:
            mid = (lo + hi) // 2
            if offsets[mid][1] <= limit:
                lo = mid + 1
            else:
                hi = mid
        end = lo
        start_token = max(0, end - _CHECK_TOKENS)
        start = offsets[start_token][0]
        enc = self._backend.encode(text[start:], add_special_tokens=False)
        if enc.ids[: end - start_token] != ids[start_token:end]:
            return None
        return (
            ids[:start_token] + enc.ids,
            offsets[:start_token] + [(a + start, b + start) for a, b in enc.offsets],
        )

    def encode(self, text: str) -> list[int]:
        """``backend.encode(text, add_special_tokens=False).ids``, faster on shared prefixes."""
        with self._lock:
            items = list(self._items)
        best, shared = None, 0
        for item in items:
            n = self._shared_chars(item[0], text)
            if n > shared:
                best, shared = item, n
        result = None
        if shared >= MIN_CHARS:
            result = self._reuse(text, best, shared)
        if result is None:
            enc = self._backend.encode(text, add_special_tokens=False)
            result = (enc.ids, enc.offsets)
            self.full += 1
        else:
            self.reused += 1
        with self._lock:
            self._items.insert(0, (text, result[0], result[1]))
            del self._items[_ENTRIES:]
        return list(result[0])


def _byte_level_bpe(backend: Any) -> bool:
    pre_tokenizer = backend.pre_tokenizer
    if not isinstance(backend.model, BPE) or pre_tokenizer is None:
        return False
    try:
        spec = json.loads(pre_tokenizer.__getstate__())
    except Exception:
        # Custom tokenizers can use a non-serializable pre-tokenizer.
        return False

    def has_byte_level(node) -> bool:
        if not isinstance(node, dict):
            return False
        if node.get("type") == "ByteLevel":
            return True
        return any(has_byte_level(n) for n in node.get("pretokenizers") or [])

    return has_byte_level(spec)


def prefix_token_cache_for(tokenizer: Any) -> PrefixTokenCache | None:
    """A cache for ``tokenizer``, or None when it does not qualify.

    Only fast (``tokenizers``-backed) byte-level BPE tokenizers whose ``encode``
    adds no special tokens qualify, so the cache's ids equal
    ``tokenizer.encode(text)`` and the tokenization is local.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not _byte_level_bpe(backend):
        return None
    probe = "Probe text,\n  with spaces and a tab\t."
    no_specials = backend.encode(probe, add_special_tokens=False).ids
    if list(tokenizer.encode(probe)) != no_specials:
        return None
    return PrefixTokenCache(backend)


def encode_prompt(
    tokenizer: Any,
    cache: PrefixTokenCache | None,
    prompt: str,
    add_special_tokens: bool = True,
) -> list[int]:
    """``tokenizer.encode(prompt)``, through ``cache`` for long prompts."""
    if cache is not None and len(prompt) >= MIN_CHARS:
        return cache.encode(prompt)
    if add_special_tokens:
        return list(tokenizer.encode(prompt))
    return list(tokenizer.encode(prompt, add_special_tokens=False))
