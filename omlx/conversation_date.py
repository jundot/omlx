# SPDX-License-Identifier: Apache-2.0
"""Keep the date a chat template prints fixed while a conversation continues."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from datetime import date, datetime
from typing import Any

logger = logging.getLogger(__name__)

_STRFTIME_NOW = re.compile(r"""strftime_now\(\s*(['"])(.*?)\1\s*\)""")
_MAX_PROMPTS = 4096
_date_by_prompt_digest: OrderedDict[bytes, date] = OrderedDict()


def keep_conversation_date(
    target: Any, messages: list[dict[str, Any]], template_kwargs: dict[str, Any]
) -> None:
    """Render a continued conversation with the date of its earlier prompts.

    Templates that call ``strftime_now`` print the date near the start of the
    prompt, so a new date would miss the prefix cache for the whole conversation.
    A conversation continues when an earlier prompt held exactly the messages
    before one of its assistant turns.
    """
    template = getattr(target, "chat_template", None)
    if not isinstance(template, str) or not _STRFTIME_NOW.search(template):
        return
    now = datetime.now()
    started = None
    digest = hashlib.blake2b(template.encode(), digest_size=16)
    for message in messages:
        if message.get("role") == "assistant":
            started = _date_by_prompt_digest.get(digest.digest(), started)
        digest.update(repr(message).encode())
    started = started or now.date()
    _date_by_prompt_digest[digest.digest()] = started
    if len(_date_by_prompt_digest) > _MAX_PROMPTS:
        _date_by_prompt_digest.popitem(last=False)
    if started == now.date():
        return
    logger.debug("Rendering a continued conversation with its first date %s", started)
    # transformers turns callables in the template kwargs into strings, so the
    # date goes into the template text instead of a replaced strftime_now.
    shown = datetime.combine(started, now.time())
    template_kwargs.setdefault(
        "chat_template",
        _STRFTIME_NOW.sub(
            lambda call: f"{call[1]}{shown.strftime(call[2])}{call[1]}", template
        ),
    )
