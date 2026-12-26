# SPDX-License-Identifier: Apache-2.0
"""Keep the date a chat template prints fixed while a conversation runs over midnight."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import OrderedDict
from datetime import date, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

_STRFTIME_NOW = re.compile(r"""strftime_now\(\s*(['"])(.*?)\1\s*\)""")
_MAX_PROMPTS = 4096
_MAX_PAUSE = timedelta(hours=1)
# Prompt digest -> the date it printed and when it was rendered.
_rendered_prompts: OrderedDict[bytes, tuple[date, datetime]] = OrderedDict()


def keep_conversation_date(
    target: Any, messages: list[dict[str, Any]], template_kwargs: dict[str, Any]
) -> None:
    """Render a conversation that runs over midnight with the date it had before.

    Templates that call ``strftime_now`` print the date near the start of the
    prompt, so a new date would miss the prefix cache for the whole conversation.
    A conversation continues when an earlier prompt held exactly the messages
    before one of its assistant turns. It gets today's date after a pause of
    ``_MAX_PAUSE`` and once its date is more than a day old.
    """
    template = getattr(target, "chat_template", None)
    if not isinstance(template, str) or not _STRFTIME_NOW.search(template):
        return
    now = datetime.now()
    earlier = None
    digest = hashlib.blake2b(template.encode(), digest_size=16)
    for message in messages:
        if message.get("role") == "assistant":
            earlier = _rendered_prompts.get(digest.digest(), earlier)
        digest.update(repr(message).encode())
    shown_date = now.date()
    if earlier is not None:
        printed, rendered = earlier
        if now - rendered <= _MAX_PAUSE and shown_date - printed <= timedelta(days=1):
            shown_date = printed
    key = digest.digest()
    _rendered_prompts[key] = (shown_date, now)
    _rendered_prompts.move_to_end(key)
    if len(_rendered_prompts) > _MAX_PROMPTS:
        _rendered_prompts.popitem(last=False)
    if shown_date == now.date():
        return
    logger.debug("Rendering a continued conversation with its date %s", shown_date)
    # transformers turns callables in the template kwargs into strings, so the
    # date goes into the template text instead of a replaced strftime_now.
    shown = datetime.combine(shown_date, now.time())
    template_kwargs.setdefault(
        "chat_template",
        _STRFTIME_NOW.sub(
            lambda call: f"{call[1]}{shown.strftime(call[2])}{call[1]}", template
        ),
    )
