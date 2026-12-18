# SPDX-License-Identifier: Apache-2.0
"""Ergo response protocol for an mlx-lm ``TokenizerWrapper``.

An Ergo assistant turn is ``<ctrl1>{reasoning}<ctrl2>{content}`` followed by
zero or more ``<ctrl3>{json}<ctrl4>`` tool calls, and ends on ``<ctrl100>``.
mlx-lm knows none of these markers, so out of the box the rank-zero server
returns reasoning, ``<ctrl2>`` and the call envelopes as plain content.

:func:`install_ergo_tokenizer_protocol` teaches a loaded wrapper the protocol:

* ``<ctrl1>``/``<ctrl2>`` become the thinking markers, so the server picks the
  right initial state from the prompt and splits reasoning from content.
* The streaming detokenizer writes every ``<ctrlN>`` control token as one
  private-use character. Markers are then matched on token ids in effect: the
  literal text ``<ctrl4>`` spelled by ordinary tokens (inside a file the model
  is writing, say) stays text and cannot end a call.
* ``TextStateMachine.from_tokenizer`` returns :class:`ErgoResponseMachine` for
  such a wrapper. Its reader withholds envelopes from content, ends reasoning
  on a call that starts inside it, never lets a control token through as text,
  and returns a call that fails to parse as content (with a warning) instead
  of letting the server drop it.
* Requests that do not say otherwise keep ``enable_thinking=False``, which is
  what Ergo got before this protocol existed (mlx-lm passes ``has_thinking``
  as the default).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from .tool_parser import CONTROL_SENTINEL_BASE

logger = logging.getLogger(__name__)

THINK_START = "<ctrl1>"
THINK_END = "<ctrl2>"
CALL_START = "<ctrl3>"
CALL_END = "<ctrl4>"

_ROLES = {
    THINK_START: "think_start",
    THINK_END: "think_end",
    CALL_START: "call_start",
    CALL_END: "call_end",
}
_CONTROL_TOKEN = re.compile(r"<ctrl\d+>")

# Ergo sometimes narrates its calls in the content as well as making them,
# e.g. ``[Calling tool: terminal({"command":"ls"})]`` next to the real
# ``<ctrl3>`` envelope. Once one such line is in the history it copies the
# habit, so a content line that is exactly such an echo is removed. It is
# never turned into a call: the echo can name a call the model did not make.
ECHO_PREFIXES = ("[Calling tool:", "[Tool call:")
_ECHO_LINE = re.compile(
    r"\[(?:Calling tool|Tool call):\s*[A-Za-z_][\w.-]*\s*(?:\(.*\)|\{.*\})?\s*\]\s*",
    re.DOTALL,
)
_SENTINEL_LIMIT = 0x1000


def _failed_call_text(payload: str, error: Exception, *, unclosed: bool) -> str:
    what = "Unfinished tool call" if unclosed else "Malformed tool call"
    return f"\n\n{what}, not executed ({error}):\n```json\n{payload}\n```\n"


def sentinel_for(token_id: int) -> str:
    return chr(CONTROL_SENTINEL_BASE + token_id)


def is_ergo_tokenizer(tokenizer: Any) -> bool:
    """True for a tokenizer with Ergo's chat format and control vocabulary."""
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return False
    return all(marker in vocab for marker in _ROLES) and "<ctrl100>" in vocab


def _control_token_ids(tokenizer: Any) -> dict[str, int]:
    vocab = tokenizer.get_vocab()
    return {
        token: token_id
        for token, token_id in vocab.items()
        if _CONTROL_TOKEN.fullmatch(token)
    }


class ErgoResponseMachine:
    """Splits Ergo output into content, reasoning and tool calls.

    Has the slice of ``mlx_lm.generate.TextStateMachine`` that the server
    uses: ``reader(state=...)`` returning a reader with ``feed``, ``finish``
    and ``stopped``.
    """

    def __init__(
        self,
        markers: dict[str, str],
        tool_parser: Callable[[str, Any], Any] | None,
    ):
        # Longest first, so a literal marker never loses to its own prefix.
        self.markers = dict(markers)
        for prefix in ECHO_PREFIXES:
            self.markers.setdefault(prefix, "echo")
        self.tool_parser = tool_parser
        ordered = sorted(self.markers, key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(m) for m in ordered))
        self._prefixes = {m[:i] for m in ordered for i in range(1, len(m))}

    def reader(self, *, state: str = "normal") -> ErgoResponseReader:
        return ErgoResponseReader(self, state=state)


class ErgoResponseReader:
    def __init__(self, machine: ErgoResponseMachine, *, state: str = "normal"):
        from mlx_lm.generate import TextStateMachine

        self._delta_type = TextStateMachine.Delta
        self._machine = machine
        self._state = state if state in ("normal", "reasoning", "tool") else "normal"
        self._held = ""
        self._tool = ""
        # Content held while it may be a call echo, up to the end of its line.
        self._echo: str | None = None

    @property
    def stopped(self) -> bool:
        return False

    def _close_echo(self, delta: Any, terminator: str = "") -> Any:
        text, self._echo = self._echo, None
        if _ECHO_LINE.fullmatch(text):
            logger.info("Ergo: dropped a call echo from content: %.120s", text)
            return delta
        return delta + self._delta_type(content=text + terminator)

    def _add(self, delta: Any, text: str) -> Any:
        if not text:
            return delta
        if self._echo is not None:
            line, newline, rest = text.partition("\n")
            self._echo += line
            if not newline:
                return delta
            delta = self._close_echo(delta, newline)
            return self._add(delta, rest)
        if self._state == "tool":
            self._tool += text
            return delta
        if self._state == "reasoning":
            return delta + self._delta_type(reasoning=text)
        return delta + self._delta_type(content=text)

    def _close_call(self, delta: Any, *, unclosed: bool = False) -> Any:
        payload = self._tool.strip()
        self._tool = ""
        self._state = "normal"
        if not payload:
            return delta
        parser = self._machine.tool_parser
        try:
            if parser is None:
                raise ValueError("no tool parser")
            parser(payload, None)
        except Exception as error:
            logger.warning(
                "Ergo %s tool call did not parse (%s: %s); returning it as content",
                "unclosed" if unclosed else "closed",
                type(error).__name__,
                error,
            )
            return self._add(
                delta, _failed_call_text(payload, error, unclosed=unclosed)
            )
        if unclosed:
            logger.warning("Ergo tool call was not closed before the end of output")
        return delta + self._delta_type(tool_calls=(payload,))

    def _on_marker(self, delta: Any, role: str, text: str = "") -> Any:
        if role == "echo":
            if self._echo is None and self._state == "normal":
                self._echo = text
                return delta
            # Inside reasoning, a call payload or a held echo it is just text.
            return self._add(delta, text)
        if self._echo is not None:
            delta = self._close_echo(delta)
        state = self._state
        if role == "think_start":
            if state == "normal":
                self._state = "reasoning"
        elif role == "think_end":
            # Inside a call this is the known quirk of a reasoning close
            # written into the payload; it is dropped either way.
            if state == "reasoning":
                self._state = "normal"
        elif role == "call_start":
            if state == "tool":
                # A new envelope before the previous one closed.
                delta = self._close_call(delta, unclosed=True)
            # A call that starts in reasoning ends the reasoning.
            self._state = "tool"
            self._tool = ""
        elif role == "call_end" and state == "tool":
            delta = self._close_call(delta)
        # Every other control token is dropped.
        return delta

    def feed(self, text: str) -> Any:
        delta = self._delta_type()
        text = self._held + text
        self._held = ""
        begin = 0
        for match in self._machine._pattern.finditer(text):
            delta = self._add(delta, text[begin : match.start()])
            marker = match.group(0)
            delta = self._on_marker(delta, self._machine.markers[marker], marker)
            begin = match.end()
        rest = text[begin:]
        # Hold back a tail that could still grow into a marker.
        for cut in range(min(len(rest), 16), 0, -1):
            if rest[-cut:] in self._machine._prefixes:
                self._held = rest[-cut:]
                rest = rest[:-cut]
                break
        return self._add(delta, rest)

    def finish(self, text: str = "") -> Any:
        delta = self.feed(text)
        held, self._held = self._held, ""
        delta = self._add(delta, held)
        if self._echo is not None:
            delta = self._close_echo(delta)
        if self._state == "tool":
            delta = self._close_call(delta, unclosed=True)
        return delta


def _install_sentinel_detokenizer(wrapper: Any, control_ids: dict[str, int]) -> bool:
    """Make the wrapper's detokenizer write control tokens as sentinels."""
    detokenizer = getattr(wrapper, "_detokenizer", None)
    tokenmap = getattr(detokenizer, "tokenmap", None)
    if not isinstance(tokenmap, list):
        return False
    if any(
        token_id >= min(len(tokenmap), _SENTINEL_LIMIT)
        for token_id in control_ids.values()
    ):
        return False
    tokenmap = list(tokenmap)
    for token_id in control_ids.values():
        tokenmap[token_id] = sentinel_for(token_id).encode("utf-8")
    # The wrapper hands out shallow copies, which share this list.
    detokenizer.tokenmap = tokenmap
    return True


def install_ergo_tokenizer_protocol(wrapper: Any) -> bool:
    """Install the Ergo protocol on an mlx-lm ``TokenizerWrapper``."""
    if getattr(wrapper, "_omlx_ergo_markers", None):
        return True
    if not is_ergo_tokenizer(wrapper):
        return False

    from .tool_parser import parse_tool_call, tool_call_end, tool_call_start

    control_ids = _control_token_ids(wrapper)
    wrapper._think_start = THINK_START
    wrapper._think_end = THINK_END
    wrapper._think_start_tokens = (control_ids[THINK_START],)
    wrapper._think_end_tokens = (control_ids[THINK_END],)
    if getattr(wrapper, "_tool_parser", None) is None:
        wrapper._tool_parser = parse_tool_call
    wrapper._tool_call_start = tool_call_start
    wrapper._tool_call_end = tool_call_end
    wrapper._tool_call_start_tokens = (control_ids[CALL_START],)
    wrapper._tool_call_end_tokens = (control_ids[CALL_END],)

    if _install_sentinel_detokenizer(wrapper, control_ids):
        markers = {
            sentinel_for(token_id): _ROLES.get(token, "drop")
            for token, token_id in control_ids.items()
        }
        mode = "token"
    else:
        markers = {token: _ROLES.get(token, "drop") for token in control_ids}
        mode = "text"
    wrapper._omlx_ergo_markers = markers

    apply_chat_template = wrapper.apply_chat_template

    def apply_chat_template_thinking_off_by_default(*args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return apply_chat_template(*args, **kwargs)

    wrapper.apply_chat_template = apply_chat_template_thinking_off_by_default
    logger.info(
        "Ergo protocol installed (%d control tokens, %s-level markers)",
        len(control_ids),
        mode,
    )
    return True


_STATE_MACHINE_PATCHED = False


def patch_text_state_machine() -> bool:
    """Route Ergo wrappers to :class:`ErgoResponseMachine`."""
    global _STATE_MACHINE_PATCHED
    if _STATE_MACHINE_PATCHED:
        return False
    from mlx_lm.generate import TextStateMachine

    original = TextStateMachine.from_tokenizer.__func__

    def from_tokenizer(cls, tokenizer):
        markers = getattr(tokenizer, "_omlx_ergo_markers", None)
        if markers:
            return ErgoResponseMachine(markers, getattr(tokenizer, "tool_parser", None))
        return original(cls, tokenizer)

    from_tokenizer.__wrapped__ = original
    TextStateMachine.from_tokenizer = classmethod(from_tokenizer)
    _STATE_MACHINE_PATCHED = True
    return True
