# SPDX-License-Identifier: Apache-2.0
"""Grammar-constrained decoding via xgrammar.

Provides a logits processor that enforces grammar constraints by masking
invalid tokens at sampling time.  Follows the same ``__call__(tokens, logits)``
interface used by :class:`ThinkingBudgetProcessor`.

Phase-awareness (thinking vs. output) is handled by the *grammar itself*
via xgrammar's structural tag API, not by this processor.  For thinking
models the grammar is compiled as a ``sequence`` of
``[tag(<think>, any_text, </think>), constrained_schema]`` so that the
bitmask is permissive during reasoning and constrained during output.
This keeps the processor simple and enables uniform batched bitmask
computation (parallel model forward || bitmask fill).

The processor supports two usage modes:

1. **Per-request** (original): call ``processor(tokens, logits)`` directly.
   Handles accept + bitmask fill + mask application in one call.

2. **Batched**: call ``processor.advance(tokens)`` to accept the previous
   token, then use ``BatchGrammarMatcher.batch_fill_next_token_bitmask``
   with the exposed ``matcher`` property to fill bitmasks in parallel
   across the batch, and apply the combined bitmask externally.
"""

import logging
import re
from typing import List, Optional

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)

# xgrammar keeps each compiled grammar for the compiler lifetime. Bound its LRU
# so distinct schemas cannot grow the process footprint without limit.
GRAMMAR_CACHE_LIMIT_BYTES = 1024**3

JSON_CONTAINER_SCHEMA = {"type": ["object", "array"]}
_NAMED_SCHEMAS = ("properties", "patternProperties", "$defs", "definitions")


def _search_pattern(pattern: str) -> str:
    flag = "(?i)" if pattern.startswith("(?i)") else ""
    branches: list[list[str]] = [[]]
    depth = 0
    tokens = re.findall(r"\\.|\[(?:\\.|[^\]\\])*\]|.", pattern[len(flag) :], re.DOTALL)
    for token in tokens:
        depth += (token == "(") - (token == ")")
        if token == "|" and depth == 0:
            branches.append([])
        else:
            branches[-1].append(token)
    if any("^" in branch[1:] or "$" in branch[:-1] for branch in branches):
        return pattern
    any_text = r"[\s\S]*"
    return flag + "|".join(
        ("" if branch[:1] == ["^"] else any_text)
        + "".join(branch)
        + ("" if branch[-1:] == ["$"] else any_text)
        for branch in branches
    )


def with_search_patterns(schema):
    """Rewrite every ``pattern`` of a JSON Schema to match anywhere in the string."""
    # xgrammar: patterns match the whole string, https://github.com/mlc-ai/xgrammar/issues/838
    if isinstance(schema, list):
        return [with_search_patterns(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    converted = {}
    for key, value in schema.items():
        if key == "pattern" and isinstance(value, str):
            value = _search_pattern(value)
        elif key in _NAMED_SCHEMAS and isinstance(value, dict):
            rename = _search_pattern if key == "patternProperties" else str
            value = {
                rename(name): with_search_patterns(item) for name, item in value.items()
            }
        elif key not in ("const", "enum", "default", "examples"):
            value = with_search_patterns(value)
        converted[key] = value
    return converted


def with_tool_call_alternative(output_format: dict, begin: str, end: str) -> dict:
    """Allow a tool response independently of the final answer's format.

    Keep tool payload validation with the existing output parser.
    """
    payload_pattern = r"[\s\S]*" if end else r"[\s\S]+"
    tool_format = {
        "type": "regex",
        "pattern": re.escape(begin) + payload_pattern + re.escape(end),
    }

    whitespace = {"type": "regex", "pattern": r"[ \t\r\n]{0,32}"}
    tool_calls = {"type": "sequence", "elements": [whitespace, tool_format, whitespace]}
    if output_format["type"] == "json_schema":
        output_format = {
            "type": "sequence",
            "elements": [
                whitespace,
                {
                    "type": "json_schema",
                    "json_schema": output_format["json_schema"]
                    or JSON_CONTAINER_SCHEMA,
                    "max_whitespace_cnt": 32,
                },
                whitespace,
            ],
        }
    return {"type": "or", "elements": [output_format, tool_calls]}


def create_grammar_compiler(
    tokenizer, model, *, stop_token_ids, cache_limit_bytes=GRAMMAR_CACHE_LIMIT_BYTES
):
    """Create an xgrammar GrammarCompiler for the given tokenizer and model.

    Returns None if vocab_size cannot be determined.
    """
    from .._torch_stub import install as _install_torch_stub
    _install_torch_stub()
    import xgrammar as xgr

    from ..utils.tokenizer import resolve_vocab_size, unwrap_tokenizer

    hf_tokenizer = unwrap_tokenizer(tokenizer)
    vocab_size = resolve_vocab_size(model)
    kwargs = {"stop_token_ids": sorted(stop_token_ids)}
    if vocab_size is not None:
        kwargs["vocab_size"] = vocab_size

    tokenizer_info = xgr.TokenizerInfo.from_huggingface(hf_tokenizer, **kwargs)
    return xgr.GrammarCompiler(tokenizer_info, cache_limit_bytes=cache_limit_bytes)


def mark_grammar_thinking_phase(
    compiled_grammar, *, enabled: bool, optional: bool = False
):
    """Record whether oMLX compiled a separate reasoning phase.

    Metadata travels with the Python CompiledGrammar wrapper through every
    engine path. Bare or externally compiled grammars are conservative by
    default: their accepted tokens need not include a forced thinking close.
    An optional phase is opened by the model, not by the prompt, so a thinking
    budget must wait for the opener before it counts.
    """
    from .._torch_stub import install as _install_torch_stub

    _install_torch_stub()
    import xgrammar as xgr

    if isinstance(compiled_grammar, xgr.CompiledGrammar):
        compiled_grammar._omlx_has_thinking_phase = enabled
        compiled_grammar._omlx_thinking_phase_optional = optional
    return compiled_grammar


def compile_prefilled_think_grammar(
    compiler,
    fmt: dict,
    *,
    thinking: bool,
    max_whitespace_cnt: int,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
):
    """Compile an answer after a prompt-prefilled thinking tag pair."""
    if fmt["type"] == "json_schema":
        fmt = {
            "type": "sequence",
            "elements": [
                {"type": "regex", "pattern": rf"[ \t\r\n]{{0,{max_whitespace_cnt}}}"},
                {
                    **fmt,
                    "json_schema": fmt["json_schema"] or JSON_CONTAINER_SCHEMA,
                    "max_whitespace_cnt": max_whitespace_cnt,
                },
            ],
        }
    output = fmt
    if thinking:
        output = {
            "type": "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "",
                    "content": {
                        "type": "any_text",
                        "excludes": [open_tag, close_tag],
                    },
                    "end": close_tag,
                },
                fmt,
            ],
        }
    return mark_grammar_thinking_phase(
        compiler.compile_structural_tag({"type": "structural_tag", "format": output}),
        enabled=thinking,
    )


def compile_qwen4_grammar(
    compiler, fmt: dict, *, thinking: bool, max_whitespace_cnt: int
):
    """Compile an answer after Qwen4's prefilled thinking control tokens."""
    return compile_prefilled_think_grammar(
        compiler,
        fmt,
        thinking=thinking,
        max_whitespace_cnt=max_whitespace_cnt,
    )


def compile_mistral5_grammar(compiler, fmt: dict, *, max_whitespace_cnt: int):
    """Compile an answer after Mistral 5's model-opened [THINK] phase."""
    if fmt["type"] == "json_schema":
        fmt = {
            "type": "sequence",
            "elements": [
                {"type": "regex", "pattern": rf"[ \t\r\n]{{0,{max_whitespace_cnt}}}"},
                {**fmt, "max_whitespace_cnt": max_whitespace_cnt},
            ],
        }
    thought = {
        "type": "tag",
        "begin": "[THINK]",
        "content": {"type": "any_text", "excludes": ["[THINK]", "[/THINK]"]},
        "end": "[/THINK]",
    }
    output = {
        "type": "or",
        "elements": [{"type": "sequence", "elements": [thought, fmt]}, fmt],
    }
    return mark_grammar_thinking_phase(
        compiler.compile_structural_tag({"type": "structural_tag", "format": output}),
        enabled=True,
        optional=True,
    )


class GrammarConstraintProcessor:
    """Logits processor that enforces grammar constraints via xgrammar bitmask.

    The matcher follows the token history each call receives (see :meth:`sync`).

    Args:
        compiled_grammar: An ``xgrammar.CompiledGrammar`` instance.  For
            thinking models this should already encode the thinking phase
            (compiled from a structural tag).
        vocab_size: Model vocabulary size (from model config, not tokenizer).
    """

    def __init__(self, compiled_grammar, vocab_size: int):
        from .._torch_stub import install as _install_torch_stub
        _install_torch_stub()
        import xgrammar as xgr
        from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx

        self._matcher = xgr.GrammarMatcher(compiled_grammar)
        self._vocab_size = vocab_size
        self._apply_mask = apply_token_bitmask_mlx

        bitmask_width = (vocab_size + 31) // 32
        self._bitmask = np.full((1, bitmask_width), -1, dtype=np.int32)
        self._terminated = False
        self._first_call = True
        self._pending = False
        self._base: int | None = None
        self._committed = 0
        self._speculative: list[tuple[int, bool]] = []

    def sync(self, tokens) -> None:
        """Roll the matcher back to the prefix it shares with ``tokens`` and accept
        the rest, up to the first token the grammar rejects. Committed tokens are
        not read."""
        if self._terminated and not self._speculative:
            return
        if self._base is None:
            self._base = len(tokens)
        want: list[int] = []
        if len(tokens) - self._base > self._committed:
            want = tokens[self._base + self._committed :].tolist()
        held = [token_id for token_id, _ in self._speculative]
        shared = min(len(held), len(want))
        keep = shared
        if held[:shared] != want[:shared]:
            keep = next(i for i in range(shared) if held[i] != want[i])
        undone = sum(accepted for _, accepted in self._speculative[keep:])
        del self._speculative[keep:]
        if undone:
            self._matcher.rollback(undone)
        stopped = not all(accepted for _, accepted in self._speculative)
        for token_id in want[keep:]:
            accepted = (
                not stopped
                and not self._matcher.is_terminated()
                and self._matcher.accept_token(token_id)
            )
            stopped = not accepted
            self._speculative.append((token_id, accepted))
        self._terminated = self._matcher.is_terminated()

    # ------------------------------------------------------------------
    # Per-request mode (original interface)
    # ------------------------------------------------------------------

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        self.sync(tokens)
        if self._terminated:
            return logits

        self._pending = True
        self._bitmask.fill(-1)
        self._matcher.fill_next_token_bitmask(self._bitmask)
        # xgrammar: since 0.2.9 a stop token can match as text and end the grammar.
        if not self._matcher.is_completed():
            words = self._bitmask.view(np.uint32)
            for token_id in self._matcher.stop_token_ids:
                words[0, token_id // 32] &= ~np.uint32(1 << token_id % 32)

        mx_bitmask = mx.array(self._bitmask)
        return self._apply_mask(mx_bitmask, logits, self._vocab_size)

    def discard_pending(self) -> None:
        """Forget the in-flight token; its row was dropped before it was sent."""
        self._pending = False

    def accept_token(self, token_id: int) -> None:
        """Accept a generated token to advance matcher state."""
        self._pending = False
        if self._terminated:
            return
        accepted = self._matcher.accept_token(token_id)
        if not accepted:
            logger.warning("GrammarMatcher rejected token %d", token_id)
        self._committed += len(self._speculative) + 1
        self._speculative.clear()
        if self._matcher.is_terminated():
            self._terminated = True

    @property
    def pending(self) -> bool:
        """True when a token was sampled for this row and not yet accepted.

        The flag lives on the processor rather than on the generation batch
        because ``GenerationBatch.extend()`` merges rows primed by a
        *different* batch instance, each with its own token already sampled;
        only per-row state survives that merge and the matching ``filter()``.
        """
        return self._pending

    # ------------------------------------------------------------------
    # Batched mode helpers
    # ------------------------------------------------------------------

    @property
    def matcher(self):
        """Return the underlying ``xgrammar.GrammarMatcher``."""
        return self._matcher

    @property
    def is_terminated(self) -> bool:
        return self._terminated

    def advance(self, tokens: mx.array) -> bool:
        """Accept the previous token and advance grammar state.

        Call this *instead of* ``__call__`` when using batched bitmask
        filling.  Returns ``True`` if the matcher is still active (not
        terminated) and should participate in the next
        ``batch_fill_next_token_bitmask`` call.
        """
        if self._terminated:
            return False

        if self._first_call:
            self._first_call = False
        elif len(tokens) > 0:
            last_token = int(tokens[-1])
            if not self._matcher.accept_token(last_token):
                logger.warning("GrammarMatcher rejected token %d", last_token)
            if self._matcher.is_terminated():
                self._terminated = True
                return False

        return True
