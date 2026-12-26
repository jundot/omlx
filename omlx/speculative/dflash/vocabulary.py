# SPDX-License-Identifier: Apache-2.0
"""Head rows a draft proposes from, chosen by the scripts of recent tokens.

A draft block reads the target's whole vocabulary head to rank its candidates.
Text stays in a few scripts for long stretches, so while a row's recent tokens
all belong to the same few parts of the vocabulary the draft scores those
parts' rows alone. The target still verifies over the whole head: only the
proposals can change, never what a request outputs.

The vocabulary is split into segments from the tokenizer alone:

* ranges: runs of ids that one script dominates (a BPE vocabulary keeps its
  first merges, and often whole scripts, in id order), read in place;
* groups: the tokens of one script scattered outside every range, gathered
  into a copy of their rows by the first block that scores them;
* the tail: the added tokens (chat, tool and thinking markers).

The first range and the tail are always scored. A vocabulary whose ids do not
start with a range (its merges mix scripts from the first id) always scores
its most common script instead: that script's ranges, and a group of its
entries and the script-neutral ones outside every range. A token outside every
segment, or a selection that would cover most of the head anyway, scores the
whole head.

A group costs memory for its copy of the head rows. One script's group holds at
most ``_GROUP_MAX_ROWS`` rows, and the always scored segments together at most
``_SELECTION_MAX_VOCAB_SHARE`` of the head.
"""

from __future__ import annotations

import logging
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.custom_kernels import matrix_rows_qmm

logger = logging.getLogger(__name__)

RECENT_TOKENS = 64

_SCAN_BLOCK_TOKENS = 1024
_RANGE_MIN_SCRIPT_SHARE = 0.9
_RANGE_MIN_TOKENS = 8 * _SCAN_BLOCK_TOKENS
_GROUP_MAX_ROWS = 32768
_SELECTION_MAX_VOCAB_SHARE = 0.75
# mlx: the multi-row quantized matmul kernels take output rows in whole tiles of 32
_KERNEL_TILE_ROWS = 64
# metal: the top-k kernels compile once per logit width
_LOGIT_WIDTH_STEP = 16384

_NEUTRAL = "common"
_UNCOVERED = -1

_LEAD_BYTE_SCRIPTS = (
    (0xEA, 0xED, "hangul"),
    (0xE4, 0xE9, "cjk"),
    (0xE3, 0xE3, "kana"),
    (0xD0, 0xD3, "cyrillic"),
    (0xD8, 0xDB, "arabic"),
    (0xCE, 0xCF, "greek"),
)
_SCRIPT_ALIASES = {
    "kangxi": "cjk",
    "ideographic": "cjk",
    "fullwidth": "cjk",
    "hiragana": "kana",
    "katakana": "kana",
    "katakana-hiragana": "kana",
    "halfwidth": "kana",
}


def _byte_level_bpe_table() -> dict[str, int]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAD))
        + list(range(0xAE, 0x100))
    )
    table = {chr(byte): byte for byte in printable}
    shifted = 0
    for byte in range(256):
        if byte not in printable:
            table[chr(256 + shifted)] = byte
            shifted += 1
    return table


_BYTE_OF_CHAR = _byte_level_bpe_table()


def token_script(token: str | None) -> str | None:
    """Script of the first letter of a vocabulary entry.

    ``"common"`` for an entry without a letter (spaces, digits, punctuation)
    and None for an id the tokenizer does not name. A byte-level BPE entry cut
    inside a character is judged by its lead byte.
    """
    if token is None:
        return None
    raw = None
    if all(char in _BYTE_OF_CHAR for char in token):
        raw = bytes(_BYTE_OF_CHAR[char] for char in token)
        text = raw.decode("utf-8", errors="ignore")
    else:
        text = token
    for char in text:
        if not unicodedata.category(char).startswith("L"):
            continue
        try:
            script = unicodedata.name(char).split()[0].lower()
        except ValueError:
            return "other"
        return _SCRIPT_ALIASES.get(script, script)
    for byte in raw or b"":
        if byte < 0xC0:
            continue
        for low, high, script in _LEAD_BYTE_SCRIPTS:
            if low <= byte <= high:
                return script
        return "other"
    return _NEUTRAL


@dataclass(frozen=True)
class _Segment:
    name: str
    start: int = 0
    stop: int = 0
    ids: np.ndarray | None = None

    @property
    def rows(self) -> int:
        return self.stop - self.start if self.ids is None else int(self.ids.size)

    @property
    def token_ids(self) -> np.ndarray:
        if self.ids is None:
            return np.arange(self.start, self.stop, dtype=np.int32)
        return self.ids


def _mostly(scripts: Sequence[str | None], own: tuple[str, str]) -> bool:
    return sum(script in own for script in scripts) >= _RANGE_MIN_SCRIPT_SHARE * len(
        scripts
    )


def _tile_ceil(value: int) -> int:
    return -(-value // _KERNEL_TILE_ROWS) * _KERNEL_TILE_ROWS


def _script_runs(scripts: Sequence[str | None], stop_at: int) -> list[list]:
    runs: list[list] = []
    for start in range(0, stop_at, _SCAN_BLOCK_TOKENS):
        stop = min(start + _SCAN_BLOCK_TOKENS, stop_at)
        counts = Counter(script for script in scripts[start:stop] if script)
        counts.pop(_NEUTRAL, None)
        if not counts:
            continue
        script = counts.most_common(1)[0][0]
        if not _mostly(scripts[start:stop], (script, _NEUTRAL)):
            continue
        if runs and runs[-1][0] == script and runs[-1][2] == start:
            runs[-1][2] = stop
        else:
            runs.append([script, start, stop])
    return [run for run in runs if run[2] - run[1] >= _RANGE_MIN_TOKENS]


def plan_segments(
    scripts: Sequence[str | None], first_added: int
) -> tuple[list[_Segment], np.ndarray, list[int]]:
    """Segments of a vocabulary, each id's segment and the ones always scored.

    ``scripts`` is ``token_script`` of every head row and ``first_added`` the
    first added-token id. Returns ``(segments, segment_of, always)``, where
    ``segment_of`` holds -1 for an id no segment covers. No segments come back
    when the always scored ones would cover most of the head.
    """
    vocab = len(scripts)
    tail_start = min(vocab, first_added) // _KERNEL_TILE_ROWS * _KERNEL_TILE_ROWS
    segments: list[_Segment] = []
    segment_of = np.full((vocab,), _UNCOVERED, dtype=np.int32)

    runs = _script_runs(scripts, tail_start)
    for index, (script, start, stop) in enumerate(runs):
        low = runs[index - 1][2] if index else 0
        high = runs[index + 1][1] if index + 1 < len(runs) else tail_start
        own = (script, _NEUTRAL)
        tile = _KERNEL_TILE_ROWS
        while start - tile >= low and _mostly(scripts[start - tile : start], own):
            start -= tile
        while start > low and scripts[start - 1] in own:
            start -= 1
        while stop + tile <= high and _mostly(scripts[stop : stop + tile], own):
            stop += tile
        while stop < high and scripts[stop] in own:
            stop += 1
        start = max(low, _tile_ceil(start))
        stop = min(tail_start, _tile_ceil(stop))
        runs[index][1:] = start, stop
        segment_of[start:stop] = len(segments)
        segments.append(_Segment(f"{script}[{start}:{stop}]", start, stop))
    always = [0]
    if not segments or segments[0].start != 0:
        leading = _leading_group(scripts, segment_of, tail_start)
        if leading is None:
            return [], segment_of, []
        always = [len(segments)] + [
            index for index, run in enumerate(runs) if run[0] == leading.name
        ]
        segment_of[leading.ids] = len(segments)
        segments.append(leading)
        scored = sum(segments[index].rows for index in always) + vocab - tail_start
        if scored > _SELECTION_MAX_VOCAB_SHARE * vocab:
            return [], segment_of, []

    scattered: dict[str, list[int]] = {}
    for token in np.flatnonzero(segment_of[:tail_start] == _UNCOVERED).tolist():
        if scripts[token] is not None:
            scattered.setdefault(scripts[token], []).append(token)
    for script in [s for s, ids in scattered.items() if len(ids) < _KERNEL_TILE_ROWS]:
        scattered.setdefault("other", []).extend(scattered.pop(script))
    for script, ids in sorted(scattered.items()):
        if len(ids) > _GROUP_MAX_ROWS:
            continue
        rows = np.asarray(sorted(ids), dtype=np.int32)
        segment_of[rows] = len(segments)
        segments.append(_Segment(script, ids=rows))

    if tail_start < vocab:
        segment_of[tail_start:] = len(segments)
        always.append(len(segments))
        segments.append(_Segment(f"added[{tail_start}:{vocab}]", tail_start, vocab))
    return segments, segment_of, always


def _leading_group(
    scripts: Sequence[str | None], segment_of: np.ndarray, tail_start: int
) -> _Segment | None:
    named = Counter(
        script for script in scripts[:tail_start] if script not in (None, _NEUTRAL)
    )
    if not named:
        return None
    script = named.most_common(1)[0][0]
    rows = [
        token
        for token in np.flatnonzero(segment_of[:tail_start] == _UNCOVERED).tolist()
        if scripts[token] in (script, _NEUTRAL)
    ]
    return _Segment(script, ids=np.asarray(rows, dtype=np.int32))


def _list_tokens(tokenizer, vocab: int) -> tuple[list[str | None], list[int]] | None:
    seen = set()
    while tokenizer is not None and id(tokenizer) not in seen:
        seen.add(id(tokenizer))
        convert = getattr(tokenizer, "convert_ids_to_tokens", None)
        added = getattr(tokenizer, "added_tokens_decoder", None)
        lookup = getattr(tokenizer, "id_to_token", None)
        listing = getattr(tokenizer, "get_added_tokens_decoder", None)
        try:
            if callable(convert) and added:
                named = min(vocab, len(tokenizer))
                tokens = list(convert(list(range(named))))
                return tokens + [None] * (vocab - named), [int(t) for t in added]
            if callable(lookup) and callable(listing) and listing():
                tokens = [lookup(index) for index in range(vocab)]
                return tokens, [int(t) for t in listing()]
        except (TypeError, ValueError, IndexError, OverflowError) as exc:
            logger.debug("DFlash draft vocabulary: %s", exc)
        tokenizer = getattr(tokenizer, "_tokenizer", None)
    return None


@dataclass
class Selection:
    """Head rows scored for one block.

    ``operands`` are the packed weight, scales and biases of each run of rows
    and ``ids`` the token id of every logit column. ``pad`` columns of -inf
    follow the rows. ``first_use`` is True until a block scores the selection.
    """

    operands: list[tuple[mx.array, mx.array, mx.array]]
    ids: mx.array
    rows: int
    pad: int
    vocab: int
    first_use: bool = True


class DraftVocabulary:
    """Chooses and scores the head rows of each draft block."""

    def __init__(
        self,
        head: nn.QuantizedLinear,
        segments: list[_Segment],
        segment_of: np.ndarray,
        always: list[int],
    ):
        self.head = head
        self.vocab = int(head.weight.shape[0])
        self._segments = segments
        self._segment_of = segment_of
        self._always = tuple(always)
        self._operands: dict[int, list[tuple[mx.array, mx.array, mx.array]]] = {}
        self._selections: dict[tuple[int, ...], Selection | None] = {}

    @classmethod
    def build(
        cls, head, tokenizer, valid_vocab_size: int | None = None
    ) -> DraftVocabulary | None:
        """The vocabulary's segments, or None when scoring them would not pay.

        Head rows from ``valid_vocab_size`` on are padding and are never scored.
        """
        if not isinstance(head, nn.QuantizedLinear) or "bias" in head:
            return None
        vocab = min(int(head.weight.shape[0]), int(valid_vocab_size or 2**62))
        listed = _list_tokens(tokenizer, vocab)
        if listed is None:
            return None
        tokens, added = listed
        first_added = min(added)
        scripts = [
            None if index >= first_added else token_script(token)
            for index, token in enumerate(tokens)
        ]
        segments, segment_of, always = plan_segments(scripts, first_added)
        if not segments:
            return None
        logger.info(
            "DFlash draft vocabulary: %d ranges, %d groups, %d of %d rows always scored",
            sum(1 for segment in segments if segment.ids is None),
            sum(1 for segment in segments if segment.ids is not None),
            sum(segments[index].rows for index in always),
            vocab,
        )
        return cls(head, segments, segment_of, always)

    def select(self, histories: Sequence[Sequence[int]]) -> Selection | None:
        """Segments holding every row's recent tokens, or None for the whole head."""
        recent = [token for history in histories for token in history]
        if not recent:
            return None
        tokens = np.asarray(recent, dtype=np.int64)
        if tokens.min() < 0 or tokens.max() >= self._segment_of.size:
            return None
        found = np.unique(self._segment_of[tokens])
        if found[0] == _UNCOVERED:
            return None
        key = tuple(sorted({*self._always, *found.tolist()}))
        if key not in self._selections:
            self._selections[key] = self._make(key)
        return self._selections[key]

    def _make(self, key: tuple[int, ...]) -> Selection | None:
        segments = [self._segments[index] for index in key]
        rows = sum(segment.rows for segment in segments)
        if rows > _SELECTION_MAX_VOCAB_SHARE * self.vocab:
            return None
        pad = -rows % _LOGIT_WIDTH_STEP
        ids = [segment.token_ids for segment in segments]
        ids.append(np.zeros((pad,), dtype=np.int32))
        return Selection(
            operands=[part for index in key for part in self._segment_operands(index)],
            ids=mx.array(np.concatenate(ids)),
            rows=rows,
            pad=pad,
            vocab=self.vocab,
        )

    def _segment_operands(
        self, index: int
    ) -> list[tuple[mx.array, mx.array, mx.array]]:
        cached = self._operands.get(index)
        if cached is not None:
            return cached
        segment = self._segments[index]
        arrays = (self.head.weight, self.head.scales, self.head.biases)
        if segment.ids is None:
            cuts = [slice(segment.start, segment.stop)]
        else:
            rows = mx.array(segment.ids)
            arrays = tuple(mx.take(array, rows, axis=0) for array in arrays)
            whole_tiles = segment.rows // _KERNEL_TILE_ROWS * _KERNEL_TILE_ROWS
            cuts = [slice(0, whole_tiles), slice(whole_tiles, segment.rows)]
        operands = [
            tuple(array[cut] for array in arrays)
            for cut in cuts
            if cut.stop > cut.start
        ]
        self._operands[index] = operands
        return operands

    def logits(
        self,
        hidden: mx.array,
        selection: Selection,
        multiplier: float = 1.0,
        softcap: float | None = None,
    ) -> mx.array:
        """Head logits of the selection's rows, in the order of ``selection.ids``.

        The rows are scaled by ``multiplier`` and then soft-capped at ``softcap``.
        """
        head = self.head
        parts = [
            matrix_rows_qmm.quantized_matmul(
                hidden,
                weight,
                scales,
                biases,
                group_size=head.group_size,
                bits=head.bits,
                mode=head.mode,
            )
            for weight, scales, biases in selection.operands
        ]
        logits = mx.concatenate(parts, axis=-1) * multiplier
        if softcap:
            logits = mx.tanh(logits / softcap) * softcap
        if selection.pad:
            floor = mx.array(-float("inf"), dtype=logits.dtype)
            pad = mx.broadcast_to(floor, (*hidden.shape[:-1], selection.pad))
            logits = mx.concatenate([logits, pad], axis=-1)
        return logits
