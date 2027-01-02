# SPDX-License-Identifier: Apache-2.0
"""Per-request logits processors on the vlm_mtp decode path.

Why this exists
===============

The vlm_mtp decode path (#2399) used to drop per-request logits processors
because ``run_vlm_mtp_decode`` threads only a *sampler* into mlx-vlm's
``_mtp_rounds``, and a bare sampler sees logits without the token history
processors need. The interim fix routed any request carrying processors
back to BatchGenerator, making e.g. ``thinking_budget`` and vlm_mtp
mutually exclusive.

mlx-vlm's verify walk, however, already exposes the application point we
need: when the sampler object provides ``sample_target(logprobs, row_ids,
positions)``, ``_positioned_target_tokens`` / the deferred-greedy walk call
it with the **absolute position of every candidate token**. Two properties
of the MTP round loop make processor application at that hook exact:

1. Every *emitted* token equals the target-side sample at its position —
   an accepted draft token is, by definition of the acceptance walk, equal
   to the target's sample, and a rejected slot emits the target's sample
   directly (``_speculative_walk``). So sampling from processor-modified
   logits at each position reproduces BatchGenerator semantics exactly.
2. Verify logits at slot ``i`` are conditioned on the draft prefix
   ``d[0:i]``; slot ``i``'s sample is only ever *used* when that prefix was
   accepted, in which case the wrapper's own sampled prefix equals
   ``d[0:i]``. Building each slot's history from the wrapper's own samples
   is therefore correct in every case where the slot's token survives.

Statefulness is the remaining hazard: positions past the first rejection
are discarded and re-sampled next round, so a stateful processor must be
rewound. The wrapper checkpoints processor state after every position
(``snapshot_state`` / ``restore_state`` on the processor) and restores the
checkpoint matching ``positions[0]`` at the start of every call. Rounds
only re-sample a *suffix* — committed positions are never revisited — so
the checkpoint for a call's base position always exists.

Cost: token values must be concrete before the next slot's processor call,
so the walk pays one small ``.item()`` sync per candidate slot (block_size
+ 1 per round, on tiny arrays). Draft-side sampling is unaffected — with a
positioned sampler present, mlx-vlm switches eligible drafters to greedy
argmax and never calls the sampler for drafts; any plain ``sampler(...)``
call falls through to the base sampler.

"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import mlx.core as mx

from ..api.grammar import GrammarConstraintProcessor

logger = logging.getLogger(__name__)


class MTPProcessorContractError(RuntimeError):
    """Positioned MTP sampling cannot safely enforce request processors."""


class _PositionedGrammar:
    def __init__(self, processor: GrammarConstraintProcessor, prompt_len: int):
        self.processor = processor
        self.prompt_len = prompt_len
        self.accepted = 0

    def snapshot_state(self) -> dict[str, int]:
        return {"accepted": self.accepted}

    def restore_state(self, state: dict[str, int]) -> None:
        rewind = self.accepted - state["accepted"]
        if rewind:
            self.processor.matcher.rollback(rewind)
            self.accepted = state["accepted"]

    def __call__(self, tokens: list[int], logits: mx.array) -> mx.array:
        matcher = self.processor.matcher
        for token in tokens[self.prompt_len + self.accepted :]:
            if matcher.is_terminated():
                return logits
            if not matcher.accept_token(token):
                raise MTPProcessorContractError("grammar rejected a sampled token")
            self.accepted += 1
        if matcher.is_terminated():
            return logits
        return self.processor.mask_logits(logits)


def supports_vlm_mtp_processing(processor: Any) -> bool:
    """True when a logits processor can be applied on the vlm_mtp path."""
    if isinstance(processor, GrammarConstraintProcessor):
        return True
    return callable(getattr(processor, "snapshot_state", None)) and callable(
        getattr(processor, "restore_state", None)
    )


class MTPProcessingSampler:
    """Sampler wrapper that applies logits processors at MTP verify time.

    Positions follow mlx-vlm's convention: the first bonus token (sampled
    from the post-prefill logits before the round loop starts) occupies
    position 0, and ``_mtp_rounds`` starts its verify walks at
    ``base_position = 1``.

    Call sequence:

    1. ``process_first_logits(logits)`` — apply processors to the
       post-prefill logits with ``history = prompt``.
    2. ``__call__(logits)`` (plain) — sample the first bonus from them.
    3. ``note_first_bonus(token)`` — append it; checkpoint position 1.
    4. mlx-vlm then calls ``sample_target`` once per verify walk.
    """

    def __init__(
        self,
        base_sampler: Callable[[Any], Any],
        logits_processors: Sequence[Any],
        prompt_token_ids: Sequence[int],
    ) -> None:
        self._base = base_sampler
        self._history: list[int] = [int(t) for t in prompt_token_ids]
        self._prompt_len = len(self._history)
        self._snapshots: dict[int, list[dict]] = {}
        self._processors = [
            _PositionedGrammar(proc, self._prompt_len)
            if isinstance(proc, GrammarConstraintProcessor)
            else proc
            for proc in logits_processors
        ]
        self._initial_snapshot = self._snap()
        self._degraded = False

    # -- plain sampler interface (drafter and non-verify call sites) --------

    def __call__(self, logits: Any) -> Any:
        return self._base(logits)

    # -- lifecycle ----------------------------------------------------------

    def process_first_logits(self, logits: Any) -> Any:
        """Apply processors to the post-prefill logits (history = prompt)."""
        processed = logits
        for proc in self._processors:
            processed = proc(self._history, processed)
        return processed

    def note_first_bonus(self, token: int, position: int = 1) -> None:
        """Record the emitted first-bonus token and checkpoint ``position``."""
        self._history.append(int(token))
        self._snapshots[int(position)] = self._snap()

    def reset_processors(self) -> None:
        """Rewind processors to their pre-routing state.

        Called when vlm_mtp routing fails *after* ``process_first_logits``
        already ran, so the BatchGenerator fallback sees fresh processors.
        """
        self._restore(self._initial_snapshot)
        del self._history[self._prompt_len :]
        self._snapshots.clear()

    # -- mlx-vlm positioned verify hook -------------------------------------

    def sample_target(
        self,
        logprobs: Any,
        row_ids: Sequence[int] | None = None,
        positions: Sequence[int] | None = None,
    ) -> Any:
        """Process-then-sample every candidate slot of a verify walk.

        ``logprobs`` is ``[n_slots, vocab]`` (or ``[vocab]`` for a single
        slot); ``positions`` carries each slot's absolute emitted-token
        position. Slots are processed in order, each with the token history
        reconstructed for its position; processor state is checkpointed
        after every slot so a later call can rewind to any re-sampled
        position.
        """
        if self._degraded:
            raise MTPProcessorContractError(
                "positioned sampling previously violated its processor contract"
            )
        if not self._processors:
            return self._base(logprobs)
        if not positions:
            # Positioned contract violated — abort rather than sampling an
            # unprocessed token that could bypass a privacy/safety processor.
            self._degrade("sample_target called without positions")

        if logprobs.ndim == 1:
            logprobs = logprobs[None, :]
        n_slots = int(logprobs.shape[0])
        if n_slots != len(positions):
            self._degrade(
                f"row/position mismatch (rows={n_slots}, "
                f"positions={len(positions)})"
            )

        base_pos = int(positions[0])
        snapshot = self._snapshots.get(base_pos)
        if snapshot is None:
            self._degrade(f"no checkpoint for base position {base_pos}")

        # Rewind: restore state at base_pos and drop the re-sampled suffix.
        self._restore(snapshot)
        del self._history[self._prompt_len + base_pos :]
        for key in [k for k in self._snapshots if k > base_pos]:
            del self._snapshots[key]

        mx.eval(logprobs)
        sampled: list[int] = []
        for i in range(n_slots):
            pos = int(positions[i])
            if pos != base_pos + i:
                self._degrade(f"non-contiguous positions ({positions!r})")
            processed = logprobs[i][None, :]
            for proc in self._processors:
                processed = proc(self._history, processed)
            token_arr = self._base(processed)
            token = int(mx.reshape(token_arr, (-1,))[0].item())
            sampled.append(token)
            self._history.append(token)
            self._snapshots[pos + 1] = self._snap()
        return mx.array(sampled, dtype=mx.int32)

    # -- internals ----------------------------------------------------------

    def _snap(self) -> list[dict]:
        return [proc.snapshot_state() for proc in self._processors]

    def _restore(self, snapshot: list[dict]) -> None:
        for proc, state in zip(self._processors, snapshot):
            proc.restore_state(state)

    def _degrade(self, reason: str) -> None:
        self._degraded = True
        logger.error(
            "MTPProcessingSampler aborted (%s): continuing would bypass "
            "per-request logits processors. This indicates an mlx-vlm "
            "contract change; please report it.",
            reason,
        )
        raise MTPProcessorContractError(reason)
