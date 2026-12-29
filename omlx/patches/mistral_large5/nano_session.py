# SPDX-License-Identifier: Apache-2.0
"""Two-stage greedy generation for the Nano text pipeline."""

from __future__ import annotations

import struct
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .nano_mtp import NanoMTP

if TYPE_CHECKING:
    from ...cluster.performance import ExecutionSettings
    from .pipeline import Model


class NanoAdmissionError(MemoryError):
    """Both stages declined before sending any activations."""


class _Checkpoint:
    def __init__(self, cache, position):
        self.cache = cache
        self.position = position
        self.recurrent = []
        self.attention = []
        for item in cache:
            if isinstance(item, ArraysCache):
                rows, padding, lengths = item.state
                self.recurrent.append((item, list(rows), padding, lengths))
            elif isinstance(item, CacheList):
                for entry in item.caches:
                    if type(entry) is not KVCache or entry.offset != position:
                        raise ValueError("Expected aligned full-history Nano KV caches")
                    self.attention.append(entry)
            else:
                raise ValueError("Expected a Nano hybrid cache")

    def restore(self):
        for entry in self.attention:
            if entry.offset < self.position:
                raise ValueError("Cannot restore a truncated Nano cache")
            entry.trim(entry.offset - self.position)
        for item, rows, padding, lengths in self.recurrent:
            item.state = list(rows), padding, lengths
        return self.cache


@dataclass
class NanoResult:
    """Token IDs and rank-local times for a single request in a session."""

    tokens: list[int] = field(default_factory=list)
    reused: int = 0
    first: float = 0
    finished: float = 0
    proposed: int = 0
    accepted: int = 0
    discarded: int = 0
    cache_only_rows: int = 0
    reused_first_rows: int = 0
    offsets: tuple[int, ...] = ()


class NanoRequest:
    """Single-consumer stream for an admitted or queued Nano request."""

    def __init__(
        self, prompt: list[int], interactive: bool, number: int, max_tokens: int = 0
    ):
        self._prompt = prompt.copy()
        self._interactive = interactive
        self.request_id = number
        self._limit = max_tokens
        self._passed = 0
        self._events: SimpleQueue[int | Exception | None] = SimpleQueue()
        self._reader = Lock()
        self._write = Lock()
        self._closed = False
        self.result: NanoResult | None = None
        self._on_token: Callable[[int], None] | None = None

    def _close(self, error: Exception | None = None) -> None:
        with self._write:
            if not self._closed:
                self._closed = True
                self._events.put(error)

    def cancel(self) -> None:
        """Stop delivery. Both stages finish any already admitted work together."""
        self._close(RuntimeError("Nano request aborted"))

    def tokens(self) -> Iterator[int]:
        """Read committed IDs, including reasoning and EOS, on a consumer thread."""
        if not self._reader.acquire(blocking=False):
            raise RuntimeError("A Nano request has one consumer")
        while (token := self._events.get()) is not None:
            if isinstance(token, Exception):
                raise token
            yield token

    def text(self, tokenizer: Tokenizer) -> Iterator[str]:
        """Incrementally decode answer text for a Nano chat using a raw tokenizer."""
        start = tokenizer.token_to_id("[THINK]")
        stop = tokenizer.token_to_id("[/THINK]")
        if start is None or stop is None:
            raise ValueError("Expected Nano reasoning delimiters")
        boundaries = {start, stop}
        for name in ("[/INST]", "[/TOOL_RESULTS]", "[/SYSTEM_PROMPT]"):
            if (marker := tokenizer.token_to_id(name)) is not None:
                boundaries.add(marker)
        hidden = (
            next((t for t in reversed(self._prompt) if t in boundaries), None) == start
        )
        decoder = DecodeStream(skip_special_tokens=True)
        for token in self.tokens():
            if token == start:
                hidden = True
            elif token == stop:
                hidden = False
            elif not hidden:
                text = decoder.step(tokenizer, token)
                if text:
                    yield text


@dataclass
class _Stream:
    cache: list
    length: int
    request: NanoRequest | None = None
    result: NanoResult = field(default_factory=NanoResult)


class NanoSession:
    """Own one caller's prefix state on one stage.

    Use an exclusive pair of workers with the same checkpoint and request order.
    Keep retained state private unless the deployment pins a public prefix.
    Supervise both processes together if a transfer or runtime check fails.
    """

    def __init__(
        self,
        model: Model,
        group: mx.distributed.Group,
        check: Callable[[], int],
        max_context: int,
        mtp_path: Path | None,
        execution: ExecutionSettings | None = None,
    ):
        stage = model.model
        output = group.rank() == 0
        boundary = stage.start_idx if output else stage.end_idx
        if (
            group.size() != 2
            or (stage.end_idx != 40 if output else stage.start_idx != 0)
            or (boundary != 20 and not (boundary == 21 and mtp_path is not None))
            or stage.pipeline_rank != group.rank()
        ):
            raise ValueError("Invalid two-rank Nano pipeline assignment")
        if type(max_context) is not int or not 1 <= max_context <= 65664:
            raise ValueError("Invalid Nano context limit")
        self.model = model
        self.group = group
        self.output = output
        self.check = check
        self.limit = max_context
        self.peer = 1 - group.rank()
        self.eos = model.config.text_config.eos_token_id
        self.vocab = model.config.text_config.vocab_size
        self.prefixes: dict[int, tuple[list[int], _Checkpoint]] = {}
        self._pending: list[NanoRequest] = []
        self._sequence = 0
        self.head = None
        self.predict = mtp_path is not None
        # The prediction head can move one layer to the input rank. Both
        # workers must agree on the boundary before any activation transfer.
        options = [max_context, int(self.predict), boundary]
        draft_4bit = execution is not None and execution.nano_draft_4bit
        self.cache_only = execution is not None and execution.nano_cache_only
        self.reuse_first = execution is not None and execution.nano_reuse_first
        if draft_4bit:
            options.append(4)
        if self.cache_only or self.reuse_first:
            options.extend([int(self.cache_only), int(self.reuse_first)])
        if execution is not None and execution.nano_prefix_tokens:
            options.extend(
                [
                    execution.nano_prefix_tokens,
                    execution.nano_cache_mib,
                    execution.nano_cache_ttl_s,
                    execution.nano_reserve_mib,
                    *bytes.fromhex(execution.nano_prefix_sha256),
                ]
            )
        self._agree(options, [])
        if (self.cache_only or self.reuse_first) and not self.predict:
            raise ValueError("Nano draft cache options require fixed prediction")
        if draft_4bit and (not self.predict or boundary != 21):
            raise ValueError("The Nano 4-bit prediction table requires 21/19 MTP")
        if execution is not None and execution.nano_prefix_tokens >= max_context:
            raise ValueError("Nano public prefix must leave room in the context")
        if self.predict:
            with self._admission():
                if self.output:
                    self.head = NanoMTP(
                        model,
                        mtp_path,
                        check,
                        max_context=max_context,
                        draft_4bit=draft_4bit,
                    )

    @contextmanager
    def _admission(self):
        ready = False
        try:
            yield
            ready = True
        except MemoryError as exc:
            raise NanoAdmissionError(str(exc)) from exc
        finally:
            flags = mx.distributed.all_gather(
                mx.array([int(ready)], dtype=mx.int32), group=self.group
            )
            if not mx.all(flags).item() and ready:
                raise NanoAdmissionError("Peer declined Nano session admission")

    def _agree(self, options, prompts):
        digest = sha256()
        for ids in [options, *prompts]:
            digest.update(struct.pack(f">{len(ids) + 1}I", len(ids), *ids))
        data = mx.array(list(digest.digest()), dtype=mx.int32)
        both = mx.distributed.all_gather(data, group=self.group)
        if not mx.array_equal(both, mx.concatenate([data, data])).item():
            raise ValueError("Ranks disagree on Nano inputs or scheduling")

    def _send(self, x):
        mx.eval(mx.distributed.send(x, self.peer, group=self.group, stream=mx.cpu))

    def _receive(self, shape=(1,), dtype=mx.int32):
        x = mx.distributed.recv(
            shape, dtype, self.peer, group=self.group, stream=mx.cpu
        )
        mx.eval(x)
        return x

    def _stage(self, cache, ids):
        trunk = self.model.model
        shape = (1, len(ids), trunk.num_residual_streams, trunk.config.hidden_size)
        if self.output:
            streams = self._receive(shape, mx.bfloat16)
            h = streams[:, :, 0, :]
        else:
            h = trunk.embed_tokens(mx.array([ids], dtype=mx.int32))
            streams = mx.broadcast_to(mx.expand_dims(h, -2), shape)
        streams = trunk.run_layers(h, streams, cache)
        if streams.shape != shape or streams.dtype != mx.bfloat16:
            raise ValueError("Expected BF16 Nano residual streams")
        states = tree_flatten([c.state for c in cache])
        mx.eval(streams, *[v for _, v in states if isinstance(v, mx.array)])
        return streams

    def _select(self, streams):
        trunk = self.model.model
        h = trunk.wide_residual_readout.read_normed(streams[:, -1:], trunk.norm)
        logits = self.model.language_model._project_logits(h)[0, -1]
        token = mx.argmax(logits, keepdims=True).astype(mx.int32)
        token = mx.where(mx.all(mx.isfinite(logits)), token, -1)
        self._send(token)
        return int(token.item())

    def _commit(self, job, token):
        if not 0 <= token < self.vocab:
            raise ValueError("Invalid greedy token")
        r = job.result
        r.tokens.append(token)
        r.finished = perf_counter()
        if len(r.tokens) == 1:
            r.first = r.finished
        if len(r.tokens) % 8 == 0:
            self.check()
        if job.request is not None:
            if job.request._on_token is not None:
                job.request._on_token(job.request.request_id)
            with job.request._write:
                if not job.request._closed:
                    job.request._events.put(token)

    def _prefill(self, slot, ids, prefix, request=None):
        previous = self.prefixes.pop(slot, None)
        hit = previous is not None and previous[0] == ids[:prefix]
        if hit:
            cache = previous[1].restore()
            self.prefixes[slot] = previous
            if self.head:
                self.head.restore_prefix()
        else:
            del previous
            cache = self.model.make_cache()
            if self.head:
                self.head.reset()
        job = _Stream(cache, len(ids), request)
        offset = prefix if hit else 0
        job.result.reused = offset
        pending = 0
        while offset < len(ids):
            chunk = ids[offset : offset + 128]
            streams = self._stage(cache, chunk)
            offset += len(chunk)
            if self.output:
                if self.head:
                    self.head.prime(chunk, streams)
                self._send(mx.array([offset], dtype=mx.int32))
            else:
                if pending and self._receive().item() != pending:
                    raise RuntimeError("Nano prefill offset mismatch")
                self._send(streams)
                pending = offset
            if offset == prefix:
                self.prefixes[slot] = (ids[:prefix], _Checkpoint(cache, offset))
                if self.head:
                    self.head.mark_prefix()
            self.check()
        if pending and self._receive().item() != pending:
            raise RuntimeError("Incomplete Nano prefill")
        self._commit(
            job, self._select(streams) if self.output else self._receive().item()
        )
        return job

    def _alternate(self, jobs, limit):
        def can_advance(job):
            count = job.request._limit if job.request is not None else 0
            ids = job.result.tokens
            return len(ids) < (count or limit) and ids[-1] != self.eos

        ready = deque(j for j in jobs if can_advance(j))
        pending = None
        token = None
        while ready or pending:
            job = ready.popleft() if ready else None
            if job and not self.output:
                frame = self._stage(job.cache, job.result.tokens[-1:])
            if pending:
                self._commit(pending, token if self.output else self._receive().item())
                if can_advance(pending):
                    ready.append(pending)
                elif pending.request is not None:
                    self._finish(pending)
            pending = job
            if job:
                if self.output:
                    token = self._select(self._stage(job.cache, job.result.tokens[-1:]))
                else:
                    self._send(frame)

    def _speculate(self, job, limit, depth):
        r = job.result
        while len(r.tokens) < limit and r.tokens[-1] != self.eos:
            last = r.tokens[-1]
            if not self.output:
                frame = self._stage(job.cache, [last])
            n = min(depth, limit - len(r.tokens) - 1)
            guesses = []
            if n:
                if self.output:
                    guesses = self.head.propose(last, n, retain_first=self.reuse_first)
                    self._send(
                        mx.array(
                            [len(guesses), *guesses, *([0] * (2 - len(guesses)))],
                            dtype=mx.int32,
                        )
                    )
                else:
                    count, *values = self._receive((3,)).tolist()
                    if not 1 <= count <= n:
                        raise ValueError("Bad MTP window")
                    guesses = values[:count]
                r.proposed += len(guesses)
            for guess in [*guesses, None]:
                if self.output:
                    x = self._stage(job.cache, [last])
                    token = self._select(x)
                    if self.head.advance(last, x, cache_only=self.cache_only):
                        r.reused_first_rows += 1
                    elif self.cache_only:
                        r.cache_only_rows += 1
                else:
                    self._send(frame)
                    if guess is not None and guess != self.eos:
                        snap = _Checkpoint(job.cache, job.length + len(r.tokens))
                        frame = self._stage(job.cache, [guess])
                    token = self._receive().item()
                self._commit(job, token)
                if guess != token:
                    if guess is not None and guess != self.eos:
                        if not self.output:
                            snap.restore()
                        r.discarded += 1
                    break
                r.accepted += 1
                if token == self.eos:
                    break
                last = token

    def submit(self, prompt: list[int], *, interactive: bool = False) -> NanoRequest:
        """Enqueue on both ranks in the same order, on the generation thread."""
        if type(interactive) is not bool or not isinstance(prompt, list):
            raise ValueError("Invalid Nano request")
        self._validate_prompt(prompt, 0, 1)
        request = NanoRequest(prompt, interactive, self._sequence)
        self._sequence += 1
        self._pending.append(request)
        return request

    def cancel_pending(self) -> None:
        """Abort all waiting streams on this rank between calls."""
        for request in self._pending:
            request.cancel()
        self._pending.clear()

    def _select_batch(self, pending):
        waiting = pending.copy()
        passes = {r: r._passed for r in waiting}
        batch = []
        for _ in range(min(len(waiting), 1 if self.predict else 2)):
            index = next(
                (i for i, r in enumerate(waiting) if r._interactive or passes[r] >= 2),
                0,
            )
            for older in waiting[:index]:
                passes[older] += 1
            batch.append(waiting.pop(index))
        return batch, waiting, passes

    def run_next(
        self, *, max_tokens: int, prefix_length: int = 0
    ) -> list[tuple[NanoRequest, NanoResult]]:
        """Drain one batch on both ranks. Read the streams on separate threads.

        Allow at most two newer requests to pass any waiting request. A session
        with the prediction head uses fixed depth two for one request. Otherwise
        pair requests, finishing a prioritized interactive request first.
        Memory refusal before admission leaves the queue available for retry.
        """
        batch, waiting, passes = self._select_batch(self._pending)
        # Agree even on invalid limits before local validation can raise on
        # one rank and strand its peer at the next collective.
        plan = [len(self._pending)]
        for value in (max_tokens, prefix_length):
            plan.append(
                value
                if type(value) is int and 0 <= value <= self.limit
                else self.limit + 1
            )
        for request in batch:
            plan.extend(
                [
                    request.request_id,
                    int(request._interactive),
                    passes[request],
                    len(request._prompt),
                ]
            )
        self._agree(plan, [])
        if not batch:
            return []
        results = self._run_batch(batch, max_tokens, prefix_length)
        for request in waiting:
            request._passed = passes[request]
        self._pending = waiting
        return list(zip(batch, results, strict=True))

    def _run_batch(self, batch, max_tokens, prefix_length):
        return self._generate(
            [r._prompt for r in batch],
            max_tokens,
            prefix_length,
            2 if self.predict else 0,
            len(batch) == 2 and batch[0]._interactive == batch[1]._interactive,
            batch,
        )

    def _validate_prompt(self, ids, prefix_length, max_tokens):
        if not prefix_length < len(ids) <= self.limit - max_tokens or any(
            type(i) is not int or not 0 <= i < self.vocab for i in ids
        ):
            raise ValueError("Invalid Nano token or context length")

    def generate(
        self,
        prompts: list[list[int]],
        *,
        max_tokens: int,
        prefix_length: int = 0,
        prediction_depth: int = 0,
        interleave: bool = False,
    ) -> list[NanoResult]:
        """Generate greedily, restoring an aligned prefix only on an exact match.

        On both ranks, pass either one prompt for prediction or two prompts for
        interleaving. All prompts must leave space for the output in max_context.
        Both prompts finish prefill before the serial or alternating decode loop.
        """
        if self._pending:
            raise RuntimeError("Drain queued Nano requests first")
        return self._generate(
            prompts, max_tokens, prefix_length, prediction_depth, interleave, []
        )

    def _generate(
        self, prompts, max_tokens, prefix_length, prediction_depth, interleave, batch
    ):
        if (
            len(prompts) not in (1, 2)
            or type(max_tokens) is not int
            or max_tokens < 1
            or type(prefix_length) is not int
            or prefix_length < 0
            or prefix_length % 128
            or type(interleave) is not bool
            or (interleave and len(prompts) != 2)
            or type(prediction_depth) is not int
            or prediction_depth not in (0, 1, 2)
            or bool(prediction_depth) != self.predict
            or ((self.cache_only or self.reuse_first) and prediction_depth != 2)
            or (self.predict and len(prompts) != 1)
        ):
            raise ValueError("Invalid Nano session settings")
        limits = (
            [r._limit or max_tokens for r in batch]
            if batch
            else [max_tokens] * len(prompts)
        )
        for ids, limit in zip(prompts, limits, strict=True):
            self._validate_prompt(ids, prefix_length, limit)
        keep = set(range(len(prompts)))
        for slot in self.prefixes.keys() - keep:
            del self.prefixes[slot]
        hits = [
            int(i in self.prefixes and self.prefixes[i][0] == ids[:prefix_length])
            for i, ids in enumerate(prompts)
        ]
        self._agree(
            [
                max_tokens,
                prefix_length,
                prediction_depth,
                int(interleave),
                *hits,
                *limits,
            ],
            prompts,
        )
        per_token, fixed = self.model._omlx_stage_cache_bytes(2)
        if self.head:
            per_token += self.head.bytes_per_token
        extra = sum(
            ((len(ids) + limit + 255) // 256 * 256 - hit * prefix_length) * per_token
            + fixed * (1 + int(prefix_length > 0))
            for ids, hit, limit in zip(prompts, hits, limits, strict=True)
        )
        with self._admission():
            if (
                self.check() < 2_000_000_000 + extra
                or mx.get_active_memory() + extra
                > mx.device_info()["max_recommended_working_set_size"]
            ):
                raise MemoryError("Insufficient Nano cache budget")
        try:
            jobs = []
            for i, ids in enumerate(prompts):
                job = self._prefill(i, ids, prefix_length, batch[i] if batch else None)
                jobs.append(job)
                if (
                    batch
                    and not self.predict
                    and (job.result.tokens[-1] == self.eos or limits[i] == 1)
                ):
                    self._finish(job)
                elif batch and not self.predict and not interleave:
                    self._alternate([job], max_tokens)
            if self.predict:
                self._speculate(jobs[0], max_tokens, prediction_depth)
            elif interleave:
                self._alternate(jobs, max_tokens)
            elif not batch:
                for job in jobs:
                    self._alternate([job], max_tokens)
            if not batch or self.predict:
                for job in jobs:
                    self._finish(job)
            if not batch:
                self.check()
            return [job.result for job in jobs]
        except BaseException:
            self.prefixes.clear()
            if self.head:
                self.head.reset()
            self.cancel_pending()
            raise

    def _finish(self, job):
        end = job.length + len(job.result.tokens) - 1
        job.result.offsets = tuple(
            c.offset for c in _Checkpoint(job.cache, end).attention
        )
        if self.head and self.head.position != end:
            raise RuntimeError("MTP position drift")
        if job.request is not None:
            self.check()
            job.request.result = job.result
            job.request._close()
