# SPDX-License-Identifier: Apache-2.0
"""Two-stage greedy generation for the Nano text pipeline."""

from __future__ import annotations

import struct
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from .nano_mtp import NanoMTP

if TYPE_CHECKING:
    from .pipeline import Model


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
    offsets: tuple[int, ...] = ()


@dataclass
class _Stream:
    cache: list
    length: int
    result: NanoResult = field(default_factory=NanoResult)


class NanoSession:
    """Own one caller's prefix state on one stage.

    Use an exclusive pair of workers with the same checkpoint and request order.
    Retained state belongs to the session, so never share it between clients.
    Supervise both processes together if a transfer or runtime check fails.
    """

    def __init__(
        self,
        model: Model,
        group: mx.distributed.Group,
        check: Callable[[], int],
        max_context: int,
        mtp_path: Path | None,
    ):
        stage = model.model
        if (
            group.size() != 2
            or (stage.start_idx, stage.end_idx) not in ((0, 20), (20, 40))
            or stage.pipeline_rank != group.rank()
        ):
            raise ValueError(
                "Nano generation needs two equal, assigned pipeline stages"
            )
        if type(max_context) is not int or not 1 <= max_context <= 65664:
            raise ValueError("Invalid Nano context limit")
        self.model = model
        self.group = group
        self.output = stage.start_idx == 20
        self.check = check
        self.limit = max_context
        self.peer = 1 - group.rank()
        self.eos = model.config.text_config.eos_token_id
        self.vocab = model.config.text_config.vocab_size
        self.prefixes: dict[int, tuple[list[int], _Checkpoint]] = {}
        self.head = None
        self.predict = mtp_path is not None
        self._agree([max_context, int(self.predict)], [])
        if self.predict:
            with self._admission():
                if self.output:
                    self.head = NanoMTP(model, mtp_path, check, max_context=max_context)

    @contextmanager
    def _admission(self):
        ready = False
        try:
            yield
            ready = True
        finally:
            flags = mx.distributed.all_gather(
                mx.array([int(ready)], dtype=mx.int32), group=self.group
            )
            if not mx.all(flags).item() and ready:
                raise MemoryError("Peer declined Nano session admission")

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

    def _prefill(self, slot, ids, prefix):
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
        job = _Stream(cache, len(ids))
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
        ready = deque(j for j in jobs if j.result.tokens[-1] != self.eos and limit > 1)
        pending = None
        token = None
        while ready or pending:
            job = ready.popleft() if ready else None
            if job and not self.output:
                frame = self._stage(job.cache, job.result.tokens[-1:])
            if pending:
                self._commit(pending, token if self.output else self._receive().item())
                ids = pending.result.tokens
                if len(ids) < limit and ids[-1] != self.eos:
                    ready.append(pending)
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
                    guesses = self.head.propose(last, n)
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
                    self.head.prime([last], x)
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
            or (self.predict and len(prompts) != 1)
        ):
            raise ValueError("Invalid Nano session settings")
        for ids in prompts:
            if not prefix_length < len(ids) <= self.limit - max_tokens or any(
                type(i) is not int or not 0 <= i < self.vocab for i in ids
            ):
                raise ValueError("Invalid Nano token or context length")
        keep = set(range(len(prompts)))
        for slot in self.prefixes.keys() - keep:
            del self.prefixes[slot]
        hits = [
            int(i in self.prefixes and self.prefixes[i][0] == ids[:prefix_length])
            for i, ids in enumerate(prompts)
        ]
        self._agree(
            [max_tokens, prefix_length, prediction_depth, int(interleave), *hits],
            prompts,
        )
        per_token, fixed = self.model._omlx_stage_cache_bytes(2)
        if self.head:
            per_token += self.head.bytes_per_token
        extra = sum(
            ((len(ids) + max_tokens + 255) // 256 * 256 - hit * prefix_length)
            * per_token
            + fixed * (1 + int(prefix_length > 0))
            for ids, hit in zip(prompts, hits)
        )
        with self._admission():
            if (
                self.check() < 2_000_000_000 + extra
                or mx.get_active_memory() + extra
                > mx.device_info()["max_recommended_working_set_size"]
            ):
                raise MemoryError("Insufficient Nano cache budget")
        try:
            jobs = [
                self._prefill(i, ids, prefix_length) for i, ids in enumerate(prompts)
            ]
            if self.predict:
                self._speculate(jobs[0], max_tokens, prediction_depth)
            elif interleave:
                self._alternate(jobs, max_tokens)
            else:
                for job in jobs:
                    self._alternate([job], max_tokens)
            for job in jobs:
                end = job.length + len(job.result.tokens) - 1
                job.result.offsets = tuple(
                    c.offset for c in _Checkpoint(job.cache, end).attention
                )
                if self.head and self.head.position != end:
                    raise RuntimeError("MTP position drift")
            self.check()
            return [job.result for job in jobs]
        except BaseException:
            self.prefixes.clear()
            raise
