# SPDX-License-Identifier: Apache-2.0
"""Sparse-attention caches of several requests, kept side by side.

A sparse layer's cache for one request is ``CacheList(KVCache, KVCache)``: the
attention keys/values and the indexer keys. mlx-lm batches requests by copying
every row into one left-padded array per layer. For this model that costs a
copy of each request's whole context when it joins, a slower padded attention
path for every batched row, and a per-row shift of the whole context whenever
requests in one draft/verify step accept different numbers of tokens.

``SparseRows`` holds the per-request caches as they are. The attention layer
runs each request on its own row, so a batched row costs what a single
request's row costs and a rollback is a per-request ``trim``. A request's
cache never changes type: what the prompt cache stores and restores is still a
plain ``CacheList``.

Used whenever Lightning MTP is active for the model (``configure_mtp``).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx


class SparseRows:
    """One sparse layer's caches for a batch of requests, one row per request."""

    # Lightning MTP may roll each row back by its own amount (trim_rows).
    _omlx_mtp_batch_rollback_cache = True

    def __init__(self, rows: list[Any]) -> None:
        self.rows = list(rows)
        # Valid tokens left per row while a right-padded prompt chunk runs.
        self.lengths: list[int] | None = None

    # -- building ---------------------------------------------------------
    @classmethod
    def rows_of(cls, cache: Any) -> list[Any]:
        """The per-request caches held by ``cache`` (itself, if it is one)."""
        if type(cache) is cls:
            return list(cache.rows)
        subs = cache.caches
        if all(getattr(sub, "left_padding", None) is None for sub in subs):
            mark(cache)
            return [cache]
        # A padded batch layer: take each request out (one copy per row).
        mx.eval(subs[0].left_padding)
        rows = [cache.extract(i) for i in range(int(subs[0].left_padding.size))]
        for row in rows:
            mark(row)
        return rows

    @classmethod
    def join(cls, a: Any, b: Any) -> SparseRows:
        """``a`` extended by ``b``; either may be one request or a batch."""
        out = a if type(a) is cls else cls(cls.rows_of(a))
        out.rows.extend(cls.rows_of(b))
        return out

    @classmethod
    def merge_rows(cls, caches: list[Any]) -> SparseRows:
        rows: list[Any] = []
        for cache in caches:
            rows.extend(cls.rows_of(cache))
        return cls(rows)

    merge = merge_rows

    # -- what the generator and scheduler ask of a batch layer -------------
    def __len__(self) -> int:
        return len(self.rows)

    @property
    def caches(self) -> tuple[Any, ...]:
        """Every request's leaf caches, for code that walks a layer's parts."""
        return tuple(leaf for row in self.rows for leaf in row.caches)

    @property
    def offset(self) -> mx.array:
        return mx.array([int(row.caches[0].offset) for row in self.rows])

    @property
    def state(self) -> list[Any]:
        return [leaf.state for leaf in self.caches]

    def live_arrays(self) -> list[Any]:
        return [a for leaf in self.caches for a in (leaf.keys, leaf.values)]

    @property
    def nbytes(self) -> int:
        return sum(row.nbytes for row in self.rows)

    def size(self) -> int:
        return max((row.size() for row in self.rows), default=0)

    def empty(self) -> bool:
        return not self.rows or self.rows[0].empty()

    def is_trimmable(self) -> bool:
        return True

    def extract(self, idx: int) -> Any:
        return self.rows[idx]

    def filter(self, batch_indices: Any) -> None:
        if isinstance(batch_indices, mx.array):
            batch_indices = batch_indices.tolist()
        self.rows = [self.rows[int(i)] for i in batch_indices]
        if self.lengths is not None:
            self.lengths = [self.lengths[int(i)] for i in batch_indices]

    def extend(self, other: Any) -> None:
        self.rows.extend(self.rows_of(other))

    def trim(self, n: int) -> int:
        for row in self.rows:
            row.trim(n)
        return n

    def trim_rows(self, drops: list[int]) -> None:
        for row, drop in zip(self.rows, drops):
            if drop > 0:
                row.trim(drop)

    def prepare(self, *, lengths=None, right_padding=None, left_padding=None) -> None:
        if left_padding is not None:
            raise NotImplementedError("SparseRows takes right-padded prompts only")
        self.lengths = None if lengths is None else [int(n) for n in lengths]

    def finalize(self) -> None:
        self.lengths = None

    def make_mask(self, n: int, **kwargs: Any) -> Any:
        # Each row builds its own mask from its own cache (see the attention layer).
        return None if n == 1 else "causal"


# Hook read where caches are joined (scheduler, MTP batch path): a layer that
# carries it is joined with ``join`` / ``merge_rows`` instead of being padded.
SparseRows._omlx_rows = SparseRows


def mark(cache: Any) -> None:
    """Flag one request's sparse-layer cache to join batches as a row."""
    cache._omlx_rows = SparseRows
