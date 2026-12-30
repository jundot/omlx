# SPDX-License-Identifier: Apache-2.0
"""Draft-chain view of the Mistral Large 5 MTP head's caches.

A draft chain runs the MTP head on its own output a few times per cycle and
the generator trims those rows afterwards. Writing each step into the head's
long ``KVCache`` while the previous step is still in flight makes MLX copy
the whole cache (the buffer is not donatable), about 0.4 ms per step at 200K
tokens. Chain steps keep their rows in a short tail instead and read the
cache as it is; the head's attention scores the cache and the tail
separately, which gives the same scores, picks and outputs.
"""

from typing import Any

import mlx.core as mx


class ChainTail:
    """A head ``KVCache`` that leaves its own rows alone and keeps new ones in a tail."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

    @property
    def offset(self) -> int:
        tail = 0 if self.keys is None else int(self.keys.shape[2])
        return int(self.base.offset) + tail

    def base_view(self) -> tuple[mx.array, mx.array]:
        n = int(self.base.offset)
        return self.base.keys[..., :n, :], self.base.values[..., :n, :]

    def push(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Append rows to the tail and return the whole tail."""
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        return self.keys, self.values

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Any caller without a tail path gets the cache and tail joined (a copy)."""
        base_keys, base_values = self.base_view()
        tail_keys, tail_values = self.push(keys, values)
        return (
            mx.concatenate([base_keys, tail_keys], axis=2),
            mx.concatenate([base_values, tail_values], axis=2),
        )


def chain_caches(mtp: Any, cache: list[Any] | None) -> list[ChainTail] | None:
    """Tail views of every head cache, or None when a layer cannot use them."""
    from mlx_lm.models.cache import KVCache

    from .sparse_mqa import MistralSparseMQAAttention

    layers = list(getattr(mtp, "layers", ()))
    if not cache or not layers or len(cache) != 2 * len(layers):
        return None
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if (
            type(attn) is not MistralSparseMQAAttention
            or attn.indexer is None
            or attn.kv_affine8
        ):
            return None
    if not all(type(c) is KVCache and c.keys is not None for c in cache):
        return None
    # Up to the top-k size attention is dense and a copy of the cache is cheap.
    topk = min(layer.self_attn.indexer.index_topk for layer in layers)
    if min(int(c.offset) for c in cache) < topk:
        return None
    return [ChainTail(c) for c in cache]
