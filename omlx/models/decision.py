# SPDX-License-Identifier: Apache-2.0
"""
Shared runtime for decision models served through ``/v1/systemone``.

A decision model reads a prompt with a Qwen3.5 backbone and scores the
options of typed questions without generating text. This module loads the
backbone (mlx-vlm when the checkpoint has a vision tower, mlx-lm otherwise)
and runs causal prefill in chunks, or a whole-prompt encode in layer steps,
so the engine can give the GPU to other models between steps.
"""

import copy
import hashlib
import json
import logging
import os
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.utils import load as vlm_load

from ..model_discovery import DECISION_SIDECAR_WEIGHTS, _vision_weight_bytes
from ..utils.image import load_image
from ..utils.model_loading import (
    lm_load_compat,
    materialize_lazy_state,
    maybe_apply_pre_load_patches,
)

logger = logging.getLogger(__name__)

ChunkSize = Callable[[], int]
DEFAULT_PREFIX_CACHE_BLOCK_SIZE = 1024


class DecisionRequestError(ValueError):
    """The request breaks a rule of the model's question format."""


class DecisionContextLengthError(ValueError):
    """The prompt does not fit the model's context limit."""


def round4(value: float) -> float:
    return round(float(value), 4)


def decode_images(urls: list[str] | None) -> list:
    return [load_image(url, field="images") for url in urls or []]


def image_digest(pixel_values: np.ndarray, image_grid_thw: np.ndarray) -> bytes:
    """Digest of preprocessed image pixels and their patch grids."""
    pixels = np.ascontiguousarray(pixel_values)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode())
    digest.update(np.asarray(pixels.shape, dtype=np.int64).tobytes())
    digest.update(pixels.tobytes())
    digest.update(np.ascontiguousarray(image_grid_thw, dtype=np.int64).tobytes())
    return digest.digest()


def _block_key(
    parent_key: bytes | None, ids: np.ndarray, images: bytes | None
) -> bytes:
    digest = hashlib.sha256()
    if parent_key is not None:
        digest.update(parent_key)
    if images:
        digest.update(images)
    digest.update(len(ids).to_bytes(8, "little"))
    digest.update(np.ascontiguousarray(ids, dtype=np.int64).tobytes())
    return digest.digest()


def _detach_slice(arr: mx.array, start: int, end: int) -> mx.array:
    # Invariant: mx.contiguous detaches the delta slice so the larger KVCache
    # backing buffer can be freed once prefill advances.
    if start == 0 and end == arr.shape[-2]:
        return arr
    return mx.contiguous(arr[..., start:end, :])


def clone_cache(cache: list, batch_size: int = 1) -> list:
    """Return a mutable copy of layer caches trimmed to their filled offset."""
    cloned = []
    for layer_cache in cache:
        cls = type(layer_cache)
        if hasattr(layer_cache, "keys") and hasattr(layer_cache, "offset"):
            entry = cls()
            k = layer_cache.keys[..., : layer_cache.offset, :]
            v = layer_cache.values[..., : layer_cache.offset, :]
            if batch_size > 1:
                k = mx.repeat(k, batch_size, axis=0)
                v = mx.repeat(v, batch_size, axis=0)
            entry.keys = k
            entry.values = v
            entry.offset = layer_cache.offset
            cloned.append(entry)
        elif hasattr(layer_cache, "cache"):
            entry = cls(len(layer_cache.cache))
            entry.cache = [
                None
                if arr is None
                else (mx.repeat(arr, batch_size, axis=0) if batch_size > 1 else arr)
                for arr in layer_cache.cache
            ]
            cloned.append(entry)
        else:
            if batch_size != 1:
                raise TypeError(f"unsupported batched cache layer: {cls.__name__}")
            cloned.append(copy.deepcopy(layer_cache))
    return cloned


def cache_nbytes(cache: list) -> int:
    """Return total tensor bytes held by layer caches."""
    total = 0
    for layer_cache in cache:
        if hasattr(layer_cache, "keys") and hasattr(layer_cache, "offset"):
            if layer_cache.keys is not None:
                total += layer_cache.keys[..., : layer_cache.offset, :].nbytes
                total += layer_cache.values[..., : layer_cache.offset, :].nbytes
        elif hasattr(layer_cache, "cache"):
            total += sum(arr.nbytes for arr in layer_cache.cache if arr is not None)
        else:
            total += getattr(layer_cache, "nbytes", 0)
    return total


@dataclass
class Prefix:
    """A prefilled prompt prefix that one request continues from."""

    cache: list
    hidden: mx.array | None
    last_position: mx.array | None
    cached_tokens: int


@dataclass
class _PrefixNode:
    key: bytes
    parent_key: bytes | None
    start: int
    end: int
    kv_deltas: tuple[tuple[mx.array, mx.array] | None, ...]
    recurrent: tuple[Any, ...]
    hidden_delta: mx.array | None
    last_position: mx.array | None
    nbytes: int


def _snapshot_node(
    parent_key: bytes | None,
    ids: np.ndarray,
    start: int,
    end: int,
    images: bytes | None,
    cache: list,
    hidden_delta: mx.array | None,
    last_position: mx.array | None,
) -> _PrefixNode:
    kv_deltas: list[tuple[mx.array, mx.array] | None] = []
    recurrent: list[Any] = []
    to_eval: list[mx.array] = []
    nbytes = 0
    for layer_cache in cache:
        if hasattr(layer_cache, "keys") and hasattr(layer_cache, "offset"):
            k = _detach_slice(layer_cache.keys, start, end)
            v = _detach_slice(layer_cache.values, start, end)
            kv_deltas.append((k, v))
            recurrent.append(None)
            to_eval.extend((k, v))
            nbytes += k.nbytes + v.nbytes
        elif hasattr(layer_cache, "cache"):
            kv_deltas.append(None)
            snap = list(layer_cache.cache)
            recurrent.append(snap)
            nbytes += sum(arr.nbytes for arr in snap if arr is not None)
        else:
            kv_deltas.append(None)
            snap = copy.deepcopy(layer_cache)
            recurrent.append(snap)
            nbytes += getattr(snap, "nbytes", 0)
    if hidden_delta is not None:
        to_eval.append(hidden_delta)
        nbytes += hidden_delta.nbytes
    if last_position is not None:
        to_eval.append(last_position)
        nbytes += last_position.nbytes
    if to_eval:
        mx.eval(to_eval)
    return _PrefixNode(
        key=_block_key(parent_key, ids[start:end], images),
        parent_key=parent_key,
        start=start,
        end=end,
        kv_deltas=tuple(kv_deltas),
        recurrent=tuple(recurrent),
        hidden_delta=hidden_delta,
        last_position=last_position,
        nbytes=nbytes,
    )


def _materialize_cache(template: list, chain: list[_PrefixNode]) -> list:
    matched = chain[-1].end
    tip = chain[-1]
    to_eval: list[mx.array] = []
    for i, layer_cache in enumerate(template):
        if hasattr(layer_cache, "keys") and hasattr(layer_cache, "offset"):
            if len(chain) == 1:
                k, v = tip.kv_deltas[i]
            else:
                k = mx.concatenate([n.kv_deltas[i][0] for n in chain], axis=-2)
                v = mx.concatenate([n.kv_deltas[i][1] for n in chain], axis=-2)
                to_eval.extend((k, v))
            layer_cache.keys = k
            layer_cache.values = v
            layer_cache.offset = matched
        elif hasattr(layer_cache, "cache"):
            layer_cache.cache = list(tip.recurrent[i])
        else:
            template[i] = copy.deepcopy(tip.recurrent[i])
    if to_eval:
        mx.eval(to_eval)
    return template


class PrefixCache:
    """Block-chained LRU cache of prefilled decision-model prompt prefixes.

    Stores delta KV slices per block and recurrent layer snapshots at block
    boundaries so requests sharing a leading prefix reuse cached blocks even
    when suffixes differ. Thread-safe between the MLX executor and stats reads.
    """

    def __init__(
        self, max_bytes: int, block_size: int = DEFAULT_PREFIX_CACHE_BLOCK_SIZE
    ):
        self.max_bytes = max(0, int(max_bytes))
        self.block_size = max(1, int(block_size))
        self.nbytes = 0
        self.hits = 0
        self.misses = 0
        self._nodes: OrderedDict[bytes, _PrefixNode] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)

    def _touch_ancestors(self, key: bytes | None) -> None:
        # Invariant: ancestors are always moved to the MRU end after
        # descendants, so the LRU head is always a leaf.
        cur = key
        while cur is not None:
            node = self._nodes.get(cur)
            if node is None:
                break
            self._nodes.move_to_end(cur)
            cur = node.parent_key

    def match(
        self,
        ids: np.ndarray,
        images: bytes | None = None,
        *,
        require_hidden: bool = False,
    ) -> list[_PrefixNode]:
        """Return the longest cached block chain matching ``ids``."""
        total = len(ids)
        block = self.block_size
        with self._lock:
            chain: list[_PrefixNode] = []
            parent_key: bytes | None = None
            pos = 0
            while pos + block <= total:
                key = _block_key(
                    parent_key, ids[pos : pos + block], images if pos == 0 else None
                )
                node = self._nodes.get(key)
                if node is None or (require_hidden and node.hidden_delta is None):
                    break
                chain.append(node)
                parent_key = key
                pos += block
            if 0 < total - pos < block:
                tip_key = _block_key(
                    parent_key, ids[pos:total], images if pos == 0 else None
                )
                tip = self._nodes.get(tip_key)
                if tip is not None and not (
                    require_hidden and tip.hidden_delta is None
                ):
                    chain.append(tip)
            if chain:
                for node in reversed(chain):
                    self._nodes.move_to_end(node.key)
                self.hits += 1
            else:
                self.misses += 1
            return chain

    def put(
        self, node: _PrefixNode, *, protected: set[bytes] | None = None
    ) -> bool:
        """Insert ``node``, evicting LRU leaves to stay within ``max_bytes``."""
        with self._lock:
            if node.nbytes > self.max_bytes:
                return False
            if node.parent_key is not None and node.parent_key not in self._nodes:
                return False
            existing = self._nodes.get(node.key)
            if existing is not None:
                if existing.hidden_delta is not None and node.hidden_delta is None:
                    self._touch_ancestors(existing.key)
                    return True
                delta = node.nbytes - existing.nbytes
                if delta > 0 and not self._make_room(
                    delta, (protected or set()) | {node.key}
                ):
                    return False
                self._nodes[node.key] = node
                self.nbytes += delta
                self._touch_ancestors(node.key)
                return True
            if not self._make_room(node.nbytes, protected or set()):
                return False
            self._nodes[node.key] = node
            self.nbytes += node.nbytes
            self._touch_ancestors(node.parent_key)
            return True

    def _make_room(self, needed: int, protected: set[bytes]) -> bool:
        if self.nbytes + needed <= self.max_bytes:
            return True
        evictable = sum(
            n.nbytes for k, n in self._nodes.items() if k not in protected
        )
        if self.nbytes - evictable + needed > self.max_bytes:
            return False
        to_remove: list[bytes] = []
        freed = 0
        for key, candidate in self._nodes.items():
            if key in protected:
                continue
            to_remove.append(key)
            freed += candidate.nbytes
            if self.nbytes - freed + needed <= self.max_bytes:
                break
        for key in to_remove:
            removed = self._nodes.pop(key)
            self.nbytes -= removed.nbytes
        return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._nodes),
                "bytes": self.nbytes,
                "max_bytes": self.max_bytes,
                "block_size": self.block_size,
                "hits": self.hits,
                "misses": self.misses,
            }


@contextmanager
def _backbone_files(path: Path) -> Iterator[Path]:
    """Yield ``path``, or a symlinked view of it without decision head weights.

    Without an index mlx-vlm loads every ``*.safetensors`` file, so a head next
    to a single backbone shard would be loaded into the backbone (d3-nano).
    """
    heads = {name for name in DECISION_SIDECAR_WEIGHTS if (path / name).is_file()}
    if not heads or (path / "model.safetensors.index.json").is_file():
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="omlx-decision-") as view:
        for entry in path.iterdir():
            if entry.name not in heads:
                os.symlink(entry.absolute(), Path(view) / entry.name)
        yield Path(view)


class DecisionBackbone:
    """Qwen3.5 backbone that returns final normed hidden states."""

    def __init__(self, model_path: str, trust_remote_code: bool = False):
        self.model_path = model_path
        self.trust_remote_code = trust_remote_code
        self.model: Any = None
        self.tokenizer: Any = None
        self.image_processor: Any = None
        self.config: dict = {}
        self._text_model: Any = None
        self._lm_head: Any = None
        self.prefix_cache: PrefixCache | None = None

    @property
    def has_vision(self) -> bool:
        return self.image_processor is not None

    @property
    def max_position_embeddings(self) -> int | None:
        text_config = self.config.get("text_config") or self.config
        value = text_config.get("max_position_embeddings")
        return int(value) if value else None

    def load(self) -> None:
        path = Path(self.model_path)
        self.config = json.loads((path / "config.json").read_text())
        if _vision_weight_bytes(path) > 0:
            # Also installs the Qwen3.5 GatedDeltaNet q/k norm fix for mlx-vlm.
            maybe_apply_pre_load_patches(self.model_path, for_vlm=True)
            # load() evaluates the weights, so the view can go away after it.
            with _backbone_files(path) as files:
                model, processor = vlm_load(
                    str(files), trust_remote_code=self.trust_remote_code
                )
            tokenizer = processor.tokenizer
            self.image_processor = processor.image_processor
        else:
            maybe_apply_pre_load_patches(self.model_path)
            model, wrapper = lm_load_compat(
                self.model_path, trust_remote_code=self.trust_remote_code
            )
            tokenizer = wrapper._tokenizer
        materialize_lazy_state(model)
        self.model = model
        self.tokenizer = tokenizer
        language_model = model.language_model
        self._text_model = language_model.model
        self._lm_head = getattr(language_model, "lm_head", None)
        if self._lm_head is None:
            self._lm_head = self._text_model.embed_tokens

    def close(self) -> None:
        self.model = None
        self.prefix_cache = None
        self.tokenizer = None
        self.image_processor = None
        self._text_model = None
        self._lm_head = None

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def preprocess_images(self, images: list) -> tuple[np.ndarray, np.ndarray]:
        """Return pixel values and ``(t, h, w)`` patch grids for PIL images."""
        out = self.image_processor(images=images)
        return np.asarray(out["pixel_values"]), np.asarray(out["image_grid_thw"])

    def image_token_count(self, grid: np.ndarray) -> int:
        return int(np.prod(grid)) // self.image_processor.merge_size**2

    def make_cache(self) -> list:
        return self.model.language_model.make_cache()

    def embed(
        self,
        ids: np.ndarray,
        pixel_values: np.ndarray | None = None,
        image_grid_thw: np.ndarray | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Return input embeddings and M-RoPE positions for a full prompt.

        Positions are None on the text-only backbone, which derives them from
        the cache offset.
        """
        tokens = mx.array(ids)[None]
        if not self.has_vision:
            return self._text_model.embed_tokens(tokens), None
        features = self.model.get_input_embeddings(
            tokens,
            pixel_values=None if pixel_values is None else mx.array(pixel_values),
            image_grid_thw=(
                None if image_grid_thw is None else mx.array(image_grid_thw)
            ),
        )
        positions = features.position_ids
        if positions.ndim == 2:
            positions = mx.broadcast_to(positions[None], (3, *positions.shape))
        return features.inputs_embeds, positions

    def embed_continuation(
        self, ids: np.ndarray, last_position: mx.array | None
    ) -> tuple[mx.array, mx.array | None]:
        """Embed text that follows a prefilled prefix ending at ``last_position``."""
        return self.embed_continuations(ids[None], last_position)

    def embed_continuations(
        self, ids: np.ndarray, last_position: mx.array | None
    ) -> tuple[mx.array, mx.array | None]:
        """Embed a ``(B, L)`` batch of text continuations after ``last_position``."""
        embeds = self._text_model.embed_tokens(mx.array(ids))
        if last_position is None:
            return embeds, None
        batch_size, length = ids.shape
        steps = mx.arange(1, length + 1, dtype=last_position.dtype)
        base = mx.broadcast_to(last_position[:, :, None], (3, batch_size, 1))
        return embeds, base + steps[None, None, :]

    def _has_image_tokens(self, ids: np.ndarray) -> bool:
        image_token_id = self.config.get("image_token_id")
        if image_token_id is None and self.model is not None:
            image_token_id = getattr(
                getattr(self.model, "config", None), "image_token_id", None
            )
        if image_token_id is None:
            return True
        return bool(np.any(ids == int(image_token_id)))

    def prefill(
        self,
        ids: np.ndarray,
        embeds: mx.array,
        positions: mx.array | None,
        cache: list,
        chunk_size: ChunkSize,
        keep_all: bool,
    ) -> Generator[int, None, mx.array]:
        """Run causal prefill chunk by chunk and yield the tokens done per chunk.

        Returns the hidden states of every token when ``keep_all`` is set,
        otherwise only the last token's hidden state.
        """
        tokens = mx.array(ids)[None]
        total = len(ids)
        kept = []
        start = 0
        while start < total:
            end = min(total, start + max(1, chunk_size()))
            hidden = self._forward(
                tokens[:, start:end],
                embeds[:, start:end],
                None if positions is None else positions[..., start:end],
                cache,
            )
            kept.append(hidden[0] if keep_all else hidden[0, -1:])
            mx.eval(kept[-1], [c.state for c in cache])
            if not keep_all:
                kept = kept[-1:]
            yield end - start
            start = end
        return mx.concatenate(kept, axis=0) if keep_all else kept[-1][0]

    def prefill_batched(
        self,
        ids: np.ndarray,
        lengths: list[int],
        embeds: mx.array,
        positions: mx.array | None,
        cache: list,
        chunk_size: ChunkSize,
    ) -> Generator[int, None, mx.array]:
        """Run right-padded causal prefill for a ``(B, L)`` batch of continuations."""
        tokens = mx.array(ids)
        batch_size, total = ids.shape
        final_rows: list[mx.array | None] = [None] * batch_size
        start = 0
        while start < total:
            end = min(total, start + max(1, chunk_size()))
            hidden = self._forward(
                tokens[:, start:end],
                embeds[:, start:end],
                None if positions is None else positions[..., start:end],
                cache,
            )
            to_eval: list[Any] = [[c.state for c in cache]]
            for row, length in enumerate(lengths):
                target = length - 1
                if start <= target < end:
                    final_rows[row] = hidden[row, target - start]
                    to_eval.append(final_rows[row])
            mx.eval(*to_eval)
            yield sum(max(0, min(end, length) - start) for length in lengths)
            start = end
        return mx.stack(final_rows, axis=0)

    def prefill_prefix(
        self,
        ids: np.ndarray,
        pixel_values: np.ndarray | None,
        image_grid_thw: np.ndarray | None,
        chunk_size: ChunkSize,
        keep_all: bool,
        images: bytes | None = None,
    ) -> Generator[int, None, Prefix]:
        """Prefill a prompt prefix, reusing and storing cached block checkpoints."""
        store = self.prefix_cache
        if store is None:
            embeds, positions = self.embed(ids, pixel_values, image_grid_thw)
            cache = self.make_cache()
            hidden = yield from self.prefill(
                ids, embeds, positions, cache, chunk_size, keep_all
            )
            last_position = None if positions is None else positions[:, :, -1]
            return Prefix(cache, hidden if keep_all else None, last_position, 0)

        if images is None and pixel_values is not None:
            images = image_digest(pixel_values, image_grid_thw)
        chain = store.match(ids, images, require_hidden=keep_all)
        if chain:
            matched = chain[-1].end
            cache = _materialize_cache(self.make_cache(), chain)
            last_position = chain[-1].last_position
            kept_hidden = [node.hidden_delta for node in chain] if keep_all else []
            parent_key: bytes | None = chain[-1].key
        else:
            matched = 0
            cache = self.make_cache()
            last_position = None
            kept_hidden = []
            parent_key = None

        total = len(ids)
        if matched == total:
            hidden = mx.concatenate(kept_hidden, axis=0) if keep_all else None
            return Prefix(cache, hidden, last_position, matched)

        if matched == 0:
            tail_embeds, tail_positions = self.embed(ids, pixel_values, image_grid_thw)
        elif pixel_values is None or not self._has_image_tokens(ids[matched:]):
            tail_embeds, tail_positions = self.embed_continuation(
                ids[matched:], last_position
            )
        else:
            full_embeds, full_positions = self.embed(ids, pixel_values, image_grid_thw)
            tail_embeds = full_embeds[:, matched:]
            tail_positions = (
                None if full_positions is None else full_positions[..., matched:]
            )

        tokens = mx.array(ids[matched:])[None]
        block = store.block_size
        pos = matched
        block_start = matched
        block_hidden: list[mx.array] = []
        protected = {node.key for node in chain}
        store_active = True
        while pos < total:
            next_boundary = min(total, ((pos // block) + 1) * block)
            step_end = min(next_boundary, pos + max(1, chunk_size()))
            rel_start = pos - matched
            rel_end = step_end - matched
            hidden = self._forward(
                tokens[:, rel_start:rel_end],
                tail_embeds[:, rel_start:rel_end],
                None if tail_positions is None else tail_positions[..., rel_start:rel_end],
                cache,
            )
            if keep_all:
                block_hidden.append(hidden[0])
                mx.eval(block_hidden[-1], [c.state for c in cache])
            else:
                mx.eval([c.state for c in cache])
            yield step_end - pos
            pos = step_end
            if pos == next_boundary:
                node_hidden = (
                    mx.concatenate(block_hidden, axis=0) if keep_all else None
                )
                if keep_all:
                    kept_hidden.append(node_hidden)
                    block_hidden = []
                node_pos = (
                    None
                    if tail_positions is None
                    else tail_positions[:, :, pos - matched - 1]
                )
                if store_active:
                    node = _snapshot_node(
                        parent_key=parent_key,
                        ids=ids,
                        start=block_start,
                        end=pos,
                        images=images if block_start == 0 else None,
                        cache=cache,
                        hidden_delta=node_hidden,
                        last_position=node_pos,
                    )
                    if store.put(node, protected=protected):
                        protected.add(node.key)
                        parent_key = node.key
                    else:
                        store_active = False
                block_start = pos

        final_hidden = mx.concatenate(kept_hidden, axis=0) if keep_all else None
        final_pos = None if tail_positions is None else tail_positions[:, :, -1]
        return Prefix(cache, final_hidden, final_pos, matched)

    def _forward(
        self,
        tokens: mx.array,
        embeds: mx.array,
        positions: mx.array | None,
        cache: list,
    ) -> mx.array:
        # Call the inner text model: the outer LanguageModel keeps request
        # state between calls and is wrapped by the MTP runtime patch.
        if self.has_vision:
            return self._text_model(
                tokens, inputs_embeds=embeds, cache=cache, position_ids=positions
            )
        hidden = self._text_model(tokens, cache=cache, input_embeddings=embeds)
        # The oMLX MTP patch makes the mlx-lm text model return pre-norm hidden
        # states and leaves the final norm to TextModel. It patches the class,
        # so it can be installed after this model was loaded.
        if getattr(type(self._text_model).__call__, "_omlx_mtp_call_marker", False):
            hidden = self._text_model.norm(hidden)
        return hidden

    def embed_tokens(self, ids: np.ndarray) -> mx.array:
        return self._text_model.embed_tokens(mx.array(ids)[None])

    def vision_features(
        self, pixel_values: np.ndarray, grid_thw: np.ndarray
    ) -> mx.array:
        """Vision-tower features of images or videos, one row per prompt token."""
        tower = self.model.vision_tower
        pixels = mx.array(pixel_values).astype(tower.patch_embed.proj.weight.dtype)
        features, _ = tower(pixels, mx.array(grid_thw))
        return features

    def encode(
        self,
        embeds: mx.array,
        positions: mx.array,
        chunk_size: ChunkSize,
        causal: bool,
    ) -> Generator[int, None, mx.array]:
        """Run every layer over the whole prompt; return the last token's
        final-normed hidden state.

        Without ``causal`` the full-attention layers read every prompt token;
        the Gated DeltaNet layers stay causal. One step runs the layers that
        ``chunk_size()`` tokens of causal prefill would cost and yields that
        token count.
        """
        layers = self._text_model.layers
        depth = len(layers)
        length = embeds.shape[1]
        mask = "causal" if causal else None
        position_embeddings = None
        for layer in layers:
            if not layer.is_linear:
                rotary = layer.self_attn.rotary_emb
                if not rotary.fused_apply:
                    position_embeddings = rotary(embeds, positions)
                break
        hidden = embeds
        done = 0
        while done < depth:
            end = min(depth, done + max(1, chunk_size() * depth // length))
            for layer in layers[done:end]:
                hidden = layer(
                    hidden,
                    mask=None if layer.is_linear else mask,
                    cache=None,
                    position_ids=positions,
                    position_embeddings=position_embeddings,
                )
            mx.eval(hidden)
            yield length * end // depth - length * done // depth
            done = end
        return self._text_model.norm(hidden[0, -1])

    def logits(self, hidden: mx.array) -> mx.array:
        if isinstance(self._lm_head, nn.Embedding | nn.QuantizedEmbedding):
            return self._lm_head.as_linear(hidden)
        return self._lm_head(hidden)

    def output_rows(self, ids: mx.array) -> mx.array:
        """Rows of the output projection for ``ids``, dequantized if needed."""
        head = self._lm_head
        if isinstance(head, nn.QuantizedLinear | nn.QuantizedEmbedding):
            biases = head.get("biases")
            return mx.dequantize(
                head.weight[ids],
                head.scales[ids],
                None if biases is None else biases[ids],
                group_size=head.group_size,
                bits=head.bits,
                mode=getattr(head, "mode", "affine"),
            )
        return head.weight[ids]
