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


class DecisionRequestError(ValueError):
    """The request breaks a rule of the model's question format."""


class DecisionContextLengthError(ValueError):
    """The prompt does not fit the model's context limit."""


def round4(value: float) -> float:
    return round(float(value), 4)


def output_rows(head: nn.Module, ids: mx.array) -> mx.array:
    """Rows of an output projection for ``ids``, dequantized if needed."""
    if isinstance(head, nn.QuantizedLinear | nn.QuantizedEmbedding):
        biases = head.get("biases")
        rows = mx.dequantize(
            head.weight[ids],
            head.scales[ids],
            None if biases is None else biases[ids],
            group_size=head.group_size,
            bits=head.bits,
            mode=getattr(head, "mode", "affine"),
        )
        scale = head.get("output_scale")
        if scale is not None:
            rows = rows * (scale[ids, None] if scale.ndim == 1 else scale)
        return rows
    return head.weight[ids]


def decode_images(urls: list[str] | None) -> list:
    return [load_image(url, field="images") for url in urls or []]


def image_digest(pixel_values: np.ndarray, image_grid_thw: np.ndarray) -> bytes:
    """Digest of preprocessed image pixels and their patch grids.

    Image tokens are the same placeholder for every image, so a prompt
    prefix is identified by its token ids together with this digest.
    """
    pixels = np.ascontiguousarray(pixel_values)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode())
    digest.update(np.asarray(pixels.shape, dtype=np.int64).tobytes())
    digest.update(pixels.tobytes())
    digest.update(np.ascontiguousarray(image_grid_thw, dtype=np.int64).tobytes())
    return digest.digest()


def clone_cache(cache: list, batch_size: int = 1) -> list:
    """Return a mutable copy of layer caches trimmed to their filled offset."""
    cloned = []
    for layer_cache in cache:
        cls = type(layer_cache)
        if hasattr(layer_cache, "keys") and hasattr(layer_cache, "offset"):
            entry = cls()
            if layer_cache.keys is not None:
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
    """Layer caches after the prefix. They belong to this request."""
    hidden: mx.array | None
    """Final hidden states of every prefix token, when they were kept."""
    last_position: mx.array | None
    """M-RoPE positions of the last prefix token; None on text backbones."""
    cached: bool
    """True when the prefix came from the prefix cache."""


@dataclass
class _PrefixEntry:
    cache: list
    hidden: mx.array | None
    last_position: mx.array | None
    nbytes: int


class PrefixCache:
    """Prefilled prompt prefixes kept across requests, least recently used first.

    Requests that repeat a prompt prefix, such as the same state and images
    asked different questions, continue from a copy of the stored layer
    caches instead of prefilling it again. Entries are evicted once their
    total size exceeds ``max_bytes``; a larger entry is not stored.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._entries: OrderedDict[str, _PrefixEntry] = OrderedDict()

    def get(self, key: str) -> _PrefixEntry | None:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def put(self, key: str, entry: _PrefixEntry) -> None:
        if entry.nbytes > self.max_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.nbytes -= old.nbytes
        self._entries[key] = entry
        self.nbytes += entry.nbytes
        while self.nbytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self.nbytes -= evicted.nbytes


def prefix_key(ids: np.ndarray, images: bytes | None, keep_all: bool) -> str:
    """Key of a prompt prefix: its token ids and the digest of its images."""
    digest = hashlib.sha256(b"all" if keep_all else b"last")
    digest.update(np.ascontiguousarray(ids, dtype=np.int64).tobytes())
    digest.update(images or b"")
    return digest.hexdigest()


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
            step = max(1, chunk_size() // batch_size)
            end = min(total, start + step)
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
        images: bytes | None,
    ) -> Generator[int, None, Prefix]:
        """Prefill a prompt prefix, or copy it from the prefix cache.

        The prefix must hold every image token of ``pixel_values``. With a
        prefix cache, a prefix with the same token ids and image pixels is
        copied from the cache, and a new one is stored after its prefill.
        ``images`` is the :func:`image_digest` of the pixels.
        """
        store = self.prefix_cache
        key = None
        if store is not None:
            key = prefix_key(ids, images, keep_all)
            entry = store.get(key)
            if entry is not None:
                return Prefix(
                    copy.deepcopy(entry.cache), entry.hidden, entry.last_position, True
                )
        embeds, positions = self.embed(ids, pixel_values, image_grid_thw)
        cache = self.make_cache()
        hidden = yield from self.prefill(
            ids, embeds, positions, cache, chunk_size, keep_all
        )
        kept = hidden if keep_all else None
        last_position = None if positions is None else positions[:, :, -1]
        if store is not None:
            snapshot = copy.deepcopy(cache)
            nbytes = sum(c.nbytes for c in snapshot)
            if kept is not None:
                nbytes += kept.nbytes
            store.put(key, _PrefixEntry(snapshot, kept, last_position, nbytes))
        return Prefix(cache, kept, last_position, False)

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
        cache: list | None = None,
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
            for layer_idx in range(done, end):
                layer = layers[layer_idx]
                hidden = layer(
                    hidden,
                    mask=None if layer.is_linear else mask,
                    cache=None if cache is None else cache[layer_idx],
                    position_ids=positions,
                    position_embeddings=position_embeddings,
                )
            if cache is None:
                mx.eval(hidden)
            else:
                mx.eval(hidden, [c.state for c in cache[done:end]])
            yield length * end // depth - length * done // depth
            done = end
        return self._text_model.norm(hidden[0, -1])

    def logits(self, hidden: mx.array) -> mx.array:
        if isinstance(self._lm_head, nn.Embedding | nn.QuantizedEmbedding):
            return self._lm_head.as_linear(hidden)
        return self._lm_head(hidden)

    def output_rows(self, ids: mx.array) -> mx.array:
        """Rows of the output projection for ``ids``, dequantized if needed."""
        return output_rows(self._lm_head, ids)
