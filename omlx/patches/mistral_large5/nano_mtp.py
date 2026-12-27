# SPDX-License-Identifier: Apache-2.0
"""Output-stage greedy drafts for a split NemoChonk Nano checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ...cluster.planner import _safetensors_header
from .kernels import decode_exact_linear, project
from .loading import _MTP_PREFIX, _quantize_model_for_weights
from .mtp import MistralLarge5MTP

if TYPE_CHECKING:
    from .pipeline import Model


def _manifest(path: str | Path) -> dict[Path, dict[str, int]]:
    shards = {}
    seen = set()
    for shard in sorted(Path(path).expanduser().glob("*.safetensors")):
        header, payload = _safetensors_header(shard)
        for name, spec in header.items():
            if not name.startswith(_MTP_PREFIX) or name.endswith(
                (".qscale_weight", ".qscale_act")
            ):
                continue
            offsets = spec.get("data_offsets") if isinstance(spec, dict) else None
            if (
                name in seen
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(v) is not int for v in offsets)
                or not 0 <= offsets[0] < offsets[1] <= payload
            ):
                raise ValueError(f"Duplicate or invalid MTP tensor: {name}")
            seen.add(name)
            shards.setdefault(shard, {})[name] = offsets[1] - offsets[0]
    if not shards:
        raise ValueError("Missing bundled MTP weights")
    return shards


def head_bytes(path: str | Path) -> int:
    """Count additional head weights from headers without reading tensor data."""
    return sum(sum(sizes.values()) for sizes in _manifest(path).values())


def _load_head(
    model: Model, shards: dict[Path, dict[str, int]], check: Callable[[], int]
) -> MistralLarge5MTP:
    weights = {}
    for shard, sizes in shards.items():
        values = mx.load(str(shard))
        for name, size in sizes.items():
            if name not in values or values[name].nbytes != size:
                raise ValueError(f"MTP tensor changed after admission: {name}")
            weights[name] = values[name]
        del values

    # Preserve per-module quantization paths without attaching to the target.
    text = model.config.text_config
    carrier = nn.Module()
    carrier.language_model = nn.Module()
    carrier.language_model.mtp = MistralLarge5MTP(text, text.mtp_config)
    _quantize_model_for_weights(carrier, weights, model.config)
    carrier.load_weights(list(weights.items()), strict=True)
    carrier.eval()
    check()
    for _, value in tree_flatten(carrier.parameters()):
        mx.eval(value)
        if value.nbytes >= 32 * 1024**2:
            check()
    mx.clear_cache()
    return carrier.language_model.mtp


def _draft_embedding_bytes(table: nn.QuantizedEmbedding, bits: int) -> int:
    rows, width = 262144, 3072
    if not (
        type(table) is nn.QuantizedEmbedding
        and (table.mode, table.bits, table.group_size) == ("affine", bits, 64)
        and table.weight.shape == (rows, width * bits // 32)
        and table.weight.dtype == mx.uint32
        and table.scales.shape == table.biases.shape == (rows, width // 64)
        and table.scales.dtype == table.biases.dtype == mx.bfloat16
    ):
        raise ValueError("Expected an affine Nano draft embedding with BF16 metadata")
    actual = sum(x.nbytes for x in (table.weight, table.scales, table.biases))
    if actual != rows * (width * bits // 8 + 4 * (width // 64)):
        raise ValueError("Unexpected Nano embedding byte count")
    return actual


def _pack_draft_only(
    model: Model, admit: Callable[[int], None]
) -> tuple[nn.QuantizedEmbedding, int, int]:
    trunk = model.model
    text = model.config.text_config
    lm = model.language_model
    if (
        mx.default_device() != mx.gpu
        or (trunk.pipeline_size, trunk.pipeline_rank, trunk.start_idx, trunk.end_idx)
        != (2, 0, 21, 40)
        or text.tie_word_embeddings
        or (text.vocab_size, text.hidden_size) != (262144, 3072)
        or lm.model is not trunk
        or type(lm.lm_head) is not nn.QuantizedLinear
        or lm.lm_head.bits != 8
    ):
        raise ValueError("Draft embedding requires a local, untied 21/19 Nano GPU pair")
    src = trunk.embed_tokens
    old_bytes = _draft_embedding_bytes(src, 8)
    if any(
        getattr(lm.lm_head, key) is getattr(src, key)
        for key in ("weight", "scales", "biases")
    ):
        raise ValueError("The target projection must be independent of draft inputs")
    # MLX concatenation holds the chunks and the final table at the same time.
    packed_bytes = 432 << 20
    scratch = 128 * 1024**2
    block = 4096
    chunks = []
    materialized = 0
    for start in range(0, text.vocab_size, block):
        admit(2 * packed_bytes + scratch - materialized)
        stop = start + block
        dense = mx.dequantize(
            src.weight[start:stop],
            src.scales[start:stop],
            src.biases[start:stop],
            group_size=64,
            bits=8,
            mode="affine",
        )
        if dense.shape != (block, text.hidden_size) or dense.dtype != mx.bfloat16:
            raise ValueError("Unexpected Nano draft conversion dtype or dimensions")
        part = mx.quantize(dense, group_size=64, bits=4, mode="affine")
        mx.eval(*part)
        size = sum(x.nbytes for x in part)
        if len(part) != 3 or size != packed_bytes // (text.vocab_size // block):
            raise ValueError("Unexpected Nano draft chunk size")
        chunks.append(part)
        materialized += size
        del dense, part
    admit(packed_bytes + scratch)
    draft = nn.QuantizedEmbedding(
        1, text.hidden_size, group_size=64, bits=4, mode="affine"
    )
    draft.weight, draft.scales, draft.biases = (
        mx.concatenate(list(parts), axis=0) for parts in zip(*chunks, strict=True)
    )
    draft.num_embeddings = text.vocab_size
    mx.eval(draft.weight, draft.scales, draft.biases)
    chunks.clear()
    draft.eval()
    new_bytes = _draft_embedding_bytes(draft, 4)
    if new_bytes != packed_bytes or old_bytes - new_bytes != (384 << 20):
        raise ValueError("Unexpected draft size reduction")
    if not all(mx.all(mx.isfinite(a)).item() for a in (draft.scales, draft.biases)):
        raise ValueError("Invalid Nano draft quantization metadata")
    probe = draft(mx.array([[0, text.vocab_size - 1]], dtype=mx.int32))
    if (
        probe.shape != (1, 2, text.hidden_size)
        or probe.dtype != mx.bfloat16
        or not mx.all(mx.isfinite(probe)).item()
    ):
        raise ValueError("Invalid Nano draft embedding lookup")
    # The target uses the input rank's original embedding for all verified tokens.
    trunk.embed_tokens = None
    return draft, old_bytes, new_bytes


class NanoMTP:
    """One reversible draft chain sharing the output stage's resident projection."""

    def __init__(
        self,
        model: Model,
        path: str | Path,
        check: Callable[[], int],
        *,
        max_context: int,
        draft_4bit: bool = False,
    ) -> None:
        text = model.config.text_config
        config = text.mtp_config
        if (
            model.model.start_idx not in (20, 21)
            or model.model.end_idx != 40
            or text.num_residual_streams != 3
            or not config
            or int(config.get("n_layers", 1)) != 1
            or int(config.get("depth", 3)) < 1
            or "mtp" in model.language_model
        ):
            raise ValueError("Expected Nano output stage with one unloaded MTP layer")
        if type(max_context) is not int or not 1 <= max_context <= 67584:
            raise ValueError("Invalid MTP context budget")

        shards = _manifest(path)
        self.weight_bytes = sum(sum(sizes.values()) for sizes in shards.values())
        target, fixed = model._omlx_stage_cache_bytes(2)
        draft = text.num_key_value_heads * (
            text.head_dim + (text.v_head_dim or text.head_dim)
        )
        dsa = config.get("dsa") or {}
        if dsa.get("topk"):
            draft += int(dsa.get("head_dim", text.index_head_dim))
        slots = ((max_context + 255) // 256) * 256
        self.bytes_per_token = 2 * draft
        reserve = 600_000_000 + fixed + slots * (target + self.bytes_per_token)

        def admit(weights: int) -> None:
            need = weights + reserve
            capacity = mx.device_info()["max_recommended_working_set_size"]
            available = check()
            metal = capacity - mx.get_active_memory()
            if available < need + 2_000_000_000 or metal < need:
                raise MemoryError(
                    f"Insufficient headroom for MTP, need {need:,} bytes, "
                    f"available after reserve {available - 2_000_000_000:,}, "
                    f"Metal headroom {metal:,}"
                )

        admit(self.weight_bytes)
        if draft_4bit:
            if self.weight_bytes != 1_814_867_968:
                raise ValueError("Unexpected Nano prediction head size")
            self._draft_table, self.draft_source_bytes, self.draft_table_bytes = (
                _pack_draft_only(model, admit)
            )
            mx.clear_cache()
            admit(self.weight_bytes)
        else:
            self._draft_table = model.model.embed_tokens
        self._head = _load_head(model, shards, check)
        admit(0)
        self._target = model.language_model
        self._max_context = max_context
        self.reset()

    def reset(self) -> None:
        """Discard all draft state, including the reusable prefix."""
        self._cache = self._head.make_cache()
        self._pending = None
        self._retained_token: int | None = None
        self._prefix = None
        self.position = 0

    def _check(self, offset: int) -> None:
        if any(c.offset != offset for c in self._cache):
            raise RuntimeError("MTP cache out of sync, reset required")

    def _rewind(self, offset: int) -> None:
        for entry in self._cache:
            if entry.offset > offset:
                entry.trim(entry.offset - offset)
        self._check(offset)

    def mark_prefix(self) -> None:
        """Pin the last hidden row. Later appends preserve the earlier KV rows."""
        if self._pending is None or self.position % 128:
            raise ValueError("Expected a nonempty 128-token aligned prefix")
        self._check(self.position - 1)
        self._prefix = self.position, self._pending

    def restore_prefix(self) -> None:
        """Rewind both the attention and indexer caches to the pinned prefix."""
        if self._prefix is None:
            raise ValueError("No MTP prefix saved")
        position, hidden = self._prefix
        self._rewind(position - 1)
        self._retained_token = None
        self.position, self._pending = position, hidden

    def _fold(self, ids: list[int], hidden: mx.array) -> mx.array:
        input_ids = mx.array([ids], dtype=mx.int32)
        out = self._head(hidden, input_ids, self._draft_table, cache=self._cache)
        mx.eval(out, [c.state for c in self._cache])
        return out

    def prime(self, ids: list[int], streams: mx.array) -> None:
        """Advance on confirmed rows only, pairing hidden[t] with token[t+1]."""
        text = self._target.config
        if (
            not ids
            or self.position + len(ids) > self._max_context
            or tuple(streams.shape) != (1, len(ids), 3, text.hidden_size)
            or any(type(i) is not int or not 0 <= i < text.vocab_size for i in ids)
        ):
            raise ValueError("Invalid MTP rows or context limit")
        base = max(0, self.position - 1)
        self._check(base)
        trunk = self._target.model
        pending = self._pending
        committed = False
        try:
            for start in range(0, len(ids), 256):
                chunk = ids[start : start + 256]
                rows = streams[:, start : start + len(chunk)]
                hidden = trunk.wide_residual_readout.read_normed(rows, trunk.norm)
                if pending is None:
                    if len(chunk) > 1:
                        self._fold(chunk[1:], hidden[:, :-1])
                else:
                    if len(chunk) > 1:
                        pending = mx.concatenate([pending, hidden[:, :-1]], axis=1)
                    self._fold(chunk, pending)
                pending = hidden[:, -1:]
                mx.eval(pending)
            self._check(self.position + len(ids) - 1)
            self._pending = pending
            self.position += len(ids)
            committed = True
        finally:
            if not committed:
                self._rewind(base)

    def _append_cache(self, token: int) -> None:
        # Only the keys and values of this single NoPE layer survive priming.
        # The next hidden row always comes from the target.
        layer = self._head.layers[0]
        attention = layer.self_attn
        inputs = self._draft_table(mx.array([[token]], dtype=mx.int32))
        x = layer.input_layernorm(self._head._project_inputs(inputs, self._pending))
        _, k, v = mx.split(
            project(attention.qkv_proj, x),
            [attention.q_size, attention.q_size + attention.k_size],
            axis=-1,
        )
        self._cache[0].update_and_fetch(
            k.reshape(1, attention.num_kv_heads, 1, attention.head_dim),
            v.reshape(1, attention.num_kv_heads, 1, attention.v_head_dim),
        )
        indexer = attention.indexer
        if indexer is not None:
            key = indexer.k_norm(decode_exact_linear(indexer.wk, x))
            key = key.reshape(1, 1, 1, indexer.head_dim)
            self._cache[1].update_and_fetch(
                key, mx.zeros((1, 1, 1, 0), dtype=key.dtype)
            )

    def advance(self, token: int, streams: mx.array, *, cache_only: bool) -> bool:
        """Commit a confirmed decode row and report whether its cache was retained."""
        retained = self._retained_token
        if retained is None and not cache_only:
            self.prime([token], streams)
            return False
        base = max(0, self.position - 1)
        text = self._target.config
        committed = False
        try:
            if (
                self._pending is None
                or self.position >= self._max_context
                or type(token) is not int
                or not 0 <= token < text.vocab_size
                or streams.shape != (1, 1, 3, text.hidden_size)
                or (retained is not None and token != retained)
            ):
                raise ValueError("Invalid confirmed Nano draft row")
            self._check(base + int(retained is not None))
            trunk = self._target.model
            pending = trunk.wide_residual_readout.read_normed(streams, trunk.norm)
            if retained is None:
                self._append_cache(token)
            mx.eval(pending, [c.state for c in self._cache])
            self._check(base + 1)
            self._pending = pending[:, -1:]
            self.position += 1
            committed = True
            return retained is not None
        finally:
            self._retained_token = None
            if not committed:
                self._rewind(base)

    def propose(
        self, last_token: int, depth: int, *, retain_first: bool = False
    ) -> list[int]:
        """Draft up to two greedy tokens, optionally keeping the confirmed input row."""
        text = self._target.config
        if (
            self._pending is None
            or type(last_token) is not int
            or not 0 <= last_token < text.vocab_size
            or type(depth) is not int
            or not 1 <= depth <= min(2, self._head.depth)
            or self.position + depth + 1 > self._max_context
        ):
            raise ValueError("Invalid MTP proposal or insufficient verification room")
        base = self.position - 1
        self._check(base)
        hidden = self._pending
        first = last_token
        draft = []
        try:
            for step in range(depth):
                hidden = self._fold([last_token], hidden)
                self._check(base + step + 1)
                logits = self._target._project_logits(hidden)[0, -1]
                choice = mx.argmax(logits).astype(mx.int32)
                last_token = int(
                    mx.where(mx.all(mx.isfinite(logits)), choice, -1).item()
                )
                if last_token < 0:
                    raise RuntimeError("Nonfinite MTP logits")
                draft.append(last_token)
                if last_token == text.eos_token_id:
                    break
            # Only the first row pairs a known token with target hidden state.
            if retain_first:
                self._retained_token = first
            return draft
        finally:
            self._rewind(base + int(self._retained_token is not None))
