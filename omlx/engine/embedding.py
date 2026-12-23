# SPDX-License-Identifier: Apache-2.0
"""
Embedding engine for oMLX.

This module provides an engine for generating text embeddings using
mlx-embeddings. Unlike LLM engines, embedding engines don't support
streaming or chat completion.
"""

import asyncio
import gc
import logging
import time
from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any, Dict, List, Optional, Union

import mlx.core as mx

from ..engine_core import get_mlx_executor, get_torch_executor
from ..models.embedding import (
    EmbeddingOutput,
    MLXEmbeddingModel,
    TokenEmbeddingOutput,
)
from .base import BaseNonStreamingEngine
from .forward_fairness import ForwardFairnessGate
from .transformers_engine import TorchEmbeddingModel

logger = logging.getLogger(__name__)


def _input_length(item: Union[str, Dict[str, str]]) -> int:
    """Approximate token cost of one embedding input, used only to group similar sizes."""
    if isinstance(item, str):
        return len(item)
    if isinstance(item, dict):
        return sum(len(v) for v in item.values() if isinstance(v, str))
    return 0


class EmbeddingEngine(BaseNonStreamingEngine):
    """
    Engine for generating text embeddings.

    This engine wraps MLXEmbeddingModel and provides async methods
    for integration with the oMLX server.

    Unlike BaseEngine, this doesn't support streaming or chat
    since embeddings are computed in a single forward pass.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        batch_size: int | None = None,
        *,
        scheduler_config: Any | None = None,
        audio_enabled: bool = False,
        audio_max_seconds: float | None = None,
        transformers: bool = False,
    ):
        """
        Initialize the embedding engine.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Allow loaders to execute custom Python shipped
                with the model repo. Off by default for security (issue #926).
            batch_size: Explicit per-forward input chunk size override.
            scheduler_config: Shared scheduler configuration. Embedding uses
                embedding_batch_size as its per-forward input chunk size.
            audio_enabled: Load the model's audio tower so audio items are
                accepted (per-model embedding_audio_enabled setting).
            audio_max_seconds: Longest audio item read before the waveform is
                cut (per-model embedding_audio_max_seconds; None = processor
                default).
        """
        super().__init__()
        self._model_name = model_name
        self._transformers = transformers
        self._trust_remote_code = trust_remote_code
        self._audio_enabled = audio_enabled
        self._audio_max_seconds = audio_max_seconds
        if batch_size is None:
            batch_size = (
                getattr(scheduler_config, "embedding_batch_size", 32)
                if scheduler_config is not None
                else 32
            )
        self._batch_size = max(1, int(batch_size))
        self._model: Optional[MLXEmbeddingModel] = None
        self._fairness = ForwardFairnessGate(
            f"embed:{model_name}:{id(self):x}", scheduler_config
        )

    def set_memory_soft_limit(self, soft_limit_bytes: int) -> None:
        self._fairness.set_memory_soft_limit(soft_limit_bytes)

    def _executor(self) -> Executor:
        return get_torch_executor() if self._transformers else get_mlx_executor()

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    @property
    def processor(self) -> Any:
        """Get the processor/tokenizer."""
        return self._model.processor if self._model else None

    def max_input_tokens(self, max_length: int | None = None) -> int | None:
        """Per-input token limit ``embed(max_length=...)`` applies, if loaded."""
        return self._model.effective_max_length(max_length) if self._model else None

    async def run_tokenizer(self, fn: Callable[[], Any]) -> Any:
        """Run processor/tokenizer work on the thread embed() uses.

        HF fast tokenizers switch shared truncation state on every call, so
        tokenizer calls must not overlap a running embedding batch.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor(), fn)

    @property
    def hidden_size(self) -> Optional[int]:
        """Get the embedding dimension."""
        return self._model.hidden_size if self._model else None

    async def start(self) -> None:
        """Start the engine (load model if not loaded).

        Model loading runs on the global MLX executor to avoid Metal
        command buffer races with concurrent BatchGenerator steps.
        """
        if self._model is not None:
            return

        logger.info(f"Starting embedding engine: {self._model_name}")
        model_class = TorchEmbeddingModel if self._transformers else MLXEmbeddingModel
        self._model = model_class(
            self._model_name,
            trust_remote_code=self._trust_remote_code,
            audio_enabled=self._audio_enabled,
            audio_max_seconds=self._audio_max_seconds,
        )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor(), self._model.load)
        logger.info(f"Embedding engine started: {self._model_name}")

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        if self._model is None:
            return

        logger.info(f"Stopping embedding engine: {self._model_name}")
        model = self._model
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor(), model.close)
        self._model = None

        gc.collect()
        logger.info(f"Embedding engine stopped: {self._model_name}")

    async def embed(
        self,
        texts: Union[List[str], List[Dict[str, str]]],
        max_length: int | None = None,
        padding: bool = True,
        truncation: bool = True,
    ) -> EmbeddingOutput:
        """
        Generate embeddings for input texts.

        Args:
            texts: List of input texts
            max_length: Maximum token length for each text. If omitted, the
                model resolves its configured limit.
            padding: Whether to pad shorter sequences
            truncation: Whether to truncate longer sequences

        Returns:
            EmbeddingOutput with embeddings and token count
        """
        if self._model is None:
            raise RuntimeError("Engine not started. Call start() first.")

        model = self._model
        input_items = [texts] if isinstance(texts, str) else list(texts)

        if not input_items:
            return EmbeddingOutput(embeddings=[], total_tokens=0, dimensions=0)

        batch_size = self._batch_size
        activity_id = self._begin_activity(
            "embedding",
            detail="Embedding",
            total_items=len(input_items),
            metadata={"input_count": len(input_items), "batch_size": batch_size},
        )
        try:
            loop = asyncio.get_running_loop()
            embeddings: List[List[float]] = []
            total_tokens = 0
            dimensions = 0

            # A batch pads every input to its longest member, so a batch of mixed lengths spends
            # most of its compute on padding. Group similar lengths together and restore the
            # caller's order before returning, which leaves the response contract unchanged.
            order = sorted(range(len(input_items)), key=lambda i: _input_length(input_items[i]))
            ordered_items = [input_items[i] for i in order]

            fairness = self._fairness
            index = 0
            while index < len(ordered_items):
                # Limit each forward while another engine is decoding.
                cap = fairness.chunk_cap()
                size = batch_size if cap is None else max(1, min(batch_size, cap))
                batch = ordered_items[index:index + size]
                index += len(batch)

                def _embed_sync(batch=batch):
                    contended = fairness.wait_turn()
                    start_ts = time.perf_counter()
                    try:
                        return model.embed(
                            inputs=batch,
                            max_length=max_length,
                            padding=padding,
                            truncation=truncation,
                        )
                    finally:
                        if not self._transformers:
                            mx.synchronize()
                        fairness.settle(
                            time.perf_counter() - start_ts, len(batch), contended
                        )
                        if not self._transformers and fairness.should_clear_cache():
                            mx.clear_cache()

                output = await loop.run_in_executor(self._executor(), _embed_sync)
                embeddings.extend(output.embeddings)
                total_tokens += output.total_tokens
                if output.dimensions:
                    dimensions = output.dimensions
                self._update_activity(
                    activity_id,
                    completed_items=min(index, len(input_items)),
                    token_count=total_tokens,
                    dimensions=dimensions,
                )

            if len(embeddings) == len(order):
                restored: List[List[float]] = [[]] * len(order)
                for position, original_index in enumerate(order):
                    restored[original_index] = embeddings[position]
                embeddings = restored

            output = EmbeddingOutput(
                embeddings=embeddings,
                total_tokens=total_tokens,
                dimensions=dimensions,
            )
            self._update_activity(
                activity_id,
                token_count=output.total_tokens,
                dimensions=output.dimensions,
            )
            return output
        finally:
            self._end_activity(activity_id)

    async def embed_token_ids(
        self,
        ids_batch: List[List[int]],
        max_length: int | None = None,
    ) -> TokenEmbeddingOutput:
        """Per-token vectors for explicit token ids (late interaction / MaxSim).

        Mirrors :meth:`embed`: model work runs on the global MLX executor, the
        activity is reported, the batch is length-grouped and the caller's order
        is restored before returning. The caller owns the token window; the
        returned rows are sliced to each sequence's own length.

        Sequences with a NaN/Inf token vector are reported in
        ``non_finite_items`` as request-level indices (mapped through the
        length-grouping permutation); no vectors are returned for such a
        request.
        """
        if self._model is None:
            raise RuntimeError("Engine not started. Call start() first.")

        model = self._model
        sequences = [list(ids) for ids in ids_batch]
        if not sequences:
            return TokenEmbeddingOutput(
                token_embeddings=[], total_tokens=0, dimensions=0
            )

        batch_size = self._batch_size
        activity_id = self._begin_activity(
            "embedding",
            detail="Token embeddings",
            total_items=len(sequences),
            metadata={"input_count": len(sequences), "batch_size": batch_size},
        )
        try:
            loop = asyncio.get_running_loop()
            token_embeddings: List[List[List[float]]] = []
            total_tokens = 0
            dimensions = 0
            non_finite_items: List[int] = []

            order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
            ordered_sequences = [sequences[i] for i in order]

            fairness = self._fairness
            index = 0
            while index < len(ordered_sequences):
                # Limit each forward while another engine is decoding.
                cap = fairness.chunk_cap()
                size = batch_size if cap is None else max(1, min(batch_size, cap))
                batch = ordered_sequences[index:index + size]
                batch_start = index
                index += len(batch)

                def _embed_sync(batch=batch):
                    contended = fairness.wait_turn()
                    start_ts = time.perf_counter()
                    try:
                        return model.embed_token_ids(
                            batch, max_length=max_length
                        )
                    finally:
                        mx.synchronize()
                        fairness.settle(
                            time.perf_counter() - start_ts, len(batch), contended
                        )
                        if fairness.should_clear_cache():
                            mx.clear_cache()

                output = await loop.run_in_executor(get_mlx_executor(), _embed_sync)
                if output.non_finite_items:
                    # Map this batch's local rows back to request indices.
                    return TokenEmbeddingOutput(
                        token_embeddings=[],
                        total_tokens=total_tokens + output.total_tokens,
                        dimensions=dimensions or output.dimensions,
                        non_finite_items=[
                            order[batch_start + row]
                            for row in output.non_finite_items
                        ],
                    )
                token_embeddings.extend(output.token_embeddings)
                total_tokens += output.total_tokens
                if output.dimensions:
                    dimensions = output.dimensions
                self._update_activity(
                    activity_id,
                    completed_items=min(index, len(sequences)),
                    token_count=total_tokens,
                    dimensions=dimensions,
                )

            if len(token_embeddings) == len(order):
                restored: List[List[List[float]]] = [[]] * len(order)
                for position, original_index in enumerate(order):
                    restored[original_index] = token_embeddings[position]
                token_embeddings = restored

            output = TokenEmbeddingOutput(
                token_embeddings=token_embeddings,
                total_tokens=total_tokens,
                dimensions=dimensions,
                non_finite_items=non_finite_items,
            )
            self._update_activity(
                activity_id,
                token_count=output.total_tokens,
                dimensions=output.dimensions,
            )
            return output
        finally:
            self._end_activity(activity_id)

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        return {
            "model_name": self._model_name,
            "loaded": self._model is not None,
            "hidden_size": self.hidden_size,
            "batch_size": self._batch_size,
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self._model is None:
            return {"loaded": False, "model_name": self._model_name}
        return self._model.get_model_info()

    def __repr__(self) -> str:
        status = "running" if self._model is not None else "stopped"
        return f"<EmbeddingEngine model={self._model_name} status={status}>"
