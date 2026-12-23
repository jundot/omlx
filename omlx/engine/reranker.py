# SPDX-License-Identifier: Apache-2.0
"""
Reranker engine for oMLX.

This module provides an engine for document reranking using
SequenceClassification and CausalLM-based reranker models.
Unlike LLM engines, reranker engines don't support streaming
or chat completion.
"""

import asyncio
import gc
import logging
from concurrent.futures import Executor
from typing import Any, Dict

import mlx.core as mx

from ..engine_core import get_mlx_executor, get_torch_executor
from ..models.reranker import MLXRerankerModel, RerankOutput
from ..otel import genai_engine_span
from .base import BaseNonStreamingEngine
from .transformers_engine import TorchRerankerModel

logger = logging.getLogger(__name__)


class RerankerEngine(BaseNonStreamingEngine):
    """
    Engine for document reranking.

    This engine wraps MLXRerankerModel and provides async methods
    for integration with the oMLX server.

    Unlike BaseEngine, this doesn't support streaming or chat
    since reranking is computed in a single forward pass.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        transformers: bool = False,
    ):
        """
        Initialize the reranker engine.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Allow loaders to execute custom Python shipped
                with the model repo. Off by default for security (issue #926).
        """
        super().__init__()
        self._model_name = model_name
        self._trust_remote_code = trust_remote_code
        self._transformers = transformers
        self._model: MLXRerankerModel | None = None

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

    @property
    def num_labels(self) -> int | None:
        """Get the number of classification labels."""
        return self._model.num_labels if self._model else None

    async def start(self) -> None:
        """Start the engine (load model if not loaded).

        Model loading runs on the global MLX executor to avoid Metal
        command buffer races with concurrent BatchGenerator steps.
        """
        if self._model is not None:
            return

        logger.info(f"Starting reranker engine: {self._model_name}")
        model_class = TorchRerankerModel if self._transformers else MLXRerankerModel
        self._model = model_class(
            self._model_name, trust_remote_code=self._trust_remote_code
        )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor(), self._model.load)
        logger.info(f"Reranker engine started: {self._model_name}")

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        if self._model is None:
            return

        logger.info(f"Stopping reranker engine: {self._model_name}")
        model = self._model
        loop = asyncio.get_running_loop()
        close = getattr(model, "close", None)
        if callable(close):
            await loop.run_in_executor(self._executor(), close)
        self._model = None

        gc.collect()
        await loop.run_in_executor(
            get_mlx_executor(), lambda: (mx.synchronize(), mx.clear_cache())
        )
        logger.info(f"Reranker engine stopped: {self._model_name}")

    @genai_engine_span("retrieval", token_modality="rerank")
    async def rerank(
        self,
        query: "str | dict",
        documents: "list[str] | list[dict]",
        top_n: int | None = None,
        max_length: int | None = None,
        instruction: str | None = None,
    ) -> RerankOutput:
        """
        Rerank documents by relevance to the query.

        Args:
            query: The search query. String for text-only rerankers, or dict
                with 'text' and/or 'image' for multimodal rerankers.
            documents: List of documents. Strings or dicts with 'text' and/or
                'image' keys.
            top_n: Number of top results to return (None = all)
            max_length: Maximum token length for each query-document pair.
                If None, uses model-appropriate default (the tokenizer limit
                for encoders, 8192 for CausalLM).
            instruction: Task instruction for Qwen3 rerankers (None = default).

        Returns:
            RerankOutput with scores, sorted indices, and token count
        """
        if self._model is None:
            raise RuntimeError("Engine not started. Call start() first.")

        model = self._model

        def _rerank_sync():
            try:
                return model.rerank(
                    query=query,
                    documents=documents,
                    max_length=max_length,
                    instruction=instruction,
                )
            finally:
                if not self._transformers:
                    mx.synchronize()
                    mx.clear_cache()

        activity_id = self._begin_activity(
            "reranking",
            detail="Reranking",
            total_items=len(documents),
            metadata={"document_count": len(documents)},
        )
        try:
            loop = asyncio.get_running_loop()
            output = await loop.run_in_executor(self._executor(), _rerank_sync)
            self._update_activity(activity_id, token_count=output.total_tokens)

            # Apply top_n filtering if specified
            if top_n is not None and top_n < len(output.indices):
                top_indices = output.indices[:top_n]
                # Keep original scores but note which indices are in top_n
                return RerankOutput(
                    scores=output.scores,
                    indices=top_indices,
                    total_tokens=output.total_tokens,
                )

            return output
        finally:
            self._end_activity(activity_id)

    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        return {
            "model_name": self._model_name,
            "loaded": self._model is not None,
            "num_labels": self.num_labels,
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self._model is None:
            return {"loaded": False, "model_name": self._model_name}
        return self._model.get_model_info()

    def __repr__(self) -> str:
        status = "running" if self._model is not None else "stopped"
        return f"<RerankerEngine model={self._model_name} status={status}>"
