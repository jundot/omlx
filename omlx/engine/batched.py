# SPDX-License-Identifier: Apache-2.0
"""
Batched engine for continuous batching with multiple concurrent users.

This engine wraps AsyncEngineCore to provide continuous batching
for better throughput when serving multiple concurrent requests.
"""

import asyncio
import copy
import functools
import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from ..adapter.output_parser import repair_tool_parser
from ..api.tool_calling import convert_tools_for_template
from ..api.utils import clean_special_tokens, detect_and_strip_partial
from ..lora_adapters import apply_adapter, apply_adapter_set
from ..model_settings import (
    a8_prefill_on,
    ane_prefill_backend,
    ane_prefill_fraction,
    ane_prefill_gdn_fraction,
    ane_prefill_shared_fraction,
    specprefill_draft,
    validate_ane_prefill,
)
from ..oqh.format import is_oqh_checkpoint
from ..patches.mlx_lm_mtp import drafter_target
from ..reasoning_effort import apply_chat_template_with_reasoning_effort_fallback
from ..specprefill.draft import attach_specprefill_draft
from ..speculative.dflash import attach_drafter, detach_drafter
from ..utils.prefix_tokens import encode_prompt, prefix_token_cache_for
from ..utils.tokenizer import get_tokenizer_config, is_mimo_tool_template
from .base import (
    BaseEngine,
    GenerationOutput,
    _clear_teardown_references,
    _close_engine_core,
    _run_scheduler_preflight_with_cleanup_retry,
    _warn_scheduler_unreachable_once,
)

logger = logging.getLogger(__name__)


# Optional Harmony adapter import
try:
    from ..adapter.harmony import preprocess_harmony_messages

    HAS_HARMONY_ADAPTER = True
except ImportError:
    HAS_HARMONY_ADAPTER = False
    preprocess_harmony_messages = None  # type: ignore


def _mtp_sidecar_load_kwargs(model_name: str) -> dict[str, Any]:
    """Loader kwargs for a MiMo MTP sidecar next to the checkpoint.

    MLX conversions of MiMo V2 drop the next-token-prediction layers; the
    upstream ``model_mtp.safetensors`` under ``<model>/mtp/`` restores
    Lightning MTP decoding (same rule as ``load_text_model``).
    """
    from ..utils.model_loading import mimo_mtp_sidecar_config

    sidecar_config = mimo_mtp_sidecar_config(model_name)
    return {"model_config": sidecar_config} if sidecar_config else {}


class BatchedEngine(BaseEngine):
    """
    Batched engine for continuous batching.

    This engine provides better throughput when serving multiple
    concurrent users by batching requests together.
    """

    def __init__(
        self,
        model_name: str,
        trust_remote_code: bool = False,
        scheduler_config: Any | None = None,
        stream_interval: int = 1,
        enable_thinking: bool | None = None,
        model_settings: Any | None = None,
        prefill_eviction_callback: Any | None = None,
        lora_adapters: list[str | None] | None = None,
        lora_default: str | None = None,
    ):
        """
        Initialize the batched engine.

        Args:
            model_name: HuggingFace model name or local path
            trust_remote_code: Whether to trust remote code
            scheduler_config: Optional scheduler configuration
            stream_interval: Tokens to batch before streaming (1=every token)
            enable_thinking: Enable thinking mode for reasoning models (passed to chat_template_kwargs)
            model_settings: Optional per-model settings for post-load transforms
        """
        self._model_name = model_name
        self._trust_remote_code = trust_remote_code
        self._scheduler_config = scheduler_config
        self._stream_interval = stream_interval
        self._enable_thinking = enable_thinking
        self._model_settings = model_settings
        self._prefill_eviction_callback = prefill_eviction_callback
        self.lora_adapters = lora_adapters
        self._lora_default = lora_default
        self._lora_wrappers: list = []
        self.lora_errors: dict[str, str] = {}

        self._model = None
        self._tokenizer = None
        self._prefix_tokens = None
        self._engine = None
        self._loaded = False
        self._dflash_drafter: Any | None = None
        self.specprefill_draft_path: str | None = None
        self.specprefill_failed_draft: str | None = None
        self._grammar_compiler = None
        self._grammar_compiler_init_attempted = False
        self._grammar_compiler_lock = threading.Lock()

    async def _preflight_or_raise_with_eviction(
        self,
        scheduler: Any,
        *,
        num_prompt_tokens: int,
        request_id: str | None,
    ) -> None:
        await _run_scheduler_preflight_with_cleanup_retry(
            scheduler,
            num_prompt_tokens=num_prompt_tokens,
            request_id=request_id,
            eviction_callback=self._prefill_eviction_callback,
            executor=getattr(
                getattr(getattr(self, "_engine", None), "engine", None),
                "_mlx_executor",
                None,
            ),
        )

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self._model_name

    @property
    def tokenizer(self) -> Any:
        """Get the tokenizer."""
        return self._tokenizer

    @property
    def supports_logprobs(self) -> bool:
        return True

    @property
    def supports_early_tool_call_streaming(self) -> bool:
        """Opt in only when the local scheduler has no structured parser."""

        scheduler = getattr(
            getattr(getattr(self, "_engine", None), "engine", None),
            "scheduler",
            None,
        )
        return bool(
            scheduler is not None
            and hasattr(scheduler, "_output_parser_factory")
            and scheduler._output_parser_factory is None
        )

    @property
    def model_type(self) -> str | None:
        """Get the model type from config (e.g., 'gpt_oss', 'llama', 'qwen2')."""
        if getattr(self, "_model", None) is None:
            return None
        # Try different ways to access model_type
        try:
            if hasattr(self._model, "config"):
                config = self._model.config
                if hasattr(config, "model_type"):
                    model_type = config.model_type
                    return model_type if isinstance(model_type, str) else None
                elif isinstance(config, dict):
                    model_type = config.get("model_type")
                    return model_type if isinstance(model_type, str) else None
            if hasattr(self._model, "args"):
                args = self._model.args
                if hasattr(args, "model_type"):
                    model_type = args.model_type
                    return model_type if isinstance(model_type, str) else None
        except Exception as e:
            logger.debug(f"Error getting model_type: {e}")
        return None

    @property
    def message_extractor(self):
        """Return the model-specific message extractor function, or ``None``.

        ``None`` means the server should use its default extractor
        (``extract_text_content`` or ``extract_multimodal_content``).
        """
        try:
            from ..adapter.output_parser import detect_message_extractor

            model_config = None
            if self._model is not None and hasattr(self._model, "config"):
                cfg = self._model.config
                if hasattr(cfg, "model_type"):
                    model_config = {"model_type": cfg.model_type}
                elif isinstance(cfg, dict):
                    model_config = cfg
            if model_config is None and (model_type := self.model_type) is not None:
                # mlx-lm models expose ``args`` rather than ``config``.
                model_config = {"model_type": model_type}
            return detect_message_extractor(self._model_name, model_config)
        except Exception:
            return None

    @property
    def grammar_compiler(self):
        """Lazily create and return a GrammarCompiler for this model.

        Returns ``None`` when xgrammar is not installed or initialization fails.
        """
        if self._grammar_compiler is not None:
            return self._grammar_compiler
        # Prompt preparation calls this from worker threads. Build it once.
        with self._grammar_compiler_lock:
            if self._grammar_compiler is not None:
                return self._grammar_compiler
            if self._grammar_compiler_init_attempted:
                return None
            self._grammar_compiler_init_attempted = True
            try:
                from ..api.grammar import (
                    GRAMMAR_CACHE_LIMIT_BYTES,
                    create_grammar_compiler,
                )

                self._grammar_compiler = create_grammar_compiler(
                    self._tokenizer,
                    self._model,
                    stop_token_ids=self._engine.engine.scheduler._get_stop_tokens(),
                    cache_limit_bytes=(
                        64 * 1024**2
                        if self.model_type == "k2_horizon"
                        else GRAMMAR_CACHE_LIMIT_BYTES
                    ),
                )
                logger.info("GrammarCompiler initialized for %s", self._model_name)
            except Exception:
                from ..utils.install import get_install_method

                method = get_install_method()
                if self.model_type == "k2_horizon":
                    logger.info(
                        "K2 tool grammar is unavailable; generating unconstrained "
                        "tool calls with normal API parsing. Install omlx[grammar] "
                        "to enable tool-name constraints."
                    )
                elif method == "dmg":
                    logger.warning(
                        "GrammarCompiler initialization failed for %s on the "
                        "DMG build. The bundle ships xgrammar against a torch "
                        "stub; this usually means the bundled xgrammar / tvm-"
                        "ffi version drifted past what the stub covers.",
                        self._model_name,
                    )
                elif method == "homebrew":
                    logger.info(
                        "Structured output requires xgrammar. "
                        "Reinstall with: brew reinstall omlx --with-grammar"
                    )
                else:
                    logger.info(
                        "Structured output requires xgrammar. "
                        "Install with: pip install 'omlx[grammar]'"
                    )
            return self._grammar_compiler

    @property
    def prefix_cache_enabled(self) -> bool:
        """True when the scheduler has a BlockAwarePrefixCache wired up."""
        if self._engine is None:
            return False
        try:
            return self._engine.engine.scheduler.block_aware_cache is not None
        except AttributeError:
            return False

    def _preprocess_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Preprocess messages for model-specific formats.

        Handles Harmony formatting and required K2 assistant reasoning fields.

        Args:
            messages: List of chat messages

        Returns:
            Preprocessed messages
        """
        if self.model_type == "gpt_oss" and HAS_HARMONY_ADAPTER:
            return preprocess_harmony_messages(messages)
        if self.model_type == "k2_horizon":
            from ..api.utils import extract_k2_horizon_messages

            return extract_k2_horizon_messages(messages)
        return messages

    async def start(self) -> None:
        """Start the engine (load model if not loaded)."""
        if self._loaded:
            return

        import asyncio

        from ..engine_core import AsyncEngineCore, EngineConfig
        from ..scheduler import SchedulerConfig
        from ..utils.model_loading import (
            lm_load_compat,
            maybe_apply_pre_load_patches,
            maybe_load_custom_quantization,
        )

        # Build tokenizer config with model-specific fixes
        tokenizer_config = get_tokenizer_config(
            self._model_name,
            trust_remote_code=self._trust_remote_code,
        )

        # Apply pre-load patches that need to register modules into
        # sys.modules before mlx_lm.load() runs (e.g. DeepSeek V4 PR 1192,
        # native MTP PR 990 / PR 15). Gated on model_type and per-model
        # settings, so other models pay zero cost.
        maybe_apply_pre_load_patches(
            self._model_name, model_settings=self._model_settings
        )

        # Load model on the global MLX executor to avoid blocking the event loop
        # while ensuring no concurrent Metal operations. See issue #85.
        from ..engine_core import get_mlx_executor

        def _load_model_sync():
            custom_loaded = maybe_load_custom_quantization(
                self._model_name,
                is_vlm=False,
            )
            if custom_loaded is not None:
                model, processor = custom_loaded
                return model, getattr(processor, "tokenizer", processor)

            return lm_load_compat(
                self._model_name,
                tokenizer_config=tokenizer_config,
                trust_remote_code=self._trust_remote_code,
                **_mtp_sidecar_load_kwargs(self._model_name),
                # With expert offload the load stays lazy so the wrap below
                # can drop non-resident expert tensors BEFORE anything
                # materializes them; materialize_lazy_state then evaluates
                # what remains. Without offload, load eagerly as before.
                lazy=bool(
                    getattr(self._model_settings, "moe_expert_offload_enabled", False)
                ),
            )

        loop = asyncio.get_running_loop()
        self._model, self._tokenizer = await loop.run_in_executor(
            get_mlx_executor(), _load_model_sync
        )
        # The scheduler repairs only its deep copy, and API tool parsing reads
        # this tokenizer. Repair it here only for MiMo-format templates (#4933).
        if is_mimo_tool_template(getattr(self._tokenizer, "chat_template", None)):
            repair_tool_parser(self._tokenizer)
        self._prefix_tokens = prefix_token_cache_for(self._tokenizer)

        # Apply post-load transforms (e.g., IndexCache for DSA models)
        from ..utils.model_loading import (
            apply_activation_fp16,
            apply_post_load_transforms,
            materialize_lazy_state,
        )

        self._model = apply_post_load_transforms(self._model, self._model_settings)

        # MoE expert offload: replace covered SwitchGLU layers with a
        # fetch-on-miss LRU cache streaming experts from the checkpoint's
        # own safetensors. Must run BEFORE materialize_lazy_state — the load
        # above stayed lazy when this is enabled, and dropping the stock
        # modules here is what keeps non-resident experts from ever
        # materializing. Runs on the MLX executor because it allocates the
        # resident slot tensors (#1304).
        moe_offload_wrapped = 0
        offload_stats = offload_release = offload_restore = None
        offload_releasable = None
        if getattr(self._model_settings, "moe_expert_offload_enabled", False):
            from ..patches.moe_expert_offload import (
                apply_moe_expert_offload,
                materialize_offload_state,
                moe_offload_caches,
                moe_offload_stats,
                releasable_moe_offload_bytes,
                release_moe_offload_slots,
                restore_moe_offload_slots,
            )

            fraction = float(
                getattr(
                    self._model_settings,
                    "moe_expert_offload_resident_fraction",
                    0.25,
                )
            )
            # Lightning MTP: the draft head's experts stay resident while the
            # backbone streams, matching the VLM engine and what admission
            # prices (run_in_executor takes no kwargs, so bind with partial).
            moe_offload_wrapped = await loop.run_in_executor(
                get_mlx_executor(),
                functools.partial(
                    apply_moe_expert_offload,
                    mtp_resident=bool(
                        getattr(self._model_settings, "mtp_enabled", False)
                    ),
                ),
                self._model,
                self._model_name,
                fraction,
            )
            if moe_offload_wrapped:
                # The caches' slot maps and resident slots live on plain
                # attributes outside the module tree, so materialize_lazy_state
                # below never reaches them; left lazy they stay bound to this
                # loader stream and the first request from an inference thread
                # dies with "There is no Stream(gpu, N) in current thread".
                await loop.run_in_executor(
                    get_mlx_executor(), materialize_offload_state, self._model
                )
                caches = moe_offload_caches(self._model)
                offload_stats = functools.partial(moe_offload_stats, caches=caches)
                offload_release = functools.partial(release_moe_offload_slots, caches)
                offload_restore = functools.partial(restore_moe_offload_slots, caches)
                offload_releasable = functools.partial(
                    releasable_moe_offload_bytes, caches
                )

        # Materialize lazy buffers on the loader thread so per-engine
        # inference threads can read them (#1304).
        await loop.run_in_executor(
            get_mlx_executor(), materialize_lazy_state, self._model
        )
        await loop.run_in_executor(
            get_mlx_executor(),
            apply_activation_fp16,
            self._model,
            self._model_settings,
        )
        # After the fp16 recast so the adapter takes the activation dtype, and
        # before the fusions and packers that replace the projections.
        lora_path = getattr(self._model_settings, "lora_adapter", None)
        if self.lora_adapters:
            self._lora_wrappers, self.lora_errors = await loop.run_in_executor(
                get_mlx_executor(), apply_adapter_set, self._model, self.lora_adapters
            )
            logger.info(
                "LoRA adapters %s: %d projections",
                self.lora_adapters,
                len(self._lora_wrappers),
            )
            for path, reason in self.lora_errors.items():
                logger.warning("LoRA adapter %s could not be loaded: %s", path, reason)
        elif lora_path:
            wrapped = await loop.run_in_executor(
                get_mlx_executor(), apply_adapter, self._model, lora_path
            )
            logger.info("LoRA adapter %s: %d projections", lora_path, wrapped)

        # Supported MoE gate+up regroup: concatenate the routed experts'
        # gate and up projections so decode runs 2 gather_qmm launches per
        # MoE layer instead of 3 (issue #2238). Bit-exact; runs on the MLX
        # executor because it rewrites weights in place.
        if moe_offload_wrapped:
            # Fusion concatenates the stock SwitchGLU gate/up weights in RAM,
            # which cannot apply to experts that were never materialized; the
            # offloaded modules aren't stock SwitchGLU anyway, so fusion
            # would find nothing. Skip it explicitly and say why.
            logger.info(
                "moe expert offload active (%d layers): skipping gate/up fusion",
                moe_offload_wrapped,
            )
        elif (
            getattr(self._model_settings, "moe_gate_up_fusion_enabled", True)
            is not False
        ):
            try:
                from ..patches.moe_gate_up_fusion import apply_moe_gate_up_fusion

                await loop.run_in_executor(
                    get_mlx_executor(),
                    apply_moe_gate_up_fusion,
                    self._model,
                )
            except Exception:
                logger.debug("MoE gate+up fusion not applied", exc_info=True)

        # Qwen MoE decode router: fuse the top-k select + renormalize chain
        # into one launch (the composed argpartition chain is ~2 ms/token on
        # the 256-expert 35B-A3B).
        try:
            from ..patches.qwen35_moe_router import (
                apply_qwen35_moe_router_patch,
            )

            apply_qwen35_moe_router_patch()
        except Exception:
            logger.debug("Qwen MoE router patch not applied", exc_info=True)

        # TurboQuant KV cache: patch attention and set kv_bits on scheduler
        if self._model_settings is not None:
            tq_enabled = getattr(self._model_settings, "turboquant_kv_enabled", False)
            if tq_enabled:
                from ..patches.turboquant_attention import (
                    apply_turboquant_attention_patch,
                )

                apply_turboquant_attention_patch()

        # Install after TurboQuant so only non-quantized, long SDPA256 prefills
        # take the bounded route used by the prefill memory estimator.
        if getattr(self._model_settings, "sdpa256_prefill_enabled", True) is not False:
            try:
                from ..patches.sdpa256_attention import (
                    apply_sdpa256_attention_patch,
                )

                apply_sdpa256_attention_patch()
            except Exception:
                logger.debug("sdpa256 attention patch not applied", exc_info=True)

        # Qwen3.5/3.6 head_dim=256 causal prefill -> native steel FA kernel.
        # Strictly shape-gated; decode, quantized-cache paths, and unsupported
        # models fall through to the previous SDPA implementation.
        if (
            getattr(self._model_settings, "fa256_steel_prefill_enabled", True)
            is not False
        ):
            try:
                from ..patches.qwen35_fa256_attention import (
                    apply_qwen35_fa256_attention_patch,
                )

                apply_qwen35_fa256_attention_patch()
            except Exception:
                logger.debug("Qwen FA-256 steel patch not applied", exc_info=True)

        # Qwen3.5/3.6 q4 prefill linears -> native qmm tile tuned for long
        # batches. Strictly gated in the patch; decode and unsupported linears
        # fall through.
        if (
            getattr(self._model_settings, "qwen35_q4_mlp_prefill_enabled", True)
            is not False
        ):
            try:
                from ..patches.qwen35_q4_mlp import (
                    apply_qwen35_q4_lm_prefill_linear_patch,
                    apply_qwen35_q4_mlp_patch,
                )

                apply_qwen35_q4_mlp_patch()
                apply_qwen35_q4_lm_prefill_linear_patch()
            except Exception:
                logger.debug("Qwen q4 MLP prefill patch not applied", exc_info=True)

        # oQ mixed-bit QxA8 prefill kernels. Gated on the per-model setting
        # because it quantizes activations to INT8, which changes numerics;
        # the patch itself falls through for anything it cannot route.
        # A8 and ANE prefill read affine weights; oQh linears have none.
        oqh = is_oqh_checkpoint(self._model_name)
        if oqh and a8_prefill_on(self._model_settings):
            logger.warning("A8 prefill does not read oQh weights; it stays off")
        elif a8_prefill_on(self._model_settings):
            try:
                from ..patches.qwen35_oq_a8 import apply_qwen35_oq_a8_patch

                # The model itself is what gets opted in: the patch tags its
                # modules, so a model loaded with the setting off is never
                # routed even though the class wrapper is process-wide.
                apply_qwen35_oq_a8_patch(
                    self._model,
                    min_tokens=int(
                        getattr(self._model_settings, "a8_prefill_min_tokens", 128)
                    ),
                )
            except Exception:
                logger.debug("oQ A8 prefill patch not applied", exc_info=True)

        ane_backend = ane_prefill_backend(self.model_type)
        ane_enabled = getattr(self._model_settings, "qwen35_ane_prefill_enabled", False)
        if ane_enabled and oqh:
            logger.warning("ANE prefill does not read oQh weights; it stays off")
            ane_enabled = False
        if ane_enabled:
            validate_ane_prefill(self._model_settings.to_dict(), self.model_type)
            ane_fraction = ane_prefill_fraction(
                self._model_settings.qwen35_ane_prefill_fraction, self.model_type
            )
        if ane_enabled and ane_backend == "k2":
            from ..patches.k2_horizon.ane_prefill import enable_ane_prefill

            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: enable_ane_prefill(
                    self._model,
                    fraction=ane_fraction,
                    shared_fraction=ane_prefill_shared_fraction(
                        self._model_settings.qwen35_ane_prefill_shared_fraction,
                        self.model_type,
                    ),
                    width=self._model_settings.qwen35_ane_prefill_sequence_length,
                ),
            )

        ane_prefill_sequence_length = 0
        if ane_enabled and ane_backend == "mistral5":
            try:
                from ..patches.mistral_large5.ane_prefill import (
                    enable_mistral5_ane_prefill,
                )

                requested_ane_sequence_length = int(
                    getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_sequence_length",
                        2048,
                    )
                )

                def _enable_mistral5_ane_prefill():
                    raw_tail_pad = int(
                        getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_tail_padding_min_tokens",
                            0,
                        )
                        or 0
                    )
                    return enable_mistral5_ane_prefill(
                        self._model,
                        sequence_length=requested_ane_sequence_length,
                        tail_padding_min_tokens=(
                            raw_tail_pad if raw_tail_pad > 0 else None
                        ),
                        fraction=ane_fraction,
                        shared_fraction=ane_prefill_shared_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_shared_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_max_layers",
                            64,
                        ),
                        gdn=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn",
                            True,
                        ),
                        gdn_fraction=ane_prefill_gdn_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_gdn_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        gdn_max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn_max_layers",
                            48,
                        ),
                        dual_ane=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_dual_ane",
                            True,
                        ),
                        causal_pipeline=bool(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_causal_pipeline",
                                False,
                            )
                        ),
                    )

                ane_count = await loop.run_in_executor(
                    get_mlx_executor(),
                    _enable_mistral5_ane_prefill,
                )
                if ane_count or getattr(
                    self._model, "_omlx_ane_gdn_prefill_count", 0
                ):
                    ane_prefill_sequence_length = requested_ane_sequence_length
            except Exception:
                logger.warning("Mistral5 ANE prefill not enabled", exc_info=True)
        if ane_enabled and ane_backend == "qwen4":
            try:
                from ..patches.qwen4_ane_prefill import enable_qwen4_ane_prefill

                requested_ane_sequence_length = int(
                    getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_sequence_length",
                        4096,
                    )
                )

                def _enable_qwen4_ane_prefill():
                    raw_tail_pad = int(
                        getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_tail_padding_min_tokens",
                            0,
                        )
                        or 0
                    )
                    return enable_qwen4_ane_prefill(
                        self._model,
                        sequence_length=requested_ane_sequence_length,
                        tail_padding_min_tokens=(
                            raw_tail_pad if raw_tail_pad > 0 else None
                        ),
                        shared_fraction=ane_prefill_shared_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_shared_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_max_layers",
                            64,
                        ),
                        gdn=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn",
                            True,
                        ),
                        gdn_fraction=ane_prefill_gdn_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_gdn_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        gdn_max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn_max_layers",
                            64,
                        ),
                        dual_ane=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_dual_ane",
                            True,
                        ),
                        causal_pipeline=bool(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_causal_pipeline",
                                False,
                            )
                        ),
                    )

                ane_count = await loop.run_in_executor(
                    get_mlx_executor(),
                    _enable_qwen4_ane_prefill,
                )
                if ane_count or getattr(
                    self._model, "_omlx_ane_gdn_prefill_count", 0
                ):
                    ane_prefill_sequence_length = requested_ane_sequence_length
            except Exception:
                logger.warning("Qwen4 ANE prefill not enabled", exc_info=True)
        if ane_enabled and ane_backend == "glimmer":
            try:
                from ..patches.muse_glimmer_ane_prefill import (
                    enable_muse_glimmer_ane_prefill,
                )

                requested_ane_sequence_length = int(
                    getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_sequence_length",
                        2048,
                    )
                )

                def _enable_glimmer_ane_prefill():
                    max_layers = getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_max_layers",
                        64,
                    )
                    raw_gdn_max_layers = getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_gdn_max_layers",
                        64,
                    )
                    gdn_max_layers = (
                        max_layers
                        if raw_gdn_max_layers == 48
                        else raw_gdn_max_layers
                    )
                    raw_tail_pad = int(
                        getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_tail_padding_min_tokens",
                            0,
                        )
                        or 0
                    )
                    return enable_muse_glimmer_ane_prefill(
                        self._model,
                        sequence_length=requested_ane_sequence_length,
                        tail_padding_min_tokens=(
                            raw_tail_pad if raw_tail_pad > 0 else None
                        ),
                        fraction=ane_prefill_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        max_layers=max_layers,
                        gdn=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn",
                            True,
                        ),
                        gdn_fraction=ane_prefill_gdn_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_gdn_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        gdn_max_layers=gdn_max_layers,
                        dual_ane=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_dual_ane",
                            True,
                        ),
                        causal_pipeline=bool(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_causal_pipeline",
                                False,
                            )
                        ),
                    )

                ane_count = await loop.run_in_executor(
                    get_mlx_executor(),
                    _enable_glimmer_ane_prefill,
                )
                if ane_count or getattr(
                    self._model, "_omlx_ane_gdn_prefill_count", 0
                ):
                    ane_prefill_sequence_length = requested_ane_sequence_length
            except Exception:
                logger.warning("Muse Glimmer ANE prefill not enabled", exc_info=True)
        if ane_enabled and ane_backend == "qwen":
            try:
                from ..patches.qwen35_ane_prefill import enable_qwen35_ane_prefill

                requested_ane_sequence_length = int(
                    getattr(
                        self._model_settings,
                        "qwen35_ane_prefill_sequence_length",
                        2048,
                    )
                )

                def _enable_ane_prefill():
                    return enable_qwen35_ane_prefill(
                        self._model,
                        sequence_length=requested_ane_sequence_length,
                        tail_padding_min_tokens=int(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_tail_padding_min_tokens",
                                0,
                            )
                            or 0
                        ),
                        fraction=ane_fraction,
                        max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_max_layers",
                            64,
                        ),
                        gdn=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn",
                            True,
                        ),
                        gdn_fraction=ane_prefill_gdn_fraction(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_gdn_fraction",
                                None,
                            ),
                            self.model_type,
                        ),
                        gdn_max_layers=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_gdn_max_layers",
                            48,
                        ),
                        dual_ane=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_dual_ane",
                            True,
                        ),
                        ane_down_fraction=(
                            ane_fraction
                            if getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_fused_down",
                                False,
                            )
                            else 0.0
                        ),
                        fused_down=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_fused_down",
                            False,
                        ),
                        cpu_fraction=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_fraction",
                            0.135,
                        )
                        if getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_enabled",
                            False,
                        )
                        else 0.0,
                        cpu_down_fraction=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_down_fraction",
                            0.0,
                        )
                        if getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_enabled",
                            False,
                        )
                        else 0.0,
                        cpu_gdn_fraction=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_gdn_fraction",
                            0.0,
                        )
                        if getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_enabled",
                            False,
                        )
                        else 0.0,
                        cpu_threads=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_threads",
                            8,
                        ),
                        cpu_shared_resource=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_cpu_shared_resource",
                            True,
                        ),
                        causal_pipeline=bool(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_causal_pipeline",
                                False,
                            )
                        ),
                        attn_mlp_fraction=getattr(
                            self._model_settings,
                            "qwen35_ane_prefill_attn_mlp_fraction",
                            None,
                        ),
                        attn_q_gate=bool(
                            getattr(
                                self._model_settings,
                                "qwen35_ane_prefill_attn_q_gate",
                                False,
                            )
                        ),
                    )

                ane_count = await loop.run_in_executor(
                    get_mlx_executor(),
                    _enable_ane_prefill,
                )
                if ane_count or getattr(
                    self._model, "_omlx_ane_gdn_prefill_count", 0
                ):
                    ane_prefill_sequence_length = requested_ane_sequence_length
            except Exception:
                logger.warning("Qwen ANE prefill not enabled", exc_info=True)

        # Qwen3.5/3.6 sparse MoE prefill -> native weighted-sum after sorted
        # SwitchGLU. Strictly gated; decode and unsupported MoE variants fall
        # through to stock mlx-lm.
        if (
            getattr(self._model_settings, "qwen35_moe_weighted_sum_enabled", True)
            is not False
        ):
            try:
                from ..patches.qwen35_moe_weighted_sum import (
                    apply_qwen35_moe_weighted_sum_patch,
                )

                apply_qwen35_moe_weighted_sum_patch()
            except Exception:
                logger.debug("Qwen MoE weighted-sum patch not applied", exc_info=True)

        if (
            getattr(self._model_settings, "qwen35_ragged_decode_fallback_enabled", True)
            is not False
        ):
            try:
                from ..patches.qwen35_ragged_decode import (
                    apply_qwen35_ragged_decode_patch,
                )

                apply_qwen35_ragged_decode_patch()
            except Exception:
                logger.debug("qwen3_5 ragged decode patch not applied", exc_info=True)

        # Create engine config (copy to avoid mutating the shared instance)
        scheduler_config = (
            copy.copy(self._scheduler_config)
            if self._scheduler_config
            else SchedulerConfig()
        )
        scheduler_config.moe_offload_active = bool(moe_offload_wrapped)
        signature = getattr(self._model, "_omlx_k2_ane_signature", None)
        if signature:
            scheduler_config.model_name = (
                (scheduler_config.model_name or self._model_name) + ":" + signature
            )
        engine_config = EngineConfig(
            model_name=self._model_name,
            scheduler_config=scheduler_config,
            stream_interval=self._stream_interval,
            prefill_eviction_callback=self._prefill_eviction_callback,
        )

        # Create async engine
        self._engine = AsyncEngineCore(
            model=self._model,
            tokenizer=self._tokenizer,
            config=engine_config,
        )

        await self._engine.engine.start()

        # TurboQuant KV cache: propagate bits to scheduler
        scheduler = self._engine.engine.scheduler
        scheduler._lora_wrappers = self._lora_wrappers
        scheduler.moe_offload_stats = offload_stats
        scheduler.moe_offload_release = offload_release
        scheduler.moe_offload_restore = offload_restore
        scheduler.moe_offload_releasable = offload_releasable
        if ane_prefill_sequence_length:
            from ..patches.qwen35_ane_prefill import (
                configure_qwen35_ane_prefill_scheduler,
            )

            _ane_cfg = getattr(
                self._model, "_omlx_ane_causal_pipeline_config", None
            )
            configure_qwen35_ane_prefill_scheduler(
                scheduler,
                ane_prefill_sequence_length,
                causal_pipeline=bool(
                    _ane_cfg is not None
                    and getattr(_ane_cfg, "causal_pipeline", True)
                ),
            )
            monitor = getattr(scheduler, "memory_monitor", None)
            if monitor is not None and ane_backend == "mistral5":
                from ..patches.mistral_large5.ane_prefill import (
                    mistral5_ane_prefill_transient_bytes,
                )

                monitor.set_ane_prefill_transient_bytes(
                    mistral5_ane_prefill_transient_bytes(self._model)
                )
            elif monitor is not None and ane_backend == "qwen4":
                from ..patches.qwen4_ane_prefill import (
                    qwen4_ane_prefill_transient_bytes,
                )

                monitor.set_ane_prefill_transient_bytes(
                    qwen4_ane_prefill_transient_bytes(self._model)
                )
            elif monitor is not None and ane_backend == "glimmer":
                from ..patches.muse_glimmer_ane_prefill import (
                    muse_glimmer_ane_prefill_transient_bytes,
                )

                monitor.set_ane_prefill_transient_bytes(
                    muse_glimmer_ane_prefill_transient_bytes(self._model)
                )
        if self._model_settings is not None:
            tq_enabled = getattr(self._model_settings, "turboquant_kv_enabled", False)
            if tq_enabled:
                tq_bits = float(getattr(self._model_settings, "turboquant_kv_bits", 4))
                scheduler._turboquant_kv_bits = tq_bits
                scheduler._turboquant_kv_scheme = getattr(
                    self._model_settings, "turboquant_kv_scheme", "turboquant"
                )
                scheduler._turboquant_skip_last = getattr(
                    self._model_settings, "turboquant_skip_last", True
                )
                inferred = scheduler._infer_live_layer_cache_types()
                if inferred is not None and inferred[1] is None:
                    logger.warning(
                        "KV cache compression (%s, %s bits) is not supported "
                        "for this model's cache layout; using the native cache layout",
                        scheduler._turboquant_kv_scheme,
                        tq_bits,
                    )
                    scheduler._turboquant_kv_bits = None
                else:
                    logger.info(
                        "KV cache compression enabled: %s, %s bits",
                        scheduler._turboquant_kv_scheme,
                        tq_bits,
                    )
                scheduler._set_model_info_for_monitor()
        scheduler.refresh_ssd_layer_signature()

        draft_path = specprefill_draft(self._model_settings)
        if draft_path:
            await loop.run_in_executor(
                get_mlx_executor(), attach_specprefill_draft, self, draft_path
            )

        self._loaded = True
        logger.info(f"BatchedEngine loaded: {self._model_name}")

    def _dflash_host(self) -> Any:
        return getattr(self._model, "language_model", self._model)

    def prepare_dflash_target(self) -> Any:
        """Return the model a DFlash drafter binds to, ready for captures.

        Plain-attention models without speculative rollback (Qwen3, Laguna)
        gain layer captures and rollback here, before the drafter binds.
        """
        if not hasattr(self._dflash_host(), "rollback_speculative_cache"):
            drafter_target.apply(self._dflash_host())
        return self._model

    def set_dflash_drafter(self, drafter: Any) -> None:
        """Attach a DFlash block drafter to the Lightning MTP decode path."""
        attach_drafter(self._dflash_host(), drafter)
        self._dflash_drafter = drafter
        logger.info(
            "DFlash drafter attached to engine: %s (kind=%s, block=%d, layers=%s)",
            self._model_name,
            drafter.kind,
            drafter.block_size,
            drafter.target_layer_ids,
        )

    @property
    def dflash_drafter(self) -> Any | None:
        return self._dflash_drafter

    async def stop(self) -> None:
        """Stop the engine and cleanup resources."""
        cancelled = False
        if self._engine:
            await self._engine.stop()
            if hasattr(self._engine, "engine") and self._engine.engine is not None:
                try:
                    cancelled = await _close_engine_core(self._engine.engine)
                except Exception as e:
                    logger.warning(f"Error closing engine: {e}")

        # ANE procedure banks retain native mapped weights and IOSurfaces on
        # the model modules. Release them after the engine has stopped, but
        # before dropping the wrapper's model reference, so unload does not
        # depend on a later GC pass to reclaim the ANE allocation.
        if self._model is not None:
            try:
                ane_backend = getattr(self._model, "_omlx_ane_backend", None)
                if ane_backend == "mistral5":
                    from ..patches.mistral_large5.ane_prefill import (
                        disable_mistral5_ane_prefill,
                    )

                    disable_mistral5_ane_prefill(self._model)
                elif ane_backend == "qwen4":
                    from ..patches.qwen4_ane_prefill import (
                        disable_qwen4_ane_prefill,
                    )

                    disable_qwen4_ane_prefill(self._model)
                elif ane_backend == "glimmer":
                    from ..patches.muse_glimmer_ane_prefill import (
                        disable_muse_glimmer_ane_prefill,
                    )

                    disable_muse_glimmer_ane_prefill(self._model)
                else:
                    from ..patches.qwen35_ane_prefill import (
                        release_qwen35_ane_prefill,
                    )

                    released, programs = release_qwen35_ane_prefill(self._model)
                    if released:
                        logger.info(
                            "Released %d ANE prefill module state(s) (%d program(s)) "
                            "on engine stop",
                            released,
                            programs,
                        )
            except Exception:
                # ANE is optional; a release failure must not prevent the
                # normal wrapper teardown from clearing all other references.
                logger.warning(
                    "ANE prefill state release failed during stop", exc_info=True
                )
        if self._dflash_drafter is not None and self._model is not None:
            detach_drafter(self._dflash_host())
        _clear_teardown_references(
            self,
            none_attrs=(
                "_engine",
                "_model",
                "_tokenizer",
                "_prefix_tokens",
                "_grammar_compiler",
                "_dflash_drafter",
                "specprefill_draft_path",
                "specprefill_failed_draft",
            ),
            false_attrs=("_grammar_compiler_init_attempted",),
        )
        self._loaded = False
        logger.info("BatchedEngine stopped")
        if cancelled:
            raise asyncio.CancelledError

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
    ) -> str:
        """Apply chat template to messages.

        Args:
            messages: List of chat messages
            tools: Optional tool definitions
            chat_template_kwargs: Optional kwargs passed to tokenizer.apply_chat_template
                (e.g. enable_thinking, reasoning_effort). Overrides global _enable_thinking.
            is_partial: Explicit partial-mode signal from the API server.
                ``True``/``False`` — server has already decided; the ``partial``
                key is cleaned from message dicts but no detection is performed.
                ``None`` (default) — auto-detect from messages for backward
                compatibility with direct engine callers.
            add_generation_prompt: Overrides the partial-derived default, used
                to render the same messages without the generation prompt.
        """
        if hasattr(self._tokenizer, "apply_chat_template"):
            if is_partial is None:
                is_partial = detect_and_strip_partial(messages)
            else:
                # Server already resolved partial; just clean residual keys
                # so the chat template never sees the non-standard field.
                for msg in messages:
                    msg.pop("partial", None)
            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": (
                    not is_partial
                    if add_generation_prompt is None
                    else add_generation_prompt
                ),
            }
            if is_partial:
                template_kwargs["continue_final_message"] = True
            if tools:
                template_kwargs["tools"] = tools
            # Global fallback
            if self._enable_thinking is not None:
                template_kwargs["enable_thinking"] = self._enable_thinking
            # Per-model/request kwargs override global
            if chat_template_kwargs:
                template_kwargs.update(chat_template_kwargs)

            if self.model_type == "k2_horizon":
                from ..patches.k2_horizon import validate_chat_template_kwargs
                from ..patches.k2_horizon.tool_grammar import validate_tool_prefix

                validate_chat_template_kwargs(template_kwargs)
                if tools and self.grammar_compiler is not None:
                    validate_tool_prefix(messages, tools, is_partial)
            try:
                return apply_chat_template_with_reasoning_effort_fallback(
                    self._tokenizer,
                    messages,
                    template_kwargs,
                    is_harmony=self.model_type == "gpt_oss",
                )
            except TypeError:
                # Tokenizer doesn't support some kwargs, remove them and retry
                if chat_template_kwargs:
                    for key in chat_template_kwargs:
                        template_kwargs.pop(key, None)
                template_kwargs.pop("tools", None)
                template_kwargs.pop("enable_thinking", None)
                return self._tokenizer.apply_chat_template(messages, **template_kwargs)
            except Exception as e:
                # Template rendering failed (e.g. Jinja2 TemplateError from
                # unsupported roles, invalid message format, etc.)
                logger.error(f"Chat template rendering failed: {e}")
                raise
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            return prompt + "\nassistant:"

    def count_chat_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
    ) -> int:
        """
        Count prompt tokens for chat messages after applying chat template.

        Args:
            messages: List of chat messages
            tools: Optional tool definitions
            chat_template_kwargs: Optional kwargs for chat template
            is_partial: Explicit partial-mode signal (see _apply_chat_template).

        Returns:
            Number of prompt tokens
        """
        _, token_ids = self.prepare_chat_prompt(
            messages, tools, chat_template_kwargs, is_partial
        )
        return len(token_ids)

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        if not self._loaded:
            await self.start()
        _, token_ids = self.prepare_chat_prompt(
            messages,
            tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
            add_special_tokens=add_special_tokens,
        )
        return token_ids

    def prepare_chat_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> tuple[str, list[int]]:
        """Render and tokenize a chat prompt for reuse within one request."""
        messages = self._preprocess_messages(messages)
        template_tools = convert_tools_for_template(tools) if tools else None
        prompt = self._apply_chat_template(
            messages,
            template_tools,
            chat_template_kwargs=chat_template_kwargs,
            is_partial=is_partial,
            add_generation_prompt=add_generation_prompt,
        )
        if add_special_tokens is None:
            return prompt, encode_prompt(
                self._tokenizer, getattr(self, "_prefix_tokens", None), prompt
            )
        return prompt, list(
            self._tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        )

    @staticmethod
    def _pop_specprefill_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Pop per-request prompt overrides out of ``kwargs``.

        The engine's ``add_request`` accepts these as dedicated arguments, so
        they must be forwarded explicitly rather than left in ``**kwargs``.
        Shared by ``generate`` and ``stream_generate`` so both request paths
        honour SpecPrefill overrides and the generation prompt marker alike.
        """
        specprefill_kwargs: dict[str, Any] = {}
        for key in (
            "specprefill",
            "specprefill_keep_pct",
            "specprefill_threshold",
            "specprefill_system_end",
            "generation_prompt_text",
            "generation_prompt_persists",
            "system_prefix_ids",
        ):
            if kwargs.get(key) is not None:
                specprefill_kwargs[key] = kwargs.pop(key)
        return specprefill_kwargs

    def _inject_specprefill_system_end(
        self,
        messages: list[dict[str, Any]],
        prompt: str,
        template_tools: Any,
        ct_kwargs: dict[str, Any] | None,
        kwargs: dict[str, Any],
        full_prompt_token_count: int | None = None,
    ) -> None:
        """Compute the system-prompt token boundary and add it to ``kwargs``.

        SpecPrefill protects the system-prompt region from token dropping. The
        boundary is derived by subtracting the non-system prompt token count
        from the full prompt token count (system-only messages usually can't be
        templated on their own). Shared by ``chat`` and ``stream_chat`` so the
        non-streaming path protects the system prompt identically. No-op unless
        SpecPrefill applies to the request and the request has a system prompt.
        """
        enabled = kwargs.get("specprefill")
        if enabled is None:
            enabled = getattr(self._model_settings, "specprefill_enabled", False)
        if not enabled:
            return
        non_system = [
            m for m in messages if m.get("role") not in ("system", "developer")
        ]
        if len(non_system) < len(messages) and non_system:
            try:
                non_system_prompt = self._apply_chat_template(
                    non_system, template_tools, chat_template_kwargs=ct_kwargs
                )
                full_tokens = (
                    full_prompt_token_count
                    if full_prompt_token_count is not None
                    else len(self._tokenizer.encode(prompt))
                )
                non_system_tokens = len(self._tokenizer.encode(non_system_prompt))
                system_end = full_tokens - non_system_tokens
                if system_end > 0:
                    kwargs["specprefill_system_end"] = system_end
            except Exception as e:
                logger.debug(f"SpecPrefill: system_end calc failed: {e}")

    def _prepare_k2_tool_grammar(self, tools, kwargs):
        if self.model_type == "k2_horizon" and tools:
            from ..patches.k2_horizon.tool_grammar import compile_tool_grammar

            kwargs["compiled_grammar"] = compile_tool_grammar(
                self.grammar_compiler,
                convert_tools_for_template(tools),
                kwargs.get("compiled_grammar"),
            )

    async def generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Generate a complete response (non-streaming).

        Args:
            prompt: Input text or token IDs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            min_p: Min-p sampling (0.0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            presence_penalty: Presence penalty (0.0 = disabled)
            stop: Stop sequences
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with complete text
        """
        if not self._loaded:
            await self.start()

        from ..request import SamplingParams

        self._prepare_k2_tool_grammar(kwargs.get("tools"), kwargs)
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=kwargs.get("xtc_probability", 0.0),
            xtc_threshold=kwargs.get("xtc_threshold", 0.1),
            repetition_penalty=repetition_penalty,
            repetition_context_size=kwargs.get("repetition_context_size"),
            no_repeat_ngram_size=kwargs.get("no_repeat_ngram_size", 0),
            ngram_window=kwargs.get("ngram_window", 0),
            presence_penalty=presence_penalty,
            frequency_penalty=kwargs.get("frequency_penalty", 0.0),
            stop=stop or [],
            ignore_eos=bool(kwargs.get("ignore_eos", False)),
            thinking_budget=kwargs.get("thinking_budget", None),
            compiled_grammar=kwargs.get("compiled_grammar", None),
            seed=kwargs.get("seed", None),
            stop_skips_reasoning=kwargs.get("stop_skips_reasoning", False),
            logits_observer=kwargs.get("logits_observer"),
            logprobs=bool(kwargs.get("logprobs", False)),
            top_logprobs=kwargs.get("top_logprobs"),
            logit_bias=kwargs.get("logit_bias"),
        )

        # SpecPrefill: forward per-request overrides to the engine, mirroring
        # stream_generate so the non-streaming path is not silently ignored.
        specprefill_kwargs = self._pop_specprefill_kwargs(kwargs)
        tools = kwargs.pop("tools", None)

        output = await self._engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=kwargs.pop("_request_id", None),
            tools=tools,
            adapter=kwargs.get("adapter", self._lora_default),
            skip_cache_store=bool(kwargs.get("skip_cache_store", False)),
            bypass_prefix_cache=bool(kwargs.get("bypass_prefix_cache", False)),
            preserve_reasoning=bool(kwargs.get("preserve_reasoning", False)),
            **specprefill_kwargs,
        )

        text = clean_special_tokens(output.output_text, self._tokenizer)

        return GenerationOutput(
            text=text,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
            finish_reason=output.finish_reason,
            tool_calls=output.tool_calls,
            logprobs=output.logprobs,
            cached_tokens=output.cached_tokens,
            first_token_at=output.first_token_at,
        )

    async def stream_generate(
        self,
        prompt: str | list[int],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        stop: list[str] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream generation token by token.

        Args:
            prompt: Input text or token IDs
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            min_p: Min-p sampling (0.0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            presence_penalty: Presence penalty (0.0 = disabled)
            stop: Stop sequences
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        from ..request import SamplingParams

        self._prepare_k2_tool_grammar(kwargs.get("tools"), kwargs)
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=kwargs.get("xtc_probability", 0.0),
            xtc_threshold=kwargs.get("xtc_threshold", 0.1),
            repetition_penalty=repetition_penalty,
            repetition_context_size=kwargs.get("repetition_context_size"),
            no_repeat_ngram_size=kwargs.get("no_repeat_ngram_size", 0),
            ngram_window=kwargs.get("ngram_window", 0),
            presence_penalty=presence_penalty,
            frequency_penalty=kwargs.get("frequency_penalty", 0.0),
            stop=stop or [],
            ignore_eos=bool(kwargs.get("ignore_eos", False)),
            thinking_budget=kwargs.get("thinking_budget", None),
            compiled_grammar=kwargs.get("compiled_grammar", None),
            seed=kwargs.get("seed", None),
            stop_skips_reasoning=kwargs.get("stop_skips_reasoning", False),
            logits_observer=kwargs.get("logits_observer"),
            logprobs=bool(kwargs.get("logprobs", False)),
            top_logprobs=kwargs.get("top_logprobs"),
            logit_bias=kwargs.get("logit_bias"),
        )

        # SpecPrefill: pass per-request overrides to engine
        specprefill_kwargs = self._pop_specprefill_kwargs(kwargs)
        tools = kwargs.pop("tools", None)

        engine = self._engine
        request_id = await engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=kwargs.pop("_request_id", None),
            tools=tools,
            adapter=kwargs.get("adapter", self._lora_default),
            skip_cache_store=bool(kwargs.get("skip_cache_store", False)),
            bypass_prefix_cache=bool(kwargs.get("bypass_prefix_cache", False)),
            preserve_reasoning=bool(kwargs.get("preserve_reasoning", False)),
            benchmark_trace=bool(kwargs.get("benchmark_trace", False)),
            benchmark_ane_sequence_length=int(
                kwargs.get("benchmark_ane_sequence_length", 0) or 0
            ),
            **specprefill_kwargs,
        )

        finished_normally = False
        try:
            async for output in engine.stream_outputs(request_id):
                text = clean_special_tokens(output.output_text, self._tokenizer)

                # Set finished_normally BEFORE yield, because the consumer
                # may stop iterating after receiving the final output,
                # which triggers GeneratorExit at the yield point -
                # code after yield would never execute.
                if output.finished:
                    finished_normally = True

                yield GenerationOutput(
                    text=text,
                    new_text=output.new_text,
                    prompt_tokens=output.prompt_tokens,
                    completion_tokens=output.completion_tokens,
                    finished=output.finished,
                    finish_reason=output.finish_reason,
                    tool_calls=output.tool_calls,
                    logprobs=output.logprobs,
                    cached_tokens=output.cached_tokens,
                    generated_at=getattr(output, "generated_at", None),
                    generated_until=getattr(output, "generated_until", None),
                    first_token_at=getattr(output, "first_token_at", None),
                    benchmark_prefill_chunks=(
                        list(chunks)
                        if (chunks := getattr(output, "benchmark_prefill_chunks", []))
                        else []
                    ),
                    benchmark_requested_steps=(
                        list(steps)
                        if (steps := getattr(output, "benchmark_requested_steps", []))
                        else []
                    ),
                    benchmark_boundary_enabled=bool(
                        getattr(output, "benchmark_boundary_enabled", False)
                    ),
                    benchmark_cache_block_size=int(
                        getattr(output, "benchmark_cache_block_size", 0) or 0
                    ),
                )
        except GeneratorExit:
            # Client disconnected
            logger.info(
                f"[stream_generate] GeneratorExit caught for request {request_id}"
            )
        finally:
            # Abort the request if client disconnected before completion
            if not finished_normally:
                logger.info(
                    f"[stream_generate] Aborting request {request_id} (finished_normally={finished_normally})"
                )
                await engine.abort_request(request_id)
            else:
                logger.debug(
                    f"[stream_generate] Request {request_id} finished normally"
                )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> GenerationOutput:
        """
        Chat completion (non-streaming).

        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            min_p: Min-p sampling (0.0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            presence_penalty: Presence penalty (0.0 = disabled)
            tools: Optional tool definitions
            **kwargs: Additional model-specific parameters

        Returns:
            GenerationOutput with assistant response
        """
        if not self._loaded:
            await self.start()

        # Preprocess messages for Harmony (gpt-oss) models
        messages = self._preprocess_messages(messages)

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None

        # Apply chat template
        ct_kwargs = kwargs.pop("chat_template_kwargs", None)
        partial = kwargs.pop("is_partial", None)
        prepared = kwargs.pop("_prepared_prompt", None)
        prompt = (
            prepared[0]
            if prepared is not None
            else self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=ct_kwargs,
                is_partial=partial,
            )
        )

        # SpecPrefill: protect the system-prompt region, mirroring stream_chat.
        self._inject_specprefill_system_end(
            messages,
            prompt,
            template_tools,
            ct_kwargs,
            kwargs,
            full_prompt_token_count=len(prepared[1]) if prepared is not None else None,
        )
        generation_prompt, persists = self._generation_prompt_text(ct_kwargs, partial)
        if generation_prompt:
            kwargs["generation_prompt_text"] = generation_prompt
            kwargs["generation_prompt_persists"] = persists
        system_prefix = self._system_prefix_ids(messages, template_tools, ct_kwargs)
        if system_prefix:
            kwargs["system_prefix_ids"] = system_prefix

        return await self.generate(
            prompt=prepared[1] if prepared is not None else prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            **kwargs,
        )

    async def preflight_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> None:
        """Early prefill memory check for chat completions.

        Uses prepared tokens or tokenizes the prompt, then asks the scheduler
        whether the request would exceed the configured memory ceiling. Raises
        ``PrefillMemoryExceededError`` (with the caller's ``request_id``
        attached) if it would. Designed to be called from the FastAPI
        route handler BEFORE the response is wrapped in a
        ``StreamingResponse``, so the exception can be mapped to HTTP
        400 by ``prefill_memory_exceeded_handler``.
        """
        if not self._loaded:
            await self.start()
        self._prepare_k2_tool_grammar(tools, kwargs)
        prepared = kwargs.get("_prepared_prompt")
        if prepared is not None:
            num_tokens = len(prepared[1])
        else:
            messages = self._preprocess_messages(messages)
            template_tools = convert_tools_for_template(tools) if tools else None
            prompt = self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=kwargs.get("chat_template_kwargs"),
                is_partial=kwargs.get("is_partial"),
            )
            # Standalone preflight keeps tokenizer failures for the real chat
            # path to surface through its existing error handler.
            try:
                num_tokens = len(self._tokenizer.encode(prompt))
            except Exception as e:
                logger.warning(
                    "BatchedEngine.preflight_chat: tokenizer.encode raised %s; "
                    "skipping prefill memory check, real chat path will surface "
                    "the error",
                    type(e).__name__,
                )
                return
        scheduler = getattr(getattr(self._engine, "engine", None), "scheduler", None)
        if scheduler is None:
            _warn_scheduler_unreachable_once(self, "preflight_chat")
            return
        await self._preflight_or_raise_with_eviction(
            scheduler, num_prompt_tokens=num_tokens, request_id=request_id
        )

    async def preflight_completion(
        self,
        prompt: str,
        request_id: str | None = None,
        **kwargs,
    ) -> None:
        """Early prefill memory check for plain /v1/completions calls.

        See ``preflight_chat`` for the rationale.
        """
        if not self._loaded:
            await self.start()
        try:
            num_tokens = len(self._tokenizer.encode(prompt))
        except Exception as e:
            logger.warning(
                "BatchedEngine.preflight_completion: tokenizer.encode raised "
                "%s; skipping prefill memory check, real completion path "
                "will surface the error",
                type(e).__name__,
            )
            return
        scheduler = getattr(getattr(self._engine, "engine", None), "scheduler", None)
        if scheduler is None:
            _warn_scheduler_unreachable_once(self, "preflight_completion")
            return
        await self._preflight_or_raise_with_eviction(
            scheduler, num_prompt_tokens=num_tokens, request_id=request_id
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        tools: list[dict] | None = None,
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        """
        Stream chat completion token by token.

        Args:
            messages: List of chat messages
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling (0 = disabled)
            min_p: Min-p sampling (0.0 = disabled)
            repetition_penalty: Repetition penalty (1.0 = disabled)
            presence_penalty: Presence penalty (0.0 = disabled)
            tools: Optional tool definitions
            **kwargs: Additional model-specific parameters

        Yields:
            GenerationOutput with incremental text
        """
        if not self._loaded:
            await self.start()

        # Preprocess messages for Harmony (gpt-oss) models
        messages = self._preprocess_messages(messages)

        # Convert tools for template
        template_tools = convert_tools_for_template(tools) if tools else None

        # Apply chat template
        ct_kwargs = kwargs.pop("chat_template_kwargs", None)
        partial = kwargs.pop("is_partial", None)
        prepared = kwargs.pop("_prepared_prompt", None)
        prompt = (
            prepared[0]
            if prepared is not None
            else self._apply_chat_template(
                messages,
                template_tools,
                chat_template_kwargs=ct_kwargs,
                is_partial=partial,
            )
        )

        # SpecPrefill: protect the system-prompt region from token dropping.
        self._inject_specprefill_system_end(
            messages,
            prompt,
            template_tools,
            ct_kwargs,
            kwargs,
            full_prompt_token_count=len(prepared[1]) if prepared is not None else None,
        )
        generation_prompt, persists = self._generation_prompt_text(ct_kwargs, partial)
        if generation_prompt:
            kwargs["generation_prompt_text"] = generation_prompt
            kwargs["generation_prompt_persists"] = persists
        system_prefix = self._system_prefix_ids(messages, template_tools, ct_kwargs)
        if system_prefix:
            kwargs["system_prefix_ids"] = system_prefix

        async for output in self.stream_generate(
            prompt=prepared[1] if prepared is not None else prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            **kwargs,
        ):
            yield output

    def active_request_count(self) -> int:
        """Number of requests holding a live output collector."""
        engine_core = getattr(self, "_engine", None)
        if engine_core is not None:
            inner = getattr(engine_core, "engine", None)
            if inner is not None:
                return len(getattr(inner, "_output_collectors", {}))
        return 0

    def has_active_requests(self) -> bool:
        """Check if the engine has active in-flight requests."""
        return self.active_request_count() > 0

    def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        stats = {
            "engine_type": "batched",
            "model_name": self._model_name,
            "loaded": self._loaded,
            "stream_interval": self._stream_interval,
        }
        if self._engine:
            stats.update(self._engine.get_stats())
        return stats

    def get_cache_stats(self) -> dict[str, Any] | None:
        """Get cache statistics."""
        if self._engine:
            return self._engine.get_cache_stats()
        return None

    async def abort_request(
        self,
        request_id: str,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        """Abort one live request; False when it is unknown or already finished."""
        core = self._engine.engine if self._engine else None
        if (
            core is None
            or request_id not in core._output_collectors
            or request_id in core._finished_at
        ):
            return False
        return await core.abort_request(
            request_id, reason=reason, error_code=error_code
        )

    async def abort_all_requests(
        self,
        *,
        reason: str | None = None,
        error_code: str | None = None,
    ) -> int:
        """Abort all active requests without stopping the engine."""
        if self._engine and self._engine.engine:
            return await self._engine.engine.abort_all_requests(
                reason=reason,
                error_code=error_code,
            )
        return 0
