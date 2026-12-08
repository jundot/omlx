# SPDX-License-Identifier: Apache-2.0
"""Register the vendored Qwen4-Exp implementation with mlx-vlm."""

from __future__ import annotations

import importlib
import logging
import sys
import threading
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..._torch_stub import install as install_torch_stub
from ...model_settings import QWEN4_EXP_MODEL_TYPES, is_qwen4_exp_model_type

logger = logging.getLogger(__name__)

_VENDOR_MLX_VLM = (Path(__file__).resolve().parent / "vendor" / "mlx_vlm").resolve()
_LOCK = threading.Lock()
_APPLIED = False


def _append_package_path(package: Any, path: Path) -> None:
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    path_string = str(path)
    if path_string not in package_path:
        package_path.insert(0, path_string)


def apply_mlx_vlm_qwen4_exp_compat_patch() -> bool:
    """Expose ``mlx_vlm.models.qwen4_exp`` from oMLX's vendor tree.

    Returns False when already applied or when mlx-vlm itself is not
    installed (a non-VLM environment has nothing to patch); every other
    failure propagates, so a qwen4_exp load can never continue on a
    half-applied patch.
    """
    global _APPLIED
    with _LOCK:
        if _APPLIED:
            return False

        # The vendor must be installed before anything imports the installed
        # qwen4_exp: a module sys.modules already holds cannot be replaced
        # without leaving two copies in the process, so refuse loudly and name
        # the fix. ``maybe_apply_pre_load_patches`` installs this patch before
        # the family module can be imported (capability detection, the served
        # load, the worker's pre-load all go through it).
        shadowed = sorted(
            (
                (name, module)
                for name, module in list(sys.modules.items())
                if name == "mlx_vlm.models.qwen4_exp"
                or name.startswith("mlx_vlm.models.qwen4_exp.")
            ),
            key=lambda item: item[0],
        )
        foreign = [
            (name, module)
            for name, module in shadowed
            if not getattr(module, "__file__", None)
            or _VENDOR_MLX_VLM not in Path(module.__file__).resolve().parents
        ]
        if foreign:
            name, module = foreign[0]
            raise RuntimeError(
                f"{name} was imported from {getattr(module, '__file__', '?')!r} "
                "before oMLX's qwen4_exp compat patch: install the patch before "
                "anything imports the model module (maybe_apply_pre_load_patches "
                "does)"
            )

        # transformers: import-checks remote tokenizer code; xgrammar imports torch.
        install_torch_stub()
        try:
            import mlx_vlm
        except ModuleNotFoundError as exc:
            if exc.name != "mlx_vlm":
                raise
            logger.debug("mlx-vlm is not installed; the qwen4_exp patch is skipped")
            return False
        import mlx_vlm.models

        # From here every failure propagates: the vendor import already
        # registers the family module, so a load that went on would run a
        # half-patched model. The engine turns the error into PreLoadPatchError.
        _append_package_path(mlx_vlm, _VENDOR_MLX_VLM)
        _append_package_path(mlx_vlm.models, _VENDOR_MLX_VLM / "models")
        importlib.import_module("mlx_vlm.models.qwen4_exp")
        for model_type in QWEN4_EXP_MODEL_TYPES:
            mlx_vlm.utils.MODEL_REMAPPING.setdefault(model_type, "qwen4_exp")
        from mlx_vlm.models.qwen3_5 import language as qwen35_language

        from ..mlx_vlm_mtp import (
            qwen35_verify_attention,
            qwen35_verify_linear,
        )

        # Reuse the shared primitives without replacing Qwen4's HC trunk.
        qwen35_verify_linear.apply()
        qwen35_verify_attention.apply(qwen35_language)
        _patch_prompt_utils()
        _patch_prompt_loop()
        _patch_model_file_bypass()

        _APPLIED = True
        logger.info("Qwen4-Exp mlx-vlm compatibility patch applied")
        return True


def _patch_model_file_bypass() -> None:
    """Route qwen4_exp checkpoints to the exposed built-in module.

    mlx-vlm >=0.7.1 gives ``config.model_file`` top priority: it imports the
    bundled architecture file as ``custom_model`` and ``load_model`` then
    requires ``custom_model.ModelConfig``. Published qwen4_exp checkpoints ship
    ``model_file=qwen4_exp.py`` exporting only ``ModelArgs``-style classes, so
    the load dies with ``module 'custom_model' has no attribute
    'ModelConfig'``. This patch's whole purpose is exposing
    ``mlx_vlm.models.qwen4_exp``, so for that model type drop ``model_file``
    and keep the registry resolution mlx-vlm 0.6.x used.
    """
    import mlx_vlm.utils as utils

    if getattr(utils.get_model_and_args, "_omlx_qwen4_exp_bypass", False):
        return

    original = utils.get_model_and_args

    def get_model_and_args(config, model_path=None):
        if str(config.get("model_type", "")).lower() == "qwen4_exp":
            config = {k: v for k, v in config.items() if k != "model_file"}
            return original(config, model_path=None)
        return original(config, model_path=model_path)

    get_model_and_args._omlx_qwen4_exp_bypass = True
    utils.get_model_and_args = get_model_and_args


def _patch_prompt_utils() -> None:
    """Teach the pinned formatter Qwen4's Qwen3.5-compatible media layout."""
    import mlx_vlm.prompt_utils as prompt_utils

    current = prompt_utils.get_message_json
    if getattr(current, "_omlx_qwen4_exp", False):
        return

    def get_message_json(model_type, *args, **kwargs):
        if is_qwen4_exp_model_type(model_type):
            model_type = "qwen3_5_moe"
        return current(model_type, *args, **kwargs)

    get_message_json._omlx_qwen4_exp = True
    prompt_utils.get_message_json = get_message_json



def _ple_prefetch_hook(model):
    hook = getattr(model, "prefetch_ple", None)
    if hook is None:
        hook = getattr(getattr(model, "language_model", None), "prefetch_ple", None)
    return hook


def _prompt_with_ple_lookahead(self, tokens):
    """mlx_lm's PromptProcessingBatch.prompt, telling the model the next chunk before each one."""
    from mlx_lm.generate import _right_pad_prompts

    if len(self.uids) != len(tokens):
        raise ValueError("The batch length doesn't match the number of inputs")
    if not tokens:
        return
    for sti, ti in zip(self.tokens, tokens):
        sti += ti
    lengths = [len(p) for p in tokens]
    max_length = max(lengths)
    padding = [max_length - l for l in lengths]
    max_padding = max(padding)
    if max_padding > 0:
        tokens = _right_pad_prompts(tokens, max_length=max_length)
        for c in self.prompt_cache:
            c.prepare(lengths=lengths, right_padding=padding)
    else:
        tokens = mx.array(tokens)
    hook = _ple_prefetch_hook(self.model)
    while tokens.shape[1] > 0:
        n_to_process = min(self.prefill_step_size, tokens.shape[1])
        if hook is not None and tokens.shape[1] > n_to_process:
            hook(tokens[:, n_to_process : 2 * n_to_process], tokens[:, :n_to_process])
        self.model(tokens[:, :n_to_process], cache=self.prompt_cache)
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()
        tokens = tokens[:, n_to_process:]
    if max_padding > 0:
        for c in self.prompt_cache:
            c.finalize()
        mx.eval([c.state for c in self.prompt_cache])
        mx.clear_cache()


def _patch_prompt_loop() -> None:
    """Install the lookahead loop as the base of the scheduler's prompt wrapper, or as prompt() itself."""
    from mlx_lm.generate import PromptProcessingBatch

    _prompt_with_ple_lookahead._omlx_ple_lookahead = True
    if hasattr(PromptProcessingBatch, "_omlx_base_prompt"):
        PromptProcessingBatch._omlx_base_prompt = _prompt_with_ple_lookahead
    elif not getattr(PromptProcessingBatch.prompt, "_omlx_ple_lookahead", False):
        PromptProcessingBatch.prompt = _prompt_with_ple_lookahead


def is_applied() -> bool:
    return _APPLIED


def configure_qwen4_exp_runtime(
    model_path: str | Path,
    mode: str | None = None,
    *,
    mtp_enabled: bool = False,
) -> str:
    """Select PLE storage and optional Lightning MTP before construction."""
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import (
        configure_mtp_runtime,
        configure_ple_runtime,
    )

    resolved = configure_ple_runtime(model_path, mode=mode)
    mtp_runtime = configure_mtp_runtime(model_path, enabled=mtp_enabled)
    logger.info("Qwen4-Exp PLE mode for %s: %s", model_path, resolved)
    if mtp_enabled and not mtp_runtime.enabled:
        logger.warning(
            "Qwen4-Exp Lightning MTP was requested for %s, but no embedded "
            "MTP tensors were found",
            model_path,
        )
    elif mtp_runtime.enabled:
        logger.info(
            "Qwen4-Exp Lightning MTP enabled for %s (checkpoint layout: %s)",
            model_path,
            mtp_runtime.checkpoint_prefix,
        )
    return resolved
