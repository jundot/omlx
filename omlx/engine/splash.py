# SPDX-License-Identifier: Apache-2.0
"""Splash engine: serve a model through a Splash server process.

Splash (https://github.com/incoai/splash) runs Qwen3.8-27B,
Qwen3.6-35B-A3B, Qwen3.5-122B-A10B (Ornith-1.5-122B), Qwen3.8-Flash-Next,
Flint, Inkling-2-Mini, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B and
NemoChonk-Nano-95B-A7B on its own Metal engine with DFlash2 speculative
decoding.
It is a separate program, so this engine does not load weights in-process.
``start()`` stages the oMLX model folder as an entry of a private Hugging Face
cache, launches ``splash serve --offline`` for it on a loopback port and
forwards requests to its OpenAI-compatible API. Reasoning comes back inside
``<think>`` tags for oMLX's reasoning parser, and tool calls come back
structured.

Two builds are supported: the official ``splash`` (M3 or later) and the
community ``splash-m1`` port for M1/M2 GPUs.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import functools
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

from ..api.utils import _consolidate_system_messages, has_nonleading_system_message
from ..exceptions import InvalidRequestError, RequestAbortedError
from ..gguf import SPLIT_VARIANT, tensor_bytes
from ..model_discovery import _vision_weight_bytes
from ..oqh.format import CONFIG_KEY as _OQH_CONFIG_KEY
from ..oqh.format import TRELLIS_VERSION, is_oqh_config
from ..patches.mlx_vlm_qwen4_exp_compat.residency import qwen4_exp_residency_estimate
from ..prefill_progress import get_prefill_tracker
from ..request import DecodeMarks, add_decode_mark, live_decode_rate
from ..utils.hardware import get_chip_name, parse_chip_info
from ..utils.proc_memory import get_phys_footprint, list_process_group_pids
from .base import BaseEngine, GenerationOutput

logger = logging.getLogger(__name__)


def scan_ssd_cache(
    root: Path, *, clear: bool = False, exclude: Iterable[Path] = ()
) -> tuple[int, int]:
    """Count or remove Splash's cache data, keeping its lock files in place."""
    excluded = {path.resolve() for path in exclude}
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return 0, 0
    count = size = 0
    try:
        for folder, directories, _, directory_fd in os.fwalk(".", dir_fd=root_fd):
            parts = Path(folder).parts
            if not parts:
                directories[:] = [
                    name
                    for name in directories
                    if (root / name).resolve() not in excluded
                ]
                continue
            if len(parts) == 1:
                directories[:] = [
                    name
                    for name in directories
                    if re.fullmatch(r"[0-9a-f]{1,64}", name)
                ]
                continue
            directories.clear()
            lock_fd = None
            try:
                if clear:
                    lock_fd = os.open(
                        "lock",
                        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=directory_fd,
                    )
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise RuntimeError(
                            "Splash SSD cache is in use by another process; stop it and retry"
                        ) from exc
                for name in ("kv.slots", "kv.records", "state.slots", "state.records"):
                    try:
                        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode):
                            continue
                        if clear:
                            os.unlink(name, dir_fd=directory_fd)
                        count += 1
                        size += info.st_blocks * 512
                    except FileNotFoundError:
                        continue
            finally:
                if lock_fd is not None:
                    os.close(lock_fd)
    finally:
        os.close(root_fd)
    return count, size


# External engines a model can be served by, as model settings name them.
EXTERNAL_ENGINES = {"splash": "Splash"}

# Homebrew prefixes: the menu bar app starts with a minimal PATH.
_BREW_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
# Where install-m1.sh puts splash-m1 when Homebrew is absent.
_USER_BIN_DIR = Path.home() / ".local" / "bin"

STARTUP_TIMEOUT_SECONDS = 600  # the first start hashes the model files once
STARTUP_POLL_SECONDS = 0.5
STOP_TIMEOUT_SECONDS = 60
STOP_POLL_SECONDS = 0.2
WATCHDOG_POLL_SECONDS = 2
REQUEST_TIMEOUT_SECONDS = 3600
STATUS_POLL_SECONDS = 5
VERSION_TIMEOUT_SECONDS = 30
# A launcher that failed to report its version is asked again after this.
VERSION_RETRY_SECONDS = 60
LOG_TAIL_LINES = 5

# 1.3.0 is the first release that loads MLX checkpoints from a local
# snapshot offline with a local DFlash2 draft; 1.3.1 added mixed-bit ones.
MIN_SPLASH_VERSION = (1, 3, 0)
MIXED_QUANTIZATION_VERSION = (1, 3, 1)
# Splash reads a per-request thinking_token_budget from 1.3.2 on.
THINKING_BUDGET_VERSION = (1, 3, 2)
# Splash loads Model Optimizer and compressed-tensors NVFP4/FP8 from 1.3.2 on.
NVIDIA_QUANTIZATION_VERSION = (1, 3, 2)
FLASH_NEXT_VERSION = (1, 4, 0)
SPLIT_GGUF_VERSION = (1, 4, 0)
# Splash 1.4.1 serves MoE GGUFs pruned to a multiple of 8 routed experts.
PRUNED_EXPERTS_VERSION = (1, 4, 1)
# Splash 1.6.1 adds --activations; older launchers reject the flag. From that
# release on M5+ `auto` quantizes attention queries to int8, so oMLX pins bf16
# by default and only sends the flag where it is understood.
ACTIVATIONS_VERSION = (1, 6, 1)
PLE_STREAM_VERSION = (1, 6, 1)
PLE_ROW_CACHE_BYTES = 237 * 1024 * 1024
_PLE_TENSOR = "per_layer_token_embd.weight"
# Older launchers reject --max-concurrent-requests.
MAX_CONCURRENT_REQUESTS_VERSION = (1, 7, 1)
SPARSE_KV_MEMORY_VERSION = (1, 4, 0)
CACHED_STATES_VERSION = (1, 7, 0)
STRICT_THINKING_VERSION = (1, 7, 8)
NVFP4_KV_VERSION = (1, 8, 0)
LORA_VERSION = (1, 8, 1)
OQH_V2_VERSION = (1, 8, 2)
CONCURRENT_64_VERSION = (1, 9, 0)
_LEGACY_MAX_CONCURRENT_REQUESTS = 8
_PRUNED_EXPERTS_MULTIPLE = 8
_MODELOPT_ALGOS = frozenset({"NVFP4", "W4A16_NVFP4", "FP8"})
_COMPRESSED_TENSORS_FORMATS = frozenset({"nvfp4-pack-quantized", "float-quantized"})
SPLASH_NATIVE_CONTEXT = 262144
SPLASH_YARN_CONTEXT = 1010000
YARN_VERSION = (1, 4, 0)
_INKLING2_FAMILY = "Inkling-2-Mini"
_INKLING2_TEXT_TYPE = "inkling2_loop_text"
_INKLING2_CONTEXT = 1010000
_INKLING2_LAYER_VISITS = 48
_INKLING2_FULL_ATTENTION_VISITS = 8
_QWEN4_FAMILY = "Qwen4-35B-A3B"
_QWEN4_CONTEXT = 1048576
_MUSE_FAMILY = "Muse-Glimmer-1.5-30B"
_MUSE_CONTEXT = 1048576
_MUSE_TEXT_TYPE = "muse_glimmer_text"
_NEMOCHONK_FAMILY = "NemoChonk-Nano-95B-A7B"
_NEMOCHONK_CONTEXT = 1048576
_NEMOCHONK_DRAFT_TARGET_LAYERS = 72
SPLASH_INSTALL_HINT = (
    "Splash is not installed: brew install incoai/tap/splash (M3 or later), "
    "or splash-m1 for M1/M2 Macs (https://github.com/paperniuk/splash/releases)"
)

# Splash /status chat_template.later_system values (#4697).
_LATER_SYSTEM_SUPPORT = {"native": True, "patched": True, "unsupported": False}

# Splash's reasoning levels, and the oMLX spellings that map onto them.
_SPLASH_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_ALIASES = {"off": "none", "moderate": "medium", "maximum": "max"}

# The text_config fields that identify each architecture Splash serves.
SPLASH_FAMILIES: dict[str, dict[str, Any]] = {
    "Qwen3.8-27B": {
        "model_type": "qwen3_5_text",
        "max_position_embeddings": 262144,
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
    },
    "Qwen3.6-35B-A3B": {
        "model_type": "qwen3_5_moe_text",
        "max_position_embeddings": 262144,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
    },
    "Qwen3.8-Flash-Next": {
        "model_type": "qwen4_exp_text",
        "max_position_embeddings": 262144,
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "vocab_size": 248320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 512,
        "num_experts_per_tok": 10,
    },
    # Ornith-1.5-122B is a fine-tune of it.
    "Qwen3.5-122B-A10B": {
        "model_type": "qwen3_5_moe_text",
        "max_position_embeddings": 262144,
        "hidden_size": 3072,
        "num_hidden_layers": 48,
        "vocab_size": 248320,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
    },
    "Flint": {
        "model_type": "flint",
        "max_position_embeddings": 262144,
        "hidden_size": 2048,
        "num_hidden_layers": 49,
        "vocab_size": 150144,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 256,
        "num_experts_per_tok": 6,
    },
    _QWEN4_FAMILY: {
        "model_type": frozenset({"qwen4_moe_text", "qwen4_exp_text"}),
        "max_position_embeddings": _QWEN4_CONTEXT,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
    },
    _INKLING2_FAMILY: {
        "model_type": _INKLING2_TEXT_TYPE,
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "n_routed_experts": 128,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts_per_tok": 8,
    },
    _MUSE_FAMILY: {
        "model_type": _MUSE_TEXT_TYPE,
        "max_position_embeddings": _MUSE_CONTEXT,
        "hidden_size": 6656,
        "num_hidden_layers": 52,
        "vocab_size": 202048,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
    },
    _NEMOCHONK_FAMILY: {
        "model_type": frozenset({"nemochonk", "mistral_large5"}),
        "max_position_embeddings": _NEMOCHONK_CONTEXT,
        "hidden_size": 3072,
        "num_hidden_layers": 40,
        "vocab_size": 262144,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "num_experts": 512,
        "num_experts_per_tok": 10,
    },
}
# The first Splash release that serves each family, where later than 1.3.0.
_FAMILY_VERSIONS = {
    "Qwen3.8-Flash-Next": FLASH_NEXT_VERSION,
    "Qwen3.5-122B-A10B": (1, 4, 1),
    "Flint": (1, 4, 1),
    _INKLING2_FAMILY: (1, 7, 3),
    _QWEN4_FAMILY: (1, 7, 6),
    _MUSE_FAMILY: (1, 9, 0),
    _NEMOCHONK_FAMILY: (1, 9, 3),
}
_MLX_FAMILY_VERSIONS = {"Flint": (1, 7, 1)}
# Families Splash loads from GGUFs only, not from MLX checkpoints.
_GGUF_ONLY_FAMILIES = frozenset({"Qwen3.8-Flash-Next"})
_TEXT_ONLY_FAMILIES = frozenset({"Flint"})
# Families without YaRN; a longer --max-context stops their startup.
_NATIVE_CONTEXT_FAMILIES = frozenset(
    {"Flint", _INKLING2_FAMILY, _QWEN4_FAMILY, _MUSE_FAMILY, _NEMOCHONK_FAMILY}
)
_OWN_VISION_FAMILIES = frozenset({_INKLING2_FAMILY, _MUSE_FAMILY, _NEMOCHONK_FAMILY})
_PLE_STREAM_FAMILIES = frozenset({"Qwen3.8-Flash-Next", _QWEN4_FAMILY})
EXPERT_STREAM_FAMILIES = frozenset({_NEMOCHONK_FAMILY})
_OQH_V2_FAMILIES = frozenset({_QWEN4_FAMILY})
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
_SHARD_INDEX = "model.safetensors.index.json"
# Splash serves vision only with one of these from the target repository.
_PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
# The one image normalization Splash runs ([-1, 1]), which both families use.
_SPLASH_IMAGE_NORM = [0.5, 0.5, 0.5]
# The DFlash2 draft Splash pairs with each family (its install/families.py).
SPLASH_DRAFT_REPOS = {
    "Qwen3.8-27B": "incoai/Qwen3.8-27B-DFlash2",
    "Qwen3.6-35B-A3B": "incoai/Qwen3.6-35B-A3B-DFlash2",
    "Qwen3.8-Flash-Next": "incoai/Qwen3.8-Flash-Next-DFlash2",
    "Qwen3.5-122B-A10B": "incoai/Ornith-1.5-122B-DFlash2",
    "Flint": "incoai/Flint-DFlash2",
    _INKLING2_FAMILY: "incoai/Inkling-2-Mini-DFlash2",
    _QWEN4_FAMILY: "incoai/Qwen4-35B-A3B-DFlash2",
    _MUSE_FAMILY: "meta-models/Muse-Glimmer-1.5-30B-assistant",
    _NEMOCHONK_FAMILY: "tlwu/NemoChonk-Nano-95B-A7B-DFlash2",
}

# Splash quantizes the BF16 DFlash2 draft to 4 bits when it loads it.
_DRAFT_LOAD_RATIO = 1 / 3
# Scratch Splash plans beside the weights: prefill, decode and lane states.
_RUNTIME_RESERVE_BYTES = 3 * 1024**3
_KV_SLOTS_PAST_CONTEXT = 15
_LOOKUP_INDEX_BYTES_PER_TOKEN = 89
# Content parts Splash takes beside text: images (it also reads PDFs, which
# oMLX's request models do not carry).
_SPLASH_MEDIA_TYPES = frozenset({"image_url", "input_image", "image"})
_UNSUPPORTED_MEDIA_TYPES = frozenset({"video_url", "input_audio", "audio_url"})


# -- Splash binary -------------------------------------------------------------


@dataclass(frozen=True)
class SplashBinary:
    """An installed Splash launcher that oMLX can run."""

    path: Path
    version: str
    auto_detected: bool

    @property
    def version_tuple(self) -> tuple[int, int, int]:
        return _version_tuple(self.version) or (0, 0, 0)

    @property
    def label(self) -> str:
        if self.path.name == "splash-m1" or "-m1" in self.version:
            return "Splash M1"
        return "Splash"

    @property
    def loads_mixed_quantization(self) -> bool:
        return self.version_tuple >= MIXED_QUANTIZATION_VERSION

    @property
    def accepts_thinking_budget(self) -> bool:
        return self.version_tuple >= THINKING_BUDGET_VERSION

    @property
    def loads_nvidia_quantization(self) -> bool:
        return self.version_tuple >= NVIDIA_QUANTIZATION_VERSION

    @property
    def accepts_activations(self) -> bool:
        return self.version_tuple >= ACTIVATIONS_VERSION

    @property
    def accepts_max_concurrent_requests(self) -> bool:
        return self.version_tuple >= MAX_CONCURRENT_REQUESTS_VERSION

    @property
    def accepts_sparse_kv_memory(self) -> bool:
        return self.version_tuple >= SPARSE_KV_MEMORY_VERSION

    @property
    def accepts_cached_states(self) -> bool:
        return self.version_tuple >= CACHED_STATES_VERSION

    @property
    def accepts_strict_thinking(self) -> bool:
        return self.version_tuple >= STRICT_THINKING_VERSION

    @property
    def accepts_nvfp4_kv(self) -> bool:
        return self.version_tuple >= NVFP4_KV_VERSION

    @property
    def accepts_lora(self) -> bool:
        return self.version_tuple >= LORA_VERSION

    @property
    def loads_oqh_v2(self) -> bool:
        return self.version_tuple >= OQH_V2_VERSION

    @property
    def accepts_64_concurrent_requests(self) -> bool:
        return self.version_tuple >= CONCURRENT_64_VERSION


def _version_tuple(version: str) -> tuple[int, int, int] | None:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _executable(path: Path) -> bool:
    # is_file() suppresses ENOENT but not PermissionError from an unreadable
    # parent directory; an unreadable candidate means "not found" here.
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _find_launcher(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    for directory in (*_BREW_BIN_DIRS, str(_USER_BIN_DIR)):
        candidate = Path(directory) / name
        if _executable(candidate):
            return candidate
    return None


# (path, mtime) -> (version or None, time.monotonic() of the check)
_versions: dict[tuple[str, int], tuple[str | None, float]] = {}


def _read_version(path: str) -> str | None:
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_SECONDS,
            env=_splash_env(None),
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("Splash: %s --version failed: %s", path, e)
        return None
    match = re.search(r"\d+\.\d+\.\d+\S*", result.stdout + result.stderr)
    return match.group(0) if match else None


def _splash_version(path: Path) -> str | None:
    """The version ``<launcher> --version`` reports, read once per file.

    A failed read is retried after VERSION_RETRY_SECONDS: a first run may
    still be setting the launcher up.
    """
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    cached = _versions.get(key)
    now = time.monotonic()
    if cached is not None and (
        cached[0] is not None or now - cached[1] < VERSION_RETRY_SECONDS
    ):
        return cached[0]
    version = _read_version(str(path))
    _versions[key] = (version, now)
    return version


def inspect_splash_binary(
    path: Path, *, auto_detected: bool
) -> tuple[SplashBinary | None, str]:
    """Check that ``path`` is a Splash launcher oMLX supports.

    Returns:
        (binary, reason). ``binary`` is None and ``reason`` says why when
        ``path`` cannot be used.
    """
    if not _executable(path):
        return None, f"{path} is not an executable file"
    version = _splash_version(path)
    if version is None or _version_tuple(version) is None:
        return None, f"{path} did not report a Splash version"
    if _version_tuple(version) < MIN_SPLASH_VERSION:
        minimum = ".".join(str(part) for part in MIN_SPLASH_VERSION)
        return None, f"Splash {version} is too old; oMLX needs {minimum} or later"
    return SplashBinary(path, version, auto_detected), ""


@functools.lru_cache(maxsize=1)
def _is_m1_or_m2() -> bool:
    """Whether this Mac has an M1/M2 GPU, which only splash-m1 supports."""
    chip, _ = parse_chip_info(get_chip_name())
    return chip in ("M1", "M2")


def find_splash_binary(configured: str | None) -> tuple[SplashBinary | None, str]:
    """The Splash launcher to run: ``configured``, or the one found installed.

    Automatic detection prefers splash-m1 on M1/M2 Macs and the official
    build elsewhere, falling back to whichever is installed.
    """
    if configured:
        return inspect_splash_binary(Path(configured).expanduser(), auto_detected=False)
    names = ("splash-m1", "splash") if _is_m1_or_m2() else ("splash", "splash-m1")
    reason = SPLASH_INSTALL_HINT
    for name in names:
        path = _find_launcher(name)
        if path is None:
            continue
        binary, reason = inspect_splash_binary(path, auto_detected=True)
        if binary is not None:
            return binary, ""
    return None, reason


# -- model compatibility -------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _read_json_cached(path: str, _mtime_ns: int) -> dict | None:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_json(path: Path) -> dict | None:
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    return _read_json_cached(str(path), mtime)


def _read_config(model_path: Path) -> dict | None:
    return _read_json(model_path / "config.json")


def _text_config(config: dict) -> dict | None:
    """The text model's configuration: ``text_config``, or the top level of a
    flat Flint config.json."""
    text = config.get("text_config")
    if isinstance(text, dict):
        return text
    if config.get("model_type") == SPLASH_FAMILIES["Flint"]["model_type"]:
        return config
    return None


def splash_family(config: dict) -> str | None:
    """The Splash family whose architecture ``config`` states, or None.

    The routed expert count is not compared: a pruned GGUF keeps fewer
    experts than its family (_experts_problem).
    """
    text = _text_config(config)
    if text is None:
        return None
    for name, signature in SPLASH_FAMILIES.items():
        if all(
            (
                text.get(key) in value
                if isinstance(value, frozenset)
                else text.get(key) == value
            )
            for key, value in signature.items()
            if key != "num_experts"
        ):
            return name
    return None


def splash_has_vision(config: dict) -> bool:
    """Whether the checkpoint carries a vision tower Splash can load."""
    return isinstance(config.get("vision_config"), dict) and (
        splash_family(config) not in _TEXT_ONLY_FAMILIES
    )


def _version_text(version: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in version)


def _experts_problem(family: str, text: dict, gguf: bool, binary: SplashBinary) -> str:
    """Why Splash cannot serve a model of ``family`` with its routed expert
    count, or ""."""
    full = SPLASH_FAMILIES[family].get("num_experts")
    experts = text.get("num_experts")
    if experts is None:
        experts = text.get("n_routed_experts")
    if full is None or experts in (None, full):
        return ""
    if not gguf:
        return f"Splash serves {family} MLX checkpoints with all {full} routed experts"
    if (
        not isinstance(experts, int)
        or not 0 < experts < full
        or experts % _PRUNED_EXPERTS_MULTIPLE
    ):
        return (
            f"Splash serves {family} GGUFs with a multiple of "
            f"{_PRUNED_EXPERTS_MULTIPLE} routed experts up to {full}, not {experts}"
        )
    if binary.version_tuple < PRUNED_EXPERTS_VERSION:
        return (
            f"GGUFs pruned to fewer routed experts need Splash "
            f"{_version_text(PRUNED_EXPERTS_VERSION)} or later"
        )
    # Splash checks that its MoE kernels route this count when it loads.
    return ""


def _is_affine_4bit_group64(quant: dict) -> bool:
    layers = [quant, *(value for value in quant.values() if isinstance(value, dict))]
    return all(
        layer.get("mode", "affine") == "affine"
        and layer.get("bits") == 4
        and layer.get("group_size") == 64
        for layer in layers
    )


def _is_nvfp4_or_fp8(quant_config: dict) -> bool:
    """Whether a Model Optimizer or compressed-tensors config holds only the
    NVFP4 and FP8 formats Splash reads; Splash checks each layer itself."""
    method = quant_config.get("quant_method")
    if method == "modelopt":
        layers = quant_config.get("quantized_layers") or {}
        algos = {quant_config.get("quant_algo")} | {
            layer.get("quant_algo")
            for layer in layers.values()
            if isinstance(layer, dict)
        }
        algos -= {None, "MIXED_PRECISION"}
        return bool(algos) and algos <= _MODELOPT_ALGOS
    if method == "compressed-tensors":
        groups = (quant_config.get("config_groups") or {}).values()
        formats = {
            group.get("format") or quant_config.get("format")
            for group in groups
            if isinstance(group, dict)
        }
        return bool(formats) and formats <= _COMPRESSED_TENSORS_FORMATS
    return False


def _quantization_problem(config: dict, binary: SplashBinary, family: str) -> str:
    if is_oqh_config(config):
        block = config[_OQH_CONFIG_KEY]
        version = block.get("version") if isinstance(block, dict) else None
        if version != TRELLIS_VERSION:
            return "Splash does not read oQh v1 weights"
        if family not in _OQH_V2_FAMILIES:
            return f"Splash does not read oQh v2 weights for {family}"
        if not binary.loads_oqh_v2:
            minimum = _version_text(OQH_V2_VERSION)
            return (
                f"{binary.label} {binary.version} does not read oQh v2 weights; "
                f"Splash {minimum} or later is required"
            )
        return ""
    quant = config.get("quantization")
    if not isinstance(quant, dict):
        quant_config = config.get("quantization_config") or {}
        nvidia = isinstance(quant_config, dict) and _is_nvfp4_or_fp8(quant_config)
        fractional = (
            isinstance(quant_config, dict)
            and quant_config.get("quant_method") == "fractional_q4"
        )
        if family == _MUSE_FAMILY and (fractional or not quant_config):
            return ""
        if binary.loads_nvidia_quantization:
            if nvidia:
                return ""
            return "Splash needs a quantized MLX, NVFP4 or FP8 checkpoint"
        if nvidia:
            minimum = ".".join(str(part) for part in NVIDIA_QUANTIZATION_VERSION)
            return (
                f"{binary.label} {binary.version} serves MLX checkpoints only; "
                f"Splash {minimum} also serves NVFP4 and FP8 checkpoints"
            )
        return "Splash needs a quantized MLX checkpoint"
    # Splash validates the bit widths and modules it accepts itself.
    if binary.loads_mixed_quantization or _is_affine_4bit_group64(quant):
        return ""
    minimum = ".".join(str(part) for part in MIXED_QUANTIZATION_VERSION)
    return (
        f"{binary.label} {binary.version} serves affine 4-bit/group-64 "
        f"checkpoints only; Splash {minimum} also serves mixed-bit ones"
    )


def _is_splash_draft(draft: dict, text: dict) -> bool:
    architectures = draft.get("architectures") or []
    target_layers = text.get("num_hidden_layers")
    family = splash_family({"text_config": text})
    if text.get("model_type") == _INKLING2_TEXT_TYPE:
        target_layers = _INKLING2_LAYER_VISITS
    elif family == _QWEN4_FAMILY:
        target_layers = None
    elif family == _NEMOCHONK_FAMILY:
        target_layers = _NEMOCHONK_DRAFT_TARGET_LAYERS
    return (
        "DFlash2DraftModel" in architectures
        and draft.get("hidden_size") == text.get("hidden_size")
        and draft.get("vocab_size") == text.get("vocab_size")
        and draft.get("num_target_layers") == target_layers
    )


def find_splash_draft(text_config: dict, candidates: Iterable[str]) -> Path | None:
    """The first DFlash2 draft among ``candidates`` that fits ``text_config``."""
    for candidate in candidates:
        path = Path(candidate).expanduser()
        draft = _read_config(path)
        if draft is not None and _is_splash_draft(draft, text_config):
            return path
    return None


@dataclass(frozen=True)
class SplashTarget:
    """What a model needs to run on Splash: a launcher and a draft."""

    binary: SplashBinary
    family: str
    draft_path: Path

    @property
    def native_context(self) -> int:
        if self.family == _INKLING2_FAMILY:
            return _INKLING2_CONTEXT
        if self.family == _QWEN4_FAMILY:
            return _QWEN4_CONTEXT
        if self.family == _MUSE_FAMILY:
            return _MUSE_CONTEXT
        if self.family == _NEMOCHONK_FAMILY:
            return _NEMOCHONK_CONTEXT
        return SPLASH_NATIVE_CONTEXT

    @property
    def max_context(self) -> int:
        """The largest ``--max-context`` Splash starts with."""
        if (
            self.family in _NATIVE_CONTEXT_FAMILIES
            or self.binary.version_tuple < YARN_VERSION
        ):
            return self.native_context
        return SPLASH_YARN_CONTEXT

    def kv_format_for(self, requested: str) -> str:
        """``requested`` when Splash starts this model with it, else ``int8``.

        Splash stops on every family but Qwen4-35B-A3B under ``nvfp4``, the
        4-bit KV that model was trained with, and on every launcher before
        1.8.0.
        """
        if requested == "nvfp4" and (
            self.family != _QWEN4_FAMILY or not self.binary.accepts_nvfp4_kv
        ):
            return "int8"
        return requested


def _tokenizer_dir(model_path: Path, family: str | None) -> Path:
    if family == _QWEN4_FAMILY and not (model_path / "tokenizer.json").is_file():
        compat = model_path / "tokenizer-compat"
        if (compat / "tokenizer.json").is_file():
            return compat
    return model_path


def _check_model(
    path: Path, configured_binary: str | None
) -> tuple[SplashBinary, str, dict] | str:
    """(binary, family, text config) when only the draft is left to find,
    else why Splash cannot serve ``path``."""
    binary, reason = find_splash_binary(configured_binary)
    if binary is None:
        return reason
    config = _read_config(path)
    if config is None:
        return "failed to read config.json"
    family = splash_family(config)
    if family is None:
        return "Available only for models Splash supports"
    text = _text_config(config) or {}
    source = _gguf_source(config)
    minimum = _FAMILY_VERSIONS.get(family)
    if minimum is not None and binary.version_tuple < minimum:
        return f"{family} needs Splash {_version_text(minimum)} or later"
    if family in _GGUF_ONLY_FAMILIES and source is None:
        return f"{family} needs a GGUF; Splash cannot load its MLX checkpoints"
    minimum = _MLX_FAMILY_VERSIONS.get(family) if source is None else None
    if minimum is not None and binary.version_tuple < minimum:
        return f"{family} MLX checkpoints need Splash {_version_text(minimum)} or later"
    problem = _experts_problem(family, text, source is not None, binary)
    if problem:
        return problem
    if source is not None:
        # Splash checks a GGUF's tensor types itself when it loads the file.
        if (
            len(source.get("parts") or []) > 1
            and binary.version_tuple < SPLIT_GGUF_VERSION
        ):
            return "Split GGUFs need Splash 1.4.0 or later"
    else:
        problem = _quantization_problem(config, binary, family)
        if problem:
            return problem
    tokenizer = _tokenizer_dir(path, family)
    missing = [name for name in _TOKENIZER_FILES if not (tokenizer / name).is_file()]
    if missing:
        return f"Splash needs {', '.join(missing)} in the model folder"
    return binary, family, text


def resolve_splash_target(
    model_path: str | Path,
    configured_binary: str | None,
    draft_candidates: Iterable[str],
) -> tuple[SplashTarget | None, str]:
    """Check whether Splash can serve ``model_path``.

    ``draft_candidates`` are the paths of the speculative-decoding helper
    models oMLX discovered, the configured DFlash draft first.

    Returns:
        (target, reason). ``target`` is None and ``reason`` says why when
        Splash cannot serve the model.
    """
    checked = _check_model(Path(model_path), configured_binary)
    if isinstance(checked, str):
        return None, checked
    binary, family, text = checked
    draft = find_splash_draft(text, draft_candidates)
    if draft is None:
        return None, (
            f"Splash needs the {family} DFlash2 draft "
            f"({SPLASH_DRAFT_REPOS[family]}) in a model directory"
        )
    return SplashTarget(binary, family, draft), ""


def splash_draft_to_download(
    model_path: str | Path,
    configured_binary: str | None,
    draft_candidates: Iterable[str],
) -> str | None:
    """The draft repo Splash needs for ``model_path`` when only it is missing."""
    checked = _check_model(Path(model_path), configured_binary)
    if isinstance(checked, str):
        return None
    _, family, text = checked
    if find_splash_draft(text, draft_candidates) is not None:
        return None
    return SPLASH_DRAFT_REPOS[family]


# -- memory ---------------------------------------------------------------------


def _safetensors_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.glob("*.safetensors"))


def _nested_shards(model_path: Path) -> list[str]:
    """Shards the index keeps in a subdirectory, as OptiQ does its vision
    tower (``optiq/optiq_vision.safetensors``), that are on disk."""
    weight_map = (_read_json(model_path / _SHARD_INDEX) or {}).get("weight_map")
    if not isinstance(weight_map, dict):
        return []
    names = {name for name in weight_map.values() if isinstance(name, str)}
    # Plain relative paths only: Splash refuses the others by name.
    return sorted(
        name
        for name in names
        if "/" in name
        and not name.startswith("/")
        and ".." not in name.split("/")
        and (model_path / name).is_file()
    )


def _gguf_source(config: dict) -> dict | None:
    """The GGUF a generated model folder links to (omlx/gguf.py), or None."""
    source = config.get("omlx_gguf")
    return source if isinstance(source, dict) else None


# Splash picks a GGUF's vision projector by precision in this order.
_SPLASH_PROJECTOR_ORDER = ("bf16", "f32", "f16")


def _splash_projector_rank(name: str) -> int:
    base = name.lower()
    for rank, tag in enumerate(_SPLASH_PROJECTOR_ORDER):
        if re.search(rf"(^|[-_.]){tag}([-_.]|$)", base):
            return rank
    return len(_SPLASH_PROJECTOR_ORDER)


def _weight_bytes(
    path: Path, splash_version: str | None = None, language_only: bool = False
) -> int:
    """Bytes of the weights Splash loads: the safetensors, or for a GGUF its
    file and the projector Splash pairs it with."""
    config = _read_config(path) or {}
    version = _version_tuple(splash_version or "")
    streams_ple = (
        version is not None
        and version >= PLE_STREAM_VERSION
        and splash_family(config) in _PLE_STREAM_FAMILIES
    )
    source = _gguf_source(config)
    if source is None:
        nested = sum((path / name).stat().st_size for name in _nested_shards(path))
        size = _safetensors_bytes(path) + nested
        if language_only:
            size -= _vision_weight_bytes(path, config.get("model_type", ""))
        table = qwen4_exp_residency_estimate(path).ple_bytes if streams_ple else 0
    else:
        projectors = sorted(source.get("projectors") or [], key=_splash_projector_rank)
        vision = splash_has_vision(config) and not language_only
        loaded = projectors[:1] if vision else []
        parts = source.get("parts") or []
        size = sum((path / name).stat().st_size for name in [*parts, *loaded])
        table = (
            sum(tensor_bytes(path / part, _PLE_TENSOR) for part in parts)
            if streams_ple
            else 0
        )
    return size - (table - min(table, PLE_ROW_CACHE_BYTES))


def _kv_bytes_per_token(text: dict, kv_format: str) -> int:
    layer_types = text.get("layer_types") or []
    layers = sum(1 for kind in layer_types if kind == "full_attention")
    if text.get("model_type") == _INKLING2_TEXT_TYPE:
        layers = _INKLING2_FULL_ATTENTION_VISITS
    elif not layers:
        layers = text["num_hidden_layers"] // text.get("full_attention_interval", 1)
    values = layers * 2 * text["num_key_value_heads"] * text["head_dim"]
    index_dim = text.get("index_head_dim")
    index = layers * (index_dim + 4) if index_dim else 0
    if kv_format == "bf16":
        return values * 2 + index
    # int8 pages carry one 1-byte scale per 64 values.
    if kv_format == "int8":
        return values + values // 64 + index
    return values // 2 + values // 16 + index


def splash_memory_estimate(
    model_path: str | Path,
    draft_path: Path,
    max_context: int | None,
    kv_format: str,
    splash_version: str | None = None,
    language_only: bool = False,
) -> int:
    """Memory for Splash to hold ``max_context`` tokens of context.

    The weights, the draft as Splash loads it, scratch, and KV pages for
    ``max_context`` tokens. The weights include the vision tower Splash loads
    for image input. Splash's context limit is its whole KV pool, and
    concurrent requests that outgrow the pool wait for pages, so one window
    is enough. Splash spends a larger budget on its prefix cache.
    ``language_only`` leaves the vision tower out.
    """
    path = Path(model_path)
    text = _text_config(_read_config(path) or {}) or {}
    context = max_context or SPLASH_NATIVE_CONTEXT
    kv = _kv_bytes_per_token(text, kv_format) * context
    draft = int(_safetensors_bytes(draft_path) * _DRAFT_LOAD_RATIO)
    weights = _weight_bytes(path, splash_version, language_only)
    return weights + draft + _RUNTIME_RESERVE_BYTES + kv


# -- model staging -------------------------------------------------------------


def splash_repo_id(model_id: str) -> str:
    """The Hub-style ID oMLX stages ``model_id`` under for Splash.

    Splash takes ``owner/repo`` IDs only. The ``omlx`` owner keeps staged
    models apart from the IDs a standalone Splash installs from the Hub, and
    the hash keeps model IDs that read alike (``a/b``, ``a-b``) apart.
    """
    slug = re.sub(r"[^A-Za-z0-9._]+", "-", model_id)
    slug = re.sub(r"\.{2,}", ".", slug).strip("-.")[:87].strip("-.")
    digest = hashlib.sha1(model_id.encode()).hexdigest()[:8]
    return f"omlx/{slug or 'model'}-{digest}"


def _model_files(model_path: Path) -> list[Path]:
    files = []
    for path in model_path.rglob("*"):
        relative = path.relative_to(model_path)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def _snapshot_additions(model_path: Path) -> dict[str, Path | bytes]:
    """Snapshot entries Splash needs beyond the model files, by name: a file
    to link, or the bytes to write.

    - Splash takes index shards at the snapshot root only. A shard the index
      keeps in a subdirectory gets a root link, and the index names the link.
    - A vision checkpoint without a processor file gets one with the
      preprocessing Splash runs. Patch and merge sizes come from the vision
      config, so Splash still refuses a tower it cannot prepare images for.
    """
    additions: dict[str, Path | bytes] = {}
    nested = _nested_shards(model_path)
    if nested:
        index = _read_json(model_path / _SHARD_INDEX)
        flat = {name: name.replace("/", "-") for name in nested}
        additions.update({flat[name]: model_path / name for name in nested})
        weight_map = {
            key: flat.get(name, name) for key, name in index["weight_map"].items()
        }
        index = {**index, "weight_map": weight_map}
        additions[_SHARD_INDEX] = json.dumps(index, indent=2).encode()
    config = _read_config(model_path) or {}
    tokenizer = _tokenizer_dir(model_path, splash_family(config))
    if tokenizer != model_path:
        for name in (*_TOKENIZER_FILES, "chat_template.jinja"):
            if (tokenizer / name).is_file():
                additions[name] = tokenizer / name
    if (
        splash_has_vision(config)
        and splash_family(config) not in _OWN_VISION_FAMILIES
        and not any((model_path / name).is_file() for name in _PROCESSOR_FILES)
    ):
        vision = config["vision_config"]
        processor = {
            "patch_size": vision.get("patch_size"),
            "temporal_patch_size": vision.get("temporal_patch_size"),
            "merge_size": vision.get("spatial_merge_size"),
            "image_mean": _SPLASH_IMAGE_NORM,
            "image_std": _SPLASH_IMAGE_NORM,
        }
        additions["preprocessor_config.json"] = json.dumps(processor).encode()
    return additions


def _snapshot_revision(
    model_path: Path, files: list[Path], additions: dict[str, Path | bytes]
) -> str:
    """A 40-hex revision that changes whenever the model files or the
    snapshot additions change."""
    digest = hashlib.sha1(str(model_path.resolve()).encode())
    for path in files:
        stat = path.stat()
        relative = path.relative_to(model_path)
        digest.update(f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    for name, source in sorted(additions.items()):
        data = source if isinstance(source, bytes) else str(source).encode()
        digest.update(name.encode() + b"\0" + data + b"\n")
    return digest.hexdigest()


def stage_model(model_path: Path, repo_id: str, hub_dir: Path) -> Path:
    """Present ``model_path`` to Splash as a cached snapshot of ``repo_id``.

    Builds ``<hub_dir>/models--<owner>--<repo>/snapshots/<rev>`` from
    symlinks to the model files and the additions Splash needs
    (_snapshot_additions), and points ``refs/main`` at it, which is what an
    offline Splash resolves. A link that resolves into a Hub cache ``blobs/``
    file spares Splash hashing that file.

    Returns:
        The snapshot directory.
    """
    files = _model_files(model_path)
    additions = _snapshot_additions(model_path)
    revision = _snapshot_revision(model_path, files, additions)
    repo_dir = hub_dir / ("models--" + repo_id.replace("/", "--"))
    snapshots = repo_dir / "snapshots"
    snapshot = snapshots / revision
    if not snapshot.is_dir():
        partial = snapshots / f".{revision}.partial"
        shutil.rmtree(partial, ignore_errors=True)
        for path in files:
            link = partial / path.relative_to(model_path)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(path.resolve())
        for name, source in additions.items():
            entry = partial / name
            entry.unlink(missing_ok=True)
            if isinstance(source, bytes):
                entry.write_bytes(source)
            else:
                entry.symlink_to(source.resolve())
        partial.rename(snapshot)
    for stale in snapshots.iterdir():
        if stale.name != revision:
            shutil.rmtree(stale, ignore_errors=True)
    refs = repo_dir / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(revision)
    return snapshot


# -- request translation -------------------------------------------------------


def splash_effort(chat_template_kwargs: dict | None) -> str | None:
    kwargs = chat_template_kwargs or {}
    if kwargs.get("enable_thinking") is False:
        return "none"
    effort = kwargs.get("reasoning_effort")
    if effort is None:
        return None
    effort = str(effort).lower()
    effort = _EFFORT_ALIASES.get(effort, effort)
    return effort if effort in _SPLASH_EFFORTS else None


def splash_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-format messages for Splash.

    oMLX hands engines template-format tool calls, whose arguments may be a
    dict; the OpenAI API Splash implements wants a JSON string. The Responses
    API path keeps its ``input_image`` parts, which Splash's chat API takes
    as ``image_url`` parts.
    """
    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            message = {**message, "content": [_chat_part(p) for p in content]}
        calls = message.get("tool_calls")
        if not calls:
            converted.append(message)
            continue
        fixed = []
        for call in calls:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                function["arguments"] = json.dumps(arguments or {})
            fixed.append({**call, "type": "function", "function": function})
        converted.append({**message, "tool_calls": fixed})
    return converted


def _chat_part(part: Any) -> Any:
    """A Responses ``input_image`` part as a chat ``image_url`` part."""
    if not isinstance(part, dict) or part.get("type") != "input_image":
        return part
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    image_url = {"url": url}
    if part.get("detail"):
        image_url["detail"] = part["detail"]
    return {"type": "image_url", "image_url": image_url}


def _check_media(messages: list[dict[str, Any]], *, allow_video: bool = False) -> None:
    """Refuse content parts Splash cannot read before they reach it."""
    unsupported = _UNSUPPORTED_MEDIA_TYPES
    allowed = "text and image"
    if allow_video:
        unsupported -= {"video_url"}
        allowed = "text, image and video"
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in unsupported:
                raise InvalidRequestError(
                    f"Splash models take {allowed} input only, "
                    f"not {part['type']!r} content"
                )


def _text_of(content: Any) -> str:
    """The text of message content, without media payloads."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    texts = []
    for part in content:
        if not isinstance(part, dict):
            texts.append(str(part))
        elif part.get("type") not in _SPLASH_MEDIA_TYPES | _UNSUPPORTED_MEDIA_TYPES:
            texts.append(str(part.get("text") or ""))
    return "\n".join(texts)


@dataclass
class _LiveRequest:
    """One in-flight Splash request, as the admin dashboard shows it.

    Times are time.monotonic(); prefill figures come from Splash's
    prompt_progress chunks.
    """

    started_at: float
    max_tokens: int | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    processed_tokens: int = 0
    prefill_ms: float = 0.0
    first_token_at: float | None = None
    last_token_at: float | None = None
    generated_tokens: int = 0
    decode_marks: DecodeMarks = ()
    abort_reason: str | None = None

    def add_progress(self, progress: dict[str, Any]) -> None:
        self.prompt_tokens = int(progress.get("total", self.prompt_tokens))
        self.cached_tokens = int(progress.get("cache", self.cached_tokens))
        self.processed_tokens = int(progress.get("processed", self.processed_tokens))
        self.prefill_ms = float(progress.get("time_ms", self.prefill_ms))

    def add_tokens(self, count: int, now: float) -> None:
        self.decode_marks = add_decode_mark(
            self.decode_marks, self.generated_tokens, self.last_token_at, now
        )
        self.first_token_at = self.first_token_at or now
        self.last_token_at = now
        self.generated_tokens += count

    def prefill_row(self, request_id: str, now: float) -> dict[str, Any]:
        # Tokens reused from Splash's prefix cache cost no prefill time.
        computed = self.processed_tokens - self.cached_tokens
        speed = computed / (self.prefill_ms / 1000) if self.prefill_ms > 0 else 0.0
        remaining = self.prompt_tokens - self.processed_tokens
        return {
            "request_id": request_id,
            "processed": self.processed_tokens,
            "total": self.prompt_tokens,
            "speed": speed,
            "eta": remaining / speed if speed > 0 else None,
            "elapsed": now - self.started_at,
            "detail": None,
        }

    def generating_row(self, request_id: str, now: float) -> dict[str, Any]:
        elapsed = max(0.0, now - self.first_token_at)
        return {
            "request_id": request_id,
            "elapsed_seconds": elapsed,
            "generated_tokens": self.generated_tokens,
            "tokens_per_second": live_decode_rate(
                self.decode_marks,
                self.generated_tokens,
                self.last_token_at,
                self.first_token_at,
                now,
            ),
            "last_activity_age_seconds": max(0.0, now - self.last_token_at),
            "prompt_tokens": self.prompt_tokens,
            "max_tokens": self.max_tokens,
        }


class _StreamState:
    """Accumulates one Splash response stream into oMLX outputs."""

    def __init__(self) -> None:
        self.text = ""
        self.in_think = False
        self.calls: dict[int, dict[str, str]] = {}
        self.usage: dict[str, Any] = {}
        self.finish_reason = "stop"
        self.first_token_at: float | None = None

    def add_choice(self, choice: dict[str, Any]) -> tuple[str, bool]:
        """Apply one streamed choice; returns (new text, produced output)."""
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        delta = choice.get("delta") or {"content": choice.get("text")}
        piece = ""
        if delta.get("reasoning_content"):
            piece += ("" if self.in_think else "<think>") + delta["reasoning_content"]
            self.in_think = True
        if delta.get("content"):
            piece += ("</think>" if self.in_think else "") + delta["content"]
            self.in_think = False
        for call in delta.get("tool_calls") or []:
            slot = self.calls.setdefault(
                call.get("index", 0),
                {"id": call.get("id") or "", "name": "", "arguments": ""},
            )
            function = call.get("function") or {}
            slot["name"] += function.get("name") or ""
            slot["arguments"] += function.get("arguments") or ""
        self.text += piece
        return piece, bool(piece or delta.get("tool_calls"))

    def close_think(self) -> str:
        closing = "</think>" if self.in_think else ""
        self.in_think = False
        self.text += closing
        return closing

    def tool_calls(self) -> list[dict[str, str]] | None:
        # oMLX's parser format: flat {"id", "name", "arguments"} dicts.
        calls = [
            {
                "id": slot["id"],
                "name": slot["name"],
                "arguments": slot["arguments"] or "{}",
            }
            for _, slot in sorted(self.calls.items())
        ]
        return calls or None


# -- process management ----------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _signal_group(group: int, sig: int) -> None:
    # The group already exited, or macOS reports EPERM as it holds only zombies.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, sig)


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except (ProcessLookupError, PermissionError):
        # macOS reports EPERM for a group that only holds zombies.
        return False
    return True


async def _wait_group_exit(
    group: int, timeout: float, resend: int | None = None
) -> bool:
    """Whether every process in ``group`` exited within ``timeout``.

    ``resend`` goes to the group again on each poll: a process forked while
    the first signal was in flight never got it.
    """
    deadline = time.monotonic() + timeout
    while _group_alive(group):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(STOP_POLL_SECONDS)
        if resend is not None:
            _signal_group(group, resend)
    return True


def _splash_env(api_key: str | None, hub_dir: Path | None = None) -> dict[str, str]:
    """The environment for a Splash launcher.

    oMLX's bundled interpreter sets PYTHONHOME/PYTHONPATH, which would point
    Splash's own Python at the wrong standard library. The API key travels
    in the environment so it never shows up in the process list. With
    ``hub_dir``, Splash resolves models from that private cache offline.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONNOUSERSITE",
        )
    }
    path = env.get("PATH", "/usr/bin:/bin").split(":")
    env["PATH"] = ":".join([d for d in _BREW_BIN_DIRS if d not in path] + path)
    if api_key is not None:
        env["SPLASH_API_KEY"] = api_key
    if hub_dir is not None:
        env["HF_HUB_CACHE"] = str(hub_dir)
        env["HF_HUB_OFFLINE"] = "1"
    return env


def _watchdog_command(command: list[str]) -> list[str]:
    """Wrap ``command`` in a shell that leads its process group.

    The shell stops the whole group when oMLX (its parent) or Splash exits,
    so a crashed or force-killed oMLX never leaves Splash holding memory.
    """
    script = (
        'parent=$1; shift; "$@" & child=$!; '
        'while kill -0 "$parent" 2>/dev/null && kill -0 "$child" 2>/dev/null; '
        f"do sleep {WATCHDOG_POLL_SECONDS}; done; "
        'if kill -0 "$child" 2>/dev/null; then trap "" TERM; kill -TERM 0; fi; '
        'wait "$child"'
    )
    return ["/bin/sh", "-c", script, "splash-watchdog", str(os.getpid()), *command]


def _failure_summary(path: Path, offset: int) -> str:
    """Why a Splash start failed, from what it logged since ``offset``.

    Splash prefixes its own failures with ``error:``; the launcher's setup
    output around them is noise here.
    """
    try:
        with open(path, "rb") as log:
            log.seek(offset)
            lines = log.read().decode(errors="replace").splitlines()
    except OSError:
        return ""
    lines = [line.strip() for line in lines if line.strip()]
    errors = [line for line in lines if line.lower().startswith("error")]
    return "\n".join((errors or lines)[-LOG_TAIL_LINES:])


@dataclass(frozen=True)
class SplashOptions:
    """The ``splash serve`` options oMLX sets for one model."""

    max_context: int | None = None
    max_memory_bytes: int = 0
    kv_format: str = "int8"
    activations: str = "bf16"
    ane_prefill: bool = True
    cache_disk_bytes: int = 0
    cache_dir: Path | None = None
    max_concurrent_requests: int | None = None
    sparse_kv_memory_bytes: int = 0
    strict_thinking: bool = False
    exact_cached_states: bool = False
    language_only: bool = False
    lora_adapter: str | None = None


# -- engine -------------------------------------------------------------------------


class SplashEngine(BaseEngine):
    """Serves one model through a ``splash serve`` child process."""

    # Splash budgets its own Metal memory (--max-memory); there is no oMLX
    # scheduler here for the process memory enforcer to update.
    _prefill_memory_guard_managed_externally = True
    # Splash validates and enforces response_format in its own engine.
    supports_native_response_format = True
    # And a required or named tool_choice, with its own grammar.
    handles_tool_choice = True
    enforces_strict_tools = True

    def __init__(
        self,
        model_name: str,
        model_id: str,
        target: SplashTarget,
        hub_dir: Path,
        log_dir: Path | None,
        options: SplashOptions,
    ) -> None:
        self._path = Path(model_name)
        self._target = target
        self._model_id = model_id
        self._repo_id = splash_repo_id(model_id)
        self._hub_dir = hub_dir
        self._options = options
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._base_url = ""
        self._api_key = secrets.token_urlsafe(32)
        self._log_path = (
            log_dir / (self._repo_id.replace("/", "--") + ".log") if log_dir else None
        )
        self._log_offset = 0
        self._active = 0
        self._requests = 0
        self._live: dict[str, _LiveRequest] = {}
        self._weights_size: int | None = None
        self._tokenizer: Any = None
        self._model_type: str | None = None
        self._status: dict[str, Any] | None = None
        self._status_task: asyncio.Task | None = None
        self._status_refresh: asyncio.Task | None = None
        self._vision = not options.language_only and splash_has_vision(
            _read_config(self._path) or {}
        )

    # -- identity ------------------------------------------------------------------

    @property
    def model_name(self) -> str:
        return str(self._path)

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def model_type(self) -> str | None:
        return self._model_type

    @property
    def unsupported_request_fields(self) -> tuple[str, ...]:
        return (
            "logit_bias",
            "no_repeat_ngram_size",
            "repetition_context_size",
            "xtc_probability",
        )

    @property
    def accepts_image_input(self) -> bool:
        """Image content parts reach Splash for a checkpoint with a vision tower."""
        return self._vision

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    def _log_excerpt(self) -> str:
        if self._log_path is None:
            return "(logs are not saved to disk)"
        return (
            f"{_failure_summary(self._log_path, self._log_offset)} "
            f"(log: {self._log_path})"
        )

    @property
    def max_context_tokens(self) -> int | None:
        """The context window Splash planned within its memory budget."""
        value = (self._status or {}).get("maximum_context_tokens")
        return value if isinstance(value, int) and value > 0 else None

    def active_request_count(self) -> int:
        return self._active

    def has_active_requests(self) -> bool:
        return self.active_request_count() > 0

    @property
    def ssd_cache_dir(self) -> Path | None:
        return self._options.cache_dir if self._options.cache_disk_bytes > 0 else None

    @property
    def runtime_failed_reason(self) -> str | None:
        """Why Splash stopped serving, when its process exited on its own.

        The pool unloads an engine that reports this and reloads it on the
        next request.
        """
        process = self._process
        if process is None or process.poll() is None:
            return None
        return f"Splash exited with code {process.returncode}: {self._log_excerpt()}"

    @contextlib.contextmanager
    def outside_requests(self, count: int = 1):
        """Count requests sent to Splash's API directly as active ones.

        The admin benchmark talks to Splash without stream_chat(); this keeps
        the model from looking idle to eviction meanwhile.
        """
        self._active += count
        try:
            yield
        finally:
            self._active -= count

    # -- lifecycle -----------------------------------------------------------------

    def _load_tokenizer(self) -> None:
        config = _read_config(self._path) or {}
        tokenizer = _tokenizer_dir(self._path, splash_family(config))
        self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer))
        self._model_type = config.get("model_type")

    def _serve_command(self, port: int) -> list[str]:
        options = self._options
        model = self._repo_id
        source = _gguf_source(_read_config(self._path) or {}) or {}
        if len(source.get("parts") or []) > 1:
            model += f":{SPLIT_VARIANT}"
        command = [
            str(self._target.binary.path),
            "serve",
            "--model",
            model,
            "--offline",
            "--draft-model",
            str(self._target.draft_path.resolve()),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-webui",
            # oMLX unloads idle models itself; Splash must not free weights
            # that oMLX still counts as loaded.
            "--idle-release",
            "off",
            "--kv-format",
            options.kv_format,
        ]
        if self._target.binary.accepts_activations:
            command += ["--activations", options.activations]
        if model != self._repo_id:
            command += ["--served-model-name", self._repo_id]
        if not self._vision:
            command.append("--language-only")
        # Without a limit Splash fits its context to the memory budget; a
        # limit the budget cannot hold makes it refuse to start.
        if options.max_context:
            command += ["--max-context", str(options.max_context)]
        if options.max_memory_bytes > 0:
            command += ["--max-memory", str(options.max_memory_bytes)]
        if not options.ane_prefill:
            command.append("--disable-ane")
        if options.strict_thinking and self._target.binary.accepts_strict_thinking:
            command.append("--strict-thinking")
        if options.exact_cached_states and self._target.binary.accepts_cached_states:
            command += ["--cached-states", "exact"]
        if (
            options.max_concurrent_requests
            and self._target.binary.accepts_max_concurrent_requests
        ):
            limit = options.max_concurrent_requests
            if not self._target.binary.accepts_64_concurrent_requests:
                limit = min(limit, _LEGACY_MAX_CONCURRENT_REQUESTS)
            command += ["--max-concurrent-requests", str(limit)]
        if (
            options.sparse_kv_memory_bytes > 0
            and self._target.binary.accepts_sparse_kv_memory
        ):
            command += ["--sparse-kv-memory", str(options.sparse_kv_memory_bytes)]
        if options.lora_adapter:
            command += ["--lora", options.lora_adapter]
        if options.cache_disk_bytes > 0 and options.cache_dir is not None:
            command += [
                "--max-cache-disk",
                str(options.cache_disk_bytes),
                "--persistent-cache",
                "--cache-dir",
                str(options.cache_dir),
            ]
        else:
            # Without the flag Splash keeps its own auto-sized SSD cache.
            command += ["--max-cache-disk", "0"]
        return command

    async def start(self) -> None:
        # Request paths call start() on loaded engines to load lazy parts;
        # a second call must not launch a second Splash. The pool reloads an
        # engine whose Splash died.
        if self._process is not None:
            if self._process.poll() is None:
                return
            raise RuntimeError(self.runtime_failed_reason)
        await asyncio.to_thread(self._load_tokenizer)
        await asyncio.to_thread(stage_model, self._path, self._repo_id, self._hub_dir)
        port = _free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        self._client = self._new_client()
        command = self._serve_command(port)
        if self._options.cache_dir is not None and self._options.cache_disk_bytes:
            self._options.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Splash: starting %s (log: %s)", " ".join(command), self._log_path)
        with contextlib.ExitStack() as stack:
            log = None
            if self._log_path is not None:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context(open(self._log_path, "ab"))
                self._log_offset = log.tell()
            self._process = subprocess.Popen(
                _watchdog_command(command),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=_splash_env(self._api_key, self._hub_dir),
                start_new_session=True,
            )
        try:
            await self._wait_until_ready()
            await self._refresh_status()
            self._status_task = asyncio.create_task(self._poll_status())
        except BaseException as error:
            await self.stop()
            if f"--max-context {self._options.max_context} exceeds" not in str(error):
                raise
            logger.warning(
                "Splash: the memory budget cannot hold the %d-token context of "
                "%s; letting Splash fit the context to the budget",
                self._options.max_context,
                self._model_id,
            )
            self._options = replace(self._options, max_context=None)
            await self.start()

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=REQUEST_TIMEOUT_SECONDS,
            trust_env=False,
        )

    async def _refresh_status(self) -> None:
        """Keep the last /status snapshot for the synchronous getters."""
        if self._client is None:
            return
        task = asyncio.current_task()
        cancelling = task.cancelling()
        try:
            response = await self._client.get("/status", timeout=2)
            response.raise_for_status()
            data = response.json()
        except Exception:
            # Older anyio turns a cancel that lands with the request deadline
            # into a timeout error; keep it a cancel so stop() can finish.
            if task.cancelling() > cancelling:
                raise asyncio.CancelledError from None
            logger.debug("Splash: failed to fetch /status", exc_info=True)
            return
        if not isinstance(data, dict):
            return
        self._status = data
        later = (data.get("chat_template") or {}).get("later_system")
        if self._tokenizer is not None:
            # Named templates report a dict, which leaves the local probe in charge.
            self._tokenizer._omlx_supports_mid_system_messages = (
                _LATER_SYSTEM_SUPPORT.get(later) if isinstance(later, str) else None
            )

    async def _poll_status(self) -> None:
        while True:
            await asyncio.sleep(STATUS_POLL_SECONDS)
            await self._refresh_status()

    async def _serves_model(self) -> bool:
        try:
            response = await self._client.get("/v1/models", timeout=2)
            models = response.json()
        except (httpx.HTTPError, ValueError):
            return False
        return any(m.get("id") == self._repo_id for m in models.get("data", []))

    async def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"Splash exited with code {self._process.returncode} "
                    f"while loading {self._path.name}: {self._log_excerpt()}"
                )
            if await self._serves_model():
                logger.info("Splash: serving %s at %s", self._repo_id, self._base_url)
                return
            await asyncio.sleep(STARTUP_POLL_SECONDS)
        raise RuntimeError(
            f"Splash did not serve {self._path.name} within "
            f"{STARTUP_TIMEOUT_SECONDS}s; see {self._log_path or 'the server output'}"
        )

    async def stop(self) -> None:
        for task in (self._status_task, self._status_refresh):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._status_task = self._status_refresh = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        process, self._process = self._process, None
        if process is None:
            return
        # The watchdog leads Splash's process group and exits on the signal
        # at once, so wait for the whole group: unloading is the memory
        # barrier the pool relies on. Splash ignores SIGTERM while it stops,
        # so the repeats only end processes that missed the first one.
        group = process.pid
        _signal_group(group, signal.SIGTERM)
        if not await _wait_group_exit(
            group, STOP_TIMEOUT_SECONDS, resend=signal.SIGTERM
        ):
            logger.warning("Splash: server ignored SIGTERM; killing it")
            _signal_group(group, signal.SIGKILL)
            await _wait_group_exit(group, STOP_TIMEOUT_SECONDS)
        await asyncio.to_thread(process.wait)

    # -- requests ------------------------------------------------------------------

    def _request_body(
        self,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._repo_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
        }
        for key in (
            "frequency_penalty",
            "stop",
            "seed",
            "response_format",
            "tool_choice",
            "ignore_eos",
        ):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        # oMLX's resolved budget (request over model settings); the in-process
        # engines enforce it in the scheduler, Splash enforces it itself.
        budget = kwargs.get("thinking_budget")
        if budget is not None and self._target.binary.accepts_thinking_budget:
            body["thinking_token_budget"] = budget
        if kwargs.get("bypass_prefix_cache"):
            body["cache_salt"] = uuid.uuid4().hex
        return body

    async def abort_all_requests(
        self, *, reason: str | None = None, error_code: str | None = None
    ) -> int:
        """End the proxied requests; Splash cancels one when its connection closes."""
        if reason is None or self._client is None:
            return 0
        aborted = len(self._live)
        for live in self._live.values():
            live.abort_reason = reason
        client, self._client = self._client, self._new_client()
        await client.aclose()
        return aborted

    async def _stream(
        self,
        body: dict[str, Any],
        request_id: str | None = None,
        path: str = "/v1/chat/completions",
    ) -> AsyncIterator[GenerationOutput]:
        """POST a streaming request to Splash and yield oMLX outputs.

        Timestamps use time.perf_counter(), the clock oMLX measures time to
        first token and generation speed with.
        """
        if self._client is None:
            raise RuntimeError("Splash engine is not started")
        body = {
            **body,
            "stream": True,
            "return_progress": True,
            "stream_options": {"include_usage": True},
        }
        state = _StreamState()
        request_id = request_id or uuid.uuid4().hex
        tracker = get_prefill_tracker()
        live = _LiveRequest(time.monotonic(), body.get("max_tokens"))
        self._live[request_id] = live
        self._active += 1
        self._requests += 1
        try:
            async with self._client.stream("POST", path, json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")
                    if 400 <= response.status_code < 500:
                        raise InvalidRequestError(f"Splash: {detail[:500]}")
                    raise RuntimeError(
                        f"Splash returned HTTP {response.status_code}: {detail[:500]}"
                    )
                async for chunk in self._chunks(response):
                    if live.abort_reason is not None:
                        raise RequestAbortedError(
                            live.abort_reason, request_id=request_id
                        )
                    state.usage = chunk.get("usage") or state.usage
                    if isinstance(chunk.get("prompt_progress"), dict):
                        live.add_progress(chunk["prompt_progress"])
                        tracker.update(
                            request_id,
                            live.processed_tokens - live.cached_tokens,
                            live.prompt_tokens - live.cached_tokens,
                            self._model_id,
                            extra={
                                "prompt_tokens": live.prompt_tokens,
                                "cached_tokens": live.cached_tokens,
                                "prefill_started_at": time.monotonic()
                                - live.prefill_ms / 1000,
                            },
                        )
                    for choice in chunk.get("choices") or []:
                        piece, produced = state.add_choice(choice)
                        if not produced:
                            continue
                        live.add_tokens(self._count_tokens(piece), time.monotonic())
                        tracker.remove(request_id)
                        now = time.perf_counter()
                        state.first_token_at = state.first_token_at or now
                        yield GenerationOutput(
                            text=state.text,
                            new_text=piece,
                            finished=False,
                            prompt_tokens=live.prompt_tokens,
                            cached_tokens=live.cached_tokens,
                            first_token_at=state.first_token_at,
                            generated_at=now,
                        )
            yield self._final_output(state)
        except httpx.HTTPError as e:
            if live.abort_reason is None:
                raise
            raise RequestAbortedError(live.abort_reason, request_id=request_id) from e
        finally:
            self._live.pop(request_id, None)
            tracker.remove(request_id)
            self._active -= 1
            # Pick up the request's cache counters without waiting for the
            # next poll; one refresh in flight is enough.
            if self._client is not None and (
                self._status_refresh is None or self._status_refresh.done()
            ):
                self._status_refresh = asyncio.create_task(self._refresh_status())

    @staticmethod
    async def _chunks(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"Splash error: {chunk['error']}")
            yield chunk

    @staticmethod
    def _final_output(state: _StreamState) -> GenerationOutput:
        closing = state.close_think()
        details = state.usage.get("prompt_tokens_details") or {}
        return GenerationOutput(
            text=state.text,
            new_text=closing,
            finished=True,
            finish_reason=state.finish_reason,
            prompt_tokens=state.usage.get("prompt_tokens", 0),
            completion_tokens=state.usage.get("completion_tokens", 0),
            cached_tokens=details.get("cached_tokens", 0),
            tool_calls=state.tool_calls(),
            first_token_at=state.first_token_at,
            generated_until=time.perf_counter(),
        )

    @staticmethod
    async def _collect(outputs: AsyncIterator[GenerationOutput]) -> GenerationOutput:
        final = None
        async for output in outputs:
            final = output
        final.new_text = final.text
        return final

    # -- chat ----------------------------------------------------------------------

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
        body = self._request_body(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            kwargs,
        )
        _check_media(
            messages, allow_video=self._vision and self._target.family == _MUSE_FAMILY
        )
        body["messages"] = splash_messages(messages)
        if tools:
            body["tools"] = tools
        elif uncallable_tools := kwargs.get("uncallable_tools"):
            body["tools"] = uncallable_tools
            body["tool_choice"] = "none"
        template_kwargs = kwargs.get("chat_template_kwargs") or {}
        effort = splash_effort(template_kwargs)
        if effort:
            body["reasoning_effort"] = effort
        # Qwen 3.6+ templates drop reasoning from turns before the latest user
        # message unless this is set, so every new user turn would miss the
        # prefix cache from the first stripped assistant turn onward.
        preserve = template_kwargs.get("preserve_thinking")
        if isinstance(preserve, bool):
            body["preserve_thinking"] = preserve
        async for output in self._stream(body, kwargs.get("_request_id")):
            yield output

    async def chat(self, messages: list[dict[str, Any]], **kwargs) -> GenerationOutput:
        return await self._collect(self.stream_chat(messages, **kwargs))

    def _chat_prompt_ids(
        self,
        messages,
        tools=None,
        chat_template_kwargs=None,
        add_generation_prompt: bool = True,
    ) -> list[int] | None:
        renderings = [messages]
        if has_nonleading_system_message(messages):
            renderings.append(_consolidate_system_messages(messages))
        template = dict(chat_template_kwargs or {})
        attempts = (
            template,
            {k: v for k, v in template.items() if k != "reasoning_effort"},
        )
        for rendering in renderings:
            for attempt in attempts:
                try:
                    ids = self._tokenizer.apply_chat_template(
                        rendering,
                        tools=tools,
                        add_generation_prompt=add_generation_prompt,
                        tokenize=True,
                        **attempt,
                    )
                    # transformers: newer versions return a BatchEncoding, not ids.
                    return ids["input_ids"] if hasattr(ids, "keys") else ids
                except Exception:
                    logger.debug(
                        "Splash: chat template tokenize failed", exc_info=True
                    )
        return None

    async def tokenize_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        is_partial: bool | None = None,
        add_generation_prompt: bool | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        ids = self._chat_prompt_ids(
            messages,
            tools,
            chat_template_kwargs,
            add_generation_prompt=(
                True if add_generation_prompt is None else add_generation_prompt
            ),
        )
        if ids is None:
            raise NotImplementedError(
                "Splash: the chat template could not render token IDs"
            )
        return ids

    def prepare_chat_prompt(
        self, messages, tools=None, chat_template_kwargs=None
    ) -> tuple[str, list[int]] | None:
        """The rendered prompt ids, or None when the template cannot render."""
        ids = self._chat_prompt_ids(messages, tools, chat_template_kwargs)
        return None if ids is None else ("", ids)

    def count_chat_tokens(
        self, messages, tools=None, chat_template_kwargs=None, is_partial=None
    ) -> int:
        ids = self._chat_prompt_ids(messages, tools, chat_template_kwargs)
        if ids is not None:
            return len(ids)
        # Count the text only: an image's base64 payload is not prompt text.
        return sum(
            len(self._tokenizer.encode(_text_of(m.get("content"))))
            for m in _consolidate_system_messages(messages)
        )

    # -- plain completions -----------------------------------------------------------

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
        **kwargs,
    ) -> AsyncIterator[GenerationOutput]:
        body = self._request_body(
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            kwargs,
        )
        body.pop("thinking_token_budget", None)
        body["prompt"] = prompt
        async for output in self._stream(
            body, kwargs.get("_request_id"), "/v1/completions"
        ):
            yield output

    async def generate(self, prompt: str | list[int], **kwargs) -> GenerationOutput:
        return await self._collect(self.stream_generate(prompt, **kwargs))

    # -- stats -----------------------------------------------------------------------

    def get_stats(self) -> dict[str, Any]:
        return {
            "engine_type": "splash",
            "splash_build": self._target.binary.label,
            "splash_version": self._target.binary.version,
            "model_name": self.model_name,
            "server": self._base_url,
            "log_path": str(self._log_path) if self._log_path else None,
            "running": self._process is not None and self._process.poll() is None,
            "requests": self._requests,
            "active_requests": self._active,
            "memory_budget_bytes": self.reserved_bytes(),
            "process_memory_bytes": self.process_memory_bytes(),
        }

    def get_cache_stats(self) -> dict[str, Any] | None:
        return None

    def get_runtime_cache_stats(self) -> dict[str, Any] | None:
        """Splash's cache counters in the shape the cache dashboard reads.

        Mapped from the last /status snapshot: prefix hits and cold misses,
        KV pages holding cached prefixes, and the disk tier. oMLX's hot-cache
        columns stay 0; that budget is oMLX's own.
        """
        if self._status is None:
            return None
        kv, state, disk, cache = (
            self._status.get(key) or {} for key in ("kv", "state", "disk", "cache")
        )
        block_size = int(kv.get("block_tokens") or 0)
        hits = int(cache.get("hits", 0))
        misses = int(cache.get("cold_misses", 0))
        evictions = int(state.get("evictions", 0))
        restores = int(disk.get("kv_restores", 0))
        demotions = int(disk.get("kv_demotions", 0))
        used = int(disk.get("used_bytes", 0))
        return {
            "block_size": block_size,
            "indexed_blocks": int(kv.get("pages_cache", 0)),
            "ssd_cache": {
                "num_files": 1 if used else 0,
                "total_size_bytes": used,
                "max_size_bytes": int(disk.get("capacity_bytes", 0)),
                "hits": hits,
                "misses": misses,
                "evictions": evictions,
                "loads": restores,
                "saves": demotions,
            },
            "prefix_cache": {"block_size": block_size},
            "cache_rates": {
                "cumulative": {
                    "prefix_hits": hits,
                    "prefix_misses": misses,
                    "evictions": evictions,
                    "ssd_disk_loads": restores,
                    "ssd_saves": demotions,
                }
            },
            "splash_cache": {
                "reused_tokens": int(cache.get("reused_tokens", 0)),
                "kv_hit_tokens": int(cache.get("kv_hit_tokens", 0)),
                "kv_disk_hit_tokens": int(cache.get("kv_disk_hit_tokens", 0)),
                "state_entries": int(state.get("entries", 0)),
                "state_bytes": int(state.get("bytes", 0)),
            },
        }

    # -- benchmark and memory --------------------------------------------------------

    def benchmark_endpoint(self) -> dict[str, Any]:
        """Splash's own API, for the admin benchmark's chat-endpoint path.

        Thinking is off so the benchmark measures plain prefill and decode, and
        EOS is ignored so each test decodes its full token budget.
        """
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("Splash engine is not started")
        return {
            "base_url": f"{self._base_url}/v1",
            "api_key": self._api_key,
            "model": self._repo_id,
            "extra_body": {"reasoning_effort": "none", "ignore_eos": True},
        }

    def reserved_bytes(self) -> int:
        """The Metal budget Splash planned at start, which it may grow into."""
        budget = ((self._status or {}).get("memory_plan") or {}).get("budget") or {}
        return int(budget.get("hard_budget_bytes") or 0)

    def budget_for_context(self, context: int) -> int | None:
        """The budget that keeps ``context`` tokens of KV in memory, or None when
        the planned budget already does."""
        budget = ((self._status or {}).get("memory_plan") or {}).get("budget") or {}
        bounds = budget.get("context_bounds") or {}
        tokens = min(context, bounds.get("window", 0))
        if bounds.get("resident", 0) >= tokens:
            return None
        extent_pages = budget["kv_extent_pages"]
        extent_tokens = extent_pages * budget["kv_page_tokens"]
        extent_bytes = budget["kv_extent_bytes"]
        extent_bytes += extent_tokens * _LOOKUP_INDEX_BYTES_PER_TOKEN
        extents = -(-(tokens + _KV_SLOTS_PAST_CONTEXT) // extent_tokens)
        missing = extents - budget["kv_capacity_pages"] // extent_pages
        return budget["hard_budget_bytes"] + missing * extent_bytes

    async def restart(self, max_memory_bytes: int) -> None:
        await self.stop()
        self._options = replace(self._options, max_memory_bytes=max_memory_bytes)
        await self.start()

    def _group_pids(self) -> list[int]:
        if self._process is None or self._process.poll() is not None:
            return []
        return list_process_group_pids(self._process.pid)

    def _weights_bytes(self) -> int:
        if self._weights_size is None:
            self._weights_size = _weight_bytes(
                self._path, self._target.binary.version, self._options.language_only
            )
        return self._weights_size

    def _reported_memory(self, key: str) -> int:
        # Splash's own Metal accounting, which includes the weight images.
        memory = (self._status or {}).get("memory_actual") or {}
        return int(memory.get(key, 0))

    def process_memory_bytes(self) -> int:
        """Memory the running Splash holds.

        Splash keeps its weights in Metal buffers that the process footprint
        may not charge in full. The Metal memory Splash reports covers them;
        before the first status snapshot, the weights' size on disk stands in,
        up to the budget: a model that streams from the SSD can be larger.
        """
        pids = self._group_pids()
        if not pids:
            return 0
        footprint = sum(get_phys_footprint(pid) for pid in pids)
        floor = self._reported_memory("current_bytes")
        if not floor:
            floor = self._weights_bytes()
            floor = min(floor, self._options.max_memory_bytes or floor)
        return max(footprint, floor)

    def _count_tokens(self, text: str) -> int:
        # Splash streams several tokens per chunk (speculative decoding), so
        # count the text rather than the chunks.
        if not text or self._tokenizer is None:
            return 1
        return max(1, len(self._tokenizer.encode(text, add_special_tokens=False)))

    def get_live_requests(self) -> dict[str, list[dict[str, Any]]]:
        """Rows for the admin dashboard's active-models card.

        The same prefilling/generating rows scheduler-backed engines produce,
        built from Splash's prompt_progress chunks and the streamed tokens.
        """
        now = time.monotonic()
        live = list(self._live.items())
        return {
            "prefilling": [
                req.prefill_row(rid, now)
                for rid, req in live
                if req.first_token_at is None
            ],
            "generating": [
                req.generating_row(rid, now)
                for rid, req in live
                if req.first_token_at is not None
            ],
        }
