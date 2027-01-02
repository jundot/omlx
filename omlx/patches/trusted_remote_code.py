# SPDX-License-Identifier: Apache-2.0
"""Let transformers load tokenizer and processor code pinned by sha256.

With Trust Remote Code off, ``AutoTokenizer`` and ``AutoProcessor`` still load
``auto_map`` code from a local folder that holds a file pinned in
``TRUSTED_REMOTE_CODE``. During that load transformers may only import modules
of that folder whose bytes hash to a pinned key. A custom MLX ``model_file``
still needs the per-model setting.
"""

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from transformers import AutoProcessor, AutoTokenizer, dynamic_module_utils

logger = logging.getLogger(__name__)

TRUSTED_REMOTE_CODE = {
    "5c39c60c316d48c35b87839831ed11ac2f7cdce9370faef5bb55c455bbe57e96": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/tokenization_qwen4.py"
    ),
    "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18": (
        "Qwen/Qwen4-35B-A3B@e4636e21/tokenization_qwen4.py"
    ),
    "e0c51e62841fe03a8b064d8057f0af17e8645c4329398ac40698d9778de65e70": (
        "unsloth/Qwen4-35B-A3B-MLX-4bit@72f35932/tokenization_qwen4.py"
    ),
    "87779bb0f88dae1a3be428138ca02ea7d4b827fcd41005f1c24a12eac927fd32": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/encoding_qwen4.py"
    ),
    "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7": (
        "Qwen/Qwen4-35B-A3B@66faf226/encoding_qwen4.py"
    ),
    "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/processing_qwen4.py"
    ),
    "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/qwen4_detector.py"
    ),
    "832bd0276d3c9bfc46d0c988553d5ceaeaa53c1fc2f51db75a5ea3c622a31a21": (
        "Agnes-AI/Agnes-3.1-Flash@1dee682a/tokenization_agnes_moe.py"
    ),
    "f42b05e29a6c1ad5153113f0106a7aecdff0c29adacb59a1a1550042a5801d27": (
        "Agnes-AI/Agnes-3.1-Flash@1dee682a/encoding_agnes_moe.py"
    ),
    "50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/tokenization_ernie.py"
    ),
    "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/encoding_ernie.py"
    ),
    "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/decoding_ernie.py"
    ),
}

_pinned_folder: ContextVar[Path | None] = ContextVar(
    "omlx_pinned_remote_code_folder", default=None
)
_unpinned_code_blocked: ContextVar[bool] = ContextVar(
    "omlx_unpinned_remote_code_blocked", default=False
)
_get_cached_module_file = dynamic_module_utils.get_cached_module_file
_get_imports = dynamic_module_utils.get_imports


@contextmanager
def remote_code_trust(trust_remote_code: bool) -> Iterator[None]:
    """Refuse unpinned code unless trusted, even if a dependency asks for it."""
    token = _unpinned_code_blocked.set(not trust_remote_code)
    try:
        yield
    finally:
        _unpinned_code_blocked.reset(token)


def _is_pinned(file) -> bool:
    return hashlib.sha256(Path(file).read_bytes()).hexdigest() in TRUSTED_REMOTE_CODE


# transformers: check_imports also requires imports made inside functions.
def _get_checked_imports(filename) -> list[str]:
    return [] if _is_pinned(filename) else _get_imports(filename)


def _pinned_loader(from_pretrained):
    def load(
        cls, pretrained_model_name_or_path, *args, trust_remote_code=None, **kwargs
    ):
        if _unpinned_code_blocked.get():
            trust_remote_code = False
        folder = Path(pretrained_model_name_or_path)
        if trust_remote_code or not any(
            file.is_file() and _is_pinned(file) for file in folder.rglob("*.py")
        ):
            return from_pretrained.__func__(
                cls,
                pretrained_model_name_or_path,
                *args,
                trust_remote_code=trust_remote_code,
                **kwargs,
            )
        logger.info("Loading sha256-pinned code from %s", folder)
        token = _pinned_folder.set(folder.resolve())
        try:
            return from_pretrained.__func__(
                cls,
                pretrained_model_name_or_path,
                *args,
                trust_remote_code=True,
                **kwargs,
            )
        finally:
            _pinned_folder.reset(token)

    return classmethod(load)


def _get_pinned_module_file(
    pretrained_model_name_or_path, module_file, *args, **kwargs
):
    folder = _pinned_folder.get()
    if folder is None and not _unpinned_code_blocked.get():
        return _get_cached_module_file(
            pretrained_model_name_or_path, module_file, *args, **kwargs
        )
    if Path(pretrained_model_name_or_path).resolve() == folder:
        module = _get_cached_module_file(
            pretrained_model_name_or_path, module_file, *args, **kwargs
        )
        path = Path(dynamic_module_utils.HF_MODULES_CACHE) / module
        imported = [path, *dynamic_module_utils.get_relative_import_files(path)]
        if all(_is_pinned(file) for file in imported):
            return module
    raise ValueError(
        f"This model loads {module_file} from {pretrained_model_name_or_path}, "
        "which oMLX has not pinned. Enable Trust Remote Code for this model to "
        "load it."
    )


def apply_trusted_remote_code_patch() -> None:
    dynamic_module_utils.get_cached_module_file = _get_pinned_module_file
    dynamic_module_utils.get_imports = _get_checked_imports
    for auto_class in (AutoTokenizer, AutoProcessor):
        auto_class.from_pretrained = _pinned_loader(auto_class.from_pretrained)
