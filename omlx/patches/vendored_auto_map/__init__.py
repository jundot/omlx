# SPDX-License-Identifier: Apache-2.0
"""Resolve tokenizers and processors vendored by oMLX instead of executing
custom code from a model repository.

A repository whose ``tokenizer_config.json`` or ``preprocessor_config.json``
declares ``auto_map`` ships Python that transformers executes through
``get_class_from_dynamic_module`` when ``trust_remote_code`` is on, and the
model is rejected when it is off. oMLX vendors reviewed copies of such
modules under this package. ``apply_vendored_auto_map_patch`` registers the
vendored classes under the model type they belong to, so the auto classes
resolve them as local code: the repository's own Python is never imported,
and ``trust_remote_code=False`` still rejects every model without a vendored
match.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REGISTRY_DIR = Path(__file__).parent / "registry"
_APPLIED = False


def _load_registries() -> dict[str, dict[str, Any]]:
    """Load every per-model registry file, keyed by ``model_type``.

    Each file under ``registry/`` describes one model type: its vendored
    modules (with sha256 pins), source repo and revision, and the tokenizer
    and processor classes to register. Unreadable files are skipped so one
    malformed entry cannot break the whole registry.
    """
    registries: dict[str, dict[str, Any]] = {}
    for path in sorted(_REGISTRY_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            logger.warning("Skipping unreadable registry file %s", path.name)
            continue
        model_type = data.get("model_type")
        if not (isinstance(model_type, str) and model_type):
            logger.warning("Registry file %s has no model_type", path.name)
            continue
        if model_type in registries:
            logger.warning(
                "Registry file %s duplicates model_type %s; ignoring",
                path.name,
                model_type,
            )
            continue
        modules = data.get("modules")
        if not isinstance(modules, dict) or not modules:
            logger.warning("Registry file %s has no modules; ignoring", path.name)
            continue
        valid_modules = {}
        for module_file, entry in modules.items():
            if not isinstance(entry, dict) or not entry.get("module") or not entry.get(
                "sha256"
            ):
                logger.warning(
                    "Registry file %s has an invalid entry for %s; ignoring",
                    path.name,
                    module_file,
                )
                continue
            valid_modules[module_file] = entry
        if not valid_modules:
            logger.warning("Registry file %s has no valid modules; ignoring", path.name)
            continue
        registries[model_type] = {**data, "modules": valid_modules}
    return registries


def _module_source(module_name: str) -> bytes:
    """Read a vendored module's source bytes without importing it.

    Importing first would execute the file's top-level code before any hash
    check could reject it, so the bytes are read and pinned-checked before
    ``importlib`` ever sees the module.
    """
    spec = importlib.util.find_spec(module_name)
    if spec is None or not spec.origin:
        raise ImportError(f"{module_name} has no source file")
    return Path(spec.origin).read_bytes()


def _check_registry_hashes(
    registry: dict[str, Any],
) -> bool:
    """Verify every module of one registry entry before any of it is imported.

    A registry's modules import each other (``tokenization_qwen4`` pulls in
    ``encoding_qwen4`` transitively), so a drifted pin on any single file
    disqualifies the whole entry: importing one verified module would still
    execute an unverified one.
    """
    for module_file, entry in registry.get("modules", {}).items():
        try:
            source = _module_source(entry["module"])
        except (ImportError, OSError) as exc:
            logger.warning("Vendored module %s unreadable: %s", entry["module"], exc)
            return False
        if hashlib.sha256(source).hexdigest() != entry["sha256"]:
            logger.warning(
                "Vendored module %s no longer matches its recorded hash; "
                "falling back to the repository's own code",
                entry["module"],
            )
            return False
    return True


def _resolve(
    reference: str, registries: dict[str, dict[str, Any]]
) -> type | None:
    """Return the vendored class ``reference`` names, or None.

    ``reference`` is transformers' ``class_reference``, e.g.
    ``tokenization_qwen4.Qwen4Tokenizer`` or ``repo--other--file.Class``.
    The whole registry entry must hash-verify (see ``_check_registry_hashes``)
    **before** anything is imported, so a drifted or tampered file never
    executes; the model then falls through to transformers' own gate instead.
    """
    module_file, _, class_name = reference.rpartition(".")
    if not module_file or not class_name:
        return None
    # transformers splits a cross-repo reference as "repo--class_reference";
    # only the part after the last "--" names a file in the target repo.
    module_file = module_file.rpartition("--")[2]
    for registry in registries.values():
        entry = registry.get("modules", {}).get(module_file + ".py")
        if entry is None:
            continue
        if not _check_registry_hashes(registry):
            return None
        module = importlib.import_module(entry["module"])
        cls = getattr(module, class_name, None)
        if cls is None:
            logger.warning(
                "Vendored class %s not found in %s; falling back to the "
                "repository's own code",
                class_name,
                entry["module"],
            )
            return None
        return cls
    return None


def apply_vendored_auto_map_patch() -> bool:
    """Register vendored tokenizer and processor classes as local code.

    Registration is what keeps transformers from treating the repository's
    ``auto_map`` as remote code: with the class registered under the model
    type, ``AutoTokenizer``/``AutoProcessor`` resolve it locally and never
    reach ``get_class_from_dynamic_module``.
    """
    global _APPLIED
    if _APPLIED:
        return False

    try:
        from transformers import PreTrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        from transformers.models.auto.processing_auto import PROCESSOR_MAPPING
        from transformers.models.auto.tokenization_auto import (
            REGISTERED_TOKENIZER_CLASSES,
        )
    except ImportError:
        logger.debug("transformers not importable - auto-map patch skipped")
        return False
    except Exception as exc:
        # transformers moved or renamed one of the internals this patch
        # registers through; degrade to the remote-code gate rather than
        # failing the model load.
        logger.warning(
            "Vendored auto_map patch unavailable on this transformers version "
            "(%s); falling back to the repository's own code",
            exc,
        )
        return False

    registries = _load_registries()
    for model_type, registry in registries.items():
        # Register under both the base and the _text-suffixed name: model
        # loading dispatches on model_type after stripsuffix("_text"), but a
        # checkpoint may declare either spelling, and PROCESSOR_MAPPING is
        # keyed by the declared type.
        for registered_type in (model_type, f"{model_type}_text"):
            # Reuse the config transformers ships natively for the type when
            # it has one; only unknown types get the minimal stub. Overwriting
            # a native config would shadow the real class (and its kwargs).
            if registered_type in CONFIG_MAPPING:
                config_class = CONFIG_MAPPING[registered_type]
            else:
                config_class = type(
                    f"{registered_type}_config",
                    (PreTrainedConfig,),
                    {"model_type": registered_type},
                )
                # CONFIG_MAPPING is keyed by the model_type string, not the
                # class; AutoConfig looks the type up by name.
                CONFIG_MAPPING.register(registered_type, config_class, exist_ok=True)
            for entry in registry.get("tokenizers", []):
                cls = _resolve(entry["class_reference"], registries)
                if cls is not None:
                    REGISTERED_TOKENIZER_CLASSES[cls.__name__] = cls
            for entry in registry.get("processors", []):
                cls = _resolve(entry["class_reference"], registries)
                if cls is not None:
                    PROCESSOR_MAPPING.register(config_class, cls, exist_ok=True)
        logger.info("Registered vendored classes for model type %s", model_type)

    _APPLIED = True
    logger.info("Vendored auto_map registry patch applied")
    return True


def is_applied() -> bool:
    return _APPLIED


__all__ = [
    "apply_vendored_auto_map_patch",
    "is_applied",
]
