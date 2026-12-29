# SPDX-License-Identifier: Apache-2.0
"""oQ Quantization task manager for the admin panel.

Manages quantization tasks with progress tracking, following the same pattern
as hf_downloader.py (DownloadTask / HFDownloader).
"""

import asyncio
import enum
import fcntl
import gc
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

try:
    import mlx.core as mx

    from ..oqh import targets as oqh_targets
    from ..patches.inkling2.dspark import bundled_inkling2_dspark_path

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from .. import __version__
from ..model_discovery import (
    _decode_hf_cache_model_id,
    _has_vision_subconfig,
    model_directory_access_error,
)
from ..model_settings import is_qwen4_exp_model_type
from ..oq import source_config
from ..oqh import format as oqh_format
from ..patches.bailing_moe_v3_vl import MODEL_TYPE as LING_VL_MODEL_TYPE
from ..utils.proc_memory import release_free_malloc_memory

logger = logging.getLogger(__name__)


class _QuantCancelled(Exception):
    """Raised in the worker when its task has been cancelled."""

    pass


class QuantStatus(str, enum.Enum):
    """Status of a quantization task."""

    PENDING = "pending"
    LOADING = "loading"
    QUANTIZING = "quantizing"
    SAVING = "saving"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ACTIVE_STATUSES = {
    QuantStatus.PENDING,
    QuantStatus.LOADING,
    QuantStatus.QUANTIZING,
    QuantStatus.SAVING,
}
_LING_OQH_JOURNAL = ".ling-oqh.json"


@dataclass
class QuantTask:
    """Represents a single oQ quantization task."""

    task_id: str
    model_name: str
    model_path: str
    oq_level: float
    output_name: str
    output_path: str
    status: QuantStatus = QuantStatus.PENDING
    progress: float = 0.0
    phase: str = ""
    progress_detail: str = ""
    progress_meta: dict = field(default_factory=dict)
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    source_size: int = 0
    output_size: int = 0
    group_size: int = 64
    sensitivity_model_path: str = ""
    text_only: bool = False
    dtype: str = "bfloat16"
    preserve_mtp: bool = False
    auto_proxy_sensitivity: bool = True
    enhanced: bool = False
    imatrix_cache_path: str = ""
    imatrix_reuse_cache: bool = True
    imatrix_strict: bool = False
    imatrix_num_samples: int = 128
    imatrix_seq_length: int = 512
    mtp_assistant_model_path: str = ""
    preserve_ngram_table: bool = False
    hadamard: bool = False
    search_helpers: tuple[str, ...] = ()
    trust_remote_code: bool = False
    _ling_oqh: bool = field(default=False, init=False, repr=False)
    _published: bool = field(default=False, init=False, repr=False)
    _working_output: Path | None = field(default=None, init=False, repr=False)

    @property
    def variant(self) -> str:
        return "h" if self.hadamard else ("e" if self.enhanced else "")

    def to_dict(self) -> dict:
        """Serialize task to JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "oq_level": self.oq_level,
            "output_name": self.output_name,
            "output_path": self.output_path,
            "status": self.status.value,
            "progress": round(self.progress, 1),
            "phase": self.phase,
            "progress_detail": self.progress_detail,
            "progress_meta": self.progress_meta,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "source_size": self.source_size,
            "output_size": self.output_size,
            "dtype": self.dtype,
            "enhanced": self.enhanced,
            "hadamard": self.hadamard,
            "imatrix_cache_path": self.imatrix_cache_path,
        }


def _dir_size(path: Path) -> int:
    """Get total size of files in a directory."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"


def _safetensors_size(path: Path) -> int:
    """Return the source weight size supported by the streaming quantizer."""
    return sum(file.stat().st_size for file in path.glob("*.safetensors"))


def _has_source_config(path: Path) -> bool:
    return (path / "config.json").exists() or (path / "params.json").exists()


def _source_model_names(source: Path) -> tuple[str, str]:
    """Return the display name and path-safe output base for a source model."""
    if source.parent.name == "snapshots":
        decoded = _decode_hf_cache_model_id(source.parent.parent)
        if decoded is not None:
            _, source_repo_id = decoded
            # Output base is the bare repo name from the canonical "org/repo"
            # ID. The route-safe model_id keeps the double-dash org separator,
            # which huggingface_hub rejects in repo_id ("Cannot have -- or ..
            # in repo_id").
            repo_name = source_repo_id.split("/", 1)[-1]
            return source_repo_id, repo_name
    return source.name, source.name


def _is_ling_oqh_source(config: dict) -> bool:
    if oqh_targets.scheme_for(config) is not oqh_targets.LING33:
        return False
    if oqh_format.is_oqh_config(config):
        return False
    for section in (config, config["text_config"]):
        if "quantization" in section:
            return False
        encoding = section.get("quantization_config")
        if encoding is not None and not (
            isinstance(encoding, dict)
            and encoding.get("quant_method") == "fp8"
            and encoding.get("weight_block_size") == [128, 128]
            and "routed_experts_quant_method" not in encoding
        ):
            return False
    return True


def _can_resume_ling_oqh(output: Path) -> bool:
    try:
        info = output.lstat()
        # The writer verifies journal identity and shard receipts under its lock.
        return (
            stat.S_ISDIR(info.st_mode)
            and info.st_uid == os.getuid()
            and not info.st_mode & 0o022
            and not os.path.lexists(output / "config.json")
            and not os.path.lexists(output / "params.json")
            and stat.S_ISREG((output / _LING_OQH_JOURNAL).lstat().st_mode)
        )
    except OSError:
        return False


def _publish_new_output(staged: Path, output: Path) -> None:
    # mkdir is exclusive even for an empty directory or a dangling symlink.
    # Replace only this empty reservation, never an existing model directory.
    output.mkdir(mode=0o700)
    reservation = output.lstat()
    try:
        staged.rename(output)
    except OSError:
        try:
            current = output.lstat()
            if os.path.samestat(reservation, current):
                output.rmdir()
        except OSError:
            logger.warning("Could not release empty oQ output reservation: %s", output)
        raise


_CHECKPOINT_SHARD = re.compile(r"model-[0-9]{5,}-of-PLACEHOLDER\.safetensors")


def _can_retry_legacy_oqh(output: Path) -> bool:
    if (
        output.is_symlink() or not output.is_dir()
        or os.path.lexists(output / "config.json")
        or os.path.lexists(output / "params.json")
        or any(output.glob(".ling-*"))
    ):
        return False
    for shard in output.glob("model-*-of-PLACEHOLDER.safetensors"):
        if not _CHECKPOINT_SHARD.fullmatch(shard.name):
            continue
        try:
            with os.fdopen(os.open(shard, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                info = os.fstat(f.fileno())
                if stat.S_ISREG(info.st_mode):
                    size = int.from_bytes(f.read(8), "little")
                    if 2 <= size <= info.st_size - 8 and f.read(1) == b"{":
                        return True
        except OSError:
            continue
    return False


def _input_stamp(info: os.stat_result) -> tuple:
    if not stat.S_ISREG(info.st_mode):
        raise OSError("Expected a regular oQ input file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _file_digest(
    path: Path, stamp: tuple, check_cancel: Callable[[], None], *, copy_to: Path | None = None,
) -> str:
    flags = os.O_RDONLY | os.O_NONBLOCK | (os.O_NOFOLLOW if copy_to else 0)
    with (
        os.fdopen(os.open(path, flags), "rb") as f,
        copy_to.open("xb") if copy_to else nullcontext() as copy,
    ):
        if _input_stamp(os.fstat(f.fileno())) == stamp:
            digest = hashlib.sha256()
            while block := f.read(4 << 20):
                check_cancel()
                digest.update(block)
                if copy is not None:
                    copy.write(block)
            if _input_stamp(path.stat()) == stamp:
                return digest.hexdigest()
    raise RuntimeError(f"oQ input changed while reading {path}")


class _OqhCheckpoint:
    def __init__(self, task: QuantTask, output: Path, check_cancel: Callable[[], None]):
        self.task = task
        self.output = output
        self.check_cancel = check_cancel
        self.inputs = None
        self.cache_stamp = None
        self.fd = None
        self.receipts: dict[str, str] = {}
        self.root: Path | None = None

    def _snapshot(self) -> dict[str, tuple]:
        def onerror(error: OSError):
            raise error

        corpora = Path(__file__).resolve().parents[1]
        files = {
            str(path): _input_stamp(path.stat()) for path in corpora.glob("oq*_calibration_data.json")
        }
        for name in (self.task.model_path, self.task.sensitivity_model_path,
                     self.task.mtp_assistant_model_path):
            if not name:
                continue
            root = Path(name).resolve(strict=True)
            if not root.is_dir() or self.output.parent.resolve().is_relative_to(root):
                raise OSError(f"Cannot identify checkpoint inputs at {root}")
            for base, dirs, entries in os.walk(root, onerror=onerror):
                if any((Path(base) / directory).is_symlink() for directory in dirs):
                    raise OSError(f"Cannot identify checkpoint directory links under {base}")
                for entry in entries:
                    path = Path(base) / entry
                    files[str(path)] = _input_stamp(path.stat())
        return files

    def __enter__(self):
        try:
            self.inputs = self._snapshot()
            self.digests = {path: _file_digest(Path(path), stamp, self.check_cancel)
                            for path, stamp in self.inputs.items()}
        except OSError as error:
            self.inputs = None
            logger.info("oQh checkpointing unavailable: %s", error)
        return self

    def check_inputs(self) -> None:
        if self.inputs is not None and self._snapshot() != self.inputs:
            raise RuntimeError("oQh inputs changed during conversion")
        if self.cache_stamp is not None:
            cache = Path(self.task.imatrix_cache_path)
            if _input_stamp(cache.stat()) != self.cache_stamp:
                raise RuntimeError("oQh imatrix changed during conversion")

    def open(self, staged: Path, first: int, quantization: dict, plan: dict,
             shapes: dict, streamed: bool) -> Callable[[Path], None] | None:
        if self.inputs is None:
            return None
        self.check_inputs()
        task = self.task
        cache = Path(task.imatrix_cache_path)
        cache_digest = None
        if cache.is_file():
            self.cache_stamp = _input_stamp(cache.stat())
            cache_digest = _file_digest(cache, self.cache_stamp, self.check_cancel)
        identity = hashlib.sha256(json.dumps([
            1, __version__, mx.__version__, str(self.output.resolve()),
            self.inputs, self.digests, cache_digest, first, quantization, plan, shapes, streamed,
            task.model_path, task.oq_level, task.group_size, task.text_only,
            task.sensitivity_model_path, task.dtype, task.preserve_mtp,
            task.auto_proxy_sensitivity, task.imatrix_cache_path, task.imatrix_reuse_cache,
            task.imatrix_strict, task.imatrix_num_samples, task.imatrix_seq_length,
            task.mtp_assistant_model_path, task.preserve_ngram_table, task.search_helpers,
        ], sort_keys=True).encode()).hexdigest()
        root = self.output.parent / f".oq-checkpoints-{identity}"
        installing = False
        try:
            root.mkdir(mode=0o700, exist_ok=True)
            self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(self.fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError("Checkpoint directory is not private")
            journal = root / "receipts.json"
            if not any(root.iterdir()):
                self.root = root
                self._write_receipts()
                parent_fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parent_fd)
                finally:
                    os.close(parent_fd)
                return self.save
            with os.fdopen(os.open(journal, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
                _input_stamp(os.fstat(f.fileno()))
                manifest = json.load(f)
            if not isinstance(manifest, dict) or manifest.get("identity") != identity:
                raise ValueError("Checkpoint identity did not match")
            receipts = manifest.get("shards")
            if not isinstance(receipts, dict) or any(
                not _CHECKPOINT_SHARD.fullmatch(name)
                or int(name.split("-")[1]) <= first
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                for name, digest in receipts.items()
            ):
                raise ValueError("Invalid oQh checkpoint receipts")
            if {p.name for p in root.iterdir()} != {*receipts, journal.name}:
                raise ValueError("Unidentified files in oQh checkpoint")
            if sorted(int(name.split("-")[1]) for name in receipts) != list(
                range(first + 1, first + len(receipts) + 1)
            ):
                raise ValueError("Invalid oQh checkpoint shard sequence")
            with tempfile.TemporaryDirectory(dir=staged) as transfer:
                for name, digest in receipts.items():
                    source = root / name
                    actual = _file_digest(
                        source, _input_stamp(source.lstat()), self.check_cancel,
                        copy_to=Path(transfer) / name,
                    )
                    if actual != digest:
                        raise ValueError(f"oQh checkpoint digest mismatch: {name}")
                installing = True
                for name in receipts:
                    os.link(Path(transfer) / name, staged / name)
            self.receipts = receipts
            self.root = root
            return self.save
        except (OSError, ValueError) as error:
            if installing:
                raise RuntimeError("Could not stage verified oQh shards") from error
            logger.warning("Starting oQh fresh; checkpoint %s not reusable: %s", root, error)
            self.root = None
            return None

    def _write_receipts(self) -> None:
        root = self.root
        identity = root.name.removeprefix(".oq-checkpoints-")
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            json.dump({"identity": identity, "shards": self.receipts}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, root / "receipts.json")
        os.fsync(self.fd)

    def save(self, shard: Path) -> None:
        self.check_inputs()
        if not os.path.samestat(os.fstat(self.fd), self.root.lstat()):
            raise RuntimeError("oQh checkpoint directory changed")
        digest = _file_digest(shard, _input_stamp(shard.stat()), self.check_cancel)
        with shard.open("rb+") as f:
            os.fsync(f.fileno())
        os.link(shard, self.root / shard.name)
        self.receipts[shard.name] = digest
        self._write_receipts()

    def __exit__(self, *_):
        try:
            if self.task._published and self.root is not None:
                if not os.path.samestat(os.fstat(self.fd), self.root.lstat()):
                    raise OSError("oQh checkpoint directory changed")
                for name in self.receipts:
                    (self.root / name).unlink()
                (self.root / "receipts.json").unlink()
                self.root.rmdir()
        except OSError:
            logger.warning("Could not remove the completed oQh checkpoint %s", self.root)
        finally:
            if self.fd is not None:
                os.close(self.fd)


class OQManager:
    """Manages oQ quantization tasks with async execution and progress tracking.

    Follows the same pattern as HFDownloader: semaphore-guarded sequential
    execution, polling-based progress, cooperative cancellation.
    """

    def __init__(
        self,
        model_dirs: list[str],
        on_complete: Optional[Callable] = None,
    ):
        self._model_dirs = [Path(d) for d in model_dirs]
        self._output_dir = self._model_dirs[0] if self._model_dirs else Path(".")
        self._tasks: dict[str, QuantTask] = {}
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._progress_tasks: dict[str, asyncio.Task] = {}
        self._on_complete = on_complete
        self._cancelled: set[str] = set()
        self._publication_lock = Lock()
        self._quant_sem = asyncio.Semaphore(1)

    def update_model_dirs(self, model_dirs: list[str]) -> None:
        """Update model directory paths."""
        self._model_dirs = [Path(d) for d in model_dirs]
        if self._model_dirs:
            self._output_dir = self._model_dirs[0]

    async def list_quantizable_models(self) -> tuple[list[dict], list[dict]]:
        """Scan all model dirs. Returns (source_models, all_models)."""

        def _scan() -> tuple[list[dict], list[dict]]:
            from ..model_discovery import (
                _is_readable_dir,
                _iter_model_container_entries,
                _resolve_hf_cache_entry,
            )
            from ..oq import estimate_memory, keeps_bundled_draft, validate_quantizable
            from ..utils.model_loading import (
                _checkpoint_has_mtp_weights,
                _has_mtp_heads,
            )

            source_models = []
            all_models = []
            seen: set[str] = set()

            for model_dir in self._model_dirs:
                if model_directory_access_error(model_dir) is not None:
                    continue
                # Hidden entries (.Trashes, .Spotlight-V100, ...) can be
                # unreadable without Full Disk Access; skip them like
                # discover_models does so one entry can't fail the whole scan.
                for subdir in _iter_model_container_entries(model_dir, "model directory"):
                    if not _is_readable_dir(
                        subdir, "model entry"
                    ) or subdir.name.startswith("."):
                        continue
                    candidates = []
                    if _has_source_config(subdir):
                        candidates.append((subdir, subdir.name, None))
                    else:
                        # HF Hub cache entry: models--Org--Name/snapshots/<hash>/
                        hf_resolved = _resolve_hf_cache_entry(subdir)
                        if hf_resolved is not None:
                            candidates.append(
                                (
                                    hf_resolved.snapshot_path,
                                    hf_resolved.model_id,
                                    hf_resolved.source_repo_id,
                                )
                            )
                        else:
                            for child in _iter_model_container_entries(subdir, "model group"):
                                if child.name.startswith("."):
                                    continue
                                if _is_readable_dir(
                                    child, "model group entry"
                                ) and _has_source_config(child):
                                    candidates.append((child, child.name, None))

                    for path, display_name, source_repo_id in candidates:
                        if display_name in seen:
                            continue
                        seen.add(display_name)
                        try:
                            config = source_config(path)
                            size = _safetensors_size(path)
                            if size == 0:
                                continue
                            # Skip models without model_type — MLX needs it to
                            # resolve the model class, so quantizing them would
                            # produce an unloadable checkpoint.
                            mt = config.get("model_type", "") or config.get(
                                "text_config", {}
                            ).get("model_type", "")
                            if not mt:
                                continue
                            tc = config.get("text_config", {})
                            is_v41 = config.get("model_type") == "deepseek_v41"
                            is_ling = config.get("model_type") == LING_VL_MODEL_TYPE
                            ling_oqh = is_ling and _is_ling_oqh_source(config)
                            ling_oqh_output = is_ling and oqh_format.is_oqh_config(config)
                            has_mtp = _has_mtp_heads(
                                config
                            ) and _checkpoint_has_mtp_weights(path)
                            info = {
                                "name": display_name,
                                "path": str(path),
                                "source_repo_id": source_repo_id,
                                "size": size,
                                "size_formatted": _format_size(size),
                                "model_type": config.get("model_type", "")
                                or tc.get("model_type", ""),
                                "is_quantized": "quantization" in config
                                or "omlx_deepseek_v41" in config
                                or ling_oqh_output,
                                # Treat vision_config / vit_config / mm_vision_tower as VLM
                                # evidence (Molmo / Molmo2 use vit_config; FastVLM uses
                                # mm_vision_tower). Same predicate as model_discovery.
                                "is_vlm": _has_vision_subconfig(config),
                                "has_mtp_heads": has_mtp,
                                "has_bundled_dspark": keeps_bundled_draft(path)
                                if ling_oqh
                                else bundled_inkling2_dspark_path(path) is not None,
                                "oqh_supported": ling_oqh
                                if is_ling else oqh_targets.supports(config),
                                "oqh_max_level": getattr(
                                    oqh_targets.scheme_for(config), "max_level", None
                                ),
                                "hidden_size": tc.get("hidden_size")
                                or config.get("hidden_size")
                                or (tc.get("dim") if is_v41 else 0)
                                or 0,
                            }
                            all_models.append(info)
                            if not ling_oqh_output and (
                                ling_oqh or validate_quantizable(config)
                            ):
                                info_full = dict(info)
                                info_full["num_layers"] = config.get(
                                    "num_hidden_layers", 0
                                ) or tc.get("num_hidden_layers", 0)
                                info_full["num_experts"] = config.get(
                                    "num_local_experts", 0
                                )
                                if is_v41:
                                    info_full["num_layers"] = (
                                        info_full["num_layers"] or tc.get("n_layers", 0)
                                    )
                                    info_full["num_experts"] = tc.get("n_routed_experts", 0)
                                info_full["memory_streaming"] = estimate_memory(size)
                                source_models.append(info_full)
                        except Exception:
                            continue
            return source_models, all_models

        return await asyncio.to_thread(_scan)

    async def start_quantization(
        self,
        model_path: str,
        oq_level: float,
        group_size: int = 64,
        sensitivity_model_path: str = "",
        text_only: bool = False,
        dtype: str = "bfloat16",
        preserve_mtp: bool = False,
        auto_proxy_sensitivity: bool = True,
        enhanced: bool = False,
        imatrix_cache_path: str = "",
        imatrix_reuse_cache: bool = True,
        imatrix_strict: bool = False,
        imatrix_num_samples: int = 128,
        imatrix_seq_length: int = 512,
        mtp_assistant_model_path: str = "",
        preserve_ngram_table: bool = False,
        hadamard: bool = False,
        search_helpers: tuple[str, ...] = (),
        trust_remote_code: bool = False,
    ) -> QuantTask:
        """Start a quantization job.

        Args:
            model_path: Path to source model directory.
            oq_level: oQ level from OQ_LEVELS.
            dtype: Target fp dtype for non-quantized weights and quant
                scales/biases. "bfloat16" (default) or "float16".
            mtp_assistant_model_path: Optional checkpoint whose MTP head is
                merged into the output. A Gemma 4 assistant donor uses the
                assistant merge; any other donor grafts its native
                Qwen3.5/3.6 mtp.* head (same-geometry, same-tokenizer
                pairs only). Validated at submission.
            preserve_ngram_table: Keep DeepSeek V4.1 Engram tables in their
                original FP8 storage, or a Qwen4 checkpoint's n-gram PLE
                table at checkpoint precision, instead of quantizing them.
            search_helpers: Node ids of paired CUDA helpers that share the oQh
                trellis search.

        Returns:
            The created QuantTask.

        Raises:
            ValueError: On invalid inputs or output conflict.
        """
        from ..oq import (
            GEMMA4_ASSISTANT_TYPES,
            OQ_DTYPES,
            OQ_LEVELS,
            _validate_oq_dtype_for_model,
            _validate_v41_oq_settings,
            keeps_bundled_draft,
            resolve_output_name,
            validate_gemma4_assistant_pair,
            validate_mtp_donor_pair,
        )
        from ..utils.model_loading import _checkpoint_has_mtp_weights

        if oq_level not in OQ_LEVELS:
            raise ValueError(
                f"Invalid oQ level {oq_level}. Must be one of {sorted(OQ_LEVELS)}"
            )
        if dtype not in OQ_DTYPES:
            raise ValueError(f"Invalid dtype {dtype!r}. Must be one of {OQ_DTYPES}")

        source = Path(model_path)
        if not _has_source_config(source):
            raise ValueError(f"Model not found: {model_path}")

        config = source_config(source)
        ling_oqh = hadamard and config.get("model_type") == LING_VL_MODEL_TYPE
        if ling_oqh:
            if not _is_ling_oqh_source(config):
                raise ValueError(
                    "Ling oQh requires an original Ling 3.3 Flash BF16/block-FP8 source"
                )
            oqh_targets.ling33_bank_codes(oq_level)
            if group_size != 64 or dtype != "bfloat16":
                raise ValueError("Ling oQh requires KDA Q8/g64 and BF16 conversion")
            if (
                text_only or sensitivity_model_path or search_helpers
                or trust_remote_code or preserve_ngram_table
            ):
                raise ValueError("Ling oQh requires native original-weight streaming")
            if mtp_assistant_model_path:
                raise ValueError("Ling oQh does not support an MTP donor")
            if imatrix_cache_path or imatrix_strict:
                raise ValueError("Ling oQh does not use an imatrix cache")
            if type(imatrix_num_samples) is not int or imatrix_num_samples < 1:
                raise ValueError("Ling oQh imatrix_num_samples must be a positive integer")
            if type(imatrix_seq_length) is not int or imatrix_seq_length < 2:
                raise ValueError("Ling oQh imatrix_seq_length must be an integer >= 2")
        elif config.get("model_type") == "deepseek_v41":
            _validate_v41_oq_settings(oq_level, dtype, group_size)
        elif preserve_ngram_table and not is_qwen4_exp_model_type(
            config.get("model_type")
        ):
            raise ValueError(
                "Keeping the original Engram tables is only available for "
                "DeepSeek V4.1 and Qwen4 models"
            )
        _validate_oq_dtype_for_model(config, dtype)

        source_size = _safetensors_size(source)
        if source_size == 0:
            raise ValueError(f"No .safetensors files found in {model_path}")

        model_name, output_base_name = _source_model_names(source)

        if not ling_oqh and preserve_mtp and not _checkpoint_has_mtp_weights(source):
            logger.warning(
                "Preserve MTP requested for %s, but no mtp.* tensors were "
                "found in the checkpoint; disabling MTP preservation",
                model_name,
            )
            preserve_mtp = False

        if preserve_mtp and mtp_assistant_model_path:
            raise ValueError(
                "Choose either 'Preserve MTP weights' or 'Combine MTP head', "
                "not both"
            )
        if mtp_assistant_model_path:
            assistant = Path(mtp_assistant_model_path)
            if not assistant.exists() or not (assistant / "config.json").exists():
                raise ValueError(
                    f"Assistant model not found: {mtp_assistant_model_path}"
                )
            with open(assistant / "config.json") as f:
                assistant_config = json.load(f)
            if assistant_config.get("model_type") in GEMMA4_ASSISTANT_TYPES.values():
                validate_gemma4_assistant_pair(config, assistant_config)
            else:
                validate_mtp_donor_pair(source, assistant)
                if _checkpoint_has_mtp_weights(source):
                    logger.warning(
                        "Recipient %s ships its own MTP head; it will be "
                        "stripped and replaced by the donor head from %s",
                        model_name,
                        assistant.name,
                    )

        enhanced = enhanced or hadamard
        bundled_draft = (ling_oqh or not preserve_mtp) and keeps_bundled_draft(
            source, text_only=text_only
        )
        if ling_oqh and preserve_mtp and not bundled_draft:
            raise ValueError("Ling oQh: no valid bundled Ling DSpark draft to preserve")
        output_name = resolve_output_name(
            output_base_name,
            oq_level,
            dtype,
            preserve_mtp=preserve_mtp or bundled_draft,
            enhanced=enhanced,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=hadamard,
        )
        if mtp_assistant_model_path and not output_name.endswith("-mtp"):
            output_name += "-mtp"
        output_path = self._output_dir / output_name

        if hadamard and not ling_oqh and _can_retry_legacy_oqh(output_path):
            logger.info("Leaving unverified oQh shards untouched at %s", output_path)
            output_name += "-retry"
            output_path = self._output_dir / output_name

        if os.path.lexists(output_path) and not (
            ling_oqh and _can_resume_ling_oqh(output_path)
        ):
            raise ValueError(
                f"Output directory already exists: {output_path}. "
                "Move it aside or remove it explicitly before starting a new build."
            )

        # Check for duplicate active tasks (same level + dtype combo)
        for task in self._tasks.values():
            if (
                task.model_path == model_path
                and task.oq_level == oq_level
                and task.dtype == dtype
                and task.enhanced == enhanced
                and task.hadamard == hadamard
                and task.preserve_ngram_table == preserve_ngram_table
                and task.status in _ACTIVE_STATUSES
            ):
                raise ValueError(
                    f"Quantization for '{model_name}' at oQ{oq_level:g}"
                    f"{'h' if hadamard else ('e' if enhanced else '')} "
                    f"({dtype}) is already in progress"
                )
            if task.output_path == str(output_path) and (
                task.status in _ACTIVE_STATUSES or task.task_id in self._active_tasks
            ):
                raise ValueError(f"Another quantization is writing to {output_path}")

        if enhanced and not ling_oqh:
            if imatrix_num_samples < 1:
                raise ValueError("imatrix_num_samples must be >= 1")
            if imatrix_seq_length < 1:
                raise ValueError("imatrix_seq_length must be >= 1")
            if not imatrix_cache_path:
                digest = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:12]
                imatrix_cache_path = str(
                    self._output_dir
                    / ".oqe_imatrix"
                    / (
                        f"{output_base_name}-{digest}-s{int(imatrix_num_samples)}"
                        f"-l{int(imatrix_seq_length)}.npz"
                    )
                )

        task_id = str(uuid.uuid4())
        task = QuantTask(
            task_id=task_id,
            model_name=model_name,
            model_path=model_path,
            oq_level=oq_level,
            output_name=output_name,
            output_path=str(output_path),
            source_size=source_size,
            group_size=group_size,
            sensitivity_model_path=sensitivity_model_path,
            text_only=text_only,
            dtype=dtype,
            preserve_mtp=preserve_mtp,
            auto_proxy_sensitivity=auto_proxy_sensitivity,
            enhanced=enhanced,
            imatrix_cache_path=imatrix_cache_path,
            imatrix_reuse_cache=imatrix_reuse_cache,
            imatrix_strict=imatrix_strict,
            imatrix_num_samples=imatrix_num_samples,
            imatrix_seq_length=imatrix_seq_length,
            mtp_assistant_model_path=mtp_assistant_model_path,
            preserve_ngram_table=preserve_ngram_table,
            hadamard=hadamard,
            search_helpers=search_helpers,
            trust_remote_code=trust_remote_code,
        )
        task._ling_oqh = ling_oqh
        self._tasks[task_id] = task
        runner = asyncio.create_task(self._run_quantization(task_id))
        self._active_tasks[task_id] = runner
        runner.add_done_callback(lambda done: self._retire_cancelled_runner(task_id, done))

        logger.info(
            f"oQ quantization queued: {model_name} -> "
            f"oQ{oq_level:g}{task.variant} "
            f"(task_id={task_id})"
        )
        return task

    def _request_cancel(self, task: QuantTask) -> bool:
        if task.status not in _ACTIVE_STATUSES:
            return False
        with self._publication_lock:
            if task.status not in _ACTIVE_STATUSES or task._published:
                return False
            self._cancelled.add(task.task_id)
            task.phase = "Cancelling..."
            task.progress_detail = ""
            task.progress_meta = {}
        return True

    def _finish_cancellation(self, task: QuantTask) -> None:
        task.status = QuantStatus.CANCELLED
        task.phase = "Cancelled"
        task.completed_at = time.time()
        logger.info("oQ quantization cancelled: %s (task_id=%s)", task.model_name, task.task_id)

    def _retire_cancelled_runner(self, task_id: str, runner: asyncio.Task) -> None:
        # A task cancelled before its first instruction never runs its finally.
        if runner.cancelled() and self._active_tasks.get(task_id) is runner:
            self._finish_cancellation(self._tasks[task_id])
            self._cancelled.discard(task_id)
            self._active_tasks.pop(task_id)

    async def cancel_quantization(self, task_id: str) -> bool:
        """Cancel a queued task immediately or wait for its writer to drain."""
        task = self._tasks.get(task_id)
        if task is None:
            return False

        # The runner leaves PENDING before submitting an executor, without yielding.
        active_task = self._active_tasks.get(task_id)
        if task.status is QuantStatus.PENDING:
            if active_task is not None:
                active_task.cancel()
                self._active_tasks.pop(task_id)
            self._finish_cancellation(task)
            return True

        if not self._request_cancel(task):
            return False
        progress_task = self._progress_tasks.pop(task_id, None)
        if progress_task and not progress_task.done():
            progress_task.cancel()
        if active_task and not active_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(active_task), timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning(
                    "oQ cancellation requested; writer still draining (task_id=%s)",
                    task_id,
                )
        return True

    def remove_task(self, task_id: str) -> bool:
        """Remove a completed/failed/cancelled task from the list."""
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if task.status in _ACTIVE_STATUSES or task_id in self._active_tasks:
            return False
        del self._tasks[task_id]
        self._cancelled.discard(task_id)
        return True

    def get_tasks(self) -> list[dict]:
        """Return all tasks as serializable dicts."""
        return [t.to_dict() for t in self._tasks.values()]

    @property
    def is_quantizing(self) -> bool:
        """Check if any quantization task is actively running."""
        return bool(self._active_tasks) or any(
            t.status in _ACTIVE_STATUSES for t in self._tasks.values()
        )

    async def shutdown(self) -> None:
        """Request cancellation for running and queued tasks before waiting."""
        await asyncio.gather(*(
            self.cancel_quantization(task_id) for task_id in self._active_tasks
        ))

    def _run_writer(self, task: QuantTask) -> None:
        """Own the output until quantization and any MTP merge have exited."""
        from ..oq import quantize_oq_streaming

        task_id = task.task_id
        output = Path(task.output_path)

        def check_cancel() -> None:
            if task_id in self._cancelled:
                raise _QuantCancelled(f"Task {task_id} cancelled")

        def progress(phase: str, pct: float, detail: str = "", meta: dict | None = None) -> None:
            with self._publication_lock:
                check_cancel()
                base_phase = phase.split("|", 1)[0]
                if base_phase.startswith("quantizing") or base_phase == "refine":
                    task.status = QuantStatus.QUANTIZING
                elif base_phase == "saving":
                    task.status = QuantStatus.SAVING
                else:
                    task.status = QuantStatus.LOADING
                task.phase = self._phase_label(phase, task.oq_level, task.variant)
                task.progress_detail = detail or ""
                task.progress_meta = meta or {}
                task.progress = pct
                task._last_progress_callback_at = time.time()

        def publish(commit: Callable[[], None]) -> None:
            with self._publication_lock:
                check_cancel()
                commit()
                task._published = True

        def convert(destination: Path, **options) -> None:
            check_cancel()
            task._working_output = destination
            quantize_oq_streaming(
                task.model_path,
                str(destination),
                task.oq_level,
                task.group_size,
                progress,
                task.text_only,
                None,  # target_bpw
                None,  # hard_cap_bpw
                task.sensitivity_model_path,
                task.dtype,
                task.preserve_mtp,
                task.auto_proxy_sensitivity,
                trust_remote_code=task.trust_remote_code,
                enhanced=task.enhanced,
                imatrix_cache_path=task.imatrix_cache_path,
                imatrix_reuse_cache=task.imatrix_reuse_cache,
                imatrix_strict=task.imatrix_strict,
                imatrix_num_samples=task.imatrix_num_samples,
                imatrix_seq_length=task.imatrix_seq_length,
                preserve_ngram_table=task.preserve_ngram_table,
                hadamard=task.hadamard,
                search_helpers=task.search_helpers,
                **options,
            )
            if task.mtp_assistant_model_path:
                from ..oq import combine_mtp_into_output

                progress("saving", 97.0, "Merging MTP head...")
                combine_mtp_into_output(str(destination), task.mtp_assistant_model_path)

        if task.hadamard:
            config = source_config(Path(task.model_path))
            is_ling = config.get("model_type") == LING_VL_MODEL_TYPE
            if is_ling != task._ling_oqh or (is_ling and not _is_ling_oqh_source(config)):
                raise ValueError("oQh source configuration changed after submission")
        if task._ling_oqh:
            # Only validated Ling jobs have resumable output in the model root.
            convert(output, ling_oqh_publish=publish)
            check_cancel()
            if not task._published:
                raise RuntimeError("Ling oQh writer did not publish its config")
            return

        # Legacy placeholder shards have no source/settings identity. Do not
        # resume them or expose config/sidecars while writing or merging.
        output.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(output):
            raise FileExistsError(f"Output directory already exists: {output}")
        with tempfile.TemporaryDirectory(prefix=".oq-build-", dir=output.parent) as staging:
            staged = Path(staging) / output.name
            with (
                _OqhCheckpoint(task, output, check_cancel)
                if task.hadamard and not task.trust_remote_code else nullcontext()
            ) as checkpoint:
                if checkpoint is None:
                    convert(staged)
                else:
                    convert(staged, oqh_checkpoint=checkpoint.open)
                    checkpoint.check_inputs()
                check_cancel()
                if not _has_source_config(staged):
                    raise RuntimeError("oQ writer did not produce a model config")
                publish(lambda: _publish_new_output(staged, output))

    async def _run_quantization(self, task_id: str) -> None:
        """Execute the quantization pipeline in background."""
        task = self._tasks[task_id]
        try:
            async with self._quant_sem:
                try:
                    if task_id in self._cancelled:
                        return
                    if HAS_MLX:
                        for _ in range(3):
                            try:
                                mx.synchronize()
                                mx.clear_cache()
                                break
                            except Exception:
                                await asyncio.sleep(1.0)
                    if task_id in self._cancelled:
                        return

                    task.status = QuantStatus.LOADING
                    task.started_at = time.time()
                    task.phase = "Loading model..."
                    task.progress = 5.0
                    self._progress_tasks[task_id] = asyncio.create_task(
                        self._estimate_progress(task_id)
                    )
                    worker = asyncio.get_running_loop().run_in_executor(None, self._run_writer, task)
                    try:
                        # Shield the actual executor future, not an asyncio Task
                        # that a caller or loop shutdown can independently cancel.
                        while True:
                            try:
                                await asyncio.shield(worker)
                                break
                            except asyncio.CancelledError:
                                self._request_cancel(task)
                                if worker.done():
                                    worker.result()
                                    break
                    finally:
                        worker = None  # Drop any exception traceback before memory cleanup.

                    task.output_size = _dir_size(Path(task.output_path))
                    task.status = QuantStatus.COMPLETED
                    task.progress = 100.0
                    task.phase = "Completed"
                    task.progress_detail = ""
                    task.progress_meta = {}
                    task.completed_at = time.time()

                    elapsed = task.completed_at - task.started_at
                    logger.info(
                        f"oQ quantization completed: {task.output_name} "
                        f"({elapsed:.0f}s, {_format_size(task.output_size)})"
                    )
                    if self._on_complete:
                        try:
                            result = self._on_complete()
                            if asyncio.iscoroutine(result):
                                await result
                        except Exception:
                            logger.exception("on_complete callback failed")
                except asyncio.CancelledError:
                    self._request_cancel(task)
                except _QuantCancelled:
                    self._request_cancel(task)
                except Exception as e:
                    if task_id not in self._cancelled:
                        task.status = QuantStatus.FAILED
                        task.error = str(e)
                        task.completed_at = time.time()
                        logger.exception(f"oQ quantization failed: {task.model_name} -> {e}")
                finally:
                    pt = self._progress_tasks.pop(task_id, None)
                    if pt and not pt.done():
                        pt.cancel()
                    task._working_output = None
                    if task.started_at:
                        # Yield so asyncio releases the failed future's traceback.
                        try:
                            await asyncio.sleep(0)
                        except asyncio.CancelledError:
                            pass  # The writer is already drained; still clean MLX.
                        gc.collect()
                        if HAS_MLX:
                            try:
                                mx.synchronize()
                                mx.clear_cache()
                            except Exception:
                                logger.warning(
                                    "oQ quantization memory cleanup failed", exc_info=True
                                )
                        release_free_malloc_memory()
        except asyncio.CancelledError:
            self._request_cancel(task)  # Cancelled while waiting for the semaphore.
        finally:
            if task_id in self._cancelled:
                self._finish_cancellation(task)
            self._cancelled.discard(task_id)
            self._active_tasks.pop(task_id, None)

    async def _estimate_progress(self, task_id: str) -> None:
        """Estimate progress by time during quantize phase (30-90%)."""
        task = self._tasks.get(task_id)
        if task is None:
            return

        source_gb = max(task.source_size / (1024**3), 0.1)
        estimated_total = source_gb * 3.0
        start = time.time()

        try:
            while task_id not in self._cancelled and task.status in _ACTIVE_STATUSES:
                await asyncio.sleep(2)
                if task_id in self._cancelled:
                    break
                elapsed = time.time() - start
                if time.time() - getattr(task, "_last_progress_callback_at", 0.0) < 5:
                    continue
                if task.status == QuantStatus.QUANTIZING:
                    if self._has_explicit_quant_progress(task):
                        continue
                    fraction = min(elapsed / estimated_total, 0.95)
                    task.progress = max(task.progress, 30.0 + fraction * 60.0)
                elif task.status == QuantStatus.SAVING:
                    # During save, poll output dir size
                    output = task._working_output
                    if output is not None and output.exists() and task.source_size > 0:
                        current = _dir_size(output)
                        # Estimate output as source * (oq_level / 16)
                        expected = task.source_size * task.oq_level / 16
                        if expected > 0:
                            save_frac = min(current / expected, 0.99)
                            task.progress = max(task.progress, 90.0 + save_frac * 10.0)
        except asyncio.CancelledError:
            pass

    @staticmethod
    def _has_explicit_quant_progress(task: QuantTask) -> bool:
        """Return True once the quantizer emits byte-level progress."""
        meta = task.progress_meta if isinstance(task.progress_meta, dict) else {}
        try:
            total_bytes = int(meta.get("total_bytes") or 0)
            processed_bytes = int(meta.get("processed_bytes") or 0)
        except (TypeError, ValueError):
            return False
        return total_bytes > 0 and processed_bytes >= 0

    @staticmethod
    def _phase_label(phase: str, oq_level: float, variant: str = "") -> str:
        """Human-readable phase label."""
        oq_label = f"oQ{oq_level:g}{variant}"
        labels = {
            "loading": "Loading model...",
            "imatrix": "Collecting oQe imatrix...",
            "quantizing": f"Quantizing to {oq_label}...",
            "refine": "Refining oQe codes...",
            "oqh": "Writing oQh tensors...",
            "saving": "Saving quantized model...",
        }
        if phase.startswith("oqh|"):
            _, pct, eta = phase.split("|")
            return f"Writing oQh tensors: {pct}% ({eta} remaining)"
        # Handle progress: "quantizing_eta|792|879|0:02"
        if phase.startswith("quantizing_eta|"):
            parts = phase.split("|")
            current = parts[1] if len(parts) > 1 else "?"
            total = parts[2] if len(parts) > 2 else "?"
            eta = parts[3] if len(parts) > 3 and parts[3] else ""
            pct = (
                int(int(current) / max(int(total), 1) * 100)
                if current.isdigit() and total.isdigit()
                else 0
            )
            label = f"{oq_label}: {pct}%"
            if eta:
                label += f" ({eta} remaining)"
            return label
        return labels.get(phase, phase)
