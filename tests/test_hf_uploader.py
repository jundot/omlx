# SPDX-License-Identifier: Apache-2.0
"""Tests for the HuggingFace model uploader."""

import asyncio
import json
import os
import struct
from datetime import date
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import pytest

from omlx._version import __version__
from omlx.admin.hf_uploader import (
    HFUploader,
    UploadStatus,
    UploadTask,
    _format_size,
    _generate_model_card,
    _has_meaningful_readme,
    _is_oq_model,
)


def _write_safetensors_stub(path: Path, size: int) -> None:
    """Write a tensorless safetensors file padded to *size* bytes."""
    header = b'{"__metadata__":{"format":"mlx"}}'
    header += b" " * (-len(header) % 8)
    padding = b"\x00" * (size - 8 - len(header))
    path.write_bytes(struct.pack("<Q", len(header)) + header + padding)


async def _wait_for_upload_status(
    task: UploadTask, expected: UploadStatus, timeout: float = 5.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while task.status != expected:
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"upload task did not reach {expected.value}: {task.status.value}"
            )
        await asyncio.sleep(0.01)


# =============================================================================
# Helper Tests
# =============================================================================


class TestIsOqModel:
    """Test oQ model name detection."""

    def test_standard_oq_names(self):
        assert _is_oq_model("Qwen3.5-122B-oQ4") is True
        assert _is_oq_model("Llama-3B-oQ4e") is True
        assert _is_oq_model("Model-oQ3") is True
        assert _is_oq_model("Model-oQ8") is True

    def test_long_oq_suffixes(self):
        # Suffixes longer than 3 chars after 'oQ' must still be detected.
        assert _is_oq_model("Qwen3.6-27B-oQ3.5e") is True
        assert (
            _is_oq_model("Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-oQ3.5e")
            is True
        )

    def test_oq_anywhere_in_name(self):
        # 'oQ' anywhere in the folder name counts.
        assert _is_oq_model("oQ-model-name") is True
        assert _is_oq_model("oQ4") is True

    def test_non_oq_names(self):
        assert _is_oq_model("Qwen3.5-122B") is False
        assert _is_oq_model("Llama-3B-4bit") is False
        assert _is_oq_model("ABCDE") is False
        # Case-sensitive: lowercase 'oq' or uppercase 'OQ' must not match.
        assert _is_oq_model("Llama-oq4") is False
        assert _is_oq_model("Llama-OQ4") is False

    def test_edge_cases(self):
        assert _is_oq_model("X-oQ2") is True
        assert _is_oq_model("12oQ4") is True


class TestHasMeaningfulReadme:
    """Test README content detection."""

    def test_no_readme(self, tmp_path):
        assert _has_meaningful_readme(tmp_path) is False

    def test_empty_readme(self, tmp_path):
        (tmp_path / "README.md").write_text("")
        assert _has_meaningful_readme(tmp_path) is False

    def test_frontmatter_only(self, tmp_path):
        (tmp_path / "README.md").write_text(
            "---\nlanguage: en\nlibrary_name: mlx\ntags:\n- mlx\n---\n"
        )
        assert _has_meaningful_readme(tmp_path) is False

    def test_frontmatter_with_body(self, tmp_path):
        (tmp_path / "README.md").write_text(
            "---\nlibrary_name: mlx\n---\n\n# My Model\nSome description.\n"
        )
        assert _has_meaningful_readme(tmp_path) is True

    def test_no_frontmatter(self, tmp_path):
        (tmp_path / "README.md").write_text("# My Model\nA great model.\n")
        assert _has_meaningful_readme(tmp_path) is True


class TestFormatSize:
    """Test size formatting."""

    def test_kb(self):
        assert _format_size(512 * 1024) == "512.0 KB"

    def test_mb(self):
        assert _format_size(100 * 1024**2) == "100.0 MB"

    def test_gb(self):
        assert _format_size(5 * 1024**3) == "5.0 GB"


class TestGenerateModelCard:
    """Test model card generation."""

    def test_card_tables_follow_stored_tensors(self, tmp_path):
        weight = mx.ones((64, 64), dtype=mx.bfloat16)
        packed, scales, biases = mx.quantize(weight, group_size=64, bits=4)
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {
                "model.layers.0.mlp.up_proj.weight": packed,
                "model.layers.0.mlp.up_proj.scales": scales,
                "model.layers.0.mlp.up_proj.biases": biases,
                "model.norm.weight": mx.ones((64,), dtype=mx.bfloat16),
                "mtp.layers.0.eh_proj.weight": weight,
            },
        )
        # A d3 code readout is stored beside the shards in FP32.
        mx.save_safetensors(
            str(tmp_path / "readout.safetensors"),
            {"weight": mx.ones((4, 64), dtype=mx.float32)},
        )
        config = {"model_type": "qwen2", "quantization": {"bits": 4, "group_size": 64}}

        card = _generate_model_card(
            "Qwen-7B-oQ4e", tmp_path, config, redownload_notice=True
        )

        assert "# Qwen-7B-oQ4e" in card
        assert "- mtp" in card
        assert (
            f"> **Updated {date.today().isoformat()}:** Re-quantized with "
            f"oMLX v{__version__}. Please re-download if you have an earlier copy."
        ) in card
        assert f"(oMLX v{__version__}) mixed-precision quantization." in card
        rows = {line.split(" | ")[0]: line for line in card.splitlines()}
        # 4096 weights in 2048 packed bytes plus a BF16 scale and bias per row.
        assert rows["| Affine 4-bit, group 64"].endswith("| 4.50 |")
        assert rows["| BF16"].endswith("| 16.00 |")
        assert "| MTP head |" in card
        assert "| Language model |" in card
        assert "| Decision readout | 0.000B | 0.000 GB / 0.000 GiB |" in card

    def test_bundled_dspark_draft_is_reported_with_the_model(self, tmp_path):
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {"language_model.model.embed.weight": mx.ones((1000, 1000), mx.bfloat16)},
        )
        draft = tmp_path / "dspark"
        draft.mkdir()
        (draft / "config.json").write_text(
            json.dumps({"architectures": ["DSparkMiniMaxDraftModel"]})
        )
        mx.save_safetensors(
            str(draft / "model-dspark-00001.safetensors"),
            {"fc.weight": mx.ones((1000, 1000), dtype=mx.float32)},
        )

        card = _generate_model_card(
            "MiniMax-oQ4e-mtp", tmp_path, {"model_type": "minimax_m3_vl"}
        )

        assert "- mtp" in card
        # 1M BF16 weights alone, then 1M more F32 weights from the draft.
        assert (
            "The effective average is 16.000 bits/weight for the model weights, "
            "or 24.000 bits/weight including the DSpark draft."
        ) in card
        assert "| DSpark draft (MTP) | 0.001B | 0.004 GB / 0.004 GiB |" in card
        rows = [line for line in card.splitlines() if line.startswith("| **Total**")]
        # The bit table covers the model weights; the storage total adds the draft.
        assert rows[0].endswith("| **16.000** |")
        assert rows[1] == "| **Total** | **0.002B** | **0.006 GB / 0.006 GiB** |"

    def test_lookup_tables_are_reported_apart_from_the_average(self, tmp_path):
        ple = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"
        table = mx.ones((32, 160), dtype=mx.bfloat16)
        packed, scales, biases = mx.quantize(table, group_size=32, bits=4)
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {
                f"{ple}.weight": packed,
                f"{ple}.scales": scales,
                f"{ple}.biases": biases,
                "language_model.model.norm.weight": mx.ones((160,), mx.bfloat16),
            },
        )
        config = {
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen4_exp_text"},
            "quantization": {
                "bits": 2,
                "group_size": 64,
                ple: {"bits": 4, "group_size": 32},
            },
        }

        card = _generate_model_card("Qwen-oQ2.5e", tmp_path, config)

        assert "[!NOTE]" not in card
        assert "| N-gram affine 4-bit, group 32 |" in card
        assert "| N-gram embedding |" in card
        # Only the BF16 norm remains once the table is excluded.
        assert (
            "The effective average is 16.000 bits/weight excluding the N-gram "
            "embedding table, or"
        ) in card

    def test_v41_fp8_engram_tables_keep_source_storage(self, tmp_path):
        engram = "language_model.layers.1.engram.embed"
        rows, width = 32, 256
        tensors = {
            f"{engram}.weight": ("F8_E4M3", [rows, width], rows * width),
            f"{engram}.scales": ("F8_E8M0", [rows, width // 32], rows * width // 32),
            "language_model.norm.weight": ("BF16", [width], 2 * width),
        }
        header, offset = {}, 0
        for key, (dtype, shape, size) in tensors.items():
            header[key] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + size],
            }
            offset += size
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        (tmp_path / "model.safetensors").write_bytes(
            struct.pack("<Q", len(encoded)) + encoded + bytes(offset)
        )
        config = {
            "model_type": "deepseek_v41",
            "omlx_deepseek_v41": {
                "quantized_modules": {},
                "engram_tables": {
                    engram: {
                        "weight_key": f"{engram}.weight",
                        "scale_key": f"{engram}.scales",
                        "group_size": 32,
                        "mode": "mxfp8",
                    }
                },
            },
        }

        card = _generate_model_card(
            "DeepSeek-V4.1-Flash-oQ4e-ngram-mtp", tmp_path, config
        )

        lines = card.splitlines()
        assert lines[lines.index("# DeepSeek-V4.1-Flash-oQ4e-ngram-mtp") + 2] == (
            "N-gram (Engram) tables are kept at the original FP8 precision."
        )
        rows_by_label = {line.split(" | ")[0]: line for line in lines}
        # One E4M3 byte per weight plus one E8M0 byte per 32 weights.
        assert rows_by_label["| Engram MXFP8, group 32"] == (
            "| Engram MXFP8, group 32 | 0.000B | 96.970% | 0.000 GiB | 8.25 |"
        )
        assert "excluding the Engram tables" in card


# =============================================================================
# UploadTask Tests
# =============================================================================


class TestUploadTask:
    """Test UploadTask dataclass."""

    def test_default_values(self):
        task = UploadTask(
            task_id="test-id",
            model_name="Model-oQ4",
            model_path="/models/Model-oQ4",
            repo_id="user/Model-oQ4",
        )
        assert task.task_id == "test-id"
        assert task.model_name == "Model-oQ4"
        assert task.status == UploadStatus.PENDING
        assert task.progress == 0.0
        assert task.error == ""
        assert task.repo_url == ""

    def test_to_dict(self):
        task = UploadTask(
            task_id="abc-123",
            model_name="Model-oQ4",
            model_path="/models/Model-oQ4",
            repo_id="user/Model-oQ4",
            status=UploadStatus.UPLOADING,
            progress=45.67,
            total_size=5 * 1024**3,
            created_at=1700000000.0,
        )
        d = task.to_dict()
        assert d["task_id"] == "abc-123"
        assert d["status"] == "uploading"
        assert d["progress"] == 45.7  # rounded
        assert d["total_size"] == 5 * 1024**3
        assert d["total_size_formatted"] == "5.0 GB"
        assert d["repo_url"] == ""

    def test_to_dict_completed(self):
        task = UploadTask(
            task_id="t",
            model_name="M",
            model_path="/m",
            repo_id="u/m",
            status=UploadStatus.COMPLETED,
            repo_url="https://huggingface.co/u/m",
        )
        d = task.to_dict()
        assert d["repo_url"] == "https://huggingface.co/u/m"


# =============================================================================
# HFUploader Tests
# =============================================================================


@pytest.fixture(autouse=True)
def _force_legacy_upload_path(monkeypatch):
    """Force the legacy upload_folder fallback unless a test opts in."""
    monkeypatch.setattr(
        "huggingface_hub.utils._runtime.is_xet_available", lambda: False
    )


@pytest.fixture
def model_dirs(tmp_path):
    """Create temp model directories with oQ and non-oQ models."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    # oQ model
    oq_model = model_dir / "Llama-3B-oQ4"
    oq_model.mkdir()
    (oq_model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "quantization": {"bits": 4, "group_size": 64},
            }
        )
    )
    # Create a fake safetensors file
    _write_safetensors_stub(oq_model / "model.safetensors", 1024)

    # Another oQ model
    oq_model2 = model_dir / "Qwen-7B-oQ3"
    oq_model2.mkdir()
    (oq_model2 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "quantization": {"bits": 3, "group_size": 64},
            }
        )
    )
    _write_safetensors_stub(oq_model2 / "model.safetensors", 2048)

    # Non-oQ model (has README)
    non_oq = model_dir / "Llama-3B-Instruct"
    non_oq.mkdir()
    (non_oq / "config.json").write_text(json.dumps({"model_type": "llama"}))
    _write_safetensors_stub(non_oq / "model.safetensors", 4096)
    (non_oq / "README.md").write_text("# Llama 3B Instruct\nA great model.")

    return [str(model_dir)]


class TestHFUploaderListModels:
    """Test model listing functionality."""

    @pytest.mark.asyncio
    async def test_list_oq_models(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        models = await uploader.list_oq_models()
        names = [m["name"] for m in models]
        assert "Llama-3B-oQ4" in names
        assert "Qwen-7B-oQ3" in names
        assert "Llama-3B-Instruct" not in names

    @pytest.mark.asyncio
    async def test_list_oq_models_has_size(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        models = await uploader.list_oq_models()
        for m in models:
            assert m["size"] > 0
            assert m["size_formatted"]

    @pytest.mark.asyncio
    async def test_list_all_models(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        models = await uploader.list_all_models()
        names = [m["name"] for m in models]
        assert "Llama-3B-oQ4" in names
        assert "Llama-3B-Instruct" in names

    @pytest.mark.asyncio
    async def test_list_all_models_has_readme(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        models = await uploader.list_all_models()
        instruct = next(m for m in models if m["name"] == "Llama-3B-Instruct")
        oq = next(m for m in models if m["name"] == "Llama-3B-oQ4")
        assert instruct["has_readme"] is True
        assert oq["has_readme"] is False

    @pytest.mark.asyncio
    async def test_empty_model_dir(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        uploader = HFUploader(model_dirs=[str(empty_dir)])
        models = await uploader.list_oq_models()
        assert models == []

    @pytest.mark.asyncio
    async def test_update_model_dirs_picks_up_added_dir(self, model_dirs, tmp_path):
        # Simulates the Settings UI flow: start with one dir, add a second one
        # at runtime, then verify the new dir's oQ models become visible.
        uploader = HFUploader(model_dirs=model_dirs)
        before = {m["name"] for m in await uploader.list_oq_models()}
        assert "Llama-3B-oQ4" in before
        assert "Phi-3B-oQ4" not in before

        extra_dir = tmp_path / "models2"
        extra_dir.mkdir()
        extra_model = extra_dir / "Phi-3B-oQ4"
        extra_model.mkdir()
        (extra_model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "phi",
                    "quantization": {"bits": 4, "group_size": 64},
                }
            )
        )
        _write_safetensors_stub(extra_model / "model.safetensors", 1024)

        uploader.update_model_dirs(model_dirs + [str(extra_dir)])
        after = {m["name"] for m in await uploader.list_oq_models()}
        assert "Llama-3B-oQ4" in after
        assert "Phi-3B-oQ4" in after


class TestHFUploaderValidateToken:
    """Test token validation."""

    @pytest.mark.asyncio
    async def test_valid_token(self):
        mock_info = {
            "name": "testuser",
            "orgs": [{"name": "myorg"}],
            "auth": {"accessToken": {"role": "write"}},
        }
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.whoami.return_value = mock_info
            result = await HFUploader.validate_token("hf_valid_token")
        assert result["username"] == "testuser"
        assert len(result["orgs"]) == 1
        assert result["orgs"][0]["name"] == "myorg"

    @pytest.mark.asyncio
    async def test_read_only_token(self):
        mock_info = {
            "name": "testuser",
            "orgs": [],
            "auth": {"accessToken": {"role": "read"}},
        }
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.whoami.return_value = mock_info
            with pytest.raises(ValueError, match="read-only"):
                await HFUploader.validate_token("hf_read_token")

    @pytest.mark.asyncio
    async def test_invalid_token(self):
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api_cls.return_value.whoami.side_effect = Exception("Unauthorized")
            with pytest.raises(ValueError, match="Invalid token"):
                await HFUploader.validate_token("bad_token")


class TestXetProgressUpload:
    """Byte-level progress via the xet upload path."""

    @pytest.mark.asyncio
    async def test_progress_callback_drives_task_progress(
        self, model_dirs, monkeypatch
    ):
        from unittest.mock import MagicMock

        from huggingface_hub._commit_api import CommitOperationAdd

        oq_path = Path(model_dirs[0]) / "Llama-3B-oQ4"

        def fake_prepare(folder_path, path_in_repo, **kwargs):
            folder = Path(folder_path)
            return [
                CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
                for f in sorted(folder.rglob("*"))
                if f.is_file()
            ]

        def fake_fetch_upload_modes(*, additions, **kwargs):
            for op in additions:
                op._upload_mode = "lfs"
                op._should_ignore = False
                op._remote_oid = None

        commits = []

        def fake_send_commit(**kwargs):
            commits.append(kwargs)

        class FakeCommit:
            def __init__(self):
                self.started = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def start_upload_file(self, path, sha256=None):
                self.started += 1
                handle = MagicMock()
                handle.result.return_value.xet_info.sha256 = "ab" * 32
                return handle

        class FakeSession:
            def __init__(self):
                self.callbacks = []
                self.commit = None

            def new_upload_commit(self, **kwargs):
                self.callbacks.append(kwargs.get("progress_callback"))
                self.commit = FakeCommit()
                return self.commit

        fake_session = FakeSession()
        monkeypatch.setattr(
            "huggingface_hub.utils._runtime.is_xet_available", lambda: True
        )
        monkeypatch.setattr(
            "huggingface_hub.utils._xet.get_xet_session", lambda: fake_session
        )
        monkeypatch.setattr(
            "huggingface_hub._commit_api._fetch_upload_modes",
            fake_fetch_upload_modes,
        )
        monkeypatch.setattr(
            "huggingface_hub._commit_api._send_commit", fake_send_commit
        )

        uploader = HFUploader(model_dirs=model_dirs)
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.endpoint = "https://huggingface.co"
            mock_api._build_hf_headers = lambda token=None: {}
            mock_api._prepare_upload_folder_additions = fake_prepare

            task = await uploader.start_upload(
                model_path=str(oq_path),
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

        assert len(fake_session.callbacks) == 1
        assert len(commits) == 1
        assert commits[0]["repo_id"] == "user/Llama-3B-oQ4"
        assert fake_session.commit.started == len(commits[0]["operations"])

        # Final completion overwrites the callback value.
        assert task.status == UploadStatus.COMPLETED
        assert task.progress == 100.0

        # The callback writes real progress into the task.
        callback = fake_session.callbacks[0]
        assert callback is not None

        class PartialReport:
            total_bytes_completed = max(1, task.total_size // 2)

        callback(PartialReport(), {})
        assert 0.0 < task.progress <= 99.0

        class FullReport:
            total_bytes_completed = task.total_size * 2

        callback(FullReport(), {})
        assert task.progress == 99.0

    @pytest.mark.asyncio
    async def test_unchanged_files_skip_commit(self, model_dirs, monkeypatch):
        from unittest.mock import MagicMock

        from huggingface_hub._commit_api import CommitOperationAdd

        oq_path = Path(model_dirs[0]) / "Llama-3B-oQ4"

        def fake_prepare(folder_path, path_in_repo, **kwargs):
            folder = Path(folder_path)
            return [
                CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
                for f in sorted(folder.rglob("*"))
                if f.is_file()
            ]

        def fake_fetch_upload_modes(*, additions, **kwargs):
            for op in additions:
                op._upload_mode = "lfs"
                op._should_ignore = False
                op._remote_oid = op._local_oid

        commits = []

        def fake_send_commit(**kwargs):
            commits.append(kwargs)

        class FakeCommit:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def start_upload_file(self, path, sha256=None):
                handle = MagicMock()
                handle.result.return_value.xet_info.sha256 = "ab" * 32
                return handle

        class FakeSession:
            def new_upload_commit(self, **kwargs):
                return FakeCommit()

        monkeypatch.setattr(
            "huggingface_hub.utils._runtime.is_xet_available", lambda: True
        )
        monkeypatch.setattr(
            "huggingface_hub.utils._xet.get_xet_session", lambda: FakeSession()
        )
        monkeypatch.setattr(
            "huggingface_hub._commit_api._fetch_upload_modes",
            fake_fetch_upload_modes,
        )
        monkeypatch.setattr(
            "huggingface_hub._commit_api._send_commit", fake_send_commit
        )

        uploader = HFUploader(model_dirs=model_dirs)
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.endpoint = "https://huggingface.co"
            mock_api._build_hf_headers = lambda token=None: {}
            mock_api._prepare_upload_folder_additions = fake_prepare

            task = await uploader.start_upload(
                model_path=str(oq_path),
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

        assert commits == []
        assert task.status == UploadStatus.COMPLETED
        assert task.progress == 100.0

    @pytest.mark.asyncio
    async def test_legacy_fallback_calls_upload_folder(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.upload_folder.return_value = None

            task = await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

            mock_api.upload_folder.assert_called_once()
            assert task.progress == 100.0


class TestHFUploaderTaskLifecycle:
    """Test upload task creation and management."""

    @pytest.mark.asyncio
    async def test_start_upload_invalid_path(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        with pytest.raises(ValueError, match="not found"):
            await uploader.start_upload(
                model_path="/nonexistent/path",
                repo_id="user/model",
                token="hf_token",
            )

    @pytest.mark.asyncio
    async def test_start_upload_invalid_repo_id(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)
        with pytest.raises(ValueError, match="Invalid repository ID"):
            await uploader.start_upload(
                model_path=oq_path,
                repo_id="invalid-no-slash",
                token="hf_token",
            )

    @pytest.mark.asyncio
    async def test_start_upload_creates_task(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.upload_folder.return_value = None

            task = await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )

            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

        assert task.model_name == "Llama-3B-oQ4"
        assert task.repo_id == "user/Llama-3B-oQ4"
        assert task.total_size > 0

        tasks = uploader.get_tasks()
        assert len(tasks) == 1

    @pytest.mark.asyncio
    async def test_duplicate_upload_rejected(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        # Patch to prevent actual upload
        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            # Make upload_folder block
            mock_api.create_repo.return_value = None
            future = asyncio.get_event_loop().create_future()
            mock_api.upload_folder.side_effect = lambda **kwargs: future

            await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            with pytest.raises(ValueError, match="already in progress"):
                await uploader.start_upload(
                    model_path=oq_path,
                    repo_id="user/Llama-3B-oQ4",
                    token="hf_token",
                )
            # Cleanup
            await uploader.shutdown()

    @pytest.mark.asyncio
    async def test_cancel_upload(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            future = asyncio.get_event_loop().create_future()
            mock_api.upload_folder.side_effect = lambda **kwargs: future

            task = await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            result = await uploader.cancel_upload(task.task_id)
            assert result is True
            assert task.status == UploadStatus.CANCELLED

            # Cleanup
            await uploader.shutdown()

    @pytest.mark.asyncio
    async def test_remove_completed_task(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.upload_folder.return_value = None

            task = await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)
            assert uploader.remove_task(task.task_id) is True
            assert uploader.get_tasks() == []

    @pytest.mark.asyncio
    async def test_remove_active_task_fails(self, model_dirs):
        oq_path = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            future = asyncio.get_event_loop().create_future()
            mock_api.upload_folder.side_effect = lambda **kwargs: future

            task = await uploader.start_upload(
                model_path=oq_path,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            assert uploader.remove_task(task.task_id) is False
            await uploader.shutdown()

    @pytest.mark.asyncio
    async def test_get_tasks_ordered_by_creation(self, model_dirs):
        uploader = HFUploader(model_dirs=model_dirs)
        oq_path1 = str(Path(model_dirs[0]) / "Llama-3B-oQ4")
        oq_path2 = str(Path(model_dirs[0]) / "Qwen-7B-oQ3")

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None
            mock_api.upload_folder.return_value = None

            first_task = await uploader.start_upload(
                model_path=oq_path1,
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
            )
            second_task = await uploader.start_upload(
                model_path=oq_path2,
                repo_id="user/Qwen-7B-oQ3",
                token="hf_token",
            )
            await _wait_for_upload_status(first_task, UploadStatus.COMPLETED)
            await _wait_for_upload_status(second_task, UploadStatus.COMPLETED)
            tasks = uploader.get_tasks()
            assert len(tasks) == 2
            assert tasks[0]["model_name"] == "Llama-3B-oQ4"
            assert tasks[1]["model_name"] == "Qwen-7B-oQ3"


class TestHFUploaderReadme:
    """Test README handling during upload."""

    @pytest.mark.asyncio
    async def test_auto_readme_created(self, model_dirs):
        """Auto-generated README should be created and cleaned up."""
        oq_path = Path(model_dirs[0]) / "Llama-3B-oQ4"
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None

            # Capture what upload_folder receives
            uploaded_files = []

            def fake_upload(**kwargs):
                folder = Path(kwargs["folder_path"])
                uploaded_files.extend([f.name for f in folder.iterdir()])

            mock_api.upload_folder.side_effect = fake_upload

            task = await uploader.start_upload(
                model_path=str(oq_path),
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
                auto_readme=True,
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

            # README should have been present during upload
            assert "README.md" in uploaded_files
            # But cleaned up after
            assert not (oq_path / "README.md").exists()

    @pytest.mark.asyncio
    async def test_readme_from_source(self, model_dirs):
        """README should be copied from source model."""
        oq_path = Path(model_dirs[0]) / "Llama-3B-oQ4"
        source_path = str(Path(model_dirs[0]) / "Llama-3B-Instruct")
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None

            readme_contents = []

            def fake_upload(**kwargs):
                folder = Path(kwargs["folder_path"])
                readme = folder / "README.md"
                if readme.exists():
                    readme_contents.append(readme.read_text())

            mock_api.upload_folder.side_effect = fake_upload

            task = await uploader.start_upload(
                model_path=str(oq_path),
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
                readme_source_path=source_path,
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

            assert len(readme_contents) == 1
            assert "Llama 3B Instruct" in readme_contents[0]
            # Cleaned up
            assert not (oq_path / "README.md").exists()

    @pytest.mark.asyncio
    async def test_auto_readme_overwrites_frontmatter_only(self, model_dirs):
        """Frontmatter-only README should be treated as empty and auto-generated."""
        oq_path = Path(model_dirs[0]) / "Llama-3B-oQ4"
        # Write a frontmatter-only stub (like mlx-lm default)
        original_readme = "---\nlanguage: en\nlibrary_name: mlx\ntags:\n- mlx\n---\n"
        (oq_path / "README.md").write_text(original_readme)
        uploader = HFUploader(model_dirs=model_dirs)

        with patch("huggingface_hub.HfApi") as mock_api_cls:
            mock_api = mock_api_cls.return_value
            mock_api.create_repo.return_value = None

            readme_contents = []

            def fake_upload(**kwargs):
                folder = Path(kwargs["folder_path"])
                readme = folder / "README.md"
                if readme.exists():
                    readme_contents.append(readme.read_text())

            mock_api.upload_folder.side_effect = fake_upload

            task = await uploader.start_upload(
                model_path=str(oq_path),
                repo_id="user/Llama-3B-oQ4",
                token="hf_token",
                auto_readme=True,
            )
            await _wait_for_upload_status(task, UploadStatus.COMPLETED)

            assert len(readme_contents) == 1
            # Should contain auto-generated content, not the stub
            assert "# Llama-3B-oQ4" in readme_contents[0]
            assert "oQ" in readme_contents[0]
            assert (oq_path / "README.md").read_text() == original_readme

    @pytest.mark.asyncio
    @pytest.mark.parametrize("readme_mode", ["source", "generated"])
    @pytest.mark.parametrize("fail_upload", [False, True])
    async def test_existing_readme_restored(self, model_dirs, readme_mode, fail_upload):
        model_path = Path(model_dirs[0]) / "Llama-3B-oQ4"
        readme = model_path / "README.md"
        original = (
            b"Original local card\r\n"
            if readme_mode == "source"
            else b"---\nlibrary_name: mlx\n---\n"
        )
        readme.write_bytes(original)
        readme.chmod(0o640)
        os.utime(readme, ns=(1_700_000_000_000_000_000,) * 2)
        original_stat = readme.stat()
        uploaded = []

        def upload(**kwargs):
            uploaded.append((Path(kwargs["folder_path"]) / "README.md").read_bytes())
            if fail_upload:
                raise RuntimeError("Upload failed")

        uploader = HFUploader(model_dirs)
        source = Path(model_dirs[0]) / "Llama-3B-Instruct"
        (source / "README.md").chmod(0o444)
        with patch("huggingface_hub.HfApi") as api:
            api.return_value.upload_folder.side_effect = upload
            task = await uploader.start_upload(
                str(model_path),
                "user/model",
                "hf_token",
                readme_source_path=str(source) if readme_mode == "source" else "",
            )
            await uploader._active_tasks[task.task_id]

        assert task.status == (
            UploadStatus.FAILED if fail_upload else UploadStatus.COMPLETED
        )
        assert len(uploaded) == 1
        assert uploaded[0] != original
        assert readme.read_bytes() == original
        assert readme.stat().st_mode == original_stat.st_mode
        assert readme.stat().st_mtime_ns == original_stat.st_mtime_ns

    @pytest.mark.asyncio
    async def test_existing_readme_symlink_and_target_are_preserved(self, model_dirs):
        root = Path(model_dirs[0])
        model_path = root / "Llama-3B-oQ4"
        original = root / "local-card.md"
        original.write_text("Original local card")
        readme = model_path / "README.md"
        readme.symlink_to(original)
        uploader = HFUploader(model_dirs)

        def upload(**kwargs):
            assert original.read_text() == "Original local card"
            assert "Llama 3B Instruct" in readme.read_text()

        with patch("huggingface_hub.HfApi") as api:
            api.return_value.upload_folder.side_effect = upload
            task = await uploader.start_upload(
                str(model_path),
                "user/model",
                "hf_token",
                readme_source_path=str(root / "Llama-3B-Instruct"),
            )
            await uploader._active_tasks[task.task_id]
        assert task.status == UploadStatus.COMPLETED
        assert readme.is_symlink()
        assert readme.resolve() == original
        assert original.read_text() == "Original local card"

    @pytest.mark.asyncio
    async def test_readme_source_is_upload_directory(self, model_dirs):
        model_path = Path(model_dirs[0]) / "Llama-3B-Instruct"
        readme = model_path / "README.md"
        original = readme.read_bytes()
        uploader = HFUploader(model_dirs)
        with patch("huggingface_hub.HfApi") as api:
            task = await uploader.start_upload(
                str(model_path),
                "user/model",
                "hf_token",
                readme_source_path=str(model_path),
            )
            await uploader._active_tasks[task.task_id]
        assert task.status == UploadStatus.COMPLETED
        api.return_value.upload_folder.assert_called_once()
        assert readme.read_bytes() == original
