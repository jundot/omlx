# SPDX-License-Identifier: Apache-2.0
"""Tests for the Sushi external engine and its pool and settings wiring."""

import asyncio
import json
import os
import stat
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from omlx.engine import splash as splash_mod
from omlx.engine import sushi as sushi_mod
from omlx.engine.splash import EXTERNAL_ENGINES, SplashEngine
from omlx.engine.sushi import (
    SushiEngine,
    SushiOptions,
    SushiTarget,
    find_sushi_binary,
    inspect_sushi_binary,
    is_sushi_pack,
    parse_size_bytes,
    pick_effort,
    resolve_sushi_target,
    sushi_memory_estimate,
)
from omlx.settings import IntegrationSettings

QWEN38_EFFORTS = ["off", "low", "medium", "xhigh"]

FAKE_SUSHI = textwrap.dedent(
    r'''
    #!{python}
    """A stand-in for `sushi`: --version, and `serve` with a tiny OpenAI API."""
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    args = sys.argv[1:]
    if args == ["--version"]:
        print("sushi 1.0.0 (test)")
        sys.exit(0)
    assert args[0] == "serve", args
    port = int(args[args.index("--port") + 1])
    model = args[args.index("--model") + 1]
    key = os.environ[args[args.index("--api-key-env") + 1]]
    with open(os.environ["FAKE_SUSHI_ARGV"], "w") as f:
        json.dump(args, f)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json(200, {"data": [{"id": model, "loaded": True,
                    "max_model_len": 500000,
                    "reasoning_efforts": ["off", "low", "medium", "xhigh"]}]})
            elif self.path == "/props":
                self._json(200, {"memory": {"active_bytes": 1234},
                    "settings": {"prefix_cache": {"ram_enabled": True,
                    "mem_bytes": 0, "disk_bytes": 100, "disk_used_bytes": 7,
                    "disk_entries": 1}}})
            else:
                self._json(404, {})

        def do_POST(self):
            assert self.headers["Authorization"] == f"Bearer {key}"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open(os.environ["FAKE_SUSHI_BODY"], "w") as f:
                json.dump(body, f)
            if body.get("reasoning_effort") not in (None, "off", "low", "medium", "xhigh"):
                return self._json(400, {"error": "bad effort"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
                {"choices": [{"delta": {"content": "Hello"}}]},
                {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 2}}},
            ]
            for c in chunks:
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    '''
).lstrip()


@pytest.fixture
def fake_sushi(tmp_path):
    path = tmp_path / "bin" / "sushi"
    path.parent.mkdir()
    path.write_text(FAKE_SUSHI.replace("{python}", sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def sushi_pack(tmp_path):
    model = tmp_path / "models" / "beamster" / "Qwen3.8-Flash-Next-Sushi-4bpw"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "language_model_only": True,
                "expert_quant": {"format": "exl3", "k": 4, "codebook": "mcg"},
                "text_config": {"max_position_embeddings": 1048576},
            }
        )
    )
    (model / "model-00001.safetensors").write_bytes(b"\0" * 4096)
    return model


def test_registered():
    assert EXTERNAL_ENGINES["sushi"] == "Sushi"
    assert issubclass(SushiEngine, SplashEngine)
    assert SushiEngine.external_engine_id == "sushi"


def test_is_sushi_pack():
    assert is_sushi_pack({"expert_quant": {"format": "exl3"}})
    assert is_sushi_pack({"text_config": {"expert_quant": {"format": "EXL3"}}})
    assert not is_sushi_pack({"model_type": "qwen3"})


@pytest.mark.parametrize(
    "requested, expected",
    [
        (None, None),
        ("off", "off"),
        ("none", "off"),
        ("low", "low"),
        ("minimal", "low"),
        ("high", "xhigh"),
        ("max", "xhigh"),
        ("on", "low"),
        ("bogus", None),
    ],
)
def test_pick_effort_qwen(requested, expected):
    assert pick_effort(requested, QWEN38_EFFORTS) == expected


def test_pick_effort_glm_has_no_off():
    assert pick_effort("off", ["low", "high", "max"]) is None
    assert pick_effort("medium", ["low", "high", "max"]) == "high"


def test_parse_size_bytes():
    assert parse_size_bytes("20GB") == 20 * 1024**3
    assert parse_size_bytes("512MB") == 512 * 1024**2
    assert parse_size_bytes(None) == 0
    assert parse_size_bytes("nope") == 0


def test_memory_estimate(sushi_pack):
    est = sushi_memory_estimate(sushi_pack, 500_000, "8")
    assert est >= 4096 + 16_640 * 500_000
    assert sushi_memory_estimate(sushi_pack, 500_000, "4") < est


def test_find_binary(fake_sushi):
    binary, reason = find_sushi_binary(str(fake_sushi))
    assert binary is not None, reason
    assert binary.version.startswith("1.0.0")
    missing, reason = inspect_sushi_binary(fake_sushi.parent / "nope", auto_detected=False)
    assert missing is None and "not an executable" in reason


def test_resolve_target(fake_sushi, sushi_pack, tmp_path):
    target, reason = resolve_sushi_target(sushi_pack, str(fake_sushi))
    assert target is not None, reason
    assert target.model_type == "qwen4_exp" and target.exl3
    other = tmp_path / "plain"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "llama"}))
    target, reason = resolve_sushi_target(other, str(fake_sushi))
    assert target is None and "llama" in reason


def test_serve_command_matches_recommended_launch(fake_sushi, sushi_pack, tmp_path):
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(sushi_pack),
        model_id="beamster/Qwen3.8-Flash-Next-Sushi-4bpw",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path / "logs",
        options=SushiOptions(),
    )
    cmd = engine._serve_command(4321)
    joined = " ".join(cmd)
    for flag in (
        "--mtp",
        "--kv-quant 8",
        "--mtp-head-kv-quant",
        "--ctx-size 500000",
        "--prefill-chunk 2048",
        "--max-tokens 64000",
        "--prefix-cache-disk 20GB",
        "--prefix-cache-entries 1",
        "--temp 1",
        "--port 4321",
        f"--parent-pid {os.getpid()}",
    ):
        assert flag in joined, flag
    assert "--prefix-cache-mem" not in cmd


def test_settings_roundtrip():
    s = IntegrationSettings()
    assert s.sushi_ctx_size == 500000 and s.sushi_kv_quant == "8"
    s.sushi_path = "/x/sushi"
    s.sushi_extra_args = "--mtp-typical 0.2"
    back = IntegrationSettings.from_dict(s.to_dict())
    assert back.sushi_path == "/x/sushi"
    assert back.sushi_extra_args == "--mtp-typical 0.2"
    assert back.sushi_prefix_cache_disk == "20GB"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_engine_end_to_end(fake_sushi, sushi_pack, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SUSHI_ARGV", str(tmp_path / "argv.json"))
    monkeypatch.setenv("FAKE_SUSHI_BODY", str(tmp_path / "body.json"))
    monkeypatch.setattr(splash_mod, "STARTUP_POLL_SECONDS", 0.1)
    # Linux reports a zombie group leader as alive until it is reaped; macOS
    # does not. Keep stop() from waiting out the full timeout there.
    monkeypatch.setattr(splash_mod, "STOP_TIMEOUT_SECONDS", 1)
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(sushi_pack),
        model_id="beamster/Qwen3.8-Flash-Next-Sushi-4bpw",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path / "logs",
        options=SushiOptions(extra_args=["--mtp-typical", "0.2"]),
        memory_budget_bytes=99,
    )
    # No tokenizer files in the fake pack: counts fall back to estimates.
    monkeypatch.setattr(
        SushiEngine, "_load_tokenizer", lambda self: setattr(self, "_tokenizer", None)
    )

    async def run():
        await engine.start()
        try:
            assert engine.max_context_tokens == 500000
            outputs = [
                o
                async for o in engine.stream_chat(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=16,
                    chat_template_kwargs={"reasoning_effort": "high"},
                    thinking_budget=512,
                    _request_id="req-1",
                    ignore_eos=True,
                )
            ]
            final = outputs[-1]
            assert final.finished
            assert final.text == "<think>hmm</think>Hello world"
            assert final.prompt_tokens == 5 and final.cached_tokens == 2
            body = json.loads((tmp_path / "body.json").read_text())
            assert body["reasoning_effort"] == "xhigh"
            assert body["reasoning_budget_tokens"] == 512
            assert "thinking_token_budget" not in body
            assert "ignore_eos" not in body  # Sushi refuses it
            assert body["model"] == str(sushi_pack)
            await engine._refresh_status()
            assert engine._reported_memory("current_bytes") == 1234
            stats = engine.get_runtime_cache_stats()
            assert stats["sushi_cache"]["disk_used_bytes"] == 7
            assert engine.reserved_bytes() == 99
            assert engine.get_stats()["engine_type"] == "sushi"
            assert engine.ssd_cache_dir is None
        finally:
            await engine.stop()
        assert engine.runtime_failed_reason is None

    asyncio.run(run())
    argv = json.loads((tmp_path / "argv.json").read_text())
    assert argv[-2:] == ["--mtp-typical", "0.2"]


def test_wired_limit_target_matches_sushi_guidance():
    gib = 1024**3
    assert sushi_mod.wired_limit_target_mb(75 * gib, 96 * gib) == 90000
    assert sushi_mod.wired_limit_target_mb(75 * gib, 128 * gib) == 122000
    assert sushi_mod.wired_limit_target_mb(50 * gib, 64 * gib) == 57000


def test_auto_install_target_without_binary(sushi_pack, monkeypatch):
    monkeypatch.setattr(sushi_mod, "find_sushi_binary", lambda c: (None, "missing"))
    target, reason = resolve_sushi_target(sushi_pack, None)
    assert target is None and reason == "missing"
    target, reason = resolve_sushi_target(sushi_pack, None, auto_install=True)
    assert target is not None and target.binary is None
    # An explicit path that does not work is never replaced by a download.
    target, _ = resolve_sushi_target(sushi_pack, "/nope/sushi", auto_install=True)
    assert target is None


def test_install_sushi_from_release_tarball(tmp_path, fake_sushi, monkeypatch):
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(fake_sushi, arcname="sushi-macos-arm64/sushi")
    payload = buf.getvalue()

    class FakeStream:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield payload

    monkeypatch.setattr(sushi_mod.httpx, "stream", FakeStream)
    dest = tmp_path / "omlx-bin" / "sushi-macos-arm64"
    binary = sushi_mod.install_sushi(dest, "https://example.invalid/sushi.tgz")
    assert binary == dest / "sushi" and os.access(binary, os.X_OK)
    found, reason = inspect_sushi_binary(binary, auto_detected=True)
    assert found is not None, reason


def test_start_raises_wired_limit_only_when_needed(sushi_pack, tmp_path, monkeypatch):
    import omlx.process_memory_enforcer as pme

    gib = 1024**3
    calls = []
    declared = {"bytes": 0}
    monkeypatch.setattr(sushi_mod, "raise_wired_limit", calls.append)
    monkeypatch.setattr(sushi_mod, "physical_memory_bytes", lambda: 128 * gib)
    monkeypatch.setattr(pme, "get_iogpu_wired_limit_bytes", lambda: declared["bytes"])

    def engine(budget, **opts):
        return SushiEngine(
            model_name=str(sushi_pack),
            model_id="m",
            target=SushiTarget(None, "qwen4_exp", True),
            log_dir=tmp_path,
            options=SushiOptions(**opts),
            memory_budget_bytes=budget,
        )

    # Unset after a reboot: Sushi would only count free RAM, so declare it,
    # even though 71 GiB is under Apple's default Metal cap.
    engine(71 * gib)._ensure_wired_limit()
    assert calls == [122000]
    # Declared high enough (with Sushi's margin): leave it alone.
    declared["bytes"] = 122000 * 1024**2
    engine(71 * gib)._ensure_wired_limit()
    assert calls == [122000]
    # Declared but too low for this model: raise it.
    declared["bytes"] = 72 * gib
    engine(71 * gib)._ensure_wired_limit()
    assert calls == [122000, 122000]
    # Turned off: never prompt.
    declared["bytes"] = 0
    engine(71 * gib, auto_wired_limit=False)._ensure_wired_limit()
    assert calls == [122000, 122000]


def test_sushi_models_dir_is_scanned(tmp_path, monkeypatch):
    from omlx.settings import GlobalSettings

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".sushi" / "models").mkdir(parents=True)
    settings = GlobalSettings(base_path=tmp_path / ".omlx")
    dirs = settings.get_effective_model_dirs()
    assert (tmp_path / ".sushi" / "models").resolve() in dirs
    settings.integrations.sushi_scan_models_dir = False
    assert (tmp_path / ".sushi" / "models").resolve() not in (
        settings.get_effective_model_dirs()
    )
def test_sushi_pack_picks_sushi_without_settings(sushi_pack, tmp_path):
    from omlx.engine_pool import EnginePool

    pool = EnginePool.__new__(EnginePool)
    pool._entries = {
        "pack": SimpleNamespace(model_path=str(sushi_pack), model_format="mlx"),
        "gguf": SimpleNamespace(model_path=str(tmp_path / "x.gguf"), model_format="gguf"),
        "plain": SimpleNamespace(model_path=str(tmp_path), model_format="mlx"),
    }
    assert pool.external_engine_id("pack", None) == "sushi"
    assert pool.external_engine_id("gguf", None) == "splash"
    assert pool.external_engine_id("plain", None) is None
    assert pool.external_engine_id("pack", SimpleNamespace(external_engine="splash")) == "splash"


@pytest.fixture
def dsv41_pack(tmp_path):
    model = tmp_path / "models" / "beamster" / "DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "architectures": ["DeepseekV41ForCausalLM"],
                "expert_quant": {"format": "stq", "k": 2.5, "codebook": "pair1"},
                "text_config": {"model_type": "deepseek_v41_text"},
                "vision_config": {"model_type": "x"},
            }
        )
    )
    (model / "model-00001.safetensors").write_bytes(b"\0" * 4096)
    return model


def test_stq_pack_is_a_sushi_pack():
    assert sushi_mod.sushi_expert_format({"expert_quant": {"format": "stq"}}) == "stq"
    assert is_sushi_pack({"model_type": "deepseek_v41", "expert_quant": {"format": "STQ"}})
    assert not is_sushi_pack({"expert_quant": {"format": "gptq"}})


def test_min_version_by_arch_and_format():
    assert sushi_mod.sushi_min_version(
        {"model_type": "deepseek_v41", "expert_quant": {"format": "stq"}}
    ) == (1, 5, 0)
    assert sushi_mod.sushi_min_version(
        {"model_type": "qwen4_exp", "expert_quant": {"format": "stq"}}
    ) == (1, 3, 0)
    assert sushi_mod.sushi_min_version(
        {"model_type": "qwen4_exp", "expert_quant": {"format": "exl3"}}
    ) is None


def test_old_sushi_refused_for_dsv41(dsv41_pack, fake_sushi, monkeypatch):
    # The fake reports 1.0.0, older than DeepSeek's 1.5.0.
    target, reason = resolve_sushi_target(dsv41_pack, str(fake_sushi))
    assert target is None and "1.5.0" in reason and "sushi update" in reason
    monkeypatch.setattr(sushi_mod, "_read_version", lambda path, mtime: "1.5.2")
    target, reason = resolve_sushi_target(dsv41_pack, str(fake_sushi))
    assert target is not None and target.model_type == "deepseek_v41", reason


def test_dsv41_launch_skips_qwen_flags(dsv41_pack, fake_sushi, tmp_path):
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(dsv41_pack),
        model_id="ds",
        target=SushiTarget(binary, "deepseek_v41", True),
        log_dir=tmp_path,
        options=SushiOptions(ssd_budget_gb=96),
    )
    cmd = engine._serve_command(4321)
    for refused in ("--kv-quant", "--mtp-head-kv-quant", "--ctx-size", "--mtp",
                    "--prefill-chunk", "--max-tokens", "--temp"):
        assert refused not in cmd, refused
    joined = " ".join(cmd)
    assert "--ssd-budget-gb 96" in joined and "--prefix-cache-disk 20GB" in joined
    assert engine.max_context_tokens is None  # Sushi plans DeepSeek's context


def test_dsv41_streamed_memory_estimate(dsv41_pack):
    gib = 1024**3
    est = sushi_mod.sushi_memory_estimate(
        dsv41_pack, None, "8", model_type="deepseek_v41", ssd_budget_gb=108
    )
    assert 113 * gib < est < 118 * gib  # budget + state + image + reserve
    full = sushi_mod.sushi_memory_estimate(dsv41_pack, None, "8", model_type="deepseek_v41")
    assert full < 10 * gib  # resident: weights (4 KiB here) + the extras


@pytest.mark.parametrize(
    "ram_gb, wired_mb, expected",
    [(128, 0, 96), (128, 122_000, 108), (96, 0, 80), (192, 0, None), (256, 0, None)],
)
def test_dsv41_default_ssd_budget(ram_gb, wired_mb, expected):
    ram = int(ram_gb * 1024**3)
    assert sushi_mod.sushi_default_ssd_budget_gb("deepseek_v41", ram, wired_mb) == expected
    assert sushi_mod.sushi_default_ssd_budget_gb("qwen4_exp", ram, wired_mb) is None


def test_qwen_launch_keeps_tuned_flags(sushi_pack, fake_sushi, tmp_path):
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(sushi_pack), model_id="q",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path, options=SushiOptions(),
    )
    cmd = engine._serve_command(1)
    assert "--kv-quant" in cmd and "--mtp-head-kv-quant" in cmd
    assert "--ssd-budget-gb" not in cmd


def test_streamed_pack_memory_floor_is_its_budget(dsv41_pack, tmp_path):
    # Before Sushi's first /props, oMLX floors a starting engine's memory on
    # this; a streamed pack must not count its whole size on disk.
    gib = 1024**3
    big = SushiEngine(
        model_name=str(dsv41_pack), model_id="ds",
        target=SushiTarget(None, "deepseek_v41", True),
        log_dir=tmp_path, options=SushiOptions(), memory_budget_bytes=115 * gib,
    )
    sushi_mod._weights_bytes_cached.cache_clear()
    (dsv41_pack / "model-00002.safetensors").write_bytes(b"\0" * 8192)
    import os
    os.truncate(dsv41_pack / "model-00002.safetensors", 300 * gib)  # sparse
    sushi_mod._weights_bytes_cached.cache_clear()
    assert big._weights_bytes() == 115 * gib
    no_budget = SushiEngine(
        model_name=str(dsv41_pack), model_id="ds",
        target=SushiTarget(None, "deepseek_v41", True),
        log_dir=tmp_path, options=SushiOptions(),
    )
    assert no_budget._weights_bytes() > 300 * gib


def test_weights_size_is_cached_until_the_folder_changes(sushi_pack, monkeypatch):
    sushi_mod._weights_bytes_cached.cache_clear()
    first = sushi_mod._weights_bytes(sushi_pack)
    scans = []
    real_glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pat: (scans.append(1), real_glob(self, pat))[1])
    assert sushi_mod._weights_bytes(sushi_pack) == first and scans == []
    (sushi_pack / "model-00002.safetensors").write_bytes(b"\0" * 10)
    os.utime(sushi_pack, ns=(1, 2))  # make sure the folder mtime moved
    assert sushi_mod._weights_bytes(sushi_pack) == first + 10 and scans == [1]


def test_tokenizer_cached_across_loads(sushi_pack, monkeypatch):
    sushi_mod._load_tokenizer_cached.cache_clear()
    loads = []

    class FakeAuto:
        @staticmethod
        def from_pretrained(path):
            loads.append(path)
            return "tok"

    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer", FakeAuto)
    assert sushi_mod._cached_tokenizer(sushi_pack) == "tok"
    assert sushi_mod._cached_tokenizer(sushi_pack) == "tok"
    assert len(loads) == 1


def test_start_launches_before_tokenizer(fake_sushi, sushi_pack, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SUSHI_ARGV", str(tmp_path / "argv.json"))
    monkeypatch.setenv("FAKE_SUSHI_BODY", str(tmp_path / "body.json"))
    monkeypatch.setattr(splash_mod, "STOP_TIMEOUT_SECONDS", 1)
    order = []
    real_popen = sushi_mod.subprocess.Popen

    def popen(args, *a, **k):
        if "serve" in " ".join(map(str, args)):  # not the --version probe
            order.append("launch")
        return real_popen(args, *a, **k)

    monkeypatch.setattr(sushi_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(
        SushiEngine, "_load_tokenizer",
        lambda self: (order.append("tokenizer"), setattr(self, "_tokenizer", None)),
    )
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(sushi_pack), model_id="q",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path, options=SushiOptions(auto_wired_limit=False),
    )

    async def run():
        await engine.start()
        await engine.stop()

    asyncio.run(run())
    assert order[:2] == ["launch", "tokenizer"]


def test_ssd_budget_skips_sysctl_unless_needed(monkeypatch):
    import omlx.process_memory_enforcer as pme

    calls = []
    monkeypatch.setattr(pme, "get_iogpu_wired_limit_bytes", lambda: (calls.append(1), 0)[1])
    gib = 1024**3
    # Mirrors EnginePool._sushi_ssd_budget_gb's rule.
    assert sushi_mod.sushi_default_ssd_budget_gb("qwen4_exp", 128 * gib, 0) is None
    assert sushi_mod.sushi_default_ssd_budget_gb("deepseek_v41", 256 * gib, 0) is None
    target = sushi_mod.wired_limit_target_mb(0, 128 * gib)
    assert sushi_mod.sushi_default_ssd_budget_gb("deepseek_v41", 128 * gib, target) == 108
    assert calls == []


@pytest.mark.parametrize(
    "version, chunk, expected, legacy",
    [
        ("1.7.4", 2048, ["--prefill-chunk", "2048"], True),
        ("1.8.0", 2048, ["--prefill-chunk-max", "2048"], False),
        ("1.9.1-dev1", 3000, ["--prefill-chunk-max", "2048"], False),
        ("1.9.1", 100, ["--prefill-chunk-max", "512"], False),
    ],
)
def test_prefill_flags_follow_sushi_version(
    sushi_pack, fake_sushi, tmp_path, version, chunk, expected, legacy
):
    binary, _ = find_sushi_binary(str(fake_sushi))
    binary = sushi_mod.SushiBinary(binary.path, version, False)
    engine = SushiEngine(
        model_name=str(sushi_pack), model_id="q",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path, options=SushiOptions(prefill_chunk=chunk),
    )
    cmd = engine._serve_command(1)
    i = cmd.index(expected[0])
    assert cmd[i : i + 2] == expected
    # Sushi 1.8 refuses both of these by name.
    assert ("--prefill-chunk" in cmd) is legacy
    assert ("--prefix-cache-entries" in cmd) is legacy


@pytest.mark.parametrize(
    "version, sends_parent_pid",
    [("1.9.3", True), ("1.10.0-dev1", False), ("1.10.0", False), ("1.11.1", False)],
)
def test_parent_pid_follows_sushi_version(
    sushi_pack, fake_sushi, tmp_path, version, sends_parent_pid
):
    binary, _ = find_sushi_binary(str(fake_sushi))
    binary = sushi_mod.SushiBinary(binary.path, version, False)
    engine = SushiEngine(
        model_name=str(sushi_pack), model_id="q",
        target=SushiTarget(binary, "qwen4_exp", True),
        log_dir=tmp_path, options=SushiOptions(),
    )
    cmd = engine._serve_command(1)
    # Sushi 1.10 refuses --parent-pid by name.
    assert ("--parent-pid" in cmd) is sends_parent_pid


@pytest.fixture
def mistral5_pack(tmp_path):
    model = tmp_path / "models" / "beamster" / "NemoChonk-Nano-95B-A7B-Preview-Sushi"
    model.mkdir(parents=True)
    (model / "params.json").write_text(
        json.dumps(
            {
                "dim": 3072,
                "max_position_embeddings": 1048576,
                "sushi_mistral5_pack": {
                    "format": "mistral5_lossless_v1",
                    "pack_version": 1,
                    "expert_format": "mxfp4",
                },
            }
        )
    )
    (model / "tekken.json").write_text("{}")
    (model / "consolidated-00001.safetensors").write_bytes(b"\0" * 64)
    return model


def _sushi_reporting(monkeypatch, version):
    real = sushi_mod.find_sushi_binary

    def find(configured):
        binary, reason = real(configured)
        return sushi_mod.SushiBinary(binary.path, version, False), reason

    monkeypatch.setattr(sushi_mod, "find_sushi_binary", find)


def test_mistral5_pack_is_discovered_and_routed_to_sushi(
    mistral5_pack, fake_sushi, monkeypatch
):
    from omlx.model_discovery import discover_models

    _sushi_reporting(monkeypatch, "1.11.1")

    models = discover_models(mistral5_pack.parent.parent)
    model = models["NemoChonk-Nano-95B-A7B-Preview-Sushi"]
    assert model.config_model_type == "mistral5"
    assert model.engine_type == "batched"
    assert model.estimated_size == 64
    assert model.model_context_length == 1048576

    config = sushi_mod.read_sushi_config(mistral5_pack)
    assert sushi_mod.is_sushi_pack(config)
    assert sushi_mod.sushi_min_version(config) == (1, 11, 0)
    target, reason = sushi_mod.resolve_sushi_target(mistral5_pack, str(fake_sushi))
    assert reason == "" and target.model_type == "mistral5"


def test_mistral5_pack_needs_sushi_1_11(mistral5_pack, fake_sushi, monkeypatch):
    _sushi_reporting(monkeypatch, "1.10.0")
    target, reason = sushi_mod.resolve_sushi_target(mistral5_pack, str(fake_sushi))
    assert target is None and "Sushi 1.11.0 or later" in reason


def test_params_json_without_sushi_block_is_not_a_model(tmp_path):
    from omlx.model_discovery import discover_models

    model = tmp_path / "models" / "Raw-Mistral"
    model.mkdir(parents=True)
    (model / "params.json").write_text(json.dumps({"dim": 1}))
    assert discover_models(tmp_path / "models") == {}
    assert sushi_mod.read_sushi_config(model) is None


@pytest.mark.parametrize(
    "value, extra, expected",
    [
        (None, [], []),
        (3, [], ["3"]),
        (200, [], ["64"]),  # Sushi's slot limit
        (8, ["--max-concurrent", "2"], ["2"]),  # extra args win, no repeat
        (8, ["--max-concurrent=2"], []),
    ],
)
def test_launch_passes_concurrency(
    fake_sushi, sushi_pack, tmp_path, value, extra, expected
):
    binary, _ = find_sushi_binary(str(fake_sushi))
    engine = SushiEngine(
        model_name=str(sushi_pack), model_id="m",
        target=SushiTarget(binary, "qwen4_exp", True), log_dir=tmp_path,
        options=SushiOptions(max_concurrent=value, extra_args=extra),
    )
    cmd = engine._serve_command(1)
    got = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--max-concurrent"]
    assert got == expected
