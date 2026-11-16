# SPDX-License-Identifier: Apache-2.0
"""Run ServerProcess restart health regressions compiled with swiftc."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2]
CASES = (
    "restart_after_stale_status",
    "manual_start_during_backoff",
    "probe_after_exit",
    "live_status_fallback",
    "reuse_running_sandboxed_server",
)


@pytest.fixture(scope="module")
def health_harness(tmp_path_factory):
    if sys.platform != "darwin":
        pytest.skip("ServerProcess uses macOS frameworks")
    compiler = shutil.which("swiftc")
    if compiler is None:
        pytest.skip("Install the Xcode Command Line Tools to run Swift regressions")
    directory = tmp_path_factory.mktemp("server-process-health")
    source = directory / "ServerProcessHealth.swift"
    # ServerProcess references SecureServer/SecureServerLaunch, so the shared
    # definitions have to be in the same compilation unit. Use the real file
    # rather than a stub: a stub would let the harness pass while the shipped
    # spawn path drifted away from it.
    source.write_text(
        (APP / "Sources/SecureServer/SecureServerShared.swift").read_text()
        + "\n"
        + (APP / "Sources/Server/ServerProcess.swift")
        .read_text()
        .replace("import AppKit\n", "")
        + "\n"
        + (APP / "Tests/Fixtures/ServerProcessHealthHarness.swift").read_text()
    )
    executable = directory / "health-tests"
    result = subprocess.run(
        [
            compiler,
            "-swift-version",
            "6",
            "-parse-as-library",
            # DEBUG so SecureServer honours OMLX_SECURE_MODE_STATE_PATH and the
            # scenarios do not depend on this machine's real sandbox record.
            "-D",
            "DEBUG",
            str(source),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return executable


@pytest.mark.parametrize("scenario", CASES)
def test_server_process_health(health_harness, tmp_path, scenario):
    # Stands in for Python and ignores the serve arguments.
    child = tmp_path / "child"
    child.write_text("#!/bin/sh\nexec /bin/sleep 30\n")
    child.chmod(0o755)
    env = dict(os.environ)
    # Keep the harness off this machine's real Secure Server record: where the
    # mode is enabled, ServerProcess rightly refuses to spawn locally and every
    # scenario would fail for an unrelated reason. A missing file reads as off,
    # which is the state a fresh CI runner has.
    env["OMLX_SECURE_MODE_STATE_PATH"] = str(tmp_path / "secure-server-off.json")
    result = subprocess.run(
        [str(health_harness), str(tmp_path), str(child), scenario],
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS {scenario}" in result.stdout


RESOLVER_MAIN = """
enum AppConfig {
    static func httpURL(host: String, port: Int, path: String) -> URL? {
        URL(string: "http://\\(host):\\(port)\\(path)")
    }
}

struct PortConflict {
    let pid: pid_t?
    let isOMLX: Bool
}

@main
struct Probe {
    static func main() {
        let arg = CommandLine.arguments[1]
        if let port = Int(arg) {
            let conflict = PortConflictResolver(host: "127.0.0.1", port: port).conflictSync()
            print("isOMLX=\\(conflict.isOMLX) pid=\\(conflict.pid.map { String($0) } ?? "nil")")
        } else {
            print(PortConflictResolver.omlxPID(healthBody: Data(arg.utf8)).map { String($0) } ?? "nil")
        }
    }
}
"""

OMLX_STUB = """
import json, os, socket, sys
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer

host, port = sys.argv[1], int(sys.argv[2])
pid = int(sys.argv[3]) if len(sys.argv) > 3 else os.getpid()
body = json.dumps(
    {"status": "healthy", "default_model": None, "engine_pool": None, "mcp": None, "pid": pid}
).encode()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

class Server(TCPServer):
    allow_reuse_address = True
    address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

server = Server((host, port), Handler)
print("ready", flush=True)
server.serve_forever()
"""


@pytest.fixture(scope="module")
def resolver_probe(tmp_path_factory):
    if sys.platform != "darwin" or shutil.which("swiftc") is None:
        pytest.skip("Needs swiftc on macOS")
    directory = tmp_path_factory.mktemp("resolver-probe")
    source = directory / "Probe.swift"
    source.write_text(
        (APP / "Sources/Server/PortConflictResolver.swift").read_text() + RESOLVER_MAIN
    )
    executable = directory / "probe"
    subprocess.run(
        ["swiftc", "-parse-as-library", str(source), "-o", str(executable)],
        check=True,
        timeout=120,
    )
    return executable


def _probe(executable, arg):
    result = subprocess.run(
        [str(executable), arg], capture_output=True, text=True, timeout=20
    )
    return result.stdout.strip()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"status": "healthy", "pid": 123}, "nil"),
        ({"status": "healthy", "default_model": None, "engine_pool": None}, "nil"),
        (
            {
                "status": "healthy",
                "default_model": None,
                "engine_pool": None,
                "mcp": None,
                "pid": 123,
            },
            "123",
        ),
    ],
)
def test_omlx_pid_needs_omlx_health_body(resolver_probe, body, expected):
    assert _probe(resolver_probe, json.dumps(body)) == expected


@pytest.mark.parametrize("relayed", [False, True])
def test_port_conflict_acts_only_on_the_pid_that_answered(resolver_probe, relayed):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    stubs = []

    def stub(*args):
        process = subprocess.Popen(
            [sys.executable, "-c", OMLX_STUB, *args],
            stdout=subprocess.PIPE,
            text=True,
        )
        stubs.append(process)
        assert process.stdout.readline().strip() == "ready"
        return process

    try:
        if relayed:
            owner = stub("127.0.0.1", port, "1")
            expected = f"isOMLX=false pid={owner.pid}"
        else:
            stub("::1", port)
            owner = stub("127.0.0.1", port)
            expected = f"isOMLX=true pid={owner.pid}"
        assert _probe(resolver_probe, port) == expected
    finally:
        for process in stubs:
            process.kill()
            process.wait()
