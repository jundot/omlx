# SPDX-License-Identifier: Apache-2.0
"""Run generated benchmark code in a resource-limited Python subprocess.

The child sets RLIMIT_CPU, RLIMIT_FSIZE and, where supported, RLIMIT_AS. The
host enforces the memory limit from the child's RSS. A ``preexec_fn`` child
forked from the threaded server can hang before exec while it holds the
listening socket.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import tempfile
import time

import psutil

_LAUNCHER = """\
import os, resource, sys
mem, cpu, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
for limit, value in (
    (resource.RLIMIT_AS, mem),
    (resource.RLIMIT_FSIZE, mem),
    (resource.RLIMIT_CPU, cpu),
):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
sys.argv = [path]
sys.path[0] = os.path.dirname(path)
with open(path) as f:
    code = compile(f.read(), path, "exec")
exec(code, {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})
"""

_MEMORY_POLL_INTERVAL_SECONDS = 0.01


def _wait_for_child(
    process: subprocess.Popen, memory_limit_bytes: int, timeout: float
) -> tuple[bool, bool]:
    deadline = time.monotonic() + timeout
    memory_exceeded = timed_out = False
    try:
        monitor = psutil.Process(process.pid)
        while not (memory_exceeded or timed_out):
            time.sleep(_MEMORY_POLL_INTERVAL_SECONDS)
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            with contextlib.suppress(psutil.NoSuchProcess):
                memory_exceeded = monitor.memory_info().rss > memory_limit_bytes
            timed_out = time.monotonic() >= deadline
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(process.pid, signal.SIGKILL)
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
    return memory_exceeded or usage.ru_maxrss > memory_limit_bytes, timed_out


def run_limited_python(
    script_path: str,
    memory_limit_bytes: int,
    cpu_limit_seconds: int,
    *,
    timeout: float,
    input: str = "",
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a script and stop it when its RSS exceeds ``memory_limit_bytes``."""
    command = [
        "python3",
        "-c",
        _LAUNCHER,
        str(memory_limit_bytes),
        str(cpu_limit_seconds),
        script_path,
    ]
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8") as stdin_file,
        tempfile.TemporaryFile("w+", encoding="utf-8") as stdout_file,
        tempfile.TemporaryFile("w+", encoding="utf-8") as stderr_file,
    ):
        stdin_file.write(input)
        stdin_file.seek(0)
        process = subprocess.Popen(
            command,
            stdin=stdin_file,
            stdout=stdout_file,
            stderr=stderr_file,
            env=env,
        )
        memory_exceeded, timed_out = _wait_for_child(
            process, memory_limit_bytes, timeout
        )
        if memory_exceeded:
            limit_mib = memory_limit_bytes // (1024 * 1024)
            return subprocess.CompletedProcess(
                command,
                process.returncode or 1,
                "",
                f"Memory limit exceeded ({limit_mib} MiB)\n",
            )
        if timed_out:
            raise subprocess.TimeoutExpired(command, timeout)
        stdout_file.seek(0)
        stderr_file.seek(0)
        return subprocess.CompletedProcess(
            command, process.returncode, stdout_file.read(), stderr_file.read()
        )
