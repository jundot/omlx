# SPDX-License-Identifier: Apache-2.0
"""Run generated benchmark code in a resource-limited Python subprocess.

The child sets RLIMIT_CPU and, where supported, RLIMIT_AS. The host enforces
the memory limit from the child's RSS. A ``preexec_fn`` child forked from the
threaded server can hang before exec while it holds the listening socket.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time

import psutil

_LAUNCHER = """\
import os, resource, sys
mem, cpu, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
for limit, value in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_CPU, cpu)):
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
# ru_maxrss is bytes on macOS and kilobytes on Linux.
_RUSAGE_MAXRSS_BYTES = 1 if sys.platform == "darwin" else 1024


def _kill(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(process.pid, signal.SIGKILL)


def _wait_for_child(
    process: subprocess.Popen, memory_limit_bytes: int, timeout: float
) -> tuple[int, bool, bool]:
    deadline = time.monotonic() + timeout
    monitor = None
    memory_exceeded = False
    timed_out = False
    try:
        if memory_limit_bytes > 0:
            with contextlib.suppress(psutil.NoSuchProcess):
                monitor = psutil.Process(process.pid)
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            if monitor is not None:
                try:
                    rss = monitor.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
                else:
                    if rss > memory_limit_bytes:
                        memory_exceeded = True
                        _kill(process)
                        break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill(process)
                break
            time.sleep(_MEMORY_POLL_INTERVAL_SECONDS)
        if process.returncode is None:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
    except BaseException:
        if process.returncode is None:
            _kill(process)
            try:
                _, status, _ = os.wait4(process.pid, 0)
            except ChildProcessError:
                pass
            else:
                process.returncode = os.waitstatus_to_exitcode(status)
        raise
    if memory_limit_bytes > 0:
        peak_rss = usage.ru_maxrss * _RUSAGE_MAXRSS_BYTES
        if peak_rss > memory_limit_bytes:
            memory_exceeded = True
    return process.returncode, memory_exceeded, timed_out


def run_limited_python(
    script_path: str,
    memory_limit_bytes: int,
    cpu_limit_seconds: int,
    *,
    timeout: float,
    input: str | None = None,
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
    with contextlib.ExitStack() as stack:
        stdout_file = stack.enter_context(tempfile.TemporaryFile())
        stderr_file = stack.enter_context(tempfile.TemporaryFile())
        if input is None:
            stdin = subprocess.DEVNULL
        else:
            stdin_file = stack.enter_context(tempfile.TemporaryFile())
            stdin_file.write(input.encode())
            stdin_file.seek(0)
            stdin = stdin_file
        process = subprocess.Popen(
            command,
            stdin=stdin,
            stdout=stdout_file,
            stderr=stderr_file,
            env=env,
        )
        returncode, memory_exceeded, timed_out = _wait_for_child(
            process, memory_limit_bytes, timeout
        )
        stdout_file.seek(0)
        stdout = stdout_file.read().decode()
        stderr_file.seek(0)
        stderr = stderr_file.read().decode()
    if memory_exceeded:
        if returncode == 0:
            returncode = 1
        limit_mib = memory_limit_bytes // (1024 * 1024)
        stderr = f"Memory limit exceeded ({limit_mib} MiB)\n{stderr}"
    elif timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)
