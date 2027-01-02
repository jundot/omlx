# SPDX-License-Identifier: Apache-2.0
"""GIL-free native reader for Engram row runs, compiled on first use.

The C source is embedded so an installed wheel needs no build step or external
dependency; if no C compiler is available the caller uses the Python fallback.
"""

import atexit
import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock

_C_SOURCE = r"""
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    int fd;
    const int64_t *runs;   // 4 int64 per run: low, high, offset, length
    size_t n_runs;
    const int64_t *inner;  // byte offset of each unique row inside its run
    uint8_t *target;       // n_unique * row_bytes
    int64_t row_bytes;
    atomic_size_t next;
    atomic_int error;      // 0 ok, -1 truncated, >0 errno
} Job;

static void fail(Job *job, int err) {
    int expected = 0;
    atomic_compare_exchange_strong(&job->error, &expected, err);
}

static void *run_worker(void *arg) {
    Job *job = (Job *)arg;
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;
    while (!atomic_load(&job->error)) {
        size_t i = atomic_fetch_add_explicit(&job->next, 1, memory_order_relaxed);
        if (i >= job->n_runs) break;
        const int64_t *r = job->runs + 4 * i;
        int64_t low = r[0], high = r[1], offset = r[2], length = r[3];
        int64_t contiguous = (high - low) * job->row_bytes;
        uint8_t *buf;
        if (length == contiguous) {
            buf = job->target + low * job->row_bytes;
        } else {
            if ((uint64_t)length > scratch_cap) {
                uint8_t *grown = realloc(scratch, (size_t)length);
                if (grown == NULL) {
                    fail(job, ENOMEM);
                    break;
                }
                scratch = grown;
                scratch_cap = (size_t)length;
            }
            buf = scratch;
        }
        int64_t got = 0;
        while (got < length) {
            ssize_t n = pread(job->fd, buf + got, (size_t)(length - got),
                              (off_t)(offset + got));
            if (n > 0) {
                got += n;
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            fail(job, n == 0 ? -1 : errno);
            break;
        }
        if (atomic_load(&job->error)) break;
        if (buf == scratch) {
            for (int64_t row = low; row < high; ++row) {
                memcpy(job->target + row * job->row_bytes,
                       buf + job->inner[row], (size_t)job->row_bytes);
            }
        }
    }
    free(scratch);
    return NULL;
}

// Returns 0 on success, -1 on truncated input, or a positive errno.
int omlx_read_runs(int fd, int worker_count, const int64_t *runs, size_t n_runs,
                   const int64_t *inner, uint8_t *target, int64_t row_bytes) {
    Job job;
    job.fd = fd;
    job.runs = runs;
    job.n_runs = n_runs;
    job.inner = inner;
    job.target = target;
    job.row_bytes = row_bytes;
    atomic_init(&job.next, 0);
    atomic_init(&job.error, 0);
    if (worker_count < 1) worker_count = 1;
    if ((size_t)worker_count > n_runs) worker_count = (int)n_runs;
    pthread_t *threads = NULL;
    int spawned = 0;
    if (worker_count > 1) {
        threads = calloc((size_t)(worker_count - 1), sizeof(pthread_t));
        if (threads == NULL) return ENOMEM;
        for (int i = 0; i < worker_count - 1; ++i) {
            if (pthread_create(&threads[spawned], NULL, run_worker, &job) != 0) break;
            ++spawned;
        }
    }
    run_worker(&job);
    for (int i = 0; i < spawned; ++i) pthread_join(threads[i], NULL);
    free(threads);
    return atomic_load(&job.error);
}
"""

_LIB = None
_TRIED = False
_TMPDIR = None
_LOAD_LOCK = Lock()


def _load():
    global _LIB, _TRIED, _TMPDIR
    if _LIB is not None or _TRIED:
        return _LIB
    with _LOAD_LOCK:
        if _LIB is not None or _TRIED:
            return _LIB
        compiler = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
        if compiler is None:
            _TRIED = True
            return None
        try:
            _TMPDIR = tempfile.mkdtemp(prefix="omlx-row-runs-")
            atexit.register(shutil.rmtree, _TMPDIR, ignore_errors=True)
            src = Path(_TMPDIR) / "row_runs.c"
            suffix = "dylib" if sys.platform == "darwin" else "so"
            lib_path = Path(_TMPDIR) / f"row_runs.{suffix}"
            src.write_text(_C_SOURCE)
            cmd = [compiler, "-O2", "-std=c11", "-fPIC", "-shared"]
            if sys.platform != "darwin":
                cmd.append("-pthread")
            cmd += [str(src), "-o", str(lib_path)]
            subprocess.run(cmd, check=True, capture_output=True)
            lib = ctypes.CDLL(str(lib_path))
            lib.omlx_read_runs.argtypes = (
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int64,
            )
            lib.omlx_read_runs.restype = ctypes.c_int
            _LIB = lib
        except (OSError, subprocess.CalledProcessError, AttributeError):
            _LIB = None
        _TRIED = True
        return _LIB


def read_runs(fd, worker_count, runs, inner, target, row_bytes):
    """Fill ``target`` for ``runs`` without holding the GIL.

    Returns 0 on success, -1 on truncation, or a positive errno.
    """
    lib = _load()
    if lib is None:
        return None
    int64_p = ctypes.POINTER(ctypes.c_int64)
    return lib.omlx_read_runs(
        fd,
        worker_count,
        runs.ctypes.data_as(int64_p),
        runs.shape[0],
        inner.ctypes.data_as(int64_p),
        target.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        row_bytes,
    )
