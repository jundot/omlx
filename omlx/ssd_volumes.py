# SPDX-License-Identifier: Apache-2.0
"""Identity and descriptor-relative I/O for optional SSD cache volumes."""

from __future__ import annotations

import errno
import logging
import os
import plistlib
import subprocess
import threading
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from uuid import UUID, uuid4

from .config import parse_ssd_min_free_size, validate_ssd_auto_ratio

_DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def read_only(path: Path) -> bool:
    """Never probe writability with a temporary file."""
    return bool(os.statvfs(path).f_flag & os.ST_RDONLY) or not os.access(path, os.W_OK)


def validate_volumes(values: list[dict]) -> list[dict]:
    """Require independent, explicitly provisioned volume identities."""
    if not isinstance(values, list):
        raise ValueError("ssd_cache_volumes must be a list")
    paths = set()
    ids = set()
    for spec in values:
        if not isinstance(spec, dict) or set(spec) != {
            "path",
            "auto_ratio",
            "min_free_size",
            "volume_uuid",
        }:
            raise ValueError("Invalid SSD volume fields")
        validate_ssd_auto_ratio(spec["auto_ratio"])
        if not all(
            isinstance(spec[k], str) for k in ("path", "volume_uuid", "min_free_size")
        ):
            raise ValueError("Invalid SSD volume strings")
        path = Path(spec["path"]).expanduser()
        identity = UUID(spec["volume_uuid"])
        parse_ssd_min_free_size(spec["min_free_size"])
        if (
            not path.is_absolute()
            or ".." in path.parts
            or path == Path("/")
            or path in paths
            or identity in ids
            or not identity.int
            or "\x00" in spec["path"]
        ):
            raise ValueError("Invalid or duplicate SSD volume")
        paths.add(path)
        ids.add(identity)
    return values


def verify_device(path: Path, expected: str, primary: Path) -> bool:
    """Resolve macOS VolumeUUID at attachment, never by drive label."""
    device = path.stat().st_dev
    if device in {
        primary.stat().st_dev,
        Path.home().stat().st_dev,
        Path("/").stat().st_dev,
    }:
        return False
    mount = path
    while mount.parent != mount and mount.parent.stat().st_dev == device:
        mount = mount.parent
    info = plistlib.loads(
        subprocess.check_output(
            ["/usr/sbin/diskutil", "info", "-plist", str(mount)], timeout=5
        )
    )
    return (
        info.get("MountPoint") == str(mount)
        and not info.get("Internal", True)
        and UUID(info["VolumeUUID"]) == UUID(expected)
    )


class Volume:
    """Bind a provisioned directory to its original mount and inode."""

    def __init__(self, path, directory, view, spec=None):
        self.path = path
        self.directory = directory
        self.view = view
        self.spec = spec
        self.identity = None
        self._state_lock = threading.RLock()
        self._anchor = None
        self._original = None

    def close(self):
        with self._state_lock:
            self.identity = None
            if self._anchor is not None:
                self._anchor.close()
                self._anchor = None

    @property
    def used(self):
        return self.directory.blocks.total_size + self.directory.gdn_sidecars.total_size

    def writable(self):
        if not self.online() or self.directory.read_only:
            return False
        try:
            return not read_only(self.path)
        except OSError as exc:
            self.failed(exc)
            return False

    def require_write(self):
        if not self.writable():
            code = errno.EROFS if self.online() else errno.ENODEV
            raise OSError(code, "SSD volume not writable")

    def failed(self, exc):
        if exc.errno == errno.EROFS:
            # Keep reads available; retry writes only after explicit rescan.
            self.directory.read_only = True
            return
        if exc.errno not in (errno.ENOENT, errno.EEXIST, errno.ECANCELED):
            logging.getLogger(__name__).warning("SSD %s offline: %s", self.path, exc)
            self.close()

    def attach(self, primary):
        with self._state_lock, ExitStack() as stack:
            fd = os.open(self.path, _DIR)
            stack.callback(os.close, fd)
            st = os.fstat(fd)
            if self.spec:
                try:
                    valid = verify_device(self.path, self.spec["volume_uuid"], primary)
                except (
                    subprocess.SubprocessError,
                    ValueError,
                    KeyError,
                    plistlib.InvalidFileException,
                ) as exc:
                    raise OSError("Cannot verify SSD identity") from exc
                if not valid:
                    raise OSError("Unexpected SSD device")
            if not os.path.samestat(st, self.path.lstat()):
                raise OSError("SSD directory changed")
            if self.spec and not self.online():
                self.close()
                self._anchor = stack.pop_all()
                self._root_fd = fd
            if (
                not self.spec
                and self._original is not None
                and not os.path.samestat(st, self._original)
            ):
                raise OSError("Primary SSD directory changed")
            self._original = st
            self.directory.read_only = False
            self.identity = st

    def online(self):
        with self._state_lock:
            try:
                identity = self.identity
                if (
                    identity is not None
                    and os.path.samestat(self.path.lstat(), identity)
                    and (
                        not self.spec
                        or os.path.samestat(os.fstat(self._root_fd), identity)
                    )
                ):
                    return True
            except OSError as exc:
                self.failed(exc)
            self.close()
            return False

    @contextmanager
    def folder(self, path, *, create=False):
        with ExitStack() as stack:
            with self._state_lock:
                identity = self.identity
                if identity is None or not self.online():
                    raise OSError("SSD directory unavailable")
                fd = os.dup(self._root_fd) if self.spec else os.open(self.path, _DIR)
            stack.callback(os.close, fd)
            if not os.path.samestat(os.fstat(fd), identity):
                raise OSError("SSD directory unavailable")
            for name in path.relative_to(self.path).parts:
                if name == "..":
                    raise ValueError("Invalid SSD directory")
                if create:
                    self.require_write()
                    with suppress(FileExistsError):
                        os.mkdir(name, 0o700, dir_fd=fd)
                fd = os.open(name, _DIR, dir_fd=fd)
                stack.callback(os.close, fd)
                if os.fstat(fd).st_dev != identity.st_dev:
                    raise OSError("Unexpected nested mount")
            yield fd

    @contextmanager
    def publish(self, path):
        with self.folder(path.parent, create=True) as parent:
            self.require_write()
            name = f".{uuid4().hex}.tmp"
            fd = os.open(
                name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent
            )
            try:
                with os.fdopen(fd, "wb") as stream:
                    yield stream
                    stream.flush()
                    os.fsync(stream.fileno())
                self.require_write()
                os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
                try:
                    os.fsync(parent)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                        raise
            except BaseException as exc:
                if isinstance(exc, OSError) and exc.errno == errno.EROFS:
                    self.failed(exc)
                elif self.writable():
                    with suppress(OSError):
                        os.unlink(name, dir_fd=parent)
                raise


class VolumeIndex:
    """Lookup across online roots; keep each directory's shared LRU independent."""

    def __init__(self, volumes, field, lock):
        self.volumes = volumes
        self.field = field
        self._lock = lock

    def _local(self, volume):
        if self.field == "view":
            return volume.view
        return getattr(volume.directory, self.field)

    def _online(self):
        return (self._local(v) for v in self.volumes.values() if v.online())

    def add(self, metadata):
        depth = 2 if self.field == "gdn_sidecars" else 1
        volume = self.volumes[metadata.file_path.parents[depth]]
        self._local(volume).add(metadata)

    def get(self, *key):
        for volume in self.volumes.values():
            entry = self._local(volume).get(*key)
            if entry is not None and volume.online():
                return entry
        return None

    def contains(self, *key):
        return self.get(*key) is not None

    def touch(self, *key):
        for volume in self.volumes.values():
            index = self._local(volume)
            if volume.online() and index.contains(*key):
                if volume.writable():
                    index.touch(*key)
                break

    def remove(self, *key):
        for volume in self.volumes.values():
            if not volume.online() or (self.field != "view" and not volume.writable()):
                continue
            entry = self._local(volume).remove(*key)
            if entry is not None:
                return entry
        return None

    def remove_key(self, key):
        return self.remove(key[1], key[0])

    def get_all_metadata(self):
        return [entry for index in self._online() for entry in index.get_all_metadata()]

    def get_all_keys(self):
        return [entry.key for entry in self.get_all_metadata()]

    def get_all_hashes(self):
        return [entry.block_hash for entry in self.get_all_metadata()]

    @property
    def count(self):
        return sum(index.count for index in self._online())

    @property
    def total_size(self):
        return sum(index.total_size for index in self._online())
