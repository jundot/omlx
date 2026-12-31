# SPDX-License-Identifier: Apache-2.0
"""The control channel: a paired host asks, the helper answers.

The connection that starts a prefill session or opens an oQh search session
owns it: when that connection ends, the GPU workers stop and their memory is
free.
"""

from __future__ import annotations

import logging
import select
import socket
import threading
import time
from collections.abc import Collection
from contextlib import suppress
from typing import Any

import numpy as np

from . import CONTROL_VERSION, DATA_PROTOCOL, __version__, checkpoint, gpus, wire
from .files import FileError, ModelStore
from .state import State
from .supervisor import RESERVE_BYTES

logger = logging.getLogger("omlx_cuda_helper.control")

# One pushed chunk plus slack for its header.
MAX_CHUNK = 32 << 20
SEARCH_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
_SEARCH_UNACKED_MS = 25_000


def _closed(sock: socket.socket) -> bool:
    """Whether the host is gone; it sends nothing while it waits for a reply."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        return bool(readable) and not sock.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True


class ControlServer:
    def __init__(
        self,
        state: State,
        store: ModelStore,
        supervisor: Any,
        contracts: dict[str, int],
        *,
        oqh: dict[str, tuple[int, ...]] | None = None,
        streams: Collection[str] = (),
        gpu_indices: list[int] | None = None,
        bind: str = "",
        port: int = 0,
    ):
        self.state, self.store, self.supervisor = state, store, supervisor
        self.contracts, self.gpu_indices = contracts, gpu_indices
        self.oqh, self.streams = oqh or {}, streams
        self._listeners = [socket.create_server((bind, port), reuse_port=False)]
        self.port: int = self._listeners[0].getsockname()[1]
        if not bind and socket.has_ipv6:
            # A direct cable without DHCP reaches this machine over IPv6
            # link-local only.
            with suppress(OSError):
                self._listeners.append(
                    socket.create_server(("::", self.port), family=socket.AF_INET6)
                )

    def start(self) -> None:
        for listener in self._listeners:
            threading.Thread(
                target=self._accept,
                args=(listener,),
                name="omlx-helper-control",
                daemon=True,
            ).start()

    def stop(self) -> None:
        for listener in self._listeners:
            listener.close()

    def _accept(self, listener: socket.socket) -> None:
        while True:
            try:
                sock, peer = listener.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve,
                args=(sock, peer),
                name="omlx-helper-host",
                daemon=True,
            ).start()

    def _serve(self, sock: socket.socket, peer: tuple) -> None:
        owner = object()
        store = ModelStore(self.store.root)
        try:
            wire.tune(sock)
            sock.settimeout(10)
            # Nothing is trusted yet: a tiny header and no payload.
            meta, _ = wire.recv(sock, max_header=1024, max_bytes=0)
            node_id = str(meta.get("node_id") or "")
            key = self.state.cluster_key(node_id)
            if (
                meta.get("op") != "control"
                or meta.get("v") != CONTROL_VERSION
                or key is None
            ):
                return
            wire.authenticate(sock, wire.control_key(key), server=True)
            sock.settimeout(None)
            wire.send(
                sock,
                {
                    "op": "hello",
                    "v": CONTROL_VERSION,
                    "version": __version__,
                    "node_id": self.state.node_id,
                },
            )
            while True:
                meta, arrays = wire.recv(sock, max_bytes=MAX_CHUNK)
                out: dict[str, wire.HostArray] = {}
                try:
                    if meta.get("op") == "trellis_search":
                        reply, out = self._search(meta, arrays, owner)
                    else:
                        reply = self._handle(
                            meta, arrays, owner, store, node_id, key, sock
                        )
                # A full disk or a missing file is the helper's answer, not a
                # lost connection: _handle reads and writes no frame.
                except (
                    FileError,
                    OSError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as error:
                    reply = {"op": "error", "error": str(error)}
                    if "id" in meta:
                        reply["id"] = meta["id"]
                wire.send(sock, reply, out)
        except (OSError, wire.ProtocolError):
            pass
        finally:
            store.close()
            self.supervisor.stop(owner)
            sock.close()

    def _search(
        self, meta: dict[str, Any], arrays: dict[str, wire.HostArray], owner: object
    ) -> tuple[dict[str, Any], dict[str, wire.HostArray]]:
        code, tiles = str(meta["code"]), arrays["tiles"][0]
        if (
            code not in SEARCH_CODES
            or tiles.dtype != np.float32
            or tiles.shape[1:] != (64, 4)
        ):
            raise ValueError(
                f"a search takes float32 tiles [n, 64, 4] of a code in {SEARCH_CODES}"
            )
        start = time.perf_counter()
        found = self.supervisor.search(owner, code, tiles)
        seconds = time.perf_counter() - start
        return {"op": "ok", "id": meta["id"], "seconds": seconds}, found

    def _handle(
        self,
        meta: dict[str, Any],
        arrays: dict[str, wire.HostArray],
        owner: object,
        store: ModelStore,
        node_id: str,
        key: bytes,
        sock: socket.socket,
    ) -> dict[str, Any]:
        op = meta.get("op")
        address = sock.getsockname()
        local = address[0]
        if sock.family == socket.AF_INET6 and address[3]:
            # The data port listens on the link this connection came in on.
            local = f"{local}%{socket.if_indextoname(address[3])}"
        running = self.supervisor.model_dir()
        if op == "ping":
            return {"op": "ok"}
        if op == "info":
            total, available = gpus.memory()
            found = gpus.gpus(self.gpu_indices)
            error = "" if found else gpus.smi_error()
            if error:
                logger.warning("no GPU is left: %s", error)
            reply = {
                "op": "ok",
                "version": __version__,
                "data_protocol": DATA_PROTOCOL,
                "contracts": self.contracts,
                "oqh": {t: 1 for t, versions in self.oqh.items() if 1 in versions},
                "oqh_versions": {t: list(v) for t, v in self.oqh.items()},
                "streams": list(self.streams),
                "gpus": found,
                "gpu_error": error,
                "reserve": RESERVE_BYTES,
                "ram": total,
                "ram_available": available,
                "disk_free": gpus.disk_free(self.store.root),
                "link_mbps": gpus.link_mbps(local),
                "links": gpus.links(),
                "session": self.supervisor.status(),
            }
            if found:
                reply["trellis_search"] = {
                    "v": 1,
                    "codes": list(SEARCH_CODES),
                    "gpus": len(found),
                }
            return reply
        if op == "probe":
            files = {str(k): int(v) for k, v in (meta.get("files") or {}).items()}
            return {
                "op": "ok",
                **store.probe(str(meta.get("name") or ""), files, running),
            }
        if op == "put":
            data = arrays["data"][0]
            store.write(
                str(meta["name"]),
                str(meta["file"]),
                int(meta["size"]),
                int(meta["offset"]),
                memoryview(data).cast("B"),
                int(meta["crc"]),
                bool(meta.get("last")),
            )
            return {"op": "ok"}
        if op == "delete":
            names = [str(n) for n in meta.get("names") or []]
            return {"op": "ok", "free": store.delete(names, running)}
        if op == "plan":
            folder = str(store.folder(str(meta["model"])))
            plans = self.supervisor.plan(
                folder, str(meta["model_type"]), int(meta["layers"])
            )
            return {"op": "ok", "plans": plans}
        if op == "start":
            model_type = str(meta["model_type"])
            if self.contracts.get(model_type) != meta.get("contract"):
                raise RuntimeError(
                    f"this helper has contract {self.contracts.get(model_type)} for "
                    f"{model_type}, the host asked for {meta.get('contract')}"
                )
            folder = store.folder(str(meta["model"]))
            # A folder without its config fails later, in the stage load.
            config = folder / "config.json"
            found = checkpoint.oqh_version(
                checkpoint.load_config(folder) if config.exists() else {}
            )
            if found is not None and found not in self.oqh.get(model_type, ()):
                raise RuntimeError(
                    f"this helper does not read oQh weights (version {found}) "
                    f"of {model_type}"
                )
            ready = self.supervisor.start(
                owner,
                model_dir=str(folder),
                model_type=model_type,
                layers=int(meta["layers"]),
                warm_tokens=int(meta.get("warm_tokens") or 8192),
                host={"node_id": node_id, "name": str(meta.get("host_name") or "")},
                token=wire.data_token(key, bytes.fromhex(str(meta["session"]))),
                bind=local,
                stream=bool(meta.get("stream")) and model_type in self.streams,
                cancelled=lambda: _closed(sock),
            )
            return {"op": "ready", **ready}
        if op == "stop":
            self.supervisor.stop(owner)
            return {"op": "ok"}
        if op == "trellis_search_open":
            name = str(self.state.hosts().get(node_id, {}).get("name") or "")
            host = {"node_id": node_id, "name": name}
            found = self.supervisor.open_search(owner, host)
            if hasattr(socket, "TCP_USER_TIMEOUT"):
                sock.setsockopt(
                    socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, _SEARCH_UNACKED_MS
                )
            return {"op": "ok", "ok": True, "gpus": found}
        raise RuntimeError(f"unknown op: {op!r}")
