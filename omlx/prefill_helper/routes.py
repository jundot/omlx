# SPDX-License-Identifier: Apache-2.0
"""Admin API for the Prefill Accelerator, on both Macs.

This Mac: candidate helpers for a model, the model's helper status and the
copy / retry / stop actions, also while files are copied before the model
loads. The helper Mac: what it is lending and a Stop.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from .. import __version__
from ..cluster.registry import get_device_registry
from ..model_settings import a8_prefill_on
from ..oqh import format as oqh_format
from . import agent, launcher
from .adapters import adapter_for_model
from .lending import active_lending, forget_host, recorded_host
from .manager import (
    computer_name,
    file_prep,
    fit_layers,
    helper_budget,
    helper_reserve,
    no_gpu,
    prepare,
    this_host,
    transport_for,
)

router = APIRouter(prefix="/admin/api/prefill-helper", tags=["prefill-helper"])

_get_engine_pool: Callable[[], Any] = lambda: None  # noqa: E731
# The helper sends up to ~180 MB/s on the tested models: 5 GbE carries that
# with room to spare, 2.5 GbE with little.
_FULL_SPEED_MBPS = 5000


def set_engine_pool_getter(getter: Callable[[], Any]) -> None:
    global _get_engine_pool
    _get_engine_pool = getter


def _entry(model_id: str) -> Any:
    pool = _get_engine_pool()
    entry = pool.get_entry(model_id) if pool is not None else None
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return entry


def _saved_settings(model_id: str) -> Any:
    settings = getattr(_get_engine_pool(), "_settings_manager", None)
    return settings.get_settings(model_id) if settings is not None else None


def _adapter(entry: Any) -> Any:
    return adapter_for_model(
        getattr(entry, "config_model_type", None),
        getattr(entry, "engine_type", None),
        getattr(entry, "model_path", None),
    )


def _as_is(settings: Any) -> bool:
    fp16 = getattr(settings, "activation_fp16_enabled", False)
    return not (fp16 or a8_prefill_on(settings))


def prepare_unloaded(entry: Any, settings: Any) -> None:
    """Copy the helper's files for a saved choice before the model loads."""
    adapter = _adapter(entry)
    if adapter is None or getattr(entry.engine, "prefill_helper", None) is not None:
        return
    prepare(
        entry.model_path,
        adapter,
        getattr(settings, "prefill_helper_node_id", None),
        getattr(settings, "prefill_helper_layers", None),
        as_is=_as_is(settings),
    )


def helper_status(entry: Any) -> dict | None:
    """The loaded model's helper, else the copy made before it loads."""
    manager = getattr(entry.engine, "prefill_helper", None)
    if manager is not None:
        return manager.status()
    prep = file_prep(entry.model_path)
    return prep.status() if prep is not None else None


def _candidate(device: dict[str, Any], model_path: str, adapter: Any) -> dict:
    caps = device.get("caps") or {}
    row = {
        "node_id": device["node_id"],
        "name": device["friendly_name"],
        "chip": caps.get("chip"),
        "ram_gb": caps.get("ram_gb"),
    }
    transport = transport_for(device["node_id"])
    try:
        target = transport.resolve_target(device["node_id"])
        info = transport.remote_info(target)
    except launcher.LaunchError as error:
        return {**row, "online": False, "reason": str(error)}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {**row, "online": False, "reason": str(error)}
    shared, per_layer = adapter.memory_plan(model_path)
    limit = adapter.split_limit(len(per_layer))
    held = fit_layers(
        shared, per_layer, helper_budget(info), limit, helper_reserve(info)
    )
    lending = info.get("lending")
    if lending:
        lending = {
            "host": lending.get("host"),
            "model": Path(str(lending.get("model") or "")).name,
        }
        if lending == {"host": computer_name(), "model": Path(model_path).name}:
            # The helper already runs for this model.
            lending = None
    return {
        **row,
        "online": True,
        "link": target.link,
        "device": info.get("device"),
        "version": info.get("version"),
        "version_ok": transport.incompatible(
            info, adapter, row["name"], oqh_format.checkpoint_version(model_path)
        )
        is None,
        "update_to": agent.MIN_HELPER_VERSION if agent.outdated(info) else None,
        "layers_fit": held,
        "budget": info.get("budget"),
        "on_battery": bool(info.get("on_battery")),
        "lending": lending,
        "searching": agent.searching(info),
    }


@router.get("/candidates")
async def candidates(model_id: str) -> dict:
    """Paired Macs and whether each can help this model."""
    entry = _entry(model_id)
    adapter = _adapter(entry)
    if adapter is None:
        raise HTTPException(
            status_code=400, detail="This model has no Prefill Accelerator."
        )
    devices = get_device_registry().paired()
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=max(1, min(len(devices), 4))) as pool:
        rows = await asyncio.gather(
            *[
                loop.run_in_executor(pool, _candidate, d, entry.model_path, adapter)
                for d in devices
            ]
        )
    return {"version": __version__, "devices": rows}


def _check(node_id: str) -> dict:
    """The accelerator checks for one paired Mac, as rows of key, status, detail."""
    registry = get_device_registry()
    device = registry.get(node_id) if registry.is_paired(node_id) else None
    if device is None:
        raise HTTPException(status_code=404, detail="This Mac is not paired.")
    # This Mac is that Mac's host now, not its helper.
    forget_host(node_id)
    rows = []
    transport = transport_for(node_id)
    try:
        target = transport.resolve_target(node_id)
    except (launcher.LaunchError, OSError, subprocess.SubprocessError) as error:
        rows.append({"key": transport.VIA, "status": "fail", "detail": str(error)})
        return {"node_id": node_id, "name": device["friendly_name"], "rows": rows}
    rows.append({"key": transport.VIA, "status": "pass", "detail": target.endpoint})
    fast = (
        target.link in ("thunderbolt", "rdma")
        or (target.speed_mbps or 0) >= _FULL_SPEED_MBPS
    )
    link = {
        "key": "link",
        "status": "pass" if fast else "warn",
        "detail": target.link,
        "speed_mbps": target.speed_mbps,
        "fix": " ".join(target.warnings),
    }
    rows.append(link)
    try:
        info = transport.remote_info(target, host=this_host())
    except (launcher.LaunchError, OSError, subprocess.SubprocessError) as error:
        rows.append({"key": "version", "status": "fail", "detail": str(error)})
        return {"node_id": node_id, "name": target.name, "rows": rows}
    theirs = info.get("link_mbps")
    if theirs and target.speed_mbps and theirs < target.speed_mbps:
        # A helper daemon reports the speed of its own end; the slower end
        # sets the speed of the link.
        link["speed_mbps"] = theirs
        if theirs < _FULL_SPEED_MBPS:
            link["status"] = "warn"
    problem = transport.incompatible(info, None, target.name)
    version = {
        "key": "version",
        "status": "pass" if problem is None else "fail",
        "detail": info.get("version"),
    }
    if "contracts" in info:
        # A helper daemon has its own version; the model families it can
        # serve decide, not an equal version. An older release only warns.
        version.update(families=sorted(info["contracts"]), fix=problem or "")
        update = None if problem else agent.outdated(info)
        if update:
            version.update(status="warn", fix=update)
    else:
        version["expected"] = __version__
    rows.append(version)
    budgets = helper_budget(info)
    memory = {
        "key": "memory",
        "status": "pass" if sum(budgets) > 0 else "fail",
        "bytes": sum(budgets),
    }
    if "budgets" in info:
        memory["gpus"] = len(budgets)
        if not budgets:
            memory["fix"] = no_gpu(info, target.name)
    rows.append(memory)
    rows.append({"key": "disk", "status": "pass", "bytes": info.get("disk_free")})
    if "on_battery" in info:
        rows.append(
            {"key": "power", "status": "warn" if info["on_battery"] else "pass"}
        )
    return {"node_id": node_id, "name": target.name, "rows": rows}


@router.get("/check")
async def check(node_id: str) -> dict:
    """Whether a paired Mac can serve as a prefill helper."""
    return await asyncio.get_running_loop().run_in_executor(None, _check, node_id)


def _copies(node_id: str, delete: str | None = None) -> dict:
    if not get_device_registry().is_paired(node_id):
        raise HTTPException(status_code=404, detail="This Mac is not paired.")
    transport = transport_for(node_id)
    try:
        target = transport.resolve_target(node_id)
        if delete:
            transport.delete_copies(target, [delete])
        return transport.list_copies(target)
    except (launcher.LaunchError, OSError, subprocess.SubprocessError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@router.get("/copies")
async def copies(node_id: str) -> dict:
    """Model copies this Mac made on a paired Mac, and its free disk."""
    return await asyncio.get_running_loop().run_in_executor(None, _copies, node_id)


@router.post("/copies/delete")
async def delete_copy(node_id: str, name: str) -> dict:
    """Remove one model copy from a paired Mac (never its own model folders)."""
    return await asyncio.get_running_loop().run_in_executor(
        None, _copies, node_id, name
    )


@router.get("/models/{model_id}")
async def model_status(model_id: str) -> dict:
    return helper_status(_entry(model_id)) or {"state": "unloaded"}


@router.post("/models/{model_id}/{action}")
async def model_action(model_id: str, action: str) -> dict:
    if action not in ("check", "copy", "retry", "stop"):
        raise HTTPException(status_code=404, detail=f"Unknown action: {action}")
    entry = _entry(model_id)
    manager = getattr(entry.engine, "prefill_helper", None)
    if manager is not None:
        if action != "check":
            {"copy": manager.copy_files, "retry": manager.retry, "stop": manager.stop}[
                action
            ]()
        return manager.status()
    prep = file_prep(entry.model_path)
    if action == "check":
        # Whether a saved helper already has the files; nothing is copied.
        settings = _saved_settings(model_id)
        node_id = getattr(settings, "prefill_helper_node_id", None)
        if prep is None and node_id and _adapter(entry) is not None:
            prepare(
                entry.model_path,
                _adapter(entry),
                node_id,
                getattr(settings, "prefill_helper_layers", None),
                check_only=True,
                as_is=_as_is(settings),
            )
        return helper_status(entry) or {"state": "unloaded"}
    if prep is None:
        raise HTTPException(
            status_code=409, detail="Load the model to use the Prefill Accelerator."
        )
    if action == "copy":
        prep.copy_files()
    elif action == "stop":
        prep.cancel()
    else:
        prepare(entry.model_path, prep.adapter, prep.node_id, prep.layers, restart=True)
    return helper_status(entry) or {"state": "unloaded"}


@router.get("/lending")
async def lending() -> dict:
    """On the helper Mac: the running helper and the Mac that set this one up."""
    marker = active_lending()
    host = recorded_host()
    registry = get_device_registry()
    device = (
        registry.get(host["node_id"])
        if host and registry.is_paired(host["node_id"])
        else None
    )
    # A host that is no longer paired here no longer uses this Mac.
    helps = (
        {
            "node_id": host["node_id"],
            "name": device.get("friendly_name") or host["name"],
        }
        if device
        else None
    )
    return {"active": marker is not None, **(marker or {}), "helps": helps}


@router.post("/lending/stop")
async def stop_lending() -> dict:
    marker = active_lending()
    if marker is None:
        return {"active": False}
    # The worker tells its host it was stopped here, so the host stays off.
    os.kill(int(marker["pid"]), signal.SIGTERM)
    return {"active": False, "stopped": True}


@router.post("/lending/forget")
async def forget_lending_host(node_id: str) -> dict:
    forget_host(node_id)
    return await lending()
