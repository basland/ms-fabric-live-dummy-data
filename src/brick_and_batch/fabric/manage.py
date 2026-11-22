"""install(), run(), status(), uninstall(), reset() and upgrade() inside Microsoft Fabric."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import tempfile
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

from brick_and_batch._version import WORLD_VERSION, __version__
from brick_and_batch.config import ConfigError, GeneratorConfig, check_locked, default_history_start
from brick_and_batch.fabric import runtime
from brick_and_batch.fabric.notebook_template import NOTEBOOK_NAME, notebook_definition, render_notebook
from brick_and_batch.fabric.onelake import LakehouseFiles, OneLakeTarget
from brick_and_batch.fabric.rest import FabricClient

STATE = "_generator"
TIME_ZONE = "W. Europe Standard Time"
JOB_TYPE = "RunNotebook"


class InstallError(RuntimeError):
    pass


# -- helpers --------------------------------------------------------------------------------------


def _find(items: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for it in items:
        if it.get("displayName", "").lower() == name.lower():
            return it
    return None


def find_or_create_lakehouse(
    client: FabricClient, ws: str, name: str, log: Callable[[str], None]
) -> dict[str, Any]:
    lh = _find(client.list(f"workspaces/{ws}/lakehouses"), name)
    if lh is None:
        log(f"Creating lakehouse '{name}' with schemas enabled")
        client.post(
            f"workspaces/{ws}/lakehouses",
            {
                "displayName": name,
                "creationPayload": {"enableSchemas": True},
                "description": "Brick & Batch ERP/CRM dummy data (schemas erp and crm).",
            },
        )
        lh = _find(client.list(f"workspaces/{ws}/lakehouses"), name)
        if lh is None:
            raise InstallError(f"Lakehouse '{name}' was not found after creating it.")
    detail = client.get(f"workspaces/{ws}/lakehouses/{lh['id']}")
    props = (detail or {}).get("properties", {})
    if "defaultSchema" not in props:
        raise InstallError(
            f"Lakehouse '{name}' exists but has schemas disabled. Use another lakehouse_name, or delete it "
            "and run install() again (schemas cannot be enabled on an existing lakehouse)."
        )
    return {**lh, **(detail or {})}


def _package_dir() -> Path:
    root = resources.files("brick_and_batch")
    path = Path(str(root))
    if not path.is_dir():  # pragma: no cover - zipped installs
        raise InstallError("brick_and_batch must be installed as a regular (unzipped) package")
    return path


def upload_package(files: LakehouseFiles, log: Callable[[str], None]) -> str:
    rel = f"{STATE}/package/{__version__}"
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "brick_and_batch"
        shutil.copytree(_package_dir(), dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        files.remove(rel)
        files.copy_local_dir(Path(tmp), rel)
    log(f"Uploaded package {__version__} to Files/{rel}")
    return rel


def _read_config(files: LakehouseFiles) -> dict[str, Any] | None:
    text = files.read_text(f"{STATE}/config.json")
    return json.loads(text) if text else None


def _schedule_body(schedule_time: str, enabled: bool = True) -> dict[str, Any]:
    start = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    return {
        "enabled": enabled,
        "configuration": {
            "type": "Daily",
            "times": [schedule_time],
            "startDateTime": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "endDateTime": "2099-12-31T23:59:59",
            "localTimeZoneId": TIME_ZONE,
        },
    }


# -- install --------------------------------------------------------------------------------------


def install(
    scale_factor: float = 1,
    history_start_date: dt.date | str | None = None,
    seed: int = 42,
    dirty_data_rate: float = 0.01,
    lakehouse_name: str = "BrickAndBatch",
    schedule_time: str = "02:00",
    run_now: bool = True,
    reset: bool = False,
    *,
    client: FabricClient | None = None,
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Install (or update) the generator in the current workspace. Idempotent."""
    if isinstance(history_start_date, str):
        history_start_date = dt.date.fromisoformat(history_start_date)
    cfg = GeneratorConfig(
        seed=seed,
        scale_factor=scale_factor,
        history_start_date=history_start_date or default_history_start(),
        dirty_data_rate=dirty_data_rate,
    )
    hh, _, mm = schedule_time.partition(":")
    if not (hh.isdigit() and mm.isdigit() and 0 <= int(hh) < 24 and 0 <= int(mm) < 60):
        raise ConfigError("schedule_time must be HH:MM")
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    lh = find_or_create_lakehouse(client, ws, lakehouse_name, log)
    files = (files_factory or (lambda w, lh_id: LakehouseFiles(w, lh_id)))(ws, lh["id"])

    existing = _read_config(files)
    if existing is not None and not reset:
        check_locked(GeneratorConfig.from_json(existing), cfg)
    if existing is not None and reset:
        log("reset=True: deleting generated tables and generator state")
        _reset_files(files)
        existing = None

    package_rel = None
    if existing is None or existing.get("package_version") != __version__:
        package_rel = upload_package(files, log)

    ipynb = render_notebook(
        scale_factor=cfg.scale_factor,
        workspace_id=ws,
        lakehouse_id=lh["id"],
        lakehouse_name=lh["displayName"],
    )
    definition = notebook_definition(ipynb)
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), NOTEBOOK_NAME)
    if nb is None:
        log(f"Creating notebook '{NOTEBOOK_NAME}'")
        client.post(
            f"workspaces/{ws}/notebooks",
            {
                "displayName": NOTEBOOK_NAME,
                "description": "Managed by brick_and_batch; do not edit.",
                "definition": definition,
            },
        )
        nb = _find(client.list(f"workspaces/{ws}/notebooks"), NOTEBOOK_NAME)
        if nb is None:
            raise InstallError("Notebook was not found after creating it.")
    elif existing is None or existing.get("notebook_ipynb_sha") != _sha(ipynb):
        log(f"Updating notebook '{NOTEBOOK_NAME}'")
        client.post(f"workspaces/{ws}/notebooks/{nb['id']}/updateDefinition", {"definition": definition})

    schedules = client.list(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules")
    wanted = _schedule_body(schedule_time)
    current = schedules[0] if schedules else None
    if current is None:
        log(f"Creating daily schedule at {schedule_time} ({TIME_ZONE})")
        current = client.post(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules", wanted) or {}
    elif current.get("configuration", {}).get("times") != [schedule_time] or not current.get("enabled", True):
        log(f"Updating schedule to {schedule_time}")
        client.patch(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules/{current['id']}", wanted)

    config_json = {
        **cfg.to_json(),
        "package_version": __version__,
        "workspace_id": ws,
        "lakehouse_id": lh["id"],
        "lakehouse_name": lh["displayName"],
        "notebook_id": nb["id"],
        "schedule_id": current.get("id"),
        "schedule_time": schedule_time,
        "notebook_ipynb_sha": _sha(ipynb),
    }
    changed = existing is None or any(
        existing.get(k) != v for k, v in config_json.items() if k != "installed_at"
    )
    if changed:
        config_json["installed_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        files.write_text(f"{STATE}/config.json", json.dumps(config_json, indent=2, sort_keys=True))
    else:
        log("Already installed with these parameters; nothing changed.")

    job = None
    if run_now:
        job = client.post(
            f"workspaces/{ws}/items/{nb['id']}/jobs/instances?jobType={JOB_TYPE}", None, wait=False
        )
        log(
            f"Seed run started. Follow it in the Monitoring hub (notebook '{NOTEBOOK_NAME}'). "
            f"The first run generates history from {cfg.history_start_date} and can take a while."
        )
    return {
        "workspace_id": ws,
        "lakehouse_id": lh["id"],
        "notebook_id": nb["id"],
        "schedule_id": current.get("id"),
        "package_uploaded": package_rel is not None,
        "changed": changed,
        "job": job,
    }


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- run (inside the managed notebook) ------------------------------------------------------------


def _mount_config() -> dict[str, Any]:
    mount = runtime.default_lakehouse_mount()
    if mount is None:
        raise InstallError("No default lakehouse attached; run the managed notebook created by install().")
    with open(Path(mount) / "Files" / STATE / "config.json", encoding="utf-8") as f:
        return json.load(f)


def run(
    until: dt.date | str | None = None,
    time_budget_minutes: float | None = 100,
    max_days: int | None = None,
    refresh_sql_endpoint: bool = True,
) -> dict[str, Any]:
    """Generate every missing day up to ``until`` (default: yesterday). Used by the managed notebook."""
    from brick_and_batch.runner.runner import run as run_generator

    cfg = _mount_config()
    if isinstance(until, str) and until:
        until = dt.date.fromisoformat(until)
    target = OneLakeTarget(
        cfg["workspace_id"], cfg["lakehouse_id"], runtime.default_lakehouse_mount() or "/lakehouse/default"
    )
    result = run_generator(
        target, None, until=until or None, time_budget_minutes=time_budget_minutes, max_days=max_days
    ).to_json()
    if refresh_sql_endpoint and result.get("days_generated"):
        result["sql_endpoint_refresh"] = refresh_sql_metadata(cfg["workspace_id"], cfg["lakehouse_id"])
    return result


def refresh_sql_metadata(workspace_id: str, lakehouse_id: str, client: FabricClient | None = None) -> str:
    """Ask the SQL analytics endpoint to pick up the new Delta versions (best effort)."""
    try:
        client = client or FabricClient()
        lh = client.get(f"workspaces/{workspace_id}/lakehouses/{lakehouse_id}") or {}
        endpoint = (lh.get("properties") or {}).get("sqlEndpointProperties", {}).get("id")
        if not endpoint:
            return "skipped: no SQL endpoint yet"
        client.post(f"workspaces/{workspace_id}/sqlEndpoints/{endpoint}/refreshMetadata", {}, wait=True)
        return "ok"
    except Exception as exc:  # the data is committed; a failed refresh must not fail the run
        return f"failed: {str(exc)[:200]}"


def status(*, with_counts: bool = True) -> dict[str, Any]:
    """Status of the generator in the default lakehouse of the current notebook."""
    from brick_and_batch.api import status as local_status

    cfg = _mount_config()
    target = OneLakeTarget(
        cfg["workspace_id"], cfg["lakehouse_id"], runtime.default_lakehouse_mount() or "/lakehouse/default"
    )
    return local_status(target, with_counts=with_counts)


def _state_for(
    lakehouse_name: str,
    client: FabricClient,
    ws: str,
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, LakehouseFiles]:
    lh = _find(client.list(f"workspaces/{ws}/lakehouses"), lakehouse_name)
    if lh is None:
        raise InstallError(f"Lakehouse '{lakehouse_name}' not found in this workspace.")
    files = (files_factory or (lambda w, lh_id: LakehouseFiles(w, lh_id)))(ws, lh["id"])
    return lh, _read_config(files), files


def uninstall(
    delete_lakehouse: bool = False,
    lakehouse_name: str = "BrickAndBatch",
    *,
    client: FabricClient | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Remove the schedule and the managed notebook (and the lakehouse when asked). Idempotent."""
    client = client or FabricClient()
    ws = runtime.workspace_id()
    removed = []
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), NOTEBOOK_NAME)
    if nb is not None:
        for s in client.list(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules"):
            client.delete(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules/{s['id']}")
            removed.append(f"schedule {s['id']}")
        client.delete(f"workspaces/{ws}/notebooks/{nb['id']}")
        removed.append(f"notebook {NOTEBOOK_NAME}")
    if delete_lakehouse:
        lh = _find(client.list(f"workspaces/{ws}/lakehouses"), lakehouse_name)
        if lh is not None:
            client.delete(f"workspaces/{ws}/lakehouses/{lh['id']}")
            removed.append(f"lakehouse {lakehouse_name}")
    log("Removed: " + (", ".join(removed) if removed else "nothing (not installed)"))
    return {"removed": removed}


def _reset_files(files: LakehouseFiles) -> None:
    ws_root = files.root[: -len("/Files")]
    for schema in ("erp", "crm"):
        path = f"{ws_root}/Tables/{schema}"
        if files.fs.exists(path):
            files.fs.rm(path, True)
    files.remove(STATE)


def reset(
    confirm: bool = False,
    lakehouse_name: str = "BrickAndBatch",
    *,
    client: FabricClient | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Delete all erp/crm tables and the generator state. Run install() again afterwards."""
    if not confirm:
        raise ValueError(
            "reset() deletes all generated tables and the generator state; call reset(confirm=True)."
        )
    client = client or FabricClient()
    _, _, files = _state_for(lakehouse_name, client, runtime.workspace_id())
    _reset_files(files)
    log("Deleted the erp and crm tables and the generator state. Run install() to start over.")
    return {"reset": True}


def upgrade(
    lakehouse_name: str = "BrickAndBatch",
    *,
    reset: bool = False,
    allow_world_change: bool = False,
    client: FabricClient | None = None,
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Switch an installation to the package version imported in this notebook.

    Install the new wheel first (``%pip install --no-deps <wheel>``), then call ``upgrade()``.
    A change of ``WORLD_VERSION`` changes generated data and is refused unless ``reset=True``
    (start over) or ``allow_world_change=True`` (keep history, new days follow the new world).
    """
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    lh, cfg, files = _state_for(lakehouse_name, client, ws, files_factory)
    if cfg is None:
        raise InstallError("Not installed; run install() first.")
    if int(cfg.get("world_version", 0)) != WORLD_VERSION and not (reset or allow_world_change):
        raise InstallError(
            f"Package {__version__} has world version {WORLD_VERSION}; the installation has {cfg.get('world_version')}. "
            "Upgrading changes generated data: pass reset=True to start over or allow_world_change=True to continue."
        )
    if reset:
        return install(
            scale_factor=cfg["scale_factor"],
            history_start_date=cfg["history_start_date"],
            seed=cfg["seed"],
            dirty_data_rate=cfg["dirty_data_rate"],
            lakehouse_name=lakehouse_name,
            schedule_time=cfg.get("schedule_time", "02:00"),
            reset=True,
            client=client,
            files_factory=files_factory,
            workspace_id=ws,
            log=log,
        )
    upload_package(files, log)
    cfg["package_version"] = __version__
    cfg["world_version"] = WORLD_VERSION
    files.write_text(f"{STATE}/config.json", json.dumps(cfg, indent=2, sort_keys=True))
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), NOTEBOOK_NAME)
    if nb is not None:
        ipynb = render_notebook(
            scale_factor=cfg["scale_factor"],
            workspace_id=ws,
            lakehouse_id=lh["id"],
            lakehouse_name=lh["displayName"],
        )
        client.post(
            f"workspaces/{ws}/notebooks/{nb['id']}/updateDefinition",
            {"definition": notebook_definition(ipynb)},
        )
    log(f"Upgraded to {__version__} (world version {WORLD_VERSION}).")
    return {"package_version": __version__, "world_version": WORLD_VERSION}
