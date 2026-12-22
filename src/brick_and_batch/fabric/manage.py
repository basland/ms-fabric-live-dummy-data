"""install(), run(), status(), uninstall(), reset() and upgrade() inside Microsoft Fabric."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

from brick_and_batch._version import WORLD_VERSION, __version__
from brick_and_batch.config import ConfigError, GeneratorConfig, check_locked
from brick_and_batch.core.clock import EPOCH_ORDINAL, US_PER_DAY, US_PER_MINUTE, utc_to_local
from brick_and_batch.fabric import runtime
from brick_and_batch.fabric.notebook_template import (
    check_vcores,
    notebook_definition,
    notebook_name,
    render_notebook,
)
from brick_and_batch.fabric.onelake import LakehouseFiles, OneLakeTarget
from brick_and_batch.fabric.rest import FabricClient

STATE = "_generator"
TIME_ZONE = "W. Europe Standard Time"
JOB_TYPE = "RunNotebook"
DEFAULT_SCHEDULE_TIME = "02:00"
ACTIVE_JOB_STATES = ("notstarted", "inprogress")


class InstallError(RuntimeError):
    pass


class NotInstalledError(InstallError):
    pass


# -- helpers --------------------------------------------------------------------------------------


RUN_KEYS = ("world_digest", "company_slices")  # config.json keys owned by the runner
SIZING_KEYS = ("notebook_vcores", "workers")  # install options that only size the run (kept on reset)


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


def _package_files(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.relative_to(root).parts and p.suffix != ".pyc"
    )


def package_hash(root: Path | None = None) -> str:
    """Content hash of the package files (what is uploaded), independent of the version text."""
    root = root or _package_dir()
    h = hashlib.sha256()
    for p in _package_files(root):
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def package_path(digest: str) -> str:
    """Folder (under Files/) of an uploaded package: version plus content hash, so a changed
    development build never overwrites the package a running notebook imports from."""
    return f"{STATE}/package/{__version__}-{digest[:12]}"


def upload_package(files: LakehouseFiles, log: Callable[[str], None], digest: str | None = None) -> str:
    rel = package_path(digest or package_hash())
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "brick_and_batch"
        shutil.copytree(_package_dir(), dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        files.remove(rel)
        # notebookutils.fs.cp puts a copied folder inside the destination: Files/<rel>/brick_and_batch
        files.copy_local_dir(dest, rel)
    if not _package_present(files, rel):
        raise InstallError(f"The package was uploaded to Files/{rel} but is not readable there.")
    log(f"Uploaded package {__version__} to Files/{rel}")
    return rel


def _package_present(files: LakehouseFiles, rel: str | None) -> bool:
    return bool(rel) and files.exists(f"{rel}/brick_and_batch/__init__.py")


def _read_config(files: LakehouseFiles) -> dict[str, Any] | None:
    text = files.read_text(f"{STATE}/config.json")
    return json.loads(text) if text else None


def normalise_time(value: str) -> str:
    """``"2:5"`` -> ``"02:05"``; refuses anything that is not a time of day."""
    hh, sep, mm = str(value).strip().partition(":")
    if not (sep and hh.isdigit() and mm.isdigit() and 0 <= int(hh) < 24 and 0 <= int(mm) < 60):
        raise ConfigError(f"schedule_time must be HH:mm (00:00-23:59), got {value!r}")
    return f"{int(hh):02d}:{int(mm):02d}"


def next_slot(schedule_time: str, now: dt.datetime | None = None) -> dt.datetime:
    """The next occurrence of ``schedule_time`` in Europe/Amsterdam wall-clock time, after ``now``.

    A schedule that starts in the past triggers a run at once, on top of the seed run."""
    now = now or dt.datetime.now(dt.timezone.utc)
    us = int((now - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)) / dt.timedelta(microseconds=1))
    local = int(utc_to_local([us])[0])
    hh, mm = (int(x) for x in normalise_time(schedule_time).split(":"))
    day_start = local - local % US_PER_DAY
    slot = day_start + (hh * 60 + mm) * US_PER_MINUTE
    if slot <= local:
        slot += US_PER_DAY
    day = dt.date.fromordinal(EPOCH_ORDINAL + slot // US_PER_DAY)
    return dt.datetime(day.year, day.month, day.day, hh, mm)


def _schedule_body(
    schedule_time: str, enabled: bool = True, now: dt.datetime | None = None
) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "configuration": {
            "type": "Daily",
            "times": [schedule_time],
            "startDateTime": next_slot(schedule_time, now).strftime("%Y-%m-%dT%H:%M:%S"),
            "endDateTime": "2099-12-31T23:59:59",
            "localTimeZoneId": TIME_ZONE,
        },
    }


def _active_jobs(client: FabricClient, ws: str, notebook_id: str) -> list[dict[str, Any]]:
    jobs = client.list(f"workspaces/{ws}/items/{notebook_id}/jobs/instances")
    return [j for j in jobs if str(j.get("status", "")).lower() in ACTIVE_JOB_STATES]


def _requested_config(
    existing: dict[str, Any] | None,
    scale_factor: float | None,
    history_start_date: dt.date | str | None,
    seed: int | None,
    dirty_data_rate: float | None,
) -> GeneratorConfig:
    """Parameters left out are taken as installed; a first install uses the documented defaults."""
    if isinstance(history_start_date, str):
        history_start_date = dt.date.fromisoformat(history_start_date)
    given = {
        k: v
        for k, v in {
            "scale_factor": scale_factor,
            "history_start_date": history_start_date,
            "seed": seed,
            "dirty_data_rate": dirty_data_rate,
        }.items()
        if v is not None
    }
    if existing is None:
        return GeneratorConfig(**given)
    installed = GeneratorConfig.from_json(existing)
    return installed.replace(**given, world_version=WORLD_VERSION)


def _refuse_active_run(client: FabricClient, ws: str, nb: dict[str, Any] | None, action: str) -> None:
    if nb is not None and _active_jobs(client, ws, nb["id"]):
        raise InstallError(
            f"A run of '{nb['displayName']}' is in progress; wait for it to finish (or cancel it in the "
            f"Monitoring hub) before {action}."
        )


def _delete_schedules(client: FabricClient, ws: str, notebook_id: str) -> list[str]:
    path = f"workspaces/{ws}/items/{notebook_id}/jobs/{JOB_TYPE}/schedules"
    ids = [s["id"] for s in client.list(path)]
    for schedule_id in ids:
        client.delete(f"{path}/{schedule_id}")
    return ids


# -- install --------------------------------------------------------------------------------------


def install(
    scale_factor: float | None = None,
    history_start_date: dt.date | str | None = None,
    seed: int | None = None,
    dirty_data_rate: float | None = None,
    lakehouse_name: str = "BrickAndBatch",
    schedule_time: str | None = None,
    run_now: bool = True,
    reset: bool = False,
    *,
    vcores: int | None = None,
    workers: int | None = None,
    client: FabricClient | None = None,
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Install (or update) the generator in the current workspace. Idempotent.

    Parameters that are left out keep their installed value (on a first install: seed 42, scale
    factor 1, dirty-data rate 0.01, history from January 1 two years ago, schedule at 02:00).

    ``vcores``: size of the managed notebook (2, 4, 8, 16, 32 or 64; default 2 below scale factor
    100 and 16 from 100 on). ``workers``: processes that simulate the eight companies in parallel
    (default: one per vCore from scale factor 10 on, at most eight).
    """
    if vcores is not None:
        check_vcores(vcores)
    if workers is not None and int(workers) < 1:
        raise ValueError(f"workers must be at least 1, not {workers}")
    if schedule_time is not None:
        schedule_time = normalise_time(schedule_time)
    if isinstance(history_start_date, str):
        history_start_date = dt.date.fromisoformat(history_start_date)
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    lh = find_or_create_lakehouse(client, ws, lakehouse_name, log)
    files = (files_factory or (lambda w, lh_id: LakehouseFiles(w, lh_id)))(ws, lh["id"])

    existing = _read_config(files)
    sizing = {k: v for k, v in (existing or {}).items() if k in SIZING_KEYS}
    if vcores is not None:
        sizing["notebook_vcores"] = int(vcores)
    if workers is not None:
        sizing["workers"] = int(workers)
    cfg = _requested_config(existing, scale_factor, history_start_date, seed, dirty_data_rate)
    if existing is not None and not reset:
        check_locked(GeneratorConfig.from_json(existing), cfg)
    schedule_time = schedule_time or (existing or {}).get("schedule_time") or DEFAULT_SCHEDULE_TIME
    schedule_time = normalise_time(schedule_time)
    nb_name = notebook_name(lh["displayName"])
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), nb_name)
    active = _active_jobs(client, ws, nb["id"]) if nb is not None else []
    if existing is not None and reset:
        _refuse_active_run(client, ws, nb, "reset=True")
        log("reset=True: deleting generated tables and generator state")
        _reset_files(files)
        existing = None

    digest = package_hash()
    package_rel = (existing or {}).get("package_path")
    package_uploaded = False
    if existing is None or existing.get("package_sha") != digest or not _package_present(files, package_rel):
        package_rel = upload_package(files, log, digest)
        package_uploaded = True

    ipynb = render_notebook(
        vcores=sizing.get("notebook_vcores"),
        scale_factor=cfg.scale_factor,
        workspace_id=ws,
        lakehouse_id=lh["id"],
        lakehouse_name=lh["displayName"],
    )
    definition = notebook_definition(ipynb)
    if nb is None:
        log(f"Creating notebook '{nb_name}'")
        client.post(
            f"workspaces/{ws}/notebooks",
            {
                "displayName": nb_name,
                "description": f"Managed by brick_and_batch for lakehouse {lh['displayName']}; do not edit.",
                "definition": definition,
            },
        )
        nb = _find(client.list(f"workspaces/{ws}/notebooks"), nb_name)
        if nb is None:
            raise InstallError("Notebook was not found after creating it.")
    elif existing is None or existing.get("notebook_ipynb_sha") != _sha(ipynb):
        log(f"Updating notebook '{nb_name}'")
        client.post(f"workspaces/{ws}/notebooks/{nb['id']}/updateDefinition", {"definition": definition})

    schedules = client.list(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules")
    current = schedules[0] if schedules else None
    if current is None:
        log(f"Creating daily schedule at {schedule_time} ({TIME_ZONE})")
        body = _schedule_body(schedule_time)
        current = client.post(f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules", body) or {}
    elif current.get("configuration", {}).get("times") != [schedule_time] or not current.get("enabled", True):
        log(f"Updating schedule to {schedule_time}")
        client.patch(
            f"workspaces/{ws}/items/{nb['id']}/jobs/{JOB_TYPE}/schedules/{current['id']}",
            _schedule_body(schedule_time),
        )

    config_json = {
        **cfg.to_json(),
        # written by the first run (runner._check_world); a reinstall must keep them
        **{k: existing[k] for k in RUN_KEYS if existing and k in existing},
        **sizing,
        "package_version": __version__,
        "package_sha": digest,
        "package_path": package_rel,
        "workspace_id": ws,
        "lakehouse_id": lh["id"],
        "lakehouse_name": lh["displayName"],
        "notebook_id": nb["id"],
        "notebook_name": nb_name,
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
        old_rel = (existing or {}).get("package_path")
        if old_rel and old_rel != package_rel and not active:
            files.remove(old_rel)  # nothing runs from it any more
    else:
        log("Already installed with these parameters; nothing changed.")

    job = None
    if run_now and active:
        log(f"A run of '{nb_name}' is already queued or in progress; not starting another one.")
    elif run_now:
        job = client.post(
            f"workspaces/{ws}/items/{nb['id']}/jobs/instances?jobType={JOB_TYPE}", None, wait=False
        )
        log(
            f"Seed run started. Follow it in the Monitoring hub (notebook '{nb_name}'). "
            f"The first run generates history from {cfg.history_start_date} and can take a while."
        )
    return {
        "workspace_id": ws,
        "lakehouse_id": lh["id"],
        "notebook_id": nb["id"],
        "notebook_name": nb_name,
        "schedule_id": current.get("id"),
        "package_uploaded": package_uploaded,
        "changed": changed,
        "job": job,
        "run_in_progress": bool(active),
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -- run (inside the managed notebook) ------------------------------------------------------------


def _mount_config() -> dict[str, Any]:
    mount = runtime.default_lakehouse_mount()
    if mount is None:
        raise InstallError("No default lakehouse attached; run the managed notebook created by install().")
    try:
        with open(Path(mount) / "Files" / STATE / "config.json", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise NotInstalledError(
            "The generator is not installed in the default lakehouse; run install() first."
        ) from None


PARALLEL_FROM_SCALE = 10  # below, one process is faster than slices


def run(
    until: dt.date | str | None = None,
    time_budget_minutes: float | None = 100,
    max_days: int | None = None,
    refresh_sql_endpoint: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Generate every missing day up to ``until`` (default: yesterday). Used by the managed notebook.

    ``workers``: processes that simulate the companies in parallel; by default every vCore of the
    notebook from scale factor 10 on (decided at the seed run; see runner.slices)."""
    from brick_and_batch.runner.runner import run as run_generator

    cfg = _mount_config()
    if isinstance(until, str) and until:
        until = dt.date.fromisoformat(until)
    target = OneLakeTarget(
        cfg["workspace_id"], cfg["lakehouse_id"], runtime.default_lakehouse_mount() or "/lakehouse/default"
    )
    if workers is None:
        workers = cfg.get("workers")
    if workers is None:
        workers = (os.cpu_count() or 1) if float(cfg.get("scale_factor", 1)) >= PARALLEL_FROM_SCALE else 1
    result = run_generator(
        target,
        None,
        until=until or None,
        time_budget_minutes=time_budget_minutes,
        max_days=max_days,
        workers=workers,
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
    """Status of the generator in the default lakehouse of the current notebook: locked parameters,
    last completed date, days behind, lock, summary of the last run and row counts per table."""
    from brick_and_batch.api import status as local_status

    try:
        cfg = _mount_config()
    except NotInstalledError:
        return {"installed": False, "target": "the default lakehouse"}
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
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Remove the schedule and the managed notebook of one lakehouse (and the lakehouse when asked).
    Idempotent; refused while a run is in progress.

    Without ``delete_lakehouse`` the tables and the generator state stay: a later ``install()``
    continues where the last run stopped."""
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    removed = []
    lh = _find(client.list(f"workspaces/{ws}/lakehouses"), lakehouse_name)
    nb_name = notebook_name(lh["displayName"] if lh else lakehouse_name)
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), nb_name)
    _refuse_active_run(client, ws, nb, "uninstall()")
    if nb is not None:
        removed += [f"schedule {s}" for s in _delete_schedules(client, ws, nb["id"])]
        client.delete(f"workspaces/{ws}/notebooks/{nb['id']}")
        removed.append(f"notebook {nb_name}")
    if delete_lakehouse and lh is not None:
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
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Delete all erp/crm tables and the generator state. Run install() again afterwards.
    Idempotent; refused while a run is in progress.

    The schedule is removed too (``install()`` creates it again): without the state every nightly
    run would fail."""
    if not confirm:
        raise ValueError(
            "reset() deletes all generated tables and the generator state; call reset(confirm=True)."
        )
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    lh, _, files = _state_for(lakehouse_name, client, ws, files_factory)
    nb = _find(client.list(f"workspaces/{ws}/notebooks"), notebook_name(lh["displayName"]))
    _refuse_active_run(client, ws, nb, "reset()")
    if nb is not None:
        _delete_schedules(client, ws, nb["id"])
    _reset_files(files)
    log("Deleted the erp and crm tables and the generator state. Run install() to start over.")
    return {"reset": True}


def upgrade(
    lakehouse_name: str = "BrickAndBatch",
    *,
    reset: bool = False,
    client: FabricClient | None = None,
    files_factory: Callable[[str, str], LakehouseFiles] | None = None,
    workspace_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Switch an installation to the package version imported in this notebook.

    Install the new wheel first (``%pip install --no-deps <wheel>``), then call ``upgrade()``.
    A change of ``WORLD_VERSION`` changes generated data, including the master data of rows that
    already exist, so it is refused unless ``reset=True`` (start over with the same parameters).
    """
    client = client or FabricClient()
    ws = workspace_id or runtime.workspace_id()
    _, cfg, _ = _state_for(lakehouse_name, client, ws, files_factory)
    if cfg is None:
        raise InstallError("Not installed; run install() first.")
    if int(cfg.get("world_version", 0)) != WORLD_VERSION and not reset:
        raise InstallError(
            f"Package {__version__} has world version {WORLD_VERSION}; the installation has "
            f"{cfg.get('world_version')}. A new world version changes generated data: pass reset=True to "
            "start over with the same parameters, or keep using the installed package."
        )
    result = install(
        scale_factor=cfg["scale_factor"],
        history_start_date=cfg["history_start_date"],
        seed=cfg["seed"],
        dirty_data_rate=cfg["dirty_data_rate"],
        lakehouse_name=lakehouse_name,
        schedule_time=cfg.get("schedule_time"),
        run_now=reset,
        reset=reset,
        client=client,
        files_factory=files_factory,
        workspace_id=ws,
        log=log,
    )
    log(f"Upgraded to {__version__} (world version {WORLD_VERSION}).")
    return {**result, "package_version": __version__, "world_version": WORLD_VERSION}
