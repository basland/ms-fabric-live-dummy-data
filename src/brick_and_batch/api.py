"""Public Python API for local folders: run, status and reset.

Inside Microsoft Fabric use :mod:`brick_and_batch.fabric` (install, run, status, uninstall,
reset, upgrade), which wraps the same runner around a OneLake target.
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Any

from brick_and_batch.config import GeneratorConfig, read_config
from brick_and_batch.core.clock import local_yesterday
from brick_and_batch.runner.files import Lock, StateFiles
from brick_and_batch.runner.runner import RunResult
from brick_and_batch.runner.runner import run as _run
from brick_and_batch.schema import TABLES
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.target import LocalTarget, Target


def _target(target: str | Path | Target) -> Target:
    return target if isinstance(target, Target) else LocalTarget(target)


def run_local(
    path: str | Path | Target,
    *,
    seed: int | None = None,
    scale_factor: float | None = None,
    history_start_date: dt.date | None = None,
    dirty_data_rate: float | None = None,
    until: dt.date | None = None,
    max_days: int | None = None,
    time_budget_minutes: float | None = None,
    **kwargs: Any,
) -> RunResult:
    """Generate into a local folder (lakehouse layout). Parameters are locked at the first run."""
    target = _target(path)
    files = StateFiles(target.state_dir)
    existing = read_config(files.config_path)
    config = None
    if existing is None or any(
        v is not None for v in (seed, scale_factor, history_start_date, dirty_data_rate)
    ):
        base = existing or GeneratorConfig()
        config = base.replace(
            **{
                k: v
                for k, v in {
                    "seed": seed,
                    "scale_factor": scale_factor,
                    "history_start_date": history_start_date,
                    "dirty_data_rate": dirty_data_rate,
                }.items()
                if v is not None
            }
        )
    return _run(
        target, config, until=until, max_days=max_days, time_budget_minutes=time_budget_minutes, **kwargs
    )


def row_counts(target: Target) -> dict[str, int]:
    """Row counts from Delta metadata (no data scan)."""
    store = DeltaStore(target)
    out = {}
    for t in TABLES.values():
        if not store.exists(t):
            continue
        dt_ = store._open(t)
        try:
            actions = dt_.get_add_actions(flatten=True)
            out[t.full_name] = int(sum(v for v in actions.column("num_records").to_pylist() if v is not None))
        except Exception:  # pragma: no cover - metadata without statistics
            out[t.full_name] = store.read(t, [t.primary_key]).num_rows
    return out


def status(path: str | Path | Target, *, with_counts: bool = True) -> dict[str, Any]:
    target = _target(path)
    files = StateFiles(target.state_dir)
    cfg = read_config(files.config_path)
    if cfg is None:
        return {"installed": False, "target": target.describe()}
    latest = files.latest_progress()
    through = latest.through_date if latest else None
    yesterday = local_yesterday()
    lock = Lock(files.lock_path, "status").read()
    return {
        "installed": True,
        "target": target.describe(),
        "parameters": cfg.locked,
        "last_completed_date": through.isoformat() if through else None,
        "days_behind": max(0, (yesterday - through).days) if through else None,
        "lock": lock,
        "last_run": files.last_run_log(),
        "row_counts": row_counts(target) if with_counts else None,
    }


def reset(path: str | Path | Target, *, confirm: bool = False) -> dict[str, Any]:
    """Delete all generated tables and the generator state (local folders only)."""
    if not confirm:
        raise ValueError("reset() deletes all generated tables and state; call it with confirm=True.")
    target = _target(path)
    if not isinstance(target, LocalTarget):
        raise TypeError("use brick_and_batch.fabric.reset() inside Fabric")
    removed = []
    for schema in sorted({t.schema for t in TABLES.values()}):
        d = target.root / "Tables" / schema
        if d.exists():
            shutil.rmtree(d)
            removed.append(str(d))
    if target.state_dir.exists():
        shutil.rmtree(target.state_dir)
        removed.append(str(target.state_dir))
    return {"removed": removed}
