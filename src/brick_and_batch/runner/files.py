"""Generator state files in ``Files/_generator``: progress records, snapshots, lock and run logs.

Layout::

    config.json                  locked parameters, versions, item ids
    lock.json                    lease lock with heartbeat
    progress/00000012.json       write-once commit points (through_date + table versions)
    snapshots/00000012/          state snapshot of that commit point
    runs/<run_id>.json           run log
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STALE_AFTER_SECONDS = 3 * 3600
KEEP_SNAPSHOTS = 3
KEEP_PROGRESS = 10
KEEP_RUN_LOGS = 30


@dataclass(frozen=True)
class Progress:
    seq: int
    through_date: dt.date
    table_versions: dict[str, int]
    snapshot: str | None
    run_id: str
    world_version: int

    def to_json(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "through_date": self.through_date.isoformat(),
            "table_versions": dict(sorted(self.table_versions.items())),
            "snapshot": self.snapshot,
            "run_id": self.run_id,
            "world_version": self.world_version,
            "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Progress:
        return cls(
            seq=int(d["seq"]),
            through_date=dt.date.fromisoformat(d["through_date"]),
            table_versions={k: int(v) for k, v in d["table_versions"].items()},
            snapshot=d.get("snapshot"),
            run_id=d.get("run_id", ""),
            world_version=int(d.get("world_version", 0)),
        )


class StateFiles:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.progress_dir = root / "progress"
        self.snapshot_dir = root / "snapshots"
        self.runs_dir = root / "runs"
        self.config_path = root / "config.json"
        self.lock_path = root / "lock.json"

    def ensure(self) -> None:
        for d in (self.root, self.progress_dir, self.snapshot_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)

    # -- progress ----------------------------------------------------------------------------------
    def progress_files(self) -> list[Path]:
        if not self.progress_dir.exists():
            return []
        return sorted(p for p in self.progress_dir.glob("*.json") if p.stem.isdigit())

    def latest_progress(self) -> Progress | None:
        files = self.progress_files()
        if not files:
            return None
        return Progress.from_json(json.loads(files[-1].read_text(encoding="utf-8")))

    def write_progress(self, progress: Progress) -> Path:
        """Write-once commit point (exclusive create)."""
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        path = self.progress_dir / f"{progress.seq:08d}.json"
        data = json.dumps(progress.to_json(), indent=1, sort_keys=True)
        with open(path, "x", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return path

    def snapshot_path(self, seq: int) -> Path:
        return self.snapshot_dir / f"{seq:08d}"

    def prune(self) -> None:
        files = self.progress_files()
        for p in files[:-KEEP_PROGRESS]:
            p.unlink(missing_ok=True)
        keep = set()
        for p in reversed(self.progress_files()):
            snap = json.loads(p.read_text(encoding="utf-8")).get("snapshot")
            if snap:
                keep.add(snap)
            if len(keep) >= KEEP_SNAPSHOTS:
                break
        if self.snapshot_dir.exists():
            for d in self.snapshot_dir.iterdir():
                if d.is_dir() and f"snapshots/{d.name}" not in keep:
                    shutil.rmtree(d, ignore_errors=True)
        if self.runs_dir.exists():
            logs = sorted(self.runs_dir.glob("*.json"))
            for p in logs[:-KEEP_RUN_LOGS]:
                p.unlink(missing_ok=True)

    def write_run_log(self, run_id: str, data: dict[str, Any]) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.runs_dir / f"{run_id}.json.tmp"
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str), encoding="utf-8")
        tmp.replace(self.runs_dir / f"{run_id}.json")

    def last_run_log(self) -> dict[str, Any] | None:
        if not self.runs_dir.exists():
            return None
        logs = sorted(self.runs_dir.glob("*.json"))
        return json.loads(logs[-1].read_text(encoding="utf-8")) if logs else None


class LockedError(RuntimeError):
    pass


class Lock:
    """Lease lock with heartbeat; a lock whose heartbeat is older than 3 hours is stale."""

    def __init__(self, path: Path, run_id: str, stale_after: float = STALE_AFTER_SECONDS) -> None:
        self.path = path
        self.run_id = run_id
        self.stale_after = stale_after
        self.held = False

    def _payload(self, acquired: float) -> str:
        return json.dumps(
            {
                "run_id": self.run_id,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "acquired_at": acquired,
                "heartbeat_at": time.time(),
            }
        )

    def read(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                with open(self.path, "x", encoding="utf-8") as f:
                    f.write(self._payload(time.time()))
                self.held = True
                self._acquired = time.time()
                return
            except FileExistsError:
                info = self.read()
                beat = float(info.get("heartbeat_at", 0)) if info else 0.0
                if info is not None and time.time() - beat < self.stale_after:
                    raise LockedError(
                        f"Another run holds the generator lock (run {info.get('run_id')} on {info.get('host')}, "
                        f"last heartbeat {int(time.time() - beat)} s ago)."
                    ) from None
                self.path.unlink(missing_ok=True)  # stale or unreadable lock
        raise LockedError("could not acquire the generator lock")

    def heartbeat(self) -> None:
        if not self.held:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(self._payload(getattr(self, "_acquired", time.time())), encoding="utf-8")
        tmp.replace(self.path)

    def release(self) -> None:
        if self.held:
            info = self.read()
            if info is None or info.get("run_id") == self.run_id:
                self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self) -> Lock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
