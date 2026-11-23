"""Generator state files in ``Files/_generator``: progress records, snapshots, lock and run logs.

Layout::

    config.json                  locked parameters, versions, item ids
    lock.json                    lease lock with heartbeat
    progress/00000012.json       write-once commit points (through_date + table versions)
    snapshots/00000012/          state snapshot of that commit point
    runs/<run_id>.json           run log
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import shutil
import socket
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

STALE_AFTER_SECONDS = 15 * 60  # a lock whose heartbeat is older than this is stale
HEARTBEAT_SECONDS = 60
KEEP_SNAPSHOTS = 2
KEEP_PROGRESS = 10
KEEP_RUN_LOGS = 30


@dataclass(frozen=True)
class Progress:
    """A commit point: every table version and the state snapshot belonging to ``through_date``.

    ``seeding`` is true from the first run until a run has caught up with its target date once;
    only then may superseded files be dropped without retention. ``last_vacuum`` is the UTC date of
    the last retention vacuum.
    """

    seq: int
    through_date: dt.date
    table_versions: dict[str, int]
    snapshot: str | None
    run_id: str
    world_version: int
    seeding: bool = False
    last_vacuum: dt.date | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "through_date": self.through_date.isoformat(),
            "table_versions": dict(sorted(self.table_versions.items())),
            "snapshot": self.snapshot,
            "run_id": self.run_id,
            "world_version": self.world_version,
            "seeding": self.seeding,
            "last_vacuum": self.last_vacuum.isoformat() if self.last_vacuum else None,
            "written_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Progress:
        lv = d.get("last_vacuum")
        return cls(
            seq=int(d["seq"]),
            through_date=dt.date.fromisoformat(d["through_date"]),
            table_versions={k: int(v) for k, v in d["table_versions"].items()},
            snapshot=d.get("snapshot"),
            run_id=d.get("run_id", ""),
            world_version=int(d.get("world_version", 0)),
            seeding=bool(d.get("seeding", False)),
            last_vacuum=dt.date.fromisoformat(lv) if lv else None,
        )

    def next(self, **changes: Any) -> Progress:
        return replace(self, **changes)


def write_once(path: Path, data: str) -> None:
    """Create ``path`` with ``data`` atomically; fail with FileExistsError when it exists.

    The content is written and fsynced in a temporary file that is then hard-linked to the final
    name, so a reader never sees a partial file. Storage without hard links falls back to an
    exclusive create."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise
    except OSError:  # pragma: no cover - file systems without hard links
        with open(path, "x", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    finally:
        tmp.unlink(missing_ok=True)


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
        """Newest readable record. A trailing record that cannot be parsed (a write torn by a crash
        on storage without atomic links) is removed: the record before it is still consistent."""
        for path in reversed(self.progress_files()):
            try:
                return Progress.from_json(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError):
                path.unlink(missing_ok=True)
        return None

    def write_progress(self, progress: Progress) -> Path:
        """Write-once commit point."""
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        path = self.progress_dir / f"{progress.seq:08d}.json"
        write_once(path, json.dumps(progress.to_json(), indent=1, sort_keys=True))
        return path

    def snapshot_path(self, seq: int) -> Path:
        return self.snapshot_dir / f"{seq:08d}"

    def prune(self) -> None:
        files = self.progress_files()
        for p in files[:-KEEP_PROGRESS]:
            p.unlink(missing_ok=True)
        keep = set()
        for p in reversed(self.progress_files()):
            try:
                snap = json.loads(p.read_text(encoding="utf-8")).get("snapshot")
            except ValueError:
                continue
            if snap:
                keep.add(snap)
            if len(keep) >= KEEP_SNAPSHOTS:
                break
        if self.snapshot_dir.exists():
            # snapshots newer than every record may belong to a chunk that is still being written
            newest = max(
                (int(k.rsplit("/", 1)[-1]) for k in keep if k.rsplit("/", 1)[-1].isdigit()), default=-1
            )
            for d in self.snapshot_dir.iterdir():
                if not d.is_dir() or f"snapshots/{d.name}" in keep:
                    continue
                if d.name.isdigit() and int(d.name) > newest:
                    continue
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


class LockLostError(RuntimeError):
    pass


class Lock:
    """Lease lock with a heartbeat thread.

    The lock file is created complete (see :func:`write_once`). A lock whose heartbeat is older
    than ``stale_after`` seconds is stale and is taken over by renaming it away, which only one
    contender can do. An unreadable lock counts as held until its file is older than
    ``stale_after``. While held, a background thread refreshes the heartbeat and checks that the
    lock still belongs to this run; :meth:`check` raises when it was lost."""

    def __init__(
        self,
        path: Path,
        run_id: str,
        stale_after: float = STALE_AFTER_SECONDS,
        heartbeat_every: float = HEARTBEAT_SECONDS,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.stale_after = stale_after
        self.heartbeat_every = heartbeat_every
        self.held = False
        self.lost = False
        self._acquired = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    def _payload(self) -> str:
        return json.dumps(
            {
                "run_id": self.run_id,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "acquired_at": self._acquired,
                "heartbeat_at": time.time(),
            }
        )

    def read(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None

    def _age(self, info: dict[str, Any] | None) -> float:
        if info is not None:
            return time.time() - float(info.get("heartbeat_at", 0))
        try:
            return time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return float("inf")

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            self._acquired = time.time()
            try:
                write_once(self.path, self._payload())
            except FileExistsError:
                info = self.read()
                age = self._age(info)
                if age < self.stale_after:
                    who = f"run {info.get('run_id')} on {info.get('host')}" if info else "an unknown run"
                    raise LockedError(
                        f"Another run holds the generator lock ({who}, last heartbeat {int(age)} s ago)."
                    ) from None
                with contextlib.suppress(FileNotFoundError):  # stale: only one contender can move it away
                    os.rename(self.path, self.path.with_name(f"{self.path.name}.stale.{uuid.uuid4().hex}"))
                continue
            self.held = True
            self._start_heartbeat()
            return
        raise LockedError("could not acquire the generator lock")

    def _start_heartbeat(self) -> None:
        if self.heartbeat_every <= 0:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._beat_loop, name="generator-lock-heartbeat", daemon=True)
        self._thread.start()

    def _beat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_every):
            with contextlib.suppress(OSError):  # transient storage error: the next beat retries
                self.heartbeat()

    def heartbeat(self) -> None:
        """Refresh the heartbeat if the lock is still ours; otherwise mark it lost."""
        if not self.held or self.lost:
            return
        with self._write_lock:
            info = self.read()
            if info is None or info.get("run_id") != self.run_id:
                self.lost = True
                return
            tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
            tmp.write_text(self._payload(), encoding="utf-8")
            tmp.replace(self.path)

    def check(self) -> None:
        """Raise when the lock was lost (taken over as stale by another run)."""
        if not self.held:
            return
        info = self.read()
        if self.lost or info is None or info.get("run_id") != self.run_id:
            self.lost = True
            raise LockLostError(
                "The generator lock was taken over by another run; stopping before the next commit point."
            )

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if self.held:
            with self._write_lock:
                info = self.read()
                if info is not None and info.get("run_id") == self.run_id:
                    self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self) -> Lock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
