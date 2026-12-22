"""The single entry point: ``run()`` = seed run + nightly run + on-demand run.

``run`` catches up every missing business day up to ``until`` (default: yesterday in
Europe/Amsterdam) and never leaves gaps:

1. take the lease lock; recover tables ahead of the last commit point;
2. bootstrap on the very first run (create all tables, commit point 0);
3. load the state snapshot of the last commit point;
4. per chunk (a month, ISO week or day depending on the scale factor, always ending on a day
   boundary): simulate day by day, flush buffered rows and patches whenever the row budget is
   exceeded and at the end of the chunk, save a state snapshot and write the write-once
   progress record (the commit point);
5. stop after the current chunk when the time budget is used up; the next run continues.

A rerun when everything is up to date creates zero Delta commits.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import queue
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Protocol

import pyarrow as pa

from brick_and_batch._version import WORLD_VERSION, __version__
from brick_and_batch.config import (
    SINGLE_NODE_SCALE_LIMIT,
    GeneratorConfig,
    check_locked,
    read_config,
    write_config,
)
from brick_and_batch.core.clock import local_yesterday
from brick_and_batch.runner import partitions
from brick_and_batch.runner.faults import NO_FAULTS, Faults
from brick_and_batch.runner.files import Lock, LockedError, Progress, StateFiles
from brick_and_batch.runner.partitions import MonthLookup
from brick_and_batch.runner.profile import Profile
from brick_and_batch.runner.recovery import recover
from brick_and_batch.runner.slices import MAX_THREADS, SlicePool
from brick_and_batch.schema.registry import Table
from brick_and_batch.sim.frame import DayOutput, to_arrow
from brick_and_batch.sim.state import State
from brick_and_batch.storage.delta_store import COMPACT_PARTITION_FILES, DeltaStore
from brick_and_batch.storage.target import Target

DEFAULT_ROW_BUDGET = 2_000_000
WRITE_AHEAD_CHUNKS = 2  # chunks that may wait for the writer thread (bounds buffered memory)
PATCH_BUDGET_FACTOR = 4  # with a custom row budget, patches are merged early beyond 4x that budget
# With the default row budget, patches are merged at the end of a chunk or beyond 40 M patch rows.
# A MERGE rewrites every file it touches whatever the number of patches (late loyalty claims touch
# receipts of the previous month too), so fewer, larger merges are much cheaper: on Fabric at scale
# factor 1,000 an 8 M budget merged every 2-3 days and rewrote 108 M pos_transaction rows each time
# for a few tens of thousands of updates. 40 M patch rows take a few GB.
DEFAULT_PATCH_BUDGET = 40_000_000
PARALLEL_WRITES = 4
MAINTENANCE_MAX_FILES = 40  # compact a table when it has at least this many files
VACUUM_HOURS = 168  # 7 days
VACUUM_INTERVAL_DAYS = 7
CATCH_UP_DAYS = 7  # seeding runs generating more days than this vacuum superseded files per chunk


class Simulation(Protocol):
    tables: list[Table]

    def initial_state(self) -> State: ...

    def simulate_day(self, state: State, day: dt.date) -> DayOutput: ...

    def publish(self, table: Table, data: pa.Table, *, patch: bool) -> pa.Table: ...


SimulationFactory = Callable[[GeneratorConfig], Simulation]


def default_simulation(config: GeneratorConfig) -> Simulation:
    from brick_and_batch.sim.simulation import BrickAndBatchSimulation

    return BrickAndBatchSimulation(config)


# -- chunking -------------------------------------------------------------------------------------


def chunk_end(day: dt.date, unit: str) -> dt.date:
    if unit == "month":
        nxt = dt.date(day.year + (day.month == 12), day.month % 12 + 1, 1)
        return nxt - dt.timedelta(days=1)
    if unit == "week":
        return day + dt.timedelta(days=7 - day.isoweekday())
    return day


def chunks(start: dt.date, end: dt.date, unit: str) -> Iterator[list[dt.date]]:
    day = start
    while day <= end:
        last = min(chunk_end(day, unit), end)
        yield [day + dt.timedelta(days=i) for i in range((last - day).days + 1)]
        day = last + dt.timedelta(days=1)


# -- buffer ---------------------------------------------------------------------------------------


def to_part(
    table: Table, cols: dict[str, Any], months: MonthLookup | None, *, patch: bool = False
) -> pa.Table:
    """One part of the day's rows or patches as an Arrow table, with its partition month."""
    if table.partitioned:
        if months is None:
            raise RuntimeError(f"{table.full_name} is partitioned but no month lookup was given")
        cols = {**cols, "partition_month": months.months_of(table, cols[table.primary_key])}
    return to_arrow(table, cols, patch=patch)


def row_converter(tables: dict[str, Table], state: State) -> Callable[[str, dict[str, Any]], pa.Table]:
    """Converter for the simulation's day output: large parts become Arrow tables as soon as they
    are emitted. The month marks are set before the day starts, so the lookup is that of the day."""

    def convert(name: str, cols: dict[str, Any]) -> pa.Table:
        return to_part(tables[name], cols, MonthLookup(state))

    return convert


@dataclass
class Buffer:
    """Rows and patches of the current chunk. Rows are flushed (appended) whenever the row budget
    is reached; patches are kept until the end of the chunk and merged once per table."""

    rows: dict[str, list[pa.Table]] = field(default_factory=dict)
    patches: dict[str, list[pa.Table]] = field(default_factory=dict)
    n_rows: int = 0
    n_patches: int = 0

    def add(self, tables: dict[str, Table], out: DayOutput, months: MonthLookup | None = None) -> None:
        for kind, store in ((out.rows, self.rows), (out.patches, self.patches)):
            patch = store is self.patches
            for name, parts in kind.items():
                table = tables[name]
                for cols in parts:
                    t = cols if isinstance(cols, pa.Table) else to_part(table, cols, months, patch=patch)
                    store.setdefault(name, []).append(t)
                    if patch:
                        self.n_patches += t.num_rows
                    else:
                        self.n_rows += t.num_rows

    def extend_patches(self, patches: list[dict[str, list[pa.Table]]]) -> None:
        """Add patches converted elsewhere (company slices)."""
        for part in patches:
            for name, tables_ in part.items():
                self.patches.setdefault(name, []).extend(tables_)
                self.n_patches += sum(t.num_rows for t in tables_)

    def take_rows(self) -> Buffer:
        """Hand over the rows (for an append flush) and keep the patches."""
        rows, self.rows, self.n_rows = self.rows, {}, 0
        return Buffer(rows=rows, n_rows=sum(t.num_rows for parts in rows.values() for t in parts))

    def empty(self) -> bool:
        return not self.rows and not self.patches


# -- run ------------------------------------------------------------------------------------------


@dataclass
class RunResult:
    status: str
    run_id: str
    from_date: dt.date | None = None
    through_date: dt.date | None = None
    days_generated: int = 0
    chunks: int = 0
    rows_written: dict[str, int] = field(default_factory=dict)
    patches_written: dict[str, int] = field(default_factory=dict)
    restored: dict[str, int] = field(default_factory=dict)
    duration_seconds: float = 0.0
    days_behind: int = 0
    append_seconds: dict[str, float] = field(default_factory=dict)
    merge_seconds: dict[str, float] = field(default_factory=dict)
    compacted: dict[str, tuple[int, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    profile: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "run_id": self.run_id,
            "from_date": self.from_date.isoformat() if self.from_date else None,
            "through_date": self.through_date.isoformat() if self.through_date else None,
            "days_generated": self.days_generated,
            "chunks": self.chunks,
            "rows_written": dict(sorted(self.rows_written.items())),
            "total_rows_written": sum(self.rows_written.values()),
            "patches_written": dict(sorted(self.patches_written.items())),
            "restored": self.restored,
            "duration_seconds": round(self.duration_seconds, 1),
            "days_behind": self.days_behind,
            "append_seconds": {k: round(v, 2) for k, v in sorted(self.append_seconds.items())},
            "merge_seconds": {k: round(v, 2) for k, v in sorted(self.merge_seconds.items())},
            "compacted": {k: list(v) for k, v in sorted(self.compacted.items())},
            "warnings": list(self.warnings),
            "profile": self.profile,
            "package_version": __version__,
            "world_version": WORLD_VERSION,
        }


def resolve_config(files: StateFiles, requested: GeneratorConfig | None) -> GeneratorConfig:
    """The installed configuration, or ``requested`` for a first run (written by the caller once the
    first commit point exists, so a failed first run does not lock the parameters)."""
    existing = read_config(files.config_path)
    if existing is None:
        if requested is None:
            raise RuntimeError("The generator is not installed here: no config.json and no parameters given.")
        return requested
    if requested is not None:
        check_locked(existing, requested)
    if existing.world_version != WORLD_VERSION:
        raise RuntimeError(
            f"The installed data was generated with world version {existing.world_version}, this package has "
            f"world version {WORLD_VERSION}. Reset to start over (upgrade(reset=True) in Fabric)."
        )
    return existing


def run(
    target: Target,
    config: GeneratorConfig | None = None,
    *,
    until: dt.date | None = None,
    max_days: int | None = None,
    time_budget_minutes: float | None = None,
    row_budget: int = DEFAULT_ROW_BUDGET,
    simulation_factory: SimulationFactory = default_simulation,
    faults: Faults = NO_FAULTS,
    log: Callable[[str], None] = print,
    maintenance: bool = True,
    workers: int = 1,
) -> RunResult:
    started = time.monotonic()
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    files = StateFiles(target.state_dir)
    files.ensure()
    cfg = resolve_config(files, config)
    until = until or local_yesterday()

    if cfg.scale_factor > SINGLE_NODE_SCALE_LIMIT:
        log(
            f"Warning: scale factor {cfg.scale_factor:,.0f} is above {SINGLE_NODE_SCALE_LIMIT:,}; the single-node engine "
            "is not designed for this volume (see docs/scale-factors.md)."
        )

    profile = Profile()
    try:
        with Lock(files.lock_path, run_id) as lock:
            with profile.phase("world_build"):
                sim = simulation_factory(cfg)
            tables = {t.full_name: t for t in sim.tables}
            store = DeltaStore(target, session=True)
            result = RunResult(status="ok", run_id=run_id)

            def commit(progress: Progress) -> None:
                lock.check()
                files.write_progress(progress)

            def finish(message: str) -> RunResult:
                profile.add_processes(getattr(sim, "process_seconds", {}))
                for name, metrics in store.merge_metrics:
                    profile.add_merge(name, metrics)
                profile.table_opens = store.opens
                result.profile = profile.to_json()
                result.duration_seconds = time.monotonic() - started
                files.write_run_log(run_id, result.to_json())
                log(message)
                return result

            with profile.phase("recover"):
                latest = files.latest_progress()
                first_run = latest is None
                if latest is not None:
                    versions = dict(latest.table_versions)
                    result.restored = recover(
                        store, tables.values(), latest, run_id, faults=faults, log=log, versions=versions
                    )
                else:
                    latest = _bootstrap(store, commit, tables, cfg, run_id, log)
                    versions = dict(latest.table_versions)
                sliced = _check_world(files, sim, cfg, first_run=first_run, sliced=workers > 1)
                if workers > 1 and not sliced:
                    log("Note: this installation simulates all companies in one process; workers ignored.")
                missing = [t for t in tables.values() if t.full_name not in versions]
                if missing:  # tables added by a newer package version within the same world version
                    for t in missing:
                        v = store.create(t, {"run_id": run_id, "chunk_seq": str(latest.seq)})
                        if v > 0:  # left behind by a crashed run before it was recorded
                            v = store.restore(t, 0, {"run_id": run_id})
                        versions[t.full_name] = v
                    latest = latest.next(seq=latest.seq + 1, table_versions=dict(versions), run_id=run_id)
                    commit(latest)

            start = latest.through_date + dt.timedelta(days=1)
            end = until
            if max_days is not None:
                end = min(end, start + dt.timedelta(days=max_days - 1))
            if start > end:
                result.status = "up_to_date"
                result.through_date = latest.through_date
                return finish(f"Up to date through {latest.through_date}; nothing to do.")

            pool: SlicePool | None = None
            state: State | None = None
            with profile.phase("state_load"):
                snap = files.root / latest.snapshot if latest.snapshot else None
                if sliced:
                    pool = SlicePool(_slice_factory(simulation_factory), cfg, max(workers, 1), snap)
                else:
                    state = State.load(snap) if snap else sim.initial_state()
                    if hasattr(sim, "threads"):
                        sim.threads = min(MAX_THREADS, os.cpu_count() or 1)
            result.from_date = start
            log(
                f"Generating {start} .. {end} ({(end - start).days + 1} days, chunks per {cfg.chunk_unit}) "
                f"into {target.describe()}"
            )

            seeding = latest.seeding
            catch_up = seeding and (end - start).days + 1 > CATCH_UP_DAYS
            # Chunk N is written and committed by a writer thread while chunk N+1 is simulated.
            # Writes and commit points stay strictly in order; the state snapshot of a chunk is
            # taken in this thread before the next chunk changes the state.
            writer = _Writer(depth=WRITE_AHEAD_CHUNKS)
            box = {"latest": latest}

            def commit_chunk(
                chunk_no: int, days: list[dt.date], merged: set[str], meta: dict[str, str]
            ) -> None:
                faults.hit("after_snapshot_before_progress")
                cur = box["latest"]
                record = cur.next(
                    seq=cur.seq + 1,
                    through_date=days[-1],
                    table_versions=dict(versions),
                    snapshot=f"snapshots/{chunk_no:08d}",
                    run_id=run_id,
                    world_version=WORLD_VERSION,
                    seeding=seeding and days[-1] < until,
                )
                commit(record)
                box["latest"] = record
                faults.hit("after_progress")
                if catch_up and merged:
                    # seeding catch-up runs rewrite patched tables every chunk: drop the superseded
                    # files right away (behind the commit point) and record the new versions
                    with profile.phase("seed_vacuum"):
                        for name in sorted(merged):
                            versions[name] = store.vacuum_superseded(tables[name], meta)
                    faults.hit("after_catch_up_vacuum")
                    record = record.next(seq=record.seq + 1, table_versions=dict(versions))
                    commit(record)
                    box["latest"] = record
                files.prune()
                result.chunks += 1
                result.days_generated += len(days)
                result.through_date = days[-1]
                log(
                    f"  committed chunk {box['latest'].seq}: through {days[-1]} "
                    f"({sum(result.rows_written.values()):,} rows so far)"
                )

            def flush(b: Buffer, meta: dict[str, str], fault: bool) -> None:
                _flush(store, sim, tables, b, versions, meta, result, faults, profile)
                if fault:
                    faults.hit("between_flushes")

            def commit_files(written: dict[str, list], meta: dict[str, str]) -> None:
                jobs = [(name, tables[name], files) for name, files in written.items()]
                with profile.phase("append"):
                    _write_jobs(store, jobs, "files", versions, meta, result, faults, PARALLEL_WRITES)
                faults.hit("between_flushes")

            uris = {name: store.uri(t) for name, t in tables.items()}

            def write_files(meta: dict[str, str]) -> None:
                """Company slices: the workers write their rows as data files; the writer thread
                commits them in order (before any later MERGE that may update these rows)."""
                with profile.phase("write_files"):
                    written = pool.write(uris, target.storage_options())
                if written:
                    writer.submit(commit_files, written, meta)

            chunk_no = latest.seq
            patch_budget = (
                DEFAULT_PATCH_BUDGET if row_budget == DEFAULT_ROW_BUDGET else PATCH_BUDGET_FACTOR * row_budget
            )
            try:
                for chunk_days in chunks(start, end, cfg.chunk_unit):
                    chunk_no += 1
                    meta = {
                        "run_id": run_id,
                        "chunk_seq": str(chunk_no),
                        "through_date": chunk_days[-1].isoformat(),
                    }
                    buf = Buffer()
                    merged: set[str] = set()
                    for day in chunk_days:
                        if pool is not None:
                            with profile.phase("simulate"):
                                patches, pending, seconds = pool.day(day)
                            buf.extend_patches(patches)
                            ps = sim.__dict__.setdefault("process_seconds", {})
                            for k, v in seconds.items():
                                ps[k] = ps.get(k, 0.0) + v
                            if pending >= row_budget:
                                write_files(meta)
                        else:
                            partitions.mark(state, day)
                            if hasattr(sim, "convert"):
                                sim.convert = row_converter(tables, state)
                            with profile.phase("simulate"):
                                out = sim.simulate_day(state, day)
                            with profile.phase("to_arrow"):
                                buf.add(tables, out, partitions.MonthLookup(state))
                            del out
                        if buf.n_rows >= row_budget:
                            writer.submit(flush, buf.take_rows(), meta, True)
                        if buf.n_patches >= patch_budget:
                            if pool is not None:
                                write_files(meta)
                            merged |= set(buf.patches)
                            writer.submit(flush, buf, meta, True)
                            buf = Buffer()
                    if pool is not None:
                        write_files(meta)
                    merged |= set(buf.patches)
                    writer.submit(flush, buf, meta, False)
                    with profile.phase("snapshot"):
                        extra = {"seq": chunk_no, "through_date": chunk_days[-1].isoformat()}
                        if pool is not None:
                            pool.save(files.snapshot_path(chunk_no), extra)
                        else:
                            state.save(files.snapshot_path(chunk_no), extra)
                    writer.submit(commit_chunk, chunk_no, chunk_days, merged, meta, end_of_chunk=True)
                    if (
                        time_budget_minutes is not None
                        and time.monotonic() - started > time_budget_minutes * 60
                    ):
                        writer.drain()
                        result.status = "time_budget_reached"
                        break
                writer.drain()
            finally:
                writer.close()
                if pool is not None:
                    pool.close()
            latest = box["latest"]

            if maintenance and result.chunks:
                with profile.phase("maintain"):
                    _maintain(store, commit, tables, versions, latest, run_id, result, faults, log, seeding)
            result.days_behind = max(0, (until - result.through_date).days) if result.through_date else 0
            if result.days_behind and result.status == "ok":
                result.status = "partial"
            return finish(
                f"Done: {result.days_generated} days, {sum(result.rows_written.values()):,} rows in "
                f"{time.monotonic() - started:.1f} s"
            )
    except LockedError:
        raise
    except BaseException as exc:
        _write_failure_log(files, run_id, exc, profile, time.monotonic() - started)
        raise
    finally:
        profile.close()


def _write_failure_log(
    files: StateFiles, run_id: str, exc: BaseException, profile: Profile, seconds: float
) -> None:
    """A failed run leaves a run log too (status, error, traceback), so the cause can be read from
    the lakehouse when the notebook output is gone. Best effort: never hides the original error."""
    with contextlib.suppress(Exception):  # the state folder itself may be the problem
        files.write_run_log(
            run_id,
            {
                "status": "failed",
                "run_id": run_id,
                "error": f"{type(exc).__name__}: {exc}"[:2000],
                "traceback": "".join(traceback.format_exception(exc))[-8000:],
                "duration_seconds": round(seconds, 1),
                "profile": profile.to_json(),
            },
        )


class _Writer:
    """One background thread that runs write and commit tasks strictly in submission order.

    At most ``depth`` chunks may be waiting, which bounds the memory of buffered rows. The first
    error (including injected faults) stops the writer and is raised in the submitting thread."""

    def __init__(self, depth: int) -> None:
        self._tasks: queue.Queue = queue.Queue()
        self._chunks = threading.Semaphore(depth)
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="generator-writer", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._tasks.get()
            if item is None:
                return
            fn, args, end_of_chunk = item
            try:
                if self._error is None:
                    fn(*args)
            except BaseException as exc:
                self._error = exc
            finally:
                if end_of_chunk:
                    self._chunks.release()
                self._tasks.task_done()

    def _check(self) -> None:
        if self._error is not None:
            raise self._error

    def submit(self, fn: Callable[..., None], *args: Any, end_of_chunk: bool = False) -> None:
        self._check()
        if end_of_chunk:
            while not self._chunks.acquire(timeout=0.2):
                self._check()
        self._tasks.put((fn, args, end_of_chunk))

    def drain(self) -> None:
        """Wait until every submitted task has run; raise its error if one failed."""
        self._tasks.join()
        self._check()

    def close(self) -> None:
        self._tasks.put(None)
        self._thread.join()


class WorldChangedError(RuntimeError):
    pass


def _slice_factory(simulation_factory: SimulationFactory) -> Callable[..., Simulation]:
    if simulation_factory is default_simulation:
        from brick_and_batch.sim.simulation import Factory

        return Factory()
    if not hasattr(simulation_factory, "spec"):
        raise ValueError("parallel company slices need a simulation factory that supports companies=")
    return simulation_factory


def _check_world(
    files: StateFiles, sim: Simulation, cfg: GeneratorConfig, *, first_run: bool, sliced: bool = False
) -> bool:
    """Record the world digest in config.json at the first run; refuse a different world later.

    ``install()`` in Fabric writes config.json before the first run, so the digest and the slice
    choice are added to an existing file as well. Returns whether the installation simulates
    company slices (decided at the first run: the state layout differs, the generated data does not)."""
    world = getattr(sim, "world", None)
    digest = world.digest() if world is not None else None
    if not files.config_path.exists():
        extra: dict[str, Any] = {"world_digest": digest} if digest else {}
        if sliced and world is not None:
            extra["company_slices"] = True
        write_config(files.config_path, cfg, extra or None)
        return bool(extra.get("company_slices"))
    raw = json.loads(files.config_path.read_text(encoding="utf-8"))
    stored = raw.get("world_digest")
    if digest and stored and stored != digest:
        raise WorldChangedError(
            "The world (catalog and store network) differs from the one this installation was generated "
            "with: this package version or platform builds a different world. Reset to start over."
        )
    updates: dict[str, Any] = {}
    if digest and not stored:
        updates["world_digest"] = digest
    if first_run and sliced and world is not None and "company_slices" not in raw:
        updates["company_slices"] = True
    if updates:
        raw.update(updates)
        tmp = files.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(files.config_path)
    return bool(raw.get("company_slices"))


def _maintain(
    store: DeltaStore,
    commit: Callable[[Progress], None],
    tables: dict[str, Table],
    versions: dict[str, int],
    latest: Progress,
    run_id: str,
    result: RunResult,
    faults: Faults,
    log: Callable[[str], None],
    seeding: bool = False,
) -> None:
    """After the last chunk: compact, vacuum, clean up; then a new commit point with the new versions.

    Retention vacuum runs weekly (by the date recorded in the progress record); while seeding,
    superseded files are dropped without retention. Recovery never undoes these commits."""
    today = dt.datetime.now(dt.timezone.utc).date()
    if seeding:
        vacuum_hours: int | None = 0
    elif latest.last_vacuum is None or (today - latest.last_vacuum).days >= VACUUM_INTERVAL_DAYS:
        vacuum_hours = VACUUM_HOURS
    else:
        vacuum_hours = None
    changed = False
    for name, table in tables.items():
        before = versions[name]
        try:
            info = store.maintain(
                table,
                {"run_id": run_id, "chunk_seq": str(latest.seq)},
                max_files=MAINTENANCE_MAX_FILES,
                vacuum_hours=vacuum_hours,
                cleanup=vacuum_hours is not None,
                # the seed run leaves every month in one file (smaller and faster to read)
                partition_files=2 if seeding else COMPACT_PARTITION_FILES,
            )
        except Exception as exc:
            # the data is committed; maintenance is best effort and the next run tries again
            # (recovery never undoes a maintenance commit, so a partial one is safe)
            result.warnings.append(f"maintenance of {name} failed: {type(exc).__name__}: {str(exc)[:300]}")
            info = {"skipped": True}
        faults.hit("during_maintenance")
        if info.get("skipped"):
            continue
        if "vacuum_error" in info:
            result.warnings.append(f"vacuum of {name} failed: {info['vacuum_error']}")
        if info["version"] != before:
            versions[name] = info["version"]
            changed = True
            if info["files_after"] < info["files_before"]:
                result.compacted[name] = (info["files_before"], info["files_after"])
    if changed or vacuum_hours is not None:
        commit(
            latest.next(
                seq=latest.seq + 1,
                table_versions=dict(versions),
                run_id=run_id,
                last_vacuum=today if vacuum_hours is not None else latest.last_vacuum,
            )
        )
        log(f"  maintenance: compacted {len(result.compacted)} table(s)")
    for w in result.warnings:
        log(f"  warning: {w}")


def _bootstrap(
    store: DeltaStore,
    commit: Callable[[Progress], None],
    tables: dict[str, Table],
    cfg: GeneratorConfig,
    run_id: str,
    log: Callable[[str], None],
) -> Progress:
    log(f"First run: creating {len(tables)} tables")
    versions = {}
    for name, t in tables.items():
        v = store.create(t, {"run_id": run_id, "chunk_seq": "0"})
        if v > 0:  # left behind by a first run that crashed before its first commit point
            v = store.restore(t, 0, {"run_id": run_id})
        versions[name] = v
    progress = Progress(
        0, cfg.history_start_date - dt.timedelta(days=1), versions, None, run_id, WORLD_VERSION, seeding=True
    )
    commit(progress)
    return progress


def _flush(
    store: DeltaStore,
    sim: Simulation,
    tables: dict[str, Table],
    buf: Buffer,
    versions: dict[str, int],
    meta: dict[str, str],
    result: RunResult,
    faults: Faults,
    profile: Profile | None = None,
    workers: int = PARALLEL_WRITES,
) -> None:
    """Appends first, then MERGEs; each phase writes up to ``workers`` tables in parallel threads
    (deltalake releases the GIL while writing). Publishing stays sequential in registry order."""
    if buf.empty():
        return
    profile = profile or Profile(sample_every=0)
    order = list(tables)
    for parts, patch in ((buf.rows, False), (buf.patches, True)):
        jobs = []
        with profile.phase("publish"):
            for name in sorted(parts, key=order.index):
                table = tables[name]
                data = sim.publish(table, pa.concat_tables(parts[name]), patch=patch)
                jobs.append((name, table, data))
        if not jobs:
            continue
        with profile.phase("merge" if patch else "append"):
            _write_jobs(store, jobs, "merge" if patch else "append", versions, meta, result, faults, workers)


def _rows(payload: Any) -> int:
    return payload.num_rows if isinstance(payload, pa.Table) else sum(f.rows for f in payload)


def _write_jobs(
    store: DeltaStore,
    jobs: list[tuple[str, Table, Any]],
    kind: str,
    versions: dict[str, int],
    meta: dict[str, str],
    result: RunResult,
    faults: Faults,
    workers: int,
) -> None:
    """``kind``: "append" (Arrow rows), "merge" (Arrow patches) or "files" (written data files)."""
    patch = kind == "merge"
    write_fn = {"append": store.append, "merge": store.merge_patches, "files": store.commit_files}[kind]

    def write(job: tuple[str, Table, Any]) -> tuple[str, int, float, int]:
        name, table, payload = job
        t0 = time.monotonic()
        version = write_fn(table, payload, meta)
        return name, version, time.monotonic() - t0, _rows(payload)

    jobs = sorted(jobs, key=lambda j: -_rows(j[2]))  # largest first: the slowest write starts first
    if workers <= 1 or len(jobs) == 1:
        outcomes = (write(j) for j in jobs)
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = [pool.submit(write, j) for j in jobs]
        outcomes = (f.result() for f in as_completed(futures))
    try:
        for name, version, seconds, rows in outcomes:
            versions[name] = version
            timing = result.merge_seconds if patch else result.append_seconds
            counts = result.patches_written if patch else result.rows_written
            timing[name] = timing.get(name, 0.0) + seconds
            counts[name] = counts.get(name, 0) + rows
            faults.hit("after_table_write")
    finally:
        if workers > 1 and len(jobs) > 1:
            pool.shutdown(wait=True)
