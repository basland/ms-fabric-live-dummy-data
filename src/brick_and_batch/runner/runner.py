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

import datetime as dt
import time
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
from brick_and_batch.runner.faults import NO_FAULTS, Faults
from brick_and_batch.runner.files import Lock, Progress, StateFiles
from brick_and_batch.runner.recovery import recover
from brick_and_batch.schema.registry import Table
from brick_and_batch.sim.frame import DayOutput, to_arrow
from brick_and_batch.sim.state import State
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.target import Target

DEFAULT_ROW_BUDGET = 2_000_000
PARALLEL_WRITES = 4
MAINTENANCE_MAX_FILES = 40  # compact a table when it has at least this many files
VACUUM_HOURS = 168  # 7 days
CATCH_UP_DAYS = 7  # runs generating more days than this vacuum superseded files per chunk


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


@dataclass
class Buffer:
    rows: dict[str, list[pa.Table]] = field(default_factory=dict)
    patches: dict[str, list[pa.Table]] = field(default_factory=dict)
    n_rows: int = 0

    def add(self, tables: dict[str, Table], out: DayOutput) -> None:
        for name, parts in out.rows.items():
            for cols in parts:
                t = to_arrow(tables[name], cols)
                self.rows.setdefault(name, []).append(t)
                self.n_rows += t.num_rows
        for name, parts in out.patches.items():
            for cols in parts:
                t = to_arrow(tables[name], cols, patch=True)
                self.patches.setdefault(name, []).append(t)
                self.n_rows += t.num_rows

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
            "package_version": __version__,
            "world_version": WORLD_VERSION,
        }


def resolve_config(files: StateFiles, requested: GeneratorConfig | None) -> GeneratorConfig:
    existing = read_config(files.config_path)
    if existing is None:
        if requested is None:
            raise RuntimeError("The generator is not installed here: no config.json and no parameters given.")
        write_config(files.config_path, requested)
        return requested
    if requested is not None:
        check_locked(existing, requested)
    if existing.world_version != WORLD_VERSION:
        raise RuntimeError(
            f"The installed data was generated with world version {existing.world_version}, this package has "
            f"world version {WORLD_VERSION}. Reset or upgrade with allow_world_change=True."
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

    with Lock(files.lock_path, run_id) as lock:
        sim = simulation_factory(cfg)
        tables = {t.full_name: t for t in sim.tables}
        store = DeltaStore(target)
        result = RunResult(status="ok", run_id=run_id)

        latest = files.latest_progress()
        if latest is not None:
            result.restored = recover(store, tables.values(), latest, run_id, faults=faults, log=log)
        else:
            latest = _bootstrap(store, files, tables, cfg, run_id, log)

        versions = dict(latest.table_versions)
        missing = [t for t in tables.values() if t.full_name not in versions]
        if missing:  # tables added by a newer package version within the same world version
            for t in missing:
                versions[t.full_name] = store.create(t, {"run_id": run_id, "chunk_seq": str(latest.seq)})

        start = latest.through_date + dt.timedelta(days=1)
        end = until
        if max_days is not None:
            end = min(end, start + dt.timedelta(days=max_days - 1))
        if start > end:
            result.status = "up_to_date"
            result.through_date = latest.through_date
            result.duration_seconds = time.monotonic() - started
            log(f"Up to date through {latest.through_date}; nothing to do.")
            files.write_run_log(run_id, result.to_json())
            return result

        state = State.load(files.root / latest.snapshot) if latest.snapshot else sim.initial_state()
        result.from_date = start
        log(
            f"Generating {start} .. {end} ({(end - start).days + 1} days, chunks per {cfg.chunk_unit}) into {target.describe()}"
        )

        seq = latest.seq
        catch_up = (end - start).days + 1 > CATCH_UP_DAYS
        for chunk_days in chunks(start, end, cfg.chunk_unit):
            seq += 1
            meta = {"run_id": run_id, "chunk_seq": str(seq), "through_date": chunk_days[-1].isoformat()}
            buf = Buffer()
            buf_merged: set[str] = set()
            for day in chunk_days:
                buf.add(tables, sim.simulate_day(state, day))
                if buf.n_rows >= row_budget:
                    buf_merged |= set(buf.patches)
                    _flush(store, sim, tables, buf, versions, meta, result, faults)
                    faults.hit("between_flushes")
                    buf = Buffer()
            buf_merged |= set(buf.patches)
            _flush(store, sim, tables, buf, versions, meta, result, faults)

            snap_rel = f"snapshots/{seq:08d}"
            state.save(files.snapshot_path(seq), {"seq": seq, "through_date": chunk_days[-1].isoformat()})
            faults.hit("after_snapshot_before_progress")
            files.write_progress(
                Progress(seq, chunk_days[-1], dict(versions), snap_rel, run_id, WORLD_VERSION)
            )
            faults.hit("after_progress")
            if catch_up and buf_merged:
                # long catch-up runs rewrite patched tables every chunk: drop the superseded files
                # right away (behind the commit point) and record the new versions
                for name in sorted(buf_merged):
                    versions[name] = store.vacuum_superseded(tables[name], meta)
                faults.hit("after_catch_up_vacuum")
                seq += 1
                files.write_progress(
                    Progress(seq, chunk_days[-1], dict(versions), snap_rel, run_id, WORLD_VERSION)
                )
            lock.heartbeat()
            files.prune()
            result.chunks += 1
            result.days_generated += len(chunk_days)
            result.through_date = chunk_days[-1]
            log(
                f"  committed chunk {seq}: through {chunk_days[-1]} ({sum(result.rows_written.values()):,} rows so far)"
            )
            if time_budget_minutes is not None and time.monotonic() - started > time_budget_minutes * 60:
                result.status = "time_budget_reached"
                break

        if maintenance and result.chunks:
            _maintain(store, files, tables, versions, run_id, seq, result, faults, log, catch_up)
        result.days_behind = max(0, (until - result.through_date).days) if result.through_date else 0
        if result.days_behind and result.status == "ok":
            result.status = "partial"
        result.duration_seconds = time.monotonic() - started
        files.write_run_log(run_id, result.to_json())
        log(
            f"Done: {result.days_generated} days, {sum(result.rows_written.values()):,} rows in {result.duration_seconds:.1f} s"
        )
        return result


def _maintain(
    store: DeltaStore,
    files: StateFiles,
    tables: dict[str, Table],
    versions: dict[str, int],
    run_id: str,
    seq: int,
    result: RunResult,
    faults: Faults,
    log: Callable[[str], None],
    catch_up: bool = False,
) -> None:
    """After the last chunk: compact, vacuum, clean up; then a new commit point with the new versions."""
    latest = files.latest_progress()
    if latest is None:
        return
    # weekly vacuum with a 7-day retention; catch-up runs drop superseded files right away
    vacuum_hours = 0 if catch_up else (VACUUM_HOURS if latest.through_date.isoweekday() == 7 else None)
    changed = False
    for name, table in tables.items():
        before = versions[name]
        info = store.maintain(
            table,
            {"run_id": run_id, "chunk_seq": str(seq)},
            max_files=MAINTENANCE_MAX_FILES,
            vacuum_hours=vacuum_hours,
        )
        faults.hit("during_maintenance")
        if info["version"] != before:
            versions[name] = info["version"]
            changed = True
            if info["files_after"] < info["files_before"]:
                result.compacted[name] = (info["files_before"], info["files_after"])
    if changed:
        files.write_progress(
            Progress(seq + 1, latest.through_date, dict(versions), latest.snapshot, run_id, WORLD_VERSION)
        )
        log(f"  maintenance: compacted {len(result.compacted)} table(s)")


def _bootstrap(
    store: DeltaStore,
    files: StateFiles,
    tables: dict[str, Table],
    cfg: GeneratorConfig,
    run_id: str,
    log: Callable[[str], None],
) -> Progress:
    log(f"First run: creating {len(tables)} tables")
    versions = {name: store.create(t, {"run_id": run_id, "chunk_seq": "0"}) for name, t in tables.items()}
    progress = Progress(
        0, cfg.history_start_date - dt.timedelta(days=1), versions, None, run_id, WORLD_VERSION
    )
    files.write_progress(progress)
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
    workers: int = PARALLEL_WRITES,
) -> None:
    """Appends first, then MERGEs; each phase writes up to ``workers`` tables in parallel threads
    (deltalake releases the GIL while writing). Publishing stays sequential in registry order."""
    if buf.empty():
        return
    order = list(tables)
    for parts, patch in ((buf.rows, False), (buf.patches, True)):
        jobs = []
        for name in sorted(parts, key=order.index):
            table = tables[name]
            data = sim.publish(table, pa.concat_tables(parts[name]), patch=patch)
            jobs.append((name, table, data))
        if not jobs:
            continue

        def write(job: tuple[str, Table, pa.Table], patch: bool = patch) -> tuple[str, int, float, int]:
            name, table, data = job
            t0 = time.monotonic()
            version = store.merge_patches(table, data, meta) if patch else store.append(table, data, meta)
            return name, version, time.monotonic() - t0, data.num_rows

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
