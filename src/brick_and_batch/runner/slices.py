"""Company slices: simulate the eight companies in parallel worker processes.

Every company is a slice with its own simulation and its own state. A slice opens only its own
stores and DCs, so the work for other companies is skipped; the rows it produces for its company
are identical to those of a full simulation, because companies never influence each other (see
tests/sim/test_slices.py). Group-level rows (ids in the head-office block 0: products, brands,
exchange rates, ...) and rows with composite ids come from the first slice only.

Slices are distributed over ``workers`` processes (largest companies first). Each simulated day,
every worker simulates the day for its slices, keeps the new rows and hands back only the patches
(updates of earlier rows). When the runner asks for it (row budget, end of a chunk), every worker
publishes its rows (dirty data) and writes them as Parquet files straight into the table folders;
the runner commits those files, one Delta commit per table, so rows never travel between
processes. Snapshots hold one state per slice.

Within a slice the store day runs in blocks of stores, in threads when there are cores to spare
(sim.pos); neither the blocks nor the threads change the data.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import multiprocessing as mp
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.core.ids import ID_BLOCK
from brick_and_batch.runner import partitions
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.frame import DayOutput, Masked
from brick_and_batch.sim.state import State
from brick_and_batch.storage.parquet_files import DataFile, write_files

SLICES = tuple(range(1, 9))  # one slice per company
# relative work per company (share of rows at scale factor 10): largest first when assigning
_WEIGHT = {1: 0.19, 2: 0.09, 3: 0.30, 4: 0.08, 5: 0.07, 6: 0.10, 7: 0.11, 8: 0.07}
MARKER = "slices.json"
MAX_THREADS = 4  # per simulation; measured: no gain beyond 4 (sim.pos store blocks)
FILE_WRITERS = 4  # threads per worker writing Parquet files (pyarrow releases the GIL)

Files = dict[str, list[DataFile]]  # table -> written, not yet committed files


def assign(workers: int) -> list[tuple[int, ...]]:
    """Slices per worker, balanced by expected work (greedy, largest first)."""
    workers = max(1, min(workers, len(SLICES)))
    loads = [0.0] * workers
    groups: list[list[int]] = [[] for _ in range(workers)]
    for k in sorted(SLICES, key=lambda c: -_WEIGHT[c]):
        w = loads.index(min(loads))
        groups[w].append(k)
        loads[w] += _WEIGHT[k]
    return [tuple(sorted(g)) for g in groups if g]


def assign_threads(groups: list[tuple[int, ...]], cores: int) -> list[int]:
    """Threads per worker for its store blocks: one each, and spare cores to the workers with the
    most work per thread (a day takes as long as its slowest worker)."""
    threads = [1] * len(groups)
    load = [sum(_WEIGHT[k] for k in g) for g in groups]
    for _ in range(cores - len(groups)):
        open_ = [i for i, t in enumerate(threads) if t < MAX_THREADS]
        if not open_:
            break
        threads[max(open_, key=lambda i: load[i] / threads[i])] += 1
    return threads


def _filter(cols: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, v in cols.items():
        if isinstance(v, Masked):
            out[name] = Masked(np.asarray(v.values)[keep], np.asarray(v.mask)[keep])
        elif isinstance(v, np.ndarray) and v.ndim:
            out[name] = v[keep]
        elif isinstance(v, pa.Array):
            out[name] = v.filter(pa.array(keep))
        elif isinstance(v, (list, tuple)):
            out[name] = [x for x, k in zip(v, keep.tolist()) if k]
        else:
            out[name] = v  # a scalar broadcast to every row
    return out


def own_output(out: DayOutput, company: int, group: bool) -> DayOutput:
    """The rows and patches of a slice's own company (and group-level ones for the first slice)."""
    mine = DayOutput()
    for kind, target in ((out.rows, mine.rows), (out.patches, mine.patches)):
        for name, parts in kind.items():
            pk = TABLES[name].primary_key
            for cols in parts:
                key = cols.column(pk).to_numpy() if isinstance(cols, pa.Table) else cols[pk]
                comp = np.asarray(key, dtype=np.int64) // ID_BLOCK
                # ids outside the company blocks (composite keys) are the same in every slice
                shared = (comp == 0) | (comp > len(SLICES))
                keep = (comp == company) | (shared & group)
                if keep.all():
                    target.setdefault(name, []).append(cols)
                elif keep.any():
                    part = cols.filter(pa.array(keep)) if isinstance(cols, pa.Table) else _filter(cols, keep)
                    target.setdefault(name, []).append(part)
    return mine


class SliceGroup:
    """The slices of one worker: their simulations and states, and the rows not yet written."""

    def __init__(
        self,
        factory: Callable[..., Any],
        config: GeneratorConfig,
        slices: tuple[int, ...],
        snapshot: Path | None,
        threads: int = 1,
    ) -> None:
        self.sims = {k: factory(config, companies=(k,)) for k in slices}
        for sim in self.sims.values():
            sim.threads = threads
        self.states = {
            k: State.load(snapshot / f"slice-{k}") if snapshot is not None else self.sims[k].initial_state()
            for k in slices
        }
        self.rows: dict[str, list[pa.Table]] = {}

    def day(self, day: dt.date) -> tuple[dict, int, dict[str, float]]:
        """Simulate one day; keep the rows, return the patches, the number of rows kept so far
        and the seconds per process."""
        from brick_and_batch.runner.runner import Buffer, row_converter

        buf = Buffer()
        seconds: dict[str, float] = {}
        for k, sim in self.sims.items():
            state = self.states[k]
            partitions.mark(state, day)
            sim.convert = row_converter(TABLES, state)
            before = dict(sim.process_seconds)
            out = sim.simulate_day(state, day)
            buf.add(TABLES, own_output(out, k, group=k == SLICES[0]), partitions.MonthLookup(state))
            for name, v in sim.process_seconds.items():
                seconds[name] = seconds.get(name, 0.0) + v - before.get(name, 0.0)
        for name, parts in buf.rows.items():
            self.rows.setdefault(name, []).extend(parts)
        return buf.patches, self.pending_rows(), seconds

    def pending_rows(self) -> int:
        return sum(t.num_rows for parts in self.rows.values() for t in parts)

    def write(self, uris: dict[str, str], storage_options: dict[str, str] | None) -> Files:
        """Publish the kept rows (in registry order: duplicates of receipt lines follow their
        receipts) and write them as data files; nothing is committed here."""
        rows, self.rows = self.rows, {}
        if not rows:
            return {}
        publisher = next(iter(self.sims.values()))
        jobs = []
        for name in (n for n in TABLES if n in rows):
            table = TABLES[name]
            jobs.append((name, publisher.publish(table, pa.concat_tables(rows.pop(name)), patch=False)))
        with ThreadPoolExecutor(max_workers=FILE_WRITERS) as pool:
            futures = {
                name: pool.submit(write_files, TABLES[name], data, uris[name], storage_options)
                for name, data in jobs
            }
            return {name: f.result() for name, f in futures.items() if f.result()}

    def save(self, directory: Path, extra: dict[str, Any]) -> None:
        for k, state in self.states.items():
            state.save(directory / f"slice-{k}", extra)


def _worker(
    conn: Any,
    factory: Callable[..., Any],
    config: GeneratorConfig,
    slices: tuple[int, ...],
    snapshot: Any,
    threads: int,
):
    try:
        group = SliceGroup(factory, config, slices, Path(snapshot) if snapshot else None, threads)
        conn.send(("ready", None))
        while True:
            cmd, arg = conn.recv()
            if cmd == "day":
                conn.send(("ok", group.day(arg)))
            elif cmd == "write":
                conn.send(("ok", group.write(*arg)))
            elif cmd == "save":
                group.save(Path(arg[0]), arg[1])
                conn.send(("ok", None))
            elif cmd == "stop":
                return
    except BaseException as exc:
        with contextlib.suppress(Exception):  # the pipe may already be gone
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


class SliceError(RuntimeError):
    pass


class SlicePool:
    """Runs the slices in ``workers`` processes (or in this process when ``workers`` is 1)."""

    def __init__(
        self,
        factory: Callable[..., Any],
        config: GeneratorConfig,
        workers: int,
        snapshot: Path | None,
    ) -> None:
        self.groups = assign(workers)
        threads = assign_threads(self.groups, os.cpu_count() or 1)
        self._local: SliceGroup | None = None
        self._procs: list[tuple[Any, Any]] = []
        if len(self.groups) == 1:
            self._local = SliceGroup(factory, config, self.groups[0], snapshot, threads[0])
            return
        ctx = mp.get_context("spawn")
        for slices, n_threads in zip(self.groups, threads):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(child, factory, config, slices, str(snapshot) if snapshot else None, n_threads),
                daemon=True,
            )
            proc.start()
            self._procs.append((parent, proc))
        for conn, _ in self._procs:
            self._receive(conn)

    @staticmethod
    def _receive(conn: Any) -> Any:
        status, payload = conn.recv()
        if status == "error":
            raise SliceError(f"a slice worker failed: {payload}")
        return payload

    def day(self, day: dt.date) -> tuple[list[dict], int, dict[str, float]]:
        """Simulate one day in every worker: the patches per worker, the rows kept in all workers
        (not yet written) and the seconds per process."""
        if self._local is not None:
            patches, rows, seconds = self._local.day(day)
            return [patches], rows, seconds
        for conn, _ in self._procs:
            conn.send(("day", day))
        patches, rows, seconds = [], 0, {}
        for conn, _ in self._procs:
            p, n, s = self._receive(conn)
            patches.append(p)
            rows += n
            for k, v in s.items():
                seconds[k] = seconds.get(k, 0.0) + v
        return patches, rows, seconds

    def write(self, uris: dict[str, str], storage_options: dict[str, str] | None) -> Files:
        """Let every worker write its kept rows as data files; return all files per table."""
        if self._local is not None:
            return self._local.write(uris, storage_options)
        for conn, _ in self._procs:
            conn.send(("write", (uris, storage_options)))
        files: Files = {}
        for conn, _ in self._procs:
            for name, written in self._receive(conn).items():
                files.setdefault(name, []).extend(written)
        return files

    def save(self, directory: Path, extra: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self._local is not None:
            self._local.save(directory, extra)
        else:
            for conn, _ in self._procs:
                conn.send(("save", (str(directory), extra)))
            for conn, _ in self._procs:
                self._receive(conn)
        (directory / MARKER).write_text(json.dumps({"slices": len(SLICES)}), encoding="utf-8")

    def close(self) -> None:
        for conn, proc in self._procs:
            with contextlib.suppress(Exception):
                conn.send(("stop", None))
            proc.join(timeout=10)
            if proc.is_alive():  # pragma: no cover
                proc.kill()
        self._procs = []
