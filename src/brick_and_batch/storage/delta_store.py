"""Delta table store: bootstrap tables from the registry, append rows, merge patches, restore.

New rows are appended; patches (primary key + all mutable columns) are deduplicated (last patch
per key wins) and applied with one MERGE per table. On month-partitioned tables the MERGE names the
months it touches, so only those partitions are read and rewritten (decision 0002); every MERGE
must update exactly one row per patch, otherwise :class:`PatchMismatchError` stops the run before
its commit point. Every commit carries generator metadata
``{generator, run_id, chunk_seq, through_date}``.

With ``session=True`` (the runner) a store keeps one table handle per table for the whole run and
reads versions from the handle after each commit instead of opening the table again; handles are
reopened after ``HANDLE_MAX_AGE`` seconds so storage tokens stay fresh.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from deltalake import DeltaTable
from deltalake.exceptions import TableNotFoundError

from brick_and_batch.schema.registry import PARTITION_COLUMN, Table
from brick_and_batch.storage import delta_compat
from brick_and_batch.storage.parquet_files import DataFile
from brick_and_batch.storage.target import Target

GENERATOR = "brick-and-batch"
TABLE_CONFIGURATION = {"delta.checkpointInterval": "20"}
HANDLE_MAX_AGE = 30 * 60
COMPACT_PARTITION_FILES = 16  # compact a written partition when it has at least this many files
TARGET_FILE_SIZE = 128 * 1024 * 1024


class PatchMismatchError(RuntimeError):
    """A MERGE updated a different number of rows than patches were sent: an update would be lost."""


class DeltaStore:
    def __init__(self, target: Target, *, session: bool = False) -> None:
        self.target = target
        self.session = session
        self.opens = 0  # table opens (run profile)
        self.merge_metrics: list[tuple[str, dict[str, Any]]] = []  # (table, MERGE metrics) per merge
        self.written_months: dict[str, set[int]] = {}  # partitions written in this session
        self._handles: dict[str, tuple[DeltaTable, float]] = {}

    # -- basics --------------------------------------------------------------------------------
    def uri(self, table: Table) -> str:
        return self.target.table_uri(table.schema, table.name)

    def _open(self, table: Table, *, fresh: bool = False) -> DeltaTable:
        if self.session and not fresh:
            cached = self._handles.get(table.full_name)
            if cached is not None and time.monotonic() - cached[1] < HANDLE_MAX_AGE:
                return cached[0]
        self.opens += 1
        dt = DeltaTable(self.uri(table), storage_options=self.target.storage_options())
        if self.session:
            self._handles[table.full_name] = (dt, time.monotonic())
        return dt

    def _after_commit(self, table: Table, dt: DeltaTable) -> int:
        """Version after a commit made through ``dt`` (deltalake updates the handle in place)."""
        if not self.session:
            return int(self._open(table).version())
        return int(dt.version())

    def exists(self, table: Table) -> bool:
        if self.session and table.full_name in self._handles:
            return True
        return delta_compat.is_delta_table(self.uri(table), self.target.storage_options())

    def version(self, table: Table) -> int | None:
        if self.session:
            try:
                return int(self._open(table).version())
            except TableNotFoundError:
                return None
        if not self.exists(table):
            return None
        return int(self._open(table).version())

    def history(self, table: Table, limit: int | None = None) -> list[dict[str, Any]]:
        entries = self._open(table).history(limit)
        return sorted((delta_compat.commit_metadata(e) for e in entries), key=lambda e: e["version"])

    # -- writes --------------------------------------------------------------------------------
    def create(self, table: Table, metadata: dict[str, str]) -> int:
        delta_compat.create_table(
            self.uri(table),
            table.arrow_schema,
            name=table.name,
            description=table.description,
            configuration=TABLE_CONFIGURATION,
            partition_by=table.partition_by or None,
            storage_options=self.target.storage_options(),
            metadata={"generator": GENERATOR, **metadata},
        )
        return int(self._open(table, fresh=True).version())

    def _note_months(self, table: Table, data: pa.Table) -> list[int]:
        if not table.partitioned:
            return []
        months = sorted(int(m) for m in pc.unique(data.column(PARTITION_COLUMN.name)).to_pylist())
        self.written_months.setdefault(table.full_name, set()).update(months)
        return months

    def append(self, table: Table, data: pa.Table, metadata: dict[str, str]) -> int:
        if data.num_rows == 0:
            raise ValueError("empty append")
        data = data.select(table.column_names).cast(table.arrow_schema)
        self._note_months(table, data)
        dt = self._open(table) if self.session else None
        delta_compat.append(
            dt if dt is not None else self.uri(table),
            data,
            partition_by=table.partition_by or None,
            storage_options=self.target.storage_options(),
            metadata={"generator": GENERATOR, **metadata},
        )
        return self._after_commit(table, dt) if dt is not None else int(self._open(table).version())

    def commit_files(self, table: Table, files: list[DataFile], metadata: dict[str, str]) -> int:
        """Commit data files written elsewhere (company-slice workers) as one append."""
        if not files:
            raise ValueError("empty commit")
        if table.partitioned:
            self.written_months.setdefault(table.full_name, set()).update(
                int(f.partition_values[PARTITION_COLUMN.name]) for f in files
            )
        dt = self._open(table)
        delta_compat.commit_files(
            dt,
            files,
            table.arrow_schema,
            partition_by=table.partition_by or None,
            metadata={"generator": GENERATOR, **metadata},
        )
        return self._after_commit(table, dt)

    def merge_patches(self, table: Table, patches: pa.Table, metadata: dict[str, str]) -> int:
        """Apply patches (pk + partition + all mutable columns); the last patch per key wins."""
        if patches.num_rows == 0:
            raise ValueError("empty merge")
        patches = dedupe_last(
            patches.select(table.patch_schema.names).cast(table.patch_schema), table.primary_key
        )
        key = table.primary_key
        if table.partitioned:
            part = PARTITION_COLUMN.name
            months = self._note_months(table, patches)
            predicate = (
                f"t.{part} = s.{part} AND t.{key} = s.{key} AND t.{part} IN ({', '.join(map(str, months))})"
            )
        else:
            keys = patches.column(key)
            lo, hi = pc.min(keys).as_py(), pc.max(keys).as_py()
            predicate = f"t.{key} = s.{key} AND t.{key} >= {int(lo)} AND t.{key} <= {int(hi)}"
        updates = {c: f"s.{c}" for c in table.mutable_columns}
        dt = self._open(table)
        metrics = delta_compat.merge_update(
            dt, patches, predicate=predicate, updates=updates, metadata={"generator": GENERATOR, **metadata}
        )
        self.merge_metrics.append((table.full_name, metrics))
        updated = metrics.get("num_target_rows_updated")
        if updated is not None and int(updated) != patches.num_rows:
            raise PatchMismatchError(
                f"MERGE into {table.full_name} updated {updated} rows for {patches.num_rows} patches; "
                "stopping before the commit point so no update is lost."
            )
        return self._after_commit(table, dt)

    def restore(self, table: Table, version: int, metadata: dict[str, str]) -> int:
        dt = self._open(table)
        delta_compat.restore(
            dt, version, {"generator": GENERATOR, "generator_action": "recovery-restore", **metadata}
        )
        return self._after_commit(table, dt)

    # -- maintenance -----------------------------------------------------------------------------
    def maintain(
        self,
        table: Table,
        metadata: dict[str, str],
        *,
        max_files: int,
        vacuum_hours: int | None,
        cleanup: bool = False,
        partition_files: int = COMPACT_PARTITION_FILES,
    ) -> dict[str, Any]:
        """Compact small files, vacuum old files and (with ``cleanup``) remove old log entries.

        Partitioned tables are compacted per partition written in this session, unpartitioned
        tables as a whole when they have at least ``max_files`` files. Without a vacuum, a
        compaction or a cleanup due, the table is not even opened."""
        meta = {"generator": GENERATOR, "generator_action": "maintenance", **metadata}
        months = sorted(self.written_months.get(table.full_name, ()))
        if table.partitioned and not months and vacuum_hours is None and not cleanup:
            return {"skipped": True}
        dt = self._open(table)
        out: dict[str, Any] = {}
        if table.partitioned:
            counts = _files_per_partition(dt)
            out["files_before"] = sum(counts.values())
            hot = [m for m in months if counts.get(m, 0) >= partition_files]
            for m in hot:
                delta_compat.compact(
                    dt, TARGET_FILE_SIZE, meta, partition_filters=[(PARTITION_COLUMN.name, "=", str(m))]
                )
        else:
            out["files_before"] = delta_compat.file_count(dt)
            if out["files_before"] >= max_files:
                delta_compat.compact(dt, TARGET_FILE_SIZE, meta)
        if not self.session:
            dt = self._open(table)
        if vacuum_hours is not None:
            try:
                # full: maintenance runs after every write of the run is committed, so files that
                # are not referenced were left by a crashed run
                out["vacuumed"] = len(
                    delta_compat.vacuum(dt, vacuum_hours, {"generator": GENERATOR, **metadata}, full=True)
                )
            except Exception as exc:  # storage without vacuum support
                out["vacuum_error"] = str(exc)[:200]
            if not self.session:
                dt = self._open(table)
        if cleanup:
            delta_compat.cleanup_metadata(dt)
        out["files_after"] = delta_compat.file_count(dt)
        out["version"] = int(dt.version())
        return out

    def vacuum_superseded(self, table: Table, metadata: dict[str, str]) -> int:
        """Delete every file no longer referenced by the current version (no retention).

        Only safe right after a commit point: recovery never restores to an older version.
        Returns the new table version."""
        dt = self._open(table)
        delta_compat.vacuum(
            dt, 0, {"generator": GENERATOR, "generator_action": "catch-up-vacuum", **metadata}
        )
        return self._after_commit(table, dt)

    # -- reads ---------------------------------------------------------------------------------
    def read(self, table: Table, columns: list[str] | None = None) -> pa.Table:
        return delta_compat.to_pyarrow(self._open(table), columns)


def _files_per_partition(dt: DeltaTable) -> dict[int, int]:
    actions = pa.table(dt.get_add_actions(flatten=True))
    col = f"partition.{PARTITION_COLUMN.name}"
    if col not in actions.column_names:
        return {}
    values, counts = np.unique(
        np.asarray(actions.column(col).to_pylist(), dtype=np.int64), return_counts=True
    )
    return {int(v): int(c) for v, c in zip(values, counts)}


def dedupe_last(data: pa.Table, key: str) -> pa.Table:
    """Keep the last row per key (stable), sorted by key."""
    keys = data.column(key).to_numpy()
    if keys.size == 0:
        return data
    reversed_keys = keys[::-1]
    _, first_in_reversed = np.unique(reversed_keys, return_index=True)
    last_idx = keys.size - 1 - first_in_reversed  # np.unique sorts by key
    return data.take(pa.array(last_idx))
