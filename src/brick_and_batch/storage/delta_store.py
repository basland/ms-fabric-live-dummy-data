"""Delta table store: bootstrap tables from the registry, append rows, merge patches, restore.

New rows are appended; patches (primary key + all mutable columns) are deduplicated (last
patch per key wins) and applied with one MERGE per table per flush, with a primary-key range
predicate so file pruning works. Every commit carries generator metadata
``{generator, run_id, chunk_seq, through_date}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from deltalake import DeltaTable

from brick_and_batch.schema.registry import Table
from brick_and_batch.storage import delta_compat
from brick_and_batch.storage.target import Target

GENERATOR = "brick-and-batch"
TABLE_CONFIGURATION = {"delta.checkpointInterval": "20"}


class DeltaStore:
    def __init__(self, target: Target) -> None:
        self.target = target

    # -- basics --------------------------------------------------------------------------------
    def uri(self, table: Table) -> str:
        return self.target.table_uri(table.schema, table.name)

    def _open(self, table: Table) -> DeltaTable:
        return DeltaTable(self.uri(table), storage_options=self.target.storage_options())

    def exists(self, table: Table) -> bool:
        return delta_compat.is_delta_table(self.uri(table), self.target.storage_options())

    def version(self, table: Table) -> int | None:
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
            storage_options=self.target.storage_options(),
            metadata={"generator": GENERATOR, **metadata},
        )
        return int(self._open(table).version())

    def append(self, table: Table, data: pa.Table, metadata: dict[str, str]) -> int:
        if data.num_rows == 0:
            raise ValueError("empty append")
        data = data.select(table.column_names).cast(table.arrow_schema)
        delta_compat.append(
            self.uri(table),
            data,
            storage_options=self.target.storage_options(),
            metadata={"generator": GENERATOR, **metadata},
        )
        return int(self._open(table).version())

    def merge_patches(self, table: Table, patches: pa.Table, metadata: dict[str, str]) -> int:
        """Apply patches (pk + all mutable columns); the last patch per key wins."""
        if patches.num_rows == 0:
            raise ValueError("empty merge")
        patches = dedupe_last(
            patches.select(table.patch_schema.names).cast(table.patch_schema), table.primary_key
        )
        key = table.primary_key
        keys = patches.column(key)
        lo, hi = pc.min(keys).as_py(), pc.max(keys).as_py()
        predicate = f"t.{key} = s.{key} AND t.{key} >= {int(lo)} AND t.{key} <= {int(hi)}"
        updates = {c: f"s.{c}" for c in table.mutable_columns}
        dt = self._open(table)
        delta_compat.merge_update(
            dt, patches, predicate=predicate, updates=updates, metadata={"generator": GENERATOR, **metadata}
        )
        return int(self._open(table).version())

    def restore(self, table: Table, version: int, metadata: dict[str, str]) -> int:
        dt = self._open(table)
        delta_compat.restore(
            dt, version, {"generator": GENERATOR, "generator_action": "recovery-restore", **metadata}
        )
        return int(self._open(table).version())

    # -- maintenance -----------------------------------------------------------------------------
    def maintain(
        self, table: Table, metadata: dict[str, str], *, max_files: int, vacuum_hours: int | None
    ) -> dict[str, Any]:
        """Compact small files when there are many, vacuum old files and clean up old log entries."""
        dt = self._open(table)
        out: dict[str, Any] = {"files_before": delta_compat.file_count(dt)}
        if out["files_before"] >= max_files:
            delta_compat.compact(
                dt, 128 * 1024 * 1024, {"generator": GENERATOR, "generator_action": "maintenance", **metadata}
            )
            dt = self._open(table)
        if vacuum_hours is not None:
            try:
                out["vacuumed"] = len(
                    delta_compat.vacuum(dt, vacuum_hours, {"generator": GENERATOR, **metadata})
                )
            except Exception as exc:  # pragma: no cover - storage without vacuum support
                out["vacuum_error"] = str(exc)[:200]
            dt = self._open(table)
        delta_compat.cleanup_metadata(dt)
        out["files_after"] = delta_compat.file_count(self._open(table))
        out["version"] = int(self._open(table).version())
        return out

    def vacuum_superseded(self, table: Table, metadata: dict[str, str]) -> int:
        """Delete every file no longer referenced by the current version (no retention).

        Only safe right after a commit point: recovery never restores to an older version.
        Returns the new table version."""
        dt = self._open(table)
        delta_compat.vacuum(
            dt, 0, {"generator": GENERATOR, "generator_action": "catch-up-vacuum", **metadata}
        )
        return int(self._open(table).version())

    # -- reads ---------------------------------------------------------------------------------
    def read(self, table: Table, columns: list[str] | None = None) -> pa.Table:
        return delta_compat.to_pyarrow(self._open(table), columns)


def dedupe_last(data: pa.Table, key: str) -> pa.Table:
    """Keep the last row per key (stable), sorted by key."""
    keys = data.column(key).to_numpy()
    if keys.size == 0:
        return data
    reversed_keys = keys[::-1]
    _, first_in_reversed = np.unique(reversed_keys, return_index=True)
    last_idx = keys.size - 1 - first_in_reversed  # np.unique sorts by key
    return data.take(pa.array(last_idx))
