"""Data files written outside deltalake (company-slice workers) and committed centrally."""

from __future__ import annotations

import datetime as dt
import json

import pyarrow as pa

from brick_and_batch.schema import TABLES
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.parquet_files import file_stats, write_files
from brick_and_batch.storage.target import LocalTarget

UTC = dt.timezone.utc


def test_statistics_are_exact_or_absent():
    t = pa.table(
        {
            "id": pa.array([3, 1, None], pa.int64()),
            "at": pa.array(
                [
                    dt.datetime(2025, 1, 1, 10, 0, 0, 1500, UTC),
                    dt.datetime(2025, 1, 1, 9, 0, 0, 2700, UTC),
                    None,
                ],
                pa.timestamp("us", tz="UTC"),
            ),
            "day": pa.array([dt.date(2025, 1, 2), dt.date(2025, 1, 1), None], pa.date32()),
            "code": pa.array(["B", "A", None]),
            "long": pa.array(["x" * 40, "y", None]),
            "amount": pa.array([1.5, 2.5, None]),
        }
    )
    s = file_stats(t)
    assert s["numRecords"] == 3
    assert s["nullCount"] == {"id": 1, "at": 1, "day": 1, "code": 1, "long": 1, "amount": 1}
    assert (s["minValues"]["id"], s["maxValues"]["id"]) == (1, 3)
    # milliseconds, rounded outwards: 09:00:00.0027 -> .002, 10:00:00.0015 -> .002
    assert s["minValues"]["at"] == "2025-01-01T09:00:00.002Z"
    assert s["maxValues"]["at"] == "2025-01-01T10:00:00.002Z"
    assert (s["minValues"]["day"], s["maxValues"]["day"]) == ("2025-01-01", "2025-01-02")
    assert (s["minValues"]["code"], s["maxValues"]["code"]) == ("A", "B")
    assert "long" not in s["minValues"] and "amount" not in s["maxValues"]
    json.dumps(s)  # serialisable as the add action's stats text


def test_written_files_are_invisible_until_committed(tmp_path):
    target = LocalTarget(tmp_path)
    store = DeltaStore(target, session=True)
    table = TABLES["erp.code_list"]
    store.create(table, {"run_id": "t"})
    rows = pa.Table.from_arrays([_filled(f.type) for f in table.arrow_schema], schema=table.arrow_schema)
    files = write_files(table, rows, store.uri(table), None)
    assert files and store.read(table).num_rows == 0
    version = store.commit_files(table, files, {"run_id": "t", "chunk_seq": "1"})
    assert version == 1
    assert store.read(table).num_rows == 2
    assert DeltaStore(target).history(table)[-1]["run_id"] == "t"


def _filled(t: pa.DataType) -> pa.Array:
    if pa.types.is_string(t):
        return pa.array(["a", "b"], t)
    if pa.types.is_timestamp(t):
        return pa.array([0, 1], pa.int64()).cast(t)
    if pa.types.is_boolean(t):
        return pa.array([False, True])
    return pa.array([1, 2]).cast(t)
