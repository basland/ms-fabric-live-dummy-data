"""Write Parquet data files into a Delta table folder without committing them.

Used by the company-slice workers: each worker writes the files of its own rows straight into the
table folders, and the runner commits them centrally (one Delta commit per table, in order), so
rows no longer travel between processes. Files that are written but never committed (a crash
before the commit) are invisible to readers; the weekly full vacuum removes them.

The add actions carry Delta statistics (row count, null counts, minimum and maximum of integer,
date, timestamp, boolean and short text columns) so readers and MERGE can skip files.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from brick_and_batch.schema.registry import PARTITION_COLUMN, Table

MAX_TEXT_STAT = 32  # longer text values get no min/max (a truncated maximum would be wrong)


@dataclass(frozen=True)
class DataFile:
    """A written, not yet committed data file (picklable, sent from a worker to the runner)."""

    path: str  # relative to the table root
    size: int
    partition_values: dict[str, str | None]
    modification_time: int
    stats: str
    rows: int


def filesystem(table_uri: str, storage_options: dict[str, str] | None) -> pafs.FileSystem:
    """A pyarrow filesystem rooted at the table folder, on the same storage layer as deltalake."""
    from deltalake.fs import DeltaStorageHandler

    return pafs.PyFileSystem(DeltaStorageHandler(table_uri, storage_options))


def write_files(
    table: Table, data: pa.Table, table_uri: str, storage_options: dict[str, str] | None
) -> list[DataFile]:
    """Write ``data`` (cast to the table schema) as one file per partition; return the add actions."""
    if data.num_rows == 0:
        return []
    data = data.select(table.column_names).cast(table.arrow_schema)
    fs = filesystem(table_uri, storage_options)
    if not table.partitioned:
        return [_write(fs, data, "", {})]
    name = PARTITION_COLUMN.name
    months = data.column(name).to_numpy()
    order = np.argsort(months, kind="stable")
    data, months = data.take(pa.array(order)), months[order]
    starts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    ends = np.r_[starts[1:], months.size]
    body = data.drop_columns([name])
    return [
        _write(fs, body.slice(s, e - s), f"{name}={int(months[s])}/", {name: str(int(months[s]))})
        for s, e in zip(starts.tolist(), ends.tolist())
    ]


def _write(fs: pafs.FileSystem, data: pa.Table, prefix: str, partition: dict[str, str | None]) -> DataFile:
    path = f"{prefix}part-{uuid.uuid4()}.snappy.parquet"
    pq.write_table(data, path, filesystem=fs, compression="snappy")
    info = fs.get_file_info(path)
    return DataFile(
        path=path,
        size=int(info.size),
        partition_values=partition,
        modification_time=int(time.time() * 1000),
        stats=json.dumps(file_stats(data), separators=(",", ":")),
        rows=data.num_rows,
    )


def file_stats(data: pa.Table) -> dict[str, Any]:
    """Delta file statistics: numRecords, nullCount, and min/max where they are exact."""
    mins: dict[str, Any] = {}
    maxs: dict[str, Any] = {}
    nulls: dict[str, int] = {}
    for field, col in zip(data.schema, data.columns):
        nulls[field.name] = int(col.null_count)
        if col.null_count == len(col) or not _has_min_max(field.type):
            continue
        mm = pc.min_max(col)
        lo, hi = mm["min"], mm["max"]
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            lo_s, hi_s = lo.as_py(), hi.as_py()
            if len(lo_s) > MAX_TEXT_STAT or len(hi_s) > MAX_TEXT_STAT:
                continue
            mins[field.name], maxs[field.name] = lo_s, hi_s
        elif pa.types.is_timestamp(field.type):
            mins[field.name] = _timestamp(lo.value, field.type.unit, up=False)
            maxs[field.name] = _timestamp(hi.value, field.type.unit, up=True)
        elif pa.types.is_date(field.type):
            mins[field.name], maxs[field.name] = lo.as_py().isoformat(), hi.as_py().isoformat()
        else:
            mins[field.name], maxs[field.name] = lo.as_py(), hi.as_py()
    return {"numRecords": data.num_rows, "minValues": mins, "maxValues": maxs, "nullCount": nulls}


def _has_min_max(t: pa.DataType) -> bool:
    return (
        pa.types.is_integer(t)
        or pa.types.is_boolean(t)
        or pa.types.is_date(t)
        or pa.types.is_timestamp(t)
        or pa.types.is_string(t)
        or pa.types.is_large_string(t)
    )


_PER_MS = {"s": None, "ms": 1, "us": 1_000, "ns": 1_000_000}


def _timestamp(value: int, unit: str, *, up: bool) -> str:
    """ISO text in milliseconds (the Delta convention), rounded outwards so the range stays exact."""
    if unit == "s":
        ms = value * 1000
    else:
        per = _PER_MS[unit]
        ms = -(-value // per) if up else value // per
    stamp = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(milliseconds=ms)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}Z"
