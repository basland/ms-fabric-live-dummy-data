"""Day output of the simulation and conversion of column dicts to Arrow tables.

Processes emit rows and patches as dicts of columns. Values per logical type:

* id / int: integer numpy arrays;
* money / price / quantity / rate / percent: int64 units at the type's scale;
* date: day ordinals (``date.toordinal()``);
* timestamp: int64 microseconds UTC;
* code / text / guid: sequences of ``str`` (``None`` = null);
* bool: boolean arrays.

Nullable numeric columns can be given as :class:`Masked` (values + null mask). Scalars are
broadcast. Missing nullable columns become all-null.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from brick_and_batch.core.clock import EPOCH_ORDINAL
from brick_and_batch.core.money import to_decimal_array
from brick_and_batch.schema.registry import DECIMAL_TYPES, TABLES, Column, Table

Columns = dict[str, Any]


@dataclass
class Masked:
    values: np.ndarray
    mask: np.ndarray  # True = null


@dataclass
class DayOutput:
    rows: dict[str, list[Columns]] = field(default_factory=dict)
    patches: dict[str, list[Columns]] = field(default_factory=dict)

    def add_rows(self, table: str, columns: Columns) -> None:
        if _length(columns):
            self.rows.setdefault(table, []).append(columns)

    def add_patches(self, table: str, columns: Columns) -> None:
        if _length(columns):
            self.patches.setdefault(table, []).append(columns)


def _length(columns: Columns) -> int:
    for v in columns.values():
        if isinstance(v, Masked):
            return len(v.values)
        if isinstance(v, (np.ndarray, list, tuple, pa.Array)):
            return len(v)
    return 0


def _column_array(col: Column, value: Any, n: int) -> pa.Array:
    t = col.arrow_type
    if value is None:
        if not col.nullable:
            raise ValueError(f"missing non-nullable column {col.name}")
        return pa.nulls(n, t)
    if isinstance(value, pa.Array):
        return value.cast(t)
    mask = None
    if isinstance(value, Masked):
        mask = np.asarray(value.mask, dtype=bool)
        value = value.values
    if np.ndim(value) == 0 and not isinstance(value, (list, tuple)):
        value = [value] * n if col.type in ("code", "text", "guid") else np.full(n, value)
    if col.type in DECIMAL_TYPES:
        arr = to_decimal_array(np.asarray(value, dtype=np.int64), t.scale, t.precision, mask)
    elif col.type == "date":
        days = np.asarray(value, dtype=np.int64) - EPOCH_ORDINAL
        arr = pa.array(days.astype(np.int32), pa.int32(), mask=mask).cast(pa.date32())
    elif col.type == "timestamp":
        us = np.asarray(value, dtype=np.int64)
        arr = pa.array(us, pa.int64(), mask=mask).cast(pa.timestamp("us")).cast(t)
    elif col.type in ("code", "text", "guid"):
        seq = value.tolist() if isinstance(value, np.ndarray) else list(value)
        arr = pa.array(seq, pa.string())
        if mask is not None:
            arr = pa.array([None if m else v for v, m in zip(seq, mask)], pa.string())
    else:
        arr = pa.array(np.asarray(value), t, mask=mask)
    if len(arr) != n:
        raise ValueError(f"column {col.name}: length {len(arr)} != {n}")
    if not col.nullable and arr.null_count:
        raise ValueError(f"column {col.name}: nulls in non-nullable column")
    return arr


def to_arrow(table: Table | str, columns: Columns, *, patch: bool = False) -> pa.Table:
    t = TABLES[table] if isinstance(table, str) else table
    n = _length(columns)
    schema = t.patch_schema if patch else t.arrow_schema
    unknown = set(columns) - set(schema.names)
    if unknown:
        raise ValueError(f"{t.full_name}: unknown columns {sorted(unknown)}")
    arrays = []
    for name in schema.names:
        c = t.column(name)
        if name == "is_deleted" and name not in columns:
            arrays.append(pa.array(np.zeros(n, dtype=bool)))
            continue
        if patch and name not in columns:
            raise ValueError(f"{t.full_name}: patch misses mutable column {name}")
        arrays.append(_column_array(c, columns.get(name), n))
    return pa.Table.from_arrays(arrays, schema=schema)
