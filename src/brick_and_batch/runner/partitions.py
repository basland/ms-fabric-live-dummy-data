"""Month partitions of the transactional tables (decision 0002).

A row's ``partition_month`` is the business month in which its id was allocated. Ids are handed
out in order per table and company (``core.ids``), so the state only needs the value of every id
counter at the start of each month: an id whose sequence number lies between the marks of month
``m`` and month ``m + 1`` was allocated in month ``m``. Rows and their later updates (patches) derive
the month the same way from the id, so they always agree, without any simulation module knowing
about partitions. Rows that are published days later (late store syncs) keep the month of their
allocation. Duplicates made by the dirty-data step copy the month of their original.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.ids import ID_BLOCK
from brick_and_batch.schema.registry import Table
from brick_and_batch.sim.state import State

MARKS = "partition_marks"  # state.meta key: {"yyyymm": {"id:<counter>:<company>": value}}


def month_key(day: dt.date) -> int:
    return day.year * 100 + day.month


def mark(state: State, day: dt.date) -> None:
    """Record the id counters at the start of a month (and on the very first simulated day)."""
    marks = state.meta.setdefault(MARKS, {})
    key = str(month_key(day))
    if key in marks or (marks and day.day != 1):
        return
    marks[key] = {k: v for k, v in state.counters.values.items() if k.startswith("id:")}


class MonthLookup:
    """Maps ids of one table to their partition month; built once per flush."""

    def __init__(self, state: State) -> None:
        marks = state.meta.get(MARKS, {})
        self.months = np.array(sorted(int(m) for m in marks), dtype=np.int32)
        self._marks = [marks[str(m)] for m in self.months]
        self._cache: dict[str, np.ndarray] = {}

    def _values(self, counter_key: str) -> np.ndarray:
        v = self._cache.get(counter_key)
        if v is None:
            v = np.array([m.get(counter_key, 0) for m in self._marks], dtype=np.int64)
            self._cache[counter_key] = v
        return v

    def months_of(self, table: Table, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        if not self.months.size:
            raise RuntimeError("no partition marks in the state: mark() must run before the first day")
        out = np.empty(ids.size, dtype=np.int32)
        company = ids // ID_BLOCK
        seq = ids % ID_BLOCK
        for c in np.unique(company):
            sel = company == c
            values = self._values(f"id:{table.id_counter}:{int(c)}")
            idx = np.searchsorted(values, seq[sel], side="left") - 1
            out[sel] = self.months[np.clip(idx, 0, self.months.size - 1)]
        return out
