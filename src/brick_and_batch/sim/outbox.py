"""Late-arrival outbox.

Rows that reach the source system later than the business event (store POS batches synced a
few days late, CRM activities logged after the fact, loyalty syncs, ERP numbers reaching the
CRM) are held in the generator state with a release day and emitted on that day. Their
created_on is the release moment, so incremental loads see them as new rows on that day.
Everything lives in the state snapshot, so the result is independent of chunking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

from brick_and_batch.schema.registry import TABLES
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import DayOutput, Masked
from brick_and_batch.sim.state import State

PREFIX = "ob:"
RELEASE = "_release"
NULL = "_null_"


def _length(columns: dict[str, Any]) -> int:
    for v in columns.values():
        if isinstance(v, Masked):
            return len(v.values)
        if isinstance(v, (np.ndarray, list, tuple, pa.Array)):
            return len(v)
    return 0


def _to_state(table: str, columns: dict[str, Any], n: int) -> dict[str, np.ndarray]:
    """Fixed column layout per table: every column, plus a null mask for non-text columns."""
    t = TABLES[table]
    out: dict[str, np.ndarray] = {}
    for c in t.all_columns:
        text = c.type in ("code", "text", "guid")
        v = columns.get(c.name)
        if text:
            arr = np.empty(n, dtype=object)
            if v is None:
                arr[:] = [None] * n
            elif isinstance(v, pa.Array):
                arr[:] = v.to_pylist()
            elif isinstance(v, Masked):
                arr[:] = [None if m else x for x, m in zip(list(v.values), v.mask)]
            elif np.ndim(v) == 0:
                arr[:] = [v] * n
            else:
                arr[:] = list(v)
            out[c.name] = arr
            continue
        mask = np.zeros(n, bool)
        if v is None:
            vals = np.zeros(n, np.int64) if c.type != "bool" else np.zeros(n, bool)
            mask[:] = c.name != "is_deleted"
        elif isinstance(v, Masked):
            vals, mask = np.asarray(v.values), np.asarray(v.mask, dtype=bool)
        elif np.ndim(v) == 0:
            vals = np.full(n, v)
        else:
            vals = np.asarray(v)
        out[c.name] = vals.astype(bool) if c.type == "bool" else vals.astype(np.int64)
        out[NULL + c.name] = mask
    return out


def split(
    today: int, out: DayOutput, table: str, columns: dict[str, Any], release: np.ndarray
) -> dict[str, np.ndarray] | None:
    """Emit rows due today into ``out``; return the others in the state layout (or ``None``)."""
    n = _length(columns)
    if n == 0:
        return None
    release = np.broadcast_to(np.asarray(release, dtype=np.int64), (n,))
    now = release <= today
    if now.all():
        out.add_rows(table, columns)
        return None
    data = _to_state(table, columns, n)
    if now.any():
        out.add_rows(table, _from_state({k: v[now] for k, v in data.items()}))
    later = {k: v[~now] for k, v in data.items()}
    later[RELEASE] = release[~now].astype(np.int64)
    return later


def keep(state: State, table: str, later: dict[str, np.ndarray]) -> None:
    """Hold rows returned by :func:`split` in the state until their release day."""
    name = PREFIX + table
    if state.group(name):
        state.append_rows(name, later)
    else:
        state.set_group(name, later)


def hold(ctx: Context, table: str, columns: dict[str, Any], release: np.ndarray) -> None:
    """Emit rows due today now; keep the others until their release day."""
    later = split(ctx.ordinal, ctx.out, table, columns, release)
    if later is not None:
        keep(ctx.state, table, later)


def _from_state(data: dict[str, np.ndarray]) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        null = data.get(NULL + k)
        if v.dtype == object:
            vals = v.tolist()
            if null is not None:
                vals = [None if m else x for x, m in zip(vals, null.tolist())]
            cols[k] = vals
        elif null is not None and null.any():
            cols[k] = Masked(v, null)
        else:
            cols[k] = v
    return cols


def release(ctx: Context) -> None:
    """Emit all held rows whose release day is today."""
    d = ctx.ordinal
    for name in sorted(n for n in ctx.state.groups if n.startswith(PREFIX)):
        g = ctx.state.groups[name]
        if not g or not g[RELEASE].size:
            continue
        due = g[RELEASE] <= d
        if not due.any():
            continue
        ctx.out.add_rows(name[len(PREFIX) :], _from_state({k: v[due] for k, v in g.items()}))
        ctx.state.set_group(name, {k: v[~due] for k, v in g.items()})


def pending(ctx: Context, table: str) -> int:
    g = ctx.state.group(PREFIX + table)
    return 0 if not g else int(g[RELEASE].size)
