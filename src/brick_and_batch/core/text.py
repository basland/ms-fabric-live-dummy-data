"""Text columns built as whole Arrow arrays instead of one Python string at a time.

Day one of a large scale factor renders millions of names, addresses and numbers. These helpers
build them column by column; Arrow and numpy release the GIL, so blocks can run in threads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache, lru_cache
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def strings(values: Iterable[str | None]) -> pa.Array:
    return pa.array(list(values), pa.string())


@lru_cache(maxsize=1024)
def _constant(value: str | None) -> pa.Scalar:
    """Compute functions get constants as Arrow scalars: for a Python value pyarrow looks for pandas
    first, and where pandas is not installed it searches the whole import path on every call."""
    return pa.scalar(value, pa.string())


_EMPTY = _constant("")


@lru_cache(maxsize=1024)
def _options(options: tuple[str | None, ...]) -> pa.Array:
    return strings(options)


def pick(options: Sequence[str | None] | pa.Array, index: Any) -> pa.Array:
    """``options[i]`` for every index. Give long lists as an Arrow array that is kept: most calls
    render a handful of rows, and converting the list would cost more than the rows."""
    if not isinstance(options, pa.Array):
        options = _options(tuple(options))
    return options.take(pa.array(np.asarray(index, dtype=np.int64)))


def join(*parts: pa.Array | str) -> pa.Array:
    """Concatenate columns and constant texts row by row (null when any part is null)."""
    return pc.binary_join_element_wise(*(_constant(p) if isinstance(p, str) else p for p in parts), _EMPTY)


def where(mask: Any, yes: pa.Array | str, no: pa.Array | str | None = None) -> pa.Array:
    """``yes`` where the mask is set, else ``no`` (null by default)."""
    yes, no = (_constant(x) if x is None or isinstance(x, str) else x for x in (yes, no))
    return pc.if_else(pa.array(np.asarray(mask, dtype=bool)), yes, no)


def map_unique(fn: Callable[[str], str], values: pa.Array) -> pa.Array:
    """``fn`` of every value, computed once per distinct value (names repeat all the time)."""
    encoded = values.dictionary_encode()
    return strings(fn(v) for v in encoded.dictionary.to_pylist()).take(encoded.indices)


def scatter(parts: list[pa.Array], positions: list[np.ndarray]) -> pa.Array:
    """Put parts back in row order: ``parts[k][j]`` belongs to row ``positions[k][j]`` (together the
    positions are every row once)."""
    if not parts:
        return strings([])
    if len(parts) == 1 and bool(np.all(np.diff(positions[0]) > 0)):
        return parts[0]
    return pa.concat_arrays(parts).take(pa.array(np.argsort(np.concatenate(positions))))


@cache
def _digit_table(width: int) -> pa.Array:
    return strings(f"{i:0{width}d}" for i in range(10**width))


def digits(values: Any, width: int) -> pa.Array:
    """``f"{value:0{width}d}"`` of every (non-negative) value."""
    values = np.asarray(values, dtype=np.int64)
    if values.size and int(values.max()) >= 10**width:
        return pc.utf8_lpad(pc.cast(pa.array(values), pa.string()), width, "0")
    parts: list[pa.Array | str] = []
    while width > 0:
        w = min(width, 4)
        parts.insert(0, pick(_digit_table(w), values % 10**w))
        values, width = values // 10**w, width - w
    return parts[0] if len(parts) == 1 else join(*parts)


def digit_groups(values: Any, total: int, groups: Sequence[str | int]) -> pa.Array:
    """Spread a ``total``-digit number over a pattern: integers take that many digits (left to
    right), texts are copied. Digits left over are dropped."""
    values = np.asarray(values, dtype=np.int64)
    parts: list[pa.Array | str] = []
    used = 0
    for g in groups:
        if isinstance(g, str):
            parts.append(g)
        else:
            used += g
            parts.append(digits(values // 10 ** (total - used) % 10**g, g))
    return join(*parts)


_HEX = np.frombuffer("".join(f"{i:02x}" for i in range(256)).encode("ascii"), np.uint8).reshape(256, 2)
_GUID_HEX = np.r_[0:8, 9:13, 14:18, 19:23, 24:36]  # positions of the hex digits; dashes in between


def guid_text(hi: np.ndarray, lo: np.ndarray) -> pa.Array:
    """``xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`` of two uint64 halves."""
    n = hi.size
    raw = np.stack([hi, lo], axis=1).astype(">u8").view(np.uint8).reshape(n, 16)
    out = np.full((n, 36), ord("-"), np.uint8)
    out[:, _GUID_HEX] = _HEX[raw].reshape(n, 32)
    offsets = np.arange(0, 36 * n + 1, 36, dtype=np.int32)
    return pa.StringArray.from_buffers(n, pa.py_buffer(offsets), pa.py_buffer(out))


def by_group(groups: Any, render: Callable[[int, np.ndarray], dict[str, pa.Array]]) -> dict[str, pa.Array]:
    """Columns rendered per group (``render(group, rows)``, for example per company), in row order."""
    groups = np.asarray(groups)
    rows = [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    parts = [render(int(groups[r[0]]), r) for r in rows]
    return {name: scatter([p[name] for p in parts], rows) for name in (parts[0] if parts else ())}
