"""Generator state carried from one day to the next, with snapshots.

State consists of named column groups (dicts of equal-length numpy arrays), named counters and
small JSON-serializable metadata. A snapshot stores each group as an Arrow IPC file plus a
manifest with SHA-256 checksums (zstd-compressed, one file per group); loading verifies the
checksums.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from brick_and_batch.core.ids import Counters


class SnapshotError(RuntimeError):
    pass


GROWTH = 1.5  # capacity growth of appended groups (amortised O(1) appends)
MIN_CAPACITY = 1024


class State:
    def __init__(self) -> None:
        self.groups: dict[str, dict[str, np.ndarray]] = {}
        self.counters = Counters()
        self.meta: dict[str, Any] = {}
        self._backing: dict[str, dict[str, np.ndarray]] = {}  # spare capacity behind appended groups
        self.cache: dict[str, Any] = {}  # derived lookups, rebuilt after a load (never saved)

    def group(self, name: str) -> dict[str, np.ndarray]:
        return self.groups.setdefault(name, {})

    def set_group(self, name: str, columns: dict[str, np.ndarray]) -> None:
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"state group {name}: columns of different lengths {lengths}")
        self.groups[name] = {k: np.asarray(v) for k, v in columns.items()}
        self._backing.pop(name, None)

    def append_rows(self, name: str, columns: dict[str, np.ndarray]) -> None:
        """Append rows. Groups keep spare capacity, so appending k rows costs O(k), not O(size).

        The group's arrays are views of larger backing arrays; a caller that replaced a column or
        the group in the meantime simply makes the next append copy into fresh backing arrays."""
        cur = self.groups.get(name)
        if not cur:
            self.set_group(name, {k: np.array(v, copy=True) for k, v in columns.items()})
            return
        if set(cur) != set(columns):
            raise ValueError(f"state group {name}: column mismatch")
        n = len(next(iter(cur.values())))
        new = {k: np.asarray(columns[k], dtype=cur[k].dtype) for k in cur}
        k = len(next(iter(new.values())))
        backing = self._backing.get(name)
        usable = (
            backing is not None
            and set(backing) == set(cur)
            and all(cur[c].base is backing[c] and len(backing[c]) >= n + k for c in cur)
            and all(cur[c].ctypes.data == backing[c].ctypes.data for c in cur)
        )
        if not usable:
            cap = max(MIN_CAPACITY, int((n + k) * GROWTH))
            backing = {}
            for c, arr in cur.items():
                b = np.empty((cap, *arr.shape[1:]), dtype=arr.dtype)
                b[:n] = arr
                backing[c] = b
            self._backing[name] = backing
        for c in cur:
            backing[c][n : n + k] = new[c]
        self.groups[name] = {c: backing[c][: n + k] for c in cur}

    def size(self, name: str) -> int:
        g = self.groups.get(name)
        return 0 if not g else len(next(iter(g.values())))

    # -- snapshots ---------------------------------------------------------------------------------
    def save(self, directory: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Write every group as a zstd-compressed Arrow IPC file, hashed while written, fsynced,
        plus a manifest. Values in ``meta`` must be plain JSON (no numpy scalars)."""
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        files: dict[str, dict[str, str]] = {}
        options = ipc.IpcWriteOptions(compression="zstd")
        for name in sorted(self.groups):
            table = _group_to_arrow(self.groups[name])
            sink = pa.BufferOutputStream()
            with ipc.new_file(sink, table.schema, options=options) as writer:
                writer.write_table(table)
            data = sink.getvalue().to_pybytes()
            fname = _file_name(name)
            _write_synced(directory / fname, data)
            files[name] = {"file": fname, "sha256": hashlib.sha256(data).hexdigest()}
        manifest = {
            "format": 2,
            "files": files,
            "counters": self.counters.to_dict(),
            "meta": self.meta,
            **(extra or {}),
        }
        text = json.dumps(manifest, indent=1, sort_keys=True)  # fails on values JSON cannot hold
        _write_synced(directory / "manifest.json.tmp", text.encode("utf-8"))
        (directory / "manifest.json.tmp").replace(directory / "manifest.json")
        return manifest

    @classmethod
    def load(cls, directory: Path) -> State:
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise SnapshotError(f"snapshot {directory} has no manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state = cls()
        for name, entry in manifest["files"].items():
            fname, digest = (
                (entry["file"], entry["sha256"]) if isinstance(entry, dict) else (f"{name}.arrow", entry)
            )
            path = directory / fname
            data = path.read_bytes() if path.exists() else b""
            if not data or hashlib.sha256(data).hexdigest() != digest:
                raise SnapshotError(f"snapshot file {path} is missing or corrupt")
            table = ipc.open_file(pa.BufferReader(data)).read_all()
            state.groups[name] = _arrow_to_group(table)
        state.counters = Counters({k: int(v) for k, v in manifest["counters"].items()})
        state.meta = manifest.get("meta", {})
        return state


def _file_name(group: str) -> str:
    """A file name that is safe on every file system (group names may contain ':')."""
    return quote(group, safe="._-") + ".arrow"


def _write_synced(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _group_to_arrow(group: dict[str, np.ndarray]) -> pa.Table:
    arrays = {}
    for k, v in group.items():
        v = np.asarray(v)
        if v.dtype == object or v.dtype.kind == "U":
            arrays[k] = pa.array(v.tolist(), pa.string())
        else:
            arrays[k] = pa.array(v)
    return pa.table(arrays)


def _arrow_to_group(table: pa.Table) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        col = table.column(name)
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            out[name] = np.array(col.to_pylist(), dtype=object)
        else:
            out[name] = np.array(col.to_numpy(), copy=True)  # writable, independent of the IPC buffer
    return out
