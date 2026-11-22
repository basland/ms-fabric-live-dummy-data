"""Generator state carried from one day to the next, with snapshots.

State consists of named column groups (dicts of equal-length numpy arrays), named counters and
small JSON-serializable metadata. A snapshot stores each group as an Arrow IPC file plus a
manifest with SHA-256 checksums; loading verifies the checksums.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from brick_and_batch.core.ids import Counters


class SnapshotError(RuntimeError):
    pass


class State:
    def __init__(self) -> None:
        self.groups: dict[str, dict[str, np.ndarray]] = {}
        self.counters = Counters()
        self.meta: dict[str, Any] = {}

    def group(self, name: str) -> dict[str, np.ndarray]:
        return self.groups.setdefault(name, {})

    def set_group(self, name: str, columns: dict[str, np.ndarray]) -> None:
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"state group {name}: columns of different lengths {lengths}")
        self.groups[name] = {k: np.asarray(v) for k, v in columns.items()}

    def append_rows(self, name: str, columns: dict[str, np.ndarray]) -> None:
        cur = self.groups.get(name)
        if not cur:
            self.set_group(name, columns)
            return
        if set(cur) != set(columns):
            raise ValueError(f"state group {name}: column mismatch")
        self.groups[name] = {
            k: np.concatenate([cur[k], np.asarray(columns[k], dtype=cur[k].dtype)]) for k in cur
        }

    def size(self, name: str) -> int:
        g = self.groups.get(name)
        return 0 if not g else len(next(iter(g.values())))

    # -- snapshots ---------------------------------------------------------------------------------
    def save(self, directory: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        files: dict[str, str] = {}
        for name in sorted(self.groups):
            table = _group_to_arrow(self.groups[name])
            path = directory / f"{name}.arrow"
            with pa.OSFile(str(path), "wb") as sink, ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
            files[name] = _sha256(path)
        manifest = {
            "files": files,
            "counters": self.counters.to_dict(),
            "meta": self.meta,
            **(extra or {}),
        }
        tmp = directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str), encoding="utf-8")
        tmp.replace(directory / "manifest.json")
        return manifest

    @classmethod
    def load(cls, directory: Path) -> State:
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise SnapshotError(f"snapshot {directory} has no manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state = cls()
        for name, digest in manifest["files"].items():
            path = directory / f"{name}.arrow"
            if not path.exists() or _sha256(path) != digest:
                raise SnapshotError(f"snapshot file {path} is missing or corrupt")
            with pa.memory_map(str(path), "r") as source:
                table = ipc.open_file(source).read_all()
            state.groups[name] = _arrow_to_group(table)
        state.counters = Counters({k: int(v) for k, v in manifest["counters"].items()})
        state.meta = manifest.get("meta", {})
        return state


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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
