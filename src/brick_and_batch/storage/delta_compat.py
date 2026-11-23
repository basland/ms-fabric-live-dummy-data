"""Compatibility layer for deltalake 0.x and 1.x.

Differences isolated here:

* commit metadata: ``commit_properties=CommitProperties(custom_metadata=...)`` (>= 0.19 / 1.x)
  vs ``custom_metadata=...`` (0.x);
* the ``engine`` keyword of ``write_deltalake`` (0.x only; ``"rust"`` is used when present);
* 1.x accepts any Arrow C-stream source, 0.x needs pyarrow objects (we always pass pyarrow);
* reading a table back returns arro3 objects in 1.x (normalized to pyarrow here).
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import Any

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

try:  # deltalake >= 0.19
    from deltalake import CommitProperties
except ImportError:  # pragma: no cover - old deltalake
    CommitProperties = None  # type: ignore[assignment,misc]

try:
    from deltalake import __version__ as DELTALAKE_VERSION
except ImportError:  # pragma: no cover
    DELTALAKE_VERSION = "unknown"


@cache
def _params(func: Any) -> frozenset[str]:
    try:
        return frozenset(inspect.signature(func).parameters)
    except (TypeError, ValueError):  # pragma: no cover
        return frozenset()


def _meta_kwargs(func: Any, metadata: dict[str, str] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    meta = {k: str(v) for k, v in metadata.items()}
    if "commit_properties" in _params(func) and CommitProperties is not None:
        return {"commit_properties": CommitProperties(custom_metadata=meta)}
    if "custom_metadata" in _params(func):
        return {"custom_metadata": meta}
    return {}


def is_delta_table(uri: str, storage_options: dict[str, str] | None) -> bool:
    if hasattr(DeltaTable, "is_deltatable"):
        return bool(DeltaTable.is_deltatable(uri, storage_options=storage_options))
    try:  # pragma: no cover - old deltalake
        DeltaTable(uri, storage_options=storage_options)
        return True
    except Exception:
        return False


def create_table(
    uri: str,
    schema: pa.Schema,
    *,
    name: str,
    description: str,
    configuration: dict[str, str],
    storage_options: dict[str, str] | None,
    metadata: dict[str, str] | None,
    partition_by: list[str] | None = None,
) -> None:
    DeltaTable.create(
        uri,
        schema,
        mode="ignore",
        partition_by=partition_by,
        name=name,
        description=description,
        configuration=configuration,
        storage_options=storage_options,
        **_meta_kwargs(DeltaTable.create, metadata),
    )


def append(
    table_or_uri: str | DeltaTable,
    data: pa.Table,
    *,
    storage_options: dict[str, str] | None,
    metadata: dict[str, str] | None,
    partition_by: list[str] | None = None,
) -> None:
    """Append ``data``; a DeltaTable handle is updated in place to the new version."""
    kwargs: dict[str, Any] = {"mode": "append", "partition_by": partition_by}
    if isinstance(table_or_uri, str):
        kwargs["storage_options"] = storage_options
    if "engine" in _params(write_deltalake):
        kwargs["engine"] = "rust"
    kwargs.update(_meta_kwargs(write_deltalake, metadata))
    write_deltalake(table_or_uri, data, **kwargs)


def merge_update(
    dt: DeltaTable,
    source: pa.Table,
    *,
    predicate: str,
    updates: dict[str, str],
    metadata: dict[str, str] | None,
) -> dict[str, Any]:
    merger = dt.merge(
        source,
        predicate,
        source_alias="s",
        target_alias="t",
        **_meta_kwargs(DeltaTable.merge, metadata),
    )
    return dict(merger.when_matched_update(updates=updates).execute())


def restore(dt: DeltaTable, version: int, metadata: dict[str, str] | None) -> dict[str, Any]:
    return dict(dt.restore(version, **_meta_kwargs(DeltaTable.restore, metadata)))


def to_pyarrow(dt: DeltaTable, columns: list[str] | None = None) -> pa.Table:
    if hasattr(dt, "to_pyarrow_table"):
        return dt.to_pyarrow_table(columns=columns)
    return pa.table(dt.to_pyarrow_dataset().to_table(columns=columns))  # pragma: no cover


def commit_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Custom metadata of a history entry (top-level keys in 1.x, ``userMetadata`` in some 0.x)."""
    out = dict(entry)
    user = entry.get("userMetadata")
    if isinstance(user, dict):
        out.update(user)
    return out


def file_count(dt: DeltaTable) -> int:
    if hasattr(dt, "file_uris"):
        return len(dt.file_uris())
    return len(dt.files())  # pragma: no cover - old deltalake


def compact(
    dt: DeltaTable,
    target_size: int,
    metadata: dict[str, str] | None,
    partition_filters: list[tuple[str, str, Any]] | None = None,
) -> dict[str, Any]:
    optimizer = dt.optimize
    return dict(
        optimizer.compact(
            partition_filters=partition_filters,
            target_size=target_size,
            **_meta_kwargs(type(optimizer).compact, metadata),
        )
    )


def commit_files(
    dt: DeltaTable,
    files: list[Any],
    schema: pa.Schema,
    *,
    partition_by: list[str] | None,
    metadata: dict[str, str] | None,
) -> None:
    """Commit already written data files (``parquet_files.DataFile``) as one append."""
    from deltalake.transaction import AddAction

    actions = [
        AddAction(f.path, f.size, f.partition_values, f.modification_time, True, f.stats) for f in files
    ]
    dt.create_write_transaction(
        actions,
        "append",
        schema,
        partition_by=partition_by,
        **_meta_kwargs(DeltaTable.create_write_transaction, metadata),
    )
    dt.update_incremental()  # unlike write_deltalake, a transaction does not refresh the handle


def vacuum(
    dt: DeltaTable, retention_hours: int, metadata: dict[str, str] | None, *, full: bool = False
) -> list[str]:
    """Delete superseded files older than the retention; ``full`` also deletes files that were
    never committed (left by a crashed run). Never use ``full`` while uncommitted files may be
    pending (company-slice workers write files before the runner commits them)."""
    kwargs: dict[str, Any] = {
        "retention_hours": retention_hours,
        "dry_run": False,
        "enforce_retention_duration": retention_hours > 0,
    }
    if full and "full" in _params(DeltaTable.vacuum):
        kwargs["full"] = True
    kwargs.update(_meta_kwargs(DeltaTable.vacuum, metadata))
    return list(dt.vacuum(**kwargs))


def cleanup_metadata(dt: DeltaTable) -> None:
    if hasattr(dt, "cleanup_metadata"):
        dt.cleanup_metadata()
