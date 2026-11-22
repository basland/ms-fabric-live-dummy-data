"""Crash recovery: bring every table back to the last commit point.

On start, every table whose Delta version is ahead of the version recorded in the latest
progress record is restored to that version, unless the latest commit already is a restore to
it. Commits from other writers are refused (data-changing) or accepted (OPTIMIZE / VACUUM).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from brick_and_batch.runner.faults import NO_FAULTS, Faults
from brick_and_batch.runner.files import Progress
from brick_and_batch.schema.registry import Table
from brick_and_batch.storage.delta_store import GENERATOR, DeltaStore

MAINTENANCE_OPERATIONS = {"OPTIMIZE", "VACUUM START", "VACUUM END", "SET TBLPROPERTIES", "CHECKPOINT"}


class ForeignWriteError(RuntimeError):
    pass


def _is_own(entry: dict) -> bool:
    return entry.get("generator") == GENERATOR


def recover(
    store: DeltaStore,
    tables: Iterable[Table],
    progress: Progress,
    run_id: str,
    *,
    faults: Faults = NO_FAULTS,
    log: Callable[[str], None] = lambda _m: None,
) -> dict[str, int]:
    """Restore tables ahead of the progress record. Returns {table: restored-to version}."""
    restored: dict[str, int] = {}
    for table in tables:
        recorded = progress.table_versions.get(table.full_name)
        if recorded is None:
            continue
        current = store.version(table)
        if current is None:
            raise ForeignWriteError(
                f"Table {table.full_name} disappeared; reset the generator to start over."
            )
        history = [e for e in store.history(table) if e["version"] > recorded]
        foreign = [e for e in history if not _is_own(e) and e.get("operation") not in MAINTENANCE_OPERATIONS]
        if foreign:
            ops = ", ".join(f"v{e['version']} {e.get('operation')}" for e in foreign)
            raise ForeignWriteError(
                f"Table {table.full_name} was changed outside the generator after its last commit point ({ops}). "
                f"Undo those changes (RESTORE to version {recorded}) or reset the generator."
            )
        own_writes = [e for e in history if _is_own(e) and e.get("operation") != "RESTORE"]
        latest = history[-1] if history else None
        already_restored = (
            latest is not None
            and latest.get("operation") == "RESTORE"
            and str(latest.get("operationParameters", {}).get("version")) == str(recorded)
        )
        if current > recorded and own_writes and not already_restored:
            # Restore only if a generator write happened after the last restore to the record.
            last_restore = max(
                (
                    e["version"]
                    for e in history
                    if e.get("operation") == "RESTORE"
                    and str(e.get("operationParameters", {}).get("version")) == str(recorded)
                ),
                default=-1,
            )
            if any(e["version"] > last_restore for e in own_writes):
                faults.hit("during_restore")
                log(f"recovery: restoring {table.full_name} from v{current} to v{recorded}")
                store.restore(table, recorded, {"run_id": run_id})
                restored[table.full_name] = recorded
    return restored
