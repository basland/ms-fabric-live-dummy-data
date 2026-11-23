"""Crash recovery: bring every table back to the last commit point.

On start, every table whose Delta version is ahead of the version recorded in the latest
progress record is restored to that version when the generator wrote data to it after the
record. The generator's own maintenance commits (OPTIMIZE, VACUUM) never change data and are not
undone: their files may already be gone. Commits from other writers are refused when they change
data and accepted otherwise. A RESTORE to the recorded version, by anyone, is accepted as the fix
for everything before it.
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


def _restores_to(entry: dict, version: int) -> bool:
    return entry.get("operation") == "RESTORE" and str(
        entry.get("operationParameters", {}).get("version")
    ) == str(version)


def recover(
    store: DeltaStore,
    tables: Iterable[Table],
    progress: Progress,
    run_id: str,
    *,
    faults: Faults = NO_FAULTS,
    log: Callable[[str], None] = lambda _m: None,
    versions: dict[str, int] | None = None,
) -> dict[str, int]:
    """Restore tables ahead of the progress record. Returns {table: restored-to version}.

    ``versions`` (optional) receives the version of every recorded table after recovery."""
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
        if current < recorded:
            raise ForeignWriteError(
                f"Table {table.full_name} is at version {current}, behind its commit point {recorded}: it was "
                "dropped or replaced outside the generator. Reset the generator to start over."
            )
        if versions is not None:
            versions[table.full_name] = current
        if current == recorded:
            continue
        history = store.history(table, limit=current - recorded)
        history = [e for e in history if e["version"] > recorded]
        # a RESTORE to the recorded version settles everything before it
        last_fix = max((e["version"] for e in history if _restores_to(e, recorded)), default=-1)
        history = [e for e in history if e["version"] > last_fix]
        foreign = [e for e in history if not _is_own(e) and e.get("operation") not in MAINTENANCE_OPERATIONS]
        if foreign:
            ops = ", ".join(f"v{e['version']} {e.get('operation')}" for e in foreign)
            raise ForeignWriteError(
                f"Table {table.full_name} was changed outside the generator after its last commit point ({ops}). "
                f"Undo those changes (RESTORE to version {recorded}) or reset the generator."
            )
        own_data = [
            e
            for e in history
            if _is_own(e)
            and e.get("operation") not in MAINTENANCE_OPERATIONS
            and e.get("operation") != "RESTORE"
        ]
        if own_data:
            faults.hit("during_restore")
            log(f"recovery: restoring {table.full_name} from v{current} to v{recorded}")
            new = store.restore(table, recorded, {"run_id": run_id})
            restored[table.full_name] = recorded
            if versions is not None:
                versions[table.full_name] = new
    return restored
