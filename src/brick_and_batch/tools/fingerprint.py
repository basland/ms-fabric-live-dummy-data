"""Content fingerprints of generated tables.

Each table is sorted by its primary key and written as deterministic CSV; the fingerprint is
the SHA-256 of that CSV. Physical layout (files, flush boundaries, Delta versions) does not
influence the fingerprint, only content does.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable

import pyarrow as pa
import pyarrow.csv as pacsv

from brick_and_batch.schema.registry import Table
from brick_and_batch.storage.delta_store import DeltaStore


def table_fingerprint(data: pa.Table, primary_key: str) -> str:
    data = data.sort_by(primary_key)
    buf = io.BytesIO()
    pacsv.write_csv(data, buf, pacsv.WriteOptions(include_header=True, quoting_style="all_valid"))
    return hashlib.sha256(buf.getvalue()).hexdigest()


def fingerprints(store: DeltaStore, tables: Iterable[Table]) -> dict[str, str]:
    out = {}
    for t in tables:
        if store.exists(t):
            out[t.full_name] = table_fingerprint(store.read(t), t.primary_key)
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    import argparse

    from brick_and_batch.schema import TABLES
    from brick_and_batch.storage.target import LocalTarget

    p = argparse.ArgumentParser(description="Fingerprint the tables of a local lakehouse folder.")
    p.add_argument("path")
    args = p.parse_args(argv)
    for name, digest in fingerprints(DeltaStore(LocalTarget(args.path)), TABLES.values()).items():
        print(f"{digest}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
