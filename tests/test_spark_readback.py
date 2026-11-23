"""Delta tables written with deltalake are readable with Spark + Delta at Fabric Runtime 2.0 versions."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pyarrow as pa
import pytest

from tests.conftest import read_lakehouse_table

pytestmark = pytest.mark.spark


def test_runtime_versions(spark):
    import sys
    from importlib.metadata import version

    assert sys.version_info[:2] == (3, 13)
    assert spark.version.startswith("4.1")
    assert version("delta-spark").startswith("4.2")


def test_deltalake_table_reads_back(spark, tmp_path):
    from deltalake import write_deltalake

    utc = dt.timezone.utc
    data = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int64()),
            "code": pa.array(["A", "B", None], pa.string()),
            "amount": pa.array([Decimal("2.67"), Decimal("-1.00"), None], pa.decimal128(18, 2)),
            "business_date": pa.array([dt.date(2026, 1, 1)] * 3, pa.date32()),
            "created_on": pa.array(
                [dt.datetime(2026, 1, 1, 8, 30, tzinfo=utc)] * 3, pa.timestamp("us", "UTC")
            ),
        }
    )
    write_deltalake(str(tmp_path / "Tables" / "erp" / "probe"), data)
    df = read_lakehouse_table(spark, tmp_path, "erp", "probe").orderBy("id")
    rows = df.collect()
    assert [r.id for r in rows] == [1, 2, 3]
    assert rows[0].amount == Decimal("2.67") and rows[2].amount is None
    assert dict(df.dtypes)["amount"] == "decimal(18,2)"
    assert dict(df.dtypes)["created_on"] == "timestamp"
    # collect() renders timestamps in the driver's local zone; compare the UTC instant instead.
    micros = df.selectExpr("unix_micros(created_on) AS us").first().us
    assert micros == int(dt.datetime(2026, 1, 1, 8, 30, tzinfo=utc).timestamp()) * 1_000_000


def test_generated_lakehouse_reads_back(spark, mini_lakehouse):
    from brick_and_batch.schema import TABLES

    for name, table in TABLES.items():
        schema, t = name.split(".")
        expected = mini_lakehouse.table(name)
        df = read_lakehouse_table(spark, mini_lakehouse.root, schema, t)
        assert df.count() == expected.num_rows, name
        assert df.columns == table.column_names, name
    lines = read_lakehouse_table(spark, mini_lakehouse.root, "erp", "pos_transaction_line")
    receipts = read_lakehouse_table(spark, mini_lakehouse.root, "erp", "pos_transaction")
    joined = lines.groupBy("pos_transaction_id").sum("line_amount").join(receipts, "pos_transaction_id")
    assert joined.filter("`sum(line_amount)` <> total_amount").count() == 0


def test_slice_written_files_read_back(spark, tmp_path):
    """Data files written by company-slice workers and committed with their own statistics read
    back in Spark, also with filters that use those statistics to skip files."""
    from brick_and_batch.runner.runner import run
    from brick_and_batch.schema import TABLES
    from brick_and_batch.sim.simulation import factory
    from brick_and_batch.storage.delta_store import DeltaStore
    from brick_and_batch.storage.target import LocalTarget
    from brick_and_batch.world.world import MINI
    from tests.sim_fixtures import MINI_CFG

    cfg = MINI_CFG.replace(history_start_date=dt.date(2025, 12, 10), scale_factor=0.2)
    target = LocalTarget(tmp_path)
    run(
        target,
        cfg,
        until=dt.date(2025, 12, 20),
        simulation_factory=factory(MINI),
        log=lambda m: None,
        workers=2,
        maintenance=False,
    )
    store = DeltaStore(target)
    table = TABLES["erp.pos_transaction"]
    expected = store.read(table, ["pos_transaction_id", "transaction_at"])
    df = read_lakehouse_table(spark, tmp_path, "erp", "pos_transaction")
    assert df.count() == expected.num_rows
    ids = sorted(expected.column("pos_transaction_id").to_pylist())
    mid = ids[len(ids) // 2]
    assert df.where(f"pos_transaction_id >= {mid}").count() == sum(i >= mid for i in ids)
    last = max(expected.column("transaction_at").to_pylist())
    stamp = last.strftime("%Y-%m-%d %H:%M:%S.%f")
    assert df.where(f"transaction_at >= timestamp'{stamp}'").count() >= 1
