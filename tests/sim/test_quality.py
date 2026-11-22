"""Clean-twin and defect-rate tests: the same seed at dirty-data rate 0 and 0.05."""

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.core.ids import HEADROOM_START, ID_BLOCK
from brick_and_batch.publish import dirty
from brick_and_batch.runner.runner import run
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.simulation import factory
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG, Lakehouse

UNTIL = dt.date(2026, 1, 10)
RATE = 0.05


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    out = {}
    for rate in (0.0, RATE):
        root = tmp_path_factory.mktemp(f"twin{rate}")
        run(
            LocalTarget(root),
            MINI_CFG.replace(dirty_data_rate=rate),
            until=UNTIL,
            simulation_factory=factory(MINI),
            log=lambda m: None,
        )
        out[rate] = Lakehouse(root)
    return out


def _regular(t: pa.Table, pk: str) -> pa.Table:
    ids = t.column(pk).to_numpy()
    return t.filter(pa.array(ids % ID_BLOCK < HEADROOM_START)).sort_by(pk)


def test_clean_twin_ids_and_values(twins):
    for name, table in TABLES.items():
        clean = _regular(twins[0.0].table(name), table.primary_key)
        noisy = _regular(twins[RATE].table(name), table.primary_key)
        assert clean.column(table.primary_key).equals(noisy.column(table.primary_key)), name
        for col in table.all_columns:
            if col.dirty:
                continue
            assert clean.column(col.name).equals(noisy.column(col.name)), f"{name}.{col.name}"


def test_defects_present_and_bounded(twins):
    changed = total = 0
    for name in ("crm.contact", "crm.account", "crm.lead", "erp.customer"):
        table = TABLES[name]
        clean = _regular(twins[0.0].table(name), table.primary_key)
        noisy = _regular(twins[RATE].table(name), table.primary_key)
        for col in table.all_columns:
            if col.dirty:
                a, b = clean.column(col.name).to_pylist(), noisy.column(col.name).to_pylist()
                changed += sum(x != y for x, y in zip(a, b))
                total += len(a)
    share = changed / total
    assert 0.005 < share < 0.15, share


def test_duplicates(twins):
    for name in ("erp.customer", "crm.contact", "erp.pos_transaction"):
        table = TABLES[name]
        assert (twins[0.0].table(name).column(table.primary_key).to_numpy() % ID_BLOCK < HEADROOM_START).all()
    pos = twins[RATE].table("erp.pos_transaction")
    ids = pos.column("pos_transaction_id").to_numpy()
    dup = ids % ID_BLOCK >= HEADROOM_START
    assert 0 < dup.mean() < 0.1
    receipts = pos.column("receipt_number").to_pylist()
    originals = {r for r, d in zip(receipts, dup) if not d}
    assert all(r in originals for r, d in zip(receipts, dup) if d)  # same receipt numbers, new ids
    lines = twins[RATE].table("erp.pos_transaction_line")
    parents = set(ids.tolist())
    assert set(lines.column("pos_transaction_id").to_pylist()) <= parents
    cust = twins[RATE].table("erp.customer").column("customer_id").to_numpy()
    assert (cust % ID_BLOCK >= HEADROOM_START).any()


def test_rate_zero_is_identity():
    t = TABLES["crm.contact"]
    data = pa.table({c.name: pa.nulls(0, c.arrow_type) for c in t.all_columns})
    assert dirty.apply(t, data, 42, 0.0) is data


def test_transforms_deterministic():
    assert dirty.typo("Hauptstraße", 12345) == dirty.typo("Hauptstraße", 12345)
    assert dirty.erp_number("C3012345", 0, 1) == "3012345"
    assert dirty.fmt("postal_code", "1234 AB", 0) == "1234AB"
    assert np.isfinite(dirty.intensity(TABLES["crm.lead"]))


def test_change_processes_and_soft_deletes(mini_lakehouse):
    for name, table in TABLES.items():
        t = mini_lakehouse.table(name)
        if t.num_rows == 0:
            continue
        created = t.column("created_on").cast(pa.int64()).to_numpy()
        modified = t.column("modified_on").cast(pa.int64()).to_numpy()
        assert (modified >= created).all(), name
        ids = t.column(table.primary_key).to_numpy()
        assert len(np.unique(ids)) == ids.size, name
    customers = mini_lakehouse.table("erp.customer").to_pylist()
    assert any(c["modified_on"] > c["created_on"] for c in customers)
    assert {c["customer_status"] for c in customers} <= {"ACTIVE", "DORMANT", "CLOSED"}
    for c in customers:
        assert c["is_deleted"] == (c["customer_status"] == "CLOSED")
    for p in mini_lakehouse.table("erp.product").to_pylist():
        if p["is_deleted"]:
            assert p["status"] == "DISCONTINUED"
