import collections
import datetime as dt

import pytest

from brick_and_batch.runner.files import StateFiles
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim import purchasing
from brick_and_batch.sim.state import State
from brick_and_batch.storage.target import LocalTarget


@pytest.fixture(scope="module")
def final_state(mini_lakehouse):
    files = StateFiles(LocalTarget(mini_lakehouse.root).state_dir)
    latest = files.latest_progress()
    return State.load(files.root / latest.snapshot)


@pytest.fixture(scope="module")
def ledger(mini_lakehouse):
    return mini_lakehouse.table("erp.stock_movement")


def test_ledger_sums_equal_state(final_state, ledger, mini_lakehouse):
    from brick_and_batch.world.world import MINI, World
    from tests.sim_fixtures import MINI_CFG

    world = World(MINI_CFG, MINI)
    slot_of_wh = {int(w): i for i, w in enumerate(world.network.warehouse_id)}
    idx_of_prod = {int(p): i for i, p in enumerate(world.catalog.product_id)}
    sums = collections.Counter()
    for w, p, q in zip(
        ledger["warehouse_id"].to_pylist(), ledger["product_id"].to_pylist(), ledger["quantity"].to_pylist()
    ):
        sums[(slot_of_wh[w], idx_of_prod[p])] += int(q * 1000)
    # sales of store days that have not synced yet: the stock is gone, the rows are in the outbox
    held = final_state.groups.get("ob:erp.stock_movement") or {
        "warehouse_id": [],
        "product_id": [],
        "quantity": [],
    }
    for w, p, q in zip(held["warehouse_id"].tolist(), held["product_id"].tolist(), held["quantity"].tolist()):
        sums[(slot_of_wh[w], idx_of_prod[p])] += q
    g = final_state.groups[inv.GROUP]
    state = dict(
        zip(zip(inv.slot_of(g["key"]).tolist(), inv.product_of(g["key"]).tolist()), g["on_hand"].tolist())
    )
    for k, v in state.items():
        assert sums.get(k, 0) == v, k
    removed = {k: v for k, v in sums.items() if k not in state}
    assert all(v == 0 for v in removed.values())


def test_stock_never_negative(final_state, ledger):
    assert (final_state.groups[inv.GROUP]["on_hand"] >= 0).all()
    rows = sorted(
        zip(
            ledger["warehouse_id"].to_pylist(),
            ledger["product_id"].to_pylist(),
            ledger["movement_date"].to_pylist(),
            ledger["created_on"].to_pylist(),
            ledger["quantity"].to_pylist(),
        )
    )
    running = collections.Counter()
    for w, p, _d, _c, q in rows:
        running[(w, p)] += q
        assert running[(w, p)] >= 0, (w, p, _d)


def test_transfers_dc_to_store_only(mini_lakehouse):
    wh = {r["warehouse_id"]: r["warehouse_type"] for r in mini_lakehouse.table("erp.warehouse").to_pylist()}
    comp = {r["warehouse_id"]: r["company_id"] for r in mini_lakehouse.table("erp.warehouse").to_pylist()}
    for r in mini_lakehouse.table("erp.transfer_order").to_pylist():
        assert wh[r["from_warehouse_id"]] == "DC" and wh[r["to_warehouse_id"]] == "STORE"
        assert comp[r["from_warehouse_id"]] == comp[r["to_warehouse_id"]] == r["company_id"]
        if r["status"] == "RECEIVED":
            assert r["shipped_on"] <= r["received_on"] <= r["shipped_on"] + dt.timedelta(days=4)


def test_purchase_orders(mini_lakehouse):
    wh = {r["warehouse_id"]: r for r in mini_lakehouse.table("erp.warehouse").to_pylist()}
    pos = {r["purchase_order_id"]: r for r in mini_lakehouse.table("erp.purchase_order").to_pylist()}
    for r in pos.values():
        assert (
            wh[r["warehouse_id"]]["warehouse_type"] == "DC"
            and wh[r["warehouse_id"]]["company_id"] == r["company_id"]
        )
    lines = mini_lakehouse.table("erp.purchase_order_line").to_pylist()
    for r in lines:
        assert r["quantity_received"] + r["quantity_cancelled"] <= r["quantity"]
        if r["status"] == "RECEIVED":
            assert r["quantity_received"] == r["quantity"]
        if r["status"] == "OPEN":
            assert r["quantity_received"] == 0
    gr_sum = collections.Counter()
    for r in mini_lakehouse.table("erp.goods_receipt_line").to_pylist():
        gr_sum[r["purchase_order_line_id"]] += r["quantity"]
    for r in lines:
        assert gr_sum.get(r["purchase_order_line_id"], 0) == r["quantity_received"]


def test_ap_open_items(mini_lakehouse):
    inv_rows = mini_lakehouse.table("erp.supplier_invoice").to_pylist()
    paid = collections.Counter()
    country = {1000 + i + 1: c for i, c in enumerate(("NL", "BE", "DE", "AT", "CH", "CZ", "PL", "SE"))}
    for r in mini_lakehouse.table("erp.supplier_payment").to_pylist():
        paid[r["supplier_invoice_id"]] += r["amount"]
        # the Thursday run, moved to the next banking day when Thursday is a bank holiday
        day = r["payment_date"]
        thursday = day - dt.timedelta(days=(day.weekday() - 3) % 7)
        assert purchasing.banking_day(country[r["company_id"]], thursday.toordinal()) == day.toordinal()
    assert paid
    for r in inv_rows:
        assert r["total_amount"] - paid.get(r["supplier_invoice_id"], 0) == r["open_amount"]
        assert r["net_amount"] + r["vat_amount"] == r["total_amount"]
        assert (r["payment_status"] == "PAID") == (r["open_amount"] == 0)


def test_counts_reconcile(mini_lakehouse, ledger):
    lines = mini_lakehouse.table("erp.stock_count_line").to_pylist()
    assert lines
    for r in lines:
        assert r["counted_quantity"] - r["book_quantity"] == r["difference_quantity"]
        assert r["counted_quantity"] >= 0
    diffs = [r["difference_quantity"] for r in lines]
    assert sum(1 for d in diffs if d < 0) > sum(1 for d in diffs if d > 0)  # shrinkage dominates
