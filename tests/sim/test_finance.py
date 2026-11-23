import collections
import datetime as dt
from decimal import Decimal

import numpy as np
import pytest

from brick_and_batch.runner.files import StateFiles
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.state import State
from brick_and_batch.storage.target import LocalTarget


@pytest.fixture(scope="module")
def gl(mini_lakehouse):
    je = {r["journal_entry_id"]: r for r in mini_lakehouse.table("erp.journal_entry").to_pylist()}
    lines = mini_lakehouse.table("erp.journal_entry_line").to_pylist()
    acc = {
        r["gl_account_id"]: r["account_number"] for r in mini_lakehouse.table("erp.gl_account").to_pylist()
    }
    return je, lines, acc


def _balances(gl):
    je, lines, acc = gl
    bal = collections.Counter()
    for r in lines:
        comp = je[r["journal_entry_id"]]["company_id"]
        bal[(comp, acc[r["gl_account_id"]])] += r["debit_amount"] - r["credit_amount"]
    return bal


def test_every_journal_balances(gl):
    je, lines, _ = gl
    per = collections.Counter()
    for r in lines:
        per[r["journal_entry_id"]] += r["debit_amount"] - r["credit_amount"]
        assert r["debit_amount"] >= 0 and r["credit_amount"] >= 0
    assert all(v == 0 for v in per.values())
    assert set(per) == set(je)


def test_trial_balance_zero_per_company(gl):
    tb = collections.Counter()
    for (comp, _a), v in _balances(gl).items():
        tb[comp] += v
    assert all(v == 0 for v in tb.values())


def test_receivables_reconcile(gl, mini_lakehouse):
    bal = _balances(gl)
    open_ar = collections.Counter()
    for r in mini_lakehouse.table("erp.sales_invoice").to_pylist():
        open_ar[r["company_id"]] += r["open_amount"]
    for comp in {c for c, _ in bal}:
        assert bal[(comp, "1100")] == open_ar[comp], comp


def test_payables_reconcile(gl, mini_lakehouse):
    je, lines, acc = gl
    bal = _balances(gl)
    open_ids = {
        r["supplier_invoice_id"]
        for r in mini_lakehouse.table("erp.supplier_invoice").to_pylist()
        if r["open_amount"] > 0
    }
    open_ap = collections.Counter()
    for r in lines:
        e = je[r["journal_entry_id"]]
        if e["journal_type"] == "T5" and e["source_id"] in open_ids and acc[r["gl_account_id"]] == "2000":
            open_ap[e["company_id"]] += r["debit_amount"] - r["credit_amount"]
    for comp in {c for c, _ in bal}:
        assert bal[(comp, "2000")] == open_ap[comp], comp


def test_inventory_and_grir_reconcile(gl, mini_lakehouse):
    from brick_and_batch.world.world import MINI, World
    from tests.sim_fixtures import MINI_CFG

    files = StateFiles(LocalTarget(mini_lakehouse.root).state_dir)
    state = State.load(files.root / files.latest_progress().snapshot)
    world = World(MINI_CFG, MINI)
    g = state.groups[inv.GROUP]
    slots, prods = inv.slot_of(g["key"]), inv.product_of(g["key"])
    company = world.network.company[slots]
    stock_value = collections.Counter()
    std = state.groups["std_cost"]
    for c, p, q in zip(company.tolist(), prods.tolist(), g["on_hand"].tolist()):
        stock_value[1000 + c] += (int(std[f"c{c}"][p]) * q * 2 + 100_000) // 200_000  # half-up, cents
    # goods shipped by the DC but not yet received by the store are still on the books
    last_day = files.latest_progress().through_date.toordinal()
    tl = state.groups.get("to_lines")
    if tl:
        transit = (tl["ship"] <= last_day) & (tl["recv"] > last_day)
        for k, q in zip(tl["store_key"][transit].tolist(), tl["qty"][transit].tolist()):
            c = int(world.network.company[k >> 20])
            stock_value[1000 + c] += (int(std[f"c{c}"][k & ((1 << 20) - 1)]) * q * 2 + 100_000) // 200_000
    # sales of store days that have not synced yet left the shelf but are not booked yet
    held = state.groups.get("ob:erp.stock_movement")
    if held:
        for w, q, cost in zip(
            held["warehouse_id"].tolist(), held["quantity"].tolist(), held["unit_cost"].tolist()
        ):
            stock_value[1000 + w // 10**11] -= (cost * q * 2 + (100_000 if q > 0 else -100_000)) // 200_000
    bal = _balances(gl)
    diffs = {}
    for comp, v in stock_value.items():
        # per-movement rounding (half a cent per ledger row) is the only allowed difference
        diffs[comp] = int(bal[(comp, "1200")] * 100) - v
    assert all(abs(d) <= max(500, stock_value[c] // 10_000) for c, d in diffs.items()), diffs
    grir = state.groups["gl_grir"]
    open_grir = collections.Counter()
    for gr, v in zip(grir["gr"].tolist(), grir["value"].tolist()):
        open_grir[1000 + gr // 10**11] += v
    for comp in {c for c, _ in bal}:
        assert -int(bal[(comp, "2100")] * 100) == open_grir[comp], comp


def test_cost_centers_valid(gl, mini_lakehouse):
    je, lines, _ = gl
    cc = {r["cost_center_id"]: r for r in mini_lakehouse.table("erp.cost_center").to_pylist()}
    for r in lines:
        c = cc[r["cost_center_id"]]
        assert c["company_id"] == je[r["journal_entry_id"]]["company_id"]


def test_ebit_band(gl):
    je, lines, acc = gl
    pl = collections.Counter()
    for r in lines:
        e = je[r["journal_entry_id"]]
        if (e["fiscal_period"] in (1, 2, 3) and e["fiscal_year"] == 2026) or e["fiscal_period"] == 12:
            a = acc[r["gl_account_id"]]
            if a[0] in "4789":
                pl[a] += r["credit_amount"] - r["debit_amount"]
    revenue = pl["8000"] + pl["8100"]
    ebit = sum(pl.values())
    assert revenue > 0
    # the band the module documents; inbound freight is paid, so it no longer shows up as a gain
    assert 0.03 < ebit / revenue < 0.06, ebit / revenue


def test_price_variance_is_not_freight(gl):
    """Supplier invoices clear GR/IR at the purchase-price part of standard cost, so price
    variances go both ways instead of crediting the freight uplift on nearly every invoice."""
    je, lines, acc = gl
    sign = collections.Counter()
    for r in lines:
        if je[r["journal_entry_id"]]["journal_type"] == "T5" and acc[r["gl_account_id"]] == "7100":
            sign["credit" if r["credit_amount"] > 0 else "debit"] += 1
    assert sign["credit"] < 0.7 * (sign["credit"] + sign["debit"]), sign


def test_store_days_post_on_business_date(gl, mini_lakehouse):
    """Revenue and cost of sales of a store day are posted together, on its business date, also
    when the store syncs late."""
    je, lines, acc = gl
    sales, cogs = collections.Counter(), collections.Counter()
    for r in mini_lakehouse.table("erp.pos_transaction").to_pylist():
        sales[(_cc(r["store_id"]), r["business_date"])] += r["total_amount"] - r["vat_amount"]
    for r in mini_lakehouse.table("erp.stock_movement").to_pylist():
        if r["movement_type"] in ("SALE", "CUSTOMER_RETURN") and r["reference_type"] == "POS":
            cogs[(_cc(r["warehouse_id"]), r["movement_date"])] -= r["quantity"] * r["unit_cost"]
    gl_sales, gl_cogs = collections.Counter(), collections.Counter()
    for r in lines:
        e = je[r["journal_entry_id"]]
        if e["journal_type"] == "T1":
            key = (r["cost_center_id"], e["posting_date"])
            if acc[r["gl_account_id"]] == "8000":
                gl_sales[key] += r["credit_amount"] - r["debit_amount"]
            elif acc[r["gl_account_id"]] == "7000":
                gl_cogs[key] += r["debit_amount"] - r["credit_amount"]
    assert {k: v for k, v in sales.items() if v} == {k: v for k, v in gl_sales.items() if v}
    assert set(gl_cogs) <= set(cogs)
    assert all(abs(gl_cogs.get(k, 0) - v) <= Decimal("0.5") for k, v in cogs.items())


def test_late_store_days_keep_movements_with_receipts(mini_lakehouse):
    """SALE movements of a store day carry the sync time of that day's receipts, so the
    movements of a day that syncs late reach the ERP in the same batch as its receipts."""
    batch = {}
    for r in mini_lakehouse.table("erp.pos_transaction").to_pylist():
        if r["transaction_type"] == "SALE":
            key = (r["store_id"], r["business_date"])
            batch[key] = max(batch.get(key, r["created_on"]), r["created_on"])
    late = 0
    for r in mini_lakehouse.table("erp.stock_movement").to_pylist():
        if r["movement_type"] == "SALE":
            key = (r["warehouse_id"], r["movement_date"])
            assert key in batch, key
            assert r["created_on"] <= batch[key] + dt.timedelta(seconds=1), key
            late += r["created_on"].date() > r["movement_date"]
    assert late > 0


def test_inventory_per_cost_center(gl, mini_lakehouse):
    """Each warehouse cost center holds the value of its own stock (goods in transit stay on the
    DC until the store receives them); none is negative."""
    from brick_and_batch.world.world import MINI, World
    from tests.sim_fixtures import MINI_CFG

    _je, lines, acc = gl
    files = StateFiles(LocalTarget(mini_lakehouse.root).state_dir)
    state = State.load(files.root / files.latest_progress().snapshot)
    world = World(MINI_CFG, MINI)
    net = world.network
    g = state.groups[inv.GROUP]
    std = state.groups["std_cost"]
    expected = collections.Counter()
    for s, p, q in zip(
        inv.slot_of(g["key"]).tolist(), inv.product_of(g["key"]).tolist(), g["on_hand"].tolist()
    ):
        expected[_cc(int(net.warehouse_id[s]))] += Decimal(int(std[f"c{int(net.company[s])}"][p]) * q) / 10**7
    last_day = files.latest_progress().through_date.toordinal()
    tl = state.groups.get("to_lines")
    if tl:
        transit = (tl["ship"] <= last_day) & (tl["recv"] > last_day)
        for k, q in zip(tl["store_key"][transit].tolist(), tl["qty"][transit].tolist()):
            c = int(net.company[k >> 20])
            dc = int(net.warehouse_id[np.nonzero(net.is_dc & (net.company == c))[0][0]])
            expected[_cc(dc)] += Decimal(int(std[f"c{c}"][k & ((1 << 20) - 1)]) * q) / 10**7
    held = state.groups.get("ob:erp.stock_movement")  # sales of store days not synced yet
    if held:
        for w, q, cost in zip(
            held["warehouse_id"].tolist(), held["quantity"].tolist(), held["unit_cost"].tolist()
        ):
            expected[_cc(w)] -= Decimal(cost * q) / 10**7
    ledger = collections.Counter()
    for r in lines:
        if acc[r["gl_account_id"]] == "1200":
            ledger[r["cost_center_id"]] += r["debit_amount"] - r["credit_amount"]
    assert all(v >= 0 for v in ledger.values()), {k: v for k, v in ledger.items() if v < 0}
    for cc in set(expected) | set(ledger):
        diff = abs(ledger.get(cc, 0) - expected.get(cc, 0))
        assert diff <= max(Decimal(5), abs(expected.get(cc, 0)) / 10_000), (cc, diff)


def _cc(warehouse_id: int) -> int:
    from brick_and_batch.sim.finance import HQ_SEQ

    return (warehouse_id // 10**11) * 10**11 + HQ_SEQ + warehouse_id % 1000


def test_journal_amounts_and_rates_without_overflow():
    """Journal lines carry their own transaction amount; rates of large amounts do not wrap."""
    from types import SimpleNamespace

    from brick_and_batch.sim import finance as fin

    j = fin.Journal(SimpleNamespace(ordinal=dt.date(2026, 1, 5).toordinal()))
    big = 8 * 10**16  # its product with another large amount does not fit in 64 bits
    eur = np.array(["EUR", "EUR"], dtype=object)
    j.add(
        np.array([6, 1]),
        "T5",
        "Supplier invoice",
        "SUPPLIER_INVOICE",
        np.array([1, 2]),
        [
            (fin.GRIR, 1, np.array([big, 1000])),
            (fin.PPV, 1, np.array([5, -3])),
            (fin.AP, 1, np.array([-big - 5, -997]), eur, np.array([-(big // 25), -997])),
        ],
    )
    b = j.blocks[0]
    cz = b["line_entry"] == 0
    assert list(b["tx_currency"][cz]) == ["CZK", "CZK", "EUR"]
    assert b["tx_amount"][cz][-1] == -(big // 25)
    assert b["rate"][cz][-1] == 25_000_000  # CZK per EUR with six decimals
    assert list(b["rate"][cz][:2]) == [1_000_000, 1_000_000]
    assert list(b["tx_amount"][cz][:2]) == [big, 5]
    nl = b["line_entry"] == 1
    assert list(b["rate"][nl]) == [1_000_000] * 3
    assert list(b["tx_amount"][nl]) == [1000, -3, -997]
    with pytest.raises(AssertionError):
        j.add(np.array([1]), "T5", "x", None, None, [(fin.AP, 1, np.array([1]))])


def test_online_payments_on_invoice_day(mini_lakehouse):
    """Online payments are captured per shipment invoice, on the invoice day, never before it."""
    invoices = {r["sales_invoice_id"]: r for r in mini_lakehouse.table("erp.sales_invoice").to_pylist()}
    online = [
        r for r in mini_lakehouse.table("erp.customer_payment").to_pylist() if r["payment_method"] == "ONLINE"
    ]
    assert online
    for r in online:
        i = invoices[r["sales_invoice_id"]]
        assert r["payment_date"] == i["invoice_date"] and r["created_on"] >= i["created_on"]


def test_credit_blocks_follow_the_day(mini_lakehouse):
    """No on-account store invoice is issued to a customer after the customer was blocked."""
    blocked = {
        r["customer_id"]: r["modified_on"]
        for r in mini_lakehouse.table("erp.customer").to_pylist()
        if r["is_blocked"]
    }
    assert blocked
    for r in mini_lakehouse.table("erp.sales_invoice").to_pylist():
        if r["pos_transaction_id"] is not None and r["customer_id"] in blocked:
            assert r["created_on"] < blocked[r["customer_id"]], r["invoice_number"]
