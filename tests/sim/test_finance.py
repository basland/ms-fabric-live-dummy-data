import collections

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
    assert 0.02 < ebit / revenue < 0.08, ebit / revenue
