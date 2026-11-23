"""Invariants of the store-side simulation: purchasing, promotions, customers, new and closing
stores, prices, costs and exchange rates. The runs start in the middle of a year (in memory, as
in test_slices), so the first-day rules are exercised too."""

from __future__ import annotations

import collections
import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.core.calendar import is_target_day, is_working_day
from brick_and_batch.core.clock import US_PER_DAY, utc_to_local
from brick_and_batch.runner import partitions
from brick_and_batch.runner.runner import Buffer
from brick_and_batch.schema import TABLES
from brick_and_batch.sim import fx, inventory, promotions, purchasing
from brick_and_batch.sim.prices import shelf_price
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG

D = dt.date


class Run:
    """Rows and patches of an in-memory run, plus checks collected after every day."""

    def __init__(self, start: dt.date, days: int, hook=None, prepare=None) -> None:
        cfg = MINI_CFG.replace(history_start_date=start)
        self.sim = BrickAndBatchSimulation(cfg, MINI)
        self.world = self.sim.world
        if prepare is not None:
            prepare(self.world)
        self.state = self.sim.initial_state()
        self.start = start
        rows: dict[str, list[pa.Table]] = {}
        patches: dict[str, list[pa.Table]] = {}
        self.notes: list = []
        day = start
        for _ in range(days):
            partitions.mark(self.state, day)
            buf = Buffer()
            buf.add(TABLES, self.sim.simulate_day(self.state, day), partitions.MonthLookup(self.state))
            for name, parts in buf.rows.items():
                rows.setdefault(name, []).extend(parts)
            for name, parts in buf.patches.items():
                patches.setdefault(name, []).extend(parts)
            if hook is not None:
                hook(self, day)
            day += dt.timedelta(days=1)
        self.end = day
        self.rows = {k: pa.concat_tables(v) for k, v in rows.items()}
        self.patches = {k: pa.concat_tables(v) for k, v in patches.items()}

    def final(self, name: str) -> dict[int, dict]:
        """Rows by primary key with all patches applied in order."""
        pk = TABLES[name].primary_key
        out = {r[pk]: r for r in self.rows[name].to_pylist()}
        if name in self.patches:
            for p in self.patches[name].to_pylist():
                out[p[pk]].update(p)
        return out


def _on_order_mismatches(run: Run, day: dt.date) -> None:
    """S1: stock on order of every pair equals its open purchase order quantity."""
    g = run.state.group(inventory.GROUP)
    lines = run.state.group(purchasing.POL)
    expected = np.zeros(g["key"].size, np.int64)
    if lines and lines["key"].size:
        idx = inventory.lookup(_Ctx(run.state), lines["key"])
        open_qty = lines["ordered"] - lines["received"] - lines["cancelled"]
        assert (idx >= 0).all()
        np.add.at(expected, idx, open_qty)
    bad = np.nonzero(expected != g["on_order"])[0]
    if bad.size:
        run.notes.append((day, bad.size))


class _Ctx:
    def __init__(self, state) -> None:
        self.state = state


def _local_date(ts: pa.ChunkedArray) -> list[dt.date]:
    local = utc_to_local(ts.cast(pa.timestamp("us")).cast(pa.int64()).to_numpy())
    return [D(1970, 1, 1) + dt.timedelta(days=int(x)) for x in local // US_PER_DAY]


@pytest.fixture(scope="module")
def winter() -> Run:
    """From just before New Year to mid-June: year-end announcements on the first day, the
    closure of BE001 (2026-04-02) and Ascension Day."""
    return Run(D(2025, 12, 22), 180, hook=_on_order_mismatches)


LATE_LAUNCHES = (D(2025, 8, 6), D(2025, 8, 8), D(2025, 8, 10))


def _launch_after_the_fill(world) -> None:
    """DE005 gets its assortment on 2025-07-29 (two weeks before it opens); let three products
    launch so that the weekly run of Monday 2025-07-28 adds them to the other stores."""
    cat = world.catalog
    late = np.nonzero(
        (cat.launch > D(2026, 6, 1).toordinal()) & (cat.discontinued > D(2028, 1, 1).toordinal())
    )
    for p, day in zip(late[0][: len(LATE_LAUNCHES)], LATE_LAUNCHES):
        cat.launch[p] = day.toordinal()


@pytest.fixture(scope="module")
def summer() -> Run:
    """From June into autumn 2025: DE005 opens on 2025-08-12."""
    return Run(D(2025, 6, 1), 125, prepare=_launch_after_the_fill)


# -- purchasing --------------------------------------------------------------------------------------


def test_on_order_equals_open_purchase_order_quantity(winter):
    assert not winter.notes


def test_purchase_order_closed_when_a_remainder_was_cancelled(winter):
    lines = winter.final("erp.purchase_order_line")
    headers = winter.final("erp.purchase_order")
    by_po = collections.defaultdict(list)
    for r in lines.values():
        by_po[r["purchase_order_id"]].append(r)
    checked = 0
    for po, ls in by_po.items():
        done = all(r["status"] in ("RECEIVED", "CANCELLED") for r in ls)
        if not done:
            continue
        cancelled = any(r["quantity_cancelled"] > 0 for r in ls)
        assert headers[po]["status"] == ("CLOSED" if cancelled else "RECEIVED"), po
        checked += cancelled
    assert checked > 0


def test_purchase_orders_respect_the_minimum_order_quantity(winter):
    moq = dict(
        zip(
            winter.rows["erp.product_supplier"]["product_id"].to_pylist(),
            winter.rows["erp.product_supplier"]["min_order_quantity"].to_pylist(),
        )
    )
    pol = winter.rows["erp.purchase_order_line"]
    assert pol.num_rows
    for p, q in zip(pol["product_id"].to_pylist(), pol["quantity_purchase_units"].to_pylist()):
        assert q >= moq[p]


def test_supplier_payments_on_banking_days(winter):
    pay = winter.rows["erp.supplier_payment"]
    country = {1000 + i + 1: c for i, c in enumerate(("NL", "BE", "DE", "AT", "CH", "CZ", "PL", "SE"))}
    assert pay.num_rows
    for day, comp in zip(pay["payment_date"].to_pylist(), pay["company_id"].to_pylist()):
        assert is_target_day(day) and is_working_day(country[comp], day), (day, comp)
    # Christmas Day 2025 and Ascension Day 2026 are Thursdays
    assert purchasing.banking_day("NL", D(2025, 12, 25).toordinal()) == D(2025, 12, 29).toordinal()
    assert purchasing.banking_day("DE", D(2026, 5, 14).toordinal()) == D(2026, 5, 15).toordinal()


# -- promotions -------------------------------------------------------------------------------------


def test_promotion_products_come_from_the_whole_catalog(winter):
    world = winter.world
    cat = world.catalog
    half = cat.size // 2
    picked, weight = 0, 0.0
    total, total_w = 0, 0.0
    for company in range(1, 9):
        for month in range(1, 13):
            for p in promotions.month_promotions(world, company, 2026, month):
                assert np.unique(p.products).size == p.products.size
                picked += int((p.products >= half).sum())
                total += p.products.size
            first = D(2026, month, 1).toordinal()
            w = cat.popularity * ((cat.launch <= first) & (cat.phase_out > first + 45))
            weight += w[half:].sum()
            total_w += w.sum()
    # the upper half of the catalog gets its weighted share (it got almost nothing before)
    assert picked / total > 0.6 * weight / total_w


def test_promotions_are_created_when_they_are_entered(winter):
    pr = winter.rows["erp.promotion"]
    created = _local_date(pr["created_on"])
    for start, c in zip(pr["start_date"].to_pylist(), created):
        entered = (start.replace(day=1) - dt.timedelta(days=1)).replace(day=10)
        if entered >= winter.start:
            assert c == entered, (start, c)
        else:
            assert c <= winter.start


# -- customers --------------------------------------------------------------------------------------


def test_initial_customers_do_not_turn_dormant_at_once(summer):
    rows = summer.rows["erp.customer"]
    initial = rows.filter(pa.array(_date_of(rows["registered_on"]) < summer.start))
    status = collections.Counter(initial["customer_status"].to_pylist())
    assert 0.02 < status["DORMANT"] / initial.num_rows < 0.4, status
    patches = summer.patches["erp.customer"]
    day2 = np.array(_local_date(patches["modified_on"])) == summer.start + dt.timedelta(days=1)
    dormant = np.array(patches["customer_status"].to_pylist()) == "DORMANT"
    assert (day2 & dormant).sum() < 0.002 * initial.num_rows


def _date_of(col) -> np.ndarray:
    return np.array(col.to_pylist())


def test_customer_attributes_follow_the_customer_type(winter):
    cust = winter.final("erp.customer")
    created = collections.Counter()
    for r in cust.values():
        if r["customer_type"] == "PRIVATE":
            assert r["credit_limit"] is None and r["payment_terms"] == "PREPAID", r
            created["private"] += r["registered_on"] >= winter.start
        else:
            assert r["loyalty_card_number"] is None, r
            created["business"] += r["registered_on"] >= winter.start
    assert created["private"] and created["business"]


# -- new and closing stores ---------------------------------------------------------------------------


def test_new_store_has_identified_customers(summer):
    pt = summer.rows["erp.pos_transaction"]
    wid = {c: int(w) for c, w in zip(summer.world.network.code, summer.world.network.warehouse_id)}
    opened = D(2025, 8, 12)
    days = np.array(pt["business_date"].to_pylist())
    store = np.array(pt["store_id"].to_pylist())
    sel = (store == wid["DE005"]) & (days >= opened) & (days < opened + dt.timedelta(days=42))
    customers = np.array(pt["customer_id"].to_pylist(), dtype=object)[sel]
    assert sel.sum() > 100
    identified = [c for c in customers if c is not None]
    assert len(identified) / sel.sum() > 0.5
    assert collections.Counter(identified).most_common(1)[0][1] < 0.05 * len(identified)


def test_new_store_carries_the_full_assortment(summer):
    net, cat = summer.world.network, summer.world.catalog
    g = summer.state.group(inventory.GROUP)
    d = summer.end.toordinal()
    slots = inventory.slot_of(g["key"])
    prods = inventory.product_of(g["key"])
    live = cat.discontinued[prods] > d + 30

    def assortment(code: str) -> set[int]:
        return set(prods[(slots == net.code.index(code)) & live].tolist())

    new, old = assortment("DE005"), assortment("DE002")
    assert new and new == old


def test_closing_store_not_replenished_during_clearance(winter):
    net = winter.world.network
    wid = int(net.warehouse_id[net.code.index("BE001")])
    clearance = D(2026, 4, 2) - dt.timedelta(days=28)
    to = winter.rows["erp.transfer_order"]
    dates = [d for w, d in zip(to["to_warehouse_id"].to_pylist(), to["order_date"].to_pylist()) if w == wid]
    assert dates and max(dates) < clearance - dt.timedelta(days=1)
    # what is left at the closing is a fraction of the stock before the clearance
    sm = winter.rows["erp.stock_movement"]
    wh = np.array(sm["warehouse_id"].to_pylist())
    mt = np.array(sm["movement_type"].to_pylist())
    md = np.array(sm["movement_date"].to_pylist())
    q = np.array([float(x) for x in sm["quantity"].to_pylist()])
    before = q[(wh == wid) & (md < clearance)].sum()
    written_off = -q[(wh == wid) & (mt == "WRITE_OFF")].sum()
    assert 0 < written_off < 0.6 * before


def test_closing_date_announced_before_the_first_day():
    run = Run(D(2026, 2, 15), 2)
    wh = run.final("erp.warehouse")
    net = run.world.network
    be001 = wh[int(net.warehouse_id[net.code.index("BE001")])]
    assert be001["closed_on"] == D(2026, 4, 2)
    assert all(r["closed_on"] is None for r in wh.values() if r["warehouse_code"] != "BE001")


# -- prices, costs and exchange rates -------------------------------------------------------------------


def test_validity_never_ends_before_it_starts(winter):
    for name in ("erp.list_price", "erp.purchase_price"):
        rows = winter.final(name)
        closed = [r for r in rows.values() if r["valid_to"] is not None]
        assert closed
        assert all(r["valid_to"] >= r["valid_from"] for r in closed), name


def test_year_end_announcements_before_the_first_day(winter):
    lp = winter.rows["erp.list_price"]
    jan1 = D(2026, 1, 1)
    from_jan1 = [c for c, v in zip(lp["company_id"].to_pylist(), lp["valid_from"].to_pylist()) if v == jan1]
    assert {1000, 1005, 1006, 1007, 1008} <= set(from_jan1)
    er = winter.rows["erp.exchange_rate"]
    pricing = {
        (t, d)
        for t, d, k in zip(
            er["to_currency_code"].to_pylist(), er["rate_date"].to_pylist(), er["rate_type"].to_pylist()
        )
        if k == "PRICING"
    }
    assert {(c, jan1) for c in fx.QUOTES} <= pricing


def test_standard_cost_for_every_product_of_the_next_year(winter):
    sc = winter.rows["erp.standard_cost"]
    have = collections.defaultdict(set)
    for c, p, y in zip(
        sc["company_id"].to_pylist(), sc["product_id"].to_pylist(), sc["fiscal_year"].to_pylist()
    ):
        have[y].add((c, p))
    cat = winter.world.catalog
    gone = set(cat.product_id[cat.discontinued <= D(2026, 1, 1).toordinal()].tolist())
    created = _local_date(winter.rows["erp.product"]["created_on"])
    late = {
        p
        for p, c in zip(winter.rows["erp.product"]["product_id"].to_pylist(), created)
        if D(2025, 12, 22) < c <= D(2025, 12, 31)
    }
    assert late
    missing = {(c, p) for c, p in have[2025] if p not in gone} - have[2026]
    assert not missing
    assert {(c, p) for c in range(1001, 1009) for p in late} <= have[2026]


def test_daily_rates_have_no_new_year_step(winter):
    er = winter.rows["erp.exchange_rate"]
    for cur in fx.QUOTES:
        sel = [
            (d, float(r))
            for d, r, t, k in zip(
                er["rate_date"].to_pylist(),
                er["rate"].to_pylist(),
                er["to_currency_code"].to_pylist(),
                er["rate_type"].to_pylist(),
            )
            if t == cur and k == "DAILY"
        ]
        rates = np.log([r for _, r in sorted(sel)])
        assert np.abs(np.diff(rates)).max() < 0.03, cur
    for year in range(2020, 2030):
        for cur in fx.QUOTES:
            a = fx.anchor_rate(42, cur, D(year, 12, 31))
            b = fx.anchor_rate(42, cur, D(year + 1, 1, 1))
            assert abs(np.log(b / a)) < 0.001


def test_price_ladder_has_no_big_jumps():
    for cur, lo in (("EUR", 100), ("CHF", 100), ("PLN", 100), ("SEK", 1000), ("CZK", 1000)):
        p = np.arange(lo, 200_000)
        s = shelf_price(p, cur)
        assert (np.diff(s) >= 0).all(), cur
        assert (np.abs(s - p) <= 0.085 * p).all(), cur
        up = shelf_price(np.round(p * 1.05).astype(np.int64), cur)
        assert (up <= 1.25 * s).all(), cur
    assert shelf_price(np.array([99, 102, 1234, 1251]), "EUR").tolist() == [99, 99, 1199, 1299]
    assert shelf_price(np.array([12340, 12000, 2340]), "SEK").tolist() == [11900, 11900, 2300]
