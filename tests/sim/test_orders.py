"""Invariants of the webshop order flow: order rate, status, backorders, pickups and returns."""

from __future__ import annotations

import collections
import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest

from brick_and_batch.core.calendar import opening_hours
from brick_and_batch.core.ids import ID_BLOCK
from brick_and_batch.sim import orders
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import DayOutput
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.sim.state import State
from brick_and_batch.world.geo import COUNTRY_CODES
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG


def test_webshop_weekday_profile_is_its_own():
    """The webshop rate uses its own weekday profile only: Saturday is the weakest day, Monday the
    strongest (the store weekday profile peaks on Saturday)."""
    monday = dt.date(2026, 3, 2)
    for week in range(52):
        days = [monday + dt.timedelta(days=7 * week + i) for i in range(7)]
        rates = [orders.order_rate(day) for day in days]
        assert min(rates) == rates[5], days[0]
        assert max(rates) == rates[0], days[0]


def test_webshop_orders_by_weekday(mini_lakehouse):
    so = mini_lakehouse.table("erp.sales_order").to_pylist()
    per_day = collections.Counter(r["order_date"].weekday() for r in so if r["order_type"] == "STANDARD")
    assert per_day[5] < per_day[4] < per_day[0]


def test_order_status_follows_lines(mini_lakehouse):
    """An order with a shipment is never CANCELLED (also when a backordered remainder expires after
    the shipped lines are done); an order is CANCELLED when nothing of it was shipped."""
    so = mini_lakehouse.table("erp.sales_order").to_pylist()
    shipped = collections.Counter()
    for r in mini_lakehouse.table("erp.sales_order_line").to_pylist():
        shipped[r["sales_order_id"]] += r["quantity_shipped"]
    with_shipment = {r["sales_order_id"] for r in mini_lakehouse.table("erp.shipment").to_pylist()}
    std = [r for r in so if r["order_type"] == "STANDARD"]
    for r in std:
        if r["sales_order_id"] in with_shipment:
            assert r["status"] != "CANCELLED", r["order_number"]
        if r["status"] == "CANCELLED":
            assert shipped[r["sales_order_id"]] == 0, r["order_number"]
    # partly delivered orders whose remainder expired exist and end delivered or invoiced
    lines = mini_lakehouse.table("erp.sales_order_line").to_pylist()
    mixed = {r["sales_order_id"] for r in lines if r["status"] == "CANCELLED"} & {
        r["sales_order_id"] for r in lines if r["quantity_shipped"] > 0
    }
    status = {r["sales_order_id"]: r["status"] for r in std}
    assert mixed
    assert {status[k] for k in mixed} <= {"DELIVERED", "INVOICED", "SHIPPED", "PARTIALLY_DELIVERED"}


def _column(columns: dict, name: str, n: int) -> list:
    v = columns[name]
    return (
        list(v.tolist())
        if isinstance(v, np.ndarray) and v.ndim
        else [v.item() if hasattr(v, "item") else v] * n
    )


@pytest.fixture(scope="module")
def daily_run():
    """45 days of the MINI world, simulated day by day; yields (day, state, output) per day."""
    sim = BrickAndBatchSimulation(MINI_CFG, MINI)
    state = sim.initial_state()
    day = MINI_CFG.history_start_date
    days = []
    for _ in range(45):
        out = sim.simulate_day(state, day)
        hdr, lines, ships = (state.group(g) for g in (orders.HDRS, orders.LINES, orders.SHIPS))
        snapshot = {
            "hdr": {k: v.copy() for k, v in hdr.items()},
            "lines": {k: v.copy() for k, v in lines.items()},
            "ships": {k: v.copy() for k, v in ships.items()},
        }
        days.append((day, snapshot, out))
        day += dt.timedelta(days=1)
    return days


def test_order_state_positions_stay_valid(daily_run):
    """Lines and shipments point at their order's header position, also after the daily clean-up."""
    for day, s, _out in daily_run:
        hdr, lines, ships = s["hdr"], s["lines"], s["ships"]
        assert (hdr["id"][lines["hpos"]] == lines["order"]).all(), day
        assert (hdr["id"][ships["hpos"]] == ships["order"]).all(), day
        open_ = collections.Counter()
        for h, q in zip(lines["hpos"].tolist(), lines["open"].tolist()):
            open_[h] += q
        assert all(q == open_.get(h, 0) for h, q in enumerate(hdr["open"].tolist())), day


def test_order_updates_in_time_order(daily_run):
    """Every update of an order or order line is stamped later than the one before it."""
    for table, pk in (("erp.sales_order", "sales_order_id"), ("erp.sales_order_line", "sales_order_line_id")):
        last: dict[int, int] = {}
        for day, _s, out in daily_run:
            for kind in (out.rows, out.patches):
                for cols in kind.get(table, []):
                    keys = list(np.asarray(cols[pk]).tolist())
                    stamps = _column(cols, "modified_on", len(keys))
                    for k, t in zip(keys, stamps):
                        assert t > last.get(k, -1), (table, day, k)
                        last[k] = t


def test_shipment_numbers_follow_time(mini_lakehouse):
    """Within a company and day, shipment ids and numbers are taken in the order of shipping."""
    per = collections.defaultdict(list)
    for r in mini_lakehouse.table("erp.shipment").to_pylist():
        per[(r["shipment_number"][:9], r["shipped_on"])].append(r)
    for rows in per.values():
        by_time = sorted(rows, key=lambda r: (r["created_on"], r["shipment_id"]))
        assert [r["shipment_number"] for r in by_time] == sorted(r["shipment_number"] for r in rows)
        assert [r["shipment_id"] for r in by_time] == sorted(r["shipment_id"] for r in rows)


def test_backorder_status(daily_run):
    """Lines that get no stock on their pick day are set to BACKORDER."""
    statuses = collections.Counter()
    for _day, _s, out in daily_run:
        for cols in out.patches.get("erp.sales_order_line", []):
            statuses.update(cols["status"] if isinstance(cols["status"], list) else [cols["status"]])
    assert statuses["BACKORDER"] > 0
    assert statuses["SHIPPED"] > statuses["BACKORDER"]


def test_pickups_on_store_opening_days(mini_lakehouse, daily_run):
    """Pickup orders are ready in the store and collected only on days the store is open."""
    country = {
        r["warehouse_id"]: r["country_code"] for r in mini_lakehouse.table("erp.warehouse").to_pylist()
    }
    store = {
        r["sales_order_id"]: r["pickup_store_id"]
        for r in mini_lakehouse.table("erp.sales_order").to_pylist()
        if r["delivery_method"] == "STORE_PICKUP"
    }
    collected = [
        r
        for r in mini_lakehouse.table("erp.shipment").to_pylist()
        if r["sales_order_id"] in store and r["delivered_on"] is not None
    ]
    assert collected
    for r in collected:
        assert opening_hours(country[store[r["sales_order_id"]]], r["delivered_on"]), r["shipment_number"]
    # the day a pickup becomes ready (seen in the daily patches) is an opening day as well; pickup
    # stores lie in the country of the shipping company
    ready = 0
    for day, _s, out in daily_run:
        for cols in out.patches.get("erp.shipment", []):
            ids = np.asarray(cols["shipment_id"]).tolist()
            status = cols["status"] if isinstance(cols["status"], list) else [cols["status"]] * len(ids)
            for sid, st in zip(ids, status):
                if st == "READY_FOR_PICKUP":
                    ready += 1
                    assert opening_hours(COUNTRY_CODES[sid // ID_BLOCK - 1], day), (day, sid)
    assert ready


def test_returns_stay_within_the_referenced_invoice():
    """A line shipped in two parts keeps only its latest invoice; the returned quantity, and so the
    credit note that refers to that invoice, never exceeds the quantity on it."""
    ctx = Context(SimpleNamespace(seed=7), State(), dt.date(2026, 3, 2), DayOutput())
    orders._init(ctx)
    n = 400
    ids = np.arange(1, n + 1, dtype=np.int64)
    zeros = np.zeros(n, np.int64)
    ctx.state.append_rows(
        orders.HDRS,
        {
            "id": ids,
            "company": np.ones(n, np.int64),
            "customer": ids + 1000,
            "kind": np.full(n, orders.PRIVATE, np.int32),
            "invoice": np.zeros(n, bool),
            "pickup": zeros,
            "day": np.full(n, ctx.ordinal - 5, np.int32),
            "cancel_day": np.zeros(n, np.int32),
            "return_planned": np.zeros(n, bool),
            "open": zeros,
            "shipped": np.full(n, 10_000),
            "last_deliver": np.full(n, ctx.ordinal, np.int32),
            "modified": zeros,
        },
    )
    ctx.state.append_rows(
        orders.LINES,
        {
            "id": ids + 5000,
            "order": ids,
            "key": ids,
            "qty": np.full(n, 10_000),
            "open": zeros,
            "shipped": np.full(n, 10_000),  # shipped as 6 + 4 units on two invoices
            "cancelled": zeros,
            "price": np.full(n, 1000),
            "pct": zeros,
            "vat_rate": zeros,
            "promo": zeros,
            "pick_day": np.zeros(n, np.int32),
            "deadline": np.zeros(n, np.int32),
            "line_no": np.ones(n, np.int32),
            "invoice": ids + 9000,
            "inv_qty": np.full(n, 4_000),
            "hpos": ids - 1,
        },
    )
    orders._plan_returns(ctx, ids - 1)
    rets = ctx.state.group(orders.RETURNS)
    assert rets["order"].size > 5
    assert (rets["orig_invoice"] == rets["order"] + 9000).all()
    assert (rets["qty"] <= 4_000).all()
    assert (rets["qty"] == 2_000).any() and (rets["qty"] == 4_000).any()


def test_credit_notes_within_their_invoice(mini_lakehouse):
    inv = {r["sales_invoice_id"]: r for r in mini_lakehouse.table("erp.sales_invoice").to_pylist()}
    invoiced = collections.Counter()
    credit_lines = []
    for r in mini_lakehouse.table("erp.sales_invoice_line").to_pylist():
        if inv[r["sales_invoice_id"]]["invoice_type"] == "CREDIT_NOTE":
            credit_lines.append(r)
        else:
            invoiced[(r["sales_invoice_id"], r["product_id"])] += r["quantity"]
    assert credit_lines
    for r in credit_lines:
        orig = inv[r["sales_invoice_id"]]["original_invoice_id"]
        assert -r["quantity"] <= invoiced[(orig, r["product_id"])], inv[r["sales_invoice_id"]][
            "invoice_number"
        ]
    for r in inv.values():
        if r["invoice_type"] == "CREDIT_NOTE":
            assert -r["total_amount"] <= inv[r["original_invoice_id"]]["total_amount"], r["invoice_number"]
