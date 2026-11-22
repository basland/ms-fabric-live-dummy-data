import collections
import datetime as dt
import itertools

import numpy as np
import pyarrow.compute as pc

from brick_and_batch.core.calendar import opening_hours
from brick_and_batch.core.clock import US_PER_DAY, utc_to_local
from tests.sim_fixtures import MINI_CFG, MINI_UNTIL


def _us(col):
    return col.cast("int64").to_numpy()


def test_pos_only_within_opening_hours(mini_lakehouse):
    pt = mini_lakehouse.table("erp.pos_transaction")
    wh = mini_lakehouse.table("erp.warehouse")
    country = dict(zip(wh["warehouse_id"].to_pylist(), wh["country_code"].to_pylist()))
    local = utc_to_local(pt["transaction_at"].cast("timestamp[us]").cast("int64").to_numpy())
    secs = (local % US_PER_DAY) // 1_000_000
    days = pt["business_date"].to_pylist()
    for s, d, sec, lday in zip(pt["store_id"].to_pylist(), days, secs, local // US_PER_DAY):
        hours = opening_hours(country[s], d)
        assert hours is not None, (country[s], d)
        assert hours[0] <= sec < hours[1]
        assert dt.date(1970, 1, 1) + dt.timedelta(days=int(lday)) == d


def test_no_sales_on_german_sundays_and_closing_holidays(mini_lakehouse):
    pt = mini_lakehouse.table("erp.pos_transaction")
    wh = mini_lakehouse.table("erp.warehouse")
    country = dict(zip(wh["warehouse_id"].to_pylist(), wh["country_code"].to_pylist()))
    seen = collections.Counter(
        (country[s], d) for s, d in zip(pt["store_id"].to_pylist(), pt["business_date"].to_pylist())
    )
    assert not [k for k in seen if k[0] == "DE" and k[1].weekday() == 6]
    assert not [k for k in seen if k[1] in (dt.date(2025, 12, 25), dt.date(2026, 1, 1))]
    assert any(k[0] == "NL" and k[1].weekday() == 6 for k in seen)  # NL stores open on Sundays


def test_volumes_and_anonymous_share(mini_lakehouse):
    pt = mini_lakehouse.table("erp.pos_transaction")
    days = (MINI_UNTIL - MINI_CFG.history_start_date).days + 1
    store_days = len(set(zip(pt["store_id"].to_pylist(), pt["business_date"].to_pylist())))
    per_store_day = pt.num_rows / store_days
    assert 0.5 * 43 * MINI_CFG.scale_factor < per_store_day < 2.0 * 43 * MINI_CFG.scale_factor
    assert store_days <= days * 20
    anon = pt["customer_id"].null_count / pt.num_rows
    assert 0.35 < anon < 0.45


def test_amounts_consistent(mini_lakehouse):
    pt = mini_lakehouse.table("erp.pos_transaction")
    ln = mini_lakehouse.table("erp.pos_transaction_line")
    pay = mini_lakehouse.table("erp.pos_payment")
    sums = ln.group_by("pos_transaction_id").aggregate(
        [("line_amount", "sum"), ("vat_amount", "sum"), ("line_number", "count")]
    )
    by_id = {r["pos_transaction_id"]: r for r in sums.to_pylist()}
    for r in pt.to_pylist()[:3000]:
        s = by_id[r["pos_transaction_id"]]
        assert s["line_amount_sum"] == r["total_amount"]
        assert s["vat_amount_sum"] == r["vat_amount"]
        assert s["line_number_count"] == r["line_count"]
    paid = dict(zip(pay["pos_transaction_id"].to_pylist(), pay["amount"].to_pylist()))
    assert all(
        paid[i] == t for i, t in zip(pt["pos_transaction_id"].to_pylist(), pt["total_amount"].to_pylist())
    )
    q = ln["quantity"].to_pylist()
    p = ln["unit_price"].to_pylist()
    a = ln["line_amount"].to_pylist()
    dsc = ln["discount_amount"].to_pylist()
    for qi, pi, ai, di in list(zip(q, p, a, dsc))[:5000]:
        assert abs(qi * pi - di - ai) <= 0.005
    assert sum(1 for x in ln["promotion_id"].to_pylist() if x is not None) > 0


def test_foreign_keys(mini_lakehouse):
    def ids(table, col):
        return set(mini_lakehouse.table(table)[col].to_pylist())

    products = ids("erp.product", "product_id")
    customers = ids("erp.customer", "customer_id")
    stores = ids("erp.warehouse", "warehouse_id")
    assert ids("erp.pos_transaction_line", "product_id") <= products
    assert (ids("erp.pos_transaction", "customer_id") - {None}) <= customers
    assert ids("erp.pos_transaction", "store_id") <= stores
    assert ids("erp.pos_transaction_line", "pos_transaction_id") <= ids(
        "erp.pos_transaction", "pos_transaction_id"
    )
    assert ids("erp.list_price", "product_id") <= products
    cats = ids("erp.product_category", "product_category_id")
    assert ids("erp.product", "product_category_id") <= cats


def test_list_price_validity_continuous(mini_lakehouse):
    lp = mini_lakehouse.table("erp.list_price").to_pylist()
    by = collections.defaultdict(list)
    for r in lp:
        by[(r["product_id"], r["company_id"])].append(r)
    jan_update = False
    for rows in by.values():
        rows.sort(key=lambda r: r["valid_from"])
        for a, b in itertools.pairwise(rows):
            assert a["valid_to"] is not None and a["valid_to"] + dt.timedelta(days=1) == b["valid_from"]
            jan_update = True
        assert rows[-1]["valid_to"] is None
    assert jan_update


def test_customer_moves_are_overwriting_patches(mini_lakehouse):
    c = mini_lakehouse.table("erp.customer")
    changed = pc.sum(pc.greater(c["modified_on"], c["created_on"])).as_py()
    assert changed > 0
    assert len(set(c["customer_id"].to_pylist())) == c.num_rows
    assert np.all(_us(c["modified_on"]) >= _us(c["created_on"]))
