"""Cross-domain reconciliation: sales, inventory, purchasing, receivables, payables and the ledger
must tell the same story.

Runs on the MINI lakehouse (four months over a year end, dirty data off). Amounts are compared in
integer cents, quantities in milli-units. Set ``RECONCILE_LAKEHOUSE`` to a lakehouse
folder to run the same checks on any generated lakehouse (for example a full-world run).
"""

from __future__ import annotations

import collections
import datetime as dt
import os
from decimal import Decimal
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.core.ids import HEADROOM_START, ID_BLOCK
from brick_and_batch.schema import TABLES
from tests.sim_fixtures import Lakehouse

CENT = Decimal(100)
MILLI = Decimal(1000)


def _ints(col: pa.ChunkedArray, factor: Decimal) -> np.ndarray:
    return np.array([0 if v is None else int(v * factor) for v in col.to_pylist()], dtype=np.int64)


def cents(t: pa.Table, name: str) -> np.ndarray:
    return _ints(t.column(name), CENT)


def milli(t: pa.Table, name: str) -> np.ndarray:
    return _ints(t.column(name), MILLI)


def ids(t: pa.Table, name: str) -> np.ndarray:
    return np.asarray(t.column(name).fill_null(0).to_numpy(), dtype=np.int64)


def group_sum(keys: list[np.ndarray] | np.ndarray, values: np.ndarray) -> dict:
    if isinstance(keys, np.ndarray):
        keys = [keys]
    out: dict = collections.Counter()
    for k, v in zip(zip(*[a.tolist() for a in keys]), values.tolist()):
        out[k if len(k) > 1 else k[0]] += v
    return out


def month(dates: pa.ChunkedArray) -> np.ndarray:
    d = dates.to_pylist()
    return np.array([x.year * 100 + x.month if x else 0 for x in d], dtype=np.int64)


def _without_duplicates(name: str, t: pa.Table) -> pa.Table:
    """Drop the duplicate rows the dirty-data step adds (ids in the headroom range of a company
    block), as a consumer would after deduplication."""
    pk = TABLES[name].primary_key
    seq = np.asarray(t.column(pk).to_numpy(), dtype=np.int64) % ID_BLOCK
    return t.filter(pa.array(seq < HEADROOM_START))


class Books:
    """The tables a reconciliation needs, read once."""

    NEEDED: ClassVar[list[str]] = [
        "erp.pos_transaction",
        "erp.pos_transaction_line",
        "erp.pos_payment",
        "erp.sales_order",
        "erp.sales_order_line",
        "erp.shipment",
        "erp.shipment_line",
        "erp.sales_invoice",
        "erp.sales_invoice_line",
        "erp.customer_payment",
        "erp.stock_movement",
        "erp.purchase_order_line",
        "erp.goods_receipt_line",
        "erp.supplier_invoice",
        "erp.supplier_payment",
        "erp.journal_entry",
        "erp.journal_entry_line",
        "erp.gl_account",
        "erp.warehouse",
        "erp.cost_center",
        "erp.customer",
    ]

    def __init__(self, lakehouse) -> None:
        self.t = {n: _without_duplicates(n, lakehouse.table(n)) for n in self.NEEDED}
        je = self.t["erp.journal_entry"]
        jl = self.t["erp.journal_entry_line"]
        acc = self.t["erp.gl_account"]
        acc_no = dict(zip(ids(acc, "gl_account_id").tolist(), acc.column("account_number").to_pylist()))
        je_idx = {k: i for i, k in enumerate(ids(je, "journal_entry_id").tolist())}
        rows = np.array([je_idx[k] for k in ids(jl, "journal_entry_id").tolist()], dtype=np.int64)
        self.gl = {
            "company": ids(je, "company_id")[rows],
            "month": month(je.column("posting_date"))[rows],
            "account": np.array([acc_no[a] for a in ids(jl, "gl_account_id").tolist()]),
            "cost_center": ids(jl, "cost_center_id"),
            "amount": cents(jl, "debit_amount") - cents(jl, "credit_amount"),
            "source": np.array(je.column("source_type").to_pylist(), dtype=object)[rows],
            "journal": np.array(je.column("journal_type").to_pylist(), dtype=object)[rows],
            "tx_amount": cents(jl, "transaction_amount"),
            "tx_currency": np.array(jl.column("transaction_currency_code").to_pylist(), dtype=object),
            "currency": np.array(je.column("currency_code").to_pylist(), dtype=object)[rows],
            "rate": _ints(jl.column("exchange_rate"), Decimal(10**6)),
            "source_id": ids(je, "source_id")[rows],
        }
        wh = self.t["erp.warehouse"]
        self.wh_company = dict(zip(ids(wh, "warehouse_id").tolist(), ids(wh, "company_id").tolist()))

    def gl_by(self, account: str, *keys: str) -> dict:
        m = self.gl["account"] == account
        return group_sum([self.gl[k][m] for k in keys], self.gl["amount"][m])


@pytest.fixture(scope="module")
def books(request):
    path = os.environ.get("RECONCILE_LAKEHOUSE")
    if path:
        return Books(Lakehouse(Path(path)))
    return Books(request.getfixturevalue("mini_lakehouse"))


# -- documents ------------------------------------------------------------------------------------


def test_pos_receipts_add_up(books):
    tx, ln, pay = (
        books.t["erp.pos_transaction"],
        books.t["erp.pos_transaction_line"],
        books.t["erp.pos_payment"],
    )
    total = dict(zip(ids(tx, "pos_transaction_id").tolist(), cents(tx, "total_amount").tolist()))
    vat = dict(zip(ids(tx, "pos_transaction_id").tolist(), cents(tx, "vat_amount").tolist()))
    lines = group_sum(ids(ln, "pos_transaction_id"), cents(ln, "line_amount"))
    lvat = group_sum(ids(ln, "pos_transaction_id"), cents(ln, "vat_amount"))
    paid = group_sum(ids(pay, "pos_transaction_id"), cents(pay, "amount"))
    assert all(lines[k] == v for k, v in total.items())
    assert all(lvat[k] == v for k, v in vat.items())
    assert all(paid[k] == v for k, v in total.items())


def test_orders_shipments_and_invoices_agree(books):
    sol, shl = books.t["erp.sales_order_line"], books.t["erp.shipment_line"]
    so = books.t["erp.sales_order"]
    shipped = group_sum(ids(shl, "sales_order_line_id"), milli(shl, "quantity"))
    q, qs, qc = milli(sol, "quantity"), milli(sol, "quantity_shipped"), milli(sol, "quantity_cancelled")
    line_ids = ids(sol, "sales_order_line_id").tolist()
    # return lines are negative and their "shipped" quantity is what came back, which has no
    # shipment: it matches the customer-return movements of the return order instead
    is_return_order = dict(
        zip(ids(so, "sales_order_id").tolist(), [t == "RETURN" for t in so.column("order_type").to_pylist()])
    )
    ret = np.array([is_return_order[o] for o in ids(sol, "sales_order_id").tolist()], dtype=bool)
    assert all(shipped.get(k, 0) == v for k, v, r in zip(line_ids, qs.tolist(), ret.tolist()) if not r)
    sign = np.where(ret, -1, 1)
    assert np.all(q * sign > 0)
    assert np.all((qs + qc) * sign <= q * sign)
    back = _movements(books, "CUSTOMER_RETURN")
    web_back = np.array(back.column("reference_type").to_pylist()) == "SALES_ORDER"
    received = group_sum(ids(back, "reference_id")[web_back], milli(back, "quantity")[web_back])
    stocked = ret & (np.array(sol.column("status").to_pylist()) != "DISPOSED")
    per_return = group_sum(ids(sol, "sales_order_id")[stocked], -qs[stocked])
    assert {k: v for k, v in per_return.items() if v} == dict(received)
    # every order's lines add up to its total (line amounts include VAT; returns are negative)
    per_order = group_sum(ids(sol, "sales_order_id"), cents(sol, "line_amount"))
    per_order_vat = group_sum(ids(sol, "sales_order_id"), cents(sol, "vat_amount"))
    for k, t, v in zip(
        ids(so, "sales_order_id").tolist(),
        cents(so, "total_amount").tolist(),
        cents(so, "vat_amount").tolist(),
    ):
        assert per_order.get(k, 0) == t and per_order_vat.get(k, 0) == v, k
    # invoices: lines add up to the net amount, net + VAT = total
    inv, il = books.t["erp.sales_invoice"], books.t["erp.sales_invoice_line"]
    net = group_sum(ids(il, "sales_invoice_id"), cents(il, "line_amount"))
    assert all(
        net[k] == v for k, v in zip(ids(inv, "sales_invoice_id").tolist(), cents(inv, "net_amount").tolist())
    )
    assert np.all(cents(inv, "net_amount") + cents(inv, "vat_amount") == cents(inv, "total_amount"))


def test_order_status_matches_shipments(books):
    so, sh = books.t["erp.sales_order"], books.t["erp.shipment"]
    with_shipment = set(ids(sh, "sales_order_id").tolist())
    status = dict(zip(ids(so, "sales_order_id").tolist(), so.column("status").to_pylist()))
    wrong = [k for k in with_shipment if status.get(k) == "CANCELLED"]
    assert not wrong, f"{len(wrong)} orders with shipments are CANCELLED"


def test_invoice_payments_add_up(books):
    inv, pay = books.t["erp.sales_invoice"], books.t["erp.customer_payment"]
    paid = group_sum(ids(pay, "sales_invoice_id"), cents(pay, "amount"))
    total, open_ = cents(inv, "total_amount"), cents(inv, "open_amount")
    keys = ids(inv, "sales_invoice_id").tolist()
    credit = np.array(inv.column("invoice_type").to_pylist()) == "CREDIT_NOTE"
    # a credit note first reduces what is open on its invoice and refunds only the rest
    applied = collections.Counter()
    for k, orig, t in zip(keys, ids(inv, "original_invoice_id").tolist(), total.tolist()):
        if orig:
            refunded = -paid.get(k, 0)
            assert 0 <= refunded <= -t
            applied[orig] += -t - refunded
    for k, t, o, cn in zip(keys, total.tolist(), open_.tolist(), credit.tolist()):
        if cn:
            assert o == 0, k
        else:
            assert paid.get(k, 0) + applied.get(k, 0) == t - o, k


# -- inventory ------------------------------------------------------------------------------------


def _movements(books, kind):
    sm = books.t["erp.stock_movement"]
    m = np.array(sm.column("movement_type").to_pylist()) == kind
    return sm.filter(pa.array(m))


def test_store_sales_match_stock_movements(books):
    """The SALE movements of a store are the day's receipt lines per product (returns included)."""
    tx, ln = books.t["erp.pos_transaction"], books.t["erp.pos_transaction_line"]
    tx_idx = {k: i for i, k in enumerate(ids(tx, "pos_transaction_id").tolist())}
    rows = np.array([tx_idx[k] for k in ids(ln, "pos_transaction_id").tolist()])
    is_sale = (np.array(tx.column("transaction_type").to_pylist()) == "SALE")[rows]
    store = ids(tx, "store_id")[rows]
    day = np.array([d.toordinal() for d in tx.column("business_date").to_pylist()])[rows]
    sold = group_sum(
        [store[is_sale], ids(ln, "product_id")[is_sale], day[is_sale]], milli(ln, "quantity")[is_sale]
    )
    sales = _movements(books, "SALE")
    mv_day = np.array([d.toordinal() for d in sales.column("movement_date").to_pylist()])
    moved = group_sum(
        [ids(sales, "warehouse_id"), ids(sales, "product_id"), mv_day], -milli(sales, "quantity")
    )
    diff = {
        k: (sold.get(k, 0), moved.get(k, 0))
        for k in set(sold) | set(moved)
        if sold.get(k, 0) != moved.get(k, 0)
    }
    assert not diff, f"{len(diff)} store-product-days differ, e.g. {list(diff.items())[:3]}"


def test_web_shipments_match_stock_movements(books):
    shl = books.t["erp.shipment_line"]
    moves = _movements(books, "SHIPMENT")
    assert -milli(moves, "quantity").sum() == milli(shl, "quantity").sum()


def test_goods_receipts_match_purchase_orders(books):
    pol, grl = books.t["erp.purchase_order_line"], books.t["erp.goods_receipt_line"]
    received = group_sum(ids(grl, "purchase_order_line_id"), milli(grl, "quantity"))
    for k, v in zip(ids(pol, "purchase_order_line_id").tolist(), milli(pol, "quantity_received").tolist()):
        assert received.get(k, 0) == v, k
    receipts = _movements(books, "RECEIPT")
    assert milli(receipts, "quantity").sum() == milli(grl, "quantity").sum()


# -- ledger ---------------------------------------------------------------------------------------


def test_store_revenue_matches_receipts(books):
    tx = books.t["erp.pos_transaction"]
    comp = np.array([books.wh_company[s] for s in ids(tx, "store_id").tolist()])
    net = cents(tx, "total_amount") - cents(tx, "vat_amount")
    sales = group_sum([comp, month(tx.column("business_date"))], net)
    gl = books.gl_by("8000", "company", "month")
    diff = {
        k: (sales.get(k, 0), -gl.get(k, 0)) for k in set(sales) | set(gl) if sales.get(k, 0) != -gl.get(k, 0)
    }
    assert not diff, f"store revenue differs from receipts: {sorted(diff.items())[:5]}"


def test_webshop_revenue_matches_invoices(books):
    inv = books.t["erp.sales_invoice"]
    web = np.array([s is not None for s in inv.column("sales_order_id").to_pylist()])
    t = inv.filter(pa.array(web))
    sales = group_sum([ids(t, "company_id"), month(t.column("invoice_date"))], cents(t, "net_amount"))
    gl = books.gl_by("8100", "company", "month")
    diff = {
        k: (sales.get(k, 0), -gl.get(k, 0)) for k in set(sales) | set(gl) if sales.get(k, 0) != -gl.get(k, 0)
    }
    assert not diff, f"webshop revenue differs from invoices: {sorted(diff.items())[:5]}"


def test_cost_of_sales_matches_stock_movements(books):
    sm = books.t["erp.stock_movement"]
    kind = np.array(sm.column("movement_type").to_pylist())
    m = np.isin(kind, ["SALE", "SHIPMENT", "CUSTOMER_RETURN"])
    t = sm.filter(pa.array(m))
    comp = np.array([books.wh_company[w] for w in ids(t, "warehouse_id").tolist()])
    value = np.array(
        [
            -int((q * c * CENT).to_integral_value()) if q is not None else 0
            for q, c in zip(t.column("quantity").to_pylist(), t.column("unit_cost").to_pylist())
        ]
    )
    cogs = group_sum(comp, value)
    gl = books.gl_by("7000", "company")
    for c in set(cogs) | set(gl):
        assert abs(cogs.get(c, 0) - gl.get(c, 0)) <= max(100, abs(cogs.get(c, 0)) // 10_000), c


def test_inventory_per_cost_center_never_negative(books):
    bal = books.gl_by("1200", "cost_center")
    negative = {k: v for k, v in bal.items() if v < 0}
    assert not negative, f"{len(negative)} cost centers with negative inventory"


def test_bank_matches_cash_flows(books):
    pay, sp = books.t["erp.customer_payment"], books.t["erp.supplier_payment"]
    tx, pp = books.t["erp.pos_transaction"], books.t["erp.pos_payment"]
    cash_in = group_sum(ids(pay, "company_id"), cents(pay, "amount"))
    tx_comp = dict(
        zip(
            ids(tx, "pos_transaction_id").tolist(),
            [books.wh_company[s] for s in ids(tx, "store_id").tolist()],
        )
    )
    method = np.array(pp.column("payment_method").to_pylist())
    settled = method != "ON_ACCOUNT"
    pos_comp = np.array([tx_comp[k] for k in ids(pp, "pos_transaction_id").tolist()])
    for c, v in group_sum(pos_comp[settled], cents(pp, "amount")[settled]).items():
        cash_in[c] += v
    for c, v in group_sum(ids(sp, "company_id"), cents(sp, "amount_company_currency")).items():
        cash_in[c] -= v
    # operating expenses (T8) and inbound freight paid to carriers (T4) have no payment document:
    # they are checked to be payments only and left out of the comparison
    g = books.gl
    bank = g["account"] == "1000"
    undocumented = bank & np.isin(g["journal"], ["T4", "T8"])
    assert np.all(g["amount"][undocumented] <= 0)
    gl = group_sum(g["company"][bank & ~undocumented], g["amount"][bank & ~undocumented])
    for c in set(cash_in) | set(gl):
        assert cash_in.get(c, 0) == gl.get(c, 0), (c, cash_in.get(c, 0), gl.get(c, 0))


def test_ledger_transaction_amounts(books):
    g = books.gl
    same = g["tx_currency"] == g["currency"]
    assert np.all(g["rate"][same] == 10**6), "lines in the company currency must have exchange rate 1"
    assert np.all(g["tx_amount"][same] == g["amount"][same])
    # supplier invoices: the payable line carries the invoice total in the invoice currency
    si = books.t["erp.supplier_invoice"]
    totals = dict(zip(ids(si, "supplier_invoice_id").tolist(), cents(si, "total_amount").tolist()))
    m = (g["account"] == "2000") & (g["source"] == "SUPPLIER_INVOICE")
    bad = [
        s for s, a in zip(g["source_id"][m].tolist(), g["tx_amount"][m].tolist()) if a != -totals.get(s, a)
    ]
    assert not bad, f"{len(bad)} payable lines differ from their invoice total"


def test_ledger_balances(books):
    g = books.gl
    per_company = group_sum(g["company"], g["amount"])
    assert all(v == 0 for v in per_company.values())
    assert min(books.t["erp.journal_entry"].column("posting_date").to_pylist()) > dt.date(2000, 1, 1)
