import collections
import re

from brick_and_batch.core.ids import COMPANY_CODES


def test_order_mix_and_status(mini_lakehouse):
    so = mini_lakehouse.table("erp.sales_order").to_pylist()
    std = [r for r in so if r["order_type"] == "STANDARD"]
    assert len(std) > 200
    methods = collections.Counter(r["payment_method"] for r in std)
    assert methods["ONLINE"] > 0 and methods["INVOICE"] > 0
    pickup = [r for r in std if r["delivery_method"] == "STORE_PICKUP"]
    assert pickup and all(r["pickup_store_id"] is not None and r["delivery_street"] is None for r in pickup)
    allowed = {"PAID", "ORDERED", "PARTIALLY_DELIVERED", "SHIPPED", "DELIVERED", "INVOICED", "CANCELLED"}
    assert all(r["status"] in allowed for r in std)
    cancelled = sum(r["status"] == "CANCELLED" for r in std) / len(std)
    assert cancelled < 0.1


def test_line_quantities(mini_lakehouse):
    lines = mini_lakehouse.table("erp.sales_order_line").to_pylist()
    shipped = collections.Counter()
    for r in mini_lakehouse.table("erp.shipment_line").to_pylist():
        shipped[r["sales_order_line_id"]] += r["quantity"]
    for r in lines:
        sign = 1 if r["original_sales_order_line_id"] is None else -1  # return lines are negative
        assert sign * (r["quantity_shipped"] + r["quantity_cancelled"]) <= sign * r["quantity"]
        if sign > 0:
            assert shipped.get(r["sales_order_line_id"], 0) == r["quantity_shipped"]
            if r["status"] == "SHIPPED":
                assert r["quantity_shipped"] + r["quantity_cancelled"] == r["quantity"]


def test_returns_and_credit_notes(mini_lakehouse):
    lines = {r["sales_order_line_id"]: r for r in mini_lakehouse.table("erp.sales_order_line").to_pylist()}
    orders = {r["sales_order_id"]: r for r in mini_lakehouse.table("erp.sales_order").to_pylist()}
    returned = collections.Counter()
    for r in lines.values():
        if r["original_sales_order_line_id"] is not None:
            # return orders are negative on header and lines, like credit notes
            assert r["quantity"] < 0 and r["line_amount"] < 0 and r["vat_amount"] <= 0
            assert orders[r["sales_order_id"]]["total_amount"] < 0
            returned[r["original_sales_order_line_id"]] -= r["quantity"]
    assert returned
    for orig, q in returned.items():
        assert q <= lines[orig]["quantity_shipped"]
    inv = {r["sales_invoice_id"]: r for r in mini_lakehouse.table("erp.sales_invoice").to_pylist()}
    cns = [r for r in inv.values() if r["invoice_type"] == "CREDIT_NOTE"]
    assert cns
    for r in cns:
        assert r["original_invoice_id"] in inv and inv[r["original_invoice_id"]]["invoice_type"] == "INVOICE"
        assert r["total_amount"] < 0
        assert r["customer_id"] == inv[r["original_invoice_id"]]["customer_id"]
    pos = mini_lakehouse.table("erp.pos_transaction").to_pylist()
    pos_by_id = {r["pos_transaction_id"]: r for r in pos}
    rets = [r for r in pos if r["transaction_type"] == "RETURN"]
    assert rets
    for r in rets:
        assert r["original_pos_transaction_id"] in pos_by_id and r["total_amount"] <= 0


def test_invoice_numbers_gapless(mini_lakehouse):
    nums = collections.defaultdict(list)
    for r in mini_lakehouse.table("erp.sales_invoice").to_pylist():
        m = re.match(r"^(INV|CN)-([A-Z]{2})-(\d{4})-(\d{7})$", r["invoice_number"])
        assert m, r["invoice_number"]
        nums[(m.group(1), m.group(2), m.group(3))].append(int(m.group(4)))
        assert m.group(2) == COMPANY_CODES[r["company_id"] - 1000]
    for v in nums.values():
        assert sorted(v) == list(range(1, len(v) + 1))


def test_invoice_numbers_follow_creation_time(mini_lakehouse):
    """Over all invoice sources of a day, numbers follow the creation time per series."""
    series = collections.defaultdict(list)
    for r in mini_lakehouse.table("erp.sales_invoice").to_pylist():
        prefix, country, year, seq = r["invoice_number"].split("-")
        series[(prefix, country, year)].append((r["created_on"], r["sales_invoice_id"], int(seq)))
    for rows in series.values():
        seqs = [s for _, _, s in sorted(rows)]
        assert seqs == sorted(seqs)


def test_receivable_payments_on_banking_days(mini_lakehouse):
    import datetime as dt

    from brick_and_batch.core.calendar import is_working_day

    for r in mini_lakehouse.table("erp.customer_payment").to_pylist():
        if r["payment_method"] in ("BANK_TRANSFER", "DIRECT_DEBIT"):
            country = COMPANY_CODES[r["company_id"] - 1000]
            assert is_working_day(country, r["payment_date"]), (r["payment_number"], r["payment_date"])
            assert isinstance(r["payment_date"], dt.date)


def _credited(invoices, paid):
    """Per invoice, the part of its credit notes that reduced the open amount (not refunded)."""
    credited = collections.Counter()
    for r in invoices:
        if r["invoice_type"] == "CREDIT_NOTE":
            credited[r["original_invoice_id"]] += paid.get(r["sales_invoice_id"], 0) - r["total_amount"]
            credited[r["sales_invoice_id"]] -= paid.get(r["sales_invoice_id"], 0) - r["total_amount"]
    return credited


def test_ar_open_items(mini_lakehouse):
    paid = collections.Counter()
    for r in mini_lakehouse.table("erp.customer_payment").to_pylist():
        paid[r["sales_invoice_id"]] += r["amount"]
    statuses = collections.Counter()
    invoices = mini_lakehouse.table("erp.sales_invoice").to_pylist()
    credited = _credited(invoices, paid)
    for r in invoices:
        k = r["sales_invoice_id"]
        assert r["total_amount"] - paid.get(k, 0) - credited.get(k, 0) == r["open_amount"], r[
            "invoice_number"
        ]
        assert r["net_amount"] + r["vat_amount"] == r["total_amount"]
        statuses[r["payment_status"]] += 1
        if r["payment_status"] == "PAID":
            assert r["open_amount"] == 0
    assert statuses["PAID"] > 0 and (statuses["OPEN"] + statuses["OVERDUE"]) > 0


def test_credit_notes_reduce_open_invoices(mini_lakehouse):
    """A credit note on an invoice that is still open reduces it; only what was paid is refunded."""
    paid = collections.Counter()
    for r in mini_lakehouse.table("erp.customer_payment").to_pylist():
        paid[r["sales_invoice_id"]] += r["amount"]
    invoices = mini_lakehouse.table("erp.sales_invoice").to_pylist()
    by_id = {r["sales_invoice_id"]: r for r in invoices}
    applied = 0
    for r in invoices:
        if r["invoice_type"] != "CREDIT_NOTE":
            continue
        refund = -paid.get(r["sales_invoice_id"], 0)
        assert 0 <= refund <= -r["total_amount"]
        orig = by_id[r["original_invoice_id"]]
        if -r["total_amount"] <= orig["total_amount"]:  # a larger credit note is finding O15
            assert refund <= paid.get(r["original_invoice_id"], 0)
        assert r["open_amount"] == 0 and r["payment_status"] == "PAID"
        applied += -r["total_amount"] - refund
        assert paid.get(orig["sales_invoice_id"], 0) <= orig["total_amount"]
    assert applied > 0


def test_pos_on_account_invoiced(mini_lakehouse):
    pay = mini_lakehouse.table("erp.pos_payment").to_pylist()
    on_account = {r["pos_transaction_id"] for r in pay if r["payment_method"] == "ON_ACCOUNT"}
    assert on_account
    invoiced = {
        r["pos_transaction_id"]
        for r in mini_lakehouse.table("erp.sales_invoice").to_pylist()
        if r["pos_transaction_id"]
    }
    assert on_account == invoiced
