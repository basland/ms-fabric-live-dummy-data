"""Billing and receivables: invoices, credit notes, customer payments, overdue and credit blocks.

* One invoice per webshop shipment and one per on-account store receipt; invoice numbers are
  gapless per company and year (credit notes have their own CN series).
* Orders paid online are authorised at checkout and captured per shipment: each shipment's
  invoice is settled by an online payment on the invoice day. A cancelled remainder is never
  captured, so it needs no refund.
* Invoices on account follow the customer's payment behaviour: punctual 60%, late 30%, very
  late 8%, partial 2% (half at the due date, the rest later). Everyone eventually pays, by bank
  transfer or direct debit on a banking day of the company's country.
* Invoice and credit-note numbers are given in order of creation over all invoice sources of a
  day (shipments, on-account store receipts, returns).
* Nightly (stamped 03:00 the next morning, after the day's sales and payments): invoices past
  due become OVERDUE; customers more than 45 days overdue or over their credit limit are blocked
  for buying on account and unblocked after settlement.
* Returns get a return order (header and lines negative, like the credit note) and a credit note
  referencing the original invoice. The credit note first reduces what is still open on that
  invoice; only the part already paid is refunded.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.calendar import is_working_day
from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import (
    allocate_ids_by_company,
    credit_note_number,
    document_number,
    invoice_number,
    rank_in_group,
)
from brick_and_batch.core.money import div_round_half_up, line_amount, percent_of, vat_from_gross
from brick_and_batch.core.rng import keyed_int, keyed_unit
from brick_and_batch.schema.code_lists import CODE_LISTS, PAYMENT_TERMS_DAYS
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.master import company_id
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

AR = "ar_open"
TERMS = [c for c, _ in CODE_LISTS["payment_terms"]]
OPEN, OVERDUE, PARTIAL, PAID = 0, 1, 2, 3
STATUS = ["OPEN", "OVERDUE", "PARTIAL", "PAID"]
BLOCK_DAYS = 45
SCRAP_SHARE = 0.10


def _init(ctx: Context) -> dict[str, np.ndarray]:
    g = ctx.state.group(AR)
    if not g:
        z, z32 = np.zeros(0, np.int64), np.zeros(0, np.int32)
        ctx.state.set_group(
            AR,
            {
                "id": z,
                "company": z,
                "customer": z,
                "due": z32,
                "open": z,
                "total": z,
                "p1": z32,
                "a1": z,
                "p2": z32,
                "a2": z,
                "status": np.zeros(0, np.int8),
            },
        )
        g = ctx.state.group(AR)
    return g


def _customer_index(ctx: Context, ids: np.ndarray) -> np.ndarray:
    return cust.index_of_ids(ctx.state, ids)


def _terms_days(ctx: Context, customer_ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
    g = ctx.state.group(cust.GROUP)
    ci = _customer_index(ctx, customer_ids)
    terms = np.where(ci >= 0, g["terms"][np.maximum(ci, 0)], 2)
    terms = np.where(terms == 0, 2, terms)  # on-account sales use NET30 when the customer has no terms
    codes = [TERMS[int(t)] for t in terms]
    return np.array([PAYMENT_TERMS_DAYS[c] for c in codes]), codes


def _banking_days(company: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Each day, or the next working day of the company's country when banks are closed."""
    company = np.asarray(company, dtype=np.int64)
    out = np.asarray(days, dtype=np.int64).copy()
    if not out.size:
        return out
    given = out.copy()
    for c, d in np.unique(np.stack([company, given], axis=1), axis=0).tolist():
        country = COUNTRY_CODES[c - 1]
        shifted = d
        while not is_working_day(country, dt.date.fromordinal(shifted)):
            shifted += 1
        if shifted != d:
            out[(company == c) & (given == d)] = shifted
    return out


def _pay_plan(
    ctx: Context,
    inv_ids: np.ndarray,
    company: np.ndarray,
    customers: np.ndarray,
    due: np.ndarray,
    total: np.ndarray,
    day: int,
):
    """Payment days (bank transfers and direct debits arrive on banking days) and amounts."""
    u = keyed_unit(ctx.seed, "ar.profile", customers)
    jitter = keyed_unit(ctx.seed, "ar.jitter", inv_ids)
    punctual, late, very_late = u < 0.60, (u >= 0.60) & (u < 0.90), (u >= 0.90) & (u < 0.98)
    partial = u >= 0.98
    p1 = np.where(
        punctual,
        due - np.floor(jitter * 6),
        np.where(
            late, due + 1 + np.floor(jitter * 30), np.where(very_late, due + 31 + np.floor(jitter * 60), due)
        ),
    ).astype(np.int64)
    company = np.asarray(company, dtype=np.int64)
    p1 = _banking_days(company, np.maximum(p1, day + 1))
    a1 = np.where(partial, total // 2, total)
    p2 = np.where(partial, p1 + 30 + np.floor(jitter * 30), 0).astype(np.int64)
    if partial.any():
        p2[partial] = _banking_days(company[partial], p2[partial])
    a2 = np.where(partial, total - total // 2, 0)
    return p1, a1, p2, a2


def _open_items(ctx: Context, inv_ids, company, customers, due, total, day) -> None:
    _init(ctx)
    p1, a1, p2, a2 = _pay_plan(ctx, inv_ids, company, customers, due, total, day)
    ctx.state.append_rows(
        AR,
        {
            "id": inv_ids,
            "company": company,
            "customer": customers,
            "due": due.astype(np.int32),
            "open": total,
            "total": total,
            "p1": p1.astype(np.int32),
            "a1": a1,
            "p2": p2.astype(np.int32),
            "a2": a2,
            "status": np.zeros(inv_ids.size, np.int8),
        },
    )


def _payments(ctx: Context, company, customers, invoice_ids, day_arr, method, amount, ts) -> None:
    n = invoice_ids.size
    if not n:
        return
    ids = allocate_ids_by_company(ctx.state.counters, "customer_payment", company)
    numbers = [f"RCV-{COUNTRY_CODES[int(c) - 1]}-{int(i) % 10**11:011d}" for c, i in zip(company, ids)]
    ctx.out.add_rows(
        "erp.customer_payment",
        {
            "customer_payment_id": ids,
            "payment_number": numbers,
            "company_id": company_id(company),
            "customer_id": customers,
            "sales_invoice_id": invoice_ids,
            "payment_date": day_arr,
            "payment_method": method if isinstance(method, list) else [method] * n,
            "currency_code": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in company],
            "amount": amount,
            "created_on": ts,
            "modified_on": ts,
        },
    )
    ctx.scratch.setdefault("customer_payments", []).append((invoice_ids, company, amount))


def _emit_invoices(
    ctx,
    inv_type,
    company,
    customers,
    order_ids,
    ship_ids,
    pos_ids,
    orig_ids,
    due,
    terms_codes,
    net,
    vat,
    ts,
    line_inv,
    line_prod,
    line_qty,
    line_net,
    line_vat,
    line_rate,
):
    """Emit invoice lines and keep the headers for numbering; returns invoice ids and totals.

    Headers are numbered and emitted once a day by :func:`_emit_headers`, so the gapless numbers
    follow the creation time over all invoice sources (shipments, store receipts, returns)."""
    n = company.size
    ids = allocate_ids_by_company(ctx.state.counters, "sales_invoice", company)
    total = net + vat

    def ref(a):
        return np.zeros(n, np.int64) if a is None else np.asarray(a, dtype=np.int64)

    ctx.scratch.setdefault("invoice_headers", []).append(
        {
            "id": ids,
            "type": np.full(n, inv_type, dtype=object),
            "company": np.asarray(company, dtype=np.int64),
            "customer": np.asarray(customers, dtype=np.int64),
            "order": ref(order_ids),
            "shipment": ref(ship_ids),
            "pos": ref(pos_ids),
            "orig": ref(orig_ids),
            "due": np.asarray(due, dtype=np.int64),
            "terms": np.asarray(terms_codes, dtype=object),
            "net": np.asarray(net, dtype=np.int64),
            "vat": np.asarray(vat, dtype=np.int64),
            "ts": np.asarray(ts, dtype=np.int64),
        }
    )
    order = np.argsort(line_inv, kind="stable")
    li = line_inv[order]
    starts = np.r_[0, np.nonzero(np.diff(li))[0] + 1] if li.size else np.zeros(0, np.int64)
    line_no = np.arange(li.size) - np.repeat(starts, np.diff(np.r_[starts, li.size])) + 1 if li.size else li
    q = line_qty[order]
    unit = div_round_half_up(line_net[order] * 100_000, np.where(q == 0, 1, q))
    lid = allocate_ids_by_company(ctx.state.counters, "sales_invoice_line", company[li])
    ctx.out.add_rows(
        "erp.sales_invoice_line",
        {
            "sales_invoice_line_id": lid,
            "sales_invoice_id": ids[li],
            "line_number": line_no,
            "product_id": ctx.world.catalog.product_id[line_prod[order]],
            "quantity": q,
            "unit_price": unit,
            "line_amount": line_net[order],
            "vat_rate": line_rate[order],
            "vat_amount": line_vat[order],
            "created_on": ts[li],
            "modified_on": ts[li],
        },
    )
    return ids, total


def _emit_headers(ctx: Context) -> None:
    """Number the day's invoices and credit notes in order of creation per company and series,
    and emit their headers."""
    parts = ctx.scratch.pop("invoice_headers", [])
    if not parts:
        return
    h = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d, year = ctx.ordinal, ctx.day.year
    credit = h["type"] == "CREDIT_NOTE"
    order = np.lexsort((h["id"], h["ts"], credit, h["company"]))
    numbers = np.empty(h["id"].size, dtype=object)
    for c in np.unique(h["company"]):
        country = COUNTRY_CODES[int(c) - 1]
        for cn in (False, True):
            rows = order[(h["company"][order] == c) & (credit[order] == cn)]
            if not rows.size:
                continue
            seq = ctx.state.counters.take(f"{'cn' if cn else 'inv'}:{int(c)}:{year}", rows.size)
            numbers[rows] = (credit_note_number if cn else invoice_number)(country, year, seq)
    total = h["net"] + h["vat"]
    ctx.out.add_rows(
        "erp.sales_invoice",
        {
            "sales_invoice_id": h["id"],
            "invoice_number": numbers.tolist(),
            "invoice_type": h["type"].tolist(),
            "company_id": company_id(h["company"]),
            "customer_id": h["customer"],
            "sales_order_id": Masked(h["order"], h["order"] == 0),
            "shipment_id": Masked(h["shipment"], h["shipment"] == 0),
            "pos_transaction_id": Masked(h["pos"], h["pos"] == 0),
            "original_invoice_id": Masked(h["orig"], h["orig"] == 0),
            "invoice_date": np.full(h["id"].size, d),
            "due_date": h["due"],
            "payment_terms": h["terms"].tolist(),
            "currency_code": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in h["company"]],
            "net_amount": h["net"],
            "vat_amount": h["vat"],
            "total_amount": total,
            "open_amount": total,
            "payment_status": "OPEN",
            "created_on": h["ts"],
            "modified_on": h["ts"],
        },
    )


def _settle(ctx: Context, ids, ts) -> None:
    ctx.out.add_patches(
        "erp.sales_invoice",
        {
            "sales_invoice_id": ids,
            "open_amount": np.zeros(ids.size, np.int64),
            "payment_status": "PAID",
            "modified_on": ts,
            "is_deleted": np.zeros(ids.size, bool),
        },
    )


def invoice_shipments(ctx, ship_ids, order_ids, hpos, inverse, line_idx, qty, ts) -> None:
    from brick_and_batch.sim.orders import HDRS, LINES

    lines, hdr = ctx.state.group(LINES), ctx.state.group(HDRS)
    d = ctx.ordinal
    gross = line_amount(lines["price"][line_idx], qty)
    amount = gross - percent_of(gross, lines["pct"][line_idx])
    net, vat = vat_from_gross(amount, lines["vat_rate"][line_idx])
    n = ship_ids.size
    company = hdr["company"][hpos]
    customers = hdr["customer"][hpos]
    on_invoice = hdr["invoice"][hpos]
    net_h = np.bincount(inverse, weights=net, minlength=n).astype(np.int64)
    vat_h = np.bincount(inverse, weights=vat, minlength=n).astype(np.int64)
    days, codes = _terms_days(ctx, customers)
    due = np.where(on_invoice, d + days, d)
    codes = [c if oi else "PREPAID" for c, oi in zip(codes, on_invoice)]
    inv_ts = ts + 30 * US_PER_SECOND
    prods = inv.product_of(lines["key"][line_idx])
    ids, total = _emit_invoices(
        ctx,
        "INVOICE",
        company,
        customers,
        order_ids,
        ship_ids,
        None,
        None,
        due,
        codes,
        net_h,
        vat_h,
        inv_ts,
        inverse,
        prods,
        qty,
        net,
        vat,
        lines["vat_rate"][line_idx],
    )
    lines["invoice"][line_idx] = ids[inverse]
    online = ~on_invoice
    if online.any():
        # the payment authorised at checkout is captured when the shipment is invoiced
        o = np.nonzero(online)[0]
        _payments(
            ctx,
            company[o],
            customers[o],
            ids[o],
            np.full(o.size, d),
            "ONLINE",
            total[o],
            inv_ts[o] + US_PER_SECOND,
        )
        _settle(ctx, ids[o], inv_ts[o] + 2 * US_PER_SECOND)
    if on_invoice.any():
        o = np.nonzero(on_invoice)[0]
        _open_items(ctx, ids[o], company[o], customers[o], due[o], total[o], d)


def invoice_pos(ctx, receipt_ids, company, customers, t_of_line, prod, qty, amount, vat_rate, ts) -> None:
    """Invoices for on-account store receipts (one per receipt)."""
    if not receipt_ids.size:
        return
    d = ctx.ordinal
    net, vat = vat_from_gross(amount, vat_rate)
    n = receipt_ids.size
    net_h = np.bincount(t_of_line, weights=net, minlength=n).astype(np.int64)
    vat_h = np.bincount(t_of_line, weights=vat, minlength=n).astype(np.int64)
    days, codes = _terms_days(ctx, customers)
    due = d + days
    ids, total = _emit_invoices(
        ctx,
        "INVOICE",
        company,
        customers,
        None,
        None,
        receipt_ids,
        None,
        due,
        codes,
        net_h,
        vat_h,
        ts,
        t_of_line,
        prod,
        qty,
        net,
        vat,
        vat_rate,
    )
    _open_items(ctx, ids, company, customers, due, total, d)


# -- returns -------------------------------------------------------------------------------------------


def create_return_orders(ctx: Context, order_ids: np.ndarray) -> None:
    from brick_and_batch.sim import orders as so

    rets = ctx.state.group(so.RETURNS)
    m = np.isin(rets["order"], order_ids) & (rets["day"] == ctx.ordinal)
    idx = np.nonzero(m)[0]
    if not idx.size:
        return
    d, year = ctx.ordinal, ctx.day.year
    cat = ctx.world.catalog
    orig_orders, inverse = np.unique(rets["order"][idx], return_inverse=True)
    company = np.zeros(orig_orders.size, np.int64)
    customer = np.zeros(orig_orders.size, np.int64)
    company[inverse] = rets["company"][idx]
    customer[inverse] = rets["customer"][idx]
    new_ids = allocate_ids_by_company(ctx.state.counters, "sales_order", company)
    numbers = []
    for c in company:
        numbers += document_number(
            "SO", COUNTRY_CODES[int(c) - 1], year, ctx.state.counters.take(f"so:{int(c)}:{year}", 1)
        )
    ts = local_instant(
        np.full(orig_orders.size, d), keyed_int(ctx.seed, "return.time", 8 * 3600, 21 * 3600, new_ids)
    )
    gross = line_amount(rets["price"][idx], rets["qty"][idx])
    amount = gross - percent_of(gross, rets["pct"][idx])
    _, vat = vat_from_gross(amount, rets["vat_rate"][idx])
    tot = np.bincount(inverse, weights=amount, minlength=orig_orders.size).astype(np.int64)
    tot_vat = np.bincount(inverse, weights=vat, minlength=orig_orders.size).astype(np.int64)
    ctx.out.add_rows(
        "erp.sales_order",
        {
            "sales_order_id": new_ids,
            "order_number": numbers,
            "order_type": "RETURN",
            "channel": "WEBSHOP",
            "company_id": company_id(company),
            "customer_id": customer,
            "original_sales_order_id": orig_orders,
            "order_date": np.full(orig_orders.size, d),
            "ordered_at": ts,
            "delivery_method": "HOME_DELIVERY",
            "payment_method": "ONLINE",
            "currency_code": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in company],
            "total_amount": -tot,
            "vat_amount": -tot_vat,
            "status": "RETURN_REQUESTED",
            "created_on": ts,
            "modified_on": ts,
        },
    )
    line_ids = allocate_ids_by_company(ctx.state.counters, "sales_order_line", company[inverse])
    order = np.argsort(inverse, kind="stable")
    inv_s = inverse[order]
    starts = np.r_[0, np.nonzero(np.diff(inv_s))[0] + 1]
    line_no = np.empty(idx.size, np.int64)
    line_no[order] = np.arange(idx.size) - np.repeat(starts, np.diff(np.r_[starts, idx.size])) + 1
    # return orders are negative on header and lines, like their credit notes
    ctx.out.add_rows(
        "erp.sales_order_line",
        {
            "sales_order_line_id": line_ids,
            "sales_order_id": new_ids[inverse],
            "line_number": line_no,
            "product_id": cat.product_id[inv.product_of(rets["key"][idx])],
            "quantity": -rets["qty"][idx],
            "unit_price": rets["price"][idx],
            "discount_percent": rets["pct"][idx],
            "discount_amount": -(gross - amount),
            "line_amount": -amount,
            "vat_rate": rets["vat_rate"][idx],
            "vat_amount": -vat,
            "original_sales_order_line_id": rets["line"][idx],
            "quantity_shipped": np.zeros(idx.size, np.int64),
            "quantity_cancelled": np.zeros(idx.size, np.int64),
            "status": "OPEN",
            "created_on": ts[inverse],
            "modified_on": ts[inverse],
        },
    )
    rets["ret_order"][idx] = new_ids[inverse]
    rets["ret_line"][idx] = line_ids
    rets["recv_day"][idx] = d + keyed_int(ctx.seed, "return.transit", 3, 8, line_ids)


def receive_returns(ctx: Context) -> None:
    from brick_and_batch.sim import orders as so

    rets = ctx.state.group(so.RETURNS)
    d = ctx.ordinal
    idx = np.nonzero((rets["recv_day"] == d) & (rets["ret_order"] > 0))[0]
    if not idx.size:
        return
    ts = local_instant(
        np.full(idx.size, d),
        keyed_int(ctx.seed, "return.recv.time", 8 * 3600, 15 * 3600, rets["ret_line"][idx]),
    )
    pair = inv.lookup(ctx, rets["key"][idx])
    ok = pair >= 0
    inv.move(
        ctx,
        pair[ok],
        rets["qty"][idx][ok],
        "CUSTOMER_RETURN",
        ts[ok],
        "SALES_ORDER",
        rets["ret_order"][idx][ok],
    )
    scrap = ok & (keyed_unit(ctx.seed, "return.scrap", rets["ret_line"][idx]) < SCRAP_SHARE)
    inv.move(
        ctx,
        pair[scrap],
        -rets["qty"][idx][scrap],
        "WRITE_OFF",
        ts[scrap] + 3600 * US_PER_SECOND,
        "SALES_ORDER",
        rets["ret_order"][idx][scrap],
    )
    ctx.out.add_patches(
        "erp.sales_order_line",
        {
            "sales_order_line_id": rets["ret_line"][idx],
            "quantity_shipped": -rets["qty"][idx],
            "quantity_cancelled": np.zeros(idx.size, np.int64),
            # a product the DC no longer stocks cannot go back into stock: it is disposed of
            "status": np.where(ok, "RECEIVED", "DISPOSED").tolist(),
            "modified_on": ts,
            "is_deleted": np.zeros(idx.size, bool),
        },
    )
    orders_u, inverse = np.unique(rets["ret_order"][idx], return_inverse=True)
    o_ts = np.zeros(orders_u.size, np.int64)
    np.maximum.at(o_ts, inverse, ts)
    ctx.out.add_patches(
        "erp.sales_order",
        {
            "sales_order_id": orders_u,
            "status": "RETURN_RECEIVED",
            "modified_on": o_ts + US_PER_SECOND,
            "is_deleted": np.zeros(orders_u.size, bool),
        },
    )
    # credit note per return order, referencing the original invoice (first returned line's)
    company = np.zeros(orders_u.size, np.int64)
    customer = np.zeros(orders_u.size, np.int64)
    orig = np.zeros(orders_u.size, np.int64)
    company[inverse] = rets["company"][idx]
    customer[inverse] = rets["customer"][idx]
    orig[inverse] = rets["orig_invoice"][idx]
    gross = line_amount(rets["price"][idx], rets["qty"][idx])
    amount = gross - percent_of(gross, rets["pct"][idx])
    net, vat = vat_from_gross(amount, rets["vat_rate"][idx])
    net_h = -np.bincount(inverse, weights=net, minlength=orders_u.size).astype(np.int64)
    vat_h = -np.bincount(inverse, weights=vat, minlength=orders_u.size).astype(np.int64)
    cn_ts = o_ts + 2 * US_PER_SECOND
    ids, total = _emit_invoices(
        ctx,
        "CREDIT_NOTE",
        company,
        customer,
        orders_u,
        None,
        None,
        orig,
        np.full(orders_u.size, d),
        ["PREPAID"] * orders_u.size,
        net_h,
        vat_h,
        cn_ts,
        inverse,
        inv.product_of(rets["key"][idx]),
        -rets["qty"][idx],
        -net,
        -vat,
        rets["vat_rate"][idx],
    )
    applied = _apply_credit(ctx, orig, -total, cn_ts + US_PER_SECOND)
    refund = -total - applied
    r = np.nonzero(refund > 0)[0]
    _payments(
        ctx,
        company[r],
        customer[r],
        ids[r],
        np.full(r.size, d),
        "REFUND",
        -refund[r],
        cn_ts[r] + US_PER_SECOND,
    )
    _settle(ctx, ids, cn_ts + 2 * US_PER_SECOND)


def _apply_credit(ctx: Context, invoices: np.ndarray, credit: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Reduce the open amount of the credited invoices; returns the part of each credit applied.

    Credit notes on the same invoice are applied in row order."""
    g = _init(ctx)
    applied = np.zeros(invoices.size, np.int64)
    if not g["id"].size or not invoices.size:
        return applied
    order = np.argsort(g["id"], kind="stable")
    p = np.minimum(np.searchsorted(g["id"][order], invoices), g["id"].size - 1)
    pos = np.where(g["id"][order][p] == invoices, order[p], -1)
    rows = np.nonzero(pos >= 0)[0]
    if not rows.size:
        return applied
    rows = rows[np.lexsort((rows, pos[rows]))]  # grouped by invoice, in row order
    k = pos[rows]
    c = credit[rows]
    starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    cum = np.cumsum(c)
    before = cum - c - np.repeat(cum[starts] - c[starts], np.diff(np.r_[starts, k.size]))
    take = np.clip(g["open"][k] - before, 0, c)
    applied[rows] = take
    np.subtract.at(g["open"], k, take)
    touched = np.unique(k[take > 0])
    if touched.size:
        when = np.zeros(g["id"].size, np.int64)
        np.maximum.at(when, k, ts[rows])
        paid = g["open"][touched] == 0
        g["status"][touched] = np.where(paid, PAID, g["status"][touched])
        ctx.out.add_patches(
            "erp.sales_invoice",
            {
                "sales_invoice_id": g["id"][touched],
                "open_amount": g["open"][touched],
                "payment_status": [STATUS[int(s)] for s in g["status"][touched]],
                "modified_on": when[touched],
                "is_deleted": np.zeros(touched.size, bool),
            },
        )
    return applied


# -- nightly receivables ----------------------------------------------------------------------------------


def daily(ctx: Context) -> None:
    _emit_headers(ctx)
    g = _init(ctx)
    d = ctx.ordinal
    if g["id"].size:
        # incoming payments
        pay1 = g["p1"] == d
        pay2 = (g["p2"] == d) & (g["p2"] > 0)
        idx = np.nonzero(pay1 | pay2)[0]
        if idx.size:
            amt = np.where(pay1[idx], g["a1"][idx], g["a2"][idx])
            amt = np.minimum(amt, g["open"][idx])
            ts = local_instant(
                np.full(idx.size, d), keyed_int(ctx.seed, "ar.pay.time", 8 * 3600, 16 * 3600, g["id"][idx], d)
            )
            method = np.where(
                keyed_unit(ctx.seed, "ar.debit", g["customer"][idx]) < 0.25, "DIRECT_DEBIT", "BANK_TRANSFER"
            ).tolist()
            _payments(
                ctx,
                g["company"][idx],
                g["customer"][idx],
                g["id"][idx],
                np.full(idx.size, d),
                method,
                amt,
                ts,
            )
            g["open"][idx] -= amt
            g["status"][idx] = np.where(g["open"][idx] == 0, PAID, PARTIAL)
            ctx.out.add_patches(
                "erp.sales_invoice",
                {
                    "sales_invoice_id": g["id"][idx],
                    "open_amount": g["open"][idx],
                    "payment_status": [STATUS[int(s)] for s in g["status"][idx]],
                    "modified_on": ts + US_PER_SECOND,
                    "is_deleted": np.zeros(idx.size, bool),
                },
            )
        # newly overdue
        over = np.nonzero((g["status"] == OPEN) & (g["due"] < d) & (g["open"] > 0))[0]
        if over.size:
            g["status"][over] = OVERDUE
            ctx.out.add_patches(
                "erp.sales_invoice",
                {
                    "sales_invoice_id": g["id"][over],
                    "open_amount": g["open"][over],
                    "payment_status": "OVERDUE",
                    "modified_on": local_instant(np.full(over.size, d), np.full(over.size, 2 * 3600)),
                    "is_deleted": np.zeros(over.size, bool),
                },
            )
    _credit_blocks(ctx)
    g = ctx.state.group(AR)
    paid = g["open"] <= 0
    if paid.any():
        ctx.state.set_group(AR, {k: v[~paid] for k, v in g.items()})


def _credit_blocks(ctx: Context) -> None:
    d = ctx.ordinal
    g = ctx.state.group(AR)
    cg = ctx.state.group(cust.GROUP)
    if not cg:
        return
    should = np.zeros(cg["id"].size, bool)
    if g["id"].size:
        ci = _customer_index(ctx, g["customer"])
        ok = ci >= 0
        late = ok & (g["open"] > 0) & (d - g["due"] > BLOCK_DAYS)
        should[ci[late]] = True
        exposure = np.zeros(cg["id"].size, np.int64)
        np.add.at(exposure, ci[ok], g["open"][ok])
        limit = cg["credit"]
        should |= (limit >= 0) & (exposure > limit) & (exposure > 0)
    change = np.nonzero(should != cg["blocked"])[0]
    if not change.size:
        return
    cg["blocked"][change] = should[change]
    # the nightly credit check runs after the day's sales and payments: 03:00 the next morning
    ts = (
        local_instant(np.full(change.size, d + 1), np.full(change.size, 3 * 3600))
        + rank_in_group(cg["company"][change]) * 1000
    )
    ctx.out.add_patches("erp.customer", cust.patch(ctx.world, cg, change, ts))
