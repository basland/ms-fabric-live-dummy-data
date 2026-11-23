"""Purchase-to-pay: purchase orders, goods receipts, supplier invoices and the payment run.

* On each supplier's order days, every DC orders products whose stock position (on hand + on
  order - reserved for transfers) is at or below the reorder point, up to the max level in
  whole purchase units and at least the supplier's minimum order quantity. One PO per DC and
  supplier; expected date from the supplier lead time.
* Deliveries arrive on the expected date (DC working days). 10% of lines arrive partially; the
  remainder stays on order and arrives 3-10 days later, unless cancelled (2%).
* Each goods receipt is invoiced 0-10 days later at the agreed price; 5% of lines deviate by
  1-5%. VAT only for domestic suppliers.
* Thursday payment run (the next banking day when Thursday is a bank holiday): invoices due
  within 7 days; 10% are paid late.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.calendar import is_holiday, is_target_day, is_working_day
from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, document_number, rank_in_group
from brick_and_batch.core.money import div_round_half_up, line_amount, percent_of
from brick_and_batch.core.rng import keyed_int, keyed_u64, keyed_unit
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.costs import GROUP as COST_GROUP
from brick_and_batch.sim.fx import spot_rate
from brick_and_batch.sim.master import company_id
from brick_and_batch.sim.reference import min_order_quantity, supplier_ids, vat_units
from brick_and_batch.sim.replenishment import next_dc_day
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

POL, POH, APP, APL, APO = "po_lines", "po_hdr", "ap_pending", "ap_pending_lines", "ap_open"
PARTIAL_SHARE = 0.10
CANCEL_SHARE = 0.02
PRICE_DEVIATION_SHARE = 0.05
LATE_SHARE = 0.10


def _init(ctx: Context) -> None:
    if ctx.state.group(POL):
        return
    z, z32 = np.zeros(0, np.int64), np.zeros(0, np.int32)
    ctx.state.set_group(
        POL,
        {
            "id": z,
            "po": z,
            "key": z,
            "ordered": z,
            "received": z,
            "cancelled": z,
            "cost": z,
            "expected": z32,
            "partial_done": np.zeros(0, bool),
            "line_no": z32,
        },
    )
    # "cancelled": a line of the PO had its remainder cancelled (the line may be gone from state)
    ctx.state.set_group(
        POH, {"id": z, "supplier": z, "company": z, "slot": z, "cancelled": np.zeros(0, bool)}
    )
    ctx.state.set_group(APP, {"gr": z, "po": z, "supplier": z, "company": z, "day": z32})
    ctx.state.set_group(APL, {"gr": z, "gr_line": z, "product": z, "qty": z, "cost": z})
    ctx.state.set_group(
        APO, {"id": z, "supplier": z, "company": z, "pay_day": z32, "total": z, "currency": z}
    )


def index_of(haystack: np.ndarray, needles: np.ndarray) -> np.ndarray:
    """Positions of needles in an unsorted array of unique values."""
    order = np.argsort(haystack, kind="stable")
    return order[np.searchsorted(haystack[order], needles)]


def _suppliers(world):
    return world.catalog.supplier_info


# -- ordering ---------------------------------------------------------------------------------------


def order(ctx: Context) -> None:
    _init(ctx)
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    cat, net = world.catalog, world.network
    sup = _suppliers(world)
    weekday = day.isoweekday()
    ordering = np.array([weekday in s["order_weekdays"] for s in sup])
    if not ordering.any():
        return
    g = inv.group(ctx)
    slots = inv.slot_of(g["key"])
    prods = inv.product_of(g["key"])
    is_dc = net.is_dc[slots]
    position = g["on_hand"] + g["on_order"] - g["reserved"] - g["backorder"]
    need = is_dc & ordering[cat.supplier[prods]] & (position <= g["min"]) & (cat.phase_out[prods] > d + 14)
    idx = np.nonzero(need)[0]
    if not idx.size:
        return
    factor = np.maximum(cat.purchase_factor[prods[idx]], 1) * 1000
    qty = np.ceil((g["max"][idx] - position[idx]) / factor).astype(np.int64) * factor
    qty = np.maximum(qty, min_order_quantity(world, prods[idx]) * factor)
    g["on_order"][idx] += qty
    slot = slots[idx]
    supplier = cat.supplier[prods[idx]]
    company = net.company[slot]
    # one PO per (DC, supplier)
    po_key = slot * 1000 + supplier
    u_keys, inverse = np.unique(po_key, return_inverse=True)
    po_slot = u_keys // 1000
    po_sup = u_keys % 1000
    po_comp = net.company[po_slot]
    po_ids = allocate_ids_by_company(ctx.state.counters, "purchase_order", po_comp)
    numbers = []
    for c in po_comp:
        numbers += document_number(
            "PO", COUNTRY_CODES[int(c) - 1], day.year, ctx.state.counters.take(f"po:{int(c)}:{day.year}", 1)
        )
    lt_lo = np.array([sup[s]["lead_time_days"][0] for s in po_sup])
    lt_hi = np.array([sup[s]["lead_time_days"][1] for s in po_sup])
    lead = keyed_int(ctx.seed, "po.lead", lt_lo, lt_hi + 1, po_ids)
    expected = np.array(
        [_receiving_day(COUNTRY_CODES[int(c) - 1], d + int(lt)) for c, lt in zip(po_comp, lead)],
        dtype=np.int32,
    )
    cost = ctx.state.group(COST_GROUP)["cost"][prods[idx]]
    amount = line_amount(cost, qty)
    totals = np.bincount(inverse, weights=amount, minlength=u_keys.size).astype(np.int64)
    created = (
        local_instant(np.full(u_keys.size, d), np.full(u_keys.size, 21 * 3600))
        + rank_in_group(po_comp) * US_PER_SECOND
    )
    cur = [sup[s]["currency"] for s in po_sup]
    ctx.out.add_rows(
        "erp.purchase_order",
        {
            "purchase_order_id": po_ids,
            "po_number": numbers,
            "company_id": company_id(po_comp),
            "warehouse_id": net.warehouse_id[po_slot],
            "supplier_id": supplier_ids(len(sup))[po_sup],
            "order_date": np.full(u_keys.size, d),
            "expected_date": expected,
            "currency_code": cur,
            "total_amount": totals,
            "status": "OPEN",
            "created_on": created,
            "modified_on": created,
        },
    )
    o = np.lexsort((prods[idx], inverse))
    inv_s = inverse[o]
    starts = np.r_[0, np.nonzero(np.diff(inv_s))[0] + 1]
    line_no = (np.arange(inv_s.size) - np.repeat(starts, np.diff(np.r_[starts, inv_s.size])) + 1).astype(
        np.int32
    )
    line_ids = allocate_ids_by_company(ctx.state.counters, "purchase_order_line", company[o])
    ctx.out.add_rows(
        "erp.purchase_order_line",
        {
            "purchase_order_line_id": line_ids,
            "purchase_order_id": po_ids[inv_s],
            "line_number": line_no,
            "product_id": cat.product_id[prods[idx][o]],
            "purchase_unit_of_measure": [cat.purchase_uom[p] for p in prods[idx][o]],
            "quantity_purchase_units": qty[o] // np.maximum(cat.purchase_factor[prods[idx][o]], 1),
            "quantity": qty[o],
            "unit_cost": cost[o],
            "line_amount": amount[o],
            "quantity_received": np.zeros(o.size, np.int64),
            "quantity_cancelled": np.zeros(o.size, np.int64),
            "status": "OPEN",
            "created_on": created[inv_s],
            "modified_on": created[inv_s],
        },
    )
    ctx.state.append_rows(
        POL,
        {
            "id": line_ids,
            "po": po_ids[inv_s],
            "key": g["key"][idx][o],
            "ordered": qty[o],
            "received": np.zeros(o.size, np.int64),
            "cancelled": np.zeros(o.size, np.int64),
            "cost": cost[o],
            "expected": expected[inv_s],
            "partial_done": np.zeros(o.size, bool),
            "line_no": line_no,
        },
    )
    ctx.state.append_rows(
        POH,
        {
            "id": po_ids,
            "supplier": po_sup.astype(np.int64),
            "company": po_comp.astype(np.int64),
            "slot": po_slot.astype(np.int64),
            "cancelled": np.zeros(po_ids.size, bool),
        },
    )


def _receiving_day(country: str, day: int) -> int:
    date = dt.date.fromordinal(day)
    if date.isoweekday() <= 6 and not is_holiday(country, date):
        return day
    return next_dc_day(country, day)


# -- receiving --------------------------------------------------------------------------------------


def receive(ctx: Context) -> None:
    _init(ctx)
    d = ctx.ordinal
    world = ctx.world
    cat, net = world.catalog, world.network
    lines = ctx.state.group(POL)
    due = np.nonzero(lines["expected"] == d)[0]
    if not due.size:
        return
    g = inv.group(ctx)
    open_qty = lines["ordered"][due] - lines["received"][due] - lines["cancelled"][due]
    u = keyed_unit(ctx.seed, "gr.partial", lines["id"][due], d)
    partial = (u < PARTIAL_SHARE) & ~lines["partial_done"][due]
    frac = 0.5 + 0.4 * keyed_unit(ctx.seed, "gr.fraction", lines["id"][due], d)
    prods = inv.product_of(lines["key"][due])
    got = np.where(partial, (np.floor(open_qty * frac / 1000) * 1000).astype(np.int64), open_qty)
    got = np.where(partial & (got <= 0), open_qty, got)
    rest = open_qty - got
    cancel = (rest > 0) & (
        keyed_unit(ctx.seed, "gr.cancel", lines["id"][due], d) < CANCEL_SHARE / PARTIAL_SHARE
    )
    lines["received"][due] += got
    lines["cancelled"][due] += np.where(cancel, rest, 0)
    lines["partial_done"][due] |= partial
    slots = inv.slot_of(lines["key"][due])
    country = [COUNTRY_CODES[int(net.company[s]) - 1] for s in slots]
    later = d + keyed_int(ctx.seed, "gr.backorder", 3, 11, lines["id"][due], d)
    lines["expected"][due] = np.where(
        (rest > 0) & ~cancel, [_receiving_day(c, int(x)) for c, x in zip(country, later)], 0
    )
    # stock (two lines of one pair can arrive on the same day, so accumulate per pair)
    idx = inv.lookup(ctx, lines["key"][due])
    ok = idx >= 0
    np.subtract.at(g["on_order"], idx[ok], (got + np.where(cancel, rest, 0))[ok])
    # goods receipts: one per PO with received quantity
    recv = got > 0
    po = lines["po"][due]
    gr_po, gr_inv = np.unique(po[recv], return_inverse=True)
    hdr = ctx.state.group(POH)
    hpos = index_of(hdr["id"], gr_po)
    gr_comp = hdr["company"][hpos]
    gr_ids = (
        allocate_ids_by_company(ctx.state.counters, "goods_receipt", gr_comp)
        if gr_po.size
        else np.zeros(0, np.int64)
    )
    year = ctx.day.year
    numbers = []
    for c in gr_comp:
        numbers += document_number(
            "GR", COUNTRY_CODES[int(c) - 1], year, ctx.state.counters.take(f"gr:{int(c)}:{year}", 1)
        )
    created = local_instant(
        np.full(gr_po.size, d), keyed_int(ctx.seed, "gr.time", 7 * 3600, 15 * 3600, gr_ids)
    )
    if gr_po.size:
        ctx.out.add_rows(
            "erp.goods_receipt",
            {
                "goods_receipt_id": gr_ids,
                "receipt_number": numbers,
                "purchase_order_id": gr_po,
                "warehouse_id": net.warehouse_id[hdr["slot"][hpos]],
                "supplier_id": supplier_ids(len(cat.supplier_info))[hdr["supplier"][hpos]],
                "receipt_date": np.full(gr_po.size, d),
                "created_on": created,
                "modified_on": created,
            },
        )
        r_idx = np.nonzero(recv)[0]
        grl_ids = allocate_ids_by_company(ctx.state.counters, "goods_receipt_line", gr_comp[gr_inv])
        ctx.out.add_rows(
            "erp.goods_receipt_line",
            {
                "goods_receipt_line_id": grl_ids,
                "goods_receipt_id": gr_ids[gr_inv],
                "purchase_order_line_id": lines["id"][due][r_idx],
                "product_id": cat.product_id[prods[r_idx]],
                "quantity": got[r_idx],
                "created_on": created[gr_inv],
                "modified_on": created[gr_inv],
            },
        )
        inv.move(ctx, idx[r_idx], got[r_idx], "RECEIPT", created[gr_inv], "GOODS_RECEIPT", gr_ids[gr_inv])
        # invoices follow 0-10 days later
        inv_day = d + keyed_int(ctx.seed, "ap.invoice.delay", 0, 11, gr_ids)
        ctx.state.append_rows(
            APP,
            {
                "gr": gr_ids,
                "po": gr_po,
                "supplier": hdr["supplier"][hpos],
                "company": gr_comp,
                "day": inv_day.astype(np.int32),
            },
        )
        ctx.state.append_rows(
            APL,
            {
                "gr": gr_ids[gr_inv],
                "gr_line": grl_ids,
                "product": prods[r_idx],
                "qty": got[r_idx],
                "cost": lines["cost"][due][r_idx],
            },
        )
    # PO line and header patches
    status = np.where(
        lines["received"][due] + lines["cancelled"][due] >= lines["ordered"][due],
        np.where(lines["cancelled"][due] > 0, "CANCELLED", "RECEIVED"),
        np.where(lines["received"][due] > 0, "PARTIALLY_RECEIVED", "OPEN"),
    )
    ts = local_instant(np.full(due.size, d), np.full(due.size, 15 * 3600 + 1800))
    ctx.out.add_patches(
        "erp.purchase_order_line",
        {
            "purchase_order_line_id": lines["id"][due],
            "quantity_received": lines["received"][due],
            "quantity_cancelled": lines["cancelled"][due],
            "status": status.tolist(),
            "modified_on": ts,
            "is_deleted": np.zeros(due.size, bool),
        },
    )
    pos = np.unique(po)
    in_pos = np.isin(lines["po"], pos)
    po_open = np.zeros(pos.size, bool)
    po_any = np.zeros(pos.size, bool)
    po_cancel = np.zeros(pos.size, bool)
    li = np.searchsorted(pos, lines["po"][in_pos])
    rem = (lines["ordered"] - lines["received"] - lines["cancelled"])[in_pos] > 0
    np.logical_or.at(po_open, li, rem)
    np.logical_or.at(po_any, li, lines["received"][in_pos] > 0)
    np.logical_or.at(po_cancel, li, lines["cancelled"][in_pos] > 0)
    # lines finished on earlier days are gone from state: the header remembers their cancellations
    h_of_po = index_of(hdr["id"], pos)
    po_cancel |= hdr["cancelled"][h_of_po]
    hdr["cancelled"][h_of_po] = po_cancel
    po_status = np.where(
        po_open, np.where(po_any, "PARTIALLY_RECEIVED", "OPEN"), np.where(po_cancel, "CLOSED", "RECEIVED")
    )
    ctx.out.add_patches(
        "erp.purchase_order",
        {
            "purchase_order_id": pos,
            "status": po_status.tolist(),
            "modified_on": local_instant(np.full(pos.size, d), np.full(pos.size, 15 * 3600 + 1860)),
            "is_deleted": np.zeros(pos.size, bool),
        },
    )
    # drop finished lines and headers
    finished = (lines["ordered"] - lines["received"] - lines["cancelled"]) <= 0
    if finished.any():
        ctx.state.set_group(POL, {k: v[~finished] for k, v in lines.items()})
        still = np.isin(hdr["id"], ctx.state.group(POL)["po"])
        ctx.state.set_group(POH, {k: v[still] for k, v in hdr.items()})


# -- accounts payable ---------------------------------------------------------------------------------


def _invoice_number(seed: int, supplier: int, year: int, seq: int) -> str:
    style = int(keyed_u64(seed, "ap.number.style", supplier)[0]) % 4
    if style == 0:
        return f"INV-{year}-{seq:05d}"
    if style == 1:
        return f"{year}/{seq:06d}"
    if style == 2:
        return f"F{year % 100:02d}{seq:06d}"
    return f"{seq:08d}"


def invoices(ctx: Context) -> None:
    _init(ctx)
    d = ctx.ordinal
    world = ctx.world
    cat = world.catalog
    sup = _suppliers(world)
    pend = ctx.state.group(APP)
    due = np.nonzero(pend["day"] == d)[0]
    if not due.size:
        return
    plines = ctx.state.group(APL)
    gr_ids = pend["gr"][due]
    company = pend["company"][due]
    supplier = pend["supplier"][due]
    inv_ids = allocate_ids_by_company(ctx.state.counters, "supplier_invoice", company)
    sel = np.isin(plines["gr"], gr_ids)
    li = np.nonzero(sel)[0]
    pos_in_due = index_of(gr_ids, plines["gr"][li])
    dev = keyed_unit(ctx.seed, "ap.deviation", plines["gr_line"][li]) < PRICE_DEVIATION_SHARE
    dev_size = 0.01 + 0.04 * keyed_unit(ctx.seed, "ap.deviation.size", plines["gr_line"][li])
    dev_sign = np.where(keyed_unit(ctx.seed, "ap.deviation.sign", plines["gr_line"][li]) < 0.7, 1.0, -1.0)
    price = np.where(
        dev, np.round(plines["cost"][li] * (1 + dev_sign * dev_size)).astype(np.int64), plines["cost"][li]
    )
    amount = line_amount(price, plines["qty"][li])
    sup_country = np.array([s["country"] for s in sup])[supplier]
    comp_country = np.array([COUNTRY_CODES[int(c) - 1] for c in company])
    domestic = sup_country == comp_country
    vat_rate = np.array([vat_units(c, False, d) if dom else 0 for c, dom in zip(comp_country, domestic)])
    line_vat = percent_of(amount, vat_rate[pos_in_due])
    net_amt = np.bincount(pos_in_due, weights=amount, minlength=due.size).astype(np.int64)
    vat_amt = np.bincount(pos_in_due, weights=line_vat, minlength=due.size).astype(np.int64)
    total = net_amt + vat_amt
    terms = np.array([int(s["payment_terms_days"]) for s in sup])[supplier]
    due_day = d + terms
    numbers = []
    for s, _c in zip(supplier, company):
        # the supplier numbers its invoices per customer company; interleaved into one unique series
        seq = (
            int(ctx.state.counters.take(f"supinv:{int(s)}:{int(_c)}", 1)[0]) * 8 + int(_c) - 1 + 100 * int(s)
        )
        numbers.append(_invoice_number(ctx.seed, int(s), ctx.day.year, seq))
    created = local_instant(
        np.full(due.size, d), keyed_int(ctx.seed, "ap.time", 9 * 3600, 17 * 3600, inv_ids)
    )
    cur = [sup[s]["currency"] for s in supplier]
    ctx.out.add_rows(
        "erp.supplier_invoice",
        {
            "supplier_invoice_id": inv_ids,
            "supplier_invoice_number": numbers,
            "supplier_id": supplier_ids(len(sup))[supplier],
            "company_id": company_id(company),
            "goods_receipt_id": gr_ids,
            "invoice_date": np.full(due.size, d),
            "due_date": due_day,
            "currency_code": cur,
            "net_amount": net_amt,
            "vat_amount": vat_amt,
            "total_amount": total,
            "open_amount": total,
            "payment_status": "OPEN",
            "created_on": created,
            "modified_on": created,
        },
    )
    sil_ids = allocate_ids_by_company(ctx.state.counters, "supplier_invoice_line", company[pos_in_due])
    ctx.out.add_rows(
        "erp.supplier_invoice_line",
        {
            "supplier_invoice_line_id": sil_ids,
            "supplier_invoice_id": inv_ids[pos_in_due],
            "goods_receipt_line_id": plines["gr_line"][li],
            "product_id": cat.product_id[plines["product"][li]],
            "quantity": plines["qty"][li],
            "unit_price": price,
            "line_amount": amount,
            "vat_rate": vat_rate[pos_in_due],
            "created_on": created[pos_in_due],
            "modified_on": created[pos_in_due],
        },
    )
    # payment day: first Thursday run that sees the invoice due within 7 days; 10% late. A run that
    # falls on a bank holiday moves to the next banking day.
    late = keyed_unit(ctx.seed, "ap.late", inv_ids) < LATE_SHARE
    pay = []
    for i in range(due.size):
        target = max(int(due_day[i]) - 7, d + 1)
        t = target + (3 - dt.date.fromordinal(target).weekday()) % 7  # next Thursday on/after target
        if late[i]:
            t += 7 * int(1 + keyed_int(ctx.seed, "ap.late.weeks", 0, 4, inv_ids[i])[0])
        pay.append(banking_day(comp_country[i], t))
    cur_idx = np.array([["EUR", "USD"].index(c) if c in ("EUR", "USD") else 0 for c in cur])
    ctx.state.append_rows(
        APO,
        {
            "id": inv_ids,
            "supplier": supplier,
            "company": company,
            "pay_day": np.array(pay, np.int32),
            "total": total,
            "currency": cur_idx,
        },
    )
    keep = np.ones(pend["gr"].size, bool)
    keep[due] = False
    ctx.state.set_group(APP, {k: v[keep] for k, v in pend.items()})
    ctx.state.set_group(APL, {k: v[~sel] for k, v in plines.items()})


def banking_day(country: str, day: int) -> int:
    """``day`` itself when banks settle (TARGET day and a working day in the country), else the next."""
    while not (is_target_day(dt.date.fromordinal(day)) and is_working_day(country, dt.date.fromordinal(day))):
        day += 1
    return day


def payment_run(ctx: Context) -> None:
    """The weekly payment run (Thursday, or the next banking day after a holiday)."""
    _init(ctx)
    d = ctx.ordinal
    op = ctx.state.group(APO)
    due = np.nonzero(op["pay_day"] == d)[0]
    if not due.size:
        return
    sup = _suppliers(ctx.world)
    company = op["company"][due]
    pay_ids = allocate_ids_by_company(ctx.state.counters, "supplier_payment", company)
    cur = np.array(["EUR", "USD"])[op["currency"][due]]
    rates = []
    for c, pc in zip(company, cur):
        comp_cur = COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency
        rates.append(spot_rate(ctx, comp_cur) / spot_rate(ctx, str(pc)))
    rate_units = np.round(np.array(rates) * 1_000_000).astype(np.int64)
    amount = op["total"][due]
    amount_cc = div_round_half_up(amount * rate_units, 1_000_000)
    ts = (
        local_instant(np.full(due.size, d), np.full(due.size, 11 * 3600))
        + rank_in_group(company) * US_PER_SECOND
    )
    numbers = [
        f"PAY-{COUNTRY_CODES[int(c) - 1]}-{ctx.day:%y%m%d}-{int(i) + 1:04d}"
        for i, c in zip(rank_in_group(company), company)
    ]
    ctx.out.add_rows(
        "erp.supplier_payment",
        {
            "supplier_payment_id": pay_ids,
            "payment_number": numbers,
            "supplier_id": supplier_ids(len(sup))[op["supplier"][due]],
            "company_id": company_id(company),
            "supplier_invoice_id": op["id"][due],
            "payment_date": np.full(due.size, d),
            "currency_code": cur.tolist(),
            "amount": amount,
            "exchange_rate": rate_units,
            "amount_company_currency": amount_cc,
            "created_on": ts,
            "modified_on": ts,
        },
    )
    ctx.out.add_patches(
        "erp.supplier_invoice",
        {
            "supplier_invoice_id": op["id"][due],
            "open_amount": np.zeros(due.size, np.int64),
            "payment_status": "PAID",
            "modified_on": ts + US_PER_SECOND,
            "is_deleted": np.zeros(due.size, bool),
        },
    )
    ctx.scratch.setdefault("supplier_payments", []).append((op["id"][due], company, amount_cc))
    keep = np.ones(op["id"].size, bool)
    keep[due] = False
    ctx.state.set_group(APO, {k: v[keep] for k, v in op.items()})
