"""Webshop and B2B orders: intake, DC fulfilment, delivery/pickup and return orders.

* Intake: ~360 orders a day at scale factor 1: private customers with an account (45%), guest
  checkouts (15%, store pickup only, booked on a per-company one-time customer) and business
  customers (40%). Private customers pay online; business customers with a credit account and
  no block buy on invoice. Business customers get their customer discount.
* Fulfilment: the DC picks on the next working day (Monday-Saturday) in order sequence; when
  stock is short the remainder waits on backorder (private orders up to 7 days, business up to
  30, then the remainder is cancelled). 2% of orders are cancelled before picking.
* Home deliveries arrive 1-3 working days after shipping; pickup orders reach the store the next
  day and are collected 0-5 days later.
* Returns: ~6% of private and ~2% of business orders send something back 2-14 days after
  delivery; the goods reach the DC 3-7 days later (10% scrapped) and are credited.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, document_number, make_id
from brick_and_batch.core.money import line_amount, percent_of, vat_from_gross
from brick_and_batch.core.rng import keyed_int, keyed_u64, keyed_unit
from brick_and_batch.sim import billing
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.master import company_id
from brick_and_batch.sim.pos import _quantities
from brick_and_batch.sim.prices import current_prices
from brick_and_batch.sim.promotions import active_discounts
from brick_and_batch.sim.purchasing import index_of
from brick_and_batch.sim.reference import vat_units
from brick_and_batch.sim.replenishment import dc_slot_by_company, next_dc_day
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES
from brick_and_batch.world.world import season_factors, traffic_season

ORDERS_PER_DAY = 360.0
GUEST, PRIVATE, BUSINESS = 0, 1, 2
MIX = np.array([0.15, 0.45, 0.40])
CANCEL_SHARE = 0.02
RETURN_SHARE = {PRIVATE: 0.06, GUEST: 0.06, BUSINESS: 0.02}
BACKORDER_DAYS = {GUEST: 7, PRIVATE: 7, BUSINESS: 30}
SCRAP_SHARE = 0.10
LINES = "so_lines"
HDRS = "so_hdr"
SHIPS = "so_ship"
RETURNS = "so_returns"
# webshop orders by hour (local), peaking in the evening
_HOUR_W = np.array(
    [
        0.5,
        0.3,
        0.2,
        0.2,
        0.2,
        0.4,
        1.0,
        2.0,
        3.0,
        3.5,
        3.8,
        3.8,
        3.6,
        3.5,
        3.6,
        3.8,
        4.0,
        4.2,
        4.5,
        5.0,
        5.2,
        4.5,
        3.0,
        1.5,
    ]
)
_WEEKDAY = [1.25, 1.1, 1.05, 1.0, 0.95, 0.75, 0.9]


def guest_customer_id(company: int) -> int:
    return int(make_id(company, 99_999_000))


def _init(ctx: Context) -> None:
    if ctx.state.group(LINES):
        return
    z, z32, zb = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, bool)
    ctx.state.set_group(
        LINES,
        {
            "id": z,
            "order": z,
            "key": z,
            "qty": z,
            "open": z,
            "shipped": z,
            "cancelled": z,
            "price": z,
            "pct": z,
            "vat_rate": z,
            "promo": z,
            "pick_day": z32,
            "deadline": z32,
            "line_no": z32,
            "invoice": z,
        },
    )
    ctx.state.set_group(
        HDRS,
        {
            "id": z,
            "company": z,
            "customer": z,
            "kind": z32,
            "invoice": zb,
            "pickup": z,
            "day": z32,
            "cancel_day": z32,
            "return_planned": zb,
        },
    )
    ctx.state.set_group(SHIPS, {"id": z, "order": z, "deliver_day": z32, "pickup": zb, "ready_day": z32})
    ctx.state.set_group(
        RETURNS,
        {
            "order": z,
            "line": z,
            "key": z,
            "qty": z,
            "price": z,
            "pct": z,
            "vat_rate": z,
            "company": z,
            "customer": z,
            "orig_invoice": z,
            "day": z32,
            "recv_day": z32,
            "ret_order": z,
            "ret_line": z,
        },
    )


def emit_guest_customers(ctx: Context) -> None:
    if ctx.state.meta.get("guest_customers"):
        return
    ids = np.array([guest_customer_id(c) for c in range(1, 9)])
    ts = local_instant(np.full(8, dt.date(2000, 1, 3).toordinal()), np.full(8, 9 * 3600))
    ctx.out.add_rows(
        "erp.customer",
        {
            "customer_id": ids,
            "customer_number": [f"C{c}999999" for c in range(1, 9)],
            "company_id": company_id(np.arange(1, 9)),
            "customer_type": "PRIVATE",
            "last_name": [f"One-time customer {c}" for c in COUNTRY_CODES],
            "country_code": list(COUNTRY_CODES),
            "customer_segment": "CONSUMER",
            "payment_terms": "PREPAID",
            "is_blocked": np.zeros(8, bool),
            "customer_status": "ACTIVE",
            "registered_on": np.full(8, dt.date(2000, 1, 3).toordinal()),
            "created_on": ts,
            "modified_on": ts,
        },
    )
    ctx.state.meta["guest_customers"] = True


def customer_discount(seed: int, customer_ids: np.ndarray) -> np.ndarray:
    """Business customer discount in percent units (0, 2.5, 5, ..., 12.5%)."""
    steps = keyed_int(seed, "customer.discount", 0, 6, customer_ids)
    return (steps * 25000).astype(np.int64)


# -- intake ----------------------------------------------------------------------------------------


def intake(ctx: Context) -> None:
    _init(ctx)
    emit_guest_customers(ctx)
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    net, _cat = world.network, world.catalog
    g = ctx.state.group(cust.GROUP)
    rs = ctx.stream("orders")
    dc_of = dc_slot_by_company(world)
    out_rows = []
    for company in range(1, 9):
        stores = np.nonzero((net.company == company) & ~net.is_dc & net.open_mask(d))[0]
        if not stores.size or company not in dc_of:
            continue
        share = net.traffic[stores].sum() / 60.0
        lam = ORDERS_PER_DAY * ctx.scale * share * traffic_season(day) / 1.0 * _WEEKDAY[day.weekday()] / 1.0
        n = int(rs.poisson(lam, 1)[0])
        if n == 0:
            continue
        kind = rs.choice(MIX, n).astype(np.int32)
        comp_mask = (g["company"] == company) & ~g["deleted"] & (g["created"] <= d)
        pools = {
            PRIVATE: np.nonzero(comp_mask & (g["type"] == cust.PRIVATE))[0],
            BUSINESS: np.nonzero(comp_mask & (g["type"] == cust.BUSINESS))[0],
        }
        cidx = np.full(n, -1, np.int64)
        u = rs.uniform(n)
        for k, pool in pools.items():
            m = kind == k
            if not m.any():
                continue
            if not pool.size:
                kind[m] = GUEST
                continue
            cw = np.cumsum(g["weight"][pool])
            cidx[m] = pool[np.minimum(np.searchsorted(cw, u[m] * cw[-1], side="right"), pool.size - 1)]
        customer = np.where(cidx >= 0, g["id"][np.maximum(cidx, 0)], guest_customer_id(company))
        g["last_buy"][cidx[cidx >= 0]] = d
        business = kind == BUSINESS
        has_credit = business & (g["credit"][np.maximum(cidx, 0)] >= 0) & ~g["blocked"][np.maximum(cidx, 0)]
        invoice = has_credit & (rs.uniform(n) < 0.9)
        pickup_u = rs.uniform(n)
        pickup = (kind == GUEST) | ((kind == PRIVATE) & (pickup_u < 0.4)) | (business & (pickup_u < 0.3))
        home = np.where(cidx >= 0, g["home_store"][np.maximum(cidx, 0)], 0)
        open_ids = net.warehouse_id[stores]
        fallback = open_ids[rs.integers(0, stores.size, n)]
        pickup_store = np.where(pickup, np.where(np.isin(home, open_ids), home, fallback), 0)
        hours = rs.choice(_HOUR_W, n)
        secs = hours * 3600 + rs.integers(0, 3600, n)
        order_ids = allocate_ids_by_company(ctx.state.counters, "sales_order", np.full(n, company))
        out_rows.append((company, n, kind, cidx, customer, invoice, pickup, pickup_store, secs, order_ids))
    for company, _n, kind, cidx, customer, invoice, pickup, pickup_store, secs, order_ids in out_rows:
        _create_orders(ctx, company, kind, cidx, customer, invoice, pickup, pickup_store, secs, order_ids)


def create_project_orders(
    ctx: Context, company: int, cidx: np.ndarray, address_ids: np.ndarray, addresses: dict, refs: list
) -> None:
    """Orders of won CRM projects: business orders on invoice, delivered to the project site."""
    _init(ctx)
    n = cidx.size
    g = ctx.state.group(cust.GROUP)
    customer = g["id"][cidx]
    invoice = (g["credit"][cidx] >= 0) & ~g["blocked"][cidx]
    rs = ctx.stream("orders.project", company)
    secs = 7 * 3600 + rs.integers(0, 10 * 3600, n)
    order_ids = allocate_ids_by_company(ctx.state.counters, "sales_order", np.full(n, company))
    _create_orders(
        ctx,
        company,
        np.full(n, BUSINESS, np.int32),
        cidx,
        customer,
        invoice,
        np.zeros(n, bool),
        np.zeros(n, np.int64),
        secs,
        order_ids,
        project={"address_id": address_ids, **addresses, "refs": refs},
    )


def _create_orders(
    ctx, company, kind, cidx, customer, invoice, pickup, pickup_store, secs, order_ids, project=None
) -> None:
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    cat = world.catalog
    g = ctx.state.group(cust.GROUP)
    rs = ctx.stream("orders.lines", company)
    n = order_ids.size
    order = np.argsort(secs, kind="stable")
    kind, cidx, customer, invoice, pickup, pickup_store, secs = (
        a[order] for a in (kind, cidx, customer, invoice, pickup, pickup_store, secs)
    )
    business = kind == BUSINESS
    numbers = document_number(
        "SO", COUNTRY_CODES[company - 1], day.year, ctx.state.counters.take(f"so:{company}:{day.year}", n)
    )
    ordered_at = local_instant(np.full(n, d), secs)
    # lines
    n_lines = np.minimum(np.where(business, rs.geometric(0.2, n), rs.geometric(0.4, n)), 30)
    total = int(n_lines.sum())
    o_of = np.repeat(np.arange(n), n_lines)
    line_no = (np.arange(total) - np.repeat(np.cumsum(n_lines) - n_lines, n_lines) + 1).astype(np.int32)
    active = (cat.launch <= d) & (cat.discontinued > d) & (current_prices(ctx.state, company) > 0)
    base_w = cat.popularity * season_factors(day)[cat.season] * active
    w_priv = np.cumsum(base_w * (1.3 - cat.business_share))
    w_biz = np.cumsum(base_w * (0.3 + cat.business_share))
    up = rs.uniform(total)
    lb = business[o_of]
    prod = np.minimum(
        np.where(
            lb,
            np.searchsorted(w_biz, up * w_biz[-1], side="right"),
            np.searchsorted(w_priv, up * w_priv[-1], side="right"),
        ),
        cat.size - 1,
    )
    qty = _quantities(rs, np.array(cat.uom)[prod], lb)
    price = current_prices(ctx.state, company)[prod] * 100
    country = COUNTRY_CODES[company - 1]
    vat_rate = np.where(cat.reduced_vat[prod], vat_units(country, True, d), vat_units(country, False, d))
    p_pct, p_id = active_discounts(world, company, day)
    cdisc = np.where(lb, customer_discount(ctx.seed, customer[o_of]), 0)
    pct = np.maximum(p_pct[prod], cdisc)
    promo = np.where(p_pct[prod] > cdisc, p_id[prod], 0)
    gross = line_amount(price, qty)
    disc = percent_of(gross, pct)
    amount = gross - disc
    _, vat = vat_from_gross(amount, vat_rate)
    line_ids = allocate_ids_by_company(ctx.state.counters, "sales_order_line", np.full(total, company))
    tot = np.bincount(o_of, weights=amount, minlength=n).astype(np.int64)
    tot_vat = np.bincount(o_of, weights=vat, minlength=n).astype(np.int64)
    # addresses: customer address at order time
    street = [None] * n
    house = [None] * n
    postal = [None] * n
    city = [None] * n
    has_c = np.nonzero(cidx >= 0)[0]
    if has_c.size:
        rendered = cust.render(world, g, cidx[has_c])
        for j, i in enumerate(has_c):
            if not pickup[i]:
                street[i], house[i] = rendered["street"][j], rendered["house_number"][j]
                postal[i], city[i] = rendered["postal_code"][j], rendered["city"][j]
    refs = _references(ctx.seed, order_ids, business, street)
    address_id = np.zeros(n, np.int64)
    if project is not None:
        address_id = np.asarray(project["address_id"], dtype=np.int64)[order]
        street = [project["street"][i] for i in order]
        house = [project["house_number"][i] for i in order]
        postal = [project["postal_code"][i] for i in order]
        city = [project["city"][i] for i in order]
        refs = [project["refs"][i] for i in order]
    status = np.where(invoice, "ORDERED", "PAID")
    ctx.out.add_rows(
        "erp.sales_order",
        {
            "sales_order_id": order_ids,
            "order_number": numbers,
            "order_type": "STANDARD",
            "channel": "WEBSHOP",
            "company_id": company_id(np.full(n, company)),
            "customer_id": customer,
            "order_date": np.full(n, d),
            "ordered_at": ordered_at,
            "delivery_method": np.where(pickup, "STORE_PICKUP", "HOME_DELIVERY").tolist(),
            "pickup_store_id": Masked(pickup_store, ~pickup),
            "delivery_address_id": Masked(address_id, address_id == 0),
            "delivery_street": street,
            "delivery_house_number": house,
            "delivery_postal_code": postal,
            "delivery_city": city,
            "delivery_country_code": [None if p else country for p in pickup],
            "payment_method": np.where(invoice, "INVOICE", "ONLINE").tolist(),
            "customer_reference": refs,
            "currency_code": COUNTRIES[country].currency,
            "total_amount": tot,
            "vat_amount": tot_vat,
            "status": status.tolist(),
            "created_on": ordered_at,
            "modified_on": ordered_at,
        },
    )
    ctx.out.add_rows(
        "erp.sales_order_line",
        {
            "sales_order_line_id": line_ids,
            "sales_order_id": order_ids[o_of],
            "line_number": line_no,
            "product_id": cat.product_id[prod],
            "quantity": qty,
            "unit_price": price,
            "discount_percent": pct,
            "discount_amount": disc,
            "line_amount": amount,
            "vat_rate": vat_rate,
            "vat_amount": vat,
            "promotion_id": Masked(promo, promo == 0),
            "quantity_shipped": np.zeros(total, np.int64),
            "quantity_cancelled": np.zeros(total, np.int64),
            "status": "OPEN",
            "created_on": ordered_at[o_of],
            "modified_on": ordered_at[o_of],
        },
    )
    dc = dc_slot_by_company(world)[company]
    pick = next_dc_day(country, d)
    cancel = rs.bernoulli(CANCEL_SHARE, n)
    cancel_day = np.where(
        cancel, d + (secs < 12 * 3600).astype(np.int32) * 0, 0
    )  # cancelled the same evening
    deadline = pick + np.array([BACKORDER_DAYS[int(k)] for k in kind])[o_of]
    ctx.state.append_rows(
        HDRS,
        {
            "id": order_ids,
            "company": np.full(n, company),
            "customer": customer,
            "kind": kind,
            "invoice": invoice,
            "pickup": pickup_store,
            "day": np.full(n, d, np.int32),
            "cancel_day": cancel_day.astype(np.int32),
            "return_planned": np.zeros(n, bool),
        },
    )
    ctx.state.append_rows(
        LINES,
        {
            "id": line_ids,
            "order": order_ids[o_of],
            "key": inv.keys(np.full(total, dc), prod),
            "qty": qty,
            "open": qty.copy(),
            "shipped": np.zeros(total, np.int64),
            "cancelled": np.zeros(total, np.int64),
            "price": price,
            "pct": pct,
            "vat_rate": vat_rate,
            "promo": promo,
            "pick_day": np.full(total, pick, np.int32),
            "deadline": deadline.astype(np.int32),
            "line_no": line_no,
            "invoice": np.zeros(total, np.int64),
        },
    )
    _add_backorder(ctx, inv.keys(np.full(total, dc), prod), qty)
    # cancellations before picking (same evening)
    if cancel.any():
        _cancel_orders(ctx, order_ids[cancel], ordered_at[cancel] + 1800 * US_PER_SECOND)


def _references(seed: int, ids: np.ndarray, business: np.ndarray, street: list) -> list:
    style = keyed_int(seed, "order.reference", 0, 5, ids)
    num = keyed_int(seed, "order.reference.num", 1000, 99999, ids)
    out = []
    for i in range(ids.size):
        if not business[i]:
            out.append(None)
            continue
        s = int(style[i])
        out.append(
            f"PO {int(num[i])}"
            if s == 0
            else f"Project {street[i] or 'site'}"
            if s == 1
            else f"{int(num[i])}"
            if s == 2
            else None
            if s == 3
            else f"Order {int(num[i]) % 1000}/{ids[i] % 97}"
        )
    return out


def _add_backorder(ctx: Context, keys: np.ndarray, qty: np.ndarray) -> None:
    g = inv.group(ctx)
    idx = inv.lookup(ctx, keys)
    ok = idx >= 0
    np.add.at(g["backorder"], idx[ok], qty[ok])


def _cancel_orders(ctx: Context, order_ids: np.ndarray, ts: np.ndarray) -> None:
    lines = ctx.state.group(LINES)
    m = np.isin(lines["order"], order_ids)
    if m.any():
        _add_backorder(ctx, lines["key"][m], -lines["open"][m])
        lines["cancelled"][m] += lines["open"][m]
        lines["open"][m] = 0
        lt = ts[index_of(order_ids, lines["order"][m])]
        _line_patch(ctx, np.nonzero(m)[0], lt)
    ctx.out.add_patches(
        "erp.sales_order",
        {
            "sales_order_id": order_ids,
            "status": "CANCELLED",
            "modified_on": ts,
            "is_deleted": np.zeros(order_ids.size, bool),
        },
    )


def _line_patch(ctx: Context, idx: np.ndarray, ts: np.ndarray) -> None:
    lines = ctx.state.group(LINES)
    shipped, cancelled, qty, open_ = (
        lines["shipped"][idx],
        lines["cancelled"][idx],
        lines["qty"][idx],
        lines["open"][idx],
    )
    status = np.where(
        cancelled >= qty,
        "CANCELLED",
        np.where(
            open_ == 0,
            "SHIPPED",
            np.where(
                shipped > 0,
                "PARTIALLY_SHIPPED",
                np.where(lines["pick_day"][idx] < ctx.ordinal, "BACKORDER", "OPEN"),
            ),
        ),
    )
    ctx.out.add_patches(
        "erp.sales_order_line",
        {
            "sales_order_line_id": lines["id"][idx],
            "quantity_shipped": shipped,
            "quantity_cancelled": cancelled,
            "status": status.tolist(),
            "modified_on": ts,
            "is_deleted": np.zeros(idx.size, bool),
        },
    )


# -- fulfilment --------------------------------------------------------------------------------------


def fulfil(ctx: Context) -> None:
    """Morning: pick and ship due lines in order sequence; cancel expired backorders."""
    _init(ctx)
    world, d = ctx.world, ctx.ordinal
    net, _cat = world.network, world.catalog
    lines, _hdr = ctx.state.group(LINES), ctx.state.group(HDRS)
    if not lines["id"].size:
        return
    due = np.nonzero((lines["open"] > 0) & (lines["pick_day"] <= d))[0]
    if due.size:
        # only on DC working days of the order's country
        slots = inv.slot_of(lines["key"][due])
        working = np.array([next_dc_day(net.country[int(s)], d - 1) == d for s in slots])
        due = due[working]
    if due.size:
        g = inv.group(ctx)
        idx = inv.lookup(ctx, lines["key"][due])
        o = np.lexsort((lines["id"][due], idx))
        alloc = np.zeros(due.size, np.int64)
        s_idx, s_due = idx[o], due[o]
        req = lines["open"][s_due]
        valid = s_idx >= 0
        cum = np.cumsum(np.where(valid, req, 0))
        starts = np.r_[0, np.nonzero(np.diff(s_idx))[0] + 1]
        base = np.repeat(cum[starts] - np.where(valid, req, 0)[starts], np.diff(np.r_[starts, s_idx.size]))
        before = cum - req - base
        avail = np.where(
            valid, np.maximum(g["on_hand"][np.maximum(s_idx, 0)] - g["reserved"][np.maximum(s_idx, 0)], 0), 0
        )
        got = np.where(valid, np.clip(avail - before, 0, req), 0)
        alloc[o] = got
        shipped_lines = due[alloc > 0]
        q = alloc[alloc > 0]
        if shipped_lines.size:
            _ship(ctx, shipped_lines, q)
        # lines left open: next DC day; pick_day stays (status BACKORDER)
    # cancel backorders past their deadline
    expired = np.nonzero((lines["open"] > 0) & (lines["deadline"] <= d))[0]
    if expired.size:
        _add_backorder(ctx, lines["key"][expired], -lines["open"][expired])
        lines["cancelled"][expired] += lines["open"][expired]
        lines["open"][expired] = 0
        _line_patch(ctx, expired, local_instant(np.full(expired.size, d), np.full(expired.size, 8 * 3600)))
        _order_status(
            ctx,
            np.unique(lines["order"][expired]),
            local_instant(np.full(1, d), np.full(1, 8 * 3600 + 60))[0],
        )
    _deliveries(ctx)
    _cleanup(ctx)


def _ship(ctx: Context, line_idx: np.ndarray, qty: np.ndarray) -> None:
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    net, cat = world.network, world.catalog
    lines, hdr = ctx.state.group(LINES), ctx.state.group(HDRS)
    g = inv.group(ctx)
    orders = lines["order"][line_idx]
    u_orders, inverse = np.unique(orders, return_inverse=True)
    hpos = index_of(hdr["id"], u_orders)
    company = hdr["company"][hpos]
    ship_ids = allocate_ids_by_company(ctx.state.counters, "shipment", company)
    numbers = []
    for c in company:
        numbers += document_number(
            "SH", COUNTRY_CODES[int(c) - 1], day.year, ctx.state.counters.take(f"sh:{int(c)}:{day.year}", 1)
        )
    ts = local_instant(
        np.full(u_orders.size, d),
        keyed_int(ctx.seed, "ship.time", 15 * 3600 + 1800, 18 * 3600 + 1800, ship_ids),
    )
    prods = inv.product_of(lines["key"][line_idx])
    pallet = np.zeros(u_orders.size, bool)
    np.logical_or.at(pallet, inverse, np.isin(np.array(cat.uom)[prods], ["PAL", "M2"]))
    pickup = hdr["pickup"][hpos] > 0
    parcel = np.where(keyed_unit(ctx.seed, "ship.carrier", ship_ids) < 0.5, "POSTNORD", "EUROPARCEL")
    carrier = np.where(pickup, "OWN", np.where(pallet, "FREIGHTLINE", parcel))
    tracking = [
        None if c == "OWN" else f"{c[:2]}{int(t):012d}"
        for c, t in zip(carrier, keyed_u64(ctx.seed, "ship.tracking", ship_ids) % 10**12)
    ]
    dc_slot = inv.slot_of(lines["key"][line_idx])
    dc_of_order = np.zeros(u_orders.size, np.int64)
    dc_of_order[inverse] = dc_slot
    ctx.out.add_rows(
        "erp.shipment",
        {
            "shipment_id": ship_ids,
            "shipment_number": numbers,
            "sales_order_id": u_orders,
            "warehouse_id": net.warehouse_id[dc_of_order],
            "shipped_on": np.full(u_orders.size, d),
            "carrier": carrier.tolist(),
            "tracking_number": tracking,
            "status": "SHIPPED",
            "created_on": ts,
            "modified_on": ts,
        },
    )
    sl_ids = allocate_ids_by_company(ctx.state.counters, "shipment_line", company[inverse])
    ctx.out.add_rows(
        "erp.shipment_line",
        {
            "shipment_line_id": sl_ids,
            "shipment_id": ship_ids[inverse],
            "sales_order_line_id": lines["id"][line_idx],
            "product_id": cat.product_id[prods],
            "quantity": qty,
            "created_on": ts[inverse],
            "modified_on": ts[inverse],
        },
    )
    idx = inv.lookup(ctx, lines["key"][line_idx])
    inv.move(ctx, idx, -qty, "SHIPMENT", ts[inverse], "SHIPMENT", ship_ids[inverse])
    np.subtract.at(g["backorder"], idx, qty)
    lines["open"][line_idx] -= qty
    lines["shipped"][line_idx] += qty
    _line_patch(ctx, line_idx, ts[inverse] + US_PER_SECOND)
    # delivery schedule
    work_days = keyed_int(ctx.seed, "ship.transit", 1, 4, ship_ids)
    deliver = np.array(
        [_add_working_days(net.country[int(s)], d, int(w)) for s, w in zip(dc_of_order, work_days)],
        dtype=np.int32,
    )
    collect = d + 1 + keyed_int(ctx.seed, "ship.collect", 0, 6, ship_ids)
    ctx.state.append_rows(
        SHIPS,
        {
            "id": ship_ids,
            "order": u_orders,
            "deliver_day": np.where(pickup, collect, deliver).astype(np.int32),
            "pickup": pickup,
            "ready_day": np.where(pickup, d + 1, 0).astype(np.int32),
        },
    )
    # invoice per shipment
    billing.invoice_shipments(ctx, ship_ids, u_orders, hpos, inverse, line_idx, qty, ts)
    _order_status(ctx, u_orders, int(ts.max()) + 2 * US_PER_SECOND)


def _add_working_days(country: str, day: int, n: int) -> int:
    from brick_and_batch.core.calendar import is_working_day

    d = day
    while n > 0:
        d += 1
        if is_working_day(country, dt.date.fromordinal(d)):
            n -= 1
    return d


def _deliveries(ctx: Context) -> None:
    d = ctx.ordinal
    ships = ctx.state.group(SHIPS)
    if not ships["id"].size:
        return
    ready = (ships["ready_day"] == d) & (ships["deliver_day"] > d)
    done = ships["deliver_day"] == d
    touched = ready | done
    if not touched.any():
        return
    ids = ships["id"][touched]
    is_done = done[touched]
    pickup = ships["pickup"][touched]
    status = np.where(is_done, np.where(pickup, "COLLECTED", "DELIVERED"), "READY_FOR_PICKUP")
    ts = local_instant(
        np.full(ids.size, d), keyed_int(ctx.seed, "ship.delivered.time", 10 * 3600, 18 * 3600, ids)
    )
    ctx.out.add_patches(
        "erp.shipment",
        {
            "shipment_id": ids,
            "delivered_on": Masked(np.full(ids.size, d), ~is_done),
            "status": status.tolist(),
            "modified_on": ts,
            "is_deleted": np.zeros(ids.size, bool),
        },
    )
    delivered_orders = np.unique(ships["order"][done])
    if delivered_orders.size:
        _order_status(ctx, delivered_orders, int(ts.max()) + US_PER_SECOND)
        _plan_returns(ctx, delivered_orders)


def _order_status(ctx: Context, order_ids: np.ndarray, ts: int) -> None:
    lines, hdr, ships = ctx.state.group(LINES), ctx.state.group(HDRS), ctx.state.group(SHIPS)
    d = ctx.ordinal
    hpos = index_of(hdr["id"], order_ids)
    m = np.isin(lines["order"], order_ids)
    li = index_of(order_ids, lines["order"][m])
    n = order_ids.size
    open_ = np.zeros(n, np.int64)
    shipped = np.zeros(n, np.int64)
    np.add.at(open_, li, lines["open"][m])
    np.add.at(shipped, li, lines["shipped"][m])
    sm = np.isin(ships["order"], order_ids)
    si = index_of(order_ids, ships["order"][sm])
    undelivered = np.zeros(n, bool)
    np.logical_or.at(undelivered, si, ships["deliver_day"][sm] > d)
    invoice = hdr["invoice"][hpos]
    status = np.where(
        shipped == 0,
        np.where(open_ == 0, "CANCELLED", np.where(invoice, "ORDERED", "PAID")),
        np.where(
            open_ > 0,
            "PARTIALLY_DELIVERED",
            np.where(undelivered, "SHIPPED", np.where(invoice, "INVOICED", "DELIVERED")),
        ),
    )
    ctx.out.add_patches(
        "erp.sales_order",
        {
            "sales_order_id": order_ids,
            "status": status.tolist(),
            "modified_on": np.full(n, ts),
            "is_deleted": np.zeros(n, bool),
        },
    )


def _cleanup(ctx: Context) -> None:
    d = ctx.ordinal
    lines, hdr, ships = ctx.state.group(LINES), ctx.state.group(HDRS), ctx.state.group(SHIPS)
    done_lines = lines["open"] == 0
    old_ship = ships["deliver_day"] < d - 1
    if old_ship.any():
        ctx.state.set_group(SHIPS, {k: v[~old_ship] for k, v in ships.items()})
        ships = ctx.state.group(SHIPS)
    if done_lines.any():
        keep_orders = np.unique(np.concatenate([lines["order"][~done_lines], ships["order"]]))
        ctx.state.set_group(
            LINES, {k: v[~done_lines | np.isin(lines["order"], ships["order"])] for k, v in lines.items()}
        )
        keep_h = np.isin(hdr["id"], keep_orders) | (hdr["day"] >= d - 1)
        ctx.state.set_group(HDRS, {k: v[keep_h] for k, v in hdr.items()})


# -- returns -------------------------------------------------------------------------------------------


def _plan_returns(ctx: Context, order_ids: np.ndarray) -> None:
    """Decide at delivery whether (part of) an order comes back; keep the line details."""
    hdr, lines = ctx.state.group(HDRS), ctx.state.group(LINES)
    hpos = index_of(hdr["id"], order_ids)
    fresh = ~hdr["return_planned"][hpos]
    order_ids, hpos = order_ids[fresh], hpos[fresh]
    hdr["return_planned"][hpos] = True
    kind = hdr["kind"][hpos]
    share = np.array([RETURN_SHARE[int(k)] for k in kind])
    ret = keyed_unit(ctx.seed, "orders.return", order_ids) < share
    if not ret.any():
        return
    order_ids, hpos = order_ids[ret], hpos[ret]
    cand = np.nonzero(np.isin(lines["order"], order_ids) & (lines["shipped"] > 0) & (lines["invoice"] > 0))[0]
    if not cand.size:
        return
    # one line per order (the one with the highest keyed draw), all or part of the shipped quantity
    pick_u = keyed_unit(ctx.seed, "orders.return.line", lines["id"][cand])
    o = np.lexsort((-pick_u, lines["order"][cand]))
    first = np.r_[True, np.diff(lines["order"][cand][o]) != 0]
    chosen = cand[o][first]
    shipped = lines["shipped"][chosen]
    units = np.maximum(shipped // 1000, 1)
    partial = keyed_unit(ctx.seed, "orders.return.qty", lines["id"][chosen]) < 0.3
    qty = np.where(partial & (units > 1), np.maximum(units // 2, 1) * 1000, shipped)
    hp = index_of(hdr["id"], lines["order"][chosen])
    day = ctx.ordinal + keyed_int(ctx.seed, "orders.return.day", 2, 15, lines["id"][chosen])
    z = np.zeros(chosen.size, np.int64)
    ctx.state.append_rows(
        RETURNS,
        {
            "order": lines["order"][chosen],
            "line": lines["id"][chosen],
            "key": lines["key"][chosen],
            "qty": qty,
            "price": lines["price"][chosen],
            "pct": lines["pct"][chosen],
            "vat_rate": lines["vat_rate"][chosen],
            "company": hdr["company"][hp],
            "customer": hdr["customer"][hp],
            "orig_invoice": lines["invoice"][chosen],
            "day": day.astype(np.int32),
            "recv_day": np.zeros(chosen.size, np.int32),
            "ret_order": z,
            "ret_line": z.copy(),
        },
    )


def returns(ctx: Context) -> None:
    """Return orders requested today; goods received at the DC 3-7 days later and credited."""
    _init(ctx)
    d = ctx.ordinal
    rets = ctx.state.group(RETURNS)
    if not rets["order"].size:
        return
    due = rets["day"] == d
    if due.any():
        billing.create_return_orders(ctx, np.unique(rets["order"][due]))
    billing.receive_returns(ctx)
    rets = ctx.state.group(RETURNS)
    keep = (rets["day"] > d) | (rets["recv_day"] > d)
    ctx.state.set_group(RETURNS, {k: v[keep] for k, v in rets.items()})
