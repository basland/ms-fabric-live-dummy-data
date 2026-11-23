"""Stock counts with hidden shrinkage.

Stores count one subcategory on Tuesdays and Thursdays, DCs one subcategory every working day,
and DCs count their full stock on the last working day of the year. The difference between
book and counted quantity comes from shrinkage (0.2-3% a year depending on the subcategory, a
third of that in DCs) since the last count plus occasional miscounts; it is posted as a count
adjustment so the book stock equals the counted stock.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.calendar import is_working_day, opening_hours
from brick_and_batch.core.clock import local_instant
from brick_and_batch.core.ids import allocate_ids_by_company
from brick_and_batch.core.rng import Streams, keyed_int, keyed_unit
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked

MISCOUNT_SHARE = 0.02


def _last_working_day_of_year(country: str, year: int) -> int:
    d = dt.date(year, 12, 31)
    while not is_working_day(country, d):
        d -= dt.timedelta(days=1)
    return d.toordinal()


def _subcategory_index(world) -> np.ndarray:
    cache = world.__dict__.get("_subcat_index")
    if cache is None:
        cache = np.searchsorted(np.array(world.catalog.subcategories), world.catalog.subcategory)
        world.__dict__["_subcat_index"] = cache
    return cache


def daily(ctx: Context) -> None:
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    net, cat = world.network, world.catalog
    g = inv.group(ctx)
    if not g["key"].size:
        return
    prods = inv.product_of(g["key"])
    subcats = np.array(cat.subcategories)
    n_sub = subcats.size
    # which warehouses count what today: (slot -> subcategory index or -1 for full)
    plan: dict[int, int] = {}
    for s in np.nonzero(net.open_mask(d))[0]:
        s = int(s)
        country = net.country[s]
        if not net.open_mask(d)[s]:
            continue
        if net.is_dc[s]:
            if d == _last_working_day_of_year(country, day.year):
                plan[s] = -1
            elif is_working_day(country, day):
                plan[s] = int(keyed_int(ctx.seed, "count.dc.subcat", 0, n_sub, net.warehouse_id[s], d)[0])
        elif day.isoweekday() in (2, 4) and opening_hours(country, day) is not None:
            plan[s] = int(keyed_int(ctx.seed, "count.store.subcat", 0, n_sub, net.warehouse_id[s], d)[0])
    if not plan:
        return
    # pairs are sorted by (warehouse slot, product): take each planned warehouse's slice
    sub_index = _subcategory_index(ctx.world)
    parts = []
    for slot, target in sorted(plan.items()):
        lo = np.searchsorted(g["key"], np.int64(slot) << np.int64(20))
        hi = np.searchsorted(g["key"], np.int64(slot + 1) << np.int64(20))
        if hi <= lo:
            continue
        rng_idx = np.arange(lo, hi)
        p = prods[lo:hi]
        keep = cat.launch[p] <= d
        if target != -1:
            keep &= sub_index[p] == target
        parts.append(rng_idx[keep])
    idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    if not idx.size:
        return
    slots = inv.slot_of(g["key"][idx])
    book = g["on_hand"][idx]
    days_since = np.maximum(d - g["last_count"][idx], 0)
    rate = 0.002 + 0.028 * keyed_unit(ctx.seed, "shrink.rate", cat.subcategory[prods[idx]])
    rate = np.where(net.is_dc[slots], rate / 3, rate)
    lam = np.maximum(book, 0) / 1000 * rate * days_since / 365
    # one stream per warehouse: draws grouped by warehouse, then put back in row order
    order = np.argsort(slots, kind="stable")
    keys, sizes = np.unique(slots[order], return_counts=True)
    rs = Streams(ctx.seed, "count.shrink", net.warehouse_id[keys], d).sized(sizes)
    drawn_loss, odd, up = (
        rs.poisson(lam[order], idx.size),
        rs.bernoulli(MISCOUNT_SHARE, idx.size),
        rs.bernoulli(0.5, idx.size),
    )
    pois, is_odd, is_up = (np.empty_like(x) for x in (drawn_loss, odd, up))
    pois[order], is_odd[order], is_up[order] = drawn_loss, odd, up
    loss = np.minimum(pois * 1000, np.maximum(book, 0))
    miscount = np.where(is_odd, np.where(is_up, 1000, -1000), 0)
    # stock already picked for transfers is not counted away
    counted_qty = np.maximum(book - loss + miscount, np.maximum(g["reserved"][idx], 0))
    diff = counted_qty - book
    # documents: one count per warehouse
    c_slots, inverse = np.unique(slots, return_inverse=True)
    company = net.company[c_slots]
    count_ids = allocate_ids_by_company(ctx.state.counters, "stock_count", company)
    numbers = [f"SC-{net.code[s]}-{day:%y%m%d}" for s in c_slots]
    full = np.array([plan[int(s)] == -1 for s in c_slots])
    sub_ids = cat.category_id(np.array([subcats[max(plan[int(s)], 0)] for s in c_slots]))
    ts = (
        local_instant(np.full(c_slots.size, d), np.full(c_slots.size, 5 * 3600))
        + keyed_int(ctx.seed, "count.time", 0, 3000, count_ids) * 1_000_000
    )
    ctx.out.add_rows(
        "erp.stock_count",
        {
            "stock_count_id": count_ids,
            "count_number": numbers,
            "warehouse_id": net.warehouse_id[c_slots],
            "count_date": np.full(c_slots.size, d),
            "count_type": np.where(full, "FULL", "CYCLE").tolist(),
            "product_category_id": Masked(sub_ids, full),
            "created_on": ts,
            "modified_on": ts,
        },
    )
    line_ids = allocate_ids_by_company(ctx.state.counters, "stock_count_line", company[inverse])
    ctx.out.add_rows(
        "erp.stock_count_line",
        {
            "stock_count_line_id": line_ids,
            "stock_count_id": count_ids[inverse],
            "product_id": cat.product_id[prods[idx]],
            "book_quantity": book,
            "counted_quantity": counted_qty,
            "difference_quantity": diff,
            "created_on": ts[inverse],
            "modified_on": ts[inverse],
        },
    )
    inv.move(ctx, idx, diff, "COUNT_ADJUSTMENT", ts[inverse] + 300_000_000, "STOCK_COUNT", count_ids[inverse])
    g["last_count"][idx] = d
