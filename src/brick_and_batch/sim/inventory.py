"""Inventory state, replenishment rules and the stock-movement ledger.

Stock is kept per (warehouse, product) pair in sorted sparse arrays (``key = warehouse slot <<
20 | product index``). Pairs exist for every open warehouse and active product (big-box stores
carry the full range); the replenishment rule of a pair holds its min/max levels. All stock
changes go through :func:`move`, which updates the state and buffers ledger rows, so the ledger
always sums to the stock on hand.
"""

from __future__ import annotations

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, rank_in_group
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.costs import standard_cost
from brick_and_batch.world.world import World

GROUP = "inv"
SHIFT = np.int64(20)
MASK = np.int64((1 << 20) - 1)
STORE_LEAD_DAYS = 7  # store pairs appear 7 days before launch
DC_LEAD_DAYS = 21  # DC pairs appear 21 days before launch
STORE_FILL_DAYS = 14  # new stores get their pairs 14 days before opening
LINES_PER_RECEIPT = 2.85
WEBSHOP_UPLIFT = 1.2
_QTY_AVG = {
    "PCE": 2.0,
    "PACK": 2.0,
    "ROLL": 1.8,
    "BAG": 3.0,
    "KG": 3.0,
    "L": 3.0,
    "M": 4.5,
    "M2": 10.0,
    "PAL": 1.0,
}


def keys(slots, products) -> np.ndarray:
    return (np.asarray(slots, dtype=np.int64) << SHIFT) | np.asarray(products, dtype=np.int64)


def slot_of(k: np.ndarray) -> np.ndarray:
    return k >> SHIFT


def product_of(k: np.ndarray) -> np.ndarray:
    return k & MASK


def _empty() -> dict[str, np.ndarray]:
    z = np.zeros(0, np.int64)
    return {
        "key": z,
        "on_hand": z,
        "in_transit": z,
        "on_order": z,
        "reserved": z,
        "backorder": z,
        "min": z,
        "max": z,
        "rule": z,
        "last_count": np.zeros(0, np.int32),
    }


def group(ctx: Context) -> dict[str, np.ndarray]:
    g = ctx.state.group(GROUP)
    if not g:
        ctx.state.set_group(GROUP, _empty())
        g = ctx.state.group(GROUP)
    return g


def lookup(ctx: Context, k: np.ndarray) -> np.ndarray:
    """Index of each key in the pair arrays, -1 when missing."""
    g = group(ctx)
    if not g["key"].size:
        return np.full(k.size, -1, dtype=np.int64)
    pos = np.searchsorted(g["key"], k)
    pos_c = np.minimum(pos, g["key"].size - 1)
    return np.where(g["key"][pos_c] == k, pos_c, -1)


# -- expected demand and rules ---------------------------------------------------------------------


def product_shares(world: World) -> np.ndarray:
    """Expected share of POS lines per product (season-neutral)."""
    cache = world.__dict__.setdefault("_shares", None)
    if cache is None:
        cat = world.catalog
        w = cat.popularity * (0.66 * (1.3 - cat.business_share) + 0.34 * (0.3 + cat.business_share))
        cache = w / w.sum() * cat.size  # relative to the average product
        world.__dict__["_shares"] = cache
    return cache


def qty_avg(world: World) -> np.ndarray:
    cache = world.__dict__.get("_qty_avg")
    if cache is None:
        cache = np.array([_QTY_AVG.get(u, 2.0) for u in world.catalog.uom])
        world.__dict__["_qty_avg"] = cache
    return cache


def store_demand(world: World, slot: int, products: np.ndarray) -> np.ndarray:
    """Expected sales units per day of products at a store."""
    from brick_and_batch.sim.pos import RECEIPTS_PER_STORE_DAY

    net = world.network
    active = max(world.catalog.size * 0.39, 1.0)  # about 39% of the universe is active at a time
    lines = RECEIPTS_PER_STORE_DAY * world.config.scale_factor * net.traffic[slot] * LINES_PER_RECEIPT
    return lines * product_shares(world)[products] / active * qty_avg(world)[products]


def dc_demand(world: World, slot: int, products: np.ndarray, day: int) -> np.ndarray:
    net = world.network
    stores = np.nonzero((net.company == net.company[slot]) & ~net.is_dc & net.open_mask(day + 30))[0]
    total = np.zeros(products.size)
    for s in stores:
        total += store_demand(world, int(s), products)
    return total * WEBSHOP_UPLIFT


def rules_for(world: World, slot: int, products: np.ndarray, day: int) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) in milli-units."""
    cat = world.catalog
    if world.network.is_dc[slot]:
        dem = dc_demand(world, slot, products, day)
        lead = np.array([sum(s["lead_time_days"]) / 2 for s in cat.supplier_info])[cat.supplier[products]]
        mn = np.ceil(np.maximum(dem * (lead + 7), 1))
        mx = mn + np.ceil(np.maximum(dem * 28, 1))
        factor = np.maximum(cat.purchase_factor[products], 1)
        mx = np.maximum(np.ceil(mx / factor) * factor, mn + factor)
    else:
        dem = store_demand(world, slot, products)
        typical = np.ceil(qty_avg(world)[products] * 1.5)  # cover a typical (business) purchase
        mn = np.ceil(np.maximum(dem * 4, typical))
        mx = mn + np.ceil(np.maximum(dem * 10, typical))
    return (mn * 1000).astype(np.int64), (mx * 1000).astype(np.int64)


# -- ledger --------------------------------------------------------------------------------------


def move(
    ctx: Context,
    idx: np.ndarray,
    qty: np.ndarray,
    movement_type: str,
    created: np.ndarray,
    reference_type: str | None = None,
    reference_id: np.ndarray | None = None,
) -> None:
    """Apply signed quantities (milli-units) to pairs and buffer ledger rows."""
    idx = np.asarray(idx, dtype=np.int64)
    qty = np.asarray(qty, dtype=np.int64)
    keep = qty != 0
    if not keep.any():
        return
    idx, qty, created = idx[keep], qty[keep], np.asarray(created)[keep]
    ref = None if reference_id is None else np.asarray(reference_id)[keep]
    g = group(ctx)
    np.add.at(g["on_hand"], idx, qty)
    buf = ctx.scratch.setdefault("ledger", [])
    buf.append((g["key"][idx].copy(), qty, movement_type, created, reference_type, ref))


def flush_ledger(ctx: Context) -> None:
    buf = ctx.scratch.pop("ledger", [])
    if not buf:
        return
    world = ctx.world
    net = world.network
    k = np.concatenate([b[0] for b in buf])
    qty = np.concatenate([b[1] for b in buf])
    created = np.concatenate([b[3] for b in buf])
    mtype = np.concatenate([np.full(b[0].size, b[2], dtype=object) for b in buf])
    rtype = np.concatenate([np.full(b[0].size, b[4], dtype=object) for b in buf])
    ref = np.concatenate([b[5] if b[5] is not None else np.zeros(b[0].size, np.int64) for b in buf])
    slots = slot_of(k)
    prods = product_of(k)
    company = net.company[slots]
    unit_cost = np.zeros(k.size, np.int64)
    for c in np.unique(company):
        m = company == c
        unit_cost[m] = standard_cost(ctx.state, int(c))[prods[m]]
    ids = allocate_ids_by_company(ctx.state.counters, "stock_movement", company)
    from brick_and_batch.sim.frame import Masked

    ctx.out.add_rows(
        "erp.stock_movement",
        {
            "stock_movement_id": ids,
            "warehouse_id": net.warehouse_id[slots],
            "product_id": world.catalog.product_id[prods],
            "movement_type": mtype.tolist(),
            "movement_date": np.full(k.size, ctx.ordinal),
            "quantity": qty,
            "unit_cost": unit_cost,
            "reference_type": rtype.tolist(),
            "reference_id": Masked(ref, ref == 0),
            "created_on": created,
            "modified_on": created,
        },
    )


# -- pairs -------------------------------------------------------------------------------------------


def _add_pairs(ctx: Context, slots: np.ndarray, products: np.ndarray, opening: bool) -> None:
    if not slots.size:
        return
    world = ctx.world
    net = world.network
    g = group(ctx)
    new_keys = keys(slots, products)
    exists = lookup(ctx, new_keys) >= 0
    slots, products, new_keys = slots[~exists], products[~exists], new_keys[~exists]
    if not slots.size:
        return
    mn = np.zeros(slots.size, np.int64)
    mx = np.zeros(slots.size, np.int64)
    for s in np.unique(slots):
        m = slots == s
        mn[m], mx[m] = rules_for(world, int(s), products[m], ctx.ordinal)
    company = net.company[slots]
    rule_ids = allocate_ids_by_company(ctx.state.counters, "replenishment_rule", company)
    created = (
        local_instant(np.full(slots.size, ctx.ordinal), np.full(slots.size, 5 * 3600))
        if not opening
        else local_instant(np.full(slots.size, ctx.ordinal - 1), np.full(slots.size, 22 * 3600))
    )
    created = created + (rank_in_group(company) % 1000) * 1000
    ctx.out.add_rows(
        "erp.replenishment_rule",
        {
            "replenishment_rule_id": rule_ids,
            "warehouse_id": net.warehouse_id[slots],
            "product_id": world.catalog.product_id[products],
            "min_quantity": mn,
            "max_quantity": mx,
            "created_on": created,
            "modified_on": created,
        },
    )
    n = slots.size
    add = {
        "key": new_keys,
        "on_hand": np.zeros(n, np.int64),
        "in_transit": np.zeros(n, np.int64),
        "on_order": np.zeros(n, np.int64),
        "reserved": np.zeros(n, np.int64),
        "backorder": np.zeros(n, np.int64),
        "min": mn,
        "max": mx,
        "rule": rule_ids,
        "last_count": np.full(n, ctx.ordinal, np.int32),
    }
    # insert into the sorted arrays (no full re-sort)
    order = np.argsort(add["key"], kind="stable")
    add = {c: v[order] for c, v in add.items()}
    pos = np.searchsorted(g["key"], add["key"])
    ctx.state.set_group(GROUP, {c: np.insert(g[c], pos, add[c].astype(g[c].dtype)) for c in g})
    if opening:
        launched = world.catalog.launch[products] <= ctx.ordinal
        # opening stock: a keyed level above the reorder point, up to max (whole units)
        u = keyed_unit(ctx.seed, "inventory.opening", new_keys)
        span_units = np.maximum((mx - mn) // 1000, 1)
        qty = mn + 1000 + np.floor(u * span_units).astype(np.int64) * 1000
        qty = np.where(launched, np.minimum(qty, np.maximum(mx, mn + 1000)), 0)
        idx = lookup(ctx, new_keys)
        ts = local_instant(np.full(n, ctx.ordinal), np.full(n, 0)) - US_PER_SECOND
        move(ctx, idx, qty, "OPENING", ts)


def _remove_pairs(ctx: Context, remove: np.ndarray, reason_time: np.ndarray) -> None:
    """Write off remaining stock, soft-delete rules and drop pairs (boolean mask over pairs)."""
    g = group(ctx)
    idx = np.nonzero(remove)[0]
    if not idx.size:
        return
    move(
        ctx,
        idx,
        -g["on_hand"][idx],
        "WRITE_OFF",
        reason_time[idx] if reason_time.size == remove.size else reason_time,
    )
    ctx.scratch.setdefault("rule_deletes", []).append(
        (g["rule"][idx].copy(), g["min"][idx].copy(), g["max"][idx].copy())
    )
    # ledger entries reference keys, so dropping the pair rows after buffering is safe
    keep = ~remove
    ctx.state.set_group(GROUP, {c: v[keep] for c, v in g.items()})


def _emit_rule_deletes(ctx: Context) -> None:
    parts = ctx.scratch.pop("rule_deletes", [])
    if not parts:
        return
    rid = np.concatenate([p[0] for p in parts])
    ts = local_instant(np.full(rid.size, ctx.ordinal), np.full(rid.size, 6 * 3600))
    ctx.out.add_patches(
        "erp.replenishment_rule",
        {
            "replenishment_rule_id": rid,
            "modified_on": ts,
            "is_deleted": np.ones(rid.size, dtype=bool),
        },
    )


def maintain_pairs(ctx: Context) -> None:
    """Morning: create pairs for new products and stores; write off discontinued and closed."""
    world, d = ctx.world, ctx.ordinal
    cat, net = world.catalog, world.network
    first = "inv_through" not in ctx.state.meta
    done = ctx.state.meta.get("inv_through", d - 1)
    dcs = np.nonzero(net.is_dc)[0]
    stores = np.nonzero(~net.is_dc)[0]
    active_prod = cat.discontinued > d
    if first:
        prod_dc = np.nonzero(active_prod & (cat.launch - DC_LEAD_DAYS <= d))[0]
        prod_st = np.nonzero(active_prod & (cat.launch - STORE_LEAD_DAYS <= d))[0]
        ctx.state.meta["inv_added_through"] = d
        open_dcs = dcs[net.opened[dcs] <= d]
        open_st = stores[(net.opened[stores] - STORE_FILL_DAYS <= d) & (net.closed[stores] > d)]
        _add_pairs(ctx, np.repeat(open_dcs, prod_dc.size), np.tile(prod_dc, open_dcs.size), True)
        _add_pairs(ctx, np.repeat(open_st, prod_st.size), np.tile(prod_st, open_st.size), True)
    elif ctx.day.isoweekday() == 1:
        # weekly: assortment for products launching in the coming week (lead time counted from Monday)
        added = ctx.state.meta.get("inv_added_through", done)
        horizon = d + 6
        new_dc = np.nonzero(
            active_prod & (cat.launch - DC_LEAD_DAYS > added) & (cat.launch - DC_LEAD_DAYS <= horizon)
        )[0]
        new_st = np.nonzero(
            active_prod & (cat.launch - STORE_LEAD_DAYS > added) & (cat.launch - STORE_LEAD_DAYS <= horizon)
        )[0]
        ctx.state.meta["inv_added_through"] = horizon
        open_dcs = dcs[net.open_mask(d)[dcs]]
        open_st = stores[(net.opened[stores] - STORE_FILL_DAYS <= d) & (net.closed[stores] > d)]
        _add_pairs(ctx, np.repeat(open_dcs, new_dc.size), np.tile(new_dc, open_dcs.size), False)
        _add_pairs(ctx, np.repeat(open_st, new_st.size), np.tile(new_st, open_st.size), False)
    if not first:
        filling = stores[net.opened[stores] - STORE_FILL_DAYS == d]
        if filling.size:
            # also the products the weekly run already added elsewhere for the rest of the week
            through = max(d, ctx.state.meta.get("inv_added_through", d))
            prods = np.nonzero(active_prod & (cat.launch - STORE_LEAD_DAYS <= through))[0]
            _add_pairs(ctx, np.repeat(filling, prods.size), np.tile(prods, filling.size), False)
    # weekly write-offs (Mondays): discontinued products and closed stores
    g = group(ctx)
    if g["key"].size and (first or ctx.day.isoweekday() == 1):
        slots, prods = slot_of(g["key"]), product_of(g["key"])
        gone = (cat.discontinued[prods] <= d) | (net.closed[slots] <= d)
        # keep a pair until nothing is in flight (transfers, reservations, backorders, open POs)
        settled = (g["in_transit"] == 0) & (g["reserved"] == 0) & (g["backorder"] <= 0) & (g["on_order"] == 0)
        remove = gone & settled
        if remove.any():
            ts = local_instant(np.full(remove.size, d), np.full(remove.size, 6 * 3600))
            _remove_pairs(ctx, remove, ts)
    ctx.state.meta["inv_through"] = d


def end_of_day(ctx: Context) -> None:
    _emit_rule_deletes(ctx)
    flush_ledger(ctx)


def cut_to_stock(
    ctx: Context, slots: np.ndarray, products: np.ndarray, qty: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Allowed quantity per line given stock on hand, serving lines in ``order``.

    Returns (allowed qty, pair index or -1)."""
    idx = lookup(ctx, keys(slots, products))
    g = group(ctx)
    allowed = np.zeros(qty.size, np.int64)
    has = idx >= 0
    if not has.any():
        return allowed, idx
    sel = np.nonzero(has)[0]
    o = np.lexsort((order[sel], idx[sel]))
    s = sel[o]
    pi = idx[s]
    q = qty[s]
    cum = np.cumsum(q)
    starts = np.r_[0, np.nonzero(np.diff(pi))[0] + 1]
    base = np.repeat(cum[starts] - q[starts], np.diff(np.r_[starts, s.size]))
    before = cum - q - base
    avail = np.maximum(g["on_hand"][pi], 0)
    allowed[s] = np.clip(avail - before, 0, q)
    return allowed, idx
