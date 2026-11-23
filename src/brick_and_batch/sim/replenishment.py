"""DC -> store replenishment transfers.

Every night each open store reviews its stock position (on hand + in transit) against the
min/max rule and requests up to max from its country DC. When the DC is short, requests are
served in a deterministic store priority. Transfers ship the next DC working day in the morning
and are received the same day (60%) or the day after.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.calendar import is_holiday, opening_hours
from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, document_number, rank_in_group
from brick_and_batch.core.rng import keyed_u64
from brick_and_batch.sim import inventory as inv
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.master import company_id
from brick_and_batch.world.geo import COUNTRY_CODES
from brick_and_batch.world.network import CLEARANCE_DAYS

HDR, LINES = "to_hdr", "to_lines"


def dc_slot_by_company(world) -> dict[int, int]:
    net = world.network
    return {int(net.company[s]): int(s) for s in np.nonzero(net.is_dc)[0]}


def next_dc_day(country: str, day: int) -> int:
    """Next DC working day after ``day`` (Monday-Saturday, not a public holiday)."""
    d = day + 1
    while True:
        date = dt.date.fromordinal(d)
        if date.isoweekday() <= 6 and not is_holiday(country, date):
            return d
        d += 1


def next_store_day(country: str, day: int) -> int:
    """``day`` itself when the store is open, otherwise the next opening day."""
    d = day
    while opening_hours(country, dt.date.fromordinal(d)) is None:
        d += 1
    return d


def _groups(ctx: Context):
    if not ctx.state.group(HDR):
        z = np.zeros(0, np.int64)
        ctx.state.set_group(HDR, {"id": z, "ship": np.zeros(0, np.int32), "recv": np.zeros(0, np.int32)})
        ctx.state.set_group(
            LINES,
            {
                "to": z,
                "store_key": z,
                "dc_key": z,
                "qty": z,
                "ship": np.zeros(0, np.int32),
                "recv": np.zeros(0, np.int32),
            },
        )
    return ctx.state.group(HDR), ctx.state.group(LINES)


def ship_and_receive(ctx: Context) -> None:
    hdr, lines = _groups(ctx)
    d = ctx.ordinal
    if not hdr["id"].size:
        return
    g = inv.group(ctx)
    # shipping
    ship = lines["ship"] == d
    if ship.any():
        dc_idx = inv.lookup(ctx, lines["dc_key"][ship])
        ok = dc_idx >= 0
        q = lines["qty"][ship]
        ts = local_instant(np.full(q.size, d), np.full(q.size, 6 * 3600 + 900))
        np.subtract.at(g["reserved"], dc_idx[ok], q[ok])
        inv.move(ctx, dc_idx[ok], -q[ok], "TRANSFER_OUT", ts[ok], "TRANSFER", lines["to"][ship][ok])
    # receiving
    recv = lines["recv"] == d
    if recv.any():
        st_idx = inv.lookup(ctx, lines["store_key"][recv])
        ok = st_idx >= 0
        q = lines["qty"][recv]
        ts = local_instant(np.full(q.size, d), np.full(q.size, 13 * 3600))
        np.subtract.at(g["in_transit"], st_idx[ok], q[ok])
        inv.move(ctx, st_idx[ok], q[ok], "TRANSFER_IN", ts[ok], "TRANSFER", lines["to"][recv][ok])
    # header patches
    touched = (hdr["ship"] == d) | (hdr["recv"] == d)
    if touched.any():
        ids = hdr["id"][touched]
        received = hdr["recv"][touched] == d
        ts = local_instant(np.full(ids.size, d), np.where(received, 13 * 3600 + 60, 6 * 3600 + 960))
        ctx.out.add_patches(
            "erp.transfer_order",
            {
                "transfer_order_id": ids,
                "shipped_on": hdr["ship"][touched],
                "received_on": Masked(hdr["recv"][touched], ~received),
                "status": np.where(received, "RECEIVED", "SHIPPED").tolist(),
                "modified_on": ts,
                "is_deleted": np.zeros(ids.size, dtype=bool),
            },
        )
    done_l = lines["recv"] <= d
    if done_l.any():
        ctx.state.set_group(LINES, {k: v[~done_l] for k, v in lines.items()})
    done_h = hdr["recv"] <= d
    if done_h.any():
        ctx.state.set_group(HDR, {k: v[~done_h] for k, v in hdr.items()})


def review(ctx: Context) -> None:
    """Nightly store review: create transfer orders from the DC."""
    world, d = ctx.world, ctx.ordinal
    net, cat = world.network, world.catalog
    g = inv.group(ctx)
    if not g["key"].size:
        return
    slots = inv.slot_of(g["key"])
    prods = inv.product_of(g["key"])
    is_store = ~net.is_dc[slots]
    # a closing store is no longer replenished once its clearance sale starts (transfers requested
    # tonight arrive in the next days)
    store_ok = (
        is_store
        & (net.opened[slots] - inv.STORE_FILL_DAYS <= d)
        & (net.closed[slots] - CLEARANCE_DAYS > d + 1)
    )
    position = g["on_hand"] + g["in_transit"]
    need = (
        store_ok
        & (position <= g["min"])
        & (cat.discontinued[prods] > d + 3)
        & (cat.launch[prods] - inv.STORE_LEAD_DAYS <= d)
    )
    idx = np.nonzero(need)[0]
    if not idx.size:
        return
    req = g["max"][idx] - position[idx]
    st_slot = slots[idx]
    company = net.company[st_slot]
    dc_of = dc_slot_by_company(world)
    dc_slot = np.array([dc_of[int(c)] for c in company])
    dc_idx = inv.lookup(ctx, inv.keys(dc_slot, prods[idx]))
    has_dc = dc_idx >= 0
    idx, req, st_slot, company, dc_slot, dc_idx = (
        idx[has_dc],
        req[has_dc],
        st_slot[has_dc],
        company[has_dc],
        dc_slot[has_dc],
        dc_idx[has_dc],
    )
    if not idx.size:
        return
    # allocation in store priority (rotating daily), whole units
    prio = keyed_u64(ctx.seed, "transfer.priority", net.warehouse_id[st_slot], d)
    order = np.lexsort((prio, dc_idx))
    o_dc, o_req = dc_idx[order], req[order]
    cum = np.cumsum(o_req)
    starts = np.r_[0, np.nonzero(np.diff(o_dc))[0] + 1]
    base = np.repeat(cum[starts] - o_req[starts], np.diff(np.r_[starts, o_dc.size]))
    before = cum - o_req - base
    avail = np.maximum(g["on_hand"][o_dc] - g["reserved"][o_dc], 0)
    alloc = np.clip(avail - before, 0, o_req)
    allowed = np.empty_like(alloc)
    allowed[order] = alloc
    keep = allowed > 0
    if not keep.any():
        return
    idx, allowed, st_slot, company, dc_slot, dc_idx = (
        idx[keep],
        allowed[keep],
        st_slot[keep],
        company[keep],
        dc_slot[keep],
        dc_idx[keep],
    )
    np.add.at(g["reserved"], dc_idx, allowed)
    np.add.at(g["in_transit"], idx, allowed)

    # documents: one transfer order per store
    stores_u, inverse = np.unique(st_slot, return_inverse=True)
    comp_u = net.company[stores_u]
    year = ctx.day.year
    to_ids = allocate_ids_by_company(ctx.state.counters, "transfer_order", comp_u)
    numbers = []
    for _s, c in zip(stores_u, comp_u):
        seq = ctx.state.counters.take(f"to:{int(c)}:{year}", 1)
        numbers += document_number("TO", COUNTRY_CODES[int(c) - 1], year, seq)
    ship = np.array([next_dc_day(COUNTRY_CODES[int(c) - 1], d) for c in comp_u], dtype=np.int32)
    same_day = (keyed_u64(ctx.seed, "transfer.sameday", net.warehouse_id[stores_u], d) % 100) < 60
    recv = np.array(
        [
            next_store_day(net.country[int(st)], int(sh) + (0 if sd else 1))
            for st, sh, sd in zip(stores_u, ship, same_day)
        ],
        dtype=np.int32,
    )
    created = (
        local_instant(np.full(stores_u.size, d), np.full(stores_u.size, 22 * 3600 + 1800))
        + rank_in_group(net.company[stores_u]) * US_PER_SECOND
    )
    ctx.out.add_rows(
        "erp.transfer_order",
        {
            "transfer_order_id": to_ids,
            "transfer_number": numbers,
            "company_id": company_id(comp_u),
            "from_warehouse_id": net.warehouse_id[np.array([dc_of[int(c)] for c in comp_u])],
            "to_warehouse_id": net.warehouse_id[stores_u],
            "order_date": np.full(stores_u.size, d),
            "status": "CREATED",
            "created_on": created,
            "modified_on": created,
        },
    )
    prods_of = inv.product_of(g["key"][idx])
    order_l = np.lexsort((prods_of, inverse))
    inv_sorted = inverse[order_l]
    starts = np.r_[0, np.nonzero(np.diff(inv_sorted))[0] + 1]
    line_no = np.arange(inv_sorted.size) - np.repeat(starts, np.diff(np.r_[starts, inv_sorted.size])) + 1
    line_ids = allocate_ids_by_company(ctx.state.counters, "transfer_order_line", comp_u[inv_sorted])
    ctx.out.add_rows(
        "erp.transfer_order_line",
        {
            "transfer_order_line_id": line_ids,
            "transfer_order_id": to_ids[inv_sorted],
            "line_number": line_no,
            "product_id": cat.product_id[prods_of[order_l]],
            "quantity": allowed[order_l],
            "created_on": created[inv_sorted],
            "modified_on": created[inv_sorted],
        },
    )
    _hdr, _lines = _groups(ctx)
    ctx.state.append_rows(HDR, {"id": to_ids, "ship": ship, "recv": recv})
    ctx.state.append_rows(
        LINES,
        {
            "to": to_ids[inverse],
            "store_key": g["key"][idx],
            "dc_key": inv.keys(dc_slot, prods_of),
            "qty": allowed,
            "ship": ship[inverse],
            "recv": recv[inverse],
        },
    )
