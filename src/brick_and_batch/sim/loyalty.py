"""Loyalty program (CRM) and receipt claims.

* Private ERP customers with a loyalty card are synced to the CRM the next night (contact +
  loyalty account); existing members start with an opening adjustment.
* Earn: 1 point per EUR-equivalent on store receipts, synced the next night (after a late store
  batch arrives). Members redeem 1,000 points for a voucher now and then.
* January 1: points older than 24 months expire and tiers are recalculated from last year's points.
* Claims: 1% of anonymous receipts are claimed 1-14 days later: the customer registers in the
  ERP, the receipt gets the customer id (overwriting update) and the points follow a night later.
"""

from __future__ import annotations

import numpy as np

from brick_and_batch.core.clock import US_PER_MINUTE, US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids, guids
from brick_and_batch.core.rng import keyed_int, keyed_unit
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.fx import planning_rate
from brick_and_batch.sim.purchasing import index_of
from brick_and_batch.world import people
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

MEMBERS, PENDING, CLAIMS = "loyalty", "loyalty_pending", "loyalty_claims"
CLAIM_SHARE = 0.01
REDEEM_POINTS = 1000
REDEEM_SHARE = 0.25


def _groups(ctx: Context):
    if not ctx.state.group(MEMBERS):
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            MEMBERS,
            {"account": z, "customer": z, "contact": z, "balance": z, "y0": z, "y1": z, "y2": z, "tier": z},
        )
        ctx.state.set_group(
            PENDING,
            {
                "customer": z,
                "points": z,
                "date": z,
                "release": z,
                "receipt": np.zeros(0, object),
                "store": np.zeros(0, object),
            },
        )
        ctx.state.set_group(
            CLAIMS,
            {
                "receipt_id": z,
                "company": z,
                "slot": z,
                "total": z,
                "day": z,
                "receipt": np.zeros(0, object),
                "store": np.zeros(0, object),
                "date": z,
            },
        )
    return ctx.state.group(MEMBERS), ctx.state.group(PENDING), ctx.state.group(CLAIMS)


def _points(ctx: Context, company: np.ndarray, cents: np.ndarray) -> np.ndarray:
    rate = np.array(
        [
            planning_rate(ctx.seed, COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency, ctx.day.year)
            for c in company
        ]
    )
    return np.floor(np.maximum(cents, 0) / 100.0 / rate).astype(np.int64)


def enroll(ctx: Context) -> None:
    """Sync loyalty customers registered yesterday (all existing members on the first day)."""
    members, _, _ = _groups(ctx)
    g = ctx.state.group(cust.GROUP)
    d = ctx.ordinal
    first = "loyalty_through" not in ctx.state.meta
    eligible = g["loyalty"] & (g["type"] == cust.PRIVATE) & ~np.isin(g["id"], members["customer"])
    due = eligible & ((g["created"] + 1 <= d) if first else (g["created"] + 1 == d))
    idx = np.nonzero(due)[0]
    ctx.state.meta["loyalty_through"] = d
    if not idx.size:
        return
    n = idx.size
    company = g["company"][idx].astype(np.int64)
    contacts = allocate_ids(ctx.state.counters, "crm.contact", 0, n)
    accounts = allocate_ids(ctx.state.counters, "crm.loyalty_account", 0, n)
    sync_day = g["created"][idx].astype(np.int64) + 1
    ts = local_instant(sync_day, keyed_int(ctx.seed, "loyalty.sync.time", 3 * 3600, 4 * 3600, contacts))
    first_name, last_name, email = [None] * n, [None] * n, [None] * n
    for c in np.unique(company):
        m = np.nonzero(company == c)[0]
        k = g["name_key"][idx][m]
        p = people.persons(ctx.seed, COUNTRY_CODES[int(c) - 1], k)
        mails = people.emails(ctx.seed, p.first_name, p.last_name, g["id"][idx][m], 0)
        for j, i in enumerate(m):
            first_name[i], last_name[i], email[i] = p.first_name[j], p.last_name[j], mails[j]
    seq = g["id"][idx] % 10**11
    ctx.out.add_rows(
        "crm.contact",
        {
            "contact_id": contacts,
            "contact_guid": guids(ctx.seed, "contact", contacts),
            "first_name": first_name,
            "last_name": last_name,
            "email": email,
            "erp_customer_number": [f"C{int(c)}{int(s):06d}" for c, s in zip(company, seq)],
            "is_loyalty_member": np.ones(n, bool),
            "statecode": np.zeros(n, np.int64),
            "created_on": ts,
            "modified_on": ts,
        },
    )
    card = keyed_int(ctx.seed, "customer.card", 10**9, 10**10, g["id"][idx])
    opening = np.where(first, keyed_int(ctx.seed, "loyalty.opening", 0, 3000, accounts), 0)
    tier = np.where(opening >= 2500, 3, np.where(opening >= 800, 2, 1))
    ctx.out.add_rows(
        "crm.loyalty_account",
        {
            "loyalty_account_id": accounts,
            "loyalty_account_guid": guids(ctx.seed, "loyalty_account", accounts),
            "contact_id": contacts,
            "card_number": [f"BB{int(x)}" for x in card],
            "tier": tier,
            "points_balance": opening,
            "enrolled_on": sync_day,
            "statecode": np.zeros(n, np.int64),
            "created_on": ts + US_PER_SECOND,
            "modified_on": ts + US_PER_SECOND,
        },
    )
    if first and (opening > 0).any():
        m = opening > 0
        _transactions(
            ctx,
            accounts[m],
            np.full(int(m.sum()), 4),
            opening[m],
            np.full(int(m.sum()), d - 1),
            [None] * int(m.sum()),
            [None] * int(m.sum()),
            ts[m] + 2 * US_PER_SECOND,
        )
    ctx.state.append_rows(
        MEMBERS,
        {
            "account": accounts,
            "customer": g["id"][idx],
            "contact": contacts,
            "balance": opening,
            "y0": np.zeros(n, np.int64),
            "y1": opening,
            "y2": np.zeros(n, np.int64),
            "tier": tier,
        },
    )


def _transactions(ctx, accounts, ttype, points, dates, receipts, stores, ts) -> None:
    ctx.out.add_rows(
        "crm.loyalty_transaction",
        {
            "loyalty_transaction_id": allocate_ids(
                ctx.state.counters, "crm.loyalty_transaction", 0, accounts.size
            ),
            "loyalty_account_id": accounts,
            "transaction_type": ttype,
            "points": points,
            "transaction_date": dates,
            "erp_receipt_number": receipts,
            "store_code": stores,
            "created_on": ts,
            "modified_on": ts,
        },
    )


def collect(ctx: Context) -> None:
    """After the store day: queue points of member receipts; plan claims of anonymous receipts."""
    sales = ctx.scratch.get("pos_sales")
    if not sales:
        return
    members, _, _ = _groups(ctx)
    d = ctx.ordinal
    ids = sales["ids"]
    member = sales["identified"] & np.isin(sales["customer"], members["customer"])
    if member.any():
        pts = _points(ctx, sales["company"][member], sales["total"][member])
        ctx.state.append_rows(
            PENDING,
            {
                "customer": sales["customer"][member],
                "points": pts,
                "date": np.full(int(member.sum()), d),
                "release": sales["release"][member] + 1,
                "receipt": np.array(list(sales["receipt"]), dtype=object)[member],
                "store": sales["store"][member].astype(object),
            },
        )
    anon = ~sales["identified"] & (sales["release"] == d)
    claim = anon & (keyed_unit(ctx.seed, "loyalty.claim", ids) < CLAIM_SHARE)
    if claim.any():
        n = int(claim.sum())
        ctx.state.append_rows(
            CLAIMS,
            {
                "receipt_id": ids[claim],
                "company": sales["company"][claim].astype(np.int64),
                "slot": sales["slot"][claim].astype(np.int64),
                "total": sales["total"][claim],
                "day": d + keyed_int(ctx.seed, "loyalty.claim.day", 1, 15, ids[claim]),
                "receipt": np.array(list(sales["receipt"]), dtype=object)[claim],
                "store": sales["store"][claim].astype(object),
                "date": np.full(n, d),
            },
        )


def claims(ctx: Context) -> None:
    _, _, cl = _groups(ctx)
    d = ctx.ordinal
    due = np.nonzero(cl["day"] == d)[0]
    if not due.size:
        return
    net = ctx.world.network
    for i in due:
        company = int(cl["company"][i])
        when = local_instant(
            np.array([d]),
            keyed_int(ctx.seed, "loyalty.claim.time", 10 * 3600, 19 * 3600, cl["receipt_id"][i : i + 1]),
        )
        idx = cust.create(
            ctx, company, cust.PRIVATE, int(net.warehouse_id[cl["slot"][i]]), loyalty=True, when=when
        )
        cid = int(ctx.state.group(cust.GROUP)["id"][idx[0]])
        ctx.out.add_patches(
            "erp.pos_transaction",
            {
                "pos_transaction_id": cl["receipt_id"][i : i + 1],
                "customer_id": np.array([cid]),
                "modified_on": when + 5 * US_PER_MINUTE,
                "is_deleted": np.zeros(1, bool),
            },
        )
        ctx.state.append_rows(
            PENDING,
            {
                "customer": np.array([cid]),
                "points": _points(ctx, np.array([company]), cl["total"][i : i + 1]),
                "date": cl["date"][i : i + 1],
                "release": np.array([d + 1]),
                "receipt": cl["receipt"][i : i + 1],
                "store": cl["store"][i : i + 1],
            },
        )
    keep = cl["day"] != d
    ctx.state.set_group(CLAIMS, {k: v[keep] for k, v in cl.items()})


def nightly(ctx: Context) -> None:
    """Sync queued points, redemptions, yearly expiry and tiers; patch changed memberships."""
    members, pend, _ = _groups(ctx)
    d, day = ctx.ordinal, ctx.day
    changed = np.zeros(members["account"].size, bool)
    due = np.nonzero(pend["release"] <= d)[0]
    if due.size and members["account"].size:
        pos = index_of(members["customer"], pend["customer"][due])
        ok = members["customer"][pos] == pend["customer"][due]
        due, pos = due[ok], pos[ok]
        ts = (
            local_instant(np.full(due.size, d), np.full(due.size, 3 * 3600 + 1800))
            + np.arange(due.size) * 1000
        )
        _transactions(
            ctx,
            members["account"][pos],
            np.ones(due.size, np.int64),
            pend["points"][due],
            pend["date"][due],
            list(pend["receipt"][due]),
            list(pend["store"][due]),
            ts,
        )
        np.add.at(members["balance"], pos, pend["points"][due])
        np.add.at(members["y0"], pos, pend["points"][due])
        changed[pos] = True
        rich = np.unique(pos[members["balance"][pos] >= REDEEM_POINTS])
        redeem = rich[keyed_unit(ctx.seed, "loyalty.redeem", members["account"][rich], d) < REDEEM_SHARE]
        if redeem.size:
            members["balance"][redeem] -= REDEEM_POINTS
            ts2 = local_instant(np.full(redeem.size, d), np.full(redeem.size, 3 * 3600 + 2400))
            _transactions(
                ctx,
                members["account"][redeem],
                np.full(redeem.size, 2),
                np.full(redeem.size, -REDEEM_POINTS),
                np.full(redeem.size, d),
                [None] * redeem.size,
                [None] * redeem.size,
                ts2,
            )
    if due.size:
        keep = pend["release"] > d
        ctx.state.set_group(PENDING, {k: v[keep] for k, v in ctx.state.group(PENDING).items()})
    if (day.month, day.day) == (1, 1) and members["account"].size:
        members["y2"], members["y1"], members["y0"] = (
            members["y1"],
            members["y0"],
            np.zeros_like(members["y0"]),
        )
        expire = np.maximum(members["balance"] - members["y1"] - members["y2"], 0)
        e = np.nonzero(expire > 0)[0]
        if e.size:
            members["balance"][e] -= expire[e]
            ts3 = local_instant(np.full(e.size, d), np.full(e.size, 2 * 3600))
            _transactions(
                ctx,
                members["account"][e],
                np.full(e.size, 3),
                -expire[e],
                np.full(e.size, d),
                [None] * e.size,
                [None] * e.size,
                ts3,
            )
        tier = np.where(members["y1"] >= 2500, 3, np.where(members["y1"] >= 800, 2, 1))
        changed |= (tier != members["tier"]) | (expire > 0)
        members["tier"] = tier
        ctx.state.set_group(MEMBERS, members)
    idx = np.nonzero(changed)[0]
    if idx.size:
        ts = local_instant(np.full(idx.size, d), np.full(idx.size, 4 * 3600))
        ctx.out.add_patches(
            "crm.loyalty_account",
            {
                "loyalty_account_id": members["account"][idx],
                "tier": members["tier"][idx],
                "points_balance": members["balance"][idx],
                "statecode": np.zeros(idx.size, np.int64),
                "modified_on": ts,
                "is_deleted": np.zeros(idx.size, bool),
            },
        )
