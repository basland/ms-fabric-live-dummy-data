"""Won CRM projects drive bursts of ERP orders.

A won opportunity gets a project-site delivery address in the ERP and 8-30 orders over 4-20
weeks on the project account. When the CRM account is only a prospect, the ERP customer is
created first (1-5 days after winning) and its customer number reaches the CRM 3-30 days later
(10% never). A project whose ERP customer is closed gets no project-site address and no more
orders; project orders count as purchases of the customer (no dormancy while they run).
"""

from __future__ import annotations

import numpy as np

from brick_and_batch.core.calendar import is_working_day
from brick_and_batch.core.clock import local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, customer_number, seq_of_id
from brick_and_batch.core.rng import keyed_int, keyed_unit
from brick_and_batch.sim import crm
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.orders import create_project_orders
from brick_and_batch.sim.purchasing import index_of
from brick_and_batch.world import people
from brick_and_batch.world.geo import COUNTRY_CODES

GROUP = "projects"
NEVER_SHARE = 0.10


def _group(ctx: Context) -> dict[str, np.ndarray]:
    g = ctx.state.group(GROUP)
    if not g:
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            GROUP,
            {
                k: z
                for k in (
                    "opp",
                    "company",
                    "account",
                    "customer",
                    "create_day",
                    "start",
                    "end",
                    "n_orders",
                    "address",
                    "number_day",
                )
            },
        )
        g = ctx.state.group(GROUP)
    return g


def start(
    ctx: Context, company: np.ndarray, accounts: np.ndarray, opps: np.ndarray, value: np.ndarray
) -> None:
    acc = crm._acc_group(ctx)
    pos = index_of(acc["id"], accounts)
    customer = acc["customer"][pos]
    d = ctx.ordinal
    prospect = customer == 0
    create_day = np.where(prospect, d + keyed_int(ctx.seed, "project.erp.create", 1, 6, opps), 0)
    begin = np.where(prospect, create_day, d) + keyed_int(ctx.seed, "project.start", 2, 15, opps)
    weeks = keyed_int(ctx.seed, "project.weeks", 4, 21, opps)
    n_orders = keyed_int(ctx.seed, "project.orders", 8, 31, opps)
    never = keyed_unit(ctx.seed, "project.erp.never", opps) < NEVER_SHARE
    number_day = np.where(
        prospect & ~never, create_day + keyed_int(ctx.seed, "project.erp.lag", 3, 31, opps), 0
    )
    _group(ctx)
    ctx.state.append_rows(
        GROUP,
        {
            "opp": opps,
            "company": company.astype(np.int64),
            "account": accounts,
            "customer": customer,
            "create_day": create_day,
            "start": begin,
            "end": begin + weeks * 7,
            "n_orders": n_orders,
            "address": np.zeros(opps.size, np.int64),
            "number_day": number_day,
        },
    )


def daily(ctx: Context) -> None:
    g = _group(ctx)
    if not g["opp"].size:
        return
    d, day = ctx.ordinal, ctx.day
    net = ctx.world.network
    acc = crm._acc_group(ctx)
    cg = ctx.state.group(cust.GROUP)
    # 1. prospects become ERP business customers
    for i in np.nonzero((g["create_day"] == d) & (g["customer"] == 0))[0]:
        company = int(g["company"][i])
        ap = index_of(acc["id"], g["account"][i : i + 1])[0]
        stores = np.nonzero((net.company == company) & ~net.is_dc & net.open_mask(d))[0]
        home = (  # no home store while the company has no open store
            int(
                net.warehouse_id[
                    stores[int(keyed_int(ctx.seed, "project.home", 0, stores.size, g["opp"][i])[0])]
                ]
            )
            if stores.size
            else 0
        )
        when = local_instant(
            np.array([d]), keyed_int(ctx.seed, "project.erp.time", 9 * 3600, 16 * 3600, g["opp"][i : i + 1])
        )
        idx = cust.create(
            ctx,
            company,
            cust.BUSINESS,
            home,
            name_keys=acc["name_key"][ap : ap + 1],
            credit_eur=10000.0,
            when=when,
        )
        cid = int(ctx.state.group(cust.GROUP)["id"][idx[0]])
        g["customer"][i] = cid
        acc["customer"][ap] = cid
        cg = ctx.state.group(cust.GROUP)
    # 2. the ERP number reaches the CRM
    due = np.nonzero(g["number_day"] == d)[0]
    if due.size:
        ap = index_of(acc["id"], g["account"][due])
        acc["relationship"][ap] = crm.CUSTOMER
        acc["erp_day"][ap] = d
        numbers = customer_number(g["company"][due], seq_of_id(g["customer"][due]))
        ts = local_instant(
            np.full(due.size, d), keyed_int(ctx.seed, "project.crm.time", 9 * 3600, 17 * 3600, g["opp"][due])
        )
        crm.account_patch(
            ctx,
            acc["id"][ap],
            acc["company"][ap],
            acc["name_key"][ap],
            acc["owner"][ap],
            numbers,
            np.full(due.size, crm.CUSTOMER, np.int64),
            ts,
        )
    # a closed ERP customer ends its projects: no address, no more orders
    cg = ctx.state.group(cust.GROUP)
    live = g["customer"] > 0
    if live.any():
        pos = cust.index_of_ids(ctx.state, g["customer"][live])
        closed = np.zeros(g["opp"].size, bool)
        closed[np.nonzero(live)[0]] = (pos >= 0) & (cg["status"][np.maximum(pos, 0)] == crm.CLOSED)
        live &= ~closed
    # 3. project-site address on the first day of the project
    first = np.nonzero((g["start"] == d) & live & (g["address"] == 0))[0]
    if first.size:
        ids = allocate_ids_by_company(
            ctx.state.counters, "customer_address", g["company"][first].astype(np.int64)
        )
        g["address"][first] = ids
        cols = _address_columns(ctx, g["company"][first], g["opp"][first])
        ts = local_instant(np.full(first.size, d), np.full(first.size, 7 * 3600))
        ctx.out.add_rows(
            "erp.customer_address",
            {
                "customer_address_id": ids,
                "customer_id": g["customer"][first],
                "address_type": "PROJECT_SITE",
                "name": crm.project_names(ctx.seed, g["opp"][first]),
                **{k: v for k, v in cols.items() if k != "house_number"},
                "house_number": cols["house_number"],
                "country_code": [COUNTRY_CODES[int(c) - 1] for c in g["company"][first]],
                "valid_until": g["end"][first],
                "created_on": ts,
                "modified_on": ts,
            },
        )
    # 4. orders during the project (working days)
    active = np.nonzero((g["start"] <= d) & (d <= g["end"]) & (g["address"] > 0) & live)[0]
    if active.size:
        span = np.maximum((g["end"][active] - g["start"][active]) * 5 // 7, 1)
        p = np.minimum(g["n_orders"][active] / span, 1.0)
        hit = keyed_unit(ctx.seed, "projects.orders", g["opp"][active], d) < p  # per project
        sel = active[hit]
        sel = (
            sel[[is_working_day(COUNTRY_CODES[int(c) - 1], day) for c in g["company"][sel]]]
            if sel.size
            else sel
        )
        for c in np.unique(g["company"][sel]):
            m = sel[g["company"][sel] == c]
            cidx = index_of(cg["id"], g["customer"][m])
            cols = _address_columns(ctx, g["company"][m], g["opp"][m])
            refs = crm.project_names(ctx.seed, g["opp"][m])
            create_project_orders(ctx, int(c), cidx, g["address"][m], cols, refs)
            ctx.state.group(cust.GROUP)["last_buy"][cidx] = d
    done = (g["end"] < d) & (g["number_day"] <= d)
    if done.any():
        ctx.state.set_group(GROUP, {k: v[~done] for k, v in g.items()})


def _address_columns(ctx: Context, company: np.ndarray, opps: np.ndarray) -> dict[str, list]:
    out = {
        "street": [None] * opps.size,
        "house_number": [None] * opps.size,
        "postal_code": [None] * opps.size,
        "city": [None] * opps.size,
    }
    for c in np.unique(company):
        m = np.nonzero(company == c)[0]
        a = people.addresses(ctx.seed, COUNTRY_CODES[int(c) - 1], opps[m], 0, salt="project.site")
        for j, i in enumerate(m):
            out["street"][i], out["house_number"][i] = a.street[j], a.house_number[j]
            out["postal_code"][i], out["city"][i] = a.postal_code[j], a.city[j]
    return out
