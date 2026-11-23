"""Purchase prices (group agreements of the holding) and yearly standard cost.

* Purchase price per sales unit in the supplier currency: net central list price x (1 - target
  margin) at the product's creation; suppliers change prices 1-2 times a year (-2% to +8%),
  announced 30 days ahead and effective on the 1st of a month.
* Standard cost per company and product for each fiscal year, entered December 20 for the next
  year: December 1 purchase price x planning rate (supplier currency -> company currency) x
  freight uplift (EU 3%, overseas 8%).
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND
from brick_and_batch.core.ids import allocate_ids
from brick_and_batch.core.money import line_amount
from brick_and_batch.core.rng import keyed_int, keyed_unit
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.fx import planning_rate
from brick_and_batch.sim.master import company_id, office_time
from brick_and_batch.sim.prices import GROUP as PRICE_GROUP
from brick_and_batch.sim.reference import supplier_ids
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES
from brick_and_batch.world.world import World

GROUP = "costs"
EU_FREIGHT, OVERSEAS_FREIGHT = 1.03, 1.08
STD_COST_DAY = (12, 20)
PRICE_NOTICE_DAYS = 30


def supplier_currency(world: World) -> np.ndarray:
    return np.array([s["currency"] for s in world.catalog.supplier_info])


def _init(ctx: Context) -> dict[str, np.ndarray]:
    n = ctx.world.catalog.size
    ctx.state.set_group(
        GROUP,
        {
            "cost": np.zeros(n, np.int64),  # price units (scale 4) in supplier currency
            "row": np.zeros(n, np.int64),
            "pend": np.zeros(n, np.int64),
            "prow": np.zeros(n, np.int64),
            "pfrom": np.zeros(n, np.int32),
        },
    )
    return ctx.state.group(GROUP)


def _emit(
    ctx: Context, products: np.ndarray, units: np.ndarray, valid_from: np.ndarray, created_day: np.ndarray
) -> np.ndarray:
    cat = ctx.world.catalog
    ids = allocate_ids(ctx.state.counters, "purchase_price", 0, products.size)
    ts = office_time(ctx.seed, "purchase_price.created", created_day, ids)
    cur = supplier_currency(ctx.world)[cat.supplier[products]]
    ctx.out.add_rows(
        "erp.purchase_price",
        {
            "purchase_price_id": ids,
            "company_id": company_id(np.zeros(products.size, np.int64)),
            "product_id": cat.product_id[products],
            "supplier_id": supplier_ids(len(cat.supplier_info))[cat.supplier[products]],
            "currency_code": cur.tolist(),
            "unit_cost": units,
            "valid_from": valid_from,
            "created_on": ts,
            "modified_on": ts,
        },
    )
    return ids


def unit_cost_eur(ctx: Context, company: int, products: np.ndarray) -> np.ndarray:
    """Current purchase cost in company currency price units (planning rates), for valuation."""
    g = ctx.state.group(GROUP)
    cat = ctx.world.catalog
    cur = supplier_currency(ctx.world)[cat.supplier[products]]
    year = ctx.day.year
    comp_cur = COUNTRIES[COUNTRY_CODES[company - 1]].currency if company else "EUR"
    out = np.zeros(products.size, np.int64)
    for c in np.unique(cur):
        m = cur == c
        rate = planning_rate(ctx.seed, comp_cur, year) / planning_rate(ctx.seed, str(c), year)
        out[m] = np.round(g["cost"][products[m]] * rate).astype(np.int64)
    return out


def _announced_price_changes(day: dt.date, first: bool) -> list[dt.date]:
    """Effective dates (1st of a month) of supplier price changes entered today."""
    if not first:
        eff = day + dt.timedelta(days=PRICE_NOTICE_DAYS)
        return [eff] if eff.day == 1 else []
    out = []
    eff = (day.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    while eff - dt.timedelta(days=PRICE_NOTICE_DAYS) <= day:
        out.append(eff)
        eff = (eff.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return out


def daily(ctx: Context) -> None:
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    cat = world.catalog
    g = ctx.state.group(GROUP) or _init(ctx)
    prices = ctx.state.group(PRICE_GROUP)
    first = "costs_through" not in ctx.state.meta  # the first simulated day

    # pending become current
    due = np.nonzero(g["pfrom"] == d)[0]
    if due.size:
        g["cost"][due] = g["pend"][due]
        g["row"][due] = g["prow"][due]
        g["pend"][due] = 0
        g["prow"][due] = 0
        g["pfrom"][due] = 0

    # new products: cost from the net central price and the target margin
    new = np.nonzero((prices["row0"] > 0) & (g["row"] == 0) & (g["pfrom"] == 0))[0]
    if new.size:
        net_eur = prices["cur0"][new] / 1.21
        cur = supplier_currency(world)[cat.supplier[new]]
        rate = np.array([planning_rate(ctx.seed, str(c), day.year) for c in cur])
        units = np.round(net_eur * (1 - cat.margin[new]) * rate * 100).astype(np.int64)
        units = np.maximum(units, 1)
        vf = prices["vf0"][new]
        created_day = np.minimum(vf, d) if first else np.full(new.size, d)
        g["row"][new] = _emit(ctx, new, units, vf, created_day)
        g["cost"][new] = units

    # supplier price changes: 1-2 per supplier and year, effective on the 1st of a month and
    # announced 30 days ahead (on the first day also those announced earlier and still ahead)
    for eff_date in _announced_price_changes(day, first):
        n_sup = len(cat.supplier_info)
        sup = np.arange(n_sup)
        k = 1 + (keyed_unit(ctx.seed, "cost.changes", sup, eff_date.year) < 0.5)
        m1 = keyed_int(ctx.seed, "cost.month1", 1, 13, sup, eff_date.year)
        m2 = keyed_int(ctx.seed, "cost.month2", 1, 13, sup, eff_date.year)
        changing = (m1 == eff_date.month) | ((k == 2) & (m2 == eff_date.month))
        if changing.any():
            sel = np.nonzero(
                changing[cat.supplier]
                & (g["row"] > 0)
                & (g["pfrom"] == 0)
                & (cat.launch <= d)  # the current row is already valid (never valid_to < valid_from)
                & (cat.discontinued > eff_date.toordinal())
            )[0]
            if sel.size:
                u = keyed_unit(ctx.seed, "cost.change.size", cat.supplier[sel], eff_date.toordinal())
                noise = keyed_unit(ctx.seed, "cost.change.noise", cat.product_id[sel], eff_date.toordinal())
                factor = 1 - 0.02 + 0.10 * u + 0.01 * (noise - 0.5)
                units = np.maximum(1, np.round(g["cost"][sel] * factor).astype(np.int64))
                eff = eff_date.toordinal()
                ts = office_time(ctx.seed, "purchase_price.closed", np.full(sel.size, d), g["row"][sel])
                ctx.out.add_patches(
                    "erp.purchase_price",
                    {
                        "purchase_price_id": g["row"][sel],
                        "valid_to": np.full(sel.size, eff - 1),
                        "modified_on": ts + US_PER_SECOND,
                        "is_deleted": np.zeros(sel.size, bool),
                    },
                )
                g["prow"][sel] = _emit(ctx, sel, units, np.full(sel.size, eff), np.full(sel.size, d))
                g["pend"][sel] = units
                g["pfrom"][sel] = eff

    # standard cost: current year on the first day and for new products
    std = ctx.state.group("std_cost")
    if not std:
        ctx.state.set_group(
            "std_cost",
            {
                **{f"c{c}": np.zeros(cat.size, np.int64) for c in range(1, 9)},
                **{f"n{c}": np.zeros(cat.size, np.int64) for c in range(1, 9)},
            },
        )
        std = ctx.state.group("std_cost")
    if (day.month, day.day) == (1, 1):
        _revaluation(ctx, std)
        for c in range(1, 9):
            has = std[f"n{c}"] > 0
            std[f"c{c}"][has] = std[f"n{c}"][has]
            std[f"n{c}"][:] = 0
    if first:
        prods = np.nonzero((g["row"] > 0) & (cat.discontinued > d))[0]
    else:
        prods = new if new.size else np.zeros(0, np.int64)
    if prods.size:
        for c, units in _standard_cost(ctx, prods, day.year, d).items():
            std[f"c{c}"][prods] = units
    # next year's standard cost: entered on Dec 20 (or on a first day after it) for all products,
    # and for products created between then and the end of the year
    jan1 = dt.date(day.year + 1, 1, 1).toordinal()
    after_std_day = (day.month, day.day) > STD_COST_DAY
    if (day.month, day.day) == STD_COST_DAY or (first and after_std_day):
        prods = np.nonzero((g["row"] > 0) & (cat.discontinued > jan1))[0]
    elif after_std_day and new.size:
        prods = new[cat.discontinued[new] > jan1]
    else:
        prods = np.zeros(0, np.int64)
    if prods.size:
        for c, units in _standard_cost(ctx, prods, day.year + 1, d).items():
            std[f"n{c}"][prods] = units
    ctx.state.meta["costs_through"] = d


def _revaluation(ctx: Context, std: dict[str, np.ndarray]) -> None:
    """Value change of the stock on hand when the new standard cost takes effect (per company)."""
    inv = ctx.state.group("inv")
    if not inv or not inv["key"].size:
        return
    slots = inv["key"] >> 20
    prods = inv["key"] & ((1 << 20) - 1)
    company = ctx.world.network.company[slots]
    out: dict[int, int] = {}
    for c in range(1, 9):
        m = (company == c) & (std[f"n{c}"][prods] > 0)
        if not m.any():
            continue
        delta = std[f"n{c}"][prods[m]] - std[f"c{c}"][prods[m]]
        v = int(line_amount(delta, inv["on_hand"][m]).sum())
        if v:
            out[c] = v
    # goods shipped by a DC and not yet received by the store
    tl = ctx.state.group("to_lines")
    if tl and tl["store_key"].size:
        d = ctx.ordinal
        transit = (tl["ship"] < d) & (tl["recv"] >= d)
        keys = tl["store_key"][transit]
        t_prod = keys & ((1 << 20) - 1)
        t_comp = ctx.world.network.company[keys >> 20]
        for c in range(1, 9):
            m = (t_comp == c) & (std[f"n{c}"][t_prod] > 0)
            if m.any():
                delta = std[f"n{c}"][t_prod[m]] - std[f"c{c}"][t_prod[m]]
                v = int(line_amount(delta, tl["qty"][transit][m]).sum())
                if v:
                    out[c] = out.get(c, 0) + v
    ctx.scratch["revaluation"] = out


def standard_cost(state, company: int) -> np.ndarray:
    """Current standard cost (price units, company currency) per product."""
    return state.group("std_cost")[f"c{company}"]


def _standard_cost(ctx: Context, products: np.ndarray, year: int, created_day: int) -> dict[int, np.ndarray]:
    world = ctx.world
    cat = world.catalog
    g = ctx.state.group(GROUP)
    out_all: dict[int, np.ndarray] = {}
    if not products.size:
        return out_all
    cur = supplier_currency(world)[cat.supplier[products]]
    overseas = np.isin(
        np.array([s["country"] for s in cat.supplier_info])[cat.supplier[products]], ["US", "CN"]
    )
    uplift = np.where(overseas, OVERSEAS_FREIGHT, EU_FREIGHT)
    base = np.where(g["pfrom"][products] > 0, g["pend"][products], g["cost"][products])
    jan1 = dt.date(year, 1, 1).toordinal()
    for company in range(1, 9):
        comp_cur = COUNTRIES[COUNTRY_CODES[company - 1]].currency
        out = np.zeros(products.size, np.int64)
        for c in np.unique(cur):
            m = cur == c
            rate = planning_rate(ctx.seed, comp_cur, year) / planning_rate(ctx.seed, str(c), year)
            out[m] = np.round(base[m] * rate * uplift[m]).astype(np.int64)
        out = np.maximum(out, 1)
        ids = allocate_ids(ctx.state.counters, "standard_cost", company, products.size)
        ts = office_time(
            ctx.seed,
            "standard_cost.created",
            np.full(products.size, min(created_day, max(jan1 - 12, created_day))),
            ids,
        )
        ctx.out.add_rows(
            "erp.standard_cost",
            {
                "standard_cost_id": ids,
                "company_id": company_id(np.full(products.size, company)),
                "product_id": cat.product_id[products],
                "fiscal_year": np.full(products.size, year),
                "currency_code": comp_cur,
                "unit_cost": out,
                "created_on": ts,
                "modified_on": ts,
            },
        )
        out_all[company] = out
    return out_all
