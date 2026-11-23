"""List prices: the central EUR list (holding) and local lists in CHF, CZK, PLN and SEK.

The state keeps, per product and price list, the current price and row plus at most one
pending (future-dated) price. Changes are announced ahead with a future valid_from; the open
row gets its valid_to at the same moment, so validity periods never overlap or leave gaps.

* new products: rows when the product is created (valid from its launch);
* yearly increase (1-6% per department), announced December 15, effective January 1;
* local lists follow the quarterly pricing rate (announced two weeks before the quarter);
* ad-hoc central price changes for about 10% of products per year (effective a week later).

Local prices = central EUR price x price level x pricing rate, rounded to local price points.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND
from brick_and_batch.core.ids import allocate_ids
from brick_and_batch.core.money import PRICE_POINT_STYLE
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.fx import pricing_rate, quarter_of, quarter_start
from brick_and_batch.sim.master import company_id, office_time
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES
from brick_and_batch.world.world import World

GROUP = "prices"
PRICE_LISTS = [0] + [COUNTRIES[c].company_index for c in COUNTRY_CODES if COUNTRIES[c].currency != "EUR"]
ADHOC_RATE = 0.10
ADHOC_LEAD_DAYS = 7


def list_currency(lc: int) -> str:
    return "EUR" if lc == 0 else COUNTRIES[COUNTRY_CODES[lc - 1]].currency


def price_list_of_company(company: int) -> int:
    return company if company in PRICE_LISTS else 0


def shelf_price(cents: np.ndarray, currency: str) -> np.ndarray:
    """Nearest shelf price point, on a ladder that gets finer for low prices.

    EUR/CHF/PLN/USD: x.x9 below 3, x.49 / x.99 below 10, x.99 above (0.99 x 1.03 stays 0.99
    instead of jumping to 1.99). CZK/SEK: whole units below 30, ...4 / ...9 below 100, ...9
    above. Rounding to the nearest point keeps prices within 8% of the calculated value (from one
    unit in EUR, CHF and PLN and from ten units in CZK and SEK).
    """
    p = np.asarray(cents, dtype=np.int64)
    if PRICE_POINT_STYLE.get(currency, "99") == "99":
        step = np.where(p + 1 < 300, 10, np.where(p + 1 < 1000, 50, 100))
        out = np.floor((p + 1) / step + 0.5).astype(np.int64) * step - 1
        return np.maximum(out, 9)
    step = np.where(p + 100 < 3000, 100, np.where(p + 100 < 10000, 500, 1000))
    out = np.floor((p + 100) / step + 0.5).astype(np.int64) * step - 100
    return np.where(p + 100 < 3000, np.maximum(np.floor(p / 100 + 0.5).astype(np.int64) * 100, 100), out)


def central_price(world: World, products: np.ndarray, year: int, adhoc: np.ndarray) -> np.ndarray:
    cat = world.catalog
    eur = cat.base_price[products] * world.price_index(year)[cat.department[products]] * adhoc
    return shelf_price(np.round(eur).astype(np.int64), "EUR")


def local_price(world: World, lc: int, eur_cents: np.ndarray, year: int, quarter: int) -> np.ndarray:
    if lc == 0:
        return eur_cents
    c = COUNTRIES[COUNTRY_CODES[lc - 1]]
    rate = pricing_rate(world.seed, c.currency, year, quarter)
    return shelf_price(np.round(eur_cents * c.price_level * rate).astype(np.int64), c.currency)


def init_prices(world: World, state) -> None:
    n = world.catalog.size
    cols: dict[str, np.ndarray] = {"adhoc": np.ones(n), "pfrom": np.zeros(n, np.int32), "padhoc": np.ones(n)}
    for lc in PRICE_LISTS:
        cols[f"cur{lc}"] = np.zeros(n, np.int64)
        cols[f"row{lc}"] = np.zeros(n, np.int64)
        cols[f"vf{lc}"] = np.zeros(n, np.int32)
        cols[f"pend{lc}"] = np.zeros(n, np.int64)
        cols[f"prow{lc}"] = np.zeros(n, np.int64)
    state.set_group(GROUP, cols)


def current_prices(state, company: int) -> np.ndarray:
    """Shelf prices in cents of the list a selling company uses (0 = no price)."""
    return state.group(GROUP)[f"cur{price_list_of_company(company)}"]


def _emit_new(
    ctx: Context,
    lc: int,
    products: np.ndarray,
    cents: np.ndarray,
    valid_from: np.ndarray,
    created_day: np.ndarray,
) -> np.ndarray:
    ids = allocate_ids(ctx.state.counters, "list_price", lc, products.size)
    ts = office_time(ctx.seed, "list_price.created", created_day, ids)
    ctx.out.add_rows(
        "erp.list_price",
        {
            "list_price_id": ids,
            "product_id": ctx.world.catalog.product_id[products],
            "company_id": company_id(np.full(products.size, lc)),
            "currency_code": list_currency(lc),
            "unit_price": cents * 100,
            "valid_from": valid_from,
            "created_on": ts,
            "modified_on": ts,
        },
    )
    return ids


def _close(ctx: Context, row_ids: np.ndarray, valid_to: np.ndarray) -> None:
    if not row_ids.size:
        return
    ts = office_time(ctx.seed, "list_price.closed", np.full(row_ids.size, ctx.ordinal), row_ids)
    ctx.out.add_patches(
        "erp.list_price",
        {
            "list_price_id": row_ids,
            "valid_to": valid_to,
            "modified_on": ts + US_PER_SECOND,
            "is_deleted": np.zeros(row_ids.size, bool),
        },
    )


def _announce(
    ctx: Context, products: np.ndarray, eff: int, new: dict[int, np.ndarray], adhoc: np.ndarray | None = None
) -> None:
    """Future-dated change effective ``eff`` for the given lists (only where the price changes)."""
    g = ctx.state.group(GROUP)
    for lc, cents in new.items():
        # only rows valid before the change can be closed (never valid_to < valid_from)
        changed = (cents != g[f"cur{lc}"][products]) & (g[f"vf{lc}"][products] < eff)
        p, c = products[changed], cents[changed]
        if not p.size:
            continue
        _close(ctx, g[f"row{lc}"][p], np.full(p.size, eff - 1))
        ids = _emit_new(ctx, lc, p, c, np.full(p.size, eff), np.full(p.size, ctx.ordinal))
        g[f"pend{lc}"][p] = c
        g[f"prow{lc}"][p] = ids
        g["pfrom"][p] = eff
    if adhoc is not None:
        g["padhoc"][products] = adhoc
        g["pfrom"][products] = eff


def announced(day: dt.date, announce: dt.date, effective: dt.date, first: bool) -> bool:
    """A change announced on ``announce`` is entered today: on that day, or on the first simulated
    day when the announcement lies before it and the change is still ahead."""
    return day == announce or (first and announce < day < effective)


def daily(ctx: Context) -> None:
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    cat = world.catalog
    g = ctx.state.group(GROUP)
    if not g:
        init_prices(world, ctx.state)
        g = ctx.state.group(GROUP)

    # 1. pending prices become current
    due = np.nonzero(g["pfrom"] == d)[0]
    if due.size:
        for lc in PRICE_LISTS:
            m = due[g[f"prow{lc}"][due] > 0]
            g[f"cur{lc}"][m] = g[f"pend{lc}"][m]
            g[f"row{lc}"][m] = g[f"prow{lc}"][m]
            g[f"vf{lc}"][m] = d
            g[f"pend{lc}"][m] = 0
            g[f"prow{lc}"][m] = 0
        g["adhoc"][due] = g["padhoc"][due]
        g["pfrom"][due] = 0

    # 2. new products: rows valid from launch (on the first day: all products created so far)
    created = cat.launch - 60
    done = ctx.state.meta.get("prices_through", -1)
    first = done < 0
    new = np.nonzero((created > done) & (created <= d) & (cat.discontinued > d))[0]
    if new.size:
        start = world.config.history_start_date.toordinal()
        valid_from = np.maximum(cat.launch[new], start) if first else cat.launch[new]
        vf_dates = [dt.date.fromordinal(int(v)) for v in valid_from]
        years = np.array([v.year for v in vf_dates])
        quarters = np.array([quarter_of(v) for v in vf_dates])
        created_day = np.minimum(created[new], valid_from) if first else np.full(new.size, d)
        for y, q in sorted(set(zip(years.tolist(), quarters.tolist()))):
            m = (years == y) & (quarters == q)
            p = new[m]
            eur = central_price(world, p, y, g["adhoc"][p])
            for lc in PRICE_LISTS:
                cents = local_price(world, lc, eur, y, q)
                ids = _emit_new(ctx, lc, p, cents, valid_from[m], created_day[m])
                g[f"cur{lc}"][p] = cents
                g[f"row{lc}"][p] = ids
                g[f"vf{lc}"][p] = valid_from[m]

    active = (g["row0"] > 0) & (cat.discontinued > d)

    # 3. yearly update (all lists), announced Dec 15, effective Jan 1
    if announced(day, dt.date(day.year, 12, 15), dt.date(day.year + 1, 1, 1), first):
        eff = dt.date(day.year + 1, 1, 1).toordinal()
        p = np.nonzero(active & (g["vf0"] < eff) & (g["pfrom"] == 0) & (cat.discontinued > eff))[0]
        eur = central_price(world, p, day.year + 1, g["adhoc"][p])
        _announce(ctx, p, eff, {lc: local_price(world, lc, eur, day.year + 1, 1) for lc in PRICE_LISTS})

    # 4. quarterly local update (Q2-Q4), announced two weeks ahead
    for q in (2, 3, 4):
        start_q = quarter_start(day.year, q)
        if announced(day, start_q - dt.timedelta(days=14), start_q, first):
            eff = start_q.toordinal()
            p = np.nonzero(active & (g["vf0"] < eff) & (g["pfrom"] == 0) & (cat.discontinued > eff))[0]
            _announce(
                ctx,
                p,
                eff,
                {lc: local_price(world, lc, g["cur0"][p], day.year, q) for lc in PRICE_LISTS if lc},
            )

    # 5. ad-hoc central changes (February - November), effective a week later
    if 2 <= day.month <= 11:
        rs = ctx.stream("prices.adhoc")
        pick = (
            rs.bernoulli(ADHOC_RATE / 300, cat.size)
            & active
            & (g["vf0"] <= d)  # launched products only: their current row is already valid
            & (g["pfrom"] == 0)
            & (cat.discontinued > d + ADHOC_LEAD_DAYS)
        )
        p = np.nonzero(pick)[0]
        if p.size:
            u = keyed_unit(ctx.seed, "prices.adhoc.size", cat.product_id[p], d)
            up = keyed_unit(ctx.seed, "prices.adhoc.dir", cat.product_id[p], d) < 0.6
            factor = np.where(up, 1 + 0.03 + 0.07 * u, 1 - 0.03 - 0.07 * u)
            adhoc = g["adhoc"][p] * factor
            eff = d + ADHOC_LEAD_DAYS
            eff_date = dt.date.fromordinal(eff)
            eur = central_price(world, p, eff_date.year, adhoc)
            new_prices = {
                lc: local_price(world, lc, eur, eff_date.year, quarter_of(eff_date)) for lc in PRICE_LISTS
            }
            _announce(ctx, p, eff, new_prices, adhoc)
    ctx.state.meta["prices_through"] = d
