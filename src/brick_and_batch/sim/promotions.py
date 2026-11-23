"""Flyer promotions: 2-4 per month per country company, 7-14 days, 10-30% off 20-60 products.

Promotions are a pure function of (seed, company, month), so the POS can find the active
promotions of any day; ids are derived from (company, month, number). They are entered in the
ERP on the 10th of the previous month.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from brick_and_batch.core.ids import make_id
from brick_and_batch.core.rng import Stream, keyed_unit
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.master import company_id, office_time
from brick_and_batch.world.world import World, season_factors

THEMES = [
    "Spring Deals",
    "Garden Days",
    "Paint Week",
    "Tool Festival",
    "Bathroom Weeks",
    "Floor Sale",
    "Builder's Choice",
    "Energy Savers",
    "Storage Days",
    "Weekend Specials",
    "Summer Outdoor",
    "Autumn Projects",
    "Winter Ready",
    "Christmas Deals",
]


@dataclass(frozen=True)
class Promotion:
    promotion_id: int
    company: int
    code: str
    name: str
    start: int
    end: int
    percent_units: int
    products: np.ndarray


def _month_promotions(world: World, seed: int, company: int, year: int, month: int) -> tuple[Promotion, ...]:
    cat = world.catalog
    rs = Stream(seed, "promotions", year, month, company)
    k = int(rs.integers(2, 5, 1)[0])
    first = dt.date(year, month, 1).toordinal()
    mid = dt.date(year, month, 15)
    weights = (
        cat.popularity
        * season_factors(mid)[cat.season]
        * ((cat.launch <= first) & (cat.phase_out > first + 45))
    )
    out = []
    starts = rs.integers(0, 24, k)
    lengths = rs.integers(7, 15, k)
    pct = rs.integers(2, 7, k) * 5  # 10..30 %
    sizes = rs.integers(20, 61, k)
    themes = rs.integers(0, len(THEMES), k)
    cum = np.cumsum(weights)
    for i in range(k):
        n = int(sizes[i])
        drawn = np.minimum(np.searchsorted(cum, rs.uniform(n * 2) * cum[-1], side="right"), cat.size - 1)
        _, first_at = np.unique(drawn, return_index=True)
        picks = drawn[np.sort(first_at)][:n]  # the first n distinct products in the order drawn
        seq = (year * 12 + month) * 10 + i + 1
        start = first + int(starts[i])
        out.append(
            Promotion(
                promotion_id=int(make_id(company, seq)),
                company=company,
                code=f"PR-{company}-{year % 100:02d}{month:02d}-{i + 1}",
                name=f"{THEMES[int(themes[i])]} {dt.date(year, month, 1):%B %Y}",
                start=start,
                end=start + int(lengths[i]) - 1,
                percent_units=int(pct[i]) * 10000,
                products=picks,
            )
        )
    return tuple(out)


def month_promotions(world: World, company: int, year: int, month: int) -> tuple[Promotion, ...]:
    """The promotions of a company and month (cached on the world, so it goes away with it)."""
    cache = world.__dict__.setdefault("_promotions", {})
    key = (company, year, month)
    if key not in cache:
        cache[key] = _month_promotions(world, world.seed, company, year, month)
    return cache[key]


CANCEL_SHARE = 0.02


def cancelled(world: World, p: Promotion) -> bool:
    """About 2% of promotions are cancelled three days after they were entered (soft delete)."""
    start = dt.date.fromordinal(p.start)
    entered = (start.replace(day=1) - dt.timedelta(days=1)).replace(day=13)
    if entered < world.config.history_start_date:
        return False
    return bool(keyed_unit(world.seed, "promotion.cancel", p.promotion_id)[0] < CANCEL_SHARE)


def active_discounts(world: World, company: int, day: dt.date) -> tuple[np.ndarray, np.ndarray]:
    """(percent units, promotion id) per product for a company on a day (0 = none)."""
    n = world.catalog.size
    pct = np.zeros(n, np.int64)
    pid = np.zeros(n, np.int64)
    d = day.toordinal()
    prev = day.replace(day=1) - dt.timedelta(days=1)
    for y, m in ((prev.year, prev.month), (day.year, day.month)):
        for p in month_promotions(world, company, y, m):
            if p.start <= d <= p.end and not cancelled(world, p):
                better = p.percent_units > pct[p.products]
                pct[p.products[better]] = p.percent_units
                pid[p.products[better]] = p.promotion_id
    return pct, pid


def daily(ctx: Context) -> None:
    """Enter next month's promotions on the 10th (and the running ones on the first day)."""
    day = ctx.day
    months = []
    if "promotions_through" not in ctx.state.meta:
        prev = day.replace(day=1) - dt.timedelta(days=1)
        months += [(prev.year, prev.month), (day.year, day.month)]
        if day.day >= 10:
            nxt = (day.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
            months.append((nxt.year, nxt.month))
    elif day.day == 10:
        nxt = (day.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        months.append((nxt.year, nxt.month))
    first_day = "promotions_through" not in ctx.state.meta
    for y, m in months:
        # entered on the day they are emitted; on the first day the running ones were entered earlier
        entered = (dt.date(y, m, 1) - dt.timedelta(days=1)).replace(day=10)
        created_day = min(entered.toordinal(), ctx.ordinal) if first_day else ctx.ordinal
        for company in range(1, 9):
            promos = month_promotions(ctx.world, company, y, m)
            if not promos:
                continue
            ids = np.array([p.promotion_id for p in promos])
            ts = office_time(ctx.seed, "promotion.created", np.full(ids.size, created_day), ids)
            ctx.out.add_rows(
                "erp.promotion",
                {
                    "promotion_id": ids,
                    "company_id": company_id(np.full(ids.size, company)),
                    "promotion_code": [p.code for p in promos],
                    "name": [p.name for p in promos],
                    "start_date": np.array([p.start for p in promos]),
                    "end_date": np.array([p.end for p in promos]),
                    "discount_percent": np.array([p.percent_units for p in promos]),
                    "created_on": ts,
                    "modified_on": ts,
                },
            )
            pp_ids = np.concatenate(
                [p.promotion_id * 1000 + np.arange(1, p.products.size + 1) for p in promos]
            )
            prods = np.concatenate([ctx.world.catalog.product_id[p.products] for p in promos])
            promo_of = np.concatenate([np.full(p.products.size, p.promotion_id) for p in promos])
            ts2 = np.repeat(ts, [p.products.size for p in promos])
            ctx.out.add_rows(
                "erp.promotion_product",
                {
                    "promotion_product_id": pp_ids,
                    "promotion_id": promo_of,
                    "product_id": prods,
                    "created_on": ts2,
                    "modified_on": ts2,
                },
            )
    if day.day == 13 and "promotions_through" in ctx.state.meta:
        nxt = (day.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        for company in range(1, 9):
            gone = [
                p
                for p in month_promotions(ctx.world, company, nxt.year, nxt.month)
                if cancelled(ctx.world, p)
            ]
            if gone:
                ids = np.array([p.promotion_id for p in gone])
                ts = office_time(ctx.seed, "promotion.cancelled", np.full(ids.size, ctx.ordinal), ids)
                ctx.out.add_patches(
                    "erp.promotion",
                    {"promotion_id": ids, "modified_on": ts, "is_deleted": np.ones(ids.size, bool)},
                )
    ctx.state.meta["promotions_through"] = ctx.ordinal
