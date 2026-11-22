"""Exchange rates (clearly synthetic).

* Planning (annual anchor) rate per currency and year: a keyed drift around fixed anchors.
* Daily reference rates on TARGET days: a mean-reverting walk of the log deviation around the
  annual anchor (state carries the deviation). No rows on weekends or TARGET holidays.
* Quarterly pricing rates (used for local price lists): anchor x small keyed noise, published
  two weeks before the quarter (Q1 on December 15).
"""

from __future__ import annotations

import datetime as dt
from functools import cache

import numpy as np

from brick_and_batch.core.calendar import is_target_day
from brick_and_batch.core.clock import local_instant
from brick_and_batch.core.ids import allocate_ids
from brick_and_batch.core.money import float_to_units
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.sim.context import Context

ANCHORS = {"CHF": 0.95, "CZK": 25.0, "PLN": 4.30, "SEK": 11.20, "USD": 1.08}
QUOTES = tuple(ANCHORS)
BASE_YEAR = 2015


@cache
def planning_rate(seed: int, currency: str, year: int) -> float:
    """EUR -> currency planning rate for a year (drifts a few percent per year)."""
    if currency == "EUR":
        return 1.0
    log = 0.0
    for y in range(BASE_YEAR + 1, year + 1):
        log += 0.04 * (float(keyed_unit(seed, "fx.drift", y, QUOTES.index(currency))[0]) * 2 - 1)
    return ANCHORS[currency] * float(np.exp(log))


@cache
def pricing_rate(seed: int, currency: str, year: int, quarter: int) -> float:
    if currency == "EUR":
        return 1.0
    noise = 0.015 * (float(keyed_unit(seed, "fx.pricing", year, quarter, QUOTES.index(currency))[0]) * 2 - 1)
    return round(planning_rate(seed, currency, year) * (1 + noise), 4)


def spot_rate(ctx: Context, currency: str) -> float:
    """EUR -> currency daily rate of the current day (last TARGET-day value on other days)."""
    if currency == "EUR":
        return 1.0
    dev = ctx.state.meta.get("fx_dev", {}).get(currency, 0.0)
    return planning_rate(ctx.seed, currency, ctx.day.year) * float(np.exp(dev))


def quarter_of(day: dt.date) -> int:
    return (day.month - 1) // 3 + 1


def quarter_start(year: int, quarter: int) -> dt.date:
    return dt.date(year, 3 * (quarter - 1) + 1, 1)


def daily(ctx: Context) -> None:
    day = ctx.day
    meta = ctx.state.meta
    dev = meta.setdefault("fx_dev", {c: 0.0 for c in QUOTES})
    if is_target_day(day):
        rs = ctx.stream("fx.daily")
        z = rs.normal(len(QUOTES))
        rates = []
        for i, c in enumerate(QUOTES):
            vol = 0.006 if c in ("CZK", "PLN", "SEK") else 0.004
            dev[c] = 0.97 * dev[c] + vol * float(z[i])
            rates.append(planning_rate(ctx.seed, c, day.year) * float(np.exp(dev[c])))
        _emit(ctx, "DAILY", np.full(len(QUOTES), ctx.ordinal), list(QUOTES), rates, 16 * 3600)
    # pricing rates two weeks ahead of the quarter (Q1 together with the yearly price update)
    for q in range(1, 5):
        start = quarter_start(day.year + (q == 1), q)
        announce = start - dt.timedelta(days=17 if q == 1 else 14)
        if day == announce:
            rates = [pricing_rate(ctx.seed, c, start.year, q) for c in QUOTES]
            _emit(ctx, "PRICING", np.full(len(QUOTES), start.toordinal()), list(QUOTES), rates, 10 * 3600)
    if "fx_pricing_initial" not in meta:  # pricing rate of the current quarter on the first day
        q = quarter_of(day)
        start = quarter_start(day.year, q)
        rates = [pricing_rate(ctx.seed, c, day.year, q) for c in QUOTES]
        _emit(
            ctx,
            "PRICING",
            np.full(len(QUOTES), start.toordinal()),
            list(QUOTES),
            rates,
            10 * 3600,
            created_day=start.toordinal() - 14,
        )
        meta["fx_pricing_initial"] = True


def _emit(
    ctx: Context,
    rate_type: str,
    dates: np.ndarray,
    quotes: list[str],
    rates: list[float],
    secs: int,
    created_day: int | None = None,
) -> None:
    n = len(quotes)
    ids = allocate_ids(ctx.state.counters, "exchange_rate", 0, n)
    ts = local_instant(np.full(n, created_day or ctx.ordinal), np.full(n, secs) + np.arange(n))
    ctx.out.add_rows(
        "erp.exchange_rate",
        {
            "exchange_rate_id": ids,
            "rate_type": rate_type,
            "from_currency_code": "EUR",
            "to_currency_code": quotes,
            "rate_date": dates,
            "rate": float_to_units(rates, 6),
            "created_on": ts,
            "modified_on": ts,
        },
    )
