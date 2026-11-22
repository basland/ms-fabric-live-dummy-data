import datetime as dt

import numpy as np
import pytest

from brick_and_batch.core import calendar as cal
from brick_and_batch.core import clock

D = dt.date


def _us(y, mo, d, h, mi=0):
    return (
        int(
            (
                dt.datetime(y, mo, d, h, mi, tzinfo=dt.timezone.utc)
                - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
            ).total_seconds()
        )
        * 1_000_000
    )


def test_dst_bounds_2026():
    start, end = clock.dst_bounds(2026)
    assert start == _us(2026, 3, 29, 1) and end == _us(2026, 10, 25, 1)


def test_utc_to_local_both_sides():
    assert clock.utc_offset_us([_us(2026, 3, 29, 0, 59)])[0] == clock.US_PER_HOUR
    assert clock.utc_offset_us([_us(2026, 3, 29, 1, 0)])[0] == 2 * clock.US_PER_HOUR
    assert clock.utc_offset_us([_us(2026, 10, 25, 0, 59)])[0] == 2 * clock.US_PER_HOUR
    assert clock.utc_offset_us([_us(2026, 10, 25, 1, 0)])[0] == clock.US_PER_HOUR


def test_spring_gap_shifts_forward():
    # 02:30 local does not exist on 2026-03-29 -> 03:30 CEST = 01:30 UTC
    got = clock.local_instant(D(2026, 3, 29).toordinal(), 2 * 3600 + 1800)
    assert int(got) == _us(2026, 3, 29, 1, 30)
    # 01:30 local is CET -> 00:30 UTC; 03:30 local is CEST -> 01:30 UTC
    assert int(clock.local_instant(D(2026, 3, 29).toordinal(), 5400)) == _us(2026, 3, 29, 0, 30)
    assert int(clock.local_instant(D(2026, 3, 29).toordinal(), 12600)) == _us(2026, 3, 29, 1, 30)


def test_autumn_overlap_takes_first_occurrence():
    # 02:30 local happens twice on 2026-10-25 -> first (CEST) = 00:30 UTC
    got = clock.local_instant(D(2026, 10, 25).toordinal(), 2 * 3600 + 1800)
    assert int(got) == _us(2026, 10, 25, 0, 30)
    assert int(clock.local_instant(D(2026, 10, 25).toordinal(), 3 * 3600 + 1800)) == _us(2026, 10, 25, 2, 30)


def test_roundtrip_local_utc():
    rng = np.random.default_rng(1)
    us = rng.integers(_us(2024, 1, 1, 0), _us(2028, 1, 1, 0), 10000)
    # outside the autumn overlap hour the roundtrip is exact
    local = clock.utc_to_local(us)
    back = clock.local_to_utc(local)
    mismatch = back != us
    assert np.all(clock.is_dst(back[mismatch]))  # only first-occurrence choices differ


def test_local_yesterday():
    now = dt.datetime(2026, 7, 1, 22, 30, tzinfo=dt.timezone.utc)  # 00:30 CEST on Jul 2
    assert clock.local_today(now) == D(2026, 7, 2)
    assert clock.local_yesterday(now) == D(2026, 7, 1)


@pytest.mark.parametrize(
    "year,expected",
    [
        (2024, D(2024, 3, 31)),
        (2025, D(2025, 4, 20)),
        (2026, D(2026, 4, 5)),
        (2027, D(2027, 3, 28)),
        (2038, D(2038, 4, 25)),
    ],
)
def test_easter(year, expected):
    assert cal.easter(year) == expected


@pytest.mark.parametrize("year", [2024, 2025, 2026, 2027])
def test_holidays_per_country(year):
    e = cal.easter(year)
    de = cal.holidays("DE", year)
    assert e - dt.timedelta(days=2) in de and e + dt.timedelta(days=1) in de and D(year, 10, 3) in de
    assert e + dt.timedelta(days=39) in cal.holidays("NL", year)
    assert D(year, 7, 21) in cal.holidays("BE", year)
    assert e + dt.timedelta(days=60) in cal.holidays("AT", year) and D(year, 10, 26) in cal.holidays(
        "AT", year
    )
    assert D(year, 8, 1) in cal.holidays("CH", year)
    assert D(year, 9, 28) in cal.holidays("CZ", year)
    assert D(year, 11, 11) in cal.holidays("PL", year)
    se = cal.holidays("SE", year)
    assert D(year, 6, 6) in se and any(
        h.name == "Midsommarafton" and h.date.weekday() == 4 for h in se.values()
    )
    for c in cal.COUNTRIES:
        assert all(h.date.year == year for h in cal.holidays(c, year).values())


def test_kings_day_moves_from_sunday():
    assert D(2025, 4, 26) in cal.holidays("NL", 2025)  # 27 April 2025 is a Sunday
    assert D(2026, 4, 27) in cal.holidays("NL", 2026)


def test_opening_hours():
    sunday = D(2026, 10, 4)
    assert cal.opening_hours("DE", sunday) is None
    assert cal.opening_hours("PL", sunday) is None
    assert cal.opening_hours("NL", sunday) == (10 * 3600, 17 * 3600)
    assert cal.opening_hours("SE", sunday) is not None and cal.opening_hours("CZ", sunday) is not None
    assert cal.opening_hours("DE", D(2026, 12, 25)) is None
    assert cal.opening_hours("DE", D(2026, 10, 5)) == (7 * 3600, 20 * 3600)
    assert cal.opening_hours("NL", D(2026, 4, 6)) is not None  # Easter Monday: NL stores open


def test_retail_calendar():
    assert [cal.retail_period_of_week(w) for w in (1, 4, 5, 8, 9, 13, 14, 52, 53)] == [
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        12,
        12,
    ]
    weeks_per_period = [sum(cal.retail_period_of_week(w) == p for w in range(1, 53)) for p in range(1, 13)]
    assert weeks_per_period == [4, 4, 5] * 4
    assert cal.iso_weeks_in_year(2026) == 53 and cal.iso_weeks_in_year(2025) == 52
    rd = cal.retail_day(D(2026, 12, 31))
    assert (rd.retail_year, rd.iso_week, rd.retail_period, rd.retail_quarter) == (2026, 53, 12, 4)
    assert cal.retail_day(D(2027, 1, 1)).retail_year == 2026


def test_target_days():
    assert not cal.is_target_day(D(2026, 4, 3))  # Good Friday
    assert not cal.is_target_day(D(2026, 10, 3))  # Saturday
    assert cal.is_target_day(D(2026, 10, 5))
