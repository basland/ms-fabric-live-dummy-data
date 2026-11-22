"""Simulated time.

Instants are int64 microseconds since the Unix epoch, UTC. Business days are ``datetime.date``
or day ordinals (``date.toordinal()``). All eight countries use Central European Time, so one
rule covers local time: CET (UTC+1) in winter and CEST (UTC+2) from the last Sunday of March
01:00 UTC to the last Sunday of October 01:00 UTC.

Local-to-UTC conversion: a local time that does not exist (spring gap) shifts forward by one
hour; an ambiguous local time (autumn overlap) takes the first occurrence (CEST).
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Any

import numpy as np

US_PER_SECOND = 1_000_000
US_PER_MINUTE = 60 * US_PER_SECOND
US_PER_HOUR = 60 * US_PER_MINUTE
US_PER_DAY = 24 * US_PER_HOUR

EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()
UTC = dt.timezone.utc


def last_sunday(year: int, month: int) -> dt.date:
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() + 1) % 7)


def date_to_us(day: dt.date | int) -> int:
    """Midnight UTC of a date (or day ordinal) in microseconds."""
    ordinal = day if isinstance(day, int) else day.toordinal()
    return (ordinal - EPOCH_ORDINAL) * US_PER_DAY


def dst_bounds(year: int) -> tuple[int, int]:
    """[start, end) of CEST in UTC microseconds."""
    start = date_to_us(last_sunday(year, 3)) + US_PER_HOUR
    end = date_to_us(last_sunday(year, 10)) + US_PER_HOUR
    return start, end


@lru_cache(maxsize=1)
def _dst_table() -> tuple[np.ndarray, np.ndarray]:
    years = range(1970, 2200)
    starts = np.array([dst_bounds(y)[0] for y in years], dtype=np.int64)
    ends = np.array([dst_bounds(y)[1] for y in years], dtype=np.int64)
    return starts, ends


@lru_cache(maxsize=1)
def _year_starts_us() -> np.ndarray:
    return np.array([date_to_us(dt.date(y, 1, 1)) for y in range(1970, 2201)], dtype=np.int64)


def _year_index(instants: np.ndarray) -> np.ndarray:
    """Index of the calendar year (0 = 1970) of UTC instants."""
    return np.clip(np.searchsorted(_year_starts_us(), instants, side="right") - 1, 0, 229)


def is_dst(instants: Any) -> np.ndarray:
    us = np.asarray(instants, dtype=np.int64)
    starts, ends = _dst_table()
    idx = _year_index(us)
    return (us >= starts[idx]) & (us < ends[idx])


def utc_offset_us(instants: Any) -> np.ndarray:
    return np.where(is_dst(instants), 2 * US_PER_HOUR, US_PER_HOUR).astype(np.int64)


def utc_to_local(instants: Any) -> np.ndarray:
    """UTC instants to local wall-clock microseconds (as if UTC)."""
    us = np.asarray(instants, dtype=np.int64)
    return us + utc_offset_us(us)


def local_to_utc(local_us: Any) -> np.ndarray:
    """Local wall-clock microseconds (as if UTC) to UTC instants."""
    local = np.asarray(local_us, dtype=np.int64)
    summer = local - 2 * US_PER_HOUR
    winter = local - US_PER_HOUR
    return np.where(is_dst(summer), summer, winter)


def local_instant(day: Any, seconds_of_day: Any) -> np.ndarray:
    """UTC instants for local times on day ordinals (vectorized)."""
    ordinal = np.asarray(day, dtype=np.int64)
    local = (ordinal - EPOCH_ORDINAL) * US_PER_DAY + np.asarray(
        seconds_of_day, dtype=np.int64
    ) * US_PER_SECOND
    return local_to_utc(local)


def to_datetime(instant_us: int) -> dt.datetime:
    return dt.datetime(1970, 1, 1, tzinfo=UTC) + dt.timedelta(microseconds=int(instant_us))


def local_today(now: dt.datetime | None = None) -> dt.date:
    """Today's date in Europe/Amsterdam (CET/CEST)."""
    now = now or dt.datetime.now(UTC)
    us = int((now - dt.datetime(1970, 1, 1, tzinfo=UTC)) / dt.timedelta(microseconds=1))
    local = int(utc_to_local(np.array([us]))[0])
    return dt.date.fromordinal(EPOCH_ORDINAL + local // US_PER_DAY)


def local_yesterday(now: dt.datetime | None = None) -> dt.date:
    return local_today(now) - dt.timedelta(days=1)


def ordinal_to_date(ordinal: int) -> dt.date:
    return dt.date.fromordinal(int(ordinal))


def days(start: dt.date, end: dt.date) -> list[dt.date]:
    """Inclusive list of dates."""
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
