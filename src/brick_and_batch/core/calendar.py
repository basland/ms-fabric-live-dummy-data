"""Business calendar: public holidays, store opening hours and the 4-4-5 retail calendar.

Public holidays are national-level (Easter-based plus fixed dates). Each holiday says whether
big DIY stores close that day. Opening hours are local wall-clock times per country and
weekday; DE, AT, CH, PL and BE stores are closed on Sundays, NL, CZ and SE stores are open.

The retail calendar is a 4-4-5 calendar on ISO weeks: retail year = ISO year, periods of
4, 4 and 5 weeks per quarter, and the 53rd week (if any) goes into period 12. Fiscal periods
are calendar months.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache

COUNTRIES = ("NL", "BE", "DE", "AT", "CH", "CZ", "PL", "SE")


def easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


@dataclass(frozen=True)
class Holiday:
    date: dt.date
    country: str
    name: str
    stores_closed: bool


# (month, day, name, stores_closed) or (easter offset as int, name, stores_closed)
_FIXED: dict[str, list[tuple[int, int, str, bool]]] = {
    "NL": [(1, 1, "New Year's Day", True), (12, 25, "Christmas Day", True), (12, 26, "Boxing Day", False)],
    "BE": [
        (1, 1, "New Year's Day", True),
        (5, 1, "Labour Day", True),
        (7, 21, "Belgian National Day", True),
        (8, 15, "Assumption Day", True),
        (11, 1, "All Saints' Day", True),
        (11, 11, "Armistice Day", True),
        (12, 25, "Christmas Day", True),
    ],
    "DE": [
        (1, 1, "Neujahr", True),
        (5, 1, "Tag der Arbeit", True),
        (10, 3, "Tag der Deutschen Einheit", True),
        (12, 25, "1. Weihnachtstag", True),
        (12, 26, "2. Weihnachtstag", True),
    ],
    "AT": [
        (1, 1, "Neujahr", True),
        (1, 6, "Heilige Drei Könige", True),
        (5, 1, "Staatsfeiertag", True),
        (8, 15, "Mariä Himmelfahrt", True),
        (10, 26, "Nationalfeiertag", True),
        (11, 1, "Allerheiligen", True),
        (12, 8, "Mariä Empfängnis", False),
        (12, 25, "Christtag", True),
        (12, 26, "Stefanitag", True),
    ],
    "CH": [
        (1, 1, "Neujahr", True),
        (8, 1, "Bundesfeiertag", True),
        (12, 25, "Weihnachten", True),
        (12, 26, "Stephanstag", True),
    ],
    "CZ": [
        (1, 1, "Nový rok", True),
        (5, 1, "Svátek práce", False),
        (5, 8, "Den vítězství", True),
        (7, 5, "Den slovanských věrozvěstů Cyrila a Metoděje", False),
        (7, 6, "Den upálení mistra Jana Husa", False),
        (9, 28, "Den české státnosti", True),
        (10, 28, "Den vzniku samostatného československého státu", True),
        (11, 17, "Den boje za svobodu a demokracii", False),
        (12, 24, "Štědrý den", False),
        (12, 25, "1. svátek vánoční", True),
        (12, 26, "2. svátek vánoční", True),
    ],
    "PL": [
        (1, 1, "Nowy Rok", True),
        (1, 6, "Święto Trzech Króli", True),
        (5, 1, "Święto Pracy", True),
        (5, 3, "Święto Konstytucji 3 Maja", True),
        (8, 15, "Wniebowzięcie Najświętszej Maryi Panny", True),
        (11, 1, "Wszystkich Świętych", True),
        (11, 11, "Narodowe Święto Niepodległości", True),
        (12, 24, "Wigilia Bożego Narodzenia", True),
        (12, 25, "Boże Narodzenie (pierwszy dzień)", True),
        (12, 26, "Boże Narodzenie (drugi dzień)", True),
    ],
    "SE": [
        (1, 1, "Nyårsdagen", True),
        (1, 6, "Trettondedag jul", False),
        (5, 1, "Första maj", False),
        (6, 6, "Sveriges nationaldag", False),
        (12, 24, "Julafton", True),
        (12, 25, "Juldagen", True),
        (12, 26, "Annandag jul", False),
        (12, 31, "Nyårsafton", False),
    ],
}

_EASTER: dict[str, list[tuple[int, str, bool]]] = {
    "NL": [
        (0, "Eerste Paasdag", True),
        (1, "Tweede Paasdag", False),
        (39, "Hemelvaartsdag", False),
        (49, "Eerste Pinksterdag", True),
        (50, "Tweede Pinksterdag", False),
    ],
    "BE": [(1, "Easter Monday", True), (39, "Ascension Day", True), (50, "Whit Monday", True)],
    "DE": [
        (-2, "Karfreitag", True),
        (1, "Ostermontag", True),
        (39, "Christi Himmelfahrt", True),
        (50, "Pfingstmontag", True),
    ],
    "AT": [
        (1, "Ostermontag", True),
        (39, "Christi Himmelfahrt", True),
        (50, "Pfingstmontag", True),
        (60, "Fronleichnam", True),
    ],
    "CH": [
        (-2, "Karfreitag", True),
        (1, "Ostermontag", True),
        (39, "Auffahrt", True),
        (50, "Pfingstmontag", True),
    ],
    "CZ": [(-2, "Velký pátek", False), (1, "Velikonoční pondělí", True)],
    "PL": [
        (0, "Wielkanoc", True),
        (1, "Poniedziałek Wielkanocny", True),
        (49, "Zielone Świątki", True),
        (60, "Boże Ciało", True),
    ],
    "SE": [
        (-2, "Långfredagen", False),
        (0, "Påskdagen", True),
        (1, "Annandag påsk", False),
        (39, "Kristi himmelsfärds dag", False),
    ],
}


def _swedish_midsummer(year: int) -> list[tuple[dt.date, str, bool]]:
    eve = next(dt.date(year, 6, d) for d in range(19, 26) if dt.date(year, 6, d).weekday() == 4)
    saints = next(
        dt.date(year, m, d)
        for m, d in [(10, 31), *[(11, x) for x in range(1, 7)]]
        if dt.date(year, m, d).weekday() == 5
    )
    return [
        (eve, "Midsommarafton", True),
        (eve + dt.timedelta(days=1), "Midsommardagen", False),
        (saints, "Alla helgons dag", False),
    ]


@lru_cache(maxsize=4096)
def holidays(country: str, year: int) -> dict[dt.date, Holiday]:
    """Public holidays of one country and year."""
    out: dict[dt.date, Holiday] = {}
    for month, day, name, closed in _FIXED[country]:
        d = dt.date(year, month, day)
        out[d] = Holiday(d, country, name, closed)
    e = easter(year)
    for offset, name, closed in _EASTER[country]:
        d = e + dt.timedelta(days=offset)
        out.setdefault(d, Holiday(d, country, name, closed))
    if country == "NL":
        kings = dt.date(year, 4, 27)
        if kings.weekday() == 6:
            kings = dt.date(year, 4, 26)
        out[kings] = Holiday(kings, "NL", "Koningsdag", False)
        if year % 5 == 0:
            out[dt.date(year, 5, 5)] = Holiday(dt.date(year, 5, 5), "NL", "Bevrijdingsdag", False)
    if country == "SE":
        for d, name, closed in _swedish_midsummer(year):
            out[d] = Holiday(d, "SE", name, closed)
    return dict(sorted(out.items()))


def is_holiday(country: str, day: dt.date) -> bool:
    return day in holidays(country, day.year)


# Local opening hours (open, close) in hours per ISO weekday 1..7; None = closed.
_H = tuple[float, float] | None
OPENING_HOURS: dict[str, tuple[_H, _H, _H, _H, _H, _H, _H]] = {
    "NL": ((8, 21), (8, 21), (8, 21), (8, 21), (8, 21), (8, 18), (10, 17)),
    "BE": ((9, 19), (9, 19), (9, 19), (9, 19), (9, 20), (9, 19), None),
    "DE": ((7, 20), (7, 20), (7, 20), (7, 20), (7, 20), (8, 20), None),
    "AT": ((7.5, 19), (7.5, 19), (7.5, 19), (7.5, 19), (7.5, 19), (7.5, 18), None),
    "CH": ((8, 19), (8, 19), (8, 19), (8, 19), (8, 20), (8, 17), None),
    "CZ": ((7, 20), (7, 20), (7, 20), (7, 20), (7, 20), (8, 20), (8, 20)),
    "PL": ((7, 21), (7, 21), (7, 21), (7, 21), (7, 21), (7, 21), None),
    "SE": ((7, 20), (7, 20), (7, 20), (7, 20), (7, 20), (9, 18), (10, 17)),
}


def opening_hours(country: str, day: dt.date) -> tuple[int, int] | None:
    """Opening (open, close) in local seconds of day, or None when the stores are closed."""
    hol = holidays(country, day.year).get(day)
    if hol is not None and hol.stores_closed:
        return None
    hours = OPENING_HOURS[country][day.isoweekday() - 1]
    if hours is None:
        return None
    return int(hours[0] * 3600), int(hours[1] * 3600)


def is_working_day(country: str, day: dt.date) -> bool:
    """Office/DC working day: Monday-Friday and not a public holiday."""
    return day.isoweekday() <= 5 and not is_holiday(country, day)


# -- 4-4-5 retail calendar -------------------------------------------------------------------


def retail_period_of_week(iso_week: int) -> int:
    if iso_week == 53:
        return 12
    quarter, rest = divmod(iso_week - 1, 13)
    return quarter * 3 + (0 if rest < 4 else 1 if rest < 8 else 2) + 1


@dataclass(frozen=True)
class RetailDay:
    retail_year: int
    retail_period: int
    retail_quarter: int
    iso_week: int
    iso_weekday: int


def retail_day(day: dt.date) -> RetailDay:
    year, week, weekday = day.isocalendar()
    period = retail_period_of_week(week)
    return RetailDay(year, period, (period - 1) // 3 + 1, week, weekday)


def iso_weeks_in_year(year: int) -> int:
    return dt.date(year, 12, 28).isocalendar()[1]


# -- Target (TARGET2) days for exchange rates --------------------------------------------------


def is_target_day(day: dt.date) -> bool:
    """TARGET2 settlement day: weekdays except Jan 1, Good Friday, Easter Monday, May 1, Dec 25/26."""
    if day.isoweekday() > 5:
        return False
    e = easter(day.year)
    closed = {
        dt.date(day.year, 1, 1),
        e - dt.timedelta(days=2),
        e + dt.timedelta(days=1),
        dt.date(day.year, 5, 1),
        dt.date(day.year, 12, 25),
        dt.date(day.year, 12, 26),
    }
    return day not in closed
