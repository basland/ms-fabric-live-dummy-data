"""Rendering of persons, businesses, addresses and contact details from keys.

Every attribute is a pure function of (seed, entity key, version): the same customer always
gets the same name, and a move (address version + 1) gets a new address. Nothing is stored.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from brick_and_batch.core.rng import keyed_int, keyed_u64, keyed_unit, keyed_weighted
from brick_and_batch.world import data
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES, format_digits

EMAIL_PROVIDERS = (
    "mailbox",
    "postnet",
    "webmail",
    "inboxly",
    "mailhub",
    "netpost",
    "posteo-mail",
    "homemail",
)
_TRANSLIT = str.maketrans(
    {"ß": "ss", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "æ": "ae", "đ": "d", "'": "", " ": ""}
)


def ascii_slug(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    return "".join(ch for ch in t if ch.isascii() and (ch.isalnum() or ch in ".-")).lower()


def _rank_weights(n: int, flatten: float = 6.0) -> np.ndarray:
    """Zipf-like weights for lists ordered most common first."""
    return 1.0 / (np.arange(n) + flatten)


@dataclass(frozen=True)
class NameLists:
    female: tuple[str, ...]
    male: tuple[str, ...]
    last: tuple[str, ...]
    last_female: tuple[str, ...] | None
    prefixes: tuple[str, ...]
    prefix_weights: tuple[float, ...]


@cache
def name_lists(country: str) -> NameLists:
    d = data.names(country)
    prefixes = d.get("last_name_prefixes") or []
    return NameLists(
        tuple(d["first_names_female"]),
        tuple(d["first_names_male"]),
        tuple(d["last_names"]),
        tuple(d["last_names_female"]) if d.get("last_names_female") else None,
        tuple(p["prefix"] for p in prefixes),
        tuple(float(p["weight"]) for p in prefixes),
    )


@dataclass(frozen=True)
class PlaceLists:
    cities: tuple[str, ...]
    regions: tuple[str, ...]
    city_weights: np.ndarray
    postal_ranges: np.ndarray  # (n, 2)
    postal_format: str
    streets: tuple[str, ...]
    industrial_streets: tuple[str, ...]
    legal_forms: tuple[str, ...]
    legal_weights: tuple[float, ...]
    trades: tuple[str, ...]
    templates: tuple[str, ...]


@cache
def place_lists(country: str) -> PlaceLists:
    d = data.places(country)
    cities = d["cities"]
    b = d["business"]
    return PlaceLists(
        tuple(c["name"] for c in cities),
        tuple(c.get("region", "") for c in cities),
        np.array([float(c["population_k"]) for c in cities]),
        np.array([c["postal_range"] for c in cities], dtype=np.int64),
        d["postal_code_format"],
        tuple(d["street_names"]),
        tuple(d.get("industrial_street_names") or d["street_names"]),
        tuple(f["form"] for f in b["legal_forms"]),
        tuple(float(f["weight"]) for f in b["legal_forms"]),
        tuple(b["trade_words"]),
        tuple(b["name_templates"]),
    )


# -- persons ------------------------------------------------------------------------------------


@dataclass
class Persons:
    first_name: list[str]
    last_name: list[str]
    gender: np.ndarray  # 0 female, 1 male


def persons(seed: int, country: str, keys: Any, salt: str = "person") -> Persons:
    keys = np.asarray(keys, dtype=np.int64)
    nl = name_lists(country)
    gender = (keyed_unit(seed, f"{salt}.gender", keys) < 0.5).astype(np.int8)
    fi_f = keyed_weighted(seed, f"{salt}.first.f", _rank_weights(len(nl.female)), keys)
    fi_m = keyed_weighted(seed, f"{salt}.first.m", _rank_weights(len(nl.male)), keys)
    li = keyed_weighted(seed, f"{salt}.last", _rank_weights(len(nl.last), 12.0), keys)
    first = [nl.male[m] if g else nl.female[f] for g, f, m in zip(gender, fi_f, fi_m)]
    if nl.last_female is not None:
        last = [nl.last[i] if g else nl.last_female[i] for g, i in zip(gender, li)]
    else:
        last = [nl.last[i] for i in li]
    if nl.prefixes:
        u = keyed_unit(seed, f"{salt}.prefix", keys)
        cum = np.cumsum(nl.prefix_weights)
        pi = np.searchsorted(cum, u, side="right")
        last = [f"{nl.prefixes[p]} {ln}" if p < len(nl.prefixes) else ln for p, ln in zip(pi, last)]
    return Persons(first, last, gender)


def sample_person_names(n: int = 200_000, seed: int = 42) -> dict[str, list[str]]:
    """Generated full names per country (used by the name-exclusion test)."""
    out = {}
    for c in COUNTRY_CODES:
        p = persons(seed, c, np.arange(n // len(COUNTRY_CODES)))
        out[c] = [f"{a} {b}" for a, b in zip(p.first_name, p.last_name)]
    return out


# -- addresses ----------------------------------------------------------------------------------


@dataclass
class Addresses:
    street: list[str]
    house_number: list[str]
    postal_code: list[str]
    city: list[str]
    city_index: np.ndarray


def format_postal(fmt: str, number: int, letters: str = "") -> str:
    if fmt == "NNNN AA":
        return f"{number:04d} {letters}"
    if fmt == "NNNNN":
        return f"{number:05d}"
    if fmt == "NNN NN":
        s = f"{number:05d}"
        return f"{s[:3]} {s[3:]}"
    if fmt == "NN-NNN":
        s = f"{number:05d}"
        return f"{s[:2]}-{s[2:]}"
    return f"{number:04d}"


_NL_LETTERS = [
    a + b for a in "ABCDEFGHJKLMNPRTVWXZ" for b in "ABCDEFGHJKLMNPRTVWXZ" if a + b not in ("SA", "SD", "SS")
]


def addresses(
    seed: int,
    country: str,
    keys: Any,
    version: Any = 0,
    *,
    industrial: Any = False,
    city_index: Any = None,
    salt: str = "address",
) -> Addresses:
    keys = np.asarray(keys, dtype=np.int64)
    ver = np.broadcast_to(np.asarray(version, dtype=np.int64), keys.shape)
    pl = place_lists(country)
    if city_index is None:
        ci = keyed_weighted(seed, f"{salt}.city", pl.city_weights, keys, ver)
    else:
        ci = np.broadcast_to(np.asarray(city_index, dtype=np.int64), keys.shape)
    ind = np.broadcast_to(np.asarray(industrial, dtype=bool), keys.shape)
    si = keyed_int(seed, f"{salt}.street", 0, len(pl.streets), keys, ver)
    ii = keyed_int(seed, f"{salt}.istreet", 0, len(pl.industrial_streets), keys, ver)
    u = keyed_unit(seed, f"{salt}.number", keys, ver)
    numbers = (1 + np.floor(np.exp(u * np.log(180)))).astype(np.int64)
    suffix_u = keyed_unit(seed, f"{salt}.suffix", keys, ver)
    lo, hi = pl.postal_ranges[ci, 0], pl.postal_ranges[ci, 1]
    postal = keyed_int(seed, f"{salt}.postal", lo, hi + 1, keys, ver)
    letters = keyed_int(seed, f"{salt}.letters", 0, len(_NL_LETTERS), keys, ver)
    streets = [pl.industrial_streets[i] if f else pl.streets[s] for s, i, f in zip(si, ii, ind)]
    nums = [
        f"{n}{'abc'[int(s * 30) % 3]}"
        if (country == "NL" and s < 0.08)
        else (f"{n}/{int(s * 100) % 9 + 1}" if country in ("CZ", "PL") and s < 0.25 else str(n))
        for n, s in zip(numbers, suffix_u)
    ]
    postal_codes = [
        format_postal(pl.postal_format, int(p), _NL_LETTERS[int(lt)]) for p, lt in zip(postal, letters)
    ]
    cities = [pl.cities[i] for i in ci]
    return Addresses(streets, nums, postal_codes, cities, np.asarray(ci))


# -- contact details --------------------------------------------------------------------------------

_MOBILE = {
    "NL": ("+31 6 ", (4, 4)),
    "BE": ("+32 47", (1, 2, 2, 2)),
    "DE": ("+49 15", (1, 8)),
    "AT": ("+43 66", (1, 7)),
    "CH": ("+41 7", (1, 3, 2, 2)),
    "CZ": ("+420 7", (2, 3, 3)),
    "PL": ("+48 5", (2, 3, 3)),
    "SE": ("+46 7", (1, 3, 2, 2)),
}


def phones(seed: int, country: str, keys: Any, version: Any = 0) -> list[str]:
    keys = np.asarray(keys, dtype=np.int64)
    prefix, groups = _MOBILE[country]
    raw = keyed_u64(seed, "phone", keys, np.broadcast_to(np.asarray(version, dtype=np.int64), keys.shape))
    out = []
    for r in raw.tolist():
        digits = f"{r % 10**12:012d}"
        parts, pos = [], 0
        for g in groups:
            parts.append(digits[pos : pos + g])
            pos += g
        out.append(prefix + parts[0] + (" " + " ".join(parts[1:]) if len(parts) > 1 else ""))
    return out


def emails(
    seed: int, first: list[str], last: list[str], keys: Any, version: Any = 0, domain: list[str] | None = None
) -> list[str]:
    keys = np.asarray(keys, dtype=np.int64)
    ver = np.broadcast_to(np.asarray(version, dtype=np.int64), keys.shape)
    style = keyed_int(seed, "email.style", 0, 5, keys, ver)
    prov = keyed_int(seed, "email.provider", 0, len(EMAIL_PROVIDERS), keys, ver)
    num = keyed_int(seed, "email.num", 1, 99, keys, ver)
    out = []
    for i, (f, last_name) in enumerate(zip(first, last)):
        fs, ls = ascii_slug(f), ascii_slug(last_name)
        s = int(style[i])
        local = (
            f"{fs}.{ls}"
            if s == 0
            else f"{fs[:1]}.{ls}"
            if s == 1
            else f"{fs}{ls}"
            if s == 2
            else f"{fs}.{ls}{int(num[i])}"
            if s == 3
            else f"{ls}.{fs}"
        )
        dom = domain[i] if domain is not None else f"{EMAIL_PROVIDERS[int(prov[i])]}.example"
        out.append(f"{local}@{dom}")
    return out


# -- businesses ---------------------------------------------------------------------------------------


def business_names(seed: int, country: str, keys: Any, city: list[str] | None = None) -> list[str]:
    keys = np.asarray(keys, dtype=np.int64)
    pl = place_lists(country)
    p1 = persons(seed, country, keys, salt="biz.p1")
    p2 = persons(seed, country, keys, salt="biz.p2")
    ti = keyed_int(seed, "biz.template", 0, len(pl.templates), keys)
    tr = keyed_int(seed, "biz.trade", 0, len(pl.trades), keys)
    lf = keyed_weighted(seed, "biz.legal", pl.legal_weights, keys)
    ci = keyed_weighted(seed, "biz.city", pl.city_weights, keys)
    out = []
    for i in range(keys.size):
        tmpl = pl.templates[int(ti[i])]
        out.append(
            _capitalize(
                " ".join(
                    tmpl.format(
                        last_name=p1.last_name[i],
                        last_name2=p2.last_name[i],
                        city=(city[i] if city is not None else pl.cities[int(ci[i])]),
                        trade=pl.trades[int(tr[i])],
                        legal_form=pl.legal_forms[int(lf[i])],
                    ).split()
                )
            )
        )
    return out


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def vat_numbers(seed: int, country: str, keys: Any) -> list[str]:
    keys = np.asarray(keys, dtype=np.int64)
    fmt = COUNTRIES[country].vat_format
    raw = keyed_u64(seed, "vat.digits", keys)
    raw2 = keyed_u64(seed, "vat.digits2", keys)
    return [
        format_digits(fmt, f"{a % 10**12:012d}{b % 10**12:012d}") for a, b in zip(raw.tolist(), raw2.tolist())
    ]


def company_domain(name: str) -> str:
    slug = ascii_slug(name.replace("&", "-").replace(" ", "-"))
    slug = "-".join(p for p in slug.replace(".", "").split("-") if p)[:40]
    return f"{slug}.example"
