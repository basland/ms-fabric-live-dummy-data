"""Rendering of persons, businesses, addresses and contact details from keys.

Every attribute is a pure function of (seed, entity key, version): the same customer always
gets the same name, and a move (address version + 1) gets a new address. Nothing is stored.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from brick_and_batch.core.ids import keyed_permutation, person_number
from brick_and_batch.core.rng import keyed_int, keyed_u64, keyed_unit, keyed_weighted
from brick_and_batch.core.text import digit_groups, digits, join, map_unique, pick, scatter, strings, where
from brick_and_batch.world import data
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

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
_TRANSLIT_TEXT = {"ß": "ss", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "æ": "ae", "đ": "d", "'": "", " ": ""}
_TRANSLIT = str.maketrans(_TRANSLIT_TEXT)


_NOT_SLUG = re.compile(r"[^A-Za-z0-9.\-]")  # for ASCII, isalnum() is exactly letters and digits


@lru_cache(maxsize=1 << 16)  # names come from short lists, so slugs repeat all the time
def ascii_slug(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    return _NOT_SLUG.sub("", t.encode("ascii", "ignore").decode("ascii")).lower()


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


@cache
def _name_arrays(country: str) -> tuple[pa.Array, pa.Array]:
    """First names (female, then male) and last names (female forms first, if there are any)."""
    nl = name_lists(country)
    return strings((*nl.female, *nl.male)), strings((*(nl.last_female or ()), *nl.last))


@cache
def _place_arrays(country: str) -> tuple[pa.Array, pa.Array, pa.Array]:
    """Streets (then industrial streets), cities and trade words."""
    pl = place_lists(country)
    return strings((*pl.streets, *pl.industrial_streets)), strings(pl.cities), strings(pl.trades)


# -- persons ------------------------------------------------------------------------------------


@dataclass
class Persons:
    first_name: pa.Array
    last_name: pa.Array
    gender: np.ndarray  # 0 female, 1 male


def persons(seed: int, country: str, keys: Any, salt: str = "person") -> Persons:
    keys = np.asarray(keys, dtype=np.int64)
    nl = name_lists(country)
    gender = (keyed_unit(seed, f"{salt}.gender", keys) < 0.5).astype(np.int8)
    fi_f = keyed_weighted(seed, f"{salt}.first.f", _rank_weights(len(nl.female)), keys)
    fi_m = keyed_weighted(seed, f"{salt}.first.m", _rank_weights(len(nl.male)), keys)
    li = keyed_weighted(seed, f"{salt}.last", _rank_weights(len(nl.last), 12.0), keys)
    male = gender == 1
    first_names, last_names = _name_arrays(country)
    first = pick(first_names, np.where(male, len(nl.female) + fi_m, fi_f))
    last = pick(last_names, np.where(male, len(nl.last_female or ()) + li, li))
    if nl.prefixes:
        u = keyed_unit(seed, f"{salt}.prefix", keys)
        cum = np.cumsum(nl.prefix_weights)
        pi = np.searchsorted(cum, u, side="right")
        last = join(pick([*(f"{p} " for p in nl.prefixes), ""], np.minimum(pi, len(nl.prefixes))), last)
    return Persons(first, last, gender)


def sample_person_names(n: int = 200_000, seed: int = 42) -> dict[str, list[str]]:
    """Generated full names per country (used by the name-exclusion test)."""
    out = {}
    for c in COUNTRY_CODES:
        p = persons(seed, c, np.arange(n // len(COUNTRY_CODES)))
        out[c] = [f"{a} {b}" for a, b in zip(p.first_name.to_pylist(), p.last_name.to_pylist())]
    return out


# -- addresses ----------------------------------------------------------------------------------


@dataclass
class Addresses:
    street: pa.Array
    house_number: pa.Array
    postal_code: pa.Array
    city: pa.Array
    city_index: np.ndarray


def postal_codes(fmt: str, numbers: np.ndarray, letters: pa.Array) -> pa.Array:
    if fmt == "NNNN AA":
        return join(digits(numbers, 4), " ", letters)
    if fmt == "NNNNN":
        return digits(numbers, 5)
    if fmt == "NNN NN":
        return digit_groups(numbers, 5, (3, " ", 2))
    if fmt == "NN-NNN":
        return digit_groups(numbers, 5, (2, "-", 3))
    return digits(numbers, 4)


_SMALL_NUMBERS = strings(str(i) for i in range(200))
_SMALL_NUMBERS_OR_NONE = strings(["", *(str(i) for i in range(1, 100))])
_NL_LETTERS = [
    a + b for a in "ABCDEFGHJKLMNPRTVWXZ" for b in "ABCDEFGHJKLMNPRTVWXZ" if a + b not in ("SA", "SD", "SS")
]
_NL_LETTER_ARRAY = strings(_NL_LETTERS)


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
    street_names, cities, _ = _place_arrays(country)
    streets = pick(street_names, np.where(ind, len(pl.streets) + ii, si))
    if country == "NL":
        suffixes = ["", "a", "b", "c"]
        suffix = np.where(suffix_u < 0.08, 1 + (suffix_u * 30).astype(np.int64) % 3, 0)
    elif country in ("CZ", "PL"):
        suffixes = ["", *(f"/{i}" for i in range(1, 10))]
        suffix = np.where(suffix_u < 0.25, 1 + (suffix_u * 100).astype(np.int64) % 9, 0)
    else:
        suffixes, suffix = [""], np.zeros(keys.size, np.int64)
    nums = join(pick(_SMALL_NUMBERS, numbers), pick(suffixes, suffix))
    codes = postal_codes(pl.postal_format, postal, pick(_NL_LETTER_ARRAY, letters))
    return Addresses(streets, nums, codes, pick(cities, ci), np.asarray(ci))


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


def phones(seed: int, country: str, keys: Any, version: Any = 0) -> pa.Array:
    keys = np.asarray(keys, dtype=np.int64)
    prefix, groups = _MOBILE[country]
    raw = keyed_u64(seed, "phone", keys, np.broadcast_to(np.asarray(version, dtype=np.int64), keys.shape))
    pattern: list[str | int] = [prefix]
    for i, g in enumerate(groups):
        pattern += [" ", g] if i else [g]
    return digit_groups((raw % np.uint64(10**12)).astype(np.int64), 12, pattern)


def customer_emails(
    seed: int,
    first: pa.Array,
    last: pa.Array,
    keys: Any,
    version: Any = 0,
    company_domains: pa.Array | None = None,
) -> pa.Array:
    """E-mail of a customer person (ERP customer, CRM contact behind a business, loyalty member,
    lead): one rule for every system, keyed by the person's name key and contact version. A
    business person uses the company domain, a private person (null) a keyed e-mail provider."""
    keys = np.asarray(keys, dtype=np.int64)
    ver = np.broadcast_to(np.asarray(version, dtype=np.int64), keys.shape)
    provider = keyed_u64(seed, "customer.mailprov", keys, ver) % len(EMAIL_PROVIDERS)
    domain = pick([f"{p}.example" for p in EMAIL_PROVIDERS], provider)
    if company_domains is not None:
        domain = pc.coalesce(company_domains, domain)
    style = keyed_int(seed, "email.style", 0, 5, keys, ver)
    number = keyed_int(seed, "email.num", 1, 99, keys, ver)
    fs, ls = map_unique(ascii_slug, first), map_unique(ascii_slug, last)
    # first.last, f.last, firstlast, first.last7 or last.first
    return join(
        where(style == 4, ls, where(style == 1, pc.utf8_slice_codeunits(fs, 0, 1), fs)),
        pick([".", ""], style == 2),
        where(style == 4, fs, ls),
        pick(_SMALL_NUMBERS_OR_NONE, np.where(style == 3, number, 0)),
        "@",
        domain,
    )


# -- businesses ---------------------------------------------------------------------------------------


# Part of a city a business names itself after ("Bau Berlin Nord GmbH"), per country language.
_QUARTERS = {
    "NL": ("Noord", "Zuid", "Oost", "West", "Centrum"),
    "BE": ("Noord", "Zuid", "Oost", "West", "Centrum"),
    "DE": ("Nord", "Süd", "Ost", "West", "Mitte"),
    "AT": ("Nord", "Süd", "Ost", "West", "Mitte"),
    "CH": ("Nord", "Süd", "Ost", "West", "Mitte"),
    "CZ": ("Sever", "Jih", "Východ", "Západ", "Centrum"),
    "PL": ("Północ", "Południe", "Wschód", "Zachód", "Centrum"),
    "SE": ("Norr", "Syd", "Öst", "Väst", "City"),
}
OWNER_FULL_NAME_SHARE = 0.45  # "Hans Müller Bau GmbH"
OWNER_INITIAL_SHARE = 0.3  # "H. Müller Bau GmbH"
QUARTER_SHARE = 0.75  # "Bau Berlin Nord GmbH"
SECOND_TRADE_SHARE = 0.35  # "Müller Dach & Fassade GmbH"
_AND = {"CZ": "a", "PL": "i"}
CITY_TEMPLATE_WEIGHT = 0.5  # names made of a trade and a city repeat most, so they are rarer


_BROTHERS = ("Gebrüder", "Gebr.", "Bröderna")


@cache
def _business_grammar(country: str) -> tuple[np.ndarray, tuple[bool, ...], tuple[bool, ...]]:
    """Template weights; per template whether the owner's first name can precede the last name
    (not in "Gebrüder Müller"), and whether a trade word can follow the brothers' last name."""
    pl = place_lists(country)
    weights = np.array([CITY_TEMPLATE_WEIGHT if "{city}" in t else 1.0 for t in pl.templates])
    brothers = tuple(any(w in t for w in _BROTHERS) for t in pl.templates)
    owner = tuple("{last_name}" in t and not b for t, b in zip(pl.templates, brothers))
    trade = tuple(b and "{trade}" not in t for t, b in zip(pl.templates, brothers))
    return weights, owner, trade


def business_names(seed: int, country: str, keys: Any, city: pa.Array | None = None) -> pa.Array:
    """Business names from the country grammar. The owner's first name or initial and a part of
    the city widen the grammar, so names rarely repeat even with hundreds of thousands of
    businesses in a country."""
    keys = np.asarray(keys, dtype=np.int64)
    pl = place_lists(country)
    weights, owner_ok, trade_ok = _business_grammar(country)
    p1 = persons(seed, country, keys, salt="biz.p1")
    p2 = persons(seed, country, keys, salt="biz.p2")
    ti = keyed_weighted(seed, "biz.template", weights, keys)
    tr = keyed_int(seed, "biz.trade", 0, len(pl.trades), keys)
    tr2 = keyed_int(seed, "biz.trade2", 0, len(pl.trades), keys)
    trade2_u = keyed_unit(seed, "biz.trade2.share", keys)
    lf = keyed_weighted(seed, "biz.legal", pl.legal_weights, keys)
    ci = keyed_weighted(seed, "biz.city", pl.city_weights, keys)
    owner_u = keyed_unit(seed, "biz.owner", keys)
    quarter_u = keyed_unit(seed, "biz.quarter", keys)
    quarters = _QUARTERS.get(country, _QUARTERS["DE"])
    owner = np.array(owner_ok)[ti]
    full = owner & (owner_u < OWNER_FULL_NAME_SHARE)
    initial = owner & ~full & (owner_u < OWNER_FULL_NAME_SHARE + OWNER_INITIAL_SHARE)
    with_trade = ~owner & np.array(trade_ok)[ti] & (owner_u < OWNER_FULL_NAME_SHARE + OWNER_INITIAL_SHARE)
    _, cities, trades = _place_arrays(country)
    trade = pick(trades, tr)
    last = join(
        where(full, p1.first_name, where(initial, pc.utf8_slice_codeunits(p1.first_name, 0, 1), "")),
        pick(["", " ", ". "], np.where(full, 1, np.where(initial, 2, 0))),
        p1.last_name,
        where(with_trade, join(" ", trade), ""),  # "Gebr. Jansen Bouw B.V."
    )
    simple = np.array(["&" not in t for t in pl.trades])
    second = (trade2_u < SECOND_TRADE_SHARE) & (tr2 != tr) & simple[tr] & simple[tr2]
    trade = join(trade, where(second, join(f" {_AND.get(country, '&')} ", pick(trades, tr2)), ""))
    quarter = np.minimum((quarter_u / QUARTER_SHARE * len(quarters)).astype(np.int64), len(quarters))
    parts = {
        "last_name": last,
        "last_name2": p2.last_name,
        "city": join(
            city if city is not None else pick(cities, ci),
            pick(
                [*(f" {q}" for q in quarters), ""],
                np.where(quarter_u < QUARTER_SHARE, quarter, len(quarters)),
            ),
        ),
        "trade": trade,
        "legal_form": pick(pl.legal_forms, lf),
    }
    names, rows = [], []
    for t in np.unique(ti).tolist():
        sel = np.nonzero(ti == t)[0]
        index = pa.array(sel)
        # odd pieces of the split are the placeholders
        pieces = re.split(r"\{(\w+)\}", pl.templates[t])
        names.append(join(*(parts[x].take(index) if i % 2 else x for i, x in enumerate(pieces))))
        rows.append(sel)
    out = scatter(names, rows)
    return join(pc.utf8_upper(pc.utf8_slice_codeunits(out, 0, 1)), pc.utf8_slice_codeunits(out, 1))


def vat_numbers(seed: int, country: str, keys: Any) -> pa.Array:
    """Unique per country: a keyed bijection of the customer (or prospect) number."""
    keys = np.asarray(keys, dtype=np.int64)
    # "{d8}" takes eight digits, everything else is copied
    pattern = [
        int(x) if i % 2 else x for i, x in enumerate(re.split(r"\{d(\d+)\}", COUNTRIES[country].vat_format))
    ]
    k = sum(g for g in pattern if isinstance(g, int))
    nums = keyed_permutation(seed, f"vat.{country}", person_number(keys, 10**k), 10**k)
    return digit_groups(nums, k, pattern)


def company_domains(names: pa.Array) -> pa.Array:
    """:func:`company_domain` of many names."""
    t = pc.replace_substring_regex(names, "[& ]", "-")
    for a, b in _TRANSLIT_TEXT.items():
        if a != " ":
            t = pc.replace_substring(t, a, b)
    t = pc.replace_substring_regex(pc.utf8_normalize(t, form="NFKD"), r"[^A-Za-z0-9\-]", "")
    t = pc.replace_substring_regex(pc.ascii_lower(t), "-+", "-")
    t = pc.utf8_slice_codeunits(pc.utf8_trim(t, "-"), 0, 40)
    return join(pc.utf8_trim(t, "-"), ".example")


def company_domain(name: str) -> str:
    """``bau-berlin-nord-gmbh.example``"""
    return company_domains(strings([name]))[0].as_py()
