"""Store network: big DIY stores per country plus one distribution centre (DC) per country.

The base network (stores opened before 2025) reaches the per-country targets (about 60 stores
in total). From 2025 on, 1-2 stores open per year (rows appear about six months before the
opening; double traffic for two weeks, then a ramp-up over twelve months) and about one store
closes every three years (four weeks of clearance at 30% off, then closed). The schedule is a
pure function of the seed, so the network is the same for every run.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyarrow as pa

from brick_and_batch.core.ids import dc_code, make_id, store_code
from brick_and_batch.core.rng import keyed_int, keyed_unit, keyed_weighted
from brick_and_batch.core.text import by_group
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES
from brick_and_batch.world.people import addresses, place_lists

DYNAMIC_FROM_YEAR = 2025
HORIZON_YEAR = 2075  # store openings and closures are planned up to this year
LAST_DAY = dt.date(HORIZON_YEAR, 12, 31)
ANNOUNCE_DAYS = 183
CLEARANCE_DAYS = 28
DC_NUMBER = 900


@dataclass
class Network:
    warehouse_id: np.ndarray
    company: np.ndarray  # company index 1..8
    country: list[str]
    code: list[str]
    name: list[str]
    is_dc: np.ndarray
    city_index: np.ndarray
    street: list[str]
    house_number: list[str]
    postal_code: list[str]
    city: list[str]
    opened: np.ndarray  # day ordinal
    closed: np.ndarray  # day ordinal of closing (first closed day), or a far-future sentinel
    created: np.ndarray  # day ordinal the row appears in the ERP
    sales_area: np.ndarray
    registers: np.ndarray
    traffic: np.ndarray  # relative traffic weight (stores)

    @property
    def size(self) -> int:
        return int(self.warehouse_id.size)

    # warehouses of the companies a slice simulates (None: all); see sim.slices
    active: np.ndarray | None = None

    def open_mask(self, day: int) -> np.ndarray:
        m = (self.opened <= day) & (day < self.closed)
        return m if self.active is None else m & self.active

    def stores(self) -> np.ndarray:
        return np.nonzero(~self.is_dc if self.active is None else ~self.is_dc & self.active)[0]


FAR_FUTURE = dt.date(9999, 12, 31).toordinal()


def build_network(seed: int, store_scale: float = 1.0) -> Network:
    rows: list[dict] = []
    # base network
    for c in COUNTRY_CODES:
        country = COUNTRIES[c]
        target = max(1, round(country.store_target * store_scale))
        pl = place_lists(c)
        dc_city = int(keyed_int(seed, "dc.city", 1, min(8, len(pl.cities)), country.company_index)[0])
        rows.append(
            dict(
                country=c,
                number=DC_NUMBER,
                dc=True,
                city=dc_city,
                opened=dt.date(2001, 3, 1).toordinal()
                + int(keyed_int(seed, "dc.opened", 0, 1500, country.company_index)[0]),
            )
        )
        for i in range(target):
            opened = int(
                keyed_int(
                    seed,
                    "store.opened",
                    dt.date(1998, 1, 1).toordinal(),
                    dt.date(2024, 6, 30).toordinal(),
                    country.company_index,
                    i,
                )[0]
            )
            rows.append(dict(country=c, number=i + 1, dc=False, city=i % len(pl.cities), opened=opened))
    # dynamic openings
    next_number = {c: max(1, round(COUNTRIES[c].store_target * store_scale)) + 1 for c in COUNTRY_CODES}
    weights = np.array([COUNTRIES[c].store_target for c in COUNTRY_CODES], dtype=float)
    for year in range(DYNAMIC_FROM_YEAR, HORIZON_YEAR + 1):
        k = 1 + int(keyed_unit(seed, "store.openings", year)[0] < 0.5)
        for j in range(k):
            c = COUNTRY_CODES[int(keyed_weighted(seed, "store.open.country", weights, year, j)[0])]
            pl = place_lists(c)
            n = next_number[c]
            next_number[c] += 1
            day = dt.date(year, 3, 1).toordinal() + int(keyed_int(seed, "store.open.day", 0, 240, year, j)[0])
            rows.append(dict(country=c, number=n, dc=False, city=(n - 1) % len(pl.cities), opened=day))

    n = len(rows)
    company = np.array([COUNTRIES[r["country"]].company_index for r in rows], dtype=np.int64)
    number = np.array([r["number"] for r in rows], dtype=np.int64)
    is_dc = np.array([r["dc"] for r in rows])
    opened = np.array([r["opened"] for r in rows], dtype=np.int64)
    closed = np.full(n, FAR_FUTURE, dtype=np.int64)
    # closures: about one every three years among stores open for at least five years
    for year in range(DYNAMIC_FROM_YEAR, HORIZON_YEAR + 1):
        if keyed_unit(seed, "store.closure", year)[0] >= 1 / 3:
            continue
        day = dt.date(year, 4, 1).toordinal() + int(keyed_int(seed, "store.close.day", 0, 200, year)[0])
        cand = np.nonzero(~is_dc & (opened < day - 5 * 365) & (closed == FAR_FUTURE))[0]
        if cand.size:
            closed[cand[int(keyed_int(seed, "store.close.pick", 0, cand.size, year)[0])]] = day

    ids = make_id(company, number)
    city_index = np.array([r["city"] for r in rows], dtype=np.int64)

    def part(country: int, m: np.ndarray) -> dict[str, pa.Array]:
        c = COUNTRY_CODES[country]
        a = addresses(seed, c, ids[m], 0, industrial=True, city_index=city_index[m], salt="warehouse.address")
        return {"street": a.street, "house": a.house_number, "postal": a.postal_code, "city": a.city}

    columns = by_group([COUNTRY_CODES.index(r["country"]) for r in rows], part)
    street, house, postal, city = (columns[k].to_pylist() for k in ("street", "house", "postal", "city"))
    codes = [dc_code(r["country"]) if r["dc"] else store_code(r["country"], r["number"]) for r in rows]
    names = [f"Brick & Batch DC {ci}" if r["dc"] else f"Brick & Batch {ci}" for r, ci in zip(rows, city)]
    # disambiguate stores in the same city
    seen: dict[str, int] = {}
    for i, nm in enumerate(names):
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            names[i] = f"{nm} {seen[nm]}"
    size_u = keyed_unit(seed, "store.size", ids)
    sales_area = np.where(is_dc, 0, np.round((6000 + size_u * 8000) / 100) * 100).astype(np.int64)
    registers = np.where(is_dc, 0, 6 + np.round(size_u * 10)).astype(np.int64)
    pop = np.array([place_lists(r["country"]).city_weights[r["city"]] for r in rows])
    traffic = np.where(is_dc, 0.0, (0.6 + 0.8 * size_u) * (0.75 + 0.25 * np.minimum(pop / 400.0, 2.0)))
    return Network(
        warehouse_id=ids,
        company=company,
        country=[r["country"] for r in rows],
        code=codes,
        name=names,
        is_dc=is_dc,
        city_index=city_index,
        street=street,
        house_number=house,
        postal_code=postal,
        city=city,
        opened=opened,
        closed=closed,
        created=opened - ANNOUNCE_DAYS,
        sales_area=sales_area,
        registers=registers,
        traffic=traffic,
    )


def first_day_with_stores(network: Network) -> dt.date:
    """The first day on which every company has an open store (the base network opens stores
    from 1998 on; a company without a store cannot register customers or convert prospects)."""
    stores = ~network.is_dc
    firsts = [int(network.opened[stores & (network.company == c)].min()) for c in np.unique(network.company)]
    return dt.date.fromordinal(max(firsts))


@lru_cache(maxsize=16)
def earliest_day(seed: int, store_scale: float = 1.0) -> dt.date:
    """:func:`first_day_with_stores` of the network of a seed (cached; the network is small)."""
    return first_day_with_stores(build_network(seed, store_scale))


def traffic_factor(network: Network, day: int) -> np.ndarray:
    """Opening effects: double traffic for two weeks, then a ramp from 60% to 100% over a year."""
    age = day - network.opened
    ramp = np.where(age < 14, 2.0, np.where(age < 365, 0.6 + 0.4 * (age - 14) / 351.0, 1.0))
    clearance = np.where((network.closed - day <= CLEARANCE_DAYS) & (network.closed > day), 1.6, 1.0)
    return np.where(network.open_mask(day), ramp * clearance, 0.0)
