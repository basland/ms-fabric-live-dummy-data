"""The world: companies, store network and catalog, rebuilt from the seed on every run."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from brick_and_batch.config import GeneratorConfig, check_history_start
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.world import catalog as catalog_module
from brick_and_batch.world import network as network_module
from brick_and_batch.world.catalog import SEASON_PROFILES, Catalog, build_catalog
from brick_and_batch.world.network import Network, build_network


@dataclass(frozen=True)
class WorldSpec:
    """Size of the fixed world. FULL is the product; MINI keeps tests fast."""

    name: str
    sku_target: int
    departments: int | None = None
    subcategories_per_category: int | None = None
    store_scale: float = 1.0
    customers_per_store: int = 450  # initial customer base per store at scale factor 1


FULL = WorldSpec("full", 35_000)
MINI = WorldSpec(
    "mini", 300, departments=2, subcategories_per_category=2, store_scale=0.25, customers_per_store=150
)

# Monthly multipliers per season profile (Jan..Dec); interpolated to days.
SEASON_MONTHS = {
    "flat": [1.0] * 12,
    "building": [0.75, 0.8, 1.0, 1.1, 1.15, 1.15, 1.05, 1.0, 1.1, 1.05, 0.95, 0.7],
    "garden": [0.3, 0.45, 0.9, 1.9, 2.3, 1.8, 1.2, 0.9, 0.7, 0.5, 0.35, 0.3],
    "heating": [1.3, 1.1, 0.9, 0.7, 0.6, 0.5, 0.5, 0.7, 1.1, 1.5, 1.6, 1.4],
    "winter": [2.5, 2.0, 0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.5, 1.5, 2.4],
    "christmas": [0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.8, 3.5, 5.0],
    "summer": [0.3, 0.3, 0.5, 0.9, 1.5, 2.4, 2.6, 1.8, 0.8, 0.4, 0.3, 0.3],
}
# Store traffic over the year (all departments) and by weekday (Mon..Sun).
TRAFFIC_MONTHS = [0.78, 0.82, 1.0, 1.2, 1.25, 1.12, 1.0, 0.96, 1.0, 1.0, 0.92, 0.9]
TRAFFIC_WEEKDAY = [0.85, 0.85, 0.9, 0.95, 1.1, 1.5, 0.9]


def _interp_month(values: list[float], day: dt.date) -> float:
    """Linear interpolation between mid-month values."""
    mid = 15
    m = day.month - 1
    if day.day >= mid:
        nxt = (m + 1) % 12
        days_in = (dt.date(day.year + (day.month == 12), nxt + 1, 1) - dt.date(day.year, day.month, 1)).days
        w = (day.day - mid) / days_in
        return values[m] * (1 - w) + values[nxt] * w
    prv = (m - 1) % 12
    w = (mid - day.day) / 30.0
    return values[m] * (1 - w) + values[prv] * w


@lru_cache(maxsize=4096)
def season_factors(day: dt.date) -> np.ndarray:
    """Seasonality multiplier per season profile for one day."""
    return np.array([_interp_month(SEASON_MONTHS[p], day) for p in SEASON_PROFILES])


def traffic_season(day: dt.date) -> float:
    return _interp_month(TRAFFIC_MONTHS, day) * TRAFFIC_WEEKDAY[day.weekday()]


class World:
    def __init__(self, config: GeneratorConfig, spec: WorldSpec = FULL) -> None:
        self.config = config
        self.spec = spec
        self.seed = config.seed
        self.catalog: Catalog = build_catalog(
            config.seed, spec.sku_target, spec.departments, spec.subcategories_per_category
        )
        self.network: Network = build_network(config.seed, spec.store_scale)
        self.year_index_cache: dict[int, np.ndarray] = {}
        self.companies: tuple[int, ...] = tuple(range(1, 9))  # the companies simulated (a slice: fewer)
        check_history_start(config.seed, config.history_start_date, spec.store_scale)
        # product launches and store openings are planned up to these years
        self.last_day = min(catalog_module.LAST_DAY, network_module.LAST_DAY)

    def check_day(self, day: dt.date) -> None:
        """Refuse a day beyond the planned world instead of letting the product range run dry."""
        if day > self.last_day:
            raise RuntimeError(
                f"{day} is beyond the last day of the generated world ({self.last_day}): product launches "
                "are planned up to then. A later package version extends the world."
            )

    def digest(self) -> str:
        """SHA-256 over everything the world is built from (catalog and store network).

        Stored in config.json at install and checked on every run: ids, prices and state arrays
        are positional in the world, so a changed world (edited catalog data, other code) must
        never continue an existing installation.

        Floating-point arrays are hashed at float32 precision: their last bits differ between CPUs
        and maths libraries (``log``/``exp``) without changing any generated row, and a runtime
        update must not stop an installation."""
        h = hashlib.sha256()
        for obj in (self.catalog, self.network):
            for f in dataclasses.fields(obj):
                v = getattr(obj, f.name)
                h.update(f.name.encode())
                if isinstance(v, np.ndarray):
                    if np.issubdtype(v.dtype, np.floating):
                        v = v.astype(np.float32)
                    h.update(str(v.dtype).encode())
                    h.update(np.ascontiguousarray(v).tobytes())
                else:
                    h.update(repr(v).encode())
        return h.hexdigest()

    # -- pricing --------------------------------------------------------------------------------
    BASE_YEAR = 2015

    def price_index(self, year: int) -> np.ndarray:
        """Cumulative list-price index per department relative to BASE_YEAR."""
        if year not in self.year_index_cache:
            n_dept = len(self.catalog.departments)
            idx = np.ones(n_dept)
            for y in range(self.BASE_YEAR + 1, year + 1):
                inc = 0.01 + 0.05 * keyed_unit(self.seed, "price.increase", np.arange(n_dept), y)
                idx = idx * (1 + inc)
            self.year_index_cache[year] = idx
        return self.year_index_cache[year]
