"""Product world: hierarchy, brands and SKUs generated from the hand-curated catalog grammar.

The grammar (``data/catalog.json``) defines 15 departments > ~90 categories > ~400
subcategories. Each subcategory has a sales unit, purchase unit, price range, relative SKU
count and popularity, name templates with slot lists and, for live plants, bulbs and seeds, the
flag ``reduced_vat`` (sold at the reduced VAT rate of the country). SKU names are drawn without
replacement from the template combinations, so names are unique within a subcategory.
"""

from __future__ import annotations

import datetime as dt
import functools
from dataclasses import dataclass
from typing import Any

import numpy as np

from brick_and_batch.core.ids import keyed_permutation, make_id, sku_numbers
from brick_and_batch.core.money import price_point
from brick_and_batch.core.rng import Stream, keyed_int, keyed_u64, keyed_unit
from brick_and_batch.world import data

UOM_CODES = {
    "piece": "PCE",
    "meter": "M",
    "m2": "M2",
    "kg": "KG",
    "liter": "L",
    "bag": "BAG",
    "roll": "ROLL",
    "pack": "PACK",
    "pallet": "PAL",
}
SEASON_PROFILES = ("flat", "building", "garden", "heating", "winter", "christmas", "summer")
TIER_PRICE = {"budget": 0.80, "value": 0.86, "mid": 1.00, "premium": 1.30}
OWN_LABEL_SHARE = 0.18
OWN_LABEL = "Brick & Batch"
LAUNCH_RATE = 0.08
LAUNCH_FROM = 2020
LAUNCH_HORIZON = 2040  # yearly launches are generated up to this year; the range shrinks after it
LAST_DAY = dt.date(LAUNCH_HORIZON, 12, 31)
BASE_LAUNCH_FROM = dt.date(2008, 1, 1)  # the range of 2020 was launched from 2008 to 2019
FIRST_DAY = dt.date(2009, 1, 1)  # from here every department has a few thousand products (full world)
LIFETIME_DAYS = 12.5 * 365.25
DISCONTINUE_AFTER_DAYS = 120
MARGIN = {"budget": 0.36, "value": 0.48, "mid": 0.39, "premium": 0.42}
SEASON_LAUNCH_MONTHS = {
    "garden": (2, 3),
    "heating": (8, 9),
    "christmas": (9, 10),
    "summer": (3, 4),
    "winter": (9, 10),
}


@dataclass
class Category:
    code: str
    name: str
    level: int
    parent: int  # index into categories, -1 for departments
    department: int  # index into departments
    season: int  # index into SEASON_PROFILES
    business_share: float


@dataclass
class Catalog:
    categories: list[Category]
    departments: list[int]  # category indexes of departments
    subcategories: list[int]  # category indexes of subcategories
    brand_names: list[str]
    brand_tiers: list[str]
    brand_origins: list[str]
    own_label_brand: int
    # product arrays (length = number of SKUs)
    product_id: np.ndarray
    sku: np.ndarray
    name: list[str]
    subcategory: np.ndarray  # category index
    department: np.ndarray  # department number 0..14
    brand: np.ndarray
    uom: list[str]
    purchase_uom: list[str]
    purchase_factor: np.ndarray
    ean: list[str]
    is_own_label: np.ndarray
    base_price: np.ndarray  # EUR cents incl. VAT, central list, base year
    popularity: np.ndarray
    season: np.ndarray
    business_share: np.ndarray
    reduced_vat: np.ndarray
    launch: np.ndarray  # day ordinal
    phase_out: np.ndarray  # day ordinal the product goes into phase-out (no reorders)
    discontinued: np.ndarray  # day ordinal the product is discontinued (no sales)
    supplier: np.ndarray  # primary supplier index
    margin: np.ndarray  # target gross margin on the net price
    supplier_names: list[str]
    supplier_info: list[dict[str, Any]]

    @property
    def size(self) -> int:
        return int(self.product_id.size)

    def category_id(self, index: Any) -> np.ndarray:
        return make_id(0, np.asarray(index, dtype=np.int64) + 1)

    @functools.cached_property
    def uom_array(self) -> np.ndarray:
        """Unit of measure per product as a numpy array (built once)."""
        return np.array(self.uom)


def _ean13(body12: str) -> str:
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(body12))
    return body12 + str((10 - total % 10) % 10)


def _combos(sub: dict[str, Any]) -> list[tuple[str, list[list[str]]]]:
    out = []
    slots = sub["slots"]
    for tmpl in sub["templates"]:
        names = [part.split("}")[0] for part in tmpl.split("{")[1:]]
        names = [n for n in names if n != "brand"]
        out.append((tmpl, [list(slots[n]) for n in names]))
    return out


def _render(tmpl: str, slot_names: list[str], values: list[str], brand: str) -> str:
    kwargs = dict(zip(slot_names, values))
    kwargs["brand"] = brand
    return " ".join(tmpl.format(**kwargs).split())


def build_catalog(
    seed: int,
    sku_target: int,
    departments: int | None = None,
    max_subcategories_per_category: int | None = None,
) -> Catalog:
    cat = data.catalog()
    br = data.brands()
    depts = cat["departments"][: departments or len(cat["departments"])]

    categories: list[Category] = []
    dept_idx: list[int] = []
    sub_idx: list[int] = []
    sub_specs: list[dict[str, Any]] = []
    for d_no, d in enumerate(depts):
        d_season = SEASON_PROFILES.index(d.get("season_profile", "flat"))
        d_share = float(d.get("business_share", 0.4))
        categories.append(Category(d["code"], d["name"], 1, -1, d_no, d_season, d_share))
        di = len(categories) - 1
        dept_idx.append(di)
        for c in d["categories"]:
            categories.append(Category(c["code"], c["name"], 2, di, d_no, d_season, d_share))
            ci = len(categories) - 1
            subs = c["subcategories"][: max_subcategories_per_category or len(c["subcategories"])]
            for s in subs:
                season = SEASON_PROFILES.index(s.get("season_profile", d.get("season_profile", "flat")))
                categories.append(
                    Category(
                        s["code"], s["name"], 3, ci, d_no, season, float(s.get("business_share", d_share))
                    )
                )
                sub_idx.append(len(categories) - 1)
                sub_specs.append(s)

    brands = br["brands"]
    brand_names = [b["name"] for b in brands] + [br["own_label"]["name"]]
    brand_tiers = [b.get("tier", "mid") for b in brands] + [br["own_label"].get("tier", "value")]
    brand_origins = [b.get("origin", "DE") for b in brands] + ["NL"]
    own = len(brand_names) - 1
    dept_codes = [d["code"] for d in depts]
    brands_by_dept = {
        code: [i for i, b in enumerate(brands) if code in b["departments"]] for code in dept_codes
    }

    # SKU counts per subcategory: the active range plus yearly launches until LAUNCH_HORIZON
    universe = round(sku_target * (1 + LAUNCH_RATE * (LAUNCH_HORIZON - LAUNCH_FROM + 1)))
    weights = np.array([float(s.get("sku_weight", 1.0)) for s in sub_specs])
    counts = np.maximum(3, np.round(weights / weights.sum() * universe)).astype(np.int64)

    names: list[str] = []
    seen: set[str] = set()
    sub_of: list[int] = []
    brand_of: list[int] = []
    rows: list[tuple[str, str, int, float, float, float, float]] = []
    for k, (ci, s) in enumerate(zip(sub_idx, sub_specs)):
        n = int(counts[k])
        d_code = dept_codes[categories[ci].department]
        pool = brands_by_dept.get(d_code) or list(range(len(brands)))
        combos = _combos(s)
        sizes = [int(np.prod([len(v) for v in slots])) if slots else 1 for _, slots in combos]
        total = sum(sizes)
        rs = Stream(seed, "catalog.names", k)
        # oversample: brands make most combinations unique anyway
        picks = rs.sample(total, n * 3) if total <= 200_000 else rs.integers(0, total, n * 3)
        is_own = rs.bernoulli(OWN_LABEL_SHARE, n * 3)
        brand_pick = rs.integers(0, len(pool), n * 3)
        made = 0
        for j, idx in enumerate(picks.tolist()):
            if made >= n:
                break
            t = 0
            while idx >= sizes[t]:
                idx -= sizes[t]
                t += 1
            tmpl, slots = combos[t]
            slot_names = [p.split("}")[0] for p in tmpl.split("{")[1:] if p.split("}")[0] != "brand"]
            values = []
            for lst in reversed(slots):
                idx, r = divmod(idx, len(lst))
                values.append(lst[r])
            values.reverse()
            b = own if is_own[j] else pool[int(brand_pick[j])]
            name = _render(tmpl, slot_names, values, brand_names[b])
            if "{brand}" not in tmpl:
                name = f"{brand_names[b]} {name}"
            if name in seen:
                continue
            seen.add(name)
            names.append(name)
            sub_of.append(ci)
            brand_of.append(b)
            made += 1
        lo, hi = s["price_range_eur"]
        rows += [
            (
                UOM_CODES[s["uom"]],
                UOM_CODES[s.get("purchase_uom", s["uom"])],
                int(s.get("purchase_uom_factor", 1)),
                float(lo),
                float(hi),
                float(s.get("popularity", 1.0)),
                0.0,
            )
        ] * made

    n = len(names)
    idx = np.arange(n, dtype=np.int64)
    sub_arr = np.array(sub_of, dtype=np.int64)
    brand_arr = np.array(brand_of, dtype=np.int64)
    tiers = np.array([TIER_PRICE.get(brand_tiers[b], 1.0) for b in brand_of])
    lo = np.array([r[3] for r in rows])
    hi = np.array([r[4] for r in rows])
    u = keyed_unit(seed, "product.price", idx)
    eur = np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))) * tiers
    base_price = price_point(np.round(eur * 100).astype(np.int64), "EUR")
    pop = np.array([r[5] for r in rows]) * np.exp(1.1 * (keyed_unit(seed, "product.pop", idx) * 2 - 1) * 1.7)
    launch_days, phase_out = _lifecycle(
        seed, idx, sku_target, np.array([categories[c].season for c in sub_of], dtype=np.int64)
    )
    ean_body = keyed_permutation(seed, "product.ean", idx, 10**11)  # unique EANs
    reduced_by_sub = {ci: bool(s.get("reduced_vat", False)) for ci, s in zip(sub_idx, sub_specs)}
    return Catalog(
        categories=categories,
        departments=dept_idx,
        subcategories=sub_idx,
        brand_names=brand_names,
        brand_tiers=brand_tiers,
        brand_origins=brand_origins,
        own_label_brand=own,
        product_id=make_id(0, idx + 1),
        sku=sku_numbers(seed, idx),
        name=names,
        subcategory=sub_arr,
        department=np.array([categories[c].department for c in sub_of], dtype=np.int64),
        brand=brand_arr,
        uom=[r[0] for r in rows],
        purchase_uom=[r[1] for r in rows],
        purchase_factor=np.array([r[2] for r in rows], dtype=np.int64),
        ean=[_ean13(f"2{int(b):011d}") for b in ean_body],
        is_own_label=brand_arr == own,
        base_price=base_price,
        popularity=pop,
        season=np.array([categories[c].season for c in sub_of], dtype=np.int64),
        business_share=np.array([categories[c].business_share for c in sub_of]),
        reduced_vat=np.array([reduced_by_sub[c] for c in sub_of], dtype=bool),
        launch=launch_days,
        phase_out=phase_out,
        discontinued=phase_out + DISCONTINUE_AFTER_DAYS,
        supplier=_assign_suppliers(
            seed, brand_arr, np.array([categories[c].department for c in sub_of]), brand_names, dept_codes
        ),
        margin=np.array([MARGIN[brand_tiers[b]] for b in brand_of])
        * (0.9 + 0.2 * keyed_unit(seed, "product.margin", idx)),
        supplier_names=[x["name"] for x in data.suppliers()["suppliers"]],
        supplier_info=data.suppliers()["suppliers"],
    )


def _lifecycle(
    seed: int, idx: np.ndarray, active_target: int, season: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Launch and phase-out days. The first ``active_target`` products (in keyed order) are the
    range at 2020; the rest launch at LAUNCH_RATE per year from 2020 with seasonal launch months.
    Lifetimes are exponential (mean 12.5 years), so the active range stays about constant."""
    n = idx.size
    order = np.argsort(keyed_u64(seed, "product.lifecycle.order", idx), kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    base = rank < active_target
    per_year = max(1, round(active_target * LAUNCH_RATE))
    year = LAUNCH_FROM + np.maximum(rank - active_target, 0) // per_year
    u = keyed_unit(seed, "product.launch.day", idx)
    month_start = np.array([SEASON_LAUNCH_MONTHS.get(SEASON_PROFILES[p], (1, 12))[0] for p in season])
    month_end = np.array([SEASON_LAUNCH_MONTHS.get(SEASON_PROFILES[p], (1, 12))[1] for p in season])
    first = np.array([dt.date(int(y), int(m), 1).toordinal() for y, m in zip(year, month_start)])
    last = np.array(
        [
            (dt.date(int(y) + (int(m) == 12), int(m) % 12 + 1, 1) - dt.timedelta(days=1)).toordinal()
            for y, m in zip(year, month_end)
        ]
    )
    new_launch = first + np.floor(u * (last - first + 1)).astype(np.int64)
    base_launch = keyed_int(
        seed, "product.launch", BASE_LAUNCH_FROM.toordinal(), dt.date(2019, 12, 31).toordinal(), idx
    )
    launch = np.where(base, base_launch, new_launch)
    life = np.floor(-np.log1p(-keyed_unit(seed, "product.lifetime", idx)) * LIFETIME_DAYS).astype(np.int64)
    phase_out = np.where(base, dt.date(2020, 1, 1).toordinal() + life, launch + np.maximum(life, 730))
    return launch, phase_out


def _assign_suppliers(
    seed: int, brand: np.ndarray, department: np.ndarray, brand_names: list[str], dept_codes: list[str]
) -> np.ndarray:
    sup = data.suppliers()["suppliers"]
    by_brand = {b: i for i, s in enumerate(sup) for b in s["brands"] if b != OWN_LABEL}
    own = [i for i, s in enumerate(sup) if OWN_LABEL in s["brands"]]
    own_by_dept = {d: [i for i in own if d in sup[i].get("departments", [])] or own for d in dept_codes}
    out = np.empty(brand.size, dtype=np.int64)
    pick = keyed_u64(seed, "product.ownsupplier", np.arange(brand.size))
    for k, (b, d) in enumerate(zip(brand.tolist(), department.tolist())):
        name = brand_names[b]
        if name == OWN_LABEL:
            cands = own_by_dept[dept_codes[d]]
            out[k] = cands[int(pick[k]) % len(cands)]
        else:
            out[k] = by_brand.get(name, own[0] if own else 0)
    return out
