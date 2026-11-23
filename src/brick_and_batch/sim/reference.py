"""Reference data: countries, currencies, units, VAT rates, brands, suppliers, product suppliers."""

from __future__ import annotations

import datetime as dt
from functools import cache

import numpy as np

from brick_and_batch.core.ids import make_id, supplier_number
from brick_and_batch.core.rng import keyed_int
from brick_and_batch.schema.code_lists import CODE_LISTS
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.master import ERP_EPOCH, office_time
from brick_and_batch.world import people

D = dt.date
EU = {"NL", "BE", "DE", "AT", "CZ", "PL", "SE", "IT", "FR", "ES", "DK"}
COUNTRY_CURRENCY = {
    "NL": "EUR",
    "BE": "EUR",
    "DE": "EUR",
    "AT": "EUR",
    "CH": "CHF",
    "CZ": "CZK",
    "PL": "PLN",
    "SE": "SEK",
    "US": "USD",
    "CN": "CNY",
    "IT": "EUR",
    "FR": "EUR",
    "ES": "EUR",
    "DK": "DKK",
}
CURRENCY_DECIMALS = {"CZK": 2}
DECIMAL_UNITS = {"M", "M2", "KG", "L"}

# (country, class, rate %, valid_from, valid_to)
VAT_HISTORY: list[tuple[str, str, float, dt.date, dt.date | None]] = [
    ("NL", "STANDARD", 19, D(2000, 1, 1), D(2012, 9, 30)),
    ("NL", "STANDARD", 21, D(2012, 10, 1), None),
    ("NL", "REDUCED", 6, D(2000, 1, 1), D(2018, 12, 31)),
    ("NL", "REDUCED", 9, D(2019, 1, 1), None),
    ("BE", "STANDARD", 21, D(2000, 1, 1), None),
    ("BE", "REDUCED", 6, D(2000, 1, 1), None),
    ("DE", "STANDARD", 19, D(2007, 1, 1), D(2020, 6, 30)),
    ("DE", "STANDARD", 16, D(2020, 7, 1), D(2020, 12, 31)),
    ("DE", "STANDARD", 19, D(2021, 1, 1), None),
    ("DE", "REDUCED", 7, D(2007, 1, 1), D(2020, 6, 30)),
    ("DE", "REDUCED", 5, D(2020, 7, 1), D(2020, 12, 31)),
    ("DE", "REDUCED", 7, D(2021, 1, 1), None),
    ("AT", "STANDARD", 20, D(2000, 1, 1), None),
    ("AT", "REDUCED", 13, D(2016, 1, 1), None),
    ("CH", "STANDARD", 8.0, D(2011, 1, 1), D(2017, 12, 31)),
    ("CH", "STANDARD", 7.7, D(2018, 1, 1), D(2023, 12, 31)),
    ("CH", "STANDARD", 8.1, D(2024, 1, 1), None),
    ("CH", "REDUCED", 2.5, D(2011, 1, 1), D(2023, 12, 31)),
    ("CH", "REDUCED", 2.6, D(2024, 1, 1), None),
    ("CZ", "STANDARD", 21, D(2013, 1, 1), None),
    ("CZ", "REDUCED", 15, D(2013, 1, 1), D(2023, 12, 31)),
    ("CZ", "REDUCED", 12, D(2024, 1, 1), None),
    ("PL", "STANDARD", 23, D(2011, 1, 1), None),
    ("PL", "REDUCED", 8, D(2011, 1, 1), None),
    ("SE", "STANDARD", 25, D(2000, 1, 1), None),
    ("SE", "REDUCED", 12, D(2000, 1, 1), None),
]


@cache
def vat_units(country: str, reduced: bool, ordinal: int) -> int:
    """VAT rate in percent units (scale 4) valid on a day."""
    cls = "REDUCED" if reduced else "STANDARD"
    day = dt.date.fromordinal(ordinal)
    best = None
    for c, k, rate, frm, to in VAT_HISTORY:
        if c == country and k == cls and frm <= day and (to is None or day <= to):
            return round(rate * 10000)
        if c == country and k == cls and (best is None or frm < best[0]):
            best = (frm, rate)
    return round(best[1] * 10000) if best else 0


def emit_reference(ctx: Context) -> None:
    if ctx.state.meta.get("reference_done"):
        return
    _countries(ctx)
    _currencies(ctx)
    _units(ctx)
    _vat(ctx)
    _brands(ctx)
    _suppliers(ctx)
    ctx.state.meta["reference_done"] = True


def _rows(ctx: Context, table: str, key: str, cols: dict, n: int, created=ERP_EPOCH) -> None:
    ids = make_id(0, np.arange(1, n + 1))
    ts = office_time(ctx.seed, f"{table}.created", np.full(n, created), ids)
    ctx.out.add_rows(table, {key: ids, **cols, "created_on": ts, "modified_on": ts})


def _country_currency(country: str) -> str:
    known = {c for c, _ in CODE_LISTS["currency"]}
    cur = COUNTRY_CURRENCY.get(country, "EUR")
    return cur if cur in known else ("EUR" if country in EU else "USD")


def _countries(ctx: Context) -> None:
    items = CODE_LISTS["country"]
    _rows(
        ctx,
        "erp.country",
        "country_id",
        {
            "country_code": [c for c, _ in items],
            "name": [n for _, n in items],
            "currency_code": [_country_currency(c) for c, _ in items],
            "is_eu_member": np.array([c in EU for c, _ in items]),
        },
        len(items),
    )


def _currencies(ctx: Context) -> None:
    items = CODE_LISTS["currency"]
    _rows(
        ctx,
        "erp.currency",
        "currency_id",
        {
            "currency_code": [c for c, _ in items],
            "name": [n for _, n in items],
            "decimals": np.array([CURRENCY_DECIMALS.get(c, 2) for c, _ in items]),
        },
        len(items),
    )


def _units(ctx: Context) -> None:
    items = CODE_LISTS["unit_of_measure"]
    _rows(
        ctx,
        "erp.unit_of_measure",
        "unit_of_measure_id",
        {
            "unit_code": [c for c, _ in items],
            "name": [n for _, n in items],
            "allows_decimals": np.array([c in DECIMAL_UNITS for c, _ in items]),
        },
        len(items),
    )


def _vat(ctx: Context) -> None:
    rows = sorted(VAT_HISTORY, key=lambda r: (r[0], r[1], r[3]))
    n = len(rows)
    ids = make_id(0, np.arange(1, n + 1))
    created = np.array([max(ERP_EPOCH, (r[3] - dt.timedelta(days=30)).toordinal()) for r in rows])
    ts = office_time(ctx.seed, "vat_rate.created", created, ids)
    closed = np.array([r[4] is not None for r in rows])
    from brick_and_batch.sim.frame import Masked

    mod = np.where(
        closed,
        office_time(
            ctx.seed,
            "vat_rate.closed",
            np.array([max(c, (r[4] or r[3]).toordinal() - 30) for c, r in zip(created, rows)]),
            ids,
        ),
        ts,
    )
    ctx.out.add_rows(
        "erp.vat_rate",
        {
            "vat_rate_id": ids,
            "country_code": [r[0] for r in rows],
            "vat_class": [r[1] for r in rows],
            "rate": np.array([round(r[2] * 10000) for r in rows]),
            "valid_from": np.array([r[3].toordinal() for r in rows]),
            "valid_to": Masked(np.array([(r[4] or r[3]).toordinal() for r in rows]), ~closed),
            "created_on": ts,
            "modified_on": np.maximum(mod, ts),
        },
    )


def _brands(ctx: Context) -> None:
    cat = ctx.world.catalog
    n = len(cat.brand_names)
    _rows(
        ctx,
        "erp.brand",
        "brand_id",
        {
            "name": cat.brand_names,
            "brand_tier": cat.brand_tiers,
            "is_own_label": np.arange(n) == cat.own_label_brand,
            "origin_country_code": cat.brand_origins,
        },
        n,
    )


def supplier_ids(n: int) -> np.ndarray:
    return make_id(0, np.arange(1, n + 1))


def _suppliers(ctx: Context) -> None:
    sup = ctx.world.catalog.supplier_info
    n = len(sup)
    ids = supplier_ids(n)
    terms = {14: "NET14", 30: "NET30", 45: "NET45", 60: "NET60"}
    vat = []
    for i, s in enumerate(sup):
        c = s["country"]
        digits = f"{int(keyed_int(ctx.seed, 'supplier.vat', 10**8, 10**9, i)[0]):09d}"
        vat.append(f"{c}{digits}" if c not in ("US", "CN") else None)
    street_no = keyed_int(ctx.seed, "supplier.street", 1, 200, ids)
    postal = keyed_int(ctx.seed, "supplier.postal", 1000, 99999, ids)
    _rows(
        ctx,
        "erp.supplier",
        "supplier_id",
        {
            "supplier_number": supplier_number(np.arange(1, n + 1)),
            "name": [s["name"] for s in sup],
            "country_code": [s["country"] for s in sup],
            "currency_code": [s["currency"] for s in sup],
            "payment_terms": [terms.get(int(s["payment_terms_days"]), "NET30") for s in sup],
            "lead_time_min_days": np.array([s["lead_time_days"][0] for s in sup]),
            "lead_time_max_days": np.array([s["lead_time_days"][1] for s in sup]),
            "order_weekdays": [",".join(str(d) for d in s["order_weekdays"]) for s in sup],
            "vat_number": vat,
            "email": [f"orders@{people.company_domain(s['name'])}" for s in sup],
            "street": [f"Industrial Park {int(k)}" for k in street_no],
            "postal_code": [f"{int(p):05d}" for p in postal],
            "city": [s.get("city") or s["country"] for s in sup],
        },
        n,
        created=ERP_EPOCH,
    )


def min_order_quantity(world, products: np.ndarray) -> np.ndarray:
    """Minimum order quantity in purchase units (1 for pallets)."""
    cat = world.catalog
    pallet = world.__dict__.get("_pallet_mask")
    if pallet is None:
        pallet = np.array([u == "PAL" for u in cat.purchase_uom], dtype=bool)
        world.__dict__["_pallet_mask"] = pallet
    products = np.asarray(products, dtype=np.int64)
    return np.where(
        pallet[products], 1, keyed_int(world.seed, "supplier.moq", 1, 6, cat.product_id[products])
    ).astype(np.int64)


def emit_product_suppliers(ctx: Context, products: np.ndarray, created_ts: np.ndarray) -> None:
    cat = ctx.world.catalog
    if not products.size:
        return
    sid = supplier_ids(len(cat.supplier_info))[cat.supplier[products]]
    item = keyed_int(ctx.seed, "supplier.item", 10**7, 10**8, cat.product_id[products])
    moq = min_order_quantity(ctx.world, products)
    ctx.out.add_rows(
        "erp.product_supplier",
        {
            "product_supplier_id": cat.product_id[products],
            "product_id": cat.product_id[products],
            "supplier_id": sid,
            "supplier_item_number": [
                f"{cat.supplier_info[s]['name'][:3].upper()}-{int(i)}"
                for s, i in zip(cat.supplier[products], item)
            ],
            "is_primary": np.ones(products.size, dtype=bool),
            "min_order_quantity": moq,
            "created_on": created_ts,
            "modified_on": created_ts,
        },
    )
