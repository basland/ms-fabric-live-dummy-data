"""Master data of the fixed world (companies, code lists, product hierarchy, products, warehouses).

Rows are emitted on the day they are created in the ERP; rows created before the history start
are emitted on the first simulated day with their original created_on.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import COMPANY_CODES, make_id
from brick_and_batch.core.rng import keyed_int
from brick_and_batch.schema.code_lists import CODE_LISTS
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES, HOLDING_NAME, format_digits

ERP_EPOCH = dt.date(2000, 1, 3).toordinal()
CATALOG_EPOCH = dt.date(2005, 1, 3).toordinal()


def company_id(company_index):
    return 1000 + np.asarray(company_index, dtype=np.int64)


def office_time(seed: int, name: str, days: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """UTC instants during office hours (08:00-17:00 local) on the given days."""
    secs = keyed_int(seed, name, 8 * 3600, 17 * 3600, keys)
    return local_instant(days, secs)


def _due(ctx: Context, created: np.ndarray) -> np.ndarray:
    last = ctx.state.meta.get("master_through", -1)
    return (created > last) & (created <= ctx.ordinal)


def emit_master(ctx: Context) -> None:
    w = ctx.world
    seed = ctx.seed
    first = "master_through" not in ctx.state.meta
    if first:
        _companies(ctx)
        _code_lists(ctx)
        _categories(ctx)
    _products(ctx)
    _warehouses(ctx)
    ctx.state.meta["master_through"] = ctx.ordinal
    del w, seed


def _companies(ctx: Context) -> None:
    idx = np.arange(9)
    ts = office_time(ctx.seed, "company.created", np.full(9, ERP_EPOCH), idx)
    codes = list(COMPANY_CODES)
    countries = ["NL", *list(COUNTRY_CODES)]
    names = [HOLDING_NAME] + [COUNTRIES[c].company_name for c in COUNTRY_CODES]
    cur = ["EUR"] + [COUNTRIES[c].currency for c in COUNTRY_CODES]
    raw = keyed_int(ctx.seed, "company.vat", 10**8, 10**9, idx)
    vat = [
        format_digits(COUNTRIES[c].vat_format, f"{int(r):09d}{int(r):09d}") for c, r in zip(countries, raw)
    ]
    reg = [
        format_digits(COUNTRIES[c].registration_format, f"{int(r) * 7:012d}") for c, r in zip(countries, raw)
    ]
    ctx.out.add_rows(
        "erp.company",
        {
            "company_id": company_id(idx),
            "company_code": codes,
            "name": names,
            "country_code": countries,
            "currency_code": cur,
            "vat_number": vat,
            "registration_number": reg,
            "parent_company_id": Masked(np.full(9, 1000), idx == 0),
            "is_holding": idx == 0,
            "created_on": ts,
            "modified_on": ts,
        },
    )


def _code_lists(ctx: Context) -> None:
    rows = [
        (ln, code, desc, i + 1) for ln, items in CODE_LISTS.items() for i, (code, desc) in enumerate(items)
    ]
    n = len(rows)
    ids = make_id(0, np.arange(1, n + 1))
    ts = office_time(ctx.seed, "code_list.created", np.full(n, ERP_EPOCH), ids)
    ctx.out.add_rows(
        "erp.code_list",
        {
            "code_list_id": ids,
            "list_name": [r[0] for r in rows],
            "code": [r[1] for r in rows],
            "description": [r[2] for r in rows],
            "sort_order": np.array([r[3] for r in rows]),
            "created_on": ts,
            "modified_on": ts,
        },
    )


def _categories(ctx: Context) -> None:
    cats = ctx.world.catalog.categories
    n = len(cats)
    idx = np.arange(n)
    ids = ctx.world.catalog.category_id(idx)
    parent = np.array([c.parent for c in cats])
    ts = office_time(ctx.seed, "category.created", np.full(n, CATALOG_EPOCH), idx)
    ctx.out.add_rows(
        "erp.product_category",
        {
            "product_category_id": ids,
            "parent_category_id": Masked(ctx.world.catalog.category_id(np.maximum(parent, 0)), parent < 0),
            "category_code": [c.code for c in cats],
            "name": [c.name for c in cats],
            "level": np.array([c.level for c in cats]),
            "created_on": ts,
            "modified_on": ts,
        },
    )


def _products(ctx: Context) -> None:
    cat = ctx.world.catalog
    created = cat.launch - 60
    m = np.nonzero(_due(ctx, created))[0]
    if not m.size:
        return
    ts = office_time(ctx.seed, "product.created", created[m], cat.product_id[m])
    ctx.out.add_rows(
        "erp.product",
        {
            "product_id": cat.product_id[m],
            "sku": [f"{int(s)}" for s in cat.sku[m]],
            "name": [cat.name[i] for i in m],
            "product_category_id": cat.category_id(cat.subcategory[m]),
            "brand_id": make_id(0, cat.brand[m] + 1),
            "unit_of_measure": [cat.uom[i] for i in m],
            "purchase_unit_of_measure": [cat.purchase_uom[i] for i in m],
            "purchase_unit_factor": cat.purchase_factor[m],
            "ean": [cat.ean[i] for i in m],
            "is_own_label": cat.is_own_label[m],
            "launch_date": cat.launch[m],
            "phase_out_date": Masked(cat.phase_out[m], cat.phase_out[m] > ctx.ordinal),
            "status": np.where(
                cat.discontinued[m] <= ctx.ordinal,
                "DISCONTINUED",
                np.where(cat.phase_out[m] <= ctx.ordinal, "PHASE_OUT", "ACTIVE"),
            ).tolist(),
            "is_deleted": cat.discontinued[m] + 365 <= ctx.ordinal,
            "created_on": ts,
            "modified_on": np.maximum(
                ts,
                office_time(
                    ctx.seed,
                    "product.status",
                    np.where(cat.discontinued[m] <= ctx.ordinal, cat.discontinued[m], cat.phase_out[m]),
                    cat.product_id[m],
                )
                * (cat.phase_out[m] <= ctx.ordinal),
            ),
        },
    )
    from brick_and_batch.sim.reference import emit_product_suppliers

    emit_product_suppliers(ctx, m, ts)


def _warehouses(ctx: Context) -> None:
    net = ctx.world.network
    created = net.created
    m = np.nonzero(_due(ctx, created))[0]
    if not m.size:
        return
    ts = office_time(ctx.seed, "warehouse.created", created[m], net.warehouse_id[m])
    # a closure announced before the row is emitted (history start after the announcement) is
    # already in the row, with the announcement as its last change
    announce = closure_announced(net)[m]
    known = announce <= ctx.ordinal
    closure_ts = (
        office_time(ctx.seed, "warehouse.closure", np.where(known, announce, created[m]), net.warehouse_id[m])
        + US_PER_SECOND
    )
    ctx.out.add_rows(
        "erp.warehouse",
        {
            "warehouse_id": net.warehouse_id[m],
            "company_id": company_id(net.company[m]),
            "warehouse_code": [net.code[i] for i in m],
            "name": [net.name[i] for i in m],
            "warehouse_type": ["DC" if net.is_dc[i] else "STORE" for i in m],
            "street": [net.street[i] for i in m],
            "house_number": [net.house_number[i] for i in m],
            "postal_code": [net.postal_code[i] for i in m],
            "city": [net.city[i] for i in m],
            "country_code": [net.country[i] for i in m],
            "opened_on": net.opened[m],
            "sales_area_m2": Masked(net.sales_area[m], net.is_dc[m]),
            "register_count": Masked(net.registers[m], net.is_dc[m]),
            "closed_on": Masked(net.closed[m], ~known),
            "created_on": ts,
            "modified_on": np.where(known, np.maximum(ts, closure_ts), ts),
        },
    )


def emit_lifecycle(ctx: Context) -> None:
    """Product status changes: PHASE_OUT on the phase-out date, DISCONTINUED later."""
    cat = ctx.world.catalog
    d = ctx.ordinal
    created = cat.launch - 60
    for status, day_arr in (
        ("PHASE_OUT", cat.phase_out),
        ("DISCONTINUED", cat.discontinued),
        ("DELETED", cat.discontinued + 365),
    ):
        m = np.nonzero((day_arr == d) & (created <= d))[0]
        if not m.size:
            continue
        ts = office_time(ctx.seed, f"product.{status}", np.full(m.size, d), cat.product_id[m])
        ctx.out.add_patches(
            "erp.product",
            {
                "product_id": cat.product_id[m],
                "phase_out_date": cat.phase_out[m],
                "status": ["DISCONTINUED" if status == "DELETED" else status] * m.size,
                "modified_on": ts,
                "is_deleted": np.full(m.size, status == "DELETED"),
            },
        )


CLOSURE_NOTICE_DAYS = 56


def closure_announced(net) -> np.ndarray:
    """Day each closure is announced (eight weeks ahead; far future for stores that stay open)."""
    return net.closed - CLOSURE_NOTICE_DAYS


def emit_closures(ctx: Context) -> None:
    """Closing date becomes known when the closure is announced (eight weeks ahead).

    Warehouses emitted on or after the announcement carry the closing date in their row."""
    net = ctx.world.network
    announce = closure_announced(net)
    start = ctx.world.config.history_start_date.toordinal()
    emitted_before = np.maximum(net.created, start) < ctx.ordinal
    m = np.nonzero((announce == ctx.ordinal) & emitted_before)[0]
    if not m.size:
        return
    ts = office_time(ctx.seed, "warehouse.closure", np.full(m.size, ctx.ordinal), net.warehouse_id[m])
    ctx.out.add_patches(
        "erp.warehouse",
        {
            "warehouse_id": net.warehouse_id[m],
            "closed_on": net.closed[m],
            "modified_on": ts + US_PER_SECOND,
            "is_deleted": np.zeros(m.size, dtype=bool),
        },
    )
