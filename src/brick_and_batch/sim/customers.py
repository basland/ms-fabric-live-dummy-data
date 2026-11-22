"""Customer master: initial base, daily registrations and overwriting changes.

Customer attributes are rendered from keys plus small version counters kept in the state
(address version, contact version, ...). A change bumps a counter and emits a patch with the
newly rendered values; the ERP overwrites the row in place (no history).
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import Counters, allocate_ids, customer_number, seq_of_id
from brick_and_batch.core.money import float_to_units
from brick_and_batch.core.rng import Stream, keyed_int, keyed_u64, keyed_unit, keyed_weighted
from brick_and_batch.schema.code_lists import CODE_LISTS
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.master import company_id
from brick_and_batch.sim.state import State
from brick_and_batch.world import people
from brick_and_batch.world.geo import COUNTRY_CODES, country_of_company
from brick_and_batch.world.world import World, traffic_season

GROUP = "customers"
STATUS = ["ACTIVE", "DORMANT", "CLOSED"]
SEGMENT_CHANGE_RATE = 0.02
CLOSURE_RATE = 0.003
DORMANT_DAYS = 730
PRIVATE, BUSINESS = 0, 1
SEGMENTS = [c for c, _ in CODE_LISTS["customer_segment"]]
TERMS = [c for c, _ in CODE_LISTS["payment_terms"]]
BUSINESS_SHARE = 0.30
YEARLY_GROWTH = 0.12
MOVE_RATE = {PRIVATE: 0.08, BUSINESS: 0.03}
CONTACT_CHANGE_RATE = 0.05

# segment weights: private -> CONSUMER / DIY_ENTHUSIAST; business -> trade segments
_PRIVATE_SEG = np.array([0.8, 0.2, 0, 0, 0, 0, 0, 0])
_BUSINESS_SEG = np.array([0, 0, 0.30, 0.22, 0.18, 0.15, 0.10, 0.05])


def _empty_group() -> dict[str, np.ndarray]:
    return {
        "id": np.zeros(0, np.int64),
        "company": np.zeros(0, np.int8),
        "type": np.zeros(0, np.int8),
        "home_store": np.zeros(0, np.int64),
        "addr_ver": np.zeros(0, np.int32),
        "contact_ver": np.zeros(0, np.int32),
        "segment": np.zeros(0, np.int8),
        "credit": np.zeros(0, np.int64),
        "terms": np.zeros(0, np.int8),
        "blocked": np.zeros(0, bool),
        "loyalty": np.zeros(0, bool),
        "deleted": np.zeros(0, bool),
        "created": np.zeros(0, np.int32),
        "weight": np.zeros(0, np.float64),
        "name_key": np.zeros(0, np.int64),
        "status": np.zeros(0, np.int8),
        "last_buy": np.zeros(0, np.int32),
    }


def _new_attributes(
    world: World, company: int, ids: np.ndarray, created: np.ndarray, stores: np.ndarray, store_w: np.ndarray
) -> dict[str, np.ndarray]:
    seed = world.seed
    n = ids.size
    ctype = (keyed_unit(seed, "customer.type", ids) < BUSINESS_SHARE).astype(np.int8)
    seg_p = keyed_weighted(seed, "customer.segment.p", _PRIVATE_SEG, ids)
    seg_b = keyed_weighted(seed, "customer.segment.b", _BUSINESS_SEG, ids)
    has_credit = (ctype == BUSINESS) & (keyed_unit(seed, "customer.credit", ids) < 0.6)
    country = country_of_company(company)
    local_rate = country.pricing_rate
    credit_eur = (
        np.round(
            np.exp(np.log(5000) + 0.7 * (keyed_unit(seed, "customer.credit.amount", ids) * 2 - 1) * 1.7) / 500
        )
        * 500
    )
    credit = float_to_units(np.maximum(500, credit_eur) * local_rate, 2)
    terms_u = keyed_unit(seed, "customer.terms", ids)
    terms = np.where(has_credit, np.where(terms_u < 0.75, 2, np.where(terms_u < 0.9, 1, 4)), 0).astype(
        np.int8
    )
    home = (
        stores[keyed_weighted(seed, "customer.home", store_w, ids)] if stores.size else np.zeros(n, np.int64)
    )
    loyalty = (ctype == PRIVATE) & (keyed_unit(seed, "customer.loyalty", ids) < 0.45)
    base_w = np.where(ctype == BUSINESS, 3.0, 1.0)
    weight = base_w * np.exp(0.8 * (keyed_unit(seed, "customer.activity", ids) * 2 - 1) * 1.5)
    return {
        "id": ids,
        "company": np.full(n, company, np.int8),
        "type": ctype,
        "home_store": home,
        "addr_ver": np.zeros(n, np.int32),
        "contact_ver": np.zeros(n, np.int32),
        "segment": np.where(ctype == BUSINESS, seg_b, seg_p).astype(np.int8),
        "credit": np.where(has_credit, credit, -1),
        "terms": terms,
        "blocked": np.zeros(n, bool),
        "loyalty": loyalty,
        "deleted": np.zeros(n, bool),
        "created": created.astype(np.int32),
        "weight": weight,
        "name_key": ids.copy(),
        "status": np.zeros(n, np.int8),
        "last_buy": created.astype(np.int32),
    }


def _stores_open(world: World, company: int, day: int) -> tuple[np.ndarray, np.ndarray]:
    net = world.network
    m = (net.company == company) & ~net.is_dc & net.open_mask(day)
    return net.warehouse_id[m], net.traffic[m]


def init_customers(world: World, state: State, counters: Counters) -> None:
    """Initial customer base registered before the history start (ids in registration order)."""
    start = world.config.history_start_date.toordinal()
    state.set_group(GROUP, _empty_group())
    for company in range(1, 9):
        stores, w = _stores_open(world, company, start)
        n = round(world.spec.customers_per_store * stores.size * world.config.scale_factor)
        if n == 0:
            continue
        rs = Stream(world.seed, "customer.initial", company)
        created = np.sort(start - 1 - np.floor(rs.exponential(n, 3 * 365)).astype(np.int64) % (8 * 365))
        ids = allocate_ids(counters, "customer", company, n)
        state.append_rows(GROUP, _new_attributes(world, company, ids, created, stores, w))


def render(
    world: World, g: dict[str, np.ndarray], idx: np.ndarray, modified: np.ndarray | None = None
) -> dict:
    """All columns of erp.customer for state rows idx (grouped per company for name lists)."""
    seed = world.seed
    n = idx.size
    cols: dict[str, list] = {
        k: [None] * n
        for k in (
            "first_name",
            "last_name",
            "company_name",
            "vat_number",
            "email",
            "phone",
            "street",
            "house_number",
            "postal_code",
            "city",
            "country_code",
            "loyalty_card_number",
        )
    }
    ids = g["id"][idx]
    comp = g["company"][idx]
    ctype = g["type"][idx]
    for company in np.unique(comp):
        sel = np.nonzero(comp == company)[0]
        c = COUNTRY_CODES[int(company) - 1]
        k = g["name_key"][idx][sel]  # names and addresses (equal to the id except for CRM prospects)
        biz = ctype[sel] == BUSINESS
        p = people.persons(seed, c, k)
        a = people.addresses(
            seed, c, k, g["addr_ver"][idx][sel], industrial=biz & (keyed_unit(seed, "customer.ind", k) < 0.5)
        )
        bn = people.business_names(seed, c, k, a.city)
        vat = people.vat_numbers(seed, c, k)
        cver = g["contact_ver"][idx][sel]
        domains = [people.company_domain(b) if is_b else None for b, is_b in zip(bn, biz)]
        mails = people.emails(
            seed,
            p.first_name,
            p.last_name,
            k,
            cver,
            [
                d or f"{people.EMAIL_PROVIDERS[int(x) % 8]}.example"
                for d, x in zip(domains, keyed_u64(seed, "customer.mailprov", k, cver) % 8)
            ],
        )
        phones = people.phones(seed, c, k, cver)
        has_mail = keyed_unit(seed, "customer.has_email", k, cver) < np.where(biz, 0.97, 0.85)
        has_phone = keyed_unit(seed, "customer.has_phone", k, cver) < np.where(biz, 0.95, 0.75)
        has_vat = keyed_unit(seed, "customer.has_vat", k) < 0.9
        card = keyed_int(seed, "customer.card", 10**9, 10**10, k)
        loyal = g["loyalty"][idx][sel]
        for j, i in enumerate(sel):
            cols["first_name"][i] = p.first_name[j]
            cols["last_name"][i] = p.last_name[j]
            cols["street"][i] = a.street[j]
            cols["house_number"][i] = a.house_number[j]
            cols["postal_code"][i] = a.postal_code[j]
            cols["city"][i] = a.city[j]
            cols["country_code"][i] = c
            cols["email"][i] = mails[j] if has_mail[j] else None
            cols["phone"][i] = phones[j] if has_phone[j] else None
            if biz[j]:
                cols["company_name"][i] = bn[j]
                cols["vat_number"][i] = vat[j] if has_vat[j] else None
            if loyal[j]:
                cols["loyalty_card_number"][i] = f"BB{int(card[j])}"
    credit = g["credit"][idx]
    created_day = g["created"][idx].astype(np.int64)
    created_ts = local_instant(
        created_day, keyed_int(seed, "customer.created.time", 8 * 3600, 20 * 3600, ids)
    )
    return {
        "customer_id": ids,
        "customer_number": customer_number(comp, seq_of_id(ids)),
        "company_id": company_id(comp),
        "customer_type": ["BUSINESS" if t == BUSINESS else "PRIVATE" for t in ctype],
        **cols,
        "home_store_id": Masked(g["home_store"][idx], g["home_store"][idx] == 0),
        "customer_segment": [SEGMENTS[s] for s in g["segment"][idx]],
        "credit_limit": Masked(np.maximum(credit, 0), credit < 0),
        "payment_terms": [TERMS[t] for t in g["terms"][idx]],
        "is_blocked": g["blocked"][idx],
        "customer_status": [STATUS[int(x)] for x in g["status"][idx]],
        "registered_on": created_day,
        "created_on": created_ts,
        "modified_on": created_ts if modified is None else modified,
        "is_deleted": g["deleted"][idx],
    }


PATCH_COLUMNS = (
    "customer_id",
    "email",
    "phone",
    "street",
    "house_number",
    "postal_code",
    "city",
    "loyalty_card_number",
    "customer_segment",
    "credit_limit",
    "payment_terms",
    "is_blocked",
    "customer_status",
    "modified_on",
    "is_deleted",
)


def patch(world: World, g: dict[str, np.ndarray], idx: np.ndarray, modified: np.ndarray) -> dict:
    full = render(world, g, idx, modified)
    return {k: full[k] for k in PATCH_COLUMNS}


def emit_initial(ctx: Context) -> None:
    g = ctx.state.group(GROUP)
    if ctx.state.meta.get("customers_emitted"):
        return
    idx = np.arange(ctx.state.size(GROUP))
    if idx.size:
        ctx.out.add_rows("erp.customer", render(ctx.world, g, idx))
    ctx.state.meta["customers_emitted"] = True


def create(
    ctx: Context,
    company: int,
    ctype: int,
    home_store: int,
    name_keys: np.ndarray | None = None,
    loyalty: bool | None = None,
    credit_eur: float | None = None,
    when: np.ndarray | None = None,
) -> np.ndarray:
    """Register new customers now (CRM prospects that buy, receipt claims). Returns state indexes."""
    world, state = ctx.world, ctx.state
    n = 1 if name_keys is None else int(np.asarray(name_keys).size)
    ids = allocate_ids(state.counters, "customer", company, n)
    stores = np.array([home_store], dtype=np.int64)
    attrs = _new_attributes(world, company, ids, np.full(n, ctx.ordinal), stores, np.ones(1))
    attrs["type"] = np.full(n, ctype, np.int8)
    attrs["segment"] = np.where(
        ctype == BUSINESS, keyed_weighted(world.seed, "customer.segment.b", _BUSINESS_SEG, ids), 0
    ).astype(np.int8)
    if name_keys is not None:
        attrs["name_key"] = np.asarray(name_keys, dtype=np.int64)
    if loyalty is not None:
        attrs["loyalty"] = np.full(n, loyalty)
    if credit_eur is not None:
        rate = country_of_company(company).pricing_rate
        attrs["credit"] = np.full(n, float_to_units(credit_eur * rate, 2))
        attrs["terms"] = np.full(n, 2, np.int8)
    attrs["weight"] = np.where(attrs["type"] == BUSINESS, 3.0, 1.0)
    first = state.size(GROUP)
    state.append_rows(GROUP, attrs)
    idx = np.arange(first, first + n)
    rows = render(world, state.group(GROUP), idx)
    if when is not None:
        rows["created_on"] = when
        rows["modified_on"] = when
    ctx.out.add_rows("erp.customer", rows)
    return idx


def daily(ctx: Context) -> None:
    """New registrations, moves and contact changes."""
    world, state, day = ctx.world, ctx.state, ctx.ordinal
    rs = ctx.stream("customer.daily")
    start = world.config.history_start_date.toordinal()
    new_idx = []
    for company in range(1, 9):
        stores, w = _stores_open(world, company, day)
        if not stores.size:
            continue
        base = world.spec.customers_per_store * stores.size * world.config.scale_factor
        lam = base * YEARLY_GROWTH / 365 * traffic_season(ctx.day)
        n = int(rs.poisson(lam, 1)[0])
        if n == 0:
            continue
        ids = allocate_ids(state.counters, "customer", company, n)
        first = state.size(GROUP)
        state.append_rows(GROUP, _new_attributes(world, company, ids, np.full(n, day), stores, w))
        new_idx.append(np.arange(first, first + n))
    g = state.group(GROUP)
    if new_idx:
        idx = np.concatenate(new_idx)
        ctx.out.add_rows("erp.customer", render(world, g, idx))

    # changes to existing customers (registered before today)
    n_all = state.size(GROUP)
    if n_all == 0 or day <= start:
        return
    ctype = g["type"]
    existing = (g["created"] < day) & ~g["deleted"]
    move_p = np.where(ctype == BUSINESS, MOVE_RATE[BUSINESS], MOVE_RATE[PRIVATE]) / 365
    moves = rs.bernoulli(move_p, n_all) & existing
    contact = rs.bernoulli(CONTACT_CHANGE_RATE / 365, n_all) & existing
    segment = rs.bernoulli(SEGMENT_CHANGE_RATE / 365, n_all) & existing
    closure = rs.bernoulli(CLOSURE_RATE / 365, n_all) & existing & (g["status"] != 2)
    # yearly credit review on the registration anniversary (business customers with credit)
    review = existing & (g["credit"] >= 0) & ((day - g["created"]) % 365 == 0)
    # dormancy after 24 months without purchases; reactivation on the next purchase
    dormant = existing & (g["status"] == 0) & (g["last_buy"] < day - DORMANT_DAYS)
    revived = existing & (g["status"] == 1) & (g["last_buy"] >= day - 1)
    changed = np.nonzero(moves | contact | segment | closure | review | dormant | revived)[0]
    if not changed.size:
        return
    g["addr_ver"][moves] += 1
    g["contact_ver"][contact] += 1
    if segment.any():
        si = np.nonzero(segment)[0]
        new_seg = np.where(
            ctype[si] == BUSINESS,
            keyed_weighted(ctx.seed, "customer.segment.b2", _BUSINESS_SEG, g["id"][si], day),
            keyed_weighted(ctx.seed, "customer.segment.p2", _PRIVATE_SEG, g["id"][si], day),
        )
        g["segment"][si] = new_seg.astype(np.int8)
    if review.any():
        ri = np.nonzero(review)[0]
        factor = 0.8 + 0.5 * keyed_unit(ctx.seed, "customer.credit.review", g["id"][ri], day)
        g["credit"][ri] = np.maximum(np.round(g["credit"][ri] * factor / 50_000) * 50_000, 50_000).astype(
            np.int64
        )
    g["status"][dormant] = 1
    g["status"][revived] = 0
    g["status"][closure] = 2
    g["deleted"][closure] = True
    modified = local_instant(
        np.full(changed.size, day),
        keyed_int(ctx.seed, "customer.change.time", 9 * 3600, 18 * 3600, g["id"][changed], day),
    )
    ctx.out.add_patches("erp.customer", patch(world, g, changed, modified + US_PER_SECOND))


def first_day(world: World) -> dt.date:
    return world.config.history_start_date
