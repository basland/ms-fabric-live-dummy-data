"""Customer master: initial base, daily registrations and overwriting changes.

Customer attributes are rendered from keys plus small version counters kept in the state
(address version, contact version, ...). A change bumps a counter and emits a patch with the
newly rendered values; the ERP overwrites the row in place (no history).
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import (
    ID_BLOCK,
    Counters,
    allocate_ids,
    allocate_ids_by_company,
    customer_number,
    keyed_permutation,
    seq_of_id,
)
from brick_and_batch.core.money import float_to_units
from brick_and_batch.core.rng import Stream, keyed_int, keyed_unit, keyed_weighted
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
INITIAL_RECENCY_DAYS = 365  # mean days since the last purchase of an average initial customer
PRIVATE, BUSINESS = 0, 1
SEGMENTS = [c for c, _ in CODE_LISTS["customer_segment"]]
TERMS = [c for c, _ in CODE_LISTS["payment_terms"]]
BUSINESS_SHARE = 0.30
YEARLY_GROWTH = 0.12
# Customer base cap: at most a fifth of a country's population is a registered customer. Above the
# cap (around scale factor 2,000 in Germany) more traffic means more visits per customer, not more
# customers. Growth slows down from half the cap on.
POPULATION_MILLIONS = {
    "NL": 17.9,
    "BE": 11.8,
    "DE": 84.4,
    "AT": 9.1,
    "CH": 8.9,
    "CZ": 10.9,
    "PL": 36.7,
    "SE": 10.6,
}
CAP_SHARE = 0.2
INITIAL_CAP_SHARE = 0.5  # the initial base fills at most half the cap


def customer_cap(company: int) -> int:
    return int(POPULATION_MILLIONS[COUNTRY_CODES[company - 1]] * 1e6 * CAP_SHARE)


def headroom(size: int, cap: int) -> float:
    """1 below half the cap, falling to 0 at the cap."""
    return float(np.clip(2.0 * (1.0 - size / cap), 0.0, 1.0)) if cap > 0 else 0.0


def company_sizes(state: State) -> np.ndarray:
    """Number of customers per company index (0..8)."""
    g = state.group(GROUP)
    return np.bincount(g["company"].astype(np.int64), minlength=9) if g else np.zeros(9, np.int64)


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
    world: World,
    company: int,
    ids: np.ndarray,
    created: np.ndarray,
    stores: np.ndarray,
    store_w: np.ndarray,
    forced_type: int | None = None,
) -> dict[str, np.ndarray]:
    """Attributes of new customers; credit, terms, loyalty and segment follow the customer type."""
    seed = world.seed
    n = ids.size
    if forced_type is None:
        ctype = (keyed_unit(seed, "customer.type", ids) < BUSINESS_SHARE).astype(np.int8)
    else:
        ctype = np.full(n, forced_type, np.int8)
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
        n = min(n, int(customer_cap(company) * INITIAL_CAP_SHARE))
        if n == 0:
            continue
        rs = Stream(world.seed, "customer.initial", company)
        created = np.sort(start - 1 - np.floor(rs.exponential(n, 3 * 365)).astype(np.int64) % (8 * 365))
        ids = allocate_ids(counters, "customer", company, n)
        attrs = _new_attributes(world, company, ids, created, stores, w)
        # last purchase before the start: keyed recency, shorter for more active customers; those
        # without a purchase in the last 24 months start dormant (as the daily rule would have it)
        gap = (
            -np.log1p(-keyed_unit(world.seed, "customer.recency", ids))
            * INITIAL_RECENCY_DAYS
            / attrs["weight"]
        )
        attrs["last_buy"] = np.maximum(created, start - 1 - np.floor(gap).astype(np.int64)).astype(np.int32)
        attrs["status"] = np.where(attrs["last_buy"] < start + 1 - DORMANT_DAYS, 1, 0).astype(np.int8)
        state.append_rows(GROUP, attrs)


def render_addresses(world: World, g: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, list]:
    """Only the current address of state rows idx (same values as :func:`render`)."""
    seed = world.seed
    out: dict[str, list] = {k: [None] * idx.size for k in ("street", "house_number", "postal_code", "city")}
    comp = g["company"][idx]
    for company in np.unique(comp):
        sel = np.nonzero(comp == company)[0]
        k = g["name_key"][idx][sel]
        biz = g["type"][idx][sel] == BUSINESS
        a = people.addresses(
            seed,
            COUNTRY_CODES[int(company) - 1],
            k,
            g["addr_ver"][idx][sel],
            industrial=biz & (keyed_unit(seed, "customer.ind", k) < 0.5),
        )
        for j, i in enumerate(sel):
            out["street"][i], out["house_number"][i] = a.street[j], a.house_number[j]
            out["postal_code"][i], out["city"][i] = a.postal_code[j], a.city[j]
    return out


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
        # business names and VAT numbers only for business rows (both are keyed per row)
        bi = np.nonzero(biz)[0]
        bn: list[str | None] = [None] * sel.size
        vat: list[str | None] = [None] * sel.size
        if bi.size:
            for j, name, number in zip(
                bi.tolist(),
                people.business_names(seed, c, k[bi], [a.city[j] for j in bi.tolist()]),
                people.vat_numbers(seed, c, k[bi]),
            ):
                bn[j], vat[j] = name, number
        cver = g["contact_ver"][idx][sel]
        domains = [people.company_domain(b) if b is not None else None for b in bn]
        mails = people.customer_emails(seed, p.first_name, p.last_name, k, cver, domains)  # same rule as CRM
        phones = people.phones(seed, c, k, cver)
        has_mail = keyed_unit(seed, "customer.has_email", k, cver) < np.where(biz, 0.97, 0.85)
        has_phone = keyed_unit(seed, "customer.has_phone", k, cver) < np.where(biz, 0.95, 0.75)
        has_vat = keyed_unit(seed, "customer.has_vat", k) < 0.9
        card = loyalty_card_numbers(seed, ids[sel])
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


RENDER_BLOCK = 250_000  # initial customers rendered per block


def emit_initial(ctx: Context) -> None:
    g = ctx.state.group(GROUP)
    if ctx.state.meta.get("customers_emitted"):
        return
    n = ctx.state.size(GROUP)
    for lo in range(0, n, RENDER_BLOCK):  # in blocks: the runner converts each to Arrow at once
        ctx.out.add_rows("erp.customer", render(ctx.world, g, np.arange(lo, min(n, lo + RENDER_BLOCK))))
    ctx.state.meta["customers_emitted"] = True


def loyalty_card_numbers(seed: int, ids: np.ndarray) -> np.ndarray:
    """Unique 10-digit card numbers: a keyed bijection of company and customer number."""
    ids = np.asarray(ids, dtype=np.int64)
    x = (ids // ID_BLOCK - 1) * 10**9 + ids % ID_BLOCK
    return 10**9 + keyed_permutation(seed, "customer.card", x, 9 * 10**9)


def index_of_ids(state: State, ids: np.ndarray) -> np.ndarray:
    """State index of each customer id (-1 when unknown, e.g. the guest customer).

    Customers are only ever appended and ids are allocated per company in order, so a dense
    sequence-number table per company maps ids to positions; it is extended with new rows only."""
    g = state.group(GROUP)
    n = state.size(GROUP)
    built, tables = state.cache.get("customer_index", (0, {}))
    if built > n:  # state was replaced
        built, tables = 0, {}
    if built < n:
        new_ids = g["id"][built:n]
        comp, seq = new_ids // ID_BLOCK, new_ids % ID_BLOCK
        for c in np.unique(comp):
            sel = np.nonzero(comp == c)[0]
            t = tables.get(int(c), np.full(0, -1, np.int64))
            top = int(seq[sel].max()) + 1
            if top > t.size:
                t = np.concatenate([t, np.full(max(top - t.size, t.size // 2), -1, np.int64)])
            t[seq[sel]] = built + sel
            tables[int(c)] = t
        state.cache["customer_index"] = (n, tables)
    ids = np.asarray(ids, dtype=np.int64)
    out = np.full(ids.size, -1, np.int64)
    comp, seq = ids // ID_BLOCK, ids % ID_BLOCK
    for c in np.unique(comp):
        t = tables.get(int(c))
        if t is None:
            continue
        sel = np.nonzero(comp == c)[0]
        ok = seq[sel] < t.size
        out[sel[ok]] = t[seq[sel[ok]]]
    return out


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
    """Register new customers of one company now (CRM prospects that buy). Returns state indexes."""
    n = 1 if name_keys is None else int(np.asarray(name_keys).size)
    return create_many(
        ctx,
        np.full(n, company, np.int64),
        ctype,
        np.full(n, home_store, np.int64),
        name_keys=name_keys,
        loyalty=loyalty,
        credit_eur=credit_eur,
        when=when,
    )


def create_many(
    ctx: Context,
    companies: np.ndarray,
    ctype: int,
    home_stores: np.ndarray,
    name_keys: np.ndarray | None = None,
    loyalty: bool | None = None,
    credit_eur: float | None = None,
    when: np.ndarray | None = None,
) -> np.ndarray:
    """Register new customers now, one per row, in row order (ids per company in row order).

    One call for a whole day's batch: identical to creating them one by one, without copying the
    customer state per customer. Returns state indexes."""
    world, state = ctx.world, ctx.state
    companies = np.asarray(companies, dtype=np.int64)
    n = companies.size
    ids = allocate_ids_by_company(state.counters, "customer", companies)
    attrs: dict[str, np.ndarray] = {}
    for company in np.unique(companies):
        sel = np.nonzero(companies == company)[0]
        part = _new_attributes(
            world,
            int(company),
            ids[sel],
            np.full(sel.size, ctx.ordinal),
            np.zeros(1, np.int64),
            np.ones(1),
            forced_type=ctype,
        )
        if credit_eur is not None:
            rate = country_of_company(int(company)).pricing_rate
            part["credit"] = np.full(sel.size, float_to_units(credit_eur * rate, 2))
            part["terms"] = np.full(sel.size, 2, np.int8)
        for k, v in part.items():
            if k not in attrs:
                attrs[k] = np.zeros(n, dtype=v.dtype)
            attrs[k][sel] = v
    attrs["home_store"] = np.asarray(home_stores, dtype=np.int64)
    if name_keys is not None:
        attrs["name_key"] = np.asarray(name_keys, dtype=np.int64)
    if loyalty is not None:
        attrs["loyalty"] = np.full(n, loyalty)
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
    start = world.config.history_start_date.toordinal()
    new_idx = []
    sizes = company_sizes(state)
    for company in range(1, 9):
        rs = ctx.stream("customer.daily", company)  # one stream per company
        stores, w = _stores_open(world, company, day)
        if not stores.size:
            continue
        base = world.spec.customers_per_store * stores.size * world.config.scale_factor
        lam = (
            base
            * YEARLY_GROWTH
            / 365
            * traffic_season(ctx.day)
            * headroom(sizes[company], customer_cap(company))
        )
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
    moves, contact, segment, closure = (np.zeros(n_all, bool) for _ in range(4))
    for company in np.unique(g["company"]):  # per company: one company's draws never shift another's
        sel = np.nonzero(g["company"] == company)[0]
        rs = ctx.stream("customer.changes", int(company))
        moves[sel] = rs.bernoulli(move_p[sel], sel.size)
        contact[sel] = rs.bernoulli(CONTACT_CHANGE_RATE / 365, sel.size)
        segment[sel] = rs.bernoulli(SEGMENT_CHANGE_RATE / 365, sel.size)
        closure[sel] = rs.bernoulli(CLOSURE_RATE / 365, sel.size)
    moves &= existing
    contact &= existing
    segment &= existing
    closure &= existing & (g["status"] != 2)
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
