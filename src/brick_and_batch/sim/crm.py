"""CRM: users, accounts, contacts, leads, opportunities, quotes and field-rep activities.

* Users: field reps (sqrt of the scale factor per country, at least 2), inside sales and a
  manager per country.
* Accounts: ERP business customers with a credit account (and some others) are synced 1-3 days
  after their ERP registration; prospects come from qualified leads. The ERP customer number is
  typed into the CRM (sometimes never).
* Leads: ~6 x SF a day; 25% qualify within 3-21 days into a prospect account, contact and
  opportunity, the rest is disqualified.
* Opportunities: from qualified leads and existing customers (~2 x SF a day in total), weekly
  stage changes, quotes in the propose stage (1-3 revisions), ~30% won.
* Won projects: the ERP gets a project-site address and 8-30 orders over 4-20 weeks; prospects
  first become ERP customers and the ERP number reaches the CRM 3-30 days later (10% never).
* Activities: 4-6 per rep per working day; 60% logged the same day, 30% 1-3 days later and 10%
  4-14 days later (via the outbox).
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

from brick_and_batch.core.calendar import is_working_day
from brick_and_batch.core.clock import US_PER_DAY, US_PER_MINUTE, US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids, crm_account_number, guids, make_id, quote_number
from brick_and_batch.core.money import float_to_units, line_amount, percent_of
from brick_and_batch.core.rng import keyed_int, keyed_u64, keyed_unit, keyed_weighted
from brick_and_batch.schema.option_sets import OPTION_SETS
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim import outbox
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.master import office_time
from brick_and_batch.sim.prices import current_prices
from brick_and_batch.world import people
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

USERS, ACCOUNTS, LEADS, OPPS = "crm_users", "crm_accounts", "crm_leads", "crm_opps"
SYNC_OTHER_BUSINESS = 0.3
LEADS_PER_DAY = 6.0
QUALIFY_SHARE = 0.25
OPPS_FROM_CUSTOMERS = 0.5
WIN_SHARE = 0.30
COUNTRY_TEXT = {
    "NL": ["Netherlands", "NL", "Nederland", "The Netherlands"],
    "BE": ["Belgium", "BE", "België", "Belgique"],
    "DE": ["Germany", "DE", "Deutschland", "GER"],
    "AT": ["Austria", "AT", "Österreich"],
    "CH": ["Switzerland", "CH", "Schweiz", "Suisse"],
    "CZ": ["Czech Republic", "CZ", "Czechia", "Česko"],
    "PL": ["Poland", "PL", "Polska"],
    "SE": ["Sweden", "SE", "Sverige"],
}
SUBJECTS = {
    1: [
        "Site visit",
        "Quarterly review",
        "Project kickoff",
        "Showroom visit",
        "Delivery planning",
        "Price negotiation",
    ],
    2: [
        "Follow-up call",
        "Quote discussion",
        "Order status",
        "Credit limit question",
        "New project lead",
        "Complaint follow-up",
    ],
    3: [
        "Quote sent",
        "Product information",
        "Delivery schedule",
        "Meeting summary",
        "Price list",
        "Project documents",
    ],
}
NOTES = [
    "Discussed upcoming {p} project, needs pricing for insulation and plasterboard.",
    "Customer unhappy about late delivery last week; promised to check with DC.",
    "Interested in own-label tools. Send brochure.",
    "Asked for extended payment terms. Escalate to manager.",
    "Visited site at {city}. Foundations done, roofing next month.",
    "Competitor offered lower price on timber; customer will compare.",
    "Good meeting. Expect order for {p} within two weeks.",
    "No answer, left voicemail.",
    "Needs pallets delivered to site, crane available on Tuesdays.",
    "Wants account manager to call back about project {p}.",
]


def _country_text(seed: int, country: str, keys: np.ndarray) -> list[str]:
    opts = COUNTRY_TEXT[country]
    pick = keyed_weighted(seed, "crm.country.text", [0.7] + [0.3 / (len(opts) - 1)] * (len(opts) - 1), keys)
    return [opts[int(i)] for i in pick]


# -- users ----------------------------------------------------------------------------------------


def _users(ctx: Context) -> dict[str, np.ndarray]:
    g = ctx.state.group(USERS)
    if g:
        return g
    reps = max(2, round(math.sqrt(ctx.scale)))
    inside = 1 if ctx.scale < 10 else 2
    rows = []
    for company in range(1, 9):
        for role, n in ((3, 1), (1, reps), (2, inside)):
            rows += [(company, role)] * n
    company = np.array([r[0] for r in rows], dtype=np.int64)
    role = np.array([r[1] for r in rows], dtype=np.int64)
    ids = np.zeros(company.size, np.int64)
    for c in range(1, 9):
        m = company == c
        ids[m] = make_id(c, 77_000_000 + np.arange(1, m.sum() + 1))
    manager = np.array([ids[(company == c) & (role == 3)][0] for c in company])
    ctx.state.set_group(
        USERS, {"id": ids, "company": company, "role": role, "manager": np.where(role == 3, 0, manager)}
    )
    g = ctx.state.group(USERS)
    full = []
    for c in range(1, 9):
        m = np.nonzero(company == c)[0]
        p = people.persons(ctx.seed, COUNTRY_CODES[c - 1], ids[m], salt="crm.user")
        for i, j in enumerate(m):
            full.append(
                (
                    j,
                    f"{p.first_name[i]} {p.last_name[i]}",
                    f"{people.ascii_slug(p.first_name[i])}.{people.ascii_slug(p.last_name[i])}@brickandbatch.example",
                )
            )
    full.sort()
    created = office_time(
        ctx.seed, "crm.user.created", np.full(ids.size, dt.date(2015, 1, 5).toordinal()), ids
    )
    ctx.out.add_rows(
        "crm.system_user",
        {
            "system_user_id": ids,
            "system_user_guid": guids(ctx.seed, "system_user", ids),
            "full_name": [f[1] for f in full],
            "email": [f[2] for f in full],
            "role": role,
            "country": [COUNTRY_CODES[int(c) - 1] for c in company],
            "manager_id": Masked(g["manager"], g["manager"] == 0),
            "is_disabled": np.zeros(ids.size, bool),
            "created_on": created,
            "modified_on": created,
        },
    )
    rows = [
        (name, ent, attr, v, label) for name, (ent, attr, vals) in OPTION_SETS.items() for v, label in vals
    ]
    n = len(rows)
    oid = make_id(0, np.arange(1, n + 1))
    ts = office_time(ctx.seed, "crm.optionset", np.full(n, dt.date(2015, 1, 5).toordinal()), oid)
    ctx.out.add_rows(
        "crm.option_set_value",
        {
            "option_set_value_id": oid,
            "option_set_name": [r[0] for r in rows],
            "entity_name": [r[1] for r in rows],
            "attribute_name": [r[2] for r in rows],
            "value": np.array([r[3] for r in rows]),
            "label": [r[4] for r in rows],
            "created_on": ts,
            "modified_on": ts,
        },
    )
    return g


def _reps(ctx: Context, company: int) -> np.ndarray:
    g = _users(ctx)
    return g["id"][(g["company"] == company) & (g["role"] == 1)]


def _owner(ctx: Context, company: np.ndarray, keys: np.ndarray, name: str) -> np.ndarray:
    out = np.zeros(keys.size, np.int64)
    for c in np.unique(company):
        m = company == c
        reps = _reps(ctx, int(c))
        out[m] = reps[keyed_int(ctx.seed, name, 0, reps.size, keys[m])]
    return out


# -- accounts and contacts --------------------------------------------------------------------------


def _acc_group(ctx: Context) -> dict[str, np.ndarray]:
    g = ctx.state.group(ACCOUNTS)
    if not g:
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            ACCOUNTS,
            {
                "id": z,
                "company": z,
                "customer": z,
                "name_key": z,
                "owner": z,
                "relationship": z,
                "erp_day": z,
                "created": z,
            },
        )
        g = ctx.state.group(ACCOUNTS)
    return g


def _emit_accounts(
    ctx, company, account_ids, name_keys, customer_ids, owners, relationship, created_ts, release, erp_numbers
):
    seed = ctx.seed
    n = account_ids.size
    names, street, postal, city, country, phone, email, web, industry = [], [], [], [], [], [], [], [], []
    for c in np.unique(company):
        m = np.nonzero(company == c)[0]
        cc = COUNTRY_CODES[int(c) - 1]
        k = name_keys[m]
        a = people.addresses(seed, cc, k, 0, industrial=keyed_unit(seed, "customer.ind", k) < 0.5)
        bn = people.business_names(seed, cc, k, a.city)
        ph = people.phones(seed, cc, k, 0)
        txt = _country_text(seed, cc, account_ids[m])
        for j, i in enumerate(m):
            names.append((i, bn[j]))
            street.append((i, f"{a.street[j]} {a.house_number[j]}"))
            postal.append((i, a.postal_code[j]))
            city.append((i, a.city[j]))
            country.append((i, txt[j]))
            phone.append((i, ph[j]))
            dom = people.company_domain(bn[j])
            email.append((i, f"info@{dom}"))
            web.append((i, f"www.{dom}"))

    def order(lst):
        return [v for _, v in sorted(lst, key=lambda t: t[0])]

    industry = (100000000 + keyed_int(seed, "crm.industry", 0, 7, name_keys)).astype(np.int64)
    seq = account_ids % 10**11
    outbox.hold(
        ctx,
        "crm.account",
        {
            "account_id": account_ids,
            "account_guid": guids(seed, "account", account_ids),
            "account_number": crm_account_number(seq),
            "name": order(names),
            "erp_customer_number": erp_numbers,
            "relationship_type": relationship,
            "industry_code": industry,
            "address_line1": order(street),
            "postal_code": order(postal),
            "city": order(city),
            "country": order(country),
            "phone": order(phone),
            "email": order(email),
            "website": order(web),
            "owner_id": owners,
            "statecode": np.zeros(n, np.int64),
            "created_on": created_ts,
            "modified_on": created_ts,
        },
        release,
    )
    acc_names = order(names)
    # 1-4 contacts per account
    k_contacts = 1 + keyed_int(seed, "crm.contacts", 0, 4, account_ids)
    acc_rep = np.repeat(np.arange(n), k_contacts)
    contact_ids = allocate_ids(ctx.state.counters, "crm.contact", 0, acc_rep.size)
    first, last, mail, mobile, title = [], [], [], [], []
    for c in np.unique(company):
        m = np.nonzero(company[acc_rep] == c)[0]
        cc = COUNTRY_CODES[int(c) - 1]
        # the first contact is the person behind the business (same key as the ERP contact)
        first_contact = np.r_[True, np.diff(acc_rep[m]) != 0]
        keys = np.where(first_contact, name_keys[acc_rep[m]], contact_ids[m])
        p = people.persons(seed, cc, keys)
        doms = [people.company_domain(acc_names[int(acc_rep[i])]) for i in m]
        mails = people.emails(seed, p.first_name, p.last_name, contact_ids[m], 0, doms)
        ph = people.phones(seed, cc, contact_ids[m], 1)
        titles = [
            "Owner",
            "Managing Director",
            "Purchasing",
            "Project Manager",
            "Site Manager",
            "Office Manager",
            "Foreman",
        ]
        tsel = keyed_int(seed, "crm.contact.title", 0, len(titles), contact_ids[m])
        for j, i in enumerate(m):
            first.append((i, p.first_name[j]))
            last.append((i, p.last_name[j]))
            mail.append((i, mails[j]))
            mobile.append((i, ph[j]))
            title.append((i, "Owner" if first_contact[j] else titles[int(tsel[j])]))
    outbox.hold(
        ctx,
        "crm.contact",
        {
            "contact_id": contact_ids,
            "contact_guid": guids(seed, "contact", contact_ids),
            "parent_account_id": account_ids[acc_rep],
            "first_name": order(first),
            "last_name": order(last),
            "job_title": order(title),
            "email": order(mail),
            "mobile_phone": order(mobile),
            "is_loyalty_member": np.zeros(acc_rep.size, bool),
            "owner_id": Masked(owners[acc_rep], np.zeros(acc_rep.size, bool)),
            "statecode": np.zeros(acc_rep.size, np.int64),
            "created_on": created_ts[acc_rep] + US_PER_MINUTE,
            "modified_on": created_ts[acc_rep] + US_PER_MINUTE,
        },
        release[acc_rep],
    )
    return contact_ids, acc_rep


def account_patch(
    ctx: Context,
    account_ids: np.ndarray,
    company: np.ndarray,
    name_keys: np.ndarray,
    owners: np.ndarray,
    erp_numbers: list,
    relationship: np.ndarray,
    ts: np.ndarray,
) -> None:
    """Patch accounts (full mutable column set, contact details re-rendered from keys)."""
    seed = ctx.seed
    street, postal, city, phone, email = (
        [None] * account_ids.size,
        [None] * account_ids.size,
        [None] * account_ids.size,
        [None] * account_ids.size,
        [None] * account_ids.size,
    )
    for c in np.unique(company):
        m = np.nonzero(company == c)[0]
        cc = COUNTRY_CODES[int(c) - 1]
        k = name_keys[m]
        a = people.addresses(seed, cc, k, 0, industrial=keyed_unit(seed, "customer.ind", k) < 0.5)
        bn = people.business_names(seed, cc, k, a.city)
        ph = people.phones(seed, cc, k, 0)
        for j, i in enumerate(m):
            street[i] = f"{a.street[j]} {a.house_number[j]}"
            postal[i], city[i], phone[i] = a.postal_code[j], a.city[j], ph[j]
            email[i] = f"info@{people.company_domain(bn[j])}"
    ctx.out.add_patches(
        "crm.account",
        {
            "account_id": account_ids,
            "erp_customer_number": erp_numbers,
            "relationship_type": relationship,
            "address_line1": street,
            "postal_code": postal,
            "city": city,
            "phone": phone,
            "email": email,
            "owner_id": owners,
            "statecode": np.zeros(account_ids.size, np.int64),
            "modified_on": ts,
            "is_deleted": np.zeros(account_ids.size, bool),
        },
    )


def sync_accounts(ctx: Context) -> None:
    """ERP business customers -> CRM accounts 1-3 days after registration."""
    _users(ctx)
    g = ctx.state.group(cust.GROUP)
    acc = _acc_group(ctx)
    d = ctx.ordinal
    first = "crm_through" not in ctx.state.meta
    lag = 1 + keyed_int(ctx.seed, "crm.sync.lag", 0, 3, g["id"])
    eligible = (g["type"] == cust.BUSINESS) & (
        (g["credit"] >= 0) | (keyed_unit(ctx.seed, "crm.sync.other", g["id"]) < SYNC_OTHER_BUSINESS)
    )
    eligible &= ~np.isin(
        g["id"], acc["customer"]
    )  # not yet in the CRM (prospects converted keep their account)
    due = eligible & ((g["created"] + lag <= d) if first else (g["created"] + lag == d))
    idx = np.nonzero(due)[0]
    if not idx.size:
        ctx.state.meta["crm_through"] = d
        return
    company = g["company"][idx].astype(np.int64)
    ids = allocate_ids(ctx.state.counters, "crm.account", 0, idx.size)
    sync_day = g["created"][idx].astype(np.int64) + lag[idx]
    ts = local_instant(sync_day, keyed_int(ctx.seed, "crm.sync.time", 2 * 3600, 4 * 3600, ids))
    owners = _owner(ctx, company, ids, "crm.account.owner")
    seq = g["id"][idx] % 10**11
    has_number = keyed_unit(ctx.seed, "crm.erp.number", ids) >= 0.05
    numbers = [f"C{int(c)}{int(s):06d}" if h else None for c, s, h in zip(company, seq, has_number)]
    _emit_accounts(
        ctx,
        company,
        ids,
        g["name_key"][idx],
        g["id"][idx],
        owners,
        np.ones(idx.size, np.int64),
        ts,
        np.full(idx.size, d),
        numbers,
    )
    ctx.state.append_rows(
        ACCOUNTS,
        {
            "id": ids,
            "company": company,
            "customer": g["id"][idx],
            "name_key": g["name_key"][idx],
            "owner": owners,
            "relationship": np.ones(idx.size, np.int64),
            "erp_day": np.zeros(idx.size, np.int64),
            "created": sync_day,
        },
    )
    ctx.state.meta["crm_through"] = d


# -- leads, opportunities and quotes --------------------------------------------------------------


def _lead_group(ctx):
    g = ctx.state.group(LEADS)
    if not g:
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            LEADS, {"id": z, "company": z, "owner": z, "decide": z, "qualify": z.astype(bool)}
        )
        g = ctx.state.group(LEADS)
    return g


def _opp_group(ctx):
    g = ctx.state.group(OPPS)
    if not g:
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            OPPS,
            {
                "id": z,
                "company": z,
                "account": z,
                "contact": z,
                "lead": z,
                "owner": z,
                "created": z,
                "close": z,
                "won": z.astype(bool),
                "stage": z,
                "value": z,
                "est_close": z,
                "quote": z,
                "quote_rev": z,
                "quote_no": z,
                "review_wd": z,
            },
        )
        g = ctx.state.group(OPPS)
    return g


def leads(ctx: Context) -> None:
    d, day = ctx.ordinal, ctx.day
    g = _lead_group(ctx)
    # new leads on working days
    rs = ctx.stream("crm.leads")
    if day.isoweekday() <= 5:
        weights = np.array([COUNTRIES[c].store_target for c in COUNTRY_CODES], dtype=float)
        n = int(rs.poisson(LEADS_PER_DAY * ctx.scale * 7 / 5, 1)[0])
        if n:
            company = (1 + rs.choice(weights, n)).astype(np.int64)
            ids = allocate_ids(ctx.state.counters, "crm.lead", 0, n)
            owners = _owner(ctx, company, ids, "crm.lead.owner")
            qualify = keyed_unit(ctx.seed, "crm.lead.qualify", ids) < QUALIFY_SHARE
            decide = d + np.where(
                qualify,
                keyed_int(ctx.seed, "crm.lead.qday", 3, 22, ids),
                keyed_int(ctx.seed, "crm.lead.dday", 3, 31, ids),
            )
            ts = local_instant(np.full(n, d), keyed_int(ctx.seed, "crm.lead.time", 8 * 3600, 18 * 3600, ids))
            cols = {
                k: []
                for k in ("first_name", "last_name", "company_name", "email", "phone", "city", "country")
            }
            order_idx = []
            for c in np.unique(company):
                m = np.nonzero(company == c)[0]
                cc = COUNTRY_CODES[int(c) - 1]
                k = ids[m]
                p = people.persons(ctx.seed, cc, k)
                a = people.addresses(
                    ctx.seed, cc, k, 0, industrial=keyed_unit(ctx.seed, "customer.ind", k) < 0.5
                )
                bn = people.business_names(ctx.seed, cc, k, a.city)
                mails = people.emails(
                    ctx.seed, p.first_name, p.last_name, k, 0, [people.company_domain(b) for b in bn]
                )
                ph = people.phones(ctx.seed, cc, k, 0)
                txt = _country_text(ctx.seed, cc, k)
                for j, i in enumerate(m):
                    order_idx.append(i)
                    cols["first_name"].append(p.first_name[j])
                    cols["last_name"].append(p.last_name[j])
                    cols["company_name"].append(bn[j])
                    cols["email"].append(mails[j])
                    cols["phone"].append(ph[j])
                    cols["city"].append(a.city[j])
                    cols["country"].append(txt[j])
            perm = np.argsort(np.array(order_idx))
            cols = {k: [v[i] for i in perm] for k, v in cols.items()}
            topics = [
                "Renovation project",
                "New build",
                "Office refurbishment",
                "Roof replacement",
                "Bathroom renovation",
                "Garden and landscaping",
                "Energy upgrade",
                "Warehouse extension",
                "Apartment complex",
                "School maintenance",
            ]
            subj = [
                f"{topics[int(t)]} {cols['city'][i]}"
                for i, t in enumerate(keyed_int(ctx.seed, "crm.lead.topic", 0, len(topics), ids))
            ]
            ctx.out.add_rows(
                "crm.lead",
                {
                    "lead_id": ids,
                    "lead_guid": guids(ctx.seed, "lead", ids),
                    "subject": subj,
                    **cols,
                    "lead_source": (1 + keyed_int(ctx.seed, "crm.lead.source", 0, 5, ids)).astype(np.int64),
                    "owner_id": owners,
                    "statecode": np.zeros(n, np.int64),
                    "statuscode": np.ones(n, np.int64),
                    "created_on": ts,
                    "modified_on": ts,
                },
            )
            ctx.state.append_rows(
                LEADS, {"id": ids, "company": company, "owner": owners, "decide": decide, "qualify": qualify}
            )
            g = ctx.state.group(LEADS)
    # decisions
    due = np.nonzero(g["decide"] == d)[0]
    if due.size:
        q = g["qualify"][due]
        ts = local_instant(
            np.full(due.size, d), keyed_int(ctx.seed, "crm.lead.dtime", 9 * 3600, 17 * 3600, g["id"][due])
        )
        acc_ids = np.zeros(due.size, np.int64)
        if q.any():
            qi = due[q]
            company = g["company"][qi]
            acc_ids[q] = allocate_ids(ctx.state.counters, "crm.account", 0, qi.size)
            contacts, acc_rep = _emit_accounts(
                ctx,
                company,
                acc_ids[q],
                g["id"][qi],
                np.zeros(qi.size, np.int64),
                g["owner"][qi],
                np.full(qi.size, 2),
                ts[q] + US_PER_MINUTE,
                np.full(qi.size, d),
                [None] * qi.size,
            )
            ctx.state.append_rows(
                ACCOUNTS,
                {
                    "id": acc_ids[q],
                    "company": company,
                    "customer": np.zeros(qi.size, np.int64),
                    "name_key": g["id"][qi],
                    "owner": g["owner"][qi],
                    "relationship": np.full(qi.size, 2),
                    "erp_day": np.zeros(qi.size, np.int64),
                    "created": np.full(qi.size, d),
                },
            )
            first_contact = contacts[np.r_[0, np.nonzero(np.diff(acc_rep))[0] + 1]]
            _new_opportunities(
                ctx,
                company,
                acc_ids[q],
                first_contact,
                g["id"][qi],
                g["owner"][qi],
                ts[q] + 2 * US_PER_MINUTE,
            )
        reason = np.where(q, 3, 4 + keyed_int(ctx.seed, "crm.lead.reason", 0, 3, g["id"][due]))
        ctx.out.add_patches(
            "crm.lead",
            {
                "lead_id": g["id"][due],
                "qualified_account_id": Masked(acc_ids, ~q),
                "statecode": np.where(q, 1, 2),
                "statuscode": reason,
                "modified_on": ts + 3 * US_PER_MINUTE,
                "is_deleted": np.zeros(due.size, bool),
            },
        )
        keep = g["decide"] > d
        ctx.state.set_group(LEADS, {k: v[keep] for k, v in g.items()})


def _new_opportunities(ctx, company, accounts, contacts, leads_, owners, ts) -> None:
    n = accounts.size
    if not n:
        return
    d = ctx.ordinal
    ids = allocate_ids(ctx.state.counters, "crm.opportunity", 0, n)
    won = keyed_unit(ctx.seed, "crm.opp.won", ids) < WIN_SHARE
    weeks = keyed_int(ctx.seed, "crm.opp.weeks", 2, 11, ids)
    close = d + weeks * 7
    value_eur = (
        np.round(
            np.exp(np.log(20000) + 1.0 * (keyed_unit(ctx.seed, "crm.opp.value", ids) * 2 - 1) * 1.6) / 100
        )
        * 100
    )
    rate = np.array([COUNTRIES[COUNTRY_CODES[int(c) - 1]].pricing_rate for c in company])
    value = float_to_units(value_eur * rate, 2)
    names = [f"Project {int(k) % 9000 + 1000}" for k in keyed_u64(ctx.seed, "crm.opp.name", ids)]
    ctx.out.add_rows(
        "crm.opportunity",
        {
            "opportunity_id": ids,
            "opportunity_guid": guids(ctx.seed, "opportunity", ids),
            "name": names,
            "account_id": accounts,
            "contact_id": Masked(contacts, contacts == 0),
            "origin_lead_id": Masked(leads_, leads_ == 0),
            "owner_id": owners,
            "currency": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in company],
            "estimated_value": value,
            "estimated_close_date": close,
            "stage": np.ones(n, np.int64),
            "probability": np.full(n, 10),
            "statecode": np.zeros(n, np.int64),
            "statuscode": np.ones(n, np.int64),
            "created_on": ts,
            "modified_on": ts,
        },
    )
    z = np.zeros(n, np.int64)
    ctx.state.append_rows(
        OPPS,
        {
            "id": ids,
            "company": company.astype(np.int64),
            "account": accounts,
            "contact": contacts,
            "lead": leads_,
            "owner": owners,
            "created": np.full(n, d),
            "close": close,
            "won": won,
            "stage": np.ones(n, np.int64),
            "value": value,
            "est_close": close,
            "quote": z,
            "quote_rev": z.copy(),
            "quote_no": z.copy(),
            "review_wd": keyed_int(ctx.seed, "crm.opp.wd", 0, 5, ids),
        },
    )


def opportunities(ctx: Context) -> None:
    d, day = ctx.ordinal, ctx.day
    _opp_group(ctx)
    acc = _acc_group(ctx)
    # opportunities from existing customer accounts
    if day.isoweekday() <= 5 and acc["id"].size:
        rs = ctx.stream("crm.opps.existing")
        n = int(rs.poisson(OPPS_FROM_CUSTOMERS * ctx.scale * 7 / 5, 1)[0])
        cust_acc = np.nonzero((acc["relationship"] == 1) & (acc["created"] < d))[0]
        if n and cust_acc.size:
            pick = cust_acc[rs.integers(0, cust_acc.size, n)]
            ts = local_instant(np.full(n, d), rs.integers(9 * 3600, 17 * 3600, n))
            _new_opportunities(
                ctx,
                acc["company"][pick],
                acc["id"][pick],
                np.zeros(n, np.int64),
                np.zeros(n, np.int64),
                acc["owner"][pick],
                ts,
            )
    g = ctx.state.group(OPPS)
    if not g["id"].size or day.isoweekday() > 5:
        return
    # weekly review on the opportunity's weekday
    rev = np.nonzero(g["review_wd"] == day.weekday())[0]
    rev = rev[g["created"][rev] < d]
    if not rev.size:
        return
    closing = rev[g["close"][rev] <= d]
    open_ = rev[g["close"][rev] > d]
    ts = local_instant(
        np.full(rev.size, d), keyed_int(ctx.seed, "crm.opp.time", 9 * 3600, 18 * 3600, g["id"][rev], d)
    )
    tsm = dict(zip(rev.tolist(), ts.tolist()))
    # advance stages of open opportunities
    if open_.size:
        remaining = (g["close"][open_] - d) / 7.0
        target = np.clip(4 - np.floor(remaining / 2.5), 1, 4).astype(np.int64)
        g["stage"][open_] = np.maximum(g["stage"][open_], target)
        drift = 1 + 0.1 * (keyed_unit(ctx.seed, "crm.opp.drift", g["id"][open_], d) - 0.5)
        g["value"][open_] = np.round(g["value"][open_] * drift).astype(np.int64)
        _quotes(ctx, open_[g["stage"][open_] >= 3], ts_map=tsm)
        _opp_patch(ctx, open_, np.array([tsm[i] for i in open_.tolist()]), closed=False)
    if closing.size:
        _quotes(ctx, closing[g["quote"][closing] == 0], ts_map=tsm)
        _opp_patch(ctx, closing, np.array([tsm[i] for i in closing.tolist()]), closed=True)
        won = closing[g["won"][closing]]
        if won.size:
            ctx.scratch.setdefault("won_projects", []).append(won.copy())
            _won(ctx, won)
        keep = np.ones(g["id"].size, bool)
        keep[closing] = False
        ctx.state.set_group(OPPS, {k: v[keep] for k, v in g.items()})


def _opp_patch(ctx, idx, ts, closed: bool) -> None:
    g = ctx.state.group(OPPS)
    d = ctx.ordinal
    stage = g["stage"][idx]
    prob = np.array([10, 30, 60, 80])[stage - 1]
    won = g["won"][idx]
    ctx.out.add_patches(
        "crm.opportunity",
        {
            "opportunity_id": g["id"][idx],
            "estimated_value": g["value"][idx],
            "estimated_close_date": g["est_close"][idx],
            "stage": np.where(closed, 4, stage),
            "probability": np.where(closed, np.where(won, 100, 0), prob),
            "actual_close_date": Masked(np.full(idx.size, d), np.full(idx.size, not closed)),
            "actual_value": Masked(g["value"][idx], ~(won & closed) if closed else np.ones(idx.size, bool)),
            "statecode": np.where(closed, np.where(won, 1, 2), 0),
            "statuscode": np.where(closed, np.where(won, 3, 5), 1),
            "modified_on": ts,
            "is_deleted": np.zeros(idx.size, bool),
        },
    )


def _quotes(ctx, idx, ts_map) -> None:
    """Quote (revision) for opportunities in the propose stage: a first quote or a new revision."""
    g = ctx.state.group(OPPS)
    if not idx.size:
        return
    new_rev = (g["quote"][idx] == 0) | (
        (g["quote_rev"][idx] < 3) & (keyed_unit(ctx.seed, "crm.quote.rev", g["id"][idx], ctx.ordinal) < 0.35)
    )
    idx = idx[new_rev]
    if not idx.size:
        return
    cat = ctx.world.catalog
    d, year = ctx.ordinal, ctx.day.year
    first = g["quote"][idx] == 0
    numbers = g["quote_no"][idx].copy()
    if first.any():
        numbers[first] = ctx.state.counters.take(f"quote:{year}", int(first.sum()))
    qids = allocate_ids(ctx.state.counters, "crm.quote", 0, idx.size)
    old = g["quote"][idx]
    g["quote_no"][idx] = numbers
    g["quote_rev"][idx] += 1
    g["quote"][idx] = qids
    # lines: 3-15 business products
    n_lines = 3 + keyed_int(ctx.seed, "crm.quote.lines", 0, 13, qids)
    q_of = np.repeat(np.arange(idx.size), n_lines)
    line_no = np.arange(q_of.size) - np.repeat(np.cumsum(n_lines) - n_lines, n_lines) + 1
    active = (cat.launch <= d) & (cat.discontinued > d)
    w = np.cumsum(cat.popularity * (0.3 + cat.business_share) * active)
    u = keyed_unit(ctx.seed, "crm.quote.product", qids[q_of], line_no)
    prod = np.minimum(np.searchsorted(w, u * w[-1], side="right"), cat.size - 1)
    qty = (np.ceil(np.exp(keyed_unit(ctx.seed, "crm.quote.qty", qids[q_of], line_no) * 5)) * 1000).astype(
        np.int64
    )
    company = g["company"][idx]
    price = np.zeros(q_of.size, np.int64)
    for c in np.unique(company):
        m = company[q_of] == c
        net = np.round(current_prices(ctx.state, int(c))[prod[m]] / (1 + 0.21)).astype(np.int64)
        price[m] = net * 100
    pct = (keyed_int(ctx.seed, "crm.quote.disc", 0, 5, qids[q_of]) * 25000).astype(np.int64)
    gross = line_amount(price, qty)
    amount = gross - percent_of(gross, pct)
    total = np.bincount(q_of, weights=amount, minlength=idx.size).astype(np.int64)
    g["value"][idx] = total
    ts = np.array([ts_map[i] for i in idx.tolist()]) + US_PER_MINUTE
    ctx.out.add_rows(
        "crm.quote",
        {
            "quote_id": qids,
            "quote_guid": guids(ctx.seed, "quote", qids),
            "quote_number": quote_number(year, numbers),
            "revision_number": g["quote_rev"][idx],
            "opportunity_id": g["id"][idx],
            "account_id": g["account"][idx],
            "owner_id": g["owner"][idx],
            "currency": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in company],
            "total_amount": total,
            "valid_until": np.full(idx.size, d + 30),
            "statecode": np.ones(idx.size, np.int64),
            "statuscode": np.full(idx.size, 2),
            "created_on": ts,
            "modified_on": ts,
        },
    )
    ctx.out.add_rows(
        "crm.quote_line",
        {
            "quote_line_id": allocate_ids(ctx.state.counters, "crm.quote_line", 0, q_of.size),
            "quote_id": qids[q_of],
            "line_number": line_no,
            "product_number": [str(int(s)) for s in cat.sku[prod]],
            "description": [cat.name[p] for p in prod],
            "quantity": qty,
            "unit_price": price,
            "discount_percent": pct,
            "line_amount": amount,
            "created_on": ts[q_of],
            "modified_on": ts[q_of],
        },
    )
    revised = old > 0
    if revised.any():
        ctx.out.add_patches(
            "crm.quote",
            {
                "quote_id": old[revised],
                "statecode": np.full(int(revised.sum()), 3),
                "statuscode": np.full(int(revised.sum()), 5),
                "modified_on": ts[revised],
                "is_deleted": np.zeros(int(revised.sum()), bool),
            },
        )


def _won(ctx: Context, idx: np.ndarray) -> None:
    """Hand won projects to the ERP: customers for prospects, project-site address, order plan."""
    from brick_and_batch.sim import projects

    g = ctx.state.group(OPPS)
    projects.start(ctx, g["company"][idx], g["account"][idx], g["id"][idx], g["value"][idx])


# -- activities ----------------------------------------------------------------------------------------


def activities(ctx: Context) -> None:
    d, day = ctx.ordinal, ctx.day
    users = _users(ctx)
    reps = np.nonzero(users["role"] == 1)[0]
    acc = _acc_group(ctx)
    opp = ctx.state.group(OPPS)
    rows = []
    for r in reps:
        company = int(users["company"][r])
        if not is_working_day(COUNTRY_CODES[company - 1], day):
            continue
        uid = int(users["id"][r])
        n = 4 + int(keyed_int(ctx.seed, "crm.act.n", 0, 3, uid, d)[0])
        my_acc = acc["id"][(acc["owner"] == uid) & (acc["created"] < d)]
        my_opp = opp["id"][(opp["owner"] == uid)] if opp else np.zeros(0, np.int64)
        if not my_acc.size:
            continue
        for k in range(n):
            u = float(keyed_unit(ctx.seed, "crm.act.regarding", uid, d, k)[0])
            if u < 0.25 and my_opp.size:
                rt, rid = (
                    "opportunity",
                    int(my_opp[int(keyed_int(ctx.seed, "crm.act.opp", 0, my_opp.size, uid, d, k)[0])]),
                )
            else:
                rt, rid = (
                    "account",
                    int(my_acc[int(keyed_int(ctx.seed, "crm.act.acc", 0, my_acc.size, uid, d, k)[0])]),
                )
            rows.append((company, uid, rt, rid, k))
    if not rows:
        return
    n = len(rows)
    company = np.array([r[0] for r in rows])
    owner = np.array([r[1] for r in rows])
    rid = np.array([r[3] for r in rows])
    ids = allocate_ids(ctx.state.counters, "crm.activity", 0, n)
    atype = keyed_weighted(ctx.seed, "crm.act.type", [0.4, 0.4, 0.2], ids) + 1
    start_s = 8 * 3600 + keyed_int(ctx.seed, "crm.act.start", 0, 9 * 3600, ids)
    dur = np.where(atype == 1, 3600, np.where(atype == 2, 900, 300)) * US_PER_SECOND
    start = local_instant(np.full(n, d), start_s)
    lag_u = keyed_unit(ctx.seed, "crm.act.lag", ids)
    lag = np.where(
        lag_u < 0.6,
        0,
        np.where(
            lag_u < 0.9,
            keyed_int(ctx.seed, "crm.act.lag1", 1, 4, ids),
            keyed_int(ctx.seed, "crm.act.lag2", 4, 15, ids),
        ),
    )
    created = (
        start + dur + lag * US_PER_DAY + keyed_int(ctx.seed, "crm.act.log", 600, 7200, ids) * US_PER_SECOND
    )
    subjects = [
        SUBJECTS[int(t)][int(i) % len(SUBJECTS[int(t)])]
        for t, i in zip(atype, keyed_u64(ctx.seed, "crm.act.subject", ids))
    ]
    notes = []
    for i, c in zip(keyed_u64(ctx.seed, "crm.act.note", ids).tolist(), company):
        tpl = NOTES[i % len(NOTES)]
        notes.append(
            tpl.format(
                p=f"#{i % 900 + 100}", city=people.place_lists(COUNTRY_CODES[int(c) - 1]).cities[i % 10]
            )
        )
    outbox.hold(
        ctx,
        "crm.activity",
        {
            "activity_id": ids,
            "activity_guid": guids(ctx.seed, "activity", ids),
            "activity_type": atype.astype(np.int64),
            "subject": subjects,
            "description": [None if (int(k) % 7 == 0) else t for t, k in zip(notes, ids)],
            "regarding_type": [r[2] for r in rows],
            "regarding_id": rid,
            "owner_id": owner,
            "activity_date": np.full(n, d),
            "actual_start": start,
            "actual_end": start + dur,
            "statecode": np.ones(n, np.int64),
            "created_on": created,
            "modified_on": created,
        },
        d + lag,
    )
