"""CRM, loyalty and project invariants: quotes, project names, closed customers, e-mail rules."""

from __future__ import annotations

import collections
import datetime as dt
import re

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.core.ids import COMPANY_CODES
from brick_and_batch.core.money import vat_from_gross
from brick_and_batch.runner import partitions
from brick_and_batch.runner.runner import Buffer
from brick_and_batch.schema import TABLES
from brick_and_batch.sim import crm
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim.reference import vat_units
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG


def _simulate(cfg, days: int, before_day=None) -> dict[str, list[dict]]:
    """Rows (and patches, as ``<table>:patch``) of the first ``days`` days, in memory.
    ``before_day(state, day)`` may change the state before a day is simulated."""
    sim = BrickAndBatchSimulation(cfg, MINI)
    state = sim.initial_state()
    out: dict[str, list[dict]] = {}
    day = cfg.history_start_date
    for _ in range(days):
        if before_day is not None:
            before_day(state, day)
        partitions.mark(state, day)
        buf = Buffer()
        buf.add(TABLES, sim.simulate_day(state, day), partitions.MonthLookup(state))
        for name, parts in buf.rows.items():
            for row in pa.concat_tables(parts).to_pylist():
                out.setdefault(name, []).append({**row, "_day": day})
        for name, parts in buf.patches.items():
            for row in pa.concat_tables(parts).to_pylist():
                out.setdefault(f"{name}:patch", []).append({**row, "_day": day})
        day += dt.timedelta(days=1)
    return out


def test_no_loyalty_year_end_on_the_first_day():
    """A history that starts on January 1 keeps the opening tiers and points (C1)."""
    cfg = MINI_CFG.replace(history_start_date=dt.date(2026, 1, 1))
    out = _simulate(cfg, 2)
    accounts = out["crm.loyalty_account"]
    assert accounts
    tiers = {a["tier"] for a in accounts}
    assert tiers == {1, 2, 3}
    assert not [t for t in out["crm.loyalty_transaction"] if t["transaction_type"] == 3]
    patched = {p["loyalty_account_id"]: p["tier"] for p in out.get("crm.loyalty_account:patch", [])}
    opening = {a["loyalty_account_id"]: a["tier"] for a in accounts}
    assert all(opening[k] == v for k, v in patched.items())


@pytest.fixture(scope="module")
def tables(mini_lakehouse):
    names = (
        "crm.quote",
        "crm.quote_line",
        "crm.opportunity",
        "crm.account",
        "crm.contact",
        "crm.lead",
        "erp.customer",
        "erp.customer_address",
        "erp.sales_order",
        "erp.product",
        "erp.list_price",
    )
    return {n: mini_lakehouse.table(n).to_pylist() for n in names}


def test_quote_revisions_share_the_number_of_the_first_quote(tables):
    """Revisions keep the number, including the year, of the first quote (C5)."""
    by_number = collections.defaultdict(list)
    for q in tables["crm.quote"]:
        by_number[q["quote_number"]].append(q)
    numbers_of_opp = collections.defaultdict(set)
    revised = 0
    for number, quotes in by_number.items():
        m = re.fullmatch(r"QUO-([A-Z]{2})-(\d{2})-(\d{6})", number)
        assert m, number
        assert len({q["opportunity_id"] for q in quotes}) == 1, number
        quotes.sort(key=lambda q: q["revision_number"])
        assert [q["revision_number"] for q in quotes] == list(range(1, len(quotes) + 1))
        assert int(m.group(2)) == quotes[0]["created_on"].year % 100
        revised += len(quotes) > 1
        numbers_of_opp[quotes[0]["opportunity_id"]].add(number)
    assert revised and all(len(v) == 1 for v in numbers_of_opp.values())


def test_quotes_close_with_their_opportunity(tables):
    """The last quote is won or lost with the opportunity, earlier ones are revised, open ones
    stay active; a lost opportunity gets no quote at closing; the actual value is the total of the
    final quote (C11)."""
    opps = {o["opportunity_id"]: o for o in tables["crm.opportunity"]}
    quotes = collections.defaultdict(list)
    for q in tables["crm.quote"]:
        quotes[q["opportunity_id"]].append(q)
    seen = collections.Counter()
    for oid, qs in quotes.items():
        o = opps[oid]
        qs.sort(key=lambda q: q["revision_number"])
        *older, last = qs
        assert all((q["statecode"], q["statuscode"]) == (3, 5) for q in older)
        state = {0: (1, 2), 1: (2, 3), 2: (3, 4)}[o["statecode"]]
        assert (last["statecode"], last["statuscode"]) == state
        if o["statecode"] != 0:  # nothing is quoted after the opportunity closed
            assert all(q["created_on"] < o["modified_on"] for q in qs)
        if o["statecode"] == 1:
            assert o["actual_value"] == last["total_amount"]
        if o["statecode"] == 0:
            assert o["estimated_value"] == last["total_amount"]
        seen[o["statecode"]] += 1
    assert seen[0] and seen[1] and seen[2]
    won = [o for o in opps.values() if o["statecode"] == 1]
    assert won and all(quotes[o["opportunity_id"]] for o in won)


def test_quote_prices_exclude_the_vat_of_their_country(tables):
    """Net quote prices use the VAT rate of the country, not a flat 21% (C12)."""
    sku = {p["sku"]: p["product_id"] for p in tables["erp.product"]}
    prices = collections.defaultdict(list)
    for r in tables["erp.list_price"]:
        prices[(r["product_id"], r["currency_code"])].append(r)
    quotes = {q["quote_id"]: q for q in tables["crm.quote"]}
    checked = collections.Counter()
    for line in tables["crm.quote_line"]:
        q = quotes[line["quote_id"]]
        country = q["quote_number"].split("-")[1]
        day = q["created_on"].date()
        rate = vat_units(country, False, day.toordinal())
        candidates = [
            round(float(r["unit_price"]) * 100)
            for r in prices[(sku[line["product_number"]], q["currency"])]
            if r["valid_from"] <= day and (r["valid_to"] is None or day <= r["valid_to"])
        ]
        nets = {int(vat_from_gross(np.array([c]), np.array([rate]))[0][0]) for c in candidates}
        assert round(float(line["unit_price"]) * 100) in nets, (country, line)
        checked[country] += 1
    assert {"CH", "SE", "DE"} <= set(checked)


def test_project_names_join_crm_and_erp(tables):
    """The project-site address and the orders carry the name of the won opportunity (C6)."""
    won = {o["name"]: o for o in tables["crm.opportunity"] if o["statecode"] == 1}
    sites = [a for a in tables["erp.customer_address"] if a["address_type"] == "PROJECT_SITE"]
    assert sites and all(a["name"] in won for a in sites)
    refs = {
        o["customer_reference"] for o in tables["erp.sales_order"] if o["delivery_address_id"] is not None
    }
    assert refs and refs <= set(won)
    per_company = collections.Counter(
        (o["account_id"] // 10**11, o["name"]) for o in tables["crm.opportunity"]
    )
    assert max(per_company.values()) == 1


def test_one_e_mail_rule_for_a_person_in_erp_and_crm(tables):
    """Loyalty members, the owner contact of a synced business and a qualified lead have the
    e-mail the ERP gives the same person (C15)."""
    erp = {c["customer_number"]: c for c in tables["erp.customer"]}
    members = [c for c in tables["crm.contact"] if c["is_loyalty_member"]]
    same = [
        erp[c["erp_customer_number"]]["email"] == c["email"]
        for c in members
        if erp[c["erp_customer_number"]]["email"]
    ]
    assert members and sum(same) / len(same) > 0.97
    accounts = {a["account_id"]: a for a in tables["crm.account"]}
    first_contact: dict[int, dict] = {}  # the person behind the business: the account's first contact
    for c in sorted(tables["crm.contact"], key=lambda c: c["contact_id"]):
        if c["parent_account_id"] in accounts:
            first_contact.setdefault(c["parent_account_id"], c)
    owners = [(accounts[k], c) for k, c in first_contact.items()]
    assert all(c["job_title"] == "Owner" for _, c in owners)
    pairs = [
        (erp[a["erp_customer_number"]]["email"], c["email"])
        for a, c in owners
        if a["relationship_type"] == 1 and a["erp_customer_number"] and erp[a["erp_customer_number"]]["email"]
    ]
    assert pairs and sum(x == y for x, y in pairs) / len(pairs) > 0.97
    owner_of = {a["account_id"]: c for a, c in owners}
    qualified = [x for x in tables["crm.lead"] if x["qualified_account_id"] is not None]
    assert qualified
    for lead in qualified:
        acc, contact = accounts[lead["qualified_account_id"]], owner_of[lead["qualified_account_id"]]
        assert (lead["company_name"], lead["email"]) == (acc["name"], contact["email"])
        assert (lead["first_name"], lead["last_name"]) == (contact["first_name"], contact["last_name"])


def test_closed_customer_becomes_a_former_customer():
    """A closed ERP customer: its account becomes a former customer, its open opportunities are
    lost, it gets no new ones and its projects no orders (C14)."""
    cfg = MINI_CFG.replace(history_start_date=dt.date(2025, 12, 1), scale_factor=1)
    closing_day = dt.date(2025, 12, 20)
    closed_ids: list[int] = []

    def close(state, day):
        if day != closing_day:
            return
        acc, opp = state.group(crm.ACCOUNTS), state.group(crm.OPPS)
        with_opp = np.isin(acc["id"], opp["account"]) & (acc["relationship"] == crm.CUSTOMER)
        pick = np.nonzero(with_opp)[0][:5]
        assert pick.size
        g = state.group(cust.GROUP)
        pos = cust.index_of_ids(state, acc["customer"][pick])
        g["status"][pos] = crm.CLOSED
        g["deleted"][pos] = True
        closed_ids.extend(acc["id"][pick].tolist())

    out = _simulate(cfg, 60, close)
    patches = [p for p in out["crm.account:patch"] if p["account_id"] in closed_ids]
    assert {p["account_id"] for p in patches if p["relationship_type"] == 3} == set(closed_ids)
    assert all(p["_day"] == closing_day for p in patches)
    opps = {o["opportunity_id"]: o for o in out["crm.opportunity"] if o["account_id"] in closed_ids}
    assert opps and all(o["created_on"].date() < closing_day for o in opps.values())
    closes = [p for p in out["crm.opportunity:patch"] if p["opportunity_id"] in opps and p["statecode"] != 0]
    assert closes and all(p["statecode"] == 2 for p in closes)
    assert all(a["relationship_type"] != 3 for a in out["crm.account"])


def test_former_customer_option_is_documented():
    from brick_and_batch.schema.option_sets import OPTION_SETS

    assert (crm.FORMER_CUSTOMER, "Former customer") in OPTION_SETS["account_relationship"][2]
    assert COMPANY_CODES[0] == "HQ"
