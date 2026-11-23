import collections
import datetime as dt
import re


def test_users_and_option_sets(mini_lakehouse):
    users = mini_lakehouse.table("crm.system_user").to_pylist()
    per = collections.Counter((u["country"], u["role"]) for u in users)
    assert all(per[(c, 1)] >= 2 and per[(c, 3)] == 1 for c in {u["country"] for u in users})
    labels = {
        (r["option_set_name"], r["value"]) for r in mini_lakehouse.table("crm.option_set_value").to_pylist()
    }
    assert ("opportunity_statecode", 1) in labels and ("loyalty_tier", 3) in labels


def test_account_sync_and_links(mini_lakehouse):
    accounts = mini_lakehouse.table("crm.account").to_pylist()
    customers = {r["customer_number"]: r for r in mini_lakehouse.table("erp.customer").to_pylist()}
    synced = [a for a in accounts if a["relationship_type"] == 1]
    assert synced
    linked = [a for a in synced if a["erp_customer_number"]]
    assert 0.85 < len(linked) / len(synced) <= 1.0
    for a in linked:
        c = customers[a["erp_customer_number"]]
        assert c["customer_type"] == "BUSINESS"
        lag = (a["created_on"] - c["created_on"]).total_seconds() / 86400
        if lag < 0:  # a prospect that became an ERP customer after winning a project
            assert a["account_guid"] and -lag < 120
        elif c["created_on"].date() >= dt.date(2025, 12, 1):
            assert 0 < lag <= 4
    guids = [a["account_guid"] for a in accounts]
    assert len(set(guids)) == len(guids)
    assert all(re.match(r"^ACC-[A-Z]{2}-\d{7}$", a["account_number"]) for a in accounts)


def test_leads_and_opportunities(mini_lakehouse):
    leads = mini_lakehouse.table("crm.lead").to_pylist()
    decided = [x for x in leads if x["statecode"] != 0]
    assert decided
    qualified = [x for x in decided if x["statecode"] == 1]
    assert 0.1 < len(qualified) / len(decided) < 0.45
    assert all(x["qualified_account_id"] is not None for x in qualified)
    opps = mini_lakehouse.table("crm.opportunity").to_pylist()
    closed = [o for o in opps if o["statecode"] != 0]
    assert closed
    for o in closed:
        assert o["actual_close_date"] is not None and o["actual_close_date"] >= o["created_on"].date()
        assert (o["actual_value"] is not None) == (o["statecode"] == 1)
    quotes = mini_lakehouse.table("crm.quote").to_pylist()
    assert quotes and all(q["revision_number"] >= 1 for q in quotes)
    skus = {r["sku"] for r in mini_lakehouse.table("erp.product").to_pylist()}
    assert all(line["product_number"] in skus for line in mini_lakehouse.table("crm.quote_line").to_pylist())


def test_won_projects_drive_erp_orders(mini_lakehouse):
    addresses = {
        r["customer_address_id"]: r for r in mini_lakehouse.table("erp.customer_address").to_pylist()
    }
    assert addresses
    orders = [
        o for o in mini_lakehouse.table("erp.sales_order").to_pylist() if o["delivery_address_id"] is not None
    ]
    assert orders
    for o in orders:
        a = addresses[o["delivery_address_id"]]
        assert a["customer_id"] == o["customer_id"]
        assert o["delivery_street"] == a["street"] and o["customer_reference"].startswith("Project")


def test_activity_logging_lag(mini_lakehouse):
    acts = mini_lakehouse.table("crm.activity").to_pylist()
    lags = collections.Counter()
    for a in acts:
        lag = (a["created_on"].date() - a["activity_date"]).days
        assert 0 <= lag <= 15
        lags["same" if lag == 0 else "1-3" if lag <= 3 else "later"] += 1
    n = sum(lags.values())
    assert 0.5 < lags["same"] / n < 0.7
    assert 0.2 < lags["1-3"] / n < 0.4
    assert 0.04 < lags["later"] / n < 0.16


def test_loyalty_balances_and_claims(mini_lakehouse):
    acc = {r["loyalty_account_id"]: r for r in mini_lakehouse.table("crm.loyalty_account").to_pylist()}
    total = collections.Counter()
    for t in mini_lakehouse.table("crm.loyalty_transaction").to_pylist():
        total[t["loyalty_account_id"]] += t["points"]
    assert all(acc[k]["points_balance"] == v for k, v in total.items())
    assert all(a["points_balance"] >= 0 for a in acc.values())
    pos = mini_lakehouse.table("erp.pos_transaction").to_pylist()
    claimed = [p for p in pos if p["customer_id"] is not None and p["modified_on"] > p["created_on"]]
    assert claimed
    assert all((p["modified_on"] - p["created_on"]).days >= 0 for p in claimed)


def test_late_store_batches(mini_lakehouse):
    pos = mini_lakehouse.table("erp.pos_transaction").to_pylist()
    store_days = collections.defaultdict(set)
    for p in pos:
        store_days[(p["store_id"], p["business_date"])].add(
            (p["created_on"].date() - p["business_date"]).days
        )
    late = [k for k, v in store_days.items() if max(v) >= 1 and min(v) >= 1]
    share = len(late) / len(store_days)
    assert 0.005 < share < 0.05
    assert all(max(v) <= 3 for v in store_days.values())
