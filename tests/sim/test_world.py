import collections
import datetime as dt
import itertools

import numpy as np
import pytest

from brick_and_batch.config import ConfigError, GeneratorConfig, supported_days
from brick_and_batch.core.ids import make_id
from brick_and_batch.world.catalog import build_catalog
from brick_and_batch.world.geo import COUNTRY_CODES
from brick_and_batch.world.network import build_network, first_day_with_stores
from brick_and_batch.world.people import business_names
from brick_and_batch.world.world import MINI, World


@pytest.fixture(scope="module")
def catalog():
    return build_catalog(42, 35_000)


def test_catalog_size_and_uniqueness(catalog):
    day = dt.date(2026, 6, 1).toordinal()
    active = (catalog.launch <= day) & (catalog.discontinued > day)
    assert 33_000 < active.sum() < 39_000
    assert len(set(catalog.name)) == catalog.size
    assert len(set(catalog.sku.tolist())) == catalog.size
    assert set(catalog.subcategory.tolist()) == set(catalog.subcategories)
    assert len(catalog.departments) == 15 and len(catalog.subcategories) > 380


def test_catalog_deterministic():
    a, b = build_catalog(7, 2000), build_catalog(7, 2000)
    assert a.name == b.name and np.array_equal(a.base_price, b.base_price)
    assert build_catalog(8, 2000).name != a.name


def test_brands_suppliers_margins(catalog):
    assert (catalog.brand >= 0).all() and (catalog.supplier >= 0).all()
    assert 0.15 < catalog.is_own_label.mean() < 0.22
    assert catalog.margin[catalog.is_own_label].mean() > catalog.margin[~catalog.is_own_label].mean()
    own_sup = {catalog.supplier_info[s]["name"] for s in catalog.supplier[catalog.is_own_label]}
    assert all(
        "Brick & Batch" in catalog.supplier_info[i]["brands"]
        for i, s in enumerate(catalog.supplier_info)
        if s["name"] in own_sup
    )


def test_uom_sensible(catalog):
    by_sub = collections.defaultdict(set)
    for s, u in zip(catalog.subcategory.tolist(), catalog.uom):
        by_sub[s].add(u)
    assert all(len(v) == 1 for v in by_sub.values())


def test_garden_launches_in_spring(catalog):
    from brick_and_batch.world.catalog import SEASON_PROFILES

    garden = (catalog.season == SEASON_PROFILES.index("garden")) & (
        catalog.launch >= dt.date(2021, 1, 1).toordinal()
    )
    months = collections.Counter(dt.date.fromordinal(int(d)).month for d in catalog.launch[garden])
    assert set(months) <= {2, 3}


def test_reduced_vat_is_an_explicit_flag_per_subcategory(catalog):
    """Only live plants, bulbs and seeds are sold at the reduced rate; names do not matter (C2)."""
    reduced = {catalog.categories[s].name for s in np.unique(catalog.subcategory[catalog.reduced_vat])}
    assert reduced == {
        "Perennials",
        "Shrubs & Hedging",
        "Bulbs & Seeds",
        "Indoor Plants",
        "Fruit Trees & Climbers",
    }
    names = {catalog.categories[s].name for s in catalog.subcategories}
    for standard in (
        "LED Bulbs E27",
        "Hedge Trimmers & Strimmers",
        "Artificial Christmas Trees",
        "Pots & Planters",
    ):
        assert standard in names and standard not in reduced


def test_network():
    a, b = build_network(42), build_network(42)
    assert a.code == b.code and np.array_equal(a.opened, b.opened)
    day = dt.date(2026, 6, 1).toordinal()
    stores = (~a.is_dc) & a.open_mask(day)
    assert 55 <= stores.sum() <= 66
    assert a.is_dc.sum() == 8
    assert len(set(a.code)) == a.size


def test_history_start_is_checked_against_the_world():
    """A start before every company has a store (or the range exists) is refused, so a run cannot
    stop halfway on a company without a store (C8)."""
    first, _ = supported_days(42)
    net = build_network(42)
    se = (~net.is_dc) & (net.company == 8)
    assert first >= dt.date.fromordinal(int(net.opened[se].min())) == dt.date(2008, 4, 3)
    assert first == max(dt.date(2009, 1, 1), first_day_with_stores(net))
    GeneratorConfig(seed=42, history_start_date=first)
    with pytest.raises(ConfigError, match="every company"):
        GeneratorConfig(seed=42, history_start_date=first - dt.timedelta(days=1))
    with pytest.raises(ConfigError, match="every company"):
        GeneratorConfig(seed=123, history_start_date=dt.date(2010, 1, 1))  # first Swedish store 2011
    # the mini world has fewer stores, so it starts later
    with pytest.raises(ConfigError, match="every company"):
        World(GeneratorConfig(seed=42, history_start_date=dt.date(2015, 1, 1)), MINI)
    assert supported_days(42, MINI.store_scale)[0] > first


def test_world_horizon_fails_clearly():
    """Beyond the planned product launches the run stops with a clear message (C18)."""
    _, last = supported_days(42)
    assert last == dt.date(2040, 12, 31)
    with pytest.raises(ConfigError, match="generated up to"):
        GeneratorConfig(seed=42, history_start_date=last + dt.timedelta(days=1))
    world = World(GeneratorConfig(seed=42, history_start_date=dt.date(2025, 12, 1)), MINI)
    world.check_day(last)
    with pytest.raises(RuntimeError, match="beyond the last day"):
        world.check_day(last + dt.timedelta(days=1))


def test_business_names_rarely_repeat():
    """The business-name grammar is wide enough that names rarely repeat within a country (C13)."""
    for i, country in enumerate(COUNTRY_CODES, start=1):
        keys = make_id(i, np.arange(1, 2001))
        names = business_names(42, country, keys).to_pylist()
        counts = collections.Counter(names)
        assert sum(counts[n] > 1 for n in names) / len(names) < 0.05, country
        assert business_names(42, country, keys[:50]).to_pylist() == names[:50]
    keys = make_id(3, np.arange(1, 20_001))
    names = business_names(42, "DE", keys).to_pylist()
    counts = collections.Counter(names)
    assert sum(counts[n] > 1 for n in names) / len(names) < 0.06


def test_reference_tables(mini_lakehouse):
    fx = mini_lakehouse.table("erp.exchange_rate").to_pylist()
    daily = [r for r in fx if r["rate_type"] == "DAILY"]
    assert daily and all(r["rate_date"].weekday() < 5 for r in daily)
    assert not [
        r
        for r in daily
        if r["rate_date"] in (dt.date(2025, 12, 25), dt.date(2025, 12, 26), dt.date(2026, 1, 1))
    ]
    assert {r["to_currency_code"] for r in daily} == {"CHF", "CZK", "PLN", "SEK", "USD"}
    assert any(r["rate_type"] == "PRICING" and r["rate_date"] == dt.date(2026, 1, 1) for r in fx)
    vat = mini_lakehouse.table("erp.vat_rate").to_pylist()
    groups = collections.defaultdict(list)
    for r in vat:
        groups[(r["country_code"], r["vat_class"])].append(r)
    assert len(groups) == 16
    for rows in groups.values():
        rows.sort(key=lambda r: r["valid_from"])
        for x, y in itertools.pairwise(rows):
            assert x["valid_to"] + dt.timedelta(days=1) == y["valid_from"]
        assert rows[-1]["valid_to"] is None


def test_purchase_prices_and_standard_cost(mini_lakehouse):
    pp = mini_lakehouse.table("erp.purchase_price").to_pylist()
    lp = {
        r["product_id"]: r["unit_price"]
        for r in mini_lakehouse.table("erp.list_price").to_pylist()
        if r["company_id"] == 1000
    }
    for r in pp[:500]:
        if r["currency_code"] == "EUR":
            assert r["unit_cost"] < lp[r["product_id"]]
    sc = mini_lakehouse.table("erp.standard_cost")
    years = set(sc["fiscal_year"].to_pylist())
    assert years == {2025, 2026}
    products = mini_lakehouse.table("erp.product")
    assert set(products["brand_id"].to_pylist()) <= set(
        mini_lakehouse.table("erp.brand")["brand_id"].to_pylist()
    )
    ps = mini_lakehouse.table("erp.product_supplier")
    assert set(ps["product_id"].to_pylist()) == set(products["product_id"].to_pylist())


def test_local_price_points(mini_lakehouse):
    lp = mini_lakehouse.table("erp.list_price").to_pylist()
    for r in lp:
        cents = int(r["unit_price"] * 100)
        if r["currency_code"] in ("CZK", "SEK"):
            if cents >= 10000:
                assert cents % 1000 == 900
            elif cents >= 2900:
                assert cents % 500 == 400
            else:
                assert cents % 100 == 0
        elif cents >= 999:
            assert cents % 100 == 99
        elif cents >= 299:
            assert cents % 50 == 49
        else:
            assert cents % 10 == 9


def test_promotions(mini_lakehouse):
    pr = mini_lakehouse.table("erp.promotion").to_pylist()
    per = collections.Counter((r["company_id"], r["start_date"].replace(day=1)) for r in pr)
    assert all(2 <= v <= 4 for v in per.values())
    assert all(r["end_date"] >= r["start_date"] for r in pr)


@pytest.mark.slow
def test_garden_revenue_peaks_april_to_june(tmp_path):
    from brick_and_batch.runner.runner import run
    from brick_and_batch.storage.target import LocalTarget
    from brick_and_batch.world.catalog import SEASON_PROFILES
    from tests.sim_fixtures import Lakehouse

    cfg = GeneratorConfig(
        seed=42, scale_factor=0.05, history_start_date=dt.date(2025, 1, 1), dirty_data_rate=0
    )
    run(LocalTarget(tmp_path), cfg, until=dt.date(2025, 12, 31), log=lambda m: None)
    lh = Lakehouse(tmp_path)
    cat = build_catalog(42, 35_000)
    garden_ids = set(cat.product_id[cat.season == SEASON_PROFILES.index("garden")].tolist())
    lines = lh.table("erp.pos_transaction_line").to_pylist()
    receipts = {
        r["pos_transaction_id"]: r["business_date"].month for r in lh.table("erp.pos_transaction").to_pylist()
    }
    rev = collections.Counter()
    for r in lines:
        if r["product_id"] in garden_ids:
            rev[receipts[r["pos_transaction_id"]]] += float(r["line_amount"])
    top3 = {m for m, _ in rev.most_common(3)}
    assert top3 <= {4, 5, 6, 7}
