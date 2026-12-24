# ms-fabric-live-dummy-data

**Brick & Batch** — live ERP/CRM dummy data for Microsoft Fabric.

A Python package that installs into a Microsoft Fabric workspace with one command and keeps one
schema-enabled lakehouse filled with realistic, daily-changing source-system data of a fictional
European DIY and building-materials retailer-wholesaler. Every night a scheduled Python notebook
adds yesterday's business: store sales, webshop and B2B orders, purchasing, stock, invoices,
payments, a general ledger and a CRM.

Built for workshops, training, and for testing ingestion, ETL, data-quality and modelling work —
richer and messier than AdventureWorks or Wide World Importers, and it keeps moving.

- **58 tables** in two schemas: `erp` (47) and `crm` (11), fully normalized (header/line tables, code
  lists, keys, audit columns `created_on`, `modified_on`, `is_deleted`).
- **8 countries, 5 currencies**: NL, BE, DE, AT (EUR), CH (CHF), CZ (CZK), PL (PLN), SE (SEK).
- **Deterministic, idempotent, crash-safe**: same seed ⇒ same data; reruns are no-ops; missed days
  are caught up without gaps; interrupted runs recover.
- **Real source behaviour**: late-arriving rows, overwriting updates, validity-dated prices, soft
  deletes, duplicates and a tunable amount of dirty data.
- **Runs locally too**, in an environment that mirrors Fabric Runtime 2.0.

## Quickstart (Microsoft Fabric)

Create an empty **Python notebook** (not Spark) in your workspace, paste this cell and run it:

```python
import urllib.request

URL = "https://raw.githubusercontent.com/basland/ms-fabric-live-dummy-data/main/fabric_setup.py"
exec(urllib.request.urlopen(URL).read().decode())
setup(
    # Locked after the first install
    scale_factor=1,  # volume: 1, 10, 100 or 1000 (1 is about 3,000 sales a day)
    history_start_date="2024-01-01",  # first day of the backfill (YYYY-MM-DD), which runs up to yesterday
    # dirty_data_rate=0.01,  # 0 = clean, 1 = lots of garbage
    # seed=42,  # another seed gives another set of customers, stores and sales
    # Optional: remove the first # on a line to change the default shown
    # lakehouse_name="BrickAndBatch",  # lakehouse to create or reuse
    # schedule_time="02:00",  # daily run, Europe/Amsterdam
    # run_now=True,  # False: do not start the backfill right away
    # vcores=2,  # notebook size: 2, 4, 8, 16, 32 or 64 (default 16 from scale factor 100 on)
    # workers=1,  # parallel processes, at most 8 (default one per vCore from scale factor 10 on)
    # version="latest",  # a release such as "0.1.0", or "main" for the development version
    # reset=False,  # True DELETES all generated data and starts over
)
```

This downloads the package from GitHub, creates the lakehouse `BrickAndBatch`, a managed notebook with a daily schedule (02:00
Europe/Amsterdam) and starts the seed run. The same cell is in
[notebooks/install_brick_and_batch.ipynb](notebooks/install_brick_and_batch.ipynb). Choose `history_start_date`
before the first run: it is locked after that, and an earlier date means a longer seed run. See [Getting started](docs/getting-started.md).

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `seed` | `42` | Same seed and parameters give identical data. |
| `scale_factor` | `1` | ~3,000 sales a day at 1; tiers 1 / 10 / 100 / 1000, up to 200,000. |
| `history_start_date` | Jan 1, two years ago (30 days above SF 1,000) | First day of the backfill that the seed run generates. |
| `dirty_data_rate` | `0.01` | 0 = clean … 1 = lots of garbage. |

## Scale and runtimes

| Scale factor | Rows per year | Seed run on Fabric | Seed run on a laptop (Apple silicon) |
|-------------:|--------------:|--------------------|--------------------------------------|
| 1 | ~29 M | 3 years in 18 min (F2, 2 vCores) | 1 year in 86 s |
| 10 | ~160 M | not measured | 3 years in 13 min |
| 100 | ~1.6 B | not measured | 2 weeks in 43 s (8 workers) |
| 1,000 | ~16 B | 90 days in 69 min (F16, 16 vCores) | |

Details and nightly runs: [Fabric capacity](docs/fabric-capacity.md).

About 5 M rows are master data and assortment (35,000 products in ~60 stores) and do not grow with
the scale factor. At scale factor 1 a year has 2.5 M store receipt lines; the maximum scale factor
200,000 corresponds to ~490 B receipt lines a year (40,000 ≈ 100 B). Above 1,000 the current
single-node engine is not suitable; see [Scale factors](docs/scale-factors.md).

## Tables

| Area | Tables |
|------|--------|
| Organisation & reference | company, warehouse, cost_center, country, currency, unit_of_measure, code_list, vat_rate, exchange_rate |
| Product | product_category, product, brand, list_price, promotion, promotion_product |
| Purchasing | supplier, product_supplier, purchase_price, standard_cost, purchase_order(+_line), goods_receipt(+_line), supplier_invoice(+_line), supplier_payment |
| Inventory | replenishment_rule, stock_movement, transfer_order(+_line), stock_count(+_line) |
| Sales | customer, customer_address, pos_transaction(+_line), pos_payment, sales_order(+_line), shipment(+_line), sales_invoice(+_line), customer_payment |
| Finance | gl_account, journal_entry(+_line) |
| CRM | system_user, account, contact, lead, opportunity, quote, quote_line, activity, loyalty_account, loyalty_transaction, option_set_value |

Full details: [data dictionary (erp)](docs/data-dictionary/erp.md), [data dictionary (crm)](docs/data-dictionary/crm.md),
[ERDs](docs/erd/README.md), [schema.json](docs/schema.json).

## Documentation

- [Getting started](docs/getting-started.md) — install, parameters, scale tiers, FAQ
- [Scale factors](docs/scale-factors.md) — volumes per tier up to ~500 B receipt lines a year
- [Fabric capacity](docs/fabric-capacity.md) — notebook size and capacity per scale factor
- [Business model](docs/business-model.md) — companies, processes, chart of accounts, posting rules
- [Scenarios](docs/scenarios.md) — the data-engineering exercises this data supports
- [How it works](docs/how-it-works.md) — determinism, chunks, recovery, state
- [Decisions](docs/decisions/) — design decisions with measurements

## Run locally

```bash
pip install <wheel from the GitHub release>
brick-and-batch run --target local_lakehouse --scale 1 --start 2025-01-01
brick-and-batch status --target local_lakehouse
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) (local Fabric Runtime 2.0 environment, tests, wheel build)
and [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
