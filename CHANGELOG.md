# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First version of Brick & Batch (world version 1).

### Added

- Python package `brick_and_batch` (wheel `brick_and_batch-<version>-py3-none-any.whl`) with the
  `brick-and-batch` command-line tool (`run`, `status`, `reset`, `docs`).
- Fabric integration: `install()`, `run()`, `status()`, `uninstall()`, `reset()`, `upgrade()`; a
  managed Python notebook with a daily schedule; OneLake target; Fabric REST client.
- Generator engine: deterministic keyed random streams, chunked commits with state snapshots and
  write-once progress records, crash recovery, lease lock, catch-up of missing days, time budget,
  maintenance (compaction, vacuum, metadata cleanup) and parallel table writes.
- 58 tables (`erp` 47, `crm` 11) covering organisation, products and prices, purchasing, inventory,
  store and webshop sales, billing and receivables, payables, general ledger and CRM with loyalty.
- Source realism: late-arriving rows (outbox), overwriting updates, soft deletes, duplicates and a
  dirty-data engine controlled by `dirty_data_rate`.
- Generated docs (data dictionary, ERDs, `schema.json`) and hand-written docs (getting started,
  business model, scenarios, how it works).
- Local development environment mirroring Fabric Runtime 2.0 (Python 3.13, Spark 4.1.1, Delta Lake
  4.2, Java 21) with Spark read-back tests.
- Store sales run in blocks of stores, in threads when cores are free; faster ledger grouping and
  receipt numbers. The generated data is unchanged.
- Names, addresses, e-mails and numbers are built as whole columns: the first day of a large scale
  factor is about four times faster. The generated data is unchanged.
- `reset()` and `uninstall()` refuse to delete anything under a running job; `reset()` also removes the
  schedule, so no nightly run starts without state; `status()` reports when nothing is installed.
- One-cell setup for Fabric (`fabric_setup.py`): downloads the package from GitHub and installs it,
  without uploads or `%pip`. The cell lists every option, including the first day of
  the backfill.
- Needs deltalake 1.1 or newer (the managed Fabric notebook has 1.5).
- CI (lint, tests on Python 3.10-3.13, Fabric pins, the oldest supported deltalake, wheel, Spark, docs
  drift) and a release workflow.
