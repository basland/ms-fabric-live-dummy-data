# Getting started

Brick & Batch fills one schema-enabled lakehouse in Microsoft Fabric with the ERP and CRM data of a
fictional European DIY and building-materials retailer-wholesaler, and keeps adding yesterday's
business every night.

## Install in Microsoft Fabric

Create a **Python notebook** (not a Spark notebook) in the workspace you want to use and run two cells:

```python
%pip install --no-deps https://github.com/basland/ms-fabric-live-dummy-data/releases/download/v0.1.0/brick_and_batch-0.1.0-py3-none-any.whl
```

```python
import brick_and_batch

brick_and_batch.install(scale_factor=1)
```

`install()`:

1. creates the lakehouse `BrickAndBatch` with schemas enabled (or reuses it);
2. uploads the package and a `config.json` with the locked parameters to `Files/_generator`;
3. creates the managed notebook `BrickAndBatch_Generator` with the lakehouse as default lakehouse;
4. schedules it daily at 02:00 (W. Europe Standard Time);
5. starts the seed run, which generates the history (follow it in the Monitoring hub).

Running `install()` again with the same parameters changes nothing.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `seed` | `42` | Same seed and parameters give identical data. |
| `scale_factor` | `1` | About 3,000 sales a day across the group at 1. Tiers: 1, 10, 100, 1000; maximum 200,000. |
| `history_start_date` | January 1, two years ago | First business day of the generated history. |
| `dirty_data_rate` | `0.01` | 0 = perfectly clean, 1 = lots of typos, format variants, placeholders and duplicates. |
| `lakehouse_name` | `"BrickAndBatch"` | Lakehouse to create or reuse (must have schemas enabled). |
| `schedule_time` | `"02:00"` | Daily run time (Europe/Amsterdam). |
| `run_now` | `True` | Start the seed run right away. |

The first four are **locked**: changing them would rewrite history, so `install()` refuses a
change unless you pass `reset=True`.

## Scale tiers

| Scale factor | Sales per day | Rows per year (approx.) | Typical capacity |
|-------------:|--------------:|------------------------:|------------------|
| 1 | ~3,000 | ~29 M | F2 |
| 10 | ~30,000 | ~170 M | F2–F4 (4-vCore notebook) |
| 100 | ~300,000 | ~1.6 B | F8–F16 (the notebook asks for 16 vCores) |

See [Fabric capacity](fabric-capacity.md) for notebook sizes, CU usage and assumptions.
Tiers above 1,000 (up to 200,000, ~490 B store receipt lines a year) are documented in
[Scale factors](scale-factors.md); the current single-node engine is not suitable for them.

A few million rows are master data and assortment (about 35,000 products in ~60 stores) and do
not grow with the scale factor. See [benchmarks](decisions/0001-merge-and-partitioning.md) for
measured runtimes.

## Day to day

- The schedule adds yesterday every night. If runs were skipped (capacity paused, schedule off),
  the next run catches up all missing days in order; nothing is ever skipped or doubled.
- A run stops after the current chunk when it reaches its time budget (100 minutes by default) and
  the next run continues where it stopped.
- Reruns of a day that is already generated do nothing.

```python
brick_and_batch.status()  # in a notebook with the BrickAndBatch lakehouse attached
```

## Run it locally

```bash
pip install brick-and-batch      # or the wheel from the release
brick-and-batch run --target local_lakehouse --scale 1 --start 2025-01-01
brick-and-batch status --target local_lakehouse
```

The folder uses the lakehouse layout (`Tables/erp/...`, `Tables/crm/...`, `Files/_generator`), so
the tables can be read with Spark, DuckDB, Polars or deltalake.

## FAQ

**How do I start over?** `brick_and_batch.reset(confirm=True)` deletes the `erp` and `crm` tables
and the generator state; then run `install()` again (any parameters).

**How do I change the dirty-data rate?** It is a locked parameter: reset and install again with the
new rate. (The clean values underneath are the same for the same seed, so you can compare a clean
and a dirty installation row by row.)

**How do I upgrade?** Install the new wheel with `%pip install --no-deps ...` and call
`brick_and_batch.upgrade()`. A new release that changes generated data (a new *world version*) is
refused unless you pass `reset=True` (start over) or `allow_world_change=True` (keep history; new
days follow the new world).

**How do I remove it?** `brick_and_batch.uninstall()` removes the schedule and the notebook;
`uninstall(delete_lakehouse=True)` also deletes the lakehouse.

**A run failed or was cancelled halfway. Is my data corrupt?** No. Every chunk is committed with a
progress record; on the next start, tables are restored to the last commit point before continuing.
If a run is killed hard, the generator lock expires after 3 hours.
