# Getting started

Brick & Batch fills one schema-enabled lakehouse in Microsoft Fabric with the ERP and CRM data of a
fictional European DIY and building-materials retailer-wholesaler, and keeps adding yesterday's
business every night.

## Install in Microsoft Fabric

Create a **Python notebook** (not a Spark notebook) in the workspace you want to use, paste this
cell and run it:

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

`history_start_date` is the first day of the backfill: the seed run generates every day from that date up
to yesterday, and the daily schedule continues from there. An earlier date means a longer seed run and more
storage. It is locked after the install (see [Parameters](#parameters)). Leave the line out to use the
default, or to keep the installed date when you update an existing installation.

The cell loads [fabric_setup.py](../fabric_setup.py) from GitHub. `setup()` downloads the package and calls
`brick_and_batch.install()` with the options you give it; nothing has to be uploaded or installed with
`%pip`. It takes the newest release, or the development version (`main`) while there is no release.
`setup(version="0.1.0")` or `setup(version="main")` picks one yourself. The workspace needs outbound
access to `github.com`, `codeload.github.com` and `raw.githubusercontent.com`.

`install()`:

1. creates the lakehouse `BrickAndBatch` with schemas enabled (or reuses it);
2. uploads the package and a `config.json` with the locked parameters to `Files/_generator`;
3. creates the managed notebook `<lakehouse>_Generator` (`BrickAndBatch_Generator`) with the
   lakehouse as default lakehouse and the Python 3.12 kernel; every lakehouse has its own notebook
   and schedule;
4. schedules it daily at 02:00 (W. Europe Standard Time), starting at the next 02:00;
5. starts the seed run, which generates the history (follow it in the Monitoring hub). No run is
   started while one is already queued or in progress.

Running `install()` again changes nothing. Parameters you leave out keep their installed value, so
`install(schedule_time="04:30")` only moves the schedule. The package is uploaded again only when
its content differs from the installed one.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `seed` | `42` | Same seed and parameters give identical data. |
| `scale_factor` | `1` | About 3,000 sales a day across the group at 1. Tiers: 1, 10, 100, 1000; maximum 200,000. |
| `history_start_date` | January 1, two years ago (30 days ago above scale factor 1,000) | First day of the backfill: from the first day every company has a store and the range exists (2009-01-01 for seed 42) up to 2040. |
| `dirty_data_rate` | `0.01` | 0 = perfectly clean, 1 = lots of typos, format variants, placeholders and duplicates. |
| `lakehouse_name` | `"BrickAndBatch"` | Lakehouse to create or reuse (must have schemas enabled). |
| `schedule_time` | `"02:00"` | Daily run time (Europe/Amsterdam), `HH:mm`. |
| `run_now` | `True` | Start the seed run right away. |
| `vcores` | 2, or 16 from scale factor 100 on | Size of the managed notebook: 2, 4, 8, 16, 32 or 64 vCores (8 GB of memory each). |
| `workers` | one per vCore from scale factor 10 on | Processes that simulate the eight companies in parallel (at most eight are used). |

Defaults apply to a first install; later calls default to the installed values. The first four are
**locked**: changing them would rewrite history, so `install()` refuses a change unless you pass
`reset=True`.

## Scale tiers

| Scale factor | Sales per day | Rows per year (approx.) | Typical capacity |
|-------------:|--------------:|------------------------:|------------------|
| 1 | ~3,000 | ~29 M | F2 |
| 10 | ~30,000 | ~160 M | F2 (default 2-vCore notebook) |
| 100 | ~300,000 | ~1.6 B | F8–F16 (the notebook asks for 16 vCores) |
| 1,000 | ~3,000,000 | ~16 B | F8–F16 (16 vCores; 30 days of history by default) |

See [Fabric capacity](fabric-capacity.md) for notebook sizes, CU usage and assumptions.
Tiers above 1,000 (up to 200,000, ~490 B store receipt lines a year) are documented in
[Scale factors](scale-factors.md); the current single-node engine is not suitable for them.

A few million rows are master data and assortment (about 35,000 products in ~60 stores) and do
not grow with the scale factor. Measured runtimes are in [Fabric capacity](fabric-capacity.md).

## Day to day

- The schedule adds yesterday every night. If runs were skipped (capacity paused, schedule off),
  the next run catches up all missing days in order; nothing is ever skipped or doubled.
- A run stops after the current chunk when it reaches its time budget (100 minutes by default) and
  the next run continues where it stopped.
- Reruns of a day that is already generated do nothing.

```python
brick_and_batch.status()  # in a notebook with the BrickAndBatch lakehouse as default lakehouse
```

`status()` returns the locked parameters, the last completed date, how many days the data is behind,
the lock (`None` when no run is active), the log of the last run and the row count of every table.
Use `status(with_counts=False)` to skip the counts.

`status()`, `upgrade()`, `uninstall()` and `reset()` need the package in the notebook session: run the
setup lines with `download()` instead of `setup(...)`, then `import brick_and_batch`. `upgrade()`, `uninstall()` and `reset()` take a `lakehouse_name` when you
did not use the default one.

## Run it locally

```bash
pip install <wheel from the GitHub release>
brick-and-batch run --target local_lakehouse --scale 1 --start 2025-01-01
brick-and-batch status --target local_lakehouse
```

The folder uses the lakehouse layout (`Tables/erp/...`, `Tables/crm/...`, `Files/_generator`), so
the tables can be read with Spark, DuckDB, Polars or deltalake.

## FAQ

**How do I start over?** `brick_and_batch.reset(confirm=True)` deletes the `erp` and `crm` tables
and the generator state, and removes the schedule; then run `install()` again (any parameters). Other
schemas in the lakehouse are left alone. It cannot be undone.

**How do I change the dirty-data rate?** It is a locked parameter: reset and install again with the
new rate. (The clean values underneath are the same for the same seed, so you can compare a clean
and a dirty installation row by row.)

**How do I upgrade?** Run the setup cell again; it keeps the installed parameters that you leave out. Or run
`download()` and then `brick_and_batch.upgrade()`. A new release that changes generated data (a new *world version*) is
refused unless you pass `reset=True`, which starts over with the same parameters. History cannot be
continued with another world: existing customers, products and stores would change their names,
addresses and numbers on the next update.

**How do I remove it?** `brick_and_batch.uninstall()` removes the schedule and the notebook;
the tables stay, and a later `install()` continues where the last run stopped.
`uninstall(delete_lakehouse=True)` also deletes the lakehouse with everything in it.

**`reset()` or `uninstall()` says a run is in progress.** Nothing is deleted under a running job. Wait
for the run to finish, or cancel it in the Monitoring hub, and call it again.

**A run failed or was cancelled halfway. Is my data corrupt?** No. Every chunk is committed with a
progress record; on the next start, tables are restored to the last commit point before continuing.
If a run is killed hard, the generator lock expires after 15 minutes.
