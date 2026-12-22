# Fabric capacity per scale factor

Which Fabric capacity and notebook size you need for each scale factor. The guidance combines what
Microsoft documents, what we measured locally, and assumptions that still have to be confirmed on a
real capacity (listed at the end). Treat the numbers as starting points, not
guarantees.

## What Microsoft documents

| Fact | Source |
|------|--------|
| A Python notebook (pure Python, no Spark) runs on a single node with **2 vCores and 16 GB memory by default**. | [Python experience on Notebook](https://learn.microsoft.com/en-us/fabric/data-engineering/using-python-experience-on-notebook) |
| Larger sizes are set with `%%configure` in the first cell: `"vCores"` with recommended values **4, 8, 16, 32, 64**; "Fabric will allocate matched memory according to the specified vCores". | same page |
| Session start can take **up to three minutes** when it does not hit the live pool. | same page |
| F SKUs provide 2 (F2) to 8,192 (F8192) **capacity units (CU)**; notebooks need an F or trial capacity. | [Licenses](https://learn.microsoft.com/en-us/fabric/enterprise/licenses) |
| For Spark, **one CU = two Spark vCores**, with bursting up to 3x (F2: 4 Spark vCores, 20 with burst). | [Spark compute](https://learn.microsoft.com/en-us/fabric/data-engineering/spark-compute), [Concurrency and queueing](https://learn.microsoft.com/en-us/fabric/data-engineering/spark-job-concurrency-and-queueing) |
| Spark node sizes: Small 4 vCores / 32 GB, Medium 8 / 64 GB, Large 16 / 128 GB, X-Large 32 / 256 GB, XX-Large 64 / 512 GB (X-Large and up not on trial capacities). | [Spark compute](https://learn.microsoft.com/en-us/fabric/data-engineering/spark-compute) |
| Background operations (scheduled notebook runs are background for Spark) are **smoothed over 24 hours**; an F2 provides 48 CU-hours per day. Throttling starts when future usage exceeds 10 minutes of capacity. | [Throttling](https://learn.microsoft.com/en-us/fabric/enterprise/throttling), [Billing for Spark](https://learn.microsoft.com/en-us/fabric/data-engineering/billing-capacity-management-for-spark) |

**Not documented** (as of November 2026):
- how many CU a Python notebook vCore consumes;
- whether Python notebook runs are background operations;
- whether a capacity size limits the Python notebook size (for example, a 16-vCore Python notebook on
  an F2).

Below we **assume** Python notebooks behave like Spark: 2 vCores = 1 CU, background smoothing over 24
hours. The 8 GB of memory per vCore is measured (15.6 GB at 2 vCores, 126 GB at 16).

## What we measured on Fabric (F2, November 2026)

Workspace on an F2 capacity (Switzerland North), installed with `install()`, managed notebook on
the Python 3.12 kernel (2 vCores, 15.6 GB, deltalake 1.5.0, pyarrow 22, numpy 1.26.4).

| Scale factor | Run | Generated | Wall clock | Peak memory |
|-------------:|-----|-----------|-----------:|------------:|
| 1 | seed, 3 years (2023-11-23 to 2026-11-22) | 71.6 M rows in 58 tables, 1,096 days | 18 min run, 19 min job | 3.0 GB |
| 1 | rerun when up to date (on demand and scheduled) | nothing | 14-16 s run, 35-46 s job | |

- The tables are identical to a local run of the same parameters (all 58 fingerprints), and Fabric
  Spark 4.1 reads every table with the same row counts.
- Fabric runs this seed about 3.7 times slower than the local machine (293 s); simulation is 59%
  of the run, writes and maintenance on OneLake most of the rest (MERGE 280 s, vacuum during the
  seed 369 s, compaction 163 s).
- A job takes 20-30 s longer than the run itself (session start from the live pool).

## What we measured on Fabric at scale factor 1,000 (F16, November 2026)

Capacity F16, managed notebook with 16 vCores (126 GB), eight company slices, seed run of the
history in one notebook job. Rows are new rows; patches are updates of earlier rows.

| History | Chunks and merge budget | Rows | Patches | Job time | Of which maintenance | Seconds per simulated day | Peak memory |
|--------:|-------------------------|-----:|--------:|---------:|---------------------:|--------------------------:|------------:|
| 30 days | one day, 8 M patches | 0.72 B | 84 M | 56 min | 6 min | 90 | 34 GB |
| 60 days | one week, 8 M patches | 1.4 B (est.) | | 58 min, then failed in maintenance | | 52 | |
| 90 days | one week, 40 M patches | 2.21 B | 310 M | 69 min | 14 min | 32 | 45 GB |

- With one MERGE per day, the merges set the pace after two weeks: each rewrote the whole current
  month of the patched tables (2.55 B rows rewritten for 84 M patches). Weekly chunks and a 40 M
  patch budget cut a simulated day from 90 to 32 seconds; the simulation (Germany, the largest
  slice) is now the largest phase (1,856 s of 3,726 s), merges 1,262 s, maintenance 825 s.
- Throughput of the 90-day run: about 600,000 rows per second including maintenance, 760,000
  without. 16 vCores for 69 minutes are about 9 CU-hours.
- The 60-day run committed every day and then failed during maintenance without a run log; a
  failed run now leaves one, and maintenance errors are warnings (the data is committed).
- Realistic boundary on this notebook size: about one quarter of history per 100-minute run.
  A year takes about four runs (3.5-4 hours); peak memory grows with the size of the month
  partitions the merges rewrite, so watch the run log beyond 90 days.

The scale factor 1,000 runs predate store blocks and whole-column text building (see
[how it works](how-it-works.md)); the simulation part should now be faster.

## What we measured (locally, Apple silicon, 10 cores, 32 GB)

After the optimisation work of November 2026 (month partitions, pruned MERGE, writer thread,
simulation hot paths). Every run in its own process, one simulation process (`workers=1`).

| Scale factor | Run | Generated | Wall clock | Peak memory | Disk after run |
|-------------:|-----|-----------|-----------:|------------:|---------------:|
| 1 | seed, 1 year | 28.1 M rows | 86 s | 3.6 GB | 0.46 GB |
| 1 | nightly | 5-75 k rows | 1.4 s | 1.1 GB | |
| 10 | seed, 3 years | 473.9 M rows | 13 min | 6.7 GB | ~7 GB |
| 10 | nightly after 3 years | 100-510 k rows + 30-40 k updates | 2.2-3.2 s | 2.0-2.6 GB | |

Before the optimisation the same scale factor 10 runs took 45 minutes (seed, 12.2 GB) and 12.3 s
per night (10.2 GB): every nightly MERGE rewrote the large tables almost completely. A night now
rewrites 4-8 M rows instead of 38 M and opens 58 tables instead of 490.

With `workers=8` (company slices, see [how it works](how-it-works.md)) a four-month run at scale
factor 10 took 46 s instead of 89 s in one process; the largest company (Germany, 30% of the work)
bounds the gain. Every worker builds its own world (about 0.9 GB), so 8 workers need about 9 GB in
total while the main process stays below 2 GB.

## Guidance

Fabric runs are expected to be 2-3x slower than the local numbers (fewer, slower cores), plus up to
3 minutes of session start.

| Scale factor | Notebook size (`vCores`) | Memory needed (history 2-3 years) | Seed run, 2 years (estimate) | Nightly run (estimate) | CU-hours per night (assumed) | Capacity |
|-------------:|------------------------:|----------------------------------:|-----------------------------:|-----------------------:|-----------------------------:|----------|
| 1 | 2 (default) | 2-4 GB | 5-10 min | 1-3 min incl. start | < 0.1 | **F2** |
| 10 | 2 (default) | 3-7 GB (of 16 GB) | 30-60 min | 1-4 min incl. start | ~0.1 | **F2** |
| 100 | 16 (set by the managed notebook; all vCores simulate company slices) | estimated 30-60 GB (of 128 GB) | 3-6 h (over several runs with the 100-minute time budget) | 3-8 min incl. start | ~0.5-1 (seed: ~30-50 in total) | **F8** minimum, **F16** comfortable |
| 1,000 | 16 (`install(vcores=...)` for more) | measured: 34 GB (30 days), 45 GB (90 days) of 126 GB | F16: 90 days in 69 min (measured); the default 30 days about 30 min (estimate from it) | 2-5 min incl. start (estimate) | 9 CU-hours for the 90-day seed | **F8** minimum, **F16** comfortable |
| 10,000-200,000 | | | | | | not supported by the current engine, see [scale factors](scale-factors.md) |

How to read this:
- **CU-hours per night** = notebook vCores / 2 x run hours (assumption above). An F2 has 48
  CU-hours per day, so the scale factor 1 and 10 nightly runs use less than 1% of an F2. The seed
  run of scale factor 10 (about 2 vCores x 1 hour = 1 CU-hour) is small for an F2. The scale
  factor 100 seed run (~8 CU x 3-6 hours, 25-50 CU-hours) is about a day of F2 (48); an F8 (192 per
  day) absorbs it easily, an F16 leaves room for other work. Leave room for your own pipelines and
  queries on the same capacity.
- **The run profile tells you.** Every run log (and `status()`) has seconds and peak memory per
  phase; use it to size the notebook after the first nights.
- **Memory decides the notebook size**, not CPU. Pick the next size up when the run log or the
  Monitoring hub shows out-of-memory errors, or set `%%configure` in the managed notebook.
- **Time budget.** Each run stops after the current chunk once 100 minutes have passed. Long seed
  runs continue on the next scheduled (or manually started) run without gaps.
- **Storage** (OneLake, billed separately): about 1 GB per year at scale factor 1 and about 2.5 GB
  per year at 10 after compaction. That is roughly 25 GB a year at 100 and 250 GB a year at 1,000.

## To be confirmed on Fabric

1. Python notebook CU consumption and smoothing class (Capacity Metrics app after a few nightly runs).
2. Whether F2 accepts 4- and 16-vCore Python sessions.
3. Seed and nightly durations at scale factor 10 and 100; scale factors 1 and 1,000 are measured
   above.
4. Peak memory at scale factor 10 on Fabric: locally it fits the default 2-vCore size (16 GB).
