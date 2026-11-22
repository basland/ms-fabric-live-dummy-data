# Fabric capacity per scale factor

Which Fabric capacity and notebook size you need for each scale factor. The guidance combines what
Microsoft documents, what we measured locally, and assumptions that still have to be confirmed on a
real capacity (backlog items M2.6, M9.1 and M9.5). Treat the numbers as starting points, not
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
hours, and the default 8 GB of memory per vCore (16 GB / 2 vCores). This must be verified on F2
(M1b spikes).

## What we measured (locally, Apple silicon, 10 cores, 32 GB)

| Scale factor | Run | Generated | Wall clock | Peak memory | Disk after run |
|-------------:|-----|-----------|-----------:|------------:|---------------:|
| 1 | seed, 1 year | 28.6 M rows | 143 s | 3.2 GB | ~1 GB |
| 1 | nightly | ~60 k rows | 2.4 s | < 3 GB | |
| 10 | seed, 90 days | 40.6 M rows | 117 s | 4.5 GB | |
| 10 | seed, 3 years | 474.7 M rows | 45 min | **12.2 GB** | 7.1 GB |
| 10 | nightly after 3 years | 519 k rows + 39.5 k updates | 12.3 s | **10.2 GB** | +1.4 GB per day until the weekly vacuum |

The generator uses about 3 cores on average: the simulation is single-threaded, and table writes use
up to 4 threads. Memory grows with the length of the history (customer base and open documents),
which M9.5 addresses.

## Guidance

Fabric runs are expected to be 2-3x slower than the local numbers (fewer, slower cores), plus up to
3 minutes of session start.

| Scale factor | Notebook size (`vCores`) | Memory needed (history 2-3 years) | Seed run, 2 years (estimate) | Nightly run (estimate) | CU-hours per night (assumed) | Capacity |
|-------------:|------------------------:|----------------------------------:|-----------------------------:|-----------------------:|-----------------------------:|----------|
| 1 | 2 (default) | 3-4 GB | 10-15 min | 1-4 min incl. start | < 0.1 | **F2** |
| 10 | 4 | 10-13 GB (of 32 GB) | 1.5-3 h | 2-5 min incl. start | ~0.2 | **F2** if a 4-vCore session is allowed there, otherwise **F4** |
| 100 | 16 (set by the managed notebook) | estimated 60-100 GB (of 128 GB) | 10-15 h (spread over several runs with the 100-minute time budget) | 5-10 min incl. start | ~1-1.5 (seed: ~100 in total) | **F8** minimum, **F16** comfortable |
| 1,000 | 64 | does not fit a single node | | | | needs parallel slices (v0.2, M11) |
| 10,000-200,000 | | | | | | v0.2 parallel slices; capacity scales with the number of slices (F64 and up) |

How to read this:
- **CU-hours per night** = notebook vCores / 2 x run hours (assumption above). An F2 has 48
  CU-hours per day, so the scale factor 1 and 10 nightly runs use less than 1% of an F2. The seed
  run of scale factor 10 (about 4 vCores x 2-3 hours = 4-6 CU-hours) fits within one day of an F2
  thanks to 24-hour smoothing. The scale factor 100 seed run (~8 CU x 12 hours, about 100 CU-hours)
  exceeds a day of F2 (48) or F4 (96); an F8 (192 per day) can absorb it, an F16 leaves room for
  other work. Leave room for your own pipelines and queries on the same capacity.
- **Memory decides the notebook size**, not CPU. Pick the next size up when the run log or the
  Monitoring hub shows out-of-memory errors, or set `%%configure` in the managed notebook.
- **Time budget.** Each run stops after the current chunk once 100 minutes have passed. Long seed
  runs continue on the next scheduled (or manually started) run without gaps.
- **Storage** (OneLake, billed separately): about 1 GB per year at scale factor 1 and about 2.5 GB
  per year at 10 after compaction. That is roughly 25 GB a year at 100 and 250 GB a year at 1,000.

## To be confirmed on Fabric

1. Python notebook CU consumption and smoothing class (Capacity Metrics app after a few nightly runs).
2. Whether F2 accepts 4- and 16-vCore Python sessions.
3. Real seed and nightly durations per scale factor on F2, F4 and F16 (M9.1).
4. Peak memory after M9.5, which should move scale factor 10 back to the default 2-vCore size.
