# Scale factors

`scale_factor` multiplies the business volume: store traffic, webshop orders, customer base,
leads and opportunities, field reps (square root), and everything that follows from them. The
fixed world does not scale: ~35,000 active products, ~60 stores, 8 DCs, 100 suppliers. Neither do
about 5 M rows of reference data (assortment rules, opening stock, prices).

Any value from just above 0 up to **200,000** is accepted. The named tiers are below.

## Volumes per year

Measured at scale factor 1 (calendar year 2025, local run): **891,461 store receipts with
2,461,811 receipt lines** (2.8 lines per receipt), plus ~130,000 webshop/B2B orders with
~480,000 order lines (3.5 lines per order), ~29 M rows in total. Larger tiers are linear
extrapolations of these numbers.

| Tier | Scale factor | Store receipts / year | Receipt lines / year | Order lines / year | Rows / year, all tables | Status |
|------|-------------:|----------------------:|---------------------:|-------------------:|------------------------:|--------|
| Workshop | 1 | 0.9 M | 2.5 M | 0.5 M | ~29 M | measured: one year in 86 s locally |
| Team | 10 | 9 M | 25 M | 5 M | ~160 M | measured: three years in 13 min |
| Load test | 100 | 89 M | 246 M | 48 M | ~1.6 B | extrapolated |
| Large | 1,000 | 0.9 B | 2.5 B | 0.5 B | ~16 B | extrapolated |
| XL | 10,000 | 8.9 B | 25 B | 4.8 B | ~160 B | extrapolated |
| XXL (lower maximum band) | 40,000 | 36 B | **~100 B** | 19 B | ~0.6 T | extrapolated |
| XXL | 100,000 | 89 B | **~250 B** | 48 B | ~1.6 T | extrapolated |
| **Maximum** | **200,000** | 178 B | **~490 B** | 97 B | ~3.2 T | extrapolated |

The maximum is set so that one year of history lands between **100 and 500 billion receipt
lines** (scale factor 40,000 to 200,000).

Per day, the maximum is about 490,000 receipts and 1.35 billion receipt lines.

## What runs today and what does not

The generator simulates each business day in memory on a single node (a pure-Python Fabric
notebook). That works well up to scale factor 100 and probably 1,000 on a large node. **Above
1,000 the current engine is not suitable:**

- **One day must fit in memory.** At scale factor 10,000 a single day already has ~68 M receipt
  lines, and at 200,000 ~1.35 B. Every column of every in-flight table is held in memory as numpy
  arrays.
- **The customer base is capped.** It is ~27,000 customers at scale factor 1 and would grow
  linearly, but each company's base is capped at a fifth of its country's population (Germany
  16.9 M, all eight companies 38 M), and growth slows from half the cap on. The cap is reached
  around scale factor 2,000 in Germany; above it, more traffic means more visits per customer.
- **Writing is too slow.** Throughput is ~200,000 rows per second locally, so ~3 trillion rows a
  year would take months of runtime on one node.
- **MERGE needs partitioning.** At these volumes the patched tables need partitioning, which is
  now ruled out for v0.1 (see [decision 0001](decisions/0001-merge-and-partitioning.md)).

The parameter accepts these values so that the tiers have a fixed meaning. Runs above 1,000 print
a warning. Reaching the XXL tiers needs a future version of the engine with:

1. **Partitioned generation** per company and store: one task per partition and day, executed in
   parallel, for example with Spark or many notebook sessions. The random streams and id counters
   are not yet keyed per company and store; that is a one-off data change planned before the first
   release.
2. **A capped customer base** that grows sublinearly above scale factor 1,000, while visit
   frequency grows instead.
3. **Partitioned tables** (`company_id`, business month) for the large fact tables, with appends
   only from the partition tasks.
4. **A shorter default history** (for example 30 days) for the seed run.

## Choosing a scale factor

See [Fabric capacity](fabric-capacity.md) for the notebook size and capacity per tier.


| Goal | Scale factor |
|------|-------------:|
| Workshops, demos, data modelling | 1 |
| Team environments, incremental-load and data-quality pipelines | 10 |
| Performance and capacity tests on Fabric F8-F16 | 100 |
| Large-scale load tests (needs a large node) | 1,000 |
| Lakehouse stress tests at 100-500 B receipt lines per year | 40,000-200,000 (future engine) |
