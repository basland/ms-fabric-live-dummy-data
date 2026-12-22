# How it works

## One entry point

`run()` is the seed run, the nightly run and the on-demand run at the same time: it generates
every business day after the last committed day up to `until` (default: yesterday in
Europe/Amsterdam). The managed notebook in Fabric calls it every night.

## Determinism

- **Keyed random streams.** Every process (POS traffic, order intake, price changes, ...) draws from
  its own Philox stream seeded with `(seed, WORLD_VERSION, day, ..., name of the process)`. Adding a
  process never shifts the numbers another process sees.
- **Keyed attributes.** Entity attributes (names, addresses, product prices, ...) are hashes of
  `(seed, attribute, key)`; a customer always gets the same name, whatever happens around it.
- **Simulated time only.** No wall-clock time enters the data; `created_on` and `modified_on` are
  simulated moments in UTC.
- **Own samplers.** Poisson, normal, weighted choice, ... are implemented on the raw 64-bit output of
  the bit generator, so results do not change between numpy versions.

- **Independent companies.** Store sales draw from one stream per store, everything else that is
  company-specific from one stream per company, ids come from per-company id blocks and no value
  depends on another company's rows. Changing one company's activity never changes another
  company's data (tested), which is what allows companies to be simulated in parallel.

Same seed and parameters give byte-identical table contents, independent of how the work is split
into runs. Tests compare a single seed run with many partial runs (one day at a time, tiny row
budgets, time budgets) by table fingerprints. The guarantee is per platform: the samplers use
`log`/`exp`, whose last bit may differ between CPU and maths libraries; the CI job `determinism`
compares fingerprints across Linux x86, Linux ARM and macOS ARM, and against the library versions
of the Fabric Python 3.12 notebook kernel (numpy 1.26, pyarrow 22, deltalake 1.5). Hash values are
converted to Python integers before any arithmetic, because numpy 1.x turns `uint64` scalar
arithmetic with Python integers into floating point (numpy 2 does not).

## The fixed world

The world is rebuilt from the seed on every run and never stored: the holding and eight country
companies, ~60 stores plus one DC per country (with openings and closures over time), ~35,000
active products in 15 departments with fictional brands and 100 suppliers, launches and phase-outs,
price levels, VAT history and calendars.

## State, chunks and commit points

Everything that carries over from one day to the next (customers and their versions, stock per
warehouse and product, open orders, open invoices, pending late rows, ...) lives in the generator
state.

- A **chunk** is the commit unit and always ends on a day boundary: a month at SF ≤ 30, an ISO
  week at SF ≤ 3,000, a day above (a run checks its time budget between chunks). Longer chunks
  mean fewer MERGEs: patches are merged at the end of a chunk, or earlier beyond 40 M patch rows
  (four times the row budget when a run is given its own row budget). A MERGE costs about the same
  whatever the number of patches, because it rewrites every file it touches.
- New rows are buffered and appended to Delta whenever a row budget is reached. Overwriting updates
  (patches) are collected and applied at the end of the chunk with one `MERGE` per table.
- The 26 transactional tables are **partitioned by month** (`partition_month`, the business month in
  which the row was created; see [decision 0002](decisions/0002-month-partitions.md)). A MERGE names
  the months it touches, so only those partitions are rewritten. Every MERGE must update exactly one
  row per patch; otherwise the run stops before its commit point.
- After the chunk, the state is saved as a **snapshot** (Arrow IPC files plus a manifest with
  SHA-256 checksums) and a **write-once progress record** is written with the last day and the Delta
  version of every table. That progress record is the commit point.
- Every Delta commit carries `{generator, run_id, chunk_seq, through_date}` metadata.

## Parallel company slices

With `workers` > 1 at the first run (CLI `--workers`, `run_local(workers=...)`; in Fabric every vCore
from scale factor 10 on), each of the eight companies is simulated as a slice with its own state,
spread over worker processes (largest companies first). A slice opens only its own company's stores
and DCs; its rows are identical to a single-process run because companies never influence each
other. The choice is fixed per installation (`company_slices` in `config.json`, because the
snapshot layout differs); the worker count can change from run to run.

New rows stay in the workers. When the row budget is reached and at the end of every chunk, each
worker applies dirty data to its rows and writes them as Parquet files (with Delta file statistics)
straight into the table folders; the runner commits those files with one Delta commit per table,
in order, before any MERGE of that chunk. Only patches (updates of earlier rows) travel to the
runner. A file that is written but never committed (a crash in between) is invisible to readers
and removed by the weekly vacuum.

Measured locally at scale factor 10 (four months): 46 s with 8 workers against 89 s in one
process, with identical data; the simulation itself is 2.6 times faster. Germany is 30% of the
work, which bounds the gain. The main process then peaks at 1.8 GB; every worker builds its own
world, so all processes together use about 9 GB.

Within a company the store day (receipts, lines, prices) runs in **blocks of stores**, in up to four
threads per worker; spare cores go to the workers with the most work. Drawing and pricing a block is
independent of the other stores. Ids, stock movements, invoices and planned returns are booked in
store order afterwards, so neither the blocks nor the number of threads change the data (tested).
Everything else a company does (purchasing, replenishment, finance, CRM) stays in one thread.

Measured locally for Germany at scale factor 400, a normal weekday: 4.0 s before store blocks, 2.5 s
with blocks and one thread, 1.95 s with four threads; eight threads give nothing more.

Text columns (names, addresses, e-mails, business numbers) are built as whole Arrow columns
(`core/text.py`), and the customers, CRM accounts and loyalty members of day one are rendered in
blocks on the same threads. Day one of Germany at scale factor 100 went from 10 s to 2.2 s. A whole
seed run of two weeks at scale factor 100 with 8 workers went from 56 s to 43 s (simulation from 30 s
to 17 s); merges and maintenance are now the larger part. Scale factor 1 runs as fast as before.

Writes overlap with the simulation in every mode: a writer thread appends, merges and commits chunk
N while chunk N+1 is simulated.

## Crash recovery

On start, the runner compares each table's current Delta version with the version in the last
progress record. Tables to which the generator wrote data after that record (a crash after some
writes) are restored to the recorded version, then the chunk is simply generated again. The
generator's own `OPTIMIZE` and `VACUUM` commits are never undone. Commits from other writers that
change data are refused with a clear message; `OPTIMIZE` and `VACUUM` are fine, and so is a
`RESTORE` to the recorded version, which is how you undo a foreign change yourself.

Progress records and the lock file are written to a temporary file first and then linked to their
final name, so a crash never leaves half a file. A lease lock (`Files/_generator/lock.json`)
prevents two runs from writing at the same time: a background thread refreshes its heartbeat every
minute, a lock without a heartbeat for 15 minutes is stale, and a run that lost its lock stops
before its next commit point.

## The Files mount in Fabric

Generator state lives on the default-lakehouse mount `/lakehouse/default/Files` (measured on
Fabric, November 2026): exclusive create (`open(..., "x")`, `O_EXCL`) and `mkdir` refuse an existing
path, so the lease lock is safe; `rename` replaces an existing file; hard links are not permitted,
so write-once records fall back to an exclusive create. Within one session the mount can return an
older copy of a file that was just written through `abfss://` (notebookutils); the generator never
mixes the two for the same file in one session (install writes `config.json` through abfss, the
runs read it through the mount in a new session).

## Vacuum and retention

While the installation is seeding (from the first run until a run has reached its target date
once), superseded files are deleted right away, without retention, to keep the disk from filling.
After that, `VACUUM` runs once a week with a retention of 7 days, so time travel and readers on an
older version keep working; the date of the last vacuum is kept in the progress record. Because
of the vacuums without retention while seeding, time travel and the change data feed only reach
back to the end of the seed run. The run's
final vacuum also deletes files that were never committed (left by a crashed run), which is safe
because every write of the run is committed by then; the vacuums during a run never do. Vacuum
errors are reported as warnings in the run result.

## Generator state files

```
Files/_generator/
  config.json              locked parameters, versions, item ids
  lock.json                lease lock
  progress/00000012.json   commit points (the last 10 are kept)
  snapshots/00000012/      state snapshots (the last 2 are kept)
  runs/<run id>.json       run logs (the last 30 are kept)
  package/<version>-<hash>/  the package used by the scheduled notebook
```

## Source realism

- **Late rows** go through an outbox in the state and appear on the day they reach the source
  system: store POS batches synced late (2% of store-days, 1-3 days), CRM activities logged days
  after they happened, loyalty points synced the next night, ERP customer numbers reaching the CRM
  weeks later.
- **Overwriting updates**: addresses, statuses, open amounts, quantities received, ... are updated in
  place with a new `modified_on`; history is not kept (that is your job downstream).
- **Soft deletes**: rows are never deleted; `is_deleted` is set.
- **Dirty data and duplicates** are applied when rows are published, deterministically per row, so a
  clean run and a dirty run with the same seed have identical ids and identical non-dirty values.

## World version

`WORLD_VERSION` is part of every random stream. Any change that alters generated data for the same
seed bumps it; installations refuse to continue with a different world version until the user
resets. In addition, a digest of the built world (catalog and store network) is stored in
`config.json` at the first run and checked on every run, so an edited catalog or a platform that
builds a different world can never silently continue an existing installation.
