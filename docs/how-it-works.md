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

Same seed and parameters give byte-identical table contents, independent of how the work is split
into runs. Tests compare a single seed run with many partial runs (one day at a time, tiny row
budgets, time budgets) by table fingerprints.

## The fixed world

The world is rebuilt from the seed on every run and never stored: the holding and eight country
companies, ~60 stores plus one DC per country (with openings and closures over time), ~35,000
active products in 15 departments with fictional brands and 100 suppliers, launches and phase-outs,
price levels, VAT history and calendars.

## State, chunks and commit points

Everything that carries over from one day to the next (customers and their versions, stock per
warehouse and product, open orders, open invoices, pending late rows, ...) lives in the generator
state.

- A **chunk** is the commit unit and always ends on a day boundary: a month at SF ≤ 3, an ISO week at
  SF ≤ 30, a day above.
- Rows and patches are buffered and flushed to Delta when a row budget is reached and at the end of
  the chunk: new rows are appended; overwriting updates (patches) are applied with one `MERGE` per
  table using a primary-key range predicate.
- After the chunk, the state is saved as a **snapshot** (Arrow IPC files plus a manifest with
  SHA-256 checksums) and a **write-once progress record** is written with the last day and the Delta
  version of every table. That progress record is the commit point.
- Every Delta commit carries `{generator, run_id, chunk_seq, through_date}` metadata.

## Crash recovery

On start, the runner compares each table's current Delta version with the version in the last
progress record. Tables that are ahead (a crash after some writes) are restored to the recorded
version, then the chunk is simply generated again. Commits from other writers that change data are
refused with a clear message; `OPTIMIZE` and `VACUUM` are fine.

A lease lock (`Files/_generator/lock.json`, heartbeat per chunk, stale after 3 hours) prevents two
runs from writing at the same time.

## Generator state files

```
Files/_generator/
  config.json              locked parameters, versions, item ids
  lock.json                lease lock
  progress/00000012.json   commit points (the last 10 are kept)
  snapshots/00000012/      state snapshots (the last 3 are kept)
  runs/<run id>.json       run logs (the last 30 are kept)
  package/<version>/       the package used by the scheduled notebook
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
seed bumps it; installations refuse to continue with a different world version unless the user
resets or explicitly allows it.
