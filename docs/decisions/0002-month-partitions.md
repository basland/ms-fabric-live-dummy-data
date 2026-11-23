# 0002 — Month partitions for transactional tables

Status: accepted. Replaces [0001](0001-merge-and-partitioning.md).

## Context

Decision 0001 kept all tables unpartitioned, based on measurements at 90 days of history, and said
to revisit when a nightly MERGE exceeds 30 s. At scale factor 10 after three years of history the
nightly MERGEs take 21 to 31 s in total, rewrite 38 M rows for 34,000 updates and set the peak
memory of the run at 9 to 10 GB.

A MERGE rewrites every file that holds a matched row. Updates (deliveries, payments, receipts)
reach back weeks, so within a few weeks every file of an updated table is hit every night, whatever
the primary-key range in the MERGE condition. Partitioning by company would not help: every night
updates all companies.

Updates follow creation closely: 94% of the last updates of a sales order line fall in the month it
was created, 90% for shipments, 80% for sales orders, 65% for purchase order lines.

## Decision

The 26 transactional tables (documents, their lines, payments, the stock and general ledgers, CRM
activities and loyalty transactions) get a technical column `partition_month` (yyyymm, int32) and
are partitioned on it. Master and reference tables stay unpartitioned.

- `partition_month` is the business month in which the row's id was allocated. The state keeps the
  value of every id counter at the start of each month; a row's month follows from its id. Rows and
  their updates derive it the same way, so they always agree, and no simulation module knows about
  partitions. Rows published days later (late store syncs) keep the month of their allocation;
  duplicates from the dirty-data step copy the month of their original.
- Each MERGE names the months it touches (`t.partition_month IN (...)`), so only those partitions
  are read and rewritten.
- Every MERGE must update exactly one row per patch. Otherwise the run stops before its commit
  point (`PatchMismatchError`), so an update can never be lost silently.
- Updates are merged once per table per chunk; rows are still appended whenever the row budget is
  reached. The chunk is chosen by volume: a month up to scale factor 30, a week up to 300, a day
  above.
- Maintenance compacts only partitions written in the run.

## Consequences

- Proof of concept on the scale factor 10 data after three years: `sales_order_line` MERGE from
  3.47 s, 5.0 GB and 14.5 M rewritten rows to 0.18 s, 0.6 GB and 0.68 M; `sales_invoice` from
  2.39 s to 0.26 s; `pos_transaction` from 1.42 s and 8.0 GB to 0.19 s and 0.45 GB.
- Twelve partitions per table per year: far below the Direct Lake limit of 1,000 files per table on
  F2 to F32 after compaction.
- Consumers see one extra column. Filtering on it prunes partitions in Spark, the SQL endpoint and
  Direct Lake.
- A second partition level (company) is only considered above scale factor 1,000 (M11.4).
