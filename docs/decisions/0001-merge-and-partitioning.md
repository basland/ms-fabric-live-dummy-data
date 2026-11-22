# 0001 — MERGE strategy and partitioning

Status: accepted (local benchmarks); to be confirmed on Fabric F2 (M2.6 / M9.1).

## Context

Patched tables (overwriting updates such as customer moves, purchase order line receipts, invoice
payment status) are updated with one `MERGE` per table per flush. On growing tables a MERGE could
become expensive, and the usual answer is to partition (for example by company) so a MERGE only
rewrites files of the affected partitions. Partitioning has costs too: many small files at low
scale factors, more complex maintenance, and partition columns leak into downstream modelling.

## Measurements (local, Apple silicon, deltalake 1.6.6)

| Run | History | Rows written | Seed run | Nightly run | MERGE time per nightly run |
|-----|---------|-------------:|---------:|------------:|---------------------------:|
| SF1 | 365 days | 22.2 M | 155 s | 2.1 s | 0.4–0.6 s (all tables) |
| SF10 | 90 days | 30.7 M | 76 s | 2.9 s | 0.8 s (all tables) |

During the SF1 seed run the most expensive MERGE target was `erp.replenishment_rule` (2.8 s in
total over the whole year), followed by `erp.purchase_order_line` (1.1 s) and `erp.list_price`
(0.8 s). Every MERGE uses a primary-key range predicate (`t.pk >= min AND t.pk <= max`), and keys
are allocated in creation order per company, so patches of recent documents touch few files.

Re-measured after all processes (orders, billing, finance, CRM, dirty data) and tuning:

| Run | History | Rows written | Seed run | Nightly run | MERGE time per nightly run |
|-----|---------|-------------:|---------:|------------:|---------------------------:|
| SF1 | 365 days | 28.6 M | 143 s | 2.4 s | ~1.4 s (all tables) |
| SF10 | 90 days | 40.6 M | 117 s | 4.0 s | 2.8 s (all tables) |

## Decision

Use primary-key range predicates only; **no partitioning** for v0.1. Revisit when a measured
nightly MERGE time exceeds 30 s (expected only at SF ≥ 100 with multi-year history); the first
candidate would then be partitioning the largest patched tables by `company_id`.
