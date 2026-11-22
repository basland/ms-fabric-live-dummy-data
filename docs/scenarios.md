# Data-engineering scenarios

Each section names a problem you will meet in real source systems, where it shows up in Brick &
Batch, and what to watch out for. The data never tells you which rows are "wrong": there is no
answer key.

## Incremental loads (and why `max(id)` fails)

Every table has `created_on`, `modified_on` (UTC) and `is_deleted`. Load with a watermark on
`modified_on`, not on the primary key:

- ids are allocated per company (`company_index * 10^11 + sequence`), so `max(id)` jumps between
  companies;
- late rows (below) get ids of the day they happened but arrive later;
- updates keep their id.

Tables: all. Start with `erp.customer`, `erp.sales_order`, `erp.sales_invoice`.

## Late-arriving facts

- `erp.pos_transaction` (+ lines and payments): about 2% of store-days reach the ERP 1-3 days late;
  `business_date` is the sale day, `created_on` the sync moment.
- `crm.activity`: 40% are logged 1-14 days after `activity_date`.
- `crm.loyalty_transaction`: points are synced the night after the purchase.

## Late-arriving dimension members

- CRM prospects that win a project become ERP customers; `crm.account.erp_customer_number` is
  filled in 3-30 days after the ERP customer exists (and for 10% never).
- CRM accounts are synced 1-3 days after the ERP business customer is registered.
- Receipt claims: an anonymous receipt gets a `customer_id` up to 14 days later; the customer is
  created in `erp.customer` the same day.

## Slowly changing dimensions from overwriting sources

`erp.customer` overwrites addresses, contact details, segment, credit limit, payment terms and block
status in place. Build SCD type 2 from the change stream (`modified_on`). The same applies to
`erp.warehouse.closed_on`, `erp.product.status` and `erp.supplier`.

## Validity-dated prices

`erp.list_price`, `erp.purchase_price` and `erp.vat_rate` have `valid_from` / `valid_to`
(open-ended = null). Future prices are entered ahead (December 15 for January 1, two weeks ahead
for quarterly local prices): a row can exist before it is valid, and the closing `valid_to` is an
overwriting update of the old row. Join facts on the price valid on the business date. VAT history
includes the German 2020 temporary cut and the Swiss 2024 change.

## Soft deletes

Rows are never physically deleted. `is_deleted = true` on discontinued replenishment rules, closed
customers and cancelled promotions. Decide per table how deleted rows behave in your model.

## Duplicates

- `erp.customer`: the same person or business registered twice (different id and customer
  number, slightly different spelling, created a few hours later).
- `erp.pos_transaction`: a store-day batch re-sent: same `receipt_number`, new ids, later
  `created_on` (lines and payments included). Deduplicate on the business key.
- `crm.account`, `crm.contact`, `crm.lead`: duplicate records with new GUIDs.

## Data quality catalogue (types, never instances)

Typos, upper/lower case, leading/trailing/double spaces, nulls and empty strings, placeholders
(`N/A`, `test@test.com`, `0000000000`, CRM only), postal code formats (`1234AB`, `1234 ab`,
`NL-1234 AB`), phone formats (`+31...`, `0031...`, `06...`), VAT number formats, free-text noise in
notes and references, country written as name or code in many languages (CRM). Intensity: CRM high,
ERP master data medium, ERP transactions only in free-text columns. Controlled by
`dirty_data_rate`.

## ERP ↔ CRM matching

`crm.account.erp_customer_number` and `crm.contact.erp_customer_number` are free text: digits only,
lower case, with a dash, with spaces, missing, or a number that does not exist. Match on the number
first, then on name/postal code/phone.

## Multi-currency and FX gaps

Companies book in EUR, CHF, CZK, PLN or SEK; suppliers invoice in EUR or USD.
`erp.exchange_rate` has DAILY rates only on TARGET days (no weekends or TARGET holidays): carry the
last rate forward. PRICING rates are quarterly. `erp.journal_entry_line` holds company currency plus
transaction currency and rate.

## UTC vs local time and DST

All timestamps are UTC; business dates are local (CET/CEST). A store sale at 00:30 local in summer is
22:30 UTC on the previous day. Watch the DST change nights.

## Fiscal months vs 4-4-5 weeks

The fiscal year is the calendar year (`erp.journal_entry.fiscal_period` = month). Merchandising uses
a 4-4-5 calendar on ISO weeks (periods of 4, 4 and 5 weeks; week 53 in period 12; 2026 has 53 weeks).
Comparing "January" across both calendars gives different numbers.

## Reconciliations

- Trial balance per company = 0 (`erp.journal_entry_line`).
- GL account 1100 = open amounts of `erp.sales_invoice`.
- GL 2000 = open supplier invoices at their invoice-date rate.
- GL 1200 = stock on hand x standard cost (+ goods in transit between DC and store).
- `erp.stock_movement` summed per warehouse and product = stock on hand.

## Header/line patterns

Orders, shipments, invoices, receipts, transfers, purchase orders and goods receipts all come as
header + lines. Header totals equal the sum of the lines (receipts, invoices); statuses on headers are
derived from their lines (orders, purchase orders).

## Backorders, partial deliveries and returns

`erp.sales_order_line.quantity_shipped` / `quantity_cancelled`, `erp.purchase_order_line.
quantity_received` / `quantity_cancelled` change in place. Returns are separate documents that
reference the original (`original_sales_order_line_id`, `original_pos_transaction_id`,
`original_invoice_id`).

## Load testing

Scale factors 1 / 10 / 100 / 1000 scale transactions; the master data (35k products, 60 stores) stays
the same, so joins stay realistic.

## Sanity SQL (SQL analytics endpoint)

```sql
-- trial balance per company is zero
SELECT je.company_id, SUM(l.debit_amount - l.credit_amount) AS balance
FROM erp.journal_entry_line AS l
JOIN erp.journal_entry AS je ON je.journal_entry_id = l.journal_entry_id
GROUP BY je.company_id;

-- business customers bring roughly 70% of revenue (store + webshop)
SELECT c.customer_type, SUM(i.net_amount) AS revenue
FROM erp.sales_invoice AS i
JOIN erp.customer AS c ON c.customer_id = i.customer_id
GROUP BY c.customer_type;

-- no store sales on German Sundays
SELECT COUNT(*) AS german_sunday_receipts
FROM erp.pos_transaction AS t
JOIN erp.warehouse AS w ON w.warehouse_id = t.store_id
WHERE w.country_code = 'DE' AND DATEPART(weekday, t.business_date) = 1;  -- 1 = Sunday with the default DATEFIRST 7
```
