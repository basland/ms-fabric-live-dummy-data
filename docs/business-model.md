# Business model

**Brick & Batch** is a fictional European DIY and building-materials retailer-wholesaler: big-box
stores for private and trade customers, a webshop that doubles as the B2B portal, and a field sales
team for construction projects.

## Companies

| Company | Country | Currency | Role |
|---------|---------|----------|------|
| Brick & Batch Holding B.V. | NL | EUR | Negotiates group supplier agreements; owns the central EUR price list |
| Brick & Batch Nederland B.V. | NL | EUR | Country company |
| Brick & Batch Belgium NV | BE | EUR | Country company |
| Brick & Batch Deutschland GmbH | DE | EUR | Country company |
| Brick & Batch Österreich GmbH | AT | EUR | Country company |
| Brick & Batch Schweiz AG | CH | CHF | Country company |
| Brick & Batch Česko s.r.o. | CZ | CZK | Country company |
| Brick & Batch Polska sp. z o.o. | PL | PLN | Country company |
| Brick & Batch Sverige AB | SE | SEK | Country company |

Every country company runs one distribution centre (DC, code `<country>900`) and its stores (about
60 in total; 1-2 open every year, about one closes every three years). The financial year is the
calendar year; merchandising also uses a 4-4-5 retail calendar on ISO weeks.

## Products and prices

About 35,000 active SKUs in 15 departments (Building Materials, Timber & Panels, Insulation &
Drywall, Roofing & Drainage, Doors/Windows/Stairs, Flooring & Tiles, Paint & Decorating, Tools &
Workwear, Fixings & Hardware, Electrical & Lighting, Plumbing & Bathroom, Heating & Ventilation,
Kitchen & Storage, Garden & Outdoor, Seasonal), ~150 fictional brands plus the own label
*Brick & Batch* (cheaper for the customer, higher margin), and 100 suppliers invoicing in EUR or USD.
About 8% of the range is launched and 8% phased out every year.

- **List prices** (incl. VAT): one central EUR list; CHF, CZK, PLN and SEK lists follow the quarterly
  pricing rate and are rounded to the nearest local price point (.99 or whole numbers ending in 9,
  with finer steps for low prices such as .49 or .19). Prices rise
  1-6% per department every January; ~10% of products get an ad-hoc change during the year. New
  prices are entered ahead of time with a future `valid_from`.
- **Purchase prices** are group agreements of the holding in the supplier currency; suppliers change
  them once or twice a year.
- **Standard cost** per company and product is set every January 1 (December purchase price x
  planning rate x freight uplift) and values all stock movements.
- **Promotions**: 2-4 flyer promotions per month and country, 10-30% off.

## Processes

| Process | What happens |
|---------|--------------|
| Store sales | Receipts with lines and payments; ~40% anonymous; seasons, weekdays, opening hours and holidays; lines are cut when a store runs out; business customers pay 40% on account; ~3% of receipts come back as returns. |
| Webshop / B2B | ~360 orders a day at SF1; private customers pay online, business customers on invoice; guest checkouts pick up in a store; DC picks the next working day, backorders, cancellations, deliveries and pickups; ~6% of private and ~2% of business orders are partly returned. |
| Replenishment | Stores are replenished every night from their DC (min/max), a closing store until its clearance sale starts; DCs order from suppliers on the supplier's order days (at least the minimum order quantity); partial deliveries and backorders. |
| Stock | One stock ledger; cycle counts twice a week (stores) and daily (DCs), full DC count at year end; shrinkage and write-offs. |
| Payables | Supplier invoices 0-10 days after receipt; 5% price deviations; Thursday payment run (the next banking day after a holiday). |
| Receivables | Invoices per shipment and per on-account receipt; customers pay punctually (60%), late (30%), very late (8%) or in parts (2%); overdue invoices; credit blocks. |
| Finance | General ledger derived from all of the above; monthly operating expenses; EBIT around 3-6%. |
| CRM | Account managers, accounts and contacts, leads, opportunities with quotes, won projects that drive bursts of ERP orders to a project site, field-rep activities, the loyalty program. |

## Customers

70% private and 30% business by count, 30/70 by revenue. The ERP masters all customers; the CRM
holds business accounts (synced from the ERP or created from leads) and loyalty members, and refers
to ERP customer numbers in free text — not always, and not always correctly.

## Chart of accounts

| Account | Name | Type |
|---------|------|------|
| 1000 | Bank | Asset |
| 1100 | Accounts receivable | Asset |
| 1200 | Inventory | Asset |
| 1300 | Input VAT | Asset |
| 2000 | Accounts payable | Liability |
| 2100 | Goods received not invoiced (GR/IR) | Liability |
| 2200 | Output VAT | Liability |
| 3000 | Opening equity | Equity |
| 8000 | Revenue stores | Revenue |
| 8100 | Revenue webshop | Revenue |
| 7000 | Cost of goods sold | Expense |
| 7100 | Purchase price variance | Expense |
| 7200 | Inventory shrinkage and write-offs | Expense |
| 4000 | Salaries | Expense |
| 4100 | Rent | Expense |
| 4200 | Energy | Expense |
| 8900 | Realized exchange rate differences | Expense |

## Posting rules

| Template | Debit | Credit |
|----------|-------|--------|
| T1 store day | Bank, Receivables (on account), COGS | Revenue stores, Output VAT, Inventory |
| T2 webshop invoice / credit note | Receivables, COGS | Revenue webshop, Output VAT, Inventory |
| T3 customer payment | Bank | Receivables |
| T4 goods receipt | Inventory (standard cost) | GR/IR |
| T5 supplier invoice | GR/IR, Purchase price variance, Input VAT | Payables |
| T6 supplier payment | Payables, FX differences | Bank |
| T7 count difference / write-off | Shrinkage | Inventory |
| T8 operating expenses | Salaries, Rent, Energy | Bank |
| T9 opening balance | Inventory | Opening equity |
| T10 standard cost revaluation | Inventory | Purchase price variance |

All journals balance, the trial balance is zero per company, and receivables, payables, GR/IR and
inventory reconcile with their subledgers.
