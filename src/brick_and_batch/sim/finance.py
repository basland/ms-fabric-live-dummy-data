"""General ledger: chart of accounts, cost centers and the nightly posting batch.

Journal entries are derived from the operational rows of the day (all in company currency,
with transaction-currency amounts for supplier documents):

* T1  store day per store: bank / receivables (on account) vs store revenue and output VAT;
      cost of sales vs inventory at standard cost (store sales and store returns).
* T2  webshop invoices and credit notes: receivables vs webshop revenue and output VAT;
      cost of sales vs inventory for DC shipments and returns.
* T3  customer payments and refunds: bank vs receivables.
* T4  goods receipts: inventory vs GR/IR clearing at standard cost.
* T5  supplier invoices: GR/IR at standard + purchase price variance + input VAT vs payables.
* T6  supplier payments: payables vs bank, with realized FX differences.
* T7  stock count differences and write-offs: shrinkage vs inventory.
* T8  monthly operating expenses per cost center (salaries, rent, energy), scaled to revenue so
      EBIT stays around 3-6% at any scale factor.
* T9  opening balance: inventory vs opening equity.
* T10 yearly standard-cost revaluation of the stock on hand (January 1).
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Any

import numpy as np

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, document_number, make_id
from brick_and_batch.core.money import div_round_half_up, line_amount
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import Masked
from brick_and_batch.sim.fx import spot_rate
from brick_and_batch.sim.master import company_id, office_time
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES

ACCOUNTS = [
    ("1000", "Bank", "ASSET", "DEBIT"),
    ("1100", "Accounts receivable", "ASSET", "DEBIT"),
    ("1200", "Inventory", "ASSET", "DEBIT"),
    ("1300", "Input VAT", "ASSET", "DEBIT"),
    ("2000", "Accounts payable", "LIABILITY", "CREDIT"),
    ("2100", "Goods received not invoiced (GR/IR)", "LIABILITY", "CREDIT"),
    ("2200", "Output VAT", "LIABILITY", "CREDIT"),
    ("3000", "Opening equity", "EQUITY", "CREDIT"),
    ("8000", "Revenue stores", "REVENUE", "CREDIT"),
    ("8100", "Revenue webshop", "REVENUE", "CREDIT"),
    ("7000", "Cost of goods sold", "EXPENSE", "DEBIT"),
    ("7100", "Purchase price variance", "EXPENSE", "DEBIT"),
    ("7200", "Inventory shrinkage and write-offs", "EXPENSE", "DEBIT"),
    ("4000", "Salaries", "EXPENSE", "DEBIT"),
    ("4100", "Rent", "EXPENSE", "DEBIT"),
    ("4200", "Energy", "EXPENSE", "DEBIT"),
    ("8900", "Realized exchange rate differences", "EXPENSE", "DEBIT"),
]
ACC = {num: int(make_id(0, i + 1)) for i, (num, *_rest) in enumerate(ACCOUNTS)}
BANK, AR, INVENTORY, INPUT_VAT, AP, GRIR, OUTPUT_VAT, EQUITY = (
    ACC[x] for x in ("1000", "1100", "1200", "1300", "2000", "2100", "2200", "3000")
)
REV_STORE, REV_WEB, COGS, PPV, SHRINK, SALARIES, RENT, ENERGY, FX = (
    ACC[x] for x in ("8000", "8100", "7000", "7100", "7200", "4000", "4100", "4200", "8900")
)
HQ_SEQ = 80_000_000
CONTRIBUTION = 0.075  # store/DC contribution after operating expenses (share of net revenue)
OPEX_SPLIT = {"salaries": 0.56, "rent": 0.31, "energy": 0.13}
OPEX_HQ = 0.02  # of company net revenue
ENERGY_SEASON = [1.35, 1.3, 1.1, 0.95, 0.85, 0.8, 0.8, 0.8, 0.9, 1.05, 1.2, 1.3]
GRIR_GROUP = "gl_grir"
AP_GROUP = "gl_ap"


def cost_center_of_slot(world, slots: np.ndarray) -> np.ndarray:
    net = world.network
    number = net.warehouse_id[slots] % 1000
    return make_id(net.company[slots], HQ_SEQ + number)


def hq_cost_center(company) -> np.ndarray:
    return make_id(np.asarray(company), HQ_SEQ)


def _cc_of_warehouse_id(world, wh_ids: np.ndarray) -> np.ndarray:
    wh_ids = np.asarray(wh_ids, dtype=np.int64)
    return make_id(wh_ids // 10**11, HQ_SEQ + wh_ids % 1000)


# -- reference -------------------------------------------------------------------------------------


def emit_reference(ctx: Context) -> None:
    w, d = ctx.world, ctx.ordinal
    net = w.network
    first = "gl_through" not in ctx.state.meta
    if first:
        n = len(ACCOUNTS)
        ids = np.array([ACC[a[0]] for a in ACCOUNTS])
        ts = office_time(ctx.seed, "gl_account.created", np.full(n, dt.date(2000, 1, 3).toordinal()), ids)
        ctx.out.add_rows(
            "erp.gl_account",
            {
                "gl_account_id": ids,
                "account_number": [a[0] for a in ACCOUNTS],
                "name": [a[1] for a in ACCOUNTS],
                "account_type": [a[2] for a in ACCOUNTS],
                "normal_balance": [a[3] for a in ACCOUNTS],
                "created_on": ts,
                "modified_on": ts,
            },
        )
        comps = np.arange(1, 9)
        ts = office_time(ctx.seed, "cost_center.hq", np.full(8, dt.date(2000, 1, 3).toordinal()), comps)
        ctx.out.add_rows(
            "erp.cost_center",
            {
                "cost_center_id": hq_cost_center(comps),
                "cost_center_code": [f"CC-{c}-HQ" for c in COUNTRY_CODES],
                "name": [f"Head office {c}" for c in COUNTRY_CODES],
                "company_id": company_id(comps),
                "cost_center_type": "HEAD_OFFICE",
                "valid_from": np.full(8, dt.date(2000, 1, 3).toordinal()),
                "created_on": ts,
                "modified_on": ts,
            },
        )
    last = ctx.state.meta.get("gl_cc_through", -1)
    due = np.nonzero((net.created > last) & (net.created <= d))[0]
    if due.size:
        ts = (
            office_time(ctx.seed, "cost_center.created", net.created[due], net.warehouse_id[due])
            + 60 * US_PER_SECOND
        )
        ctx.out.add_rows(
            "erp.cost_center",
            {
                "cost_center_id": cost_center_of_slot(w, due),
                "cost_center_code": [f"CC-{net.code[i]}" for i in due],
                "name": [net.name[i] for i in due],
                "company_id": company_id(net.company[due]),
                "warehouse_id": net.warehouse_id[due],
                "cost_center_type": ["DC" if net.is_dc[i] else "STORE" for i in due],
                "valid_from": net.opened[due],
                "created_on": ts,
                "modified_on": ts,
            },
        )
    closing = np.nonzero(net.closed == d)[0]
    if closing.size:
        ts = office_time(ctx.seed, "cost_center.closed", np.full(closing.size, d), net.warehouse_id[closing])
        ctx.out.add_patches(
            "erp.cost_center",
            {
                "cost_center_id": cost_center_of_slot(w, closing),
                "valid_to": np.full(closing.size, d - 1),
                "modified_on": ts,
                "is_deleted": np.zeros(closing.size, bool),
            },
        )
    ctx.state.meta["gl_cc_through"] = d


# -- helpers -----------------------------------------------------------------------------------------


def _col(ctx: Context, table: str, name: str, fill: Any = 0) -> np.ndarray:
    parts = ctx.out.rows.get(table, [])
    out = []
    for p in parts:
        n = _len(p)
        v = p.get(name, fill)
        if isinstance(v, Masked):
            v = np.where(v.mask, fill, v.values)
        if v is None:
            v = [fill] * n
        if np.ndim(v) == 0 and not isinstance(v, (list, tuple)):
            v = [v] * n
        out.append(
            np.asarray(v, dtype=object if isinstance(v, list) and v and isinstance(v[0], str) else None)
        )
    if not out:
        return np.zeros(0)
    return np.concatenate(out)


def _len(part: dict) -> int:
    for v in part.values():
        if isinstance(v, Masked):
            return len(v.values)
        if isinstance(v, (np.ndarray, list, tuple)):
            return len(v)
    return 0


class Journal:
    """Collects journal entries of the day and emits them in one go."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.entries: list[tuple] = []

    def add(
        self,
        company: int,
        jtype: str,
        desc: str,
        src_type: str | None,
        src_id: int | None,
        lines: list[tuple[int, int, int]],
        tx: tuple[str, int] | None = None,
    ) -> None:
        """lines: (account, cost center, signed amount in company currency; debit positive)."""
        lines = [(a, c, int(v)) for a, c, v in lines if int(v) != 0]
        if not lines:
            return
        assert sum(v for _, _, v in lines) == 0, (jtype, lines)
        self.entries.append((company, jtype, desc, src_type, src_id, lines, tx))

    def emit(self) -> None:
        if not self.entries:
            return
        ctx = self.ctx
        d, year, month = ctx.ordinal, ctx.day.year, ctx.day.month
        comp = np.array([e[0] for e in self.entries])
        ids = allocate_ids_by_company(ctx.state.counters, "journal_entry", comp)
        numbers = []
        for c in comp:
            numbers += document_number(
                "JE", COUNTRY_CODES[int(c) - 1], year, ctx.state.counters.take(f"je:{int(c)}:{year}", 1)
            )
        ts = (
            local_instant(np.full(comp.size, d + 1), np.full(comp.size, 1 * 3600))
            + np.arange(comp.size) * 1000
        )
        src_id = np.array([e[4] or 0 for e in self.entries], dtype=np.int64)
        ctx.out.add_rows(
            "erp.journal_entry",
            {
                "journal_entry_id": ids,
                "entry_number": numbers,
                "company_id": company_id(comp),
                "posting_date": np.full(comp.size, d),
                "fiscal_year": np.full(comp.size, year),
                "fiscal_period": np.full(comp.size, month),
                "journal_type": [e[1] for e in self.entries],
                "description": [e[2] for e in self.entries],
                "source_type": [e[3] for e in self.entries],
                "source_id": Masked(src_id, src_id == 0),
                "currency_code": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in comp],
                "created_on": ts,
                "modified_on": ts,
            },
        )
        je, no, acc, cc, amt, txc, txa, rate = [], [], [], [], [], [], [], []
        for i, (c, _t, _d, _s, _id, lines, tx) in enumerate(self.entries):
            cc_cur = COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency
            total = sum(v for _, _, v in lines if v > 0)
            for k, (a, centre, v) in enumerate(lines):
                je.append(i)
                no.append(k + 1)
                acc.append(a)
                cc.append(centre)
                amt.append(v)
                if tx is None:
                    txc.append(cc_cur)
                    txa.append(v)
                    rate.append(1_000_000)
                else:
                    cur, units = tx
                    txc.append(cur)
                    txa.append(int(div_round_half_up(np.int64(v) * units, max(total, 1))) if total else v)
                    rate.append(int(div_round_half_up(np.int64(total) * 1_000_000, max(units, 1))))
        je_a = np.array(je)
        amt_a = np.array(amt, dtype=np.int64)
        line_ids = allocate_ids_by_company(ctx.state.counters, "journal_entry_line", comp[je_a])
        ctx.out.add_rows(
            "erp.journal_entry_line",
            {
                "journal_entry_line_id": line_ids,
                "journal_entry_id": ids[je_a],
                "line_number": np.array(no),
                "gl_account_id": np.array(acc, dtype=np.int64),
                "cost_center_id": np.array(cc, dtype=np.int64),
                "debit_amount": np.maximum(amt_a, 0),
                "credit_amount": np.maximum(-amt_a, 0),
                "transaction_currency_code": txc,
                "transaction_amount": np.array(txa, dtype=np.int64),
                "exchange_rate": np.array(rate, dtype=np.int64),
                "created_on": ts[je_a],
                "modified_on": ts[je_a],
            },
        )


def _group_sum(keys: np.ndarray, values: np.ndarray) -> dict:
    out: dict = defaultdict(int)
    for k, v in zip(keys.tolist(), values.tolist()):
        out[k] += int(v)
    return out


# -- posting batch -------------------------------------------------------------------------------------


def post_day(ctx: Context) -> None:
    w = ctx.world
    j = Journal(ctx)
    meta = ctx.state.meta
    rev = meta.setdefault("gl_rev_month", {})
    cogs_m = meta.setdefault("gl_cogs_month", {})

    # ledger values per movement (company currency cents at standard cost)
    mv_wh = _col(ctx, "erp.stock_movement", "warehouse_id").astype(np.int64)
    mv_type = _col(ctx, "erp.stock_movement", "movement_type", "")
    mv_qty = _col(ctx, "erp.stock_movement", "quantity").astype(np.int64)
    mv_cost = _col(ctx, "erp.stock_movement", "unit_cost").astype(np.int64)
    mv_ref = _col(ctx, "erp.stock_movement", "reference_id").astype(np.int64)
    mv_val = line_amount(mv_cost, mv_qty) if mv_qty.size else np.zeros(0, np.int64)
    mv_cc = _cc_of_warehouse_id(w, mv_wh) if mv_wh.size else np.zeros(0, np.int64)

    # T9 opening balance
    m = mv_type == "OPENING"
    for cc, v in sorted(_group_sum(mv_cc[m], mv_val[m]).items()):
        comp = cc // 10**11
        j.add(
            comp,
            "T9",
            "Opening stock",
            None,
            None,
            [(INVENTORY, cc, v), (EQUITY, int(hq_cost_center(comp)), -v)],
        )

    # T10 revaluation at the yearly standard-cost change
    for comp, v in ctx.scratch.pop("revaluation", {}).items():
        j.add(
            comp,
            "T10",
            f"Standard cost revaluation {ctx.day.year}",
            None,
            None,
            [(INVENTORY, int(hq_cost_center(comp)), v), (PPV, int(hq_cost_center(comp)), -v)],
        )

    # T1 store day
    st_id = _col(ctx, "erp.pos_transaction", "store_id").astype(np.int64)
    st_tot = _col(ctx, "erp.pos_transaction", "total_amount").astype(np.int64)
    st_vat = _col(ctx, "erp.pos_transaction", "vat_amount").astype(np.int64)
    st_txn = _col(ctx, "erp.pos_transaction", "pos_transaction_id").astype(np.int64)
    pay_txn = _col(ctx, "erp.pos_payment", "pos_transaction_id").astype(np.int64)
    pay_m = _col(ctx, "erp.pos_payment", "payment_method", "")
    _col(ctx, "erp.pos_payment", "amount").astype(np.int64)
    on_acc = set(pay_txn[pay_m == "ON_ACCOUNT"].tolist())
    is_acc = (
        np.array([t in on_acc for t in st_txn.tolist()], dtype=bool) if st_txn.size else np.zeros(0, bool)
    )
    store_mv = np.isin(mv_type, ["SALE", "CUSTOMER_RETURN"]) & (mv_wh % 1000 != 900)
    store_cogs = _group_sum(mv_cc[store_mv], mv_val[store_mv])
    stores = set(st_id.tolist()) | {int(x) for x in np.unique(mv_wh[store_mv])}
    for s in sorted(stores):
        cc = int(_cc_of_warehouse_id(w, np.array([s]))[0])
        comp = s // 10**11
        sel = st_id == s
        tot = int(st_tot[sel].sum())
        vat = int(st_vat[sel].sum())
        acc = int(st_tot[sel & is_acc].sum())
        cogs = -store_cogs.get(cc, 0)
        j.add(
            comp,
            "T1",
            f"Store day {ctx.day:%Y-%m-%d}",
            "POS",
            None,
            [
                (BANK, cc, tot - acc),
                (AR, int(hq_cost_center(comp)), acc),
                (REV_STORE, cc, -(tot - vat)),
                (OUTPUT_VAT, int(hq_cost_center(comp)), -vat),
                (COGS, cc, cogs),
                (INVENTORY, cc, -cogs),
            ],
        )
        rev[str(cc)] = rev.get(str(cc), 0) + tot - vat
        cogs_m[str(cc)] = cogs_m.get(str(cc), 0) + cogs

    # T2 webshop invoices and credit notes (store on-account invoices are in T1)
    inv_id = _col(ctx, "erp.sales_invoice", "sales_invoice_id").astype(np.int64)
    inv_pos = _col(ctx, "erp.sales_invoice", "pos_transaction_id").astype(np.int64)
    inv_comp = _col(ctx, "erp.sales_invoice", "company_id").astype(np.int64) - 1000
    inv_net = _col(ctx, "erp.sales_invoice", "net_amount").astype(np.int64)
    inv_vat = _col(ctx, "erp.sales_invoice", "vat_amount").astype(np.int64)
    inv_type = _col(ctx, "erp.sales_invoice", "invoice_type", "")
    for i in np.nonzero(inv_pos == 0)[0]:
        comp = int(inv_comp[i])
        dc_cc = int(make_id(comp, HQ_SEQ + 900))
        j.add(
            comp,
            "T2",
            "Credit note" if inv_type[i] == "CREDIT_NOTE" else "Sales invoice",
            "SALES_INVOICE",
            int(inv_id[i]),
            [
                (AR, int(hq_cost_center(comp)), int(inv_net[i] + inv_vat[i])),
                (REV_WEB, dc_cc, -int(inv_net[i])),
                (OUTPUT_VAT, int(hq_cost_center(comp)), -int(inv_vat[i])),
            ],
        )
        rev[str(dc_cc)] = rev.get(str(dc_cc), 0) + int(inv_net[i])
    dc_mv = np.isin(mv_type, ["SHIPMENT", "CUSTOMER_RETURN"]) & (mv_wh % 1000 == 900)
    for cc, v in sorted(_group_sum(mv_cc[dc_mv], mv_val[dc_mv]).items()):
        comp = cc // 10**11
        j.add(comp, "T2", "Webshop cost of sales", "SHIPMENT", None, [(COGS, cc, -v), (INVENTORY, cc, v)])
        cogs_m[str(cc)] = cogs_m.get(str(cc), 0) - v

    # T3 customer payments and refunds
    cp_id = _col(ctx, "erp.customer_payment", "customer_payment_id").astype(np.int64)
    cp_comp = _col(ctx, "erp.customer_payment", "company_id").astype(np.int64) - 1000
    cp_amt = _col(ctx, "erp.customer_payment", "amount").astype(np.int64)
    for i in range(cp_id.size):
        comp = int(cp_comp[i])
        hq = int(hq_cost_center(comp))
        j.add(
            comp,
            "T3",
            "Customer payment" if cp_amt[i] >= 0 else "Customer refund",
            "CUSTOMER_PAYMENT",
            int(cp_id[i]),
            [(BANK, hq, int(cp_amt[i])), (AR, hq, -int(cp_amt[i]))],
        )

    # T4 goods receipts
    grir = ctx.state.group(GRIR_GROUP)
    if not grir:
        ctx.state.set_group(GRIR_GROUP, {"gr": np.zeros(0, np.int64), "value": np.zeros(0, np.int64)})
        grir = ctx.state.group(GRIR_GROUP)
    rc = mv_type == "RECEIPT"
    if rc.any():
        by_gr = _group_sum(mv_ref[rc], mv_val[rc])
        cc_of_gr = dict(zip(mv_ref[rc].tolist(), mv_cc[rc].tolist()))
        for gr, v in sorted(by_gr.items()):
            cc = cc_of_gr[gr]
            j.add(
                cc // 10**11, "T4", "Goods receipt", "GOODS_RECEIPT", gr, [(INVENTORY, cc, v), (GRIR, cc, -v)]
            )
        ctx.state.append_rows(
            GRIR_GROUP,
            {
                "gr": np.array(sorted(by_gr), dtype=np.int64),
                "value": np.array([by_gr[k] for k in sorted(by_gr)], dtype=np.int64),
            },
        )
        grir = ctx.state.group(GRIR_GROUP)

    # T5 supplier invoices
    apg = ctx.state.group(AP_GROUP)
    if not apg:
        ctx.state.set_group(AP_GROUP, {"id": np.zeros(0, np.int64), "cc_total": np.zeros(0, np.int64)})
        apg = ctx.state.group(AP_GROUP)
    si_id = _col(ctx, "erp.supplier_invoice", "supplier_invoice_id").astype(np.int64)
    if si_id.size:
        si_comp = _col(ctx, "erp.supplier_invoice", "company_id").astype(np.int64) - 1000
        si_gr = _col(ctx, "erp.supplier_invoice", "goods_receipt_id").astype(np.int64)
        si_cur = _col(ctx, "erp.supplier_invoice", "currency_code", "")
        si_net = _col(ctx, "erp.supplier_invoice", "net_amount").astype(np.int64)
        si_vat = _col(ctx, "erp.supplier_invoice", "vat_amount").astype(np.int64)
        gr_pos = {g: i for i, g in enumerate(grir["gr"].tolist())}
        used = []
        cc_tot = []
        for i in range(si_id.size):
            comp = int(si_comp[i])
            cur = str(si_cur[i])
            comp_cur = COUNTRIES[COUNTRY_CODES[comp - 1]].currency
            rate = spot_rate(ctx, comp_cur) / spot_rate(ctx, cur)
            net_cc = round(int(si_net[i]) * rate)
            vat_cc = round(int(si_vat[i]) * rate)
            gi = gr_pos.get(int(si_gr[i]))
            std = int(grir["value"][gi]) if gi is not None else net_cc
            if gi is not None:
                used.append(gi)
            dc_cc = int(make_id(comp, HQ_SEQ + 900))
            hq = int(hq_cost_center(comp))
            j.add(
                comp,
                "T5",
                "Supplier invoice",
                "SUPPLIER_INVOICE",
                int(si_id[i]),
                [
                    (GRIR, dc_cc, std),
                    (PPV, dc_cc, net_cc - std),
                    (INPUT_VAT, hq, vat_cc),
                    (AP, hq, -(net_cc + vat_cc)),
                ],
                tx=(cur, int(si_net[i] + si_vat[i])),
            )
            cc_tot.append(net_cc + vat_cc)
        if used:
            keep = np.ones(grir["gr"].size, bool)
            keep[used] = False
            ctx.state.set_group(GRIR_GROUP, {k: v[keep] for k, v in grir.items()})
        ctx.state.append_rows(AP_GROUP, {"id": si_id, "cc_total": np.array(cc_tot, dtype=np.int64)})
        apg = ctx.state.group(AP_GROUP)

    # T6 supplier payments
    sp_inv = _col(ctx, "erp.supplier_payment", "supplier_invoice_id").astype(np.int64)
    if sp_inv.size:
        sp_id = _col(ctx, "erp.supplier_payment", "supplier_payment_id").astype(np.int64)
        sp_comp = _col(ctx, "erp.supplier_payment", "company_id").astype(np.int64) - 1000
        sp_cc = _col(ctx, "erp.supplier_payment", "amount_company_currency").astype(np.int64)
        sp_cur = _col(ctx, "erp.supplier_payment", "currency_code", "")
        sp_amt = _col(ctx, "erp.supplier_payment", "amount").astype(np.int64)
        pos = {k: i for i, k in enumerate(apg["id"].tolist())}
        done = []
        for i in range(sp_inv.size):
            comp = int(sp_comp[i])
            hq = int(hq_cost_center(comp))
            k = pos.get(int(sp_inv[i]))
            ap_val = int(apg["cc_total"][k]) if k is not None else int(sp_cc[i])
            if k is not None:
                done.append(k)
            j.add(
                comp,
                "T6",
                "Supplier payment",
                "SUPPLIER_PAYMENT",
                int(sp_id[i]),
                [
                    (AP, hq, ap_val),
                    (BANK, hq, -int(sp_cc[i])),
                    (FX, hq, int(sp_cc[i]) - ap_val),
                ],
                tx=(str(sp_cur[i]), int(sp_amt[i])),
            )
        if done:
            keep = np.ones(apg["id"].size, bool)
            keep[done] = False
            ctx.state.set_group(AP_GROUP, {k: v[keep] for k, v in apg.items()})

    # T7 count differences and write-offs
    adj = np.isin(mv_type, ["COUNT_ADJUSTMENT", "WRITE_OFF"])
    for cc, v in sorted(_group_sum(mv_cc[adj], mv_val[adj]).items()):
        j.add(
            cc // 10**11,
            "T7",
            "Stock differences and write-offs",
            "STOCK_COUNT",
            None,
            [(SHRINK, cc, -v), (INVENTORY, cc, v)],
        )

    # T8 monthly operating expenses (last day of the month)
    tomorrow = ctx.day + dt.timedelta(days=1)
    if tomorrow.day == 1:
        _opex(ctx, j, rev, cogs_m)
        meta["gl_rev_month"] = {}
        meta["gl_cogs_month"] = {}
    j.emit()
    meta["gl_through"] = ctx.ordinal


def _opex(ctx: Context, j: Journal, rev: dict, cogs: dict) -> None:
    """Operating expenses per cost center: gross margin minus a target contribution, split into
    salaries, rent and energy (energy follows the season); head offices cost 2% of revenue."""
    month = ctx.day.month
    by_company: dict[int, int] = defaultdict(int)
    for cc_s, r in sorted(rev.items(), key=lambda kv: int(kv[0])):
        cc = int(cc_s)
        comp = cc // 10**11
        by_company[comp] += r
        if r <= 0:
            continue
        margin = r - cogs.get(cc_s, 0)
        target = CONTRIBUTION * (0.8 + 0.4 * float(keyed_unit(ctx.seed, "opex.target", cc, ctx.ordinal)[0]))
        opex = max(int(margin - target * r), int(0.05 * r))
        energy = int(opex * OPEX_SPLIT["energy"] * ENERGY_SEASON[month - 1] / 1.06)
        rent = int(opex * OPEX_SPLIT["rent"])
        salaries = opex - energy - rent
        lines = [(SALARIES, cc, salaries), (RENT, cc, rent), (ENERGY, cc, energy)]
        lines.append((BANK, int(hq_cost_center(comp)), -(salaries + rent + energy)))
        j.add(comp, "T8", f"Operating expenses {ctx.day:%Y-%m}", None, None, lines)
    for comp, r in sorted(by_company.items()):
        hq = int(hq_cost_center(comp))
        v = int(r * OPEX_HQ)
        j.add(
            comp,
            "T8",
            f"Head office expenses {ctx.day:%Y-%m}",
            None,
            None,
            [(SALARIES, hq, v), (BANK, hq, -v)],
        )
