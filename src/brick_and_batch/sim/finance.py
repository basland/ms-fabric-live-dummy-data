"""General ledger: chart of accounts, cost centers and the nightly posting batch.

Journal entries are derived from the operational rows that reach the ERP that day (all in
company currency, with transaction-currency amounts for supplier documents):

* T1  store day per store and business date: bank / receivables (on account) vs store revenue and
      output VAT; cost of sales vs inventory at standard cost (store sales and store returns).
      A store day that is synced late is posted when it arrives, with the business date as the
      posting date, so revenue and cost of sales always share the posting date.
* T2  webshop invoices and credit notes: receivables vs webshop revenue and output VAT;
      cost of sales vs inventory for DC shipments and returns.
* T3  customer payments and refunds: bank vs receivables.
* T4  goods receipts: inventory at standard cost vs GR/IR at the purchase-price part of the
      standard cost; the inbound freight that the standard cost includes is paid to the carrier.
* T5  supplier invoices: GR/IR + purchase price variance + input VAT vs payables.
* T6  supplier payments: payables vs bank, with realized FX differences.
* T7  stock count differences and write-offs: shrinkage vs inventory.
* T8  monthly operating expenses per cost center (salaries, rent, energy), scaled to revenue so
      EBIT stays around 3-6% at any scale factor.
* T9  opening balance: inventory vs opening equity.
* T10 yearly standard-cost revaluation of the stock on hand (January 1), per warehouse cost center.
* T11 transfers: when a store receives a transfer, its value moves from the DC cost center to the
      store cost center (goods in transit stay on the DC cost center).

Every line carries its own transaction amount: lines in the company currency have exchange rate 1,
lines of a foreign-currency document carry the document amount and its rate.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pyarrow as pa

from brick_and_batch.core.clock import US_PER_SECOND, local_instant
from brick_and_batch.core.ids import allocate_ids_by_company, document_number, make_id, rank_in_group
from brick_and_batch.core.money import line_amount
from brick_and_batch.core.rng import keyed_unit
from brick_and_batch.sim import costs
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
DC_NUMBER = 900  # warehouse number of every company's distribution centre
CONTRIBUTION = 0.075  # store/DC contribution after operating expenses (share of net revenue)
OPEX_SPLIT = {"salaries": 0.56, "rent": 0.31, "energy": 0.13}
OPEX_HQ = 0.02  # of company net revenue
ENERGY_SEASON = [1.35, 1.3, 1.1, 0.95, 0.85, 0.8, 0.8, 0.8, 0.9, 1.05, 1.2, 1.3]
GRIR_GROUP = "gl_grir"
AP_GROUP = "gl_ap"
REVAL_META = "gl_reval"
RATE_ONE = 1_000_000  # exchange rates in units of 10^-6
COMPANY_CURRENCY = np.array([""] + [COUNTRIES[c].currency for c in COUNTRY_CODES], dtype=object)


def cost_center_of_slot(world, slots: np.ndarray) -> np.ndarray:
    net = world.network
    number = net.warehouse_id[slots] % 1000
    return make_id(net.company[slots], HQ_SEQ + number)


def hq_cost_center(company) -> np.ndarray:
    return make_id(np.asarray(company), HQ_SEQ)


def dc_cost_center(company) -> np.ndarray:
    return make_id(np.asarray(company), HQ_SEQ + DC_NUMBER)


def _cc_of_warehouse_id(wh_ids: np.ndarray) -> np.ndarray:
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
        if isinstance(v, pa.Array):
            v = v.to_numpy(zero_copy_only=False)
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


def _ints(ctx: Context, table: str, name: str) -> np.ndarray:
    return _col(ctx, table, name).astype(np.int64)


def _len(part: dict) -> int:
    for v in part.values():
        if isinstance(v, Masked):
            return len(v.values)
        if isinstance(v, (np.ndarray, list, tuple, pa.Array)):
            return len(v)
    return 0


def _sum_by(keys: list[np.ndarray], values: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Distinct key tuples (sorted) and the exact int64 sum of every value array per key."""
    n = np.asarray(keys[0]).size
    if not n:
        return [np.zeros(0, np.int64) for _ in keys], [np.zeros(0, np.int64) for _ in values]
    # number the tuples in sort order: every key becomes its rank among the key's distinct values
    code = np.zeros(n, np.int64)
    levels = []
    for k in keys:
        level, rank = _ranks(np.asarray(k, dtype=np.int64))
        code = code * level.size + rank
        levels.append(level)
    codes, inverse = _ranks(code)
    uniq = []
    rest = codes
    for level in reversed(levels):
        rest, rank = np.divmod(rest, level.size)
        uniq.append(level[rank])
    uniq.reverse()
    sums = []
    for v in values:
        s = np.zeros(codes.size, np.int64)
        np.add.at(s, inverse, np.asarray(v, dtype=np.int64))
        sums.append(s)
    return uniq, sums


def _ranks(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(values, return_inverse=True)``, without sorting when the values are close together."""
    lo = int(values.min())
    span = int(values.max()) - lo + 1
    if span > 4 * values.size + 1024:
        uniq, inverse = np.unique(values, return_inverse=True)
        return uniq, inverse.ravel()
    offset = values - lo
    present = np.zeros(span, bool)
    present[offset] = True
    return np.flatnonzero(present) + lo, (np.cumsum(present) - 1)[offset]


def _accumulate(acc: dict, cc: np.ndarray, values: np.ndarray) -> None:
    (u,), (s,) = _sum_by([cc], [values])
    for c, v in zip(u.tolist(), s.tolist()):
        acc[str(c)] = acc.get(str(c), 0) + int(v)


def _rate_units(amount: np.ndarray, tx_amount: np.ndarray) -> np.ndarray:
    """Company currency per transaction-currency unit, in units of 10^-6 (no integer overflow)."""
    a = np.abs(np.asarray(amount, dtype=np.float64))
    t = np.abs(np.asarray(tx_amount, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(t > 0, np.rint(a / np.where(t > 0, t, 1.0) * RATE_ONE), RATE_ONE)
    return r.astype(np.int64)


def _year_month(ordinals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inverse = np.unique(ordinals, return_inverse=True)
    dates = [dt.date.fromordinal(int(o)) for o in uniq]
    years = np.array([x.year for x in dates], np.int64)
    months = np.array([x.month for x in dates], np.int64)
    return years[inverse.ravel()], months[inverse.ravel()]


Line = tuple  # (account, cost center, amount[, tx currency, tx amount[, rate units]])


class Journal:
    """Collects the journal entries of the day as arrays and emits them in one go."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.blocks: list[dict[str, Any]] = []

    def add(
        self,
        company: Any,
        jtype: str,
        desc: str | list[str],
        src_type: str | None,
        src_id: Any,
        lines: list[Line],
        posting: Any = None,
    ) -> None:
        """Add one entry per element of ``company``; every template line becomes one journal line.

        A line is (account, cost center, amount) with the amount in company-currency cents (debit
        positive); cost centers and amounts are arrays (one value per entry) or scalars. A line of a
        foreign-currency document adds (currency, transaction amount) and optionally the exchange
        rate in units of 10^-6; without it the rate follows from the two amounts. Lines in the
        company currency always carry exchange rate 1. Zero lines are dropped and every entry must
        balance. ``posting`` is the posting date per entry (default: today)."""
        company = np.atleast_1d(np.asarray(company, dtype=np.int64))
        n = company.size
        if not n:
            return
        k = len(lines)
        acc = np.zeros((n, k), np.int64)
        cc = np.zeros((n, k), np.int64)
        amt = np.zeros((n, k), np.int64)
        txc = np.empty((n, k), dtype=object)
        txa = np.zeros((n, k), np.int64)
        rate = np.full((n, k), RATE_ONE, np.int64)
        own = COMPANY_CURRENCY[company]
        for j, line in enumerate(lines):
            acc[:, j] = line[0]
            cc[:, j] = np.broadcast_to(np.asarray(line[1], dtype=np.int64), (n,))
            amt[:, j] = np.broadcast_to(np.asarray(line[2], dtype=np.int64), (n,))
            txc[:, j] = own
            txa[:, j] = amt[:, j]
            if len(line) > 3 and line[3] is not None:
                cur = np.broadcast_to(np.asarray(line[3], dtype=object), (n,))
                t = np.broadcast_to(np.asarray(line[4], dtype=np.int64), (n,))
                foreign = cur != own
                if foreign.any():
                    r = (
                        np.broadcast_to(np.asarray(line[5], dtype=np.int64), (n,))
                        if len(line) > 5 and line[5] is not None
                        else _rate_units(amt[:, j], t)
                    )
                    txc[foreign, j] = cur[foreign]
                    txa[foreign, j] = t[foreign]
                    rate[foreign, j] = r[foreign]
        unbalanced = amt.sum(axis=1) != 0
        if unbalanced.any():
            raise AssertionError(f"{jtype}: unbalanced entries {amt[unbalanced][:3].tolist()}")
        nonzero = amt != 0
        keep = nonzero.any(axis=1)
        if not keep.any():
            return
        m = nonzero[keep]
        counts = m.sum(axis=1)
        self.blocks.append(
            {
                "company": company[keep],
                "jtype": jtype,
                "desc": np.broadcast_to(np.asarray(desc, dtype=object), (n,))[keep],
                "src_type": src_type,
                "src_id": (
                    np.zeros(int(keep.sum()), np.int64)
                    if src_id is None
                    else np.broadcast_to(np.asarray(src_id, dtype=np.int64), (n,))[keep]
                ),
                "posting": (
                    np.full(int(keep.sum()), self.ctx.ordinal, np.int64)
                    if posting is None
                    else np.broadcast_to(np.asarray(posting, dtype=np.int64), (n,))[keep]
                ),
                "line_entry": np.repeat(np.arange(counts.size), counts),
                "line_no": np.cumsum(m, axis=1)[m],
                "account": acc[keep][m],
                "cost_center": cc[keep][m],
                "amount": amt[keep][m],
                "tx_currency": txc[keep][m],
                "tx_amount": txa[keep][m],
                "rate": rate[keep][m],
            }
        )

    def emit(self) -> None:
        if not self.blocks:
            return
        ctx = self.ctx
        d = ctx.ordinal
        b = self.blocks
        comp = np.concatenate([x["company"] for x in b])
        posting = np.concatenate([x["posting"] for x in b])
        sizes = np.array([x["company"].size for x in b])
        offsets = np.r_[0, np.cumsum(sizes)[:-1]]
        n = comp.size
        ids = allocate_ids_by_company(ctx.state.counters, "journal_entry", comp)
        year, month = _year_month(posting)
        # entry numbers per company and fiscal year, in entry order
        numbers = np.empty(n, dtype=object)
        series = comp * 10_000 + year
        for s in np.unique(series):
            sel = series == s
            c, y = divmod(int(s), 10_000)
            taken = ctx.state.counters.take(f"je:{c}:{y}", int(sel.sum()))
            numbers[sel] = document_number("JE", COUNTRY_CODES[c - 1], y, taken)
        ts = local_instant(np.full(n, d + 1), np.full(n, 1 * 3600)) + rank_in_group(comp) * 1000
        src_id = np.concatenate([x["src_id"] for x in b])
        ctx.out.add_rows(
            "erp.journal_entry",
            {
                "journal_entry_id": ids,
                "entry_number": numbers.tolist(),
                "company_id": company_id(comp),
                "posting_date": posting,
                "fiscal_year": year,
                "fiscal_period": month,
                "journal_type": np.concatenate(
                    [np.full(x["company"].size, x["jtype"], dtype=object) for x in b]
                ).tolist(),
                "description": np.concatenate([x["desc"] for x in b]).tolist(),
                "source_type": np.concatenate(
                    [np.full(x["company"].size, x["src_type"], dtype=object) for x in b]
                ).tolist(),
                "source_id": Masked(src_id, src_id == 0),
                "currency_code": COMPANY_CURRENCY[comp].tolist(),
                "created_on": ts,
                "modified_on": ts,
            },
        )
        je = np.concatenate([x["line_entry"] + o for x, o in zip(b, offsets)])
        amt = np.concatenate([x["amount"] for x in b])
        line_ids = allocate_ids_by_company(ctx.state.counters, "journal_entry_line", comp[je])
        ctx.out.add_rows(
            "erp.journal_entry_line",
            {
                "journal_entry_line_id": line_ids,
                "journal_entry_id": ids[je],
                "line_number": np.concatenate([x["line_no"] for x in b]),
                "gl_account_id": np.concatenate([x["account"] for x in b]),
                "cost_center_id": np.concatenate([x["cost_center"] for x in b]),
                "debit_amount": np.maximum(amt, 0),
                "credit_amount": np.maximum(-amt, 0),
                "transaction_currency_code": np.concatenate([x["tx_currency"] for x in b]).tolist(),
                "transaction_amount": np.concatenate([x["tx_amount"] for x in b]),
                "exchange_rate": np.concatenate([x["rate"] for x in b]),
                "created_on": ts[je],
                "modified_on": ts[je],
            },
        )


def _freight_uplift(world) -> np.ndarray:
    """Standard-cost freight factor per product (the uplift that ``costs`` applies)."""
    cache = world.__dict__.get("_gl_freight")
    if cache is None:
        cat = world.catalog
        countries = np.array([s["country"] for s in cat.supplier_info])
        overseas = np.isin(countries[cat.supplier], ["US", "CN"])
        cache = np.where(overseas, costs.OVERSEAS_FREIGHT, costs.EU_FREIGHT)
        world.__dict__["_gl_freight"] = cache
    return cache


def _state_group(ctx: Context, name: str, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    g = ctx.state.group(name)
    if not g:
        ctx.state.set_group(name, {c: np.zeros(0, np.int64) for c in columns})
        g = ctx.state.group(name)
    return g


def _positions(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Position of each wanted value in ``keys`` (unsorted, unique), -1 when missing."""
    if not keys.size:
        return np.full(wanted.size, -1, np.int64)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    p = np.minimum(np.searchsorted(sk, wanted), sk.size - 1)
    return np.where(sk[p] == wanted, order[p], -1)


# -- posting batch -------------------------------------------------------------------------------------


def post_day(ctx: Context) -> None:
    w = ctx.world
    d = ctx.ordinal
    j = Journal(ctx)
    meta = ctx.state.meta
    rev = meta.setdefault("gl_rev_month", {})
    cogs_m = meta.setdefault("gl_cogs_month", {})

    # ledger values per movement (company currency cents at standard cost)
    mv_wh = _ints(ctx, "erp.stock_movement", "warehouse_id")
    mv_type = _col(ctx, "erp.stock_movement", "movement_type", "")
    mv_qty = _ints(ctx, "erp.stock_movement", "quantity")
    mv_cost = _ints(ctx, "erp.stock_movement", "unit_cost")
    mv_ref = _ints(ctx, "erp.stock_movement", "reference_id")
    mv_day = _ints(ctx, "erp.stock_movement", "movement_date")
    mv_prod = _ints(ctx, "erp.stock_movement", "product_id")
    mv_val = line_amount(mv_cost, mv_qty) if mv_qty.size else np.zeros(0, np.int64)
    mv_cc = _cc_of_warehouse_id(mv_wh) if mv_wh.size else np.zeros(0, np.int64)
    at_dc = mv_wh % 1000 == DC_NUMBER

    # T9 opening balance
    m = mv_type == "OPENING"
    (cc,), (v,) = _sum_by([mv_cc[m]], [mv_val[m]])
    comp = cc // 10**11
    j.add(comp, "T9", "Opening stock", None, None, [(INVENTORY, cc, v), (EQUITY, hq_cost_center(comp), -v)])

    # T10 revaluation at the yearly standard-cost change (per warehouse cost center)
    _post_revaluation(ctx, j)

    # T1 store day per store and business date (late store days are posted on arrival)
    st_store = _ints(ctx, "erp.pos_transaction", "store_id")
    st_day = _ints(ctx, "erp.pos_transaction", "business_date")
    st_tot = _ints(ctx, "erp.pos_transaction", "total_amount")
    st_vat = _ints(ctx, "erp.pos_transaction", "vat_amount")
    st_txn = _ints(ctx, "erp.pos_transaction", "pos_transaction_id")
    pay_txn = _ints(ctx, "erp.pos_payment", "pos_transaction_id")
    pay_m = _col(ctx, "erp.pos_payment", "payment_method", "")
    on_acc = np.isin(st_txn, pay_txn[pay_m == "ON_ACCOUNT"]) if st_txn.size else np.zeros(0, bool)
    store_mv = np.isin(mv_type, ["SALE", "CUSTOMER_RETURN"]) & ~at_dc
    (store, day), (tot, vat, acc, cogs_val) = _sum_by(
        [np.r_[st_store, mv_wh[store_mv]], np.r_[st_day, mv_day[store_mv]]],
        [
            np.r_[st_tot, np.zeros(store_mv.sum(), np.int64)],
            np.r_[st_vat, np.zeros(store_mv.sum(), np.int64)],
            np.r_[np.where(on_acc, st_tot, 0), np.zeros(store_mv.sum(), np.int64)],
            np.r_[np.zeros(st_store.size, np.int64), mv_val[store_mv]],
        ],
    )
    if store.size:
        cc = _cc_of_warehouse_id(store)
        comp = store // 10**11
        hq = hq_cost_center(comp)
        cogs = -cogs_val
        j.add(
            comp,
            "T1",
            [f"Store day {dt.date.fromordinal(int(x)):%Y-%m-%d}" for x in day],
            "POS",
            None,
            [
                (BANK, cc, tot - acc),
                (AR, hq, acc),
                (REV_STORE, cc, -(tot - vat)),
                (OUTPUT_VAT, hq, -vat),
                (COGS, cc, cogs),
                (INVENTORY, cc, -cogs),
            ],
            posting=day,
        )
        _accumulate(rev, cc, tot - vat)
        _accumulate(cogs_m, cc, cogs)

    # T2 webshop invoices and credit notes (store on-account invoices are in T1)
    inv_pos = _ints(ctx, "erp.sales_invoice", "pos_transaction_id")
    web = np.nonzero(inv_pos == 0)[0]
    if web.size:
        inv_id = _ints(ctx, "erp.sales_invoice", "sales_invoice_id")[web]
        comp = _ints(ctx, "erp.sales_invoice", "company_id")[web] - 1000
        net = _ints(ctx, "erp.sales_invoice", "net_amount")[web]
        vat = _ints(ctx, "erp.sales_invoice", "vat_amount")[web]
        kind = _col(ctx, "erp.sales_invoice", "invoice_type", "")[web]
        dc_cc = dc_cost_center(comp)
        hq = hq_cost_center(comp)
        j.add(
            comp,
            "T2",
            np.where(kind == "CREDIT_NOTE", "Credit note", "Sales invoice"),
            "SALES_INVOICE",
            inv_id,
            [(AR, hq, net + vat), (REV_WEB, dc_cc, -net), (OUTPUT_VAT, hq, -vat)],
        )
        _accumulate(rev, dc_cc, net)
    dc_mv = np.isin(mv_type, ["SHIPMENT", "CUSTOMER_RETURN"]) & at_dc
    (cc,), (v,) = _sum_by([mv_cc[dc_mv]], [mv_val[dc_mv]])
    j.add(cc // 10**11, "T2", "Webshop cost of sales", "SHIPMENT", None, [(COGS, cc, -v), (INVENTORY, cc, v)])
    _accumulate(cogs_m, cc, -v)

    # T3 customer payments and refunds
    cp_id = _ints(ctx, "erp.customer_payment", "customer_payment_id")
    if cp_id.size:
        comp = _ints(ctx, "erp.customer_payment", "company_id") - 1000
        amount = _ints(ctx, "erp.customer_payment", "amount")
        hq = hq_cost_center(comp)
        j.add(
            comp,
            "T3",
            np.where(amount >= 0, "Customer payment", "Customer refund"),
            "CUSTOMER_PAYMENT",
            cp_id,
            [(BANK, hq, amount), (AR, hq, -amount)],
        )

    # T4 goods receipts: the freight part of the standard cost is paid to the carrier
    grir = _state_group(ctx, GRIR_GROUP, ("gr", "value"))
    rc = mv_type == "RECEIPT"
    if rc.any():
        purchase = np.rint(mv_val[rc] / _freight_uplift(w)[mv_prod[rc] - 1]).astype(np.int64)
        (gr, cc), (v, p) = _sum_by([mv_ref[rc], mv_cc[rc]], [mv_val[rc], purchase])
        comp = cc // 10**11
        j.add(
            comp,
            "T4",
            "Goods receipt",
            "GOODS_RECEIPT",
            gr,
            [(INVENTORY, cc, v), (GRIR, cc, -p), (BANK, hq_cost_center(comp), -(v - p))],
        )
        ctx.state.append_rows(GRIR_GROUP, {"gr": gr, "value": p})
        grir = ctx.state.group(GRIR_GROUP)

    # T5 supplier invoices
    apg = _state_group(ctx, AP_GROUP, ("id", "cc_total"))
    si_id = _ints(ctx, "erp.supplier_invoice", "supplier_invoice_id")
    if si_id.size:
        comp = _ints(ctx, "erp.supplier_invoice", "company_id") - 1000
        si_gr = _ints(ctx, "erp.supplier_invoice", "goods_receipt_id")
        si_cur = _col(ctx, "erp.supplier_invoice", "currency_code", "")
        si_net = _ints(ctx, "erp.supplier_invoice", "net_amount")
        si_vat = _ints(ctx, "erp.supplier_invoice", "vat_amount")
        rate = np.ones(si_id.size)
        for own, cur in sorted(set(zip(COMPANY_CURRENCY[comp].tolist(), si_cur.tolist()))):
            sel = (COMPANY_CURRENCY[comp] == own) & (si_cur == cur)
            rate[sel] = spot_rate(ctx, own) / spot_rate(ctx, cur)
        net_cc = np.rint(si_net * rate).astype(np.int64)
        vat_cc = np.rint(si_vat * rate).astype(np.int64)
        gi = _positions(grir["gr"], si_gr)
        std = np.where(gi >= 0, grir["value"][np.maximum(gi, 0)], net_cc)
        dc_cc = dc_cost_center(comp)
        hq = hq_cost_center(comp)
        rate_units = np.rint(rate * RATE_ONE).astype(np.int64)
        j.add(
            comp,
            "T5",
            "Supplier invoice",
            "SUPPLIER_INVOICE",
            si_id,
            [
                (GRIR, dc_cc, std),
                (PPV, dc_cc, net_cc - std),
                (INPUT_VAT, hq, vat_cc, si_cur, si_vat, rate_units),
                (AP, hq, -(net_cc + vat_cc), si_cur, -(si_net + si_vat), rate_units),
            ],
        )
        used = gi[gi >= 0]
        if used.size:
            keep = np.ones(grir["gr"].size, bool)
            keep[used] = False
            ctx.state.set_group(GRIR_GROUP, {k: v[keep] for k, v in grir.items()})
        ctx.state.append_rows(AP_GROUP, {"id": si_id, "cc_total": net_cc + vat_cc})
        apg = ctx.state.group(AP_GROUP)

    # T6 supplier payments
    sp_inv = _ints(ctx, "erp.supplier_payment", "supplier_invoice_id")
    if sp_inv.size:
        sp_id = _ints(ctx, "erp.supplier_payment", "supplier_payment_id")
        comp = _ints(ctx, "erp.supplier_payment", "company_id") - 1000
        sp_cc = _ints(ctx, "erp.supplier_payment", "amount_company_currency")
        sp_cur = _col(ctx, "erp.supplier_payment", "currency_code", "")
        sp_amt = _ints(ctx, "erp.supplier_payment", "amount")
        sp_rate = _ints(ctx, "erp.supplier_payment", "exchange_rate")
        k = _positions(apg["id"], sp_inv)
        ap_val = np.where(k >= 0, apg["cc_total"][np.maximum(k, 0)], sp_cc)
        hq = hq_cost_center(comp)
        j.add(
            comp,
            "T6",
            "Supplier payment",
            "SUPPLIER_PAYMENT",
            sp_id,
            [
                (AP, hq, ap_val, sp_cur, sp_amt),
                (BANK, hq, -sp_cc, sp_cur, -sp_amt, sp_rate),
                (FX, hq, sp_cc - ap_val),
            ],
        )
        done = k[k >= 0]
        if done.size:
            keep = np.ones(apg["id"].size, bool)
            keep[done] = False
            ctx.state.set_group(AP_GROUP, {k: v[keep] for k, v in apg.items()})

    # T7 count differences and write-offs
    adj = np.isin(mv_type, ["COUNT_ADJUSTMENT", "WRITE_OFF"])
    (cc,), (v,) = _sum_by([mv_cc[adj]], [mv_val[adj]])
    j.add(
        cc // 10**11,
        "T7",
        "Stock differences and write-offs",
        "STOCK_COUNT",
        None,
        [(SHRINK, cc, -v), (INVENTORY, cc, v)],
    )

    # T11 transfers received by stores: the value moves from the DC to the store cost center
    tr = mv_type == "TRANSFER_IN"
    (cc,), (v,) = _sum_by([mv_cc[tr]], [mv_val[tr]])
    comp = cc // 10**11
    j.add(
        comp,
        "T11",
        "Stock transfers received",
        "TRANSFER",
        None,
        [(INVENTORY, cc, v), (INVENTORY, dc_cost_center(comp), -v)],
    )

    # T8 monthly operating expenses (last day of the month)
    tomorrow = ctx.day + dt.timedelta(days=1)
    if tomorrow.day == 1:
        _opex(ctx, j, rev, cogs_m)
        meta["gl_rev_month"] = {}
        meta["gl_cogs_month"] = {}
    if (tomorrow.month, tomorrow.day) == (1, 1):
        meta[REVAL_META] = _revaluation_split(ctx)
    j.emit()
    meta["gl_through"] = d


def _revaluation_split(ctx: Context) -> dict[str, int]:
    """Value change per warehouse cost center when next year's standard cost takes effect tonight.

    Same valuation as ``costs`` uses on January 1 (stock on hand and goods in transit, which stay
    on the DC cost center until the store receives them), taken from the state at the end of
    December 31, which is the state ``costs`` sees the next morning."""
    w = ctx.world
    net = w.network
    std = ctx.state.group("std_cost")
    stock = ctx.state.group("inv")
    if not std or not stock or not stock["key"].size:
        return {}
    d = ctx.ordinal
    slots = stock["key"] >> 20
    prods = stock["key"] & ((1 << 20) - 1)
    keys = [cost_center_of_slot(w, slots)]
    company = net.company[slots]
    qty = [stock["on_hand"]]
    prod = [prods]
    comp = [company]
    tl = ctx.state.group("to_lines")
    if tl and tl["store_key"].size:
        transit = (tl["ship"] <= d) & (tl["recv"] > d)
        t_comp = net.company[tl["store_key"][transit] >> 20]
        keys.append(dc_cost_center(t_comp))
        qty.append(tl["qty"][transit])
        prod.append(tl["store_key"][transit] & ((1 << 20) - 1))
        comp.append(t_comp)
    cc, q, p, c = (np.concatenate(x) for x in (keys, qty, prod, comp))
    value = np.zeros(cc.size, np.int64)
    for k in range(1, 9):
        m = (c == k) & (std[f"n{k}"][p] > 0)
        if m.any():
            value[m] = line_amount(std[f"n{k}"][p[m]] - std[f"c{k}"][p[m]], q[m])
    (u,), (s,) = _sum_by([cc], [value])
    return {str(a): int(b) for a, b in zip(u.tolist(), s.tolist()) if b}


def _post_revaluation(ctx: Context, j: Journal) -> None:
    """T10: the per-company revaluation of ``costs``, split over the warehouse cost centers.

    A difference with the split taken the evening before (for example a first simulated day on
    January 1) is booked on the DC cost center."""
    totals = ctx.scratch.pop("revaluation", {})
    split = ctx.state.meta.pop(REVAL_META, {})
    if not totals:
        return
    by_cc: dict[int, int] = {}
    for comp, total in sorted(totals.items()):
        mine = {int(k): v for k, v in split.items() if int(k) // 10**11 == comp}
        dc = int(dc_cost_center(comp))
        mine[dc] = mine.get(dc, 0) + int(total) - sum(mine.values())
        by_cc.update(mine)
    cc = np.array(sorted(by_cc), dtype=np.int64)
    v = np.array([by_cc[c] for c in cc.tolist()], dtype=np.int64)
    j.add(
        cc // 10**11,
        "T10",
        f"Standard cost revaluation {ctx.day.year}",
        None,
        None,
        [(INVENTORY, cc, v), (PPV, cc, -v)],
    )


def _opex(ctx: Context, j: Journal, rev: dict, cogs: dict) -> None:
    """Operating expenses per cost center: gross margin minus a target contribution, split into
    salaries, rent and energy (energy follows the season); head offices cost 2% of revenue."""
    month = ctx.day.month
    items = sorted(((int(k), int(v)) for k, v in rev.items()), key=lambda kv: kv[0])
    if not items:
        return
    cc = np.array([k for k, _ in items], dtype=np.int64)
    r = np.array([v for _, v in items], dtype=np.int64)
    comp = cc // 10**11
    margin = r - np.array([int(cogs.get(str(k), 0)) for k in cc.tolist()], dtype=np.int64)
    target = CONTRIBUTION * (0.8 + 0.4 * keyed_unit(ctx.seed, "opex.target", cc, ctx.ordinal))
    opex = np.maximum(np.trunc(margin - target * r), np.trunc(0.05 * r)).astype(np.int64)
    energy = np.trunc(opex * OPEX_SPLIT["energy"] * ENERGY_SEASON[month - 1] / 1.06).astype(np.int64)
    rent = np.trunc(opex * OPEX_SPLIT["rent"]).astype(np.int64)
    salaries = opex - energy - rent
    pos = r > 0
    j.add(
        comp[pos],
        "T8",
        f"Operating expenses {ctx.day:%Y-%m}",
        None,
        None,
        [
            (SALARIES, cc[pos], salaries[pos]),
            (RENT, cc[pos], rent[pos]),
            (ENERGY, cc[pos], energy[pos]),
            (BANK, hq_cost_center(comp[pos]), -opex[pos]),
        ],
    )
    (companies,), (company_rev,) = _sum_by([comp], [r])
    v = np.trunc(company_rev * OPEX_HQ).astype(np.int64)
    hq = hq_cost_center(companies)
    j.add(
        companies,
        "T8",
        f"Head office expenses {ctx.day:%Y-%m}",
        None,
        None,
        [(SALARIES, hq, v), (BANK, hq, -v)],
    )
