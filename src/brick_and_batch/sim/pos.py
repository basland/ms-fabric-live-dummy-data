"""Store sales (point of sale): receipts, lines and payments.

Per open store and day the number of receipts is Poisson with a rate from store size, city,
season, weekday and the scale factor. About 40% of receipts are anonymous; identified receipts
belong to a customer of the store's company (mostly of that store). Business customers buy
bigger baskets and quantities. Prices are the shelf prices valid on the day; VAT is included.
Stores sync their receipts to the ERP after closing time, so created_on is that batch time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from brick_and_batch.core.calendar import opening_hours
from brick_and_batch.core.clock import US_PER_DAY, US_PER_SECOND, local_instant
from brick_and_batch.core.ids import ID_BLOCK, allocate_ids_by_company, receipt_numbers
from brick_and_batch.core.money import line_amount, percent_of, vat_from_gross
from brick_and_batch.core.rng import Stream, Streams, keyed_int, keyed_unit
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim import outbox
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import DayOutput, Masked
from brick_and_batch.sim.prices import current_prices
from brick_and_batch.sim.promotions import active_discounts
from brick_and_batch.sim.reference import vat_units
from brick_and_batch.world.geo import COUNTRIES, COUNTRY_CODES
from brick_and_batch.world.network import CLEARANCE_DAYS, traffic_factor
from brick_and_batch.world.world import season_factors, traffic_season

RECEIPTS_PER_STORE_DAY = 43.0  # at scale factor 1, average store, average day
ANONYMOUS_SHARE = 0.40
HOME_STORE_SHARE = 0.80
CASH_SHARE = {"NL": 0.08, "BE": 0.12, "DE": 0.30, "AT": 0.30, "CH": 0.20, "CZ": 0.25, "PL": 0.25, "SE": 0.03}
ON_ACCOUNT_SHARE = 0.40
LATE_SHARE = 0.02
RETURN_SHARE = 0.03
RETURNS = "pos_returns"
CLEARANCE_PERCENT = 300000  # 30% off during the four weeks before a store closes
MOBILE_SHARE = {
    "NL": 0.06,
    "BE": 0.05,
    "DE": 0.04,
    "AT": 0.04,
    "CH": 0.08,
    "CZ": 0.05,
    "PL": 0.08,
    "SE": 0.18,
}


RETURN_REGISTER = 99  # the service desk
CASH, MOBILE, CARD, ON_ACCOUNT = range(4)  # payment methods, as positions in _METHODS
_METHODS = pa.array(["CASH", "MOBILE", "CARD", "ON_ACCOUNT"], pa.string())
_CURRENCY = pa.array([None, *(COUNTRIES[c].currency for c in COUNTRY_CODES)], pa.string())  # by company
BLOCK_RECEIPTS = 40_000  # expected receipts per block of stores (a block is the unit of parallel work)


def _quantities(rs, uom: np.ndarray, business: np.ndarray) -> np.ndarray:
    """Quantities in milli-units by unit of measure."""
    n = uom.size
    g_piece = rs.geometric(0.62, n)
    g_bulk = rs.geometric(0.42, n)
    meters = np.maximum(1, np.round(rs.lognormal(n, 1.3, 0.6)))
    m2 = np.maximum(1.0, np.round(rs.lognormal(n, 2.2, 0.55) * 2) / 2)
    mult = np.where(business, np.ceil(rs.lognormal(n, 0.5, 0.6)), 1.0)
    q = np.select(
        [uom == "M", uom == "M2", np.isin(uom, ["BAG", "KG", "L"]), uom == "PAL"],
        [meters, m2, g_bulk, np.ones(n)],
        default=g_piece,
    )
    q = np.where(uom == "PAL", q, q * mult)
    return np.round(q * 1000).astype(np.int64)


@dataclass
class _Pool:
    """The customers of one company as cumulative weights: all of them, and grouped by home store."""

    index: np.ndarray  # positions in the customer state, in state order
    cum: np.ndarray
    by_home: np.ndarray  # order of ``index`` by home store
    homes: np.ndarray  # home stores in that order
    traffic: float  # total traffic of the company's open stores


@dataclass
class _Day:
    """What all stores share on one day (read-only while the store blocks run)."""

    stores: np.ndarray
    open_s: np.ndarray
    close_s: np.ndarray
    rate: np.ndarray  # expected receipts per store
    pools: dict[int, _Pool]
    weight: np.ndarray  # visit weight per customer in the state
    cum_private: np.ndarray  # cumulative product weights
    cum_business: np.ndarray
    # per company: shelf price, VAT rate, promotion percentage and promotion id per product
    prices: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


@dataclass
class _Block:
    """The receipts of a few consecutive stores, in store and time order."""

    streams: Streams
    n_stores: int
    s_idx: np.ndarray  # position in the block's stores
    wh: np.ndarray
    company: np.ndarray
    secs: np.ndarray
    close_s: np.ndarray
    customer: np.ndarray
    identified: np.ndarray
    is_business: np.ndarray
    n_lines: np.ndarray
    t_of_line: np.ndarray
    prod: np.ndarray
    qty: np.ndarray
    pair: np.ndarray
    # filled by daily
    ids: np.ndarray = field(init=False)
    line_ids: np.ndarray = field(init=False)
    # filled by _price
    receipt: pa.Array = field(init=False)
    price: np.ndarray = field(init=False)
    vat_rate: np.ndarray = field(init=False)
    pct: np.ndarray = field(init=False)
    amount: np.ndarray = field(init=False)
    total: np.ndarray = field(init=False)
    created: np.ndarray = field(init=False)
    release: np.ndarray = field(init=False)
    late: np.ndarray = field(init=False)
    method: np.ndarray = field(init=False)
    u_account: np.ndarray = field(init=False)
    out: DayOutput = field(init=False)
    held: list[tuple[str, dict[str, np.ndarray]]] = field(default_factory=list)


def _store_blocks(rate: np.ndarray) -> list[slice]:
    """Consecutive stores grouped to about ``BLOCK_RECEIPTS`` expected receipts per block. The
    generated data does not depend on the grouping: stores have their own random streams."""
    blocks, start, load = [], 0, 0.0
    for i, r in enumerate(rate.tolist()):
        if i > start and load + r > BLOCK_RECEIPTS:
            blocks.append(slice(start, i))
            start, load = i, 0.0
        load += r
    return [*blocks, slice(start, rate.size)]


def _prepare(ctx: Context) -> _Day | None:
    from brick_and_batch.sim.prices import GROUP as PRICE_GROUP

    world, day = ctx.world, ctx.day
    net, cat = world.network, world.catalog
    stores = net.stores()
    factor = traffic_factor(net, ctx.ordinal)[stores]
    hours = [opening_hours(net.country[s], day) for s in stores]
    open_ = np.array([h is not None for h in hours]) & (factor > 0)
    stores, factor = stores[open_], factor[open_]
    hours = [h for h, o in zip(hours, open_) if o]
    if not stores.size:
        return None

    pools: dict[int, _Pool] = {}
    weight = np.zeros(0)
    if ctx.state.size(cust.GROUP):
        g = ctx.state.group(cust.GROUP)
        active = (~g["deleted"]) & (g["created"] <= ctx.ordinal)
        weight = np.where(active, g["weight"], 0.0)
        open_stores = net.open_mask(ctx.ordinal) & ~net.is_dc

        def pool(c: int) -> _Pool:
            index = np.nonzero(g["company"] == c)[0]  # in state order, as weights are cumulated
            homes = g["home_store"][index]
            # store numbers within a company are small: a stable 16-bit sort is a fast radix sort
            by_home = np.argsort((homes % ID_BLOCK).astype(np.int16), kind="stable")
            traffic = net.traffic[open_stores & (net.company == c)].sum()
            return _Pool(index, np.cumsum(weight[index]), by_home, homes[by_home], traffic)

        companies = np.unique(net.company[stores]).tolist()
        pools = dict(zip(companies, ctx.map(pool, companies)))

    launched = (
        (cat.launch <= ctx.ordinal)
        & (cat.discontinued > ctx.ordinal)
        & (ctx.state.group(PRICE_GROUP)["row0"] > 0)
    )
    base_w = cat.popularity * season_factors(day)[cat.season] * launched
    prices = {}
    for c in np.unique(net.company[stores]).tolist():
        country = COUNTRY_CODES[c - 1]
        std, red = vat_units(country, False, ctx.ordinal), vat_units(country, True, ctx.ordinal)
        prices[c] = (
            current_prices(ctx.state, c),
            np.where(cat.reduced_vat, red, std),
            *active_discounts(world, c, day),
        )
    return _Day(
        stores=stores,
        open_s=np.array([h[0] for h in hours]),
        close_s=np.array([h[1] for h in hours]),
        rate=RECEIPTS_PER_STORE_DAY * ctx.scale * traffic_season(day) * net.traffic[stores] * factor,
        pools=pools,
        weight=weight,
        cum_private=np.cumsum(base_w * (1.3 - cat.business_share)),
        cum_business=np.cumsum(base_w * (0.3 + cat.business_share)),
        prices=prices,
    )


def _pick_customers(
    ctx: Context, plan: _Day, stores: np.ndarray, s_idx: np.ndarray, identified: np.ndarray, rs: Stream
) -> tuple[np.ndarray, np.ndarray]:
    """Customer and "is a business" per receipt; clears ``identified`` where nobody can be picked."""
    n = s_idx.size
    customer = np.zeros(n, dtype=np.int64)
    is_business = np.zeros(n, dtype=bool)
    if not plan.pools:
        identified[:] = False
        return customer, is_business
    net = ctx.world.network
    g = ctx.state.group(cust.GROUP)
    home_draw = rs.uniform(n)
    u_pick = rs.uniform(n)
    for sidx in np.unique(s_idx):
        # receipts are sorted by store: the store's receipts are one contiguous range
        a, b = np.searchsorted(s_idx, sidx, "left"), np.searchsorted(s_idx, sidx, "right")
        rows = a + np.nonzero(identified[a:b])[0]
        if not rows.size:
            continue
        store = stores[sidx]
        pool = plan.pools[int(net.company[store])]
        sid = net.warehouse_id[store]
        lo, hi = np.searchsorted(pool.homes, sid, "left"), np.searchsorted(pool.homes, sid, "right")
        home_idx = pool.index[pool.by_home[lo:hi]]
        # a new store has few home customers yet: until its base reaches half of what its traffic
        # share of the company's customers would be, more receipts go to customers of other stores
        expected = pool.cum[-1] * net.traffic[store] / pool.traffic if pool.cum.size else 0.0
        home_cw = np.cumsum(plan.weight[home_idx])
        base = float(home_cw[-1]) if home_cw.size else 0.0
        maturity = min(1.0, 2.0 * base / expected) if expected > 0 else 0.0
        at_home = home_draw[rows] < HOME_STORE_SHARE * maturity
        for sub, cand, cw in ((rows[at_home], home_idx, home_cw), (rows[~at_home], pool.index, pool.cum)):
            if not sub.size:
                continue
            if cand.size == 0 or cw[-1] <= 0:
                identified[sub] = False
                continue
            pick = cand[np.minimum(np.searchsorted(cw, u_pick[sub] * cw[-1], side="right"), cand.size - 1)]
            customer[sub] = g["id"][pick]
            is_business[sub] = g["type"][pick] == cust.BUSINESS
            g["last_buy"][pick] = ctx.ordinal  # every block writes the same value
    return customer, is_business


def _draw(ctx: Context, plan: _Day, part: slice) -> _Block | None:
    """Receipts and lines of a block of stores, cut to the stock on hand. Runs in a thread: reads
    the shared state, changes nothing in it but the last purchase day of its customers."""
    from brick_and_batch.sim import inventory as inv

    net, cat = ctx.world.network, ctx.world.catalog
    stores = plan.stores[part]
    # one random stream per store: what a store draws never depends on other stores
    streams = Streams(ctx.seed, "pos", net.warehouse_id[stores], ctx.ordinal)
    counts = streams.per_key().poisson(plan.rate[part], stores.size)
    rs = streams.sized(counts)  # receipt-level draws (receipts grouped by store)
    n = int(counts.sum())
    if n == 0:
        return None
    s_idx = np.repeat(np.arange(stores.size), counts)  # position in stores

    # time of sale: half uniform, half triangular around 60% of the opening window
    open_s, close_s = plan.open_s[part][s_idx], plan.close_s[part][s_idx]
    u = rs.uniform(n)
    tri = (rs.uniform(n) + rs.uniform(n)) / 2 * 1.2
    tri = np.where(tri < 1.0, tri, 2.0 - tri)  # fold the tail back instead of piling it up at closing
    frac = np.where(rs.bernoulli(0.5, n), u, np.minimum(tri, 0.999))
    secs = (open_s + frac * (close_s - open_s - 60)).astype(np.int64)
    secs = secs[np.lexsort((secs, s_idx))]  # everything else is the same for all receipts of a store
    wh = stores[s_idx]

    identified = ~rs.bernoulli(ANONYMOUS_SHARE, n)
    customer, is_business = _pick_customers(ctx, plan, stores, s_idx, identified, rs)

    # baskets
    n_lines = np.where(is_business, rs.geometric(0.24, n), rs.geometric(0.46, n))
    n_lines = np.minimum(n_lines, 40)
    total_lines = int(n_lines.sum())
    t_of_line = np.repeat(np.arange(n), n_lines)
    line_no = np.arange(total_lines) - np.repeat(np.cumsum(n_lines) - n_lines, n_lines) + 1
    line_business = is_business[t_of_line]
    rl = streams.sized(np.bincount(s_idx[t_of_line], minlength=stores.size))  # line-level draws
    up = rl.uniform(total_lines)
    prod = np.empty(total_lines, dtype=np.int64)
    for m, cum in ((line_business, plan.cum_business), (~line_business, plan.cum_private)):
        prod[m] = np.searchsorted(cum, up[m] * cum[-1], side="right")
    prod = np.minimum(prod, cat.size - 1)
    qty = _quantities(rl, cat.uom_array[prod], line_business)

    # stock: lines are served in time order until the store runs out (no lost-sales records)
    allowed, pair = inv.cut_to_stock(ctx, wh[t_of_line], prod, qty, secs[t_of_line] * 64 + line_no)
    keep_line = allowed > 0
    lines_left = np.bincount(t_of_line[keep_line], minlength=n)
    keep = lines_left > 0
    if not keep.any():
        return None
    txn_map = np.cumsum(keep) - 1
    return _Block(
        streams=streams,
        n_stores=stores.size,
        s_idx=s_idx[keep],
        wh=wh[keep],
        company=net.company[wh[keep]],
        secs=secs[keep],
        close_s=close_s[keep],
        customer=customer[keep],
        identified=identified[keep],
        is_business=is_business[keep],
        n_lines=lines_left[keep],
        t_of_line=txn_map[t_of_line[keep_line]],
        prod=prod[keep_line],
        qty=allowed[keep_line],
        pair=pair[keep_line],
    )


def _price(ctx: Context, plan: _Day, b: _Block) -> _Block:
    """Receipt numbers, prices, VAT, sync times and the receipt and line rows of a block."""
    world, day = ctx.world, ctx.day
    net, cat = world.network, world.catalog
    n, total_lines = b.wh.size, b.prod.size
    t_of_line, prod, qty = b.t_of_line, b.prod, b.qty
    line_no = np.arange(total_lines) - np.repeat(np.cumsum(b.n_lines) - b.n_lines, b.n_lines) + 1

    # registers and receipt numbers (sequence per store, register and day in time order)
    rs = b.streams.sized(np.bincount(b.s_idx, minlength=b.n_stores))  # draws for the receipts kept
    register = 1 + rs.integers(0, np.maximum(net.registers[b.wh], 1), n)
    key = (b.s_idx.astype(np.int64) << 8) | register
    order = np.lexsort((b.secs, key))
    seq = np.empty(n, dtype=np.int64)
    sk = key[order]
    starts = np.r_[0, np.nonzero(np.diff(sk))[0] + 1]
    seq[order] = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n])) + 1
    b.receipt = receipt_numbers(net.code, b.wh, register, day, seq)

    line_company, line_store = b.company[t_of_line], b.wh[t_of_line]
    price, vat_rate, pct, promo = (np.zeros(total_lines, dtype=np.int64) for _ in range(4))
    for c in np.unique(line_company):
        m = line_company == c
        p_price, p_vat, p_pct, p_id = plan.prices[int(c)]
        sold_products = prod[m]
        price[m] = p_price[sold_products] * 100
        vat_rate[m] = p_vat[sold_products]
        pct[m] = p_pct[sold_products]
        promo[m] = p_id[sold_products]
    closing_in = net.closed[line_store] - ctx.ordinal
    use_clear = (closing_in <= CLEARANCE_DAYS) & (closing_in > 0) & (pct < CLEARANCE_PERCENT)
    pct = np.where(use_clear, CLEARANCE_PERCENT, pct)
    promo = np.where(use_clear, 0, promo)
    gross = line_amount(price, qty)
    discount = percent_of(gross, pct)
    amount = gross - discount
    _, vat = vat_from_gross(amount, vat_rate)
    total = np.bincount(t_of_line, weights=amount, minlength=n).astype(np.int64)
    total_vat = np.bincount(t_of_line, weights=vat, minlength=n).astype(np.int64)
    total_disc = np.bincount(t_of_line, weights=discount, minlength=n).astype(np.int64)

    # sync batch after closing time: 30-150 minutes after close (per store-day)
    store_key = net.warehouse_id[b.wh]
    batch_delay = (30 + (np.asarray(store_key % 121))) * 60
    created = local_instant(np.full(n, ctx.ordinal), b.close_s + batch_delay) + seq * US_PER_SECOND // 10
    # about 2% of store-days reach the ERP 1-3 days late (outbox); created_on = actual sync time
    late = keyed_unit(ctx.seed, "pos.late", store_key, ctx.ordinal) < LATE_SHARE
    delay = 1 + keyed_int(ctx.seed, "pos.late.days", 0, 3, store_key, ctx.ordinal)
    release = ctx.ordinal + np.where(late, delay, 0)
    created = created + np.where(late, delay, 0) * US_PER_DAY

    b.out = DayOutput(convert=ctx.out.convert)
    _hold(
        ctx,
        b,
        "erp.pos_transaction",
        {
            "pos_transaction_id": b.ids,
            "receipt_number": b.receipt,
            "store_id": store_key,
            "register_number": register,
            "transaction_type": "SALE",
            "customer_id": Masked(b.customer, ~b.identified),
            "business_date": np.full(n, ctx.ordinal),
            "transaction_at": local_instant(np.full(n, ctx.ordinal), b.secs),
            "currency_code": _CURRENCY.take(pa.array(b.company)),
            "total_amount": total,
            "vat_amount": total_vat,
            "discount_amount": total_disc,
            "line_count": b.n_lines,
            "created_on": created,
            "modified_on": created,
        },
        release,
    )
    _hold(
        ctx,
        b,
        "erp.pos_transaction_line",
        {
            "pos_transaction_line_id": b.line_ids,
            "pos_transaction_id": b.ids[t_of_line],
            "line_number": line_no,
            "product_id": cat.product_id[prod],
            "quantity": qty,
            "unit_price": price,
            "discount_amount": discount,
            "line_amount": amount,
            "vat_rate": vat_rate,
            "vat_amount": vat,
            "promotion_id": Masked(promo, promo == 0),
            "created_on": created[t_of_line],
            "modified_on": created[t_of_line],
        },
        release[t_of_line],
    )

    # payment method (paying on account is decided later, it needs the customer's credit)
    cash = np.array([0.0, *(CASH_SHARE[c] for c in COUNTRY_CODES)])[b.company]
    mobile = np.array([0.0, *(MOBILE_SHARE[c] for c in COUNTRY_CODES)])[b.company]
    pu = rs.uniform(n)
    b.method = np.where(pu < cash, CASH, np.where(pu < cash + mobile, MOBILE, CARD))
    b.u_account = rs.uniform(n)
    b.price, b.vat_rate, b.pct, b.amount = price, vat_rate, pct, amount
    b.total, b.created, b.release, b.late = total, created, release, late
    return b


def _hold(ctx: Context, b: _Block, table: str, columns: dict, release: np.ndarray) -> None:
    held = outbox.split(ctx.ordinal, b.out, table, columns, release)
    if held is not None:
        b.held.append((table, held))


def daily(ctx: Context) -> None:
    """The store day. Blocks of stores are drawn and priced independently (in parallel threads);
    ids, stock, invoices and planned returns are booked in store order, so the result does not
    depend on the blocks or the number of threads."""
    from brick_and_batch.sim import billing

    plan = _prepare(ctx)
    if plan is None:
        return
    drawn = ctx.map(lambda part: _draw(ctx, plan, part), _store_blocks(plan.rate))
    blocks = [b for b in drawn if b is not None]
    if not blocks:
        return
    counters = ctx.state.counters
    for b in blocks:
        b.ids = allocate_ids_by_company(counters, "pos_transaction", b.company)
        b.line_ids = allocate_ids_by_company(counters, "pos_transaction_line", b.company[b.t_of_line])
    ctx.map(lambda b: _price(ctx, plan, b), blocks)
    for b in blocks:
        _book_stock(ctx, b)
    for b in blocks:
        ctx.out.extend(b.out)
        for table, held in b.held:
            outbox.keep(ctx.state, table, held)

    def joined(name: str) -> np.ndarray:
        return np.concatenate([getattr(b, name) for b in blocks])

    offsets = np.cumsum([0, *(b.wh.size for b in blocks)])
    t_of_line = np.concatenate([b.t_of_line + o for b, o in zip(blocks, offsets.tolist())])
    ids, wh, company, customer = joined("ids"), joined("wh"), joined("company"), joined("customer")
    identified, is_business, method = joined("identified"), joined("is_business"), joined("method")
    prod, qty, vat_rate = joined("prod"), joined("qty"), joined("vat_rate")
    created, release, total = joined("created"), joined("release"), joined("total")
    n = ids.size

    # business customers with a credit account (not blocked) pay on account 40% of the time
    if is_business.any():
        cg = ctx.state.group(cust.GROUP)
        ci = billing._customer_index(ctx, customer)
        safe = np.maximum(ci, 0)
        credit_ok = is_business & (ci >= 0) & (cg["credit"][safe] >= 0) & ~cg["blocked"][safe]
        on_account = credit_ok & (joined("u_account") < ON_ACCOUNT_SHARE) & ~joined("late")
        method = np.where(on_account, ON_ACCOUNT, method)
        acc = np.nonzero(on_account)[0]
        if acc.size:
            lmask = on_account[t_of_line]
            remap = np.full(n, -1)
            remap[acc] = np.arange(acc.size)
            billing.invoice_pos(
                ctx,
                ids[acc],
                company[acc],
                customer[acc],
                remap[t_of_line[lmask]],
                prod[lmask],
                qty[lmask],
                joined("amount")[lmask],
                vat_rate[lmask],
                created[acc] + 3600 * US_PER_SECOND,
            )
    ctx.scratch["pos_sales"] = {
        "ids": ids,
        "customer": customer,
        "identified": identified,
        "total": total,
        "company": company,
        "receipt": pa.concat_arrays([b.receipt for b in blocks]),
        "store": np.array(ctx.world.network.code)[wh],
        "slot": wh,
        "release": release,
    }
    _plan_returns(
        ctx,
        ids,
        wh,
        company,
        customer,
        identified,
        method,
        t_of_line,
        prod,
        qty,
        joined("price"),
        joined("pct"),
        vat_rate,
    )
    outbox.hold(
        ctx,
        "erp.pos_payment",
        {
            "pos_payment_id": allocate_ids_by_company(counters, "pos_payment", company),
            "pos_transaction_id": ids,
            "payment_method": _METHODS.take(pa.array(method)),
            "amount": total,
            "created_on": created,
            "modified_on": created,
        },
        release,
    )


def _book_stock(ctx: Context, b: _Block) -> None:
    """The stock movements of a store day travel with its receipts: a late day's movements reach
    the ERP with its batch (movement date = business date, created_on = the sync time)."""
    from brick_and_batch.sim import inventory as inv

    pairs, inverse = np.unique(b.pair, return_inverse=True)
    sold = np.bincount(inverse, weights=b.qty).astype(np.int64)
    batch_ts = np.zeros(pairs.size, np.int64)
    np.maximum.at(batch_ts, inverse, b.created[b.t_of_line])
    release = np.zeros(pairs.size, np.int64)
    release[inverse] = b.release[b.t_of_line]
    now = release <= ctx.ordinal
    inv.move(ctx, pairs[now], -sold[now], "SALE", batch_ts[now] + US_PER_SECOND, "POS", None)
    if not now.all():
        _hold_sales(ctx, pairs[~now], sold[~now], batch_ts[~now] + US_PER_SECOND, release[~now])


def _hold_sales(
    ctx: Context, pairs: np.ndarray, sold: np.ndarray, created: np.ndarray, release: np.ndarray
) -> None:
    """Sales of a store day that syncs late: the goods leave the shelf today, the SALE movements
    wait in the outbox for the batch (valued at today's standard cost)."""
    from brick_and_batch.sim import inventory as inv
    from brick_and_batch.sim.costs import standard_cost

    g = inv.group(ctx)
    np.add.at(g["on_hand"], pairs, -sold)
    k = g["key"][pairs]
    slots, prods = inv.slot_of(k), inv.product_of(k)
    net = ctx.world.network
    company = net.company[slots]
    unit_cost = np.zeros(k.size, np.int64)
    for c in np.unique(company):
        m = company == c
        unit_cost[m] = standard_cost(ctx.state, int(c))[prods[m]]
    outbox.hold(
        ctx,
        "erp.stock_movement",
        {
            "stock_movement_id": allocate_ids_by_company(ctx.state.counters, "stock_movement", company),
            "warehouse_id": net.warehouse_id[slots],
            "product_id": ctx.world.catalog.product_id[prods],
            "movement_type": "SALE",
            "movement_date": np.full(k.size, ctx.ordinal),
            "quantity": -sold,
            "unit_cost": unit_cost,
            "reference_type": "POS",
            "created_on": created,
            "modified_on": created,
        },
        release,
    )


def _plan_returns(
    ctx, ids, wh, company, customer, identified, method, t_of_line, prod, qty, price, pct, vat_rate
) -> None:
    """About 3% of receipts come back within 30 days with one line (all or one unit)."""
    from brick_and_batch.core.rng import keyed_int, keyed_unit

    back = (keyed_unit(ctx.seed, "pos.return", ids) < RETURN_SHARE) & (method != ON_ACCOUNT)
    if not back.any():
        return
    # first line of each returning receipt
    first_line = np.r_[0, np.nonzero(np.diff(t_of_line))[0] + 1]
    sel = np.nonzero(back)[0]
    li = first_line[sel]
    q = qty[li]
    units = np.maximum(q // 1000, 1)
    q = np.where((keyed_unit(ctx.seed, "pos.return.qty", ids[sel]) < 0.4) & (units > 1), 1000, q)
    day = ctx.ordinal + keyed_int(ctx.seed, "pos.return.day", 1, 31, ids[sel])
    g = ctx.state.group(RETURNS)
    if not g:
        z = np.zeros(0, np.int64)
        ctx.state.set_group(
            RETURNS,
            {
                k: z
                for k in (
                    "orig",
                    "slot",
                    "company",
                    "customer",
                    "product",
                    "qty",
                    "price",
                    "pct",
                    "vat_rate",
                    "cash",
                    "day",
                )
            },
        )
    ctx.state.append_rows(
        RETURNS,
        {
            "orig": ids[sel],
            "slot": wh[sel].astype(np.int64),
            "company": company[sel].astype(np.int64),
            "customer": np.where(identified[sel], customer[sel], 0),
            "product": prod[li].astype(np.int64),
            "qty": q,
            "price": price[li],
            "pct": pct[li],
            "vat_rate": vat_rate[li],
            "cash": (method[sel] == CASH).astype(np.int64),
            "day": day.astype(np.int64),
        },
    )


def returns(ctx: Context) -> None:
    """Store returns referencing the original receipt: negative lines, refund, stock back (10% scrapped)."""
    from brick_and_batch.core.rng import keyed_unit
    from brick_and_batch.sim import inventory as inv

    g = ctx.state.group(RETURNS)
    if not g or not g["orig"].size:
        return
    world, day, d = ctx.world, ctx.day, ctx.ordinal
    net, cat = world.network, world.catalog
    due = g["day"] <= d
    open_today = (
        np.array([opening_hours(net.country[int(s)], day) is not None for s in g["slot"]])
        & net.open_mask(d)[g["slot"]]
    )
    idx = np.nonzero(due & open_today)[0]
    stale = due & (g["day"] < d - 7)  # store stayed closed: the customer gave up
    if idx.size:
        slot, company = g["slot"][idx], g["company"][idx]
        hours = np.array([opening_hours(net.country[int(s)], day) for s in slot])
        secs = hours[:, 0] + keyed_int_(
            ctx, "pos.return.time", hours[:, 1] - hours[:, 0] - 60, g["orig"][idx]
        )
        at = local_instant(np.full(idx.size, d), secs)
        r_ids = allocate_ids_by_company(ctx.state.counters, "pos_transaction", company)
        # returns are booked on the service desk register, numbered per store and day
        by_store = np.lexsort((g["orig"][idx], slot))
        seq = np.empty(idx.size, np.int64)
        ss = slot[by_store]
        starts = np.r_[0, np.nonzero(np.diff(ss))[0] + 1]
        seq[by_store] = np.arange(idx.size) - np.repeat(starts, np.diff(np.r_[starts, idx.size])) + 1
        receipt = receipt_numbers(net.code, slot, np.full(idx.size, RETURN_REGISTER), day, seq)
        gross = line_amount(g["price"][idx], g["qty"][idx])
        amount = gross - percent_of(gross, g["pct"][idx])
        _, vat = vat_from_gross(amount, g["vat_rate"][idx])
        close = hours[:, 1]
        created = (
            local_instant(np.full(idx.size, d), close + (30 + net.warehouse_id[slot] % 121) * 60)
            + seq * US_PER_SECOND // 10
        )
        cust_id = g["customer"][idx]
        ctx.out.add_rows(
            "erp.pos_transaction",
            {
                "pos_transaction_id": r_ids,
                "receipt_number": receipt,
                "store_id": net.warehouse_id[slot],
                "register_number": np.full(idx.size, RETURN_REGISTER),
                "transaction_type": "RETURN",
                "customer_id": Masked(cust_id, cust_id == 0),
                "business_date": np.full(idx.size, d),
                "transaction_at": at,
                "currency_code": [COUNTRIES[COUNTRY_CODES[int(c) - 1]].currency for c in company],
                "total_amount": -amount,
                "vat_amount": -vat,
                "discount_amount": -(gross - amount),
                "line_count": np.ones(idx.size, np.int64),
                "original_pos_transaction_id": g["orig"][idx],
                "created_on": created,
                "modified_on": created,
            },
        )
        ctx.out.add_rows(
            "erp.pos_transaction_line",
            {
                "pos_transaction_line_id": allocate_ids_by_company(
                    ctx.state.counters, "pos_transaction_line", company
                ),
                "pos_transaction_id": r_ids,
                "line_number": np.ones(idx.size, np.int64),
                "product_id": cat.product_id[g["product"][idx]],
                "quantity": -g["qty"][idx],
                "unit_price": g["price"][idx],
                "discount_amount": -(gross - amount),
                "line_amount": -amount,
                "vat_rate": g["vat_rate"][idx],
                "vat_amount": -vat,
                "created_on": created,
                "modified_on": created,
            },
        )
        ctx.out.add_rows(
            "erp.pos_payment",
            {
                "pos_payment_id": allocate_ids_by_company(ctx.state.counters, "pos_payment", company),
                "pos_transaction_id": r_ids,
                "payment_method": np.where(g["cash"][idx] == 1, "CASH", "CARD").tolist(),
                "amount": -amount,
                "created_on": created,
                "modified_on": created,
            },
        )
        pair = inv.lookup(ctx, inv.keys(slot, g["product"][idx]))
        ok = pair >= 0
        inv.move(ctx, pair[ok], g["qty"][idx][ok], "CUSTOMER_RETURN", created[ok], "POS", None)
        scrap = ok & (keyed_unit(ctx.seed, "pos.return.scrap", r_ids) < 0.10)
        inv.move(
            ctx, pair[scrap], -g["qty"][idx][scrap], "WRITE_OFF", created[scrap] + US_PER_SECOND, "POS", None
        )
        ctx.scratch.setdefault("pos_returns", []).append((company, -amount, -vat))
    done = np.zeros(g["orig"].size, bool)
    done[idx] = True
    done |= stale
    if done.any():
        ctx.state.set_group(RETURNS, {k: v[~done] for k, v in g.items()})


def keyed_int_(ctx: Context, name: str, span: np.ndarray, keys: np.ndarray) -> np.ndarray:
    from brick_and_batch.core.rng import keyed_unit

    return np.floor(keyed_unit(ctx.seed, name, keys) * np.maximum(span, 1)).astype(np.int64)
