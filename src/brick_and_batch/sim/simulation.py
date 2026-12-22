"""The Brick & Batch simulation: one call per business day."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.core.clock import US_PER_HOUR
from brick_and_batch.core.ids import COMPANY_CODES, ID_BLOCK, duplicate_customer_number
from brick_and_batch.core.rng import keyed_u64
from brick_and_batch.publish import dirty
from brick_and_batch.schema import TABLES
from brick_and_batch.schema.registry import Table
from brick_and_batch.sim import (
    billing,
    costs,
    counts,
    crm,
    customers,
    finance,
    fx,
    inventory,
    loyalty,
    master,
    orders,
    outbox,
    pos,
    prices,
    projects,
    promotions,
    purchasing,
    reference,
    replenishment,
)
from brick_and_batch.sim.context import Context
from brick_and_batch.sim.frame import DayOutput
from brick_and_batch.sim.state import State
from brick_and_batch.world.network import FAR_FUTURE
from brick_and_batch.world.world import FULL, World, WorldSpec

# The business day in order: reference and master data, prices and costs; morning (assortment,
# counts, transfers, deliveries); day (store sales, returns, webshop orders, loyalty); CRM; evening
# (store review, purchase orders, supplier invoices, payment run, billing, end of day, ledger).
PROCESSES = (
    outbox.release,
    reference.emit_reference,
    master.emit_master,
    finance.emit_reference,
    master.emit_lifecycle,
    master.emit_closures,
    customers.emit_initial,
    customers.daily,
    fx.daily,
    prices.daily,
    costs.daily,
    promotions.daily,
    inventory.maintain_pairs,
    counts.daily,
    replenishment.ship_and_receive,
    purchasing.receive,
    orders.fulfil,
    orders.returns,
    pos.daily,
    pos.returns,
    orders.intake,
    loyalty.collect,
    loyalty.claims,
    crm.sync_accounts,
    crm.leads,
    crm.opportunities,
    projects.daily,
    crm.activities,
    loyalty.enroll,
    loyalty.nightly,
    replenishment.review,
    purchasing.order,
    purchasing.invoices,
    purchasing.payment_run,
    billing.daily,
    inventory.end_of_day,
    finance.post_day,
)
_LABELS = {p: f"{p.__module__.rsplit('.', 1)[-1]}.{p.__name__}" for p in PROCESSES}


class BrickAndBatchSimulation:
    def __init__(
        self, config: GeneratorConfig, spec: WorldSpec = FULL, companies: tuple[int, ...] | None = None
    ) -> None:
        """``companies`` restricts the simulation to a slice: only their stores and DCs open, so the
        work for other companies is skipped. Their rows are identical to a full simulation's,
        because companies never influence each other (tests/sim/test_slices.py)."""
        self.config = config
        self.spec = spec
        self.companies = companies
        self.world = World(config, spec)
        if companies is not None:
            # other companies' warehouses never open in this slice: no stores, no DCs, no stock
            net = self.world.network
            net.active = np.isin(net.company, np.asarray(companies))
            net.opened = np.where(net.active, net.opened, FAR_FUTURE)
            self.world.companies = tuple(companies)
        self.tables: list[Table] = list(TABLES.values())
        self._dup_parent: set[int] = set()
        self.process_seconds: dict[str, float] = {}  # cumulative seconds per process (run profile)
        self.threads = 1  # set by the runner: threads for work that is independent per store
        # set by the runner: turns a large part of the day's rows into an Arrow table right away
        self.convert: Callable[[str, dict], pa.Table] | None = None

    def initial_state(self) -> State:
        state = State()
        customers.init_customers(self.world, state, state.counters)
        return state

    def simulate_day(self, state: State, day: dt.date) -> DayOutput:
        self.world.check_day(day)
        out = DayOutput(convert=self.convert)
        ctx = Context(self.world, state, day, out, threads=self.threads)
        seconds = self.process_seconds
        for process in PROCESSES:
            t0 = time.perf_counter()
            process(ctx)
            label = _LABELS[process]
            seconds[label] = seconds.get(label, 0.0) + time.perf_counter() - t0
        return out

    def publish(self, table: Table, data: pa.Table, *, patch: bool) -> pa.Table:
        """Apply dirty data and duplicates (deterministic per row; identity at rate 0)."""
        rate = float(self.config.dirty_data_rate)
        if rate <= 0 or data.num_rows == 0:
            return data
        seed = self.config.seed
        data = dirty.apply(table, data, seed, rate)
        if patch:
            return data
        name = table.full_name
        pk = data.column(table.primary_key).to_numpy().astype(np.int64)
        delay = (1 + (keyed_u64(seed, "duplicate.delay", pk) % np.uint64(5)).astype(np.int64)) * US_PER_HOUR
        if name == "erp.pos_transaction":
            store = data.column("store_id").to_numpy().astype(np.int64)
            day = data.column("business_date").cast(pa.int32()).to_numpy().astype(np.int64)
            mask = dirty.duplicate_mask(table, pk, seed, rate, store * 100_000 + day)
            self._dup_parent = set(pk[mask].tolist())
            dups = dirty.make_duplicates(table, data, mask, seed, np.full(pk.size, 3 * US_PER_HOUR))
        elif name in ("erp.pos_transaction_line", "erp.pos_payment"):
            parent = data.column("pos_transaction_id").to_numpy().astype(np.int64)
            mask = (
                np.isin(parent, np.fromiter(self._dup_parent, dtype=np.int64))
                if self._dup_parent
                else np.zeros(pk.size, bool)
            )
            dups = dirty.make_duplicates(
                table,
                data,
                mask,
                seed,
                np.full(pk.size, 3 * US_PER_HOUR),
                {"pos_transaction_id": dirty.headroom},
            )
        elif name in dirty.DUPLICATE_SHARE:
            mask = dirty.duplicate_mask(table, pk, seed, rate)
            dups = dirty.make_duplicates(table, data, mask, seed, delay)
            if name == "erp.customer" and dups.num_rows:
                seq = pk[mask] % ID_BLOCK
                comp = pk[mask] // ID_BLOCK
                numbers = duplicate_customer_number(comp, seq)
                dups = dups.set_column(
                    dups.column_names.index("customer_number"),
                    "customer_number",
                    pa.array(numbers, pa.string()),
                )
            if name == "crm.account" and dups.num_rows:
                # duplicate accounts get numbers from a range regular accounts never use
                numbers = [
                    f"ACC-{COMPANY_CODES[int(c)]}-D{int(q):06d}"
                    for c, q in zip(pk[mask] // ID_BLOCK, pk[mask] % ID_BLOCK % 10**6)
                ]
                dups = dups.set_column(
                    dups.column_names.index("account_number"),
                    "account_number",
                    pa.array(numbers, pa.string()),
                )
        else:
            return data
        return pa.concat_tables([data, dups.cast(data.schema)]) if dups.num_rows else data


@dataclass(frozen=True)
class Factory:
    """Picklable simulation factory (worker processes build their own simulations)."""

    spec: WorldSpec = FULL

    def __call__(
        self, config: GeneratorConfig, companies: tuple[int, ...] | None = None
    ) -> BrickAndBatchSimulation:
        return BrickAndBatchSimulation(config, self.spec, companies)


def factory(spec: WorldSpec) -> Factory:
    """Simulation factory for a given world size (tests use MINI)."""
    return Factory(spec)
