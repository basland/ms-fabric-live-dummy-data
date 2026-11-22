"""The Brick & Batch simulation: one call per business day."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.core.clock import US_PER_HOUR
from brick_and_batch.core.ids import ID_BLOCK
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
from brick_and_batch.world.world import FULL, World, WorldSpec


class BrickAndBatchSimulation:
    def __init__(self, config: GeneratorConfig, spec: WorldSpec = FULL) -> None:
        self.config = config
        self.world = World(config, spec)
        self.tables: list[Table] = list(TABLES.values())
        self._dup_parent: set[int] = set()

    def initial_state(self) -> State:
        state = State()
        customers.init_customers(self.world, state, state.counters)
        return state

    def simulate_day(self, state: State, day: dt.date) -> DayOutput:
        out = DayOutput()
        ctx = Context(self.world, state, day, out)
        outbox.release(ctx)
        reference.emit_reference(ctx)
        master.emit_master(ctx)
        finance.emit_reference(ctx)
        master.emit_lifecycle(ctx)
        master.emit_closures(ctx)
        customers.emit_initial(ctx)
        customers.daily(ctx)
        fx.daily(ctx)
        prices.daily(ctx)
        costs.daily(ctx)
        promotions.daily(ctx)
        # morning: assortment, transfers, deliveries, counts
        inventory.maintain_pairs(ctx)
        counts.daily(ctx)
        replenishment.ship_and_receive(ctx)
        purchasing.receive(ctx)
        orders.fulfil(ctx)
        orders.returns(ctx)
        # day: store sales, store returns and webshop orders
        pos.daily(ctx)
        pos.returns(ctx)
        orders.intake(ctx)
        loyalty.collect(ctx)
        loyalty.claims(ctx)
        # CRM
        crm.sync_accounts(ctx)
        crm.leads(ctx)
        crm.opportunities(ctx)
        projects.daily(ctx)
        crm.activities(ctx)
        loyalty.enroll(ctx)
        loyalty.nightly(ctx)
        # evening: store review, purchase orders, supplier invoices, payment run
        replenishment.review(ctx)
        purchasing.order(ctx)
        purchasing.invoices(ctx)
        purchasing.payment_run(ctx)
        billing.daily(ctx)
        inventory.end_of_day(ctx)
        finance.post_day(ctx)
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
                numbers = [f"C{int(c)}{int(q) + 5_000_000:07d}" for c, q in zip(comp, seq)]
                dups = dups.set_column(
                    dups.column_names.index("customer_number"),
                    "customer_number",
                    pa.array(numbers, pa.string()),
                )
            if name == "crm.account" and dups.num_rows:
                numbers = [f"ACC-{int(q) % 500_000 + 500_000:06d}" for q in pk[mask] % ID_BLOCK]
                dups = dups.set_column(
                    dups.column_names.index("account_number"),
                    "account_number",
                    pa.array(numbers, pa.string()),
                )
        else:
            return data
        return pa.concat_tables([data, dups.cast(data.schema)]) if dups.num_rows else data


def factory(spec: WorldSpec):
    """Simulation factory for a given world size (tests use MINI)."""

    def make(config: GeneratorConfig) -> BrickAndBatchSimulation:
        return BrickAndBatchSimulation(config, spec)

    return make
