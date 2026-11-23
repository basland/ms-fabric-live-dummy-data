"""The customer base is capped per company (a share of the population); receipts keep scaling."""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.runner import partitions
from brick_and_batch.sim import customers as cust
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG


def test_cap_and_headroom():
    assert cust.customer_cap(3) == int(84.4e6 * cust.CAP_SHARE)
    assert cust.headroom(0, 100) == 1.0 and cust.headroom(50, 100) == 1.0
    assert cust.headroom(75, 100) == 0.5 and cust.headroom(100, 100) == 0.0 and cust.headroom(120, 100) == 0.0


def test_base_stays_below_a_small_cap(monkeypatch):
    # a tiny population makes the cap bind on the small world
    monkeypatch.setattr(cust, "POPULATION_MILLIONS", {k: 0.002 for k in cust.POPULATION_MILLIONS})
    cfg = MINI_CFG.replace(history_start_date=dt.date(2025, 12, 1), scale_factor=5)
    sim = BrickAndBatchSimulation(cfg, MINI)
    state = sim.initial_state()
    day, receipts = cfg.history_start_date, 0
    for _ in range(60):
        partitions.mark(state, day)
        out = sim.simulate_day(state, day)
        receipts += sum(len(p["pos_transaction_id"]) for p in out.rows.get("erp.pos_transaction", []))
        day += dt.timedelta(days=1)
    sizes = cust.company_sizes(state)
    caps = np.array([0] + [cust.customer_cap(c) for c in range(1, 9)])
    assert np.all(sizes[1:] <= caps[1:]), (sizes, caps)
    assert receipts > 10 * sizes.sum()  # many visits per customer once capped
