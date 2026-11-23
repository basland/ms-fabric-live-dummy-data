"""Companies are independent slices: changing one company's activity never changes another company's
data. This is what lets companies (and later stores) be simulated in parallel without changing the
generated data."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.core.ids import ID_BLOCK
from brick_and_batch.runner import partitions
from brick_and_batch.runner.runner import Buffer
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG

DAYS = 24


def _rows_by_company(boost: float | None) -> dict[str, dict[int, pa.Table]]:
    cfg = MINI_CFG.replace(history_start_date=dt.date(2025, 12, 1), scale_factor=1, dirty_data_rate=0.05)
    sim = BrickAndBatchSimulation(cfg, MINI)
    if boost is not None:  # much more traffic in the last company (SE)
        net = sim.world.network
        net.traffic[net.company == 8] *= boost
    state = sim.initial_state()
    out: dict[str, list[pa.Table]] = {}
    day = cfg.history_start_date
    for _ in range(DAYS):
        partitions.mark(state, day)
        buf = Buffer()
        buf.add(TABLES, sim.simulate_day(state, day), partitions.MonthLookup(state))
        for name, parts in buf.rows.items():
            data = sim.publish(TABLES[name], pa.concat_tables(parts), patch=False)
            out.setdefault(name, []).append(data.cast(TABLES[name].arrow_schema))
        for name, parts in buf.patches.items():
            data = sim.publish(TABLES[name], pa.concat_tables(parts), patch=True)
            out.setdefault(f"{name}:patch", []).append(data.cast(TABLES[name].patch_schema))
        day += dt.timedelta(days=1)
    by: dict[str, dict[int, pa.Table]] = {}
    for name, parts in out.items():
        t = pa.concat_tables(parts)
        table = TABLES[name.split(":")[0]]
        pk = t.column(table.primary_key).to_numpy().astype(np.int64)
        comp = pk // ID_BLOCK
        by[name] = {}
        for c in (1, 3, 8):
            sel = t.filter(pa.array(comp == c))
            order = np.argsort(sel.column(table.primary_key).to_numpy(), kind="stable")
            by[name][c] = sel.take(pa.array(order))
    return by


@pytest.fixture(scope="module")
def runs():
    return _rows_by_company(None), _rows_by_company(1.8)


def test_other_companies_unchanged(runs):
    base, boosted = runs
    checked = 0
    diffs = []
    for name in base:
        for c in (1, 3):
            a, b = base[name].get(c), boosted[name].get(c)
            if a is None or not a.num_rows:
                continue
            if not a.equals(b):
                diffs.append(f"{name}[{c}] rows {a.num_rows}/{b.num_rows}")
            checked += 1
    assert not diffs, diffs
    assert checked > 20


def test_boost_had_an_effect(runs):
    base, boosted = runs
    assert boosted["erp.pos_transaction"][8].num_rows > 1.3 * base["erp.pos_transaction"][8].num_rows
