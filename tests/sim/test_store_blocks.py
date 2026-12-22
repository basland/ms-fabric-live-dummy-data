"""The store day runs in blocks of stores, in threads: neither may change the generated data."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.runner import partitions
from brick_and_batch.runner.runner import Buffer
from brick_and_batch.runner.slices import MAX_THREADS, assign, assign_threads
from brick_and_batch.schema import TABLES
from brick_and_batch.sim import pos
from brick_and_batch.sim.finance import _sum_by
from brick_and_batch.sim.simulation import BrickAndBatchSimulation
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG

DAYS = 20  # long enough for late store days, returns and invoices on account


def _simulate(threads: int):
    cfg = MINI_CFG.replace(scale_factor=1)
    sim = BrickAndBatchSimulation(cfg, MINI)
    sim.threads = threads
    state = sim.initial_state()
    rows: dict[str, list[pa.Table]] = {}
    for i in range(DAYS):
        day = cfg.history_start_date + dt.timedelta(days=i)
        partitions.mark(state, day)
        buf = Buffer()
        buf.add(TABLES, sim.simulate_day(state, day), partitions.MonthLookup(state))
        for kind, parts in (("rows", buf.rows), ("patches", buf.patches)):
            for name, tables in parts.items():
                rows.setdefault(f"{kind}:{name}", []).extend(tables)
    return {k: pa.concat_tables(v).combine_chunks() for k, v in rows.items()}, state


@pytest.fixture(scope="module")
def one_block():
    return _simulate(threads=1)


@pytest.mark.parametrize("block_receipts,threads", [(1, 4), (150, 1), (150, 3)])
def test_blocks_and_threads_do_not_change_the_data(one_block, monkeypatch, block_receipts, threads):
    monkeypatch.setattr(pos, "BLOCK_RECEIPTS", block_receipts)
    rows, state = _simulate(threads)
    expected, expected_state = one_block
    assert rows.keys() == expected.keys()
    # row order too: ids, numbers and the state depend on it
    assert [k for k in rows if not rows[k].equals(expected[k])] == []
    assert state.counters.to_dict() == expected_state.counters.to_dict()
    assert state.groups.keys() == expected_state.groups.keys()
    for name, group in state.groups.items():
        for column, values in group.items():
            assert np.array_equal(values, expected_state.groups[name][column]), (name, column)


def test_the_run_covers_late_store_days_and_returns(one_block):
    sales = one_block[0]["rows:erp.pos_transaction"]
    created = sales.column("created_on").cast(pa.date32()).cast(pa.int32()).to_numpy()
    assert (created > sales.column("business_date").cast(pa.int32()).to_numpy()).any()
    assert "RETURN" in sales.column("transaction_type").unique().to_pylist()


def test_store_blocks_cover_every_store_once():
    rate = np.array([10.0, 60_000.0, 5.0, 5.0, 39_990.0, 1.0])
    blocks = pos._store_blocks(rate)
    assert [i for b in blocks for i in range(b.start, b.stop)] == list(range(rate.size))
    assert blocks == [slice(0, 1), slice(1, 2), slice(2, 5), slice(5, 6)]


@pytest.mark.parametrize("cores", [1, 8, 10, 16, 64])
def test_spare_cores_go_to_the_busiest_workers(cores):
    groups = assign(8)
    threads = assign_threads(groups, cores)
    assert min(threads) >= 1 and max(threads) <= MAX_THREADS
    assert sum(threads) == min(max(cores, len(groups)), MAX_THREADS * len(groups))
    assert threads[groups.index((3,))] == max(threads)  # Germany is the largest company


@pytest.mark.parametrize("spread", [3, 10**12])
def test_sum_by_groups_exactly(spread):
    rng = np.random.default_rng(1)
    a, b = rng.integers(-spread, spread, 500), rng.integers(0, 4, 500)
    v = rng.integers(-(2**55), 2**55, 500)
    (ka, kb), (total,) = _sum_by([a, b], [v])
    expected: dict[tuple[int, int], int] = {}
    for key, value in zip(zip(a.tolist(), b.tolist()), v.tolist()):
        expected[key] = expected.get(key, 0) + value
    assert list(zip(ka.tolist(), kb.tolist())) == sorted(expected)
    assert total.tolist() == [expected[k] for k in sorted(expected)]
