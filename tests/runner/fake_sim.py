"""A tiny deterministic simulation for runner tests (no world needed)."""

from __future__ import annotations

import datetime as dt

import numpy as np

from brick_and_batch.core.clock import date_to_us
from brick_and_batch.core.ids import allocate_ids
from brick_and_batch.core.rng import Stream
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.frame import DayOutput
from brick_and_batch.sim.state import State

W = TABLES["erp.warehouse"]
C = TABLES["erp.code_list"]


class FakeSimulation:
    def __init__(self, config):
        self.config = config
        self.tables = [C, W]

    def initial_state(self) -> State:
        s = State()
        s.set_group("wh", {"id": np.zeros(0, np.int64), "closed": np.zeros(0, bool)})
        return s

    def publish(self, table, data, *, patch):
        return data

    def simulate_day(self, state: State, day: dt.date) -> DayOutput:
        out = DayOutput()
        rs = Stream(self.config.seed, "fake", day.toordinal())
        n = int(rs.poisson(3.0, 1)[0])
        ts = date_to_us(day) + 8 * 3600 * 1_000_000
        if n:
            ids = allocate_ids(state.counters, "warehouse", 1, n)
            out.add_rows(
                "erp.warehouse",
                {
                    "warehouse_id": ids,
                    "company_id": np.full(n, 1),
                    "warehouse_code": [f"NL{int(i) % 1000:03d}" for i in ids],
                    "name": [f"wh {day}" for _ in ids],
                    "warehouse_type": ["STORE"] * n,
                    "country_code": ["NL"] * n,
                    "opened_on": np.full(n, day.toordinal()),
                    "sales_area_m2": rs.integers(1000, 9000, n),
                    "created_on": np.full(n, ts),
                    "modified_on": np.full(n, ts),
                },
            )
            state.append_rows("wh", {"id": ids, "closed": np.zeros(n, bool)})
        if day.day == 1:
            k = state.counters.take("code", 1)
            out.add_rows(
                "erp.code_list",
                {
                    "code_list_id": k,
                    "list_name": ["x"],
                    "code": [str(day)],
                    "description": ["d"],
                    "sort_order": np.array([1]),
                    "created_on": np.array([ts]),
                    "modified_on": np.array([ts]),
                },
            )
        g = state.group("wh")
        open_idx = np.nonzero(~g["closed"])[0]
        if open_idx.size and rs.bernoulli(0.3, 1)[0]:
            pick = open_idx[rs.integers(0, open_idx.size, 1)]
            g["closed"][pick] = True
            out.add_patches(
                "erp.warehouse",
                {
                    "warehouse_id": g["id"][pick],
                    "closed_on": np.array([day.toordinal()]),
                    "modified_on": np.array([ts + 1]),
                    "is_deleted": np.array([False]),
                },
            )
        return out


def factory(config):
    return FakeSimulation(config)
