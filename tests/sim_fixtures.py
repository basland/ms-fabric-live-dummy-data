import datetime as dt

import pytest
from deltalake import DeltaTable

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.runner.runner import run
from brick_and_batch.sim.simulation import factory
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.world.world import MINI

MINI_CFG = GeneratorConfig(
    seed=42, scale_factor=0.3, history_start_date=dt.date(2025, 12, 1), dirty_data_rate=0
)
MINI_UNTIL = dt.date(2026, 3, 31)


class Lakehouse:
    def __init__(self, root):
        self.root = root

    def table(self, name: str):
        schema, t = name.split(".")
        return DeltaTable(str(self.root / "Tables" / schema / t)).to_pyarrow_table()


@pytest.fixture(scope="session")
def mini_lakehouse(tmp_path_factory):
    root = tmp_path_factory.mktemp("mini")
    run(LocalTarget(root), MINI_CFG, until=MINI_UNTIL, simulation_factory=factory(MINI), log=lambda m: None)
    return Lakehouse(root)
