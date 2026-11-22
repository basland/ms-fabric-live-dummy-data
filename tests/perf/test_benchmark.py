import datetime as dt
import time

import pytest

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.runner.runner import run
from brick_and_batch.storage.target import LocalTarget


@pytest.mark.slow
def test_sf1_one_year_under_three_minutes(tmp_path):
    cfg = GeneratorConfig(
        seed=42, scale_factor=1, history_start_date=dt.date(2025, 1, 1), dirty_data_rate=0.01
    )
    start = time.monotonic()
    res = run(LocalTarget(tmp_path), cfg, until=dt.date(2025, 12, 31), log=lambda m: None)
    elapsed = time.monotonic() - start
    assert res.days_generated == 365
    assert elapsed < 180, f"SF1 one year took {elapsed:.0f} s"
