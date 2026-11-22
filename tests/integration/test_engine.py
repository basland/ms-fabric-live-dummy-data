"""Core integration suite on the MINI world: determinism, catch-up, idempotency, crashes."""

from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import sys
import time

import pytest

from brick_and_batch.runner.faults import Faults, InjectedFault
from brick_and_batch.runner.files import StateFiles
from brick_and_batch.runner.runner import run
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.simulation import factory
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.tools.fingerprint import fingerprints
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG

UNTIL = dt.date(2026, 1, 10)
CFG = MINI_CFG.replace(history_start_date=dt.date(2025, 12, 10), scale_factor=0.2)
SIM = factory(MINI)


def _run(path, cfg=CFG, **kw):
    kw.setdefault("until", UNTIL)
    return run(LocalTarget(path), cfg, simulation_factory=SIM, log=lambda m: None, **kw)


def _fp(path):
    return fingerprints(DeltaStore(LocalTarget(path)), TABLES.values())


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    p = tmp_path_factory.mktemp("clean")
    _run(p)
    return _fp(p)


def test_determinism(clean, tmp_path):
    _run(tmp_path / "a")
    assert _fp(tmp_path / "a") == clean
    _run(tmp_path / "b", CFG.replace(seed=43))
    other = _fp(tmp_path / "b")
    assert other["erp.pos_transaction"] != clean["erp.pos_transaction"]
    assert other["erp.customer"] != clean["erp.customer"]


@pytest.mark.parametrize(
    "max_days,row_budget,time_budget", [(1, 2_000_000, None), (6, 500, None), (None, 300, 0)]
)
def test_catch_up_equivalence(clean, tmp_path, max_days, row_budget, time_budget):
    for _ in range(100):
        res = _run(tmp_path, max_days=max_days, row_budget=row_budget, time_budget_minutes=time_budget)
        if res.status == "up_to_date" or res.through_date == UNTIL:
            break
    assert _fp(tmp_path) == clean


def test_daily_runs_after_seed_run(clean, tmp_path):
    _run(tmp_path, until=dt.date(2025, 12, 31))
    day = dt.date(2026, 1, 1)
    while day <= UNTIL:
        _run(tmp_path, until=day)
        day += dt.timedelta(days=1)
    assert _fp(tmp_path) == clean


def test_idempotent_rerun(tmp_path):
    _run(tmp_path)
    store = DeltaStore(LocalTarget(tmp_path))
    before = {t.full_name: store.version(t) for t in TABLES.values()}
    assert _run(tmp_path).status == "up_to_date"
    assert {t.full_name: store.version(t) for t in TABLES.values()} == before


@pytest.mark.parametrize(
    "point,at_hit",
    [
        ("after_table_write", 5),
        ("between_flushes", 2),
        ("after_snapshot_before_progress", 1),
        ("during_restore", 1),
    ],
)
def test_crash_suite(clean, tmp_path, point, at_hit):
    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    if point == "during_restore":
        with pytest.raises(InjectedFault):
            _run(tmp_path, row_budget=500, faults=Faults("after_table_write", 7))
        lock.unlink(missing_ok=True)
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=500, faults=Faults(point, at_hit))
    lock.unlink(missing_ok=True)
    _run(tmp_path, row_budget=500)
    assert _fp(tmp_path) == clean


def test_sigkill_recovery(clean, tmp_path):
    code = f"""
import datetime as dt
from brick_and_batch.runner.runner import run
from brick_and_batch.sim.simulation import factory
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.world.world import MINI
from tests.integration.test_engine import CFG, UNTIL
import time
orig = factory(MINI)
def slow(cfg):
    sim = orig(cfg)
    real = sim.simulate_day
    def day(state, d):
        time.sleep(0.05)
        return real(state, d)
    sim.simulate_day = day
    return sim
run(LocalTarget({str(tmp_path)!r}), CFG, until=UNTIL, simulation_factory=slow, row_budget=300, log=lambda m: None)
"""
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=os.getcwd())
    progress = tmp_path / "Files" / "_generator" / "progress"
    deadline = time.time() + 60
    while time.time() < deadline:
        if progress.exists() and len(list(progress.glob("*.json"))) >= 2:
            break
        time.sleep(0.05)
    time.sleep(0.3)  # let it get into the middle of the next chunk
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    StateFiles(LocalTarget(tmp_path).state_dir).lock_path.unlink(missing_ok=True)
    _run(tmp_path, row_budget=300)
    assert _fp(tmp_path) == clean
