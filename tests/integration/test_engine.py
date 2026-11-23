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


def test_catch_up_equivalence_with_dirty_data(tmp_path):
    """Dirty data and duplicates are decided per row: chunking must not change them."""
    cfg = CFG.replace(dirty_data_rate=0.05)
    until = dt.date(2025, 12, 20)
    _run(tmp_path / "one", cfg, until=until)
    for _ in range(20):
        res = _run(tmp_path / "days", cfg, until=until, max_days=3, row_budget=400)
        if res.through_date == until:
            break
    assert _fp(tmp_path / "days") == _fp(tmp_path / "one")


def test_run_profile(tmp_path):
    res = _run(tmp_path, until=dt.date(2025, 12, 14))
    prof = res.to_json()["profile"]
    assert {"world_build", "recover", "state_load", "simulate", "append", "merge", "snapshot"} <= set(
        prof["phase_seconds"]
    )
    assert "pos.daily" in prof["process_seconds"] and "finance.post_day" in prof["process_seconds"]
    assert prof["table_opens"] > 0 and prof["peak_rss_mb"] > 0
    merges = prof["merges"]
    assert merges and all(m["updated"] <= m["rewritten"] + m["updated"] for m in merges.values())
    log = StateFiles(LocalTarget(tmp_path).state_dir).last_run_log()
    assert log["profile"]["table_opens"] == prof["table_opens"]


def test_changed_world_is_refused(tmp_path):
    import json

    from brick_and_batch.runner.runner import WorldChangedError

    _run(tmp_path, until=dt.date(2025, 12, 12))
    cfg_path = StateFiles(LocalTarget(tmp_path).state_dir).config_path
    data = json.loads(cfg_path.read_text())
    assert len(data["world_digest"]) == 64
    data["world_digest"] = "0" * 64
    cfg_path.write_text(json.dumps(data))
    with pytest.raises(WorldChangedError):
        _run(tmp_path, until=dt.date(2025, 12, 14))


@pytest.mark.parametrize("workers", [1, 3])
def test_company_slices_give_the_same_data(clean, tmp_path, workers):
    """Simulating the companies as separate slices (in this process or in worker processes) gives
    exactly the data of a single-process run, also when the run is resumed from a snapshot."""
    import json

    _run(tmp_path, workers=max(workers, 2) if workers > 1 else 2, until=dt.date(2025, 12, 20))
    cfg_path = StateFiles(LocalTarget(tmp_path).state_dir).config_path
    assert json.loads(cfg_path.read_text())["company_slices"] is True
    _run(tmp_path, workers=workers)  # resume from the sliced snapshot, with another worker count
    assert _fp(tmp_path) == clean


@pytest.mark.parametrize("point,at_hit", [("after_table_write", 2), ("between_flushes", 3)])
def test_company_slices_recover_from_a_crash(clean, tmp_path, point, at_hit):
    """Worker-written files committed by a crashed run are rolled back; files written but never
    committed stay invisible; the resumed run gives exactly the clean data."""
    with pytest.raises(InjectedFault):
        _run(tmp_path, workers=2, row_budget=300, faults=Faults(point, at_hit))
    StateFiles(LocalTarget(tmp_path).state_dir).lock_path.unlink(missing_ok=True)
    _run(tmp_path, workers=2, row_budget=300)
    assert _fp(tmp_path) == clean


def test_company_slice_files_carry_statistics(tmp_path):
    """Files written by slice workers carry row counts and exact key ranges (file skipping)."""
    import pyarrow as pa

    _run(tmp_path, workers=2, until=dt.date(2025, 12, 14), maintenance=False)
    store = DeltaStore(LocalTarget(tmp_path))
    table = TABLES["erp.pos_transaction"]
    handle = store._open(table)
    actions = pa.table(handle.get_add_actions(flatten=True)).to_pylist()
    assert actions and all(a["num_records"] > 0 for a in actions)
    data = store.read(table, ["pos_transaction_id", "transaction_at"])
    ids = data.column("pos_transaction_id").to_pylist()
    assert min(a["min.pos_transaction_id"] for a in actions) == min(ids)
    assert max(a["max.pos_transaction_id"] for a in actions) == max(ids)
    assert max(a["max.transaction_at"] for a in actions) >= max(data.column("transaction_at").to_pylist())
    assert sum(a["num_records"] for a in actions) == data.num_rows


def test_config_written_by_install_gets_digest_and_slice_choice(tmp_path):
    """install() writes config.json before the first run: the run adds the world digest and the
    slice choice and keeps the install keys; a later run still refuses a different world."""
    import json

    from brick_and_batch.config import write_config
    from brick_and_batch.runner.runner import WorldChangedError

    cfg_path = StateFiles(LocalTarget(tmp_path).state_dir).config_path
    write_config(cfg_path, CFG, {"notebook_id": "nb-1", "schedule_time": "02:00"})
    _run(tmp_path, workers=2, until=dt.date(2025, 12, 12))
    data = json.loads(cfg_path.read_text())
    assert data["notebook_id"] == "nb-1" and data["company_slices"] is True
    assert len(data["world_digest"]) == 64
    data["world_digest"] = "0" * 64
    cfg_path.write_text(json.dumps(data))
    with pytest.raises(WorldChangedError):
        _run(tmp_path, workers=2, until=dt.date(2025, 12, 14))


def test_rows_converted_during_the_day_give_the_same_data(clean, tmp_path, monkeypatch):
    """Parts handed over as Arrow tables while the day runs (day one of large scale factors) give
    exactly the data of column dicts converted after the day, also in company slices."""
    from brick_and_batch.sim import frame

    monkeypatch.setattr(frame, "CONVERT_ROWS", 1)
    _run(tmp_path / "one")
    assert _fp(tmp_path / "one") == clean
    _run(tmp_path / "slices", workers=2, until=dt.date(2025, 12, 20))
    _run(tmp_path / "slices", workers=1)  # resumed in this process, with the converter patched
    assert _fp(tmp_path / "slices") == clean
