import datetime as dt

import pytest

from brick_and_batch.config import ConfigError, GeneratorConfig
from brick_and_batch.runner import faults as faults_mod
from brick_and_batch.runner.faults import Faults, InjectedFault
from brick_and_batch.runner.files import Lock, LockedError, StateFiles
from brick_and_batch.runner.recovery import ForeignWriteError
from brick_and_batch.runner.runner import chunks, run
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.tools.fingerprint import fingerprints
from tests.runner.fake_sim import C, W, factory

CFG = GeneratorConfig(seed=7, scale_factor=1, history_start_date=dt.date(2025, 11, 20), dirty_data_rate=0)
UNTIL = dt.date(2026, 2, 10)


def _run(path, **kw):
    kw.setdefault("until", UNTIL)
    return run(LocalTarget(path), CFG, simulation_factory=factory, log=lambda m: None, **kw)


def _fp(path):
    return fingerprints(DeltaStore(LocalTarget(path)), [C, W])


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    p = tmp_path_factory.mktemp("clean")
    res = _run(p)
    assert res.status == "ok" and res.through_date == UNTIL
    return p, _fp(p)


def test_chunks_month_week_day():
    days = list(chunks(dt.date(2026, 1, 30), dt.date(2026, 3, 2), "month"))
    assert [(c[0], c[-1]) for c in days] == [
        (dt.date(2026, 1, 30), dt.date(2026, 1, 31)),
        (dt.date(2026, 2, 1), dt.date(2026, 2, 28)),
        (dt.date(2026, 3, 1), dt.date(2026, 3, 2)),
    ]
    weeks = list(chunks(dt.date(2026, 1, 1), dt.date(2026, 1, 12), "week"))
    assert [c[-1] for c in weeks] == [dt.date(2026, 1, 4), dt.date(2026, 1, 11), dt.date(2026, 1, 12)]
    assert all(len(c) == 1 for c in chunks(dt.date(2026, 1, 1), dt.date(2026, 1, 5), "day"))


def test_rerun_is_noop(clean, tmp_path):
    p, _ = clean
    store = DeltaStore(LocalTarget(p))
    before = {t.full_name: store.version(t) for t in (C, W)}
    res = _run(p)
    assert res.status == "up_to_date"
    assert {t.full_name: store.version(t) for t in (C, W)} == before


def test_determinism_and_seed(clean, tmp_path):
    _, fp = clean
    _run(tmp_path / "a")
    assert _fp(tmp_path / "a") == fp
    run(
        LocalTarget(tmp_path / "b"),
        CFG.replace(seed=8),
        until=UNTIL,
        simulation_factory=factory,
        log=lambda m: None,
    )
    assert _fp(tmp_path / "b") != fp


@pytest.mark.parametrize("max_days,row_budget", [(1, 10_000), (9, 5), (40, 1)])
def test_catch_up_equivalence(clean, tmp_path, max_days, row_budget):
    _, fp = clean
    while True:
        res = _run(tmp_path, max_days=max_days, row_budget=row_budget)
        if res.status == "up_to_date" or res.through_date == UNTIL:
            break
    assert _fp(tmp_path) == fp


def test_time_budget_stops_after_chunk(clean, tmp_path):
    _, fp = clean
    res = _run(tmp_path, time_budget_minutes=0)
    assert res.status == "time_budget_reached" and res.chunks == 1
    res2 = _run(tmp_path)
    assert res2.status == "ok" and res2.from_date == res.through_date + dt.timedelta(days=1)
    assert _fp(tmp_path) == fp


def test_locked_parameters_refused(clean, tmp_path):
    _run(tmp_path, max_days=1)
    with pytest.raises(ConfigError):
        run(
            LocalTarget(tmp_path),
            CFG.replace(seed=99),
            until=UNTIL,
            simulation_factory=factory,
            log=lambda m: None,
        )
    # without explicit parameters the installed config is used
    assert (
        run(LocalTarget(tmp_path), None, until=UNTIL, simulation_factory=factory, log=lambda m: None).status
        == "ok"
    )


def test_lock_held(tmp_path):
    files = StateFiles(LocalTarget(tmp_path).state_dir)
    files.ensure()
    with Lock(files.lock_path, "other"), pytest.raises(LockedError):
        _run(tmp_path)
    # a stale lock is taken over
    stale = Lock(files.lock_path, "stale", stale_after=0)
    stale.acquire()
    import json

    info = json.loads(files.lock_path.read_text())
    info["heartbeat_at"] = 0
    files.lock_path.write_text(json.dumps(info))
    assert _run(tmp_path, max_days=1).status in ("ok", "partial")


@pytest.mark.parametrize(
    "point,at_hit",
    [
        ("after_table_write", 1),
        ("after_table_write", 3),
        ("between_flushes", 2),
        ("after_snapshot_before_progress", 1),
        ("after_snapshot_before_progress", 2),
        ("after_progress", 1),
    ],
)
def test_crash_recovery(clean, tmp_path, point, at_hit):
    _, fp = clean
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=3, faults=Faults(point, at_hit))
    # the lock of the crashed run is left behind; a crashed process cannot release it
    StateFiles(LocalTarget(tmp_path).state_dir).lock_path.unlink(missing_ok=True)
    res = _run(tmp_path, row_budget=3)
    assert res.through_date == UNTIL
    assert _fp(tmp_path) == fp


def test_crash_during_restore(clean, tmp_path):
    _, fp = clean
    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=3, faults=Faults("after_table_write", 4))
    lock.unlink(missing_ok=True)
    with pytest.raises(InjectedFault):
        _run(tmp_path, faults=Faults("during_restore", 1))
    lock.unlink(missing_ok=True)
    _run(tmp_path)
    assert _fp(tmp_path) == fp


def test_foreign_write_refused(clean, tmp_path):
    _run(tmp_path, max_days=40)
    from deltalake import DeltaTable

    store = DeltaStore(LocalTarget(tmp_path))
    dt_ = DeltaTable(store.uri(W))
    dt_.delete("sales_area_m2 > 5000")  # a foreign data-changing commit
    with pytest.raises(ForeignWriteError):
        _run(tmp_path)


def test_foreign_optimize_accepted(clean, tmp_path):
    _, fp = clean
    _run(tmp_path, max_days=40)
    from deltalake import DeltaTable

    store = DeltaStore(LocalTarget(tmp_path))
    DeltaTable(store.uri(W)).optimize.compact()
    _run(tmp_path)
    assert _fp(tmp_path) == fp


def test_fault_points_known():
    with pytest.raises(ValueError):
        Faults("nope")
    assert "during_restore" in faults_mod.POINTS


def test_maintenance_bounds_file_counts(clean, tmp_path):
    _, fp = clean
    from deltalake import DeltaTable

    _run(tmp_path, row_budget=1)  # a flush per day: many small files
    store = DeltaStore(LocalTarget(tmp_path))
    n_files = len(DeltaTable(store.uri(W)).file_uris())
    assert n_files < 40
    assert _fp(tmp_path) == fp
    progress = StateFiles(LocalTarget(tmp_path).state_dir).latest_progress()
    assert progress.table_versions[W.full_name] == store.version(W)


def test_crash_during_maintenance(tmp_path):
    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=1, faults=Faults("during_maintenance", 1))
    lock.unlink(missing_ok=True)
    _run(tmp_path, until=UNTIL + dt.timedelta(days=3))
    run(
        LocalTarget(tmp_path / "ref"),
        CFG,
        until=UNTIL + dt.timedelta(days=3),
        simulation_factory=factory,
        log=lambda m: None,
    )
    assert _fp(tmp_path) == _fp(tmp_path / "ref")


def test_catch_up_vacuums_superseded_files(clean, tmp_path):
    _, fp = clean
    from deltalake import DeltaTable

    _run(tmp_path, row_budget=1)
    store = DeltaStore(LocalTarget(tmp_path))
    table_dir = tmp_path / "Tables" / "erp" / "warehouse"
    on_disk = {p.name for p in table_dir.glob("*.parquet")}
    live = {u.rsplit("/", 1)[-1] for u in DeltaTable(store.uri(W)).file_uris()}
    assert on_disk == live
    assert _fp(tmp_path) == fp


def test_crash_after_catch_up_vacuum(clean, tmp_path):
    _, fp = clean
    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=3, faults=Faults("after_catch_up_vacuum", 2))
    lock.unlink(missing_ok=True)
    _run(tmp_path, row_budget=3)
    assert _fp(tmp_path) == fp


# -- engine safety ----------------------------------------------------------------------------------


def test_crash_after_compaction_in_maintenance(clean, tmp_path):
    """A crash after a table was compacted and vacuumed without retention must stay recoverable."""
    from deltalake import DeltaTable

    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=1, faults=Faults("during_maintenance", 2))  # hit 2 = warehouse
    store = DeltaStore(LocalTarget(tmp_path))
    ops = [e.get("operation") for e in DeltaTable(store.uri(W)).history(5)]
    assert "OPTIMIZE" in ops  # the crash really happened after a compaction
    lock.unlink(missing_ok=True)
    assert _run(tmp_path).status == "up_to_date"
    later = UNTIL + dt.timedelta(days=3)
    _run(tmp_path, until=later)
    run(LocalTarget(tmp_path / "ref"), CFG, until=later, simulation_factory=factory, log=lambda m: None)
    assert _fp(tmp_path) == _fp(tmp_path / "ref")


def test_lock_race_has_one_winner(tmp_path):
    import threading

    path = tmp_path / "lock.json"
    rounds, both = 200, 0
    for _ in range(rounds):
        barrier = threading.Barrier(2)
        won = []

        def contend(name, barrier=barrier, won=won):
            lock = Lock(path, name, heartbeat_every=0)
            barrier.wait()
            try:
                lock.acquire()
                won.append(lock)
            except LockedError:
                pass

        threads = [threading.Thread(target=contend, args=(n,)) for n in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        both += len(won) > 1
        assert won, "nobody got the lock"
        for lock in won:
            lock.release()
    assert both == 0


def test_lost_lock_stops_before_commit(tmp_path):
    from brick_and_batch.runner.files import LockLostError

    path = tmp_path / "lock.json"
    lock = Lock(path, "mine", heartbeat_every=0)
    lock.acquire()
    path.unlink()
    Lock(path, "theirs", heartbeat_every=0).acquire()
    lock.heartbeat()
    assert lock.lost
    with pytest.raises(LockLostError):
        lock.check()
    lock.release()
    assert Lock(path, "x", heartbeat_every=0).read()["run_id"] == "theirs"


def test_unreadable_lock_counts_as_held(tmp_path):
    path = tmp_path / "lock.json"
    path.write_text("")
    with pytest.raises(LockedError):
        Lock(path, "a", heartbeat_every=0).acquire()
    import os

    os.utime(path, (0, 0))  # old: stale
    lock = Lock(path, "a", heartbeat_every=0)
    lock.acquire()
    assert lock.held
    lock.release()


def test_heartbeat_thread_refreshes(tmp_path):
    import time

    path = tmp_path / "lock.json"
    lock = Lock(path, "a", heartbeat_every=0.05)
    lock.acquire()
    first = lock.read()["heartbeat_at"]
    time.sleep(0.3)
    assert lock.read()["heartbeat_at"] > first
    lock.release()
    assert not path.exists()


def test_torn_progress_record_is_skipped(clean, tmp_path):
    _, fp = clean
    _run(tmp_path, max_days=20)
    files = StateFiles(LocalTarget(tmp_path).state_dir)
    torn = files.progress_dir / f"{files.latest_progress().seq + 1:08d}.json"
    torn.write_text("")
    _run(tmp_path)
    assert _fp(tmp_path) == fp


def test_failed_first_run_does_not_lock_parameters(tmp_path):
    def broken(cfg):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run(LocalTarget(tmp_path), CFG, until=UNTIL, simulation_factory=broken, log=lambda m: None)
    # corrected parameters are accepted: nothing was generated yet
    res = run(
        LocalTarget(tmp_path),
        CFG.replace(seed=9),
        until=UNTIL,
        max_days=2,
        simulation_factory=factory,
        log=lambda m: None,
    )
    assert res.status == "partial"


def test_new_table_crash_is_rolled_back(clean, tmp_path):
    """A table added by a newer version gets a commit point before any data is written to it."""

    def old(cfg):
        sim = factory(cfg)
        sim.tables = [W]
        real = sim.simulate_day

        def day(state, d):
            out = real(state, d)
            out.rows.pop("erp.code_list", None)
            return out

        sim.simulate_day = day
        return sim

    # the "old version" has no code list table
    run(LocalTarget(tmp_path), CFG, until=dt.date(2025, 11, 30), simulation_factory=old, log=lambda m: None)
    lock = StateFiles(LocalTarget(tmp_path).state_dir).lock_path
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=1, faults=Faults("after_table_write", 2))
    lock.unlink(missing_ok=True)
    _run(tmp_path, row_budget=1)
    from deltalake import DeltaTable

    store = DeltaStore(LocalTarget(tmp_path))
    ids = DeltaTable(store.uri(C)).to_pyarrow_table(columns=["code_list_id"]).column(0).to_pylist()
    assert ids and len(ids) == len(set(ids))


def test_restore_to_record_is_accepted(clean, tmp_path):
    _, fp = clean
    _run(tmp_path, max_days=40)
    from deltalake import DeltaTable

    store = DeltaStore(LocalTarget(tmp_path))
    recorded = StateFiles(LocalTarget(tmp_path).state_dir).latest_progress().table_versions[W.full_name]
    t = DeltaTable(store.uri(W))
    t.delete("sales_area_m2 > 5000")
    with pytest.raises(ForeignWriteError):
        _run(tmp_path)
    StateFiles(LocalTarget(tmp_path).state_dir).lock_path.unlink(missing_ok=True)
    DeltaTable(store.uri(W)).restore(recorded)
    _run(tmp_path)
    assert _fp(tmp_path) == fp


def test_paused_install_keeps_retention(clean, tmp_path):
    """After the seed, a run of more than seven days must not drop files without retention."""
    from deltalake import DeltaTable

    _run(tmp_path, until=dt.date(2025, 12, 31))  # seed run: seeding ends here
    store = DeltaStore(LocalTarget(tmp_path))
    _run(tmp_path, row_budget=1)  # a "paused" install catching up 41 days
    on_disk = {p.name for p in (tmp_path / "Tables" / "erp" / "warehouse").glob("*.parquet")}
    live = {u.rsplit("/", 1)[-1] for u in DeltaTable(store.uri(W)).file_uris()}
    assert on_disk > live  # superseded files are kept for time travel
    assert not StateFiles(LocalTarget(tmp_path).state_dir).latest_progress().seeding


def test_failed_maintenance_is_a_warning(clean, tmp_path, monkeypatch):
    """The data is committed before maintenance: an error there becomes a warning, the run ends
    ok and the data is that of a clean run."""
    real = DeltaStore.maintain

    def flaky(self, table, *a, **kw):
        if table.full_name == W.full_name:
            raise OSError("storage hiccup")
        return real(self, table, *a, **kw)

    monkeypatch.setattr(DeltaStore, "maintain", flaky)
    res = _run(tmp_path)
    assert res.status == "ok"
    assert any("maintenance of" in w and "storage hiccup" in w for w in res.warnings)
    assert _fp(tmp_path) == clean[1]


def test_failed_run_leaves_a_run_log(tmp_path):
    """A run that fails writes a run log with the error and the traceback."""
    with pytest.raises(InjectedFault):
        _run(tmp_path, row_budget=1, faults=Faults("between_flushes", 2))
    log = StateFiles(LocalTarget(tmp_path).state_dir).last_run_log()
    assert log["status"] == "failed" and log["error"].startswith("InjectedFault")
    assert "between_flushes" in log["traceback"] or "InjectedFault" in log["traceback"]
