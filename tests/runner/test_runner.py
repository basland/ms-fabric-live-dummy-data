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
