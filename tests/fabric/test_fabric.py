import base64
import datetime as dt
import json
import shutil
import urllib.error
from pathlib import Path

import pytest

import brick_and_batch
from brick_and_batch.config import ConfigError
from brick_and_batch.fabric import manage as inst
from brick_and_batch.fabric.notebook_template import notebook_definition, notebook_name, render_notebook
from brick_and_batch.fabric.onelake import LakehouseFiles, OneLakeTarget
from brick_and_batch.fabric.rest import USER_AGENT, FabricApiError, FabricClient, Response

WS = "11111111-1111-1111-1111-111111111111"


class FakeFabric:
    """In-memory Fabric REST API for lakehouses, notebooks, schedules and jobs."""

    def __init__(self, schemas=True):
        self.calls = []
        self.items = {"lakehouses": [], "notebooks": []}
        self.schedules = {}
        self.jobs = {}
        self.schemas = schemas
        self.n = 0

    def _id(self):
        self.n += 1
        return f"00000000-0000-0000-0000-{self.n:012d}"

    def __call__(self, method, url, headers, data):
        assert headers["User-Agent"] == USER_AGENT
        path = url.split("/v1/", 1)[1]
        body = json.loads(data) if data else None
        self.calls.append((method, path))
        parts = path.split("?")[0].split("/")
        if parts[0] == "workspaces" and len(parts) == 3 and parts[2] in self.items:
            kind = parts[2]
            if method == "GET":
                return Response(200, {}, {"value": self.items[kind]})
            item = {"id": self._id(), "displayName": body["displayName"], "type": kind}
            if kind == "lakehouses":
                item["properties"] = {"defaultSchema": "dbo"} if self.schemas else {}
            self.items[kind].append(item)
            return Response(201, {}, item)
        if method == "GET" and len(parts) == 4 and parts[2] == "lakehouses":
            return Response(200, {}, next(i for i in self.items["lakehouses"] if i["id"] == parts[3]))
        if "updateDefinition" in path:
            return Response(200, {}, None)
        if path.endswith("/schedules") or "/schedules/" in path:
            nb = parts[3]
            if method == "GET":
                return Response(200, {}, {"value": self.schedules.get(nb, [])})
            if method == "POST":
                s = {"id": self._id(), **body}
                self.schedules.setdefault(nb, []).append(s)
                return Response(201, {}, s)
            if method == "PATCH":
                self.schedules[nb][0].update(body)
                return Response(200, {}, self.schedules[nb][0])
            if method == "DELETE":
                self.schedules[nb] = []
                return Response(200, {}, None)
        if "jobs/instances" in path:
            nb = parts[3]
            if method == "GET":
                return Response(200, {}, {"value": self.jobs.get(nb, [])})
            job = {"id": self._id(), "status": "NotStarted"}
            self.jobs.setdefault(nb, []).append(job)
            return Response(
                202, {"Location": f"https://api.fabric.microsoft.com/v1/{path}/{job['id']}"}, None
            )
        if method == "DELETE" and parts[2] in self.items:
            self.items[parts[2]] = [i for i in self.items[parts[2]] if i["id"] != parts[3]]
            return Response(200, {}, None)
        return Response(404, {}, {"message": f"no route {method} {path}"})


class FakeFs:
    """notebookutils.fs backed by a local folder (abfss root mapped to it)."""

    def __init__(self, root: Path):
        self.root = root

    def _p(self, path: str) -> Path:
        rel = path.split("onelake.dfs.fabric.microsoft.com/", 1)[1].split("/", 1)[1]
        return self.root / rel

    def exists(self, path):
        return self._p(path).exists()

    def head(self, path, n):
        return self._p(path).read_text()[:n]

    def put(self, path, text, overwrite):
        p = self._p(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def cp(self, src, dst, recurse):
        # like notebookutils.fs.cp in Fabric: a copied folder lands inside the destination
        source = Path(src.removeprefix("file:"))
        if source.is_dir():
            shutil.copytree(source, self._p(dst) / source.name, dirs_exist_ok=True)
        else:
            self._p(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, self._p(dst))

    def rm(self, path, recurse):
        p = self._p(path)
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _client(fake):
    return FabricClient(token_provider=lambda: "t", transport=fake, sleep=lambda s: None)


def _install(fake, tmp_path, **kw):
    fs = FakeFs(tmp_path)
    kw.setdefault("history_start_date", "2025-01-01")
    return inst.install(
        client=_client(fake),
        workspace_id=WS,
        files_factory=lambda w, lh_id: LakehouseFiles(w, lh_id, fs=fs),
        log=lambda m: None,
        **kw,
    )


def _config(tmp_path):
    return json.loads((tmp_path / "Files/_generator/config.json").read_text())


def test_install_is_idempotent(tmp_path):
    fake = FakeFabric()
    res = _install(fake, tmp_path)
    assert res["package_uploaded"] and res["changed"]
    cfg = _config(tmp_path)
    assert (
        cfg["seed"] == 42
        and cfg["notebook_id"] == res["notebook_id"]
        and cfg["lakehouse_id"] == res["lakehouse_id"]
    )
    assert cfg["package_path"] == inst.package_path(inst.package_hash())
    assert cfg["package_path"].startswith(f"_generator/package/{brick_and_batch.__version__}-")
    pkg = tmp_path / "Files" / cfg["package_path"] / "brick_and_batch"
    assert (pkg / "__init__.py").exists() and (pkg / "data" / "catalog.json").exists()
    assert len(fake.items["notebooks"]) == 1 and len(fake.schedules[res["notebook_id"]]) == 1
    assert fake.items["notebooks"][0]["displayName"] == "BrickAndBatch_Generator"
    sched = fake.schedules[res["notebook_id"]][0]["configuration"]
    assert sched["times"] == ["02:00"] and sched["localTimeZoneId"] == "W. Europe Standard Time"
    posts = [c for c in fake.calls if c[0] in ("POST", "PATCH", "DELETE")]
    again = _install(fake, tmp_path, run_now=False)
    assert not again["changed"] and not again["package_uploaded"]
    assert [c for c in fake.calls if c[0] in ("POST", "PATCH", "DELETE")] == posts


def test_install_keeps_installed_parameters_by_default(tmp_path):
    """Parameters left out are taken from config.json, not from the argument defaults (C3)."""
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False, scale_factor=10, history_start_date="2025-03-01", seed=7)
    res = _install(fake, tmp_path, run_now=False, history_start_date=None, schedule_time="04:30")
    cfg = _config(tmp_path)
    assert (cfg["scale_factor"], cfg["seed"], cfg["history_start_date"]) == (10.0, 7, "2025-03-01")
    assert cfg["schedule_time"] == "04:30" and res["changed"]
    # a later call without a schedule time keeps the installed one
    again = _install(fake, tmp_path, run_now=False, history_start_date=None)
    assert not again["changed"] and _config(tmp_path)["schedule_time"] == "04:30"
    with pytest.raises(ConfigError):
        _install(fake, tmp_path, run_now=False, history_start_date=None, scale_factor=1)


def test_first_install_defaults():
    cfg = inst._requested_config(None, None, None, None, None)
    assert (cfg.seed, cfg.scale_factor, cfg.dirty_data_rate) == (42, 1, 0.01)
    assert cfg.history_start_date.month == 1 and cfg.history_start_date.day == 1


def test_notebook_per_lakehouse(tmp_path):
    """A second lakehouse gets its own notebook and schedule; the first one is left alone (C7)."""
    fake = FakeFabric()
    client = _client(fake)

    def factory(w, lh_id):
        return LakehouseFiles(w, lh_id, fs=FakeFs(tmp_path / lh_id))

    kw = {"client": client, "workspace_id": WS, "files_factory": factory, "log": lambda m: None}
    a = inst.install(run_now=False, history_start_date="2025-01-01", **kw)
    b = inst.install(run_now=False, history_start_date="2025-01-01", lakehouse_name="Second", **kw)
    assert a["notebook_id"] != b["notebook_id"]
    assert {n["displayName"] for n in fake.items["notebooks"]} == {
        "BrickAndBatch_Generator",
        "Second_Generator",
    }
    assert len(fake.schedules[a["notebook_id"]]) == 1 and len(fake.schedules[b["notebook_id"]]) == 1
    inst.uninstall(lakehouse_name="Second", client=client, workspace_id=WS, log=lambda m: None)
    assert [n["displayName"] for n in fake.items["notebooks"]] == ["BrickAndBatch_Generator"]


def test_package_upload_follows_content_hash(tmp_path, monkeypatch):
    """Same version text, other content: the package is uploaded again (C7); a missing package is
    uploaded again (C17); the previous upload is removed."""
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False)
    first = _config(tmp_path)["package_path"]
    monkeypatch.setattr(inst, "package_hash", lambda root=None: "f" * 64)
    res = _install(fake, tmp_path, run_now=False)
    cfg = _config(tmp_path)
    assert res["package_uploaded"] and cfg["package_sha"] == "f" * 64 and cfg["package_path"] != first
    assert (tmp_path / "Files" / cfg["package_path"] / "brick_and_batch/__init__.py").exists()
    assert not (tmp_path / "Files" / first).exists()
    shutil.rmtree(tmp_path / "Files" / cfg["package_path"])
    assert _install(fake, tmp_path, run_now=False)["package_uploaded"]
    assert (tmp_path / "Files" / cfg["package_path"] / "brick_and_batch/__init__.py").exists()


def test_failed_upload_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(FakeFs, "cp", lambda self, src, dst, recurse: None)
    with pytest.raises(inst.InstallError, match="not readable"):
        _install(FakeFabric(), tmp_path, run_now=False)


def test_no_second_run_while_one_is_active(tmp_path):
    fake = FakeFabric()
    res = _install(fake, tmp_path)
    assert res["job"] is not None and len(fake.jobs[res["notebook_id"]]) == 1
    again = _install(fake, tmp_path)
    assert again["job"] is None and again["run_in_progress"]
    assert len(fake.jobs[res["notebook_id"]]) == 1
    with pytest.raises(inst.InstallError, match="in progress"):
        _install(fake, tmp_path, seed=7, reset=True)
    fake.jobs[res["notebook_id"]][0]["status"] = "Completed"
    assert _install(fake, tmp_path)["job"] is not None


def test_install_refuses_changed_locked_parameters(tmp_path):
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False)
    with pytest.raises(ConfigError):
        _install(fake, tmp_path, run_now=False, seed=7)
    res = _install(fake, tmp_path, run_now=False, seed=7, reset=True)
    assert res["changed"]


def test_install_refuses_lakehouse_without_schemas(tmp_path):
    with pytest.raises(inst.InstallError):
        _install(FakeFabric(schemas=False), tmp_path, run_now=False)


def test_schedule_time_change_updates_schedule(tmp_path):
    fake = FakeFabric()
    res = _install(fake, tmp_path, run_now=False)
    _install(fake, tmp_path, run_now=False, schedule_time="04:30")
    assert fake.schedules[res["notebook_id"]][0]["configuration"]["times"] == ["04:30"]
    with pytest.raises(ConfigError):
        _install(fake, tmp_path, run_now=False, schedule_time="25:00")
    _install(fake, tmp_path, run_now=False, schedule_time="4:5")
    assert fake.schedules[res["notebook_id"]][0]["configuration"]["times"] == ["04:05"]


def test_schedule_time_normalised_and_started_at_next_slot():
    assert inst.normalise_time("2:5") == "02:05" and inst.normalise_time(" 23:59 ") == "23:59"
    for bad in ("24:00", "2", "aa:bb", "02:60", "-1:00"):
        with pytest.raises(ConfigError):
            inst.normalise_time(bad)
    utc = dt.timezone.utc
    # 10:00 UTC is 11:00 in Amsterdam in winter: 02:00 is tomorrow, 12:30 is today
    now = dt.datetime(2026, 11, 23, 10, 0, tzinfo=utc)
    assert inst.next_slot("02:00", now) == dt.datetime(2026, 11, 24, 2, 0)
    assert inst.next_slot("12:30", now) == dt.datetime(2026, 11, 23, 12, 30)
    assert inst.next_slot("11:00", now) == dt.datetime(2026, 11, 24, 11, 0)
    # 23:30 UTC is 01:30 the next day in summer
    assert inst.next_slot("02:00", dt.datetime(2026, 7, 1, 23, 30, tzinfo=utc)) == dt.datetime(2026, 7, 2, 2)
    body = inst._schedule_body("02:00", now=now)
    assert body["configuration"]["startDateTime"] == "2026-11-24T02:00:00"


def test_notebook_template_valid():
    ipynb = render_notebook(
        scale_factor=1, workspace_id=WS, lakehouse_id="lh", lakehouse_name="BrickAndBatch"
    )
    nb = json.loads(ipynb)
    assert nb["nbformat"] == 4
    assert nb["metadata"]["dependencies"]["lakehouse"]["default_lakehouse"] == "lh"
    assert any("parameters" in c.get("metadata", {}).get("tags", []) for c in nb["cells"])
    assert not nb["cells"][0]["source"][0].startswith("%%configure")
    big = json.loads(render_notebook(scale_factor=100))
    assert big["cells"][0]["source"][0].startswith("%%configure")
    source = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(source.replace("%%configure", "#"), "nb", "exec")
    part = notebook_definition(ipynb)["parts"][0]
    assert base64.b64decode(part["payload"]).decode() == ipynb
    assert notebook_name("BrickAndBatch") == "BrickAndBatch_Generator"
    assert "cfg['package_path']" in source


def test_rest_retries_and_lro():
    seq = [
        Response(429, {"Retry-After": "1"}, None),
        Response(
            202,
            {"Location": "https://api.fabric.microsoft.com/v1/operations/op1", "x-ms-operation-id": "op1"},
            None,
        ),
        Response(200, {}, {"status": "Running"}),
        Response(200, {}, {"status": "Succeeded"}),
        Response(200, {}, {"id": "nb"}),
    ]
    sleeps = []

    def transport(method, url, headers, data):
        return seq.pop(0)

    c = FabricClient(token_provider=lambda: "t", transport=transport, sleep=sleeps.append)
    assert c.post("workspaces/x/notebooks", {"a": 1}) == {"id": "nb"}
    assert sleeps[0] == 1.0 and not seq


def test_rest_error():
    c = FabricClient(
        token_provider=lambda: "t",
        transport=lambda *a: Response(400, {}, {"message": "bad"}),
        sleep=lambda s: None,
    )
    with pytest.raises(FabricApiError, match="bad"):
        c.get("workspaces")


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _lro_client(responses, clock, **kw):
    seq = list(responses)

    def transport(method, url, headers, data):
        r = seq.pop(0) if seq else responses[-1]
        if isinstance(r, Exception):
            raise r
        return r

    return FabricClient(token_provider=lambda: "t", transport=transport, sleep=clock.sleep, clock=clock, **kw)


ACCEPTED = Response(202, {"Location": "https://api.fabric.microsoft.com/v1/operations/op1"}, None)


def test_lro_polling_stops_at_the_deadline_under_throttling():
    """429/5xx while polling never extend the wait beyond lro_timeout (C10)."""
    clock = FakeClock()
    c = _lro_client([ACCEPTED, Response(429, {"Retry-After": "30"}, {"message": "slow down"})], clock)
    c.lro_timeout = 300
    with pytest.raises(FabricApiError, match=r"timed out.*slow down") as err:
        c.post("workspaces/x/sqlEndpoints/e/refreshMetadata", {})
    assert err.value.status == 504 and clock.now <= 300 + 60


def test_lro_failure_keeps_the_error_text():
    clock = FakeClock()
    failed = {"status": "Failed", "error": {"errorCode": "CapacityPaused", "message": "Capacity is paused"}}
    c = _lro_client([ACCEPTED, Response(200, {}, failed)], clock)
    with pytest.raises(FabricApiError, match="CapacityPaused: Capacity is paused"):
        c.post("workspaces/x/notebooks", {})
    c = _lro_client([ACCEPTED, Response(400, {}, {"errorCode": "BadThing", "message": "nope"})], clock)
    with pytest.raises(FabricApiError, match="failed: BadThing: nope"):
        c.post("workspaces/x/notebooks", {})


def test_connection_errors_are_retried():
    clock = FakeClock()
    c = _lro_client(
        [urllib.error.URLError("reset"), TimeoutError("slow"), Response(200, {}, {"value": [1]})], clock
    )
    assert c.get("workspaces") == {"value": [1]}
    c = _lro_client(
        [
            ACCEPTED,
            ConnectionResetError("x"),
            Response(200, {}, {"status": "Succeeded"}),
            Response(200, {}, 7),
        ],
        clock,
    )
    assert c.post("workspaces/x/notebooks", {}) == 7
    c = _lro_client([urllib.error.URLError("down")], clock, max_retries=2)
    with pytest.raises(FabricApiError, match="connection failed"):
        c.get("workspaces")


def test_onelake_target():
    t = OneLakeTarget(WS, "lh", mount="/lakehouse/default", token_provider=lambda: "tok")
    assert (
        t.table_uri("erp", "customer")
        == f"abfss://{WS}@onelake.dfs.fabric.microsoft.com/lh/Tables/erp/customer"
    )
    assert t.storage_options() == {"bearer_token": "tok", "use_fabric_endpoint": "true"}
    assert str(t.state_dir) == "/lakehouse/default/Files/_generator"


def test_top_level_api():
    assert brick_and_batch.install is inst.install
    assert callable(brick_and_batch.run_local)
    with pytest.raises(AttributeError):
        brick_and_batch.nope  # noqa: B018


def test_refresh_sql_metadata_best_effort():
    calls = []

    def transport(method, url, headers, data):
        calls.append((method, url))
        if method == "GET":
            return Response(200, {}, {"properties": {"sqlEndpointProperties": {"id": "ep1"}}})
        return Response(200, {}, None)

    c = FabricClient(token_provider=lambda: "t", transport=transport, sleep=lambda s: None)
    assert inst.refresh_sql_metadata(WS, "lh", client=c) == "ok"
    assert calls[-1][1].endswith(f"workspaces/{WS}/sqlEndpoints/ep1/refreshMetadata")
    broken = FabricClient(
        token_provider=lambda: "t",
        transport=lambda *a: Response(500, {}, {"message": "x"}),
        sleep=lambda s: None,
        max_retries=0,
    )
    assert inst.refresh_sql_metadata(WS, "lh", client=broken).startswith("failed")


def test_upgrade_from_previous_release(tmp_path):
    fake = FakeFabric()
    fs = FakeFs(tmp_path)
    _install(fake, tmp_path, run_now=False, schedule_time="03:15")
    cfg_path = tmp_path / "Files/_generator/config.json"
    # simulate an installation made by an older release with the same world version
    cfg = json.loads(cfg_path.read_text())
    cfg["package_version"] = "0.0.9"
    for k in ("package_sha", "package_path", "notebook_ipynb_sha"):
        cfg.pop(k)
    cfg_path.write_text(json.dumps(cfg))
    kw = {
        "client": _client(fake),
        "workspace_id": WS,
        "files_factory": lambda w, lh_id: LakehouseFiles(w, lh_id, fs=fs),
        "log": lambda m: None,
    }
    res = inst.upgrade(**kw)
    cfg = json.loads(cfg_path.read_text())
    assert cfg["package_version"] == brick_and_batch.__version__ == res["package_version"]
    assert cfg["schedule_time"] == "03:15" and cfg["history_start_date"] == "2025-01-01"
    assert (tmp_path / "Files" / cfg["package_path"] / "brick_and_batch/__init__.py").exists()
    assert any("updateDefinition" in c[1] for c in fake.calls)
    assert not fake.jobs  # an upgrade does not start a run


def test_upgrade_to_another_world_means_reset(tmp_path):
    """A new world version cannot continue existing history: refused unless reset=True (C4)."""
    fake = FakeFabric()
    fs = FakeFs(tmp_path)
    _install(fake, tmp_path, run_now=False, seed=5)
    cfg_path = tmp_path / "Files/_generator/config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["world_version"] = brick_and_batch.WORLD_VERSION - 1
    cfg_path.write_text(json.dumps(cfg))
    (tmp_path / "Tables/erp/customer").mkdir(parents=True)
    kw = {
        "client": _client(fake),
        "workspace_id": WS,
        "files_factory": lambda w, lh_id: LakehouseFiles(w, lh_id, fs=fs),
        "log": lambda m: None,
    }
    with pytest.raises(inst.InstallError, match="reset=True"):
        inst.upgrade(**kw)
    with pytest.raises(TypeError):
        inst.upgrade(allow_world_change=True, **kw)
    res = inst.upgrade(reset=True, **kw)
    cfg = json.loads(cfg_path.read_text())
    assert cfg["world_version"] == brick_and_batch.WORLD_VERSION == res["world_version"]
    assert cfg["seed"] == 5 and not (tmp_path / "Tables/erp").exists()
    assert res["job"] is not None


def test_reinstall_keeps_the_keys_written_by_the_first_run(tmp_path):
    """The world digest and the company-slice choice are added by the first run; a later install()
    (here: a new schedule time) must keep them, a reset must drop them."""
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False)
    path = tmp_path / "Files/_generator/config.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "world_digest": "d" * 64, "company_slices": True}))
    _install(fake, tmp_path, run_now=False, history_start_date=None, schedule_time="04:30")
    cfg = _config(tmp_path)
    assert cfg["world_digest"] == "d" * 64 and cfg["company_slices"] is True
    assert cfg["schedule_time"] == "04:30"
    _install(fake, tmp_path, run_now=False, reset=True)
    assert "world_digest" not in _config(tmp_path) and "company_slices" not in _config(tmp_path)


def test_install_sizes_the_notebook_and_the_workers(tmp_path):
    """vcores sets the notebook size (%%configure), workers the slice processes; both are kept by
    later installs and by a reset, and an unknown notebook size is refused."""
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False, vcores=32, workers=4)
    cfg = _config(tmp_path)
    assert (cfg["notebook_vcores"], cfg["workers"]) == (32, 4)
    expected = render_notebook(
        scale_factor=cfg["scale_factor"],
        workspace_id=WS,
        lakehouse_id=cfg["lakehouse_id"],
        lakehouse_name=cfg["lakehouse_name"],
        vcores=32,
    )
    assert cfg["notebook_ipynb_sha"] == inst._sha(expected)
    assert '"vCores": 32' in "".join(json.loads(expected)["cells"][0]["source"])
    _install(fake, tmp_path, run_now=False, history_start_date=None, schedule_time="04:30")
    assert (_config(tmp_path)["notebook_vcores"], _config(tmp_path)["workers"]) == (32, 4)
    _install(fake, tmp_path, run_now=False, reset=True)
    assert (_config(tmp_path)["notebook_vcores"], _config(tmp_path)["workers"]) == (32, 4)
    with pytest.raises(ValueError, match="vcores"):
        _install(fake, tmp_path, run_now=False, history_start_date=None, vcores=12)
    assert json.loads(render_notebook(scale_factor=10))["cells"][0]["cell_type"] == "markdown"
    assert '"vCores": 16' in "".join(json.loads(render_notebook(scale_factor=1000))["cells"][0]["source"])


def _manage_kw(fake, tmp_path):
    fs = FakeFs(tmp_path)
    return {
        "client": _client(fake),
        "workspace_id": WS,
        "files_factory": lambda w, lh_id: LakehouseFiles(w, lh_id, fs=fs),
        "log": lambda m: None,
    }


def test_uninstall_is_idempotent_and_keeps_the_data(tmp_path):
    fake = FakeFabric()
    _install(fake, tmp_path, run_now=False, seed=5)
    kw = {"client": _client(fake), "workspace_id": WS, "log": lambda m: None}
    assert len(inst.uninstall(**kw)["removed"]) == 2  # schedule and notebook
    assert not fake.items["notebooks"] and not any(fake.schedules.values())
    assert len(fake.items["lakehouses"]) == 1 and _config(tmp_path)["seed"] == 5
    assert inst.uninstall(**kw) == {"removed": []}
    _install(fake, tmp_path, run_now=False, history_start_date=None)  # continues the installation
    assert len(fake.items["notebooks"]) == 1 and _config(tmp_path)["seed"] == 5
    assert len(inst.uninstall(delete_lakehouse=True, **kw)["removed"]) == 3
    assert not fake.items["lakehouses"]
    assert inst.uninstall(delete_lakehouse=True, **kw) == {"removed": []}


def test_reset_is_confirmed_and_idempotent(tmp_path):
    fake = FakeFabric()
    kw = _manage_kw(fake, tmp_path)
    res = _install(fake, tmp_path, run_now=False)
    for folder in ("erp/customer", "crm/account", "dbo/mine"):
        (tmp_path / "Tables" / folder).mkdir(parents=True)
    with pytest.raises(ValueError, match="confirm=True"):
        inst.reset(**kw)
    assert (tmp_path / "Tables/erp").exists() and fake.schedules[res["notebook_id"]]
    for _ in range(2):
        assert inst.reset(confirm=True, **kw) == {"reset": True}
        assert [p.name for p in (tmp_path / "Tables").iterdir()] == ["dbo"]  # only its own schemas
        assert not (tmp_path / "Files/_generator").exists()
        assert not fake.schedules[res["notebook_id"]]  # no nightly run without state
    _install(fake, tmp_path, run_now=False, seed=9)
    assert _config(tmp_path)["seed"] == 9 and len(fake.schedules[res["notebook_id"]]) == 1


def test_nothing_is_deleted_under_a_running_job(tmp_path):
    fake = FakeFabric()
    kw = _manage_kw(fake, tmp_path)
    res = _install(fake, tmp_path)
    (tmp_path / "Tables/erp/customer").mkdir(parents=True)
    with pytest.raises(inst.InstallError, match="in progress"):
        inst.reset(confirm=True, **kw)
    kw.pop("files_factory")
    with pytest.raises(inst.InstallError, match="in progress"):
        inst.uninstall(delete_lakehouse=True, **kw)
    assert fake.schedules[res["notebook_id"]] and fake.items["notebooks"] and fake.items["lakehouses"]
    assert (tmp_path / "Tables/erp/customer").exists() and _config(tmp_path)
    fake.jobs[res["notebook_id"]][0]["status"] = "Cancelled"
    assert len(inst.uninstall(**kw)["removed"]) == 2


def test_status_in_fabric(tmp_path, monkeypatch):
    monkeypatch.setattr(inst.runtime, "default_lakehouse_mount", lambda: str(tmp_path))
    assert inst.status()["installed"] is False
    with pytest.raises(inst.InstallError, match=r"install\(\)"):
        inst.run()
    _install(FakeFabric(), tmp_path, run_now=False, seed=5)
    st = inst.status(with_counts=False)
    assert st["installed"] and st["parameters"]["seed"] == 5
    assert (st["last_completed_date"], st["lock"], st["last_run"]) == (None, None, None)
    monkeypatch.setattr(inst.runtime, "default_lakehouse_mount", lambda: None)
    with pytest.raises(inst.InstallError, match="default lakehouse"):
        inst.status()
