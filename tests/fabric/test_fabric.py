import base64
import json
import shutil
from pathlib import Path

import pytest

import brick_and_batch
from brick_and_batch.config import ConfigError
from brick_and_batch.fabric import manage as inst
from brick_and_batch.fabric.notebook_template import NOTEBOOK_NAME, notebook_definition, render_notebook
from brick_and_batch.fabric.onelake import LakehouseFiles, OneLakeTarget
from brick_and_batch.fabric.rest import USER_AGENT, FabricApiError, FabricClient, Response

WS = "11111111-1111-1111-1111-111111111111"


class FakeFabric:
    """In-memory Fabric REST API for lakehouses, notebooks, schedules and jobs."""

    def __init__(self, schemas=True):
        self.calls = []
        self.items = {"lakehouses": [], "notebooks": []}
        self.schedules = {}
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
        if parts[0] == "workspaces" and len(parts) == 4 and parts[2] == "lakehouses":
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
            return Response(202, {"Location": f"https://api.fabric.microsoft.com/v1/{path}/x"}, None)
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
        shutil.copytree(src.removeprefix("file:"), self._p(dst), dirs_exist_ok=True)

    def rm(self, path, recurse):
        p = self._p(path)
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _client(fake):
    return FabricClient(token_provider=lambda: "t", transport=fake, sleep=lambda s: None)


def _install(fake, tmp_path, **kw):
    fs = FakeFs(tmp_path)
    return inst.install(
        client=_client(fake),
        workspace_id=WS,
        files_factory=lambda w, lh_id: LakehouseFiles(w, lh_id, fs=fs),
        log=lambda m: None,
        history_start_date="2025-01-01",
        **kw,
    )


def test_install_is_idempotent(tmp_path):
    fake = FakeFabric()
    res = _install(fake, tmp_path)
    assert res["package_uploaded"] and res["changed"]
    cfg = json.loads((tmp_path / "Files/_generator/config.json").read_text())
    assert (
        cfg["seed"] == 42
        and cfg["notebook_id"] == res["notebook_id"]
        and cfg["lakehouse_id"] == res["lakehouse_id"]
    )
    pkg = tmp_path / f"Files/_generator/package/{brick_and_batch.__version__}/brick_and_batch"
    assert (pkg / "__init__.py").exists() and (pkg / "data" / "catalog.json").exists()
    assert len(fake.items["notebooks"]) == 1 and len(fake.schedules[res["notebook_id"]]) == 1
    sched = fake.schedules[res["notebook_id"]][0]["configuration"]
    assert sched["times"] == ["02:00"] and sched["localTimeZoneId"] == "W. Europe Standard Time"
    posts = [c for c in fake.calls if c[0] in ("POST", "PATCH", "DELETE")]
    again = _install(fake, tmp_path, run_now=False)
    assert not again["changed"] and not again["package_uploaded"]
    assert [c for c in fake.calls if c[0] in ("POST", "PATCH", "DELETE")] == posts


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
    assert NOTEBOOK_NAME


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
    _install(fake, tmp_path, run_now=False)
    cfg_path = tmp_path / "Files/_generator/config.json"
    # simulate an installation made by an older release with the same world version
    cfg = json.loads(cfg_path.read_text())
    cfg["package_version"] = "0.0.9"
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
    assert (
        tmp_path / f"Files/_generator/package/{brick_and_batch.__version__}/brick_and_batch/__init__.py"
    ).exists()
    assert any("updateDefinition" in c[1] for c in fake.calls)
    # a different world version is refused unless explicitly allowed
    cfg["world_version"] = brick_and_batch.WORLD_VERSION - 1
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(inst.InstallError):
        inst.upgrade(**kw)
    assert inst.upgrade(allow_world_change=True, **kw)["world_version"] == brick_and_batch.WORLD_VERSION
