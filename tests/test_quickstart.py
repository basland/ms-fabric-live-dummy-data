"""The one-cell setup: it downloads the right version, installs it and is the same everywhere."""

import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from brick_and_batch.fabric.manage import install

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "install_brick_and_batch.ipynb"
SCRIPT = ROOT / "fabric_setup.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs the source repository")

# Runs in its own process: setup() replaces the imported package. GitHub is a dict of URL suffixes.
DRIVER = """
import io, json, sys, urllib.error, urllib.request, zipfile
script, latest, calls = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
def package(name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("repo-x/README.md", "")
        z.writestr("repo-x/src/brick_and_batch/__init__.py",
                   f"__version__ = {name!r}\\ndef install(**options): return [__version__, options]\\n")
    return buffer.getvalue()
class Reply(io.BytesIO):
    def __init__(self, url, data=b""):
        super().__init__(data)
        self.url = url
    def geturl(self):
        return self.url
def urlopen(url, timeout=None):
    if url.endswith("fabric_setup.py"):
        return Reply(url, open(script, "rb").read())
    if url.endswith("/releases/latest"):
        return Reply(url.replace("/latest", f"/tag/{latest}" if latest else ""))
    for ref in ("heads/main", "tags/v0.1.0", "tags/v0.2.0"):
        if url.endswith(f"/archive/refs/{ref}.zip"):
            return Reply(url, package(ref))
    raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
urllib.request.urlopen = urlopen
exec(sys.argv[4])
results = [setup(**c) for c in calls]
print(json.dumps(results))
"""


def _cell() -> str:
    code = [c for c in json.loads(NOTEBOOK.read_text("utf-8"))["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1
    return "".join(code[0]["source"])


def _setup(*calls, latest=""):
    return subprocess.run(
        [sys.executable, "-c", DRIVER, str(SCRIPT), latest, json.dumps(calls), _cell()],
        capture_output=True,
        text=True,
    )


def test_setup_picks_the_version_and_passes_the_options():
    out = _setup(
        {}, {"version": "0.1.0", "seed": 7}, {"version": "v0.1.0"}, {"version": "main"}, latest="v0.2.0"
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.splitlines()[-1]) == [
        ["tags/v0.2.0", {}],
        ["tags/v0.1.0", {"seed": 7}],
        ["tags/v0.1.0", {}],
        ["heads/main", {}],
    ]


def test_the_cell_sets_the_start_of_the_backfill():
    driver = DRIVER.replace("exec(sys.argv[4])", "exec(sys.argv[4].replace('setup(', 'CELL = setup(', 1))")
    driver = driver.replace("print(json.dumps(results))", "print(json.dumps(CELL))")
    out = subprocess.run(
        [sys.executable, "-c", driver, str(SCRIPT), "", "[]", _cell()], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    options = json.loads(out.stdout.splitlines()[-1])[1]
    assert options == {"scale_factor": 1, "history_start_date": "2024-01-01"}


def test_the_cell_lists_every_option():
    internal = {"client", "files_factory", "workspace_id", "log"}
    options = {*inspect.signature(install).parameters, "version"} - internal
    listed = re.findall(r"^    (?:# )?(\w+)=", _cell(), re.M)
    assert sorted(listed) == sorted(options)
    compile(re.sub(r"^    # (?=\w+=)", "    ", _cell(), flags=re.M), "cell", "exec")


def test_setup_uses_main_until_there_is_a_release():
    out = _setup({"scale_factor": 10})
    assert out.returncode == 0, out.stderr
    assert "no release yet" in out.stdout
    assert json.loads(out.stdout.splitlines()[-1]) == [["heads/main", {"scale_factor": 10}]]


def test_unknown_version_is_reported():
    out = _setup({"version": "9.9.9"})
    assert out.returncode == 1 and "Version '9.9.9' does not exist" in out.stderr


def test_the_same_cell_everywhere():
    for path in (ROOT / "README.md", ROOT / "docs" / "getting-started.md"):
        assert f"```python\n{_cell()}\n```" in path.read_text("utf-8"), path.name


def test_links_between_docs_resolve():
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").rglob("*.md")]
    for page in pages:
        for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", page.read_text("utf-8")):
            if not link.startswith(("http", "mailto")):
                assert (page.parent / link).exists(), f"{page.name}: {link}"
