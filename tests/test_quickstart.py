"""The install instructions point at the release that is being built."""

import ast
import json
import re
from pathlib import Path

import pytest

import brick_and_batch

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "install_brick_and_batch.ipynb"
pytestmark = pytest.mark.skipif(not NOTEBOOK.exists(), reason="needs the source repository")


def test_wheel_links_match_the_version():
    release = re.sub(r"\.dev\d+$", "", brick_and_batch.__version__)
    for path in (NOTEBOOK, ROOT / "README.md", ROOT / "docs" / "getting-started.md"):
        links = re.findall(r"releases/download/v([^/]+)/brick_and_batch-(.+?)-py3", path.read_text("utf-8"))
        assert links and set(links) == {(release, release)}, path.name


def test_notebook_is_two_cells_that_call_install():
    code = [
        "".join(c["source"])
        for c in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]
        if c["cell_type"] == "code"
    ]
    assert len(code) == 2 and code[0].startswith("%pip install --no-deps ")
    calls = [n for n in ast.walk(ast.parse(code[1])) if isinstance(n, ast.Call)]
    assert [ast.unparse(c.func) for c in calls] == ["brick_and_batch.install"]


def test_links_between_docs_resolve():
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").rglob("*.md")]
    for page in pages:
        for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", page.read_text("utf-8")):
            if not link.startswith(("http", "mailto")):
                assert (page.parent / link).exists(), f"{page.name}: {link}"
