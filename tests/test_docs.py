import json
from pathlib import Path

import pytest

from brick_and_batch.docs import generate_docs, render_all
from brick_and_batch.schema import TABLES

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_committed_docs_are_up_to_date():
    if not (DOCS / "schema.json").exists():
        pytest.skip("docs folder not available (installed package test)")
    assert generate_docs(DOCS, check=True) == 0


def test_schema_json_covers_registry():
    doc = json.loads(render_all()["schema.json"])
    assert {f"{t['schema']}.{t['name']}" for t in doc["tables"]} == set(TABLES)


def test_check_detects_drift(tmp_path):
    assert generate_docs(tmp_path, check=True) == 1
    assert generate_docs(tmp_path) == 0
    assert generate_docs(tmp_path, check=True) == 0
    (tmp_path / "schema.json").write_text("{}")
    assert generate_docs(tmp_path, check=True) == 1
