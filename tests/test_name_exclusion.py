"""Synthetic person names never contain the excluded first name (only its digest is stored)."""

from __future__ import annotations

from importlib import resources

import pytest

from tests._digest import hits, load_digests

DIGESTS = load_digests("name_digests.txt")


def _name_list_files():
    try:
        root = resources.files("brick_and_batch") / "data" / "names"
    except ModuleNotFoundError:
        return []
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.name.endswith(".json")), key=lambda p: p.name)


def test_packaged_name_lists():
    files = _name_list_files()
    if not files:
        pytest.skip("no packaged name lists yet")
    bad = [f.name for f in files if hits([f.read_text(encoding="utf-8")], DIGESTS)]
    assert not bad, f"excluded name found in name list(s): {bad}"


def test_generated_persons():
    try:
        from brick_and_batch.world.people import sample_person_names
    except ImportError:
        pytest.skip("person generation not available yet")
    bad = []
    for country, names in sample_person_names(n=200_000).items():
        if hits(names, DIGESTS):
            bad.append(country)
    assert not bad, f"excluded name generated for countries: {bad}"


def test_generated_run_person_columns(mini_lakehouse):
    c = mini_lakehouse.table("erp.customer")
    bad = []
    for country in sorted(set(c["country_code"].to_pylist())):
        rows = [r for r in c.to_pylist() if r["country_code"] == country]
        texts = [
            f"{r['first_name']} {r['last_name']} {r['company_name'] or ''} {r['email'] or ''}" for r in rows
        ]
        if hits(texts, DIGESTS):
            bad.append(country)
    assert not bad, f"excluded name found in generated customers for: {bad}"
