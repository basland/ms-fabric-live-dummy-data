import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from brick_and_batch.schema import TABLES
from brick_and_batch.storage.delta_store import DeltaStore, dedupe_last
from brick_and_batch.storage.target import LocalTarget

UTC = dt.timezone.utc
T = TABLES["erp.code_list"]
W = TABLES["erp.warehouse"]


def _code_rows(ids):
    n = len(ids)
    ts = pa.array([dt.datetime(2026, 1, 1, tzinfo=UTC)] * n, pa.timestamp("us", "UTC"))
    return pa.table(
        {
            "code_list_id": pa.array(ids, pa.int64()),
            "list_name": ["x"] * n,
            "code": [f"c{i}" for i in ids],
            "description": ["d"] * n,
            "sort_order": pa.array(range(n), pa.int32()),
            "created_on": ts,
            "modified_on": ts,
            "is_deleted": [False] * n,
        }
    )


def test_create_append_restore(tmp_path):
    store = DeltaStore(LocalTarget(tmp_path))
    assert not store.exists(T) and store.version(T) is None
    assert store.create(T, {"run_id": "r"}) == 0
    assert (tmp_path / "Tables" / "erp" / "code_list" / "_delta_log").is_dir()
    assert store.append(T, _code_rows([1, 2]), {"chunk_seq": "1"}) == 1
    assert store.append(T, _code_rows([3]), {"chunk_seq": "2"}) == 2
    assert store.read(T).num_rows == 3
    assert store.restore(T, 1, {}) == 3
    assert sorted(store.read(T).column("code_list_id").to_pylist()) == [1, 2]
    hist = store.history(T)
    assert [h["operation"] for h in hist] == ["CREATE TABLE", "WRITE", "WRITE", "RESTORE"]
    assert all(h["generator"] == "brick-and-batch" for h in hist)
    assert hist[1]["chunk_seq"] == "1"
    # creating again is a no-op
    assert store.create(T, {}) == 3


def test_merge_patches(tmp_path):
    store = DeltaStore(LocalTarget(tmp_path))
    store.create(W, {})
    n = 3
    d = pa.array([dt.date(2025, 1, 1)] * n, pa.date32())
    ts = pa.array([dt.datetime(2026, 1, 1, tzinfo=UTC)] * n, pa.timestamp("us", "UTC"))
    rows = pa.table(
        {
            "warehouse_id": pa.array([1, 2, 3], pa.int64()),
            "company_id": pa.array([1, 1, 1], pa.int64()),
            "warehouse_code": ["NL001", "NL002", "NL900"],
            "name": ["a", "b", "c"],
            "warehouse_type": ["STORE", "STORE", "DC"],
            "street": [None] * n,
            "house_number": [None] * n,
            "postal_code": [None] * n,
            "city": [None] * n,
            "country_code": ["NL"] * n,
            "opened_on": d,
            "closed_on": pa.array([None] * n, pa.date32()),
            "sales_area_m2": pa.array([1, 2, None], pa.int32()),
            "register_count": pa.array([1, 2, None], pa.int32()),
            "created_on": ts,
            "modified_on": ts,
            "is_deleted": [False] * n,
        }
    )
    store.append(W, rows, {})
    later = pa.array([dt.datetime(2026, 2, 1, tzinfo=UTC)] * 3, pa.timestamp("us", "UTC"))
    patches = pa.table(
        {
            "warehouse_id": pa.array([2, 3, 2], pa.int64()),
            "closed_on": pa.array([dt.date(2026, 1, 1), None, dt.date(2026, 1, 31)], pa.date32()),
            "modified_on": later,
            "is_deleted": [False, False, True],
        }
    )
    store.merge_patches(W, patches, {})
    out = store.read(W).sort_by("warehouse_id").to_pydict()
    assert out["closed_on"] == [None, dt.date(2026, 1, 31), None]
    assert out["is_deleted"] == [False, True, False]
    assert out["name"] == ["a", "b", "c"]
    assert out["modified_on"][0] == dt.datetime(2026, 1, 1, tzinfo=UTC)


def test_dedupe_last():
    t = pa.table({"k": [3, 1, 3, 2, 1], "v": ["a", "b", "c", "d", "e"]})
    out = dedupe_last(t, "k").to_pydict()
    assert out == {"k": [1, 2, 3], "v": ["e", "d", "c"]}


def test_empty_writes_rejected(tmp_path):
    store = DeltaStore(LocalTarget(tmp_path))
    store.create(T, {})
    with pytest.raises(ValueError):
        store.append(T, _code_rows([]), {})
    assert np.int64(0) == 0
