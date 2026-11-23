"""Golden fingerprints: a change of generated data must come with a WORLD_VERSION bump.

Fingerprints are kept per platform (floating-point library differences between CPU types can
shift rare roundings). Regenerate after an intended data change and a WORLD_VERSION bump with
``UPDATE_GOLDEN=1 pytest tests/integration/test_golden.py``.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
from pathlib import Path

import pytest

from brick_and_batch import WORLD_VERSION
from brick_and_batch.runner.runner import run
from brick_and_batch.schema import TABLES
from brick_and_batch.sim.simulation import factory
from brick_and_batch.storage.delta_store import DeltaStore
from brick_and_batch.storage.target import LocalTarget
from brick_and_batch.tools.fingerprint import fingerprints
from brick_and_batch.world.world import MINI
from tests.sim_fixtures import MINI_CFG

GOLDEN = Path(__file__).parent.parent / "data" / "golden_fingerprints.json"
PLATFORM = f"{sys.platform}-{platform.machine()}"


def test_golden_fingerprints(tmp_path):
    cfg = MINI_CFG.replace(dirty_data_rate=0.05)
    run(
        LocalTarget(tmp_path),
        cfg,
        until=dt.date(2025, 12, 14),
        simulation_factory=factory(MINI),
        log=lambda m: None,
    )
    fp = fingerprints(DeltaStore(LocalTarget(tmp_path)), TABLES.values())
    golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    key = f"world-{WORLD_VERSION}"
    if os.environ.get("UPDATE_GOLDEN"):
        golden.setdefault(key, {})[PLATFORM] = fp
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
        pytest.skip("golden fingerprints updated")
    expected = golden.get(key, {}).get(PLATFORM)
    if expected is None:
        if os.environ.get("REQUIRE_GOLDEN"):
            pytest.fail(
                f"no golden fingerprints for {key} on {PLATFORM}: record them with UPDATE_GOLDEN=1 on this "
                "platform (the CI job 'determinism' uploads them as an artifact)"
            )
        pytest.skip(f"no golden fingerprints for {key} on {PLATFORM}")
    changed = sorted(k for k in set(fp) | set(expected) if fp.get(k) != expected.get(k))
    assert not changed, (
        f"Generated data changed for {changed} without a WORLD_VERSION bump. If the change is intended, "
        "bump WORLD_VERSION in src/brick_and_batch/_version.py and regenerate with UPDATE_GOLDEN=1."
    )
