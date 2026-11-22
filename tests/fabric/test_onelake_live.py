"""Run the MINI world against a real OneLake lakehouse (marked ``fabric``).

Needs FABRIC_WORKSPACE_ID, FABRIC_LAKEHOUSE_ID and a storage token in ONELAKE_TOKEN.
"""

import datetime as dt
import os

import pytest

pytestmark = pytest.mark.fabric


def test_mini_world_on_onelake(tmp_path):
    ws, lh, token = (
        os.environ.get(k) for k in ("FABRIC_WORKSPACE_ID", "FABRIC_LAKEHOUSE_ID", "ONELAKE_TOKEN")
    )
    if not (ws and lh and token):
        pytest.skip("OneLake credentials not configured")
    from brick_and_batch.fabric.onelake import OneLakeTarget
    from brick_and_batch.runner.runner import run
    from brick_and_batch.sim.simulation import factory
    from brick_and_batch.world.world import MINI
    from tests.sim_fixtures import MINI_CFG

    target = OneLakeTarget(ws, lh, mount=tmp_path, token_provider=lambda: token)
    res = run(target, MINI_CFG, until=dt.date(2025, 12, 7), simulation_factory=factory(MINI), log=print)
    assert res.days_generated == 7
    assert (
        run(target, MINI_CFG, until=dt.date(2025, 12, 7), simulation_factory=factory(MINI)).status
        == "up_to_date"
    )
