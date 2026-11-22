import subprocess
import sys

import brick_and_batch


def test_version_exposed():
    assert isinstance(brick_and_batch.__version__, str)
    assert isinstance(brick_and_batch.WORLD_VERSION, int)


def test_cli_help_runs():
    out = subprocess.run(
        [sys.executable, "-m", "brick_and_batch", "--help"], capture_output=True, text=True, check=True
    )
    assert "brick-and-batch" in out.stdout
