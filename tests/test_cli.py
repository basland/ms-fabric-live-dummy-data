import json

from brick_and_batch.cli import main


def test_cli_run_status_reset(tmp_path, capsys):
    target = str(tmp_path / "lh")
    args = [
        "run",
        "--target",
        target,
        "--world",
        "mini",
        "--seed",
        "5",
        "--scale",
        "0.1",
        "--start",
        "2026-01-01",
        "--dirty-rate",
        "0",
        "--until",
        "2026-01-05",
    ]
    assert main(args) == 0
    capsys.readouterr()
    assert main(["status", "--target", target]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["installed"] and status["last_completed_date"] == "2026-01-05"
    assert status["parameters"]["seed"] == 5
    assert status["row_counts"]["erp.pos_transaction"] > 0
    assert main(["run", "--target", target, "--world", "mini", "--until", "2026-01-05"]) == 0
    assert '"status": "up_to_date"' in capsys.readouterr().out
    assert main(["reset", "--target", target]) == 2
    assert main(["reset", "--target", target, "--yes"]) == 0
    capsys.readouterr()
    assert main(["status", "--target", target]) == 0
    assert json.loads(capsys.readouterr().out)["installed"] is False


def test_scale_factor_limits():
    import pytest

    from brick_and_batch.config import MAX_SCALE_FACTOR, ConfigError, GeneratorConfig

    assert GeneratorConfig(scale_factor=MAX_SCALE_FACTOR).scale_factor == 200_000
    for bad in (0, -1, MAX_SCALE_FACTOR + 1):
        with pytest.raises(ConfigError):
            GeneratorConfig(scale_factor=bad)
