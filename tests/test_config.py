import datetime as dt

from brick_and_batch.config import GeneratorConfig, default_history_start


def test_default_history_depends_on_tier():
    today = dt.date(2026, 11, 23)
    assert default_history_start(today) == dt.date(2024, 1, 1)
    assert default_history_start(today, scale_factor=10_000) == dt.date(2026, 10, 24)
    big = GeneratorConfig(scale_factor=40_000)
    assert (dt.date.today() - big.history_start_date).days == 30
    assert big.replace(seed=1).history_start_date == big.history_start_date
    assert GeneratorConfig(history_start_date=dt.date(2025, 1, 1)).history_start_date == dt.date(2025, 1, 1)


def test_chunk_unit_by_scale_factor():
    """Weekly chunks (fewer MERGEs) up to scale factor 3,000; a day above, so a run can still stop
    at its time budget between chunks."""
    units = {
        sf: GeneratorConfig(scale_factor=sf).chunk_unit for sf in (1, 30, 31, 300, 1000, 3000, 3001, 10_000)
    }
    assert units == {
        1: "month",
        30: "month",
        31: "week",
        300: "week",
        1000: "week",
        3000: "week",
        3001: "day",
        10_000: "day",
    }
