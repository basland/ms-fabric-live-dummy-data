"""Generator parameters.

The four user parameters are locked at install (seed run): changing them later would change
history, so a mismatch is refused unless the user resets.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from brick_and_batch._version import WORLD_VERSION, __version__

SCALE_TIERS = (1, 10, 100, 1000, 10_000, 40_000, 100_000, 200_000)
MAX_SCALE_FACTOR = 200_000  # ~490 billion store receipt lines per year (see docs/scale-factors.md)
SINGLE_NODE_SCALE_LIMIT = 1_000


class ConfigError(ValueError):
    pass


LARGE_TIER_HISTORY_DAYS = 30


def default_history_start(today: dt.date | None = None, scale_factor: float = 1) -> dt.date:
    """January 1, two years before today; for tiers above the single-node limit 30 days, because a
    year of history there is billions of rows."""
    today = today or dt.date.today()
    if float(scale_factor) > SINGLE_NODE_SCALE_LIMIT:
        return today - dt.timedelta(days=LARGE_TIER_HISTORY_DAYS)
    return dt.date(today.year - 2, 1, 1)


def supported_days(seed: int, store_scale: float = 1.0) -> tuple[dt.date, dt.date]:
    """First and last day the world of a seed supports: from the first day on which every company
    has an open store and the catalog has a range, up to the last year of planned product launches."""
    from brick_and_batch.world import catalog, network

    first = max(catalog.FIRST_DAY, network.earliest_day(seed, store_scale))
    return first, min(catalog.LAST_DAY, network.LAST_DAY)


def check_history_start(seed: int, start: dt.date, store_scale: float = 1.0) -> None:
    first, last = supported_days(seed, store_scale)
    if start < first:
        raise ConfigError(
            f"history_start_date must be on or after {first} for seed {seed}: before that day not every "
            "company has an open store (or the product range is not launched yet)"
        )
    if start > last:
        raise ConfigError(
            f"history_start_date must be on or before {last}: the world is generated up to {last}"
        )


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    scale_factor: float = 1
    history_start_date: dt.date = None  # type: ignore[assignment]  # None: the default for the scale factor
    dirty_data_rate: float = 0.01
    world_version: int = WORLD_VERSION

    def __post_init__(self) -> None:
        if self.history_start_date is None:
            object.__setattr__(
                self, "history_start_date", default_history_start(scale_factor=self.scale_factor)
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ConfigError("seed must be a non-negative integer")
        if not (0 < float(self.scale_factor) <= MAX_SCALE_FACTOR):
            raise ConfigError(
                f"scale_factor must be > 0 and at most {MAX_SCALE_FACTOR:,} (tiers 1, 10, 100, 1000, ...)"
            )
        if not (0.0 <= float(self.dirty_data_rate) <= 1.0):
            raise ConfigError("dirty_data_rate must be between 0 and 1")
        if not isinstance(self.history_start_date, dt.date):
            raise ConfigError("history_start_date must be a date")
        check_history_start(self.seed, self.history_start_date)

    @property
    def locked(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "scale_factor": float(self.scale_factor),
            "history_start_date": self.history_start_date.isoformat(),
            "dirty_data_rate": float(self.dirty_data_rate),
            "world_version": self.world_version,
        }

    def to_json(self) -> dict[str, Any]:
        return {**self.locked, "package_version": __version__}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> GeneratorConfig:
        return cls(
            seed=int(data["seed"]),
            scale_factor=float(data["scale_factor"]),
            history_start_date=dt.date.fromisoformat(data["history_start_date"]),
            dirty_data_rate=float(data["dirty_data_rate"]),
            world_version=int(data.get("world_version", WORLD_VERSION)),
        )

    def replace(self, **changes: Any) -> GeneratorConfig:
        return GeneratorConfig(**{**asdict(self), **changes})

    # chunk = commit unit, always ending on a day boundary. Chosen by volume: rows are appended
    # whenever the row budget is reached, but updates are merged once per chunk, so longer chunks
    # mean fewer MERGEs, snapshots and commit points. About 0.1 M rows a day per scale factor.
    # A week up to 3,000: on Fabric (F16, 16 vCores) a daily MERGE at scale factor 1,000 rewrites
    # the whole current month of the patched tables every day, and the merges became the limit
    # after two weeks of a backfill. A run checks its time budget only between chunks, so above
    # 3,000 (more than about 10 minutes per simulated day) a chunk stays one day.
    @property
    def chunk_unit(self) -> str:
        if self.scale_factor <= 30:
            return "month"
        if self.scale_factor <= 3_000:
            return "week"
        return "day"


def read_config(path: Path) -> GeneratorConfig | None:
    if not path.exists():
        return None
    return GeneratorConfig.from_json(json.loads(path.read_text(encoding="utf-8")))


def write_config(path: Path, config: GeneratorConfig, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**config.to_json(), **(extra or {})}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def check_locked(existing: GeneratorConfig, requested: GeneratorConfig) -> None:
    diffs = {k: (v, requested.locked[k]) for k, v in existing.locked.items() if requested.locked[k] != v}
    if diffs:
        detail = ", ".join(f"{k}: installed {a!r}, requested {b!r}" for k, (a, b) in diffs.items())
        raise ConfigError(
            f"Locked parameters differ from the installed generator ({detail}). "
            "Changing them would rewrite history; reset first (reset=True) to start over."
        )
