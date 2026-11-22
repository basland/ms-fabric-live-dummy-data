"""Generator parameters.

The four user parameters are locked at install (seed run): changing them later would change
history, so a mismatch is refused unless the user resets.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from brick_and_batch._version import WORLD_VERSION, __version__

SCALE_TIERS = (1, 10, 100, 1000, 10_000, 40_000, 100_000, 200_000)
MAX_SCALE_FACTOR = 200_000  # ~490 billion store receipt lines per year (see docs/scale-factors.md)
SINGLE_NODE_SCALE_LIMIT = 1_000


class ConfigError(ValueError):
    pass


def default_history_start(today: dt.date | None = None) -> dt.date:
    """January 1, two years before today."""
    today = today or dt.date.today()
    return dt.date(today.year - 2, 1, 1)


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    scale_factor: float = 1
    history_start_date: dt.date = field(default_factory=default_history_start)
    dirty_data_rate: float = 0.01
    world_version: int = WORLD_VERSION

    def __post_init__(self) -> None:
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
        if self.history_start_date < dt.date(2000, 1, 1):
            raise ConfigError("history_start_date must be on or after 2000-01-01")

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

    # chunk = commit unit, always ending on a day boundary
    @property
    def chunk_unit(self) -> str:
        if self.scale_factor <= 3:
            return "month"
        if self.scale_factor <= 30:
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
