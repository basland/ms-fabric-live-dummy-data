"""Per-day context handed to every process."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

from brick_and_batch.core.rng import Stream
from brick_and_batch.sim.frame import DayOutput
from brick_and_batch.sim.state import State
from brick_and_batch.world.world import World


@dataclass
class Context:
    world: World
    state: State
    day: dt.date
    out: DayOutput
    scratch: dict[str, Any] = field(default_factory=dict)

    @property
    def seed(self) -> int:
        return self.world.seed

    @property
    def ordinal(self) -> int:
        return self.day.toordinal()

    @property
    def scale(self) -> float:
        return float(self.world.config.scale_factor)

    def stream(self, name: str, *keys: int) -> Stream:
        """Stream for one process purpose on this day."""
        return Stream(self.seed, name, self.ordinal, *keys)
