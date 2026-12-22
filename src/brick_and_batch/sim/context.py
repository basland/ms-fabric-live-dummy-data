"""Per-day context handed to every process."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

from brick_and_batch.core.rng import Stream
from brick_and_batch.sim.frame import DayOutput
from brick_and_batch.sim.state import State
from brick_and_batch.world.world import World

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class Context:
    world: World
    state: State
    day: dt.date
    out: DayOutput
    scratch: dict[str, Any] = field(default_factory=dict)
    threads: int = 1  # threads for work that is independent per store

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

    def map_out(self, fn: Callable[[T, DayOutput], None], items: Iterable[T]) -> None:
        """:meth:`map` for work that emits rows: every item writes to its own output, and the
        outputs are appended in order."""

        def run(item: T) -> DayOutput:
            out = DayOutput(convert=self.out.convert)
            fn(item, out)
            return out

        for out in self.map(run, items):
            self.out.extend(out)

    def map(self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        """``fn`` of every item, in order; in threads when there are any to spare. Only for work
        that gives the same result in any order (numpy and pyarrow release the GIL)."""
        items = list(items)
        if self.threads <= 1 or len(items) <= 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=min(self.threads, len(items))) as pool:
            return list(pool.map(fn, items))
