"""Fault injection for crash-recovery tests.

A :class:`Faults` object names one fault point and after how many hits it fires. The runner
calls :meth:`Faults.hit` at every fault point; when the configured point is reached for the
configured time, :class:`InjectedFault` is raised. It derives from ``BaseException`` so no
``except Exception`` in the code under test can swallow it, like a real crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field

POINTS = (
    "after_table_write",
    "between_flushes",
    "after_snapshot_before_progress",
    "after_progress",
    "after_catch_up_vacuum",
    "during_maintenance",
    "during_restore",
)


class InjectedFault(BaseException):
    pass


@dataclass
class Faults:
    point: str | None = None
    at_hit: int = 1
    hits: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.point is not None and self.point not in POINTS:
            raise ValueError(f"unknown fault point {self.point}")

    def hit(self, point: str) -> None:
        self.hits[point] = self.hits.get(point, 0) + 1
        if point == self.point and self.hits[point] == self.at_hit:
            raise InjectedFault(f"injected fault at {point} #{self.at_hit}")


NO_FAULTS = Faults()
