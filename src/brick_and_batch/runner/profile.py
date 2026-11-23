"""Run profile: where a run spends its time and memory.

Every run records seconds and peak memory per phase (world build, recovery, state load,
simulation, publish, appends, merges, snapshots, maintenance), seconds per simulation process,
rows updated and rewritten per MERGE and the number of Delta table opens. The profile is part of
the run log and of ``status()``.

Peak memory per phase comes from a sampler thread reading the resident set size (Linux, which
includes Fabric); elsewhere it falls back to the process high-water mark at the end of a phase.
"""

from __future__ import annotations

import contextlib
import resource
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_PAGE = 4096
_STATM = Path("/proc/self/statm")


def current_rss_mb() -> float | None:
    """Resident set size now (Linux only)."""
    try:
        return int(_STATM.read_text().split()[1]) * _PAGE / 2**20
    except (OSError, ValueError, IndexError):
        return None


def peak_rss_mb() -> float:
    """High-water mark of the resident set size of this process."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


class Profile:
    def __init__(self, sample_every: float = 0.2) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self.peak_mb: dict[str, float] = defaultdict(float)
        self.processes: dict[str, float] = defaultdict(float)
        self.merges: dict[str, dict[str, int]] = {}
        self.table_opens = 0
        self._stacks: dict[int, list[str]] = {}  # one phase stack per thread
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if current_rss_mb() is not None and sample_every > 0:
            self._thread = threading.Thread(
                target=self._sample, args=(sample_every,), name="run-profile-sampler", daemon=True
            )
            self._thread.start()

    def _sample(self, every: float) -> None:
        while not self._stop.wait(every):
            rss = current_rss_mb()
            if rss is None:
                continue
            with self._lock:
                active = [st[-1] for st in self._stacks.values() if st]
                for name in active:
                    self.peak_mb[name] = max(self.peak_mb[name], rss)

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time a phase. Phases of different threads (simulation, writer) overlap, so their
        seconds can add up to more than the wall-clock time of the run."""
        with self._lock:
            stack = self._stacks.setdefault(threading.get_ident(), [])
        stack.append(name)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            rss = current_rss_mb() if self._thread is not None else peak_rss_mb()
            with self._lock:
                self.seconds[name] += elapsed
                if rss is not None:
                    self.peak_mb[name] = max(self.peak_mb[name], rss)
            stack.pop()

    def add_processes(self, seconds: dict[str, float]) -> None:
        for k, v in seconds.items():
            self.processes[k] += v

    def add_merge(self, table: str, metrics: dict[str, Any]) -> None:
        with self._lock:
            m = self.merges.setdefault(
                table, {"merges": 0, "updated": 0, "rewritten": 0, "files_rewritten": 0}
            )
            m["merges"] += 1
            m["updated"] += int(metrics.get("num_target_rows_updated") or 0)
            m["rewritten"] += int(metrics.get("num_target_rows_copied") or 0)
            m["files_rewritten"] += int(metrics.get("num_target_files_removed") or 0)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def to_json(self) -> dict[str, Any]:
        return {
            "phase_seconds": {k: round(v, 3) for k, v in sorted(self.seconds.items(), key=lambda kv: -kv[1])},
            "phase_peak_rss_mb": {k: round(v) for k, v in sorted(self.peak_mb.items())},
            "peak_rss_mb": round(max([peak_rss_mb(), *self.peak_mb.values()])),
            "process_seconds": {
                k: round(v, 3) for k, v in sorted(self.processes.items(), key=lambda kv: -kv[1])
            },
            "merges": dict(sorted(self.merges.items())),
            "rows_rewritten_by_merge": sum(m["rewritten"] for m in self.merges.values()),
            "table_opens": self.table_opens,
        }
