"""Benchmark seed and nightly runs.

    python -m brick_and_batch.tools.benchmark --scale 1 --days 365 --nightly 7 --out bench.json

Measures the seed run (``--days`` of history) and then ``--nightly`` single-day runs, with
rows per second, peak memory (RSS) and time spent in appends and MERGEs per table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.runner.runner import run
from brick_and_batch.storage.target import LocalTarget


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def benchmark(scale: float, days: int, nightly: int, start: dt.date, path: Path | None = None) -> dict:
    root = path or Path(tempfile.mkdtemp(prefix="bb-bench-"))
    cfg = GeneratorConfig(seed=42, scale_factor=scale, history_start_date=start, dirty_data_rate=0.01)
    until = start + dt.timedelta(days=days - 1)
    t0 = time.monotonic()
    seed = run(LocalTarget(root), cfg, until=until, log=lambda m: None).to_json()
    seed_s = time.monotonic() - t0
    nights = []
    for i in range(nightly):
        t1 = time.monotonic()
        res = run(
            LocalTarget(root), cfg, until=until + dt.timedelta(days=i + 1), log=lambda m: None
        ).to_json()
        nights.append(
            {
                "seconds": round(time.monotonic() - t1, 2),
                "rows": res["total_rows_written"],
                "merge_seconds": sum(res["merge_seconds"].values()),
            }
        )
    top_merge = sorted(seed["merge_seconds"].items(), key=lambda kv: -kv[1])[:5]
    top_append = sorted(seed["append_seconds"].items(), key=lambda kv: -kv[1])[:5]
    return {
        "scale_factor": scale,
        "history_days": days,
        "seed_seconds": round(seed_s, 1),
        "seed_rows": seed["total_rows_written"],
        "rows_per_second": round(seed["total_rows_written"] / max(seed_s, 1e-9)),
        "nightly": nights,
        "nightly_avg_seconds": round(sum(n["seconds"] for n in nights) / max(len(nights), 1), 2),
        "peak_rss_mb": round(_peak_rss_mb()),
        "top_merge_seconds": top_merge,
        "top_append_seconds": top_append,
        "path": str(root),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=float, default=1)
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--nightly", type=int, default=3)
    p.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    p.add_argument("--out")
    args = p.parse_args(argv)
    res = benchmark(args.scale, args.days, args.nightly, args.start)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
