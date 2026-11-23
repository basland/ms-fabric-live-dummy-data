"""Benchmark seed and nightly runs.

    python -m brick_and_batch.tools.benchmark --scale 1 --days 365 --nightly 7 --out bench.json

Measures the seed run (``--days`` of history) and then ``--nightly`` single-day runs, with
rows per second, peak memory (RSS) and time spent in appends and MERGEs per table. Every run
runs in its own process, so the peak memory of a nightly run is not hidden by the seed run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

from brick_and_batch.config import GeneratorConfig
from brick_and_batch.runner.runner import run
from brick_and_batch.storage.target import LocalTarget


def _run_once(root: str, cfg: dict, until: str) -> dict:
    """One run in a fresh process, so its peak memory is its own."""
    res = run(
        LocalTarget(Path(root)),
        GeneratorConfig.from_json(cfg),
        until=dt.date.fromisoformat(until),
        log=lambda m: None,
    )
    return res.to_json()


def _in_process(root: Path, cfg: GeneratorConfig, until: dt.date) -> dict:
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1) as pool:
        return pool.apply(_run_once, (str(root), cfg.to_json(), until.isoformat()))


def benchmark(scale: float, days: int, nightly: int, start: dt.date, path: Path | None = None) -> dict:
    root = path or Path(tempfile.mkdtemp(prefix="bb-bench-"))
    cfg = GeneratorConfig(seed=42, scale_factor=scale, history_start_date=start, dirty_data_rate=0.01)
    until = start + dt.timedelta(days=days - 1)
    t0 = time.monotonic()
    seed = _in_process(root, cfg, until)
    seed_s = time.monotonic() - t0
    nights = []
    for i in range(nightly):
        t1 = time.monotonic()
        res = _in_process(root, cfg, until + dt.timedelta(days=i + 1))
        prof = res.get("profile", {})
        nights.append(
            {
                "seconds": round(time.monotonic() - t1, 2),
                "rows": res["total_rows_written"],
                "merge_seconds": round(sum(res["merge_seconds"].values()), 2),
                "rows_rewritten_by_merge": prof.get("rows_rewritten_by_merge"),
                "peak_rss_mb": prof.get("peak_rss_mb"),
                "table_opens": prof.get("table_opens"),
                "phase_seconds": prof.get("phase_seconds"),
            }
        )
    top_merge = sorted(seed["merge_seconds"].items(), key=lambda kv: -kv[1])[:5]
    top_append = sorted(seed["append_seconds"].items(), key=lambda kv: -kv[1])[:5]
    seed_prof = seed.get("profile", {})
    return {
        "scale_factor": scale,
        "history_days": days,
        "seed_seconds": round(seed_s, 1),
        "seed_rows": seed["total_rows_written"],
        "rows_per_second": round(seed["total_rows_written"] / max(seed_s, 1e-9)),
        "seed_peak_rss_mb": seed_prof.get("peak_rss_mb"),
        "seed_phase_seconds": seed_prof.get("phase_seconds"),
        "seed_top_processes": dict(list(seed_prof.get("process_seconds", {}).items())[:10]),
        "nightly": nights,
        "nightly_avg_seconds": round(sum(n["seconds"] for n in nights) / max(len(nights), 1), 2),
        "nightly_max_peak_rss_mb": max((n["peak_rss_mb"] or 0 for n in nights), default=None),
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
