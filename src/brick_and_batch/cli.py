"""Command-line interface: ``brick-and-batch run|status|reset|docs``."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Sequence

from brick_and_batch._version import WORLD_VERSION, __version__

DEFAULT_TARGET = "local_lakehouse"


def _date(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brick-and-batch",
        description="Live ERP/CRM dummy data for Microsoft Fabric. Generates into a local folder in "
        "lakehouse layout (Tables/erp, Tables/crm, Files/_generator).",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__} (world {WORLD_VERSION})"
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="generate every missing day up to --until (default: yesterday)")
    p_run.add_argument(
        "--target", default=DEFAULT_TARGET, help=f"lakehouse folder (default: {DEFAULT_TARGET})"
    )
    p_run.add_argument("--seed", type=int, help="random seed (default 42; locked at the first run)")
    p_run.add_argument(
        "--scale", type=float, help="scale factor (default 1; tiers 1/10/100/1000, max 200000; locked)"
    )
    p_run.add_argument(
        "--start", type=_date, help="history start date YYYY-MM-DD (default Jan 1 two years ago; locked)"
    )
    p_run.add_argument("--dirty-rate", type=float, help="dirty-data rate 0..1 (default 0.01; locked)")
    p_run.add_argument("--until", type=_date, help="last business day to generate (default: yesterday)")
    p_run.add_argument("--max-days", type=int, help="generate at most this many days")
    p_run.add_argument(
        "--time-budget", type=float, help="stop after the current chunk once this many minutes passed"
    )
    p_run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes that simulate the companies in parallel (decided at the first run; default 1)",
    )
    p_run.add_argument("--world", choices=["full", "mini"], default="full", help=argparse.SUPPRESS)

    p_status = sub.add_parser("status", help="show parameters, progress and row counts")
    p_status.add_argument("--target", default=DEFAULT_TARGET)

    p_reset = sub.add_parser("reset", help="delete all generated tables and state")
    p_reset.add_argument("--target", default=DEFAULT_TARGET)
    p_reset.add_argument("--yes", action="store_true", help="confirm deletion")

    p_docs = sub.add_parser("docs", help="generate the data dictionary, ERDs and schema.json")
    p_docs.add_argument("--out", default="docs", help="output folder (default: docs)")
    p_docs.add_argument("--check", action="store_true", help="fail if the committed docs are out of date")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        from brick_and_batch.api import run_local

        kwargs = {}
        if args.world == "mini":
            from brick_and_batch.sim.simulation import factory
            from brick_and_batch.world.world import MINI

            kwargs["simulation_factory"] = factory(MINI)
        result = run_local(
            args.target,
            seed=args.seed,
            scale_factor=args.scale,
            history_start_date=args.start,
            dirty_data_rate=args.dirty_rate,
            until=args.until,
            max_days=args.max_days,
            time_budget_minutes=args.time_budget,
            workers=args.workers,
            **kwargs,
        )
        print(json.dumps(result.to_json(), indent=2))
        return 0
    if args.command == "status":
        from brick_and_batch.api import status

        print(json.dumps(status(args.target), indent=2, default=str))
        return 0
    if args.command == "reset":
        from brick_and_batch.api import reset

        if not args.yes:
            print("reset deletes all generated tables and state; add --yes to confirm", file=sys.stderr)
            return 2
        print(json.dumps(reset(args.target, confirm=True), indent=2))
        return 0
    if args.command == "docs":
        from brick_and_batch.docs import generate_docs

        return generate_docs(args.out, check=args.check)
    return 2
