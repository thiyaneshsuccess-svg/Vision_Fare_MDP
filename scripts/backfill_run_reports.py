#!/usr/bin/env python
"""Backfill zero session counts in historical run reports.

Usage:
    PYTHONPATH=src python scripts/backfill_run_reports.py \\
        --events results/live-events.jsonl --db results/live-events.db
"""

from __future__ import annotations

import argparse
from pathlib import Path

from visionfare.evaluation.run_report import backfill_run_reports


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="results/live-events.jsonl")
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    db_path = Path(args.db) if args.db else None
    updated = backfill_run_reports(args.events, db_path)
    print(f"backfilled session counts in {updated} run report(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())