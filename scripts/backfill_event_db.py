#!/usr/bin/env python
"""Backfill the SQLite event mirror from the JSONL event log.

Usage:
    PYTHONPATH=src python scripts/backfill_event_db.py \\
        --events results/live-events.jsonl --db results/live-events.db
"""

from __future__ import annotations

import argparse
from pathlib import Path

from visionfare.events.event_logger import backfill_event_db, read_event_log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="results/live-events.jsonl")
    parser.add_argument("--db", default="results/live-events.db")
    args = parser.parse_args()

    events = read_event_log(args.events)
    inserted = backfill_event_db(args.db, events)
    print(f"backfilled {inserted} new event(s) into {args.db} (log had {len(events)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
