"""Measured facts about one pipeline run, written beside its event log (Day 6).

``scripts/run_video.py`` times ``pipeline.run()`` and writes one small JSON
object beside the log it wrote, named ``<log stem>.<video_id>.run.json``::

    {"elapsed_seconds": 8.02, "frames": 20, "schema_version": 1, "video_id": "clip"}

``scripts/evaluate.py`` reads that report to report the measured FPS for an
existing log, so scoring a log never reruns the pipeline and never estimates
speed from the clip's frame rate. The clip id is in the file name, so several
clips in one log can each keep their own measurement. A missing report means
the FPS is not reported, never guessed; an unreadable one (wrong schema,
unknown or missing key, non-positive value) is refused rather than used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .metrics import frames_per_second

from ..events.event_logger import read_event_db, read_event_log

RUN_REPORT_SCHEMA_VERSION = 1
_REPORT_KEYS = frozenset(
    {"schema_version", "video_id", "frames", "elapsed_seconds", "sessions_opened"}
)
_OPTIONAL_KEYS = frozenset({"sessions_opened"})


class RunReportError(RuntimeError):
    """Raised when a run report is missing, unreadable or invalid."""


@dataclass(frozen=True, slots=True)
class RunReport:
    """The measured frames and wall-clock seconds of one pipeline run."""

    video_id: str
    frames: int
    elapsed_seconds: float
    sessions_opened: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.video_id, str) or not self.video_id.strip():
            raise ValueError(
                f"video_id must be a non-empty string, got {self.video_id!r}"
            )
        if (
            isinstance(self.frames, bool)
            or not isinstance(self.frames, int)
            or self.frames <= 0
        ):
            raise ValueError(
                f"frames must be a positive integer, got {self.frames!r}"
            )
        if (
            isinstance(self.elapsed_seconds, bool)
            or not isinstance(self.elapsed_seconds, (int, float))
            or self.elapsed_seconds <= 0
        ):
            raise ValueError(
                "elapsed_seconds must be positive, "
                f"got {self.elapsed_seconds!r}"
            )
        if (
            isinstance(self.sessions_opened, bool)
            or not isinstance(self.sessions_opened, int)
            or self.sessions_opened < 0
        ):
            raise ValueError(
                f"sessions_opened must be a non-negative integer, "
                f"got {self.sessions_opened!r}"
            )

    @property
    def fps(self) -> float:
        return frames_per_second(self.frames, self.elapsed_seconds)


def run_report_path(event_log: str | Path, video_id: str) -> Path:
    """Where the run report for ``video_id`` sits beside ``event_log``."""
    if not isinstance(video_id, str) or not video_id.strip():
        raise RunReportError(
            f"video_id must be a non-empty string, got {video_id!r}"
        )
    log_path = Path(event_log)
    return log_path.with_name(f"{log_path.stem}.{video_id}.run.json")


def write_run_report(
    path: str | Path,
    *,
    video_id: str,
    frames: int,
    elapsed_seconds: float,
    sessions_opened: int = 0,
) -> RunReport:
    """Validate and write one run report, returning what was written."""
    try:
        report = RunReport(
            video_id=video_id,
            frames=frames,
            elapsed_seconds=elapsed_seconds,
            sessions_opened=sessions_opened,
        )
    except ValueError as exc:
        raise RunReportError(str(exc)) from exc

    record = {
        "schema_version": RUN_REPORT_SCHEMA_VERSION,
        "video_id": report.video_id,
        "frames": report.frames,
        "elapsed_seconds": float(report.elapsed_seconds),
        "sessions_opened": report.sessions_opened,
    }
    report_path = Path(path)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise RunReportError(
            f"cannot write run report {report_path}: {exc}"
        ) from exc
    return report


def load_run_report(path: str | Path) -> RunReport:
    """Read one run report, refusing anything this code did not write."""
    report_path = Path(path)
    if not report_path.is_file():
        raise RunReportError(f"{report_path}: run report not found")
    try:
        text = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RunReportError(
            f"{report_path}: cannot read run report: {exc}"
        ) from exc
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RunReportError(f"{report_path}: not JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise RunReportError(
            f"{report_path}: must be a JSON object, "
            f"got {type(record).__name__}"
        )
    version = record.get("schema_version")
    if version != RUN_REPORT_SCHEMA_VERSION:
        raise RunReportError(
            f"{report_path}: schema_version {version!r}, but this code writes "
            f"{RUN_REPORT_SCHEMA_VERSION}"
        )
    unknown = sorted(set(record) - _REPORT_KEYS)
    if unknown:
        raise RunReportError(
            f"{report_path}: unknown key(s) {', '.join(unknown)}"
        )
    required = _REPORT_KEYS - {"schema_version"} - _OPTIONAL_KEYS
    missing = sorted(required - set(record))
    if missing:
        raise RunReportError(
            f"{report_path}: missing key(s) {', '.join(missing)}"
        )
    try:
        return RunReport(
            video_id=record["video_id"],
            frames=record["frames"],
            elapsed_seconds=record["elapsed_seconds"],
            sessions_opened=record.get("sessions_opened", 0),
        )
    except ValueError as exc:
        raise RunReportError(f"{report_path}: {exc}") from exc


def backfill_run_reports(
    event_log: str | Path, db_path: str | Path | None = None
) -> int:
    """Backfill missing/zero session counts with distinct-track proxies.

    Older run reports predate session tracking and carry ``sessions_opened=0``.
    Where the event log has detections for that run, the number of distinct
    track IDs is used as a proxy for the sessions that were opened. Reports
    that already record a non-zero count are left untouched.
    """
    from collections import defaultdict

    try:
        events = list(read_event_log(event_log))
    except Exception:  # noqa: BLE001
        events = []
    if db_path is not None:
        try:
            db_events = list(read_event_db(db_path))
        except Exception:  # noqa: BLE001
            db_events = []
        seen: set[str] = {getattr(e, "event_id", "") for e in events}
        for event in db_events:
            if getattr(event, "event_id", "") not in seen:
                seen.add(getattr(event, "event_id", ""))
                events.append(event)

    distinct: dict[str, set[str]] = defaultdict(set)
    for event in events:
        distinct[getattr(event, "video_id", "")].add(
            getattr(event, "track_id", "")
        )

    log_path = Path(event_log)
    updated = 0
    for report_path in log_path.parent.glob(f"{log_path.stem}.*.run.json"):
        try:
            report = load_run_report(report_path)
        except RunReportError:
            continue
        if report.sessions_opened != 0:
            continue
        count = len(distinct.get(report.video_id, ()))
        if count <= 0:
            continue
        write_run_report(
            report_path,
            video_id=report.video_id,
            frames=report.frames,
            elapsed_seconds=report.elapsed_seconds,
            sessions_opened=count,
        )
        updated += 1
    return updated
