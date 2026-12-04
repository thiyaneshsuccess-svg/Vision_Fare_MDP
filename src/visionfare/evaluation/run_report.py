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

RUN_REPORT_SCHEMA_VERSION = 1
_REPORT_KEYS = frozenset(
    {"schema_version", "video_id", "frames", "elapsed_seconds"}
)


class RunReportError(RuntimeError):
    """Raised when a run report is missing, unreadable or invalid."""


@dataclass(frozen=True, slots=True)
class RunReport:
    """The measured frames and wall-clock seconds of one pipeline run."""

    video_id: str
    frames: int
    elapsed_seconds: float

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
) -> RunReport:
    """Validate and write one run report, returning what was written."""
    try:
        report = RunReport(
            video_id=video_id,
            frames=frames,
            elapsed_seconds=elapsed_seconds,
        )
    except ValueError as exc:
        raise RunReportError(str(exc)) from exc

    record = {
        "schema_version": RUN_REPORT_SCHEMA_VERSION,
        "video_id": report.video_id,
        "frames": report.frames,
        "elapsed_seconds": float(report.elapsed_seconds),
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
    missing = sorted(_REPORT_KEYS - {"schema_version"} - set(record))
    if missing:
        raise RunReportError(
            f"{report_path}: missing key(s) {', '.join(missing)}"
        )
    try:
        return RunReport(
            video_id=record["video_id"],
            frames=record["frames"],
            elapsed_seconds=record["elapsed_seconds"],
        )
    except ValueError as exc:
        raise RunReportError(f"{report_path}: {exc}") from exc
