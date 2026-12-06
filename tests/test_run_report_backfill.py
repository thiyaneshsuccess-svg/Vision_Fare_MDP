import json
from pathlib import Path

from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.events.event_logger import EventLogger
from visionfare.evaluation.run_report import (
    backfill_run_reports,
    load_run_report,
    write_run_report,
)


def _event(video_id: str, track_id: str = "t1") -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id=track_id,
        direction="A_TO_B",
        frame_number=3,
        timestamp_seconds=0.12,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id=video_id,
        event_type="boarding",
        validation_status="accepted",
        confidence=0.9,
        camera_id="door-cam-01",
    )


def test_backfill_uses_distinct_tracks_for_zero_reports(tmp_path):
    events_path = tmp_path / "events.jsonl"
    with EventLogger(events_path) as logger:
        logger.write(_event("run-a", "track-1"))
        logger.write(_event("run-a", "track-2"))
        logger.write(_event("run-b", "track-3"))

    report_path = events_path.with_name(f"{events_path.stem}.run-a.run.json")
    write_run_report(
        report_path,
        video_id="run-a",
        frames=10,
        elapsed_seconds=1.0,
        sessions_opened=0,
    )

    updated = backfill_run_reports(events_path)
    assert updated == 1
    report = load_run_report(report_path)
    assert report.sessions_opened == 2