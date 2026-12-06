import json

import pytest

from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.events.event_logger import (
    SCHEMA_VERSION,
    EventLogError,
    EventLogger,
    read_event_log,
)


def _event(
    frame_number: int = 3, track_id: str = "t1", video_id: str = "sample"
) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id=track_id,
        direction="A_TO_B",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id=video_id,
        event_type="boarding",
        validation_status="uncertain",
        confidence=0.4,
        reason_codes=("confidence_below_accepted_tier",),
        camera_id="door-cam-01",
    )


def _lines(path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _write_record(path, record: dict) -> None:
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_one_event_is_one_json_line_written_immediately(tmp_path):
    path = tmp_path / "events.jsonl"
    logger = EventLogger(path)
    event = _event()

    logger.write(event)
    # Flushed per line: no close() needed to see it.
    lines = _lines(path)
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "schema_version": SCHEMA_VERSION,
        "event_id": event.event_id,
        "video_id": "sample",
        "camera_id": "door-cam-01",
        "track_id": "t1",
        "event_type": "boarding",
        "frame_number": 3,
        "timestamp_seconds": pytest.approx(3 / 25.0),
        "validation_status": "uncertain",
        "confidence": pytest.approx(0.4),
        "reason_codes": ["confidence_below_accepted_tier"],
        "bus_id": None,
        "route_id": None,
        "trip_id": None,
        "stop_id": None,
    }
    assert logger.written == 1
    logger.close()


def test_the_bus_route_and_trip_are_written_and_read_back(tmp_path):
    path = tmp_path / "events.jsonl"
    crossing = CandidateCrossing(
        track_id="t1",
        direction="A_TO_B",
        frame_number=3,
        timestamp_seconds=0.12,
    )
    event = PassengerEvent.from_crossing(
        crossing,
        video_id="clip-a",
        event_type="boarding",
        bus_id="bus-01",
        route_id="route-14",
        trip_id="2026-12-04-0830",
        stop_id="stop-3",
    )
    with EventLogger(path) as logger:
        logger.write(event)

    record = json.loads(_lines(path)[0])
    assert record["bus_id"] == "bus-01"
    assert record["route_id"] == "route-14"
    assert record["trip_id"] == "2026-12-04-0830"
    assert record["stop_id"] == "stop-3"
    assert read_event_log(path) == (event,)


def test_reading_refuses_a_non_string_bus_id(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event())
    record = json.loads(_lines(path)[0])
    record["bus_id"] = 7
    _write_record(path, record)

    with pytest.raises(EventLogError, match="bus_id"):
        read_event_log(path)


def test_a_different_clip_appends_to_an_existing_log(tmp_path):
    path = tmp_path / "events.jsonl"
    first = _event(3, "t1", "clip-a")
    second = _event(7, "t2", "clip-b")

    with EventLogger(path) as logger:
        logger.prepare("clip-a")
        logger.write(first)
    with EventLogger(path) as logger:
        logger.prepare("clip-b")
        logger.write(second)

    records = [json.loads(line) for line in _lines(path)]
    assert [record["video_id"] for record in records] == ["clip-a", "clip-b"]
    assert [record["frame_number"] for record in records] == [3, 7]


def test_a_rerun_of_a_clip_is_refused_before_writing(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.prepare("clip-a")
        logger.write(_event(video_id="clip-a"))

    with EventLogger(path) as rerun:
        with pytest.raises(EventLogError, match="would duplicate them"):
            rerun.prepare("clip-a")

    # The first run's single event is untouched, not duplicated.
    assert len(_lines(path)) == 1


def test_write_refuses_a_rerun_even_without_prepare(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event(video_id="clip-a"))

    with EventLogger(path) as rerun:
        with pytest.raises(EventLogError, match="already holds 1 event"):
            rerun.write(_event(video_id="clip-a"))

    assert len(_lines(path)) == 1


def test_the_event_log_directory_is_created(tmp_path):
    path = tmp_path / "nested" / "results" / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event())
    assert path.is_file()


def test_a_zero_event_run_still_leaves_an_empty_log(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        assert logger.written == 0
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == ""


def test_a_zero_event_run_leaves_an_existing_log_untouched(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event(video_id="clip-a"))
    before = path.read_text(encoding="utf-8")

    with EventLogger(path) as logger:
        assert logger.written == 0
    assert path.read_text(encoding="utf-8") == before


def test_a_duplicate_event_id_is_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    event = _event()
    with EventLogger(path) as logger:
        logger.write(event)
        with pytest.raises(EventLogError, match="already written"):
            logger.write(event)
    assert len(_lines(path)) == 1


def test_a_duplicate_event_id_from_a_previous_run_is_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    event = _event(video_id="clip-a")
    with EventLogger(path) as logger:
        logger.write(event)

    rerun_event = PassengerEvent(
        event_id=event.event_id,
        video_id="clip-b",
        track_id=event.track_id,
        event_type=event.event_type,
        frame_number=event.frame_number,
        timestamp_seconds=event.timestamp_seconds,
        validation_status=event.validation_status,
        confidence=event.confidence,
        reason_codes=event.reason_codes,
        camera_id=event.camera_id,
    )
    with EventLogger(path) as rerun:
        with pytest.raises(EventLogError, match="already written"):
            rerun.write(rerun_event)
    assert len(_lines(path)) == 1


def test_writing_after_close_is_refused(tmp_path):
    logger = EventLogger(tmp_path / "events.jsonl")
    logger.close()
    with pytest.raises(EventLogError, match="closed"):
        logger.write(_event())


def test_a_malformed_existing_line_is_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("not json\n", encoding="utf-8")

    with pytest.raises(EventLogError, match="line 1 is not JSON"):
        with EventLogger(path) as logger:
            logger.write(_event(video_id="clip-b"))


def test_an_existing_log_with_another_schema_version_is_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_record(
        path,
        {
            "schema_version": SCHEMA_VERSION + 1,
            "event_id": "old-event",
            "video_id": "clip-a",
        },
    )

    with pytest.raises(EventLogError, match="schema_version"):
        with EventLogger(path) as logger:
            logger.write(_event(video_id="clip-b"))


def test_an_existing_log_with_a_repeated_event_id_is_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    record = {
        "schema_version": SCHEMA_VERSION,
        "event_id": "event-1",
        "video_id": "clip-a",
    }
    path.write_text(
        json.dumps(record) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(EventLogError, match="appears more than once"):
        with EventLogger(path) as logger:
            logger.write(_event(video_id="clip-b"))


def test_an_unwritable_path_names_the_blocking_file(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(EventLogError, match="exists and is not a directory"):
        with EventLogger(blocker / "events.jsonl") as logger:
            logger.write(_event())


def test_a_non_path_is_refused():
    with pytest.raises(EventLogError, match="file path"):
        EventLogger(42)  # type: ignore[arg-type]


def test_a_written_log_reads_back_as_the_same_events(tmp_path):
    path = tmp_path / "events.jsonl"
    first = _event(3, "t1", "clip-a")
    second = _event(7, "t2", "clip-b")
    with EventLogger(path) as logger:
        logger.prepare("clip-a")
        logger.write(first)
    with EventLogger(path) as logger:
        logger.prepare("clip-b")
        logger.write(second)

    assert read_event_log(path) == (first, second)


def test_an_empty_log_reads_as_no_events(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path):
        pass

    assert read_event_log(path) == ()


def test_reading_a_missing_log_is_refused(tmp_path):
    with pytest.raises(EventLogError, match="not found"):
        read_event_log(tmp_path / "missing.jsonl")


def test_reading_refuses_a_line_missing_a_field(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event())
    record = json.loads(_lines(path)[0])
    del record["event_type"]
    _write_record(path, record)

    with pytest.raises(EventLogError, match="missing field"):
        read_event_log(path)


def test_reading_refuses_an_unknown_field(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event())
    record = json.loads(_lines(path)[0])
    record["notes"] = "hand edited"
    _write_record(path, record)

    with pytest.raises(EventLogError, match="unknown field"):
        read_event_log(path)


def test_reading_refuses_a_duplicated_event_id(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventLogger(path) as logger:
        logger.write(_event())
    line = _lines(path)[0]
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")

    with pytest.raises(EventLogError, match="more than once"):
        read_event_log(path)


def test_reading_refuses_another_schema_version(tmp_path):
    path = tmp_path / "events.jsonl"
    _write_record(
        path,
        {
            "schema_version": SCHEMA_VERSION + 1,
            "event_id": "old-event",
            "video_id": "clip-a",
        },
    )

    with pytest.raises(EventLogError, match="schema_version"):
        read_event_log(path)
