import dataclasses

import pytest

from visionfare.contracts import (
    PERSON_CLASS_ID,
    CandidateCrossing,
    Detection,
    PassengerEvent,
    TrackObservation,
)


def _detection(frame_number: int = 5, timestamp_seconds: float = 0.2) -> Detection:
    return Detection(
        bbox=(10.0, 20.0, 30.0, 40.0),
        confidence=0.9,
        class_id=PERSON_CLASS_ID,
        frame_number=frame_number,
        timestamp_seconds=timestamp_seconds,
    )


def test_contract_chain_carries_through_detection_to_passenger_event():
    detection = _detection()
    previous = TrackObservation.from_detection(_detection(4, 0.16), track_id="temporary-7")
    current = TrackObservation.from_detection(detection, track_id="temporary-7")

    assert current.center == (20.0, 30.0)
    assert current.reference_point == (20.0, 40.0)
    assert current.frame_number == 5
    assert current.timestamp_seconds == 0.2

    crossing = CandidateCrossing.from_observation(previous, current, direction="A_TO_B")
    event = PassengerEvent.from_crossing(
        crossing,
        video_id="clip-01",
        event_type="boarding",
        confidence=0.8,
        camera_id="door-cam-01",
    )

    assert isinstance(crossing, CandidateCrossing)
    assert crossing.evidence["previous_frame"] == 4
    assert crossing.evidence["current_frame"] == 5
    assert event.track_id == "temporary-7"
    assert (event.frame_number, event.timestamp_seconds) == (5, 0.2)
    assert event.event_type == "boarding"
    assert event.validation_status == "accepted"
    assert event.reason_codes == ()
    assert event.camera_id == "door-cam-01"
    assert event.video_id == "clip-01"


def test_event_ids_are_unique_per_event():
    crossing = CandidateCrossing(
        track_id="temporary-7", direction="A_TO_B", frame_number=5, timestamp_seconds=0.2
    )
    first = PassengerEvent.from_crossing(crossing, video_id="clip-01", event_type="boarding")
    second = PassengerEvent.from_crossing(crossing, video_id="clip-01", event_type="boarding")
    assert first.event_id != second.event_id


def test_uncertain_events_keep_reason_codes():
    crossing = CandidateCrossing(
        track_id="temporary-3", direction="B_TO_A", frame_number=9, timestamp_seconds=0.36
    )
    event = PassengerEvent.from_crossing(
        crossing,
        video_id="clip-02",
        event_type="alighting",
        validation_status="uncertain",
        reason_codes=["short_track_continuity", "low_detector_confidence"],
    )
    assert event.validation_status == "uncertain"
    assert event.reason_codes == ("short_track_continuity", "low_detector_confidence")


def test_events_carry_bus_route_and_trip_but_no_passenger_identity():
    crossing = CandidateCrossing(
        track_id="temporary-7", direction="A_TO_B", frame_number=5, timestamp_seconds=0.2
    )
    event = PassengerEvent.from_crossing(
        crossing,
        video_id="clip-01",
        event_type="boarding",
        bus_id="bus-01",
        route_id="route-14",
        trip_id="2026-12-04-0830",
    )
    assert (event.bus_id, event.route_id, event.trip_id) == (
        "bus-01",
        "route-14",
        "2026-12-04-0830",
    )
    # The track ID is still a temporary technical identifier, not a person.
    assert event.track_id == "temporary-7"
    with pytest.raises(ValueError, match="bus_id"):
        PassengerEvent.from_crossing(
            crossing, video_id="clip-01", event_type="boarding", bus_id="  "
        )


def test_contracts_are_immutable():
    observation = TrackObservation.from_detection(_detection(), track_id="temporary-7")
    with pytest.raises(dataclasses.FrozenInstanceError):
        observation.track_id = "other"  # type: ignore[misc]
    event = PassengerEvent(
        event_id="e-1",
        video_id="clip-01",
        track_id="temporary-7",
        event_type="boarding",
        frame_number=5,
        timestamp_seconds=0.2,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.track_id = "other"  # type: ignore[misc]


def test_invalid_contract_values_are_rejected():
    with pytest.raises(ValueError):
        Detection(
            bbox=(10.0, 20.0, 30.0, 40.0),
            confidence=1.5,
            class_id=PERSON_CLASS_ID,
            frame_number=0,
            timestamp_seconds=0.0,
        )
    with pytest.raises(ValueError):
        Detection(
            bbox=(30.0, 20.0, 10.0, 40.0),
            confidence=0.5,
            class_id=PERSON_CLASS_ID,
            frame_number=0,
            timestamp_seconds=0.0,
        )
    with pytest.raises(ValueError):
        CandidateCrossing(
            track_id="temporary-7", direction="SIDEWAYS", frame_number=0, timestamp_seconds=0.0  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        PassengerEvent(
            event_id="e-1",
            video_id="clip-01",
            track_id="temporary-7",
            event_type="walking",  # type: ignore[arg-type]
            frame_number=0,
            timestamp_seconds=0.0,
        )


def test_crossing_requires_observations_from_the_same_track():
    first = TrackObservation.from_detection(_detection(4, 0.16), track_id="temporary-1")
    second = TrackObservation.from_detection(_detection(5, 0.2), track_id="temporary-2")
    with pytest.raises(ValueError):
        CandidateCrossing.from_observation(first, second, direction="A_TO_B")
