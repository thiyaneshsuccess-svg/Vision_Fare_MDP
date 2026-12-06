"""Frozen data contracts passed between pipeline modules.

The only types allowed to cross a module boundary are the four below:

    Detection -> TrackObservation -> CandidateCrossing -> PassengerEvent

The crossing layer must never see tracker internals. ``track_id`` values are
temporary technical identifiers: they are not passenger identities and must not
be treated as such anywhere downstream.

``confidence`` values are raw detector/tracker evidence, **not** calibrated
probabilities; nothing here may be described as a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence
from uuid import uuid4

BBox = tuple[float, float, float, float]
Point = tuple[float, float]

# COCO class id for "person", as used by YOLO-family detectors.
PERSON_CLASS_ID = 0

Direction = Literal["A_TO_B", "B_TO_A"]
EventType = Literal["boarding", "alighting"]
ValidationStatus = Literal["accepted", "uncertain", "rejected"]

_DIRECTIONS: tuple[str, ...] = ("A_TO_B", "B_TO_A")
_EVENT_TYPES: tuple[str, ...] = ("boarding", "alighting")
_VALIDATION_STATUSES: tuple[str, ...] = ("accepted", "uncertain", "rejected")


def _check_bbox(bbox: BBox) -> None:
    if len(bbox) != 4:
        raise ValueError(f"bbox must be (x1, y1, x2, y2), got {bbox!r}")
    x1, y1, x2, y2 = bbox
    if x2 < x1 or y2 < y1:
        raise ValueError(f"bbox must have x2 >= x1 and y2 >= y1, got {bbox!r}")


def _check_frame(frame_number: int, timestamp_seconds: float) -> None:
    if frame_number < 0:
        raise ValueError(f"frame_number must be >= 0, got {frame_number!r}")
    if timestamp_seconds < 0:
        raise ValueError(f"timestamp_seconds must be >= 0, got {timestamp_seconds!r}")


@dataclass(frozen=True, slots=True)
class Detection:
    """One person detection in one frame (Module B output)."""

    bbox: BBox
    confidence: float
    class_id: int
    frame_number: int
    timestamp_seconds: float

    def __post_init__(self) -> None:
        _check_bbox(self.bbox)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be within [0, 1], got {self.confidence!r}")
        _check_frame(self.frame_number, self.timestamp_seconds)


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """One tracked person in one frame (Module C output)."""

    track_id: str
    bbox: BBox
    center: Point
    frame_number: int
    timestamp_seconds: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.track_id:
            raise ValueError("track_id must be a non-empty temporary identifier")
        _check_bbox(self.bbox)
        if len(self.center) != 2:
            raise ValueError(f"center must be (x, y), got {self.center!r}")
        _check_frame(self.frame_number, self.timestamp_seconds)
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be within [0, 1], got {self.confidence!r}")

    @property
    def reference_point(self) -> Point:
        """Bottom-center of the bbox, the configurable crossing reference point."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @classmethod
    def from_detection(cls, detection: Detection, track_id: str) -> "TrackObservation":
        x1, y1, x2, y2 = detection.bbox
        return cls(
            track_id=track_id,
            bbox=detection.bbox,
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            frame_number=detection.frame_number,
            timestamp_seconds=detection.timestamp_seconds,
            confidence=detection.confidence,
        )


@dataclass(frozen=True, slots=True)
class CandidateCrossing:
    """A candidate doorway crossing before validation (Module D output)."""

    track_id: str
    direction: Direction
    frame_number: int
    timestamp_seconds: float
    evidence: Mapping[str, Any] = field(
        default_factory=dict, compare=False, hash=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.track_id:
            raise ValueError("track_id must be a non-empty temporary identifier")
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"direction must be one of {_DIRECTIONS}, got {self.direction!r}")
        _check_frame(self.frame_number, self.timestamp_seconds)

    @classmethod
    def from_observation(
        cls,
        previous: TrackObservation,
        current: TrackObservation,
        direction: Direction,
    ) -> "CandidateCrossing":
        if previous.track_id != current.track_id:
            raise ValueError(
                "previous and current observations must belong to the same track, "
                f"got {previous.track_id!r} and {current.track_id!r}"
            )
        return cls(
            track_id=current.track_id,
            direction=direction,
            frame_number=current.frame_number,
            timestamp_seconds=current.timestamp_seconds,
            evidence={
                "previous_reference_point": previous.reference_point,
                "current_reference_point": current.reference_point,
                "previous_frame": previous.frame_number,
                "current_frame": current.frame_number,
            },
        )


@dataclass(frozen=True, slots=True)
class PassengerEvent:
    """One accepted/uncertain/rejected boarding or alighting event (Module F)."""

    event_id: str
    video_id: str
    track_id: str
    event_type: EventType
    frame_number: int
    timestamp_seconds: float
    validation_status: ValidationStatus = "accepted"
    confidence: float | None = None
    reason_codes: tuple[str, ...] = ()
    camera_id: str | None = None
    # Which bus, route and trip this camera was recording. These label the
    # vehicle and the journey; they never identify the passenger.
    bus_id: str | None = None
    route_id: str | None = None
    trip_id: str | None = None
    # The stop or doorway this crossing happened at: the origin and the
    # destination of a distance fare, never a person.
    stop_id: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be a unique non-empty identifier")
        if not self.video_id:
            raise ValueError("video_id must be a non-empty clip identifier")
        if not self.track_id:
            raise ValueError("track_id must be a non-empty temporary identifier")
        if self.event_type not in _EVENT_TYPES:
            raise ValueError(f"event_type must be one of {_EVENT_TYPES}, got {self.event_type!r}")
        if self.validation_status not in _VALIDATION_STATUSES:
            raise ValueError(
                "validation_status must be one of "
                f"{_VALIDATION_STATUSES}, got {self.validation_status!r}"
            )
        _check_frame(self.frame_number, self.timestamp_seconds)
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be within [0, 1], got {self.confidence!r}")
        for name, value in (
            ("bus_id", self.bus_id),
            ("route_id", self.route_id),
            ("trip_id", self.trip_id),
            ("stop_id", self.stop_id),
        ):
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(
                    f"{name} must be None or a non-empty string, got {value!r}"
                )

    @classmethod
    def from_crossing(
        cls,
        crossing: CandidateCrossing,
        *,
        video_id: str,
        event_type: EventType,
        validation_status: ValidationStatus = "accepted",
        confidence: float | None = None,
        reason_codes: Sequence[str] = (),
        camera_id: str | None = None,
        bus_id: str | None = None,
        route_id: str | None = None,
        trip_id: str | None = None,
        stop_id: str | None = None,
    ) -> "PassengerEvent":
        return cls(
            event_id=str(uuid4()),
            video_id=video_id,
            track_id=crossing.track_id,
            event_type=event_type,
            frame_number=crossing.frame_number,
            timestamp_seconds=crossing.timestamp_seconds,
            validation_status=validation_status,
            confidence=confidence,
            reason_codes=tuple(reason_codes),
            camera_id=camera_id,
            bus_id=bus_id,
            route_id=route_id,
            trip_id=trip_id,
            stop_id=stop_id,
        )
