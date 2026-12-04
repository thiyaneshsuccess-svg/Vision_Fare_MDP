"""Annotated doorway video writer (Day 5).

Writes one overlay video beside the event log: every frame is drawn with the
configured doorway line or zones, each tracked person's bounding box with its
temporary track ID, and any event confirmed in that frame labelled ``BOARD`` or
``ALIGHT`` with its validation tier.

The doorway is drawn from the same normalized YAML geometry the crossing
detector uses, scaled with the first written frame's size, so the overlay shows
where the counting decision was made. A later frame of another size raises
instead of drawing a doorway that no longer matches the counting.

OpenCV is imported lazily and the codec is ``mp4v`` in an ``.mp4`` container,
which the repository's own reader decodes; that is a compatibility choice, not
a quality claim. Only synthetic frames in ``tests/test_annotated_video.py``
have exercised this writer -- no real clip has been annotated yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import CrossingConfig
from ..contracts import PassengerEvent, TrackObservation
from ..crossing.geometry import Boundary, GeometryError, Zone
from ..video.reader import Frame

Point = tuple[float, float]

_DOORWAY_COLOR = (255, 0, 255)
_IDLE_COLOR = (200, 200, 200)
_ACCEPTED_COLORS = {"boarding": (0, 180, 0), "alighting": (0, 140, 255)}
_UNCERTAIN_COLOR = (0, 215, 255)
_REJECTED_COLOR = (0, 0, 255)


class AnnotatedVideoError(RuntimeError):
    """Raised when the annotated video cannot be configured, drawn or written."""


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise AnnotatedVideoError(
            "OpenCV is not installed, so the annotated video cannot be "
            "written; install the pinned stack with "
            "'python -m pip install -r requirements.txt'"
        ) from exc
    return cv2


def _label(cv2: Any, image: Any, text: str, x: int, y: int, color: Any) -> None:
    cv2.putText(
        image,
        text,
        (x, max(y, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


class AnnotatedVideoWriter:
    """Draw tracked boxes, the doorway and events onto every frame."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float,
        crossing_config: CrossingConfig,
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise AnnotatedVideoError(f"fps must be positive, got {fps!r}")
        self._path = Path(path)
        self._fps = float(fps)
        self._crossing_config = crossing_config
        if crossing_config.mode == "line":
            if (
                crossing_config.line_start is None
                or crossing_config.line_end is None
            ):
                raise AnnotatedVideoError(
                    "crossing.mode 'line' needs line_start and line_end to "
                    "draw the doorway"
                )
        elif crossing_config.mode == "zones":
            if (
                crossing_config.zone_a is None
                or crossing_config.zone_b is None
            ):
                raise AnnotatedVideoError(
                    "crossing.mode 'zones' needs zone_a and zone_b to draw "
                    "the doorway"
                )
        else:
            raise AnnotatedVideoError(
                f"crossing.mode {crossing_config.mode!r} cannot be drawn; "
                "expected 'line' or 'zones'"
            )
        self._frame_size: tuple[int, int] | None = None
        self._writer: Any | None = None
        self._line: tuple[Point, Point] | None = None
        self._zones: tuple[tuple[Point, ...], tuple[Point, ...]] | None = None
        self._written = 0
        self._closed = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def written(self) -> int:
        return self._written

    def _prepare(self, width: int, height: int) -> None:
        """Scale the configured doorway to this clip's frame size, once."""
        try:
            if self._crossing_config.mode == "line":
                boundary = Boundary.from_normalized(
                    self._crossing_config.line_start,  # type: ignore[arg-type]
                    self._crossing_config.line_end,  # type: ignore[arg-type]
                ).scaled(width, height)
                self._line = (boundary.start, boundary.end)
            else:
                zone_a = Zone.from_normalized(
                    "A", self._crossing_config.zone_a  # type: ignore[arg-type]
                ).scaled(width, height)
                zone_b = Zone.from_normalized(
                    "B", self._crossing_config.zone_b  # type: ignore[arg-type]
                ).scaled(width, height)
                self._zones = (zone_a.polygon, zone_b.polygon)
        except GeometryError as exc:
            raise AnnotatedVideoError(
                f"cannot draw the doorway: {exc}"
            ) from exc

    def _open(self, cv2: Any, width: int, height: int) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(self._path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                (width, height),
            )
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise AnnotatedVideoError(
                f"cannot open annotated video {self._path}: {exc}"
            ) from exc
        if not writer.isOpened():
            writer.release()
            raise AnnotatedVideoError(
                f"OpenCV cannot write an annotated video to {self._path}"
            )
        self._writer = writer

    def write(
        self,
        frame: Frame,
        observations: Sequence[TrackObservation],
        events: Sequence[PassengerEvent] = (),
    ) -> None:
        """Draw this frame and append it to the video."""
        if self._closed:
            raise AnnotatedVideoError(
                "the annotated video writer is closed; one writer writes one "
                "clip"
            )
        cv2 = _load_cv2()
        size = (frame.width, frame.height)
        if self._frame_size is None:
            self._prepare(*size)
            self._open(cv2, *size)
            self._frame_size = size
        elif self._frame_size != size:
            raise AnnotatedVideoError(
                f"frame size changed from {self._frame_size[0]}x"
                f"{self._frame_size[1]} to {frame.width}x{frame.height}: one "
                "writer is for one clip, so stop rather than draw a "
                "misleading doorway"
            )

        image = frame.image.copy()
        self._draw_doorway(cv2, image)
        by_track = {event.track_id: event for event in events}
        for observation in sorted(observations, key=lambda item: item.track_id):
            self._draw_observation(
                cv2, image, observation, by_track.get(observation.track_id)
            )
        _label(
            cv2,
            image,
            f"frame {frame.frame_number} | {len(observations)} tracked",
            8,
            18,
            (255, 255, 255),
        )
        assert self._writer is not None
        self._writer.write(image)
        self._written += 1

    def _draw_doorway(self, cv2: Any, image: Any) -> None:
        if self._line is not None:
            (x1, y1), (x2, y2) = self._line
            start = (int(round(x1)), int(round(y1)))
            end = (int(round(x2)), int(round(y2)))
            cv2.line(image, start, end, _DOORWAY_COLOR, 2)
            _label(cv2, image, "doorway", start[0] + 6, start[1] - 6,
                   _DOORWAY_COLOR)
        if self._zones is not None:
            for name, polygon in zip(("A", "B"), self._zones):
                points = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(image, [points], True, _DOORWAY_COLOR, 2)
                x, y = polygon[0]
                _label(
                    cv2,
                    image,
                    f"zone {name}",
                    int(round(x)) + 6,
                    int(round(y)) - 6,
                    _DOORWAY_COLOR,
                )

    def _draw_observation(
        self,
        cv2: Any,
        image: Any,
        observation: TrackObservation,
        event: PassengerEvent | None,
    ) -> None:
        x1, y1, x2, y2 = (int(round(value)) for value in observation.bbox)
        if event is None:
            color = _IDLE_COLOR
            text = observation.track_id
        elif event.validation_status == "accepted":
            color = _ACCEPTED_COLORS[event.event_type]
            text = f"{event.event_type.upper()} {observation.track_id}"
        else:
            color = (
                _REJECTED_COLOR
                if event.validation_status == "rejected"
                else _UNCERTAIN_COLOR
            )
            text = (
                f"{event.event_type.upper()} {observation.track_id} "
                f"({event.validation_status})"
            )
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        _label(cv2, image, text, x1, y1 - 6, color)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._closed = True

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
