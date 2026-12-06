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

``show=True`` also displays every drawn frame in a live window, which is how a
webcam doorway is tested while it runs: the window shows the camera, the
doorway, each tracked box and what the face flow decided (a session opened, a
match and its charge, or the reason it refused). Press ``q`` or ``Esc`` in the
window to stop the run; it only previews frames already drawn here and keeps
no image beyond the annotated video file.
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
_IDENTITY_COLOR = (0, 255, 255)

_WINDOW = "MTC VisionFare -- live (press q to stop)"


class AnnotatedVideoError(RuntimeError):
    """Raised when the annotated video cannot be configured, drawn or written."""


def settlement_label(settlement: Any) -> str:
    """One short line for the overlay: what the face flow decided."""
    action = getattr(settlement, "action", None)
    reason = getattr(settlement, "reason", None)
    similarity = getattr(settlement, "similarity", None)
    transaction = getattr(settlement, "transaction", None)
    if action == "session_opened":
        session = str(getattr(settlement, "session_id", None) or "")
        return f"face open {session[:8]}"
    if action == "charged":
        amount = int(getattr(transaction, "amount_minor", 0))
        currency = str(getattr(transaction, "currency", ""))
        return f"face matched, charged {amount / 100:.2f} {currency}".strip()
    if action == "no_face":
        return "no face in the box"
    if action == "no_session":
        if reason == "ambiguous_match":
            return "face ambiguous: not charged"
        if reason == "similarity_below_threshold" and similarity is not None:
            return f"face unmatched ({similarity:.2f}): not charged"
        return "no open journey: not charged"
    if action == "not_charged":
        if reason == "liveness_not_passed":
            return "live check failed: not charged"
        if reason == "stop_not_resolved":
            return "no stop: not charged"
        if reason == "charging_disabled":
            return "charging disabled: not charged"
        if reason == "session_closed_without_charge":
            return "ledger refused: not charged"
        return "not charged"
    return f"face: {action}"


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
        show: bool = False,
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise AnnotatedVideoError(f"fps must be positive, got {fps!r}")
        self._path = Path(path)
        self._fps = float(fps)
        self._crossing_config = crossing_config
        self._show = bool(show)
        self._stop_requested = False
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

    @property
    def stop_requested(self) -> bool:
        """Whether the person asked the live preview to stop the run."""
        return self._stop_requested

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
        *,
        settlements: Sequence[Any] = (),
    ) -> None:
        """Draw this frame, append it to the video and show it when live."""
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
        # One settlement per logged event, in the same order.
        decided = {
            event.track_id: settlement
            for event, settlement in zip(events, settlements)
        }
        for observation in sorted(observations, key=lambda item: item.track_id):
            self._draw_observation(
                cv2,
                image,
                observation,
                by_track.get(observation.track_id),
                decided.get(observation.track_id),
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
        if self._show:
            self._show_frame(cv2, image)

    def _show_frame(self, cv2: Any, image: Any) -> None:
        """Display this drawn frame; q or Esc asks the run to stop."""
        try:
            cv2.imshow(_WINDOW, image)
            key = cv2.waitKey(1) & 0xFF
            visible = cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE)
        except cv2.error as exc:  # pragma: no cover - depends on the desktop
            raise AnnotatedVideoError(
                "cannot open the live preview window; run without --show if "
                f"this machine has no desktop display: {exc}"
            ) from exc
        if key in (27, ord("q")) or visible < 1:
            self._stop_requested = True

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
        settlement: Any | None = None,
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
        if settlement is not None:
            _label(
                cv2,
                image,
                settlement_label(settlement),
                x1,
                y2 + 14,
                _IDENTITY_COLOR,
            )

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._show and self._frame_size is not None:
            cv2 = _load_cv2()
            try:
                cv2.destroyWindow(_WINDOW)
            except cv2.error:
                # The person already closed the window, so there is
                # nothing left to destroy.
                pass
        self._closed = True

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
