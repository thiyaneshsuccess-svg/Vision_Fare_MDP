"""Module F -- duplicate prevention: the per-track cooldown window.

This is one of the two duplicate guards -- the other is the crossing
detector's one-event-per-excursion re-arm (see
:mod:`visionfare.crossing.crossing_detector`). It refuses a second event from
the same track ID sooner than ``crossing.cooldown_frames`` frames after the
previous one: an event at frame ``f`` blocks that track until frame
``f + cooldown_frames``. A ``cooldown_frames`` of 0 disables the window.

Unique event IDs are not minted here: :class:`~visionfare.contracts.PassengerEvent`
creates its own ``event_id`` with :func:`uuid.uuid4` when a candidate crossing
becomes an event (Day 5), so nothing in the crossing layer invents an
identifier.

Only synthetic frames in ``tests/test_deduplication.py`` have exercised this
module; it has never filtered events from a real doorway clip.
"""

from __future__ import annotations


class DuplicatePrevention:
    """Per-track cooldown: at most one event per cooldown interval."""

    def __init__(self, cooldown_frames: int) -> None:
        if cooldown_frames < 0:
            raise ValueError(
                f"cooldown_frames must be >= 0, got {cooldown_frames!r}"
            )
        self._cooldown_frames = cooldown_frames
        self._last_event_frame: dict[str, int] = {}

    @property
    def cooldown_frames(self) -> int:
        return self._cooldown_frames

    def allows(self, track_id: str, frame_number: int) -> bool:
        """True if a new event for this track is allowed at this frame."""
        last = self._last_event_frame.get(track_id)
        if last is None:
            return True
        return frame_number - last >= self._cooldown_frames

    def record(self, track_id: str, frame_number: int) -> None:
        """Remember an emitted event; frames may not go backwards per track."""
        if not track_id:
            raise ValueError("track_id must be a non-empty temporary identifier")
        last = self._last_event_frame.get(track_id)
        if last is not None and frame_number < last:
            raise ValueError(
                f"frame_number for track {track_id!r} must not go before the "
                f"recorded frame {last}, got {frame_number}"
            )
        self._last_event_frame[track_id] = frame_number
