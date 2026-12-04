"""Module D -- directional doorway crossing detection, with duplicate prevention.

Turns per-frame :class:`~visionfare.contracts.TrackObservation` values into
:class:`~visionfare.contracts.CandidateCrossing` values: one candidate each time
a tracked person's reference point moves from one side of the doorway to the
other. Which image direction means boarding is configuration
(``crossing.direction_a_to_b``), never an assumption baked into this module:
the direction carried on a crossing is image-space (``A_TO_B`` / ``B_TO_A``) and
the boarding/alighting meaning is copied into the crossing's evidence.

Two config-driven modes:

``line``
    A virtual doorway line: ``crossing.line_start`` and ``crossing.line_end`` in
    normalized 0..1 coordinates, scaled with the frame size. One side is called
    A and the other B.
``zones``
    Two doorway regions: ``crossing.zone_a`` and ``crossing.zone_b``. A crossing
    is an A<->B transition. A point in neither zone is in the neutral gap (or
    outside both) and is ignored, so a person walking through a gap between the
    zones is still detected when they reach the far zone -- the last zone they
    were seen in is what counts.

The reference point is the bottom-centre of each observation's bounding box
(:attr:`TrackObservation.reference_point`).

Minimum movement is a settle band
---------------------------------
A crossing only counts when the track was previously observed *settled* on the
side it came from: at least ``crossing.minimum_movement_pixels`` away from the
other region (for a line, from the line; for zones, from the far zone). A person
whose reference point hovers inside that band -- bounding-box jitter around a
standing person -- therefore never produces an event, while a person seen walking
through the doorway does. This is a debounce band, not a calibrated walking
speed, and it is deliberately not compared with a single frame-to-frame step: a
slow walker's step can be smaller than the band while the crossing is real.

A crossing's frame and timestamp are those of the observation that shows the
person on the far side, not an interpolated crossing instant, so they can lag the
true crossing by however many frames the person spent inside the band.

Duplicate prevention
--------------------
Two independent guards, both per temporary track ID:

1. **One event per excursion (re-arm).** After an event the track is suppressed
   until it is observed back in the region it came from. A person who boards and
   later alights produces two events, one per direction; a person who keeps
   walking away from the doorway produces one.
2. **Cooldown.** ``crossing.cooldown_frames`` (Module F,
   :class:`~visionfare.validation.deduplication.DuplicatePrevention`) refuses a
   second event from the same track sooner than that many frames after the
   previous one, even when the track has re-armed.

Known limits -- none of these are measured anywhere
--------------------------------------------------
* This detector has **never run on a real doorway clip**. It is exercised only
  by synthetic track paths in ``tests/test_crossing.py``: no counts, no accuracy,
  no precision/recall and no FPS exist behind it. Gate G2 is verified only
  synthetically.
* A track never seen settled in the origin region is not counted: a person who
  appears at the doorway and is only ever seen inside the band is missed, and a
  track that first appears already in the far region counts when it leaves even
  though whether they boarded during the clip is unknown.
* A crossing that happens while a person is occluded is attributed to a single
  transition between the last observation and the reappearance; movement while
  hidden is invisible, so back-and-forth behind an occlusion is not counted.
* A tracker ID switch splits one person into two tracks (two possible events),
  and a reused ID can suppress a person's event until the track re-arms. Track
  IDs are temporary technical identifiers, not passenger identities.
* State is kept for every track ID for the whole clip (memory grows with the
  number of tracks), and the normalized geometry is fixed by the first frame
  size: one detector instance is for one clip, and a resolution change raises
  instead of silently moving the doorway.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Sequence

from ..config import CrossingConfig
from ..contracts import CandidateCrossing, Direction, TrackObservation
from ..validation.deduplication import DuplicatePrevention
from .geometry import Boundary, GeometryError, Zone

Point = tuple[float, float]
Region = Literal["A", "B", "N"]


class CrossingError(RuntimeError):
    """Raised when the crossing detector cannot be built or fed safely."""


@dataclass(slots=True)
class _TrackCrossingState:
    """Crossing state for one temporary track ID within one clip."""

    last_frame_number: int = -1
    last_region: Region | None = None
    # region -> (reference point, frame) last observed settled in that region
    settled: dict[str, tuple[Point, int]] = field(default_factory=dict)
    armed: bool = True
    rearm_region: Region | None = None


class CrossingDetector(ABC):
    """Interface: per-frame track observations in, candidate crossings out."""

    def __init__(self, config: CrossingConfig) -> None:
        self._config = config
        self._dedup = DuplicatePrevention(config.cooldown_frames)
        self._frame_size: tuple[int, int] | None = None
        self._tracks: dict[str, _TrackCrossingState] = {}

    @property
    def config(self) -> CrossingConfig:
        return self._config

    @property
    def mode(self) -> str:
        return self._config.mode

    @abstractmethod
    def _prepare(self, width: int, height: int) -> None:
        """Scale the configured line or zones to this clip's frame size."""

    @abstractmethod
    def _locate(self, point: Point) -> Region:
        """Region A, region B, or neither (``N``) for a reference point."""

    @abstractmethod
    def _distance_to_opposite(self, point: Point, region: Region) -> float:
        """Distance from a point in ``region`` to the other doorway region."""

    def update(
        self,
        observations: Sequence[TrackObservation],
        frame_size: tuple[int, int],
    ) -> tuple[CandidateCrossing, ...]:
        """Consume one frame's observations and return new candidate crossings.

        ``observations`` must all belong to one frame and hold at most one
        observation per track ID, in non-decreasing frame order per track
        across calls. Normalized line/zone config is scaled on the first call;
        a later frame size that differs raises instead of moving the doorway.
        """
        batch = tuple(observations)
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise CrossingError(f"frame size must be positive, got {width}x{height}")
        if self._frame_size is None:
            self._prepare(width, height)
            self._frame_size = (width, height)
        elif self._frame_size != (width, height):
            raise CrossingError(
                "frame size changed from "
                f"{self._frame_size[0]}x{self._frame_size[1]} to "
                f"{width}x{height}: the normalized line/zones would move, so "
                "stop rather than count against a different geometry"
            )

        self._check_batch(batch)
        crossings: list[CandidateCrossing] = []
        for observation in batch:
            crossing = self._observe(observation)
            if crossing is not None:
                crossings.append(crossing)
        return tuple(crossings)

    def _check_batch(self, observations: tuple[TrackObservation, ...]) -> None:
        frames = {observation.frame_number for observation in observations}
        if len(frames) > 1:
            raise CrossingError(
                f"observations span multiple frames: {sorted(frames)}"
            )
        seen: set[str] = set()
        for observation in observations:
            if observation.track_id in seen:
                raise CrossingError(
                    f"track {observation.track_id!r} appears twice in frame "
                    f"{observation.frame_number}: at most one observation per "
                    "track per frame is expected"
                )
            seen.add(observation.track_id)

    def _observe(self, observation: TrackObservation) -> CandidateCrossing | None:
        state = self._tracks.setdefault(observation.track_id, _TrackCrossingState())
        if observation.frame_number < state.last_frame_number:
            raise CrossingError(
                f"track {observation.track_id!r} went back from frame "
                f"{state.last_frame_number} to frame {observation.frame_number}: "
                "observations must be passed in non-decreasing frame order"
            )
        state.last_frame_number = observation.frame_number

        point = observation.reference_point
        region = self._locate(point)
        if region == "N":
            # On the line itself, or between/outside the zones: no transition.
            return None

        if state.rearm_region is not None and region == state.rearm_region:
            # Back in the region the last event came from: that excursion is
            # over and this track may count again.
            state.armed = True
            state.rearm_region = None

        crossing: CandidateCrossing | None = None
        previous_region = state.last_region
        if state.armed and previous_region is not None and previous_region != region:
            crossing = self._crossing(
                state, previous_region, region, observation
            )
        state.last_region = region

        if (
            self._distance_to_opposite(point, region)
            >= self._config.minimum_movement_pixels
        ):
            state.settled[region] = (point, observation.frame_number)

        return crossing

    def _crossing(
        self,
        state: _TrackCrossingState,
        previous_region: Region,
        region: Region,
        observation: TrackObservation,
    ) -> CandidateCrossing | None:
        anchor = state.settled.get(previous_region)
        if anchor is None:
            # Never seen settled on the side the person came from: this is the
            # jitter band around a standing person, not a crossing.
            return None
        if not self._dedup.allows(observation.track_id, observation.frame_number):
            return None

        direction: Direction = "A_TO_B" if previous_region == "A" else "B_TO_A"
        event_type = self._config.direction_a_to_b
        if direction == "B_TO_A":
            event_type = "alighting" if event_type == "boarding" else "boarding"

        anchor_point, anchor_frame = anchor
        crossing = CandidateCrossing(
            track_id=observation.track_id,
            direction=direction,
            frame_number=observation.frame_number,
            timestamp_seconds=observation.timestamp_seconds,
            evidence={
                "mode": self._config.mode,
                "event_type": event_type,
                "direction_a_to_b": self._config.direction_a_to_b,
                "settled_origin_point": anchor_point,
                "settled_origin_frame": anchor_frame,
                "minimum_movement_pixels": self._config.minimum_movement_pixels,
                "cooldown_frames": self._config.cooldown_frames,
            },
        )
        self._dedup.record(observation.track_id, observation.frame_number)
        state.armed = False
        state.rearm_region = previous_region
        return crossing


class LineCrossingDetector(CrossingDetector):
    """Crossings of a virtual doorway line (``crossing.mode: line``)."""

    def __init__(self, config: CrossingConfig) -> None:
        super().__init__(config)
        if config.mode != "line":
            raise CrossingError(
                "LineCrossingDetector needs crossing.mode 'line', "
                f"got {config.mode!r}"
            )
        if config.line_start is None or config.line_end is None:
            raise CrossingError(
                "crossing.mode 'line' needs crossing.line_start and "
                "crossing.line_end"
            )
        try:
            self._normalized = Boundary.from_normalized(
                start=config.line_start, end=config.line_end
            )
        except GeometryError as exc:
            raise CrossingError(f"invalid crossing line: {exc}") from exc
        self._boundary: Boundary | None = None

    def _prepare(self, width: int, height: int) -> None:
        try:
            self._boundary = self._normalized.scaled(width, height)
        except GeometryError as exc:
            raise CrossingError(f"cannot scale the crossing line: {exc}") from exc

    def _locate(self, point: Point) -> Region:
        side = self._boundary.side(point)
        if side > 0:
            return "A"
        if side < 0:
            return "B"
        return "N"

    def _distance_to_opposite(self, point: Point, region: Region) -> float:
        return self._boundary.distance(point)


class ZoneCrossingDetector(CrossingDetector):
    """Crossings between two doorway zones (``crossing.mode: zones``)."""

    def __init__(self, config: CrossingConfig) -> None:
        super().__init__(config)
        if config.mode != "zones":
            raise CrossingError(
                "ZoneCrossingDetector needs crossing.mode 'zones', "
                f"got {config.mode!r}"
            )
        if config.zone_a is None or config.zone_b is None:
            raise CrossingError(
                "crossing.mode 'zones' needs crossing.zone_a and crossing.zone_b"
            )
        try:
            self._normalized_zone_a = Zone.from_normalized("A", config.zone_a)
            self._normalized_zone_b = Zone.from_normalized("B", config.zone_b)
        except GeometryError as exc:
            raise CrossingError(f"invalid crossing zones: {exc}") from exc
        self._zone_a: Zone | None = None
        self._zone_b: Zone | None = None

    def _prepare(self, width: int, height: int) -> None:
        try:
            self._zone_a = self._normalized_zone_a.scaled(width, height)
            self._zone_b = self._normalized_zone_b.scaled(width, height)
        except GeometryError as exc:
            raise CrossingError(f"cannot scale the crossing zones: {exc}") from exc

    def _locate(self, point: Point) -> Region:
        # Overlapping zones are not supported: a point inside both is treated
        # as zone A, so define zones that meet at most on their edges.
        if self._zone_a.contains(point):
            return "A"
        if self._zone_b.contains(point):
            return "B"
        return "N"

    def _distance_to_opposite(self, point: Point, region: Region) -> float:
        opposite = self._zone_b if region == "A" else self._zone_a
        return opposite.distance_to(point)


def build_crossing_detector(config: CrossingConfig) -> CrossingDetector:
    """Build the configured crossing detector, or fail with a clear reason."""
    if config.mode == "line":
        return LineCrossingDetector(config)
    if config.mode == "zones":
        return ZoneCrossingDetector(config)
    raise CrossingError(
        f"crossing.mode {config.mode!r} is not supported; expected 'line' or "
        "'zones'"
    )
