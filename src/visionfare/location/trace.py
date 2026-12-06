"""A GPS trace: where the vehicle was, second by second, for one clip.

A camera sees a face at a door, never a place. The stop a passenger boarded
or left at therefore comes from the vehicle's own position at the moment of
the crossing, and this module is that position feed in a re-playable form:
a CSV of ``timestamp_seconds,latitude,longitude`` rows.

Timestamps are **clip-relative seconds**, the same clock as
``PassengerEvent.timestamp_seconds``, so a recorded trace can be replayed
beside a recorded clip without any wall-clock conversion. A real AVL/NMEA
feed would need its own adapter to produce these rows; none is wired here.

The trace is strict: an unsorted row, a duplicate second, a coordinate
outside its range or a malformed line is refused with the line number,
because a silently reordered trace would put a passenger at the wrong stop
and therefore charge the wrong fare.

A position is held only for ``maximum_fix_gap_seconds``: past that gap the
last fix is stale and no stop is named from it, since a stopped bus, a
dropped fix or a replayed gap would otherwise decide where a passenger
boarded.
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable

# The gap after which the last known fix is no longer a position.
DEFAULT_MAXIMUM_FIX_GAP_SECONDS = 120.0
TRACE_HEADER: tuple[str, ...] = (
    "timestamp_seconds",
    "latitude",
    "longitude",
)


class LocationError(RuntimeError):
    """Raised when a GPS trace cannot be read or a stop cannot be named."""


def _finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocationError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not isfinite(number):
        raise LocationError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class TraceFix:
    """One position of the vehicle, at one clip-relative second."""

    timestamp_seconds: float
    latitude: float
    longitude: float

    def __post_init__(self) -> None:
        if self.timestamp_seconds < 0:
            raise LocationError(
                f"timestamp_seconds must be >= 0, got {self.timestamp_seconds!r}"
            )
        if not -90.0 <= self.latitude <= 90.0:
            raise LocationError(
                f"latitude must be within [-90, 90], got {self.latitude!r}"
            )
        if not -180.0 <= self.longitude <= 180.0:
            raise LocationError(
                f"longitude must be within [-180, 180], got {self.longitude!r}"
            )


class LocationTrace:
    """Ordered vehicle positions for one clip, with a staleness limit."""

    def __init__(
        self,
        fixes: Iterable[TraceFix] = (),
        *,
        maximum_fix_gap_seconds: float = DEFAULT_MAXIMUM_FIX_GAP_SECONDS,
    ) -> None:
        gap = _finite(
            maximum_fix_gap_seconds, name="maximum_fix_gap_seconds"
        )
        if gap <= 0:
            raise LocationError(
                f"maximum_fix_gap_seconds must be > 0, got {gap!r}"
            )
        ordered = list(fixes)
        previous = -1.0
        for fix in ordered:
            if not isinstance(fix, TraceFix):
                raise LocationError(
                    f"every trace fix must be a TraceFix, got {fix!r}"
                )
            if fix.timestamp_seconds <= previous:
                raise LocationError(
                    "trace timestamps must be strictly increasing, but "
                    f"{fix.timestamp_seconds} follows {previous}"
                )
            previous = fix.timestamp_seconds
        self._fixes = tuple(ordered)
        self._max_gap = gap
        self._times = [fix.timestamp_seconds for fix in self._fixes]

    @property
    def fixes(self) -> tuple[TraceFix, ...]:
        return self._fixes

    def fix_at(self, timestamp_seconds: float) -> TraceFix | None:
        """The last fix at or before this second, or ``None`` before the first."""
        when = _finite(timestamp_seconds, name="timestamp_seconds")
        index = bisect_right(self._times, when)
        if index == 0:
            return None
        return self._fixes[index - 1]

    def is_stale(self, fix: TraceFix, timestamp_seconds: float) -> bool:
        """Whether this fix is too old to say where the vehicle is."""
        return timestamp_seconds - fix.timestamp_seconds > self._max_gap


def read_trace(
    path: str | Path,
    *,
    maximum_fix_gap_seconds: float = DEFAULT_MAXIMUM_FIX_GAP_SECONDS,
) -> LocationTrace:
    """Read a ``timestamp_seconds,latitude,longitude`` CSV, or raise."""
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise LocationError(
            f"GPS trace path must be a file path, got {type(path).__name__}"
        )
    trace_path = Path(path)
    if not trace_path.is_file():
        raise LocationError(f"{trace_path}: GPS trace not found")
    try:
        text = trace_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LocationError(f"{trace_path}: cannot read GPS trace: {exc}") from exc

    rows = list(csv.reader(text.splitlines()))
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        raise LocationError(
            f"{trace_path}: GPS trace is empty; it needs the header "
            f"{','.join(TRACE_HEADER)} and at least one row"
        )
    header = tuple(cell.strip() for cell in rows[0])
    if header != TRACE_HEADER:
        raise LocationError(
            f"{trace_path}: header must be {','.join(TRACE_HEADER)}, "
            f"got {','.join(header)}"
        )

    fixes: list[TraceFix] = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(TRACE_HEADER):
            raise LocationError(
                f"{trace_path}: line {number} has {len(row)} value(s), "
                f"expected {len(TRACE_HEADER)}"
            )
        try:
            timestamp, latitude, longitude = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
            )
        except ValueError as exc:
            raise LocationError(
                f"{trace_path}: line {number} is not three numbers: {exc}"
            ) from exc
        fixes.append(
            TraceFix(
                timestamp_seconds=timestamp,
                latitude=latitude,
                longitude=longitude,
            )
        )
    if not fixes:
        raise LocationError(
            f"{trace_path}: GPS trace has a header but no fix rows"
        )
    try:
        return LocationTrace(
            fixes, maximum_fix_gap_seconds=maximum_fix_gap_seconds
        )
    except LocationError as exc:
        raise LocationError(f"{trace_path}: {exc}") from exc
