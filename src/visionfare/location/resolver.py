"""Turning a vehicle position into the stop a crossing happened at.

The fare is the distance between the boarding stop and the exit stop, so
both ends need a stop, and the stop comes from the vehicle's position at
the crossing second matched against the route's stop coordinates.

The nearest stop inside ``radius_m`` wins. Two stops inside that radius
and within ``tie_margin_m`` of each other are **ambiguous**: the crossing
is left without a stop instead of being assigned to the closer one, because
two stops that close together are usually one stop's two platforms, and a
wrong stop changes the fare.

Every failure has a documented reason, never a guess:

* ``no_trace``: no GPS trace is configured, so there is no position;
* ``no_position``: the crossing happened before the first fix;
* ``stale_position``: the last fix is older than the trace's gap;
* ``no_stop_within_radius``: the vehicle was not near any stop;
* ``ambiguous_stop``: two stops are too close to choose between.

A crossing without a stop is not charged by distance: the fare flow raises
a driver alert instead (see ``identity/settlement.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt
from typing import Sequence

from ..config import RouteStop
from .trace import LocationError, LocationTrace

RESOLVED = "resolved"
NO_TRACE = "no_trace"
NO_POSITION = "no_position"
STALE_POSITION = "stale_position"
NO_STOP_WITHIN_RADIUS = "no_stop_within_radius"
AMBIGUOUS_STOP = "ambiguous_stop"
STOP_REASONS: tuple[str, ...] = (
    RESOLVED,
    NO_TRACE,
    NO_POSITION,
    STALE_POSITION,
    NO_STOP_WITHIN_RADIUS,
    AMBIGUOUS_STOP,
)

DEFAULT_STOP_RADIUS_M = 75.0
DEFAULT_TIE_MARGIN_M = 15.0
EARTH_RADIUS_M = 6_371_000.0


def haversine_m(
    first: tuple[float, float], second: tuple[float, float]
) -> float:
    """Great-circle distance in metres between two (lat, lon) points."""
    lat1, lon1 = radians(first[0]), radians(first[1])
    lat2, lon2 = radians(second[0]), radians(second[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * asin(min(1.0, sqrt(a)))


@dataclass(frozen=True, slots=True)
class StopFix:
    """The stop named for one crossing, or why none could be named."""

    reason: str
    stop_id: str | None = None
    distance_to_stop_m: float | None = None

    def __post_init__(self) -> None:
        if self.reason not in STOP_REASONS:
            raise LocationError(
                f"stop-fix reason must be one of {STOP_REASONS}, "
                f"got {self.reason!r}"
            )
        if (self.reason == RESOLVED) != (self.stop_id is not None):
            raise LocationError(
                "a stop fix names a stop exactly when it resolved one"
            )

    @property
    def resolved(self) -> bool:
        return self.stop_id is not None


class StopResolver:
    """Nearest-stop resolution over the route's stop coordinates."""

    def __init__(
        self,
        stops: Sequence[RouteStop],
        *,
        radius_m: float = DEFAULT_STOP_RADIUS_M,
        tie_margin_m: float = DEFAULT_TIE_MARGIN_M,
    ) -> None:
        for name, value in (("radius_m", radius_m), ("tie_margin_m", tie_margin_m)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LocationError(f"{name} must be a number, got {value!r}")
            if value <= 0:
                raise LocationError(f"{name} must be > 0, got {value!r}")
        if not stops:
            raise LocationError(
                "stop resolution needs at least one stop with coordinates"
            )
        for stop in stops:
            if stop.latitude is None or stop.longitude is None:
                raise LocationError(
                    f"stop {stop.stop_id!r} has no latitude/longitude, so its "
                    "crossings cannot be placed"
                )
        self._stops = tuple(stops)
        self._radius_m = float(radius_m)
        self._tie_margin_m = float(tie_margin_m)

    def resolve(
        self, timestamp_seconds: float, trace: LocationTrace | None
    ) -> StopFix:
        """The stop for a crossing at this clip second, or why not."""
        if trace is None:
            return StopFix(NO_TRACE)
        fix = trace.fix_at(timestamp_seconds)
        if fix is None:
            return StopFix(NO_POSITION)
        if trace.is_stale(fix, timestamp_seconds):
            return StopFix(STALE_POSITION)
        position = (fix.latitude, fix.longitude)

        ranked = sorted(
            (
                (
                    haversine_m(
                        position, (float(stop.latitude), float(stop.longitude))
                    ),
                    stop.stop_id,
                )
                for stop in self._stops
            )
        )
        distance, stop_id = ranked[0]
        if distance > self._radius_m:
            return StopFix(NO_STOP_WITHIN_RADIUS, distance_to_stop_m=distance)
        if len(ranked) > 1:
            second_distance, _ = ranked[1]
            if (
                second_distance <= self._radius_m
                and second_distance - distance < self._tie_margin_m
            ):
                return StopFix(AMBIGUOUS_STOP, distance_to_stop_m=distance)
        return StopFix(
            RESOLVED, stop_id=stop_id, distance_to_stop_m=distance
        )
