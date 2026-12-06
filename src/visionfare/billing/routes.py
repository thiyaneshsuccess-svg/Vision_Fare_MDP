"""Where the stops are along one route, in integer metres.

A distance fare needs a distance, and a distance needs to know where the
passenger boarded and where they left. This module is that table: the stops
of one route with their cumulative distance from the first stop, so the
distance between any two stops is the difference of two integers.

Distances are whole metres, never floats: a fare computed from an
accumulated float drifts, and money here is integer minor units. The table
is strictly increasing along the route, so a distance can never be negative
and two stops can never share a place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


class RouteError(ValueError):
    """Raised when a stop table cannot describe a route honestly."""


def _check_stop_id(stop_id: object, *, name: str) -> str:
    if not isinstance(stop_id, str) or not stop_id.strip():
        raise RouteError(f"{name} must be a non-empty stop ID, got {stop_id!r}")
    return stop_id


def _check_distance(distance_m: object, *, name: str) -> int:
    if isinstance(distance_m, bool) or not isinstance(distance_m, int):
        raise RouteError(
            f"{name} must be a whole number of metres, got {distance_m!r}"
        )
    if distance_m < 0:
        raise RouteError(f"{name} must be >= 0 metres, got {distance_m!r}")
    return distance_m


class RouteDistances:
    """Cumulative stop distances for one route, validated on construction."""

    def __init__(self, stops: Iterable[tuple[str, int]]) -> None:
        ordered: list[tuple[str, int]] = []
        seen: set[str] = set()
        previous = -1
        for index, (stop_id, distance_m) in enumerate(stops):
            label = f"stop {index}"
            checked_id = _check_stop_id(stop_id, name=f"{label} ID")
            checked_distance = _check_distance(
                distance_m, name=f"{label} distance"
            )
            if checked_id in seen:
                raise RouteError(
                    f"stop {checked_id!r} appears more than once in this route"
                )
            if checked_distance <= previous:
                raise RouteError(
                    f"stop {checked_id!r} is at {checked_distance} m, but a "
                    f"later stop must be further than the previous {previous} "
                    "m; stops are cumulative from the first stop"
                )
            seen.add(checked_id)
            previous = checked_distance
            ordered.append((checked_id, checked_distance))
        if not ordered:
            raise RouteError("a route needs at least one stop")
        self._stops = tuple(ordered)
        self._by_id = dict(ordered)

    def __repr__(self) -> str:
        return f"RouteDistances(stops={self._stops!r})"

    @property
    def stops(self) -> tuple[tuple[str, int], ...]:
        return self._stops

    @property
    def stop_ids(self) -> tuple[str, ...]:
        return tuple(stop_id for stop_id, _ in self._stops)

    def has_stop(self, stop_id: str) -> bool:
        return stop_id in self._by_id

    def distance_m(self, boarding_stop_id: str, alighting_stop_id: str) -> int:
        """Whole metres between two stops of this route."""
        boarding = self._lookup(boarding_stop_id, role="boarding")
        alighting = self._lookup(alighting_stop_id, role="alighting")
        return abs(self._by_id[alighting] - self._by_id[boarding])

    def _lookup(self, stop_id: object, *, role: str) -> str:
        checked = _check_stop_id(stop_id, name=f"the {role} stop")
        if checked not in self._by_id:
            raise RouteError(
                f"the {role} stop {checked!r} is not on this route "
                f"({', '.join(self.stop_ids)})"
            )
        return checked
